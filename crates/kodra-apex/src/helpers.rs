//! Thin C-ABI runtime helpers & polymorphic `ShapeDispatchTable` for `kodra-apex`.
//!
//! All helpers respect Kodra's strict GC, `max_heap_bytes`, and recursion-depth invariants:
//! - Never trigger GC while `vm.jit_depth > 0`.
//! - Bail out cleanly with [`APEX_DEOPT_BITS`] under high heap pressure or call-depth exhaustion.
//! - Sync `vm.objects_ptr`, `vm.objects_len`, `vm.array_headers_ptr`, `vm.overflow_headers_ptr`,
//!   and `vm.poll_jit_gc_request()` after any heap allocation.

use crate::ir::{
    EntryKey, PrologueGuard, APEX_DEOPT_BITS, PRIM_ID_JSON, PRIM_ID_NONE, PRIM_ID_SAFE_JSON,
};
use kodra_vm::heap::{ObjKind, UpvalueState, FLAG_ARGUMENTS, FLAG_GC_FREE, FLAG_HAS_OWN_META};
use kodra_vm::value::{TAG_INT, TAG_OBJ, TAG_PRIM};
use kodra_vm::{Value, Vm, JIT_EXCEPTION_BITS};

/// Compiled native Apex trace function signature:
/// `(vm_ptr, self_table_ptr, this_bits, args_ptr, argc) -> result_bits`
/// (returns [`APEX_DEOPT_BITS`] on cold side-exit or `JIT_EXCEPTION_BITS` on thrown error).
pub type ApexTraceFn =
    unsafe extern "C" fn(*mut Vm, *mut ShapeDispatchTable, u64, *const u64, u32) -> u64;

/// Maximum polymorphic specialized entries kept per chunk in a [`ShapeDispatchTable`].
pub const DISPATCH_SLOTS: usize = 16;

/// Single inline entry in a chunk's [`ShapeDispatchTable`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DispatchEntry {
    /// Primary lookup key (`shape_id` for 1-arg Plain, `u32::MAX - 1` for Array, or hash of 2-arg key).
    pub key_lo: u32,
    /// Secondary lookup key (`u32::MAX` for 1-arg; `arg0_oid` or `arg0_shape` for 2-arg).
    pub key_hi: u32,
    /// Compiled native [`ApexTraceFn`] entry (`None` = empty slot).
    pub func: Option<ApexTraceFn>,
}

impl DispatchEntry {
    pub const EMPTY: Self = Self {
        key_lo: u32::MAX,
        key_hi: u32::MAX,
        func: None,
    };
}

/// Sentinel `key_lo` identifying the dense-Array specialization slot (`EntryKey::Arg0Array` / `Arg0ArrayN`).
pub const KEY_ARRAY_SENTINEL: u32 = u32::MAX - 1;

/// Base `key_hi` for N-argument (`argc: 2..=4`) `arg0`-keyed entries (`key_hi = KEY_ARGC_N_BASE - argc`).
/// Disjoint from `u32::MAX` (1-arg) and from all heap OIDs (`< 2^28`).
pub const KEY_ARGC_N_BASE: u32 = u32::MAX - 10;

/// Exclusive upper bound on `this_oid` for bit-packed pinned-`this` keys (`this_oid | (argc << 28)`).
pub const PINNED_THIS_OID_LIMIT: u32 = 1 << 28;

/// Result of an on-the-fly Apex specialization attempt.
#[derive(Clone, Copy)]
pub enum CompileMissOutcome {
    /// Specialization succeeded and produced native trace `func`.
    Compiled(ApexTraceFn),
    /// Input-specific or transient rejection (e.g. `unclean_shape_for_enum`, `dyn_plain_prop_miss`,
    /// `throw_on_hot_path`, `heap_pressure`). May succeed on another shape/input.
    TransientReject,
    /// Permanent chunk-wide rejection (e.g. `unsupported_opcode`, `external_mutation`,
    /// `chunk_ineligible`, `max_specializer_steps`). When `table.len == 0`, blacklists the chunk
    /// immediately on the very first miss so `specialize_chunk` never wastes 16 retries!
    PermanentReject,
}

/// Callback type invoked by [`apex_dispatch_1`] / [`apex_dispatch_2`] / [`apex_dispatch_n`] when
/// an unseen shape arrives at runtime, compiling a fresh specialized trace on the fly in ~40–80 µs.
pub type CompileMissFn = fn(
    engine_ptr: *mut std::ffi::c_void,
    vm: &mut Vm,
    chunk_idx: u32,
    key: EntryKey,
    this_bits: u64,
    args: &[u64],
) -> CompileMissOutcome;

/// Lazy Tier-2 `loop_compiler` compilation callback triggered once when a chunk blacklists,
/// avoiding double compilation (loop_compiler + Apex trampoline) upfront on every Apex candidate.
pub type CompileLoopFallbackFn = fn(
    engine_ptr: *mut std::ffi::c_void,
    vm: &Vm,
    chunk_idx: u32,
) -> Option<(
    kodra_vm::JitFn,
    Option<kodra_vm::JitFn1>,
    Option<kodra_vm::JitCmp2Fn>,
)>;

/// Pinned, `#[repr(C)]` polymorphic dispatch table owned per Apex-active JS chunk.
///
/// Accessed both from native x86-64 code (for fast inline lookup / self-recursion) and from
/// thin C-ABI helpers (`apex_dispatch_1`, `apex_dispatch_2`, `apex_dispatch_n`, `apex_map_dense_array_self_n`).
#[repr(C)]
pub struct ShapeDispatchTable {
    pub chunk_idx: u32,
    pub len: u32,
    /// `0` = none, `1` = `JsonPrim` identity, `2` = `SafeJsonPrim` identity.
    pub is_prim_identity: u8,
    /// `1` iff this chunk has been blacklisted after failing specialization too many times.
    pub blacklisted: u8,
    /// `1` iff this chunk uses `this` (pinned-`this` method dispatch).
    pub uses_this: u8,
    /// Bitmask of formal args `0..4` whose values are observed by at least one compiled trace.
    pub observed_args_mask: u8,
    /// Bitmask of formal args `1..4` erased to `""` on recursive self-calls (dead error context).
    pub erased_str_args_mask: u8,
    /// `TBL_FLAG_*` bits.
    pub flags: u8,
    pub miss_failures: u16,
    /// Consecutive non-keyable slow-path calls while `len == 0` (prevents eternal trampoline
    /// ping-pong on chunks always called with primitive/non-plain `arg0`).
    pub non_key_misses: u16,
    /// Times a checkpoint restore dropped this table's traces because `proto_epoch` moved.
    pub epoch_evictions: u16,
    /// Total number of `specialize_chunk` attempts executed for this chunk (telemetry / testing).
    pub spec_attempts: u32,
    /// Last rejected `(key_lo, key_hi)` while `len == 0` so identical failing shapes never trigger
    /// repeated `specialize_chunk` calls.
    pub last_rej_key_lo: u32,
    pub last_rej_key_hi: u32,
    /// Opaque pointer back to the owning `ApexEngine` for on-the-fly shape compilation.
    pub engine_ptr: *mut std::ffi::c_void,
    pub compile_miss: Option<CompileMissFn>,
    pub compile_loop_fallback: Option<CompileLoopFallbackFn>,
    /// Fallback Baseline/Tier-2 `JitFn` pointer (if installed) for seamless zero-cost deopt.
    pub fallback_jit: Option<kodra_vm::JitFn>,
    pub entries: [DispatchEntry; DISPATCH_SLOTS],
    /// Preconditions required for `PRIM_ID_SAFE_JSON` top-level primitive bypass soundness.
    pub prim_guards: Vec<PrologueGuard>,
}

/// `is_prim_identity` / `prim_guards` hold a cached `probe_prim_identity_with_guards` result.
pub const TBL_FLAG_PRIM_PROBED: u8 = 1 << 0;
/// The lazy `loop_compiler` fallback was already attempted.
pub const TBL_FLAG_LOOP_FALLBACK_TRIED: u8 = 1 << 1;
/// The guards baked into the chunk's trampoline name values of a finished request, so its inline
/// primitive bypass must not be taken.
pub const TBL_FLAG_PRIM_TRAMP_STALE: u8 = 1 << 2;
/// `prim_guards` were probed after a GC inside a request (see `TraceDeps::after_gc`).
pub const TBL_FLAG_PRIM_AFTER_GC: u8 = 1 << 3;

impl ShapeDispatchTable {
    pub fn new(
        chunk_idx: u32,
        engine_ptr: *mut std::ffi::c_void,
        compile_miss: CompileMissFn,
    ) -> Self {
        Self {
            chunk_idx,
            len: 0,
            is_prim_identity: PRIM_ID_NONE,
            blacklisted: 0,
            uses_this: 0,
            observed_args_mask: 0,
            erased_str_args_mask: 0,
            flags: 0,
            miss_failures: 0,
            non_key_misses: 0,
            epoch_evictions: 0,
            spec_attempts: 0,
            last_rej_key_lo: u32::MAX,
            last_rej_key_hi: u32::MAX,
            engine_ptr,
            compile_miss: Some(compile_miss),
            compile_loop_fallback: None,
            fallback_jit: None,
            entries: [DispatchEntry::EMPTY; DISPATCH_SLOTS],
            prim_guards: Vec::new(),
        }
    }

    /// Forget a primitive identity whose guards can no longer be trusted. The next specialization
    /// probes it again.
    pub fn forget_prim_identity(&mut self) {
        self.is_prim_identity = PRIM_ID_NONE;
        self.prim_guards.clear();
        self.flags &= !(TBL_FLAG_PRIM_PROBED | TBL_FLAG_PRIM_AFTER_GC);
        self.flags |= TBL_FLAG_PRIM_TRAMP_STALE;
    }

    /// Verify all `prim_guards` hold against live `vm` state (used for sound `PRIM_ID_SAFE_JSON` bypass).
    #[inline]
    pub fn prim_guards_hold(&self, vm: &Vm) -> bool {
        for g in &self.prim_guards {
            match *g {
                PrologueGuard::ProtoEpoch(exp) => {
                    if vm.proto_epoch != exp {
                        return false;
                    }
                }
                PrologueGuard::GlobalEq {
                    atom_id,
                    expected_bits,
                } => {
                    let ok = vm
                        .global_slots
                        .get(atom_id as usize)
                        .is_some_and(|v| v.bits() == expected_bits);
                    if !ok {
                        return false;
                    }
                }
                PrologueGuard::UpvalueEq {
                    uv_idx,
                    expected_bits,
                } => {
                    if vm.jit_closure_uv_ptr.is_null() {
                        return false;
                    }
                    let uv_id = unsafe { *vm.jit_closure_uv_ptr.add(uv_idx as usize) };
                    let ok = matches!(
                        vm.heap.upvalues.get(uv_id as usize),
                        Some(&UpvalueState::Closed(v)) if v.bits() == expected_bits
                    );
                    if !ok {
                        return false;
                    }
                }
                PrologueGuard::ObjSlotEq {
                    obj_oid,
                    shape_id,
                    slot,
                    expected_bits,
                } => {
                    let Some(obj) = vm.heap.objects.get(obj_oid as usize) else {
                        return false;
                    };
                    if obj.shape != shape_id || (obj.flags & FLAG_GC_FREE) != 0 {
                        return false;
                    }
                    if vm.heap.get_slot(obj_oid, slot).bits() != expected_bits {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    #[inline(always)]
    pub fn lookup(&self, key_lo: u32, key_hi: u32) -> Option<ApexTraceFn> {
        self.lookup_entry(key_lo, key_hi).flatten()
    }

    /// Returns `None` if `(key_lo, key_hi)` is absent, `Some(Some(f))` for a compiled trace,
    /// or `Some(None)` for a negatively cached cold/unspecializable shape.
    #[inline(always)]
    pub fn lookup_entry(&self, key_lo: u32, key_hi: u32) -> Option<Option<ApexTraceFn>> {
        let n = (self.len as usize).min(DISPATCH_SLOTS);
        for i in 0..n {
            let e = unsafe { *self.entries.get_unchecked(i) };
            if e.key_lo == key_lo && e.key_hi == key_hi {
                return Some(e.func);
            }
        }
        None
    }

    #[inline(always)]
    pub fn has_compiled_entries(&self) -> bool {
        let n = (self.len as usize).min(DISPATCH_SLOTS);
        self.entries[..n].iter().any(|e| e.func.is_some())
    }

    /// Record a negative entry (`func: None`) for a shape that failed specialization on a table
    /// that already has live compiled traces, so future calls tail-call `fallback_jit` directly
    /// without re-invoking `specialize_chunk` or blacklisting other shapes.
    pub fn insert_negative(&mut self, key_lo: u32, key_hi: u32) {
        let n = (self.len as usize).min(DISPATCH_SLOTS);
        for i in 0..n {
            if self.entries[i].key_lo == key_lo && self.entries[i].key_hi == key_hi {
                return;
            }
        }
        if n < DISPATCH_SLOTS {
            self.entries[n] = DispatchEntry {
                key_lo,
                key_hi,
                func: None,
            };
            self.len = (n + 1) as u32;
        }
    }

    pub fn insert(&mut self, key_lo: u32, key_hi: u32, func: ApexTraceFn) {
        let n = (self.len as usize).min(DISPATCH_SLOTS);
        for i in 0..n {
            if self.entries[i].key_lo == key_lo && self.entries[i].key_hi == key_hi {
                self.entries[i].func = Some(func);
                return;
            }
        }
        if n < DISPATCH_SLOTS {
            self.entries[n] = DispatchEntry {
                key_lo,
                key_hi,
                func: Some(func),
            };
            self.len = (n + 1) as u32;
        } else {
            // Overwrite oldest slot (simple FIFO rotation for >16 shapes)
            self.entries.copy_within(1..DISPATCH_SLOTS, 0);
            self.entries[DISPATCH_SLOTS - 1] = DispatchEntry {
                key_lo,
                key_hi,
                func: Some(func),
            };
        }
    }
}

#[inline(always)]
pub fn is_json_prim_bits(bits: u64) -> bool {
    bits < TAG_OBJ && bits != Value::UNDEFINED.bits() && bits != Value::EMPTY.bits()
}

/// Returns `true` iff `bits` is a safe JSON primitive (`null | bool | int | finite non-`-0.0` f64 | string`).
#[inline(always)]
pub fn is_safe_json_prim_bits(bits: u64) -> bool {
    if bits >= TAG_OBJ || bits == Value::UNDEFINED.bits() || bits == Value::EMPTY.bits() {
        return false;
    }
    if bits < TAG_INT {
        // Raw IEEE-754 f64: reject NaN/±Infinity (exponent 0x7ff) and -0.0 (0x8000_0000_0000_0000).
        (bits & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000 && bits != 0x8000_0000_0000_0000
    } else {
        true
    }
}

#[inline(always)]
pub fn under_heap_pressure(vm: &Vm) -> bool {
    let lim = vm.heap.max_heap_bytes;
    lim != 0 && (vm.heap.oom_triggered || vm.heap.allocated_bytes.saturating_mul(2) >= lim)
}

/// Bulk-allocate a `Plain` object with exact `shape_id` and `count` NaN-boxed slots read from
/// `slots_ptr[0..count]`. Returns `Value::from_obj_id(oid).bits()`, or [`APEX_DEOPT_BITS`] if
/// the VM is under sandbox heap pressure.
pub unsafe extern "C" fn apex_materialize_obj(
    vm: *mut Vm,
    shape_id: u32,
    slots_ptr: *const u64,
    count: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return APEX_DEOPT_BITS;
    }
    let n = count as usize;
    let slice: &[Value] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(slots_ptr as *const Value, n) }
    };
    let oid = vm_ref.heap.alloc_literal_obj(shape_id, slice);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(oid).bits()
}

/// Bulk-allocate a dense `Array` from `elems_ptr[0..count]`.
pub unsafe extern "C" fn apex_materialize_array(
    vm: *mut Vm,
    elems_ptr: *const u64,
    count: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) {
        return APEX_DEOPT_BITS;
    }
    let n = count as usize;
    let slice: &[Value] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(elems_ptr as *const Value, n) }
    };
    let oid = vm_ref.heap.alloc_array_from_slice(slice);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(oid).bits()
}

/// Generic polymorphic N-argument (`argc: 1..=4`) Apex dispatch preserving real `this_bits`.
///
/// 1. Fast-paths `JsonPrim` / `SafeJsonPrim` identity when `uses_this == 0`.
/// 2. Checks recursion depth (`vm.jit_depth < vm.effective_max_call_depth`) and heap pressure.
/// 3. Computes `(key_lo, key_hi, EntryKey)` cleanly without key-space collisions across arities.
/// 4. On miss, compiles a specialized trace on the fly via `table.compile_miss` and caches it!
/// 5. Returns [`APEX_DEOPT_BITS`] if ineligible, under heap pressure, or depth exceeded.
pub unsafe extern "C" fn apex_dispatch_n(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if argc == 0 || argc > 4 || args_ptr.is_null() {
        return APEX_DEOPT_BITS;
    }
    let table = unsafe { &mut *table_ptr };
    let vm_ref = unsafe { &mut *vm };
    let arg0_bits = unsafe { *args_ptr };

    if table.uses_this == 0 {
        if table.is_prim_identity == PRIM_ID_JSON && is_json_prim_bits(arg0_bits) {
            return arg0_bits;
        }
        if table.is_prim_identity == PRIM_ID_SAFE_JSON
            && is_safe_json_prim_bits(arg0_bits)
            && table.prim_guards_hold(vm_ref)
        {
            return arg0_bits;
        }
    }

    if vm_ref.jit_depth >= vm_ref.effective_max_call_depth.min(128) || under_heap_pressure(vm_ref) {
        return APEX_DEOPT_BITS;
    }

    #[inline(always)]
    fn note_non_key_miss(table: &mut ShapeDispatchTable) -> u64 {
        if table.len == 0 && table.blacklisted == 0 {
            table.non_key_misses = table.non_key_misses.saturating_add(1);
            if table.non_key_misses >= 4 {
                table.blacklisted = 1;
            }
        }
        APEX_DEOPT_BITS
    }

    let Some(oid0) = Value::from_bits(arg0_bits).as_obj_id() else {
        return note_non_key_miss(table);
    };
    let obj0 = unsafe { *vm_ref.heap.objects.get_unchecked(oid0 as usize) };
    let obj0_clean_plain =
        obj0.kind == ObjKind::Plain && (obj0.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0;
    let obj0_clean_arr = obj0.kind == ObjKind::Array
        && (obj0.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
        && vm_ref.has_sparse_arrays == 0;

    let (key_lo, key_hi, entry_key) = if table.uses_this != 0 {
        let Some(this_oid) = Value::from_bits(this_bits).as_obj_id() else {
            return note_non_key_miss(table);
        };
        if this_oid >= PINNED_THIS_OID_LIMIT || !obj0_clean_plain {
            return note_non_key_miss(table);
        }
        (
            obj0.shape,
            this_oid | (argc << 28),
            EntryKey::ThisExactObjArg0PlainShape {
                this_oid,
                arg0_shape: obj0.shape,
                argc: argc as u8,
            },
        )
    } else if argc == 1 {
        if obj0_clean_plain {
            (obj0.shape, u32::MAX, EntryKey::Arg0PlainShape(obj0.shape))
        } else if obj0_clean_arr {
            (KEY_ARRAY_SENTINEL, u32::MAX, EntryKey::Arg0Array)
        } else {
            return note_non_key_miss(table);
        }
    } else if argc == 2 {
        let arg1_bits = unsafe { *args_ptr.add(1) };
        let arg1_clean_plain_shape = Value::from_bits(arg1_bits).as_obj_id().and_then(|o1| {
            let obj1 = unsafe { *vm_ref.heap.objects.get_unchecked(o1 as usize) };
            if obj1.kind == ObjKind::Plain
                && (obj1.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
            {
                Some(obj1.shape)
            } else {
                None
            }
        });
        if obj0_clean_plain && arg1_clean_plain_shape.is_some() && oid0 < PINNED_THIS_OID_LIMIT {
            let s1 = arg1_clean_plain_shape.unwrap();
            (
                s1,
                oid0,
                EntryKey::Arg0ExactObjArg1PlainShape {
                    arg0_oid: oid0,
                    arg1_shape: s1,
                },
            )
        } else if obj0_clean_plain {
            (
                obj0.shape,
                KEY_ARGC_N_BASE - 2,
                EntryKey::Arg0PlainShapeN {
                    shape: obj0.shape,
                    argc: 2,
                },
            )
        } else if obj0_clean_arr {
            (
                KEY_ARRAY_SENTINEL,
                KEY_ARGC_N_BASE - 2,
                EntryKey::Arg0ArrayN { argc: 2 },
            )
        } else {
            return note_non_key_miss(table);
        }
    } else {
        // argc == 3 || argc == 4
        if obj0_clean_plain {
            (
                obj0.shape,
                KEY_ARGC_N_BASE - argc,
                EntryKey::Arg0PlainShapeN {
                    shape: obj0.shape,
                    argc: argc as u8,
                },
            )
        } else if obj0_clean_arr {
            (
                KEY_ARRAY_SENTINEL,
                KEY_ARGC_N_BASE - argc,
                EntryKey::Arg0ArrayN { argc: argc as u8 },
            )
        } else {
            return note_non_key_miss(table);
        }
    };

    let func = match table.lookup_entry(key_lo, key_hi) {
        Some(Some(f)) => f,
        Some(None) => return APEX_DEOPT_BITS, // Negatively cached rejected shape -> fast fallback
        None if table.blacklisted == 0 => {
            // Avoid retrying the exact same failing key when the table still has 0 compiled traces!
            if table.len == 0
                && table.miss_failures > 0
                && table.last_rej_key_lo == key_lo
                && table.last_rej_key_hi == key_hi
            {
                table.blacklisted = 1;
                return APEX_DEOPT_BITS;
            }
            let Some(compile_fn) = table.compile_miss else {
                return APEX_DEOPT_BITS;
            };
            table.spec_attempts = table.spec_attempts.saturating_add(1);
            let args_slice = unsafe { std::slice::from_raw_parts(args_ptr, argc as usize) };
            match compile_fn(
                table.engine_ptr,
                vm_ref,
                table.chunk_idx,
                entry_key,
                this_bits,
                args_slice,
            ) {
                CompileMissOutcome::Compiled(f) => {
                    table.miss_failures = 0;
                    table.non_key_misses = 0;
                    table.last_rej_key_lo = u32::MAX;
                    table.last_rej_key_hi = u32::MAX;
                    table.insert(key_lo, key_hi, f);
                    f
                }
                CompileMissOutcome::PermanentReject => {
                    table.miss_failures = table.miss_failures.saturating_add(1);
                    if table.len == 0 {
                        table.blacklisted = 1;
                    } else {
                        table.insert_negative(key_lo, key_hi);
                        if table.miss_failures >= 16 {
                            table.blacklisted = 1;
                        }
                    }
                    return APEX_DEOPT_BITS;
                }
                CompileMissOutcome::TransientReject => {
                    table.miss_failures = table.miss_failures.saturating_add(1);
                    if table.len == 0 {
                        table.last_rej_key_lo = key_lo;
                        table.last_rej_key_hi = key_hi;
                        if table.miss_failures >= 3 {
                            table.blacklisted = 1;
                        }
                    } else {
                        table.insert_negative(key_lo, key_hi);
                        if table.miss_failures >= 16 {
                            table.blacklisted = 1;
                        }
                    }
                    return APEX_DEOPT_BITS;
                }
            }
        }
        None => return APEX_DEOPT_BITS,
    };

    vm_ref.jit_depth += 1;
    let res = unsafe { func(vm, table_ptr, this_bits, args_ptr, argc) };
    vm_ref.jit_depth -= 1;
    res
}

/// Polymorphic 1-argument Apex dispatch (`self(arg0)` or cross-chunk `target(arg0)`).
pub unsafe extern "C" fn apex_dispatch_1(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arg0_bits: u64,
) -> u64 {
    let args = [arg0_bits];
    unsafe { apex_dispatch_n(vm, table_ptr, Value::UNDEFINED.bits(), args.as_ptr(), 1) }
}

/// Polymorphic 2-argument Apex dispatch (`target(arg0, arg1)`).
pub unsafe extern "C" fn apex_dispatch_2(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arg0_bits: u64,
    arg1_bits: u64,
) -> u64 {
    let args = [arg0_bits, arg1_bits];
    unsafe { apex_dispatch_n(vm, table_ptr, Value::UNDEFINED.bits(), args.as_ptr(), 2) }
}

/// Fast dense `arr.map((v, i) => self(v, extra_args...))` helper invoked by
/// [`crate::ir::IrOp::MapDenseArraySelf`].
///
/// - `mode_and_argc`: low byte = `prim_mode` (`0` = none, `1` = `JsonPrim`, `2` = `SafeJsonPrim`),
///   byte 1 = `extra_argc` (`0..=3`, passed via `extra_args_ptr`).
/// - Zero closure allocation, zero `Array.prototype.map` call!
/// - Copies primitives inline with ZERO calls when `prim_mode != 0`.
/// - Dispatches non-primitives directly through [`apex_dispatch_n`] preserving `this_bits` & `extra_args`.
pub unsafe extern "C" fn apex_map_dense_array_self_n(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    this_bits: u64,
    arr_bits: u64,
    extra_args_ptr: *const u64,
    mode_and_argc: u32,
) -> u64 {
    let prim_mode = (mode_and_argc & 0xFF) as u8;
    let extra_argc = ((mode_and_argc >> 8) & 0xFF) as usize;
    if extra_argc > 3 || (extra_argc > 0 && extra_args_ptr.is_null()) {
        return APEX_DEOPT_BITS;
    }
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return APEX_DEOPT_BITS;
    };
    let vm_ref = unsafe { &mut *vm };
    if under_heap_pressure(vm_ref) || vm_ref.has_sparse_arrays != 0 {
        return APEX_DEOPT_BITS;
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array
        || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
        || !vm_ref.heap.array_sparse_lengths.is_empty()
    {
        return APEX_DEOPT_BITS;
    }
    let aid = obj.extra as usize;
    let len = unsafe { vm_ref.heap.array_headers.get_unchecked(aid).len };
    // Sandbox heap headroom guard: refuse the bulk-buffered fast path if staging `src` + `dst`
    // (`len * 16` bytes) would exceed the remaining `max_heap_bytes` budget!
    let lim = vm_ref.heap.max_heap_bytes;
    if lim != 0 {
        let est_bytes = len.saturating_mul(16);
        let headroom = lim.saturating_sub(vm_ref.heap.allocated_bytes);
        if est_bytes > headroom {
            return APEX_DEOPT_BITS;
        }
    }
    if len == 0 {
        let out_oid = vm_ref.heap.alloc_array_from_slice(&[]);
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        return Value::from_obj_id(out_oid).bits();
    }

    let mut call_buf = [0u64; 4];
    for k in 0..extra_argc {
        call_buf[1 + k] = unsafe { *extra_args_ptr.add(k) };
    }
    let total_argc = (1 + extra_argc) as u32;

    #[inline(always)]
    fn is_fast_prim(prim_mode: u8, b: u64) -> bool {
        match prim_mode {
            PRIM_ID_JSON => is_json_prim_bits(b),
            PRIM_ID_SAFE_JSON => is_safe_json_prim_bits(b),
            _ => false,
        }
    }

    // Stack-buffered fast path for common small arrays (`<= 32` elements, e.g. tags, badges, pairs).
    if len <= 32 {
        let mut src_buf = [0u64; 32];
        let mut dst_buf = [Value::UNDEFINED; 32];
        {
            let elems = unsafe { vm_ref.heap.arrays.get_unchecked(aid) };
            if elems.len() != len {
                return APEX_DEOPT_BITS;
            }
            for i in 0..len {
                let b = unsafe { elems.get_unchecked(i).bits() };
                if b == Value::EMPTY.bits() {
                    return APEX_DEOPT_BITS; // Hole -> fall back cleanly
                }
                src_buf[i] = b;
            }
        }
        for i in 0..len {
            let b = src_buf[i];
            if is_fast_prim(prim_mode, b) {
                dst_buf[i] = Value::from_bits(b);
            } else {
                call_buf[0] = b;
                let r = unsafe {
                    apex_dispatch_n(vm, table_ptr, this_bits, call_buf.as_ptr(), total_argc)
                };
                if r == APEX_DEOPT_BITS || r == JIT_EXCEPTION_BITS {
                    return r;
                }
                dst_buf[i] = Value::from_bits(r);
            }
        }
        let vm_mut = unsafe { &mut *vm };
        let out_oid = vm_mut.heap.alloc_array_from_slice(&dst_buf[..len]);
        vm_mut.objects_ptr = vm_mut.heap.objects.as_ptr();
        vm_mut.objects_len = vm_mut.heap.objects.len();
        vm_mut.array_headers_ptr = vm_mut.heap.array_headers.as_ptr();
        vm_mut.poll_jit_gc_request();
        if vm_mut.heap.oom_triggered && kodra_vm::jit_helpers::jit_check_interrupt(vm, 0) != 0 {
            return JIT_EXCEPTION_BITS;
        }
        return Value::from_obj_id(out_oid).bits();
    }

    // General heap-buffered path for large arrays (`> 32` elements, e.g. `rows.map(jsonToConvex)`!).
    let src_vals: Vec<u64> = {
        let elems = unsafe { vm_ref.heap.arrays.get_unchecked(aid) };
        if elems.len() != len {
            return APEX_DEOPT_BITS;
        }
        let mut v = Vec::with_capacity(len);
        for &e in elems {
            let b = e.bits();
            if b == Value::EMPTY.bits() {
                return APEX_DEOPT_BITS;
            }
            v.push(b);
        }
        v
    };
    let mut dst_vals = Vec::with_capacity(len);
    for (i, b) in src_vals.into_iter().enumerate() {
        if (i & 1023) == 1023 {
            let vm_chk = unsafe { &mut *vm };
            let word = unsafe {
                (*vm_chk.interrupt_word_ptr).load(std::sync::atomic::Ordering::Relaxed)
            };
            if word != 0 && kodra_vm::jit_helpers::jit_check_interrupt(vm, 1024) != 0 {
                return JIT_EXCEPTION_BITS;
            }
            if under_heap_pressure(vm_chk) {
                return APEX_DEOPT_BITS;
            }
        }
        if is_fast_prim(prim_mode, b) {
            dst_vals.push(Value::from_bits(b));
        } else {
            call_buf[0] = b;
            let r = unsafe {
                apex_dispatch_n(vm, table_ptr, this_bits, call_buf.as_ptr(), total_argc)
            };
            if r == APEX_DEOPT_BITS || r == JIT_EXCEPTION_BITS {
                return r;
            }
            dst_vals.push(Value::from_bits(r));
        }
    }
    let vm_mut = unsafe { &mut *vm };
    let out_oid = vm_mut.heap.alloc_array(dst_vals);
    vm_mut.objects_ptr = vm_mut.heap.objects.as_ptr();
    vm_mut.objects_len = vm_mut.heap.objects.len();
    vm_mut.array_headers_ptr = vm_mut.heap.array_headers.as_ptr();
    vm_mut.poll_jit_gc_request();
    if vm_mut.heap.oom_triggered && kodra_vm::jit_helpers::jit_check_interrupt(vm, 0) != 0 {
        return JIT_EXCEPTION_BITS;
    }
    Value::from_obj_id(out_oid).bits()
}

/// 1-arg wrapper for [`apex_map_dense_array_self_n`].
pub unsafe extern "C" fn apex_map_dense_array_self(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arr_bits: u64,
    prim_mode: u32,
) -> u64 {
    unsafe {
        apex_map_dense_array_self_n(
            vm,
            table_ptr,
            Value::UNDEFINED.bits(),
            arr_bits,
            std::ptr::null(),
            prim_mode & 0xFF,
        )
    }
}

/// Thin numeric helper for `f64` fallback in `GuardNumCmp` / `AddNum` / `SubNum` / `MulNum`.
/// Returns `1` if `lhs <op> rhs` is true, `0` if false or non-numeric.
pub extern "C" fn apex_num_cmp_f64(lhs_bits: u64, rhs_bits: u64, op_code: u32) -> u32 {
    if lhs_bits >= TAG_PRIM || rhs_bits >= TAG_PRIM {
        return 0;
    }
    let to_f64 = |b: u64| -> f64 {
        let v = Value::from_bits(b);
        if let Some(i) = v.as_int() {
            i as f64
        } else {
            f64::from_bits(b)
        }
    };
    let a = to_f64(lhs_bits);
    let b = to_f64(rhs_bits);
    let ok = match op_code {
        0 => a < b,
        1 => a <= b,
        2 => a > b,
        3 => a >= b,
        4 => a == b,
        5 => a != b,
        _ => false,
    };
    ok as u32
}

/// Thin numeric binary op (`0=Add, 1=Sub, 2=Mul`) for `f64`/overflow fallback.
/// Returns `APEX_DEOPT_BITS` if either operand is non-numeric.
pub extern "C" fn apex_num_binop_f64(lhs_bits: u64, rhs_bits: u64, op_code: u32) -> u64 {
    if lhs_bits >= TAG_PRIM || rhs_bits >= TAG_PRIM {
        return APEX_DEOPT_BITS;
    }
    let to_f64 = |b: u64| -> f64 {
        let v = Value::from_bits(b);
        if let Some(i) = v.as_int() {
            i as f64
        } else {
            f64::from_bits(b)
        }
    };
    let a = to_f64(lhs_bits);
    let b = to_f64(rhs_bits);
    let res = match op_code {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        _ => return APEX_DEOPT_BITS,
    };
    Value::from_number(res).bits()
}

/// Thin UTF-16 string length helper (fallback when a string is non-ASCII).
pub unsafe extern "C" fn apex_str_len(vm: *mut Vm, str_bits: u64) -> i32 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return -1;
    };
    let vm_ref = unsafe { &mut *vm };
    let js = &mut vm_ref.heap.strings[sid as usize];
    if js.is_ascii_fast() {
        js.len() as i32
    } else {
        kodra_ast::wtf16::utf16_len(vm_ref.heap.str_ref(sid)) as i32
    }
}

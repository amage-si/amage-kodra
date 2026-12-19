//! Thin C-ABI runtime helpers & polymorphic `ShapeDispatchTable` for `kodra-apex`.
//!
//! All helpers respect Kodra's strict GC, `max_heap_bytes`, and recursion-depth invariants:
//! - Never trigger GC while `vm.jit_depth > 0`.
//! - Bail out cleanly with [`APEX_DEOPT_BITS`] under high heap pressure or call-depth exhaustion.
//! - Sync `vm.objects_ptr`, `vm.objects_len`, `vm.array_headers_ptr`, `vm.overflow_headers_ptr`,
//!   and `vm.poll_jit_gc_request()` after any heap allocation.

use crate::ir::{EntryKey, APEX_DEOPT_BITS};
use kodra_vm::heap::{ObjKind, FLAG_ARGUMENTS, FLAG_HAS_OWN_META};
use kodra_vm::value::{TAG_OBJ, TAG_PRIM};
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

/// Sentinel `key_lo` identifying the dense-Array specialization slot (`EntryKey::Arg0Array`).
pub const KEY_ARRAY_SENTINEL: u32 = u32::MAX - 1;

/// Callback type invoked by [`apex_dispatch_1`] / [`apex_dispatch_2`] when an unseen shape
/// arrives at runtime, compiling a fresh specialized trace on the fly in ~40–80 µs.
pub type CompileMissFn = fn(
    engine_ptr: *mut std::ffi::c_void,
    vm: &mut Vm,
    chunk_idx: u32,
    key: EntryKey,
    this_bits: u64,
    args: &[u64],
) -> Option<ApexTraceFn>;

/// Pinned, `#[repr(C)]` polymorphic dispatch table owned per Apex-active JS chunk.
///
/// Accessed both from native x86-64 code (for fast inline lookup / self-recursion) and from
/// thin C-ABI helpers (`apex_dispatch_1`, `apex_dispatch_2`, `apex_map_dense_array_self`).
#[repr(C)]
pub struct ShapeDispatchTable {
    pub chunk_idx: u32,
    pub len: u32,
    /// `1` iff this chunk is proven pure-identity on all `JsonPrim` values.
    pub is_prim_identity: u8,
    /// `1` iff this chunk has been blacklisted after failing specialization too many times.
    pub blacklisted: u8,
    pub miss_failures: u16,
    /// Opaque pointer back to the owning `ApexEngine` for on-the-fly shape compilation.
    pub engine_ptr: *mut std::ffi::c_void,
    pub compile_miss: Option<CompileMissFn>,
    /// Fallback Baseline/Tier-2 `JitFn` pointer (if installed) for seamless zero-cost deopt.
    pub fallback_jit: Option<kodra_vm::JitFn>,
    pub entries: [DispatchEntry; DISPATCH_SLOTS],
}

impl ShapeDispatchTable {
    pub fn new(
        chunk_idx: u32,
        engine_ptr: *mut std::ffi::c_void,
        compile_miss: CompileMissFn,
    ) -> Self {
        Self {
            chunk_idx,
            len: 0,
            is_prim_identity: 0,
            blacklisted: 0,
            miss_failures: 0,
            engine_ptr,
            compile_miss: Some(compile_miss),
            fallback_jit: None,
            entries: [DispatchEntry::EMPTY; DISPATCH_SLOTS],
        }
    }

    #[inline(always)]
    pub fn lookup(&self, key_lo: u32, key_hi: u32) -> Option<ApexTraceFn> {
        let n = (self.len as usize).min(DISPATCH_SLOTS);
        for i in 0..n {
            let e = unsafe { *self.entries.get_unchecked(i) };
            if e.key_lo == key_lo && e.key_hi == key_hi {
                return e.func;
            }
        }
        None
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

/// Polymorphic 1-argument Apex dispatch (`self(arg0)` or cross-chunk `target(arg0)`).
///
/// 1. Fast-paths `JsonPrim` identity when `table.is_prim_identity != 0`.
/// 2. Checks recursion depth (`vm.jit_depth < vm.effective_max_call_depth`).
/// 3. Looks up `(shape_id | KEY_ARRAY_SENTINEL)` in `table.entries`.
/// 4. On miss, compiles a specialized trace on the fly via `table.compile_miss` and caches it!
/// 5. Returns [`APEX_DEOPT_BITS`] if ineligible, under heap pressure, or depth exceeded.
pub unsafe extern "C" fn apex_dispatch_1(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arg0_bits: u64,
) -> u64 {
    let table = unsafe { &mut *table_ptr };
    if table.is_prim_identity != 0 && is_json_prim_bits(arg0_bits) {
        return arg0_bits;
    }
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.jit_depth >= vm_ref.effective_max_call_depth.min(128) || under_heap_pressure(vm_ref) {
        return APEX_DEOPT_BITS;
    }
    let Some(oid) = Value::from_bits(arg0_bits).as_obj_id() else {
        return APEX_DEOPT_BITS;
    };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    let (key_lo, entry_key) = match obj.kind {
        ObjKind::Plain if (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0 => {
            (obj.shape, EntryKey::Arg0PlainShape(obj.shape))
        }
        ObjKind::Array
            if (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
                && vm_ref.has_sparse_arrays == 0 =>
        {
            (KEY_ARRAY_SENTINEL, EntryKey::Arg0Array)
        }
        _ => return APEX_DEOPT_BITS,
    };

    let func = if let Some(f) = table.lookup(key_lo, u32::MAX) {
        f
    } else if table.blacklisted == 0 {
        let Some(compile_fn) = table.compile_miss else {
            return APEX_DEOPT_BITS;
        };
        let args = [arg0_bits];
        match compile_fn(
            table.engine_ptr,
            vm_ref,
            table.chunk_idx,
            entry_key,
            Value::UNDEFINED.bits(),
            &args,
        ) {
            Some(f) => {
                table.insert(key_lo, u32::MAX, f);
                f
            }
            None => {
                table.miss_failures = table.miss_failures.saturating_add(1);
                if table.miss_failures >= 8 {
                    table.blacklisted = 1;
                }
                return APEX_DEOPT_BITS;
            }
        }
    } else {
        return APEX_DEOPT_BITS;
    };

    let args = [arg0_bits];
    vm_ref.jit_depth += 1;
    let res = unsafe { func(vm, table_ptr, Value::UNDEFINED.bits(), args.as_ptr(), 1) };
    vm_ref.jit_depth -= 1;
    res
}

/// Polymorphic 2-argument Apex dispatch (`target(arg0, arg1)`).
pub unsafe extern "C" fn apex_dispatch_2(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arg0_bits: u64,
    arg1_bits: u64,
) -> u64 {
    let table = unsafe { &mut *table_ptr };
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.jit_depth >= vm_ref.effective_max_call_depth.min(128) || under_heap_pressure(vm_ref) {
        return APEX_DEOPT_BITS;
    }
    let (Some(o0), Some(o1)) = (
        Value::from_bits(arg0_bits).as_obj_id(),
        Value::from_bits(arg1_bits).as_obj_id(),
    ) else {
        return APEX_DEOPT_BITS;
    };
    let obj0 = unsafe { *vm_ref.heap.objects.get_unchecked(o0 as usize) };
    let obj1 = unsafe { *vm_ref.heap.objects.get_unchecked(o1 as usize) };
    if obj0.kind != ObjKind::Plain
        || obj1.kind != ObjKind::Plain
        || (obj0.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
        || (obj1.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
    {
        return APEX_DEOPT_BITS;
    }
    let key_hi = o0;
    let key_lo = obj1.shape;
    let entry_key = EntryKey::Arg0ExactObjArg1PlainShape {
        arg0_oid: o0,
        arg1_shape: obj1.shape,
    };

    let func = if let Some(f) = table.lookup(key_lo, key_hi) {
        f
    } else if table.blacklisted == 0 {
        let Some(compile_fn) = table.compile_miss else {
            return APEX_DEOPT_BITS;
        };
        let args = [arg0_bits, arg1_bits];
        match compile_fn(
            table.engine_ptr,
            vm_ref,
            table.chunk_idx,
            entry_key,
            Value::UNDEFINED.bits(),
            &args,
        ) {
            Some(f) => {
                table.insert(key_lo, key_hi, f);
                f
            }
            None => {
                table.miss_failures = table.miss_failures.saturating_add(1);
                if table.miss_failures >= 8 {
                    table.blacklisted = 1;
                }
                return APEX_DEOPT_BITS;
            }
        }
    } else {
        return APEX_DEOPT_BITS;
    };

    let args = [arg0_bits, arg1_bits];
    vm_ref.jit_depth += 1;
    let res = unsafe { func(vm, table_ptr, Value::UNDEFINED.bits(), args.as_ptr(), 2) };
    vm_ref.jit_depth -= 1;
    res
}

/// Fast dense `arr.map(v => self(v))` helper invoked by [`crate::ir::IrOp::MapDenseArraySelf`].
///
/// - Zero closure allocation!
/// - Zero `Array.prototype.map` call!
/// - When `prim_identity != 0`, primitive elements (`null | bool | int | f64 | string`) copy
///   directly in a tight loop without calling [`apex_dispatch_1`].
/// - Non-primitive elements dispatch directly through [`apex_dispatch_1`] (which hits compiled
///   shape-specialized traces for nested objects & arrays!).
/// - Returns [`APEX_DEOPT_BITS`] on holes, sparse arrays, heap pressure, or inner deopt.
pub unsafe extern "C" fn apex_map_dense_array_self(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    arr_bits: u64,
    prim_identity: u32,
) -> u64 {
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
    if len == 0 {
        let out_oid = vm_ref.heap.alloc_array_from_slice(&[]);
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        return Value::from_obj_id(out_oid).bits();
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
        let fast_prim = prim_identity != 0;
        for i in 0..len {
            let b = src_buf[i];
            if fast_prim && is_json_prim_bits(b) {
                dst_buf[i] = Value::from_bits(b);
            } else {
                let r = unsafe { apex_dispatch_1(vm, table_ptr, b) };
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
    let fast_prim = prim_identity != 0;
    for b in src_vals {
        if fast_prim && is_json_prim_bits(b) {
            dst_vals.push(Value::from_bits(b));
        } else {
            let r = unsafe { apex_dispatch_1(vm, table_ptr, b) };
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
    Value::from_obj_id(out_oid).bits()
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
        vm_ref.heap.str_ref(sid).encode_utf16().count() as i32
    }
}

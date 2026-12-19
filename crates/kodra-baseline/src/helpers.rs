//! `extern "C"` runtime helpers owned by `kodra-baseline`.
//!
//! Uses only public APIs of `kodra-vm` and follows Kodra's JIT exception ABI:
//! returns `Value::bits()` (or `0` for void ops) on success, or `JIT_EXCEPTION_BITS`
//! after storing the thrown `Value` in `vm.pending_exception_bits` and syncing JIT pointers.

use kodra_ast::{atoms, Atom};
use kodra_vm::heap::{ObjKind, UpvalueState, NO_OVERFLOW};
use kodra_vm::jit_fastpaths::{
    jit_array_is_array_fast, jit_array_pop_fast, jit_array_push1_fast, jit_map_get_fast,
    jit_object_keys_fast, jit_reflect_own_keys_fast, jit_regexp_exec_fast, jit_regexp_test_fast,
    jit_set_has_fast, jit_str_char_code_at_method_fast, jit_str_index_of_from_fast,
    jit_str_slice2_fast, jit_str_starts_with_pos_fast,
};
use kodra_vm::{
    jit_helpers, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, JIT_EXCEPTION_BITS, PROP_STUB_MISSING,
};

const INVALID_OBJ: u32 = u32::MAX;

/// Mask of `JsObject.flags` bits that disqualify an object from direct in-place `SetProp` IC writes.
pub const SET_PROP_FORBIDDEN_FLAGS: u8 =
    FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS | FLAG_HAS_OWN_META;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `SetProp` IC.
pub const SET_PROP_KIND_FLAGS_MASK: u32 = ((SET_PROP_FORBIDDEN_FLAGS as u32) << 8) | 0x00FF;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `GetProp` IC.
pub const GET_PROP_KIND_FLAGS_MASK: u32 = ((FLAG_HAS_OWN_META as u32) << 8) | 0x00FF;

/// `CallIcCell.flags0` / `flags1` dispatch tags:
/// - `0`: strict/arrow/safe-sloppy JS closure (any `this` ok -> falls straight through!)
/// - `1`: sloppy JS closure requiring `TAG_OBJ` `this` (`SF == 0` after `test edx, edx`)
/// - `0x8000_0000`: uniform direct native built-in fast path (`SF == 1` after `test edx, edx` -> branchless call!)
pub const CALL_IC_FLAG_JS_SAFE_THIS: u32 = 0;
pub const CALL_IC_FLAG_JS_SLOPPY_OBJ_THIS: u32 = 1;
pub const CALL_IC_FLAG_NATIVE: u32 = 0x8000_0000;

/// 2-way GC-sound inline cache cell for `Op::Call` & `Op::CallThis` (exact 64-byte L1 cache line).
///
/// Caches `(callee_bits, target_ptr, chunk_idx, flags)` guarded by `vm.heap.total_gc_runs == gc_gen`.
/// - For JS closures (`flags <= 1`): `target_ptr` holds `ClosureHeader.uv_ptr` and `chunk_idx` holds
///   `ClosureHeader.chunk_idx`. The JIT ALWAYS reloads `vm.jit_entries_ptr[chunk_idx]` live on every
///   hit so live Tier-1 -> Tier-2 upgrades are picked up on the very next call with zero stale pointers.
/// - For direct native built-ins (`flags == CALL_IC_FLAG_NATIVE`): `target_ptr` holds the uniform
///   C-ABI fast-path helper pointer and `chunk_idx == u32::MAX`.
/// - Once `miss_count` reaches 6 in the same GC gen, the site latches megamorphic (`gc_gen = u64::MAX`,
///   `mega = 1`): future calls take 1 perfectly predicted branch straight to direct closure dispatch
///   with zero Way-0/Way-1 mispredictions and zero cell writes!
#[derive(Clone, Copy)]
#[repr(C)]
pub struct CallIcCell {
    pub gc_gen: u64,
    pub callee0: u64,
    pub target0: u64,
    pub chunk0: u32,
    pub flags0: u32,
    pub callee1: u64,
    pub target1: u64,
    pub chunk1: u32,
    pub flags1: u32,
    pub fb_count: u8,
    pub mega: u8,
    pub _pad: [u8; 2],
    pub miss_count: u32,
}

const _: () = assert!(std::mem::size_of::<CallIcCell>() == 64);
const _: () = assert!(std::mem::offset_of!(CallIcCell, gc_gen) == 0);
const _: () = assert!(std::mem::offset_of!(CallIcCell, callee0) == 8);
const _: () = assert!(std::mem::offset_of!(CallIcCell, target0) == 16);
const _: () = assert!(std::mem::offset_of!(CallIcCell, chunk0) == 24);
const _: () = assert!(std::mem::offset_of!(CallIcCell, flags0) == 28);
const _: () = assert!(std::mem::offset_of!(CallIcCell, callee1) == 32);
const _: () = assert!(std::mem::offset_of!(CallIcCell, target1) == 40);
const _: () = assert!(std::mem::offset_of!(CallIcCell, chunk1) == 48);
const _: () = assert!(std::mem::offset_of!(CallIcCell, flags1) == 52);
const _: () = assert!(std::mem::offset_of!(CallIcCell, fb_count) == 56);
const _: () = assert!(std::mem::offset_of!(CallIcCell, mega) == 57);
const _: () = assert!(std::mem::offset_of!(CallIcCell, miss_count) == 60);

impl CallIcCell {
    pub const EMPTY: Self = Self {
        gc_gen: u64::MAX,
        callee0: Value::EMPTY.bits(),
        target0: 0,
        chunk0: u32::MAX,
        flags0: 0,
        callee1: Value::EMPTY.bits(),
        target1: 0,
        chunk1: u32::MAX,
        flags1: 0,
        fb_count: 0,
        mega: 0,
        _pad: [0; 2],
        miss_count: 0,
    };

    #[inline(always)]
    fn insert_mru(&mut self, gc_gen: u64, callee: u64, target: u64, chunk: u32, flags: u32) {
        if self.gc_gen != gc_gen {
            self.gc_gen = gc_gen;
            self.miss_count = 1;
            self.callee1 = Value::EMPTY.bits();
            self.target1 = 0;
            self.chunk1 = u32::MAX;
            self.flags1 = 0;
        } else if self.callee0 != callee {
            self.miss_count = self.miss_count.saturating_add(1);
            self.callee1 = self.callee0;
            self.target1 = self.target0;
            self.chunk1 = self.chunk0;
            self.flags1 = self.flags0;
        }
        self.callee0 = callee;
        self.target0 = target;
        self.chunk0 = chunk;
        self.flags0 = flags;
    }
}

/// Uniform `(vm, _this, arg0)` wrappers so `Array.isArray(x)`, `Object.keys(x)`, and
/// `Reflect.ownKeys(x)` share the exact same branchless SysV calling convention as all other
/// `CallThis` 1-arg native built-ins (`rdi=vm, rsi=this, rdx=arg0, rcx=EMPTY`).
extern "C" fn baseline_array_is_array_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_array_is_array_fast(vm, arg0)
}

extern "C" fn baseline_object_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_object_keys_fast(vm, arg0)
}

extern "C" fn baseline_reflect_own_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_reflect_own_keys_fast(vm, arg0)
}

/// Cold-path resolver for direct native built-in calls (`ObjKind::NativeFn`) in `CallIcCell`.
/// Runs ONCE per monomorphic built-in call site per GC (never allocates, never throws, never moves
/// `objects_ptr`). JS closures NEVER call this helper — they resolve & fill `CallIcCell` 100% inline!
///
/// `packed_meta = (is_method << 8) | (argc & 0xFF)`.
/// Returns `1` iff Way 0 of `*cell_ptr` was populated with a direct native built-in fast path.
#[cold]
pub extern "C" fn baseline_call_ic_resolve_native(
    vm: *const Vm,
    cell_ptr: *mut CallIcCell,
    callee_bits: u64,
    packed_meta: u32,
) -> u32 {
    let cell = unsafe { &mut *cell_ptr };
    if cell.mega != 0 {
        return 0;
    }
    let Some(oid) = Value::from_bits(callee_bits).as_obj_id() else {
        return 0;
    };
    let vm_ref = unsafe { &*vm };
    let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if hdr.kind != ObjKind::NativeFn {
        return 0;
    }
    let is_method = (packed_meta >> 8) != 0;
    let argc = (packed_meta & 0xFF) as u8;
    let hit: Option<usize> = if is_method {
        match argc {
            0 => {
                if oid == vm_ref.orig_array_pop_oid {
                    Some(jit_array_pop_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_char_code_at_oid {
                    Some(jit_str_char_code_at_method_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_slice_oid {
                    Some(jit_str_slice2_fast as *const () as usize)
                } else {
                    None
                }
            }
            1 => {
                if oid == vm_ref.orig_array_push_oid {
                    Some(jit_array_push1_fast as *const () as usize)
                } else if oid == vm_ref.orig_regexp_test_oid {
                    Some(jit_regexp_test_fast as *const () as usize)
                } else if oid == vm_ref.orig_regexp_exec_oid {
                    Some(jit_regexp_exec_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_char_code_at_oid {
                    Some(jit_str_char_code_at_method_fast as *const () as usize)
                } else if oid == vm_ref.orig_map_get_oid {
                    Some(jit_map_get_fast as *const () as usize)
                } else if oid == vm_ref.orig_set_has_oid {
                    Some(jit_set_has_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_slice_oid {
                    Some(jit_str_slice2_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_index_of_oid {
                    Some(jit_str_index_of_from_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_starts_with_oid {
                    Some(jit_str_starts_with_pos_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_is_array_oid {
                    Some(baseline_array_is_array_method as *const () as usize)
                } else if oid == vm_ref.orig_object_keys_oid {
                    Some(baseline_object_keys_method as *const () as usize)
                } else if oid == vm_ref.orig_reflect_own_keys_oid {
                    Some(baseline_reflect_own_keys_method as *const () as usize)
                } else {
                    None
                }
            }
            2 => {
                if oid == vm_ref.orig_str_slice_oid {
                    Some(jit_str_slice2_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_index_of_oid {
                    Some(jit_str_index_of_from_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_starts_with_oid {
                    Some(jit_str_starts_with_pos_fast as *const () as usize)
                } else {
                    None
                }
            }
            _ => None,
        }
    } else if argc == 1 {
        if oid == vm_ref.orig_array_is_array_oid {
            Some(jit_array_is_array_fast as *const () as usize)
        } else if oid == vm_ref.orig_object_keys_oid {
            Some(jit_object_keys_fast as *const () as usize)
        } else if oid == vm_ref.orig_reflect_own_keys_oid {
            Some(jit_reflect_own_keys_fast as *const () as usize)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(fn_addr) = hit {
        cell.insert_mru(
            vm_ref.heap.total_gc_runs as u64,
            callee_bits,
            fn_addr as u64,
            u32::MAX,
            CALL_IC_FLAG_NATIVE,
        );
        return 1;
    }
    0
}

/// Fast `Op::CreateClosure` for arrow/method closures with 0 upvalues and default `.length`:
/// skips `init_closure_proto` (proven no-op at compile time) and updates only the 3 affected VM
/// arena pointers (`objects_ptr`, `objects_len`, `closure_headers_ptr`).
pub extern "C" fn baseline_create_closure_arrow_no_uv(vm: *mut Vm, target_chunk: u32) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let oid = vm_ref.heap.alloc_closure(target_chunk, Vec::new());
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(oid).bits()
}

/// 4-way runtime inline cache cell for `Op::GetProp` (supports inline own, overflow own, & prototype).
/// Fits in a single 64-byte L1 cache line (56 bytes) with a shared `epoch` for prototype ways!
///
/// Encoding of `offs[w]`:
/// - `bit 31 == 0 && bit 30 == 0`: inline own slot byte offset (`16..=56`).
/// - `bit 31 == 1`: overflow own slot byte offset = `off & 0x7FFF_FFFF`.
/// - `bit 30 == 1`: prototype property lookup (`slot = off & 0x3FFF_FFFF`, guarded by `vm.proto_epoch == epoch`).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PropIcCell {
    pub shapes: [u32; 4],
    pub offs: [u32; 4],
    pub proto_oids: [u32; 4],
    pub epoch: u64,
}

const _: () = assert!(std::mem::size_of::<PropIcCell>() == 56);
const _: () = assert!(std::mem::offset_of!(PropIcCell, shapes) == 0);
const _: () = assert!(std::mem::offset_of!(PropIcCell, offs) == 16);
const _: () = assert!(std::mem::offset_of!(PropIcCell, proto_oids) == 32);
const _: () = assert!(std::mem::offset_of!(PropIcCell, epoch) == 48);

impl PropIcCell {
    pub const EMPTY: Self = Self {
        shapes: [u32::MAX; 4],
        offs: [0; 4],
        proto_oids: [u32::MAX; 4],
        epoch: 0,
    };

    #[inline(always)]
    fn insert_mru(&mut self, shape: u32, off: u32, proto_oid: u32, epoch: u64) {
        if (off & 0x4000_0000) != 0 && self.epoch != epoch {
            // Prototype epoch bumped: invalidate any stale prototype entries before updating `self.epoch`.
            for i in 0..4 {
                if (self.offs[i] & 0x4000_0000) != 0 {
                    self.shapes[i] = u32::MAX;
                    self.offs[i] = 0;
                    self.proto_oids[i] = u32::MAX;
                }
            }
            self.epoch = epoch;
        }
        let pos = if self.shapes[0] == shape {
            0
        } else if self.shapes[1] == shape {
            1
        } else if self.shapes[2] == shape {
            2
        } else {
            3
        };
        for i in (1..=pos).rev() {
            self.shapes[i] = self.shapes[i - 1];
            self.offs[i] = self.offs[i - 1];
            self.proto_oids[i] = self.proto_oids[i - 1];
        }
        self.shapes[0] = shape;
        self.offs[0] = off;
        self.proto_oids[0] = proto_oid;
    }
}

/// 2-way runtime inline cache cell for `Op::SetProp` (supports in-place inline/overflow overwrite
/// AND inline shape transitions `shape -> new_shape` guarded by `vm.proto_epoch`).
///
/// Encoding of `off0` / `off1`:
/// - `bit 31 == 0 && bit 30 == 0`: inline own overwrite byte offset (`16..=56`).
/// - `bit 31 == 1`: overflow own overwrite byte offset = `off & 0x7FFF_FFFF`.
/// - `bit 30 == 1`: inline own shape transition (`byte_off = off & 0x3FFF_FFFF`,
///   `obj.shape = new_shape`, guarded by `vm.proto_epoch == epoch`).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct SetPropIcCell {
    pub shape0: u32,
    pub new_shape0: u32,
    pub off0: u32,
    pub shape1: u32,
    pub new_shape1: u32,
    pub off1: u32,
    pub epoch0: u64,
    pub epoch1: u64,
}

const _: () = assert!(std::mem::size_of::<SetPropIcCell>() == 40);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, shape0) == 0);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, new_shape0) == 4);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, off0) == 8);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, shape1) == 12);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, new_shape1) == 16);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, off1) == 20);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, epoch0) == 24);
const _: () = assert!(std::mem::offset_of!(SetPropIcCell, epoch1) == 32);

impl SetPropIcCell {
    pub const EMPTY: Self = Self {
        shape0: u32::MAX,
        new_shape0: u32::MAX,
        off0: 0,
        shape1: u32::MAX,
        new_shape1: u32::MAX,
        off1: 0,
        epoch0: 0,
        epoch1: 0,
    };

    #[inline(always)]
    fn insert_mru(&mut self, shape: u32, new_shape: u32, off: u32, epoch: u64) {
        if self.shape0 == shape {
            self.new_shape0 = new_shape;
            self.off0 = off;
            self.epoch0 = epoch;
        } else {
            self.shape1 = self.shape0;
            self.new_shape1 = self.new_shape0;
            self.off1 = self.off0;
            self.epoch1 = self.epoch0;
            self.shape0 = shape;
            self.new_shape0 = new_shape;
            self.off0 = off;
            self.epoch0 = epoch;
        }
    }
}

/// GC-sound per-site string constant cache cell (`vm.heap.total_gc_runs == gc_gen`).
#[repr(C)]
pub struct StrConstCell {
    pub val_bits: u64,
    pub gc_gen: u64,
}

const _: () = assert!(std::mem::size_of::<StrConstCell>() == 16);
const _: () = assert!(std::mem::offset_of!(StrConstCell, val_bits) == 0);
const _: () = assert!(std::mem::offset_of!(StrConstCell, gc_gen) == 8);

impl StrConstCell {
    pub const EMPTY: Self = Self {
        val_bits: 0,
        gc_gen: u64::MAX,
    };
}

/// Entry in a 3-way GC-sound plain-object string-key `GetElem` inline cache.
///
/// Encoding of `byte_off`:
/// - `bit 31 == 0`: inline own slot byte offset (`16..=56`).
/// - `bit 31 == 1`: overflow own slot byte offset = `byte_off & 0x7FFF_FFFF`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StrElemIcEntry {
    pub shape_id: u32,
    pub str_id: u32,
    pub byte_off: u32,
    pub _pad: u32,
}

/// 3-way GC-sound runtime `(shape_id, str_id, gc_gen) -> byte_off` IC cell for `GetElem`
/// (supports both inline own slots `< INLINE_SLOTS` and overflow own slots `>= INLINE_SLOTS`).
#[repr(C)]
pub struct StrElemIcCell {
    pub gc_gen: u64,
    pub entries: [StrElemIcEntry; 3],
}

const _: () = assert!(std::mem::size_of::<StrElemIcEntry>() == 16);
const _: () = assert!(std::mem::size_of::<StrElemIcCell>() == 56);
const _: () = assert!(std::mem::offset_of!(StrElemIcCell, gc_gen) == 0);
const _: () = assert!(std::mem::offset_of!(StrElemIcCell, entries) == 8);

impl StrElemIcCell {
    pub const EMPTY_ENTRY: StrElemIcEntry = StrElemIcEntry {
        shape_id: u32::MAX,
        str_id: u32::MAX,
        byte_off: 0,
        _pad: 0,
    };

    pub const EMPTY: Self = Self {
        gc_gen: u64::MAX,
        entries: [Self::EMPTY_ENTRY; 3],
    };
}

/// Entry in a 3-way GC-sound plain-object string-key `SetElem` inline cache.
///
/// Encoding of `byte_off`:
/// - `bit 30 == 0`: existing writable own inline slot byte offset (`16..=56`).
/// - `bit 30 == 1`: inline own shape transition (`byte_off = off & 0x3FFF_FFFF`, `obj.shape = new_shape`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SetStrElemIcEntry {
    pub shape_id: u32,
    pub str_id: u32,
    pub byte_off: u32,
    pub new_shape: u32,
}

/// 3-way GC- and proto-epoch-sound runtime `(shape_id, str_id, ic_valid_epoch)` IC cell for `SetElem`.
#[repr(C)]
pub struct SetStrElemIcCell {
    pub valid_epoch: u64,
    pub entries: [SetStrElemIcEntry; 3],
}

const _: () = assert!(std::mem::size_of::<SetStrElemIcEntry>() == 16);
const _: () = assert!(std::mem::size_of::<SetStrElemIcCell>() == 56);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcCell, valid_epoch) == 0);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcCell, entries) == 8);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, shape_id) == 0);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, str_id) == 4);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, byte_off) == 8);
const _: () = assert!(std::mem::offset_of!(SetStrElemIcEntry, new_shape) == 12);

impl SetStrElemIcCell {
    pub const EMPTY_ENTRY: SetStrElemIcEntry = SetStrElemIcEntry {
        shape_id: u32::MAX,
        str_id: u32::MAX,
        byte_off: 0,
        new_shape: u32::MAX,
    };

    pub const EMPTY: Self = Self {
        valid_epoch: u64::MAX,
        entries: [Self::EMPTY_ENTRY; 3],
    };

    #[inline(always)]
    fn insert_mru(
        &mut self,
        valid_epoch: u64,
        shape_id: u32,
        str_id: u32,
        byte_off: u32,
        new_shape: u32,
    ) {
        if self.valid_epoch != valid_epoch {
            self.entries = [Self::EMPTY_ENTRY; 3];
            self.valid_epoch = valid_epoch;
        }
        let pos = if self.entries[0].shape_id == shape_id && self.entries[0].str_id == str_id {
            0
        } else if self.entries[1].shape_id == shape_id && self.entries[1].str_id == str_id {
            1
        } else {
            2
        };
        for i in (1..=pos).rev() {
            self.entries[i] = self.entries[i - 1];
        }
        self.entries[0] = SetStrElemIcEntry {
            shape_id,
            str_id,
            byte_off,
            new_shape,
        };
    }
}

/// Monomorphic runtime shape cache cell for inline `Op::NewObjectLiteral` (`count <= INLINE_SLOTS`).
#[repr(C)]
pub struct ObjLitIcCell {
    pub shape: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<ObjLitIcCell>() == 8);
const _: () = assert!(std::mem::offset_of!(ObjLitIcCell, shape) == 0);

impl ObjLitIcCell {
    #[inline(always)]
    pub const fn new(shape: u32) -> Self {
        Self { shape, _pad: 0 }
    }
}

#[inline(always)]
fn fail(vm: &mut Vm, err: Value) -> u64 {
    vm.pending_exception_bits = err.bits();
    JIT_EXCEPTION_BITS
}

#[inline]
fn resolve_proto_slot_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u16)> {
    let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let pobj = vm_ref.heap.objects.get(cur as usize)?;
        if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
            return None;
        }
        if (pobj.flags & FLAG_IS_PROTO) == 0 {
            return None;
        }
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom)) {
            return None;
        }
        if let Some(slot) = vm_ref.heap.shapes.get(pobj.shape).lookup(atom) {
            return Some((cur, slot));
        }
        cur = vm_ref.heap.shapes.get(pobj.shape).proto;
        depth += 1;
    }
    None
}

#[inline]
fn proto_chain_clean_for_transition(vm_ref: &Vm, shape_id: u32, atom: Atom) -> bool {
    let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let Some(pobj) = vm_ref.heap.objects.get(cur as usize) else {
            return false;
        };
        if matches!(
            pobj.kind,
            ObjKind::Proxy | ObjKind::ModuleNamespace | ObjKind::TypedArray
        ) {
            return false;
        }
        if (pobj.flags & FLAG_IS_PROTO) == 0 {
            return false;
        }
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom)) {
            return false;
        }
        if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
            return false;
        }
        cur = vm_ref.heap.shapes.get(pobj.shape).proto;
        depth += 1;
    }
    depth < 64
}

/// Slow-path `GetProp` that populates a 4-way MRU `PropIcCell` (inline own, overflow own, or prototype)
/// AND records into the VM-wide `PropStubCache` for megamorphic sites.
pub extern "C" fn baseline_get_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut PropIcCell,
) -> u64 {
    let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if (hdr.kind as u8) < (ObjKind::Proxy as u8)
            && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            let chunk_idx = (site >> 32) as usize;
            let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
            let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
            if !vm_ref.heap.accessors.is_empty()
                && vm_ref.heap.accessors.contains_key(&(oid, atom))
            {
                return res;
            }
            let cell = unsafe { &mut *cell_ptr };
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                if !is_special || hdr.kind == ObjKind::Plain {
                    let enc = if (slot as usize) < INLINE_SLOTS {
                        16u32 + (slot as u32) * 8
                    } else {
                        0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                    };
                    cell.insert_mru(hdr.shape, enc, u32::MAX, 0);
                    vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                }
            } else if !is_special {
                if let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm_ref, hdr.shape, atom) {
                    let enc = 0x4000_0000 | (slot as u32);
                    let epoch = vm_ref.proto_epoch;
                    cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                    vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                } else if res == Value::UNDEFINED.bits()
                    && !vm_ref.interner.resolve(atom).starts_with("__kodra_priv_")
                    && vm_ref.proto_chain_is_clean_missing(oid, atom)
                {
                    let epoch = vm_ref.proto_epoch;
                    cell.insert_mru(hdr.shape, 0x4000_0000, PROP_STUB_MISSING, epoch);
                    if vm_ref.missing_stub_enabled {
                        vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
                    }
                }
            }
        }
    }
    res
}

/// Slow-path `SetProp` that populates a 2-way MRU `SetPropIcCell` for BOTH in-place writable own
/// properties (inline & overflow) AND inline shape transitions (`old_shape -> new_shape`).
pub extern "C" fn baseline_set_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut SetPropIcCell,
) -> u64 {
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj).as_obj_id().and_then(|oid| {
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                .then_some((oid, hdr.shape))
        })
    };
    let res = jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    let Some((oid, old_shape)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if hdr.kind != ObjKind::Plain || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0 {
        return res;
    }
    let chunk_idx = (site >> 32) as usize;
    let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let cell = unsafe { &mut *cell_ptr };
    if hdr.shape == old_shape {
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            let enc = if (slot as usize) < INLINE_SLOTS {
                16u32 + (slot as u32) * 8
            } else {
                0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
            };
            cell.insert_mru(old_shape, old_shape, enc, 0);
        }
    } else {
        let old_sh = vm_ref.heap.shapes.get(old_shape);
        let new_sh = vm_ref.heap.shapes.get(hdr.shape);
        if old_sh.proto == new_sh.proto
            && old_sh.lookup(atom).is_none()
            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        {
            if let Some(slot) = new_sh.lookup(atom) {
                if (slot as usize) < INLINE_SLOTS
                    && (slot as usize) == old_sh.prop_order.len()
                    && hdr.slot_len == (slot as u16) + 1
                    && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                {
                    let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                    cell.insert_mru(old_shape, hdr.shape, enc, vm_ref.proto_epoch);
                }
            }
        }
    }
    res
}

/// GC-sound string constant loader backed by `vm.const_cache` (does not touch `objects_ptr`).
pub extern "C" fn baseline_load_str_const_cached(
    vm: *mut Vm,
    chunk_idx: u32,
    const_idx: u32,
    cell_ptr: *mut StrConstCell,
) -> u64 {
    let bits = jit_helpers::jit_load_const(vm, chunk_idx, const_idx);
    let vm_ref = unsafe { &*vm };
    let cell = unsafe { &mut *cell_ptr };
    cell.val_bits = bits;
    cell.gc_gen = vm_ref.heap.total_gc_runs as u64;
    bits
}

/// GC-sound 3-way plain-object string-key `GetElem` IC fill helper.
/// Returns `Value::EMPTY.bits()` on non-own/non-plain/accessor so caller falls back to `jit_get_elem`.
/// Never allocates, never throws, never reallocates `objects_ptr`.
pub extern "C" fn baseline_get_str_elem_fill_ic(
    vm: *const Vm,
    obj_bits: u64,
    key_bits: u64,
    cell_ptr: *mut StrElemIcCell,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if hdr.kind != ObjKind::Plain
        || (hdr.flags & FLAG_HAS_OWN_META) != 0
        || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
    {
        return Value::EMPTY.bits();
    }
    let s = vm_ref.heap.str_ref(sid);
    let Some(atom) = vm_ref.interner.lookup(s) else {
        return Value::EMPTY.bits();
    };
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return Value::EMPTY.bits();
    }
    let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) else {
        return Value::EMPTY.bits();
    };
    if (slot as usize) < INLINE_SLOTS {
        let cell = unsafe { &mut *cell_ptr };
        let cur_gc = vm_ref.heap.total_gc_runs as u64;
        if cell.gc_gen != cur_gc {
            cell.entries = [StrElemIcCell::EMPTY_ENTRY; 3];
            cell.gc_gen = cur_gc;
        }
        cell.entries[2] = cell.entries[1];
        cell.entries[1] = cell.entries[0];
        cell.entries[0] = StrElemIcEntry {
            shape_id: hdr.shape,
            str_id: sid,
            byte_off: 16u32 + (slot as u32) * 8,
            _pad: 0,
        };
        return hdr.inline_slots[slot as usize].bits();
    }
    let ov_idx = (slot as usize) - INLINE_SLOTS;
    if hdr.overflow != NO_OVERFLOW {
        if let Some(ov) = vm_ref.heap.overflow_slots.get(hdr.overflow as usize) {
            if let Some(&v) = ov.get(ov_idx) {
                let cell = unsafe { &mut *cell_ptr };
                let cur_gc = vm_ref.heap.total_gc_runs as u64;
                if cell.gc_gen != cur_gc {
                    cell.entries = [StrElemIcCell::EMPTY_ENTRY; 3];
                    cell.gc_gen = cur_gc;
                }
                cell.entries[2] = cell.entries[1];
                cell.entries[1] = cell.entries[0];
                cell.entries[0] = StrElemIcEntry {
                    shape_id: hdr.shape,
                    str_id: sid,
                    byte_off: 0x8000_0000 | ((ov_idx as u32) * 8),
                    _pad: 0,
                };
                return v.bits();
            }
        }
    }
    Value::EMPTY.bits()
}

/// Slow-path `SetElem` for plain objects indexed by a string key, populating a 3-way GC- and
/// proto-epoch-sound `SetStrElemIcCell` for writable own inline slots AND inline shape transitions.
pub extern "C" fn baseline_set_str_elem_fill_ic(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
    cell_ptr: *mut SetStrElemIcCell,
) -> u64 {
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
            let sid = Value::from_bits(key_bits).as_str_id()?;
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == ObjKind::Plain
                && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0
                && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor)
                .then_some((oid, hdr.shape, sid))
        })
    };
    let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    let Some((oid, old_shape, sid)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if hdr.kind != ObjKind::Plain
        || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
        || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
    {
        return res;
    }
    let s = vm_ref.heap.str_ref(sid);
    if s == "__proto__" {
        return res;
    }
    let Some(atom) = vm_ref.interner.lookup(s) else {
        return res;
    };
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let cell = unsafe { &mut *cell_ptr };
    if hdr.shape == old_shape {
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            let enc = if (slot as usize) < INLINE_SLOTS {
                16u32 + (slot as u32) * 8
            } else {
                0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
            };
            cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, old_shape);
        }
    } else {
        let old_sh = vm_ref.heap.shapes.get(old_shape);
        let new_sh = vm_ref.heap.shapes.get(hdr.shape);
        if old_sh.proto == new_sh.proto
            && old_sh.lookup(atom).is_none()
            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        {
            if let Some(slot) = new_sh.lookup(atom) {
                if (slot as usize) < INLINE_SLOTS
                    && (slot as usize) == old_sh.prop_order.len()
                    && hdr.slot_len == (slot as u16) + 1
                    && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                {
                    let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                    cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, hdr.shape);
                }
            }
        }
    }
    res
}

/// Resolve & cache the verified static shape for an inline `Op::NewObjectLiteral` (`count <= INLINE_SLOTS`).
/// Returns `u32::MAX` if the site is ineligible for inline slab initialization.
#[cold]
pub extern "C" fn baseline_resolve_obj_lit_shape(
    vm: *mut Vm,
    chunk_idx: u32,
    site_idx: u32,
    count: u32,
    cell_ptr: *mut ObjLitIcCell,
) -> u32 {
    let vm_ref = unsafe { &mut *vm };
    let count_u = count as usize;
    if count_u > INLINE_SLOTS {
        return u32::MAX;
    }
    let Some(site) = vm_ref
        .program
        .chunks
        .get(chunk_idx as usize)
        .and_then(|c| c.obj_sites.get(site_idx as usize))
    else {
        return u32::MAX;
    };
    if site.keys.len() != count_u {
        return u32::MAX;
    }
    let mut shape = site.cached_shape_id;
    if shape == u32::MAX {
        let keys = site.keys.clone();
        shape = vm_ref
            .heap
            .shapes
            .shape_for_keys(vm_ref.heap.object_proto, &keys);
        vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id =
            shape;
    }
    let sh = vm_ref.heap.shapes.get(shape);
    let keys = &vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].keys;
    if sh.has_own_accessor
        || sh.proto != vm_ref.heap.object_proto
        || sh.prop_order.len() != count_u
    {
        return u32::MAX;
    }
    for (i, &k) in keys.iter().enumerate() {
        if sh.lookup(k) != Some(i as u16) {
            return u32::MAX;
        }
    }
    unsafe {
        (*cell_ptr).shape = shape;
    }
    shape
}

/// `Op::DefineProp`: defines an own data property directly (including private field double-init check).
pub extern "C" fn baseline_define_prop(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    chunk_idx: u32,
    ic_idx: u32,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let atom = vm.program.chunks[chunk_idx as usize].prop_ics[ic_idx as usize].atom;
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        if flags == 1
            && vm.interner.resolve(atom).starts_with("__kodra_priv_")
            && (vm.heap.get_own_prop(oid, atom).is_some()
                || vm.heap.accessors.contains_key(&(oid, atom)))
        {
            let err =
                vm.throw_type_error("Cannot initialize private field twice on the same object");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        }
        if !vm.heap.accessors.is_empty() && vm.heap.remove_accessor(oid, atom).is_some() {
            vm.heap.maybe_clear_obj_accessor(oid);
        }
        vm.heap.set_own_prop(oid, atom, Value::from_bits(val));
        vm.note_proto_mutation(oid);
        vm.sync_jit_ptrs();
    }
    0
}

/// `Op::SetGlobal`: handles strict-mode undeclared `ReferenceError` and `globalThis` setters.
pub extern "C" fn baseline_set_global(
    vm: *mut Vm,
    atom_raw: u32,
    val_bits: u64,
    is_strict: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let atom = Atom(atom_raw);
    let val = Value::from_bits(val_bits);
    let g = vm_ref.global_obj;
    if g != INVALID_OBJ && !vm_ref.heap.accessors.is_empty() {
        if let Some(acc) = vm_ref.heap.accessors.get(&(g, atom)).cloned() {
            if let Some(setter) = acc.setter {
                let r = vm_ref.call_value(setter, Value::from_obj_id(g), &[val]);
                vm_ref.sync_jit_ptrs();
                return match r {
                    Ok(_) => 0,
                    Err(e) => fail(vm_ref, e),
                };
            }
            if acc.getter.is_some() {
                if is_strict != 0 {
                    let name = vm_ref.interner.resolve(atom).to_owned();
                    let err = vm_ref.throw_type_error(format!(
                        "Cannot set property '{name}' which has only a getter"
                    ));
                    vm_ref.sync_jit_ptrs();
                    return fail(vm_ref, err);
                }
                return 0;
            }
        }
    }
    if is_strict != 0 {
        let exists = vm_ref.get_global(atom).is_some()
            || (g != INVALID_OBJ && vm_ref.heap.get_prop_chain(g, atom).is_some());
        if !exists {
            let name = vm_ref.interner.resolve(atom).to_owned();
            let err = vm_ref.throw_reference_error(format!("{name} is not defined"));
            vm_ref.sync_jit_ptrs();
            return fail(vm_ref, err);
        }
    }
    jit_helpers::jit_set_global(vm, atom_raw, val_bits);
    vm_ref.sync_jit_ptrs();
    0
}

/// `Op::DefineGlobal` with `flags == 1`: hoist global `var` as `undefined` only if absent.
pub extern "C" fn baseline_define_global_hoist(vm: *mut Vm, atom_raw: u32) {
    let vm_ref = unsafe { &mut *vm };
    let atom = Atom(atom_raw);
    let g = vm_ref.global_obj;
    let has_on_obj = g != INVALID_OBJ
        && (vm_ref.heap.get_own_prop(g, atom).is_some()
            || vm_ref.heap.accessors.contains_key(&(g, atom)));
    if vm_ref.get_global(atom).is_none() && !has_on_obj {
        jit_helpers::jit_set_global(vm, atom_raw, Value::UNDEFINED.bits());
        vm_ref.sync_jit_ptrs();
    }
}

/// Checked `<` returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_lt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_lt_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `<=` returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_lte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_lte_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `>` (exact ECMAScript evaluation order) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_gt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_gt_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `>=` (exact ECMAScript evaluation order) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_gte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_gte_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked abstract equality (`==`) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_eq_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a);
    let bv = Value::from_bits(b);
    if av.is_obj() ^ bv.is_obj() {
        match vm.try_abstract_eq(av, bv) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    } else {
        i32::from(vm.abstract_eq(av, bv))
    }
}

/// Bitwise slow-path helper (`op`: 0=And, 1=Or, 2=Xor, 3=Shl, 4=Shr, 5=Ushr, 6=BitNot).
/// Handles `BigInt`, `ToInt32`, `Symbol` TypeError, and `valueOf()` exceptions.
pub extern "C" fn baseline_bit_op(vm: *mut Vm, op: u32, a_bits: u64, b_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a_bits);
    let bv = Value::from_bits(b_bits);

    if op == 6 {
        // BitNot
        if let Some(aid) = av.as_bigint_id() {
            let ba = vm.heap.bigints[aid as usize].clone();
            let res = if vm.heap.max_bigint_bits != 0 {
                ba.bitnot_limit(vm.heap.max_bigint_bits)
                    .map_err(|_| "Maximum BigInt size exceeded")
            } else {
                ba.bitnot()
            };
            let out = match res {
                Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
                Err(msg) => {
                    let err = vm.throw_range_error(msg);
                    fail(vm, err)
                }
            };
            vm.sync_jit_ptrs();
            return out;
        }
        let res = vm.try_to_i32(av);
        vm.sync_jit_ptrs();
        return match res {
            Ok(i) => Value::from_int(!i).bits(),
            Err(e) => fail(vm, e),
        };
    }

    if av.is_bigint() || bv.is_bigint() {
        let (Some(aid), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) else {
            let err =
                vm.throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        };
        if op == 5 {
            let err = vm.throw_type_error("BigInts have no unsigned right shift, use >> instead");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        }
        let ba = vm.heap.bigints[aid as usize].clone();
        let bb = vm.heap.bigints[bid as usize].clone();
        let lim = vm.heap.max_bigint_bits;
        let res = match op {
            0 => {
                if lim != 0 {
                    ba.bitand_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitand(&bb)
                }
            }
            1 => {
                if lim != 0 {
                    ba.bitor_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitor(&bb)
                }
            }
            2 => {
                if lim != 0 {
                    ba.bitxor_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitxor(&bb)
                }
            }
            3 => {
                if lim != 0 {
                    ba.shl_checked_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.shl_checked(&bb)
                }
            }
            4 => {
                if lim != 0 {
                    ba.shr_checked_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.shr_checked(&bb)
                }
            }
            _ => unreachable!(),
        };
        let out = match res {
            Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
            Err(msg) => {
                let err = vm.throw_range_error(msg);
                fail(vm, err)
            }
        };
        vm.sync_jit_ptrs();
        return out;
    }

    let a_i32 = match vm.try_to_i32(av) {
        Ok(i) => i,
        Err(e) => {
            vm.sync_jit_ptrs();
            return fail(vm, e);
        }
    };
    let b_i32 = match vm.try_to_i32(bv) {
        Ok(i) => i,
        Err(e) => {
            vm.sync_jit_ptrs();
            return fail(vm, e);
        }
    };
    vm.sync_jit_ptrs();
    let out = match op {
        0 => Value::from_int(a_i32 & b_i32),
        1 => Value::from_int(a_i32 | b_i32),
        2 => Value::from_int(a_i32 ^ b_i32),
        3 => Value::from_int(a_i32.wrapping_shl((b_i32 as u32) & 0x1F)),
        4 => Value::from_int(a_i32.wrapping_shr((b_i32 as u32) & 0x1F)),
        5 => {
            let r = (a_i32 as u32).wrapping_shr((b_i32 as u32) & 0x1F);
            if r <= i32::MAX as u32 {
                Value::from_int(r as i32)
            } else {
                Value::from_f64(r as f64)
            }
        }
        _ => unreachable!(),
    };
    out.bits()
}

/// `Op::ToNumber` / `ToNumeric` (`is_numeric == 1` preserves BigInt).
pub extern "C" fn baseline_to_number(vm: *mut Vm, val_bits: u64, is_numeric: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    let v = Value::from_bits(val_bits);
    if is_numeric != 0 && (v.is_number() || v.is_bigint()) {
        return val_bits;
    }
    let res = vm.try_to_number(v);
    vm.sync_jit_ptrs();
    match res {
        Ok(n) => Value::from_number(n).bits(),
        Err(e) => fail(vm, e),
    }
}

/// Allocates a nested closure capturing locals (boxed into `UpvalueState::Closed` cells)
/// and/or outer upvalues from `vm.jit_closure_uv_ptr`.
pub extern "C" fn baseline_create_closure_with_cells(
    vm: *mut Vm,
    target_chunk: u32,
    cell_ids: *mut u32,
    reg_vals: *const u64,
    max_regs: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let tch = &vm_ref.program.chunks[target_chunk as usize];
    let no_proto_init = (tch.is_arrow || tch.is_method)
        && !tch.is_generator
        && !tch.is_async
        && tch.fn_length == tch.param_count;
    let max_r = max_regs as usize;
    let mut uvs = Vec::with_capacity(tch.upvalues.len());
    for &d in &tch.upvalues {
        let uv_id = if d.is_local {
            let r = d.index as usize;
            debug_assert!(r < max_r && !cell_ids.is_null() && !reg_vals.is_null());
            let cell_slot = unsafe { &mut *cell_ids.add(r) };
            if *cell_slot != u32::MAX {
                *cell_slot
            } else {
                let init_bits = unsafe { *reg_vals.add(r) };
                let id = vm_ref
                    .heap
                    .alloc_upvalue(UpvalueState::Closed(Value::from_bits(init_bits)));
                *cell_slot = id;
                id
            }
        } else {
            debug_assert!(!vm_ref.jit_closure_uv_ptr.is_null());
            unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) }
        };
        uvs.push(uv_id);
    }
    let oid = vm_ref.heap.alloc_closure(target_chunk, uvs);
    if no_proto_init {
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
        vm_ref.upvalues_ptr = vm_ref.heap.upvalues.as_mut_ptr();
        vm_ref.poll_jit_gc_request();
    } else {
        vm_ref.init_closure_proto(oid, target_chunk as usize);
        vm_ref.sync_jit_ptrs();
    }
    Value::from_obj_id(oid).bits()
}

/// Synchronous `Op::IterInit`.
pub extern "C" fn baseline_iter_init(vm: *mut Vm, iterable_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    match vm.iter_init(Value::from_bits(iterable_bits)) {
        Ok(iter) => {
            vm.sync_jit_ptrs();
            iter.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            fail(vm, e)
        }
    }
}

/// Synchronous `Op::IterNext`. Writes `done` (`Value::TRUE`/`Value::FALSE`) into `*done_out`.
pub extern "C" fn baseline_iter_next(vm: *mut Vm, iter_bits: u64, done_out: *mut u64) -> u64 {
    let vm = unsafe { &mut *vm };
    unsafe {
        *done_out = Value::TRUE.bits();
    }
    match vm.iter_next(Value::from_bits(iter_bits)) {
        Ok((val, done)) => {
            vm.sync_jit_ptrs();
            unsafe {
                *done_out = Value::from_bool(done).bits();
            }
            val.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            fail(vm, e)
        }
    }
}

/// Synchronous `Op::IterClose` (`is_abrupt = (flags & 1) != 0`).
pub extern "C" fn baseline_iter_close(
    vm: *mut Vm,
    iter_bits: u64,
    done_bits: u64,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    if vm.is_truthy(Value::from_bits(done_bits)) {
        return 0;
    }
    let iter_val = Value::from_bits(iter_bits);
    if !iter_val.is_obj() {
        return 0;
    }
    let is_abrupt = (flags & 1) != 0;
    let ret_key = Value::from_str_id(vm.heap.alloc_str("return"));
    let ret_fn = match vm.get_elem(iter_val, ret_key) {
        Ok(v) => v,
        Err(e) => {
            vm.sync_jit_ptrs();
            if is_abrupt {
                return 0;
            }
            return fail(vm, e);
        }
    };
    if ret_fn.is_nullish() {
        vm.sync_jit_ptrs();
        return 0;
    }
    match vm.call_value(ret_fn, iter_val, &[]) {
        Ok(res) => {
            vm.sync_jit_ptrs();
            if !is_abrupt && !res.is_obj() {
                let err = vm.throw_type_error("Iterator result is not an object");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            }
            0
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            if is_abrupt {
                return 0;
            }
            fail(vm, e)
        }
    }
}

/// Throw `RangeError: Maximum call stack size exceeded` cleanly from direct baseline calls.
#[cold]
pub extern "C" fn baseline_throw_stack_overflow(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_range_error("Maximum call stack size exceeded");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `TypeError: Assignment to constant variable.` (`Op::LoadSuperCtor` flags == 6).
#[cold]
pub extern "C" fn baseline_throw_const_assign(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_type_error("Assignment to constant variable.");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `ReferenceError: Cannot access variable before initialization` (`Op::LoadSuperCtor` flags == 9).
#[cold]
pub extern "C" fn baseline_throw_tdz(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_reference_error("Cannot access variable before initialization");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Slow-path `Op::Add` keeping `vm.strings_ptr` synced after string concatenation allocations.
pub extern "C" fn baseline_add_slow(vm: *mut Vm, a: u64, b: u64) -> u64 {
    let res = jit_helpers::jit_add(vm, a, b);
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    res
}

/// Slow-path `Op::ConcatStr` keeping `vm.strings_ptr` synced after string allocations.
pub extern "C" fn baseline_concat_str(vm: *mut Vm, vals_ptr: *const u64, count: u32) -> u64 {
    let res = jit_helpers::jit_concat_str(vm, vals_ptr, count);
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    res
}

/// Record polymorphic `CallSiteFeedback` from Tier-1 direct JS calls (sampled up to 4× per site).
/// Never allocates JS heap objects and never throws.
#[cold]
pub extern "C" fn baseline_record_call_feedback(
    vm: *mut Vm,
    caller_chunk: u32,
    pc: u32,
    callee_chunk: u32,
    recv_val: u64,
) {
    let vm_ref = unsafe { &mut *vm };
    let recv_shape = Value::from_bits(recv_val)
        .as_obj_id()
        .and_then(|oid| vm_ref.heap.objects.get(oid as usize))
        .map(|o| o.shape)
        .unwrap_or(u32::MAX);
    vm_ref.record_call_feedback(caller_chunk as usize, pc, callee_chunk, recv_shape);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c2_proto_chain_clean_for_transition_rejects_proxy_and_typed_array() {
        let mut vm = Vm::new();
        vm.eval(
            r#"
            function touchProp(o, v) { o.freshProp = v; }
            globalThis.__px = new Proxy({}, { set(t, k, v) { t[k] = v; return true; } });
            globalThis.__childPx = Object.setPrototypeOf({}, globalThis.__px);
            globalThis.__deepMid = Object.setPrototypeOf({}, globalThis.__px);
            globalThis.__childDeepPx = Object.setPrototypeOf({}, globalThis.__deepMid);
            globalThis.__ta = new Uint8Array(4);
            globalThis.__childTa = Object.setPrototypeOf({}, globalThis.__ta);
            globalThis.__cleanProto = {};
            globalThis.__cleanChild = Object.setPrototypeOf({}, globalThis.__cleanProto);
            globalThis.__kElem = "freshElem";
        "#,
        )
        .unwrap();

        // Confirm `FLAG_IS_PROTO` is actually set on `__px`, `__ta`, `__deepMid`, and `__cleanProto`
        // so this test proves rejection comes specifically from the `ObjKind` guard (Bug C2)!
        for pname in ["__px", "__deepMid", "__ta", "__cleanProto"] {
            let poid = vm
                .heap
                .get_own_prop(vm.global_obj, vm.interner.lookup(pname).unwrap())
                .unwrap()
                .as_obj_id()
                .unwrap();
            assert_ne!(
                vm.heap.objects[poid as usize].flags & FLAG_IS_PROTO,
                0,
                "{pname} must carry FLAG_IS_PROTO"
            );
        }

        let touch_chunk = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "touchProp"))
            .expect("touchProp chunk");
        let site = (touch_chunk as u64) << 32;
        let fresh_key = vm
            .heap
            .get_own_prop(vm.global_obj, vm.interner.lookup("__kElem").unwrap())
            .unwrap()
            .bits();
        let fresh_prop_atom = vm.program.chunks[touch_chunk].prop_ics[0].atom;

        for (name, should_cache) in [
            ("__childPx", false),
            ("__childDeepPx", false),
            ("__childTa", false),
            ("__cleanChild", true),
        ] {
            let obj_val = vm
                .heap
                .get_own_prop(vm.global_obj, vm.interner.lookup(name).unwrap())
                .unwrap();
            let oid = obj_val.as_obj_id().unwrap();
            let shape = vm.heap.objects[oid as usize].shape;
            assert_eq!(
                proto_chain_clean_for_transition(&vm, shape, fresh_prop_atom),
                should_cache,
                "proto_chain_clean_for_transition mismatch for {name}"
            );

            let mut set_prop_cell = SetPropIcCell::EMPTY;
            let r1 = baseline_set_prop_fill_ic(
                &mut vm as *mut Vm,
                obj_val.bits(),
                Value::from_int(7).bits(),
                0,
                site,
                &mut set_prop_cell as *mut SetPropIcCell,
            );
            assert_eq!(r1, 0);
            assert_eq!(
                set_prop_cell.shape0 != u32::MAX,
                should_cache,
                "SetPropIcCell transition caching mismatch for {name}"
            );

            let mut set_elem_cell = SetStrElemIcCell::EMPTY;
            let r2 = baseline_set_str_elem_fill_ic(
                &mut vm as *mut Vm,
                obj_val.bits(),
                fresh_key,
                Value::from_int(9).bits(),
                &mut set_elem_cell as *mut SetStrElemIcCell,
            );
            assert_eq!(r2, 0);
            assert_eq!(
                set_elem_cell.entries[0].shape_id != u32::MAX,
                should_cache,
                "SetStrElemIcCell transition caching mismatch for {name}"
            );
        }
    }
}

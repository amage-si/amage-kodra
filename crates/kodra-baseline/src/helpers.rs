//! `extern "C"` runtime helpers owned by `kodra-baseline`.
//!
//! Uses only public APIs of `kodra-vm` and follows Kodra's JIT exception ABI:
//! returns `Value::bits()` (or `0` for void ops) on success, or `JIT_EXCEPTION_BITS`
//! after storing the thrown `Value` in `vm.pending_exception_bits` and syncing JIT pointers.

use crate::gen_compiler::{
    BaselineGenFn, GEN_STATUS_BAILOUT, GEN_STATUS_RETURN, GEN_STATUS_TAIL_YIELD, GEN_STATUS_YIELD,
};
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Constant, Op};
use kodra_vm::heap::{
    GeneratorData, GeneratorState, IterKind, JsObject, NativeFnPtr, ObjKind, UpvalueState,
    NO_EXTRA, NO_OVERFLOW, STR_INTERN_MAX_LEN,
};
use kodra_vm::jit_fastpaths::{
    jit_arr_join_fast, jit_array_includes1_fast, jit_array_index_of1_fast,
    jit_array_is_array_fast, jit_array_pop_fast, jit_array_push1_fast, jit_array_slice_fast,
    jit_construct_fill_ic, jit_map_get_fast, jit_map_has_fast, jit_map_set_fast,
    jit_materialize_array_iter, jit_object_assign2_fast, jit_object_create1_fast,
    jit_object_entries_fast, jit_object_has_own_fast, jit_object_keys_fast,
    jit_object_values_fast, jit_reflect_own_keys_fast, jit_regexp_exec_fast, jit_regexp_test_fast,
    jit_set_add_fast, jit_set_has_fast, jit_str_char_at_fast, jit_str_char_code_at_method_fast,
    jit_str_code_point_at_fast, jit_str_ends_with_fast, jit_str_index_of_from_fast,
    jit_str_match_fast, jit_str_replace_all_fast, jit_str_replace_fast, jit_str_slice2_fast,
    jit_str_split1_fast, jit_str_starts_with_pos_fast, jit_str_substring_fast,
    jit_str_to_lower_fast, jit_str_trim_fast,
};
use kodra_vm::{
    jit_helpers, jit_v06_helpers, ConstructIcCell, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN,
    FLAG_HAS_OWN_META, FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, MAX_DENSE_ARRAY_LEN, PROP_STUB_MISSING,
    SHAPE_ATTR_DEFAULT, SHAPE_ATTR_WRITABLE,
};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const INVALID_OBJ: u32 = u32::MAX;
const FLAG_IS_ITERATOR: u8 = 1 << 6;
const MAX_DIRECT_GEN_DEPTH: usize = 256;
const STACK_GEN_MAX_REGS: usize = 64;
const LAZY_GEN_GID: usize = usize::MAX - 1;

/// Status codes returned via `*status_out` from `baseline_async_await`.
pub const AWAIT_STATUS_SUSPEND: u32 = 1;

/// Status codes returned via `*status_out` from `baseline_gen_yield_star`.
pub const YS_STATUS_DONE: u32 = 0;
pub const YS_STATUS_YIELD: u32 = 1;
pub const YS_STATUS_BAILOUT: u32 = 2;
pub const YS_STATUS_EXCEPTION: u32 = 3;

/// Status codes returned via `*status_and_argc` from `baseline_gen_call_yield_star`.
pub const FUSED_YS_DONE: u32 = 0;
pub const FUSED_YS_YIELD: u32 = 1;
pub const FUSED_YS_BAILOUT_AT_YS: u32 = 2;
pub const FUSED_YS_EXCEPTION: u32 = 3;
pub const FUSED_YS_FALLBACK: u32 = 4;

/// Mask of `JsObject.flags` bits that disqualify an object from direct in-place `SetProp` IC writes.
pub const SET_PROP_FORBIDDEN_FLAGS: u8 =
    FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS;

/// Sentinel `ShapeId` cached in `PropIcCell.shapes[w]` for `TAG_STR` primitive method lookups
/// (`str.substr`, `str.slice`, `str.indexOf`, `str.charCodeAt`, etc., guarded by `vm.proto_epoch`).
pub const STRING_PROTO_SENTINEL_SHAPE: u32 = u32::MAX - 1;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `SetProp` IC.
pub const SET_PROP_KIND_FLAGS_MASK: u32 = ((SET_PROP_FORBIDDEN_FLAGS as u32) << 8) | 0x00FF;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `GetProp`/`GetElem` IC.
/// Rejects non-`Plain` kinds and `FLAG_ARGUMENTS`, while allowing `FLAG_HAS_OWN_META` (read-only IC
/// fill verifies `!sh.may_have_own_accessor(atom)` and `slot_val != Value::EMPTY`).
pub const GET_PROP_KIND_FLAGS_MASK: u32 = ((FLAG_ARGUMENTS as u32) << 8) | 0x00FF;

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

extern "C" fn baseline_object_entries_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_object_entries_fast(vm, arg0)
}

extern "C" fn baseline_object_values_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_object_values_fast(vm, arg0)
}

extern "C" fn baseline_object_create_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_object_create1_fast(vm, arg0)
}

extern "C" fn baseline_object_assign2_method(
    vm: *mut Vm,
    _this: u64,
    arg0: u64,
    arg1: u64,
) -> u64 {
    jit_object_assign2_fast(vm, arg0, arg1)
}

extern "C" fn baseline_object_has_own_method(
    vm: *const Vm,
    _this: u64,
    arg0: u64,
    arg1: u64,
) -> u64 {
    jit_object_has_own_fast(vm, arg0, arg1)
}

extern "C" fn baseline_reflect_own_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
    jit_reflect_own_keys_fast(vm, arg0)
}

extern "C" fn baseline_str_substring_method(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    jit_str_substring_fast(vm, str_bits, start_bits, end_bits)
}

extern "C" fn baseline_str_substr_method(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    len_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &mut *vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if !js.is_ascii_fast() {
        return Value::EMPTY.bits();
    }
    let len = js.len();
    let sv = Value::from_bits(start_bits);
    let start = if sv.is_undefined() || sv == Value::EMPTY {
        0usize
    } else if sv.is_int() {
        let i = sv.as_int_unchecked();
        if i < 0 {
            (len as isize + i as isize).max(0) as usize
        } else {
            (i as usize).min(len)
        }
    } else {
        return Value::EMPTY.bits();
    };
    let max_len = len - start;
    let lv = Value::from_bits(len_bits);
    let count = if lv.is_undefined() || lv == Value::EMPTY {
        max_len
    } else if lv.is_int() {
        let i = lv.as_int_unchecked();
        if i <= 0 {
            0usize
        } else {
            (i as usize).min(max_len)
        }
    } else {
        return Value::EMPTY.bits();
    };
    if count == 0 {
        return Value::from_str_id(0).bits();
    }
    if start == 0 && count == len {
        return str_bits;
    }
    if count == 1 {
        let b = unsafe {
            *vm_ref
                .heap
                .strings
                .get_unchecked(sid as usize)
                .as_bytes()
                .get_unchecked(start)
        };
        let csid = unsafe { *vm_ref.heap.ascii_char_sids.get_unchecked(b as usize) };
        return Value::from_str_id(csid).bits();
    }
    if (vm_ref.heap.max_heap_bytes != 0
        && (vm_ref.heap.oom_triggered
            || vm_ref.heap.allocated_bytes.saturating_mul(2) >= vm_ref.heap.max_heap_bytes))
        || (vm_ref.heap.max_string_bytes != 0 && count > vm_ref.heap.max_string_bytes)
    {
        return Value::EMPTY.bits();
    }
    let out_sid = if count <= STR_INTERN_MAX_LEN {
        let mut buf = [0u8; STR_INTERN_MAX_LEN];
        let src = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(start), buf.as_mut_ptr(), count);
        }
        let s = unsafe { std::str::from_utf8_unchecked(&buf[..count]) };
        vm_ref.heap.alloc_str(s)
    } else {
        vm_ref.heap.alloc_str_slice(sid, start, start + count)
    };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_str_id(out_sid).bits()
}

pub(crate) extern "C" fn baseline_str_char_at_method(vm: *mut Vm, str_bits: u64, idx_bits: u64) -> u64 {
    let idx = if idx_bits == Value::EMPTY.bits() {
        Value::UNDEFINED.bits()
    } else {
        idx_bits
    };
    jit_str_char_at_fast(vm, str_bits, idx)
}

extern "C" fn baseline_arr_join_method(vm: *mut Vm, arr_bits: u64, sep_bits: u64) -> u64 {
    let sep = if sep_bits == Value::EMPTY.bits() {
        Value::UNDEFINED.bits()
    } else {
        sep_bits
    };
    jit_arr_join_fast(vm, arr_bits, sep)
}

extern "C" fn baseline_weak_map_get_method(vm: *mut Vm, wm_bits: u64, key_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
    if wm.inline_key == key_bits {
        return wm.inline_val.bits();
    }
    if wm.entries.is_empty() {
        return Value::UNDEFINED.bits();
    }
    if let Some(&v) = wm.entries.get(&key_bits) {
        wm.inline_key = key_bits;
        wm.inline_val = v;
        v.bits()
    } else {
        Value::UNDEFINED.bits()
    }
}

extern "C" fn baseline_weak_map_has_method(vm: *const Vm, wm_bits: u64, key_bits: u64) -> u64 {
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked(obj.extra as usize) };
    if wm.inline_key == key_bits {
        return Value::TRUE.bits();
    }
    if wm.entries.is_empty() {
        return Value::FALSE.bits();
    }
    Value::from_bool(wm.entries.contains_key(&key_bits)).bits()
}

extern "C" fn baseline_weak_map_set_method(
    vm: *mut Vm,
    wm_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let val = Value::from_bits(val_bits);
    let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
    if wm.inline_key == 0 || wm.inline_key == key_bits {
        wm.inline_key = key_bits;
        wm.inline_val = val;
        if !wm.entries.is_empty() {
            wm.entries.insert(key_bits, val);
        }
    } else {
        if wm.entries.is_empty() {
            wm.entries.insert(wm.inline_key, wm.inline_val);
        }
        wm.entries.insert(key_bits, val);
        wm.inline_key = key_bits;
        wm.inline_val = val;
    }
    wm_bits
}

extern "C" fn baseline_object_get_proto_fast(vm: *const Vm, target_bits: u64) -> u64 {
    let target = Value::from_bits(target_bits);
    if target.is_nullish() {
        return Value::EMPTY.bits();
    }
    let vm_ref = unsafe { &*vm };
    if let Some(oid) = target.as_obj_id() {
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind == ObjKind::Proxy {
            return Value::EMPTY.bits();
        }
        let p = vm_ref.heap.get_proto(oid);
        return if p == INVALID_OBJ {
            Value::NULL.bits()
        } else {
            Value::from_obj_id(p).bits()
        };
    }
    if target.is_str() {
        Value::from_obj_id(vm_ref.heap.string_proto).bits()
    } else if target.is_number() {
        Value::from_obj_id(vm_ref.heap.number_proto).bits()
    } else if target.is_bool() {
        Value::from_obj_id(vm_ref.heap.boolean_proto).bits()
    } else if target.is_sym() {
        Value::from_obj_id(vm_ref.heap.symbol_proto).bits()
    } else if target.is_bigint() {
        Value::from_obj_id(vm_ref.heap.bigint_proto).bits()
    } else {
        Value::EMPTY.bits()
    }
}

extern "C" fn baseline_object_get_proto_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
    baseline_object_get_proto_fast(vm, arg0)
}

extern "C" fn baseline_str_code_point_at_method(vm: *const Vm, str_bits: u64, idx_bits: u64) -> u64 {
    let idx = if idx_bits == Value::EMPTY.bits() {
        Value::UNDEFINED.bits()
    } else {
        idx_bits
    };
    jit_str_code_point_at_fast(vm, str_bits, idx)
}

extern "C" fn baseline_str_includes_method(
    vm: *const Vm,
    str_bits: u64,
    needle_bits: u64,
    from_bits: u64,
) -> u64 {
    let idx_bits = jit_str_index_of_from_fast(vm, str_bits, needle_bits, from_bits);
    if idx_bits == Value::EMPTY.bits() {
        return Value::EMPTY.bits();
    }
    Value::from_bool(Value::from_bits(idx_bits).as_int_unchecked() != -1).bits()
}

/// 2-arg `Math.max(a, b)` fast path (`TAG_INT` / `f64`, exact ECMA-262 `-0.0` & `NaN` semantics).
extern "C" fn baseline_math_max2_method(_vm: *mut Vm, _this: u64, a_bits: u64, b_bits: u64) -> u64 {
    let a = Value::from_bits(a_bits);
    let b = Value::from_bits(b_bits);
    if a.is_int() && b.is_int() {
        let ai = a.as_int_unchecked();
        let bi = b.as_int_unchecked();
        return if ai >= bi { a_bits } else { b_bits };
    }
    let af = if a.is_int() {
        a.as_int_unchecked() as f64
    } else if a.is_f64() {
        f64::from_bits(a_bits)
    } else {
        return Value::EMPTY.bits();
    };
    let bf = if b.is_int() {
        b.as_int_unchecked() as f64
    } else if b.is_f64() {
        f64::from_bits(b_bits)
    } else {
        return Value::EMPTY.bits();
    };
    if af.is_nan() || bf.is_nan() {
        return Value::from_f64(f64::NAN).bits();
    }
    if af > bf {
        a_bits
    } else if bf > af {
        b_bits
    } else if af == 0.0 && af.is_sign_negative() && bf.is_sign_positive() {
        b_bits
    } else {
        a_bits
    }
}

/// 2-arg `Math.min(a, b)` fast path (`TAG_INT` / `f64`, exact ECMA-262 `-0.0` & `NaN` semantics).
extern "C" fn baseline_math_min2_method(_vm: *mut Vm, _this: u64, a_bits: u64, b_bits: u64) -> u64 {
    let a = Value::from_bits(a_bits);
    let b = Value::from_bits(b_bits);
    if a.is_int() && b.is_int() {
        let ai = a.as_int_unchecked();
        let bi = b.as_int_unchecked();
        return if ai <= bi { a_bits } else { b_bits };
    }
    let af = if a.is_int() {
        a.as_int_unchecked() as f64
    } else if a.is_f64() {
        f64::from_bits(a_bits)
    } else {
        return Value::EMPTY.bits();
    };
    let bf = if b.is_int() {
        b.as_int_unchecked() as f64
    } else if b.is_f64() {
        f64::from_bits(b_bits)
    } else {
        return Value::EMPTY.bits();
    };
    if af.is_nan() || bf.is_nan() {
        return Value::from_f64(f64::NAN).bits();
    }
    if af < bf {
        a_bits
    } else if bf < af {
        b_bits
    } else if af == 0.0 && af.is_sign_positive() && bf.is_sign_negative() {
        b_bits
    } else {
        a_bits
    }
}

/// Atomic 2-arg `Array.prototype.push(a, b)` delegating through `jit_array_push1_fast` so
/// sentinel `extra == 0` / lazy empty arrays remain 100% safe and never half-push.
extern "C" fn baseline_array_push2_method(
    vm: *mut Vm,
    arr_bits: u64,
    arg0: u64,
    arg1: u64,
) -> u64 {
    let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    if vm_ref.heap.max_heap_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Array || obj.extra == NO_EXTRA {
        return Value::EMPTY.bits();
    }
    let cur_len = unsafe { vm_ref.heap.arrays.get_unchecked(obj.extra as usize).len() };
    if cur_len.saturating_add(2) > MAX_DENSE_ARRAY_LEN {
        return Value::EMPTY.bits();
    }
    let r1 = jit_array_push1_fast(vm, arr_bits, arg0);
    if r1 == Value::EMPTY.bits() {
        return Value::EMPTY.bits();
    }
    jit_array_push1_fast(vm, arr_bits, arg1)
}

#[derive(Clone, Copy)]
struct ArrayHofNativePtrs {
    some: NativeFnPtr,
    every: NativeFnPtr,
    find: NativeFnPtr,
    filter: NativeFnPtr,
    for_each: NativeFnPtr,
}

fn orig_array_hof_ptrs(vm: &Vm) -> ArrayHofNativePtrs {
    static PTRS: OnceLock<ArrayHofNativePtrs> = OnceLock::new();
    if let Some(&ptrs) = PTRS.get() {
        return ptrs;
    }
    // Extract directly from the live VM when built-in prototypes are unmodified (`proto_epoch == 1`),
    // avoiding a throwaway `Vm::new()` (~4M Ir) on every process startup!
    if vm.proto_epoch == 1 && vm.heap.array_proto != INVALID_OBJ {
        let ap = vm.heap.array_proto;
        let grab_live = |name: &str| -> Option<NativeFnPtr> {
            let a = vm.interner.lookup(name)?;
            if vm.heap.accessors.contains_key(&(ap, a)) {
                return None;
            }
            let oid = vm.heap.get_own_prop(ap, a)?.as_obj_id()?;
            let obj = vm.heap.objects.get(oid as usize)?;
            if obj.kind != ObjKind::NativeFn || obj.extra == NO_EXTRA {
                return None;
            }
            vm.heap.native_fns.get(obj.extra as usize).map(|nf| nf.func)
        };
        if let (Some(some), Some(every), Some(find), Some(filter), Some(for_each)) = (
            grab_live("some"),
            grab_live("every"),
            grab_live("find"),
            grab_live("filter"),
            grab_live("forEach"),
        ) {
            return *PTRS.get_or_init(|| ArrayHofNativePtrs {
                some,
                every,
                find,
                filter,
                for_each,
            });
        }
    }
    *PTRS.get_or_init(|| {
        let mut tmp = Vm::new();
        let mut grab = |name: &str| -> NativeFnPtr {
            let a = tmp.interner.intern(name);
            let oid = tmp
                .heap
                .get_own_prop(tmp.heap.array_proto, a)
                .and_then(Value::as_obj_id)
                .expect("Array.prototype HOF");
            tmp.heap.native_fns[tmp.heap.objects[oid as usize].extra as usize].func
        };
        ArrayHofNativePtrs {
            some: grab("some"),
            every: grab("every"),
            find: grab("find"),
            filter: grab("filter"),
            for_each: grab("forEach"),
        }
    })
}

#[derive(Clone, Copy)]
struct ArraySpeciesCleanCache {
    vm_id: u64,
    ckpt_epoch: u64,
    proto_epoch: u64,
    array_proto: u32,
    array_ctor_bits: u64,
}

impl ArraySpeciesCleanCache {
    const EMPTY: Self = Self {
        vm_id: 0,
        ckpt_epoch: u64::MAX,
        proto_epoch: u64::MAX,
        array_proto: INVALID_OBJ,
        array_ctor_bits: 0,
    };
}

#[inline]
fn is_default_array_species_fast(vm: &mut Vm) -> bool {
    let array_proto = vm.heap.array_proto;
    if array_proto == INVALID_OBJ {
        return false;
    }
    let Some(array_ctor) = vm.get_global(atoms::ARRAY) else {
        return false;
    };
    let vm_id = vm.vm_instance_id;
    let ckpt_epoch = vm_ckpt_epoch(vm);
    let proto_epoch = vm.proto_epoch;
    let ctor_bits = array_ctor.bits();
    let hit = ARRAY_SPECIES_CLEAN_TL.with(|c| {
        let s = c.get();
        s.vm_id == vm_id
            && s.ckpt_epoch == ckpt_epoch
            && s.proto_epoch == proto_epoch
            && s.array_proto == array_proto
            && s.array_ctor_bits == ctor_bits
    });
    if hit {
        return true;
    }
    is_default_array_species_cold(vm, vm_id, ckpt_epoch, array_proto, array_ctor)
}

#[cold]
fn is_default_array_species_cold(
    vm: &mut Vm,
    vm_id: u64,
    ckpt_epoch: u64,
    array_proto: u32,
    array_ctor: Value,
) -> bool {
    let Some(ctor_oid) = array_ctor.as_obj_id() else {
        return false;
    };
    if vm.heap.get_own_prop(array_proto, atoms::CONSTRUCTOR) != Some(array_ctor)
        || vm.heap.accessors.contains_key(&(array_proto, atoms::CONSTRUCTOR))
    {
        return false;
    }
    let Some(sym_id) = vm.well_known_symbol_id("species") else {
        return false;
    };
    let k_species = vm.symbol_key_atom(sym_id);
    if vm.heap.get_own_prop(ctor_oid, k_species).is_some()
        || vm.heap.accessors.contains_key(&(ctor_oid, k_species))
    {
        return false;
    }
    vm.heap.mark_as_proto(array_proto);
    vm.heap.mark_as_proto(ctor_oid);
    ARRAY_SPECIES_CLEAN_TL.with(|c| {
        c.set(ArraySpeciesCleanCache {
            vm_id,
            ckpt_epoch,
            proto_epoch: vm.proto_epoch,
            array_proto,
            array_ctor_bits: array_ctor.bits(),
        });
    });
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaselineArrayHofKind {
    Some,
    Every,
    Find,
    Filter,
    ForEach,
}

#[inline(always)]
fn hof_val_is_truthy(vm: &Vm, bits: u64) -> bool {
    if bits == Value::TRUE.bits() {
        return true;
    }
    if bits == Value::FALSE.bits()
        || bits == Value::UNDEFINED.bits()
        || bits == Value::NULL.bits()
    {
        return false;
    }
    vm.is_truthy(Value::from_bits(bits))
}

/// Direct JIT-to-JIT executor for 1-arg `Array.prototype.{some, every, find, filter, forEach}`:
/// - Bails with `Value::EMPTY.bits()` ONLY BEFORE invoking `cb` (zero double side effects!).
/// - Invokes compiled Tier-1/Tier-2/Tier-3 JS closures (including closures with upvalues!)
///   directly via `vm.jit_entries_ptr[c_chunk]`, saving/restoring VM call state ONCE per loop.
/// - Handles mid-loop mutation, shrinking, holes, exceptions, interrupts, and GC-safe pointer
///   reloads with 100% ECMA-262 fidelity.
#[inline]
fn baseline_array_hof_exec(
    vm: *mut Vm,
    arr_bits: u64,
    cb_bits: u64,
    kind: BaselineArrayHofKind,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if kind == BaselineArrayHofKind::Filter && vm_ref.heap.max_heap_bytes != 0 {
        return Value::EMPTY.bits();
    }
    let Some(arr_oid) = Value::from_bits(arr_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let arr_obj = unsafe { *vm_ref.heap.objects.get_unchecked(arr_oid as usize) };
    if arr_obj.kind != ObjKind::Array
        || arr_obj.extra == NO_EXTRA
        || (arr_obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) != 0
        || arr_obj.shape != vm_ref.heap.array_root_shape
        || vm_ref.has_sparse_arrays != 0
    {
        return Value::EMPTY.bits();
    }
    let Some(cb_oid) = Value::from_bits(cb_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let cb_obj = unsafe { *vm_ref.heap.objects.get_unchecked(cb_oid as usize) };
    if cb_obj.kind != ObjKind::Closure || cb_obj.extra == NO_EXTRA {
        return Value::EMPTY.bits();
    }
    let cid = cb_obj.extra as usize;
    let c_chunk = unsafe { vm_ref.heap.closure_headers.get_unchecked(cid).chunk_idx as usize };
    if c_chunk >= vm_ref.jit_entries_len
        || vm_ref.jit_entries_ptr.is_null()
        || vm_ref.jit_entry_flags_ptr.is_null()
    {
        return Value::EMPTY.bits();
    }
    let Some(mut fn_ptr) = (unsafe { *vm_ref.jit_entries_ptr.add(c_chunk) }) else {
        return Value::EMPTY.bits();
    };
    let eflags = unsafe { *vm_ref.jit_entry_flags_ptr.add(c_chunk) };
    if (eflags & (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN)) != 0 {
        return Value::EMPTY.bits();
    }
    let cb_this = if (eflags & (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL))
        != 0
    {
        Value::UNDEFINED.bits()
    } else if vm_ref.global_obj != INVALID_OBJ {
        Value::from_obj_id(vm_ref.global_obj).bits()
    } else {
        return Value::EMPTY.bits();
    };
    let int_word = unsafe { (*vm_ref.interrupt_word_ptr).load(Ordering::Relaxed) };
    if int_word != 0
        || vm_ref.jit_depth >= vm_ref.effective_max_call_depth
        || vm_ref.jit_depth >= 256
    {
        return Value::EMPTY.bits();
    }
    if kind == BaselineArrayHofKind::Filter && !is_default_array_species_fast(vm_ref) {
        return Value::EMPTY.bits();
    }

    let aid = arr_obj.extra as usize;
    let len = unsafe { vm_ref.heap.arrays.get_unchecked(aid).len() };
    if len > i32::MAX as usize {
        return Value::EMPTY.bits();
    }
    if len == 0 {
        return match kind {
            BaselineArrayHofKind::Some => Value::FALSE.bits(),
            BaselineArrayHofKind::Every => Value::TRUE.bits(),
            BaselineArrayHofKind::Find | BaselineArrayHofKind::ForEach => Value::UNDEFINED.bits(),
            BaselineArrayHofKind::Filter => {
                let oid = vm_ref.heap.alloc_array(Vec::new());
                vm_ref.sync_jit_ptrs();
                vm_ref.poll_jit_gc_request();
                Value::from_obj_id(oid).bits()
            }
        };
    }

    let prev_cobj = vm_ref.jit_closure_obj;
    let prev_uv = vm_ref.jit_closure_uv_ptr;
    let prev_nt = vm_ref.current_new_target;
    vm_ref.jit_closure_obj = cb_oid;
    vm_ref.current_new_target = Value::UNDEFINED;
    vm_ref.pending_exception_bits = 0;
    vm_ref.jit_depth += 1;

    let mut stack_out = std::mem::MaybeUninit::<[Value; 16]>::uninit();
    let mut stack_len = 0usize;
    let mut heap_out: Vec<Value> = Vec::new();
    let arr_root_shape = vm_ref.heap.array_root_shape;

    let mut i = 0usize;
    let result_bits: u64 = loop {
        if i >= len {
            break match kind {
                BaselineArrayHofKind::Some => Value::FALSE.bits(),
                BaselineArrayHofKind::Every => Value::TRUE.bits(),
                BaselineArrayHofKind::Find | BaselineArrayHofKind::ForEach => {
                    Value::UNDEFINED.bits()
                }
                BaselineArrayHofKind::Filter => {
                    let oid = if heap_out.is_empty() {
                        let slice = unsafe {
                            std::slice::from_raw_parts(stack_out.as_ptr() as *const Value, stack_len)
                        };
                        vm_ref.heap.alloc_array_from_slice(slice)
                    } else {
                        vm_ref.heap.alloc_array(heap_out)
                    };
                    vm_ref.sync_jit_ptrs();
                    vm_ref.poll_jit_gc_request();
                    Value::from_obj_id(oid).bits()
                }
            };
        }

        if unsafe { (*vm_ref.interrupt_word_ptr).load(Ordering::Relaxed) } != 0
            && jit_helpers::jit_check_interrupt(vm, 1) != 0
        {
            break JIT_EXCEPTION_BITS;
        }

        let fast_elem: Option<Value> = if vm_ref.has_sparse_arrays == 0
            && unsafe { vm_ref.heap.objects.get_unchecked(arr_oid as usize).shape }
                == arr_root_shape
        {
            let arr = unsafe { vm_ref.heap.arrays.get_unchecked(aid) };
            arr.get(i).copied().filter(|&v| v != Value::EMPTY)
        } else {
            None
        };

        let elem = match fast_elem {
            Some(v) => v,
            None => {
                // Rare mid-loop hole / shrink / prototype mutation path (100% ECMA-262 exact!).
                vm_ref.jit_depth -= 1;
                vm_ref.jit_closure_obj = prev_cobj;
                vm_ref.jit_closure_uv_ptr = prev_uv;
                vm_ref.current_new_target = prev_nt;
                let key_val = Value::from_int(i as i32);
                if kind != BaselineArrayHofKind::Find {
                    let has_bits = jit_v06_helpers::jit_in(vm, key_val.bits(), arr_bits);
                    if has_bits == JIT_EXCEPTION_BITS {
                        return JIT_EXCEPTION_BITS;
                    }
                    if has_bits != Value::TRUE.bits() {
                        vm_ref.jit_closure_obj = cb_oid;
                        vm_ref.current_new_target = Value::UNDEFINED;
                        vm_ref.jit_depth += 1;
                        i += 1;
                        continue;
                    }
                }
                let got = match vm_ref.get_elem(Value::from_bits(arr_bits), key_val) {
                    Ok(v) => v,
                    Err(e) => {
                        vm_ref.sync_jit_ptrs();
                        return fail(vm_ref, e);
                    }
                };
                vm_ref.sync_jit_ptrs();
                vm_ref.jit_closure_obj = cb_oid;
                vm_ref.current_new_target = Value::UNDEFINED;
                vm_ref.jit_depth += 1;
                got
            }
        };

        // Reload live `uv_ptr` and `fn_ptr` (Tier-1 -> Tier-2 upgrades or closure reallocs mid-loop!).
        vm_ref.jit_closure_uv_ptr =
            unsafe { vm_ref.heap.closure_headers.get_unchecked(cid).uv_ptr };
        if let Some(live_fn) = unsafe { *vm_ref.jit_entries_ptr.add(c_chunk) } {
            fn_ptr = live_fn;
        }
        let call_args: [u64; 3] = [elem.bits(), Value::from_int(i as i32).bits(), arr_bits];
        let ret_bits = fn_ptr(vm, cb_this, call_args.as_ptr(), 3);
        if ret_bits == JIT_EXCEPTION_BITS {
            break JIT_EXCEPTION_BITS;
        }
        match kind {
            BaselineArrayHofKind::Some => {
                if hof_val_is_truthy(vm_ref, ret_bits) {
                    break Value::TRUE.bits();
                }
            }
            BaselineArrayHofKind::Every => {
                if !hof_val_is_truthy(vm_ref, ret_bits) {
                    break Value::FALSE.bits();
                }
            }
            BaselineArrayHofKind::Find => {
                if hof_val_is_truthy(vm_ref, ret_bits) {
                    break elem.bits();
                }
            }
            BaselineArrayHofKind::Filter => {
                if hof_val_is_truthy(vm_ref, ret_bits) {
                    if heap_out.is_empty() && stack_len < 16 {
                        unsafe {
                            *(stack_out.as_mut_ptr() as *mut Value).add(stack_len) = elem;
                        }
                        stack_len += 1;
                    } else {
                        if heap_out.is_empty() {
                            heap_out.reserve(len.min(64).max(32));
                            let slice = unsafe {
                                std::slice::from_raw_parts(
                                    stack_out.as_ptr() as *const Value,
                                    stack_len,
                                )
                            };
                            heap_out.extend_from_slice(slice);
                        }
                        heap_out.push(elem);
                    }
                }
            }
            BaselineArrayHofKind::ForEach => {}
        }
        i += 1;
    };

    vm_ref.jit_depth -= 1;
    vm_ref.jit_closure_obj = prev_cobj;
    vm_ref.jit_closure_uv_ptr = prev_uv;
    vm_ref.current_new_target = prev_nt;
    result_bits
}

extern "C" fn baseline_array_some1_method(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    baseline_array_hof_exec(vm, arr_bits, cb_bits, BaselineArrayHofKind::Some)
}

extern "C" fn baseline_array_every1_method(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    baseline_array_hof_exec(vm, arr_bits, cb_bits, BaselineArrayHofKind::Every)
}

extern "C" fn baseline_array_find1_method(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    baseline_array_hof_exec(vm, arr_bits, cb_bits, BaselineArrayHofKind::Find)
}

extern "C" fn baseline_array_filter1_method(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    baseline_array_hof_exec(vm, arr_bits, cb_bits, BaselineArrayHofKind::Filter)
}

extern "C" fn baseline_array_for_each1_method(vm: *mut Vm, arr_bits: u64, cb_bits: u64) -> u64 {
    baseline_array_hof_exec(vm, arr_bits, cb_bits, BaselineArrayHofKind::ForEach)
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
    let callee_val = Value::from_obj_id(oid);
    let (native_name, native_func) = match vm_ref.heap.native_fns.get(hdr.extra as usize) {
        Some(nf) => (Some(nf.name), Some(nf.func)),
        None => (None, None),
    };
    let is_str_proto_fn = |name: &str| -> bool {
        let Some(na) = native_name else { return false };
        vm_ref.interner.resolve(na) == name
            && vm_ref.heap.string_proto != INVALID_OBJ
            && vm_ref.heap.get_own_prop(vm_ref.heap.string_proto, na) == Some(callee_val)
    };
    let is_wm_proto_fn = |atom: Atom| -> bool {
        native_name == Some(atom)
            && vm_ref.heap.weak_map_proto != INVALID_OBJ
            && vm_ref.heap.get_own_prop(vm_ref.heap.weak_map_proto, atom) == Some(callee_val)
    };
    let is_obj_get_proto = || -> bool {
        native_name == Some(atoms::GET_PROTOTYPE_OF)
            && vm_ref
                .get_global(atoms::OBJECT)
                .and_then(Value::as_obj_id)
                .and_then(|o| vm_ref.heap.get_own_prop(o, atoms::GET_PROTOTYPE_OF))
                == Some(callee_val)
    };
    let is_arr_join = || -> bool {
        let Some(na) = native_name else { return false };
        vm_ref.interner.resolve(na) == "join"
            && vm_ref.heap.array_proto != INVALID_OBJ
            && vm_ref.heap.get_own_prop(vm_ref.heap.array_proto, na) == Some(callee_val)
    };
    let is_math_fn = |name: &str| -> bool {
        let Some(na) = native_name else { return false };
        if vm_ref.interner.resolve(na) != name {
            return false;
        }
        let Some(math_atom) = vm_ref.interner.lookup("Math") else {
            return false;
        };
        vm_ref
            .get_global(math_atom)
            .and_then(Value::as_obj_id)
            .and_then(|m| vm_ref.heap.get_own_prop(m, na))
            == Some(callee_val)
    };
    let hit: Option<usize> = if is_method {
        match argc {
            0 => {
                if oid == vm_ref.orig_array_pop_oid {
                    Some(jit_array_pop_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_char_code_at_oid {
                    Some(jit_str_char_code_at_method_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_slice_oid {
                    Some(jit_str_slice2_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_slice_oid {
                    Some(jit_array_slice_fast as *const () as usize)
                } else if is_str_proto_fn("substring") {
                    Some(baseline_str_substring_method as *const () as usize)
                } else if is_str_proto_fn("substr") {
                    Some(baseline_str_substr_method as *const () as usize)
                } else if is_str_proto_fn("trim") {
                    Some(jit_str_trim_fast as *const () as usize)
                } else if is_str_proto_fn("toLowerCase") {
                    Some(jit_str_to_lower_fast as *const () as usize)
                } else if is_str_proto_fn("charAt") {
                    Some(baseline_str_char_at_method as *const () as usize)
                } else if is_str_proto_fn("codePointAt") {
                    Some(baseline_str_code_point_at_method as *const () as usize)
                } else if is_arr_join() {
                    Some(baseline_arr_join_method as *const () as usize)
                } else if let (Some(na), Some(nf)) = (native_name, native_func) {
                    match vm_ref.interner.resolve(na) {
                        "some" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).some) => {
                            Some(baseline_array_some1_method as *const () as usize)
                        }
                        "every" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).every) => {
                            Some(baseline_array_every1_method as *const () as usize)
                        }
                        "find" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).find) => {
                            Some(baseline_array_find1_method as *const () as usize)
                        }
                        "filter" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).filter) => {
                            Some(baseline_array_filter1_method as *const () as usize)
                        }
                        "forEach" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).for_each) => {
                            Some(baseline_array_for_each1_method as *const () as usize)
                        }
                        _ => None,
                    }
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
                } else if oid == vm_ref.orig_map_has_oid {
                    Some(jit_map_has_fast as *const () as usize)
                } else if oid == vm_ref.orig_set_has_oid {
                    Some(jit_set_has_fast as *const () as usize)
                } else if oid == vm_ref.orig_set_add_oid {
                    Some(jit_set_add_fast as *const () as usize)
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
                } else if oid == vm_ref.orig_object_entries_oid {
                    Some(baseline_object_entries_method as *const () as usize)
                } else if oid == vm_ref.orig_object_values_oid {
                    Some(baseline_object_values_method as *const () as usize)
                } else if oid == vm_ref.orig_object_create_oid {
                    Some(baseline_object_create_method as *const () as usize)
                } else if oid == vm_ref.orig_obj_has_own_prop_oid {
                    Some(jit_object_has_own_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_slice_oid {
                    Some(jit_array_slice_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_includes_oid {
                    Some(jit_array_includes1_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_index_of_oid {
                    Some(jit_array_index_of1_fast as *const () as usize)
                } else if oid == vm_ref.orig_reflect_own_keys_oid {
                    Some(baseline_reflect_own_keys_method as *const () as usize)
                } else if oid == vm_ref.orig_str_match_oid {
                    Some(jit_str_match_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_split_oid {
                    Some(jit_str_split1_fast as *const () as usize)
                } else if oid == vm_ref.orig_weak_map_get_oid {
                    Some(baseline_weak_map_get_method as *const () as usize)
                } else if is_str_proto_fn("substring") {
                    Some(baseline_str_substring_method as *const () as usize)
                } else if is_str_proto_fn("substr") {
                    Some(baseline_str_substr_method as *const () as usize)
                } else if is_str_proto_fn("charAt") {
                    Some(baseline_str_char_at_method as *const () as usize)
                } else if is_str_proto_fn("codePointAt") {
                    Some(baseline_str_code_point_at_method as *const () as usize)
                } else if is_str_proto_fn("includes") {
                    Some(baseline_str_includes_method as *const () as usize)
                } else if is_str_proto_fn("endsWith") {
                    Some(jit_str_ends_with_fast as *const () as usize)
                } else if is_wm_proto_fn(atoms::GET) {
                    Some(baseline_weak_map_get_method as *const () as usize)
                } else if is_wm_proto_fn(atoms::HAS) {
                    Some(baseline_weak_map_has_method as *const () as usize)
                } else if is_obj_get_proto() {
                    Some(baseline_object_get_proto_method as *const () as usize)
                } else if is_arr_join() {
                    Some(baseline_arr_join_method as *const () as usize)
                } else if let (Some(na), Some(nf)) = (native_name, native_func) {
                    match vm_ref.interner.resolve(na) {
                        "some" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).some) => {
                            Some(baseline_array_some1_method as *const () as usize)
                        }
                        "every" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).every) => {
                            Some(baseline_array_every1_method as *const () as usize)
                        }
                        "find" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).find) => {
                            Some(baseline_array_find1_method as *const () as usize)
                        }
                        "filter" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).filter) => {
                            Some(baseline_array_filter1_method as *const () as usize)
                        }
                        "forEach" if std::ptr::fn_addr_eq(nf, orig_array_hof_ptrs(vm_ref).for_each) => {
                            Some(baseline_array_for_each1_method as *const () as usize)
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            }
            2 => {
                if oid == vm_ref.orig_map_set_oid {
                    Some(jit_map_set_fast as *const () as usize)
                } else if oid == vm_ref.orig_array_push_oid {
                    Some(baseline_array_push2_method as *const () as usize)
                } else if oid == vm_ref.orig_str_slice_oid {
                    Some(jit_str_slice2_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_index_of_oid {
                    Some(jit_str_index_of_from_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_starts_with_oid {
                    Some(jit_str_starts_with_pos_fast as *const () as usize)
                } else if oid == vm_ref.orig_str_replace_oid {
                    Some(jit_str_replace_fast as *const () as usize)
                } else if oid == vm_ref.orig_object_assign_oid {
                    Some(baseline_object_assign2_method as *const () as usize)
                } else if oid == vm_ref.orig_object_has_own_oid {
                    Some(baseline_object_has_own_method as *const () as usize)
                } else if oid == vm_ref.orig_array_slice_oid {
                    Some(jit_array_slice_fast as *const () as usize)
                } else if oid == vm_ref.orig_weak_map_set_oid {
                    Some(baseline_weak_map_set_method as *const () as usize)
                } else if is_str_proto_fn("substring") {
                    Some(baseline_str_substring_method as *const () as usize)
                } else if is_str_proto_fn("substr") {
                    Some(baseline_str_substr_method as *const () as usize)
                } else if is_str_proto_fn("includes") {
                    Some(baseline_str_includes_method as *const () as usize)
                } else if is_str_proto_fn("replaceAll") {
                    Some(jit_str_replace_all_fast as *const () as usize)
                } else if is_wm_proto_fn(atoms::SET_FN) {
                    Some(baseline_weak_map_set_method as *const () as usize)
                } else if is_math_fn("max") {
                    Some(baseline_math_max2_method as *const () as usize)
                } else if is_math_fn("min") {
                    Some(baseline_math_min2_method as *const () as usize)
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
        } else if oid == vm_ref.orig_object_entries_oid {
            Some(jit_object_entries_fast as *const () as usize)
        } else if oid == vm_ref.orig_object_values_oid {
            Some(jit_object_values_fast as *const () as usize)
        } else if oid == vm_ref.orig_reflect_own_keys_oid {
            Some(jit_reflect_own_keys_fast as *const () as usize)
        } else if is_obj_get_proto() {
            Some(baseline_object_get_proto_fast as *const () as usize)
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
    let oid = vm_ref.heap.alloc_closure_from_slice(target_chunk, &[]);
    vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
    vm_ref.objects_len = vm_ref.heap.objects.len();
    vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
    vm_ref.poll_jit_gc_request();
    Value::from_obj_id(oid).bits()
}

/// 4-way runtime inline cache cell for `Op::GetProp` (inline own, overflow own, proto data,
/// cached proto `TAG_OBJ` method constant, & direct proto getter). Fits in an exact 64-byte L1 line!
///
/// Encoding of `offs[w]`:
/// - `0x0000_0000 | byte_off`: inline own slot byte offset (`16..=56`).
/// - `0x8000_0000 | ov_idx`: overflow own slot element index (`ov_idx = off & 0x7FFF_FFFF`).
/// - `0x4000_0000 | slot`: prototype data/missing lookup (guarded by `vm.proto_epoch == epoch`).
/// - `0x6000_0000`: cached prototype `TAG_OBJ` callable constant (`proto_oids[w] = fn_oid`,
///   guarded by `vm.ic_valid_epoch == getter_epoch`).
/// - `0xC000_0000 | getter_chunk_idx`: prototype JS getter direct call (`proto_oids[w] = getter_oid`,
///   guarded by `vm.ic_valid_epoch == getter_epoch`).
#[derive(Clone, Copy)]
#[repr(C)]
pub struct PropIcCell {
    pub shapes: [u32; 4],
    pub offs: [u32; 4],
    pub proto_oids: [u32; 4],
    pub epoch: u64,
    pub getter_epoch: u64,
}

const _: () = assert!(std::mem::size_of::<PropIcCell>() == 64);
const _: () = assert!(std::mem::offset_of!(PropIcCell, shapes) == 0);
const _: () = assert!(std::mem::offset_of!(PropIcCell, offs) == 16);
const _: () = assert!(std::mem::offset_of!(PropIcCell, proto_oids) == 32);
const _: () = assert!(std::mem::offset_of!(PropIcCell, epoch) == 48);
const _: () = assert!(std::mem::offset_of!(PropIcCell, getter_epoch) == 56);

impl PropIcCell {
    pub const EMPTY: Self = Self {
        shapes: [u32::MAX; 4],
        offs: [0; 4],
        proto_oids: [u32::MAX; 4],
        epoch: 0,
        getter_epoch: u64::MAX,
    };

    #[inline(always)]
    fn insert_mru(&mut self, shape: u32, off: u32, proto_oid: u32, epoch: u64) {
        if (off & 0xE000_0000) == 0x4000_0000 && self.epoch != epoch {
            // Prototype epoch bumped: invalidate any stale prototype data/missing entries.
            for i in 0..4 {
                if (self.offs[i] & 0xE000_0000) == 0x4000_0000 {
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

    #[inline(always)]
    fn insert_ic_epoch_mru(
        &mut self,
        shape: u32,
        off: u32,
        target_oid: u32,
        ic_valid_epoch: u64,
    ) {
        if self.getter_epoch != ic_valid_epoch {
            for i in 0..4 {
                let tag = self.offs[i] & 0xE000_0000;
                if (self.offs[i] & 0xC000_0000) == 0xC000_0000 || tag == 0x6000_0000 {
                    self.shapes[i] = u32::MAX;
                    self.offs[i] = 0;
                    self.proto_oids[i] = u32::MAX;
                }
            }
            self.getter_epoch = ic_valid_epoch;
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
        self.proto_oids[0] = target_oid;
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
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
#[repr(C)]
pub struct ObjLitIcCell {
    pub shape: u32,
}

const _: () = assert!(std::mem::size_of::<ObjLitIcCell>() == 4);
const _: () = assert!(std::mem::offset_of!(ObjLitIcCell, shape) == 0);

impl ObjLitIcCell {
    pub const EMPTY: Self = Self { shape: u32::MAX };
}

/// Shared per-`BaselineJit` guard cell proving that `String.prototype[Symbol.iterator]` and
/// `%IteratorPrototype%` / `Object.prototype` `{next, return}` are completely unmodified for
/// `(vm_id, ckpt_epoch, proto_epoch)`. Checked inline by zero-alloc stack ASCII string iterators!
#[repr(C)]
pub struct StrIterCleanCell {
    pub vm_id: u64,
    pub ckpt_epoch: u64,
    pub proto_epoch: u64,
}

const _: () = assert!(std::mem::size_of::<StrIterCleanCell>() == 24);
const _: () = assert!(std::mem::offset_of!(StrIterCleanCell, vm_id) == 0);
const _: () = assert!(std::mem::offset_of!(StrIterCleanCell, ckpt_epoch) == 8);
const _: () = assert!(std::mem::offset_of!(StrIterCleanCell, proto_epoch) == 16);

#[allow(dead_code)]
impl StrIterCleanCell {
    pub const EMPTY: Self = Self {
        vm_id: 0,
        ckpt_epoch: u64::MAX,
        proto_epoch: u64::MAX,
    };
}

fn orig_str_iter_fn(vm: &Vm, sa: Atom) -> NativeFnPtr {
    static FN: OnceLock<NativeFnPtr> = OnceLock::new();
    if let Some(&f) = FN.get() {
        return f;
    }
    if vm.proto_epoch == 1 && vm.heap.string_proto != INVALID_OBJ {
        let sp = vm.heap.string_proto;
        if !vm.heap.accessors.contains_key(&(sp, sa)) {
            if let Some(oid) = vm.heap.get_own_prop(sp, sa).and_then(Value::as_obj_id) {
                if let Some(obj) = vm.heap.objects.get(oid as usize) {
                    if obj.kind == ObjKind::NativeFn && obj.extra != NO_EXTRA {
                        if let Some(nf) = vm.heap.native_fns.get(obj.extra as usize) {
                            let f = nf.func;
                            return *FN.get_or_init(|| f);
                        }
                    }
                }
            }
        }
    }
    *FN.get_or_init(|| {
        let mut tmp = Vm::new();
        let sym_id = tmp
            .well_known_symbol_id("iterator")
            .expect("Symbol.iterator");
        let sa = tmp.symbol_key_atom(sym_id);
        let oid = tmp
            .heap
            .get_own_prop(tmp.heap.string_proto, sa)
            .and_then(Value::as_obj_id)
            .expect("String.prototype[Symbol.iterator]");
        tmp.heap.native_fns[tmp.heap.objects[oid as usize].extra as usize].func
    })
}

#[cold]
fn try_warm_str_iter_clean_cell(vm: &mut Vm, cell: &mut StrIterCleanCell) {
    let sp = vm.heap.string_proto;
    let ip = vm.heap.iterator_proto;
    let op = vm.heap.object_proto;
    if sp == INVALID_OBJ || ip == INVALID_OBJ || op == INVALID_OBJ {
        return;
    }
    let Some(sym_id) = vm.well_known_symbol_id("iterator") else {
        return;
    };
    let sa = vm.symbol_key_atom(sym_id);
    if vm.heap.accessors.contains_key(&(sp, sa)) {
        return;
    }
    let Some(iter_oid) = vm.heap.get_own_prop(sp, sa).and_then(Value::as_obj_id) else {
        return;
    };
    let iter_obj = vm.heap.objects[iter_oid as usize];
    if iter_obj.kind != ObjKind::NativeFn || iter_obj.extra == NO_EXTRA {
        return;
    }
    if !std::ptr::fn_addr_eq(
        vm.heap.native_fns[iter_obj.extra as usize].func,
        orig_str_iter_fn(vm, sa),
    ) {
        return;
    }
    if vm.heap.get_proto(ip) != op {
        return;
    }
    let ret_atom = vm.interner.intern("return");
    for proto_oid in [ip, op] {
        if vm.heap.get_own_prop(proto_oid, atoms::NEXT).is_some()
            || vm.heap.accessors.contains_key(&(proto_oid, atoms::NEXT))
            || vm.heap.get_own_prop(proto_oid, ret_atom).is_some()
            || vm.heap.accessors.contains_key(&(proto_oid, ret_atom))
        {
            return;
        }
    }
    vm.heap.mark_as_proto(sp);
    vm.heap.mark_as_proto(ip);
    vm.heap.mark_as_proto(op);
    cell.vm_id = vm.vm_instance_id;
    cell.ckpt_epoch = vm_ckpt_epoch(vm);
    cell.proto_epoch = vm.proto_epoch;
}

/// Materialize an active zero-alloc stack iterator (either dense `TAG_OBJ` Array or ASCII `TAG_STR`
/// String) into a real heap `ObjKind::Iterator` at its exact current index `idx`.
pub extern "C" fn baseline_materialize_fast_iter(
    vm: *mut Vm,
    iterable_bits: u64,
    idx: u64,
) -> u64 {
    if let Some(sid) = Value::from_bits(iterable_bits).as_str_id() {
        let vm_ref = unsafe { &mut *vm };
        let iter_oid = vm_ref.heap.alloc_iter(IterKind::String(sid));
        let iid = vm_ref.heap.objects[iter_oid as usize].extra as usize;
        vm_ref.heap.iters[iid].index = idx as usize;
        vm_ref.sync_jit_ptrs();
        return Value::from_obj_id(iter_oid).bits();
    }
    jit_materialize_array_iter(vm, iterable_bits, idx)
}

/// Cold `Op::IterInit` fallback for `fast_iter_slot` sites: warms `StrIterCleanCell` on the first
/// `TAG_STR` encounter (so all subsequent `let [a, b] = str` / `for (const ch of str)` run 100%
/// inline with zero allocations and zero C-ABI calls!) and falls back to `baseline_iter_init`.
pub extern "C" fn baseline_iter_init_warm(
    vm: *mut Vm,
    iterable_bits: u64,
    cell_ptr: *mut StrIterCleanCell,
) -> u64 {
    if Value::from_bits(iterable_bits).is_str() && !cell_ptr.is_null() {
        let vm_ref = unsafe { &mut *vm };
        let cell = unsafe { &mut *cell_ptr };
        try_warm_str_iter_clean_cell(vm_ref, cell);
    }
    baseline_iter_init(vm, iterable_bits)
}

/// RAII unregister token for compiled `BaselineGenFn` entries so dropping `BaselineJit` or calling
/// `forget_chunks_from` automatically purges all entries before/as `ExecMem` unmaps.
pub struct GenRegToken {
    pub(crate) chunk_idx: u32,
    pub(crate) token: u64,
}

impl Drop for GenRegToken {
    fn drop(&mut self) {
        if self.token != 0 {
            unregister_gen_entry(self.token);
        }
    }
}

/// Maximum child generator registers handled by the inline x86-64 `FusedYsIcCell` fast path.
pub const INLINE_YS_MAX_REGS: usize = 64;
/// `FusedYsIcCell.flags` bit 0: child generator is strict/arrow (no sloppy `this` boxing needed).
pub const FUSED_YS_FLAG_STRICT_OR_ARROW: u32 = 1 << 0;
/// `FusedYsIcCell.flags` bit 1: child generator prologue has non-zero `empty`/`this`/`undef` masks.
pub const FUSED_YS_FLAG_HAS_MASKS: u32 = 1 << 1;
/// `FusedYsIcCell.flags` bit 2: child generator may create closures capturing its locals.
pub const FUSED_YS_FLAG_HAS_CAPTURED_LOCALS: u32 = 1 << 2;

/// Per-site monomorphic inline cache for fused `Call`/`CallThis` + `Op::YieldStar` inside
/// `CompileMode::Generator`. Cache line 0 (`0..64`) holds all hot guard & direct-call fields;
/// cache line 1 (`64..104`) is only touched on cold yield materialization or prologue masks.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FusedYsIcCell {
    pub ic_valid_epoch: u64,          // 0
    pub callee_bits: u64,             // 8
    pub expected_proto_val_bits: u64, // 16
    pub fn_addr: u64,                 // 24
    pub uv_ptr: u64,                  // 32
    pub callee_oid: u32,              // 40
    pub callee_shape: u32,            // 44
    pub init_pc: u32,                 // 48
    pub flags: u32,                   // 52
    pub req_regs: u16,                // 56
    pub param_count: u16,             // 58
    pub proto_byte_off: u32,          // 60 (0 if absent; 16 + slot*8 if inline)
    pub child_chunk: u32,             // 64
    pub child_gen_proto: u32,         // 68
    pub child_gen_shape: u32,         // 72
    pub _pad: u32,                    // 76
    pub empty_reg_mask: u64,          // 80
    pub this_reg_mask: u64,           // 88
    pub undef_param_mask: u64,        // 96
}

const _: () = assert!(std::mem::size_of::<FusedYsIcCell>() == 104);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, ic_valid_epoch) == 0);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, callee_bits) == 8);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, expected_proto_val_bits) == 16);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, fn_addr) == 24);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, uv_ptr) == 32);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, callee_oid) == 40);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, callee_shape) == 44);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, init_pc) == 48);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, flags) == 52);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, req_regs) == 56);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, param_count) == 58);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, proto_byte_off) == 60);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, empty_reg_mask) == 80);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, this_reg_mask) == 88);
const _: () = assert!(std::mem::offset_of!(FusedYsIcCell, undef_param_mask) == 96);

impl FusedYsIcCell {
    pub const EMPTY: Self = Self {
        ic_valid_epoch: u64::MAX,
        callee_bits: Value::EMPTY.bits(),
        expected_proto_val_bits: 0,
        fn_addr: 0,
        uv_ptr: 0,
        callee_oid: INVALID_OBJ,
        callee_shape: u32::MAX,
        init_pc: 0,
        flags: 0,
        req_regs: 0,
        param_count: 0,
        proto_byte_off: 0,
        child_chunk: u32::MAX,
        child_gen_proto: INVALID_OBJ,
        child_gen_shape: u32::MAX,
        _pad: 0,
        empty_reg_mask: 0,
        this_reg_mask: 0,
        undef_param_mask: 0,
    };
}

/// Out-parameter bundle passed in `R9` to `baseline_gen_call_yield_star_fill_ic`.
#[repr(C)]
pub struct FusedYsCallOut {
    pub status_and_argc: u64,
    pub cell_ptr: *mut FusedYsIcCell,
}

const _: () = assert!(std::mem::offset_of!(FusedYsCallOut, status_and_argc) == 0);
const _: () = assert!(std::mem::offset_of!(FusedYsCallOut, cell_ptr) == 8);

/// Open-addressed `str_id` hash table header for O(1) interned-string `switch` dispatch in
/// `kodra-baseline`. Guarded by `vm.heap.total_gc_runs == gc_gen` (which bumps on every GC AND
/// every `RequestCheckpoint::restore`!).
///
/// The inline `[u64; mask + 1]` table immediately follows this 32-byte header inside the chunk's
/// contiguous per-VM `ChunkIcSlab` (at byte offset `+32`, each slot `(case_idx << 32) | sid`,
/// `u64::MAX` = empty). `const_indices_ptr` points into immutable chunk metadata that strictly
/// outlives every VM slab.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StrSwitchCell {
    pub gc_gen: u64,
    pub const_indices_ptr: *const u32,
    pub mask: u32,
    pub num_cases: u32,
    pub chunk_idx: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<StrSwitchCell>() == 32);
const _: () = assert!(std::mem::offset_of!(StrSwitchCell, gc_gen) == 0);
const _: () = assert!(std::mem::offset_of!(StrSwitchCell, const_indices_ptr) == 8);
const _: () = assert!(std::mem::offset_of!(StrSwitchCell, mask) == 16);

impl StrSwitchCell {
    pub fn table_len_for(num_cases: usize) -> usize {
        (num_cases.saturating_mul(2)).next_power_of_two().clamp(8, 256)
    }

    pub fn new_header(chunk_idx: u32, const_indices_ptr: *const u32, num_cases: usize) -> Self {
        let table_len = Self::table_len_for(num_cases);
        Self {
            gc_gen: u64::MAX,
            const_indices_ptr,
            mask: (table_len - 1) as u32,
            num_cases: num_cases as u32,
            chunk_idx,
            _pad: 0,
        }
    }
}

/// Lazy / post-GC initializer for inline-slab `StrSwitchCell`.
#[cold]
pub extern "C" fn baseline_str_switch_init(vm: *mut Vm, cell_ptr: *mut StrSwitchCell) {
    let vm_ref = unsafe { &mut *vm };
    let cell = unsafe { &mut *cell_ptr };
    let mask = cell.mask as usize;
    let table_len = mask + 1;
    let table_buf = unsafe {
        std::slice::from_raw_parts_mut((cell_ptr as *mut u8).add(32) as *mut u64, table_len)
    };
    table_buf.fill(u64::MAX);
    let const_indices =
        unsafe { std::slice::from_raw_parts(cell.const_indices_ptr, cell.num_cases as usize) };
    let chunk_idx = cell.chunk_idx as usize;
    for (case_idx, &ci) in const_indices.iter().enumerate() {
        let sid = {
            let Some(Constant::Str(s)) = vm_ref
                .program
                .chunks
                .get(chunk_idx)
                .and_then(|c| c.consts.get(ci as usize))
            else {
                continue;
            };
            let s_owned = s.clone();
            vm_ref.heap.alloc_str(&s_owned)
        };
        let mut slot = ((sid.wrapping_mul(0x9E37_79B1)) >> 16) as usize & mask;
        loop {
            if table_buf[slot] == u64::MAX {
                table_buf[slot] = ((case_idx as u64) << 32) | (sid as u64);
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    cell.gc_gen = vm_ref.heap.total_gc_runs as u64;
}

// ============================================================================
// Lifetime-safe `BaselineGenFn` Registry & Lock-Free Thread-Local Fast Cache
// ============================================================================

static GEN_REG_NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
static GEN_REG_DROP_EPOCH: AtomicU64 = AtomicU64::new(1);

const FUSED_FLAG_STRICT_OR_ARROW: u8 = 1 << 0;
const FUSED_FLAG_NEEDS_ACTIVE_STACK: u8 = 1 << 1;
const FUSED_FLAG_HAS_CAPTURED_LOCALS: u8 = 1 << 2;

#[inline(always)]
fn vm_ckpt_epoch(vm: &Vm) -> u64 {
    vm.ckpt_delta_restores.wrapping_add(vm.ckpt_full_restores)
}

struct GenRegTable {
    by_key: HashMap<(u64, usize), (usize, u16, u64)>,
    by_token: HashMap<u64, (u64, usize)>,
}

fn gen_registry() -> &'static Mutex<GenRegTable> {
    static REG: OnceLock<Mutex<GenRegTable>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(GenRegTable {
            by_key: HashMap::new(),
            by_token: HashMap::new(),
        })
    })
}

const GEN_TL_CACHE_LEN: usize = 128;
const GEN_TL_CACHE_MASK: usize = GEN_TL_CACHE_LEN - 1;

#[derive(Clone, Copy)]
struct GenTlCacheSlot {
    vm_id: u64,
    code_key: usize,
    drop_epoch: u64,
    fn_addr: usize,
    num_regs: u16,
}

impl GenTlCacheSlot {
    const EMPTY: Self = Self {
        vm_id: 0,
        code_key: 0,
        drop_epoch: 0,
        fn_addr: 0,
        num_regs: 0,
    };
}

const FUSED_CALLEE_CACHE_LEN: usize = 128;
const FUSED_CALLEE_CACHE_MASK: usize = FUSED_CALLEE_CACHE_LEN - 1;

#[derive(Clone, Copy)]
struct FusedCalleeSlot {
    vm_id: u64,
    ckpt_epoch: u64,
    ic_valid_epoch: u64,
    drop_epoch: u64,
    acc_len: usize,
    fn_addr: usize,
    expected_proto_val_bits: u64,
    /// Precomputed prologue masks over child registers `0..req` (`req <= 64`):
    /// eliminates bytecode prologue rescanning on every hot `yield* child(...)` call!
    empty_reg_mask: u64,
    this_reg_mask: u64,
    undef_param_mask: u64,
    callee_oid: u32,
    callee_shape: u32,
    child_chunk: u32,
    child_gen_proto: u32,
    child_gen_shape: u32,
    proto_slot: u16,
    req: u16,
    init_pc: u16,
    param_count: u16,
    flags: u8,
}

impl FusedCalleeSlot {
    const EMPTY: Self = Self {
        vm_id: 0,
        ckpt_epoch: u64::MAX,
        ic_valid_epoch: u64::MAX,
        drop_epoch: 0,
        acc_len: usize::MAX,
        fn_addr: 0,
        expected_proto_val_bits: 0,
        empty_reg_mask: 0,
        this_reg_mask: 0,
        undef_param_mask: 0,
        callee_oid: INVALID_OBJ,
        callee_shape: u32::MAX,
        child_chunk: 0,
        child_gen_proto: INVALID_OBJ,
        child_gen_shape: u32::MAX,
        proto_slot: u16::MAX,
        req: 0,
        init_pc: 0,
        param_count: 0,
        flags: 0,
    };
}

#[derive(Clone, Copy)]
struct GenProtoCleanCache {
    vm_id: u64,
    ckpt_epoch: u64,
    gen_proto: u32,
    proto_epoch: u64,
    acc_len: usize,
    sym_iter_atom: Atom,
    no_gen_meta_accessors: bool,
}

impl GenProtoCleanCache {
    const EMPTY: Self = Self {
        vm_id: 0,
        ckpt_epoch: u64::MAX,
        gen_proto: INVALID_OBJ,
        proto_epoch: u64::MAX,
        acc_len: usize::MAX,
        sym_iter_atom: atoms::EMPTY,
        no_gen_meta_accessors: false,
    };
}

#[derive(Clone, Copy)]
struct ActiveGenFrame {
    regs_ptr: usize,
    gid: usize,
    pending_ys_bits: u64,
}

impl ActiveGenFrame {
    const EMPTY: Self = Self {
        regs_ptr: 0,
        gid: usize::MAX,
        pending_ys_bits: Value::EMPTY.bits(),
    };
}

const GEN_REGS_CACHE_LEN: usize = 1024;
const GEN_REGS_CACHE_MASK: usize = GEN_REGS_CACHE_LEN - 1;
const PARENT_GEN_MRU_LEN: usize = 8;
const ACTIVE_GEN_STACK_LEN: usize = 64;
const INTERNAL_YS_POOL_LEN: usize = 64;
const INTERNAL_YS_TAG_LEN: usize = 256;
const INTERNAL_YS_TAG_MASK: usize = INTERNAL_YS_TAG_LEN - 1;
const GEN_REGS_POOL_CAP: usize = 64;
const GEN_REGS_MAX_RETAIN_CAP: usize = 64;

#[derive(Clone, Copy)]
struct IdleYsEntry {
    owner_root_oid: u32,
    oid: u32,
    gid: u32,
}

impl IdleYsEntry {
    const EMPTY: Self = Self {
        owner_root_oid: INVALID_OBJ,
        oid: INVALID_OBJ,
        gid: 0,
    };
}

#[derive(Clone, Copy)]
struct ActiveYsTag {
    oid: u32,
    gid: u32,
    owner_root_oid: u32,
    stamp: u64,
}

impl ActiveYsTag {
    const EMPTY: Self = Self {
        oid: INVALID_OBJ,
        gid: 0,
        owner_root_oid: INVALID_OBJ,
        stamp: 0,
    };
}

/// Zero-malloc per-VM recycler for non-escaping internal `yield*` child generators AND cleared
/// `saved_regs` `Vec<Value>` buffers:
/// - Eliminates per-token `Vec<Value>` `malloc`/`free` AND per-token `JsObject`/`GeneratorData`
///   allocation in chained `yield*` pipelines (e.g. Lexer -> Parser -> Composer).
/// - 100% GC- & `RequestCheckpoint`-sound: every `idle` entry is scoped to `(vm_key, gc_gen,
///   proto_epoch, owner_root_oid)`, verified live/Completed/unmodified before reuse, flushed when
///   `owner_root_oid` completes, and marks dirty cards on in-place reuse.
struct InternalYsPool {
    vm_id: u64,
    ckpt_epoch: u64,
    gc_gen: u64,
    proto_epoch: u64,
    idle_len: usize,
    idle: [IdleYsEntry; INTERNAL_YS_POOL_LEN],
    regs_pool: Vec<Vec<Value>>,
}

impl InternalYsPool {
    const fn new() -> Self {
        Self {
            vm_id: 0,
            ckpt_epoch: u64::MAX,
            gc_gen: u64::MAX,
            proto_epoch: u64::MAX,
            idle_len: 0,
            idle: [IdleYsEntry::EMPTY; INTERNAL_YS_POOL_LEN],
            regs_pool: Vec::new(),
        }
    }

    #[inline(always)]
    fn stamp(vm_id: u64, ckpt_epoch: u64, gc_gen: u64, proto_epoch: u64) -> u64 {
        vm_id
            ^ ckpt_epoch.wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ gc_gen.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ proto_epoch.wrapping_mul(0xBF58_476D_1CE4_E5B9)
    }

    #[inline(always)]
    fn sync_epoch(&mut self, vm_id: u64, ckpt_epoch: u64, gc_gen: u64, proto_epoch: u64) {
        if self.vm_id != vm_id
            || self.ckpt_epoch != ckpt_epoch
            || self.gc_gen != gc_gen
            || self.proto_epoch != proto_epoch
        {
            self.vm_id = vm_id;
            self.ckpt_epoch = ckpt_epoch;
            self.gc_gen = gc_gen;
            self.proto_epoch = proto_epoch;
            self.idle_len = 0;
        }
    }

    #[inline]
    fn take_regs_buf(&mut self, req: usize) -> Vec<Value> {
        if let Some(mut v) = self.regs_pool.pop() {
            v.clear();
            if v.capacity() < req {
                v.reserve(req);
            }
            v
        } else {
            Vec::with_capacity(req)
        }
    }

    #[inline]
    fn return_regs_buf(&mut self, mut v: Vec<Value>) {
        v.clear();
        let cap = v.capacity();
        if cap > 0 && cap <= GEN_REGS_MAX_RETAIN_CAP && self.regs_pool.len() < GEN_REGS_POOL_CAP {
            self.regs_pool.push(v);
        }
    }
}

const FAST_YS_SLOTS_LEN: usize = 16;

/// Lock-free conservative bitmap marking chunk indices (`chunk_idx & 1023`) whose compiled
/// sync generator contains `Op::YieldStar`. Lets non-`yield*` 1-deep generators skip
/// `ActiveGenRootGuard` TLS writes completely while staying 100% sound across VMs.
static GEN_HAS_YS_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

#[inline(always)]
fn mark_gen_chunk_has_yield_star(chunk_idx: usize) {
    let idx = chunk_idx & 1023;
    GEN_HAS_YS_BITS[idx >> 6].fetch_or(1u64 << (idx & 63), Ordering::Relaxed);
}

#[inline(always)]
fn gen_chunk_may_have_yield_star(chunk_idx: usize) -> bool {
    let idx = chunk_idx & 1023;
    (GEN_HAS_YS_BITS[idx >> 6].load(Ordering::Relaxed) & (1u64 << (idx & 63))) != 0
}

#[derive(Clone, Copy)]
struct StampCache {
    vm_id: u64,
    ckpt_epoch: u64,
    gc_gen: u64,
    proto_epoch: u64,
    stamp: u64,
}

impl StampCache {
    const EMPTY: Self = Self {
        vm_id: 0,
        ckpt_epoch: u64::MAX,
        gc_gen: u64::MAX,
        proto_epoch: u64::MAX,
        stamp: 0,
    };
}

/// Refresh cached VM fast-header pointers whenever ANY backing storage vector reallocated
/// (including `overflow_headers_ptr`, `array_headers_ptr`, `upvalues_ptr`, `regs_ptr`,
/// `closure_headers_ptr`, `global_slots_ptr` — prevents stale-pointer SIGSEGV on nested JIT /
/// generator resume after free-list reuse grows overflow/array/closure headers).
#[inline(always)]
fn sync_jit_ptrs_if_stale(vm: &mut Vm) {
    if vm.objects_ptr != vm.heap.objects.as_ptr()
        || vm.objects_len != vm.heap.objects.len()
        || vm.strings_ptr != vm.heap.strings.as_ptr()
        || vm.overflow_headers_ptr != vm.heap.overflow_headers.as_ptr()
        || vm.array_headers_ptr != vm.heap.array_headers.as_ptr()
        || vm.upvalues_ptr as *const _ != vm.heap.upvalues.as_ptr()
        || vm.regs_ptr as *const _ != vm.regs.as_ptr()
        || vm.closure_headers_ptr != vm.heap.closure_headers.as_ptr()
        || vm.global_slots_ptr != vm.global_slots.as_ptr()
    {
        vm.sync_jit_ptrs();
    }
}

struct GenHotTls {
    active_root_oid: u32,
    pending_ys_bits: u64,
    stamp_cache: StampCache,
    fast_ys_stamp: u64,
    fast_ys_len: usize,
    fast_ys_slots: [ActiveYsTag; FAST_YS_SLOTS_LEN],
    active_ys_tags: [ActiveYsTag; INTERNAL_YS_TAG_LEN],
}

impl GenHotTls {
    const NEW: Self = Self {
        active_root_oid: INVALID_OBJ,
        pending_ys_bits: Value::EMPTY.bits(),
        stamp_cache: StampCache::EMPTY,
        fast_ys_stamp: 0,
        fast_ys_len: 0,
        fast_ys_slots: [ActiveYsTag::EMPTY; FAST_YS_SLOTS_LEN],
        active_ys_tags: [ActiveYsTag::EMPTY; INTERNAL_YS_TAG_LEN],
    };

    #[inline(always)]
    fn stamp_for(&mut self, vm: &Vm) -> u64 {
        let vm_id = vm.vm_instance_id;
        let ckpt_epoch = vm_ckpt_epoch(vm);
        let gc_gen = vm.heap.total_gc_runs as u64;
        let proto_epoch = vm.proto_epoch;
        let sc = self.stamp_cache;
        if sc.vm_id == vm_id
            && sc.ckpt_epoch == ckpt_epoch
            && sc.gc_gen == gc_gen
            && sc.proto_epoch == proto_epoch
        {
            return sc.stamp;
        }
        let stamp = InternalYsPool::stamp(vm_id, ckpt_epoch, gc_gen, proto_epoch);
        self.stamp_cache = StampCache {
            vm_id,
            ckpt_epoch,
            gc_gen,
            proto_epoch,
            stamp,
        };
        stamp
    }

    /// O(1) LIFO pop of ANY completed non-escaping internal `yield*` child within the same
    /// `(vm_id, ckpt_epoch, gc_gen, proto_epoch)` `stamp` (allows cross-root reuse in lockstep
    /// multi-generator pipelines like `compose -> parse -> lex`!).
    #[inline(always)]
    fn pop_fast_slot(&mut self, stamp: u64) -> Option<ActiveYsTag> {
        if self.fast_ys_stamp == stamp && self.fast_ys_len > 0 {
            self.fast_ys_len -= 1;
            let f = self.fast_ys_slots[self.fast_ys_len];
            self.fast_ys_slots[self.fast_ys_len] = ActiveYsTag::EMPTY;
            return Some(f);
        }
        None
    }

    /// O(1) LIFO push into `fast_ys_slots` within the same `stamp`; if full (`16` slots),
    /// ring-evicts the oldest entry (`slot 0`) so it spills cleanly to `INTERNAL_YS_POOL`.
    #[inline(always)]
    fn push_fast_slot(&mut self, tag: ActiveYsTag, stamp: u64) -> Option<ActiveYsTag> {
        if self.fast_ys_stamp != stamp {
            self.fast_ys_stamp = stamp;
            self.fast_ys_len = 0;
        }
        if self.fast_ys_len < FAST_YS_SLOTS_LEN {
            self.fast_ys_slots[self.fast_ys_len] = tag;
            self.fast_ys_len += 1;
            return None;
        }
        let evicted = self.fast_ys_slots[0];
        self.fast_ys_slots.copy_within(1..FAST_YS_SLOTS_LEN, 0);
        self.fast_ys_slots[FAST_YS_SLOTS_LEN - 1] = tag;
        Some(evicted)
    }
}

struct ActiveGenRootGuard {
    prev: u32,
}

impl ActiveGenRootGuard {
    #[inline(always)]
    fn enter(root_oid: u32) -> Self {
        let prev = GEN_HOT_TLS.with(|cell| unsafe {
            let tls = &mut *cell.get();
            let p = tls.active_root_oid;
            tls.active_root_oid = root_oid;
            p
        });
        Self { prev }
    }
}

impl Drop for ActiveGenRootGuard {
    #[inline(always)]
    fn drop(&mut self) {
        GEN_HOT_TLS.with(|cell| unsafe {
            (*cell.get()).active_root_oid = self.prev;
        });
    }
}

#[inline(always)]
fn hot_tls_take_pending_ys_bits() -> u64 {
    GEN_HOT_TLS.with(|cell| unsafe {
        let tls = &mut *cell.get();
        let b = tls.pending_ys_bits;
        if b != Value::EMPTY.bits() {
            tls.pending_ys_bits = Value::EMPTY.bits();
        }
        b
    })
}

#[inline(always)]
fn hot_tls_set_pending_ys_bits(bits: u64) {
    GEN_HOT_TLS.with(|cell| unsafe {
        (*cell.get()).pending_ys_bits = bits;
    });
}

const GEN_FAST_REGS_LEN: usize = 128;
const GEN_FAST_REGS_MASK: usize = GEN_FAST_REGS_LEN - 1;

#[derive(Clone, Copy)]
struct GenFastRegsSlot {
    fn_addr: usize,
    vm_id: u64,
    drop_epoch: u64,
    num_regs: u16,
}

impl GenFastRegsSlot {
    const EMPTY: Self = Self {
        fn_addr: 0,
        vm_id: 0,
        drop_epoch: 0,
        num_regs: 0,
    };
}

thread_local! {
    static GEN_TL_CACHE: [Cell<GenTlCacheSlot>; GEN_TL_CACHE_LEN] =
        const { [const { Cell::new(GenTlCacheSlot::EMPTY) }; GEN_TL_CACHE_LEN] };
    static GEN_FAST_NUM_REGS: [Cell<GenFastRegsSlot>; GEN_FAST_REGS_LEN] =
        const { [const { Cell::new(GenFastRegsSlot::EMPTY) }; GEN_FAST_REGS_LEN] };
    static FUSED_CALLEE_CACHE: [Cell<FusedCalleeSlot>; FUSED_CALLEE_CACHE_LEN] =
        const { [const { Cell::new(FusedCalleeSlot::EMPTY) }; FUSED_CALLEE_CACHE_LEN] };
    static GEN_PROTO_CLEAN_TL: Cell<GenProtoCleanCache> =
        const { Cell::new(GenProtoCleanCache::EMPTY) };
    static ARRAY_SPECIES_CLEAN_TL: Cell<ArraySpeciesCleanCache> =
        const { Cell::new(ArraySpeciesCleanCache::EMPTY) };
    static PARENT_GEN_MRU: [Cell<(usize, usize)>; PARENT_GEN_MRU_LEN] =
        const { [const { Cell::new((0, usize::MAX)) }; PARENT_GEN_MRU_LEN] };
    static GEN_REGS_CACHE: [Cell<(usize, usize)>; GEN_REGS_CACHE_LEN] =
        const { [const { Cell::new((0, usize::MAX)) }; GEN_REGS_CACHE_LEN] };
    static ACTIVE_GEN_STACK: [Cell<ActiveGenFrame>; ACTIVE_GEN_STACK_LEN] =
        const { [const { Cell::new(ActiveGenFrame::EMPTY) }; ACTIVE_GEN_STACK_LEN] };
    static ACTIVE_GEN_SP: Cell<usize> = const { Cell::new(0) };
    static GEN_HOT_TLS: UnsafeCell<GenHotTls> = const { UnsafeCell::new(GenHotTls::NEW) };
    static INTERNAL_YS_POOL: RefCell<InternalYsPool> = const { RefCell::new(InternalYsPool::new()) };
    static LAZY_PENDING_UPVALUES: RefCell<Vec<(usize, usize, u32)>> = const { RefCell::new(Vec::new()) };
}

/// Only bail out of native generator execution on `vm.gc_requested != 0` when unwinding can
/// actually reach `jit_depth == 0` for `maybe_collect_garbage_safe()` (or when sandbox OOM
/// was triggered). When an outer JIT caller holds `jit_depth > 1`, bailing out cannot trigger
/// GC and would permanently trap inner generators on the slow interpreter path.
#[inline(always)]
fn should_bail_gen_for_gc(vm: &Vm, max_depth_to_bail: usize) -> bool {
    vm.gc_requested != 0 && (vm.jit_depth <= max_depth_to_bail || vm.heap.oom_triggered)
}

#[inline]
fn resolve_sync_gen_shape(vm_ref: &mut Vm, proto: u32) -> u32 {
    if proto == vm_ref.heap.generator_proto && vm_ref.heap.generator_root_shape != 0 {
        vm_ref.heap.generator_root_shape
    } else if proto == vm_ref.heap.async_generator_proto
        && vm_ref.heap.async_generator_root_shape != 0
    {
        vm_ref.heap.async_generator_root_shape
    } else if proto != INVALID_OBJ {
        vm_ref.heap.mark_as_proto(proto);
        vm_ref.heap.shapes.root_for_proto(proto)
    } else if vm_ref.heap.generator_root_shape != 0 {
        vm_ref.heap.generator_root_shape
    } else {
        vm_ref.heap.plain_root_shape
    }
}

#[inline(always)]
fn copy_bits_into_saved_regs(dst: &mut Vec<Value>, src: &[u64]) {
    const _: () = assert!(
        std::mem::size_of::<Value>() == std::mem::size_of::<u64>()
            && std::mem::align_of::<Value>() == std::mem::align_of::<u64>()
    );
    let n = src.len();
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr() as *const Value, dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

/// Allocate (or recycle in-place!) a suspended sync child generator for `baseline_gen_call_yield_star`.
/// Returns `(child_oid, did_alloc_obj)`:
/// - Fast path 1 (zero alloc, zero malloc/free): reuses ANY idle internal `(oid, gid)` from
///   `INTERNAL_YS_POOL` owned by `ACTIVE_GEN_ROOT_OID` when `is_yield_internal && max_heap_bytes == 0`,
///   updating its root generator `shape` in-place (zero-slot, zero-flag, zero-ref object).
/// - Fast path 2 (zero malloc/free): pops from `vm.heap.free_generators` and reuses `saved_regs`
///   capacity in-place (or takes a pre-allocated buffer from `regs_pool`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn alloc_sync_gen_for_yield_star(
    vm_ref: &mut Vm,
    child_gen_proto: u32,
    child_gen_shape: u32,
    callee_oid: u32,
    child_chunk: u32,
    eff_this: u64,
    out_pc: usize,
    out_dst: u16,
    init_slice: &[u64],
    saved_upvalues: Vec<(usize, u32)>,
    yield_star_iter: Option<Value>,
    is_yield_internal: bool,
) -> (u32, bool) {
    let is_simple = saved_upvalues.is_empty() && yield_star_iter.is_none();
    let vm_id = vm_ref.vm_instance_id;
    let ckpt_epoch = vm_ckpt_epoch(vm_ref);
    let gc_gen = vm_ref.heap.total_gc_runs as u64;
    let proto_epoch = vm_ref.proto_epoch;

    if vm_ref.heap.max_heap_bytes == 0 {
        let shape = child_gen_shape;
        let (root_oid, stamp, fast_slot_opt) = if is_yield_internal && saved_upvalues.is_empty() {
            GEN_HOT_TLS.with(|cell| unsafe {
                let tls = &mut *cell.get();
                let r = tls.active_root_oid;
                if r != INVALID_OBJ {
                    let st = tls.stamp_for(vm_ref);
                    let f = tls.pop_fast_slot(st);
                    (r, st, f)
                } else {
                    (INVALID_OBJ, 0, None)
                }
            })
        } else {
            (INVALID_OBJ, 0, None)
        };

        // Fast path 0 & 1: zero-allocation O(1) in-place reuse of ANY completed internal `yield*` child
        // within the same `(vm_id, ckpt_epoch, gc_gen, proto_epoch)` `stamp`!
        if root_oid != INVALID_OBJ {
            let mut reused: Option<(u32, u32)> = None;
            if let Some(mut f) = fast_slot_opt {
                let oid_u = f.oid as usize;
                let gid_u = f.gid as usize;
                if oid_u < vm_ref.heap.objects.len() && gid_u < vm_ref.heap.generators.len() {
                    let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid_u) };
                    let g = unsafe { vm_ref.heap.generators.get_unchecked(gid_u) };
                    if obj.kind == ObjKind::Generator
                        && obj.extra == f.gid
                        && obj.slot_len == 0
                        && obj.overflow == NO_OVERFLOW
                        && obj.flags == 0
                        && g.state == GeneratorState::Completed
                        && g.saved_regs.is_empty()
                    {
                        f.owner_root_oid = root_oid;
                        GEN_HOT_TLS.with(|cell| unsafe {
                            (*cell.get()).active_ys_tags[oid_u & INTERNAL_YS_TAG_MASK] = f;
                        });
                        reused = Some((f.oid, f.gid));
                    }
                }
            }
            if reused.is_none() {
                reused = INTERNAL_YS_POOL.with(|cell| {
                    let mut pool = cell.borrow_mut();
                    pool.sync_epoch(vm_id, ckpt_epoch, gc_gen, proto_epoch);
                    let mut found: Option<(u32, u32)> = None;
                    while pool.idle_len > 0 {
                        pool.idle_len -= 1;
                        let e = pool.idle[pool.idle_len];
                        let oid_u = e.oid as usize;
                        let gid_u = e.gid as usize;
                        if oid_u < vm_ref.heap.objects.len()
                            && gid_u < vm_ref.heap.generators.len()
                        {
                            let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid_u) };
                            let g = unsafe { vm_ref.heap.generators.get_unchecked(gid_u) };
                            if obj.kind == ObjKind::Generator
                                && obj.extra == e.gid
                                && obj.slot_len == 0
                                && obj.overflow == NO_OVERFLOW
                                && obj.flags == 0
                                && g.state == GeneratorState::Completed
                                && g.saved_regs.is_empty()
                            {
                                GEN_HOT_TLS.with(|hcell| unsafe {
                                    (*hcell.get()).active_ys_tags[oid_u & INTERNAL_YS_TAG_MASK] =
                                        ActiveYsTag {
                                            oid: e.oid,
                                            gid: e.gid,
                                            owner_root_oid: root_oid,
                                            stamp,
                                        };
                                });
                                found = Some((e.oid, e.gid));
                                break;
                            }
                        }
                    }
                    found
                });
            }

            if let Some((oid, gid)) = reused {
                unsafe {
                    vm_ref.heap.objects.get_unchecked_mut(oid as usize).shape = shape;
                }
                let g = unsafe { vm_ref.heap.generators.get_unchecked_mut(gid as usize) };
                g.closure_obj = callee_oid;
                g.chunk_idx = child_chunk;
                g.this_val = Value::from_bits(eff_this);
                g.pc = out_pc;
                g.yield_dst = out_dst;
                if g.saved_regs.capacity() > GEN_REGS_MAX_RETAIN_CAP
                    && init_slice.len() <= GEN_REGS_MAX_RETAIN_CAP
                {
                    g.saved_regs.clear();
                    g.saved_regs.shrink_to(GEN_REGS_MAX_RETAIN_CAP);
                }
                copy_bits_into_saved_regs(&mut g.saved_regs, init_slice);
                debug_assert!(g.saved_handlers.is_empty());
                debug_assert!(g.saved_upvalues.is_empty());
                debug_assert!(g.args_obj.is_none());
                debug_assert!(g.saved_args.is_empty());
                debug_assert!(g.pending_finally_stack.is_empty());
                debug_assert!(!g.is_async);
                g.yield_star_iter = yield_star_iter;
                g.yield_star_next = None;
                g.state = GeneratorState::SuspendedYield;
                g.is_simple = is_simple;
                g.cached_clean_shape = shape;
                g.cached_clean_epoch = proto_epoch;
                // Generational GC write barrier: mark card dirty in case `oid` is old-gen!
                if !vm_ref.dirty_cards_ptr.is_null() {
                    unsafe {
                        *vm_ref.dirty_cards_ptr.add(((oid >> 9) & 8191) as usize) = 1;
                    }
                }
                return (oid, false);
            }
        }

        // Fast path 2: pop `free_generators` & reuse its `saved_regs` heap capacity in-place,
        // or take a recycled empty `Vec<Value>` from `regs_pool` (zero `malloc`/`free`!).
        let gid = if let Some(id) = vm_ref.heap.free_generators.pop() {
            let g = unsafe { vm_ref.heap.generators.get_unchecked_mut(id as usize) };
            g.closure_obj = callee_oid;
            g.chunk_idx = child_chunk;
            g.this_val = Value::from_bits(eff_this);
            g.pc = out_pc;
            g.yield_dst = out_dst;
            if g.saved_regs.capacity() > GEN_REGS_MAX_RETAIN_CAP
                && init_slice.len() <= GEN_REGS_MAX_RETAIN_CAP
            {
                g.saved_regs.clear();
                g.saved_regs.shrink_to(GEN_REGS_MAX_RETAIN_CAP);
            }
            copy_bits_into_saved_regs(&mut g.saved_regs, init_slice);
            g.saved_handlers.clear();
            g.saved_upvalues = saved_upvalues;
            g.args_obj = None;
            g.saved_args.clear();
            g.yield_star_iter = yield_star_iter;
            g.yield_star_next = None;
            g.yield_star_async = false;
            g.yield_star_sync_wrap = false;
            g.pending_finally_stack.clear();
            g.is_async = false;
            g.state = GeneratorState::SuspendedYield;
            g.is_simple = is_simple;
            g.cached_clean_shape = shape;
            g.cached_clean_epoch = proto_epoch;
            g.async_iter_done_reg = u16::MAX;
            id
        } else {
            let mut saved_regs = INTERNAL_YS_POOL
                .with(|cell| cell.borrow_mut().take_regs_buf(init_slice.len()));
            copy_bits_into_saved_regs(&mut saved_regs, init_slice);
            let id = vm_ref.heap.generators.len() as u32;
            vm_ref.heap.generators.push(GeneratorData {
                closure_obj: callee_oid,
                chunk_idx: child_chunk,
                this_val: Value::from_bits(eff_this),
                pc: out_pc,
                yield_dst: out_dst,
                saved_regs,
                saved_handlers: Vec::new(),
                saved_upvalues,
                args_obj: None,
                saved_args: Vec::new(),
                yield_star_iter,
                yield_star_next: None,
                yield_star_async: false,
                yield_star_sync_wrap: false,
                pending_finally_stack: Vec::new(),
                is_async: false,
                state: GeneratorState::SuspendedYield,
                is_simple,
                cached_clean_shape: shape,
                cached_clean_epoch: proto_epoch,
                async_iter_done_reg: u16::MAX,
                async_gen_busy: false,
                async_gen_queue: Vec::new(),
            });
            id
        };
        let child_oid = vm_ref.heap.alloc_obj(shape, ObjKind::Generator, gid);
        let regs_ptr = vm_ref.heap.generators[gid as usize].saved_regs.as_ptr() as usize;
        cache_gen_regs_ptr(regs_ptr, gid as usize);
        if root_oid != INVALID_OBJ {
            GEN_HOT_TLS.with(|cell| unsafe {
                (*cell.get()).active_ys_tags[(child_oid as usize) & INTERNAL_YS_TAG_MASK] =
                    ActiveYsTag {
                        oid: child_oid,
                        gid,
                        owner_root_oid: root_oid,
                        stamp,
                    };
            });
        }
        return (child_oid, true);
    }

    // Sandbox `max_heap_bytes != 0`: route through `Heap::alloc_generator` for exact byte charging
    // while still reusing pre-allocated `Vec<Value>` buffers from `regs_pool`.
    let mut saved_regs =
        INTERNAL_YS_POOL.with(|cell| cell.borrow_mut().take_regs_buf(init_slice.len()));
    saved_regs.extend(init_slice.iter().map(|&b| Value::from_bits(b)));
    let child_oid = vm_ref.heap.alloc_generator(
        child_gen_proto,
        GeneratorData {
            closure_obj: callee_oid,
            chunk_idx: child_chunk,
            this_val: Value::from_bits(eff_this),
            pc: out_pc,
            yield_dst: out_dst,
            saved_regs,
            saved_handlers: Vec::new(),
            saved_upvalues,
            args_obj: None,
            saved_args: Vec::new(),
            yield_star_iter,
            yield_star_next: None,
            yield_star_async: false,
            yield_star_sync_wrap: false,
            pending_finally_stack: Vec::new(),
            is_async: false,
            state: GeneratorState::SuspendedYield,
            is_simple,
            cached_clean_shape: u32::MAX,
            cached_clean_epoch: 0,
            async_iter_done_reg: u16::MAX,
            async_gen_busy: false,
            async_gen_queue: Vec::new(),
        },
    );
    {
        let cobj = &vm_ref.heap.objects[child_oid as usize];
        let cshape = cobj.shape;
        let cgid = cobj.extra as usize;
        let cg = &mut vm_ref.heap.generators[cgid];
        cg.cached_clean_shape = cshape;
        cg.cached_clean_epoch = proto_epoch;
        cache_gen_regs_ptr(cg.saved_regs.as_ptr() as usize, cgid);
    }
    (child_oid, true)
}

/// Immediately recycle a completed non-escaping internal `yield*` child generator after its parent
/// has cleared `yield_star_iter = None` (zero references anywhere in VM!).
#[inline(always)]
fn recycle_completed_ys_child(vm: &mut Vm, root_oid: u32, child_oid: u32, child_gid: usize) {
    if vm.heap.max_heap_bytes == 0 {
        let obj = unsafe { *vm.heap.objects.get_unchecked(child_oid as usize) };
        if obj.kind == ObjKind::Generator
            && obj.extra == child_gid as u32
            && obj.slot_len == 0
            && obj.overflow == NO_OVERFLOW
            && obj.flags == 0
        {
            // Single `GEN_HOT_TLS` access for stamp + tag check + O(1) LIFO fast slot push!
            // Return 1-byte `u8` (write `evicted` only on rare 16-slot overflow) to keep hot code lean.
            let mut evicted = ActiveYsTag::EMPTY;
            let state = GEN_HOT_TLS.with(|cell| unsafe {
                let tls = &mut *cell.get();
                let stamp = tls.stamp_for(vm);
                let idx = (child_oid as usize) & INTERNAL_YS_TAG_MASK;
                let s = tls.active_ys_tags[idx];
                if s.oid == child_oid
                    && s.gid == child_gid as u32
                    && s.owner_root_oid == root_oid
                    && s.stamp == stamp
                {
                    tls.active_ys_tags[idx] = ActiveYsTag::EMPTY;
                    if let Some(ev) = tls.push_fast_slot(
                        ActiveYsTag {
                            oid: child_oid,
                            gid: child_gid as u32,
                            owner_root_oid: root_oid,
                            stamp,
                        },
                        stamp,
                    ) {
                        evicted = ev;
                        1u8
                    } else {
                        2u8
                    }
                } else {
                    0u8
                }
            });
            if state == 2 {
                return;
            }
            if state == 1 {
                recycle_completed_ys_child_pool_cold(
                    vm,
                    evicted.owner_root_oid,
                    evicted.oid,
                    evicted.gid as usize,
                );
                return;
            }
        }
    }
    recycle_completed_ys_child_buf_cold(vm, child_gid);
}

#[cold]
fn recycle_completed_ys_child_pool_cold(
    vm: &mut Vm,
    root_oid: u32,
    child_oid: u32,
    child_gid: usize,
) {
    let vm_id = vm.vm_instance_id;
    let ckpt_epoch = vm_ckpt_epoch(vm);
    let gc_gen = vm.heap.total_gc_runs as u64;
    let proto_epoch = vm.proto_epoch;
    let pooled = INTERNAL_YS_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        pool.sync_epoch(vm_id, ckpt_epoch, gc_gen, proto_epoch);
        if pool.idle_len < INTERNAL_YS_POOL_LEN {
            let idx = pool.idle_len;
            pool.idle[idx] = IdleYsEntry {
                owner_root_oid: root_oid,
                oid: child_oid,
                gid: child_gid as u32,
            };
            pool.idle_len = idx + 1;
            return true;
        }
        false
    });
    if !pooled {
        recycle_completed_ys_child_buf_cold(vm, child_gid);
    }
}

#[cold]
fn recycle_completed_ys_child_buf_cold(vm: &mut Vm, child_gid: usize) {
    let buf = std::mem::take(&mut vm.heap.generators[child_gid].saved_regs);
    INTERNAL_YS_POOL.with(|cell| cell.borrow_mut().return_regs_buf(buf));
}

/// Flush all idle internal `yield*` children owned by `root_oid` when `root_oid` completes/throws,
/// rescuing their cleared `saved_regs` buffers into `regs_pool` so zero OIDs ever outlive the loop.
#[inline]
fn flush_internal_ys_pool_for_root(vm: &mut Vm, root_oid: u32) {
    let vm_id = vm.vm_instance_id;
    let ckpt_epoch = vm_ckpt_epoch(vm);
    let gc_gen = vm.heap.total_gc_runs as u64;
    let proto_epoch = vm.proto_epoch;
    let mut flushed_gids = [usize::MAX; FAST_YS_SLOTS_LEN];
    let mut n_flushed = 0usize;
    GEN_HOT_TLS.with(|cell| unsafe {
        let tls = &mut *cell.get();
        let stamp = tls.stamp_for(vm);
        if tls.fast_ys_stamp != stamp {
            tls.fast_ys_len = 0;
            return;
        }
        let mut i = 0usize;
        while i < tls.fast_ys_len {
            let f = tls.fast_ys_slots[i];
            if f.owner_root_oid == root_oid {
                tls.fast_ys_len -= 1;
                tls.fast_ys_slots[i] = tls.fast_ys_slots[tls.fast_ys_len];
                tls.fast_ys_slots[tls.fast_ys_len] = ActiveYsTag::EMPTY;
                flushed_gids[n_flushed] = f.gid as usize;
                n_flushed += 1;
            } else {
                i += 1;
            }
        }
    });
    for &fgid in &flushed_gids[..n_flushed] {
        if fgid < vm.heap.generators.len()
            && vm.heap.generators[fgid].state == GeneratorState::Completed
        {
            let buf = std::mem::take(&mut vm.heap.generators[fgid].saved_regs);
            INTERNAL_YS_POOL.with(|cell| cell.borrow_mut().return_regs_buf(buf));
        }
    }
    INTERNAL_YS_POOL.with(|cell| {
        let mut pool = cell.borrow_mut();
        if pool.vm_id != vm_id
            || pool.ckpt_epoch != ckpt_epoch
            || pool.gc_gen != gc_gen
            || pool.proto_epoch != proto_epoch
        {
            pool.idle_len = 0;
            return;
        }
        let mut i = 0usize;
        while i < pool.idle_len {
            if pool.idle[i].owner_root_oid == root_oid {
                let e = pool.idle[i];
                pool.idle_len -= 1;
                pool.idle[i] = pool.idle[pool.idle_len];
                if (e.gid as usize) < vm.heap.generators.len()
                    && vm.heap.generators[e.gid as usize].state == GeneratorState::Completed
                {
                    let buf = std::mem::take(&mut vm.heap.generators[e.gid as usize].saved_regs);
                    pool.return_regs_buf(buf);
                }
            } else {
                i += 1;
            }
        }
    });
}

#[inline(always)]
fn gen_regs_cache_slot(regs_ptr: usize) -> usize {
    ((regs_ptr >> 5) ^ (regs_ptr >> 15)) & GEN_REGS_CACHE_MASK
}

#[inline(always)]
fn cache_gen_regs_ptr(regs_ptr: usize, gid: usize) {
    let slot = gen_regs_cache_slot(regs_ptr);
    GEN_REGS_CACHE.with(|c| c[slot].set((regs_ptr, gid)));
}

#[inline]
fn promote_parent_gen_mru(target: usize, gid: usize) {
    PARENT_GEN_MRU.with(|mru| {
        let mut prev = (target, gid);
        for slot in mru.iter() {
            let cur = slot.get();
            slot.set(prev);
            if cur.0 == target || cur.0 == 0 {
                break;
            }
            prev = cur;
        }
    });
}

#[inline(always)]
fn active_gen_push(regs_ptr: *mut u64, gid: usize) -> bool {
    ACTIVE_GEN_SP.with(|sp_cell| {
        let sp = sp_cell.get();
        if sp < ACTIVE_GEN_STACK_LEN {
            ACTIVE_GEN_STACK.with(|st| {
                st[sp].set(ActiveGenFrame {
                    regs_ptr: regs_ptr as usize,
                    gid,
                    pending_ys_bits: Value::EMPTY.bits(),
                });
            });
            sp_cell.set(sp + 1);
            true
        } else {
            false
        }
    })
}

#[inline(always)]
fn active_gen_pop(pushed: bool) -> u64 {
    if pushed {
        ACTIVE_GEN_SP.with(|sp_cell| {
            let sp = sp_cell.get();
            if sp > 0 {
                let top = ACTIVE_GEN_STACK.with(|st| st[sp - 1].get());
                sp_cell.set(sp - 1);
                return top.pending_ys_bits;
            }
            Value::EMPTY.bits()
        })
    } else {
        Value::EMPTY.bits()
    }
}

#[inline(always)]
fn attach_lazy_active_stack_only(parent_regs_ptr: *mut u64, child_val: Value) {
    let target = parent_regs_ptr as usize;
    ACTIVE_GEN_SP.with(|sp_cell| {
        let sp = sp_cell.get();
        if sp > 0 {
            let mut top = ACTIVE_GEN_STACK.with(|st| st[sp - 1].get());
            if top.regs_ptr == target && top.gid == LAZY_GEN_GID {
                top.pending_ys_bits = child_val.bits();
                ACTIVE_GEN_STACK.with(|st| st[sp - 1].set(top));
            }
        }
    });
}

#[inline]
fn attach_parent_yield_star(vm: &mut Vm, parent_regs_ptr: *mut u64, child_val: Value) {
    let target = parent_regs_ptr as usize;
    let lazy_attached = ACTIVE_GEN_SP.with(|sp_cell| {
        let sp = sp_cell.get();
        if sp > 0 {
            let mut top = ACTIVE_GEN_STACK.with(|st| st[sp - 1].get());
            if top.regs_ptr == target && top.gid == LAZY_GEN_GID {
                top.pending_ys_bits = child_val.bits();
                ACTIVE_GEN_STACK.with(|st| st[sp - 1].set(top));
                return true;
            }
        }
        false
    });
    if lazy_attached {
        return;
    }
    if let Some(pgid) = find_executing_gen_idx(vm, parent_regs_ptr) {
        let pg = &mut vm.heap.generators[pgid];
        pg.yield_star_iter = Some(child_val);
        pg.yield_star_next = None;
        pg.yield_star_async = false;
        pg.yield_star_sync_wrap = false;
        pg.is_simple = false;
    }
}

#[cold]
fn drain_lazy_pending_upvalues(regs_ptr: *mut u64) -> Vec<(usize, u32)> {
    let target = regs_ptr as usize;
    LAZY_PENDING_UPVALUES.with(|buf| {
        let mut v = buf.borrow_mut();
        if v.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        v.retain(|&(rp, rel, uv_id)| {
            if rp == target {
                if !out.iter().any(|&(_, id)| id == uv_id) {
                    out.push((rel, uv_id));
                }
                false
            } else {
                true
            }
        });
        out
    })
}

#[inline(always)]
fn gen_tl_slot_idx(code_key: usize) -> usize {
    ((code_key >> 5) ^ (code_key >> 12)) & GEN_TL_CACHE_MASK
}

/// Register a newly compiled `BaselineGenFn` for `(vm, chunk_idx)` and return an RAII token
/// stored in `BaselineJit.gen_reg_tokens` so dropping `BaselineJit` automatically unregisters it.
pub(crate) fn register_gen_entry(
    vm: &Vm,
    chunk_idx: usize,
    func: BaselineGenFn,
    num_regs: u16,
    has_yield_star: bool,
) -> GenRegToken {
    if has_yield_star {
        mark_gen_chunk_has_yield_star(chunk_idx);
    }
    let vm_id = vm.vm_instance_id;
    let code_key = vm.program.chunks[chunk_idx].code.as_ptr() as usize;
    let fn_addr = func as usize;
    let token = GEN_REG_NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    {
        let mut tbl = gen_registry().lock().unwrap_or_else(|e| e.into_inner());
        tbl.by_key
            .insert((vm_id, code_key), (fn_addr, num_regs, token));
        tbl.by_token.insert(token, (vm_id, code_key));
    }
    let drop_epoch = GEN_REG_DROP_EPOCH.load(Ordering::Acquire);
    let idx = gen_tl_slot_idx(code_key);
    GEN_TL_CACHE.with(|cache| {
        cache[idx].set(GenTlCacheSlot {
            vm_id,
            code_key,
            drop_epoch,
            fn_addr,
            num_regs,
        });
    });
    let fidx = ((fn_addr >> 4) ^ (fn_addr >> 11)) & GEN_FAST_REGS_MASK;
    GEN_FAST_NUM_REGS.with(|cache| {
        cache[fidx].set(GenFastRegsSlot {
            fn_addr,
            vm_id,
            drop_epoch,
            num_regs,
        });
    });
    GenRegToken {
        chunk_idx: chunk_idx as u32,
        token,
    }
}

fn unregister_gen_entry(token: u64) {
    {
        let mut tbl = gen_registry().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = tbl.by_token.remove(&token) {
            if tbl.by_key.get(&key).is_some_and(|e| e.2 == token) {
                tbl.by_key.remove(&key);
            }
        }
    }
    GEN_REG_DROP_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline(always)]
fn chunk_gen_num_regs(ch: &kodra_bytecode::Chunk) -> u16 {
    (ch.max_regs as usize)
        .max(ch.param_count as usize + usize::from(ch.has_rest_param)) as u16
}

/// 2-instruction direct `BaselineGenFn` lookup for ALREADY-SUSPENDED (`SuspendedYield`) sync
/// generators whose `saved_regs` is non-empty (already sized `>= chunk_gen_num_regs(ch)`!):
/// ZERO `GEN_REG_DROP_EPOCH` atomic load, ZERO TLS read, ZERO `vm.program.chunks` cache miss!
#[inline(always)]
fn lookup_suspended_sync_gen_fn_fast(vm: &Vm, chunk_idx: usize) -> Option<BaselineGenFn> {
    if chunk_idx < vm.jit_gen_entries_len && !vm.jit_gen_entries_ptr.is_null() {
        let fn_addr = unsafe { *vm.jit_gen_entries_ptr.add(chunk_idx) };
        if fn_addr != 0 {
            return Some(unsafe { std::mem::transmute::<usize, BaselineGenFn>(fn_addr) });
        }
    }
    lookup_gen_entry_tl_fallback(vm, chunk_idx).map(|(f, _)| f)
}

#[inline(always)]
fn lookup_gen_entry_fast(vm: &Vm, chunk_idx: usize) -> Option<(BaselineGenFn, u16)> {
    // Ultra-fast O(1) lookup via `vm.jit_gen_entries_ptr[chunk_idx]` + 128-entry L1d-hot TLS
    // `GEN_FAST_NUM_REGS` cache (eliminates cold 320-byte `vm.program.chunks[chunk_idx]` derefs
    // on 99.99% of generator steps!).
    if chunk_idx < vm.jit_gen_entries_len && !vm.jit_gen_entries_ptr.is_null() {
        let fn_addr = unsafe { *vm.jit_gen_entries_ptr.add(chunk_idx) };
        if fn_addr != 0 {
            let vm_id = vm.vm_instance_id;
            let drop_epoch = GEN_REG_DROP_EPOCH.load(Ordering::Acquire);
            let fidx = ((fn_addr >> 4) ^ (fn_addr >> 11)) & GEN_FAST_REGS_MASK;
            let cached = GEN_FAST_NUM_REGS.with(|c| c[fidx].get());
            if cached.fn_addr == fn_addr
                && cached.vm_id == vm_id
                && cached.drop_epoch == drop_epoch
            {
                let func: BaselineGenFn =
                    unsafe { std::mem::transmute::<usize, BaselineGenFn>(fn_addr) };
                return Some((func, cached.num_regs));
            }
            let ch = vm.program.chunks.get(chunk_idx)?;
            if ch.is_generator && !ch.is_async {
                let nr = chunk_gen_num_regs(ch);
                GEN_FAST_NUM_REGS.with(|c| {
                    c[fidx].set(GenFastRegsSlot {
                        fn_addr,
                        vm_id,
                        drop_epoch,
                        num_regs: nr,
                    });
                });
                let func: BaselineGenFn =
                    unsafe { std::mem::transmute::<usize, BaselineGenFn>(fn_addr) };
                return Some((func, nr));
            }
        }
    }
    lookup_gen_entry_tl_fallback(vm, chunk_idx)
}

#[inline]
fn lookup_gen_entry_tl_fallback(vm: &Vm, chunk_idx: usize) -> Option<(BaselineGenFn, u16)> {
    let ch = vm.program.chunks.get(chunk_idx)?;
    let vm_id = vm.vm_instance_id;
    let code_key = ch.code.as_ptr() as usize;
    let drop_epoch = GEN_REG_DROP_EPOCH.load(Ordering::Acquire);
    let idx = gen_tl_slot_idx(code_key);
    let hit = GEN_TL_CACHE.with(|cache| {
        let s = cache[idx].get();
        if s.vm_id == vm_id
            && s.code_key == code_key
            && s.drop_epoch == drop_epoch
            && s.fn_addr != 0
        {
            Some((s.fn_addr, s.num_regs))
        } else {
            None
        }
    });
    if let Some((fn_addr, num_regs)) = hit {
        let func: BaselineGenFn = unsafe { std::mem::transmute::<usize, BaselineGenFn>(fn_addr) };
        return Some((func, num_regs));
    }
    lookup_gen_entry_cold(vm_id, code_key, drop_epoch, idx)
}

#[cold]
fn lookup_gen_entry_cold(
    vm_id: u64,
    code_key: usize,
    drop_epoch: u64,
    idx: usize,
) -> Option<(BaselineGenFn, u16)> {
    let entry = {
        let tbl = gen_registry().lock().unwrap_or_else(|e| e.into_inner());
        tbl.by_key
            .get(&(vm_id, code_key))
            .map(|&(fn_addr, num_regs, _)| (fn_addr, num_regs))
    };
    let (fn_addr, num_regs) = entry?;
    GEN_TL_CACHE.with(|cache| {
        cache[idx].set(GenTlCacheSlot {
            vm_id,
            code_key,
            drop_epoch,
            fn_addr,
            num_regs,
        });
    });
    let func: BaselineGenFn = unsafe { std::mem::transmute::<usize, BaselineGenFn>(fn_addr) };
    Some((func, num_regs))
}

fn orig_gen_native_ptrs(vm: &Vm, sa: Atom) -> (NativeFnPtr, NativeFnPtr) {
    static PTRS: OnceLock<(NativeFnPtr, NativeFnPtr)> = OnceLock::new();
    if let Some(&ptrs) = PTRS.get() {
        return ptrs;
    }
    if vm.proto_epoch == 1
        && vm.heap.generator_proto != INVALID_OBJ
        && vm.heap.iterator_proto != INVALID_OBJ
    {
        let gp = vm.heap.generator_proto;
        let ip = vm.heap.iterator_proto;
        if !vm.heap.accessors.contains_key(&(gp, atoms::NEXT))
            && !vm.heap.accessors.contains_key(&(ip, sa))
        {
            if let (Some(next_oid), Some(iter_oid)) = (
                vm.heap
                    .get_own_prop(gp, atoms::NEXT)
                    .and_then(Value::as_obj_id),
                vm.heap.get_own_prop(ip, sa).and_then(Value::as_obj_id),
            ) {
                if let (Some(next_obj), Some(iter_obj)) = (
                    vm.heap.objects.get(next_oid as usize),
                    vm.heap.objects.get(iter_oid as usize),
                ) {
                    if next_obj.kind == ObjKind::NativeFn
                        && next_obj.extra != NO_EXTRA
                        && iter_obj.kind == ObjKind::NativeFn
                        && iter_obj.extra != NO_EXTRA
                    {
                        if let (Some(nf), Some(itf)) = (
                            vm.heap.native_fns.get(next_obj.extra as usize),
                            vm.heap.native_fns.get(iter_obj.extra as usize),
                        ) {
                            let pair = (nf.func, itf.func);
                            return *PTRS.get_or_init(|| pair);
                        }
                    }
                }
            }
        }
    }
    *PTRS.get_or_init(|| {
        let mut tmp = Vm::new();
        let next_oid = tmp
            .heap
            .get_own_prop(tmp.heap.generator_proto, atoms::NEXT)
            .and_then(Value::as_obj_id)
            .expect("generator_proto.next");
        let next_fn =
            tmp.heap.native_fns[tmp.heap.objects[next_oid as usize].extra as usize].func;
        let sym_id = tmp
            .well_known_symbol_id("iterator")
            .expect("Symbol.iterator");
        let sa = tmp.symbol_key_atom(sym_id);
        let iter_oid = tmp
            .heap
            .get_own_prop(tmp.heap.iterator_proto, sa)
            .and_then(Value::as_obj_id)
            .expect("iterator_proto[Symbol.iterator]");
        let iter_fn =
            tmp.heap.native_fns[tmp.heap.objects[iter_oid as usize].extra as usize].func;
        (next_fn, iter_fn)
    })
}

#[inline]
fn check_gen_protos_clean(vm: &mut Vm) -> Option<(Atom, bool)> {
    let gen_proto = vm.heap.generator_proto;
    if gen_proto == INVALID_OBJ || vm.heap.iterator_proto == INVALID_OBJ {
        return None;
    }
    let vm_id = vm.vm_instance_id;
    let ckpt_epoch = vm_ckpt_epoch(vm);
    let proto_epoch = vm.proto_epoch;
    let acc_len = vm.heap.accessors.len();
    let cached = GEN_PROTO_CLEAN_TL.with(|c| c.get());
    if cached.vm_id == vm_id
        && cached.ckpt_epoch == ckpt_epoch
        && cached.gen_proto == gen_proto
        && cached.proto_epoch == proto_epoch
        && cached.acc_len == acc_len
    {
        return Some((cached.sym_iter_atom, cached.no_gen_meta_accessors));
    }
    check_gen_protos_clean_cold(vm, vm_id, ckpt_epoch, gen_proto, proto_epoch, acc_len)
}

#[cold]
fn check_gen_protos_clean_cold(
    vm: &mut Vm,
    vm_id: u64,
    ckpt_epoch: u64,
    gen_proto: u32,
    proto_epoch: u64,
    acc_len: usize,
) -> Option<(Atom, bool)> {
    let iter_proto = vm.heap.iterator_proto;
    if vm.heap.get_proto(gen_proto) != iter_proto {
        return None;
    }
    let sym_id = vm.well_known_symbol_id("iterator")?;
    let sa = vm.symbol_key_atom(sym_id);
    let (orig_next_fn, orig_iter_fn) = orig_gen_native_ptrs(vm, sa);

    let no_gen_meta_accessors = vm.heap.accessors.is_empty()
        || !vm
            .heap
            .accessors
            .keys()
            .any(|&(_, a)| a == atoms::NEXT || a == sa);

    if !no_gen_meta_accessors
        && (vm.heap.accessors.contains_key(&(gen_proto, atoms::NEXT))
            || vm.heap.accessors.contains_key(&(gen_proto, sa))
            || vm.heap.accessors.contains_key(&(iter_proto, sa)))
    {
        return None;
    }
    if vm.heap.get_own_prop(gen_proto, sa).is_some() {
        return None;
    }
    let next_oid = vm
        .heap
        .get_own_prop(gen_proto, atoms::NEXT)
        .and_then(Value::as_obj_id)?;
    let next_obj = vm.heap.objects.get(next_oid as usize)?;
    if next_obj.kind != ObjKind::NativeFn || next_obj.extra == NO_EXTRA {
        return None;
    }
    if !std::ptr::fn_addr_eq(vm.heap.native_fns[next_obj.extra as usize].func, orig_next_fn) {
        return None;
    }
    let iter_oid = vm
        .heap
        .get_own_prop(iter_proto, sa)
        .and_then(Value::as_obj_id)?;
    let iter_obj = vm.heap.objects.get(iter_oid as usize)?;
    if iter_obj.kind != ObjKind::NativeFn || iter_obj.extra == NO_EXTRA {
        return None;
    }
    if !std::ptr::fn_addr_eq(vm.heap.native_fns[iter_obj.extra as usize].func, orig_iter_fn) {
        return None;
    }

    GEN_PROTO_CLEAN_TL.with(|c| {
        c.set(GenProtoCleanCache {
            vm_id,
            ckpt_epoch,
            gen_proto,
            proto_epoch,
            acc_len,
            sym_iter_atom: sa,
            no_gen_meta_accessors,
        });
    });
    Some((sa, no_gen_meta_accessors))
}

#[inline]
fn check_clean_sync_gen_fast(vm: &mut Vm, oid: u32, sa: Atom, no_acc: bool) -> Option<usize> {
    let (kind, extra, slot_len, flags, shape) = {
        let obj = vm.heap.objects.get(oid as usize)?;
        (obj.kind, obj.extra, obj.slot_len, obj.flags, obj.shape)
    };
    if kind != ObjKind::Generator
        || extra == NO_EXTRA
        || slot_len != 0
        || (flags & FLAG_HAS_OWN_META) != 0
    {
        return None;
    }
    let gid = extra as usize;
    let g = vm.heap.generators.get(gid)?;
    if g.is_async {
        return None;
    }
    if g.cached_clean_shape == shape && g.cached_clean_epoch == vm.proto_epoch {
        return Some(gid);
    }
    check_clean_sync_gen_cold(vm, oid, shape, gid, sa, no_acc)
}

#[cold]
fn check_clean_sync_gen_cold(
    vm: &mut Vm,
    oid: u32,
    shape: u32,
    gid: usize,
    sa: Atom,
    no_acc: bool,
) -> Option<usize> {
    let obj_sh = vm.heap.shapes.get(shape);
    if obj_sh.has_own_accessor
        && !no_acc
        && (vm.heap.accessors.contains_key(&(oid, atoms::NEXT))
            || vm.heap.accessors.contains_key(&(oid, sa)))
    {
        return None;
    }
    let gen_proto = vm.heap.generator_proto;
    let p1 = obj_sh.proto;
    if p1 != gen_proto {
        if p1 == INVALID_OBJ {
            return None;
        }
        let p1_obj = vm.heap.objects.get(p1 as usize)?;
        let p1_sh = vm.heap.shapes.get(p1_obj.shape);
        if p1_obj.slot_len != 0
            || (p1_obj.flags & FLAG_HAS_OWN_META) != 0
            || p1_sh.proto != gen_proto
        {
            return None;
        }
        if p1_sh.has_own_accessor
            && !no_acc
            && (vm.heap.accessors.contains_key(&(p1, atoms::NEXT))
                || vm.heap.accessors.contains_key(&(p1, sa)))
        {
            return None;
        }
    }
    if !obj_sh.has_own_accessor {
        let g = &mut vm.heap.generators[gid];
        g.cached_clean_shape = shape;
        g.cached_clean_epoch = vm.proto_epoch;
    }
    Some(gid)
}

#[inline]
fn find_executing_gen_idx(vm: &Vm, regs_ptr: *mut u64) -> Option<usize> {
    let target = regs_ptr as usize;
    // Fast path 0: O(1) ZERO-TLS check via `vm.jit_active_gen_gid` (2 cycles!)
    let agid = vm.jit_active_gen_gid as usize;
    if agid < vm.heap.generators.len()
        && matches_gen_regs(unsafe { vm.heap.generators.get_unchecked(agid) }, target)
    {
        return Some(agid);
    }
    // Fast path 1: O(1) top of active native generator call stack
    let top_hit = ACTIVE_GEN_SP.with(|sp_cell| {
        let sp = sp_cell.get();
        if sp > 0 {
            let top = ACTIVE_GEN_STACK.with(|st| st[sp - 1].get());
            if top.regs_ptr == target && top.gid != LAZY_GEN_GID {
                return Some(top.gid);
            }
        }
        None
    });
    if let Some(gid) = top_hit {
        if let Some(g) = vm.heap.generators.get(gid) {
            if g.state != GeneratorState::Completed
                && !g.saved_regs.is_empty()
                && (g.saved_regs.as_ptr() as usize) == target
            {
                return Some(gid);
            }
        }
    }
    // Fast path 2: 8-entry MRU of active outer `try_step_gen_jit` parents (never evicted by child allocs!)
    let mru_hit = PARENT_GEN_MRU.with(|mru| {
        for (i, slot) in mru.iter().enumerate() {
            let (p, gid) = slot.get();
            if p == target {
                if i > 0 {
                    let mut prev = (p, gid);
                    for s in &mru[..=i] {
                        let c = s.get();
                        s.set(prev);
                        prev = c;
                    }
                }
                return Some(gid);
            }
            if p == 0 {
                break;
            }
        }
        None
    });
    if let Some(gid) = mru_hit {
        if let Some(g) = vm.heap.generators.get(gid) {
            if g.state != GeneratorState::Completed
                && !g.saved_regs.is_empty()
                && (g.saved_regs.as_ptr() as usize) == target
            {
                return Some(gid);
            }
        }
    }
    // Fast path 3: O(1) 1024-slot direct-mapped cache populated on child `alloc_generator`!
    let slot = gen_regs_cache_slot(target);
    let cached_gid = GEN_REGS_CACHE.with(|c| {
        let (p, gid) = c[slot].get();
        if p == target { Some(gid) } else { None }
    });
    if let Some(gid) = cached_gid {
        if let Some(g) = vm.heap.generators.get(gid) {
            if g.state != GeneratorState::Completed
                && !g.saved_regs.is_empty()
                && (g.saved_regs.as_ptr() as usize) == target
            {
                promote_parent_gen_mru(target, gid);
                return Some(gid);
            }
        }
    }
    find_executing_gen_idx_cold(vm, target, slot)
}

#[inline(always)]
fn matches_gen_regs(g: &GeneratorData, target: usize) -> bool {
    g.state != GeneratorState::Completed
        && !g.saved_regs.is_empty()
        && (g.saved_regs.as_ptr() as usize) == target
}

#[cold]
fn find_executing_gen_idx_cold(vm: &Vm, target: usize, slot: usize) -> Option<usize> {
    let gens = &vm.heap.generators;
    let len = gens.len();
    if len == 0 {
        return None;
    }
    // Phase 1: Probe right around the `free_generators` allocation cursor!
    // GC rebuilds `free_generators` in descending order so `alloc_generator` pops in ascending
    // order (`hint - 1`, `hint - 2`, ...). Freshly allocated generators hit in 1..4 probes!
    let hint = vm
        .heap
        .free_generators
        .last()
        .map(|&id| (id as usize).min(len))
        .unwrap_or(len);
    let win_lo = hint.saturating_sub(64);
    let win_hi = (hint + 64).min(len);
    for idx in (win_lo..hint).rev() {
        if matches_gen_regs(&gens[idx], target) {
            promote_parent_gen_mru(target, idx);
            GEN_REGS_CACHE.with(|c| c[slot].set((target, idx)));
            return Some(idx);
        }
    }
    for idx in hint..win_hi {
        if matches_gen_regs(&gens[idx], target) {
            promote_parent_gen_mru(target, idx);
            GEN_REGS_CACHE.with(|c| c[slot].set((target, idx)));
            return Some(idx);
        }
    }
    // Phase 2: Long-lived outer pipeline generators near `gid = 0..32`
    let low_end = 32.min(win_lo);
    for idx in 0..low_end {
        if matches_gen_regs(&gens[idx], target) {
            promote_parent_gen_mru(target, idx);
            GEN_REGS_CACHE.with(|c| c[slot].set((target, idx)));
            return Some(idx);
        }
    }
    // Phase 3: Exact fallback over remaining indices
    for idx in (low_end..win_lo).rev() {
        if matches_gen_regs(&gens[idx], target) {
            promote_parent_gen_mru(target, idx);
            GEN_REGS_CACHE.with(|c| c[slot].set((target, idx)));
            return Some(idx);
        }
    }
    for idx in (win_hi..len).rev() {
        if matches_gen_regs(&gens[idx], target) {
            promote_parent_gen_mru(target, idx);
            GEN_REGS_CACHE.with(|c| c[slot].set((target, idx)));
            return Some(idx);
        }
    }
    None
}

/// Hydrate `cells_off` on entry to a resumed `BaselineGenFn` (`resume_pc != 0`) from
/// `GeneratorData.saved_upvalues`, returning `1` iff at least one captured-local cell was loaded.
///
/// Ownership transfers from `GeneratorData.saved_upvalues` into the active stack frame's
/// `cells_off` array (matching `Vm::step_generator`'s `std::mem::take`), so `Op::CloseUpvalues`
/// clearing `cells_off[r] = u32::MAX` permanently detaches closed block locals instead of leaving
/// stale `(r, uv_id)` entries behind across subsequent suspends/resumes.
pub extern "C" fn baseline_gen_load_cells(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    cell_ids: *mut u32,
    num_regs: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let gid = vm_ref.jit_active_gen_gid as usize;
    if gid >= vm_ref.heap.generators.len() || cell_ids.is_null() {
        return 0;
    }
    if !matches_gen_regs(&vm_ref.heap.generators[gid], regs_ptr as usize) {
        return 0;
    }
    if vm_ref.heap.generators[gid].saved_upvalues.is_empty() {
        return 0;
    }
    let n = num_regs as usize;
    let mut loaded = 0u64;
    let upvalues = &vm_ref.heap.upvalues;
    let g = &mut vm_ref.heap.generators[gid];
    for &(r, uv_id) in &g.saved_upvalues {
        if r < n {
            unsafe {
                *cell_ids.add(r) = uv_id;
                if let Some(UpvalueState::Closed(v)) = upvalues.get(uv_id as usize) {
                    *regs_ptr.add(r) = v.bits();
                }
            }
            loaded = 1;
        }
    }
    g.saved_upvalues.clear();
    loaded
}

/// `Op::WrapPromise` inside native x86-64 `async` Baseline JIT.
pub extern "C" fn baseline_wrap_promise(vm: *mut Vm, val_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let p = vm_ref.wrap_promise_value(Value::from_bits(val_bits));
    vm_ref.sync_jit_ptrs();
    p.bits()
}

/// `Op::Await` inside native x86-64 `async` Baseline JIT:
/// - Fast path for already-settled Promises, primitives, and directly pending Promises (zero alloc!).
/// - Full `resolve_awaitable_for_async` / `await_value` parity for custom thenables & microtask queues.
pub extern "C" fn baseline_async_await(
    vm: *mut Vm,
    val_bits: u64,
    pc: u32,
    status_out: *mut u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let (res_bits, status) = vm_ref.baseline_async_await_step(Value::from_bits(val_bits), pc);
    unsafe {
        *status_out = status;
    }
    res_bits
}

/// Flush any live captured-local `UpvalueState::Closed` cells from a Baseline-compiled sync
/// generator or `async` function's stack frame into `GeneratorData.saved_upvalues` (or
/// `vm.jit_flushed_upvalues` during an initial stack-buffered async call, or
/// `LAZY_PENDING_UPVALUES` for stack-allocated fused generators) before suspend / bailout.
pub extern "C" fn baseline_gen_flush_cells(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    cell_ids: *const u32,
    num_regs: u32,
    force_not_simple: u32,
) {
    let vm_ref = unsafe { &mut *vm };
    let target = regs_ptr as usize;
    let is_sync_inline_lazy =
        (force_not_simple & 2) != 0 && vm_ref.jit_active_gen_gid == u32::MAX;
    let is_lazy = is_sync_inline_lazy
        || ACTIVE_GEN_SP.with(|sp_cell| {
            let sp = sp_cell.get();
            if sp > 0 {
                let top = ACTIVE_GEN_STACK.with(|st| st[sp - 1].get());
                return top.regs_ptr == target && top.gid == LAZY_GEN_GID;
            }
            false
        });
    let n = num_regs as usize;
    if is_lazy {
        LAZY_PENDING_UPVALUES.with(|buf| {
            let mut v = buf.borrow_mut();
            if !v.is_empty() {
                v.retain(|&(rp, _, _)| rp != target);
            }
            if !cell_ids.is_null() {
                for r in 0..n {
                    let uv_id = unsafe { *cell_ids.add(r) };
                    if uv_id != u32::MAX {
                        if let Some(UpvalueState::Closed(val)) =
                            vm_ref.heap.upvalues.get(uv_id as usize)
                        {
                            unsafe {
                                *regs_ptr.add(r) = val.bits();
                            }
                        }
                        v.push((target, r, uv_id));
                    }
                }
            }
        });
        return;
    }
    let active_gid = vm_ref.jit_active_gen_gid as usize;
    let gid_opt = if active_gid < vm_ref.heap.generators.len()
        && matches_gen_regs(
            unsafe { vm_ref.heap.generators.get_unchecked(active_gid) },
            target,
        ) {
        Some(active_gid)
    } else {
        find_executing_gen_idx(vm_ref, regs_ptr)
    };
    let Some(gid) = gid_opt else {
        // Initial stack-buffered `async` call before `GeneratorData` exists: flush into `vm.jit_flushed_upvalues`!
        vm_ref.jit_flushed_upvalues.clear();
        if !cell_ids.is_null() {
            for r in 0..n {
                let uv_id = unsafe { *cell_ids.add(r) };
                if uv_id != u32::MAX {
                    if let Some(UpvalueState::Closed(val)) =
                        vm_ref.heap.upvalues.get(uv_id as usize)
                    {
                        unsafe {
                            *regs_ptr.add(r) = val.bits();
                        }
                    }
                    vm_ref.jit_flushed_upvalues.push((r, uv_id));
                }
            }
        }
        return;
    };
    let mut flushed_any = false;
    vm_ref.heap.generators[gid].saved_upvalues.clear();
    if !cell_ids.is_null() {
        for r in 0..n {
            let uv_id = unsafe { *cell_ids.add(r) };
            if uv_id != u32::MAX {
                let latest = match vm_ref.heap.upvalues.get(uv_id as usize) {
                    Some(UpvalueState::Closed(v)) => Some(*v),
                    _ => None,
                };
                let g = &mut vm_ref.heap.generators[gid];
                if let Some(v) = latest {
                    if r < g.saved_regs.len() {
                        g.saved_regs[r] = v;
                    }
                }
                if !g.saved_upvalues.iter().any(|&(_, id)| id == uv_id) {
                    g.saved_upvalues.push((r, uv_id));
                }
                flushed_any = true;
            }
        }
    }
    if flushed_any || (force_not_simple & 1) != 0 {
        vm_ref.heap.generators[gid].is_simple = false;
    }
}

#[cold]
fn resolve_fused_callee_cold(
    vm_ref: &mut Vm,
    callee_oid: u32,
    vm_id: u64,
    ckpt_epoch: u64,
    ic_valid_epoch: u64,
    drop_epoch: u64,
    acc_len: usize,
    cache_slot: usize,
) -> Option<(FusedCalleeSlot, bool)> {
    let (callee_kind, callee_extra, callee_shape) = {
        let obj = vm_ref.heap.objects.get(callee_oid as usize)?;
        (obj.kind, obj.extra, obj.shape)
    };
    if callee_kind != ObjKind::Closure || callee_extra == NO_EXTRA {
        return None;
    }
    let cid = callee_extra as usize;
    let child_chunk = vm_ref.heap.closures[cid].chunk_idx as usize;
    let (child_fn, child_num_regs) = lookup_gen_entry_fast(vm_ref, child_chunk)?;
    if (child_num_regs as usize) > STACK_GEN_MAX_REGS {
        return None;
    }
    let req = (child_num_regs as usize).max(1);
    let (
        init_pc,
        is_strict_or_arrow,
        param_count,
        empty_reg_mask,
        this_reg_mask,
        undef_param_mask,
        needs_active_stack,
        has_captured_locals,
    ) = {
        let ch = &vm_ref.program.chunks[child_chunk];
        let mut found_init = 0usize;
        let mut empty_mask = 0u64;
        let mut this_mask = 0u64;
        let mut undef_pmask = 0u64;
        let pcount = ch.param_count as usize;
        if ch.is_generator
            && !ch.is_async
            && !ch.uses_arguments
            && !ch.has_rest_param
            && !ch.is_derived_ctor
            && !ch.is_class_ctor
        {
            for (i, ins) in ch.code.iter().take(STACK_GEN_MAX_REGS).enumerate() {
                match ins.op {
                    Op::Yield if ins.flags == 1 => {
                        found_init = i + 1;
                        break;
                    }
                    Op::LoadSuperCtor if ins.flags == 5 && (ins.dst as usize) < req => {
                        let bit = 1u64 << (ins.dst as u32);
                        empty_mask |= bit;
                        this_mask &= !bit;
                        undef_pmask &= !bit;
                    }
                    Op::LoadUndefined if (ins.dst as usize) < req => {
                        let bit = 1u64 << (ins.dst as u32);
                        empty_mask &= !bit;
                        this_mask &= !bit;
                        if (ins.dst as usize) < pcount {
                            undef_pmask |= bit;
                        }
                    }
                    Op::LoadThis if (ins.dst as usize) < req => {
                        let bit = 1u64 << (ins.dst as u32);
                        this_mask |= bit;
                        empty_mask &= !bit;
                        undef_pmask &= !bit;
                    }
                    _ => break,
                }
            }
        }
        let mut has_ys = false;
        let mut has_cap = false;
        if found_init != 0 {
            for ins in &ch.code {
                match ins.op {
                    Op::YieldStar => has_ys = true,
                    Op::CreateClosure => {
                        if vm_ref
                            .program
                            .chunks
                            .get(ch.resolve_closure_chunk(ins.get_u32()) as usize)
                            .is_some_and(|tch| tch.upvalues.iter().any(|u| u.is_local))
                        {
                            has_cap = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        (
            found_init,
            ch.is_strict || ch.is_arrow,
            pcount,
            empty_mask,
            this_mask,
            undef_pmask,
            has_ys || has_cap,
            has_cap,
        )
    };
    if init_pc == 0 {
        return None;
    }
    let (sa, no_acc) = check_gen_protos_clean(vm_ref)?;

    let (callee_has_acc, proto_slot_opt) = {
        let sh = vm_ref.heap.shapes.get(callee_shape);
        (sh.has_own_accessor, sh.lookup(atoms::PROTOTYPE))
    };
    if callee_has_acc
        && vm_ref
            .heap
            .accessors
            .contains_key(&(callee_oid, atoms::PROTOTYPE))
    {
        return None;
    }
    let gen_proto = vm_ref.heap.generator_proto;
    let raw_proto_val = vm_ref.heap.get_own_prop(callee_oid, atoms::PROTOTYPE);
    let child_gen_proto = match raw_proto_val.and_then(Value::as_obj_id) {
        None => gen_proto,
        Some(p1) if p1 == gen_proto => gen_proto,
        Some(p1) => {
            let p1_obj = vm_ref.heap.objects[p1 as usize];
            let p1_sh = vm_ref.heap.shapes.get(p1_obj.shape);
            if p1_obj.slot_len == 0
                && (p1_obj.flags & FLAG_HAS_OWN_META) == 0
                && p1_sh.proto == gen_proto
                && (!p1_sh.has_own_accessor
                    || no_acc
                    || (!vm_ref.heap.accessors.contains_key(&(p1, atoms::NEXT))
                        && !vm_ref.heap.accessors.contains_key(&(p1, sa))))
            {
                p1
            } else {
                return None;
            }
        }
    };

    let child_gen_shape = resolve_sync_gen_shape(vm_ref, child_gen_proto);
    let p1_is_marked_proto = child_gen_proto == gen_proto
        || (vm_ref.heap.objects[child_gen_proto as usize].flags & FLAG_IS_PROTO) != 0;

    let mut flags = 0u8;
    if is_strict_or_arrow {
        flags |= FUSED_FLAG_STRICT_OR_ARROW;
    }
    if needs_active_stack {
        flags |= FUSED_FLAG_NEEDS_ACTIVE_STACK;
    }
    if has_captured_locals {
        flags |= FUSED_FLAG_HAS_CAPTURED_LOCALS;
    }
    let (proto_slot, expected_proto_val_bits, can_cache) = match proto_slot_opt {
        None => (u16::MAX, 0u64, !callee_has_acc && p1_is_marked_proto),
        Some(s) if (s as usize) < INLINE_SLOTS => (
            s,
            raw_proto_val.unwrap_or(Value::UNDEFINED).bits(),
            !callee_has_acc && p1_is_marked_proto,
        ),
        Some(_) => (u16::MAX, 0u64, false),
    };

    let entry = FusedCalleeSlot {
        vm_id,
        ckpt_epoch,
        ic_valid_epoch,
        drop_epoch,
        acc_len,
        fn_addr: child_fn as usize,
        expected_proto_val_bits,
        empty_reg_mask,
        this_reg_mask,
        undef_param_mask,
        callee_oid,
        callee_shape,
        child_chunk: child_chunk as u32,
        child_gen_proto,
        child_gen_shape,
        proto_slot,
        req: req as u16,
        init_pc: init_pc as u16,
        param_count: param_count as u16,
        flags,
    };
    if can_cache {
        FUSED_CALLEE_CACHE.with(|c| c[cache_slot].set(entry));
    }
    Some((entry, can_cache))
}

#[inline]
fn populate_fused_ys_ic_cell(
    vm_ref: &Vm,
    cell: &mut FusedYsIcCell,
    callee_bits: u64,
    slot: &FusedCalleeSlot,
    cid: usize,
) {
    if (slot.req as usize) > INLINE_YS_MAX_REGS {
        return;
    }
    let uv_ptr = unsafe { vm_ref.heap.closure_headers.get_unchecked(cid).uv_ptr } as u64;
    let mut cell_flags = 0u32;
    if (slot.flags & FUSED_FLAG_STRICT_OR_ARROW) != 0 {
        cell_flags |= FUSED_YS_FLAG_STRICT_OR_ARROW;
    }
    if slot.empty_reg_mask != 0 || slot.this_reg_mask != 0 || slot.undef_param_mask != 0 {
        cell_flags |= FUSED_YS_FLAG_HAS_MASKS;
    }
    if (slot.flags & FUSED_FLAG_HAS_CAPTURED_LOCALS) != 0 {
        cell_flags |= FUSED_YS_FLAG_HAS_CAPTURED_LOCALS;
    }
    let proto_byte_off = if slot.proto_slot == u16::MAX {
        0u32
    } else {
        16u32 + (slot.proto_slot as u32) * 8
    };
    *cell = FusedYsIcCell {
        ic_valid_epoch: slot.ic_valid_epoch,
        callee_bits,
        expected_proto_val_bits: slot.expected_proto_val_bits,
        fn_addr: slot.fn_addr as u64,
        uv_ptr,
        callee_oid: slot.callee_oid,
        callee_shape: slot.callee_shape,
        init_pc: slot.init_pc as u32,
        flags: cell_flags,
        req_regs: slot.req,
        param_count: slot.param_count,
        proto_byte_off,
        child_chunk: slot.child_chunk,
        child_gen_proto: slot.child_gen_proto,
        child_gen_shape: slot.child_gen_shape,
        _pad: 0,
        empty_reg_mask: slot.empty_reg_mask,
        this_reg_mask: slot.this_reg_mask,
        undef_param_mask: slot.undef_param_mask,
    };
}

/// Materialization helper when an inline x86-64 `FusedYsIcCell` child suspends (`GEN_STATUS_YIELD`).
/// Drains any nested `PENDING_YS_CHILD_BITS`, allocates/recycles `GeneratorData`, and attaches the
/// child either to `vm.heap.generators[vm.jit_active_gen_gid]` (O(1)!) or to `PENDING_YS_CHILD_BITS`
/// when the parent itself is a stack-allocated inline fused generator.
/// NOTE: Intentionally NOT `#[cold]` — invoked on every token yielded through nested `yield*` chains!
pub extern "C" fn baseline_gen_fused_inline_yield(
    vm: *mut Vm,
    parent_regs_ptr: *mut u64,
    cell_ptr: *const FusedYsIcCell,
    child_regs_ptr: *const u64,
    this_bits: u64,
    packed_pc_dst: u64,
) {
    let vm_ref = unsafe { &mut *vm };
    let cell = unsafe { &*cell_ptr };
    let out_pc = (packed_pc_dst & 0xFFFF_FFFF) as usize;
    let out_dst = (packed_pc_dst >> 32) as u16;
    let req = cell.req_regs as usize;
    let init_slice = unsafe { std::slice::from_raw_parts(child_regs_ptr, req) };
    let saved_upvalues = if (cell.flags & FUSED_YS_FLAG_HAS_CAPTURED_LOCALS) != 0 {
        drain_lazy_pending_upvalues(child_regs_ptr as *mut u64)
    } else {
        Vec::new()
    };

    // Single `GEN_HOT_TLS` access: drains `pending_ys_bits` AND pops a recycled `(oid, gid)` from
    // `fast_ys_slots` (cross-root LIFO reuse within same `stamp` -> hits ~99.9% of `yield*` yields!).
    let (nested_ys_bits, root_oid, popped_fast) = GEN_HOT_TLS.with(|hcell| unsafe {
        let tls = &mut *hcell.get();
        let nb = tls.pending_ys_bits;
        if nb != Value::EMPTY.bits() {
            tls.pending_ys_bits = Value::EMPTY.bits();
        }
        let r = tls.active_root_oid;
        let popped = if vm_ref.heap.max_heap_bytes == 0
            && saved_upvalues.is_empty()
            && r != INVALID_OBJ
        {
            let stamp = tls.stamp_for(vm_ref);
            tls.pop_fast_slot(stamp)
        } else {
            None
        };
        (nb, r, popped)
    });
    let yield_star_iter = if nested_ys_bits != Value::EMPTY.bits() {
        Some(Value::from_bits(nested_ys_bits))
    } else {
        None
    };

    let child_oid = 'alloc_oid: {
        if let Some(mut f) = popped_fast {
            let oid_u = f.oid as usize;
            let gid_u = f.gid as usize;
            if oid_u < vm_ref.heap.objects.len() && gid_u < vm_ref.heap.generators.len() {
                let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid_u) };
                let g = unsafe { vm_ref.heap.generators.get_unchecked(gid_u) };
                if obj.kind == ObjKind::Generator
                    && obj.extra == f.gid
                    && obj.slot_len == 0
                    && obj.overflow == NO_OVERFLOW
                    && obj.flags == 0
                    && g.state == GeneratorState::Completed
                    && g.saved_regs.is_empty()
                {
                    f.owner_root_oid = root_oid;
                    let shape = cell.child_gen_shape;
                    unsafe {
                        vm_ref.heap.objects.get_unchecked_mut(oid_u).shape = shape;
                    }
                    let g = unsafe { vm_ref.heap.generators.get_unchecked_mut(gid_u) };
                    g.closure_obj = cell.callee_oid;
                    g.chunk_idx = cell.child_chunk;
                    g.this_val = Value::from_bits(this_bits);
                    g.pc = out_pc;
                    g.yield_dst = out_dst;
                    if g.saved_regs.capacity() > GEN_REGS_MAX_RETAIN_CAP
                        && req <= GEN_REGS_MAX_RETAIN_CAP
                    {
                        g.saved_regs.clear();
                        g.saved_regs.shrink_to(GEN_REGS_MAX_RETAIN_CAP);
                    }
                    copy_bits_into_saved_regs(&mut g.saved_regs, init_slice);
                    g.yield_star_iter = yield_star_iter;
                    g.yield_star_next = None;
                    g.state = GeneratorState::SuspendedYield;
                    g.is_simple = yield_star_iter.is_none();
                    g.cached_clean_shape = shape;
                    g.cached_clean_epoch = vm_ref.proto_epoch;
                    if !vm_ref.dirty_cards_ptr.is_null() {
                        unsafe {
                            *vm_ref.dirty_cards_ptr.add(((f.oid >> 9) & 8191) as usize) = 1;
                        }
                    }
                    // Tag active & (if parent is stack-buffered) publish `child_oid` in ONE TLS op!
                    let child_val = Value::from_obj_id(f.oid);
                    let agid = vm_ref.jit_active_gen_gid as usize;
                    if agid < vm_ref.heap.generators.len() {
                        GEN_HOT_TLS.with(|hcell| unsafe {
                            (*hcell.get()).active_ys_tags[oid_u & INTERNAL_YS_TAG_MASK] = f;
                        });
                        let pg = unsafe { vm_ref.heap.generators.get_unchecked_mut(agid) };
                        pg.yield_star_iter = Some(child_val);
                        pg.yield_star_next = None;
                        pg.yield_star_async = false;
                        pg.yield_star_sync_wrap = false;
                        pg.is_simple = false;
                    } else {
                        GEN_HOT_TLS.with(|hcell| unsafe {
                            let tls = &mut *hcell.get();
                            tls.active_ys_tags[oid_u & INTERNAL_YS_TAG_MASK] = f;
                            tls.pending_ys_bits = child_val.bits();
                        });
                        attach_lazy_active_stack_only(parent_regs_ptr, child_val);
                    }
                    return;
                }
            }
        }
        let (oid, did_alloc) = alloc_sync_gen_for_yield_star(
            vm_ref,
            cell.child_gen_proto,
            cell.child_gen_shape,
            cell.callee_oid,
            cell.child_chunk,
            this_bits,
            out_pc,
            out_dst,
            init_slice,
            saved_upvalues,
            yield_star_iter,
            true,
        );
        if did_alloc {
            vm_ref.sync_jit_ptrs();
        }
        break 'alloc_oid oid;
    };

    let child_val = Value::from_obj_id(child_oid);
    let agid = vm_ref.jit_active_gen_gid as usize;
    if agid < vm_ref.heap.generators.len() {
        let pg = unsafe { vm_ref.heap.generators.get_unchecked_mut(agid) };
        pg.yield_star_iter = Some(child_val);
        pg.yield_star_next = None;
        pg.yield_star_async = false;
        pg.yield_star_sync_wrap = false;
        pg.is_simple = false;
    } else {
        hot_tls_set_pending_ys_bits(child_val.bits());
        attach_lazy_active_stack_only(parent_regs_ptr, child_val);
    }
}

/// Ultra-lean attach helper when a `FusedYsIcCell` child returned `GEN_STATUS_TAIL_YIELD`:
/// intermediate tail `return yield*` frames NEVER materialized themselves; the real suspended leaf
/// generator OID is already sitting in `GEN_HOT_TLS.pending_ys_bits`!
pub extern "C" fn baseline_gen_fused_inline_tail_attach(vm: *mut Vm, parent_regs_ptr: *mut u64) {
    let vm_ref = unsafe { &mut *vm };
    let agid = vm_ref.jit_active_gen_gid as usize;
    if agid < vm_ref.heap.generators.len() {
        let nested_bits = hot_tls_take_pending_ys_bits();
        if nested_bits != Value::EMPTY.bits() {
            let pg = unsafe { vm_ref.heap.generators.get_unchecked_mut(agid) };
            pg.yield_star_iter = Some(Value::from_bits(nested_bits));
            pg.yield_star_next = None;
            pg.yield_star_async = false;
            pg.yield_star_sync_wrap = false;
            pg.is_simple = false;
        }
    } else {
        // Parent itself is stack-buffered (`jit_active_gen_gid == u32::MAX`) and non-tail: leave
        // `pending_ys_bits` untouched so parent's caller drains it into `parent.yield_star_iter`,
        // and mirror into `ACTIVE_GEN_STACK` if parent was invoked via `fill_ic`!
        let nested_bits = GEN_HOT_TLS.with(|cell| unsafe { (*cell.get()).pending_ys_bits });
        if nested_bits != Value::EMPTY.bits() {
            attach_lazy_active_stack_only(parent_regs_ptr, Value::from_bits(nested_bits));
        }
    }
}

/// Cold materialization helper when an inline x86-64 `FusedYsIcCell` child bails (`GEN_STATUS_BAILOUT`).
#[cold]
pub extern "C" fn baseline_gen_fused_inline_bailout(
    vm: *mut Vm,
    parent_regs_ptr: *mut u64,
    cell_ptr: *const FusedYsIcCell,
    child_regs_ptr: *const u64,
    this_bits: u64,
    out_pc_and_cells: *mut u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let cell = unsafe { &*cell_ptr };
    let packed = unsafe { *out_pc_and_cells };
    let out_pc = (packed & 0xFFFF_FFFF) as usize;
    let has_live_cells = (packed >> 32) as u32;
    let req = cell.req_regs as usize;
    let init_slice = unsafe { std::slice::from_raw_parts(child_regs_ptr, req) };
    let saved_upvalues = if (cell.flags & FUSED_YS_FLAG_HAS_CAPTURED_LOCALS) != 0 {
        drain_lazy_pending_upvalues(child_regs_ptr as *mut u64)
    } else {
        Vec::new()
    };
    hot_tls_set_pending_ys_bits(Value::EMPTY.bits());
    let (child_oid, _) = alloc_sync_gen_for_yield_star(
        vm_ref,
        cell.child_gen_proto,
        cell.child_gen_shape,
        cell.callee_oid,
        cell.child_chunk,
        this_bits,
        out_pc,
        u16::MAX,
        init_slice,
        saved_upvalues,
        None,
        false,
    );
    vm_ref.sync_jit_ptrs();
    let child_val = Value::from_obj_id(child_oid);
    if has_live_cells != 0 {
        if let Some(pgid) = find_executing_gen_idx(vm_ref, parent_regs_ptr) {
            if vm_ref.heap.generators[pgid].is_simple {
                let mut st = YS_STATUS_BAILOUT;
                let res = yield_star_slow_with_live_cells(vm_ref, pgid, child_val, &mut st);
                unsafe {
                    *out_pc_and_cells = st as u64;
                }
                return res;
            }
        }
    }
    unsafe {
        *out_pc_and_cells = FUSED_YS_BAILOUT_AT_YS as u64;
    }
    child_val.bits()
}

/// Fused `Call`/`CallThis` + `Op::YieldStar` slow/IC-fill helper (`FusedYsIcCell` miss path).
pub extern "C" fn baseline_gen_call_yield_star_fill_ic(
    vm: *mut Vm,
    parent_regs_ptr: *mut u64,
    callee_bits: u64,
    this_bits: u64,
    args_ptr: *const u64,
    out_ptr: *mut FusedYsCallOut,
) -> u64 {
    let out = unsafe { &mut *out_ptr };
    baseline_gen_call_yield_star_inner(
        vm,
        parent_regs_ptr,
        callee_bits,
        this_bits,
        args_ptr,
        &mut out.status_and_argc as *mut u64,
        out.cell_ptr,
    )
}

#[inline]
fn baseline_gen_call_yield_star_inner(
    vm: *mut Vm,
    parent_regs_ptr: *mut u64,
    callee_bits: u64,
    this_bits: u64,
    args_ptr: *const u64,
    status_and_argc: *mut u64,
    ic_cell_ptr: *mut FusedYsIcCell,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let packed = unsafe { *status_and_argc };
    let argc = (packed & 0xFFFF_FFFF) as usize;
    let has_live_cells = (packed >> 32) as u32;

    let int_word = unsafe { (*vm_ref.interrupt_word_ptr).load(Ordering::Relaxed) };
    if !should_bail_gen_for_gc(vm_ref, 1)
        && int_word == 0
        && vm_ref.jit_depth < vm_ref.effective_max_call_depth
        && vm_ref.jit_depth < MAX_DIRECT_GEN_DEPTH
    {
        if let Some(callee_oid) = Value::from_bits(callee_bits).as_obj_id() {
            let vm_id = vm_ref.vm_instance_id;
            let ckpt_epoch = vm_ckpt_epoch(vm_ref);
            let ic_valid_epoch = vm_ref.ic_valid_epoch;
            let drop_epoch = GEN_REG_DROP_EPOCH.load(Ordering::Acquire);
            let acc_len = vm_ref.heap.accessors.len();
            let cache_slot = (callee_oid as usize) & FUSED_CALLEE_CACHE_MASK;

            let mut cid_cached = usize::MAX;
            let cached_opt = FUSED_CALLEE_CACHE.with(|c| {
                let s = c[cache_slot].get();
                if s.callee_oid == callee_oid
                    && s.ic_valid_epoch == ic_valid_epoch
                    && s.vm_id == vm_id
                    && s.ckpt_epoch == ckpt_epoch
                    && s.drop_epoch == drop_epoch
                    && s.acc_len == acc_len
                {
                    let obj = &vm_ref.heap.objects[callee_oid as usize];
                    if obj.shape == s.callee_shape
                        && (s.proto_slot == u16::MAX
                            || obj.inline_slots[s.proto_slot as usize].bits()
                                == s.expected_proto_val_bits)
                    {
                        cid_cached = obj.extra as usize;
                        return Some((s, true));
                    }
                }
                None
            });

            let resolved = match cached_opt {
                Some(pair) => Some(pair),
                None => resolve_fused_callee_cold(
                    vm_ref,
                    callee_oid,
                    vm_id,
                    ckpt_epoch,
                    ic_valid_epoch,
                    drop_epoch,
                    acc_len,
                    cache_slot,
                ),
            };

            if let Some((slot, can_cache)) = resolved {
                let cid = if cid_cached != usize::MAX {
                    cid_cached
                } else {
                    unsafe { vm_ref.heap.objects.get_unchecked(callee_oid as usize).extra as usize }
                };
                if can_cache && !ic_cell_ptr.is_null() {
                    let cell = unsafe { &mut *ic_cell_ptr };
                    populate_fused_ys_ic_cell(vm_ref, cell, callee_bits, &slot, cid);
                }
                let needs_active_stack = (slot.flags & FUSED_FLAG_NEEDS_ACTIVE_STACK) != 0;
                let sp_ok = !needs_active_stack
                    || ACTIVE_GEN_SP.with(|sp| sp.get() < ACTIVE_GEN_STACK_LEN);
                if sp_ok {
                    let this_val = Value::from_bits(this_bits);
                    let eff_this_opt = if (slot.flags & FUSED_FLAG_STRICT_OR_ARROW) == 0
                        && !this_val.is_obj()
                    {
                        if this_val.is_nullish() {
                            Some(Value::from_obj_id(vm_ref.global_obj).bits())
                        } else {
                            None
                        }
                    } else {
                        Some(this_bits)
                    };
                    if let Some(eff_this) = eff_this_opt {
                        let req = slot.req as usize;
                        let init_pc = slot.init_pc as usize;
                        let child_chunk = slot.child_chunk as usize;
                        let child_gen_proto = slot.child_gen_proto;
                        let child_gen_shape = slot.child_gen_shape;
                        let child_fn: BaselineGenFn = unsafe {
                            std::mem::transmute::<usize, BaselineGenFn>(slot.fn_addr)
                        };

                        let mut stack_buf = std::mem::MaybeUninit::<[u64; STACK_GEN_MAX_REGS]>::uninit();
                        let child_regs_ptr = stack_buf.as_mut_ptr() as *mut u64;
                        let copy_n = argc.min(slot.param_count as usize).min(req);
                        if copy_n > 0 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(args_ptr, child_regs_ptr, copy_n);
                            }
                        }
                        let undef_bits = Value::UNDEFINED.bits();
                        if copy_n < req {
                            unsafe {
                                std::slice::from_raw_parts_mut(
                                    child_regs_ptr.add(copy_n),
                                    req - copy_n,
                                )
                                .fill(undef_bits);
                            }
                        }
                        // Precomputed prologue bitmasks: ZERO bytecode scanning on hot `yield*`!
                        let mut em = slot.empty_reg_mask;
                        if em != 0 {
                            let empty_bits = Value::EMPTY.bits();
                            while em != 0 {
                                let r = em.trailing_zeros() as usize;
                                em &= em - 1;
                                unsafe {
                                    *child_regs_ptr.add(r) = empty_bits;
                                }
                            }
                        }
                        let mut tm = slot.this_reg_mask;
                        if tm != 0 {
                            while tm != 0 {
                                let r = tm.trailing_zeros() as usize;
                                tm &= tm - 1;
                                unsafe {
                                    *child_regs_ptr.add(r) = eff_this;
                                }
                            }
                        }
                        let mut um = slot.undef_param_mask;
                        if um != 0 {
                            while um != 0 {
                                let r = um.trailing_zeros() as usize;
                                um &= um - 1;
                                unsafe {
                                    *child_regs_ptr.add(r) = undef_bits;
                                }
                            }
                        }

                        let prev_cobj = vm_ref.jit_closure_obj;
                        let prev_uv = vm_ref.jit_closure_uv_ptr;
                        let prev_active_gid = vm_ref.jit_active_gen_gid;
                        vm_ref.jit_closure_obj = callee_oid;
                        vm_ref.jit_closure_uv_ptr =
                            unsafe { vm_ref.heap.closure_headers.get_unchecked(cid).uv_ptr };
                        vm_ref.jit_active_gen_gid = u32::MAX;
                        vm_ref.pending_exception_bits = 0;
                        vm_ref.jit_depth += 1;
                        vm_ref.jit_stats.jit_entry_calls += 1;

                        let mut out_pc: u32 = init_pc as u32;
                        let mut out_dst: u16 = u16::MAX;
                        let mut out_status: u32 = GEN_STATUS_BAILOUT;
                        let pushed = if needs_active_stack {
                            active_gen_push(child_regs_ptr, LAZY_GEN_GID)
                        } else {
                            false
                        };
                        let ret_bits = unsafe {
                            child_fn(
                                vm_ref as *mut Vm,
                                child_regs_ptr,
                                eff_this,
                                init_pc as u32,
                                &mut out_pc,
                                &mut out_dst,
                                &mut out_status,
                            )
                        };
                        let mut pending_ys_bits = if pushed {
                            active_gen_pop(true)
                        } else {
                            Value::EMPTY.bits()
                        };
                        // Drain `GEN_HOT_TLS.pending_ys_bits` if a nested inline `FusedYsIcCell` yielded inside!
                        let inline_ys_bits = hot_tls_take_pending_ys_bits();
                        if pending_ys_bits == Value::EMPTY.bits() {
                            pending_ys_bits = inline_ys_bits;
                        }

                        vm_ref.jit_depth -= 1;
                        vm_ref.jit_active_gen_gid = prev_active_gid;
                        vm_ref.jit_closure_obj = prev_cobj;
                        vm_ref.jit_closure_uv_ptr = prev_uv;

                        match out_status {
                            GEN_STATUS_RETURN => {
                                sync_jit_ptrs_if_stale(vm_ref);
                                unsafe {
                                    *status_and_argc = FUSED_YS_DONE as u64;
                                }
                                return ret_bits;
                            }
                            GEN_STATUS_YIELD => {
                                let init_slice = unsafe {
                                    std::slice::from_raw_parts(child_regs_ptr, req)
                                };
                                let saved_upvalues = if needs_active_stack {
                                    drain_lazy_pending_upvalues(child_regs_ptr)
                                } else {
                                    Vec::new()
                                };
                                let yield_star_iter = if pending_ys_bits != Value::EMPTY.bits() {
                                    Some(Value::from_bits(pending_ys_bits))
                                } else {
                                    None
                                };
                                let (child_oid, did_alloc) = alloc_sync_gen_for_yield_star(
                                    vm_ref,
                                    child_gen_proto,
                                    child_gen_shape,
                                    callee_oid,
                                    child_chunk as u32,
                                    eff_this,
                                    out_pc as usize,
                                    out_dst,
                                    init_slice,
                                    saved_upvalues,
                                    yield_star_iter,
                                    true,
                                );
                                if did_alloc {
                                    vm_ref.sync_jit_ptrs();
                                } else {
                                    sync_jit_ptrs_if_stale(vm_ref);
                                }
                                let child_val = Value::from_obj_id(child_oid);
                                let agid = vm_ref.jit_active_gen_gid as usize;
                                if agid < vm_ref.heap.generators.len() {
                                    let pg = unsafe { vm_ref.heap.generators.get_unchecked_mut(agid) };
                                    pg.yield_star_iter = Some(child_val);
                                    pg.yield_star_next = None;
                                    pg.yield_star_async = false;
                                    pg.yield_star_sync_wrap = false;
                                    pg.is_simple = false;
                                } else {
                                    hot_tls_set_pending_ys_bits(child_val.bits());
                                    attach_lazy_active_stack_only(parent_regs_ptr, child_val);
                                }
                                unsafe {
                                    *status_and_argc = FUSED_YS_YIELD as u64;
                                }
                                return ret_bits;
                            }
                            GEN_STATUS_TAIL_YIELD => {
                                sync_jit_ptrs_if_stale(vm_ref);
                                if pending_ys_bits != Value::EMPTY.bits() {
                                    let child_val = Value::from_bits(pending_ys_bits);
                                    let agid = vm_ref.jit_active_gen_gid as usize;
                                    if agid < vm_ref.heap.generators.len() {
                                        let pg = unsafe {
                                            vm_ref.heap.generators.get_unchecked_mut(agid)
                                        };
                                        pg.yield_star_iter = Some(child_val);
                                        pg.yield_star_next = None;
                                        pg.yield_star_async = false;
                                        pg.yield_star_sync_wrap = false;
                                        pg.is_simple = false;
                                    } else {
                                        hot_tls_set_pending_ys_bits(pending_ys_bits);
                                        attach_lazy_active_stack_only(parent_regs_ptr, child_val);
                                    }
                                }
                                unsafe {
                                    *status_and_argc = FUSED_YS_YIELD as u64;
                                }
                                return ret_bits;
                            }
                            GEN_STATUS_BAILOUT => {
                                let init_slice = unsafe {
                                    std::slice::from_raw_parts(child_regs_ptr, req)
                                };
                                let saved_upvalues = if needs_active_stack {
                                    drain_lazy_pending_upvalues(child_regs_ptr)
                                } else {
                                    Vec::new()
                                };
                                let (child_oid, _) = alloc_sync_gen_for_yield_star(
                                    vm_ref,
                                    child_gen_proto,
                                    child_gen_shape,
                                    callee_oid,
                                    child_chunk as u32,
                                    eff_this,
                                    out_pc as usize,
                                    u16::MAX,
                                    init_slice,
                                    saved_upvalues,
                                    None,
                                    false,
                                );
                                vm_ref.sync_jit_ptrs();
                                let child_val = Value::from_obj_id(child_oid);
                                if has_live_cells != 0 {
                                    if let Some(pgid) =
                                        find_executing_gen_idx(vm_ref, parent_regs_ptr)
                                    {
                                        if vm_ref.heap.generators[pgid].is_simple {
                                            let mut st = YS_STATUS_BAILOUT;
                                            let res = yield_star_slow_with_live_cells(
                                                vm_ref, pgid, child_val, &mut st,
                                            );
                                            unsafe {
                                                *status_and_argc = st as u64;
                                            }
                                            return res;
                                        }
                                    }
                                }
                                unsafe {
                                    *status_and_argc = FUSED_YS_BAILOUT_AT_YS as u64;
                                }
                                return child_val.bits();
                            }
                            _ => {
                                if needs_active_stack {
                                    let _ = drain_lazy_pending_upvalues(child_regs_ptr);
                                }
                                unsafe {
                                    *status_and_argc = FUSED_YS_EXCEPTION as u64;
                                }
                                return JIT_EXCEPTION_BITS;
                            }
                        }
                    }
                }
            }
        }
    }

    unsafe {
        *status_and_argc = FUSED_YS_FALLBACK as u64;
    }
    Value::UNDEFINED.bits()
}

/// Native `Op::YieldStar` fast path for Baseline-compiled sync generators:
/// - Steps compiled native sync child generators directly via `BaselineGenFn` with ZERO
///   `{ value, done }` object allocation and ZERO `Vm::exec_loop` re-entry!
/// - Handles clean dense `Array` iterables natively (0-len immediate Done, non-empty Yield + `IterKind::Array`).
/// - Handles `Completed` sync generators immediately (`Done(undefined)`).
/// - Cleanly returns `YS_STATUS_BAILOUT` (zero observable side effects) for custom iterators,
///   uncompiled children, interrupts, or GC pressure.
pub extern "C" fn baseline_gen_yield_star(
    vm: *mut Vm,
    parent_regs_ptr: *mut u64,
    iterable_bits: u64,
    status_out: *mut u32,
    has_live_cells: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let int_word = unsafe { (*vm_ref.interrupt_word_ptr).load(Ordering::Relaxed) };
    if !should_bail_gen_for_gc(vm_ref, 1)
        && int_word == 0
        && vm_ref.jit_depth < vm_ref.effective_max_call_depth
        && vm_ref.jit_depth < MAX_DIRECT_GEN_DEPTH
    {
        if let Some(child_oid) = Value::from_bits(iterable_bits).as_obj_id() {
            let child_kind = vm_ref.heap.objects[child_oid as usize].kind;
            if child_kind == ObjKind::Generator {
                if let Some((sa, no_acc)) = check_gen_protos_clean(vm_ref) {
                    if let Some(child_gid) = check_clean_sync_gen_fast(vm_ref, child_oid, sa, no_acc) {
                        let (child_chunk, child_state, child_eligible) = {
                            let cg = &vm_ref.heap.generators[child_gid];
                            let ok = cg.saved_handlers.is_empty()
                                && cg.saved_upvalues.is_empty()
                                && cg.yield_star_iter.is_none()
                                && cg.pending_finally_stack.is_empty()
                                && cg.args_obj.is_none()
                                && cg.saved_args.is_empty();
                            (cg.chunk_idx as usize, cg.state, ok)
                        };
                        if child_state == GeneratorState::Completed {
                            unsafe {
                                *status_out = YS_STATUS_DONE;
                            }
                            return Value::UNDEFINED.bits();
                        }
                        if child_eligible
                            && matches!(
                                child_state,
                                GeneratorState::SuspendedStart | GeneratorState::SuspendedYield
                            )
                        {
                            if let Some((child_fn, child_num_regs)) =
                                lookup_gen_entry_fast(vm_ref, child_chunk)
                            {
                                let (child_regs_ptr, child_this, child_pc, child_cobj) = {
                                    let cg = unsafe {
                                        vm_ref.heap.generators.get_unchecked_mut(child_gid)
                                    };
                                    let req = child_num_regs as usize;
                                    if cg.saved_regs.len() < req {
                                        cg.saved_regs.resize(req, Value::UNDEFINED);
                                    }
                                    if child_state == GeneratorState::SuspendedYield
                                        && cg.yield_dst != u16::MAX
                                    {
                                        cg.saved_regs[cg.yield_dst as usize] = Value::UNDEFINED;
                                    }
                                    cg.state = GeneratorState::Executing;
                                    (
                                        cg.saved_regs.as_mut_ptr() as *mut u64,
                                        cg.this_val.bits(),
                                        cg.pc as u32,
                                        cg.closure_obj,
                                    )
                                };

                                let cid = unsafe {
                                    vm_ref.heap.objects.get_unchecked(child_cobj as usize).extra
                                        as usize
                                };
                                let prev_cobj = vm_ref.jit_closure_obj;
                                let prev_uv = vm_ref.jit_closure_uv_ptr;
                                let prev_active_gid = vm_ref.jit_active_gen_gid;
                                vm_ref.jit_closure_obj = child_cobj;
                                vm_ref.jit_closure_uv_ptr = unsafe {
                                    vm_ref.heap.closure_headers.get_unchecked(cid).uv_ptr
                                };
                                vm_ref.jit_active_gen_gid = child_gid as u32;
                                vm_ref.pending_exception_bits = 0;
                                vm_ref.jit_depth += 1;
                                vm_ref.jit_stats.jit_entry_calls += 1;

                                let mut out_pc: u32 = child_pc;
                                let mut out_dst: u16 = u16::MAX;
                                let mut out_status: u32 = GEN_STATUS_BAILOUT;
                                let ret_bits = unsafe {
                                    child_fn(
                                        vm_ref as *mut Vm,
                                        child_regs_ptr,
                                        child_this,
                                        child_pc,
                                        &mut out_pc,
                                        &mut out_dst,
                                        &mut out_status,
                                    )
                                };

                                vm_ref.jit_depth -= 1;
                                vm_ref.jit_active_gen_gid = prev_active_gid;
                                vm_ref.jit_closure_obj = prev_cobj;
                                vm_ref.jit_closure_uv_ptr = prev_uv;

                                match out_status {
                                    GEN_STATUS_RETURN => {
                                        vm_ref.heap.generators[child_gid].clear_state();
                                        sync_jit_ptrs_if_stale(vm_ref);
                                        unsafe {
                                            *status_out = YS_STATUS_DONE;
                                        }
                                        return ret_bits;
                                    }
                                    GEN_STATUS_YIELD => {
                                        {
                                            let cg = &mut vm_ref.heap.generators[child_gid];
                                            cg.state = GeneratorState::SuspendedYield;
                                            cg.pc = out_pc as usize;
                                            cg.yield_dst = out_dst;
                                        }
                                        attach_parent_yield_star(
                                            vm_ref,
                                            parent_regs_ptr,
                                            Value::from_obj_id(child_oid),
                                        );
                                        sync_jit_ptrs_if_stale(vm_ref);
                                        unsafe {
                                            *status_out = YS_STATUS_YIELD;
                                        }
                                        return ret_bits;
                                    }
                                    GEN_STATUS_BAILOUT => {
                                        let cg = &mut vm_ref.heap.generators[child_gid];
                                        cg.state = GeneratorState::SuspendedYield;
                                        cg.pc = out_pc as usize;
                                        cg.yield_dst = u16::MAX;
                                    }
                                    _ => {
                                        vm_ref.heap.generators[child_gid].clear_state();
                                        unsafe {
                                            *status_out = YS_STATUS_EXCEPTION;
                                        }
                                        return JIT_EXCEPTION_BITS;
                                    }
                                }
                            }
                        }
                    }
                }
            } else if child_kind == ObjKind::Array
                && vm_ref.array_iter_clean_epoch == vm_ref.proto_epoch
                && vm_ref.has_sparse_arrays == 0
            {
                let no_arr_acc = check_gen_protos_clean(vm_ref).is_some_and(|(_, no_acc)| no_acc);
                let arr_obj = vm_ref.heap.objects[child_oid as usize];
                if no_arr_acc
                    && arr_obj.slot_len == 0
                    && (arr_obj.flags & (FLAG_HAS_OWN_META | FLAG_IS_ITERATOR)) == 0
                    && vm_ref.heap.shapes.get(arr_obj.shape).proto == vm_ref.heap.array_proto
                {
                    let aid = arr_obj.extra;
                    let arr = &vm_ref.heap.arrays[aid as usize];
                    if arr.is_empty() {
                        unsafe {
                            *status_out = YS_STATUS_DONE;
                        }
                        return Value::UNDEFINED.bits();
                    }
                    let first = arr[0];
                    if first != Value::EMPTY {
                        let iter_oid = vm_ref.heap.alloc_iter(IterKind::Array {
                            aid,
                            oid: child_oid,
                        });
                        let iter_extra = vm_ref.heap.objects[iter_oid as usize].extra as usize;
                        vm_ref.heap.iters[iter_extra].index = 1;
                        vm_ref.sync_jit_ptrs();
                        attach_parent_yield_star(
                            vm_ref,
                            parent_regs_ptr,
                            Value::from_obj_id(iter_oid),
                        );
                        unsafe {
                            *status_out = YS_STATUS_YIELD;
                        }
                        return first.bits();
                    }
                }
            }
        }
    }

    // Soundness guard: if live captured-local cells exist on this generator's stack frame AND
    // `parent.is_simple == true`, we might have been entered via `resume_sync_gen_next_fast`
    // (which skips `restore_open_upvalues` on `GEN_STATUS_BAILOUT`). Complete the first `yield*`
    // step here so we either stay native (`Done`) or return `GEN_STATUS_YIELD` (which flushes
    // `saved_upvalues` & clears `is_simple`).
    if has_live_cells != 0 {
        if let Some(pgid) = find_executing_gen_idx(vm_ref, parent_regs_ptr) {
            if vm_ref.heap.generators[pgid].is_simple {
                return yield_star_slow_with_live_cells(
                    vm_ref,
                    pgid,
                    Value::from_bits(iterable_bits),
                    status_out,
                );
            }
        }
    }

    unsafe {
        *status_out = YS_STATUS_BAILOUT;
    }
    Value::UNDEFINED.bits()
}

#[cold]
fn yield_star_slow_with_live_cells(
    vm: &mut Vm,
    pgid: usize,
    iterable: Value,
    status_out: *mut u32,
) -> u64 {
    let inner_iter = match vm.iter_init(iterable) {
        Ok(it) => it,
        Err(e) => {
            vm.sync_jit_ptrs();
            unsafe {
                *status_out = YS_STATUS_EXCEPTION;
            }
            return fail(vm, e);
        }
    };
    let next_fn = match vm.get_prop_str(inner_iter, "next") {
        Ok(f) => f,
        Err(e) => {
            vm.sync_jit_ptrs();
            unsafe {
                *status_out = YS_STATUS_EXCEPTION;
            }
            return fail(vm, e);
        }
    };
    let inner_res = match vm.call_value(next_fn, inner_iter, &[Value::UNDEFINED]) {
        Ok(r) => r,
        Err(e) => {
            vm.sync_jit_ptrs();
            unsafe {
                *status_out = YS_STATUS_EXCEPTION;
            }
            return fail(vm, e);
        }
    };
    if !inner_res.is_obj() {
        let err = vm.throw_type_error("Iterator result is not an object");
        vm.sync_jit_ptrs();
        unsafe {
            *status_out = YS_STATUS_EXCEPTION;
        }
        return fail(vm, err);
    }
    let done_val = match vm.get_prop_str(inner_res, "done") {
        Ok(d) => d,
        Err(e) => {
            vm.sync_jit_ptrs();
            unsafe {
                *status_out = YS_STATUS_EXCEPTION;
            }
            return fail(vm, e);
        }
    };
    let is_done = vm.is_truthy(done_val);
    let val = match vm.get_prop_str(inner_res, "value") {
        Ok(v) => v,
        Err(e) => {
            vm.sync_jit_ptrs();
            unsafe {
                *status_out = YS_STATUS_EXCEPTION;
            }
            return fail(vm, e);
        }
    };
    vm.sync_jit_ptrs();
    if is_done {
        unsafe {
            *status_out = YS_STATUS_DONE;
        }
        return val.bits();
    }
    let pg = &mut vm.heap.generators[pgid];
    pg.yield_star_iter = Some(inner_iter);
    pg.yield_star_next = None;
    pg.yield_star_async = false;
    pg.yield_star_sync_wrap = false;
    pg.is_simple = false;
    unsafe {
        *status_out = YS_STATUS_YIELD;
    }
    val.bits()
}

enum GenChainIterOut {
    Yield(u64),
    Done,
    Exception,
}

/// Direct native `BaselineGenFn` stepper for `Op::IterNext` (`for..of` over sync generators):
/// - Zero-array 1-deep fast path when `is_simple` / `yield_star_iter.is_none()` (zero stack overhead
///   and zero TLS/Mutex entry lookup via `vm.jit_gen_entries_ptr[chunk_idx]`!).
/// - Multi-deep `yield*` chain stepper (`try_step_gen_chain_multi`) when `yield_star_iter.is_some()`
///   (e.g. `Lexer.lex -> parseNext -> parseDocument -> pushCount` in `yaml.mjs`), resuming parents
///   directly in `BaselineGenFn` without touching `Vm::exec_loop` or allocating `{ value, done }`!
#[cold]
fn finish_gen_chain_baseline_cold(
    vm: &mut Vm,
    root_oid: u32,
    root_gid: usize,
    out_status: u32,
    out_pc: u32,
    may_ys: bool,
) -> Option<GenChainIterOut> {
    match out_status {
        GEN_STATUS_RETURN => {
            unsafe { vm.heap.generators.get_unchecked_mut(root_gid) }.clear_state();
            if may_ys {
                flush_internal_ys_pool_for_root(vm, root_oid);
            }
            let buf = std::mem::take(&mut vm.heap.generators[root_gid].saved_regs);
            INTERNAL_YS_POOL.with(|cell| cell.borrow_mut().return_regs_buf(buf));
            sync_jit_ptrs_if_stale(vm);
            Some(GenChainIterOut::Done)
        }
        GEN_STATUS_BAILOUT => {
            let g = unsafe { vm.heap.generators.get_unchecked_mut(root_gid) };
            g.state = GeneratorState::SuspendedYield;
            g.pc = out_pc as usize;
            g.yield_dst = u16::MAX;
            None
        }
        _ => {
            unsafe { vm.heap.generators.get_unchecked_mut(root_gid) }.clear_state();
            if may_ys {
                flush_internal_ys_pool_for_root(vm, root_oid);
            }
            vm.sync_jit_ptrs();
            Some(GenChainIterOut::Exception)
        }
    }
}

#[inline]
fn try_step_gen_chain_baseline(vm: &mut Vm, root_oid: u32, root_obj: JsObject) -> Option<GenChainIterOut> {
    if root_obj.extra == NO_EXTRA
        || root_obj.slot_len != 0
        || (root_obj.flags & FLAG_HAS_OWN_META) != 0
    {
        return None;
    }
    let int_word = unsafe { (*vm.interrupt_word_ptr).load(Ordering::Relaxed) };
    if should_bail_gen_for_gc(vm, 0)
        || int_word != 0
        || vm.jit_depth >= vm.effective_max_call_depth
        || vm.jit_depth >= MAX_DIRECT_GEN_DEPTH
    {
        return None;
    }
    let (sa, no_acc) = check_gen_protos_clean(vm)?;
    let root_gid = root_obj.extra as usize;
    let (clean_cached, is_async, is_simple, root_ys_iter, root_chunk, root_state, root_eligible) = {
        let g = vm.heap.generators.get(root_gid)?;
        let clean = g.cached_clean_shape == root_obj.shape
            && g.cached_clean_epoch == vm.proto_epoch;
        if g.is_simple {
            // `g.is_simple == true` already guarantees sync, no handlers/upvalues/finally/args/yield*!
            (clean, false, true, None, g.chunk_idx as usize, g.state, true)
        } else {
            let ok = !g.is_async
                && g.saved_handlers.is_empty()
                && g.saved_upvalues.is_empty()
                && g.pending_finally_stack.is_empty()
                && g.args_obj.is_none()
                && g.saved_args.is_empty();
            (
                clean,
                g.is_async,
                false,
                g.yield_star_iter,
                g.chunk_idx as usize,
                g.state,
                ok,
            )
        }
    };
    if is_async || !root_eligible {
        return None;
    }
    if !clean_cached {
        check_clean_sync_gen_cold(vm, root_oid, root_obj.shape, root_gid, sa, no_acc)?;
    }
    if root_state == GeneratorState::Completed {
        return Some(GenChainIterOut::Done);
    }
    if !matches!(
        root_state,
        GeneratorState::SuspendedStart | GeneratorState::SuspendedYield
    ) {
        return None;
    }
    if let Some(first_child_val) = root_ys_iter {
        if !is_simple {
            return try_step_gen_chain_multi(
                vm,
                root_oid,
                root_gid,
                root_chunk,
                first_child_val,
                sa,
                no_acc,
            );
        }
    }

    // 1-deep ultra-lean fast path (ZERO chain arrays, ZERO ACTIVE_GEN_STACK TLS, 2-cycle entry lookup!)
    let (cur_fn, cur_num_regs) = if root_state == GeneratorState::SuspendedYield
        && !unsafe { vm.heap.generators.get_unchecked(root_gid).saved_regs.is_empty() }
    {
        (lookup_suspended_sync_gen_fn_fast(vm, root_chunk)?, 0u16)
    } else {
        lookup_gen_entry_fast(vm, root_chunk)?
    };
    let (regs_ptr, this_bits, resume_pc, closure_obj) = {
        let g = unsafe { vm.heap.generators.get_unchecked_mut(root_gid) };
        let req = cur_num_regs as usize;
        if req != 0 && g.saved_regs.len() < req {
            g.saved_regs.resize(req, Value::UNDEFINED);
        }
        if root_state == GeneratorState::SuspendedYield && g.yield_dst != u16::MAX {
            unsafe {
                *g.saved_regs.get_unchecked_mut(g.yield_dst as usize) = Value::UNDEFINED;
            }
        }
        g.state = GeneratorState::Executing;
        (
            g.saved_regs.as_mut_ptr() as *mut u64,
            g.this_val.bits(),
            g.pc as u32,
            g.closure_obj,
        )
    };

    let cid = unsafe { vm.heap.objects.get_unchecked(closure_obj as usize).extra as usize };
    let prev_cobj = vm.jit_closure_obj;
    let prev_uv = vm.jit_closure_uv_ptr;
    let prev_active_gid = vm.jit_active_gen_gid;
    vm.jit_closure_obj = closure_obj;
    vm.jit_closure_uv_ptr = unsafe { vm.heap.closure_headers.get_unchecked(cid).uv_ptr };
    vm.jit_active_gen_gid = root_gid as u32;
    vm.pending_exception_bits = 0;
    vm.jit_depth += 1;
    vm.jit_stats.jit_entry_calls += 1;

    // Skip `ActiveGenRootGuard` TLS enter+drop completely for chunks with zero `Op::YieldStar`!
    let may_ys = gen_chunk_may_have_yield_star(root_chunk);
    let _root_guard = if may_ys {
        Some(ActiveGenRootGuard::enter(root_oid))
    } else {
        None
    };
    let mut out_pc: u32 = resume_pc;
    let mut out_dst: u16 = u16::MAX;
    let mut out_status: u32 = GEN_STATUS_BAILOUT;
    let ret_bits = unsafe {
        cur_fn(
            vm as *mut Vm,
            regs_ptr,
            this_bits,
            resume_pc,
            &mut out_pc,
            &mut out_dst,
            &mut out_status,
        )
    };

    vm.jit_depth -= 1;
    vm.jit_active_gen_gid = prev_active_gid;
    vm.jit_closure_obj = prev_cobj;
    vm.jit_closure_uv_ptr = prev_uv;

    if out_status == GEN_STATUS_YIELD {
        let g = unsafe { vm.heap.generators.get_unchecked_mut(root_gid) };
        g.state = GeneratorState::SuspendedYield;
        g.pc = out_pc as usize;
        g.yield_dst = out_dst;
        sync_jit_ptrs_if_stale(vm);
        return Some(GenChainIterOut::Yield(ret_bits));
    }
    finish_gen_chain_baseline_cold(vm, root_oid, root_gid, out_status, out_pc, may_ys)
}

fn try_step_gen_chain_multi(
    vm: &mut Vm,
    root_oid: u32,
    root_gid: usize,
    root_chunk: usize,
    first_child_val: Value,
    sa: Atom,
    no_acc: bool,
) -> Option<GenChainIterOut> {
    let proto_epoch = vm.proto_epoch;

    // Ultra-fast 2-frame (`root -> simple leaf`) specialization: ZERO `[u32; 16]` chain arrays,
    // ZERO chain walk loops! Combined with tail `return yield*` elimination (`GEN_STATUS_TAIL_YIELD`),
    // handles ~80%+ of all `for..of` steps across chained `yield*` pipelines!
    if let Some(child_oid) = first_child_val.as_obj_id() {
        if let Some(&child_obj) = vm.heap.objects.get(child_oid as usize) {
            if child_obj.kind == ObjKind::Generator
                && child_obj.extra != NO_EXTRA
                && child_obj.slot_len == 0
                && (child_obj.flags & FLAG_HAS_OWN_META) == 0
            {
                let child_gid = child_obj.extra as usize;
                let fast_leaf = vm.heap.generators.get(child_gid).and_then(|g| {
                    (g.is_simple
                        && g.state == GeneratorState::SuspendedYield
                        && !g.saved_regs.is_empty()
                        && g.cached_clean_shape == child_obj.shape
                        && g.cached_clean_epoch == proto_epoch)
                        .then_some(g.chunk_idx as usize)
                });
                if let Some(child_chunk) = fast_leaf {
                    if let Some(child_fn) = lookup_suspended_sync_gen_fn_fast(vm, child_chunk) {
                        unsafe {
                            vm.heap.generators.get_unchecked_mut(root_gid).state =
                                GeneratorState::Executing;
                        }
                        let _root_guard = ActiveGenRootGuard::enter(root_oid);
                        let (regs_ptr, this_bits, resume_pc, closure_obj) = {
                            let g = unsafe { vm.heap.generators.get_unchecked_mut(child_gid) };
                            if g.yield_dst != u16::MAX {
                                unsafe {
                                    *g.saved_regs.get_unchecked_mut(g.yield_dst as usize) =
                                        Value::UNDEFINED;
                                }
                            }
                            g.state = GeneratorState::Executing;
                            (
                                g.saved_regs.as_mut_ptr() as *mut u64,
                                g.this_val.bits(),
                                g.pc as u32,
                                g.closure_obj,
                            )
                        };
                        let cid = unsafe {
                            vm.heap.objects.get_unchecked(closure_obj as usize).extra as usize
                        };
                        let prev_cobj = vm.jit_closure_obj;
                        let prev_uv = vm.jit_closure_uv_ptr;
                        let prev_active_gid = vm.jit_active_gen_gid;
                        vm.jit_closure_obj = closure_obj;
                        vm.jit_closure_uv_ptr =
                            unsafe { vm.heap.closure_headers.get_unchecked(cid).uv_ptr };
                        vm.jit_active_gen_gid = child_gid as u32;
                        vm.pending_exception_bits = 0;
                        vm.jit_depth += 1;
                        vm.jit_stats.jit_entry_calls += 1;

                        let mut out_pc: u32 = resume_pc;
                        let mut out_dst: u16 = u16::MAX;
                        let mut out_status: u32 = GEN_STATUS_BAILOUT;
                        let ret_bits = unsafe {
                            child_fn(
                                vm as *mut Vm,
                                regs_ptr,
                                this_bits,
                                resume_pc,
                                &mut out_pc,
                                &mut out_dst,
                                &mut out_status,
                            )
                        };

                        vm.jit_depth -= 1;
                        vm.jit_active_gen_gid = prev_active_gid;
                        vm.jit_closure_obj = prev_cobj;
                        vm.jit_closure_uv_ptr = prev_uv;

                        match out_status {
                            GEN_STATUS_YIELD => {
                                {
                                    let cg =
                                        unsafe { vm.heap.generators.get_unchecked_mut(child_gid) };
                                    cg.state = GeneratorState::SuspendedYield;
                                    cg.pc = out_pc as usize;
                                    cg.yield_dst = out_dst;
                                }
                                unsafe {
                                    vm.heap.generators.get_unchecked_mut(root_gid).state =
                                        GeneratorState::SuspendedYield;
                                }
                                sync_jit_ptrs_if_stale(vm);
                                return Some(GenChainIterOut::Yield(ret_bits));
                            }
                            GEN_STATUS_RETURN => {
                                {
                                    let cg =
                                        unsafe { vm.heap.generators.get_unchecked_mut(child_gid) };
                                    cg.state = GeneratorState::Completed;
                                    cg.saved_regs.clear();
                                    cg.this_val = Value::UNDEFINED;
                                    cg.yield_star_iter = None;
                                    cg.yield_star_next = None;
                                    cg.is_simple = true;
                                }
                                let root_non_empty = !unsafe {
                                    vm.heap.generators.get_unchecked(root_gid).saved_regs.is_empty()
                                };
                                let root_entry = if root_non_empty {
                                    lookup_suspended_sync_gen_fn_fast(vm, root_chunk)
                                        .map(|f| (f, 0u16))
                                } else {
                                    lookup_gen_entry_fast(vm, root_chunk)
                                };
                                let Some((root_fn, root_num_regs)) = root_entry else {
                                    {
                                        let rg = unsafe {
                                            vm.heap.generators.get_unchecked_mut(root_gid)
                                        };
                                        rg.yield_star_iter = None;
                                        rg.yield_star_next = None;
                                        if rg.yield_dst != u16::MAX {
                                            let dst = rg.yield_dst as usize;
                                            if rg.saved_regs.len() <= dst {
                                                rg.saved_regs.resize(dst + 1, Value::UNDEFINED);
                                            }
                                            rg.saved_regs[dst] = Value::from_bits(ret_bits);
                                            rg.yield_dst = u16::MAX;
                                        }
                                        rg.state = GeneratorState::SuspendedYield;
                                    }
                                    recycle_completed_ys_child(vm, root_oid, child_oid, child_gid);
                                    return None;
                                };
                                let (r_regs_ptr, r_this_bits, r_resume_pc, r_cobj) = {
                                    let rg =
                                        unsafe { vm.heap.generators.get_unchecked_mut(root_gid) };
                                    if root_num_regs != 0
                                        && rg.saved_regs.len() < root_num_regs as usize
                                    {
                                        rg.saved_regs
                                            .resize(root_num_regs as usize, Value::UNDEFINED);
                                    }
                                    rg.yield_star_iter = None;
                                    rg.yield_star_next = None;
                                    if rg.yield_dst != u16::MAX {
                                        unsafe {
                                            *rg.saved_regs.get_unchecked_mut(rg.yield_dst as usize) =
                                                Value::from_bits(ret_bits);
                                        }
                                        rg.yield_dst = u16::MAX;
                                    }
                                    (
                                        rg.saved_regs.as_mut_ptr() as *mut u64,
                                        rg.this_val.bits(),
                                        rg.pc as u32,
                                        rg.closure_obj,
                                    )
                                };
                                recycle_completed_ys_child(vm, root_oid, child_oid, child_gid);
                                let int_now =
                                    unsafe { (*vm.interrupt_word_ptr).load(Ordering::Relaxed) };
                                if should_bail_gen_for_gc(vm, 0) || int_now != 0 {
                                    unsafe {
                                        vm.heap.generators.get_unchecked_mut(root_gid).state =
                                            GeneratorState::SuspendedYield;
                                    }
                                    return None;
                                }
                                let rcid = unsafe {
                                    vm.heap.objects.get_unchecked(r_cobj as usize).extra as usize
                                };
                                vm.jit_closure_obj = r_cobj;
                                vm.jit_closure_uv_ptr =
                                    unsafe { vm.heap.closure_headers.get_unchecked(rcid).uv_ptr };
                                vm.jit_active_gen_gid = root_gid as u32;
                                vm.pending_exception_bits = 0;
                                vm.jit_depth += 1;
                                vm.jit_stats.jit_entry_calls += 1;

                                let mut r_out_pc: u32 = r_resume_pc;
                                let mut r_out_dst: u16 = u16::MAX;
                                let mut r_out_status: u32 = GEN_STATUS_BAILOUT;
                                let r_ret_bits = unsafe {
                                    root_fn(
                                        vm as *mut Vm,
                                        r_regs_ptr,
                                        r_this_bits,
                                        r_resume_pc,
                                        &mut r_out_pc,
                                        &mut r_out_dst,
                                        &mut r_out_status,
                                    )
                                };

                                vm.jit_depth -= 1;
                                vm.jit_active_gen_gid = prev_active_gid;
                                vm.jit_closure_obj = prev_cobj;
                                vm.jit_closure_uv_ptr = prev_uv;

                                match r_out_status {
                                    GEN_STATUS_YIELD => {
                                        let rg = unsafe {
                                            vm.heap.generators.get_unchecked_mut(root_gid)
                                        };
                                        rg.state = GeneratorState::SuspendedYield;
                                        rg.pc = r_out_pc as usize;
                                        rg.yield_dst = r_out_dst;
                                        sync_jit_ptrs_if_stale(vm);
                                        return Some(GenChainIterOut::Yield(r_ret_bits));
                                    }
                                    GEN_STATUS_RETURN => {
                                        {
                                            let rg = unsafe {
                                                vm.heap.generators.get_unchecked_mut(root_gid)
                                            };
                                            rg.state = GeneratorState::Completed;
                                            rg.saved_regs.clear();
                                            rg.this_val = Value::UNDEFINED;
                                            rg.yield_star_iter = None;
                                            rg.yield_star_next = None;
                                            rg.is_simple = true;
                                        }
                                        flush_internal_ys_pool_for_root(vm, root_oid);
                                        let buf = std::mem::take(
                                            &mut vm.heap.generators[root_gid].saved_regs,
                                        );
                                        INTERNAL_YS_POOL
                                            .with(|cell| cell.borrow_mut().return_regs_buf(buf));
                                        sync_jit_ptrs_if_stale(vm);
                                        return Some(GenChainIterOut::Done);
                                    }
                                    GEN_STATUS_BAILOUT => {
                                        let rg = &mut vm.heap.generators[root_gid];
                                        rg.state = GeneratorState::SuspendedYield;
                                        rg.pc = r_out_pc as usize;
                                        rg.yield_dst = u16::MAX;
                                        return None;
                                    }
                                    _ => {
                                        vm.heap.generators[root_gid].clear_state();
                                        flush_internal_ys_pool_for_root(vm, root_oid);
                                        vm.sync_jit_ptrs();
                                        return Some(GenChainIterOut::Exception);
                                    }
                                }
                            }
                            GEN_STATUS_BAILOUT => {
                                {
                                    let cg = &mut vm.heap.generators[child_gid];
                                    cg.state = GeneratorState::SuspendedYield;
                                    cg.pc = out_pc as usize;
                                    cg.yield_dst = u16::MAX;
                                }
                                vm.heap.generators[root_gid].state = GeneratorState::SuspendedYield;
                                return None;
                            }
                            _ => {
                                vm.heap.generators[child_gid].clear_state();
                                vm.heap.generators[root_gid].clear_state();
                                flush_internal_ys_pool_for_root(vm, root_oid);
                                vm.sync_jit_ptrs();
                                return Some(GenChainIterOut::Exception);
                            }
                        }
                    }
                }
            }
        }
    }

    const MAX_CHAIN: usize = 16;
    let mut chain_oid: [u32; MAX_CHAIN] = [0; MAX_CHAIN];
    let mut chain_gid: [usize; MAX_CHAIN] = [0; MAX_CHAIN];
    let mut chain_chunk: [usize; MAX_CHAIN] = [0; MAX_CHAIN];

    // Root frame (depth 0) was already validated by `try_step_gen_chain_baseline`!
    // Defer `lookup_gen_entry_fast` until a frame is actually executed (skips 50-75% of lookups
    // on deep `yield*` chains where outer frames stay suspended across tokens!).
    chain_oid[0] = root_oid;
    chain_gid[0] = root_gid;
    chain_chunk[0] = root_chunk;
    let mut depth = 1usize;
    let mut cur_oid = first_child_val.as_obj_id()?;
    let leaf_was_yield;

    loop {
        if depth >= MAX_CHAIN {
            return None;
        }
        // Fused single-pass `objects[cur_oid]` + `generators[gid]` check (eliminates double load!)
        let obj = *vm.heap.objects.get(cur_oid as usize)?;
        if obj.kind != ObjKind::Generator
            || obj.extra == NO_EXTRA
            || obj.slot_len != 0
            || (obj.flags & FLAG_HAS_OWN_META) != 0
        {
            return None;
        }
        let gid = obj.extra as usize;
        let (clean_cached, is_simple, state, chunk_idx, next_ys) = {
            let g = vm.heap.generators.get(gid)?;
            if g.is_async {
                return None;
            }
            let clean = g.cached_clean_shape == obj.shape && g.cached_clean_epoch == proto_epoch;
            if g.is_simple {
                (clean, true, g.state, g.chunk_idx as usize, None)
            } else {
                if !g.saved_handlers.is_empty()
                    || !g.saved_upvalues.is_empty()
                    || !g.pending_finally_stack.is_empty()
                    || g.args_obj.is_some()
                    || !g.saved_args.is_empty()
                {
                    return None;
                }
                (clean, false, g.state, g.chunk_idx as usize, g.yield_star_iter)
            }
        };
        if !clean_cached {
            check_clean_sync_gen_cold(vm, cur_oid, obj.shape, gid, sa, no_acc)?;
        }
        if !matches!(
            state,
            GeneratorState::SuspendedStart | GeneratorState::SuspendedYield
        ) {
            return None;
        }
        let is_yield = state == GeneratorState::SuspendedYield;
        chain_oid[depth] = cur_oid;
        chain_gid[depth] = gid;
        chain_chunk[depth] = chunk_idx;
        depth += 1;
        if is_simple {
            leaf_was_yield = is_yield;
            break;
        }
        match next_ys {
            None => {
                leaf_was_yield = is_yield;
                break;
            }
            Some(ys_val) => {
                cur_oid = ys_val.as_obj_id()?;
            }
        }
    }

    // Validate leaf entry up-front before changing any parent state!
    // On `SuspendedYield` with non-empty `saved_regs` (99.9% of steps!), skip `GEN_REG_DROP_EPOCH`
    // atomic load & `GEN_FAST_NUM_REGS` TLS lookup completely!
    let leaf_gid = chain_gid[depth - 1];
    let (mut cur_fn, mut cur_num_regs) = if leaf_was_yield
        && !unsafe { vm.heap.generators.get_unchecked(leaf_gid).saved_regs.is_empty() }
    {
        (lookup_suspended_sync_gen_fn_fast(vm, chain_chunk[depth - 1])?, 0u16)
    } else {
        lookup_gen_entry_fast(vm, chain_chunk[depth - 1])?
    };

    // Mark all delegated parent frames `Executing` while the active child runs (ECMA-262 re-entrancy!).
    for &pgid in &chain_gid[..depth - 1] {
        unsafe {
            vm.heap.generators.get_unchecked_mut(pgid).state = GeneratorState::Executing;
        }
    }

    let _root_guard = ActiveGenRootGuard::enter(root_oid);
    let prev_cobj = vm.jit_closure_obj;
    let prev_uv = vm.jit_closure_uv_ptr;
    let prev_active_gid = vm.jit_active_gen_gid;
    vm.jit_depth += 1;

    let mut cur_was_yield = leaf_was_yield;
    let mut sent_val = Value::UNDEFINED;
    let outcome = loop {
        let cur_oid = chain_oid[depth - 1];
        let cur_gid = chain_gid[depth - 1];

        let (regs_ptr, this_bits, resume_pc, closure_obj) = {
            let g = unsafe { vm.heap.generators.get_unchecked_mut(cur_gid) };
            let req = cur_num_regs as usize;
            if req != 0 && g.saved_regs.len() < req {
                g.saved_regs.resize(req, Value::UNDEFINED);
            }
            if cur_was_yield && g.yield_dst != u16::MAX {
                unsafe {
                    *g.saved_regs.get_unchecked_mut(g.yield_dst as usize) = sent_val;
                }
            }
            g.state = GeneratorState::Executing;
            (
                g.saved_regs.as_mut_ptr() as *mut u64,
                g.this_val.bits(),
                g.pc as u32,
                g.closure_obj,
            )
        };

        let cid = unsafe { vm.heap.objects.get_unchecked(closure_obj as usize).extra as usize };
        vm.jit_closure_obj = closure_obj;
        vm.jit_closure_uv_ptr = unsafe { vm.heap.closure_headers.get_unchecked(cid).uv_ptr };
        vm.jit_active_gen_gid = cur_gid as u32;
        vm.pending_exception_bits = 0;
        vm.jit_stats.jit_entry_calls += 1;

        let mut out_pc: u32 = resume_pc;
        let mut out_dst: u16 = u16::MAX;
        let mut out_status: u32 = GEN_STATUS_BAILOUT;
        let ret_bits = unsafe {
            cur_fn(
                vm as *mut Vm,
                regs_ptr,
                this_bits,
                resume_pc,
                &mut out_pc,
                &mut out_dst,
                &mut out_status,
            )
        };

        match out_status {
            GEN_STATUS_YIELD => {
                {
                    let g = unsafe { vm.heap.generators.get_unchecked_mut(cur_gid) };
                    g.state = GeneratorState::SuspendedYield;
                    g.pc = out_pc as usize;
                    g.yield_dst = out_dst;
                }
                for &pgid in &chain_gid[..depth - 1] {
                    unsafe {
                        vm.heap.generators.get_unchecked_mut(pgid).state =
                            GeneratorState::SuspendedYield;
                    }
                }
                sync_jit_ptrs_if_stale(vm);
                break Some(GenChainIterOut::Yield(ret_bits));
            }
            GEN_STATUS_RETURN => {
                // Lean GC-exact clear (handlers/upvalues/finally/args were already verified empty!)
                {
                    let cg = unsafe { vm.heap.generators.get_unchecked_mut(cur_gid) };
                    cg.state = GeneratorState::Completed;
                    cg.saved_regs.clear();
                    cg.this_val = Value::UNDEFINED;
                    cg.yield_star_iter = None;
                    cg.yield_star_next = None;
                    cg.is_simple = true;
                }
                depth -= 1;
                if depth == 0 {
                    flush_internal_ys_pool_for_root(vm, root_oid);
                    let buf = std::mem::take(&mut vm.heap.generators[cur_gid].saved_regs);
                    INTERNAL_YS_POOL.with(|cell| cell.borrow_mut().return_regs_buf(buf));
                    sync_jit_ptrs_if_stale(vm);
                    break Some(GenChainIterOut::Done);
                }
                let parent_gid = chain_gid[depth - 1];
                let parent_non_empty =
                    !unsafe { vm.heap.generators.get_unchecked(parent_gid).saved_regs.is_empty() };
                let next_entry = if parent_non_empty {
                    lookup_suspended_sync_gen_fn_fast(vm, chain_chunk[depth - 1]).map(|f| (f, 0u16))
                } else {
                    lookup_gen_entry_fast(vm, chain_chunk[depth - 1])
                };
                let Some((next_fn, next_num_regs)) = next_entry else {
                    {
                        let pg = unsafe { vm.heap.generators.get_unchecked_mut(parent_gid) };
                        pg.yield_star_iter = None;
                        pg.yield_star_next = None;
                        if pg.yield_dst != u16::MAX {
                            let dst = pg.yield_dst as usize;
                            if pg.saved_regs.len() <= dst {
                                pg.saved_regs.resize(dst + 1, Value::UNDEFINED);
                            }
                            pg.saved_regs[dst] = Value::from_bits(ret_bits);
                            pg.yield_dst = u16::MAX;
                        }
                    }
                    recycle_completed_ys_child(vm, root_oid, cur_oid, cur_gid);
                    for &pgid in &chain_gid[..depth] {
                        vm.heap.generators[pgid].state = GeneratorState::SuspendedYield;
                    }
                    break None;
                };
                {
                    let pg = unsafe { vm.heap.generators.get_unchecked_mut(parent_gid) };
                    if next_num_regs != 0 && pg.saved_regs.len() < next_num_regs as usize {
                        pg.saved_regs
                            .resize(next_num_regs as usize, Value::UNDEFINED);
                    }
                    pg.yield_star_iter = None;
                    pg.yield_star_next = None;
                    if pg.yield_dst != u16::MAX {
                        unsafe {
                            *pg.saved_regs.get_unchecked_mut(pg.yield_dst as usize) =
                                Value::from_bits(ret_bits);
                        }
                        pg.yield_dst = u16::MAX;
                    }
                }
                // `parent.yield_star_iter` is now `None`: `cur_oid` has zero remaining references
                // if it was an internal non-escaping `yield*` child -> recycle immediately!
                recycle_completed_ys_child(vm, root_oid, cur_oid, cur_gid);
                let int_now = unsafe { (*vm.interrupt_word_ptr).load(Ordering::Relaxed) };
                if should_bail_gen_for_gc(vm, 1) || int_now != 0 {
                    for &pgid in &chain_gid[..depth] {
                        vm.heap.generators[pgid].state = GeneratorState::SuspendedYield;
                    }
                    break None;
                }
                cur_fn = next_fn;
                cur_num_regs = next_num_regs;
                cur_was_yield = false;
                sent_val = Value::UNDEFINED;
            }
            GEN_STATUS_BAILOUT => {
                {
                    let g = &mut vm.heap.generators[cur_gid];
                    g.state = GeneratorState::SuspendedYield;
                    g.pc = out_pc as usize;
                    g.yield_dst = u16::MAX;
                }
                for &pgid in &chain_gid[..depth - 1] {
                    vm.heap.generators[pgid].state = GeneratorState::SuspendedYield;
                }
                break None;
            }
            _ => {
                // GEN_STATUS_EXCEPTION: all frames in `chain[..depth]` have empty `saved_handlers`
                // and `pending_finally_stack`, so every frame in the chain completes cleanly.
                for &gid_i in &chain_gid[..depth] {
                    vm.heap.generators[gid_i].clear_state();
                }
                flush_internal_ys_pool_for_root(vm, root_oid);
                vm.sync_jit_ptrs();
                break Some(GenChainIterOut::Exception);
            }
        }
    };

    vm.jit_depth -= 1;
    vm.jit_active_gen_gid = prev_active_gid;
    vm.jit_closure_obj = prev_cobj;
    vm.jit_closure_uv_ptr = prev_uv;
    outcome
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
fn resolve_string_proto_slot_clean(vm_ref: &Vm, atom: Atom) -> Option<(u32, u16)> {
    let mut cur = vm_ref.heap.string_proto;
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
fn resolve_proto_getter_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u32)> {
    if vm_ref.heap.accessors.is_empty() {
        return None;
    }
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
        if let Some(acc) = vm_ref.heap.accessors.get(&(cur, atom)) {
            let getter_oid = acc.getter?.as_obj_id()?;
            let gobj = vm_ref.heap.objects.get(getter_oid as usize)?;
            if gobj.kind != ObjKind::Closure || gobj.extra == NO_EXTRA {
                return None;
            }
            let cid = gobj.extra as usize;
            let c_chunk = vm_ref.heap.closure_headers.get(cid)?.chunk_idx as usize;
            if c_chunk >= vm_ref.jit_entries_len || vm_ref.jit_entries_ptr.is_null() {
                return None;
            }
            if unsafe { (*vm_ref.jit_entries_ptr.add(c_chunk)).is_none() } {
                return None;
            }
            if vm_ref.jit_entry_flags_ptr.is_null() {
                return None;
            }
            let eflags = unsafe { *vm_ref.jit_entry_flags_ptr.add(c_chunk) };
            if (eflags & (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN)) != 0 {
                return None;
            }
            if c_chunk <= 0x1FFF_FFFF {
                return Some((getter_oid, c_chunk as u32));
            }
            return None;
        }
        if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
            return None;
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
    baseline_get_prop_fill_ic_inner(vm, obj, ic_idx, site, cell_ptr, false)
}

pub extern "C" fn baseline_get_prop_fill_ic_unwindable(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut PropIcCell,
) -> u64 {
    baseline_get_prop_fill_ic_inner(vm, obj, ic_idx, site, cell_ptr, true)
}

#[inline(always)]
fn baseline_get_prop_fill_ic_inner(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut PropIcCell,
    unwindable: bool,
) -> u64 {
    let res = if unwindable {
        jit_helpers::jit_get_prop_at_unwindable(vm, obj, ic_idx, site)
    } else {
        jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site)
    };
    if res == JIT_EXCEPTION_BITS || res == kodra_vm::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    let val = Value::from_bits(obj);
    if let Some(oid) = val.as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if (hdr.kind as u8) < (ObjKind::Proxy as u8) {
            let chunk_idx = (site >> 32) as usize;
            let atom = vm_ref.program.chunks[chunk_idx].prop_ic_atom(ic_idx as usize);
            let sh = vm_ref.heap.shapes.get(hdr.shape);
            if sh.may_have_own_accessor(atom) {
                return res;
            }
            let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
            if !vm_ref.heap.accessors.is_empty()
                && vm_ref.heap.accessors.contains_key(&(oid, atom))
            {
                return res;
            }
            let cell = unsafe { &mut *cell_ptr };
            if let Some(slot) = sh.lookup(atom) {
                if !is_special || hdr.kind == ObjKind::Plain {
                    let slot_valid = if (slot as usize) < INLINE_SLOTS {
                        hdr.inline_slots[slot as usize] != Value::EMPTY
                    } else if hdr.overflow != NO_OVERFLOW {
                        vm_ref
                            .heap
                            .overflow_slots
                            .get(hdr.overflow as usize)
                            .and_then(|ov| ov.get((slot as usize) - INLINE_SLOTS))
                            .is_some_and(|&v| v != Value::EMPTY)
                    } else {
                        false
                    };
                    if slot_valid {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            16u32 + (slot as u32) * 8
                        } else {
                            0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32)
                        };
                        cell.insert_mru(hdr.shape, enc, u32::MAX, 0);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                    }
                }
            } else if !is_special {
                if let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm_ref, hdr.shape, atom) {
                    vm_ref.watch_proto_atom(atom);
                    let cached_callable_oid = Value::from_bits(res)
                        .as_obj_id()
                        .filter(|&foid| {
                            matches!(
                                vm_ref.heap.objects.get(foid as usize).map(|o| o.kind),
                                Some(ObjKind::Closure | ObjKind::NativeFn)
                            )
                        });
                    if let Some(foid) = cached_callable_oid {
                        cell.insert_ic_epoch_mru(
                            hdr.shape,
                            0x6000_0000,
                            foid,
                            vm_ref.ic_valid_epoch,
                        );
                    } else {
                        let enc = 0x4000_0000 | (slot as u32);
                        let epoch = vm_ref.proto_epoch;
                        cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                    }
                    vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                } else if let Some((getter_oid, getter_chunk)) =
                    resolve_proto_getter_clean(vm_ref, hdr.shape, atom)
                {
                    vm_ref.watch_proto_atom(atom);
                    let enc = 0xC000_0000 | getter_chunk;
                    let ep = vm_ref.ic_valid_epoch;
                    cell.insert_ic_epoch_mru(hdr.shape, enc, getter_oid, ep);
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
    } else if val.is_str() {
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ic_atom(ic_idx as usize);
        let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
        if !is_special {
            if let Some((proto_oid, slot)) = resolve_string_proto_slot_clean(vm_ref, atom) {
                vm_ref.watch_proto_atom(atom);
                let cell = unsafe { &mut *cell_ptr };
                let cached_callable_oid = Value::from_bits(res)
                    .as_obj_id()
                    .filter(|&foid| {
                        matches!(
                            vm_ref.heap.objects.get(foid as usize).map(|o| o.kind),
                            Some(ObjKind::Closure | ObjKind::NativeFn)
                        )
                    });
                if let Some(foid) = cached_callable_oid {
                    cell.insert_ic_epoch_mru(
                        STRING_PROTO_SENTINEL_SHAPE,
                        0x6000_0000,
                        foid,
                        vm_ref.ic_valid_epoch,
                    );
                } else {
                    let enc = 0x4000_0000 | (slot as u32);
                    let epoch = vm_ref.proto_epoch;
                    cell.insert_mru(STRING_PROTO_SENTINEL_SHAPE, enc, proto_oid, epoch);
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
    baseline_set_prop_fill_ic_inner(vm, obj, val, ic_idx, site, cell_ptr, false)
}

pub extern "C" fn baseline_set_prop_fill_ic_unwindable(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut SetPropIcCell,
) -> u64 {
    baseline_set_prop_fill_ic_inner(vm, obj, val, ic_idx, site, cell_ptr, true)
}

#[inline(always)]
fn baseline_set_prop_fill_ic_inner(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut SetPropIcCell,
    unwindable: bool,
) -> u64 {
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj).as_obj_id().and_then(|oid| {
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                .then_some((oid, hdr.shape))
        })
    };
    let res = if unwindable {
        jit_helpers::jit_set_prop_at_unwindable(vm, obj, val, ic_idx, site)
    } else {
        jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site)
    };
    if res == JIT_EXCEPTION_BITS || res == kodra_vm::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        if !vm_ref.dirty_cards_ptr.is_null() {
            unsafe {
                *vm_ref.dirty_cards_ptr.add(((oid >> 9) & 8191) as usize) = 1;
            }
        }
    }
    let Some((oid, old_shape)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if oid == vm_ref.global_obj
        || hdr.kind != ObjKind::Plain
        || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
    {
        return res;
    }
    let chunk_idx = (site >> 32) as usize;
    let atom = vm_ref.program.chunks[chunk_idx].prop_ic_atom(ic_idx as usize);
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let cell = unsafe { &mut *cell_ptr };
    if hdr.shape == old_shape {
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if !sh.may_have_own_accessor(atom) {
            if let Some(slot) = sh.lookup(atom) {
                // Soundness guard for shape-embedded data attributes: NEVER cache writes to a
                // non-writable slot even when `FLAG_HAS_OWN_META` is clear!
                if (sh.slot_attrs(slot) & SHAPE_ATTR_WRITABLE) != 0 {
                    let enc = if (slot as usize) < INLINE_SLOTS {
                        16u32 + (slot as u32) * 8
                    } else {
                        0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32)
                    };
                    cell.insert_mru(old_shape, old_shape, enc, 0);
                }
            }
        }
    } else if (hdr.flags & FLAG_NON_EXTENSIBLE) == 0 {
        let old_sh = vm_ref.heap.shapes.get(old_shape);
        let new_sh = vm_ref.heap.shapes.get(hdr.shape);
        if old_sh.proto == new_sh.proto
            && !old_sh.may_have_own_accessor(atom)
            && !new_sh.may_have_own_accessor(atom)
            && old_sh.lookup(atom).is_none()
            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        {
            if let Some(slot) = new_sh.lookup(atom) {
                if (slot as usize) < INLINE_SLOTS
                    && (slot as usize) == old_sh.prop_order.len()
                    && hdr.slot_len == (slot as u16) + 1
                    && new_sh.slot_attrs(slot) == SHAPE_ATTR_DEFAULT
                    && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                {
                    vm_ref.watch_proto_atom(atom);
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
    if hdr.kind != ObjKind::Plain || (hdr.flags & FLAG_ARGUMENTS) != 0 {
        return Value::EMPTY.bits();
    }
    let s = vm_ref.heap.str_ref(sid);
    let Some(atom) = vm_ref.interner.lookup(s) else {
        return Value::EMPTY.bits();
    };
    let sh = vm_ref.heap.shapes.get(hdr.shape);
    if sh.may_have_own_accessor(atom) {
        return Value::EMPTY.bits();
    }
    if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
        return Value::EMPTY.bits();
    }
    let Some(slot) = sh.lookup(atom) else {
        return Value::EMPTY.bits();
    };
    if (slot as usize) < INLINE_SLOTS {
        let v = hdr.inline_slots[slot as usize];
        if v == Value::EMPTY {
            return Value::EMPTY.bits();
        }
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
        return v.bits();
    }
    let ov_idx = (slot as usize) - INLINE_SLOTS;
    if hdr.overflow != NO_OVERFLOW {
        if let Some(ov) = vm_ref.heap.overflow_slots.get(hdr.overflow as usize) {
            if let Some(&v) = ov.get(ov_idx) {
                if v == Value::EMPTY {
                    return Value::EMPTY.bits();
                }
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
    {
        let vm_ref = unsafe { &*vm };
        let cell = unsafe { &*cell_ptr };
        let cur_ep = vm_ref
            .proto_epoch
            .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
        if cell.valid_epoch == cur_ep && cell.entries[2].shape_id != u32::MAX {
            let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
            let vm_mut = unsafe { &mut *vm };
            vm_mut.strings_ptr = vm_mut.heap.strings.as_ptr();
            if res != JIT_EXCEPTION_BITS {
                if let Some(oid) = Value::from_bits(obj_bits).as_obj_id() {
                    if !vm_mut.dirty_cards_ptr.is_null() {
                        unsafe {
                            *vm_mut.dirty_cards_ptr.add(((oid >> 9) & 8191) as usize) = 1;
                        }
                    }
                }
            }
            return res;
        }
    }
    let pre_info = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
            let sid = Value::from_bits(key_bits).as_str_id()?;
            let hdr = vm_ref.heap.objects.get(oid as usize)?;
            (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                .then_some((oid, hdr.shape, sid))
        })
    };
    let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
    if let Some(oid) = Value::from_bits(obj_bits).as_obj_id() {
        if !vm_ref.dirty_cards_ptr.is_null() {
            unsafe {
                *vm_ref.dirty_cards_ptr.add(((oid >> 9) & 8191) as usize) = 1;
            }
        }
    }
    let Some((oid, old_shape, sid)) = pre_info else {
        return res;
    };
    let hdr = vm_ref.heap.objects[oid as usize];
    if oid == vm_ref.global_obj
        || hdr.kind != ObjKind::Plain
        || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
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
    let cur_ep = vm_ref
        .proto_epoch
        .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
    if hdr.shape == old_shape {
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if !sh.may_have_own_accessor(atom) {
            if let Some(slot) = sh.lookup(atom) {
                if (sh.slot_attrs(slot) & SHAPE_ATTR_WRITABLE) != 0 {
                    let enc = if (slot as usize) < INLINE_SLOTS {
                        16u32 + (slot as u32) * 8
                    } else {
                        0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                    };
                    cell.insert_mru(cur_ep, old_shape, sid, enc, old_shape);
                }
            }
        }
    } else if (hdr.flags & FLAG_NON_EXTENSIBLE) == 0 {
        let old_sh = vm_ref.heap.shapes.get(old_shape);
        let new_sh = vm_ref.heap.shapes.get(hdr.shape);
        if old_sh.proto == new_sh.proto
            && !old_sh.may_have_own_accessor(atom)
            && !new_sh.may_have_own_accessor(atom)
            && old_sh.lookup(atom).is_none()
            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        {
            if let Some(slot) = new_sh.lookup(atom) {
                if (slot as usize) < INLINE_SLOTS
                    && (slot as usize) == old_sh.prop_order.len()
                    && hdr.slot_len == (slot as u16) + 1
                    && new_sh.slot_attrs(slot) == SHAPE_ATTR_DEFAULT
                    && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                {
                    vm_ref.watch_proto_atom(atom);
                    let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                    cell.insert_mru(cur_ep, old_shape, sid, enc, hdr.shape);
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
    let Some(keys_len) = vm_ref
        .program
        .chunks
        .get(chunk_idx as usize)
        .and_then(|c| c.obj_site_keys_opt(site_idx as usize))
        .map(|k| k.len())
    else {
        return u32::MAX;
    };
    if keys_len != count_u {
        return u32::MAX;
    }
    let mut shape = vm_ref.program.chunks[chunk_idx as usize].obj_site_cached_shape(site_idx as usize);
    if shape == u32::MAX {
        shape = {
            let keys = &vm_ref.program.chunks[chunk_idx as usize].shared.obj_site_keys[site_idx as usize];
            vm_ref
                .heap
                .shapes
                .shape_for_keys(vm_ref.heap.object_proto, keys)
        };
        vm_ref.program.chunks[chunk_idx as usize].set_obj_site_cached_shape(site_idx as usize, shape);
    }
    let sh = vm_ref.heap.shapes.get(shape);
    let keys = &vm_ref.program.chunks[chunk_idx as usize].shared.obj_site_keys[site_idx as usize];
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
    let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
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

/// `Op::SetGlobal`: handles strict-mode undeclared `ReferenceError`, non-writable globals, and `globalThis` setters.
pub extern "C" fn baseline_set_global(
    vm: *mut Vm,
    atom_raw: u32,
    val_bits: u64,
    is_strict: u32,
) -> u64 {
    jit_helpers::jit_set_global_checked(vm, atom_raw, val_bits, is_strict)
}

/// `Op::DefineGlobal` with `flags == 1`: hoist global `var` as `undefined` only if absent.
pub extern "C" fn baseline_define_global_hoist(vm: *mut Vm, atom_raw: u32) {
    let vm_ref = unsafe { &mut *vm };
    let atom = Atom(atom_raw);
    let g = vm_ref.global_obj;
    let has_on_obj = g != INVALID_OBJ
        && (vm_ref.heap.get_own_prop(g, atom).is_some()
            || vm_ref.heap.accessors.contains_key(&(g, atom)));
    if vm_ref.get_global(atom).is_none()
        && !vm_ref.global_lex_flags.contains_key(&atom)
        && !has_on_obj
    {
        jit_helpers::jit_set_global(vm, atom_raw, Value::UNDEFINED.bits());
        if vm_ref.in_eval_depth == 0 && g != INVALID_OBJ {
            kodra_vm::builtins::set_prop_attrs(vm_ref, g, atom, true, true, false);
        }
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
    let uv_len = tch.upvalues.len();
    let mut uvs_stack = [0u32; 16];
    let mut uvs_heap: Vec<u32> = if uv_len > uvs_stack.len() {
        Vec::with_capacity(uv_len)
    } else {
        Vec::new()
    };
    for (i, &d) in tch.upvalues.iter().enumerate() {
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
        if uv_len <= uvs_stack.len() {
            uvs_stack[i] = uv_id;
        } else {
            uvs_heap.push(uv_id);
        }
    }
    let uvs_slice = if uv_len <= uvs_stack.len() {
        &uvs_stack[..uv_len]
    } else {
        uvs_heap.as_slice()
    };
    let oid = vm_ref.heap.alloc_closure_from_slice(target_chunk, uvs_slice);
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
    let iter_val = Value::from_bits(iterable_bits);
    // Clean sync generator fast path: `%IteratorPrototype%[Symbol.iterator]` returns `this`
    // with zero allocations and zero pointer invalidations (skips `sync_jit_ptrs()`!).
    if let Some(oid) = iter_val.as_obj_id() {
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind == ObjKind::Generator {
            if let Some((sa, no_acc)) = check_gen_protos_clean(vm) {
                if check_clean_sync_gen_fast(vm, oid, sa, no_acc).is_some() {
                    return iterable_bits;
                }
            }
        }
    }
    match vm.iter_init(iter_val) {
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
    let iter_val = Value::from_bits(iter_bits);
    if let Some(oid) = iter_val.as_obj_id() {
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind == ObjKind::Generator {
            if let Some(out) = try_step_gen_chain_baseline(vm, oid, obj) {
                return match out {
                    GenChainIterOut::Yield(val_bits) => {
                        unsafe {
                            *done_out = Value::FALSE.bits();
                        }
                        val_bits
                    }
                    GenChainIterOut::Done => {
                        unsafe {
                            *done_out = Value::TRUE.bits();
                        }
                        Value::UNDEFINED.bits()
                    }
                    GenChainIterOut::Exception => {
                        unsafe {
                            *done_out = Value::TRUE.bits();
                        }
                        JIT_EXCEPTION_BITS
                    }
                };
            }
        } else if obj.kind == ObjKind::Iterator
            && obj.slot_len == 0
            && (obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
            && obj.extra != NO_EXTRA
        {
            let iter_id = obj.extra as usize;
            let (str_sid_opt, idx) = {
                let it = unsafe { vm.heap.iters.get_unchecked(iter_id) };
                (
                    match it.kind {
                        IterKind::String(sid) => Some(sid),
                        _ => None,
                    },
                    it.index,
                )
            };
            if let Some(sid) = str_sid_opt {
                let js = unsafe { vm.heap.strings.get_unchecked(sid as usize) };
                if js.is_ascii_fast() {
                    let bytes = js.as_bytes();
                    if idx < bytes.len() {
                        let b = unsafe { *bytes.get_unchecked(idx) };
                        let csid = unsafe { *vm.heap.ascii_char_sids.get_unchecked(b as usize) };
                        unsafe {
                            vm.heap.iters.get_unchecked_mut(iter_id).index = idx + 1;
                            *done_out = Value::FALSE.bits();
                        }
                        return Value::from_str_id(csid).bits();
                    } else {
                        unsafe {
                            vm.heap.iters.get_unchecked_mut(iter_id).kind = IterKind::Empty;
                            *done_out = Value::TRUE.bits();
                        }
                        return Value::UNDEFINED.bits();
                    }
                }
            }
        }
    }
    unsafe {
        *done_out = Value::TRUE.bits();
    }
    match vm.iter_next(iter_val) {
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

/// Abrupt `Op::IterClose` during exception unwind, preserving any active `vm.pending_exception`.
pub extern "C" fn baseline_iter_close_abrupt_preserving_exc(
    vm: *mut Vm,
    iter_bits: u64,
    done_bits: u64,
) {
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.is_sandbox_terminated() {
        return;
    }
    let saved_exc = vm_ref.pending_exception_bits;
    vm_ref.pending_exception_bits = 0;
    let _ = baseline_iter_close(vm, iter_bits, done_bits, 1);
    vm_ref.pending_exception_bits = saved_exc;
    vm_ref.sync_jit_ptrs();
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
    let mut iter_val = Value::from_bits(iter_bits);
    let Some(mut iter_oid) = iter_val.as_obj_id() else {
        return 0;
    };
    if vm.heap.objects[iter_oid as usize].kind == ObjKind::Iterator {
        if let kodra_vm::heap::IterKind::Custom { target, .. } =
            vm.heap.iters[vm.heap.objects[iter_oid as usize].extra as usize].kind
        {
            iter_oid = target;
            iter_val = Value::from_obj_id(target);
        }
    }
    if vm.heap.objects[iter_oid as usize].kind == ObjKind::Generator {
        flush_internal_ys_pool_for_root(vm, iter_oid);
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

/// Throw `ReferenceError` when accessing `this` or returning `undefined` before `super()` in a derived ctor.
#[cold]
pub extern "C" fn baseline_throw_this_uninit(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_reference_error(
        "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
    );
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `ReferenceError` when `super()` is called a second time in a derived ctor.
#[cold]
pub extern "C" fn baseline_throw_super_twice(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_reference_error("Super constructor may only be called once");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `TypeError` when a derived constructor returns a non-object, non-undefined primitive.
#[cold]
pub extern "C" fn baseline_throw_derived_return_type(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_type_error("Derived constructors may only return object or undefined");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// `Op::LoadSuperCtor` (`flags == 0`): ECMA-262 §13.3.7.2 `GetSuperConstructor()`.
/// Reads the live `[[Prototype]]` of the active constructor (`vm.jit_closure_obj`).
pub extern "C" fn baseline_load_super_ctor(vm: *mut Vm) -> u64 {
    let vm_ref = unsafe { &*vm };
    let coid = vm_ref.jit_closure_obj;
    if coid == INVALID_OBJ {
        return Value::UNDEFINED.bits();
    }
    let proto = vm_ref.heap.get_proto(coid);
    if proto != INVALID_OBJ {
        Value::from_obj_id(proto).bits()
    } else {
        Value::NULL.bits()
    }
}

/// `Op::LoadSuperProto`: resolves `[[GetPrototypeOf]]([[HomeObject]])` for `super.prop` accesses.
pub extern "C" fn baseline_load_super_proto(vm: *const Vm, this_bits: u64) -> u64 {
    let vm_ref = unsafe { &*vm };
    let coid = vm_ref.jit_closure_obj;
    let home = if coid != INVALID_OBJ {
        let obj = vm_ref.heap.objects[coid as usize];
        if obj.kind == ObjKind::Closure && obj.extra != NO_EXTRA {
            vm_ref.heap.closures[obj.extra as usize].home_proto
        } else {
            INVALID_OBJ
        }
    } else {
        INVALID_OBJ
    };
    let super_proto = if home != INVALID_OBJ {
        let p = vm_ref.heap.get_proto(home);
        if p != INVALID_OBJ {
            Value::from_obj_id(p)
        } else {
            Value::NULL
        }
    } else if let Some(oid) = Value::from_bits(this_bits).as_obj_id() {
        let p1 = vm_ref.heap.get_proto(oid);
        let p2 = if p1 != INVALID_OBJ {
            vm_ref.heap.get_proto(p1)
        } else {
            INVALID_OBJ
        };
        if p2 != INVALID_OBJ {
            Value::from_obj_id(p2)
        } else {
            Value::NULL
        }
    } else {
        Value::NULL
    };
    super_proto.bits()
}

/// `Op::LoadSuperCtor` (`flags == 22`, `GetSuperProp`): reads `atom` starting from `super_proto`
/// with `receiver` as `this` for any inherited getters (`super.prop` / `super.method()`).
pub extern "C" fn baseline_get_super_prop(
    vm: *mut Vm,
    lookup_bits: u64,
    recv_bits: u64,
    chunk_idx: u32,
    ic_idx: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let lookup_val = Value::from_bits(lookup_bits);
    let receiver = Value::from_bits(recv_bits);
    let atom = vm_ref.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
    if lookup_val.is_nullish() {
        let prop_name = vm_ref.interner.resolve(atom).to_owned();
        let err = vm_ref.throw_type_error(format!(
            "Cannot read properties of {} (reading '{prop_name}')",
            if lookup_val.is_null() {
                "null"
            } else {
                "undefined"
            }
        ));
        vm_ref.sync_jit_ptrs();
        return fail(vm_ref, err);
    }
    let Some(start_oid) = lookup_val.as_obj_id() else {
        let res = vm_ref.get_prop_ic(lookup_val, chunk_idx as usize, ic_idx as usize);
        vm_ref.sync_jit_ptrs();
        return match res {
            Ok(v) => v.bits(),
            Err(e) => fail(vm_ref, e),
        };
    };
    let mut cur = start_oid;
    let mut depth = 0usize;
    while cur != INVALID_OBJ && depth < 64 {
        let obj = vm_ref.heap.objects[cur as usize];
        if obj.kind == ObjKind::Proxy {
            let prop_name = vm_ref.interner.resolve(atom).to_owned();
            let key_val = Value::from_str_id(vm_ref.heap.alloc_str(&prop_name));
            let res = if let Some(refl_get) = vm_ref
                .get_global(atoms::REFLECT)
                .and_then(Value::as_obj_id)
                .and_then(|r| vm_ref.heap.get_own_prop(r, atoms::GET))
            {
                vm_ref.call_value(
                    refl_get,
                    Value::UNDEFINED,
                    &[Value::from_obj_id(cur), key_val, receiver],
                )
            } else {
                vm_ref.get_elem(Value::from_obj_id(cur), key_val)
            };
            vm_ref.sync_jit_ptrs();
            return match res {
                Ok(v) => v.bits(),
                Err(e) => fail(vm_ref, e),
            };
        }
        if !vm_ref.heap.accessors.is_empty() {
            if let Some(acc) = vm_ref.heap.accessors.get(&(cur, atom)).cloned() {
                if let Some(getter) = acc.getter {
                    let res = vm_ref.call_value(getter, receiver, &[]);
                    vm_ref.sync_jit_ptrs();
                    return match res {
                        Ok(v) => v.bits(),
                        Err(e) => fail(vm_ref, e),
                    };
                }
                return Value::UNDEFINED.bits();
            }
        }
        if let Some(v) = vm_ref.heap.get_own_prop(cur, atom) {
            return v.bits();
        }
        if obj.kind == ObjKind::Array && obj.extra != NO_EXTRA {
            let s = vm_ref.interner.resolve(atom);
            if let Ok(idx) = s.parse::<usize>() {
                let arr = &vm_ref.heap.arrays[obj.extra as usize];
                if idx < arr.len() && arr[idx] != Value::EMPTY {
                    return arr[idx].bits();
                }
            }
        }
        cur = vm_ref.heap.get_proto(cur);
        depth += 1;
    }
    Value::UNDEFINED.bits()
}

/// Resolves a clean static `.prototype` object on `nt_oid` (no `Proxy`, no accessors along chain)
/// for caching in the 2-way `SuperConstruct` IC. Returns `Some(proto_oid)` if safe to cache.
fn resolve_clean_new_target_proto(vm_ref: &Vm, nt_oid: u32) -> Option<u32> {
    let nt_obj = *vm_ref.heap.objects.get(nt_oid as usize)?;
    if nt_obj.kind == ObjKind::Proxy {
        return None;
    }
    let check_accessors = !vm_ref.heap.accessors.is_empty();
    let mut cur = nt_oid;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let co = *vm_ref.heap.objects.get(cur as usize)?;
        if co.kind == ObjKind::Proxy {
            return None;
        }
        if check_accessors && vm_ref.heap.accessors.contains_key(&(cur, atoms::PROTOTYPE)) {
            return None;
        }
        if let Some(val) = vm_ref.heap.get_own_prop(cur, atoms::PROTOTYPE) {
            return val.as_obj_id();
        }
        cur = vm_ref.heap.shapes.get(co.shape).proto;
        depth += 1;
    }
    None
}

/// Shared 2-way `CallIcCell`-backed fast path + 100% ECMA-262-exact fallback for `super(...)`.
///
/// Cell layout (guarded by `cell.gc_gen == vm.ic_valid_epoch`):
/// - `callee0` / `callee1`: `((nt_oid as u64) << 32) | (key_lo as u64)` where `key_lo` is
///   `ctor_oid` when `super_ctor_bits == Value::EMPTY.bits()` (fused `LoadSuperCtor(0)` +
///   `super(...)`), or `super_oid` when `super_ctor_bits` was explicitly evaluated.
/// - `target0` / `target1`: `((instance_shape as u64) << 32) | (super_oid as u64)`
/// - `chunk0` / `chunk1`: `super_chunk_idx`
/// - `flags0` / `flags1`: `1` = base JS closure (alloc `instance_shape`), `2` = derived JS closure.
fn super_construct_with_ic(
    vm: *mut Vm,
    cell_ptr: *mut CallIcCell,
    super_ctor_bits: u64,
    new_target_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let cell = unsafe { &mut *cell_ptr };
    let is_fused = super_ctor_bits == Value::EMPTY.bits();

    // Fast 2-way IC hit path (supports polymorphic `new.target` across inheritance hierarchies!).
    if vm_ref.jit_enabled
        && vm_ref.heap.max_heap_bytes == 0
        && vm_ref.jit_depth > 0
        && vm_ref.jit_depth < 1024
        && vm_ref.jit_depth < vm_ref.effective_max_call_depth
        && unsafe { (*vm_ref.interrupt_word_ptr).load(Ordering::Relaxed) } == 0
        && cell.gc_gen == vm_ref.ic_valid_epoch
    {
        if let Some(nt_oid) = Value::from_bits(new_target_bits).as_obj_id() {
            let key_lo_opt = if is_fused {
                let coid = vm_ref.jit_closure_obj;
                (coid != INVALID_OBJ).then_some(coid)
            } else {
                Value::from_bits(super_ctor_bits).as_obj_id()
            };
            if let Some(key_lo) = key_lo_opt {
                let key = ((nt_oid as u64) << 32) | (key_lo as u64);
                let hit = if cell.callee0 == key {
                    Some((cell.target0, cell.chunk0, cell.flags0))
                } else if cell.callee1 == key {
                    Some((cell.target1, cell.chunk1, cell.flags1))
                } else {
                    None
                };
                if let Some((target, super_chunk, mode_flags)) = hit {
                    if let Some(jit_fn) = vm_ref
                        .jit_entries
                        .get(super_chunk as usize)
                        .copied()
                        .flatten()
                    {
                        let super_oid = target as u32;
                        let cid = unsafe {
                            vm_ref.heap.objects.get_unchecked(super_oid as usize).extra as usize
                        };
                        let prev_cobj = vm_ref.jit_closure_obj;
                        let prev_uv = vm_ref.jit_closure_uv_ptr;
                        let prev_nt = vm_ref.current_new_target;
                        vm_ref.jit_closure_obj = super_oid;
                        vm_ref.jit_closure_uv_ptr = unsafe {
                            vm_ref.heap.closures.get_unchecked(cid).upvalues.as_ptr()
                        };
                        vm_ref.current_new_target = Value::from_bits(new_target_bits);
                        vm_ref.pending_exception_bits = 0;
                        vm_ref.jit_depth += 1;
                        vm_ref.jit_stats.jit_entry_calls += 1;

                        let ret_bits = if mode_flags == 1 {
                            let inst_shape = (target >> 32) as u32;
                            let inst =
                                vm_ref.heap.alloc_obj(inst_shape, ObjKind::Plain, NO_EXTRA);
                            let inst_val = Value::from_obj_id(inst);
                            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
                            vm_ref.objects_len = vm_ref.heap.objects.len();

                            let r = jit_fn(vm, inst_val.bits(), args_ptr, argc);
                            vm_ref.jit_depth -= 1;
                            vm_ref.current_new_target = prev_nt;
                            vm_ref.jit_closure_obj = prev_cobj;
                            vm_ref.jit_closure_uv_ptr = prev_uv;
                            vm_ref.poll_jit_gc_request();
                            if r == JIT_EXCEPTION_BITS {
                                return JIT_EXCEPTION_BITS;
                            }
                            if Value::from_bits(r).is_obj() {
                                r
                            } else {
                                inst_val.bits()
                            }
                        } else {
                            let r = jit_fn(vm, Value::EMPTY.bits(), args_ptr, argc);
                            vm_ref.jit_depth -= 1;
                            vm_ref.current_new_target = prev_nt;
                            vm_ref.jit_closure_obj = prev_cobj;
                            vm_ref.jit_closure_uv_ptr = prev_uv;
                            r
                        };
                        return ret_bits;
                    }
                }
            }
        }
    }

    // Slow path: full ECMA-262 `GetSuperConstructor()` + `construct_value_with_new_target`
    // (handles native superclasses like Array/Error/Map/Set/RegExp, Proxy, BoundFn, non-ctors).
    let ctor_oid = vm_ref.jit_closure_obj;
    let super_ctor_val = if is_fused {
        if ctor_oid == INVALID_OBJ {
            Value::UNDEFINED
        } else {
            let p = vm_ref.heap.get_proto(ctor_oid);
            if p != INVALID_OBJ {
                Value::from_obj_id(p)
            } else {
                Value::NULL
            }
        }
    } else {
        Value::from_bits(super_ctor_bits)
    };
    let args: &[Value] = if argc == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
    };
    let nt_val = Value::from_bits(new_target_bits);
    let res = vm_ref.construct_value_with_new_target(super_ctor_val, args, nt_val);
    vm_ref.sync_jit_ptrs();
    let out_val = match res {
        Ok(v) => v,
        Err(e) => return fail(vm_ref, e),
    };

    // Populate 2-way `SuperConstruct` IC if super constructor is a compiled JS closure.
    if let (Some(super_oid), Some(nt_oid)) = (super_ctor_val.as_obj_id(), nt_val.as_obj_id()) {
        let super_obj = vm_ref.heap.objects[super_oid as usize];
        if super_obj.kind == ObjKind::Closure && super_obj.extra != NO_EXTRA {
            let cidx = vm_ref.heap.closures[super_obj.extra as usize].chunk_idx as usize;
            let (elig, is_derived_super) = {
                let ch = &vm_ref.program.chunks[cidx];
                (
                    !ch.is_generator && !ch.is_arrow && !ch.is_async && !ch.is_method,
                    ch.is_derived_ctor,
                )
            };
            if elig && vm_ref.jit_entries.get(cidx).copied().flatten().is_some() {
                let key_lo_ok = if is_fused {
                    ctor_oid != INVALID_OBJ
                        && vm_ref.heap.objects[ctor_oid as usize].kind == ObjKind::Closure
                        && vm_ref.heap.get_proto(ctor_oid) == super_oid
                } else {
                    true
                };
                if key_lo_ok {
                    let key_lo = if is_fused { ctor_oid } else { super_oid };
                    let key = ((nt_oid as u64) << 32) | (key_lo as u64);
                    if is_derived_super {
                        if is_fused {
                            vm_ref.heap.mark_as_proto(ctor_oid);
                        }
                        let target = ((u32::MAX as u64) << 32) | (super_oid as u64);
                        cell.insert_mru(vm_ref.ic_valid_epoch, key, target, cidx as u32, 2);
                    } else if let Some(proto_oid) = resolve_clean_new_target_proto(vm_ref, nt_oid) {
                        if is_fused {
                            vm_ref.heap.mark_as_proto(ctor_oid);
                        }
                        vm_ref.heap.mark_as_proto(nt_oid);
                        vm_ref.heap.mark_as_proto(proto_oid);
                        let inst_shape = vm_ref.heap.shapes.root_for_proto(proto_oid);
                        let target = ((inst_shape as u64) << 32) | (super_oid as u64);
                        cell.insert_mru(vm_ref.ic_valid_epoch, key, target, cidx as u32, 1);
                    }
                }
            }
        }
    }
    out_val.bits()
}

/// Cold fallback for fused `super(...arguments)` (`mode == 1`) or `super(...rest)` (`mode == 2`)
/// when `Array.prototype[Symbol.iterator]` or `%ArrayIteratorPrototype%.next` was monkey-patched.
#[cold]
fn super_call_direct_dirty_iter(
    vm_ref: &mut Vm,
    new_target_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    mode: u32,
) -> u64 {
    let ctor_oid = vm_ref.jit_closure_obj;
    let super_ctor_val = if ctor_oid == INVALID_OBJ {
        Value::UNDEFINED
    } else {
        let p = vm_ref.heap.get_proto(ctor_oid);
        if p != INVALID_OBJ {
            Value::from_obj_id(p)
        } else {
            Value::NULL
        }
    };
    let raw_args: &[Value] = if argc == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
    };
    let collected = if mode == 2 {
        // `super(...rest)`: spreads a real Array, respecting overridden `Array.prototype[Symbol.iterator]`!
        let arr_oid = vm_ref.heap.alloc_array_from_slice(raw_args);
        match vm_ref.collect_strict_iterable(Value::from_obj_id(arr_oid)) {
            Ok(v) => v,
            Err(e) => {
                vm_ref.sync_jit_ptrs();
                return fail(vm_ref, e);
            }
        }
    } else {
        // `super(...arguments)`: `arguments[Symbol.iterator]` creates an `IterKind::Array` and steps `.next()`,
        // respecting overridden `%ArrayIteratorPrototype%.next` without calling `Array.prototype[Symbol.iterator]`.
        let tmp_arr = vm_ref.heap.alloc_array_from_slice(raw_args);
        let aid = vm_ref.heap.objects[tmp_arr as usize].extra;
        let iter_oid = vm_ref
            .heap
            .alloc_iter(IterKind::Array { aid, oid: tmp_arr });
        let iter_val = Value::from_obj_id(iter_oid);
        let mut out = Vec::with_capacity(raw_args.len());
        loop {
            match vm_ref.iter_next(iter_val) {
                Ok((val, done)) => {
                    if done {
                        break;
                    }
                    out.push(val);
                }
                Err(e) => {
                    vm_ref.sync_jit_ptrs();
                    return fail(vm_ref, e);
                }
            }
        }
        out
    };
    let res = vm_ref.construct_value_with_new_target(
        super_ctor_val,
        &collected,
        Value::from_bits(new_target_bits),
    );
    vm_ref.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail(vm_ref, e),
    }
}

/// Zero-alloc fused `super(...)` helper for:
/// - `mode == 0`: zero-arg `super()` (skips `NewArray(0)`!)
/// - `mode == 1`: `super(...arguments)` (skips `Arguments` + `NewArray` + `ArraySpread`!)
/// - `mode == 2`: `super(...rest)` / default derived ctor (skips `jit_pack_rest_args` + `NewArray` + `ArraySpread`!)
pub extern "C" fn baseline_super_call_direct(
    vm: *mut Vm,
    cell_ptr: *mut CallIcCell,
    new_target_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    mode: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if mode != 0 && vm_ref.proto_epoch != vm_ref.array_iter_clean_epoch {
        return super_call_direct_dirty_iter(vm_ref, new_target_bits, args_ptr, argc, mode);
    }
    super_construct_with_ic(vm, cell_ptr, Value::EMPTY.bits(), new_target_bits, args_ptr, argc)
}

/// General `Op::ConstructSpread` (`flags == 1`, i.e. `super(a, b)` / `super(...expr)`):
/// avoids `Vec<Value>` allocation for clean dense arrays (`<= 8` args) and uses the 2-way `SuperConstruct` IC.
pub extern "C" fn baseline_super_call_spread(
    vm: *mut Vm,
    cell_ptr: *mut CallIcCell,
    callee_bits: u64,
    args_arr_bits: u64,
    new_target_bits: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.proto_epoch == vm_ref.array_iter_clean_epoch && vm_ref.has_sparse_arrays == 0 {
        if let Some(arr_oid) = Value::from_bits(args_arr_bits).as_obj_id() {
            let arr_obj = vm_ref.heap.objects[arr_oid as usize];
            if arr_obj.kind == ObjKind::Array
                && arr_obj.extra != NO_EXTRA
                && (arr_obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
                && vm_ref.heap.get_proto(arr_oid) == vm_ref.heap.array_proto
            {
                let arr = &vm_ref.heap.arrays[arr_obj.extra as usize];
                let len = arr.len();
                if len <= 8 && !arr.contains(&Value::EMPTY) {
                    let mut stack_args = [0u64; 8];
                    for (dst, &v) in stack_args.iter_mut().zip(arr.iter()) {
                        *dst = v.bits();
                    }
                    return super_construct_with_ic(
                        vm,
                        cell_ptr,
                        callee_bits,
                        new_target_bits,
                        stack_args.as_ptr(),
                        len as u32,
                    );
                }
            }
        }
    }
    let collected = match vm_ref.collect_strict_iterable(Value::from_bits(args_arr_bits)) {
        Ok(v) => v,
        Err(e) => {
            vm_ref.sync_jit_ptrs();
            return fail(vm_ref, e);
        }
    };
    super_construct_with_ic(
        vm,
        cell_ptr,
        callee_bits,
        new_target_bits,
        collected.as_ptr() as *const u64,
        collected.len() as u32,
    )
}

/// Wrapper over `jit_construct_fill_ic` that also populates `ConstructIcCell` with `direct_ok = 2`
/// for compiled derived class constructors with zero upvalues (e.g. `superjson`'s `new ze(r, n)`).
pub extern "C" fn baseline_construct_fill_ic(
    vm: *mut Vm,
    cell: *mut ConstructIcCell,
    callee_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    site: u64,
) -> u64 {
    let is_derived_closure = {
        let vm_ref = unsafe { &*vm };
        Value::from_bits(callee_bits)
            .as_obj_id()
            .and_then(|oid| {
                let obj = vm_ref.heap.objects.get(oid as usize)?;
                if obj.kind != ObjKind::Closure || obj.extra == NO_EXTRA {
                    return None;
                }
                let cidx = vm_ref.heap.closures[obj.extra as usize].chunk_idx as usize;
                let ch = vm_ref.program.chunks.get(cidx)?;
                ch.is_derived_ctor.then_some((oid, cidx))
            })
    };
    let Some((ctor_oid, cidx)) = is_derived_closure else {
        return jit_construct_fill_ic(vm, cell, callee_bits, args_ptr, argc, site);
    };
    let res = jit_helpers::jit_construct_at(vm, callee_bits, args_ptr, argc, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    let eligible_direct = {
        let ch = &vm_ref.program.chunks[cidx];
        ch.is_derived_ctor
            && !ch.is_generator
            && !ch.is_arrow
            && !ch.is_async
            && !ch.is_method
            && ch.upvalues.is_empty()
            && vm_ref.jit_entries.get(cidx).copied().flatten().is_some()
    };
    if eligible_direct {
        let cell_ref = unsafe { &mut *cell };
        cell_ref.ctor_oid = ctor_oid;
        cell_ref.instance_shape = u32::MAX;
        cell_ref.ctor_chunk_idx = cidx as u32;
        cell_ref.direct_ok = 2;
        cell_ref.epoch = vm_ref.ic_valid_epoch;
    }
    res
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
        let fresh_prop_atom = vm.program.chunks[touch_chunk].prop_ic_atom(0);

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

    #[test]
    fn p2_set_ic_rejects_shape_non_writable_even_without_own_meta_flag() {
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        vm.eval(
            r#"
            globalThis.__roTarget = { rw: 10 };
            Object.defineProperty(globalThis.__roTarget, "ro", {
                value: 42,
                writable: false,
                configurable: false,
                enumerable: true,
            });
            function touch(o) { o.ro = 1; o.rw = 2; }
            "#,
        )
        .expect("setup failed");

        let target_atom = vm.interner.lookup("__roTarget").unwrap();
        let target_oid = vm
            .heap
            .get_own_prop(vm.global_obj, target_atom)
            .and_then(Value::as_obj_id)
            .expect("__roTarget oid");
        // Simulate post-merge `builtins.rs` where data-only non-writable props keep `FLAG_HAS_OWN_META == 0`.
        vm.heap.objects[target_oid as usize].flags &= !FLAG_HAS_OWN_META;

        let touch_atom = vm.interner.lookup("touch");
        let touch_chunk = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name == touch_atom)
            .expect("touch chunk");
        let ro_atom = vm.interner.lookup("ro").unwrap();
        let rw_atom = vm.interner.lookup("rw").unwrap();
        let ro_ic_idx = vm.program.chunks[touch_chunk]
            .shared
            .prop_ic_atoms
            .iter()
            .position(|&a| a == ro_atom)
            .expect("ro ic_idx") as u32;
        let rw_ic_idx = vm.program.chunks[touch_chunk]
            .shared
            .prop_ic_atoms
            .iter()
            .position(|&a| a == rw_atom)
            .expect("rw ic_idx") as u32;
        let site = (touch_chunk as u64) << 32;
        let target_bits = Value::from_obj_id(target_oid).bits();

        let mut ro_prop_cell = SetPropIcCell::EMPTY;
        let mut rw_prop_cell = SetPropIcCell::EMPTY;
        baseline_set_prop_fill_ic(
            &mut vm as *mut Vm,
            target_bits,
            Value::from_int(777).bits(),
            ro_ic_idx,
            site,
            &mut ro_prop_cell,
        );
        baseline_set_prop_fill_ic(
            &mut vm as *mut Vm,
            target_bits,
            Value::from_int(123).bits(),
            rw_ic_idx,
            site,
            &mut rw_prop_cell,
        );
        assert_eq!(
            ro_prop_cell.shape0,
            u32::MAX,
            "SetPropIcCell MUST NOT cache shape-embedded non-writable slot when FLAG_HAS_OWN_META is clear"
        );
        assert_ne!(
            rw_prop_cell.shape0,
            u32::MAX,
            "SetPropIcCell SHOULD cache writable sibling slot"
        );

        let ro_sid = vm.heap.alloc_str("ro");
        let rw_sid = vm.heap.alloc_str("rw");
        let mut ro_elem_cell = SetStrElemIcCell::EMPTY;
        let mut rw_elem_cell = SetStrElemIcCell::EMPTY;
        baseline_set_str_elem_fill_ic(
            &mut vm as *mut Vm,
            target_bits,
            Value::from_str_id(ro_sid).bits(),
            Value::from_int(888).bits(),
            &mut ro_elem_cell,
        );
        baseline_set_str_elem_fill_ic(
            &mut vm as *mut Vm,
            target_bits,
            Value::from_str_id(rw_sid).bits(),
            Value::from_int(456).bits(),
            &mut rw_elem_cell,
        );
        assert_eq!(
            ro_elem_cell.entries[0].shape_id,
            u32::MAX,
            "SetStrElemIcCell MUST NOT cache shape-embedded non-writable slot when FLAG_HAS_OWN_META is clear"
        );
        assert_ne!(
            rw_elem_cell.entries[0].shape_id,
            u32::MAX,
            "SetStrElemIcCell SHOULD cache writable sibling slot"
        );
        // Verify shape-embedded metadata itself was the exact guard (independent of vm.rs):
        let sh = vm.heap.shapes.get(vm.heap.objects[target_oid as usize].shape);
        let ro_slot = sh.lookup(ro_atom).expect("ro slot");
        let rw_slot = sh.lookup(rw_atom).expect("rw slot");
        assert_eq!(sh.slot_attrs(ro_slot) & SHAPE_ATTR_WRITABLE, 0);
        assert_ne!(sh.slot_attrs(rw_slot) & SHAPE_ATTR_WRITABLE, 0);
        assert_eq!(
            vm.heap.get_own_prop(target_oid, rw_atom).and_then(Value::as_int),
            Some(456)
        );
    }
}

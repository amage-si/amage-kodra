//! ES2025 `ArrayBuffer`, `SharedArrayBuffer`, `TypedArray` (12 views), `DataView`,
//! `TextEncoder`, and `TextDecoder` runtime & builtins.

use crate::bigint::{
    bigint_bit_limit_err, effective_max_bigint_bits, BigIntVal, ParseBigIntErr,
};
use crate::builtins::{
    alloc_builtin_fn, def_accessor, def_accessor_atom, def_const_named, def_fn_len,
    def_fn_named_len, is_callable, make_iter_result, set_prop_attrs, sym_key_atom,
    throw_error_kind, to_integer_or_infinity, to_number_checked, to_primitive, to_string_checked,
    SYM_ITERATOR, SYM_SPECIES, SYM_TO_STRING_TAG,
};
use crate::heap::{
    ArrayBufferData, DataViewData, NativeFnPtr, ObjKind, TypedArrayData, TypedArrayKind, NO_EXTRA,
};
use crate::shape::INVALID_OBJ;
use crate::value::{format_js_number, Value};
use crate::vm::Vm;
use kodra_ast::atoms;
use std::cmp::Ordering;

/// Maximum buffer allocation size (128 MiB) so Test262 huge-length tests throw `RangeError`
/// cleanly instead of aborting the process on OOM.
const MAX_BUFFER_BYTES: usize = 128 * 1024 * 1024;
const MAX_SAFE_INT_F64: f64 = 9_007_199_254_740_991.0;
const MAX_SAFE_INT_U64: u64 = 9_007_199_254_740_991;

// Hidden internal global keys (prefixed with `\x01` so invisible to JS reflection/enumeration)
const GLOBAL_AB_CTOR: &str = "\x01ctor:ArrayBuffer";
const GLOBAL_SAB_CTOR: &str = "\x01ctor:SharedArrayBuffer";
const GLOBAL_TA_BASE_CTOR: &str = "\x01ctor:TypedArray";
const GLOBAL_ORIG_ARR_ITER_NEXT: &str = "\x01orig:arr_iter_next";
const GLOBAL_TEXT_ENCODER_PROTO: &str = "\x01proto:TextEncoder";
const GLOBAL_TEXT_DECODER_PROTO: &str = "\x01proto:TextDecoder";

// Hidden internal property keys for TypedArray iterators & TextEncoder/TextDecoder
const PROP_TA_ITER_TARGET: &str = "\x01ta_iter:target";
const PROP_TA_ITER_MODE: &str = "\x01ta_iter:mode";
const PROP_TA_ITER_IDX: &str = "\x01ta_iter:idx";
const PROP_TA_ITER_DONE: &str = "\x01ta_iter:done";

const PROP_TE_BRAND: &str = "\x01te:brand";
const PROP_TD_ENC: &str = "\x01td:encoding";
const PROP_TD_FATAL: &str = "\x01td:fatal";
const PROP_TD_IGNORE_BOM: &str = "\x01td:ignore_bom";
const PROP_TD_BOM_SEEN: &str = "\x01td:bom_seen";
const PROP_TD_PENDING: &str = "\x01td:pending";
const PROP_TD_LEAD_SURR: &str = "\x01td:lead_surr";
const PROP_AB_IMMUTABLE: &str = "\x01ab:immutable";

/// Returns `true` iff `ab_oid` is an immutable `ArrayBuffer`.
#[inline]
pub fn is_array_buffer_immutable(vm: &Vm, ab_oid: u32) -> bool {
    let Some(obj) = vm.heap.objects.get(ab_oid as usize) else {
        return false;
    };
    if obj.kind == ObjKind::ArrayBuffer {
        if let Some(ab) = vm.heap.array_buffers.get(obj.extra as usize) {
            if ab.immutable {
                return true;
            }
        }
    }
    let Some(atom) = vm.interner.lookup(PROP_AB_IMMUTABLE) else {
        return false;
    };
    vm.heap
        .get_own_prop(ab_oid, atom)
        .is_some_and(|v| v == Value::TRUE)
}

#[inline]
pub(crate) fn set_array_buffer_immutable(vm: &mut Vm, ab_oid: u32) {
    let obj = vm.heap.objects[ab_oid as usize];
    if obj.kind == ObjKind::ArrayBuffer {
        vm.heap.array_buffers[obj.extra as usize].immutable = true;
    }
    let atom = vm.interner.intern(PROP_AB_IMMUTABLE);
    vm.heap.set_own_prop(ab_oid, atom, Value::TRUE);
    vm.heap.sync_typed_arrays_for_buffer(ab_oid);
    vm.heap.sync_data_views_for_buffer(ab_oid);
}

/// Returns `true` iff `ta_oid`'s backing `ArrayBuffer` is immutable.
#[inline]
pub(crate) fn is_typed_array_immutable(vm: &Vm, ta_oid: u32) -> bool {
    let buf_oid = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize].buffer_oid;
    is_array_buffer_immutable(vm, buf_oid)
}

/// Host operation `$262.detachArrayBuffer(buffer)` (ECMA-262 §25.1.3.3 `DetachArrayBuffer`).
pub fn detach_array_buffer(vm: &mut Vm, val: Value) -> Result<(), Value> {
    let (oid, extra) = require_array_buffer(vm, val, false)?;
    if is_array_buffer_immutable(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot detach an immutable ArrayBuffer",
        ));
    }
    let buf = &mut vm.heap.array_buffers[extra];
    if !buf.detached {
        let cap = buf.data.capacity();
        buf.data.clear();
        buf.data.shrink_to_fit();
        buf.detached = true;
        vm.heap.release_bytes(cap);
        vm.heap.sync_typed_arrays_for_buffer(oid);
        vm.heap.sync_data_views_for_buffer(oid);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BinaryCtorKind {
    ArrayBuffer,
    SharedArrayBuffer,
    DataView,
    TypedArray(TypedArrayKind),
}

pub(crate) fn classify_binary_ctor(func: NativeFnPtr) -> Option<BinaryCtorKind> {
    if std::ptr::fn_addr_eq(func, array_buffer_ctor as NativeFnPtr) {
        return Some(BinaryCtorKind::ArrayBuffer);
    }
    if std::ptr::fn_addr_eq(func, shared_array_buffer_ctor as NativeFnPtr) {
        return Some(BinaryCtorKind::SharedArrayBuffer);
    }
    if std::ptr::fn_addr_eq(func, data_view_ctor as NativeFnPtr) {
        return Some(BinaryCtorKind::DataView);
    }
    for kind in ALL_TA_KINDS {
        if std::ptr::fn_addr_eq(func, ta_ctor_fn_for_kind(kind)) {
            return Some(BinaryCtorKind::TypedArray(kind));
        }
    }
    None
}

const TA_ITER_KEYS: i32 = 1;
const TA_ITER_VALUES: i32 = 2;
const TA_ITER_ENTRIES: i32 = 3;

const ALL_TA_KINDS: [TypedArrayKind; TypedArrayKind::COUNT] = [
    TypedArrayKind::Int8,
    TypedArrayKind::Uint8,
    TypedArrayKind::Uint8Clamped,
    TypedArrayKind::Int16,
    TypedArrayKind::Uint16,
    TypedArrayKind::Int32,
    TypedArrayKind::Uint32,
    TypedArrayKind::Float16,
    TypedArrayKind::Float32,
    TypedArrayKind::Float64,
    TypedArrayKind::BigInt64,
    TypedArrayKind::BigUint64,
];

fn ta_ctor_global_key(kind: TypedArrayKind) -> &'static str {
    match kind {
        TypedArrayKind::Int8 => "\x01ctor:Int8Array",
        TypedArrayKind::Uint8 => "\x01ctor:Uint8Array",
        TypedArrayKind::Uint8Clamped => "\x01ctor:Uint8ClampedArray",
        TypedArrayKind::Int16 => "\x01ctor:Int16Array",
        TypedArrayKind::Uint16 => "\x01ctor:Uint16Array",
        TypedArrayKind::Int32 => "\x01ctor:Int32Array",
        TypedArrayKind::Uint32 => "\x01ctor:Uint32Array",
        TypedArrayKind::Float16 => "\x01ctor:Float16Array",
        TypedArrayKind::Float32 => "\x01ctor:Float32Array",
        TypedArrayKind::Float64 => "\x01ctor:Float64Array",
        TypedArrayKind::BigInt64 => "\x01ctor:BigInt64Array",
        TypedArrayKind::BigUint64 => "\x01ctor:BigUint64Array",
    }
}

fn ta_ctor_fn_for_kind(kind: TypedArrayKind) -> NativeFnPtr {
    match kind {
        TypedArrayKind::Int8 => ta_ctor_int8,
        TypedArrayKind::Uint8 => ta_ctor_uint8,
        TypedArrayKind::Uint8Clamped => ta_ctor_uint8_clamped,
        TypedArrayKind::Int16 => ta_ctor_int16,
        TypedArrayKind::Uint16 => ta_ctor_uint16,
        TypedArrayKind::Int32 => ta_ctor_int32,
        TypedArrayKind::Uint32 => ta_ctor_uint32,
        TypedArrayKind::Float16 => ta_ctor_float16,
        TypedArrayKind::Float32 => ta_ctor_float32,
        TypedArrayKind::Float64 => ta_ctor_float64,
        TypedArrayKind::BigInt64 => ta_ctor_bigint64,
        TypedArrayKind::BigUint64 => ta_ctor_biguint64,
    }
}

// ============================================================================
// IEEE-754 binary16 (Float16) exact round-to-nearest-even encode/decode
// ============================================================================

/// Exact IEEE-754 binary16 -> binary64 decode.
#[inline]
pub(crate) fn f16_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) as u64) << 63;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x03ff;
    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }
        // Subnormal: (-1)^sign * frac * 2^-24 (exact in f64)
        // 2^-24 = 0x3e70_0000_0000_0000 (exp = 1023 - 24 = 999 = 0x3e7)
        let mag = (frac as f64) * f64::from_bits(0x3e70_0000_0000_0000);
        return if sign != 0 { -mag } else { mag };
    }
    if exp == 31 {
        if frac == 0 {
            return f64::from_bits(sign | 0x7ff0_0000_0000_0000);
        }
        return f64::NAN;
    }
    let f64_exp = ((exp as u64) + (1023 - 15)) << 52;
    let f64_frac = (frac as u64) << 42;
    f64::from_bits(sign | f64_exp | f64_frac)
}

/// Exact IEEE-754 binary64 -> binary16 encode with round-to-nearest-even (zero double-rounding).
#[inline]
pub(crate) fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;

    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        // Canonical quiet NaN in IEEE-754 binary16
        return 0x7e00;
    }
    if exp == 0 {
        // Zero or f64 subnormal (< 2^-1022 << 2^-25) -> signed zero
        return sign;
    }

    let e = exp - 1023;
    let m = (1u64 << 52) | frac;

    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mut exp16 = (e + 15) as u16;
        let mut mant = (m >> 42) as u16;
        let rem = m & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
            if mant == (1 << 11) {
                mant >>= 1;
                exp16 += 1;
                if exp16 >= 31 {
                    return sign | 0x7c00;
                }
            }
        }
        return sign | (exp16 << 10) | (mant & 0x03ff);
    }
    if e >= -25 {
        let shift = (28 - e) as u32; // 43..=53
        if shift == 53 {
            // |x| == 2^-25 * (1 + frac/2^52): tie at frac == 0 rounds to even (0); > tie rounds to 1
            return if frac != 0 { sign | 1 } else { sign };
        }
        let mut mant = (m >> shift) as u16;
        let rem = m & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (mant & 1) != 0) {
            mant += 1;
        }
        // If mant rounded up to 0x0400, that is seamlessly exp16=1, frac=0 (smallest normal).
        return sign | mant;
    }
    sign
}

// ============================================================================
// Spec Numeric, BigInt & Index Conversion Helpers
// ============================================================================

/// ECMA-262 §7.1.11 `ToUint8Clamp(argument)`.
#[inline]
fn to_uint8_clamped(f: f64) -> u8 {
    if f.is_nan() || f <= 0.0 {
        return 0;
    }
    if f >= 255.0 {
        return 255;
    }
    let fl = f.floor();
    let half = fl + 0.5;
    if half < f {
        (fl as u8) + 1
    } else if f < half {
        fl as u8
    } else {
        let n = fl as u8;
        if (n & 1) != 0 { n + 1 } else { n }
    }
}

#[inline]
fn to_u32_wrapping(f: f64) -> u32 {
    Value::to_i32_from_f64(f) as u32
}

#[inline]
fn is_js_whitespace(ch: char) -> bool {
    matches!(
        ch,
        '\u{0009}'
            | '\u{000A}'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{000D}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
            | '\u{FEFF}'
    )
}

/// ECMA-262 §7.1.5 `ToIntegerOrInfinity(val)` with `-0.0` normalized to `+0.0`
/// and full Unicode `WhiteSpace | LineTerminator` (including `\u{FEFF}` BOM) trimming.
#[inline]
fn to_int_or_inf(vm: &mut Vm, val: Value) -> Result<f64, Value> {
    if let Some(sid) = val.as_str_id() {
        let s = vm.heap.str_ref(sid);
        if s.contains('\u{FEFF}') || s.contains('\u{2028}') || s.contains('\u{2029}') {
            let trimmed = s.trim_matches(is_js_whitespace).to_owned();
            let clean_val = Value::from_str_id(vm.heap.alloc_string(trimmed));
            let n = to_integer_or_infinity(vm, clean_val)?;
            return Ok(if n == 0.0 { 0.0 } else { n });
        }
    }
    let prim = if val.is_obj() {
        let p = to_primitive(vm, val, true)?;
        if let Some(sid) = p.as_str_id() {
            let s = vm.heap.str_ref(sid);
            if s.contains('\u{FEFF}') || s.contains('\u{2028}') || s.contains('\u{2029}') {
                let trimmed = s.trim_matches(is_js_whitespace).to_owned();
                Value::from_str_id(vm.heap.alloc_string(trimmed))
            } else {
                p
            }
        } else {
            p
        }
    } else {
        val
    };
    let n = to_integer_or_infinity(vm, prim)?;
    Ok(if n == 0.0 { 0.0 } else { n })
}

/// ECMA-262 §7.1.22 `ToIndex(value)` returning `0..=2^53-1`.
fn to_index_u64(vm: &mut Vm, val: Value) -> Result<u64, Value> {
    if val.is_undefined() {
        return Ok(0);
    }
    if let Some(i) = val.as_int() {
        if i < 0 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Invalid index or length (negative)",
            ));
        }
        return Ok(i as u64);
    }
    let int_idx = to_int_or_inf(vm, val)?;
    if int_idx < 0.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Invalid index or length (negative)",
        ));
    }
    if !int_idx.is_finite() || int_idx > MAX_SAFE_INT_F64 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Invalid index or length (exceeds MAX_SAFE_INTEGER)",
        ));
    }
    Ok(int_idx as u64)
}

/// ECMA-262 `ToLength(val)` -> `0..=2^53-1`.
fn to_length_u64(vm: &mut Vm, val: Value) -> Result<u64, Value> {
    if let Some(i) = val.as_int() {
        return Ok(if i <= 0 { 0 } else { i as u64 });
    }
    let n = to_int_or_inf(vm, val)?;
    if n <= 0.0 {
        Ok(0)
    } else if n >= MAX_SAFE_INT_F64 {
        Ok(MAX_SAFE_INT_U64)
    } else {
        Ok(n as u64)
    }
}

/// Clamp relative index `val` into `0..=len`.
fn to_relative_index(vm: &mut Vm, val: Value, len: usize) -> Result<usize, Value> {
    let n = to_int_or_inf(vm, val)?;
    if n.is_infinite() {
        return Ok(if n.is_sign_negative() { 0 } else { len });
    }
    let len_f = len as f64;
    if n < 0.0 {
        Ok((len_f + n).max(0.0) as usize)
    } else {
        Ok(n.min(len_f) as usize)
    }
}

/// ECMA-262 §7.1.13 `ToBigInt(argument)` (respecting `vm.heap.max_bigint_bits`).
fn to_bigint_checked(vm: &mut Vm, val: Value) -> Result<BigIntVal, Value> {
    if let Some(bid) = val.as_bigint_id() {
        return Ok(vm.heap.bigints[bid as usize].clone());
    }
    let prim = if val.is_obj() {
        to_primitive(vm, val, true)?
    } else {
        val
    };
    if let Some(bid) = prim.as_bigint_id() {
        return Ok(vm.heap.bigints[bid as usize].clone());
    }
    if let Some(b) = prim.as_bool() {
        return Ok(if b {
            BigIntVal::from_u64(1)
        } else {
            BigIntVal::zero()
        });
    }
    if let Some(sid) = prim.as_str_id() {
        let s = vm.heap.str_ref(sid).to_owned();
        let (max_bits, enforced) = effective_max_bigint_bits(vm);
        return match BigIntVal::from_js_string_with_limit(&s, max_bits) {
            Ok(bi) => Ok(bi),
            Err(ParseBigIntErr::Syntax) => Err(throw_error_kind(
                vm,
                "SyntaxError",
                format!("Cannot convert {s} to a BigInt"),
            )),
            Err(ParseBigIntErr::Range) => Err(bigint_bit_limit_err(
                vm,
                max_bits.saturating_add(1),
                max_bits,
                enforced,
            )),
            Err(ParseBigIntErr::BitLimit(bits)) => {
                Err(bigint_bit_limit_err(vm, bits, max_bits, enforced))
            }
        };
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Cannot convert value to a BigInt",
    ))
}

/// Converted numeric or BigInt element value ready to write into a TypedArray.
enum ConvertedElem {
    Num(f64),
    Big(BigIntVal),
}

fn convert_value_for_kind(
    vm: &mut Vm,
    kind: TypedArrayKind,
    val: Value,
) -> Result<ConvertedElem, Value> {
    if kind.is_bigint() {
        Ok(ConvertedElem::Big(to_bigint_checked(vm, val)?))
    } else {
        Ok(ConvertedElem::Num(to_number_checked(vm, val)?))
    }
}

/// Allocate zero-filled `Vec<u8>` safely pre-checked against sandbox `max_heap_bytes`
/// and capped at `MAX_BUFFER_BYTES` (never panicking Rust's allocator).
fn alloc_zeroed_bytes(vm: &mut Vm, byte_len: u64) -> Result<Vec<u8>, Value> {
    vm.ensure_heap_budget_or_oom(byte_len.min(usize::MAX as u64) as usize)?;
    if byte_len > MAX_BUFFER_BYTES as u64 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Array buffer allocation failed",
        ));
    }
    let n = byte_len as usize;
    let mut v = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Array buffer allocation failed",
        ));
    }
    v.resize(n, 0);
    Ok(v)
}

/// Check if `v` is a constructor (callable and not arrow/generator/async/method closure).
fn is_constructor(vm: &Vm, v: Value) -> bool {
    let Some(oid) = v.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::NativeFn => true,
        ObjKind::Closure => {
            let cidx = vm.heap.closures[obj.extra as usize].chunk_idx as usize;
            let ch = &vm.program.chunks[cidx];
            !ch.is_generator && !ch.is_arrow && !ch.is_async && !ch.is_method
        }
        ObjKind::BoundFn => {
            let t = vm.heap.bound_fns[obj.extra as usize].target;
            t != INVALID_OBJ && is_constructor(vm, Value::from_obj_id(t))
        }
        ObjKind::Proxy => crate::proxy_reflect::proxy_is_callable(vm, oid),
        _ => false,
    }
}

/// If `this` is a freshly allocated subclass instance (`Plain`, `NO_EXTRA`) whose prototype chain
/// inherits from `expected_proto`, adopt it in-place so `class Sub extends Builtin {}` preserves
/// its subclass prototype and `this` identity inside `super(...)`.
fn can_adopt_subclass_this(vm: &Vm, this: Value, expected_proto: u32) -> Option<u32> {
    let oid = this.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Plain || obj.extra != NO_EXTRA {
        return None;
    }
    let mut cur = vm.heap.get_proto(oid);
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if cur == expected_proto {
            return Some(oid);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    None
}

fn alloc_or_adopt_array_buffer(vm: &mut Vm, this: Value, data: ArrayBufferData) -> Value {
    let expected_proto = if data.shared {
        vm.heap.shared_array_buffer_proto
    } else {
        vm.heap.array_buffer_proto
    };
    if let Some(oid) = can_adopt_subclass_this(vm, this, expected_proto) {
        let charge = std::mem::size_of::<ArrayBufferData>().saturating_add(data.data.capacity());
        vm.heap.charge_bytes(charge);
        let id = if let Some(fid) = vm.heap.free_array_buffers.pop() {
            vm.heap.array_buffers[fid as usize] = data;
            fid
        } else {
            let nid = vm.heap.array_buffers.len() as u32;
            vm.heap.array_buffers.push(data);
            nid
        };
        vm.heap.objects[oid as usize].kind = ObjKind::ArrayBuffer;
        vm.heap.objects[oid as usize].extra = id;
        return Value::from_obj_id(oid);
    }
    Value::from_obj_id(vm.heap.alloc_array_buffer(data))
}

fn alloc_or_adopt_typed_array(vm: &mut Vm, this: Value, data: TypedArrayData) -> Value {
    let expected_proto = vm.heap.typed_array_protos[data.kind as usize];
    if let Some(oid) = can_adopt_subclass_this(vm, this, expected_proto) {
        let id = vm.heap.alloc_typed_array_slot(data);
        vm.heap.objects[oid as usize].kind = ObjKind::TypedArray;
        vm.heap.objects[oid as usize].extra = id;
        vm.typed_array_headers_ptr = vm.heap.typed_array_headers.as_ptr();
        vm.typed_array_headers_len = vm.heap.typed_array_headers.len();
        return Value::from_obj_id(oid);
    }
    let oid = vm.heap.alloc_typed_array(data);
    vm.typed_array_headers_ptr = vm.heap.typed_array_headers.as_ptr();
    vm.typed_array_headers_len = vm.heap.typed_array_headers.len();
    Value::from_obj_id(oid)
}

fn alloc_or_adopt_data_view(vm: &mut Vm, this: Value, data: DataViewData) -> Value {
    let expected_proto = vm.heap.data_view_proto;
    if let Some(oid) = can_adopt_subclass_this(vm, this, expected_proto) {
        let id = vm.heap.alloc_data_view_slot(data);
        vm.heap.objects[oid as usize].kind = ObjKind::DataView;
        vm.heap.objects[oid as usize].extra = id;
        vm.data_view_headers_ptr = vm.heap.data_view_headers.as_ptr();
        vm.data_view_headers_len = vm.heap.data_view_headers.len();
        return Value::from_obj_id(oid);
    }
    let oid = vm.heap.alloc_data_view(data);
    vm.data_view_headers_ptr = vm.heap.data_view_headers.as_ptr();
    vm.data_view_headers_len = vm.heap.data_view_headers.len();
    Value::from_obj_id(oid)
}

fn get_hidden_global(vm: &Vm, key: &str) -> Option<Value> {
    let atom = vm.interner.lookup(key)?;
    vm.get_global(atom)
}

fn set_hidden_global(vm: &mut Vm, key: &str, val: Value) {
    let atom = vm.interner.intern(key);
    vm.set_global(atom, val);
}

fn get_prop_str(vm: &mut Vm, obj: Value, prop: &str) -> Result<Value, Value> {
    let k = Value::from_str_id(vm.heap.alloc_str(prop));
    vm.get_elem(obj, k)
}

fn get_sym_prop(vm: &mut Vm, val: Value, sym_id: u32) -> Result<Value, Value> {
    vm.get_elem(val, Value::from_sym_id(sym_id))
}

/// ECMA-262 §7.3.23 `SpeciesConstructor(O, defaultConstructor)`.
fn species_constructor(vm: &mut Vm, obj: Value, default_ctor: Value) -> Result<Value, Value> {
    let c = get_prop_str(vm, obj, "constructor")?;
    if c.is_undefined() {
        return Ok(default_ctor);
    }
    if !c.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Property 'constructor' is not an object",
        ));
    }
    let s = get_sym_prop(vm, c, SYM_SPECIES)?;
    if s.is_nullish() {
        return Ok(default_ctor);
    }
    if is_constructor(vm, s) {
        return Ok(s);
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Species constructor is not a constructor",
    ))
}

fn species_this_getter(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

/// SameValueZero (ECMA-262 §7.2.11) for numbers, BigInts, strings, objects, etc.
fn same_value_zero(vm: &Vm, a: Value, b: Value) -> bool {
    if a.bits() == b.bits() {
        return true;
    }
    if a.is_number() && b.is_number() {
        let fa = a.as_number().unwrap();
        let fb = b.as_number().unwrap();
        if fa.is_nan() && fb.is_nan() {
            return true;
        }
        return fa == fb;
    }
    vm.strict_eq(a, b)
}

/// Collect all values from an iterable using an already-fetched `[Symbol.iterator]` method.
fn collect_from_iter_method(
    vm: &mut Vm,
    target: Value,
    iter_method: Value,
) -> Result<Vec<Value>, Value> {
    if !is_callable(vm, iter_method) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Symbol.iterator is not a function",
        ));
    }
    let iter = vm.call_value(iter_method, target, &[])?;
    if !iter.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator result is not an object",
        ));
    }
    let next_fn = get_prop_str(vm, iter, "next")?;
    if !is_callable(vm, next_fn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Iterator next is not a function",
        ));
    }
    let mut out = Vec::new();
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps > 10_000_000 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Iterator exceeded maximum steps",
            ));
        }
        let step = vm.call_value(next_fn, iter, &[])?;
        if !step.is_obj() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Iterator result is not an object",
            ));
        }
        let done = get_prop_str(vm, step, "done")?;
        if vm.is_truthy(done) {
            break;
        }
        let v = get_prop_str(vm, step, "value")?;
        out.push(v);
        if (steps & 255) == 0 {
            vm.ensure_heap_budget_or_oom(
                out.capacity().saturating_mul(std::mem::size_of::<Value>()),
            )?;
        }
    }
    Ok(out)
}

// ============================================================================
// Core TypedArray Buffer Inspection & Element Read/Write Primitives
// ============================================================================

/// Fast single-lookup raw view resolution for a `TypedArray` object (read-only: allows immutable buffers).
#[inline(always)]
fn resolve_typed_array_raw_ro(vm: &Vm, ta_oid: u32) -> Option<(*const u8, usize, TypedArrayKind)> {
    let obj = vm.heap.objects.get(ta_oid as usize)?;
    if obj.kind != ObjKind::TypedArray {
        return None;
    }
    let ta = *vm.heap.typed_arrays.get(obj.extra as usize)?;
    let buf_obj = vm.heap.objects.get(ta.buffer_oid as usize)?;
    let buf = vm.heap.array_buffers.get(buf_obj.extra as usize)?;
    if buf.detached {
        return None;
    }
    let buf_len = buf.data.len();
    let elem_size = ta.kind.element_size();
    let elem_len = match ta.byte_length {
        Some(bl) => {
            if ta.byte_offset.checked_add(bl).is_none_or(|end| end > buf_len) {
                return None;
            }
            bl / elem_size
        }
        None => {
            if ta.byte_offset > buf_len {
                return None;
            }
            (buf_len - ta.byte_offset) / elem_size
        }
    };
    let ptr = unsafe { buf.data.as_ptr().add(ta.byte_offset) };
    Some((ptr, elem_len, ta.kind))
}

/// Fast single-lookup mutable raw view resolution for a `TypedArray` object (used by VM and JIT).
/// Returns `Some((data_ptr, elem_len, kind))` iff the view is mutable, attached, and within bounds.
#[inline(always)]
pub fn resolve_typed_array_raw(vm: &Vm, ta_oid: u32) -> Option<(*mut u8, usize, TypedArrayKind)> {
    let obj = vm.heap.objects.get(ta_oid as usize)?;
    if obj.kind != ObjKind::TypedArray {
        return None;
    }
    let ta = *vm.heap.typed_arrays.get(obj.extra as usize)?;
    if is_array_buffer_immutable(vm, ta.buffer_oid) {
        return None;
    }
    let (ptr, elem_len, kind) = resolve_typed_array_raw_ro(vm, ta_oid)?;
    Some((ptr as *mut u8, elem_len, kind))
}

/// Fast single-lookup mutable raw view resolution for a `DataView` object (used by VM and JIT).
/// Returns `Some((data_ptr, byte_len))` iff the view is mutable, attached, and within bounds.
#[inline(always)]
pub fn resolve_data_view_raw(vm: &Vm, dv_oid: u32) -> Option<(*mut u8, usize)> {
    let obj = vm.heap.objects.get(dv_oid as usize)?;
    if obj.kind != ObjKind::DataView {
        return None;
    }
    let dv = *vm.heap.data_views.get(obj.extra as usize)?;
    if is_array_buffer_immutable(vm, dv.buffer_oid) {
        return None;
    }
    let buf_obj = vm.heap.objects.get(dv.buffer_oid as usize)?;
    let buf = vm.heap.array_buffers.get(buf_obj.extra as usize)?;
    if buf.detached {
        return None;
    }
    let buf_len = buf.data.len();
    let byte_len = match dv.byte_length {
        Some(bl) => {
            if dv.byte_offset.checked_add(bl).is_none_or(|end| end > buf_len) {
                return None;
            }
            bl
        }
        None => {
            if dv.byte_offset > buf_len {
                return None;
            }
            buf_len - dv.byte_offset
        }
    };
    let ptr = unsafe { (buf.data.as_ptr() as *mut u8).add(dv.byte_offset) };
    Some((ptr, byte_len))
}

/// Identifies a built-in `DataView.prototype.get*/set*` native function pointer for JIT lowering.
/// Returns `Some((kind, is_set))`.
pub fn classify_dataview_method(func: NativeFnPtr) -> Option<(TypedArrayKind, bool)> {
    let addr = func as *const () as usize;
    if addr == dv_get_int8 as *const () as usize {
        Some((TypedArrayKind::Int8, false))
    } else if addr == dv_get_uint8 as *const () as usize {
        Some((TypedArrayKind::Uint8, false))
    } else if addr == dv_get_int16 as *const () as usize {
        Some((TypedArrayKind::Int16, false))
    } else if addr == dv_get_uint16 as *const () as usize {
        Some((TypedArrayKind::Uint16, false))
    } else if addr == dv_get_int32 as *const () as usize {
        Some((TypedArrayKind::Int32, false))
    } else if addr == dv_get_uint32 as *const () as usize {
        Some((TypedArrayKind::Uint32, false))
    } else if addr == dv_get_float32 as *const () as usize {
        Some((TypedArrayKind::Float32, false))
    } else if addr == dv_get_float64 as *const () as usize {
        Some((TypedArrayKind::Float64, false))
    } else if addr == dv_set_int8 as *const () as usize {
        Some((TypedArrayKind::Int8, true))
    } else if addr == dv_set_uint8 as *const () as usize {
        Some((TypedArrayKind::Uint8, true))
    } else if addr == dv_set_int16 as *const () as usize {
        Some((TypedArrayKind::Int16, true))
    } else if addr == dv_set_uint16 as *const () as usize {
        Some((TypedArrayKind::Uint16, true))
    } else if addr == dv_set_int32 as *const () as usize {
        Some((TypedArrayKind::Int32, true))
    } else if addr == dv_set_uint32 as *const () as usize {
        Some((TypedArrayKind::Uint32, true))
    } else if addr == dv_set_float32 as *const () as usize {
        Some((TypedArrayKind::Float32, true))
    } else if addr == dv_set_float64 as *const () as usize {
        Some((TypedArrayKind::Float64, true))
    } else {
        None
    }
}

/// Returns `true` if `ta_oid`'s backing buffer is detached or resized past the view's bounds.
#[inline]
pub(crate) fn is_typed_array_out_of_bounds(vm: &Vm, ta_oid: u32) -> bool {
    let ta = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize];
    let buf = &vm.heap.array_buffers[vm.heap.objects[ta.buffer_oid as usize].extra as usize];
    if buf.detached {
        return true;
    }
    let buf_len = buf.data.len();
    match ta.byte_length {
        Some(bl) => ta.byte_offset.checked_add(bl).is_none_or(|end| end > buf_len),
        None => ta.byte_offset > buf_len,
    }
}

#[inline]
pub(crate) fn typed_array_byte_length(vm: &Vm, ta_oid: u32) -> usize {
    let ta = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize];
    let buf = &vm.heap.array_buffers[vm.heap.objects[ta.buffer_oid as usize].extra as usize];
    if buf.detached {
        return 0;
    }
    let buf_len = buf.data.len();
    let elem_size = ta.kind.element_size();
    match ta.byte_length {
        Some(bl) => {
            if ta.byte_offset.checked_add(bl).is_none_or(|end| end > buf_len) {
                0
            } else {
                bl
            }
        }
        None => {
            if ta.byte_offset > buf_len {
                0
            } else {
                ((buf_len - ta.byte_offset) / elem_size) * elem_size
            }
        }
    }
}

pub(crate) fn typed_array_length(vm: &Vm, ta_oid: u32) -> usize {
    let extra = vm.heap.objects[ta_oid as usize].extra as usize;
    let ta = &vm.heap.typed_arrays[extra];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let buf = &vm.heap.array_buffers[buf_extra];
    if buf.detached {
        return 0;
    }
    let elem_size = ta.kind.element_size();
    match ta.byte_length {
        Some(bl) => {
            if ta
                .byte_offset
                .checked_add(bl)
                .is_none_or(|end| end > buf.data.len())
            {
                0
            } else {
                bl / elem_size
            }
        }
        None => {
            if ta.byte_offset > buf.data.len() {
                0
            } else {
                (buf.data.len() - ta.byte_offset) / elem_size
            }
        }
    }
}

/// Validate `this` is a `TypedArray` object (does NOT check detached/OOB).
fn require_typed_array(vm: &mut Vm, val: Value) -> Result<u32, Value> {
    if let Some(oid) = val.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::TypedArray {
            return Ok(oid);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Method called on incompatible receiver (not a TypedArray)",
    ))
}

/// ECMA-262 `ValidateTypedArray(O, order, ~read~)`: require TypedArray AND not detached / out-of-bounds.
fn validate_typed_array(vm: &mut Vm, val: Value) -> Result<(u32, usize), Value> {
    let oid = require_typed_array(vm, val)?;
    if is_typed_array_out_of_bounds(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray buffer is detached or out of bounds",
        ));
    }
    let len = typed_array_length(vm, oid);
    Ok((oid, len))
}

/// ECMA-262 `ValidateTypedArray(O, order, ~write~)`: require mutable, attached, in-bounds TypedArray.
fn validate_typed_array_write(vm: &mut Vm, val: Value) -> Result<(u32, usize), Value> {
    let oid = require_typed_array(vm, val)?;
    if is_typed_array_immutable(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot mutate a TypedArray backed by an immutable ArrayBuffer",
        ));
    }
    if is_typed_array_out_of_bounds(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray buffer is detached or out of bounds",
        ));
    }
    let len = typed_array_length(vm, oid);
    Ok((oid, len))
}

/// Read element at valid index `idx` from `ta_oid` (caller ensures `idx < typed_array_length`).
pub(crate) fn read_ta_elem_unchecked(vm: &mut Vm, ta_oid: u32, idx: usize) -> Value {
    let ta = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let elem_size = ta.kind.element_size();
    let off = ta.byte_offset + idx * elem_size;
    let bytes = &vm.heap.array_buffers[buf_extra].data[off..off + elem_size];
    match ta.kind {
        TypedArrayKind::Int8 => Value::from_int(bytes[0] as i8 as i32),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => Value::from_int(bytes[0] as i32),
        TypedArrayKind::Int16 => {
            let v = i16::from_ne_bytes([bytes[0], bytes[1]]);
            Value::from_int(v as i32)
        }
        TypedArrayKind::Uint16 => {
            let v = u16::from_ne_bytes([bytes[0], bytes[1]]);
            Value::from_int(v as i32)
        }
        TypedArrayKind::Int32 => {
            let v = i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            Value::from_int(v)
        }
        TypedArrayKind::Uint32 => {
            let v = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            Value::from_number(v as f64)
        }
        TypedArrayKind::Float16 => {
            let bits = u16::from_ne_bytes([bytes[0], bytes[1]]);
            Value::from_number(f16_to_f64(bits))
        }
        TypedArrayKind::Float32 => {
            let v = f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            Value::from_number(v as f64)
        }
        TypedArrayKind::Float64 => {
            let v = f64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            Value::from_number(v)
        }
        TypedArrayKind::BigInt64 => {
            let v = i64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let id = vm.heap.alloc_bigint(BigIntVal::from_i64(v));
            Value::from_bigint_id(id)
        }
        TypedArrayKind::BigUint64 => {
            let v = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let id = vm.heap.alloc_bigint(BigIntVal::from_u64(v));
            Value::from_bigint_id(id)
        }
    }
}

/// Read element at `idx`, returning `Value::UNDEFINED` if detached or out-of-bounds.
fn read_ta_elem_safe(vm: &mut Vm, ta_oid: u32, idx: usize) -> Value {
    if is_typed_array_out_of_bounds(vm, ta_oid) || idx >= typed_array_length(vm, ta_oid) {
        return Value::UNDEFINED;
    }
    read_ta_elem_unchecked(vm, ta_oid, idx)
}

/// Write an already-converted value at `idx` if still in bounds & attached.
fn write_ta_elem_converted(vm: &mut Vm, ta_oid: u32, idx: usize, val: &ConvertedElem) {
    if is_typed_array_out_of_bounds(vm, ta_oid) || idx >= typed_array_length(vm, ta_oid) {
        return;
    }
    let ta = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let elem_size = ta.kind.element_size();
    let off = ta.byte_offset + idx * elem_size;
    let bytes = &mut vm.heap.array_buffers[buf_extra].data[off..off + elem_size];
    match (ta.kind, val) {
        (TypedArrayKind::Int8, ConvertedElem::Num(f)) => {
            bytes[0] = to_u32_wrapping(*f) as u8;
        }
        (TypedArrayKind::Uint8, ConvertedElem::Num(f)) => {
            bytes[0] = to_u32_wrapping(*f) as u8;
        }
        (TypedArrayKind::Uint8Clamped, ConvertedElem::Num(f)) => {
            bytes[0] = to_uint8_clamped(*f);
        }
        (TypedArrayKind::Int16, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f) as i16;
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::Uint16, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f) as u16;
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::Int32, ConvertedElem::Num(f)) => {
            let v = Value::to_i32_from_f64(*f);
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::Uint32, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f);
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::Float16, ConvertedElem::Num(f)) => {
            let bits = f64_to_f16(*f);
            bytes.copy_from_slice(&bits.to_ne_bytes());
        }
        (TypedArrayKind::Float32, ConvertedElem::Num(f)) => {
            let v = if f.is_nan() { f32::NAN } else { *f as f32 };
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::Float64, ConvertedElem::Num(f)) => {
            let v = if f.is_nan() { f64::NAN } else { *f };
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::BigInt64, ConvertedElem::Big(bi)) => {
            let v = bi.to_i64_wrapping();
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        (TypedArrayKind::BigUint64, ConvertedElem::Big(bi)) => {
            let v = bi.to_u64_wrapping();
            bytes.copy_from_slice(&v.to_ne_bytes());
        }
        _ => {}
    }
}

/// Write a JS `Value` to `ta_oid[idx]` following ECMA-262 §10.4.5.14: convert value FIRST,
/// then check bounds/detached before writing!
fn write_ta_elem_js(vm: &mut Vm, ta_oid: u32, idx: usize, val: Value) -> Result<(), Value> {
    let kind = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize].kind;
    let conv = convert_value_for_kind(vm, kind, val)?;
    write_ta_elem_converted(vm, ta_oid, idx, &conv);
    Ok(())
}

// ============================================================================
// Canonical Numeric Index Semantics (ECMA-262 §7.1.21 & §10.4.5)
// ============================================================================

/// ECMA-262 §7.1.21 `CanonicalNumericIndexString(argument)`.
/// Returns `Some(n)` iff `argument === "-0"` or `ToString(ToNumber(argument)) === argument`.
pub(crate) fn canonical_numeric_index_string(s: &str) -> Option<f64> {
    if s.is_empty() {
        return None;
    }
    if s == "-0" {
        return Some(-0.0);
    }
    if s == "NaN" {
        return Some(f64::NAN);
    }
    if s == "Infinity" {
        return Some(f64::INFINITY);
    }
    if s == "-Infinity" {
        return Some(f64::NEG_INFINITY);
    }
    let first = s.as_bytes()[0];
    if !(first.is_ascii_digit() || first == b'-') {
        return None;
    }
    // Fast path for non-negative decimal integers up to 15 digits
    if first.is_ascii_digit() && s.len() <= 15 && s.bytes().all(|b| b.is_ascii_digit()) {
        if s.len() > 1 && first == b'0' {
            return None;
        }
        if let Ok(u) = s.parse::<u64>() {
            return Some(u as f64);
        }
    }
    let n = s.parse::<f64>().ok()?;
    if n.is_nan() {
        return None;
    }
    if format_js_number(n) == s {
        Some(n)
    } else {
        None
    }
}

/// ECMA-262 §10.4.5.12 `IsValidIntegerIndex(O, index)`.
#[inline]
pub(crate) fn is_valid_integer_index(vm: &Vm, ta_oid: u32, index: f64) -> Option<usize> {
    if is_typed_array_out_of_bounds(vm, ta_oid) {
        return None;
    }
    if !index.is_finite() || index.fract() != 0.0 {
        return None;
    }
    if index == 0.0 && index.is_sign_negative() {
        return None;
    }
    if index < 0.0 {
        return None;
    }
    let len = typed_array_length(vm, ta_oid);
    if index >= len as f64 {
        return None;
    }
    Some(index as usize)
}

/// Classify a JS property key `Value` for TypedArray indexed access:
/// - `Ok(Some(f))` -> key IS a canonical numeric index with numeric value `f`
/// - `Ok(None)` -> key is NOT a canonical numeric index (ordinary property key)
fn key_to_canonical_numeric(vm: &mut Vm, key: Value) -> Result<Option<f64>, Value> {
    if let Some(i) = key.as_int() {
        return Ok(Some(i as f64));
    }
    if let Some(f) = key.as_f64() {
        // ToPropertyKey(-0.0) produces "0" (NOT "-0"), which is canonical index +0.0!
        return Ok(Some(if f == 0.0 { 0.0 } else { f }));
    }
    if let Some(sid) = key.as_str_id() {
        let s = vm.heap.str_ref(sid);
        return Ok(canonical_numeric_index_string(s));
    }
    if key.is_sym() {
        return Ok(None);
    }
    if key.is_obj() {
        let prim = to_primitive(vm, key, false)?;
        if prim.is_sym() {
            return Ok(None);
        }
        let s = vm.val_to_rust_string(prim);
        return Ok(canonical_numeric_index_string(&s));
    }
    let s = vm.val_to_rust_string(key);
    Ok(canonical_numeric_index_string(&s))
}

#[inline]
pub(crate) fn get_typed_array_elem(
    vm: &mut Vm,
    ta_oid: u32,
    key: Value,
) -> Result<Option<Value>, Value> {
    if let Some(i) = key.as_int() {
        if i < 0 {
            return Ok(Some(Value::UNDEFINED));
        }
        let idx = i as usize;
        let Some((ptr, len, kind)) = resolve_typed_array_raw_ro(vm, ta_oid) else {
            return Ok(Some(Value::UNDEFINED));
        };
        if idx >= len {
            return Ok(Some(Value::UNDEFINED));
        }
        let val = unsafe {
            match kind {
                TypedArrayKind::Int8 => Value::from_int(*(ptr.add(idx) as *const i8) as i32),
                TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                    Value::from_int(*ptr.add(idx) as i32)
                }
                TypedArrayKind::Int16 => {
                    Value::from_int((ptr.add(idx * 2) as *const i16).read_unaligned() as i32)
                }
                TypedArrayKind::Uint16 => {
                    Value::from_int((ptr.add(idx * 2) as *const u16).read_unaligned() as i32)
                }
                TypedArrayKind::Int32 => {
                    Value::from_int((ptr.add(idx * 4) as *const i32).read_unaligned())
                }
                TypedArrayKind::Uint32 => {
                    let v = (ptr.add(idx * 4) as *const u32).read_unaligned();
                    if v <= i32::MAX as u32 {
                        Value::from_int(v as i32)
                    } else {
                        Value::from_f64(v as f64)
                    }
                }
                TypedArrayKind::Float16 => {
                    let bits = (ptr.add(idx * 2) as *const u16).read_unaligned();
                    Value::from_number(f16_to_f64(bits))
                }
                TypedArrayKind::Float32 => {
                    let v = (ptr.add(idx * 4) as *const f32).read_unaligned();
                    Value::from_number(v as f64)
                }
                TypedArrayKind::Float64 => {
                    let v = (ptr.add(idx * 8) as *const f64).read_unaligned();
                    Value::from_number(v)
                }
                TypedArrayKind::BigInt64 => {
                    let v = (ptr.add(idx * 8) as *const i64).read_unaligned();
                    Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_i64(v)))
                }
                TypedArrayKind::BigUint64 => {
                    let v = (ptr.add(idx * 8) as *const u64).read_unaligned();
                    Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_u64(v)))
                }
            }
        };
        return Ok(Some(val));
    }
    let Some(idx_f64) = key_to_canonical_numeric(vm, key)? else {
        return Ok(None);
    };
    if let Some(idx) = is_valid_integer_index(vm, ta_oid, idx_f64) {
        Ok(Some(read_ta_elem_unchecked(vm, ta_oid, idx)))
    } else {
        // Out-of-bounds / negative / float / detached canonical numeric index ALWAYS yields
        // `undefined` without walking the prototype chain!
        Ok(Some(Value::UNDEFINED))
    }
}

/// ECMA-262 §10.4.5.14 `TypedArraySetElement(O, index, value)`.
/// Always converts `val` FIRST (even if `index` is invalid/detached), then writes if valid.
pub(crate) fn ta_set_elem_checked(
    vm: &mut Vm,
    ta_oid: u32,
    index: f64,
    val: Value,
) -> Result<(), Value> {
    let kind = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize].kind;
    let conv = convert_value_for_kind(vm, kind, val)?;
    if let Some(idx) = is_valid_integer_index(vm, ta_oid, index) {
        write_ta_elem_converted(vm, ta_oid, idx, &conv);
    }
    Ok(())
}

#[inline]
pub(crate) fn set_typed_array_elem(
    vm: &mut Vm,
    ta_oid: u32,
    key: Value,
    val: Value,
) -> Result<bool, Value> {
    if let Some(i) = key.as_int() {
        if is_typed_array_immutable(vm, ta_oid) {
            return Ok(true);
        }
        if val.is_number() {
            let kind = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize].kind;
            if !kind.is_bigint() {
                if i < 0 {
                    return Ok(true);
                }
                let idx = i as usize;
                let Some((ptr, len, kind)) = resolve_typed_array_raw(vm, ta_oid) else {
                    return Ok(true);
                };
                if idx >= len {
                    return Ok(true);
                }
                unsafe {
                    if let Some(iv) = val.as_int() {
                        match kind {
                            TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
                                *ptr.add(idx) = iv as u8;
                            }
                            TypedArrayKind::Uint8Clamped => {
                                *ptr.add(idx) = iv.clamp(0, 255) as u8;
                            }
                            TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
                                (ptr.add(idx * 2) as *mut u16).write_unaligned(iv as u16);
                            }
                            TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
                                (ptr.add(idx * 4) as *mut u32).write_unaligned(iv as u32);
                            }
                            TypedArrayKind::Float16 => {
                                (ptr.add(idx * 2) as *mut u16)
                                    .write_unaligned(f64_to_f16(iv as f64));
                            }
                            TypedArrayKind::Float32 => {
                                (ptr.add(idx * 4) as *mut f32).write_unaligned(iv as f32);
                            }
                            TypedArrayKind::Float64 => {
                                (ptr.add(idx * 8) as *mut f64).write_unaligned(iv as f64);
                            }
                            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => unreachable!(),
                        }
                    } else {
                        let f = val.as_number().unwrap();
                        match kind {
                            TypedArrayKind::Int8 | TypedArrayKind::Uint8 => {
                                *ptr.add(idx) = to_u32_wrapping(f) as u8;
                            }
                            TypedArrayKind::Uint8Clamped => {
                                *ptr.add(idx) = to_uint8_clamped(f);
                            }
                            TypedArrayKind::Int16 | TypedArrayKind::Uint16 => {
                                (ptr.add(idx * 2) as *mut u16)
                                    .write_unaligned(to_u32_wrapping(f) as u16);
                            }
                            TypedArrayKind::Int32 | TypedArrayKind::Uint32 => {
                                (ptr.add(idx * 4) as *mut u32)
                                    .write_unaligned(to_u32_wrapping(f));
                            }
                            TypedArrayKind::Float16 => {
                                (ptr.add(idx * 2) as *mut u16).write_unaligned(f64_to_f16(f));
                            }
                            TypedArrayKind::Float32 => {
                                let v = if f.is_nan() { f32::NAN } else { f as f32 };
                                (ptr.add(idx * 4) as *mut f32).write_unaligned(v);
                            }
                            TypedArrayKind::Float64 => {
                                let v = if f.is_nan() { f64::NAN } else { f };
                                (ptr.add(idx * 8) as *mut f64).write_unaligned(v);
                            }
                            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => unreachable!(),
                        }
                    }
                }
                return Ok(true);
            }
        }
    }
    let Some(idx_f64) = key_to_canonical_numeric(vm, key)? else {
        return Ok(false);
    };
    if is_typed_array_immutable(vm, ta_oid) {
        return Ok(true);
    }
    // ECMA-262 §10.4.5.14: Convert value FIRST even if index is out of bounds or buffer is detached!
    let kind = vm.heap.typed_arrays[vm.heap.objects[ta_oid as usize].extra as usize].kind;
    let conv = convert_value_for_kind(vm, kind, val)?;
    if let Some(idx) = is_valid_integer_index(vm, ta_oid, idx_f64) {
        write_ta_elem_converted(vm, ta_oid, idx, &conv);
    }
    Ok(true)
}

pub(crate) fn has_typed_array_elem(vm: &Vm, ta_oid: u32, key: &str) -> bool {
    let Some(idx_f64) = canonical_numeric_index_string(key) else {
        return false;
    };
    is_valid_integer_index(vm, ta_oid, idx_f64).is_some()
}

pub(crate) fn typed_array_own_index_keys(vm: &Vm, ta_oid: u32) -> Vec<String> {
    let len = typed_array_length(vm, ta_oid);
    (0..len).map(|i| i.to_string()).collect()
}

// ============================================================================
// 1. ArrayBuffer & SharedArrayBuffer
// ============================================================================

fn require_array_buffer(vm: &mut Vm, val: Value, expect_shared: bool) -> Result<(u32, usize), Value> {
    if let Some(oid) = val.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::ArrayBuffer {
            let extra = obj.extra as usize;
            if vm.heap.array_buffers[extra].shared == expect_shared {
                return Ok((oid, extra));
            }
        }
    }
    let name = if expect_shared {
        "SharedArrayBuffer"
    } else {
        "ArrayBuffer"
    };
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Method called on incompatible receiver (expected {name})"),
    ))
}

fn get_max_byte_length_option(vm: &mut Vm, options: Value) -> Result<Option<u64>, Value> {
    if !options.is_obj() {
        return Ok(None);
    }
    let v = get_prop_str(vm, options, "maxByteLength")?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(to_index_u64(vm, v)?))
}

fn ab_ctor_common(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    shared: bool,
    resolve_proto: Option<&mut dyn FnMut(&mut Vm) -> Result<u32, Value>>,
) -> Result<Value, Value> {
    let length_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let options_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let byte_length = to_index_u64(vm, length_val)?;
    let requested_max = get_max_byte_length_option(vm, options_val)?;

    let max_byte_length = if let Some(max_bl) = requested_max {
        if byte_length > max_bl {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "ArrayBuffer byteLength exceeds maxByteLength",
            ));
        }
        if max_bl > MAX_BUFFER_BYTES as u64 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "ArrayBuffer maxByteLength exceeds allocation limit",
            ));
        }
        Some(max_bl as usize)
    } else {
        None
    };

    // ECMA-262 §25.1.3.1 / §25.2.2.1: OrdinaryCreateFromConstructor runs AFTER
    // comparing byteLength <= maxByteLength!
    let custom_proto = if let Some(f) = resolve_proto {
        Some(f(vm)?)
    } else {
        None
    };

    let data = alloc_zeroed_bytes(vm, byte_length)?;
    let ab_data = ArrayBufferData {
        data,
        max_byte_length,
        detached: false,
        shared,
        immutable: false,
    };
    let res = alloc_or_adopt_array_buffer(vm, this, ab_data);
    if let (Some(oid), Some(p)) = (res.as_obj_id(), custom_proto) {
        if p != INVALID_OBJ {
            vm.heap.set_proto(oid, p);
            vm.note_proto_mutation(oid);
        }
    }
    Ok(res)
}

pub(crate) fn construct_ab_with_proto(
    vm: &mut Vm,
    args: &[Value],
    shared: bool,
    mut resolve_proto: impl FnMut(&mut Vm) -> Result<u32, Value>,
) -> Result<Value, Value> {
    ab_ctor_common(vm, Value::UNDEFINED, args, shared, Some(&mut resolve_proto))
}

fn array_buffer_ctor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor ArrayBuffer requires 'new'",
        ));
    }
    ab_ctor_common(vm, this, args, false, None)
}

fn shared_array_buffer_ctor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor SharedArrayBuffer requires 'new'",
        ));
    }
    ab_ctor_common(vm, this, args, true, None)
}

fn array_buffer_is_view(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let is_v = arg.as_obj_id().is_some_and(|oid| {
        matches!(
            vm.heap.objects[oid as usize].kind,
            ObjKind::TypedArray | ObjKind::DataView
        )
    });
    Ok(Value::from_bool(is_v))
}

fn ab_get_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, false)?;
    let buf = &vm.heap.array_buffers[extra];
    let len = if buf.detached { 0 } else { buf.data.len() };
    Ok(Value::from_number(len as f64))
}

fn ab_get_max_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, false)?;
    let buf = &vm.heap.array_buffers[extra];
    let len = if buf.detached {
        0
    } else {
        buf.max_byte_length.unwrap_or(buf.data.len())
    };
    Ok(Value::from_number(len as f64))
}

fn ab_get_resizable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, false)?;
    Ok(Value::from_bool(
        vm.heap.array_buffers[extra].max_byte_length.is_some(),
    ))
}

fn ab_get_detached(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, false)?;
    Ok(Value::from_bool(vm.heap.array_buffers[extra].detached))
}

fn ab_get_immutable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_array_buffer(vm, this, false)?;
    Ok(Value::from_bool(is_array_buffer_immutable(vm, oid)))
}

fn ab_slice_to_immutable(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, false)?;
    if vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot perform ArrayBuffer.prototype.sliceToImmutable on a detached ArrayBuffer",
        ));
    }
    let len = vm.heap.array_buffers[extra].data.len();
    let start_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let first = to_relative_index(vm, start_arg, len)?;
    let final_idx = if end_arg.is_undefined() {
        len
    } else {
        to_relative_index(vm, end_arg, len)?
    };
    let new_len = final_idx.saturating_sub(first);

    if vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "ArrayBuffer was detached during sliceToImmutable",
        ));
    }
    let cur_len = vm.heap.array_buffers[extra].data.len();
    if cur_len < final_idx {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "ArrayBuffer shrank below sliceToImmutable end offset",
        ));
    }

    let mut data = alloc_zeroed_bytes(vm, new_len as u64)?;
    if new_len > 0 {
        let src = &vm.heap.array_buffers[extra].data[first..first + new_len];
        data.copy_from_slice(src);
    }
    let new_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: true,
    });
    set_array_buffer_immutable(vm, new_oid);
    Ok(Value::from_obj_id(new_oid))
}

fn ab_slice_common(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    shared: bool,
) -> Result<Value, Value> {
    let (this_oid, extra) = require_array_buffer(vm, this, shared)?;
    if !shared && vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot perform ArrayBuffer.prototype.slice on a detached ArrayBuffer",
        ));
    }
    let len = vm.heap.array_buffers[extra].data.len();
    let start_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let first = to_relative_index(vm, start_arg, len)?;
    let final_idx = if end_arg.is_undefined() {
        len
    } else {
        to_relative_index(vm, end_arg, len)?
    };
    let new_len = final_idx.saturating_sub(first);

    let default_ctor_key = if shared {
        GLOBAL_SAB_CTOR
    } else {
        GLOBAL_AB_CTOR
    };
    let default_ctor = get_hidden_global(vm, default_ctor_key).unwrap_or(Value::UNDEFINED);
    let ctor = species_constructor(vm, this, default_ctor)?;

    let new_val = if ctor == default_ctor {
        let data = alloc_zeroed_bytes(vm, new_len as u64)?;
        Value::from_obj_id(vm.heap.alloc_array_buffer(ArrayBufferData {
            data,
            max_byte_length: None,
            detached: false,
            shared,
            immutable: false,
        }))
    } else {
        let constructed = vm.construct_value(ctor, &[Value::from_number(new_len as f64)])?;
        let (new_oid, new_extra) = require_array_buffer(vm, constructed, shared)?;
        if !shared && vm.heap.array_buffers[new_extra].detached {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Species constructor returned a detached ArrayBuffer",
            ));
        }
        if !shared && is_array_buffer_immutable(vm, new_oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Species constructor returned an immutable ArrayBuffer",
            ));
        }
        if new_oid == this_oid {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Species constructor returned the same ArrayBuffer",
            ));
        }
        if vm.heap.array_buffers[new_extra].data.len() < new_len {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Species constructor returned an ArrayBuffer that is too small",
            ));
        }
        constructed
    };

    // Re-check source buffer after species constructor & coercions
    if !shared && vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "ArrayBuffer was detached during slice",
        ));
    }
    let cur_src_len = vm.heap.array_buffers[extra].data.len();
    let count = new_len.min(cur_src_len.saturating_sub(first));
    if count > 0 {
        let new_extra = vm.heap.objects[new_val.as_obj_id().unwrap() as usize].extra as usize;
        if extra < new_extra {
            let (left, right) = vm.heap.array_buffers.split_at_mut(new_extra);
            let src = &left[extra].data;
            let dst = &mut right[0].data;
            let actual = count.min(dst.len());
            dst[..actual].copy_from_slice(&src[first..first + actual]);
        } else if new_extra < extra {
            let (left, right) = vm.heap.array_buffers.split_at_mut(extra);
            let dst = &mut left[new_extra].data;
            let src = &right[0].data;
            let actual = count.min(dst.len());
            dst[..actual].copy_from_slice(&src[first..first + actual]);
        } else {
            let slice_copy = vm.heap.array_buffers[extra].data[first..first + count].to_vec();
            let dst = &mut vm.heap.array_buffers[new_extra].data;
            let actual = count.min(dst.len());
            dst[..actual].copy_from_slice(&slice_copy[..actual]);
        }
    }
    Ok(new_val)
}

fn ab_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ab_slice_common(vm, this, args, false)
}

fn sab_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ab_slice_common(vm, this, args, true)
}

fn ab_resize(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, extra) = require_array_buffer(vm, this, false)?;
    let Some(max_len) = vm.heap.array_buffers[extra].max_byte_length else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "ArrayBuffer is not resizable",
        ));
    };
    let new_len_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let new_len = to_index_u64(vm, new_len_arg)?;
    if vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot resize a detached ArrayBuffer",
        ));
    }
    if new_len > max_len as u64 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "ArrayBuffer resize exceeds maxByteLength",
        ));
    }
    let new_len_usize = new_len as usize;
    let old_cap = vm.heap.array_buffers[extra].data.capacity();
    if new_len_usize > old_cap {
        let grow = new_len_usize - old_cap;
        vm.ensure_heap_budget_or_oom(grow)?;
        if new_len_usize > MAX_BUFFER_BYTES {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Array buffer allocation failed",
            ));
        }
        let cur_len = vm.heap.array_buffers[extra].data.len();
        if vm.heap.array_buffers[extra]
            .data
            .try_reserve_exact(new_len_usize - cur_len)
            .is_err()
        {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Array buffer allocation failed",
            ));
        }
    }
    vm.heap.array_buffers[extra].data.resize(new_len_usize, 0);
    if vm.heap.max_heap_bytes != 0 && old_cap > 4096 && new_len_usize.saturating_mul(2) < old_cap {
        vm.heap.array_buffers[extra].data.shrink_to_fit();
    }
    let new_cap = vm.heap.array_buffers[extra].data.capacity();
    if new_cap > old_cap {
        vm.heap.charge_bytes(new_cap - old_cap);
    } else if old_cap > new_cap {
        vm.heap.release_bytes(old_cap - new_cap);
    }
    vm.heap.sync_typed_arrays_for_buffer(oid);
    vm.heap.sync_data_views_for_buffer(oid);
    Ok(Value::UNDEFINED)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbTransferMode {
    PreserveResizability,
    FixedLength,
    Immutable,
}

fn ab_transfer_common(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    mode: AbTransferMode,
) -> Result<Value, Value> {
    let (oid, extra) = require_array_buffer(vm, this, false)?;
    let new_len_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let new_byte_len = if new_len_arg.is_undefined() {
        if vm.heap.array_buffers[extra].detached {
            0
        } else {
            vm.heap.array_buffers[extra].data.len() as u64
        }
    } else {
        to_index_u64(vm, new_len_arg)?
    };
    if vm.heap.array_buffers[extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot transfer a detached ArrayBuffer",
        ));
    }
    if is_array_buffer_immutable(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot transfer an immutable ArrayBuffer",
        ));
    }
    let new_max = if mode == AbTransferMode::PreserveResizability {
        vm.heap.array_buffers[extra].max_byte_length
    } else {
        None
    };
    if let Some(max_len) = new_max {
        if new_byte_len > max_len as u64 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "New ArrayBuffer length exceeds maxByteLength",
            ));
        }
    }
    let mut new_data = alloc_zeroed_bytes(vm, new_byte_len)?;
    let old = &mut vm.heap.array_buffers[extra];
    let old_cap = old.data.capacity();
    let copy_len = old.data.len().min(new_data.len());
    new_data[..copy_len].copy_from_slice(&old.data[..copy_len]);
    old.data.clear();
    old.data.shrink_to_fit();
    old.detached = true;
    vm.heap.release_bytes(old_cap);
    vm.heap.sync_typed_arrays_for_buffer(oid);
    vm.heap.sync_data_views_for_buffer(oid);

    let new_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: new_data,
        max_byte_length: new_max,
        detached: false,
        shared: false,
        immutable: mode == AbTransferMode::Immutable,
    });
    if mode == AbTransferMode::Immutable {
        set_array_buffer_immutable(vm, new_oid);
    }
    Ok(Value::from_obj_id(new_oid))
}

fn ab_transfer(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ab_transfer_common(vm, this, args, AbTransferMode::PreserveResizability)
}

fn ab_transfer_to_fixed_length(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ab_transfer_common(vm, this, args, AbTransferMode::FixedLength)
}

fn ab_transfer_to_immutable(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ab_transfer_common(vm, this, args, AbTransferMode::Immutable)
}

fn sab_get_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, true)?;
    Ok(Value::from_number(
        vm.heap.array_buffers[extra].data.len() as f64
    ))
}

fn sab_get_max_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, true)?;
    let buf = &vm.heap.array_buffers[extra];
    Ok(Value::from_number(
        buf.max_byte_length.unwrap_or(buf.data.len()) as f64,
    ))
}

fn sab_get_growable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, extra) = require_array_buffer(vm, this, true)?;
    Ok(Value::from_bool(
        vm.heap.array_buffers[extra].max_byte_length.is_some(),
    ))
}

fn sab_grow(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, extra) = require_array_buffer(vm, this, true)?;
    let Some(max_len) = vm.heap.array_buffers[extra].max_byte_length else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "SharedArrayBuffer is not growable",
        ));
    };
    let new_len_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let new_len = to_index_u64(vm, new_len_arg)?;
    let cur_len = vm.heap.array_buffers[extra].data.len() as u64;
    if new_len < cur_len || new_len > max_len as u64 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "SharedArrayBuffer grow length out of range",
        ));
    }
    let new_len_usize = new_len as usize;
    let old_cap = vm.heap.array_buffers[extra].data.capacity();
    if new_len_usize > old_cap {
        let grow = new_len_usize - old_cap;
        vm.ensure_heap_budget_or_oom(grow)?;
        if new_len_usize > MAX_BUFFER_BYTES {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Array buffer allocation failed",
            ));
        }
        if vm.heap.array_buffers[extra]
            .data
            .try_reserve_exact(new_len_usize - (cur_len as usize))
            .is_err()
        {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Array buffer allocation failed",
            ));
        }
    }
    vm.heap.array_buffers[extra].data.resize(new_len_usize, 0);
    let new_cap = vm.heap.array_buffers[extra].data.capacity();
    if new_cap > old_cap {
        vm.heap.charge_bytes(new_cap - old_cap);
    }
    vm.heap.sync_typed_arrays_for_buffer(oid);
    vm.heap.sync_data_views_for_buffer(oid);
    Ok(Value::UNDEFINED)
}

// ============================================================================
// 2. %TypedArray% & Concrete TypedArray Constructors
// ============================================================================

fn typed_array_abstract_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Abstract class TypedArray not directly constructable",
    ))
}

fn alloc_fresh_ta_of_kind(vm: &mut Vm, kind: TypedArrayKind, len: usize) -> Result<u32, Value> {
    let elem_size = kind.element_size();
    let byte_len = (len as u64).checked_mul(elem_size as u64).ok_or_else(|| {
        throw_error_kind(vm, "RangeError", "Invalid typed array length")
    })?;
    let data = alloc_zeroed_bytes(vm, byte_len)?;
    let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    Ok(vm.heap.alloc_typed_array(TypedArrayData {
        kind,
        buffer_oid: buf_oid,
        byte_offset: 0,
        byte_length: Some(byte_len as usize),
    }))
}

/// ECMA-262 §23.2.5.1.1 Concrete `TypedArray` constructor (all 5 overloads).
fn ta_ctor_common(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    kind: TypedArrayKind,
) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Constructor {} requires 'new'", kind.name()),
        ));
    }
    ta_ctor_with_proto(vm, this, args, kind, None)
}

pub(crate) fn construct_ta_with_proto(
    vm: &mut Vm,
    args: &[Value],
    kind: TypedArrayKind,
    mut resolve_proto: impl FnMut(&mut Vm) -> Result<u32, Value>,
) -> Result<Value, Value> {
    ta_ctor_with_proto(vm, Value::UNDEFINED, args, kind, Some(&mut resolve_proto))
}

fn apply_custom_proto(vm: &mut Vm, val: Value, custom_proto: Option<u32>) -> Value {
    if let (Some(oid), Some(p)) = (val.as_obj_id(), custom_proto) {
        if p != INVALID_OBJ {
            vm.heap.set_proto(oid, p);
            vm.note_proto_mutation(oid);
        }
    }
    val
}

fn ta_ctor_with_proto(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    kind: TypedArrayKind,
    resolve_proto: Option<&mut dyn FnMut(&mut Vm) -> Result<u32, Value>>,
) -> Result<Value, Value> {
    let elem_size = kind.element_size();

    // Overload 1: `new TA()` -> 0-length
    if args.is_empty() {
        let custom_proto = if let Some(f) = resolve_proto {
            Some(f(vm)?)
        } else {
            None
        };
        let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
            data: Vec::new(),
            max_byte_length: None,
            detached: false,
            shared: false,
            immutable: false,
        });
        let res = alloc_or_adopt_typed_array(
            vm,
            this,
            TypedArrayData {
                kind,
                buffer_oid: buf_oid,
                byte_offset: 0,
                byte_length: Some(0),
            },
        );
        return Ok(apply_custom_proto(vm, res, custom_proto));
    }

    let first = args[0];

    // Overload 2: `new TA(length)` (non-object argument)
    if !first.is_obj() {
        // ECMA-262 §23.2.5.1 step 6.c: ToIndex(firstArgument) runs BEFORE AllocateTypedArray!
        let len = to_index_u64(vm, first)?;
        let custom_proto = if let Some(f) = resolve_proto {
            Some(f(vm)?)
        } else {
            None
        };
        let byte_len = len.checked_mul(elem_size as u64).ok_or_else(|| {
            throw_error_kind(vm, "RangeError", "Invalid typed array length")
        })?;
        let data = alloc_zeroed_bytes(vm, byte_len)?;
        let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
            data,
            max_byte_length: None,
            detached: false,
            shared: false,
            immutable: false,
        });
        let res = alloc_or_adopt_typed_array(
            vm,
            this,
            TypedArrayData {
                kind,
                buffer_oid: buf_oid,
                byte_offset: 0,
                byte_length: Some(byte_len as usize),
            },
        );
        return Ok(apply_custom_proto(vm, res, custom_proto));
    }

    // ECMA-262 §23.2.5.1 step 6.b: AllocateTypedArray(constructorName, NewTarget, proto)
    // runs BEFORE inspecting/initializing from the object argument!
    let custom_proto = if let Some(f) = resolve_proto {
        Some(f(vm)?)
    } else {
        None
    };

    let first_oid = first.as_obj_id().unwrap();
    let first_obj_kind = vm.heap.objects[first_oid as usize].kind;

    // Overload 3: `new TA(otherTypedArray)`
    if first_obj_kind == ObjKind::TypedArray {
        if is_typed_array_out_of_bounds(vm, first_oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot construct TypedArray from detached or out-of-bounds TypedArray",
            ));
        }
        let src_ta = vm.heap.typed_arrays[vm.heap.objects[first_oid as usize].extra as usize];
        if src_ta.kind.is_bigint() != kind.is_bigint() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot mix BigInt and other types in TypedArray constructor",
            ));
        }
        let src_len = typed_array_length(vm, first_oid);
        let byte_len = (src_len as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| throw_error_kind(vm, "RangeError", "Invalid typed array length"))?;
        let mut data = alloc_zeroed_bytes(vm, byte_len)?;

        if src_ta.kind == kind && src_len > 0 {
            let src_buf_extra = vm.heap.objects[src_ta.buffer_oid as usize].extra as usize;
            let src_bytes = &vm.heap.array_buffers[src_buf_extra].data
                [src_ta.byte_offset..src_ta.byte_offset + byte_len as usize];
            data.copy_from_slice(src_bytes);
            let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
                data,
                max_byte_length: None,
                detached: false,
                shared: false,
                immutable: false,
            });
            let res = alloc_or_adopt_typed_array(
                vm,
                this,
                TypedArrayData {
                    kind,
                    buffer_oid: buf_oid,
                    byte_offset: 0,
                    byte_length: Some(byte_len as usize),
                },
            );
            return Ok(apply_custom_proto(vm, res, custom_proto));
        }

        let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
            data,
            max_byte_length: None,
            detached: false,
            shared: false,
            immutable: false,
        });
        let dst_val = alloc_or_adopt_typed_array(
            vm,
            this,
            TypedArrayData {
                kind,
                buffer_oid: buf_oid,
                byte_offset: 0,
                byte_length: Some(byte_len as usize),
            },
        );
        let dst_val = apply_custom_proto(vm, dst_val, custom_proto);
        let dst_oid = dst_val.as_obj_id().unwrap();
        for i in 0..src_len {
            let v = read_ta_elem_unchecked(vm, first_oid, i);
            write_ta_elem_js(vm, dst_oid, i, v)?;
        }
        return Ok(dst_val);
    }

    // Overload 4: `new TA(arrayBuffer, byteOffset?, length?)`
    if first_obj_kind == ObjKind::ArrayBuffer {
        let offset_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
        let length_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

        let offset = to_index_u64(vm, offset_arg)?;
        if offset % (elem_size as u64) != 0 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                format!(
                    "Start offset {offset} of {} should be a multiple of {elem_size}",
                    kind.name()
                ),
            ));
        }
        let req_len = if length_arg.is_undefined() {
            None
        } else {
            Some(to_index_u64(vm, length_arg)?)
        };

        let buf_extra = vm.heap.objects[first_oid as usize].extra as usize;
        let buf = &vm.heap.array_buffers[buf_extra];
        if buf.detached {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot construct TypedArray from a detached ArrayBuffer",
            ));
        }
        let buf_byte_len = buf.data.len() as u64;
        let is_fixed = buf.max_byte_length.is_none();

        let view_byte_len = match req_len {
            None => {
                if is_fixed {
                    if buf_byte_len % (elem_size as u64) != 0 {
                        return Err(throw_error_kind(
                            vm,
                            "RangeError",
                            format!(
                                "Byte length of {} should be a multiple of {elem_size}",
                                kind.name()
                            ),
                        ));
                    }
                    if offset > buf_byte_len {
                        return Err(throw_error_kind(
                            vm,
                            "RangeError",
                            "Start offset is outside the bounds of the buffer",
                        ));
                    }
                    Some((buf_byte_len - offset) as usize)
                } else {
                    if offset > buf_byte_len {
                        return Err(throw_error_kind(
                            vm,
                            "RangeError",
                            "Start offset is outside the bounds of the buffer",
                        ));
                    }
                    None // Auto-length tracking resizable/growable buffer!
                }
            }
            Some(new_len) => {
                let new_bl = new_len.checked_mul(elem_size as u64).ok_or_else(|| {
                    throw_error_kind(vm, "RangeError", "Invalid typed array length")
                })?;
                if offset
                    .checked_add(new_bl)
                    .is_none_or(|end| end > buf_byte_len)
                {
                    return Err(throw_error_kind(
                        vm,
                        "RangeError",
                        "Invalid typed array length (exceeds buffer)",
                    ));
                }
                Some(new_bl as usize)
            }
        };

        let res = alloc_or_adopt_typed_array(
            vm,
            this,
            TypedArrayData {
                kind,
                buffer_oid: first_oid,
                byte_offset: offset as usize,
                byte_length: view_byte_len,
            },
        );
        return Ok(apply_custom_proto(vm, res, custom_proto));
    }

    // Overload 5: `new TA(iterableOrArrayLike)`
    let using_iter = get_sym_prop(vm, first, SYM_ITERATOR)?;
    if !using_iter.is_nullish() {
        // Fast path for dense standard `Array` with unmodified `Array.prototype[Symbol.iterator]`
        // AND unmodified `%ArrayIteratorPrototype%.next`!
        let iter_next_unmodified = get_hidden_global(vm, "\x01arr_iter_proto")
            .and_then(Value::as_obj_id)
            .and_then(|ip| vm.heap.get_own_prop(ip, atoms::NEXT))
            .and_then(Value::as_obj_id)
            .is_some_and(|fn_oid| {
                let obj = vm.heap.objects[fn_oid as usize];
                obj.kind == ObjKind::NativeFn
                    && std::ptr::fn_addr_eq(
                        vm.heap.native_fns[obj.extra as usize].func,
                        arr_or_ta_iterator_next as NativeFnPtr,
                    )
            });
        let fast_arr = first_obj_kind == ObjKind::Array
            && (vm.heap.objects[first_oid as usize].flags & crate::heap::FLAG_ARGUMENTS) == 0
            && vm.orig_array_iter == Some(using_iter)
            && iter_next_unmodified
            && vm.heap.get_proto(first_oid) == vm.heap.array_proto;
        let items = if fast_arr {
            let arr_extra = vm.heap.objects[first_oid as usize].extra as usize;
            let raw = vm.heap.arrays[arr_extra].clone();
            if raw.iter().any(|&v| v == Value::EMPTY) {
                collect_from_iter_method(vm, first, using_iter)?
            } else {
                raw
            }
        } else {
            collect_from_iter_method(vm, first, using_iter)?
        };
        let len = items.len();
        let byte_len = (len as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| throw_error_kind(vm, "RangeError", "Invalid typed array length"))?;
        let data = alloc_zeroed_bytes(vm, byte_len)?;
        let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
            data,
            max_byte_length: None,
            detached: false,
            shared: false,
            immutable: false,
        });
        let dst_val = alloc_or_adopt_typed_array(
            vm,
            this,
            TypedArrayData {
                kind,
                buffer_oid: buf_oid,
                byte_offset: 0,
                byte_length: Some(byte_len as usize),
            },
        );
        let dst_val = apply_custom_proto(vm, dst_val, custom_proto);
        let dst_oid = dst_val.as_obj_id().unwrap();
        for (i, v) in items.into_iter().enumerate() {
            write_ta_elem_js(vm, dst_oid, i, v)?;
        }
        return Ok(dst_val);
    }

    // Array-like object
    let len_val = get_prop_str(vm, first, "length")?;
    let len = to_length_u64(vm, len_val)?;
    let byte_len = len
        .checked_mul(elem_size as u64)
        .ok_or_else(|| throw_error_kind(vm, "RangeError", "Invalid typed array length"))?;
    let data = alloc_zeroed_bytes(vm, byte_len)?;
    let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    let dst_val = alloc_or_adopt_typed_array(
        vm,
        this,
        TypedArrayData {
            kind,
            buffer_oid: buf_oid,
            byte_offset: 0,
            byte_length: Some(byte_len as usize),
        },
    );
    let dst_val = apply_custom_proto(vm, dst_val, custom_proto);
    let dst_oid = dst_val.as_obj_id().unwrap();
    for i in 0..len as usize {
        let v = vm.get_elem(first, Value::from_number(i as f64))?;
        write_ta_elem_js(vm, dst_oid, i, v)?;
    }
    Ok(dst_val)
}

fn ta_ctor_int8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Int8)
}
fn ta_ctor_uint8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Uint8)
}
fn ta_ctor_uint8_clamped(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Uint8Clamped)
}
fn ta_ctor_int16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Int16)
}
fn ta_ctor_uint16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Uint16)
}
fn ta_ctor_int32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Int32)
}
fn ta_ctor_uint32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Uint32)
}
fn ta_ctor_float16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Float16)
}
fn ta_ctor_float32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Float32)
}
fn ta_ctor_float64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::Float64)
}
fn ta_ctor_bigint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::BigInt64)
}
fn ta_ctor_biguint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    ta_ctor_common(vm, this, args, TypedArrayKind::BigUint64)
}

/// ECMA-262 §23.2.4.2 `TypedArrayCreateFromConstructor(constructor, argumentList [, accessMode])`.
fn typed_array_create(
    vm: &mut Vm,
    ctor: Value,
    args: &[Value],
    write: bool,
) -> Result<u32, Value> {
    let new_ta = vm.construct_value(ctor, args)?;
    let (oid, cur_len) = if write {
        validate_typed_array_write(vm, new_ta)?
    } else {
        validate_typed_array(vm, new_ta)?
    };
    if args.len() == 1 {
        if let Some(min_len) = args[0].as_number() {
            if (cur_len as f64) < min_len {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "Derived TypedArray constructor created an array that is too small",
                ));
            }
        }
    }
    Ok(oid)
}

/// ECMA-262 §23.2.4.3 `TypedArraySpeciesCreate(exemplar, argumentList [, accessMode])`.
fn typed_array_species_create(
    vm: &mut Vm,
    exemplar_oid: u32,
    args: &[Value],
    write: bool,
) -> Result<u32, Value> {
    let exemplar_kind =
        vm.heap.typed_arrays[vm.heap.objects[exemplar_oid as usize].extra as usize].kind;
    let default_ctor =
        get_hidden_global(vm, ta_ctor_global_key(exemplar_kind)).unwrap_or(Value::UNDEFINED);
    let ctor = species_constructor(vm, Value::from_obj_id(exemplar_oid), default_ctor)?;
    let new_oid = typed_array_create(vm, ctor, args, write)?;
    let new_kind = vm.heap.typed_arrays[vm.heap.objects[new_oid as usize].extra as usize].kind;
    if new_kind.is_bigint() != exemplar_kind.is_bigint() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Species constructor returned TypedArray with incompatible content type",
        ));
    }
    Ok(new_oid)
}

/// Static `%TypedArray%.from(source, mapfn?, thisArg?)`.
fn ta_static_from(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_constructor(vm, this) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.from receiver is not a constructor",
        ));
    }
    let source = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mapfn = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let mapping = !mapfn.is_undefined();
    if mapping && !is_callable(vm, mapfn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.from mapfn is not a function",
        ));
    }

    let using_iter = get_sym_prop(vm, source, SYM_ITERATOR)?;
    if !using_iter.is_nullish() {
        let items = collect_from_iter_method(vm, source, using_iter)?;
        let len = items.len();
        let target_oid = typed_array_create(vm, this, &[Value::from_number(len as f64)], true)?;
        let target_val = Value::from_obj_id(target_oid);
        for (k, v) in items.into_iter().enumerate() {
            let mapped = if mapping {
                vm.call_value(mapfn, this_arg, &[v, Value::from_number(k as f64)])?
            } else {
                v
            };
            vm.set_elem(target_val, Value::from_number(k as f64), mapped)?;
        }
        return Ok(target_val);
    }

    if source.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let len_val = get_prop_str(vm, source, "length")?;
    let len = to_length_u64(vm, len_val)?;
    let target_oid = typed_array_create(vm, this, &[Value::from_number(len as f64)], true)?;
    let target_val = Value::from_obj_id(target_oid);
    for k in 0..len as usize {
        let v = vm.get_elem(source, Value::from_number(k as f64))?;
        let mapped = if mapping {
            vm.call_value(mapfn, this_arg, &[v, Value::from_number(k as f64)])?
        } else {
            v
        };
        vm.set_elem(target_val, Value::from_number(k as f64), mapped)?;
    }
    Ok(target_val)
}

/// Static `%TypedArray%.of(...items)`.
fn ta_static_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !is_constructor(vm, this) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.of receiver is not a constructor",
        ));
    }
    let len = args.len();
    let target_oid = typed_array_create(vm, this, &[Value::from_number(len as f64)], true)?;
    let target_val = Value::from_obj_id(target_oid);
    for (k, &v) in args.iter().enumerate() {
        vm.set_elem(target_val, Value::from_number(k as f64), v)?;
    }
    Ok(target_val)
}

// ============================================================================
// %TypedArray%.prototype Getters & Methods
// ============================================================================

fn ta_get_buffer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_typed_array(vm, this)?;
    let buf_oid = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].buffer_oid;
    Ok(Value::from_obj_id(buf_oid))
}

fn ta_get_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_typed_array(vm, this)?;
    Ok(Value::from_number(typed_array_byte_length(vm, oid) as f64))
}

fn ta_get_byte_offset(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_typed_array(vm, this)?;
    if is_typed_array_out_of_bounds(vm, oid) {
        return Ok(Value::from_int(0));
    }
    let bo = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].byte_offset;
    Ok(Value::from_number(bo as f64))
}

fn ta_get_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_typed_array(vm, this)?;
    Ok(Value::from_number(typed_array_length(vm, oid) as f64))
}

fn ta_get_to_string_tag(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::TypedArray {
        return Ok(Value::UNDEFINED);
    }
    let name = vm.heap.typed_arrays[obj.extra as usize].kind.name();
    Ok(Value::from_str_id(vm.heap.alloc_str(name)))
}

fn ta_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let rel = to_int_or_inf(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let k = if rel >= 0.0 {
        rel
    } else {
        (len as f64) + rel
    };
    if k < 0.0 || k >= len as f64 || !k.is_finite() {
        return Ok(Value::UNDEFINED);
    }
    Ok(read_ta_elem_safe(vm, oid, k as usize))
}

fn ta_copy_within(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array_write(vm, this)?;
    let target_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let start_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let to = to_relative_index(vm, target_arg, len)?;
    let from = to_relative_index(vm, start_arg, len)?;
    let final_idx = if end_arg.is_undefined() {
        len
    } else {
        to_relative_index(vm, end_arg, len)?
    };
    let mut count = final_idx.saturating_sub(from).min(len.saturating_sub(to));

    if count > 0 {
        if is_typed_array_out_of_bounds(vm, oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "TypedArray buffer became detached or out of bounds",
            ));
        }
        let cur_len = typed_array_length(vm, oid);
        count = count
            .min(cur_len.saturating_sub(from))
            .min(cur_len.saturating_sub(to));
        if count > 0 {
            let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
            let es = ta.kind.element_size();
            let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
            let src_start = ta.byte_offset + from * es;
            let src_end = src_start + count * es;
            let dst_start = ta.byte_offset + to * es;
            vm.heap.array_buffers[buf_extra]
                .data
                .copy_within(src_start..src_end, dst_start);
        }
    }
    Ok(this)
}

fn ta_fill(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array_write(vm, this)?;
    let kind = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].kind;
    let val_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let start_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let conv = convert_value_for_kind(vm, kind, val_arg)?;
    let start = to_relative_index(vm, start_arg, len)?;
    let mut end = if end_arg.is_undefined() {
        len
    } else {
        to_relative_index(vm, end_arg, len)?
    };

    if is_typed_array_out_of_bounds(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray buffer became detached or out of bounds",
        ));
    }
    let cur_len = typed_array_length(vm, oid);
    end = end.min(cur_len);
    for i in start..end {
        write_ta_elem_converted(vm, oid, i, &conv);
    }
    Ok(this)
}

fn ta_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target_oid = require_typed_array(vm, this)?;
    if is_typed_array_immutable(vm, target_oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot mutate a TypedArray backed by an immutable ArrayBuffer",
        ));
    }
    let source = args.first().copied().unwrap_or(Value::UNDEFINED);
    let offset_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let target_offset_f = to_int_or_inf(vm, offset_arg)?;
    if target_offset_f < 0.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Offset is out of bounds",
        ));
    }

    // Check if source is a TypedArray
    let src_is_ta = source
        .as_obj_id()
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::TypedArray);

    if src_is_ta {
        let src_oid = source.as_obj_id().unwrap();
        if is_typed_array_out_of_bounds(vm, target_oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Target TypedArray is detached or out of bounds",
            ));
        }
        if is_typed_array_out_of_bounds(vm, src_oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Source TypedArray is detached or out of bounds",
            ));
        }
        let target_len = typed_array_length(vm, target_oid);
        let src_len = typed_array_length(vm, src_oid);
        if target_offset_f.is_infinite()
            || (target_offset_f as u128) + (src_len as u128) > (target_len as u128)
        {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Source is too large",
            ));
        }
        let target_offset = target_offset_f as usize;
        let dst_ta = vm.heap.typed_arrays[vm.heap.objects[target_oid as usize].extra as usize];
        let src_ta = vm.heap.typed_arrays[vm.heap.objects[src_oid as usize].extra as usize];
        if dst_ta.kind.is_bigint() != src_ta.kind.is_bigint() {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "Cannot mix BigInt and other types in TypedArray.prototype.set",
            ));
        }
        if src_len == 0 {
            return Ok(Value::UNDEFINED);
        }

        let dst_es = dst_ta.kind.element_size();
        let src_es = src_ta.kind.element_size();
        let same_buf = dst_ta.buffer_oid == src_ta.buffer_oid;

        if dst_ta.kind == src_ta.kind {
            let byte_count = src_len * dst_es;
            let dst_start = dst_ta.byte_offset + target_offset * dst_es;
            let src_start = src_ta.byte_offset;
            if same_buf {
                let buf_extra = vm.heap.objects[dst_ta.buffer_oid as usize].extra as usize;
                vm.heap.array_buffers[buf_extra]
                    .data
                    .copy_within(src_start..src_start + byte_count, dst_start);
            } else {
                let src_buf_extra = vm.heap.objects[src_ta.buffer_oid as usize].extra as usize;
                let dst_buf_extra = vm.heap.objects[dst_ta.buffer_oid as usize].extra as usize;
                let tmp =
                    vm.heap.array_buffers[src_buf_extra].data[src_start..src_start + byte_count]
                        .to_vec();
                vm.heap.array_buffers[dst_buf_extra].data[dst_start..dst_start + byte_count]
                    .copy_from_slice(&tmp);
            }
            return Ok(Value::UNDEFINED);
        }

        // Different element types: snapshot source values first if buffers overlap!
        if same_buf {
            let src_buf_extra = vm.heap.objects[src_ta.buffer_oid as usize].extra as usize;
            let src_slice = vm.heap.array_buffers[src_buf_extra].data
                [src_ta.byte_offset..src_ta.byte_offset + src_len * src_es]
                .to_vec();
            for i in 0..src_len {
                let v = decode_elem_from_slice(vm, src_ta.kind, &src_slice[i * src_es..(i + 1) * src_es]);
                write_ta_elem_js(vm, target_oid, target_offset + i, v)?;
            }
        } else {
            for i in 0..src_len {
                let v = read_ta_elem_unchecked(vm, src_oid, i);
                write_ta_elem_js(vm, target_oid, target_offset + i, v)?;
            }
        }
        return Ok(Value::UNDEFINED);
    }

    // SetTypedArrayFromArrayLike
    if is_typed_array_out_of_bounds(vm, target_oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Target TypedArray is detached or out of bounds",
        ));
    }
    let target_len = typed_array_length(vm, target_oid);
    if source.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot convert undefined or null to object",
        ));
    }
    let src_len_val = get_prop_str(vm, source, "length")?;
    let src_len = to_length_u64(vm, src_len_val)?;
    if target_offset_f.is_infinite()
        || (target_offset_f as u128) + (src_len as u128) > (target_len as u128)
    {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Source is too large",
        ));
    }
    let target_offset = target_offset_f as usize;
    let dst_kind = vm.heap.typed_arrays[vm.heap.objects[target_oid as usize].extra as usize].kind;
    for k in 0..src_len as usize {
        let v = vm.get_elem(source, Value::from_number(k as f64))?;
        let conv = convert_value_for_kind(vm, dst_kind, v)?;
        let idx = target_offset + k;
        write_ta_elem_converted(vm, target_oid, idx, &conv);
    }
    Ok(Value::UNDEFINED)
}

fn decode_elem_from_slice(vm: &mut Vm, kind: TypedArrayKind, bytes: &[u8]) -> Value {
    match kind {
        TypedArrayKind::Int8 => Value::from_int(bytes[0] as i8 as i32),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => Value::from_int(bytes[0] as i32),
        TypedArrayKind::Int16 => Value::from_int(i16::from_ne_bytes([bytes[0], bytes[1]]) as i32),
        TypedArrayKind::Uint16 => Value::from_int(u16::from_ne_bytes([bytes[0], bytes[1]]) as i32),
        TypedArrayKind::Int32 => {
            Value::from_int(i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        TypedArrayKind::Uint32 => {
            Value::from_number(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f64)
        }
        TypedArrayKind::Float16 => Value::from_number(f16_to_f64(u16::from_ne_bytes([
            bytes[0], bytes[1],
        ]))),
        TypedArrayKind::Float32 => Value::from_number(f32::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ]) as f64),
        TypedArrayKind::Float64 => Value::from_number(f64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
        TypedArrayKind::BigInt64 => {
            let v = i64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_i64(v)))
        }
        TypedArrayKind::BigUint64 => {
            let v = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_u64(v)))
        }
    }
}

fn ta_subarray(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let oid = require_typed_array(vm, this)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let src_len = if is_typed_array_out_of_bounds(vm, oid) {
        0
    } else {
        typed_array_length(vm, oid)
    };
    let begin_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let begin_idx = to_relative_index(vm, begin_arg, src_len)?;
    let end_idx = if end_arg.is_undefined() {
        src_len
    } else {
        to_relative_index(vm, end_arg, src_len)?
    };
    let begin_byte_offset = ta.byte_offset + begin_idx * ta.kind.element_size();
    let buf_val = Value::from_obj_id(ta.buffer_oid);

    let ctor_args: Vec<Value> = if ta.byte_length.is_none() && end_arg.is_undefined() {
        vec![buf_val, Value::from_number(begin_byte_offset as f64)]
    } else {
        let new_len = end_idx.saturating_sub(begin_idx);
        vec![
            buf_val,
            Value::from_number(begin_byte_offset as f64),
            Value::from_number(new_len as f64),
        ]
    };

    let new_oid = typed_array_species_create(vm, oid, &ctor_args, false)?;
    Ok(Value::from_obj_id(new_oid))
}

fn ta_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let start_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let end_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let k = to_relative_index(vm, start_arg, len)?;
    let final_idx = if end_arg.is_undefined() {
        len
    } else {
        to_relative_index(vm, end_arg, len)?
    };
    let count = final_idx.saturating_sub(k);
    let dst_oid = typed_array_species_create(vm, oid, &[Value::from_number(count as f64)], true)?;

    if count > 0 {
        if is_typed_array_out_of_bounds(vm, oid) {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "TypedArray became detached or out of bounds during slice",
            ));
        }
        let cur_src_len = typed_array_length(vm, oid);
        let actual_count = count.min(cur_src_len.saturating_sub(k));
        let src_ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
        let dst_ta = vm.heap.typed_arrays[vm.heap.objects[dst_oid as usize].extra as usize];
        if src_ta.kind == dst_ta.kind && src_ta.buffer_oid != dst_ta.buffer_oid && actual_count > 0
        {
            let es = src_ta.kind.element_size();
            let src_buf_extra = vm.heap.objects[src_ta.buffer_oid as usize].extra as usize;
            let dst_buf_extra = vm.heap.objects[dst_ta.buffer_oid as usize].extra as usize;
            let bytes = actual_count * es;
            let src_start = src_ta.byte_offset + k * es;
            let dst_start = dst_ta.byte_offset;
            let tmp = vm.heap.array_buffers[src_buf_extra].data[src_start..src_start + bytes]
                .to_vec();
            let dst_data = &mut vm.heap.array_buffers[dst_buf_extra].data;
            let copy_n = bytes.min(dst_data.len().saturating_sub(dst_start));
            dst_data[dst_start..dst_start + copy_n].copy_from_slice(&tmp[..copy_n]);
        } else {
            for i in 0..actual_count {
                let v = read_ta_elem_safe(vm, oid, k + i);
                write_ta_elem_js(vm, dst_oid, i, v)?;
            }
        }
    }
    Ok(Value::from_obj_id(dst_oid))
}

fn ta_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    if len == 0 {
        return Ok(Value::from_int(-1));
    }
    let search = args.first().copied().unwrap_or(Value::UNDEFINED);
    let n = if let Some(&fi) = args.get(1) {
        to_int_or_inf(vm, fi)?
    } else {
        0.0
    };
    if n == f64::INFINITY || n >= len as f64 {
        return Ok(Value::from_int(-1));
    }
    let start = if n == f64::NEG_INFINITY {
        0
    } else if n >= 0.0 {
        n as usize
    } else {
        ((len as f64) + n).max(0.0) as usize
    };
    for k in start..len {
        if !is_typed_array_out_of_bounds(vm, oid) && k < typed_array_length(vm, oid) {
            let elem = read_ta_elem_unchecked(vm, oid, k);
            if vm.strict_eq(elem, search) {
                return Ok(Value::from_number(k as f64));
            }
        }
    }
    Ok(Value::from_int(-1))
}

fn ta_last_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    if len == 0 {
        return Ok(Value::from_int(-1));
    }
    let search = args.first().copied().unwrap_or(Value::UNDEFINED);
    let n = if args.len() > 1 {
        to_int_or_inf(vm, args[1])?
    } else {
        (len - 1) as f64
    };
    if n == f64::NEG_INFINITY {
        return Ok(Value::from_int(-1));
    }
    let k_f = if n >= 0.0 {
        n.min((len - 1) as f64)
    } else {
        (len as f64) + n
    };
    if k_f < 0.0 {
        return Ok(Value::from_int(-1));
    }
    for k in (0..=k_f as usize).rev() {
        if !is_typed_array_out_of_bounds(vm, oid) && k < typed_array_length(vm, oid) {
            let elem = read_ta_elem_unchecked(vm, oid, k);
            if vm.strict_eq(elem, search) {
                return Ok(Value::from_number(k as f64));
            }
        }
    }
    Ok(Value::from_int(-1))
}

fn ta_includes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    if len == 0 {
        return Ok(Value::FALSE);
    }
    let search = args.first().copied().unwrap_or(Value::UNDEFINED);
    let n = if let Some(&fi) = args.get(1) {
        to_int_or_inf(vm, fi)?
    } else {
        0.0
    };
    if n == f64::INFINITY {
        return Ok(Value::FALSE);
    }
    let start = if n == f64::NEG_INFINITY {
        0
    } else if n >= 0.0 {
        n.min(len as f64) as usize
    } else {
        ((len as f64) + n).max(0.0) as usize
    };
    for k in start..len {
        let elem = read_ta_elem_safe(vm, oid, k);
        if same_value_zero(vm, elem, search) {
            return Ok(Value::TRUE);
        }
    }
    Ok(Value::FALSE)
}

fn ta_join(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let sep = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => ",".to_owned(),
    };
    if len > 0 {
        let min_bytes = len
            .saturating_sub(1)
            .saturating_mul(sep.len())
            .saturating_add(len);
        if vm.heap.max_string_bytes != 0 && min_bytes > vm.heap.max_string_bytes {
            return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
        }
        vm.ensure_heap_budget_or_oom(min_bytes)?;
    }
    let mut out = String::new();
    for k in 0..len {
        if k > 0 {
            out.push_str(&sep);
        }
        let elem = read_ta_elem_safe(vm, oid, k);
        if !elem.is_undefined() {
            out.push_str(&vm.val_to_rust_string(elem));
        }
        if (k & 255) == 255 {
            if vm.heap.max_string_bytes != 0 && out.len() > vm.heap.max_string_bytes {
                return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
            }
            vm.ensure_heap_budget_or_oom(out.capacity())?;
        }
    }
    if vm.heap.max_string_bytes != 0 && out.len() > vm.heap.max_string_bytes {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    vm.ensure_heap_budget_or_oom(out.capacity())?;
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn ta_to_locale_string(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let mut out = String::new();
    for k in 0..len {
        if k > 0 {
            out.push(',');
        }
        let elem = read_ta_elem_safe(vm, oid, k);
        if !elem.is_undefined() {
            let m = get_prop_str(vm, elem, "toLocaleString")?;
            if !is_callable(vm, m) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "toLocaleString is not a function",
                ));
            }
            let s = vm.call_value(m, elem, args)?;
            out.push_str(&to_string_checked(vm, s)?);
        }
        if (k & 255) == 255 {
            if vm.heap.max_string_bytes != 0 && out.len() > vm.heap.max_string_bytes {
                return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
            }
            vm.ensure_heap_budget_or_oom(out.capacity())?;
        }
    }
    if vm.heap.max_string_bytes != 0 && out.len() > vm.heap.max_string_bytes {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    vm.ensure_heap_budget_or_oom(out.capacity())?;
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn ta_reverse(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array_write(vm, this)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let es = ta.kind.element_size();
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let data = &mut vm.heap.array_buffers[buf_extra].data;
    let half = len / 2;
    for i in 0..half {
        let lo = ta.byte_offset + i * es;
        let hi = ta.byte_offset + (len - 1 - i) * es;
        for b in 0..es {
            data.swap(lo + b, hi + b);
        }
    }
    Ok(this)
}

fn ta_to_reversed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let dst_oid = alloc_fresh_ta_of_kind(vm, ta.kind, len)?;
    let es = ta.kind.element_size();
    let src_buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let dst_ta = vm.heap.typed_arrays[vm.heap.objects[dst_oid as usize].extra as usize];
    let dst_buf_extra = vm.heap.objects[dst_ta.buffer_oid as usize].extra as usize;
    if src_buf_extra < dst_buf_extra {
        let (left, right) = vm.heap.array_buffers.split_at_mut(dst_buf_extra);
        let src_data = &left[src_buf_extra].data[ta.byte_offset..ta.byte_offset + len * es];
        let dst_data = &mut right[0].data;
        for i in 0..len {
            let src_pos = (len - 1 - i) * es;
            let dst_pos = i * es;
            dst_data[dst_pos..dst_pos + es].copy_from_slice(&src_data[src_pos..src_pos + es]);
        }
    } else if dst_buf_extra < src_buf_extra {
        let (left, right) = vm.heap.array_buffers.split_at_mut(src_buf_extra);
        let dst_data = &mut left[dst_buf_extra].data;
        let src_data = &right[0].data[ta.byte_offset..ta.byte_offset + len * es];
        for i in 0..len {
            let src_pos = (len - 1 - i) * es;
            let dst_pos = i * es;
            dst_data[dst_pos..dst_pos + es].copy_from_slice(&src_data[src_pos..src_pos + es]);
        }
    } else {
        let src_copy = vm.heap.array_buffers[src_buf_extra].data
            [ta.byte_offset..ta.byte_offset + len * es]
            .to_vec();
        let dst_data = &mut vm.heap.array_buffers[dst_buf_extra].data;
        for i in 0..len {
            let src_pos = (len - 1 - i) * es;
            let dst_pos = i * es;
            dst_data[dst_pos..dst_pos + es].copy_from_slice(&src_copy[src_pos..src_pos + es]);
        }
    }
    Ok(Value::from_obj_id(dst_oid))
}

fn compare_ta_default(vm: &Vm, a: Value, b: Value) -> Ordering {
    if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
        let va = &vm.heap.bigints[ba as usize];
        let vb = &vm.heap.bigints[bb as usize];
        return cmp_bigint_val(va, vb);
    }
    let fa = a.as_number().unwrap_or(f64::NAN);
    let fb = b.as_number().unwrap_or(f64::NAN);
    if fa.is_nan() && fb.is_nan() {
        return Ordering::Equal;
    }
    if fa.is_nan() {
        return Ordering::Greater;
    }
    if fb.is_nan() {
        return Ordering::Less;
    }
    if fa < fb {
        return Ordering::Less;
    }
    if fa > fb {
        return Ordering::Greater;
    }
    if fa == 0.0 && fb == 0.0 {
        let na = fa.is_sign_negative();
        let nb = fb.is_sign_negative();
        if na && !nb {
            return Ordering::Less;
        }
        if !na && nb {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

fn cmp_bigint_val(a: &BigIntVal, b: &BigIntVal) -> Ordering {
    if a.neg != b.neg {
        return if a.neg {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let mag_ord = a.limbs.len().cmp(&b.limbs.len()).then_with(|| {
        for (&la, &lb) in a.limbs.iter().rev().zip(b.limbs.iter().rev()) {
            let c = la.cmp(&lb);
            if c != Ordering::Equal {
                return c;
            }
        }
        Ordering::Equal
    });
    if a.neg {
        mag_ord.reverse()
    } else {
        mag_ord
    }
}

/// Stable merge sort supporting fallible JS comparator `comparefn`.
fn merge_sort_values(
    vm: &mut Vm,
    items: &mut [Value],
    comparefn: Value,
) -> Result<(), Value> {
    let n = items.len();
    if n <= 1 {
        return Ok(());
    }
    let mut scratch = vec![Value::UNDEFINED; n];
    merge_sort_rec(vm, items, &mut scratch, comparefn)
}

fn merge_sort_rec(
    vm: &mut Vm,
    slice: &mut [Value],
    scratch: &mut [Value],
    comparefn: Value,
) -> Result<(), Value> {
    let n = slice.len();
    if n <= 1 {
        return Ok(());
    }
    let mid = n / 2;
    merge_sort_rec(vm, &mut slice[..mid], &mut scratch[..mid], comparefn)?;
    merge_sort_rec(vm, &mut slice[mid..], &mut scratch[mid..], comparefn)?;

    let mut i = 0;
    let mut j = mid;
    let mut k = 0;
    while i < mid && j < n {
        let res = vm.call_value(comparefn, Value::UNDEFINED, &[slice[i], slice[j]])?;
        let cmp_num = to_number_checked(vm, res)?;
        if cmp_num > 0.0 {
            scratch[k] = slice[j];
            j += 1;
        } else {
            // `<= 0` or `NaN` preserves original order (stability!)
            scratch[k] = slice[i];
            i += 1;
        }
        k += 1;
    }
    while i < mid {
        scratch[k] = slice[i];
        i += 1;
        k += 1;
    }
    while j < n {
        scratch[k] = slice[j];
        j += 1;
        k += 1;
    }
    slice.copy_from_slice(&scratch[..n]);
    Ok(())
}

fn ta_sort_elements(
    vm: &mut Vm,
    oid: u32,
    len: usize,
    comparefn: Value,
) -> Result<Vec<Value>, Value> {
    let mult = if comparefn.is_undefined() { 1 } else { 2 };
    vm.ensure_heap_budget_or_oom(len.saturating_mul(std::mem::size_of::<Value>() * mult))?;
    let mut items = Vec::with_capacity(len);
    for i in 0..len {
        items.push(read_ta_elem_unchecked(vm, oid, i));
    }
    if comparefn.is_undefined() {
        items.sort_by(|&a, &b| compare_ta_default(vm, a, b));
    } else {
        merge_sort_values(vm, &mut items, comparefn)?;
    }
    Ok(items)
}

fn ta_sort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let comparefn = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !comparefn.is_undefined() && !is_callable(vm, comparefn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.sort comparator must be a function or undefined",
        ));
    }
    let (oid, len) = validate_typed_array_write(vm, this)?;
    let sorted = ta_sort_elements(vm, oid, len, comparefn)?;
    if !is_typed_array_out_of_bounds(vm, oid) {
        let cur_len = typed_array_length(vm, oid);
        let write_n = sorted.len().min(cur_len);
        for (i, v) in sorted.into_iter().take(write_n).enumerate() {
            write_ta_elem_js(vm, oid, i, v)?;
        }
    }
    Ok(this)
}

fn ta_to_sorted(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let comparefn = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !comparefn.is_undefined() && !is_callable(vm, comparefn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.toSorted comparator must be a function or undefined",
        ));
    }
    let (oid, len) = validate_typed_array(vm, this)?;
    let kind = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].kind;
    let sorted = ta_sort_elements(vm, oid, len, comparefn)?;
    let dst_oid = alloc_fresh_ta_of_kind(vm, kind, len)?;
    for (i, v) in sorted.into_iter().enumerate() {
        write_ta_elem_js(vm, dst_oid, i, v)?;
    }
    Ok(Value::from_obj_id(dst_oid))
}

fn ta_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let kind = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].kind;
    let index_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let value_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);

    let rel = to_int_or_inf(vm, index_arg)?;
    let actual_f = if rel >= 0.0 {
        rel
    } else {
        (len as f64) + rel
    };
    let actual_f = if actual_f == 0.0 { 0.0 } else { actual_f };
    // ES2023 §23.2.3.36: Convert value BEFORE bounds check!
    let conv = convert_value_for_kind(vm, kind, value_arg)?;
    let Some(actual) = is_valid_integer_index(vm, oid, actual_f) else {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Invalid index in TypedArray.prototype.with",
        ));
    };
    let dst_oid = alloc_fresh_ta_of_kind(vm, kind, len)?;
    for i in 0..len {
        if i == actual {
            write_ta_elem_converted(vm, dst_oid, i, &conv);
        } else {
            let v = read_ta_elem_safe(vm, oid, i);
            write_ta_elem_js(vm, dst_oid, i, v)?;
        }
    }
    Ok(Value::from_obj_id(dst_oid))
}

fn ta_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.forEach callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
    }
    Ok(Value::UNDEFINED)
}

fn ta_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.map callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let dst_oid = typed_array_species_create(vm, oid, &[Value::from_number(len as f64)], true)?;
    let dst_val = Value::from_obj_id(dst_oid);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let mapped = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        vm.set_elem(dst_val, Value::from_number(k as f64), mapped)?;
    }
    Ok(dst_val)
}

fn ta_filter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.filter callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let mut kept = Vec::new();
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            kept.push(v);
        }
    }
    let dst_oid =
        typed_array_species_create(vm, oid, &[Value::from_number(kept.len() as f64)], true)?;
    let dst_val = Value::from_obj_id(dst_oid);
    for (i, v) in kept.into_iter().enumerate() {
        vm.set_elem(dst_val, Value::from_number(i as f64), v)?;
    }
    Ok(dst_val)
}

fn ta_reduce(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.reduce callback is not a function",
        ));
    }
    if len == 0 && args.len() < 2 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Reduce of empty TypedArray with no initial value",
        ));
    }
    let (mut acc, start) = if args.len() >= 2 {
        (args[1], 0)
    } else {
        (read_ta_elem_safe(vm, oid, 0), 1)
    };
    for k in start..len {
        let v = read_ta_elem_safe(vm, oid, k);
        acc = vm.call_value(
            cb,
            Value::UNDEFINED,
            &[acc, v, Value::from_number(k as f64), this],
        )?;
    }
    Ok(acc)
}

fn ta_reduce_right(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.reduceRight callback is not a function",
        ));
    }
    if len == 0 && args.len() < 2 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Reduce of empty TypedArray with no initial value",
        ));
    }
    let (mut acc, end) = if args.len() >= 2 {
        (args[1], len)
    } else {
        (read_ta_elem_safe(vm, oid, len - 1), len - 1)
    };
    for k in (0..end).rev() {
        let v = read_ta_elem_safe(vm, oid, k);
        acc = vm.call_value(
            cb,
            Value::UNDEFINED,
            &[acc, v, Value::from_number(k as f64), this],
        )?;
    }
    Ok(acc)
}

fn ta_every(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.every callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if !vm.is_truthy(res) {
            return Ok(Value::FALSE);
        }
    }
    Ok(Value::TRUE)
}

fn ta_some(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.some callback is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            return Ok(Value::TRUE);
        }
    }
    Ok(Value::FALSE)
}

fn ta_find(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.find predicate is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            return Ok(v);
        }
    }
    Ok(Value::UNDEFINED)
}

fn ta_find_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.findIndex predicate is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in 0..len {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            return Ok(Value::from_number(k as f64));
        }
    }
    Ok(Value::from_int(-1))
}

fn ta_find_last(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.findLast predicate is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in (0..len).rev() {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            return Ok(v);
        }
    }
    Ok(Value::UNDEFINED)
}

fn ta_find_last_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = validate_typed_array(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TypedArray.prototype.findLastIndex predicate is not a function",
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    for k in (0..len).rev() {
        let v = read_ta_elem_safe(vm, oid, k);
        let res = vm.call_value(cb, this_arg, &[v, Value::from_number(k as f64), this])?;
        if vm.is_truthy(res) {
            return Ok(Value::from_number(k as f64));
        }
    }
    Ok(Value::from_int(-1))
}

// ============================================================================
// TypedArray Iterators (sharing %ArrayIteratorPrototype% with live OOB checks)
// ============================================================================

fn alloc_ta_iterator(vm: &mut Vm, ta_oid: u32, mode: i32) -> Value {
    let arr_iter_proto = get_hidden_global(vm, "\x01arr_iter_proto")
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.iterator_proto);
    let shape = vm.heap.shapes.root_for_proto(arr_iter_proto);
    // Use `ObjKind::Plain` so `vm.iter_next` delegates through `%ArrayIteratorPrototype%.next`
    let iter_oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let k_target = vm.interner.intern(PROP_TA_ITER_TARGET);
    let k_mode = vm.interner.intern(PROP_TA_ITER_MODE);
    let k_idx = vm.interner.intern(PROP_TA_ITER_IDX);
    let k_done = vm.interner.intern(PROP_TA_ITER_DONE);
    vm.heap
        .set_own_prop(iter_oid, k_target, Value::from_obj_id(ta_oid));
    vm.heap
        .set_own_prop(iter_oid, k_mode, Value::from_int(mode));
    vm.heap.set_own_prop(iter_oid, k_idx, Value::from_int(0));
    vm.heap.set_own_prop(iter_oid, k_done, Value::FALSE);
    Value::from_obj_id(iter_oid)
}

fn ta_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = validate_typed_array(vm, this)?;
    Ok(alloc_ta_iterator(vm, oid, TA_ITER_KEYS))
}

fn ta_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = validate_typed_array(vm, this)?;
    Ok(alloc_ta_iterator(vm, oid, TA_ITER_VALUES))
}

fn ta_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = validate_typed_array(vm, this)?;
    Ok(alloc_ta_iterator(vm, oid, TA_ITER_ENTRIES))
}

/// Dispatcher installed on `%ArrayIteratorPrototype%.next` handling TypedArray iterators first
/// and falling back to the original Array iterator `next`.
fn arr_or_ta_iterator_next(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = this.as_obj_id() {
        let k_target = vm.interner.intern(PROP_TA_ITER_TARGET);
        if let Some(target_val) = vm.heap.get_own_prop(oid, k_target) {
            let k_mode = vm.interner.intern(PROP_TA_ITER_MODE);
            let k_idx = vm.interner.intern(PROP_TA_ITER_IDX);
            let k_done = vm.interner.intern(PROP_TA_ITER_DONE);
            let done = vm.heap.get_own_prop(oid, k_done) == Some(Value::TRUE);
            if done {
                return Ok(make_iter_result(vm, Value::UNDEFINED, true));
            }
            let ta_oid = target_val.as_obj_id().unwrap();
            if is_typed_array_out_of_bounds(vm, ta_oid) {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "TypedArray buffer was detached or resized out of bounds during iteration",
                ));
            }
            let len = typed_array_length(vm, ta_oid);
            let idx = vm
                .heap
                .get_own_prop(oid, k_idx)
                .and_then(Value::as_number)
                .unwrap_or(0.0) as usize;
            if idx >= len {
                vm.heap.set_own_prop(oid, k_done, Value::TRUE);
                return Ok(make_iter_result(vm, Value::UNDEFINED, true));
            }
            vm.heap
                .set_own_prop(oid, k_idx, Value::from_number((idx + 1) as f64));
            let mode = vm
                .heap
                .get_own_prop(oid, k_mode)
                .and_then(Value::as_int)
                .unwrap_or(TA_ITER_VALUES);
            let val = match mode {
                TA_ITER_KEYS => Value::from_number(idx as f64),
                TA_ITER_VALUES => read_ta_elem_unchecked(vm, ta_oid, idx),
                _ => {
                    let elem = read_ta_elem_unchecked(vm, ta_oid, idx);
                    let pair = vm
                        .heap
                        .alloc_array(vec![Value::from_number(idx as f64), elem]);
                    Value::from_obj_id(pair)
                }
            };
            return Ok(make_iter_result(vm, val, false));
        }
    }
    if let Some(orig) = get_hidden_global(vm, GLOBAL_ORIG_ARR_ITER_NEXT) {
        return vm.call_value(orig, this, args);
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Method Array Iterator.prototype.next called on incompatible receiver",
    ))
}

// ============================================================================
// ES2025 Uint8Array Hex & Base64 Methods
// ============================================================================

fn require_uint8_array(vm: &mut Vm, val: Value) -> Result<(u32, usize), Value> {
    let (oid, len) = validate_typed_array(vm, val)?;
    let kind = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].kind;
    if kind != TypedArrayKind::Uint8 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Method requires a Uint8Array receiver",
        ));
    }
    Ok((oid, len))
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn uint8_to_hex(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = require_uint8_array(vm, this)?;
    let out_len = len.saturating_mul(2);
    if vm.heap.max_string_bytes != 0 && out_len > vm.heap.max_string_bytes {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    vm.ensure_heap_budget_or_oom(out_len)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let slice = &vm.heap.array_buffers[buf_extra].data[ta.byte_offset..ta.byte_offset + len];
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(out_len);
    for &b in slice {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn uint8_from_hex(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(sid) = s_arg.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array.fromHex argument must be a string",
        ));
    };
    let raw_len = vm.heap.str_ref(sid).len();
    if raw_len % 2 != 0 {
        return Err(throw_error_kind(
            vm,
            "SyntaxError",
            "Hex string must have an even number of characters",
        ));
    }
    vm.ensure_heap_budget_or_oom(raw_len / 2)?;
    let raw = vm.heap.str_ref(sid).as_bytes();
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        let Some(hi) = hex_nibble(chunk[0]) else {
            return Err(throw_error_kind(vm, "SyntaxError", "Invalid hex character"));
        };
        let Some(lo) = hex_nibble(chunk[1]) else {
            return Err(throw_error_kind(vm, "SyntaxError", "Invalid hex character"));
        };
        bytes.push((hi << 4) | lo);
    }
    let n = bytes.len();
    let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    let ta_oid = vm.heap.alloc_typed_array(TypedArrayData {
        kind: TypedArrayKind::Uint8,
        buffer_oid: buf_oid,
        byte_offset: 0,
        byte_length: Some(n),
    });
    Ok(Value::from_obj_id(ta_oid))
}

fn uint8_set_from_hex(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, len) = require_uint8_array(vm, this)?;
    if is_typed_array_immutable(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot mutate a Uint8Array backed by an immutable ArrayBuffer",
        ));
    }
    let s_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(sid) = s_arg.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array.prototype.setFromHex argument must be a string",
        ));
    };
    let raw = vm.heap.str_ref(sid).as_bytes().to_vec();
    if raw.len() % 2 != 0 {
        return Err(throw_error_kind(
            vm,
            "SyntaxError",
            "Hex string must have an even number of characters",
        ));
    }
    let max_write = len.min(raw.len() / 2);
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let mut written = 0usize;
    for i in 0..max_write {
        let Some(hi) = hex_nibble(raw[i * 2]) else {
            return Err(throw_error_kind(vm, "SyntaxError", "Invalid hex character"));
        };
        let Some(lo) = hex_nibble(raw[i * 2 + 1]) else {
            return Err(throw_error_kind(vm, "SyntaxError", "Invalid hex character"));
        };
        vm.heap.array_buffers[buf_extra].data[ta.byte_offset + written] = (hi << 4) | lo;
        written += 1;
    }
    let res = vm.heap.alloc_plain_obj();
    let k_read = vm.interner.intern("read");
    let k_written = vm.interner.intern("written");
    vm.heap
        .set_own_prop(res, k_read, Value::from_number((written * 2) as f64));
    vm.heap
        .set_own_prop(res, k_written, Value::from_number(written as f64));
    Ok(Value::from_obj_id(res))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base64Alphabet {
    Standard,
    Url,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base64LastChunk {
    Loose,
    Strict,
    StopBeforePartial,
}

fn parse_b64_alphabet(vm: &mut Vm, options: Value) -> Result<Base64Alphabet, Value> {
    if options.is_undefined() {
        return Ok(Base64Alphabet::Standard);
    }
    if !options.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Base64 options must be an object",
        ));
    }
    let alpha = get_prop_str(vm, options, "alphabet")?;
    if alpha.is_undefined() {
        return Ok(Base64Alphabet::Standard);
    }
    let Some(sid) = alpha.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "alphabet option must be 'base64' or 'base64url'",
        ));
    };
    match vm.heap.str_ref(sid) {
        "base64" => Ok(Base64Alphabet::Standard),
        "base64url" => Ok(Base64Alphabet::Url),
        _ => Err(throw_error_kind(
            vm,
            "TypeError",
            "alphabet option must be 'base64' or 'base64url'",
        )),
    }
}

fn parse_b64_last_chunk(vm: &mut Vm, options: Value) -> Result<Base64LastChunk, Value> {
    if options.is_undefined() {
        return Ok(Base64LastChunk::Loose);
    }
    let lch = get_prop_str(vm, options, "lastChunkHandling")?;
    if lch.is_undefined() {
        return Ok(Base64LastChunk::Loose);
    }
    let Some(sid) = lch.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "lastChunkHandling must be 'loose', 'strict', or 'stop-before-partial'",
        ));
    };
    match vm.heap.str_ref(sid) {
        "loose" => Ok(Base64LastChunk::Loose),
        "strict" => Ok(Base64LastChunk::Strict),
        "stop-before-partial" => Ok(Base64LastChunk::StopBeforePartial),
        _ => Err(throw_error_kind(
            vm,
            "TypeError",
            "lastChunkHandling must be 'loose', 'strict', or 'stop-before-partial'",
        )),
    }
}

fn require_uint8_array_unvalidated(vm: &mut Vm, val: Value) -> Result<u32, Value> {
    let oid = require_typed_array(vm, val)?;
    let kind = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize].kind;
    if kind != TypedArrayKind::Uint8 {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Method requires a Uint8Array receiver",
        ));
    }
    Ok(oid)
}

fn uint8_to_base64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    // ES2025 Uint8Array.prototype.toBase64: validate Uint8Array brand first, read options
    // (observable side effects), THEN check for detached / out-of-bounds buffer!
    let oid = require_uint8_array_unvalidated(vm, this)?;
    let opts = args.first().copied().unwrap_or(Value::UNDEFINED);
    let alphabet = parse_b64_alphabet(vm, opts)?;
    let omit_padding = if opts.is_undefined() {
        false
    } else {
        let v = get_prop_str(vm, opts, "omitPadding")?;
        vm.is_truthy(v)
    };
    if is_typed_array_out_of_bounds(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array became detached or out of bounds",
        ));
    }
    let len = typed_array_length(vm, oid);
    let out_len = len.div_ceil(3).saturating_mul(4);
    if vm.heap.max_string_bytes != 0 && out_len > vm.heap.max_string_bytes {
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    vm.ensure_heap_budget_or_oom(out_len)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let slice = &vm.heap.array_buffers[buf_extra].data[ta.byte_offset..ta.byte_offset + len];

    let table: &[u8; 64] = match alphabet {
        Base64Alphabet::Standard => {
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        }
        Base64Alphabet::Url => {
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        }
    };
    let mut out = String::with_capacity(out_len);
    let mut i = 0;
    while i + 3 <= len {
        let n = ((slice[i] as u32) << 16) | ((slice[i + 1] as u32) << 8) | (slice[i + 2] as u32);
        out.push(table[((n >> 18) & 0x3f) as usize] as char);
        out.push(table[((n >> 12) & 0x3f) as usize] as char);
        out.push(table[((n >> 6) & 0x3f) as usize] as char);
        out.push(table[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = len - i;
    if rem == 1 {
        let n = (slice[i] as u32) << 16;
        out.push(table[((n >> 18) & 0x3f) as usize] as char);
        out.push(table[((n >> 12) & 0x3f) as usize] as char);
        if !omit_padding {
            out.push_str("==");
        }
    } else if rem == 2 {
        let n = ((slice[i] as u32) << 16) | ((slice[i + 1] as u32) << 8);
        out.push(table[((n >> 18) & 0x3f) as usize] as char);
        out.push(table[((n >> 12) & 0x3f) as usize] as char);
        out.push(table[((n >> 6) & 0x3f) as usize] as char);
        if !omit_padding {
            out.push('=');
        }
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

#[inline]
fn b64_val(b: u8, alpha: Base64Alphabet) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' if alpha == Base64Alphabet::Standard => Some(62),
        b'/' if alpha == Base64Alphabet::Standard => Some(63),
        b'-' if alpha == Base64Alphabet::Url => Some(62),
        b'_' if alpha == Base64Alphabet::Url => Some(63),
        _ => None,
    }
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | 0x0c | b'\r' | b' ')
}

/// Core ES2025 `FromBase64` decoder returning `(bytes, chars_read, optional_error)`.
/// Always returns any valid bytes decoded prior to an error so `setFromBase64` can write them first.
fn decode_base64_core(
    vm: &mut Vm,
    input: &[u8],
    alpha: Base64Alphabet,
    last_chunk: Base64LastChunk,
    max_len: Option<usize>,
) -> (Vec<u8>, usize, Option<Value>) {
    let max = max_len.unwrap_or(usize::MAX);
    if max == 0 {
        return (Vec::new(), 0, None);
    }
    let mut out = Vec::new();
    let mut chunk = [0u8; 4];
    let mut chunk_len = 0usize;
    let mut chunk_start = 0usize;
    let mut idx = 0usize;
    let mut read = 0usize;

    let skip_ws = |pos: &mut usize| {
        while *pos < input.len() && is_ascii_ws(input[*pos]) {
            *pos += 1;
        }
    };

    loop {
        skip_ws(&mut idx);
        if idx >= input.len() {
            if chunk_len == 0 {
                return (out, input.len(), None);
            }
            if last_chunk == Base64LastChunk::StopBeforePartial {
                return (out, chunk_start, None);
            }
            if last_chunk == Base64LastChunk::Strict || chunk_len == 1 {
                let e = throw_error_kind(vm, "SyntaxError", "Invalid base64 trailing chunk");
                return (out, chunk_start, Some(e));
            }
            let needed = if chunk_len == 2 { 1 } else { 2 };
            if out.len() + needed > max {
                return (out, chunk_start, None);
            }
            if chunk_len == 2 {
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
            } else {
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
                out.push((chunk[1] << 4) | (chunk[2] >> 2));
            }
            return (out, input.len(), None);
        }

        let b = input[idx];
        if b == b'=' {
            if chunk_len < 2 {
                let e = throw_error_kind(vm, "SyntaxError", "Unexpected base64 padding");
                return (out, chunk_start, Some(e));
            }
            idx += 1;
            if chunk_len == 2 {
                skip_ws(&mut idx);
                if idx >= input.len() {
                    if last_chunk == Base64LastChunk::StopBeforePartial {
                        return (out, chunk_start, None);
                    }
                    let e = throw_error_kind(vm, "SyntaxError", "Incomplete base64 padding");
                    return (out, chunk_start, Some(e));
                }
                if input[idx] != b'=' {
                    let e = throw_error_kind(vm, "SyntaxError", "Incomplete base64 padding");
                    return (out, chunk_start, Some(e));
                }
                idx += 1;
            }
            skip_ws(&mut idx);
            if idx < input.len() {
                let e = throw_error_kind(
                    vm,
                    "SyntaxError",
                    "Unexpected trailing characters after base64 padding",
                );
                return (out, chunk_start, Some(e));
            }
            let needed = if chunk_len == 2 { 1 } else { 2 };
            if out.len() + needed > max {
                return (out, chunk_start, None);
            }
            if chunk_len == 2 {
                if last_chunk == Base64LastChunk::Strict && (chunk[1] & 0x0f) != 0 {
                    let e = throw_error_kind(
                        vm,
                        "SyntaxError",
                        "Non-zero padding bits in strict base64",
                    );
                    return (out, chunk_start, Some(e));
                }
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
            } else {
                if last_chunk == Base64LastChunk::Strict && (chunk[2] & 0x03) != 0 {
                    let e = throw_error_kind(
                        vm,
                        "SyntaxError",
                        "Non-zero padding bits in strict base64",
                    );
                    return (out, chunk_start, Some(e));
                }
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
                out.push((chunk[1] << 4) | (chunk[2] >> 2));
            }
            return (out, input.len(), None);
        }

        let Some(v) = b64_val(b, alpha) else {
            let e = throw_error_kind(vm, "SyntaxError", "Invalid character in base64 string");
            return (out, chunk_start, Some(e));
        };
        if chunk_len == 0 {
            if out.len() >= max {
                return (out, read, None);
            }
            chunk_start = read;
        }
        chunk[chunk_len] = v;
        chunk_len += 1;
        idx += 1;
        if chunk_len == 4 {
            if out.len() + 3 > max {
                return (out, chunk_start, None);
            }
            out.push((chunk[0] << 2) | (chunk[1] >> 4));
            out.push((chunk[1] << 4) | (chunk[2] >> 2));
            out.push((chunk[2] << 6) | chunk[3]);
            chunk_len = 0;
            read = idx;
            if out.len() == max {
                return (out, read, None);
            }
        }
    }
}

fn uint8_from_base64(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(sid) = s_arg.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array.fromBase64 argument must be a string",
        ));
    };
    let opts = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let alpha = parse_b64_alphabet(vm, opts)?;
    let last_chunk = parse_b64_last_chunk(vm, opts)?;
    let in_len = vm.heap.str_ref(sid).len();
    vm.ensure_heap_budget_or_oom((in_len / 4).saturating_mul(3))?;
    let input = vm.heap.str_ref(sid).as_bytes().to_vec();
    let (bytes, _, err) = decode_base64_core(vm, &input, alpha, last_chunk, None);
    if let Some(e) = err {
        return Err(e);
    }
    let n = bytes.len();
    let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    let ta_oid = vm.heap.alloc_typed_array(TypedArrayData {
        kind: TypedArrayKind::Uint8,
        buffer_oid: buf_oid,
        byte_offset: 0,
        byte_length: Some(n),
    });
    Ok(Value::from_obj_id(ta_oid))
}

fn uint8_set_from_base64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, _) = require_uint8_array(vm, this)?;
    if is_typed_array_immutable(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot mutate a Uint8Array backed by an immutable ArrayBuffer",
        ));
    }
    let s_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(sid) = s_arg.as_str_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array.prototype.setFromBase64 argument must be a string",
        ));
    };
    let opts = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let alpha = parse_b64_alphabet(vm, opts)?;
    let last_chunk = parse_b64_last_chunk(vm, opts)?;
    if is_typed_array_out_of_bounds(vm, oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Uint8Array became detached or out of bounds",
        ));
    }
    let max_len = typed_array_length(vm, oid);
    let input = vm.heap.str_ref(sid).as_bytes().to_vec();
    let (bytes, read, err) = decode_base64_core(vm, &input, alpha, last_chunk, Some(max_len));
    let ta = vm.heap.typed_arrays[vm.heap.objects[oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let written = bytes.len();
    vm.heap.array_buffers[buf_extra].data[ta.byte_offset..ta.byte_offset + written]
        .copy_from_slice(&bytes);
    if let Some(e) = err {
        return Err(e);
    }
    let res = vm.heap.alloc_plain_obj();
    let k_read = vm.interner.intern("read");
    let k_written = vm.interner.intern("written");
    vm.heap
        .set_own_prop(res, k_read, Value::from_number(read as f64));
    vm.heap
        .set_own_prop(res, k_written, Value::from_number(written as f64));
    Ok(Value::from_obj_id(res))
}

// ============================================================================
// 3. DataView
// ============================================================================

fn require_data_view(vm: &mut Vm, val: Value) -> Result<u32, Value> {
    if let Some(oid) = val.as_obj_id() {
        if vm.heap.objects[oid as usize].kind == ObjKind::DataView {
            return Ok(oid);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Method called on incompatible receiver (not a DataView)",
    ))
}

fn data_view_bounds(vm: &Vm, dv_oid: u32) -> Option<(usize, usize, usize)> {
    let dv = vm.heap.data_views[vm.heap.objects[dv_oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[dv.buffer_oid as usize].extra as usize;
    let buf = &vm.heap.array_buffers[buf_extra];
    if buf.detached {
        return None;
    }
    let buf_len = buf.data.len();
    match dv.byte_length {
        Some(bl) => {
            if dv.byte_offset.checked_add(bl).is_none_or(|end| end > buf_len) {
                None
            } else {
                Some((buf_extra, dv.byte_offset, bl))
            }
        }
        None => {
            if dv.byte_offset > buf_len {
                None
            } else {
                Some((buf_extra, dv.byte_offset, buf_len - dv.byte_offset))
            }
        }
    }
}

fn data_view_ctor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if vm.current_new_target.is_undefined() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Constructor DataView requires 'new'",
        ));
    }
    data_view_ctor_with_proto(vm, this, args, None)
}

pub(crate) fn construct_dv_with_proto(
    vm: &mut Vm,
    args: &[Value],
    mut resolve_proto: impl FnMut(&mut Vm) -> Result<u32, Value>,
) -> Result<Value, Value> {
    data_view_ctor_with_proto(vm, Value::UNDEFINED, args, Some(&mut resolve_proto))
}

fn data_view_ctor_with_proto(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    resolve_proto: Option<&mut dyn FnMut(&mut Vm) -> Result<u32, Value>>,
) -> Result<Value, Value> {
    let buf_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(buf_oid) = buf_arg.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "First argument to DataView constructor must be an ArrayBuffer",
        ));
    };
    if vm.heap.objects[buf_oid as usize].kind != ObjKind::ArrayBuffer {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "First argument to DataView constructor must be an ArrayBuffer",
        ));
    }
    let offset_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let length_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);

    let offset = to_index_u64(vm, offset_arg)?;
    let buf_extra = vm.heap.objects[buf_oid as usize].extra as usize;
    if vm.heap.array_buffers[buf_extra].detached {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot construct DataView from a detached ArrayBuffer",
        ));
    }
    let buf_len = vm.heap.array_buffers[buf_extra].data.len() as u64;
    if offset > buf_len {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Start offset is outside the bounds of the buffer",
        ));
    }
    let view_byte_len = if length_arg.is_undefined() {
        if vm.heap.array_buffers[buf_extra].max_byte_length.is_none() {
            Some((buf_len - offset) as usize)
        } else {
            None // Auto-length tracking resizable/growable buffer!
        }
    } else {
        let vl = to_index_u64(vm, length_arg)?;
        if vm.heap.array_buffers[buf_extra].detached {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "ArrayBuffer was detached during DataView construction",
            ));
        }
        let cur_buf_len = vm.heap.array_buffers[buf_extra].data.len() as u64;
        if offset
            .checked_add(vl)
            .is_none_or(|end| end > cur_buf_len)
        {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Invalid DataView length",
            ));
        }
        Some(vl as usize)
    };

    // ECMA-262 §25.3.2.1 step 10: OrdinaryCreateFromConstructor AFTER validating offset/length,
    // followed by steps 11-15 re-checking detached & bounds!
    let custom_proto = if let Some(f) = resolve_proto {
        let p = f(vm)?;
        if vm.heap.array_buffers[buf_extra].detached {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "ArrayBuffer was detached during DataView construction",
            ));
        }
        let cur_buf_len = vm.heap.array_buffers[buf_extra].data.len() as u64;
        if offset > cur_buf_len {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "Start offset is outside the bounds of the buffer",
            ));
        }
        if let Some(vl) = view_byte_len {
            if offset
                .checked_add(vl as u64)
                .is_none_or(|end| end > cur_buf_len)
            {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "Invalid DataView length",
                ));
            }
        }
        Some(p)
    } else {
        None
    };

    let res = alloc_or_adopt_data_view(
        vm,
        this,
        DataViewData {
            buffer_oid: buf_oid,
            byte_offset: offset as usize,
            byte_length: view_byte_len,
        },
    );
    Ok(apply_custom_proto(vm, res, custom_proto))
}

fn dv_get_buffer(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_data_view(vm, this)?;
    let buf_oid = vm.heap.data_views[vm.heap.objects[oid as usize].extra as usize].buffer_oid;
    Ok(Value::from_obj_id(buf_oid))
}

fn dv_get_byte_length(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_data_view(vm, this)?;
    let Some((_, _, bl)) = data_view_bounds(vm, oid) else {
        // ES2024+ §25.3.4.2: If IsViewOutOfBounds(viewRecord) is true, return +0𝔽.
        return Ok(Value::from_int(0));
    };
    Ok(Value::from_number(bl as f64))
}

fn dv_get_byte_offset(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let oid = require_data_view(vm, this)?;
    let Some((_, bo, _)) = data_view_bounds(vm, oid) else {
        // ES2024+ §25.3.4.3: If IsViewOutOfBounds(viewRecord) is true, return +0𝔽.
        return Ok(Value::from_int(0));
    };
    Ok(Value::from_number(bo as f64))
}

/// ECMA-262 §25.3.1.1 `GetViewValue(view, requestIndex, isLittleEndian, type)`.
fn dv_get_view_value(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    kind: TypedArrayKind,
) -> Result<Value, Value> {
    let oid = require_data_view(vm, this)?;
    let get_index = to_index_u64(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let le = vm.is_truthy(args.get(1).copied().unwrap_or(Value::FALSE));

    let Some((buf_extra, view_offset, view_size)) = data_view_bounds(vm, oid) else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "DataView buffer is detached or out of bounds",
        ));
    };
    let es = kind.element_size() as u64;
    if get_index
        .checked_add(es)
        .is_none_or(|end| end > view_size as u64)
    {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Offset is outside the bounds of the DataView",
        ));
    }
    let off = view_offset + get_index as usize;
    let b = &vm.heap.array_buffers[buf_extra].data[off..off + es as usize];
    let val = match kind {
        TypedArrayKind::Int8 => Value::from_int(b[0] as i8 as i32),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => Value::from_int(b[0] as i32),
        TypedArrayKind::Int16 => {
            let v = if le {
                i16::from_le_bytes([b[0], b[1]])
            } else {
                i16::from_be_bytes([b[0], b[1]])
            };
            Value::from_int(v as i32)
        }
        TypedArrayKind::Uint16 => {
            let v = if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            Value::from_int(v as i32)
        }
        TypedArrayKind::Int32 => {
            let v = if le {
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                i32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Value::from_int(v)
        }
        TypedArrayKind::Uint32 => {
            let v = if le {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Value::from_number(v as f64)
        }
        TypedArrayKind::Float16 => {
            let bits = if le {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            Value::from_number(f16_to_f64(bits))
        }
        TypedArrayKind::Float32 => {
            let v = if le {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            } else {
                f32::from_be_bytes([b[0], b[1], b[2], b[3]])
            };
            Value::from_number(v as f64)
        }
        TypedArrayKind::Float64 => {
            let v = if le {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            } else {
                f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            };
            Value::from_number(v)
        }
        TypedArrayKind::BigInt64 => {
            let v = if le {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            } else {
                i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            };
            Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_i64(v)))
        }
        TypedArrayKind::BigUint64 => {
            let v = if le {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            } else {
                u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            };
            Value::from_bigint_id(vm.heap.alloc_bigint(BigIntVal::from_u64(v)))
        }
    };
    Ok(val)
}

/// ECMA-262 §25.3.1.2 `SetViewValue(view, requestIndex, isLittleEndian, type, value)`.
fn dv_set_view_value(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
    kind: TypedArrayKind,
) -> Result<Value, Value> {
    let oid = require_data_view(vm, this)?;
    let dv_buf_oid = vm.heap.data_views[vm.heap.objects[oid as usize].extra as usize].buffer_oid;
    if is_array_buffer_immutable(vm, dv_buf_oid) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Cannot mutate a DataView backed by an immutable ArrayBuffer",
        ));
    }
    let get_index = to_index_u64(vm, args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let val_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let conv = convert_value_for_kind(vm, kind, val_arg)?;
    let le = vm.is_truthy(args.get(2).copied().unwrap_or(Value::FALSE));

    let Some((buf_extra, view_offset, view_size)) = data_view_bounds(vm, oid) else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "DataView buffer is detached or out of bounds",
        ));
    };
    let es = kind.element_size() as u64;
    if get_index
        .checked_add(es)
        .is_none_or(|end| end > view_size as u64)
    {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "Offset is outside the bounds of the DataView",
        ));
    }
    let off = view_offset + get_index as usize;
    let dst = &mut vm.heap.array_buffers[buf_extra].data[off..off + es as usize];
    match (kind, &conv) {
        (TypedArrayKind::Int8 | TypedArrayKind::Uint8, ConvertedElem::Num(f)) => {
            dst[0] = to_u32_wrapping(*f) as u8;
        }
        (TypedArrayKind::Int16, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f) as i16;
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::Uint16, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f) as u16;
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::Int32, ConvertedElem::Num(f)) => {
            let v = Value::to_i32_from_f64(*f);
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::Uint32, ConvertedElem::Num(f)) => {
            let v = to_u32_wrapping(*f);
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::Float16, ConvertedElem::Num(f)) => {
            let bits = f64_to_f16(*f);
            dst.copy_from_slice(&if le {
                bits.to_le_bytes()
            } else {
                bits.to_be_bytes()
            });
        }
        (TypedArrayKind::Float32, ConvertedElem::Num(f)) => {
            let v = if f.is_nan() { f32::NAN } else { *f as f32 };
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::Float64, ConvertedElem::Num(f)) => {
            let v = if f.is_nan() { f64::NAN } else { *f };
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::BigInt64, ConvertedElem::Big(bi)) => {
            let v = bi.to_i64_wrapping();
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        (TypedArrayKind::BigUint64, ConvertedElem::Big(bi)) => {
            let v = bi.to_u64_wrapping();
            dst.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        _ => {}
    }
    Ok(Value::UNDEFINED)
}

fn dv_get_int8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Int8)
}
fn dv_get_uint8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Uint8)
}
fn dv_get_int16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Int16)
}
fn dv_get_uint16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Uint16)
}
fn dv_get_int32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Int32)
}
fn dv_get_uint32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Uint32)
}
fn dv_get_float16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Float16)
}
fn dv_get_float32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Float32)
}
fn dv_get_float64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::Float64)
}
fn dv_get_bigint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::BigInt64)
}
fn dv_get_biguint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_get_view_value(vm, this, args, TypedArrayKind::BigUint64)
}

fn dv_set_int8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Int8)
}
fn dv_set_uint8(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Uint8)
}
fn dv_set_int16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Int16)
}
fn dv_set_uint16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Uint16)
}
fn dv_set_int32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Int32)
}
fn dv_set_uint32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Uint32)
}
fn dv_set_float16(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Float16)
}
fn dv_set_float32(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Float32)
}
fn dv_set_float64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::Float64)
}
fn dv_set_bigint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::BigInt64)
}
fn dv_set_biguint64(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    dv_set_view_value(vm, this, args, TypedArrayKind::BigUint64)
}

// ============================================================================
// 4. Web TextEncoder & TextDecoder (WHATWG Encoding Standard)
// ============================================================================

fn require_text_encoder(vm: &mut Vm, val: Value) -> Result<u32, Value> {
    if let Some(oid) = val.as_obj_id() {
        let k = vm.interner.intern(PROP_TE_BRAND);
        if vm.heap.get_own_prop(oid, k) == Some(Value::TRUE) {
            return Ok(oid);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Illegal invocation (expected TextEncoder)",
    ))
}

fn text_encoder_ctor(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let proto = get_hidden_global(vm, GLOBAL_TEXT_ENCODER_PROTO)
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.object_proto);
    let oid = if let Some(sub_oid) = can_adopt_subclass_this(vm, this, proto) {
        sub_oid
    } else {
        let shape = vm.heap.shapes.root_for_proto(proto);
        vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA)
    };
    let k_brand = vm.interner.intern(PROP_TE_BRAND);
    vm.heap.set_own_prop(oid, k_brand, Value::TRUE);
    Ok(Value::from_obj_id(oid))
}

fn te_get_encoding(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    require_text_encoder(vm, this)?;
    Ok(Value::from_str_id(vm.heap.alloc_str("utf-8")))
}

fn te_encode(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    require_text_encoder(vm, this)?;
    let input = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => String::new(),
    };
    let utf8_bytes: Vec<u8> = match kodra_ast::wtf16::to_utf8_lossy(&input) {
        std::borrow::Cow::Borrowed(_) => input.into_bytes(),
        std::borrow::Cow::Owned(s) => s.into_bytes(),
    };
    vm.ensure_heap_budget_or_oom(utf8_bytes.len())?;
    let bytes = utf8_bytes;
    let len = bytes.len();
    let buf_oid = vm.heap.alloc_array_buffer(ArrayBufferData {
        data: bytes,
        max_byte_length: None,
        detached: false,
        shared: false,
        immutable: false,
    });
    let ta_oid = vm.heap.alloc_typed_array(TypedArrayData {
        kind: TypedArrayKind::Uint8,
        buffer_oid: buf_oid,
        byte_offset: 0,
        byte_length: Some(len),
    });
    Ok(Value::from_obj_id(ta_oid))
}

fn te_encode_into(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    require_text_encoder(vm, this)?;
    let src_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dst_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let source = if src_val.is_undefined() {
        String::new()
    } else {
        to_string_checked(vm, src_val)?
    };
    let (dst_oid, dst_len) = require_uint8_array(vm, dst_val)?;
    let ta = vm.heap.typed_arrays[vm.heap.objects[dst_oid as usize].extra as usize];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let dest = &mut vm.heap.array_buffers[buf_extra].data[ta.byte_offset..ta.byte_offset + dst_len];

    let mut read_u16 = 0usize;
    let mut written = 0usize;
    let mut char_buf = [0u8; 4];
    let utf8_src = kodra_ast::wtf16::to_utf8_lossy(&source);
    for ch in utf8_src.chars() {
        let encoded = ch.encode_utf8(&mut char_buf).as_bytes();
        if written + encoded.len() > dest.len() {
            break;
        }
        dest[written..written + encoded.len()].copy_from_slice(encoded);
        written += encoded.len();
        read_u16 += ch.len_utf16();
    }

    let res = vm.heap.alloc_plain_obj();
    let k_read = vm.interner.intern("read");
    let k_written = vm.interner.intern("written");
    vm.heap
        .set_own_prop(res, k_read, Value::from_number(read_u16 as f64));
    vm.heap
        .set_own_prop(res, k_written, Value::from_number(written as f64));
    Ok(Value::from_obj_id(res))
}

fn normalize_text_decoder_label(raw: &str) -> Option<&'static str> {
    let trimmed = raw
        .trim_matches(|c: char| matches!(c, '\t' | '\n' | '\x0c' | '\r' | ' '))
        .to_ascii_lowercase();
    match trimmed.as_str() {
        "utf-8" | "utf8" | "unicode-1-1-utf-8" | "unicode11utf8" | "unicode20utf8"
        | "x-unicode20utf8" => Some("utf-8"),
        "utf-16le" | "utf-16" | "ucs-2" | "unicode" | "unicodefeff" | "csunicode"
        | "iso-10646-ucs-2" => Some("utf-16le"),
        "utf-16be" | "unicodefffe" => Some("utf-16be"),
        "windows-1252" | "latin1" | "iso-8859-1" | "iso_8859-1" | "iso8859-1" | "iso88591"
        | "ascii" | "us-ascii" | "ansi_x3.4-1968" | "cp1252" | "x-cp1252" => {
            Some("windows-1252")
        }
        _ => None,
    }
}

fn require_text_decoder(vm: &mut Vm, val: Value) -> Result<(u32, String, bool, bool), Value> {
    if let Some(oid) = val.as_obj_id() {
        let k_enc = vm.interner.intern(PROP_TD_ENC);
        if let Some(enc_val) = vm.heap.get_own_prop(oid, k_enc) {
            if let Some(sid) = enc_val.as_str_id() {
                let enc = vm.heap.str_ref(sid).to_owned();
                let k_fatal = vm.interner.intern(PROP_TD_FATAL);
                let k_bom = vm.interner.intern(PROP_TD_IGNORE_BOM);
                let fatal = vm.heap.get_own_prop(oid, k_fatal) == Some(Value::TRUE);
                let ignore_bom = vm.heap.get_own_prop(oid, k_bom) == Some(Value::TRUE);
                return Ok((oid, enc, fatal, ignore_bom));
            }
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "Illegal invocation (expected TextDecoder)",
    ))
}

fn text_decoder_ctor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let label_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let label_str = if label_arg.is_undefined() {
        "utf-8".to_owned()
    } else {
        to_string_checked(vm, label_arg)?
    };
    let Some(canonical_enc) = normalize_text_decoder_label(&label_str) else {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            format!("The \"{label_str}\" encoding is not supported"),
        ));
    };

    let opts = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (fatal, ignore_bom) = if opts.is_nullish() {
        (false, false)
    } else if !opts.is_obj() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "TextDecoder options must be an object",
        ));
    } else {
        let f_val = get_prop_str(vm, opts, "fatal")?;
        let b_val = get_prop_str(vm, opts, "ignoreBOM")?;
        (vm.is_truthy(f_val), vm.is_truthy(b_val))
    };

    let proto = get_hidden_global(vm, GLOBAL_TEXT_DECODER_PROTO)
        .and_then(Value::as_obj_id)
        .unwrap_or(vm.heap.object_proto);
    let oid = if let Some(sub_oid) = can_adopt_subclass_this(vm, this, proto) {
        sub_oid
    } else {
        let shape = vm.heap.shapes.root_for_proto(proto);
        vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA)
    };
    let k_enc = vm.interner.intern(PROP_TD_ENC);
    let k_fatal = vm.interner.intern(PROP_TD_FATAL);
    let k_bom = vm.interner.intern(PROP_TD_IGNORE_BOM);
    let enc_val = Value::from_str_id(vm.heap.alloc_str(canonical_enc));
    vm.heap.set_own_prop(oid, k_enc, enc_val);
    vm.heap.set_own_prop(oid, k_fatal, Value::from_bool(fatal));
    vm.heap
        .set_own_prop(oid, k_bom, Value::from_bool(ignore_bom));
    let k_bom_seen = vm.interner.intern(PROP_TD_BOM_SEEN);
    let k_pending = vm.interner.intern(PROP_TD_PENDING);
    let k_lead = vm.interner.intern(PROP_TD_LEAD_SURR);
    vm.heap.set_own_prop(oid, k_bom_seen, Value::FALSE);
    vm.heap.set_own_prop(oid, k_pending, Value::from_int(0));
    vm.heap.set_own_prop(oid, k_lead, Value::from_int(0));
    Ok(Value::from_obj_id(oid))
}

fn td_get_encoding(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, enc, _, _) = require_text_decoder(vm, this)?;
    Ok(Value::from_str_id(vm.heap.alloc_string(enc)))
}

fn td_get_fatal(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, _, fatal, _) = require_text_decoder(vm, this)?;
    Ok(Value::from_bool(fatal))
}

fn td_get_ignore_bom(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let (_, _, _, ignore_bom) = require_text_decoder(vm, this)?;
    Ok(Value::from_bool(ignore_bom))
}

fn extract_buffer_source_bytes(vm: &mut Vm, val: Value) -> Result<Vec<u8>, Value> {
    let Some(oid) = val.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "The \"input\" argument must be an instance of ArrayBuffer or ArrayBufferView",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::ArrayBuffer => {
            let buf = &vm.heap.array_buffers[obj.extra as usize];
            if buf.detached {
                // WHATWG WebIDL AllowSharedBufferSource / Encoding Standard: detached buffer decodes as empty bytes.
                return Ok(Vec::new());
            }
            Ok(buf.data.clone())
        }
        ObjKind::TypedArray => {
            if is_typed_array_out_of_bounds(vm, oid) {
                return Ok(Vec::new());
            }
            let ta = vm.heap.typed_arrays[obj.extra as usize];
            let bl = typed_array_byte_length(vm, oid);
            let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
            Ok(vm.heap.array_buffers[buf_extra].data[ta.byte_offset..ta.byte_offset + bl].to_vec())
        }
        ObjKind::DataView => {
            let Some((buf_extra, bo, bl)) = data_view_bounds(vm, oid) else {
                return Ok(Vec::new());
            };
            Ok(vm.heap.array_buffers[buf_extra].data[bo..bo + bl].to_vec())
        }
        _ => Err(throw_error_kind(
            vm,
            "TypeError",
            "The \"input\" argument must be an instance of ArrayBuffer or ArrayBufferView",
        )),
    }
}

#[inline]
fn td_pack_pending(bytes: &[u8]) -> i32 {
    let len = bytes.len().min(3);
    let mut packed = len as u32;
    if len >= 1 {
        packed |= (bytes[0] as u32) << 8;
    }
    if len >= 2 {
        packed |= (bytes[1] as u32) << 16;
    }
    if len >= 3 {
        packed |= (bytes[2] as u32) << 24;
    }
    packed as i32
}

#[inline]
fn td_unpack_pending(packed: i32) -> ([u8; 3], usize) {
    let u = packed as u32;
    let len = (u & 0xFF).min(3) as usize;
    (
        [((u >> 8) & 0xFF) as u8, ((u >> 16) & 0xFF) as u8, ((u >> 24) & 0xFF) as u8],
        len,
    )
}

fn td_reset_state(vm: &mut Vm, oid: u32) {
    let k_bom_seen = vm.interner.intern(PROP_TD_BOM_SEEN);
    let k_pending = vm.interner.intern(PROP_TD_PENDING);
    let k_lead = vm.interner.intern(PROP_TD_LEAD_SURR);
    vm.heap.set_own_prop(oid, k_bom_seen, Value::FALSE);
    vm.heap.set_own_prop(oid, k_pending, Value::from_int(0));
    vm.heap.set_own_prop(oid, k_lead, Value::from_int(0));
}

fn td_save_state(vm: &mut Vm, oid: u32, bom_seen: bool, pending: &[u8], lead_surr: u16) {
    let k_bom_seen = vm.interner.intern(PROP_TD_BOM_SEEN);
    let k_pending = vm.interner.intern(PROP_TD_PENDING);
    let k_lead = vm.interner.intern(PROP_TD_LEAD_SURR);
    vm.heap.set_own_prop(oid, k_bom_seen, Value::from_bool(bom_seen));
    vm.heap
        .set_own_prop(oid, k_pending, Value::from_int(td_pack_pending(pending)));
    vm.heap
        .set_own_prop(oid, k_lead, Value::from_int(lead_surr as i32));
}

/// WHATWG Encoding Standard §8.1.1 streaming UTF-8 decoder with BOM handling.
fn decode_utf8_streaming(
    input: &[u8],
    fatal: bool,
    ignore_bom: bool,
    bom_seen: &mut bool,
    stream: bool,
) -> Result<(String, [u8; 3], usize), ()> {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let n = input.len();

    let push_ch = |ch: char, bom_seen: &mut bool, out: &mut String| {
        if !*bom_seen {
            *bom_seen = true;
            if !ignore_bom && ch == '\u{FEFF}' {
                return;
            }
        }
        out.push(ch);
    };

    while i < n {
        let b0 = input[i];
        if b0 < 0x80 {
            push_ch(b0 as char, bom_seen, &mut out);
            i += 1;
            continue;
        }
        let (needed, lower, upper, init_cp): (usize, u8, u8, u32) = match b0 {
            0xC2..=0xDF => (2, 0x80, 0xBF, (b0 & 0x1F) as u32),
            0xE0 => (3, 0xA0, 0xBF, (b0 & 0x0F) as u32),
            0xE1..=0xEC | 0xEE..=0xEF => (3, 0x80, 0xBF, (b0 & 0x0F) as u32),
            0xED => (3, 0x80, 0x9F, (b0 & 0x0F) as u32),
            0xF0 => (4, 0x90, 0xBF, (b0 & 0x07) as u32),
            0xF1..=0xF3 => (4, 0x80, 0xBF, (b0 & 0x07) as u32),
            0xF4 => (4, 0x80, 0x8F, (b0 & 0x07) as u32),
            _ => {
                if fatal {
                    return Err(());
                }
                push_ch('\u{FFFD}', bom_seen, &mut out);
                i += 1;
                continue;
            }
        };

        // Validate available continuation bytes in sequence (maximal subpart rule)
        let mut cp = init_cp;
        let mut valid_len = 1usize;
        let mut bad = false;
        while valid_len < needed && i + valid_len < n {
            let b = input[i + valid_len];
            let (lo, hi) = if valid_len == 1 {
                (lower, upper)
            } else {
                (0x80, 0xBF)
            };
            if b < lo || b > hi {
                bad = true;
                break;
            }
            cp = (cp << 6) | (b & 0x3F) as u32;
            valid_len += 1;
        }

        if bad {
            if fatal {
                return Err(());
            }
            push_ch('\u{FFFD}', bom_seen, &mut out);
            i += valid_len;
            continue;
        }

        if valid_len < needed {
            // Incomplete sequence at end of chunk
            if stream {
                let mut rem = [0u8; 3];
                rem[..valid_len].copy_from_slice(&input[i..i + valid_len]);
                return Ok((out, rem, valid_len));
            }
            if fatal {
                return Err(());
            }
            push_ch('\u{FFFD}', bom_seen, &mut out);
            break;
        }

        let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
        push_ch(ch, bom_seen, &mut out);
        i += needed;
    }

    Ok((out, [0u8; 3], 0))
}

fn td_decode(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let (oid, enc, fatal, ignore_bom) = require_text_decoder(vm, this)?;
    let input = args.first().copied().unwrap_or(Value::UNDEFINED);
    let stream = match args.get(1).copied() {
        None => false,
        Some(v) if v.is_nullish() => false,
        Some(v) if v.is_obj() => {
            let sv = get_prop_str(vm, v, "stream")?;
            vm.is_truthy(sv)
        }
        Some(_) => {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "TextDecodeOptions must be an object",
            ));
        }
    };

    let raw = if input.is_undefined() {
        Vec::new()
    } else {
        extract_buffer_source_bytes(vm, input)?
    };

    let k_bom_seen = vm.interner.intern(PROP_TD_BOM_SEEN);
    let k_pending = vm.interner.intern(PROP_TD_PENDING);
    let k_lead = vm.interner.intern(PROP_TD_LEAD_SURR);
    let mut bom_seen = vm.heap.get_own_prop(oid, k_bom_seen) == Some(Value::TRUE);
    let (pend_arr, pend_len) = td_unpack_pending(
        vm.heap
            .get_own_prop(oid, k_pending)
            .and_then(Value::as_int)
            .unwrap_or(0),
    );
    let mut lead_surr = vm
        .heap
        .get_own_prop(oid, k_lead)
        .and_then(Value::as_int)
        .unwrap_or(0) as u16;

    if raw.is_empty() && pend_len == 0 && lead_surr == 0 {
        if !stream {
            td_reset_state(vm, oid);
        }
        return Ok(Value::from_str_id(0));
    }

    let total_bytes = pend_len + raw.len();
    if vm.heap.max_string_bytes != 0 && total_bytes > vm.heap.max_string_bytes {
        if !stream {
            td_reset_state(vm, oid);
        }
        return Err(throw_error_kind(vm, "RangeError", "Invalid string length"));
    }
    vm.ensure_heap_budget_or_oom(total_bytes)?;

    let combined_owned: Vec<u8>;
    let data: &[u8] = if pend_len == 0 {
        &raw
    } else {
        let mut v = Vec::with_capacity(total_bytes);
        v.extend_from_slice(&pend_arr[..pend_len]);
        v.extend_from_slice(&raw);
        combined_owned = v;
        &combined_owned
    };

    let decoded = match enc.as_str() {
        "utf-8" => {
            // Fast path: non-streaming fresh decode with valid UTF-8
            if !stream && !bom_seen && pend_len == 0 {
                let slice = if !ignore_bom && data.starts_with(&[0xEF, 0xBB, 0xBF]) {
                    &data[3..]
                } else {
                    data
                };
                if let Ok(s) = std::str::from_utf8(slice) {
                    td_reset_state(vm, oid);
                    return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
                }
            }
            match decode_utf8_streaming(data, fatal, ignore_bom, &mut bom_seen, stream) {
                Ok((s, new_pend, new_pend_len)) => {
                    if stream {
                        td_save_state(vm, oid, bom_seen, &new_pend[..new_pend_len], 0);
                    } else {
                        td_reset_state(vm, oid);
                    }
                    s
                }
                Err(()) => {
                    if !stream {
                        td_reset_state(vm, oid);
                    }
                    return Err(throw_error_kind(
                        vm,
                        "TypeError",
                        "The encoded data was not valid for encoding utf-8",
                    ));
                }
            }
        }
        "windows-1252" => {
            if !stream {
                td_reset_state(vm, oid);
            }
            // WHATWG windows-1252 C1 control mapping (0x80..=0x9F)
            const C1: [char; 32] = [
                '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}',
                '\u{2021}', '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}',
                '\u{017D}', '\u{008F}', '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}',
                '\u{2022}', '\u{2013}', '\u{2014}', '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}',
                '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
            ];
            let mut s = String::with_capacity(data.len());
            for &b in data {
                if (0x80..=0x9f).contains(&b) {
                    s.push(C1[(b - 0x80) as usize]);
                } else {
                    s.push(b as char);
                }
            }
            s
        }
        "utf-16le" | "utf-16be" => {
            let le = enc == "utf-16le";
            let even_len = data.len() & !1;
            let rem_byte = if data.len() > even_len {
                Some(data[even_len])
            } else {
                None
            };
            let mut s = String::with_capacity(even_len);
            let push_ch = |ch: char, bom_seen: &mut bool, out: &mut String| {
                if !*bom_seen {
                    *bom_seen = true;
                    if !ignore_bom && ch == '\u{FEFF}' {
                        return;
                    }
                }
                out.push(ch);
            };
            for c in data[..even_len].chunks_exact(2) {
                let u = if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                };
                if lead_surr != 0 {
                    let lead = lead_surr;
                    lead_surr = 0;
                    if (0xDC00..=0xDFFF).contains(&u) {
                        let cp =
                            0x10000 + (((lead as u32 - 0xD800) << 10) | (u as u32 - 0xDC00));
                        push_ch(char::from_u32(cp).unwrap_or('\u{FFFD}'), &mut bom_seen, &mut s);
                        continue;
                    }
                    if fatal {
                        if !stream {
                            td_reset_state(vm, oid);
                        }
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "The encoded data was not valid for encoding utf-16",
                        ));
                    }
                    push_ch('\u{FFFD}', &mut bom_seen, &mut s);
                }
                if (0xD800..=0xDBFF).contains(&u) {
                    lead_surr = u;
                } else if (0xDC00..=0xDFFF).contains(&u) {
                    if fatal {
                        if !stream {
                            td_reset_state(vm, oid);
                        }
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "The encoded data was not valid for encoding utf-16",
                        ));
                    }
                    push_ch('\u{FFFD}', &mut bom_seen, &mut s);
                } else {
                    push_ch(char::from_u32(u as u32).unwrap_or('\u{FFFD}'), &mut bom_seen, &mut s);
                }
            }
            if stream {
                if let Some(rb) = rem_byte {
                    td_save_state(vm, oid, bom_seen, &[rb], lead_surr);
                } else {
                    td_save_state(vm, oid, bom_seen, &[], lead_surr);
                }
            } else {
                td_reset_state(vm, oid);
                if lead_surr != 0 {
                    if fatal {
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "The encoded data was not valid for encoding utf-16",
                        ));
                    }
                    push_ch('\u{FFFD}', &mut bom_seen, &mut s);
                }
                if rem_byte.is_some() {
                    if fatal {
                        return Err(throw_error_kind(
                            vm,
                            "TypeError",
                            "The encoded data was not valid for encoding utf-16",
                        ));
                    }
                    push_ch('\u{FFFD}', &mut bom_seen, &mut s);
                }
            }
            s
        }
        _ => {
            if !stream {
                td_reset_state(vm, oid);
            }
            String::from_utf8_lossy(data).into_owned()
        }
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(decoded)))
}

// ============================================================================
// Builtin Installation
// ============================================================================

fn register_global_ctor(vm: &mut Vm, name: &str, ctor_oid: u32) {
    let atom = vm.interner.intern(name);
    let val = Value::from_obj_id(ctor_oid);
    vm.set_global(atom, val);
    vm.heap.set_own_prop(vm.global_obj, atom, val);
    set_prop_attrs(vm, vm.global_obj, atom, true, false, true);
}

pub(crate) fn install_typed_array_builtins(vm: &mut Vm) {
    let k_sym_iterator = sym_key_atom(vm, SYM_ITERATOR);
    let k_sym_to_string_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let k_sym_species = sym_key_atom(vm, SYM_SPECIES);

    // ------------------------------------------------------------------------
    // Hook `%ArrayIteratorPrototype%.next` so TypedArray iterators share the
    // exact `%ArrayIteratorPrototype%` intrinsic while performing live OOB checks.
    // ------------------------------------------------------------------------
    if let Some(arr_iter_proto) = get_hidden_global(vm, "\x01arr_iter_proto").and_then(Value::as_obj_id)
    {
        if let Some(orig_next) = vm.heap.get_own_prop(arr_iter_proto, atoms::NEXT) {
            set_hidden_global(vm, GLOBAL_ORIG_ARR_ITER_NEXT, orig_next);
            def_fn_len(vm, arr_iter_proto, atoms::NEXT, 0, arr_or_ta_iterator_next);
        }
    }

    // ------------------------------------------------------------------------
    // 1. ArrayBuffer & ArrayBuffer.prototype
    // ------------------------------------------------------------------------
    let ab_proto = vm.heap.alloc_plain_obj();
    vm.heap.array_buffer_proto = ab_proto;
    vm.heap.array_buffer_root_shape = vm.heap.shapes.root_for_proto(ab_proto);
    vm.heap.mark_as_proto(ab_proto);

    let ab_name = vm.interner.intern("ArrayBuffer");
    let ab_ctor = alloc_builtin_fn(vm, ab_name, 1, array_buffer_ctor);
    vm.heap
        .set_own_prop(ab_ctor, atoms::PROTOTYPE, Value::from_obj_id(ab_proto));
    set_prop_attrs(vm, ab_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(ab_proto, atoms::CONSTRUCTOR, Value::from_obj_id(ab_ctor));
    set_prop_attrs(vm, ab_proto, atoms::CONSTRUCTOR, true, false, true);

    def_fn_named_len(vm, ab_ctor, "isView", 1, array_buffer_is_view);
    def_accessor_atom(
        vm,
        ab_ctor,
        k_sym_species,
        "[Symbol.species]",
        Some(species_this_getter),
        None,
    );

    def_accessor(vm, ab_proto, "byteLength", Some(ab_get_byte_length), None);
    def_accessor(
        vm,
        ab_proto,
        "maxByteLength",
        Some(ab_get_max_byte_length),
        None,
    );
    def_accessor(vm, ab_proto, "resizable", Some(ab_get_resizable), None);
    def_accessor(vm, ab_proto, "detached", Some(ab_get_detached), None);
    def_accessor(vm, ab_proto, "immutable", Some(ab_get_immutable), None);
    def_fn_len(vm, ab_proto, atoms::SLICE, 2, ab_slice);
    def_fn_named_len(vm, ab_proto, "sliceToImmutable", 2, ab_slice_to_immutable);
    def_fn_named_len(vm, ab_proto, "resize", 1, ab_resize);
    def_fn_named_len(vm, ab_proto, "transfer", 0, ab_transfer);
    def_fn_named_len(
        vm,
        ab_proto,
        "transferToFixedLength",
        0,
        ab_transfer_to_fixed_length,
    );
    def_fn_named_len(
        vm,
        ab_proto,
        "transferToImmutable",
        0,
        ab_transfer_to_immutable,
    );
    let ab_tag = Value::from_str_id(vm.heap.alloc_str("ArrayBuffer"));
    vm.heap.set_own_prop(ab_proto, k_sym_to_string_tag, ab_tag);
    set_prop_attrs(vm, ab_proto, k_sym_to_string_tag, false, false, true);

    set_hidden_global(vm, GLOBAL_AB_CTOR, Value::from_obj_id(ab_ctor));
    register_global_ctor(vm, "ArrayBuffer", ab_ctor);

    // ------------------------------------------------------------------------
    // 2. SharedArrayBuffer & SharedArrayBuffer.prototype
    // ------------------------------------------------------------------------
    let sab_proto = vm.heap.alloc_plain_obj();
    vm.heap.shared_array_buffer_proto = sab_proto;
    vm.heap.shared_array_buffer_root_shape = vm.heap.shapes.root_for_proto(sab_proto);
    vm.heap.mark_as_proto(sab_proto);

    let sab_name = vm.interner.intern("SharedArrayBuffer");
    let sab_ctor = alloc_builtin_fn(vm, sab_name, 1, shared_array_buffer_ctor);
    vm.heap
        .set_own_prop(sab_ctor, atoms::PROTOTYPE, Value::from_obj_id(sab_proto));
    set_prop_attrs(vm, sab_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(sab_proto, atoms::CONSTRUCTOR, Value::from_obj_id(sab_ctor));
    set_prop_attrs(vm, sab_proto, atoms::CONSTRUCTOR, true, false, true);

    def_accessor_atom(
        vm,
        sab_ctor,
        k_sym_species,
        "[Symbol.species]",
        Some(species_this_getter),
        None,
    );

    def_accessor(vm, sab_proto, "byteLength", Some(sab_get_byte_length), None);
    def_accessor(
        vm,
        sab_proto,
        "maxByteLength",
        Some(sab_get_max_byte_length),
        None,
    );
    def_accessor(vm, sab_proto, "growable", Some(sab_get_growable), None);
    def_fn_named_len(vm, sab_proto, "grow", 1, sab_grow);
    def_fn_len(vm, sab_proto, atoms::SLICE, 2, sab_slice);
    let sab_tag = Value::from_str_id(vm.heap.alloc_str("SharedArrayBuffer"));
    vm.heap
        .set_own_prop(sab_proto, k_sym_to_string_tag, sab_tag);
    set_prop_attrs(vm, sab_proto, k_sym_to_string_tag, false, false, true);

    set_hidden_global(vm, GLOBAL_SAB_CTOR, Value::from_obj_id(sab_ctor));
    register_global_ctor(vm, "SharedArrayBuffer", sab_ctor);

    // ------------------------------------------------------------------------
    // 3. %TypedArray% Intrinsic & %TypedArray%.prototype
    // ------------------------------------------------------------------------
    let ta_proto = vm.heap.alloc_plain_obj();
    vm.heap.typed_array_proto = ta_proto;
    vm.heap.mark_as_proto(ta_proto);

    let ta_name = vm.interner.intern("TypedArray");
    let ta_base_ctor = alloc_builtin_fn(vm, ta_name, 0, typed_array_abstract_ctor);
    vm.heap.mark_as_proto(ta_base_ctor);
    vm.heap
        .set_own_prop(ta_base_ctor, atoms::PROTOTYPE, Value::from_obj_id(ta_proto));
    set_prop_attrs(vm, ta_base_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(ta_proto, atoms::CONSTRUCTOR, Value::from_obj_id(ta_base_ctor));
    set_prop_attrs(vm, ta_proto, atoms::CONSTRUCTOR, true, false, true);

    def_fn_len(vm, ta_base_ctor, atoms::FROM, 1, ta_static_from);
    def_fn_named_len(vm, ta_base_ctor, "of", 0, ta_static_of);
    def_accessor_atom(
        vm,
        ta_base_ctor,
        k_sym_species,
        "[Symbol.species]",
        Some(species_this_getter),
        None,
    );
    set_hidden_global(vm, GLOBAL_TA_BASE_CTOR, Value::from_obj_id(ta_base_ctor));

    // %TypedArray%.prototype getters
    def_accessor(vm, ta_proto, "buffer", Some(ta_get_buffer), None);
    def_accessor(vm, ta_proto, "byteLength", Some(ta_get_byte_length), None);
    def_accessor(vm, ta_proto, "byteOffset", Some(ta_get_byte_offset), None);
    def_accessor(vm, ta_proto, "length", Some(ta_get_length), None);
    def_accessor_atom(
        vm,
        ta_proto,
        k_sym_to_string_tag,
        "[Symbol.toStringTag]",
        Some(ta_get_to_string_tag),
        None,
    );

    // %TypedArray%.prototype methods
    def_fn_len(vm, ta_proto, atoms::AT, 1, ta_at);
    def_fn_named_len(vm, ta_proto, "copyWithin", 2, ta_copy_within);
    def_fn_len(vm, ta_proto, atoms::ENTRIES, 0, ta_entries);
    def_fn_len(vm, ta_proto, atoms::EVERY, 1, ta_every);
    def_fn_len(vm, ta_proto, atoms::FILL, 1, ta_fill);
    def_fn_len(vm, ta_proto, atoms::FILTER, 1, ta_filter);
    def_fn_len(vm, ta_proto, atoms::FIND, 1, ta_find);
    def_fn_len(vm, ta_proto, atoms::FIND_INDEX, 1, ta_find_index);
    def_fn_named_len(vm, ta_proto, "findLast", 1, ta_find_last);
    def_fn_named_len(vm, ta_proto, "findLastIndex", 1, ta_find_last_index);
    def_fn_len(vm, ta_proto, atoms::FOR_EACH, 1, ta_for_each);
    def_fn_len(vm, ta_proto, atoms::INCLUDES, 1, ta_includes);
    def_fn_len(vm, ta_proto, atoms::INDEX_OF, 1, ta_index_of);
    def_fn_len(vm, ta_proto, atoms::JOIN, 1, ta_join);
    def_fn_len(vm, ta_proto, atoms::KEYS, 0, ta_keys);
    def_fn_len(vm, ta_proto, atoms::LAST_INDEX_OF, 1, ta_last_index_of);
    def_fn_len(vm, ta_proto, atoms::MAP_FN, 1, ta_map);
    def_fn_len(vm, ta_proto, atoms::REDUCE, 1, ta_reduce);
    def_fn_named_len(vm, ta_proto, "reduceRight", 1, ta_reduce_right);
    def_fn_len(vm, ta_proto, atoms::REVERSE, 0, ta_reverse);
    def_fn_len(vm, ta_proto, atoms::SET_FN, 1, ta_set);
    def_fn_len(vm, ta_proto, atoms::SLICE, 2, ta_slice);
    def_fn_len(vm, ta_proto, atoms::SOME, 1, ta_some);
    def_fn_len(vm, ta_proto, atoms::SORT, 1, ta_sort);
    def_fn_named_len(vm, ta_proto, "subarray", 2, ta_subarray);
    def_fn_named_len(vm, ta_proto, "toLocaleString", 0, ta_to_locale_string);
    def_fn_named_len(vm, ta_proto, "toReversed", 0, ta_to_reversed);
    def_fn_named_len(vm, ta_proto, "toSorted", 1, ta_to_sorted);
    def_fn_named_len(vm, ta_proto, "with", 2, ta_with);

    // `%TypedArray%.prototype.toString` is the exact initial `Array.prototype.toString`!
    if let Some(arr_to_str) = vm.heap.get_own_prop(vm.heap.array_proto, atoms::TO_STRING) {
        vm.heap.set_own_prop(ta_proto, atoms::TO_STRING, arr_to_str);
        set_prop_attrs(vm, ta_proto, atoms::TO_STRING, true, false, true);
    }

    // `%TypedArray%.prototype[Symbol.iterator] === %TypedArray%.prototype.values`
    let values_fn = def_fn_len(vm, ta_proto, atoms::VALUES, 0, ta_values);
    vm.heap
        .set_own_prop(ta_proto, k_sym_iterator, Value::from_obj_id(values_fn));
    set_prop_attrs(vm, ta_proto, k_sym_iterator, true, false, true);

    // ------------------------------------------------------------------------
    // 4. All 12 Concrete TypedArray Constructors & Prototypes
    // ------------------------------------------------------------------------
    let ta_proto_child_shape = vm.heap.shapes.root_for_proto(ta_proto);
    for kind in ALL_TA_KINDS {
        let kidx = kind as usize;
        let proto = vm.heap.alloc_obj(ta_proto_child_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(proto);
        vm.heap.typed_array_protos[kidx] = proto;
        vm.heap.typed_array_root_shapes[kidx] = vm.heap.shapes.root_for_proto(proto);

        let name_atom = vm.interner.intern(kind.name());
        let ctor = alloc_builtin_fn(vm, name_atom, 3, ta_ctor_fn_for_kind(kind));
        vm.heap.set_proto(ctor, ta_base_ctor);
        vm.heap
            .set_own_prop(ctor, atoms::PROTOTYPE, Value::from_obj_id(proto));
        set_prop_attrs(vm, ctor, atoms::PROTOTYPE, false, false, false);
        vm.heap
            .set_own_prop(proto, atoms::CONSTRUCTOR, Value::from_obj_id(ctor));
        set_prop_attrs(vm, proto, atoms::CONSTRUCTOR, true, false, true);

        let bpe = Value::from_int(kind.element_size() as i32);
        def_const_named(vm, ctor, "BYTES_PER_ELEMENT", bpe);
        def_const_named(vm, proto, "BYTES_PER_ELEMENT", bpe);

        if kind == TypedArrayKind::Uint8 {
            def_fn_named_len(vm, ctor, "fromHex", 1, uint8_from_hex);
            def_fn_named_len(vm, ctor, "fromBase64", 1, uint8_from_base64);
            def_fn_named_len(vm, proto, "toHex", 0, uint8_to_hex);
            def_fn_named_len(vm, proto, "toBase64", 0, uint8_to_base64);
            def_fn_named_len(vm, proto, "setFromHex", 1, uint8_set_from_hex);
            def_fn_named_len(vm, proto, "setFromBase64", 1, uint8_set_from_base64);
        }

        set_hidden_global(vm, ta_ctor_global_key(kind), Value::from_obj_id(ctor));
        register_global_ctor(vm, kind.name(), ctor);
    }

    // ------------------------------------------------------------------------
    // 5. DataView & DataView.prototype
    // ------------------------------------------------------------------------
    let dv_proto = vm.heap.alloc_plain_obj();
    vm.heap.data_view_proto = dv_proto;
    vm.heap.data_view_root_shape = vm.heap.shapes.root_for_proto(dv_proto);
    vm.heap.mark_as_proto(dv_proto);

    let dv_name = vm.interner.intern("DataView");
    let dv_ctor = alloc_builtin_fn(vm, dv_name, 1, data_view_ctor);
    vm.heap
        .set_own_prop(dv_ctor, atoms::PROTOTYPE, Value::from_obj_id(dv_proto));
    set_prop_attrs(vm, dv_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(dv_proto, atoms::CONSTRUCTOR, Value::from_obj_id(dv_ctor));
    set_prop_attrs(vm, dv_proto, atoms::CONSTRUCTOR, true, false, true);

    def_accessor(vm, dv_proto, "buffer", Some(dv_get_buffer), None);
    def_accessor(vm, dv_proto, "byteLength", Some(dv_get_byte_length), None);
    def_accessor(vm, dv_proto, "byteOffset", Some(dv_get_byte_offset), None);
    let dv_tag = Value::from_str_id(vm.heap.alloc_str("DataView"));
    vm.heap.set_own_prop(dv_proto, k_sym_to_string_tag, dv_tag);
    set_prop_attrs(vm, dv_proto, k_sym_to_string_tag, false, false, true);

    def_fn_named_len(vm, dv_proto, "getInt8", 1, dv_get_int8);
    def_fn_named_len(vm, dv_proto, "getUint8", 1, dv_get_uint8);
    def_fn_named_len(vm, dv_proto, "getInt16", 1, dv_get_int16);
    def_fn_named_len(vm, dv_proto, "getUint16", 1, dv_get_uint16);
    def_fn_named_len(vm, dv_proto, "getInt32", 1, dv_get_int32);
    def_fn_named_len(vm, dv_proto, "getUint32", 1, dv_get_uint32);
    def_fn_named_len(vm, dv_proto, "getFloat16", 1, dv_get_float16);
    def_fn_named_len(vm, dv_proto, "getFloat32", 1, dv_get_float32);
    def_fn_named_len(vm, dv_proto, "getFloat64", 1, dv_get_float64);
    def_fn_named_len(vm, dv_proto, "getBigInt64", 1, dv_get_bigint64);
    def_fn_named_len(vm, dv_proto, "getBigUint64", 1, dv_get_biguint64);

    def_fn_named_len(vm, dv_proto, "setInt8", 2, dv_set_int8);
    def_fn_named_len(vm, dv_proto, "setUint8", 2, dv_set_uint8);
    def_fn_named_len(vm, dv_proto, "setInt16", 2, dv_set_int16);
    def_fn_named_len(vm, dv_proto, "setUint16", 2, dv_set_uint16);
    def_fn_named_len(vm, dv_proto, "setInt32", 2, dv_set_int32);
    def_fn_named_len(vm, dv_proto, "setUint32", 2, dv_set_uint32);
    def_fn_named_len(vm, dv_proto, "setFloat16", 2, dv_set_float16);
    def_fn_named_len(vm, dv_proto, "setFloat32", 2, dv_set_float32);
    def_fn_named_len(vm, dv_proto, "setFloat64", 2, dv_set_float64);
    def_fn_named_len(vm, dv_proto, "setBigInt64", 2, dv_set_bigint64);
    def_fn_named_len(vm, dv_proto, "setBigUint64", 2, dv_set_biguint64);

    register_global_ctor(vm, "DataView", dv_ctor);

    // ------------------------------------------------------------------------
    // 6. Web TextEncoder & TextDecoder
    // ------------------------------------------------------------------------
    let te_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(te_proto);
    set_hidden_global(vm, GLOBAL_TEXT_ENCODER_PROTO, Value::from_obj_id(te_proto));

    let te_name = vm.interner.intern("TextEncoder");
    let te_ctor = alloc_builtin_fn(vm, te_name, 0, text_encoder_ctor);
    vm.heap
        .set_own_prop(te_ctor, atoms::PROTOTYPE, Value::from_obj_id(te_proto));
    set_prop_attrs(vm, te_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(te_proto, atoms::CONSTRUCTOR, Value::from_obj_id(te_ctor));
    set_prop_attrs(vm, te_proto, atoms::CONSTRUCTOR, true, false, true);

    def_accessor(vm, te_proto, "encoding", Some(te_get_encoding), None);
    def_fn_named_len(vm, te_proto, "encode", 0, te_encode);
    def_fn_named_len(vm, te_proto, "encodeInto", 2, te_encode_into);
    let te_tag = Value::from_str_id(vm.heap.alloc_str("TextEncoder"));
    vm.heap.set_own_prop(te_proto, k_sym_to_string_tag, te_tag);
    set_prop_attrs(vm, te_proto, k_sym_to_string_tag, false, false, true);
    register_global_ctor(vm, "TextEncoder", te_ctor);

    let td_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(td_proto);
    set_hidden_global(vm, GLOBAL_TEXT_DECODER_PROTO, Value::from_obj_id(td_proto));

    let td_name = vm.interner.intern("TextDecoder");
    let td_ctor = alloc_builtin_fn(vm, td_name, 0, text_decoder_ctor);
    vm.heap
        .set_own_prop(td_ctor, atoms::PROTOTYPE, Value::from_obj_id(td_proto));
    set_prop_attrs(vm, td_ctor, atoms::PROTOTYPE, false, false, false);
    vm.heap
        .set_own_prop(td_proto, atoms::CONSTRUCTOR, Value::from_obj_id(td_ctor));
    set_prop_attrs(vm, td_proto, atoms::CONSTRUCTOR, true, false, true);

    def_accessor(vm, td_proto, "encoding", Some(td_get_encoding), None);
    def_accessor(vm, td_proto, "fatal", Some(td_get_fatal), None);
    def_accessor(vm, td_proto, "ignoreBOM", Some(td_get_ignore_bom), None);
    def_fn_named_len(vm, td_proto, "decode", 0, td_decode);
    let td_tag = Value::from_str_id(vm.heap.alloc_str("TextDecoder"));
    vm.heap.set_own_prop(td_proto, k_sym_to_string_tag, td_tag);
    set_prop_attrs(vm, td_proto, k_sym_to_string_tag, false, false, true);
    register_global_ctor(vm, "TextDecoder", td_ctor);
}

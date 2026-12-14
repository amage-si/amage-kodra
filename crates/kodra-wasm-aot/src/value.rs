//! 64-bit NaN-boxed JavaScript value encoding matching `kodra-vm::Value` bit-for-bit.
//!
//! Layout:
//! - `< TAG_INT` (`0xfff9_0000_0000_0000`): raw IEEE-754 `f64` (including canonical `NaN`).
//! - `TAG_INT  | u32`: inline signed `i32`.
//! - `TAG_PRIM | u32`: `undefined (0)`, `null (1)`, `false (2)`, `true (3)`, `empty (4)`.
//! - `TAG_STR  | u32`: string handle.
//! - `TAG_OBJ  | u32`: object handle.
//! - `TAG_SYM  | u32`: symbol handle.

pub const CANONICAL_NAN: u64 = 0x7ff8_0000_0000_0000;
pub const NEG_ZERO_BITS: u64 = 0x8000_0000_0000_0000;
pub const TAG_SHIFT: u32 = 48;
pub const TAG_MASK: u64 = 0xffff_0000_0000_0000;
pub const PAYLOAD_MASK: u64 = 0x0000_0000_ffff_ffff;

pub const TAG_INT: u64 = 0xfff9_0000_0000_0000;
pub const TAG_PRIM: u64 = 0xfffa_0000_0000_0000;
pub const TAG_STR: u64 = 0xfffb_0000_0000_0000;
pub const TAG_OBJ: u64 = 0xfffc_0000_0000_0000;
pub const TAG_SYM: u64 = 0xfffd_0000_0000_0000;
pub const TAG_BIGINT: u64 = 0xfffe_0000_0000_0000;

/// Special exception sentinel matching `kodra_vm::JIT_EXCEPTION_BITS`.
pub const JIT_EXCEPTION_BITS: u64 = 0xffff_0000_0000_0001;

/// Internal tag used only inside standalone zero-import Wasm modules for static
/// intra-module function references (never emitted in `DynamicHost` mode).
pub(crate) const TAG_FN_REF: u64 = 0xfffe_0000_0000_0000;

pub const VAL_UNDEFINED: u64 = TAG_PRIM | 0;
pub const VAL_NULL: u64 = TAG_PRIM | 1;
pub const VAL_FALSE: u64 = TAG_PRIM | 2;
pub const VAL_TRUE: u64 = TAG_PRIM | 3;
pub const VAL_EMPTY: u64 = TAG_PRIM | 4;

/// Encode a signed 32-bit integer as a NaN-boxed Wasm `i64`.
#[inline(always)]
pub const fn box_i32(v: i32) -> i64 {
    (TAG_INT | (v as u32 as u64)) as i64
}

/// Encode an IEEE-754 `f64` as a NaN-boxed Wasm `i64` (canonicalizing NaNs).
#[inline(always)]
pub fn box_f64(v: f64) -> i64 {
    if v.is_nan() {
        CANONICAL_NAN as i64
    } else {
        v.to_bits() as i64
    }
}

/// Encode an `f64` as inline `i32` when lossless (preserving `-0.0` as `f64`).
#[inline(always)]
pub fn box_number(v: f64) -> i64 {
    let i = v as i32;
    if (i as f64) == v && !(i == 0 && v.is_sign_negative()) {
        box_i32(i)
    } else {
        box_f64(v)
    }
}

/// Encode a JavaScript boolean as a NaN-boxed Wasm `i64`.
#[inline(always)]
pub const fn box_bool(b: bool) -> i64 {
    (TAG_PRIM | 2 | (b as u64)) as i64
}

/// Encode JavaScript `undefined` as a NaN-boxed Wasm `i64`.
#[inline(always)]
pub const fn box_undefined() -> i64 {
    VAL_UNDEFINED as i64
}

/// Encode JavaScript `null` as a NaN-boxed Wasm `i64`.
#[inline(always)]
pub const fn box_null() -> i64 {
    VAL_NULL as i64
}

#[inline(always)]
pub const fn is_int(bits: i64) -> bool {
    ((bits as u64) & TAG_MASK) == TAG_INT
}

#[inline(always)]
pub const fn is_f64(bits: i64) -> bool {
    (bits as u64) < TAG_INT
}

#[inline(always)]
pub const fn is_number(bits: i64) -> bool {
    (bits as u64) < TAG_PRIM
}

#[inline(always)]
pub const fn is_undefined(bits: i64) -> bool {
    (bits as u64) == VAL_UNDEFINED
}

#[inline(always)]
pub const fn is_null(bits: i64) -> bool {
    (bits as u64) == VAL_NULL
}

#[inline(always)]
pub const fn unbox_i32(bits: i64) -> Option<i32> {
    if is_int(bits) {
        Some(bits as u32 as i32)
    } else {
        None
    }
}

/// Decode either an inline `i32` or a raw `f64` NaN-boxed Wasm `i64` into `f64`.
#[inline(always)]
pub fn unbox_number(bits: i64) -> Option<f64> {
    if is_int(bits) {
        Some((bits as u32 as i32) as f64)
    } else if is_f64(bits) {
        Some(f64::from_bits(bits as u64))
    } else {
        None
    }
}

#[inline(always)]
pub const fn unbox_bool(bits: i64) -> Option<bool> {
    let u = bits as u64;
    if (u & !1) == VAL_FALSE {
        Some((u & 1) != 0)
    } else {
        None
    }
}

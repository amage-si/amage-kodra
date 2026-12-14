//! Arbitrary-precision JavaScript `BigInt` value representation, arithmetic, and builtins.
//!
//! Shared ABI between `kodra-vm` (`Heap::bigints`, `TAG_BIGINT`), `typed_array.rs`
//! (`BigInt64Array`/`BigUint64Array`/`DataView.getBigInt64`), and `vm.rs` operators.

use crate::value::Value;
use crate::vm::Vm;
use std::hash::{Hash, Hasher};

/// Canonical arbitrary-precision signed integer (sign-magnitude, little-endian `u32` limbs).
///
/// Invariants:
/// - Zero is always represented as `neg = false, limbs = []`.
/// - No trailing zero limbs (`limbs.last() != Some(&0)`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BigIntVal {
    pub neg: bool,
    pub limbs: Vec<u32>,
}

impl BigIntVal {
    #[inline]
    pub const fn zero() -> Self {
        Self { neg: false, limbs: Vec::new() }
    }

    #[inline]
    pub fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { neg: false, limbs }
    }

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let mut bi = Self::from_u64(mag);
        bi.neg = neg;
        bi
    }

    #[inline]
    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mut mag = v.unsigned_abs();
        let mut limbs = Vec::with_capacity(4);
        while mag != 0 {
            limbs.push(mag as u32);
            mag >>= 32;
        }
        Self { neg, limbs }
    }

    /// Low 64 bits as unsigned two's-complement (`BigInt.asUintN(64, x)`).
    #[inline]
    pub fn to_u64_wrapping(&self) -> u64 {
        let lo = self.limbs.first().copied().unwrap_or(0) as u64;
        let hi = self.limbs.get(1).copied().unwrap_or(0) as u64;
        let mag = lo | (hi << 32);
        if self.neg {
            mag.wrapping_neg()
        } else {
            mag
        }
    }

    /// Low 64 bits as signed two's-complement (`BigInt.asIntN(64, x)`).
    #[inline]
    pub fn to_i64_wrapping(&self) -> i64 {
        self.to_u64_wrapping() as i64
    }

    pub fn from_decimal_str(s: &str) -> Option<Self> {
        let s = s.trim();
        let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = s.strip_prefix('+') {
            (false, rest)
        } else {
            (false, s)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mut bi = Self::zero();
        for b in digits.bytes() {
            let d = (b - b'0') as u64;
            let mut carry = d;
            for limb in &mut bi.limbs {
                let prod = (*limb as u64) * 10 + carry;
                *limb = prod as u32;
                carry = prod >> 32;
            }
            if carry != 0 {
                bi.limbs.push(carry as u32);
            }
        }
        bi.neg = neg;
        bi.normalize();
        Some(bi)
    }

    pub fn to_decimal_string(&self) -> String {
        if self.is_zero() {
            return "0".to_owned();
        }
        let mut tmp = self.limbs.clone();
        let mut chunks: Vec<u32> = Vec::new();
        const BASE: u64 = 1_000_000_000;
        while !tmp.is_empty() {
            let mut rem: u64 = 0;
            for limb in tmp.iter_mut().rev() {
                let cur = (rem << 32) | (*limb as u64);
                *limb = (cur / BASE) as u32;
                rem = cur % BASE;
            }
            while tmp.last() == Some(&0) {
                tmp.pop();
            }
            chunks.push(rem as u32);
        }
        let mut out = String::new();
        if self.neg {
            out.push('-');
        }
        if let Some(&first) = chunks.last() {
            out.push_str(&first.to_string());
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                use std::fmt::Write;
                let _ = write!(out, "{c:09}");
            }
        }
        out
    }

    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let mut acc = 0.0f64;
        let base = 4294967296.0f64;
        for &limb in self.limbs.iter().rev() {
            acc = acc * base + (limb as f64);
        }
        if self.neg { -acc } else { acc }
    }
}

pub(crate) fn install_bigint_builtins(_vm: &mut Vm) {}

pub(crate) fn parse_bigint_const(vm: &mut Vm, dec: &str) -> Value {
    let bi = BigIntVal::from_decimal_str(dec).unwrap_or_default();
    let id = vm.heap.alloc_bigint(bi);
    Value::from_bigint_id(id)
}

#[inline]
pub(crate) fn bigint_to_string(vm: &Vm, bid: u32) -> String {
    vm.heap.bigints[bid as usize].to_decimal_string()
}

#[inline]
pub(crate) fn bigint_is_truthy(vm: &Vm, bid: u32) -> bool {
    !vm.heap.bigints[bid as usize].is_zero()
}

#[inline]
pub(crate) fn bigint_strict_eq(vm: &Vm, a: u32, b: u32) -> bool {
    vm.heap.bigints[a as usize] == vm.heap.bigints[b as usize]
}

pub(crate) fn bigint_abstract_eq(vm: &Vm, a: Value, b: Value) -> bool {
    if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return bigint_strict_eq(vm, ba, bb);
    }
    false
}

#[inline]
pub(crate) fn bigint_hash_key(heap: &crate::heap::Heap, bid: u32) -> u64 {
    let mut h = rustc_hash::FxHasher::default();
    0x9e37_79b9_7f4a_7c15u64.hash(&mut h);
    heap.bigints[bid as usize].hash(&mut h);
    h.finish() | 2
}

pub(crate) fn bigint_add(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_sub(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_mul(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_div(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_mod(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_pow(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_bitand(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_bitor(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_bitxor(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_shl(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_shr(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_ushr(vm: &mut Vm, _a: Value, _b: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInts have no unsigned right shift, use >> instead"))
}

pub(crate) fn bigint_neg(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let mut bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].clone();
    if !bi.is_zero() {
        bi.neg = !bi.neg;
    }
    let id = vm.heap.alloc_bigint(bi);
    Ok(Value::from_bigint_id(id))
}

pub(crate) fn bigint_bitnot(vm: &mut Vm, _a: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_inc(vm: &mut Vm, _a: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_dec(vm: &mut Vm, _a: Value) -> Result<Value, Value> {
    Err(vm.throw_type_error("BigInt arithmetic pending"))
}

pub(crate) fn bigint_lt(vm: &mut Vm, _a: Value, _b: Value) -> Result<bool, Value> {
    Err(vm.throw_type_error("BigInt compare pending"))
}

pub(crate) fn bigint_lte(vm: &mut Vm, _a: Value, _b: Value) -> Result<bool, Value> {
    Err(vm.throw_type_error("BigInt compare pending"))
}

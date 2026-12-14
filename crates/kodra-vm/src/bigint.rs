//! Arbitrary-precision JavaScript `BigInt` value representation, arithmetic, and builtins.
//!
//! Shared ABI between `kodra-vm` (`Heap::bigints`, `TAG_BIGINT`), `typed_array.rs`
//! (`BigInt64Array`/`BigUint64Array`/`DataView.getBigInt64`), and `vm.rs` operators.

use crate::builtins;
use crate::heap::{map_key_hash, ObjKind, FLAG_HAS_OWN_META};
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::atoms;
use std::cmp::Ordering;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

/// Maximum bit length of a `BigInt` (1,048,576 bits = 32,768 `u32` limbs = 128 KiB).
/// Prevents OOM on expressions like `2n ** 1000000000n` or `1n << 100000000n`.
pub const MAX_BIGINT_BITS: usize = 1_048_576;

const MAX_SAFE_INTEGER_F64: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
const STORE_PRIM: &str = "\x01store:prim";

/// Error kind returned by `BigIntVal::from_js_string`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseBigIntErr {
    Syntax,
    Range,
}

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

#[inline]
fn trim_limbs(limbs: &mut Vec<u32>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

#[inline]
fn limbs_bit_len(limbs: &[u32]) -> usize {
    match limbs.last() {
        None => 0,
        Some(&top) => (limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
    }
}

#[inline]
fn check_bit_len(limbs: &[u32]) -> Result<(), &'static str> {
    if limbs_bit_len(limbs) > MAX_BIGINT_BITS {
        Err("Maximum BigInt size exceeded")
    } else {
        Ok(())
    }
}

/// Unsigned magnitude addition: `a + b`.
fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u64;
    for i in 0..n {
        let av = a.get(i).copied().unwrap_or(0) as u64;
        let bv = b.get(i).copied().unwrap_or(0) as u64;
        let sum = av + bv + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    trim_limbs(&mut out);
    out
}

/// Unsigned magnitude subtraction: `a - b` (requires `a >= b`).
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0i64;
    for i in 0..a.len() {
        let av = a[i] as i64;
        let bv = b.get(i).copied().unwrap_or(0) as i64;
        let diff = av - bv - borrow;
        if diff < 0 {
            out.push((diff + (1i64 << 32)) as u32);
            borrow = 1;
        } else {
            out.push(diff as u32);
            borrow = 0;
        }
    }
    debug_assert_eq!(borrow, 0);
    trim_limbs(&mut out);
    out
}

/// Signed addition helper avoiding clones on negation.
fn add_signed(
    a_neg: bool,
    a_limbs: &[u32],
    b_neg: bool,
    b_limbs: &[u32],
) -> Result<BigIntVal, &'static str> {
    if a_limbs.is_empty() {
        return Ok(BigIntVal {
            neg: if b_limbs.is_empty() { false } else { b_neg },
            limbs: b_limbs.to_vec(),
        });
    }
    if b_limbs.is_empty() {
        return Ok(BigIntVal {
            neg: a_neg,
            limbs: a_limbs.to_vec(),
        });
    }
    if a_neg == b_neg {
        let limbs = add_mag(a_limbs, b_limbs);
        check_bit_len(&limbs)?;
        Ok(BigIntVal { neg: a_neg, limbs })
    } else {
        match BigIntVal::cmp_mag(a_limbs, b_limbs) {
            Ordering::Equal => Ok(BigIntVal::zero()),
            Ordering::Greater => Ok(BigIntVal {
                neg: a_neg,
                limbs: sub_mag(a_limbs, b_limbs),
            }),
            Ordering::Less => Ok(BigIntVal {
                neg: b_neg,
                limbs: sub_mag(b_limbs, a_limbs),
            }),
        }
    }
}

/// Unsigned magnitude multiplication: schoolbook `O(n * m)` with `u64` accumulator.
fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        let ai = ai as u64;
        if ai == 0 {
            continue;
        }
        let mut carry = 0u64;
        for (j, &bj) in b.iter().enumerate() {
            let prod = ai * (bj as u64) + (out[i + j] as u64) + carry;
            out[i + j] = prod as u32;
            carry = prod >> 32;
        }
        out[i + b.len()] = carry as u32;
    }
    trim_limbs(&mut out);
    out
}

/// Unsigned magnitude division with remainder: `(u / v, u % v)` (requires `!v.is_empty()`).
///
/// Uses a fast single-limb `u64` division path when `v.len() == 1` and Knuth's Algorithm D
/// (TAOCP Vol. 2 §4.3.1) in base `2^32` for multi-limb divisors.
fn div_rem_mag(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    debug_assert!(!v.is_empty());
    match BigIntVal::cmp_mag(u, v) {
        Ordering::Less => return (Vec::new(), u.to_vec()),
        Ordering::Equal => return (vec![1], Vec::new()),
        Ordering::Greater => {}
    }

    // Fast path: single-limb divisor
    if v.len() == 1 {
        let d = v[0] as u64;
        let mut q = vec![0u32; u.len()];
        let mut rem = 0u64;
        for i in (0..u.len()).rev() {
            let cur = (rem << 32) | (u[i] as u64);
            q[i] = (cur / d) as u32;
            rem = cur % d;
        }
        trim_limbs(&mut q);
        let r = if rem == 0 { Vec::new() } else { vec![rem as u32] };
        return (q, r);
    }

    // Knuth Algorithm D (n >= 2, u.len() >= n)
    let n = v.len();
    let m = u.len() - n;
    let shift = v[n - 1].leading_zeros();

    // D1: Normalize divisor & dividend so MSB of vn[n - 1] is 1.
    let mut vn = vec![0u32; n];
    let mut un = vec![0u32; m + n + 1];
    if shift == 0 {
        vn.copy_from_slice(v);
        un[..m + n].copy_from_slice(u);
    } else {
        let rshift = 32 - shift;
        let mut carry = 0u32;
        for i in 0..n {
            vn[i] = (v[i] << shift) | carry;
            carry = v[i] >> rshift;
        }
        let mut ucarry = 0u32;
        for i in 0..(m + n) {
            un[i] = (u[i] << shift) | ucarry;
            ucarry = u[i] >> rshift;
        }
        un[m + n] = ucarry;
    }

    let v_hi = vn[n - 1] as u64;
    let v_lo = vn[n - 2] as u64;
    let mut q = vec![0u32; m + 1];

    // D2: Main loop from j = m down to 0
    for j in (0..=m).rev() {
        // D3: Compute trial quotient digit qhat and remainder rhat
        let u_hi = ((un[j + n] as u64) << 32) | (un[j + n - 1] as u64);
        let (mut qhat, mut rhat) = if un[j + n] == vn[n - 1] {
            ((1u64 << 32) - 1, (un[j + n - 1] as u64) + v_hi)
        } else {
            (u_hi / v_hi, u_hi % v_hi)
        };
        let u_lo = un[j + n - 2] as u64;
        while rhat < (1u64 << 32) && qhat * v_lo > ((rhat << 32) | u_lo) {
            qhat -= 1;
            rhat += v_hi;
        }

        // D4: Multiply and subtract `qhat * vn` from `un[j..=j+n]`
        let mut k = 0u64;
        let mut borrow = 0i64;
        for i in 0..n {
            let p = qhat * (vn[i] as u64) + k;
            k = p >> 32;
            let diff = (un[j + i] as i64) - ((p as u32) as i64) - borrow;
            if diff < 0 {
                un[j + i] = (diff + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                un[j + i] = diff as u32;
                borrow = 0;
            }
        }
        let diff_top = (un[j + n] as i64) - (k as i64) - borrow;
        let underflow = diff_top < 0;
        un[j + n] = diff_top as u32;

        // D5/D6: If subtracted too much, decrement qhat and add vn back
        if underflow {
            qhat -= 1;
            let mut carry = 0u64;
            for i in 0..n {
                let sum = (un[j + i] as u64) + (vn[i] as u64) + carry;
                un[j + i] = sum as u32;
                carry = sum >> 32;
            }
            un[j + n] = un[j + n].wrapping_add(carry as u32);
        }

        q[j] = qhat as u32;
    }

    // D8: Unnormalize remainder `un[0..n] >> shift`
    let mut r = vec![0u32; n];
    if shift == 0 {
        r.copy_from_slice(&un[..n]);
    } else {
        let lshift = 32 - shift;
        for i in 0..(n - 1) {
            r[i] = (un[i] >> shift) | (un[i + 1] << lshift);
        }
        r[n - 1] = un[n - 1] >> shift;
    }

    trim_limbs(&mut q);
    trim_limbs(&mut r);
    (q, r)
}

/// Shift non-empty magnitude limbs left by `shift` bits.
fn shl_mag(limbs: &[u32], shift: usize) -> Vec<u32> {
    if limbs.is_empty() || shift == 0 {
        return limbs.to_vec();
    }
    let word_shift = shift / 32;
    let bit_shift = (shift % 32) as u32;
    let mut out = vec![0u32; limbs.len() + word_shift + usize::from(bit_shift != 0)];
    if bit_shift == 0 {
        out[word_shift..word_shift + limbs.len()].copy_from_slice(limbs);
    } else {
        let rshift = 32 - bit_shift;
        let mut carry = 0u32;
        for (i, &w) in limbs.iter().enumerate() {
            out[word_shift + i] = (w << bit_shift) | carry;
            carry = w >> rshift;
        }
        out[word_shift + limbs.len()] = carry;
    }
    trim_limbs(&mut out);
    out
}

/// Truncate magnitude limbs to lowest `bits` bits (where `bits > 0`).
fn trunc_mag_bits(limbs: &[u32], bits: u64) -> Vec<u32> {
    if limbs.is_empty() || bits == 0 {
        return Vec::new();
    }
    let full_limbs = (bits / 32) as usize;
    let rem_bits = (bits % 32) as u32;
    let take_full = full_limbs.min(limbs.len());
    let mut out = Vec::with_capacity(take_full + usize::from(rem_bits > 0));
    out.extend_from_slice(&limbs[..take_full]);
    if rem_bits > 0 && full_limbs < limbs.len() {
        let mask = (1u32 << rem_bits) - 1;
        out.push(limbs[full_limbs] & mask);
    }
    trim_limbs(&mut out);
    out
}

/// Compute `2^bits - m` for `0 < m < 2^bits` (requires `bits <= MAX_BIGINT_BITS`).
fn two_complement_mag(m: &[u32], bits: u64) -> Vec<u32> {
    debug_assert!(!m.is_empty() && bits > 0);
    let total_limbs = bits.div_ceil(32) as usize;
    let rem_bits = (bits % 32) as u32;
    let mut out = vec![0u32; total_limbs];
    let mut carry = 1u64;
    for (i, slot) in out.iter_mut().enumerate() {
        let limb = m.get(i).copied().unwrap_or(0);
        let raw = (!limb) as u64 + carry;
        *slot = raw as u32;
        carry = raw >> 32;
    }
    if rem_bits > 0 {
        let mask = (1u32 << rem_bits) - 1;
        out[total_limbs - 1] &= mask;
    }
    trim_limbs(&mut out);
    out
}

/// ECMA-262 `WhiteSpace` | `LineTerminator` code points (exact spec table; excludes U+0085/U+180E, includes U+FEFF).
#[inline]
fn is_js_whitespace(c: char) -> bool {
    matches!(
        c,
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

#[derive(Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
}

fn bitwise_op(a: &BigIntVal, b: &BigIntVal, op: BitOp) -> Result<BigIntVal, &'static str> {
    if a.is_zero() && b.is_zero() {
        return Ok(BigIntVal::zero());
    }
    let len = a.limbs.len().max(b.limbs.len());
    let sign_a = if a.neg { u32::MAX } else { 0u32 };
    let sign_b = if b.neg { u32::MAX } else { 0u32 };
    let res_neg = match op {
        BitOp::And => (sign_a & sign_b) != 0,
        BitOp::Or => (sign_a | sign_b) != 0,
        BitOp::Xor => (sign_a ^ sign_b) != 0,
    };

    let mut carry_a = u64::from(a.neg);
    let mut carry_b = u64::from(b.neg);
    let mut res = Vec::with_capacity(len + 1);
    for i in 0..len {
        let la = a.limbs.get(i).copied().unwrap_or(0);
        let tc_a = if a.neg {
            let raw = (!la) as u64 + carry_a;
            carry_a = raw >> 32;
            raw as u32
        } else {
            la
        };
        let lb = b.limbs.get(i).copied().unwrap_or(0);
        let tc_b = if b.neg {
            let raw = (!lb) as u64 + carry_b;
            carry_b = raw >> 32;
            raw as u32
        } else {
            lb
        };
        let combined = match op {
            BitOp::And => tc_a & tc_b,
            BitOp::Or => tc_a | tc_b,
            BitOp::Xor => tc_a ^ tc_b,
        };
        res.push(combined);
    }

    if res_neg {
        let mut carry = 1u64;
        for limb in &mut res {
            let raw = (!*limb) as u64 + carry;
            *limb = raw as u32;
            carry = raw >> 32;
        }
        if carry != 0 {
            res.push(carry as u32);
        }
    }

    trim_limbs(&mut res);
    check_bit_len(&res)?;
    let neg = if res.is_empty() { false } else { res_neg };
    Ok(BigIntVal { neg, limbs: res })
}

/// Parse validated non-empty decimal digits (already stripped of leading zeros) into limbs.
fn parse_decimal_digits_into_limbs(digits: &str, enforce_limit: bool) -> Result<Vec<u32>, ParseBigIntErr> {
    if digits.is_empty() {
        return Ok(Vec::new());
    }
    if enforce_limit {
        // log2(10) ≈ 3.321928: if `(digits.len() - 1) * 3321928 / 1_000_000 >= MAX_BIGINT_BITS`
        // then value >= 10^(len-1) >= 2^MAX_BIGINT_BITS, definitely > MAX_BIGINT_BITS bits.
        let min_bits = ((digits.len() - 1) as u128 * 3_321_928) / 1_000_000;
        if min_bits >= MAX_BIGINT_BITS as u128 {
            return Err(ParseBigIntErr::Range);
        }
    }
    let bytes = digits.as_bytes();
    let mut limbs: Vec<u32> = Vec::with_capacity((digits.len() / 9) + 1);
    let mut idx = 0usize;
    while idx < bytes.len() {
        let chunk_len = (bytes.len() - idx).min(9);
        let mut chunk_val = 0u64;
        let mut mul = 1u64;
        for &b in &bytes[idx..idx + chunk_len] {
            chunk_val = chunk_val * 10 + (b - b'0') as u64;
            mul *= 10;
        }
        idx += chunk_len;

        let mut carry = chunk_val;
        for limb in &mut limbs {
            let prod = (*limb as u64) * mul + carry;
            *limb = prod as u32;
            carry = prod >> 32;
        }
        if carry != 0 {
            limbs.push(carry as u32);
        }
    }
    trim_limbs(&mut limbs);
    if enforce_limit && limbs_bit_len(&limbs) > MAX_BIGINT_BITS {
        return Err(ParseBigIntErr::Range);
    }
    Ok(limbs)
}

impl Ord for BigIntVal {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.neg != other.neg {
            return if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        if self.neg {
            Self::cmp_mag(&other.limbs, &self.limbs)
        } else {
            Self::cmp_mag(&self.limbs, &other.limbs)
        }
    }
}

impl PartialOrd for BigIntVal {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl BigIntVal {
    #[inline]
    pub const fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    #[inline]
    pub fn normalize(&mut self) {
        trim_limbs(&mut self.limbs);
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn bit_len(&self) -> usize {
        limbs_bit_len(&self.limbs)
    }

    #[inline]
    pub fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
        match a.len().cmp(&b.len()) {
            Ordering::Equal => {
                for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                    match x.cmp(&y) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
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

    /// Exact conversion of a finite integer IEEE-754 `f64` into a `BigIntVal`.
    /// Returns `None` for `NaN`, `±Infinity`, or non-integer values.
    pub fn from_f64_exact(f: f64) -> Option<Self> {
        if !f.is_finite() || f.fract() != 0.0 {
            return None;
        }
        if f == 0.0 {
            return Some(Self::zero());
        }
        let bits = f.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7FF) as i32;
        // Any finite non-zero integer has |f| >= 1.0, so exp_bits >= 1023 (normal float).
        let mantissa = (1u64 << 52) | (bits & 0x000F_FFFF_FFFF_FFFF);
        let shift = exp_bits - 1023 - 52;
        let mut bi = if shift < 0 {
            let r = (-shift) as u32;
            debug_assert!(r <= 52);
            if (mantissa & ((1u64 << r) - 1)) != 0 {
                return None;
            }
            Self::from_u64(mantissa >> r)
        } else if shift == 0 {
            Self::from_u64(mantissa)
        } else {
            let base = Self::from_u64(mantissa);
            Self {
                neg: false,
                limbs: shl_mag(&base.limbs, shift as usize),
            }
        };
        bi.neg = neg;
        bi.normalize();
        Some(bi)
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
        let stripped = digits.trim_start_matches('0');
        let limbs = parse_decimal_digits_into_limbs(stripped, false).ok()?;
        let mut bi = Self { neg, limbs };
        bi.normalize();
        Some(bi)
    }

    /// ECMA-262 §7.1.14 `StringToBigInt` / `StringIntegerLiteral`.
    ///
    /// Supports JS whitespace trimming, empty string -> `0n`, decimal with optional `+`/`-`,
    /// and unsigned `0b`/`0B`, `0o`/`0O`, `0x`/`0X` prefixed literals. Rejects signed radix
    /// strings, underscores, decimal points, exponents, and trailing `n` with `Syntax`.
    pub fn from_js_string(s: &str) -> Result<Self, ParseBigIntErr> {
        let trimmed = s.trim_matches(is_js_whitespace);
        if trimmed.is_empty() {
            return Ok(Self::zero());
        }

        // Prefixed binary / octal / hex (NO leading sign allowed per ECMA-262!)
        if let Some(bin) = trimmed.strip_prefix("0b").or_else(|| trimmed.strip_prefix("0B")) {
            if bin.is_empty() || !bin.bytes().all(|b| b == b'0' || b == b'1') {
                return Err(ParseBigIntErr::Syntax);
            }
            let stripped = bin.trim_start_matches('0');
            if stripped.is_empty() {
                return Ok(Self::zero());
            }
            if stripped.len() > MAX_BIGINT_BITS {
                return Err(ParseBigIntErr::Range);
            }
            let nlimbs = stripped.len().div_ceil(32);
            let mut limbs = vec![0u32; nlimbs];
            let bytes = stripped.as_bytes();
            for (bit_pos, &b) in bytes.iter().rev().enumerate() {
                if b == b'1' {
                    limbs[bit_pos / 32] |= 1u32 << (bit_pos % 32);
                }
            }
            trim_limbs(&mut limbs);
            return Ok(Self { neg: false, limbs });
        }

        if let Some(oct) = trimmed.strip_prefix("0o").or_else(|| trimmed.strip_prefix("0O")) {
            if oct.is_empty() || !oct.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
                return Err(ParseBigIntErr::Syntax);
            }
            let stripped = oct.trim_start_matches('0');
            if stripped.is_empty() {
                return Ok(Self::zero());
            }
            // Exact bit length of octal integer with leading digit `d0` and length `L`:
            // (L - 1) * 3 + (32 - (d0 as u32).leading_zeros())
            let d0 = (stripped.as_bytes()[0] - b'0') as u32;
            let exact_bits = (stripped.len() - 1)
                .saturating_mul(3)
                .saturating_add((32 - d0.leading_zeros()) as usize);
            if exact_bits > MAX_BIGINT_BITS {
                return Err(ParseBigIntErr::Range);
            }
            let mut limbs: Vec<u32> = Vec::with_capacity(exact_bits.div_ceil(32));
            let bytes = stripped.as_bytes();
            let mut idx = 0usize;
            while idx < bytes.len() {
                let chunk_len = (bytes.len() - idx).min(10); // 8^10 = 2^30 < 2^32
                let mut val = 0u64;
                for &b in &bytes[idx..idx + chunk_len] {
                    val = (val << 3) | ((b - b'0') as u64);
                }
                let shift = (chunk_len * 3) as u32;
                idx += chunk_len;

                let mut carry = val;
                for limb in &mut limbs {
                    let prod = ((*limb as u64) << shift) | carry;
                    *limb = prod as u32;
                    carry = prod >> 32;
                }
                if carry != 0 {
                    limbs.push(carry as u32);
                }
            }
            trim_limbs(&mut limbs);
            return Ok(Self { neg: false, limbs });
        }

        if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(ParseBigIntErr::Syntax);
            }
            let stripped = hex.trim_start_matches('0');
            if stripped.is_empty() {
                return Ok(Self::zero());
            }
            let d0 = match stripped.as_bytes()[0] {
                b'0'..=b'9' => (stripped.as_bytes()[0] - b'0') as u32,
                b'a'..=b'f' => (stripped.as_bytes()[0] - b'a' + 10) as u32,
                b'A'..=b'F' => (stripped.as_bytes()[0] - b'A' + 10) as u32,
                _ => unreachable!(),
            };
            let exact_bits = (stripped.len() - 1)
                .saturating_mul(4)
                .saturating_add((32 - d0.leading_zeros()) as usize);
            if exact_bits > MAX_BIGINT_BITS {
                return Err(ParseBigIntErr::Range);
            }
            let nlimbs = stripped.len().div_ceil(8);
            let mut limbs = vec![0u32; nlimbs];
            let bytes = stripped.as_bytes();
            for (nib_pos, &b) in bytes.iter().rev().enumerate() {
                let d = match b {
                    b'0'..=b'9' => (b - b'0') as u32,
                    b'a'..=b'f' => (b - b'a' + 10) as u32,
                    b'A'..=b'F' => (b - b'A' + 10) as u32,
                    _ => unreachable!(),
                };
                limbs[nib_pos / 8] |= d << ((nib_pos % 8) * 4);
            }
            trim_limbs(&mut limbs);
            return Ok(Self { neg: false, limbs });
        }

        // Decimal with optional single '+' or '-' sign (no whitespace after sign)
        let (neg, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = trimmed.strip_prefix('+') {
            (false, rest)
        } else {
            (false, trimmed)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseBigIntErr::Syntax);
        }
        let stripped = digits.trim_start_matches('0');
        let limbs = parse_decimal_digits_into_limbs(stripped, true)?;
        let mut bi = Self { neg, limbs };
        bi.normalize();
        Ok(bi)
    }

    pub fn to_decimal_string(&self) -> String {
        self.to_str_radix(10)
    }

    /// Format this `BigInt` in any radix `2..=36` (lowercase digits `'0'-'9'`, `'a'-'z'`).
    pub fn to_str_radix(&self, radix: u32) -> String {
        debug_assert!((2..=36).contains(&radix));
        if self.is_zero() {
            return "0".to_owned();
        }

        // Ultra-fast direct limb paths for radix 16 and radix 2
        if radix == 16 {
            let mut out = String::with_capacity(self.limbs.len() * 8 + usize::from(self.neg));
            if self.neg {
                out.push('-');
            }
            let top = *self.limbs.last().unwrap();
            let _ = write!(out, "{top:x}");
            for &w in self.limbs[..self.limbs.len() - 1].iter().rev() {
                let _ = write!(out, "{w:08x}");
            }
            return out;
        }
        if radix == 2 {
            let mut out = String::with_capacity(self.bit_len() + usize::from(self.neg));
            if self.neg {
                out.push('-');
            }
            let top = *self.limbs.last().unwrap();
            let _ = write!(out, "{top:b}");
            for &w in self.limbs[..self.limbs.len() - 1].iter().rev() {
                let _ = write!(out, "{w:032b}");
            }
            return out;
        }

        // Largest power `radix^chunk_digits <= u32::MAX` (strictly < 2^32 so u64 div never overflows)
        let r64 = radix as u64;
        let mut base = r64;
        let mut chunk_digits = 1usize;
        while base * r64 <= u32::MAX as u64 {
            base *= r64;
            chunk_digits += 1;
        }

        let mut tmp = self.limbs.clone();
        let mut chunks: Vec<u32> = Vec::with_capacity(tmp.len() + 1);
        while !tmp.is_empty() {
            let mut rem = 0u64;
            for limb in tmp.iter_mut().rev() {
                let cur = (rem << 32) | (*limb as u64);
                *limb = (cur / base) as u32;
                rem = cur % base;
            }
            trim_limbs(&mut tmp);
            chunks.push(rem as u32);
        }

        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let mut out = String::with_capacity(chunks.len() * chunk_digits + usize::from(self.neg));
        if self.neg {
            out.push('-');
        }
        let mut buf = [0u8; 32];
        if let Some(&first) = chunks.last() {
            let mut v = first;
            let mut n = 0usize;
            if v == 0 {
                buf[0] = b'0';
                n = 1;
            } else {
                while v > 0 {
                    buf[n] = DIGITS[(v % radix) as usize];
                    v /= radix;
                    n += 1;
                }
            }
            for &ch in buf[..n].iter().rev() {
                out.push(ch as char);
            }
            for &c in chunks[..chunks.len() - 1].iter().rev() {
                let mut v = c;
                for slot in &mut buf[..chunk_digits] {
                    *slot = DIGITS[(v % radix) as usize];
                    v /= radix;
                }
                for &ch in buf[..chunk_digits].iter().rev() {
                    out.push(ch as char);
                }
            }
        }
        out
    }

    /// Exact IEEE-754 round-to-nearest-even conversion to `f64`.
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let bits = self.bit_len();
        if bits > 1024 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if bits <= 53 {
            let lo = self.limbs[0] as u64;
            let hi = self.limbs.get(1).copied().unwrap_or(0) as u64;
            let val = (lo | (hi << 32)) as f64;
            return if self.neg { -val } else { val };
        }

        // Extract top 53 bits, round bit (bit `bits - 54`), and sticky bit (any bit < `bits - 54`).
        let get_bit = |pos: usize| -> bool {
            let limb = self.limbs.get(pos / 32).copied().unwrap_or(0);
            ((limb >> (pos % 32)) & 1) != 0
        };
        let mut mantissa = 0u64;
        let top_start = bits - 53;
        for i in 0..53 {
            if get_bit(top_start + i) {
                mantissa |= 1u64 << i;
            }
        }
        let round_pos = bits - 54;
        let round_bit = get_bit(round_pos);
        let sticky = {
            let full_limbs = round_pos / 32;
            let rem_bits = (round_pos % 32) as u32;
            let mut any = self.limbs[..full_limbs].iter().any(|&w| w != 0);
            if !any && rem_bits > 0 {
                let mask = (1u32 << rem_bits) - 1;
                any = (self.limbs[full_limbs] & mask) != 0;
            }
            any
        };

        let round_up = round_bit && (sticky || (mantissa & 1) != 0);
        let mut m = mantissa + u64::from(round_up);
        let mut exp = (bits - 1) as i32;
        if m == (1u64 << 53) {
            m >>= 1;
            exp += 1;
        }
        if exp > 1023 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let sign = if self.neg { 1u64 << 63 } else { 0 };
        let exp_bits = ((exp + 1023) as u64) << 52;
        let frac = m & ((1u64 << 52) - 1);
        f64::from_bits(sign | exp_bits | frac)
    }

    /// Exact mathematical comparison between a `BigIntVal` and any IEEE-754 `f64`
    /// (zero precision loss even for numbers `> 2^53`). Returns `None` for `NaN`.
    pub fn cmp_f64(&self, f: f64) -> Option<Ordering> {
        if f.is_nan() {
            return None;
        }
        if f.is_infinite() {
            return Some(if f.is_sign_positive() {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        if f == 0.0 {
            return Some(if self.is_zero() {
                Ordering::Equal
            } else if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        let f_neg = f.is_sign_negative();
        if self.is_zero() {
            return Some(if f_neg {
                Ordering::Greater
            } else {
                Ordering::Less
            });
        }
        if self.neg != f_neg {
            return Some(if self.neg {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }

        // Same sign, both non-zero, `f` finite: compare magnitudes then reverse if negative.
        let abs_f = f.abs();
        let mag_cmp = if abs_f < 1.0 {
            // |self| >= 1 > |f|
            Ordering::Greater
        } else {
            let exp_bits = ((abs_f.to_bits() >> 52) & 0x7FF) as i32;
            let trunc_bits = (exp_bits - 1023 + 1) as usize;
            let self_bits = self.bit_len();
            if self_bits != trunc_bits {
                self_bits.cmp(&trunc_bits)
            } else {
                let trunc_bi = Self::from_f64_exact(abs_f.trunc()).unwrap();
                match Self::cmp_mag(&self.limbs, &trunc_bi.limbs) {
                    Ordering::Equal if abs_f.fract() != 0.0 => Ordering::Less,
                    ord => ord,
                }
            }
        };
        Some(if self.neg { mag_cmp.reverse() } else { mag_cmp })
    }

    #[inline]
    pub fn eq_f64(&self, f: f64) -> bool {
        self.cmp_f64(f) == Some(Ordering::Equal)
    }

    #[inline]
    pub fn negate(&self) -> Self {
        if self.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                limbs: self.limbs.clone(),
            }
        }
    }

    pub fn add_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        add_signed(self.neg, &self.limbs, rhs.neg, &rhs.limbs)
    }

    pub fn sub_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        let rhs_neg = if rhs.is_zero() { false } else { !rhs.neg };
        add_signed(self.neg, &self.limbs, rhs_neg, &rhs.limbs)
    }

    pub fn mul_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        if self.bit_len() + rhs.bit_len() - 1 > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let limbs = mul_mag(&self.limbs, &rhs.limbs);
        check_bit_len(&limbs)?;
        Ok(Self {
            neg: self.neg ^ rhs.neg,
            limbs,
        })
    }

    /// Truncating division and remainder (`q` truncates toward zero, `r` has sign of `self`).
    pub fn div_rem(&self, rhs: &Self) -> Result<(Self, Self), &'static str> {
        if rhs.is_zero() {
            return Err("Division by zero");
        }
        if self.is_zero() {
            return Ok((Self::zero(), Self::zero()));
        }
        let (q_limbs, r_limbs) = div_rem_mag(&self.limbs, &rhs.limbs);
        let mut q = Self {
            neg: self.neg ^ rhs.neg,
            limbs: q_limbs,
        };
        q.normalize();
        let mut r = Self {
            neg: self.neg,
            limbs: r_limbs,
        };
        r.normalize();
        Ok((q, r))
    }

    pub fn pow_checked(&self, exp: &Self) -> Result<Self, &'static str> {
        if exp.neg {
            return Err("Exponent must be positive");
        }
        if exp.is_zero() {
            return Ok(Self::from_u64(1));
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        if self.limbs.len() == 1 && self.limbs[0] == 1 {
            let neg = self.neg && (exp.limbs[0] & 1) != 0;
            return Ok(Self {
                neg,
                limbs: vec![1],
            });
        }
        // Now |self| >= 2 and exp >= 1.
        if exp.limbs.len() > 1 || exp.limbs[0] as usize > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let e = exp.limbs[0] as u64;
        if ((self.bit_len() - 1) as u64).saturating_mul(e) >= MAX_BIGINT_BITS as u64 {
            return Err("Maximum BigInt size exceeded");
        }

        let mut result = Self::from_u64(1);
        let mut base = self.clone();
        let mut p = e;
        while p > 0 {
            if (p & 1) != 0 {
                result = result.mul_checked(&base)?;
            }
            p >>= 1;
            if p > 0 {
                base = base.mul_checked(&base)?;
            }
        }
        Ok(result)
    }

    pub fn bitand(&self, rhs: &Self) -> Result<Self, &'static str> {
        bitwise_op(self, rhs, BitOp::And)
    }

    pub fn bitor(&self, rhs: &Self) -> Result<Self, &'static str> {
        bitwise_op(self, rhs, BitOp::Or)
    }

    pub fn bitxor(&self, rhs: &Self) -> Result<Self, &'static str> {
        bitwise_op(self, rhs, BitOp::Xor)
    }

    /// Two's-complement bitwise NOT: `~x == -(x + 1)`.
    pub fn bitnot(&self) -> Result<Self, &'static str> {
        let plus_one = self.add_checked(&Self::from_u64(1))?;
        Ok(plus_one.negate())
    }

    fn shl_pos(&self, shift_mag: &[u32]) -> Result<Self, &'static str> {
        if self.is_zero() || shift_mag.is_empty() {
            return Ok(self.clone());
        }
        if shift_mag.len() > 1 {
            return Err("Maximum BigInt size exceeded");
        }
        let k = shift_mag[0] as usize;
        if self.bit_len().saturating_add(k) > MAX_BIGINT_BITS {
            return Err("Maximum BigInt size exceeded");
        }
        let limbs = shl_mag(&self.limbs, k);
        Ok(Self {
            neg: self.neg,
            limbs,
        })
    }

    /// Arithmetic right shift by positive magnitude `shift_mag` (floor division by `2^k`).
    fn shr_pos(&self, shift_mag: &[u32]) -> Self {
        if self.is_zero() || shift_mag.is_empty() {
            return self.clone();
        }
        let self_bits = self.bit_len();
        if shift_mag.len() > 1 || (shift_mag[0] as usize) >= self_bits {
            return if self.neg {
                Self::from_i64(-1)
            } else {
                Self::zero()
            };
        }
        let k = shift_mag[0] as usize;
        let word_shift = k / 32;
        let bit_shift = (k % 32) as u32;

        let new_len = self.limbs.len() - word_shift;
        let mut mag = vec![0u32; new_len];
        if bit_shift == 0 {
            mag.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            let lshift = 32 - bit_shift;
            for i in 0..(new_len - 1) {
                mag[i] = (self.limbs[word_shift + i] >> bit_shift)
                    | (self.limbs[word_shift + i + 1] << lshift);
            }
            mag[new_len - 1] = self.limbs[self.limbs.len() - 1] >> bit_shift;
        }
        trim_limbs(&mut mag);

        if self.neg {
            let mut has_rem = self.limbs[..word_shift].iter().any(|&w| w != 0);
            if !has_rem && bit_shift > 0 {
                let mask = (1u32 << bit_shift) - 1;
                has_rem = (self.limbs[word_shift] & mask) != 0;
            }
            if has_rem {
                mag = add_mag(&mag, &[1]);
            }
        }

        let mut res = Self {
            neg: self.neg,
            limbs: mag,
        };
        res.normalize();
        res
    }

    pub fn shl_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        if rhs.neg {
            Ok(self.shr_pos(&rhs.limbs))
        } else {
            self.shl_pos(&rhs.limbs)
        }
    }

    pub fn shr_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() {
            return Ok(self.clone());
        }
        if rhs.neg {
            self.shl_pos(&rhs.limbs)
        } else {
            Ok(self.shr_pos(&rhs.limbs))
        }
    }

    /// `BigInt.asUintN(bits, x)`: `x mod 2^bits` in `[0, 2^bits - 1]`.
    pub fn as_uint_n(bits: u64, x: &Self) -> Result<Self, &'static str> {
        if bits == 0 || x.is_zero() {
            return Ok(Self::zero());
        }
        if !x.neg {
            if bits >= x.bit_len() as u64 {
                return Ok(x.clone());
            }
            return Ok(Self {
                neg: false,
                limbs: trunc_mag_bits(&x.limbs, bits),
            });
        }
        if bits > MAX_BIGINT_BITS as u64 {
            return Err("Maximum BigInt size exceeded");
        }
        let m = trunc_mag_bits(&x.limbs, bits);
        if m.is_empty() {
            return Ok(Self::zero());
        }
        Ok(Self {
            neg: false,
            limbs: two_complement_mag(&m, bits),
        })
    }

    /// `BigInt.asIntN(bits, x)`: signed `bits`-bit two's-complement wrap in `[-2^(bits-1), 2^(bits-1) - 1]`.
    pub fn as_int_n(bits: u64, x: &Self) -> Result<Self, &'static str> {
        if bits == 0 || x.is_zero() {
            return Ok(Self::zero());
        }
        // If `bits > x.bit_len()`, `x` already strictly fits inside `(-2^(bits-1), 2^(bits-1))`.
        // Handles huge `bits` like `2^53 - 1` with zero allocation!
        if bits > x.bit_len() as u64 {
            return Ok(x.clone());
        }
        let u = Self::as_uint_n(bits, x)?;
        if u.is_zero() {
            return Ok(Self::zero());
        }
        let sign_limb = ((bits - 1) / 32) as usize;
        let sign_bit = ((bits - 1) % 32) as u32;
        let is_neg = (u.limbs.get(sign_limb).copied().unwrap_or(0) & (1u32 << sign_bit)) != 0;
        if !is_neg {
            return Ok(u);
        }
        let mag = two_complement_mag(&u.limbs, bits);
        let mut res = Self {
            neg: true,
            limbs: mag,
        };
        res.normalize();
        Ok(res)
    }
}

// ---------- Boxed Primitive Helpers (shared `\x01store:prim` protocol with `builtins.rs`) ----------

#[inline]
fn unbox_primitive_readonly(vm: &Vm, v: Value) -> Option<Value> {
    let oid = v.as_obj_id()?;
    if (vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) == 0 {
        return None;
    }
    let atom = vm.interner.lookup(STORE_PRIM)?;
    let map_oid = vm.get_global(atom)?.as_obj_id()?;
    let map_obj = vm.heap.objects[map_oid as usize];
    if map_obj.kind != ObjKind::Map {
        return None;
    }
    let kv = Value::from_int(oid as i32);
    let kh = map_key_hash(&vm.heap, kv);
    let m = &vm.heap.maps[map_obj.extra as usize];
    m.index.get(&kh).map(|&idx| m.entries[idx].1)
}

/// ECMA-262 §21.2.3 `thisBigIntValue(value)`: returns the underlying BigInt ID or throws `TypeError`.
fn this_bigint_value(vm: &mut Vm, val: Value, method: &str) -> Result<u32, Value> {
    if let Some(bid) = val.as_bigint_id() {
        return Ok(bid);
    }
    if let Some(prim) = unbox_primitive_readonly(vm, val) {
        if let Some(bid) = prim.as_bigint_id() {
            return Ok(bid);
        }
    }
    Err(vm.throw_type_error(format!(
        "BigInt.prototype.{method} requires that 'this' be a BigInt"
    )))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrimHint {
    Default,
    Number,
    String,
}

/// Look up property `atom` along the prototype chain starting at `start_oid`, invoking getters with `recv`.
fn get_prop_from_proto_chain(
    vm: &mut Vm,
    start_oid: u32,
    recv: Value,
    atom: kodra_ast::Atom,
) -> Result<Value, Value> {
    let mut cur = start_oid;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)).cloned() {
            return if let Some(g) = acc.getter {
                vm.call_value(g, recv, &[])
            } else {
                Ok(Value::UNDEFINED)
            };
        }
        if let Some(v) = vm.heap.get_own_prop(cur, atom) {
            return Ok(v);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(Value::UNDEFINED)
}

/// ECMA-262 `ToPrimitive(val, hint)` with exact `"default"`/`"number"`/`"string"` hint support
/// and compatibility unboxing for boxed `Object(1n)` wrappers.
fn to_primitive_with_hint(vm: &mut Vm, val: Value, hint: PrimHint) -> Result<Value, Value> {
    let Some(oid) = val.as_obj_id() else {
        return Ok(val);
    };

    // Check `[Symbol.toPrimitive]` explicitly so `PrimHint::Default` passes `"default"` (exact ES spec).
    let to_prim_atom = builtins::sym_key_atom(vm, builtins::SYM_TO_PRIMITIVE);
    let mut exotic = get_prop_from_proto_chain(vm, oid, val, to_prim_atom)?;
    if exotic.is_undefined() {
        // Legacy fallback `"Symbol(Symbol.toPrimitive)"` if set via legacy key
        if let Some(legacy_atom) = vm.interner.lookup("Symbol(Symbol.toPrimitive)") {
            exotic = get_prop_from_proto_chain(vm, oid, val, legacy_atom)?;
        }
    }
    // Compatibility: if `Object(1n)` was boxed onto `object_proto` by `builtins.rs`, check `bigint_proto` too.
    let is_unwired_boxed_bigint = unbox_primitive_readonly(vm, val).is_some_and(Value::is_bigint)
        && vm.heap.bigint_proto != INVALID_OBJ
        && vm.heap.get_proto(oid) == vm.heap.object_proto;

    if exotic.is_undefined() && is_unwired_boxed_bigint {
        exotic = get_prop_from_proto_chain(vm, vm.heap.bigint_proto, val, to_prim_atom)?;
    }
    if !exotic.is_nullish() {
        if !builtins::is_callable(vm, exotic) {
            return Err(vm.throw_type_error("Symbol.toPrimitive property is not a function"));
        }
        let hint_str = match hint {
            PrimHint::Default => "default",
            PrimHint::Number => "number",
            PrimHint::String => "string",
        };
        let hint_val = Value::from_str_id(vm.heap.alloc_str(hint_str));
        let res = vm.call_value(exotic, val, &[hint_val])?;
        if res.is_obj() {
            return Err(vm.throw_type_error("Cannot convert object to primitive value"));
        }
        return Ok(res);
    }

    if is_unwired_boxed_bigint {
        let order = if hint == PrimHint::String {
            [atoms::TO_STRING, atoms::VALUE_OF]
        } else {
            [atoms::VALUE_OF, atoms::TO_STRING]
        };
        for method_atom in order {
            let m = if vm.heap.get_own_prop(oid, method_atom).is_some()
                || vm.heap.accessors.contains_key(&(oid, method_atom))
            {
                get_prop_from_proto_chain(vm, oid, val, method_atom)?
            } else {
                get_prop_from_proto_chain(vm, vm.heap.bigint_proto, val, method_atom)?
            };
            if builtins::is_callable(vm, m) {
                let res = vm.call_value(m, val, &[])?;
                if !res.is_obj() {
                    return Ok(res);
                }
            }
        }
        return Err(vm.throw_type_error("Cannot convert object to primitive value"));
    }

    builtins::to_primitive(vm, val, hint != PrimHint::String)
}

/// Owned numeric value produced by ECMA-262 `ToNumeric` (immune to GC during subsequent JS calls).
enum NumericVal {
    BigInt(BigIntVal),
    Number,
}

/// ECMA-262 §7.1.3 `ToNumeric(value)`.
fn to_numeric(vm: &mut Vm, val: Value) -> Result<NumericVal, Value> {
    let prim = to_primitive_with_hint(vm, val, PrimHint::Number)?;
    if let Some(bid) = prim.as_bigint_id() {
        return Ok(NumericVal::BigInt(vm.heap.bigints[bid as usize].clone()));
    }
    let _ = builtins::to_number_checked(vm, prim)?;
    Ok(NumericVal::Number)
}

/// Convert a primitive value (already produced by `ToPrimitive(val, Number)`) to `BigIntVal`
/// per ECMA-262 §7.1.13 `ToBigInt`.
fn to_bigint_from_prim(vm: &mut Vm, prim: Value) -> Result<BigIntVal, Value> {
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
        return match BigIntVal::from_js_string(&s) {
            Ok(bi) => Ok(bi),
            Err(ParseBigIntErr::Syntax) => {
                Err(vm.throw_syntax_error(format!("Cannot convert {s} to a BigInt")))
            }
            Err(ParseBigIntErr::Range) => Err(vm.throw_range_error("Maximum BigInt size exceeded")),
        };
    }
    if prim.is_undefined() {
        return Err(vm.throw_type_error("Cannot convert undefined to a BigInt"));
    }
    if prim.is_null() {
        return Err(vm.throw_type_error("Cannot convert null to a BigInt"));
    }
    if prim.is_sym() {
        return Err(vm.throw_type_error("Cannot convert a Symbol value to a BigInt"));
    }
    Err(vm.throw_type_error("Cannot convert a Number value to a BigInt"))
}

/// ECMA-262 §7.1.13 `ToBigInt(argument)`.
fn to_bigint(vm: &mut Vm, val: Value) -> Result<BigIntVal, Value> {
    let prim = to_primitive_with_hint(vm, val, PrimHint::Number)?;
    to_bigint_from_prim(vm, prim)
}

/// ECMA-262 §7.1.22 `ToIndex(value)`.
fn to_index(vm: &mut Vm, val: Value) -> Result<u64, Value> {
    if val.is_undefined() {
        return Ok(0);
    }
    let prim = to_primitive_with_hint(vm, val, PrimHint::Number)?;
    let integer = builtins::to_integer_or_infinity(vm, prim)?;
    if integer < 0.0 || integer > MAX_SAFE_INTEGER_F64 || !integer.is_finite() {
        return Err(vm.throw_range_error("Invalid index"));
    }
    Ok(integer as u64)
}

#[inline]
fn alloc_bigint_val(vm: &mut Vm, bi: BigIntVal) -> Value {
    let id = vm.heap.alloc_bigint(bi);
    Value::from_bigint_id(id)
}

fn require_both_bigints(vm: &mut Vm, a: Value, b: Value) -> Result<(BigIntVal, BigIntVal), Value> {
    let na = to_numeric(vm, a)?;
    let nb = to_numeric(vm, b)?;
    match (na, nb) {
        (NumericVal::BigInt(ba), NumericVal::BigInt(bb)) => Ok((ba, bb)),
        _ => Err(vm.throw_type_error(
            "Cannot mix BigInt and other types, use explicit conversions",
        )),
    }
}

// ---------- `BigInt` Global Constructor, Static Methods & `BigInt.prototype` ----------

fn bigint_ctor_fn(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = this.as_obj_id() {
        if vm.heap.bigint_proto != INVALID_OBJ && vm.heap.get_proto(oid) == vm.heap.bigint_proto {
            return Err(vm.throw_type_error("BigInt is not a constructor"));
        }
    }
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let prim = to_primitive_with_hint(vm, arg, PrimHint::Number)?;
    if let Some(f) = prim.as_number() {
        return match BigIntVal::from_f64_exact(f) {
            Some(bi) => Ok(alloc_bigint_val(vm, bi)),
            None => Err(vm.throw_range_error(format!(
                "The number {f} cannot be converted to a BigInt because it is not an integer"
            ))),
        };
    }
    let bi = to_bigint_from_prim(vm, prim)?;
    Ok(alloc_bigint_val(vm, bi))
}

fn bigint_as_int_n(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let bits_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let bigint_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let bits = to_index(vm, bits_val)?;
    let bi = to_bigint(vm, bigint_val)?;
    match BigIntVal::as_int_n(bits, &bi) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

fn bigint_as_uint_n(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let bits_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let bigint_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let bits = to_index(vm, bits_val)?;
    let bi = to_bigint(vm, bigint_val)?;
    match BigIntVal::as_uint_n(bits, &bi) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

fn bigint_proto_to_string(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let bid = this_bigint_value(vm, this, "toString")?;
    // Clone before coercing `radix`, which may invoke user JS & trigger GC.
    let bi = vm.heap.bigints[bid as usize].clone();
    let radix_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let radix = if radix_val.is_undefined() {
        10u32
    } else {
        let prim = to_primitive_with_hint(vm, radix_val, PrimHint::Number)?;
        let r = builtins::to_integer_or_infinity(vm, prim)?;
        if !(2.0..=36.0).contains(&r) {
            return Err(vm.throw_range_error("toString() radix argument must be between 2 and 36"));
        }
        r as u32
    };
    let s = bi.to_str_radix(radix);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn bigint_proto_to_locale_string(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let bid = this_bigint_value(vm, this, "toLocaleString")?;
    let s = vm.heap.bigints[bid as usize].to_decimal_string();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn bigint_proto_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let bid = this_bigint_value(vm, this, "valueOf")?;
    Ok(Value::from_bigint_id(bid))
}

pub(crate) fn install_bigint_builtins(vm: &mut Vm) {
    let bigint_proto = vm.heap.alloc_plain_obj();
    vm.heap.bigint_proto = bigint_proto;
    vm.heap.mark_as_proto(bigint_proto);

    builtins::def_fn_len(vm, bigint_proto, atoms::TO_STRING, 0, bigint_proto_to_string);
    builtins::def_fn_named_len(
        vm,
        bigint_proto,
        "toLocaleString",
        0,
        bigint_proto_to_locale_string,
    );
    builtins::def_fn_len(vm, bigint_proto, atoms::VALUE_OF, 0, bigint_proto_value_of);

    let k_sym_to_string_tag = builtins::sym_key_atom(vm, builtins::SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("BigInt"));
    vm.heap.set_own_prop(bigint_proto, k_sym_to_string_tag, tag_val);
    builtins::set_prop_attrs(vm, bigint_proto, k_sym_to_string_tag, false, false, true);

    let bigint_atom = vm.interner.intern("BigInt");
    let bigint_ctor = builtins::alloc_builtin_fn(vm, bigint_atom, 1, bigint_ctor_fn);
    vm.heap
        .set_own_prop(bigint_ctor, atoms::PROTOTYPE, Value::from_obj_id(bigint_proto));
    builtins::set_prop_attrs(vm, bigint_ctor, atoms::PROTOTYPE, false, false, false);

    vm.heap
        .set_own_prop(bigint_proto, atoms::CONSTRUCTOR, Value::from_obj_id(bigint_ctor));
    builtins::set_prop_attrs(vm, bigint_proto, atoms::CONSTRUCTOR, true, false, true);

    builtins::def_fn_named_len(vm, bigint_ctor, "asIntN", 2, bigint_as_int_n);
    builtins::def_fn_named_len(vm, bigint_ctor, "asUintN", 2, bigint_as_uint_n);

    let global_obj = vm.global_obj;
    vm.set_global(bigint_atom, Value::from_obj_id(bigint_ctor));
    vm.heap
        .set_own_prop(global_obj, bigint_atom, Value::from_obj_id(bigint_ctor));
    builtins::set_prop_attrs(vm, global_obj, bigint_atom, true, false, true);
}

// ---------- VM Runtime Hooks ----------

pub(crate) fn parse_bigint_const(vm: &mut Vm, dec: &str) -> Value {
    let bi = BigIntVal::from_decimal_str(dec).unwrap_or_default();
    alloc_bigint_val(vm, bi)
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
    let (bid, other) = if let Some(ba) = a.as_bigint_id() {
        (ba, b)
    } else if let Some(bb) = b.as_bigint_id() {
        (bb, a)
    } else {
        return false;
    };
    let bi = &vm.heap.bigints[bid as usize];
    if let Some(f) = other.as_number() {
        return bi.eq_f64(f);
    }
    if let Some(flag) = other.as_bool() {
        return bi.eq_f64(if flag { 1.0 } else { 0.0 });
    }
    if let Some(sid) = other.as_str_id() {
        return BigIntVal::from_js_string(vm.heap.str_ref(sid)).is_ok_and(|ob| *bi == ob);
    }
    if other.is_obj() {
        if let Some(prim) = unbox_primitive_readonly(vm, other) {
            return bigint_abstract_eq(vm, Value::from_bigint_id(bid), prim);
        }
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

/// Owned snapshot of a primitive value for GC-safe two-operand evaluation.
enum OwnedPrim {
    BigInt(BigIntVal),
    Str(String),
    Other(Value),
}

fn snap_prim(vm: &Vm, v: Value) -> OwnedPrim {
    if let Some(bid) = v.as_bigint_id() {
        OwnedPrim::BigInt(vm.heap.bigints[bid as usize].clone())
    } else if let Some(sid) = v.as_str_id() {
        OwnedPrim::Str(vm.heap.str_ref(sid).to_owned())
    } else {
        OwnedPrim::Other(v)
    }
}

fn owned_prim_to_string(vm: &mut Vm, p: OwnedPrim) -> Result<String, Value> {
    match p {
        OwnedPrim::Str(s) => Ok(s),
        OwnedPrim::BigInt(bi) => Ok(bi.to_decimal_string()),
        OwnedPrim::Other(v) => builtins::to_string_checked(vm, v),
    }
}

pub(crate) fn bigint_add(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let lprim_val = to_primitive_with_hint(vm, a, PrimHint::Default)?;
    let lprim = snap_prim(vm, lprim_val);
    let rprim_val = to_primitive_with_hint(vm, b, PrimHint::Default)?;
    let rprim = snap_prim(vm, rprim_val);

    if matches!(lprim, OwnedPrim::Str(_)) || matches!(rprim, OwnedPrim::Str(_)) {
        let mut s = owned_prim_to_string(vm, lprim)?;
        s.push_str(&owned_prim_to_string(vm, rprim)?);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }

    match (lprim, rprim) {
        (OwnedPrim::BigInt(ba), OwnedPrim::BigInt(bb)) => match ba.add_checked(&bb) {
            Ok(res) => Ok(alloc_bigint_val(vm, res)),
            Err(msg) => Err(vm.throw_range_error(msg)),
        },
        (OwnedPrim::BigInt(_), OwnedPrim::Other(v))
        | (OwnedPrim::Other(v), OwnedPrim::BigInt(_)) => {
            // Run `ToNumber` first so Symbol throws its standard TypeError
            let _ = builtins::to_number_checked(vm, v)?;
            Err(vm.throw_type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ))
        }
        (OwnedPrim::Other(va), OwnedPrim::Other(vb)) => {
            let na = builtins::to_number_checked(vm, va)?;
            let nb = builtins::to_number_checked(vm, vb)?;
            Ok(Value::from_f64(na + nb))
        }
        _ => unreachable!(),
    }
}

pub(crate) fn bigint_sub(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.sub_checked(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_mul(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.mul_checked(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_div(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.div_rem(&bb) {
        Ok((q, _)) => Ok(alloc_bigint_val(vm, q)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_mod(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.div_rem(&bb) {
        Ok((_, r)) => Ok(alloc_bigint_val(vm, r)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_pow(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.pow_checked(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_bitand(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitand(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_bitor(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitor(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_bitxor(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitxor(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_shl(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.shl_checked(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_shr(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.shr_checked(&bb) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_ushr(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    // Evaluate `ToNumeric(a)` and `ToNumeric(b)` first per ECMA-262 §13.15.3.
    let _ = require_both_bigints(vm, a, b)?;
    Err(vm.throw_type_error("BigInts have no unsigned right shift, use >> instead"))
}

pub(crate) fn bigint_neg(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].negate();
    Ok(alloc_bigint_val(vm, bi))
}

pub(crate) fn bigint_bitnot(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].clone();
    match bi.bitnot() {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_inc(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].clone();
    match bi.add_checked(&BigIntVal::from_u64(1)) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

pub(crate) fn bigint_dec(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].clone();
    match bi.sub_checked(&BigIntVal::from_u64(1)) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

/// ECMA-262 §7.2.13 `IsLessThan` ordering helper for mixed `BigInt`/`Number`/`String`/Object comparisons.
/// Returns `Ok(None)` when the comparison is indeterminate (`NaN` or unparseable string).
fn bigint_compare(vm: &mut Vm, a: Value, b: Value) -> Result<Option<Ordering>, Value> {
    let px_val = to_primitive_with_hint(vm, a, PrimHint::Number)?;
    let px = snap_prim(vm, px_val);
    let py_val = to_primitive_with_hint(vm, b, PrimHint::Number)?;
    let py = snap_prim(vm, py_val);

    match (px, py) {
        (OwnedPrim::Str(sa), OwnedPrim::Str(sb)) => Ok(Some(sa.cmp(&sb))),
        (OwnedPrim::BigInt(ba), OwnedPrim::Str(sb)) => match BigIntVal::from_js_string(&sb) {
            Ok(bb) => Ok(Some(ba.cmp(&bb))),
            Err(ParseBigIntErr::Syntax) => Ok(None),
            Err(ParseBigIntErr::Range) => {
                // Valid huge integer string exceeding MAX_BIGINT_BITS: compare by its sign.
                let s_neg = sb.trim_matches(is_js_whitespace).starts_with('-');
                Ok(Some(if s_neg { Ordering::Greater } else { Ordering::Less }))
            }
        },
        (OwnedPrim::Str(sa), OwnedPrim::BigInt(bb)) => match BigIntVal::from_js_string(&sa) {
            Ok(ba) => Ok(Some(ba.cmp(&bb))),
            Err(ParseBigIntErr::Syntax) => Ok(None),
            Err(ParseBigIntErr::Range) => {
                let s_neg = sa.trim_matches(is_js_whitespace).starts_with('-');
                Ok(Some(if s_neg { Ordering::Less } else { Ordering::Greater }))
            }
        },
        (OwnedPrim::BigInt(ba), OwnedPrim::BigInt(bb)) => Ok(Some(ba.cmp(&bb))),
        (OwnedPrim::BigInt(ba), OwnedPrim::Other(vb)) => {
            let nb = builtins::to_number_checked(vm, vb)?;
            Ok(ba.cmp_f64(nb))
        }
        (OwnedPrim::Other(va), OwnedPrim::BigInt(bb)) => {
            let na = builtins::to_number_checked(vm, va)?;
            Ok(bb.cmp_f64(na).map(Ordering::reverse))
        }
        (OwnedPrim::Other(va), OwnedPrim::Other(vb)) => {
            let na = builtins::to_number_checked(vm, va)?;
            let nb = builtins::to_number_checked(vm, vb)?;
            Ok(na.partial_cmp(&nb))
        }
        (OwnedPrim::Str(sa), OwnedPrim::Other(vb)) => {
            let sa_val = Value::from_str_id(vm.heap.alloc_string(sa));
            let na = builtins::to_number_checked(vm, sa_val)?;
            let nb = builtins::to_number_checked(vm, vb)?;
            Ok(na.partial_cmp(&nb))
        }
        (OwnedPrim::Other(va), OwnedPrim::Str(sb)) => {
            let na = builtins::to_number_checked(vm, va)?;
            let sb_val = Value::from_str_id(vm.heap.alloc_string(sb));
            let nb = builtins::to_number_checked(vm, sb_val)?;
            Ok(na.partial_cmp(&nb))
        }
    }
}

pub(crate) fn bigint_lt(vm: &mut Vm, a: Value, b: Value) -> Result<bool, Value> {
    Ok(bigint_compare(vm, a, b)? == Some(Ordering::Less))
}

pub(crate) fn bigint_lte(vm: &mut Vm, a: Value, b: Value) -> Result<bool, Value> {
    Ok(matches!(
        bigint_compare(vm, a, b)?,
        Some(Ordering::Less | Ordering::Equal)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bi(s: &str) -> BigIntVal {
        BigIntVal::from_js_string(s).unwrap()
    }

    #[test]
    fn knuth_div_rem_edge_cases_and_addback() {
        // Specifically exercises Knuth Algorithm D multi-limb division including D6 add-back!
        // Classic D6 trigger: u = (2^64 - 1) * 2^32, v = 2^63 + 2^32 - 1 (shifted)
        let cases: &[(&str, &str)] = &[
            ("0xffffffffffffffff00000000", "0x80000000ffffffff"),
            ("0x7fffffff8000000100000000", "0x80000000ffffffff"),
            ("0x80000000000000000000000000000000", "0x8000000000000001"),
            ("0xffffffffffffffffffffffffffffffff", "0x10000000000000001"),
            (
                "0x123456789abcdef0123456789abcdef0123456789abcdef0",
                "0xfedcba9876543210fedcba987654321",
            ),
            (
                "123456789012345678901234567890123456789012345678901234567890",
                "98765432109876543210987654321",
            ),
            ("-7", "3"),
            ("7", "-3"),
            ("-7", "-3"),
            ("-6", "3"),
        ];
        for &(us, vs) in cases {
            let u = bi(us);
            let v = bi(vs);
            let (q, r) = u.div_rem(&v).unwrap();
            // Invariant: q * v + r == u AND |r| < |v| AND (r == 0 || r.neg == u.neg)
            let recon = q.mul_checked(&v).unwrap().add_checked(&r).unwrap();
            assert_eq!(recon, u, "div_rem reconstruct failed for {us} / {vs}");
            assert_eq!(
                BigIntVal::cmp_mag(&r.limbs, &v.limbs),
                Ordering::Less,
                "|r| < |v| failed for {us} / {vs}"
            );
            assert!(
                r.is_zero() || r.neg == u.neg,
                "remainder sign failed for {us} % {vs}"
            );
        }
    }

    #[test]
    fn bitwise_twos_complement_boundary() {
        assert_eq!(bi("-1").bitand(&bi("5")).unwrap(), bi("5"));
        assert_eq!(bi("-5").bitor(&bi("3")).unwrap(), bi("-5"));
        assert_eq!(bi("-5").bitxor(&bi("3")).unwrap(), bi("-8"));
        assert_eq!(bi("0").bitnot().unwrap(), bi("-1"));
        assert_eq!(bi("-1").bitnot().unwrap(), bi("0"));
        // Limb-boundary carry propagation: -(2^32 - 1) & -2 === -2^32
        assert_eq!(
            bi("-4294967295").bitand(&bi("-2")).unwrap(),
            bi("-4294967296")
        );
    }

    #[test]
    fn exact_f64_compare_and_roundtrip() {
        let p53 = bi("9007199254740992"); // 2^53
        let p53_plus_1 = bi("9007199254740993");
        assert_eq!(p53.cmp_f64(9007199254740992.0), Some(Ordering::Equal));
        assert_eq!(
            p53_plus_1.cmp_f64(9007199254740992.0),
            Some(Ordering::Greater)
        );
        assert_eq!(bi("1").cmp_f64(1.5), Some(Ordering::Less));
        assert_eq!(bi("-1").cmp_f64(-1.5), Some(Ordering::Greater));
        assert_eq!(bi("-2").cmp_f64(-1.5), Some(Ordering::Less));
        assert_eq!(bi("0").cmp_f64(-0.0), Some(Ordering::Equal));
        assert_eq!(bi("0").cmp_f64(f64::NAN), None);
        assert_eq!(bi("1").cmp_f64(f64::INFINITY), Some(Ordering::Less));
        assert_eq!(bi("1").cmp_f64(f64::NEG_INFINITY), Some(Ordering::Greater));

        // Exact IEEE-754 round-to-nearest-even
        assert_eq!(bi("9007199254740993").to_f64(), 9007199254740992.0); // ties to even
        assert_eq!(bi("9007199254740995").to_f64(), 9007199254740996.0); // ties to even
        let max_val = BigIntVal::from_f64_exact(f64::MAX).unwrap();
        assert_eq!(max_val.to_f64(), f64::MAX);
        assert_eq!(max_val.cmp_f64(f64::MAX), Some(Ordering::Equal));
    }

    #[test]
    fn as_int_uint_n_huge_bits() {
        let max_safe: u64 = 9_007_199_254_740_991;
        assert_eq!(BigIntVal::as_int_n(max_safe, &bi("-1")).unwrap(), bi("-1"));
        assert_eq!(BigIntVal::as_uint_n(max_safe, &bi("1")).unwrap(), bi("1"));
        assert!(BigIntVal::as_uint_n(max_safe, &bi("-1")).is_err());
        assert_eq!(BigIntVal::as_int_n(8, &bi("0xab")).unwrap(), bi("-85"));
        assert_eq!(BigIntVal::as_uint_n(8, &bi("-1")).unwrap(), bi("255"));
        assert_eq!(BigIntVal::as_int_n(0, &bi("-1")).unwrap(), bi("0"));
        assert_eq!(BigIntVal::as_uint_n(0, &bi("-1")).unwrap(), bi("0"));
    }
}

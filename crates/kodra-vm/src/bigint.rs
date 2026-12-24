//! Arbitrary-precision JavaScript `BigInt` value representation, arithmetic, and builtins.
//!
//! Shared ABI between `kodra-vm` (`Heap::bigints`, `TAG_BIGINT`), `typed_array.rs`
//! (`BigInt64Array`/`BigUint64Array`/`DataView.getBigInt64`), and `vm.rs` operators.

use crate::builtins;
use crate::heap::{ObjKind, FLAG_HAS_OWN_META};
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::atoms;
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::ops::{Deref, DerefMut};

/// Maximum bit length of a `BigInt` (1,048,576 bits = 32,768 `u32` limbs = 128 KiB).
/// Prevents OOM on expressions like `2n ** 1000000000n` or `1n << 100000000n`.
pub const MAX_BIGINT_BITS: usize = 1_048_576;

const MAX_SAFE_INTEGER_F64: f64 = 9_007_199_254_740_991.0; // 2^53 - 1
const STORE_PRIM: &str = "\x01store:prim";

/// Inline `u32` limb capacity: 16 × `u32` = 8 × `u64` = **512 bits with ZERO heap allocation**!
/// Covers both 256-bit operands AND their 512-bit intermediate products (e.g. Curve25519 `b * b`).
const INLINE_U32_CAP: usize = 16;

/// Error kind returned by `BigIntVal::from_js_string` / `from_js_string_with_limit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseBigIntErr {
    Syntax,
    Range,
    BitLimit(usize),
}

/// Structured error for limit-checked BigInt arithmetic/bitwise/shift operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BigIntOpErr {
    BitLimit(usize),
    DivByZero,
    NegExp,
}

impl BigIntOpErr {
    #[inline]
    fn as_str(self) -> &'static str {
        match self {
            Self::BitLimit(_) => "Maximum BigInt size exceeded",
            Self::DivByZero => "Division by zero",
            Self::NegExp => "Exponent must be positive",
        }
    }
}

/// Small-buffer-optimized little-endian `u32` limb storage (100% API-compatible with `Vec<u32>`).
///
/// Stores up to 512 bits (16 `u32`s / 8 `u64`s) inline with zero heap allocation, spilling to
/// `Vec<u32>` only for values > 512 bits. All arithmetic kernels operate on 64-bit limbs with `u128`.
#[repr(C, align(8))]
#[derive(Clone)]
pub enum InlineLimbs {
    Inline {
        len: u8,
        data: [u32; INLINE_U32_CAP],
    },
    Heap(Vec<u32>),
}

impl Default for InlineLimbs {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl InlineLimbs {
    #[inline(always)]
    pub const fn new() -> Self {
        Self::Inline {
            len: 0,
            data: [0; INLINE_U32_CAP],
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, data } => &data[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u32] {
        match self {
            Self::Inline { len, data } => &mut data[..*len as usize],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline(always)]
    pub fn push(&mut self, val: u32) {
        match self {
            Self::Inline { len, data } => {
                let l = *len as usize;
                if l < INLINE_U32_CAP {
                    data[l] = val;
                    *len = (l + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_U32_CAP * 2);
                    v.extend_from_slice(data);
                    v.push(val);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(val),
        }
    }

    #[inline(always)]
    pub fn pop(&mut self) -> Option<u32> {
        match self {
            Self::Inline { len, data } => {
                if *len == 0 {
                    None
                } else {
                    *len -= 1;
                    Some(data[*len as usize])
                }
            }
            Self::Heap(v) => v.pop(),
        }
    }

    #[inline(always)]
    pub fn trim(&mut self) {
        match self {
            Self::Inline { len, data } => {
                let mut l = *len as usize;
                while l > 0 && data[l - 1] == 0 {
                    l -= 1;
                }
                *len = l as u8;
            }
            Self::Heap(v) => {
                while v.last() == Some(&0) {
                    v.pop();
                }
                if v.len() <= INLINE_U32_CAP {
                    let mut data = [0u32; INLINE_U32_CAP];
                    let l = v.len();
                    data[..l].copy_from_slice(v);
                    *self = Self::Inline {
                        len: l as u8,
                        data,
                    };
                }
            }
        }
    }

    #[inline]
    fn from_u32_slice(slice: &[u32]) -> Self {
        let mut l = slice.len();
        while l > 0 && slice[l - 1] == 0 {
            l -= 1;
        }
        if l <= INLINE_U32_CAP {
            let mut data = [0u32; INLINE_U32_CAP];
            data[..l].copy_from_slice(&slice[..l]);
            Self::Inline {
                len: l as u8,
                data,
            }
        } else {
            Self::Heap(slice[..l].to_vec())
        }
    }

    #[inline]
    fn from_vec(mut v: Vec<u32>) -> Self {
        while v.last() == Some(&0) {
            v.pop();
        }
        if v.len() <= INLINE_U32_CAP {
            let mut data = [0u32; INLINE_U32_CAP];
            let l = v.len();
            data[..l].copy_from_slice(&v);
            Self::Inline {
                len: l as u8,
                data,
            }
        } else {
            Self::Heap(v)
        }
    }

    #[inline]
    fn from_u64_slice(words: &[u64]) -> Self {
        let mut n = words.len();
        while n > 0 && words[n - 1] == 0 {
            n -= 1;
        }
        if n == 0 {
            return Self::new();
        }
        let top = words[n - 1];
        let u32_len = n * 2 - usize::from((top >> 32) == 0);
        if u32_len <= INLINE_U32_CAP {
            let mut data = [0u32; INLINE_U32_CAP];
            for i in 0..(n - 1) {
                let w = words[i];
                data[2 * i] = w as u32;
                data[2 * i + 1] = (w >> 32) as u32;
            }
            data[2 * (n - 1)] = top as u32;
            if (top >> 32) != 0 {
                data[2 * (n - 1) + 1] = (top >> 32) as u32;
            }
            Self::Inline {
                len: u32_len as u8,
                data,
            }
        } else {
            let mut v = Vec::with_capacity(u32_len);
            for i in 0..(n - 1) {
                let w = words[i];
                v.push(w as u32);
                v.push((w >> 32) as u32);
            }
            v.push(top as u32);
            if (top >> 32) != 0 {
                v.push((top >> 32) as u32);
            }
            Self::Heap(v)
        }
    }

    /// Write a non-empty, already-trimmed `u64` slice directly into `self` without zeroing unused tail bytes.
    #[inline(always)]
    fn write_u64_trimmed(&mut self, words: &[u64]) {
        let n = words.len();
        debug_assert!(n > 0 && words[n - 1] != 0);
        let top = words[n - 1];
        let u32_len = n * 2 - usize::from((top >> 32) == 0);
        if u32_len <= INLINE_U32_CAP {
            if let Self::Inline { len, data } = self {
                #[cfg(target_endian = "little")]
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        words.as_ptr() as *const u32,
                        data.as_mut_ptr(),
                        u32_len,
                    );
                }
                #[cfg(not(target_endian = "little"))]
                {
                    for i in 0..(n - 1) {
                        let w = words[i];
                        data[2 * i] = w as u32;
                        data[2 * i + 1] = (w >> 32) as u32;
                    }
                    data[2 * (n - 1)] = top as u32;
                    if (top >> 32) != 0 {
                        data[2 * (n - 1) + 1] = (top >> 32) as u32;
                    }
                }
                *len = u32_len as u8;
                return;
            }
            let mut data = [0u32; INLINE_U32_CAP];
            #[cfg(target_endian = "little")]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr() as *const u32,
                    data.as_mut_ptr(),
                    u32_len,
                );
            }
            #[cfg(not(target_endian = "little"))]
            {
                for i in 0..(n - 1) {
                    let w = words[i];
                    data[2 * i] = w as u32;
                    data[2 * i + 1] = (w >> 32) as u32;
                }
                data[2 * (n - 1)] = top as u32;
                if (top >> 32) != 0 {
                    data[2 * (n - 1) + 1] = (top >> 32) as u32;
                }
            }
            *self = Self::Inline {
                len: u32_len as u8,
                data,
            };
        } else {
            let mut v = Vec::with_capacity(u32_len);
            for i in 0..(n - 1) {
                let w = words[i];
                v.push(w as u32);
                v.push((w >> 32) as u32);
            }
            v.push(top as u32);
            if (top >> 32) != 0 {
                v.push((top >> 32) as u32);
            }
            *self = Self::Heap(v);
        }
    }

    #[inline(always)]
    fn from_single_u32(v: u32) -> Self {
        if v == 0 {
            return Self::new();
        }
        let mut data = [0u32; INLINE_U32_CAP];
        data[0] = v;
        Self::Inline { len: 1, data }
    }

    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        if v == 0 {
            return Self::new();
        }
        let mut data = [0u32; INLINE_U32_CAP];
        data[0] = v as u32;
        let hi = (v >> 32) as u32;
        if hi == 0 {
            Self::Inline { len: 1, data }
        } else {
            data[1] = hi;
            Self::Inline { len: 2, data }
        }
    }
}

impl Deref for InlineLimbs {
    type Target = [u32];
    #[inline(always)]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl DerefMut for InlineLimbs {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u32] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a InlineLimbs {
    type Item = &'a u32;
    type IntoIter = std::slice::Iter<'a, u32>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut InlineLimbs {
    type Item = &'a mut u32;
    type IntoIter = std::slice::IterMut<'a, u32>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl PartialEq for InlineLimbs {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for InlineLimbs {}

impl Hash for InlineLimbs {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl std::fmt::Debug for InlineLimbs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

/// 1-entry MRU divisor cache for repeated modular arithmetic / division (`a % m`, `a / m`).
/// Stores normalized Knuth D divisor, optional generalized Crandall (`2^k - c`) parameters,
/// and optional 256-bit Barrett reciprocal `mu = floor(2^512 / vn)` for branchless reduction.
/// Invalidated whenever GC sweeps BigInts so recycled IDs can never alias.
#[derive(Clone, Copy)]
pub(crate) struct BigIntDivCache {
    pub bid: u32,
    pub shift: u8,
    pub has_barrett: bool,
    pub crandall_k: u16,
    pub crandall_c: u64,
    pub recip: u64,
    pub vn: [u64; 8],
    pub m_raw: [u64; 4],
    pub barrett_mu: [u64; 5],
}

impl Default for BigIntDivCache {
    #[inline]
    fn default() -> Self {
        Self {
            bid: u32::MAX,
            shift: 0,
            has_barrett: false,
            crandall_k: 0,
            crandall_c: 0,
            recip: 0,
            vn: [0u64; 8],
            m_raw: [0u64; 4],
            barrett_mu: [0u64; 5],
        }
    }
}

/// Canonical arbitrary-precision signed integer (sign-magnitude, little-endian `u32` limbs).
///
/// Invariants:
/// - Zero is always represented as `neg = false, limbs = []`.
/// - No trailing zero limbs (`limbs.last() != Some(&0)`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct BigIntVal {
    pub neg: bool,
    pub limbs: InlineLimbs,
}

impl BigIntVal {
    #[inline(always)]
    pub fn is_heap_allocated(&self) -> bool {
        matches!(self.limbs, InlineLimbs::Heap(_))
    }

    /// Heap-allocated backing bytes (`0` when stored inline up to 512 bits).
    #[inline(always)]
    pub fn heap_bytes(&self) -> usize {
        match &self.limbs {
            InlineLimbs::Inline { .. } => 0,
            InlineLimbs::Heap(v) => v.capacity().saturating_mul(std::mem::size_of::<u32>()),
        }
    }

    /// Fast GC sweep reset: avoids zeroing the 64-byte inline buffer when already inline.
    #[inline(always)]
    pub fn clear_for_gc(&mut self) {
        self.neg = false;
        match &mut self.limbs {
            InlineLimbs::Inline { len, .. } => *len = 0,
            InlineLimbs::Heap(_) => self.limbs = InlineLimbs::new(),
        }
    }
}

#[inline(always)]
fn trim_limbs_vec(limbs: &mut Vec<u32>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

#[inline(always)]
fn limbs_bit_len(limbs: &[u32]) -> usize {
    match limbs.last() {
        None => 0,
        Some(&top) => (limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
    }
}

#[inline(always)]
fn check_bit_len_limit(limbs: &[u32], max_bits: usize) -> Result<(), BigIntOpErr> {
    let bits = limbs_bit_len(limbs);
    if bits > max_bits {
        Err(BigIntOpErr::BitLimit(bits))
    } else {
        Ok(())
    }
}

#[inline(always)]
fn read_u64_limb(a: &[u32], idx: usize) -> u64 {
    let i = idx * 2;
    if i + 1 < a.len() {
        (a[i] as u64) | ((a[i + 1] as u64) << 32)
    } else if i < a.len() {
        a[i] as u64
    } else {
        0
    }
}

#[inline(always)]
fn unpack_u64_stack<const N: usize>(a: &[u32], out: &mut [u64; N]) -> usize {
    #[cfg(target_endian = "little")]
    {
        let u32_len = a.len();
        debug_assert!(u32_len <= N * 2);
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), out.as_mut_ptr() as *mut u32, u32_len);
        }
        u32_len.div_ceil(2)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let full = a.len() / 2;
        for i in 0..full {
            out[i] = (a[2 * i] as u64) | ((a[2 * i + 1] as u64) << 32);
        }
        if (a.len() & 1) != 0 {
            out[full] = a[a.len() - 1] as u64;
            full + 1
        } else {
            full
        }
    }
}

fn unpack_u64_vec(a: &[u32]) -> Vec<u64> {
    let n = a.len().div_ceil(2);
    let mut out = Vec::with_capacity(n);
    let full = a.len() / 2;
    for i in 0..full {
        out.push((a[2 * i] as u64) | ((a[2 * i + 1] as u64) << 32));
    }
    if (a.len() & 1) != 0 {
        out.push(a[a.len() - 1] as u64);
    }
    out
}

/// Unsigned magnitude addition: `a + b` in base `2^64` (zero heap allocation up to 512 bits).
fn add_mag(a: &[u32], b: &[u32]) -> InlineLimbs {
    let na = a.len().div_ceil(2);
    let nb = b.len().div_ceil(2);
    let n = na.max(nb);
    if n < 8 {
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..n {
            let sum = (read_u64_limb(a, i) as u128) + (read_u64_limb(b, i) as u128) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        let mut len = n;
        if carry != 0 {
            out[len] = carry as u64;
            len += 1;
        }
        return InlineLimbs::from_u64_slice(&out[..len]);
    }
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0u128;
    for i in 0..n {
        let sum = (read_u64_limb(a, i) as u128) + (read_u64_limb(b, i) as u128) + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    InlineLimbs::from_u64_slice(&out)
}

/// Unsigned magnitude subtraction: `a - b` in base `2^64` (requires `a >= b`).
fn sub_mag(a: &[u32], b: &[u32]) -> InlineLimbs {
    let na = a.len().div_ceil(2);
    if na <= 8 {
        let mut out = [0u64; 8];
        let mut borrow = 0u64;
        for i in 0..na {
            let av = read_u64_limb(a, i);
            let bv = read_u64_limb(b, i);
            let (d1, b1) = av.overflowing_sub(bv);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = u64::from(b1 | b2);
        }
        debug_assert_eq!(borrow, 0);
        return InlineLimbs::from_u64_slice(&out[..na]);
    }
    let mut out = Vec::with_capacity(na);
    let mut borrow = 0u64;
    for i in 0..na {
        let av = read_u64_limb(a, i);
        let bv = read_u64_limb(b, i);
        let (d1, b1) = av.overflowing_sub(bv);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out.push(d2);
        borrow = u64::from(b1 | b2);
    }
    debug_assert_eq!(borrow, 0);
    InlineLimbs::from_u64_slice(&out)
}

/// Signed addition helper avoiding clones on negation, enforcing `max_bits`.
fn add_signed_limit(
    a_neg: bool,
    a_limbs: &[u32],
    b_neg: bool,
    b_limbs: &[u32],
    max_bits: usize,
) -> Result<BigIntVal, BigIntOpErr> {
    if a_limbs.is_empty() {
        check_bit_len_limit(b_limbs, max_bits)?;
        return Ok(BigIntVal {
            neg: if b_limbs.is_empty() { false } else { b_neg },
            limbs: InlineLimbs::from_u32_slice(b_limbs),
        });
    }
    if b_limbs.is_empty() {
        check_bit_len_limit(a_limbs, max_bits)?;
        return Ok(BigIntVal {
            neg: a_neg,
            limbs: InlineLimbs::from_u32_slice(a_limbs),
        });
    }
    if a_neg == b_neg {
        let pre_bits = limbs_bit_len(a_limbs).max(limbs_bit_len(b_limbs));
        if pre_bits > max_bits {
            return Err(BigIntOpErr::BitLimit(pre_bits));
        }
        let limbs = add_mag(a_limbs, b_limbs);
        check_bit_len_limit(&limbs, max_bits)?;
        Ok(BigIntVal { neg: a_neg, limbs })
    } else {
        match BigIntVal::cmp_mag(a_limbs, b_limbs) {
            Ordering::Equal => Ok(BigIntVal::zero()),
            Ordering::Greater => {
                let limbs = sub_mag(a_limbs, b_limbs);
                check_bit_len_limit(&limbs, max_bits)?;
                Ok(BigIntVal { neg: a_neg, limbs })
            }
            Ordering::Less => {
                let limbs = sub_mag(b_limbs, a_limbs);
                check_bit_len_limit(&limbs, max_bits)?;
                Ok(BigIntVal { neg: b_neg, limbs })
            }
        }
    }
}

/// Unrolled 4-limb (193..=256-bit) symmetric squaring in base `2^64` (10 muls, 0 loops).
#[inline(always)]
fn sqr_4_words(aw: [u64; 4]) -> [u64; 8] {
    let a0 = aw[0] as u128;
    let a1 = aw[1] as u128;
    let a2 = aw[2] as u128;
    let a3 = aw[3] as u128;

    // 1. Off-diagonal terms (6 muls)
    let p01 = a0 * a1;
    let r1 = p01 as u64;
    let p02 = a0 * a2 + (p01 >> 64);
    let r2 = p02 as u64;
    let p03 = a0 * a3 + (p02 >> 64);
    let mut r3 = p03 as u64;
    let mut r4 = (p03 >> 64) as u64;

    let p12 = a1 * a2 + (r3 as u128);
    r3 = p12 as u64;
    let p13 = a1 * a3 + (r4 as u128) + (p12 >> 64);
    r4 = p13 as u64;
    let mut r5 = (p13 >> 64) as u64;

    let p23 = a2 * a3 + (r5 as u128);
    r5 = p23 as u64;
    let r6_pre = (p23 >> 64) as u64;

    // 2. Double off-diagonal terms (<< 1)
    let r7_dbl = r6_pre >> 63;
    let r6_dbl = (r6_pre << 1) | (r5 >> 63);
    let r5_dbl = (r5 << 1) | (r4 >> 63);
    let r4_dbl = (r4 << 1) | (r3 >> 63);
    let r3_dbl = (r3 << 1) | (r2 >> 63);
    let r2_dbl = (r2 << 1) | (r1 >> 63);
    let r1_dbl = r1 << 1;

    // 3. Add diagonal squares a_i^2 (4 muls)
    let d0 = a0 * a0;
    let o0 = d0 as u64;
    let s1 = (r1_dbl as u128) + (d0 >> 64);
    let o1 = s1 as u64;
    let dc = s1 >> 64;

    let d1 = a1 * a1;
    let s2 = (r2_dbl as u128) + (d1 as u64 as u128) + dc;
    let o2 = s2 as u64;
    let s3 = (r3_dbl as u128) + (d1 >> 64) + (s2 >> 64);
    let o3 = s3 as u64;
    let dc = s3 >> 64;

    let d2 = a2 * a2;
    let s4 = (r4_dbl as u128) + (d2 as u64 as u128) + dc;
    let o4 = s4 as u64;
    let s5 = (r5_dbl as u128) + (d2 >> 64) + (s4 >> 64);
    let o5 = s5 as u64;
    let dc = s5 >> 64;

    let d3 = a3 * a3;
    let s6 = (r6_dbl as u128) + (d3 as u64 as u128) + dc;
    let o6 = s6 as u64;
    let o7 = ((r7_dbl as u128) + (d3 >> 64) + (s6 >> 64)) as u64;

    [o0, o1, o2, o3, o4, o5, o6, o7]
}

/// Unrolled 4x4-limb multiplication in base `2^64` (16 muls, 0 loops).
#[inline(always)]
fn mul_4x4_words(aw: [u64; 4], bw: [u64; 4]) -> [u64; 8] {
    let b0 = bw[0] as u128;
    let b1 = bw[1] as u128;
    let b2 = bw[2] as u128;
    let b3 = bw[3] as u128;

    let a0 = aw[0] as u128;
    let p = a0 * b0;
    let o0 = p as u64;
    let p = a0 * b1 + (p >> 64);
    let mut o1 = p as u64;
    let p = a0 * b2 + (p >> 64);
    let mut o2 = p as u64;
    let p = a0 * b3 + (p >> 64);
    let mut o3 = p as u64;
    let mut o4 = (p >> 64) as u64;

    let a1 = aw[1] as u128;
    let p = a1 * b0 + (o1 as u128);
    o1 = p as u64;
    let p = a1 * b1 + (o2 as u128) + (p >> 64);
    o2 = p as u64;
    let p = a1 * b2 + (o3 as u128) + (p >> 64);
    o3 = p as u64;
    let p = a1 * b3 + (o4 as u128) + (p >> 64);
    o4 = p as u64;
    let mut o5 = (p >> 64) as u64;

    let a2 = aw[2] as u128;
    let p = a2 * b0 + (o2 as u128);
    o2 = p as u64;
    let p = a2 * b1 + (o3 as u128) + (p >> 64);
    o3 = p as u64;
    let p = a2 * b2 + (o4 as u128) + (p >> 64);
    o4 = p as u64;
    let p = a2 * b3 + (o5 as u128) + (p >> 64);
    o5 = p as u64;
    let mut o6 = (p >> 64) as u64;

    let a3 = aw[3] as u128;
    let p = a3 * b0 + (o3 as u128);
    o3 = p as u64;
    let p = a3 * b1 + (o4 as u128) + (p >> 64);
    o4 = p as u64;
    let p = a3 * b2 + (o5 as u128) + (p >> 64);
    o5 = p as u64;
    let p = a3 * b3 + (o6 as u128) + (p >> 64);
    o6 = p as u64;
    let o7 = (p >> 64) as u64;

    [o0, o1, o2, o3, o4, o5, o6, o7]
}

/// Symmetric squaring in base `2^64`: computes `a * a` using ~half the multiplications of `mul_mag`.
fn sqr_mag(a: &[u32]) -> InlineLimbs {
    if a.is_empty() {
        return InlineLimbs::new();
    }
    let na = a.len().div_ceil(2);
    if na == 1 {
        let aw = read_u64_limb(a, 0) as u128;
        let p = aw * aw;
        return InlineLimbs::from_u64_slice(&[p as u64, (p >> 64) as u64]);
    }
    if na <= 4 {
        let mut aw = [0u64; 4];
        unpack_u64_stack(a, &mut aw);
        let out = sqr_4_words(aw);
        return InlineLimbs::from_u64_slice(&out[..2 * na]);
    }
    mul_mag(a, a)
}

/// Unsigned magnitude multiplication in base `2^64` with `u128` accumulator (4× fewer muls than `u32`).
/// Zero heap allocation for all operands up to 256×256 → 512 bits!
fn mul_mag(a: &[u32], b: &[u32]) -> InlineLimbs {
    if a.is_empty() || b.is_empty() {
        return InlineLimbs::new();
    }
    let na = a.len().div_ceil(2);
    let nb = b.len().div_ceil(2);
    if na == 1 && nb == 1 {
        let p = (read_u64_limb(a, 0) as u128) * (read_u64_limb(b, 0) as u128);
        return InlineLimbs::from_u64_slice(&[p as u64, (p >> 64) as u64]);
    }
    if na <= 4 && nb <= 4 {
        let mut aw = [0u64; 4];
        let mut bw = [0u64; 4];
        unpack_u64_stack(a, &mut aw);
        unpack_u64_stack(b, &mut bw);
        let mut out = [0u64; 8];
        for i in 0..na {
            let ai = aw[i] as u128;
            if ai == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..nb {
                let prod = ai * (bw[j] as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + nb] = carry as u64;
        }
        return InlineLimbs::from_u64_slice(&out[..na + nb]);
    }
    let aw = unpack_u64_vec(a);
    let bw = unpack_u64_vec(b);
    let mut out = vec![0u64; na + nb];
    for (i, &ai_u64) in aw.iter().enumerate() {
        let ai = ai_u64 as u128;
        if ai == 0 {
            continue;
        }
        let mut carry = 0u128;
        for (j, &bj_u64) in bw.iter().enumerate() {
            let prod = ai * (bj_u64 as u128) + (out[i + j] as u128) + carry;
            out[i + j] = prod as u64;
            carry = prod >> 64;
        }
        out[i + nb] = carry as u64;
    }
    InlineLimbs::from_u64_slice(&out)
}

/// Möller & Granlund (2010) reciprocal `v = floor((2^128 - 1) / d) - 2^64` for normalized `d >= 2^63`.
#[inline(always)]
fn reciprocal_2by1(d: u64) -> u64 {
    debug_assert!(d >= (1u64 << 63));
    if d < (1u64 << 63) {
        // SAFETY: all callers guarantee `d >= 2^63`; asserting this lets LLVM prove `(!d) < d`
        // and lower the 128-by-64 division to a single hardware `divq` instruction!
        unsafe { std::hint::unreachable_unchecked() };
    }
    let num: u128 = ((!d as u128) << 64) | (u64::MAX as u128);
    (num / (d as u128)) as u64
}

/// Const-generic unrolled Knuth Algorithm D remainder kernel for fixed `N`-word (`u64`) divisors (`N >= 2`).
/// Computes remainder in `un[0..N]` (shifted by `shift`) with zero inner-loop overhead and zero quotient writes.
#[inline(always)]
fn knuth_d_rem_fixed<const N: usize>(un: &mut [u64], vn: &[u64; N], recip: u64, m: usize) {
    let v_hi = vn[N - 1];
    let v_lo = vn[N - 2];

    for j in (0..=m).rev() {
        let u_top = un[j + N];
        let u_mid = un[j + N - 1];
        let (mut qhat, mut rhat) = if u_top >= v_hi {
            (u64::MAX, (u_mid as u128) + (v_hi as u128))
        } else {
            let (q1, r1) = div_rem_2by1(u_top, u_mid, v_hi, recip);
            (q1, r1 as u128)
        };
        let u_lo = un[j + N - 2] as u128;
        while rhat < (1u128 << 64) && (qhat as u128) * (v_lo as u128) > ((rhat << 64) | u_lo) {
            qhat -= 1;
            rhat += v_hi as u128;
        }

        let mut borrow = 0u64;
        for i in 0..N {
            let p = (qhat as u128) * (vn[i] as u128) + (borrow as u128);
            let (diff, under) = un[j + i].overflowing_sub(p as u64);
            un[j + i] = diff;
            borrow = (p >> 64) as u64 + u64::from(under);
        }
        let (diff_top, underflow) = un[j + N].overflowing_sub(borrow);
        un[j + N] = diff_top;

        if underflow {
            let mut carry = 0u64;
            for i in 0..N {
                let sum = (un[j + i] as u128) + (vn[i] as u128) + (carry as u128);
                un[j + i] = sum as u64;
                carry = (sum >> 64) as u64;
            }
            un[j + N] = un[j + N].wrapping_add(carry);
        }
    }
}

/// Knuth Algorithm D core operating on normalized `u64` slices with precomputed `recip`.
#[inline]
fn knuth_d_u64_core_with_recip(
    un: &mut [u64],
    vn: &[u64],
    recip: u64,
    mut q_out: Option<&mut [u64]>,
    m: usize,
) {
    let n = vn.len();
    let v_hi = vn[n - 1];
    let v_lo = vn[n - 2];

    for j in (0..=m).rev() {
        let u_top = un[j + n];
        let u_mid = un[j + n - 1];
        let (mut qhat, mut rhat) = if u_top >= v_hi {
            (u64::MAX, (u_mid as u128) + (v_hi as u128))
        } else {
            let (q1, r1) = div_rem_2by1(u_top, u_mid, v_hi, recip);
            (q1, r1 as u128)
        };
        let u_lo = un[j + n - 2] as u128;
        while rhat < (1u128 << 64) && (qhat as u128) * (v_lo as u128) > ((rhat << 64) | u_lo) {
            qhat -= 1;
            rhat += v_hi as u128;
        }

        // D4: Multiply and subtract `qhat * vn[0..n]` from `un[j..=j+n]`
        let mut borrow = 0u128;
        for i in 0..n {
            let p = (qhat as u128) * (vn[i] as u128) + borrow;
            let p_lo = p as u64;
            let p_hi = p >> 64;
            let (diff, under) = un[j + i].overflowing_sub(p_lo);
            un[j + i] = diff;
            borrow = p_hi + u128::from(under);
        }
        let (diff_top, underflow) = (un[j + n] as u128).overflowing_sub(borrow);
        un[j + n] = diff_top as u64;

        // D5/D6: Add-back if trial quotient was 1 too large
        if underflow {
            qhat -= 1;
            let mut carry = 0u128;
            for i in 0..n {
                let sum = (un[j + i] as u128) + (vn[i] as u128) + carry;
                un[j + i] = sum as u64;
                carry = sum >> 64;
            }
            un[j + n] = un[j + n].wrapping_add(carry as u64);
        }

        if let Some(ref mut q) = q_out {
            q[j] = qhat;
        }
    }
}

/// Normalize `&[u32]` directly into `un[0..=nu]` with left shift `shift` (0..64), zero intermediate array.
#[inline(always)]
fn normalize_u32_into_u64(u: &[u32], un: &mut [u64], shift: u32) {
    let full = u.len() / 2;
    let nu = u.len().div_ceil(2);
    if shift == 0 {
        for i in 0..full {
            un[i] = (u[2 * i] as u64) | ((u[2 * i + 1] as u64) << 32);
        }
        if (u.len() & 1) != 0 {
            un[full] = u[u.len() - 1] as u64;
        }
        un[nu] = 0;
    } else {
        let rshift = 64 - shift;
        let mut carry = 0u64;
        for i in 0..full {
            let w = (u[2 * i] as u64) | ((u[2 * i + 1] as u64) << 32);
            un[i] = (w << shift) | carry;
            carry = w >> rshift;
        }
        if (u.len() & 1) != 0 {
            let w = u[u.len() - 1] as u64;
            un[full] = (w << shift) | carry;
            carry = w >> rshift;
        }
        un[nu] = carry;
    }
}

/// Möller & Granlund (2010) Algorithm 4: exact 128-by-64 division `((u1 << 64) | u0) / d`
/// using precomputed reciprocal `v`, requiring `d >= 2^63` and `u1 < d`.
#[inline(always)]
fn div_rem_2by1(u1: u64, u0: u64, d: u64, v: u64) -> (u64, u64) {
    debug_assert!(d >= (1u64 << 63));
    debug_assert!(u1 < d);
    let q = (u1 as u128) * (v as u128) + (((u1 as u128) << 64) | (u0 as u128));
    let mut q1 = ((q >> 64) as u64).wrapping_add(1);
    let q0 = q as u64;
    let mut r = u0.wrapping_sub(q1.wrapping_mul(d));
    if r > q0 {
        q1 = q1.wrapping_sub(1);
        r = r.wrapping_add(d);
    }
    if r >= d {
        q1 = q1.wrapping_add(1);
        r = r.wrapping_sub(d);
    }
    (q1, r)
}

/// Knuth Algorithm D core operating on normalized `u64` slices (`vn[n-1] >= 2^63`, `n >= 2`).
/// Writes remainder into `un[0..n]` (still shifted by `shift`) and optional quotient into `q_out`.
#[inline]
fn knuth_d_u64_core(un: &mut [u64], vn: &[u64], mut q_out: Option<&mut [u64]>, m: usize) {
    let n = vn.len();
    let v_hi = vn[n - 1];
    let v_lo = vn[n - 2];
    let recip = reciprocal_2by1(v_hi);

    for j in (0..=m).rev() {
        let u_top = un[j + n];
        let u_mid = un[j + n - 1];
        let (mut qhat, mut rhat) = if u_top >= v_hi {
            (u64::MAX, (u_mid as u128) + (v_hi as u128))
        } else {
            let (q1, r1) = div_rem_2by1(u_top, u_mid, v_hi, recip);
            (q1, r1 as u128)
        };
        let u_lo = un[j + n - 2] as u128;
        while rhat < (1u128 << 64) && (qhat as u128) * (v_lo as u128) > ((rhat << 64) | u_lo) {
            qhat -= 1;
            rhat += v_hi as u128;
        }

        // D4: Multiply and subtract `qhat * vn[0..n]` from `un[j..=j+n]`
        let mut borrow = 0u128;
        for i in 0..n {
            let p = (qhat as u128) * (vn[i] as u128) + borrow;
            let p_lo = p as u64;
            let p_hi = p >> 64;
            let (diff, under) = un[j + i].overflowing_sub(p_lo);
            un[j + i] = diff;
            borrow = p_hi + u128::from(under);
        }
        let (diff_top, underflow) = (un[j + n] as u128).overflowing_sub(borrow);
        un[j + n] = diff_top as u64;

        // D5/D6: Add-back if trial quotient was 1 too large
        if underflow {
            qhat -= 1;
            let mut carry = 0u128;
            for i in 0..n {
                let sum = (un[j + i] as u128) + (vn[i] as u128) + carry;
                un[j + i] = sum as u64;
                carry = sum >> 64;
            }
            un[j + n] = un[j + n].wrapping_add(carry as u64);
        }

        if let Some(ref mut q) = q_out {
            q[j] = qhat;
        }
    }
}

/// Unsigned magnitude division/remainder in base `2^64` (zero heap allocation up to 1024 ÷ 512 bits!).
/// When `need_q` is `false` (`%` operator), skips quotient computation and allocation completely.
fn div_rem_mag_impl(u: &[u32], v: &[u32], need_q: bool) -> (InlineLimbs, InlineLimbs) {
    debug_assert!(!v.is_empty());
    match BigIntVal::cmp_mag(u, v) {
        Ordering::Less => return (InlineLimbs::new(), InlineLimbs::from_u32_slice(u)),
        Ordering::Equal => {
            return (
                if need_q {
                    InlineLimbs::from_single_u32(1)
                } else {
                    InlineLimbs::new()
                },
                InlineLimbs::new(),
            );
        }
        Ordering::Greater => {}
    }

    let nu = u.len().div_ceil(2);
    let nv = v.len().div_ceil(2);

    // Fast path: single 64-bit limb divisor
    if nv == 1 {
        let d = read_u64_limb(v, 0);
        let shift = d.leading_zeros();
        let dn = d << shift;
        let recip = reciprocal_2by1(dn);
        if nu <= 16 {
            let mut uw = [0u64; 16];
            unpack_u64_stack(u, &mut uw);
            let mut qw = [0u64; 16];
            let mut rem = 0u64;
            if shift == 0 {
                for i in (0..nu).rev() {
                    let (qi, ri) = div_rem_2by1(rem, uw[i], dn, recip);
                    qw[i] = qi;
                    rem = ri;
                }
            } else {
                let rshift = 64 - shift;
                rem = uw[nu - 1] >> rshift;
                for i in (1..nu).rev() {
                    let shifted = (uw[i] << shift) | (uw[i - 1] >> rshift);
                    let (qi, ri) = div_rem_2by1(rem, shifted, dn, recip);
                    qw[i] = qi;
                    rem = ri;
                }
                let (q0, r0) = div_rem_2by1(rem, uw[0] << shift, dn, recip);
                qw[0] = q0;
                rem = r0 >> shift;
            }
            let q = if need_q {
                InlineLimbs::from_u64_slice(&qw[..nu])
            } else {
                InlineLimbs::new()
            };
            let r = InlineLimbs::from_u64(rem);
            return (q, r);
        }
        let uw = unpack_u64_vec(u);
        let mut qw = if need_q { vec![0u64; nu] } else { Vec::new() };
        let mut rem = 0u64;
        if shift == 0 {
            for i in (0..nu).rev() {
                let (qi, ri) = div_rem_2by1(rem, uw[i], dn, recip);
                if need_q {
                    qw[i] = qi;
                }
                rem = ri;
            }
        } else {
            let rshift = 64 - shift;
            rem = uw[nu - 1] >> rshift;
            for i in (1..nu).rev() {
                let shifted = (uw[i] << shift) | (uw[i - 1] >> rshift);
                let (qi, ri) = div_rem_2by1(rem, shifted, dn, recip);
                if need_q {
                    qw[i] = qi;
                }
                rem = ri;
            }
            let (q0, r0) = div_rem_2by1(rem, uw[0] << shift, dn, recip);
            if need_q {
                qw[0] = q0;
            }
            rem = r0 >> shift;
        }
        let q = if need_q {
            InlineLimbs::from_u64_slice(&qw)
        } else {
            InlineLimbs::new()
        };
        return (q, InlineLimbs::from_u64(rem));
    }

    // Multi-limb Knuth Algorithm D in base 2^64 (stack fast path up to 1024 ÷ 512 bits!)
    let m = nu - nv;
    if nu <= 16 && nv <= 8 {
        let mut uw = [0u64; 16];
        let mut vw = [0u64; 8];
        unpack_u64_stack(u, &mut uw);
        unpack_u64_stack(v, &mut vw);
        let shift = vw[nv - 1].leading_zeros();

        let mut vn = [0u64; 8];
        let mut un = [0u64; 17];
        if shift == 0 {
            vn[..nv].copy_from_slice(&vw[..nv]);
            un[..nu].copy_from_slice(&uw[..nu]);
        } else {
            let rshift = 64 - shift;
            let mut carry = 0u64;
            for i in 0..nv {
                vn[i] = (vw[i] << shift) | carry;
                carry = vw[i] >> rshift;
            }
            let mut ucarry = 0u64;
            for i in 0..nu {
                un[i] = (uw[i] << shift) | ucarry;
                ucarry = uw[i] >> rshift;
            }
            un[nu] = ucarry;
        }

        let mut qw = [0u64; 16];
        knuth_d_u64_core(
            &mut un[..=nu],
            &vn[..nv],
            if need_q { Some(&mut qw[..=m]) } else { None },
            m,
        );

        let mut rw = [0u64; 8];
        if shift == 0 {
            rw[..nv].copy_from_slice(&un[..nv]);
        } else {
            let lshift = 64 - shift;
            for i in 0..(nv - 1) {
                rw[i] = (un[i] >> shift) | (un[i + 1] << lshift);
            }
            rw[nv - 1] = un[nv - 1] >> shift;
        }

        let q = if need_q {
            InlineLimbs::from_u64_slice(&qw[..=m])
        } else {
            InlineLimbs::new()
        };
        let r = InlineLimbs::from_u64_slice(&rw[..nv]);
        return (q, r);
    }

    // Heap fallback for huge BigInts (> 1024 bits), still running base 2^64 Knuth D
    let uw = unpack_u64_vec(u);
    let vw = unpack_u64_vec(v);
    let shift = vw[nv - 1].leading_zeros();
    let mut vn = vec![0u64; nv];
    let mut un = vec![0u64; nu + 1];
    if shift == 0 {
        vn.copy_from_slice(&vw);
        un[..nu].copy_from_slice(&uw);
    } else {
        let rshift = 64 - shift;
        let mut carry = 0u64;
        for i in 0..nv {
            vn[i] = (vw[i] << shift) | carry;
            carry = vw[i] >> rshift;
        }
        let mut ucarry = 0u64;
        for i in 0..nu {
            un[i] = (uw[i] << shift) | ucarry;
            ucarry = uw[i] >> rshift;
        }
        un[nu] = ucarry;
    }

    let mut qw = if need_q { vec![0u64; m + 1] } else { Vec::new() };
    knuth_d_u64_core(
        &mut un,
        &vn,
        if need_q { Some(&mut qw) } else { None },
        m,
    );

    let mut rw = vec![0u64; nv];
    if shift == 0 {
        rw.copy_from_slice(&un[..nv]);
    } else {
        let lshift = 64 - shift;
        for i in 0..(nv - 1) {
            rw[i] = (un[i] >> shift) | (un[i + 1] << lshift);
        }
        rw[nv - 1] = un[nv - 1] >> shift;
    }
    let q = if need_q {
        InlineLimbs::from_u64_slice(&qw)
    } else {
        InlineLimbs::new()
    };
    (q, InlineLimbs::from_u64_slice(&rw))
}

#[inline]
fn div_rem_mag(u: &[u32], v: &[u32]) -> (InlineLimbs, InlineLimbs) {
    div_rem_mag_impl(u, v, true)
}

#[inline]
fn rem_mag(u: &[u32], v: &[u32]) -> InlineLimbs {
    div_rem_mag_impl(u, v, false).1
}

/// Shift non-empty magnitude limbs left by `shift` bits.
fn shl_mag(limbs: &[u32], shift: usize) -> InlineLimbs {
    if limbs.is_empty() || shift == 0 {
        return InlineLimbs::from_u32_slice(limbs);
    }
    let word_shift = shift / 32;
    let bit_shift = (shift % 32) as u32;
    let total = limbs.len() + word_shift + usize::from(bit_shift != 0);
    if total <= INLINE_U32_CAP {
        let mut data = [0u32; INLINE_U32_CAP];
        if bit_shift == 0 {
            data[word_shift..word_shift + limbs.len()].copy_from_slice(limbs);
        } else {
            let rshift = 32 - bit_shift;
            let mut carry = 0u32;
            for (i, &w) in limbs.iter().enumerate() {
                data[word_shift + i] = (w << bit_shift) | carry;
                carry = w >> rshift;
            }
            data[word_shift + limbs.len()] = carry;
        }
        let mut l = total;
        while l > 0 && data[l - 1] == 0 {
            l -= 1;
        }
        return InlineLimbs::Inline {
            len: l as u8,
            data,
        };
    }
    let mut out = vec![0u32; total];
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
    InlineLimbs::from_vec(out)
}

/// Truncate magnitude limbs to lowest `bits` bits (where `bits > 0`).
fn trunc_mag_bits(limbs: &[u32], bits: u64) -> InlineLimbs {
    if limbs.is_empty() || bits == 0 {
        return InlineLimbs::new();
    }
    let full_limbs = (bits / 32) as usize;
    let rem_bits = (bits % 32) as u32;
    let take_full = full_limbs.min(limbs.len());
    let total = take_full + usize::from(rem_bits > 0 && full_limbs < limbs.len());
    if total <= INLINE_U32_CAP {
        let mut data = [0u32; INLINE_U32_CAP];
        data[..take_full].copy_from_slice(&limbs[..take_full]);
        if rem_bits > 0 && full_limbs < limbs.len() {
            let mask = (1u32 << rem_bits) - 1;
            data[take_full] = limbs[full_limbs] & mask;
        }
        let mut l = total;
        while l > 0 && data[l - 1] == 0 {
            l -= 1;
        }
        return InlineLimbs::Inline {
            len: l as u8,
            data,
        };
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&limbs[..take_full]);
    if rem_bits > 0 && full_limbs < limbs.len() {
        let mask = (1u32 << rem_bits) - 1;
        out.push(limbs[full_limbs] & mask);
    }
    InlineLimbs::from_vec(out)
}

/// Compute `2^bits - m` for `0 < m < 2^bits` (requires `bits <= MAX_BIGINT_BITS`).
fn two_complement_mag(m: &[u32], bits: u64) -> InlineLimbs {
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
    InlineLimbs::from_vec(out)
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

fn bitwise_op_limit(
    a: &BigIntVal,
    b: &BigIntVal,
    op: BitOp,
    max_bits: usize,
) -> Result<BigIntVal, BigIntOpErr> {
    if a.is_zero() && b.is_zero() {
        return Ok(BigIntVal::zero());
    }
    // Ultra-fast non-negative path (zero two's-complement conversion, zero heap alloc <= 512 bits!)
    if !a.neg && !b.neg {
        let al = a.limbs.as_slice();
        let bl = b.limbs.as_slice();
        let len = match op {
            BitOp::And => al.len().min(bl.len()),
            BitOp::Or | BitOp::Xor => al.len().max(bl.len()),
        };
        if len <= INLINE_U32_CAP {
            let mut data = [0u32; INLINE_U32_CAP];
            for i in 0..len {
                let la = if i < al.len() { al[i] } else { 0 };
                let lb = if i < bl.len() { bl[i] } else { 0 };
                data[i] = match op {
                    BitOp::And => la & lb,
                    BitOp::Or => la | lb,
                    BitOp::Xor => la ^ lb,
                };
            }
            let mut l = len;
            while l > 0 && data[l - 1] == 0 {
                l -= 1;
            }
            let limbs = InlineLimbs::Inline {
                len: l as u8,
                data,
            };
            if max_bits < INLINE_U32_CAP * 32 {
                check_bit_len_limit(&limbs, max_bits)?;
            }
            return Ok(BigIntVal { neg: false, limbs });
        }
        let mut res = Vec::with_capacity(len);
        for i in 0..len {
            let la = al.get(i).copied().unwrap_or(0);
            let lb = bl.get(i).copied().unwrap_or(0);
            res.push(match op {
                BitOp::And => la & lb,
                BitOp::Or => la | lb,
                BitOp::Xor => la ^ lb,
            });
        }
        let limbs = InlineLimbs::from_vec(res);
        check_bit_len_limit(&limbs, max_bits)?;
        return Ok(BigIntVal { neg: false, limbs });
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

    let limbs = InlineLimbs::from_vec(res);
    check_bit_len_limit(&limbs, max_bits)?;
    let neg = if limbs.is_empty() { false } else { res_neg };
    Ok(BigIntVal { neg, limbs })
}

/// Parse validated non-empty decimal digits (already stripped of leading zeros) into limbs.
fn parse_decimal_digits_into_limbs(
    digits: &str,
    max_bits: Option<usize>,
) -> Result<InlineLimbs, ParseBigIntErr> {
    if digits.is_empty() {
        return Ok(InlineLimbs::new());
    }
    // Fast path for numbers fitting in u64 (<= 19 digits)
    if digits.len() <= 19 {
        let mut val = 0u64;
        for &b in digits.as_bytes() {
            val = val * 10 + (b - b'0') as u64;
        }
        let limbs = InlineLimbs::from_u64(val);
        if let Some(lim) = max_bits {
            let bits = limbs_bit_len(&limbs);
            if bits > lim {
                return Err(ParseBigIntErr::BitLimit(bits));
            }
        }
        return Ok(limbs);
    }
    if let Some(lim) = max_bits {
        // Exact lower bound: 10^(L-1) has floor((L-1)*log2(10)) + 1 bits.
        let min_bits = ((digits.len() - 1) as u128 * 3_321_928) / 1_000_000 + 1;
        if min_bits > lim as u128 {
            return Err(ParseBigIntErr::BitLimit(
                min_bits.min(usize::MAX as u128) as usize,
            ));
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
    trim_limbs_vec(&mut limbs);
    if let Some(lim) = max_bits {
        let bits = limbs_bit_len(&limbs);
        if bits > lim {
            return Err(ParseBigIntErr::BitLimit(bits));
        }
    }
    Ok(InlineLimbs::from_vec(limbs))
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
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            neg: false,
            limbs: InlineLimbs::new(),
        }
    }

    #[inline(always)]
    pub fn normalize(&mut self) {
        self.limbs.trim();
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline(always)]
    pub fn bit_len(&self) -> usize {
        limbs_bit_len(&self.limbs)
    }

    #[inline(always)]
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

    #[inline(always)]
    pub fn from_u64(v: u64) -> Self {
        Self {
            neg: false,
            limbs: InlineLimbs::from_u64(v),
        }
    }

    #[inline(always)]
    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            return Self::zero();
        }
        Self {
            neg: v < 0,
            limbs: InlineLimbs::from_u64(v.unsigned_abs()),
        }
    }

    #[inline]
    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;
        let limbs = if hi == 0 {
            InlineLimbs::from_u64(lo)
        } else {
            InlineLimbs::from_u64_slice(&[lo, hi])
        };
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
        let limbs = parse_decimal_digits_into_limbs(stripped, None).ok()?;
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
        Self::from_js_string_with_limit(s, MAX_BIGINT_BITS).map_err(|e| match e {
            ParseBigIntErr::BitLimit(_) => ParseBigIntErr::Range,
            other => other,
        })
    }

    /// Same as [`Self::from_js_string`], enforcing an explicit `max_bits` cap and returning
    /// `Err(ParseBigIntErr::BitLimit(actual_or_lower_bound_bits))` before allocating limbs.
    pub fn from_js_string_with_limit(s: &str, max_bits: usize) -> Result<Self, ParseBigIntErr> {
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
            if stripped.len() > max_bits {
                return Err(ParseBigIntErr::BitLimit(stripped.len()));
            }
            let nlimbs = stripped.len().div_ceil(32);
            let mut limbs = vec![0u32; nlimbs];
            let bytes = stripped.as_bytes();
            for (bit_pos, &b) in bytes.iter().rev().enumerate() {
                if b == b'1' {
                    limbs[bit_pos / 32] |= 1u32 << (bit_pos % 32);
                }
            }
            return Ok(Self {
                neg: false,
                limbs: InlineLimbs::from_vec(limbs),
            });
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
            if exact_bits > max_bits {
                return Err(ParseBigIntErr::BitLimit(exact_bits));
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
            return Ok(Self {
                neg: false,
                limbs: InlineLimbs::from_vec(limbs),
            });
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
            if exact_bits > max_bits {
                return Err(ParseBigIntErr::BitLimit(exact_bits));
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
            return Ok(Self {
                neg: false,
                limbs: InlineLimbs::from_vec(limbs),
            });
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
        let limbs = parse_decimal_digits_into_limbs(stripped, Some(max_bits))?;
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

        // Ultra-fast direct nibble/bit paths for radix 16 and radix 2 (zero `fmt::Write` overhead!)
        if radix == 16 {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let sl = self.limbs.as_slice();
            let mut out = Vec::with_capacity(sl.len() * 8 + usize::from(self.neg));
            if self.neg {
                out.push(b'-');
            }
            let top = *sl.last().unwrap();
            let top_nibbles = (32 - top.leading_zeros()).div_ceil(4) as usize;
            for shift in (0..top_nibbles).rev() {
                out.push(HEX[((top >> (shift * 4)) & 0xF) as usize]);
            }
            for &w in sl[..sl.len() - 1].iter().rev() {
                out.push(HEX[((w >> 28) & 0xF) as usize]);
                out.push(HEX[((w >> 24) & 0xF) as usize]);
                out.push(HEX[((w >> 20) & 0xF) as usize]);
                out.push(HEX[((w >> 16) & 0xF) as usize]);
                out.push(HEX[((w >> 12) & 0xF) as usize]);
                out.push(HEX[((w >> 8) & 0xF) as usize]);
                out.push(HEX[((w >> 4) & 0xF) as usize]);
                out.push(HEX[(w & 0xF) as usize]);
            }
            // SAFETY: all bytes pushed are ASCII hex digits or '-'.
            return unsafe { String::from_utf8_unchecked(out) };
        }
        if radix == 2 {
            let sl = self.limbs.as_slice();
            let mut out = Vec::with_capacity(self.bit_len() + usize::from(self.neg));
            if self.neg {
                out.push(b'-');
            }
            let top = *sl.last().unwrap();
            let top_bits = (32 - top.leading_zeros()) as usize;
            for shift in (0..top_bits).rev() {
                out.push(b'0' + ((top >> shift) & 1) as u8);
            }
            for &w in sl[..sl.len() - 1].iter().rev() {
                for shift in (0..32).rev() {
                    out.push(b'0' + ((w >> shift) & 1) as u8);
                }
            }
            // SAFETY: all bytes pushed are '0', '1', or '-'.
            return unsafe { String::from_utf8_unchecked(out) };
        }

        if radix == 10 {
            const DEC_PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
            #[inline(always)]
            fn fmt_u64_rev(mut v: u64, buf: &mut [u8], mut pos: usize) -> usize {
                while v >= 100 {
                    let rem = ((v % 100) as usize) * 2;
                    v /= 100;
                    pos -= 2;
                    buf[pos] = DEC_PAIRS[rem];
                    buf[pos + 1] = DEC_PAIRS[rem + 1];
                }
                if v >= 10 {
                    let rem = (v as usize) * 2;
                    pos -= 2;
                    buf[pos] = DEC_PAIRS[rem];
                    buf[pos + 1] = DEC_PAIRS[rem + 1];
                } else {
                    pos -= 1;
                    buf[pos] = b'0' + (v as u8);
                }
                pos
            }
            #[inline(always)]
            fn fmt_u64_fixed19_rev(mut v: u64, buf: &mut [u8], mut pos: usize) -> usize {
                for _ in 0..9 {
                    let rem = ((v % 100) as usize) * 2;
                    v /= 100;
                    pos -= 2;
                    buf[pos] = DEC_PAIRS[rem];
                    buf[pos + 1] = DEC_PAIRS[rem + 1];
                }
                pos -= 1;
                buf[pos] = b'0' + (v as u8);
                pos
            }

            let sl = self.limbs.as_slice();
            if sl.len() <= 2 {
                let lo = sl[0] as u64;
                let hi = if sl.len() == 2 { sl[1] as u64 } else { 0 };
                let val = lo | (hi << 32);
                let mut buf = [0u8; 24];
                let mut pos = fmt_u64_rev(val, &mut buf, 24);
                if self.neg {
                    pos -= 1;
                    buf[pos] = b'-';
                }
                // SAFETY: all written bytes are ASCII digits or '-'.
                return unsafe { String::from_utf8_unchecked(buf[pos..].to_vec()) };
            }
            if sl.len() <= 4 {
                let mut val = (sl[0] as u128) | ((sl[1] as u128) << 32) | ((sl[2] as u128) << 64);
                if sl.len() == 4 {
                    val |= (sl[3] as u128) << 96;
                }
                const P19: u128 = 10_000_000_000_000_000_000;
                let mut buf = [0u8; 40];
                let mut pos = buf.len();
                let lo19 = (val % P19) as u64;
                let hi = val / P19;
                if hi == 0 {
                    pos = fmt_u64_rev(lo19, &mut buf, pos);
                } else {
                    pos = fmt_u64_fixed19_rev(lo19, &mut buf, pos);
                    let mid19 = (hi % P19) as u64;
                    let top = (hi / P19) as u64;
                    if top == 0 {
                        pos = fmt_u64_rev(mid19, &mut buf, pos);
                    } else {
                        pos = fmt_u64_fixed19_rev(mid19, &mut buf, pos);
                        pos = fmt_u64_rev(top, &mut buf, pos);
                    }
                }
                if self.neg {
                    pos -= 1;
                    buf[pos] = b'-';
                }
                // SAFETY: all written bytes are ASCII digits or '-'.
                return unsafe { String::from_utf8_unchecked(buf[pos..].to_vec()) };
            }
        }

        // Largest power `radix^chunk_digits <= u32::MAX` (strictly < 2^32 so u64 div never overflows)
        let r64 = radix as u64;
        let mut base = r64;
        let mut chunk_digits = 1usize;
        while base * r64 <= u32::MAX as u64 {
            base *= r64;
            chunk_digits += 1;
        }

        let mut tmp: Vec<u32> = self.limbs.as_slice().to_vec();
        let mut chunks: Vec<u32> = Vec::with_capacity(tmp.len() + 1);
        while !tmp.is_empty() {
            let mut rem = 0u64;
            for limb in tmp.iter_mut().rev() {
                let cur = (rem << 32) | (*limb as u64);
                *limb = (cur / base) as u32;
                rem = cur % base;
            }
            trim_limbs_vec(&mut tmp);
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
        self.add_checked_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn add_checked_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        add_signed_limit(self.neg, &self.limbs, rhs.neg, &rhs.limbs, max_bits)
    }

    pub fn sub_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.sub_checked_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn sub_checked_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        let rhs_neg = if rhs.is_zero() { false } else { !rhs.neg };
        add_signed_limit(self.neg, &self.limbs, rhs_neg, &rhs.limbs, max_bits)
    }

    pub fn mul_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.mul_checked_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn mul_checked_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero());
        }
        let min_bits = self
            .bit_len()
            .saturating_add(rhs.bit_len())
            .saturating_sub(1);
        if min_bits > max_bits {
            return Err(BigIntOpErr::BitLimit(min_bits));
        }
        let limbs = mul_mag(&self.limbs, &rhs.limbs);
        check_bit_len_limit(&limbs, max_bits)?;
        Ok(Self {
            neg: self.neg ^ rhs.neg,
            limbs,
        })
    }

    pub fn sqr_checked(&self) -> Result<Self, &'static str> {
        self.sqr_checked_limit(MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn sqr_checked_limit(&self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let min_bits = self.bit_len().saturating_mul(2).saturating_sub(1);
        if min_bits > max_bits {
            return Err(BigIntOpErr::BitLimit(min_bits));
        }
        let limbs = sqr_mag(&self.limbs);
        check_bit_len_limit(&limbs, max_bits)?;
        Ok(Self { neg: false, limbs })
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

    /// Truncating remainder only (`self % rhs`, sign of `self`), skipping quotient computation!
    pub fn rem_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        if rhs.is_zero() {
            return Err("Division by zero");
        }
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let r_limbs = rem_mag(&self.limbs, &rhs.limbs);
        let mut r = Self {
            neg: self.neg,
            limbs: r_limbs,
        };
        r.normalize();
        Ok(r)
    }

    pub fn pow_checked(&self, exp: &Self) -> Result<Self, &'static str> {
        self.pow_checked_limit(exp, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn pow_checked_limit(&self, exp: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if exp.neg {
            return Err(BigIntOpErr::NegExp);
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
                limbs: InlineLimbs::from_single_u32(1),
            });
        }
        // Now |self| >= 2 and exp >= 1.
        if exp.limbs.len() > 1 {
            return Err(BigIntOpErr::BitLimit(usize::MAX));
        }
        let e = exp.limbs[0] as u64;
        let min_bits_int = ((self.bit_len() - 1) as u64)
            .saturating_mul(e)
            .saturating_add(1);
        if min_bits_int > max_bits as u64 {
            return Err(BigIntOpErr::BitLimit(
                min_bits_int.min(usize::MAX as u64) as usize,
            ));
        }
        // Tight O(1) lower bound using top limb (`|self| >= top * 2^((len-1)*32)`):
        // rejects attacks like `3n ** 700_000n` instantly without wasted squaring!
        if e > 1 {
            let top = *self.limbs.last().unwrap() as f64;
            let low_log2 = (((self.limbs.len() - 1) * 32) as f64 + top.log2() - 1e-12).max(1.0);
            let est_min_bits = (low_log2 * (e as f64)).floor() + 1.0;
            if est_min_bits > max_bits as f64 {
                let bits = if est_min_bits >= usize::MAX as f64 {
                    usize::MAX
                } else {
                    est_min_bits as usize
                };
                return Err(BigIntOpErr::BitLimit(bits));
            }
        }

        let mut result = Self::from_u64(1);
        let mut base = self.clone();
        let mut p = e;
        while p > 0 {
            if (p & 1) != 0 {
                result = result.mul_checked_limit(&base, max_bits)?;
            }
            p >>= 1;
            if p > 0 {
                base = base.sqr_checked_limit(max_bits)?;
            }
        }
        Ok(result)
    }

    pub fn bitand(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.bitand_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn bitand_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        bitwise_op_limit(self, rhs, BitOp::And, max_bits)
    }

    pub fn bitor(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.bitor_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn bitor_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        bitwise_op_limit(self, rhs, BitOp::Or, max_bits)
    }

    pub fn bitxor(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.bitxor_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn bitxor_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        bitwise_op_limit(self, rhs, BitOp::Xor, max_bits)
    }

    /// Two's-complement bitwise NOT: `~x == -(x + 1)`.
    pub fn bitnot(&self) -> Result<Self, &'static str> {
        self.bitnot_limit(MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn bitnot_limit(&self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        let plus_one = self.add_checked_limit(&Self::from_u64(1), max_bits)?;
        Ok(plus_one.negate())
    }

    fn shl_pos_limit(&self, shift_mag: &[u32], max_bits: usize) -> Result<Self, BigIntOpErr> {
        if self.is_zero() || shift_mag.is_empty() {
            check_bit_len_limit(&self.limbs, max_bits)?;
            return Ok(self.clone());
        }
        if shift_mag.len() > 1 {
            return Err(BigIntOpErr::BitLimit(usize::MAX));
        }
        let k = shift_mag[0] as usize;
        let res_bits = self.bit_len().saturating_add(k);
        if res_bits > max_bits {
            return Err(BigIntOpErr::BitLimit(res_bits));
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
        let sl = self.limbs.as_slice();
        let new_len = sl.len() - word_shift;

        let mut mag = if new_len <= INLINE_U32_CAP {
            let mut data = [0u32; INLINE_U32_CAP];
            if bit_shift == 0 {
                data[..new_len].copy_from_slice(&sl[word_shift..]);
            } else {
                let lshift = 32 - bit_shift;
                for i in 0..(new_len - 1) {
                    data[i] = (sl[word_shift + i] >> bit_shift)
                        | (sl[word_shift + i + 1] << lshift);
                }
                data[new_len - 1] = sl[sl.len() - 1] >> bit_shift;
            }
            let mut l = new_len;
            while l > 0 && data[l - 1] == 0 {
                l -= 1;
            }
            InlineLimbs::Inline {
                len: l as u8,
                data,
            }
        } else {
            let mut v = vec![0u32; new_len];
            if bit_shift == 0 {
                v.copy_from_slice(&sl[word_shift..]);
            } else {
                let lshift = 32 - bit_shift;
                for i in 0..(new_len - 1) {
                    v[i] = (sl[word_shift + i] >> bit_shift) | (sl[word_shift + i + 1] << lshift);
                }
                v[new_len - 1] = sl[sl.len() - 1] >> bit_shift;
            }
            InlineLimbs::from_vec(v)
        };

        if self.neg {
            let mut has_rem = sl[..word_shift].iter().any(|&w| w != 0);
            if !has_rem && bit_shift > 0 {
                let mask = (1u32 << bit_shift) - 1;
                has_rem = (sl[word_shift] & mask) != 0;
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
        self.shl_checked_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn shl_checked_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if rhs.is_zero() {
            check_bit_len_limit(&self.limbs, max_bits)?;
            return Ok(self.clone());
        }
        if rhs.neg {
            let res = self.shr_pos(&rhs.limbs);
            check_bit_len_limit(&res.limbs, max_bits)?;
            Ok(res)
        } else {
            self.shl_pos_limit(&rhs.limbs, max_bits)
        }
    }

    pub fn shr_checked(&self, rhs: &Self) -> Result<Self, &'static str> {
        self.shr_checked_limit(rhs, MAX_BIGINT_BITS)
            .map_err(BigIntOpErr::as_str)
    }

    pub fn shr_checked_limit(&self, rhs: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if rhs.is_zero() {
            check_bit_len_limit(&self.limbs, max_bits)?;
            return Ok(self.clone());
        }
        if rhs.neg {
            self.shl_pos_limit(&rhs.limbs, max_bits)
        } else {
            let res = self.shr_pos(&rhs.limbs);
            check_bit_len_limit(&res.limbs, max_bits)?;
            Ok(res)
        }
    }

    /// `BigInt.asUintN(bits, x)`: `x mod 2^bits` in `[0, 2^bits - 1]`.
    pub fn as_uint_n(bits: u64, x: &Self) -> Result<Self, &'static str> {
        Self::as_uint_n_limit(bits, x, MAX_BIGINT_BITS).map_err(BigIntOpErr::as_str)
    }

    pub fn as_uint_n_limit(bits: u64, x: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if bits == 0 || x.is_zero() {
            return Ok(Self::zero());
        }
        if !x.neg {
            if bits >= x.bit_len() as u64 {
                check_bit_len_limit(&x.limbs, max_bits)?;
                return Ok(x.clone());
            }
            let limbs = trunc_mag_bits(&x.limbs, bits);
            check_bit_len_limit(&limbs, max_bits)?;
            return Ok(Self { neg: false, limbs });
        }
        if bits > max_bits as u64 {
            return Err(BigIntOpErr::BitLimit(bits.min(usize::MAX as u64) as usize));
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
        Self::as_int_n_limit(bits, x, MAX_BIGINT_BITS).map_err(BigIntOpErr::as_str)
    }

    pub fn as_int_n_limit(bits: u64, x: &Self, max_bits: usize) -> Result<Self, BigIntOpErr> {
        if bits == 0 || x.is_zero() {
            return Ok(Self::zero());
        }
        // If `bits > x.bit_len()`, `x` already strictly fits inside `(-2^(bits-1), 2^(bits-1))`.
        // Handles huge `bits` like `2^53 - 1` with zero allocation!
        if bits > x.bit_len() as u64 {
            check_bit_len_limit(&x.limbs, max_bits)?;
            return Ok(x.clone());
        }
        let u = Self::as_uint_n_limit(bits, x, max_bits)?;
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
    let m = &vm.heap.maps[map_obj.extra as usize];
    m.get_val(&vm.heap, kv)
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

/// Effective BigInt bit-length cap `(limit_bits, enforced_as_termination)`.
/// When `vm.heap.max_bigint_bits != 0`, breaching the cap triggers uncatchable
/// `TerminationReason::BigIntBitLimit` (`KODRA_E8006`); otherwise throws standard `RangeError`.
#[inline(always)]
pub(crate) fn effective_max_bigint_bits(vm: &Vm) -> (usize, bool) {
    let lim = vm.heap.max_bigint_bits;
    if lim != 0 {
        (lim.min(16 * 1024 * 1024), true)
    } else {
        (MAX_BIGINT_BITS, false)
    }
}

#[cold]
#[inline(never)]
pub(crate) fn bigint_bit_limit_err(
    vm: &mut Vm,
    bits: usize,
    limit_bits: usize,
    enforced: bool,
) -> Value {
    if enforced {
        vm.trigger_termination(crate::sandbox::TerminationReason::BigIntBitLimit {
            bits,
            limit_bits,
        })
    } else {
        vm.throw_range_error("Maximum BigInt size exceeded")
    }
}

#[cold]
#[inline(never)]
fn map_bigint_op_err(vm: &mut Vm, err: BigIntOpErr, limit_bits: usize, enforced: bool) -> Value {
    match err {
        BigIntOpErr::BitLimit(bits) => bigint_bit_limit_err(vm, bits, limit_bits, enforced),
        BigIntOpErr::DivByZero => vm.throw_range_error("Division by zero"),
        BigIntOpErr::NegExp => vm.throw_range_error("Exponent must be positive"),
    }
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
        let (max_bits, enforced) = effective_max_bigint_bits(vm);
        if vm.heap.max_heap_bytes != 0 && s.len() > 256 {
            let est_bytes = (s.len() / 2).min(max_bits.div_ceil(8));
            vm.ensure_heap_budget_or_oom(est_bytes)?;
        }
        return match BigIntVal::from_js_string_with_limit(&s, max_bits) {
            Ok(bi) => Ok(bi),
            Err(ParseBigIntErr::Syntax) => {
                Err(vm.throw_syntax_error(format!("Cannot convert {s} to a BigInt")))
            }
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

#[inline(always)]
fn alloc_bigint_val(vm: &mut Vm, bi: BigIntVal) -> Value {
    if bi.is_zero() {
        return Value::from_bigint_id(vm.heap.bigint_zero_id);
    }
    if !bi.neg && bi.limbs.len() == 1 && bi.limbs[0] == 1 {
        return Value::from_bigint_id(vm.heap.bigint_one_id);
    }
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
    if let Some(i) = arg.as_int() {
        if i == 0 {
            return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
        }
        if i == 1 {
            return Ok(Value::from_bigint_id(vm.heap.bigint_one_id));
        }
        return Ok(Value::from_bigint_id(
            vm.heap.alloc_bigint(BigIntVal::from_i64(i as i64)),
        ));
    }
    let prim = to_primitive_with_hint(vm, arg, PrimHint::Number)?;
    if let Some(f) = prim.as_number() {
        return match BigIntVal::from_f64_exact(f) {
            Some(bi) => {
                let (max_bits, enforced) = effective_max_bigint_bits(vm);
                let bits = bi.bit_len();
                if enforced && bits > max_bits {
                    return Err(bigint_bit_limit_err(vm, bits, max_bits, true));
                }
                Ok(alloc_bigint_val(vm, bi))
            }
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
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    match BigIntVal::as_int_n_limit(bits, &bi, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

fn bigint_as_uint_n(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let bits_val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let bigint_val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let bits = to_index(vm, bits_val)?;
    let bi = to_bigint(vm, bigint_val)?;
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    match BigIntVal::as_uint_n_limit(bits, &bi, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline]
fn check_bigint_to_string_limits(vm: &mut Vm, bi: &BigIntVal, radix: u32) -> Result<(), Value> {
    let bits = bi.bit_len();
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if enforced && bits > max_bits {
        return Err(bigint_bit_limit_err(vm, bits, max_bits, true));
    }
    if vm.heap.max_heap_bytes != 0 || vm.heap.max_string_bytes != 0 {
        let est_chars = if bits == 0 {
            1
        } else if radix == 2 {
            bits + 2
        } else if radix == 16 {
            bits.div_ceil(4) + 2
        } else {
            ((bits as f64) / (radix as f64).log2()).ceil() as usize + 2
        };
        if vm.heap.max_string_bytes != 0 && est_chars > vm.heap.max_string_bytes {
            return Err(vm.throw_range_error("Invalid string length"));
        }
        vm.ensure_heap_budget_or_oom(est_chars)?;
    }
    Ok(())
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
    check_bigint_to_string_limits(vm, &bi, radix)?;
    let s = bi.to_str_radix(radix);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn bigint_proto_to_locale_string(
    vm: &mut Vm,
    this: Value,
    _args: &[Value],
) -> Result<Value, Value> {
    let bid = this_bigint_value(vm, this, "toLocaleString")?;
    let bi = vm.heap.bigints[bid as usize].clone();
    check_bigint_to_string_limits(vm, &bi, 10)?;
    let s = bi.to_decimal_string();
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
    a == b || vm.heap.bigints[a as usize] == vm.heap.bigints[b as usize]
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
    // Tag in `0xFFFF_...` sentinel space so BigInt Map/Set hashes never collide with
    // finite/Inf `f64`, canonical `NaN`, `0xFFF8` long-string hashes, or `TAG_INT..=TAG_BIGINT`.
    (h.finish() & 0x0000_FFFF_FFFF_FFFF) | 0xFFFF_0000_0000_0000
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

#[inline(never)]
pub(crate) fn bigint_add(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        let (a_neg, b_neg, a_len, b_len) = {
            let ba = &vm.heap.bigints[aid as usize];
            let bb = &vm.heap.bigints[bid as usize];
            (ba.neg, bb.neg, ba.limbs.len(), bb.limbs.len())
        };
        if b_len == 0 {
            return Ok(Value::from_bigint_id(aid));
        }
        if a_len == 0 {
            return Ok(Value::from_bigint_id(bid));
        }
        if a_len <= 2 && b_len <= 2 && max_bits >= 128 {
            let aw = read_u64_limb(&vm.heap.bigints[aid as usize].limbs, 0) as i128;
            let bw = read_u64_limb(&vm.heap.bigints[bid as usize].limbs, 0) as i128;
            let sa = if a_neg { -aw } else { aw };
            let sb = if b_neg { -bw } else { bw };
            let sum = sa + sb;
            let neg = sum < 0;
            let mag = sum.unsigned_abs();
            return Ok(alloc_u64_result(vm, neg, &[mag as u64, (mag >> 64) as u64]));
        }
        let res = vm.heap.bigints[aid as usize]
            .add_checked_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let lprim_val = to_primitive_with_hint(vm, a, PrimHint::Default)?;
    let lprim = snap_prim(vm, lprim_val);
    let rprim_val = to_primitive_with_hint(vm, b, PrimHint::Default)?;
    let rprim = snap_prim(vm, rprim_val);

    if matches!(lprim, OwnedPrim::Str(_)) || matches!(rprim, OwnedPrim::Str(_)) {
        let mut s = owned_prim_to_string(vm, lprim)?;
        let rhs_s = owned_prim_to_string(vm, rprim)?;
        let total = s.len().saturating_add(rhs_s.len());
        if vm.heap.max_string_bytes != 0 && total > vm.heap.max_string_bytes {
            return Err(vm.throw_range_error("Invalid string length"));
        }
        vm.ensure_heap_budget_or_oom(total)?;
        s.push_str(&rhs_s);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }

    match (lprim, rprim) {
        (OwnedPrim::BigInt(ba), OwnedPrim::BigInt(bb)) => {
            match ba.add_checked_limit(&bb, max_bits) {
                Ok(res) => Ok(alloc_bigint_val(vm, res)),
                Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
            }
        }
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

#[inline(never)]
pub(crate) fn bigint_sub(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        if aid == bid {
            return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
        }
        let (a_neg, b_neg, a_len, b_len) = {
            let ba = &vm.heap.bigints[aid as usize];
            let bb = &vm.heap.bigints[bid as usize];
            (ba.neg, bb.neg, ba.limbs.len(), bb.limbs.len())
        };
        if b_len == 0 {
            return Ok(Value::from_bigint_id(aid));
        }
        if a_len <= 2 && b_len <= 2 && max_bits >= 128 {
            let aw = read_u64_limb(&vm.heap.bigints[aid as usize].limbs, 0) as i128;
            let bw = read_u64_limb(&vm.heap.bigints[bid as usize].limbs, 0) as i128;
            let sa = if a_neg { -aw } else { aw };
            let sb = if b_neg { -bw } else { bw };
            let diff = sa - sb;
            let neg = diff < 0;
            let mag = diff.unsigned_abs();
            return Ok(alloc_u64_result(vm, neg, &[mag as u64, (mag >> 64) as u64]));
        }
        let res = vm.heap.bigints[aid as usize]
            .sub_checked_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.sub_checked_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

/// Write trimmed `u64` result directly into an in-place `Heap::bigints` slot (zero 72B copy, zero alloc for `0n`/`1n`).
#[inline(always)]
fn alloc_u64_result(vm: &mut Vm, neg: bool, words: &[u64]) -> Value {
    let mut n = words.len();
    while n > 0 && words[n - 1] == 0 {
        n -= 1;
    }
    if n == 0 {
        return Value::from_bigint_id(vm.heap.bigint_zero_id);
    }
    if n == 1 && !neg && words[0] == 1 {
        return Value::from_bigint_id(vm.heap.bigint_one_id);
    }
    let spilled = n > (INLINE_U32_CAP / 2);
    if spilled {
        vm.heap.has_heap_bigints = true;
    }
    let (id, slot) = vm.heap.alloc_bigint_slot();
    slot.neg = neg;
    slot.limbs.write_u64_trimmed(&words[..n]);
    let extra = if spilled { slot.heap_bytes() } else { 0 };
    if extra != 0 {
        vm.heap.charge_bytes(extra);
    }
    Value::from_bigint_id(id)
}

#[inline(always)]
fn cmp_4_words(a: [u64; 4], b: [u64; 4]) -> Ordering {
    if a[3] != b[3] {
        return a[3].cmp(&b[3]);
    }
    if a[2] != b[2] {
        return a[2].cmp(&b[2]);
    }
    if a[1] != b[1] {
        return a[1].cmp(&b[1]);
    }
    a[0].cmp(&b[0])
}

#[inline(always)]
fn sub_4_words(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (d0, b0) = a[0].overflowing_sub(b[0]);
    let (d1a, b1a) = a[1].overflowing_sub(b[1]);
    let (d1, b1b) = d1a.overflowing_sub(u64::from(b0));
    let (d2a, b2a) = a[2].overflowing_sub(b[2]);
    let (d2, b2b) = d2a.overflowing_sub(u64::from(b1a | b1b));
    let d3 = a[3]
        .wrapping_sub(b[3])
        .wrapping_sub(u64::from(b2a | b2b));
    [d0, d1, d2, d3]
}

/// Exact generalized Crandall / pseudo-Mersenne reduction for any 254..=256-bit modulus
/// `m = 2^k - c` (`254 <= k <= 256`, `1 <= c < 2^60`), reducing any 512-bit unsigned `prod`
/// into `[0, m - 1]` with zero divisions and only 4–5 `u128` multiplies!
#[inline(always)]
fn crandall_rem_4_words(prod: &[u64; 8], k: u16, c: u64, m_raw: [u64; 4]) -> [u64; 4] {
    debug_assert!((254..=256).contains(&k) && c > 0 && c < (1u64 << 60));

    // Ultra-fast shiftless path for all `m = 2^255 - c` with `1 <= c < 2^59` (e.g. Curve25519
    // `2^255 - 19`): uses `2^256 ≡ 2*c (mod m)` -> ZERO 5-word bit shifts and only 4 muls in Fold 1!
    if k == 255 && c < (1u64 << 59) {
        let c2 = (c << 1) as u128;
        let s0 = (prod[0] as u128) + (prod[4] as u128) * c2;
        let mut r0 = s0 as u64;
        let s1 = (prod[1] as u128) + (prod[5] as u128) * c2 + (s0 >> 64);
        let mut r1 = s1 as u64;
        let s2 = (prod[2] as u128) + (prod[6] as u128) * c2 + (s1 >> 64);
        let mut r2 = s2 as u64;
        let s3 = (prod[3] as u128) + (prod[7] as u128) * c2 + (s2 >> 64);
        let mut r3 = s3 as u64;
        let r4 = (s3 >> 64) as u64;

        // Fold bits >= 255 (`top < 2 * (2*c + 1) < 2^61 < 2^64`)
        let top = (r4 << 1) | (r3 >> 63);
        r3 &= (1u64 << 63) - 1;
        let prod2 = (top as u128) * (c as u128);
        let a0 = (r0 as u128) + (prod2 as u64 as u128);
        r0 = a0 as u64;
        let a1 = (r1 as u128) + (prod2 >> 64) + (a0 >> 64);
        r1 = a1 as u64;
        let a2 = (r2 as u128) + (a1 >> 64);
        r2 = a2 as u64;
        r3 = r3.wrapping_add((a2 >> 64) as u64);

        // At most bit 63 of `r3` can be set (since `prod2 < 2^120`!)
        if (r3 >> 63) != 0 {
            r3 &= (1u64 << 63) - 1;
            let f0 = (r0 as u128) + (c as u128);
            r0 = f0 as u64;
            let f1 = (r1 as u128) + (f0 >> 64);
            r1 = f1 as u64;
            let f2 = (r2 as u128) + (f1 >> 64);
            r2 = f2 as u64;
            r3 = r3.wrapping_add((f2 >> 64) as u64);
            return [r0, r1, r2, r3];
        }
        let r = [r0, r1, r2, r3];
        return if cmp_4_words(r, m_raw) != Ordering::Less {
            sub_4_words(r, m_raw)
        } else {
            r
        };
    }

    let bit_k = (k & 63) as u32;
    let (lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3, hi4) = if bit_k == 0 {
        (
            prod[0], prod[1], prod[2], prod[3], prod[4], prod[5], prod[6], prod[7], 0u64,
        )
    } else {
        let mask = (1u64 << bit_k) - 1;
        let lshift = 64 - bit_k;
        (
            prod[0],
            prod[1],
            prod[2],
            prod[3] & mask,
            (prod[3] >> bit_k) | (prod[4] << lshift),
            (prod[4] >> bit_k) | (prod[5] << lshift),
            (prod[5] >> bit_k) | (prod[6] << lshift),
            (prod[6] >> bit_k) | (prod[7] << lshift),
            prod[7] >> bit_k,
        )
    };

    // Fold 1: `lo + hi * c` (mathematically guaranteed `s4 < 2^62`, so fits in 5 `u64`s!)
    let c128 = c as u128;
    let s0 = (lo0 as u128) + (hi0 as u128) * c128;
    let mut r0 = s0 as u64;
    let s1 = (lo1 as u128) + (hi1 as u128) * c128 + (s0 >> 64);
    let mut r1 = s1 as u64;
    let s2 = (lo2 as u128) + (hi2 as u128) * c128 + (s1 >> 64);
    let mut r2 = s2 as u64;
    let s3 = (lo3 as u128) + (hi3 as u128) * c128 + (s2 >> 64);
    let mut r3 = s3 as u64;
    let r4 = ((hi4 as u128) * c128 + (s3 >> 64)) as u64;

    // Fold 2: fold bits >= k (`ov < 2^64` strictly guaranteed for k >= 254, c < 2^60!)
    let ov: u64 = if bit_k == 0 {
        r4
    } else {
        let top = (r4 << (64 - bit_k)) | (r3 >> bit_k);
        r3 &= (1u64 << bit_k) - 1;
        top
    };
    let prod2 = (ov as u128) * c128;
    let a0 = (r0 as u128) + (prod2 as u64 as u128);
    r0 = a0 as u64;
    let a1 = (r1 as u128) + (prod2 >> 64) + (a0 >> 64);
    r1 = a1 as u64;
    let a2 = (r2 as u128) + (a1 >> 64);
    r2 = a2 as u64;
    let a3 = (r3 as u128) + (a2 >> 64);
    r3 = a3 as u64;
    let top_carry = (a3 >> 64) as u64;

    // Final bit-k carry (at most 1!)
    let ov2 = if bit_k == 0 {
        top_carry
    } else {
        let t = (top_carry << (64 - bit_k)) | (r3 >> bit_k);
        if t != 0 {
            r3 &= (1u64 << bit_k) - 1;
        }
        t
    };
    if ov2 != 0 {
        // After wrap around 2^k, adding `ov2 * c` is strictly `< m`!
        let f0 = (r0 as u128) + (ov2 as u128) * c128;
        r0 = f0 as u64;
        let f1 = (r1 as u128) + (f0 >> 64);
        r1 = f1 as u64;
        let f2 = (r2 as u128) + (f1 >> 64);
        r2 = f2 as u64;
        r3 = r3.wrapping_add((f2 >> 64) as u64);
        return [r0, r1, r2, r3];
    }

    let r = [r0, r1, r2, r3];
    if cmp_4_words(r, m_raw) != Ordering::Less {
        sub_4_words(r, m_raw)
    } else {
        r
    }
}

/// Exact normalized 256-bit Barrett reduction for ANY 4-word modulus `vn` (`vn[3] >= 2^63`)
/// with precomputed `mu = floor(2^512 / vn)` (`mu[4] in {1, 2}`), requiring `un[4..8] < vn`.
/// Zero divisions, zero serial Knuth D loop, zero add-back!
#[inline(always)]
fn barrett_rem_4_words(un: &[u64; 8], vn: [u64; 4], mu: [u64; 5]) -> [u64; 4] {
    let u_hi = [un[4], un[5], un[6], un[7]];
    let p = mul_4x4_words(u_hi, [mu[0], mu[1], mu[2], mu[3]]);

    // q_hat = floor(u_hi * mu / 2^256) = p[4..8] + u_hi * mu[4] (guaranteed < 2^256!)
    let (mut q0, mut q1, mut q2, mut q3) = (p[4], p[5], p[6], p[7]);
    let m4 = mu[4] as u128;
    let s0 = (q0 as u128) + (u_hi[0] as u128) * m4;
    q0 = s0 as u64;
    let s1 = (q1 as u128) + (u_hi[1] as u128) * m4 + (s0 >> 64);
    q1 = s1 as u64;
    let s2 = (q2 as u128) + (u_hi[2] as u128) * m4 + (s1 >> 64);
    q2 = s2 as u64;
    q3 = ((q3 as u128) + (u_hi[3] as u128) * m4 + (s2 >> 64)) as u64;

    // Low 5 words of `q_hat * vn` (13 muls, straight-line pipelined)
    let v0 = vn[0] as u128;
    let v1 = vn[1] as u128;
    let v2 = vn[2] as u128;
    let v3 = vn[3] as u128;

    let q0_128 = q0 as u128;
    let t = q0_128 * v0;
    let m0 = t as u64;
    let t = q0_128 * v1 + (t >> 64);
    let mut m1 = t as u64;
    let t = q0_128 * v2 + (t >> 64);
    let mut m2 = t as u64;
    let t = q0_128 * v3 + (t >> 64);
    let mut m3 = t as u64;
    let mut m4w = (t >> 64) as u64;

    let q1_128 = q1 as u128;
    let t = q1_128 * v0 + (m1 as u128);
    m1 = t as u64;
    let t = q1_128 * v1 + (m2 as u128) + (t >> 64);
    m2 = t as u64;
    let t = q1_128 * v2 + (m3 as u128) + (t >> 64);
    m3 = t as u64;
    m4w = m4w
        .wrapping_add(q1.wrapping_mul(vn[3]))
        .wrapping_add((t >> 64) as u64);

    let q2_128 = q2 as u128;
    let t = q2_128 * v0 + (m2 as u128);
    m2 = t as u64;
    let t = q2_128 * v1 + (m3 as u128) + (t >> 64);
    m3 = t as u64;
    m4w = m4w
        .wrapping_add(q2.wrapping_mul(vn[2]))
        .wrapping_add((t >> 64) as u64);

    let q3_128 = q3 as u128;
    let t = q3_128 * v0 + (m3 as u128);
    m3 = t as u64;
    m4w = m4w
        .wrapping_add(q3.wrapping_mul(vn[1]))
        .wrapping_add((t >> 64) as u64);

    // r[0..5] = (un[0..5] - qm[0..5]) mod 2^320 (guaranteed `0 <= r < 3 * vn`!)
    let (mut r0, b0) = un[0].overflowing_sub(m0);
    let (r1a, b1a) = un[1].overflowing_sub(m1);
    let (mut r1, b1b) = r1a.overflowing_sub(u64::from(b0));
    let (r2a, b2a) = un[2].overflowing_sub(m2);
    let (mut r2, b2b) = r2a.overflowing_sub(u64::from(b1a | b1b));
    let (r3a, b3a) = un[3].overflowing_sub(m3);
    let (mut r3, b3b) = r3a.overflowing_sub(u64::from(b2a | b2b));
    let mut r4 = un[4]
        .wrapping_sub(m4w)
        .wrapping_sub(u64::from(b3a | b3b));

    while r4 != 0 || cmp_4_words([r0, r1, r2, r3], vn) != Ordering::Less {
        let (d0, sb0) = r0.overflowing_sub(vn[0]);
        let (d1a, sb1a) = r1.overflowing_sub(vn[1]);
        let (d1, sb1b) = d1a.overflowing_sub(u64::from(sb0));
        let (d2a, sb2a) = r2.overflowing_sub(vn[2]);
        let (d2, sb2b) = d2a.overflowing_sub(u64::from(sb1a | sb1b));
        let (d3a, sb3a) = r3.overflowing_sub(vn[3]);
        let (d3, sb3b) = d3a.overflowing_sub(u64::from(sb2a | sb2b));
        r0 = d0;
        r1 = d1;
        r2 = d2;
        r3 = d3;
        r4 = r4.wrapping_sub(u64::from(sb3a | sb3b));
    }
    [r0, r1, r2, r3]
}

/// Populate `vm.bigint_div_cache` for divisor `bid` (`2 <= nv <= 8`).
#[cold]
fn fill_div_cache(vm: &mut Vm, bid: u32, nv: usize) {
    let v_slice = vm.heap.bigints[bid as usize].limbs.as_slice();
    let top = read_u64_limb(v_slice, nv - 1);
    let shift = top.leading_zeros();
    let mut vn = [0u64; 8];
    if shift == 0 {
        unpack_u64_stack(v_slice, &mut vn);
    } else {
        let rshift = 64 - shift;
        let mut carry = 0u64;
        let full = v_slice.len() / 2;
        for i in 0..full {
            let w = (v_slice[2 * i] as u64) | ((v_slice[2 * i + 1] as u64) << 32);
            vn[i] = (w << shift) | carry;
            carry = w >> rshift;
        }
        if (v_slice.len() & 1) != 0 {
            let w = v_slice[v_slice.len() - 1] as u64;
            vn[full] = (w << shift) | carry;
        }
    }
    let recip = reciprocal_2by1(vn[nv - 1]);

    // Detect generalized 254..=256-bit Crandall modulus `m = 2^k - c` (`1 <= c < 2^60`)
    // or precompute exact 256-bit Barrett reciprocal `mu = floor(2^512 / vn)` for `nv == 4`.
    let mut m_raw = [0u64; 4];
    let mut crandall_k = 0u16;
    let mut crandall_c = 0u64;
    let mut has_barrett = false;
    let mut barrett_mu = [0u64; 5];

    if nv == 4 {
        unpack_u64_stack(v_slice, &mut m_raw);
        let k = 192 + (64 - m_raw[3].leading_zeros() as usize);
        if k >= 254 {
            let top_bits = k - 192;
            let top_mask = if top_bits == 64 {
                u64::MAX
            } else {
                (1u64 << top_bits) - 1
            };
            if m_raw[3] == top_mask
                && m_raw[2] == u64::MAX
                && m_raw[1] == u64::MAX
                && m_raw[0] != 0
            {
                let c = (!m_raw[0]).wrapping_add(1);
                if c > 0 && c < (1u64 << 60) {
                    crandall_k = k as u16;
                    crandall_c = c;
                }
            }
        }
        if crandall_k == 0 {
            // Compute exact `mu = floor(2^512 / vn[0..4])` via one-time Knuth D (`9 / 4` words).
            let mut num = [0u64; 9];
            num[8] = 1;
            let mut q = [0u64; 5];
            knuth_d_u64_core_with_recip(&mut num, &vn[..4], recip, Some(&mut q), 4);
            barrett_mu = q;
            has_barrett = true;
        }
    }

    vm.bigint_div_cache = BigIntDivCache {
        bid,
        shift: shift as u8,
        has_barrett,
        crandall_k,
        crandall_c,
        recip,
        vn,
        m_raw,
        barrett_mu,
    };
}

/// Fused BigInt modular multiplication `(a * b) % m` on stack `u64` words:
/// eliminates intermediate 512-bit heap allocation and `u64 -> u32 -> u64` round-trip!
#[inline(never)]
pub(crate) fn bigint_mul_mod_ids(
    vm: &mut Vm,
    aid: u32,
    bid: u32,
    mid: u32,
) -> Result<Value, Value> {
    let (a_neg, b_neg, a_len, b_len, m_len) = {
        let ba = &vm.heap.bigints[aid as usize];
        let bb = &vm.heap.bigints[bid as usize];
        let bm = &vm.heap.bigints[mid as usize];
        (ba.neg, bb.neg, ba.limbs.len(), bb.limbs.len(), bm.limbs.len())
    };
    if m_len == 0 {
        return Err(vm.throw_range_error("Division by zero"));
    }
    if a_len == 0 || b_len == 0 {
        return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
    }
    if bid == vm.heap.bigint_one_id
        || (!b_neg && b_len == 1 && vm.heap.bigints[bid as usize].limbs[0] == 1)
    {
        return Ok(Value::from_bigint_id(aid));
    }
    if aid == vm.heap.bigint_one_id
        || (!a_neg && a_len == 1 && vm.heap.bigints[aid as usize].limbs[0] == 1)
    {
        return Ok(Value::from_bigint_id(bid));
    }
    if a_len <= 8
        && b_len <= 8
        && m_len <= 16
        && (vm.heap.max_bigint_bits == 0 || vm.heap.max_bigint_bits >= 512)
    {
        let prod_neg = a_neg ^ b_neg;
        let prod = if aid == bid {
            let mut aw = [0u64; 4];
            unpack_u64_stack(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut aw);
            sqr_4_words(aw)
        } else {
            let mut aw = [0u64; 4];
            let mut bw = [0u64; 4];
            unpack_u64_stack(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut aw);
            unpack_u64_stack(vm.heap.bigints[bid as usize].limbs.as_slice(), &mut bw);
            mul_4x4_words(aw, bw)
        };
        // Fast direct Crandall hit: skip `nu` trimming, `m` comparison, and 168B `BigIntDivCache` copy!
        if vm.bigint_div_cache.bid == mid && vm.bigint_div_cache.crandall_k != 0 {
            let r = crandall_rem_4_words(
                &prod,
                vm.bigint_div_cache.crandall_k,
                vm.bigint_div_cache.crandall_c,
                vm.bigint_div_cache.m_raw,
            );
            return Ok(alloc_u64_result(vm, prod_neg, &r));
        }
        let mut nu = (a_len.div_ceil(2) + b_len.div_ceil(2)).min(8);
        while nu > 0 && prod[nu - 1] == 0 {
            nu -= 1;
        }
        if nu == 0 {
            return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
        }
        let nv = m_len.div_ceil(2);
        // Compare `prod[..nu]` against `m` directly in `u64` words
        let cmp = match nu.cmp(&nv) {
            Ordering::Equal => {
                let m_sl = vm.heap.bigints[mid as usize].limbs.as_slice();
                let mut ord = Ordering::Equal;
                for i in (0..nu).rev() {
                    let mw = read_u64_limb(m_sl, i);
                    match prod[i].cmp(&mw) {
                        Ordering::Equal => continue,
                        o => {
                            ord = o;
                            break;
                        }
                    }
                }
                ord
            }
            o => o,
        };
        match cmp {
            Ordering::Less => return Ok(alloc_u64_result(vm, prod_neg, &prod[..nu])),
            Ordering::Equal => return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id)),
            Ordering::Greater => {}
        }

        if nv == 1 {
            let d = read_u64_limb(vm.heap.bigints[mid as usize].limbs.as_slice(), 0);
            let shift = d.leading_zeros();
            let dn = d << shift;
            let recip = reciprocal_2by1(dn);
            let mut rem = 0u64;
            if shift == 0 {
                for i in (0..nu).rev() {
                    rem = div_rem_2by1(rem, prod[i], dn, recip).1;
                }
            } else {
                let rshift = 64 - shift;
                rem = prod[nu - 1] >> rshift;
                for i in (1..nu).rev() {
                    let shifted = (prod[i] << shift) | (prod[i - 1] >> rshift);
                    rem = div_rem_2by1(rem, shifted, dn, recip).1;
                }
                rem = div_rem_2by1(rem, prod[0] << shift, dn, recip).1 >> shift;
            }
            return Ok(alloc_u64_result(vm, prod_neg, &[rem]));
        }

        if vm.bigint_div_cache.bid != mid {
            fill_div_cache(vm, mid, nv);
        }
        let cache = vm.bigint_div_cache;
        if nv == 4 && cache.crandall_k != 0 {
            let r = crandall_rem_4_words(&prod, cache.crandall_k, cache.crandall_c, cache.m_raw);
            return Ok(alloc_u64_result(vm, prod_neg, &r));
        }

        let shift = cache.shift as u32;
        let recip = cache.recip;
        let m = nu - nv;

        let mut un = [0u64; 9];
        if shift == 0 {
            un[..nu].copy_from_slice(&prod[..nu]);
            un[nu] = 0;
        } else {
            let rshift = 64 - shift;
            let mut carry = 0u64;
            for i in 0..nu {
                let w = prod[i];
                un[i] = (w << shift) | carry;
                carry = w >> rshift;
            }
            un[nu] = carry;
        }

        if nv == 4 && cache.has_barrett && un[8] == 0 {
            let vn4 = [cache.vn[0], cache.vn[1], cache.vn[2], cache.vn[3]];
            if cmp_4_words([un[4], un[5], un[6], un[7]], vn4) == Ordering::Less {
                let un8 = [un[0], un[1], un[2], un[3], un[4], un[5], un[6], un[7]];
                let mut r = barrett_rem_4_words(&un8, vn4, cache.barrett_mu);
                if shift != 0 {
                    let lshift = 64 - shift;
                    r[0] = (r[0] >> shift) | (r[1] << lshift);
                    r[1] = (r[1] >> shift) | (r[2] << lshift);
                    r[2] = (r[2] >> shift) | (r[3] << lshift);
                    r[3] >>= shift;
                }
                return Ok(alloc_u64_result(vm, prod_neg, &r));
            }
        }

        match nv {
            2 => {
                let vn2 = [cache.vn[0], cache.vn[1]];
                knuth_d_rem_fixed::<2>(&mut un[..=nu], &vn2, recip, m);
            }
            3 => {
                let vn3 = [cache.vn[0], cache.vn[1], cache.vn[2]];
                knuth_d_rem_fixed::<3>(&mut un[..=nu], &vn3, recip, m);
            }
            4 => {
                let vn4 = [cache.vn[0], cache.vn[1], cache.vn[2], cache.vn[3]];
                knuth_d_rem_fixed::<4>(&mut un[..=nu], &vn4, recip, m);
            }
            _ => {
                knuth_d_u64_core_with_recip(&mut un[..=nu], &cache.vn[..nv], recip, None, m);
            }
        }

        if shift != 0 {
            let lshift = 64 - shift;
            for i in 0..(nv - 1) {
                un[i] = (un[i] >> shift) | (un[i + 1] << lshift);
            }
            un[nv - 1] >>= shift;
        }
        return Ok(alloc_u64_result(vm, prod_neg, &un[..nv]));
    }

    let prod_val = bigint_mul_ids(vm, aid, bid)?;
    let pid = prod_val.as_bigint_id().unwrap();
    bigint_mod_ids(vm, pid, mid)
}

/// Fast direct BigInt multiplication for two already-unboxed BigInt IDs (in-place allocation + unrolled 4x4).
#[inline(never)]
pub(crate) fn bigint_mul_ids(vm: &mut Vm, aid: u32, bid: u32) -> Result<Value, Value> {
    let (a_neg, b_neg, a_len, b_len) = {
        let ba = &vm.heap.bigints[aid as usize];
        let bb = &vm.heap.bigints[bid as usize];
        (ba.neg, bb.neg, ba.limbs.len(), bb.limbs.len())
    };
    if a_len == 0 || b_len == 0 {
        return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
    }
    if bid == vm.heap.bigint_one_id
        || (!b_neg && b_len == 1 && vm.heap.bigints[bid as usize].limbs[0] == 1)
    {
        return Ok(Value::from_bigint_id(aid));
    }
    if aid == vm.heap.bigint_one_id
        || (!a_neg && a_len == 1 && vm.heap.bigints[aid as usize].limbs[0] == 1)
    {
        return Ok(Value::from_bigint_id(bid));
    }
    if a_len <= 8
        && b_len <= 8
        && (vm.heap.max_bigint_bits == 0 || vm.heap.max_bigint_bits >= 512)
    {
        if aid == bid {
            let na = a_len.div_ceil(2);
            if na == 1 {
                let aw = read_u64_limb(&vm.heap.bigints[aid as usize].limbs, 0) as u128;
                let p = aw * aw;
                return Ok(alloc_u64_result(vm, false, &[p as u64, (p >> 64) as u64]));
            }
            let mut aw = [0u64; 4];
            unpack_u64_stack(&vm.heap.bigints[aid as usize].limbs, &mut aw);
            let out = sqr_4_words(aw);
            return Ok(alloc_u64_result(vm, false, &out[..2 * na]));
        }
        let na = a_len.div_ceil(2);
        let nb = b_len.div_ceil(2);
        let neg = a_neg ^ b_neg;
        if na == 1 && nb == 1 {
            let p = (read_u64_limb(&vm.heap.bigints[aid as usize].limbs, 0) as u128)
                * (read_u64_limb(&vm.heap.bigints[bid as usize].limbs, 0) as u128);
            return Ok(alloc_u64_result(vm, neg, &[p as u64, (p >> 64) as u64]));
        }
        let mut aw = [0u64; 4];
        let mut bw = [0u64; 4];
        unpack_u64_stack(&vm.heap.bigints[aid as usize].limbs, &mut aw);
        unpack_u64_stack(&vm.heap.bigints[bid as usize].limbs, &mut bw);
        let out = mul_4x4_words(aw, bw);
        return Ok(alloc_u64_result(vm, neg, &out[..na + nb]));
    }
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if vm.heap.max_heap_bytes != 0 {
        let est_bytes = (a_len.saturating_add(b_len)).saturating_mul(4);
        if est_bytes > 64 {
            vm.ensure_heap_budget_or_oom(est_bytes)?;
        }
    }
    let res = if aid == bid {
        vm.heap.bigints[aid as usize].sqr_checked_limit(max_bits)
    } else {
        vm.heap.bigints[aid as usize].mul_checked_limit(&vm.heap.bigints[bid as usize], max_bits)
    };
    match res {
        Ok(v) => Ok(alloc_bigint_val(vm, v)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

/// Fast direct BigInt remainder (`a % b`) for two already-unboxed BigInt IDs:
/// uses 1-entry MRU divisor normalization cache, const-generic unrolled Knuth D (`nv = 2, 3, 4`),
/// and in-place result writes with zero redundant stack arrays!
#[inline(never)]
pub(crate) fn bigint_mod_ids(vm: &mut Vm, aid: u32, bid: u32) -> Result<Value, Value> {
    let (u_neg, u_len, v_len) = {
        let ba = &vm.heap.bigints[aid as usize];
        let bb = &vm.heap.bigints[bid as usize];
        (ba.neg, ba.limbs.len(), bb.limbs.len())
    };
    if v_len == 0 {
        return Err(vm.throw_range_error("Division by zero"));
    }
    if u_len == 0 {
        return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
    }
    match BigIntVal::cmp_mag(&vm.heap.bigints[aid as usize].limbs, &vm.heap.bigints[bid as usize].limbs) {
        Ordering::Less => return Ok(Value::from_bigint_id(aid)),
        Ordering::Equal => return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id)),
        Ordering::Greater => {}
    }

    let nu = u_len.div_ceil(2);
    let nv = v_len.div_ceil(2);

    if nv == 1 && nu <= 16 {
        let d = read_u64_limb(&vm.heap.bigints[bid as usize].limbs, 0);
        let shift = d.leading_zeros();
        let dn = d << shift;
        let recip = reciprocal_2by1(dn);
        let mut uw = [0u64; 16];
        unpack_u64_stack(&vm.heap.bigints[aid as usize].limbs, &mut uw);
        let mut rem = 0u64;
        if shift == 0 {
            for i in (0..nu).rev() {
                rem = div_rem_2by1(rem, uw[i], dn, recip).1;
            }
        } else {
            let rshift = 64 - shift;
            rem = uw[nu - 1] >> rshift;
            for i in (1..nu).rev() {
                let shifted = (uw[i] << shift) | (uw[i - 1] >> rshift);
                rem = div_rem_2by1(rem, shifted, dn, recip).1;
            }
            rem = div_rem_2by1(rem, uw[0] << shift, dn, recip).1 >> shift;
        }
        return Ok(alloc_u64_result(vm, u_neg, &[rem]));
    }

    if (2..=8).contains(&nv) && nu <= 16 {
        // Populate or reuse 1-entry MRU divisor cache (cleared on GC sweep).
        if vm.bigint_div_cache.bid != bid {
            fill_div_cache(vm, bid, nv);
        }

        let cache = vm.bigint_div_cache;
        let shift = cache.shift as u32;
        let recip = cache.recip;
        let m = nu - nv;

        if nu <= 8 {
            if nv == 4 && cache.crandall_k != 0 {
                let mut prod = [0u64; 8];
                unpack_u64_stack(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut prod);
                let r = crandall_rem_4_words(&prod, cache.crandall_k, cache.crandall_c, cache.m_raw);
                return Ok(alloc_u64_result(vm, u_neg, &r));
            }
            let mut un = [0u64; 9];
            normalize_u32_into_u64(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut un, shift);
            if nv == 4 && cache.has_barrett && un[8] == 0 {
                let vn4 = [cache.vn[0], cache.vn[1], cache.vn[2], cache.vn[3]];
                if cmp_4_words([un[4], un[5], un[6], un[7]], vn4) == Ordering::Less {
                    let un8 = [un[0], un[1], un[2], un[3], un[4], un[5], un[6], un[7]];
                    let mut r = barrett_rem_4_words(&un8, vn4, cache.barrett_mu);
                    if shift != 0 {
                        let lshift = 64 - shift;
                        r[0] = (r[0] >> shift) | (r[1] << lshift);
                        r[1] = (r[1] >> shift) | (r[2] << lshift);
                        r[2] = (r[2] >> shift) | (r[3] << lshift);
                        r[3] >>= shift;
                    }
                    return Ok(alloc_u64_result(vm, u_neg, &r));
                }
            }
            match nv {
                2 => {
                    let vn2 = [cache.vn[0], cache.vn[1]];
                    knuth_d_rem_fixed::<2>(&mut un[..=nu], &vn2, recip, m);
                }
                3 => {
                    let vn3 = [cache.vn[0], cache.vn[1], cache.vn[2]];
                    knuth_d_rem_fixed::<3>(&mut un[..=nu], &vn3, recip, m);
                }
                4 => {
                    let vn4 = [cache.vn[0], cache.vn[1], cache.vn[2], cache.vn[3]];
                    knuth_d_rem_fixed::<4>(&mut un[..=nu], &vn4, recip, m);
                }
                _ => {
                    knuth_d_u64_core_with_recip(&mut un[..=nu], &cache.vn[..nv], recip, None, m);
                }
            }
            if shift != 0 {
                let lshift = 64 - shift;
                for i in 0..(nv - 1) {
                    un[i] = (un[i] >> shift) | (un[i + 1] << lshift);
                }
                un[nv - 1] >>= shift;
            }
            return Ok(alloc_u64_result(vm, u_neg, &un[..nv]));
        }

        let mut un = [0u64; 17];
        normalize_u32_into_u64(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut un, shift);

        match nv {
            2 => {
                let vn2 = [cache.vn[0], cache.vn[1]];
                knuth_d_rem_fixed::<2>(&mut un[..=nu], &vn2, recip, m);
            }
            3 => {
                let vn3 = [cache.vn[0], cache.vn[1], cache.vn[2]];
                knuth_d_rem_fixed::<3>(&mut un[..=nu], &vn3, recip, m);
            }
            4 => {
                let vn4 = [cache.vn[0], cache.vn[1], cache.vn[2], cache.vn[3]];
                knuth_d_rem_fixed::<4>(&mut un[..=nu], &vn4, recip, m);
            }
            _ => {
                knuth_d_u64_core_with_recip(&mut un[..=nu], &cache.vn[..nv], recip, None, m);
            }
        }

        // Unshift remainder in-place inside `un[0..nv]`
        if shift != 0 {
            let lshift = 64 - shift;
            for i in 0..(nv - 1) {
                un[i] = (un[i] >> shift) | (un[i + 1] << lshift);
            }
            un[nv - 1] >>= shift;
        }
        return Ok(alloc_u64_result(vm, u_neg, &un[..nv]));
    }

    match vm.heap.bigints[aid as usize].rem_checked(&vm.heap.bigints[bid as usize]) {
        Ok(r) => Ok(alloc_bigint_val(vm, r)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

/// Fast direct BigInt right shift (`a >> b`) for two already-unboxed BigInt IDs.
#[inline(never)]
pub(crate) fn bigint_shr_ids(vm: &mut Vm, aid: u32, bid: u32) -> Result<Value, Value> {
    // Ultra-fast `x >> 1n` for non-negative inline BigInts (e.g. binary exponentiation loops!)
    let is_shift_one = bid == vm.heap.bigint_one_id || {
        let bb = &vm.heap.bigints[bid as usize];
        !bb.neg && bb.limbs.len() == 1 && bb.limbs[0] == 1
    };
    if is_shift_one {
        let (a_neg, a_len, low0) = {
            let ba = &vm.heap.bigints[aid as usize];
            let sl = ba.limbs.as_slice();
            (ba.neg, sl.len(), sl.first().copied().unwrap_or(0))
        };
        if !a_neg && a_len <= INLINE_U32_CAP {
            if a_len == 0 || (a_len == 1 && low0 <= 1) {
                return Ok(Value::from_bigint_id(vm.heap.bigint_zero_id));
            }
            if a_len == 1 && (low0 >> 1) == 1 {
                return Ok(Value::from_bigint_id(vm.heap.bigint_one_id));
            }
            // Ultra-fast 256-bit (`<= 8` u32 limbs) `x >> 1n` in `u64` words: zero 64B stack memset!
            if a_len <= 8 {
                let mut aw = [0u64; 4];
                unpack_u64_stack(vm.heap.bigints[aid as usize].limbs.as_slice(), &mut aw);
                let out = [
                    (aw[0] >> 1) | (aw[1] << 63),
                    (aw[1] >> 1) | (aw[2] << 63),
                    (aw[2] >> 1) | (aw[3] << 63),
                    aw[3] >> 1,
                ];
                return Ok(alloc_u64_result(vm, false, &out));
            }
            // Shift `u32` limbs right by 1 directly into the destination slot (zero `[u64; 8]` round-trip!)
            let mut data = [0u32; INLINE_U32_CAP];
            {
                let sl = vm.heap.bigints[aid as usize].limbs.as_slice();
                for i in 0..(a_len - 1) {
                    data[i] = (sl[i] >> 1) | (sl[i + 1] << 31);
                }
                data[a_len - 1] = sl[a_len - 1] >> 1;
            }
            let new_len = if data[a_len - 1] == 0 { a_len - 1 } else { a_len };
            let (id, slot) = vm.heap.alloc_bigint_slot();
            slot.neg = false;
            match &mut slot.limbs {
                InlineLimbs::Inline { len, data: dst } => {
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), dst.as_mut_ptr(), new_len);
                    }
                    *len = new_len as u8;
                }
                InlineLimbs::Heap(_) => {
                    slot.limbs = InlineLimbs::Inline {
                        len: new_len as u8,
                        data,
                    };
                }
            }
            return Ok(Value::from_bigint_id(id));
        }
    }
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if vm.heap.max_heap_bytes != 0 {
        let ba = &vm.heap.bigints[aid as usize];
        let bb = &vm.heap.bigints[bid as usize];
        if bb.neg && !ba.is_zero() && bb.limbs.len() == 1 {
            let est_bits = ba.bit_len().saturating_add(bb.limbs[0] as usize).min(max_bits);
            let est_bytes = est_bits.div_ceil(8);
            if est_bytes > 64 {
                vm.ensure_heap_budget_or_oom(est_bytes)?;
            }
        }
    }
    let res = vm.heap.bigints[aid as usize]
        .shr_checked_limit(&vm.heap.bigints[bid as usize], max_bits);
    match res {
        Ok(v) => Ok(alloc_bigint_val(vm, v)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

/// Fast direct BigInt `<` for two already-unboxed BigInt IDs.
#[inline(always)]
pub(crate) fn bigint_lt_ids(vm: &Vm, aid: u32, bid: u32) -> bool {
    if aid == bid {
        return false;
    }
    if aid == vm.heap.bigint_zero_id {
        let bb = &vm.heap.bigints[bid as usize];
        return !bb.neg && !bb.is_zero();
    }
    if bid == vm.heap.bigint_zero_id {
        return vm.heap.bigints[aid as usize].neg;
    }
    vm.heap.bigints[aid as usize].cmp(&vm.heap.bigints[bid as usize]) == Ordering::Less
}

/// Fast direct BigInt `<=` for two already-unboxed BigInt IDs.
#[inline(always)]
pub(crate) fn bigint_lte_ids(vm: &Vm, aid: u32, bid: u32) -> bool {
    if aid == bid {
        return true;
    }
    if aid == vm.heap.bigint_zero_id {
        return !vm.heap.bigints[bid as usize].neg;
    }
    if bid == vm.heap.bigint_zero_id {
        let ba = &vm.heap.bigints[aid as usize];
        return ba.neg || ba.is_zero();
    }
    vm.heap.bigints[aid as usize].cmp(&vm.heap.bigints[bid as usize]) != Ordering::Greater
}

#[inline(never)]
pub(crate) fn bigint_mul(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return bigint_mul_ids(vm, aid, bid);
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    match ba.mul_checked_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_div(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        let res = vm.heap.bigints[aid as usize].div_rem(&vm.heap.bigints[bid as usize]);
        return match res {
            Ok((q, _)) => Ok(alloc_bigint_val(vm, q)),
            Err(msg) => Err(vm.throw_range_error(msg)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.div_rem(&bb) {
        Ok((q, _)) => Ok(alloc_bigint_val(vm, q)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

#[inline(never)]
pub(crate) fn bigint_mod(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return bigint_mod_ids(vm, aid, bid);
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.rem_checked(&bb) {
        Ok(r) => Ok(alloc_bigint_val(vm, r)),
        Err(msg) => Err(vm.throw_range_error(msg)),
    }
}

#[inline(never)]
pub(crate) fn bigint_pow(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    const POW10_U64: [u64; 20] = [
        1,
        10,
        100,
        1_000,
        10_000,
        100_000,
        1_000_000,
        10_000_000,
        100_000_000,
        1_000_000_000,
        10_000_000_000,
        100_000_000_000,
        1_000_000_000_000,
        10_000_000_000_000,
        100_000_000_000_000,
        1_000_000_000_000_000,
        10_000_000_000_000_000,
        100_000_000_000_000_000,
        1_000_000_000_000_000_000,
        10_000_000_000_000_000_000,
    ];
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        {
            let ba = &vm.heap.bigints[aid as usize];
            let bb = &vm.heap.bigints[bid as usize];
            if bb.is_zero() {
                return Ok(Value::from_bigint_id(vm.heap.bigint_one_id));
            }
            if !bb.neg && bb.limbs.len() == 1 {
                let exp = bb.limbs[0];
                if exp == 1 {
                    return Ok(Value::from_bigint_id(aid));
                }
                if !ba.neg && ba.limbs.len() == 1 && ba.limbs[0] == 10 && exp <= 19 {
                    let v = POW10_U64[exp as usize];
                    let bits = (64 - v.leading_zeros()) as usize;
                    if bits <= max_bits {
                        return Ok(alloc_u64_result(vm, false, &[v]));
                    }
                }
            }
        }
        if vm.heap.max_heap_bytes != 0 {
            let ba = &vm.heap.bigints[aid as usize];
            let bb = &vm.heap.bigints[bid as usize];
            if !bb.neg && !ba.is_zero() && ba.bit_len() >= 2 && bb.limbs.len() == 1 {
                let est_bits = (ba.bit_len() - 1)
                    .saturating_mul(bb.limbs[0] as usize)
                    .saturating_add(1);
                if est_bits <= max_bits {
                    let est_bytes = est_bits.div_ceil(8);
                    if est_bytes > 64 {
                        vm.ensure_heap_budget_or_oom(est_bytes)?;
                    }
                }
            }
        }
        let res = vm.heap.bigints[aid as usize]
            .pow_checked_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.pow_checked_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_bitand(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        // Ultra-fast parity mask (`x & 1n` / `1n & x`): mathematically exact for both positive
        // and negative two's-complement integers (`(-x) & 1 == (~x + 1) & 1 == x & 1`)!
        let ba = &vm.heap.bigints[aid as usize];
        let bb = &vm.heap.bigints[bid as usize];
        if bid == vm.heap.bigint_one_id || (!bb.neg && bb.limbs.len() == 1 && bb.limbs[0] == 1) {
            let odd = !ba.is_zero() && (ba.limbs[0] & 1) != 0;
            return Ok(Value::from_bigint_id(if odd {
                vm.heap.bigint_one_id
            } else {
                vm.heap.bigint_zero_id
            }));
        }
        if aid == vm.heap.bigint_one_id || (!ba.neg && ba.limbs.len() == 1 && ba.limbs[0] == 1) {
            let odd = !bb.is_zero() && (bb.limbs[0] & 1) != 0;
            return Ok(Value::from_bigint_id(if odd {
                vm.heap.bigint_one_id
            } else {
                vm.heap.bigint_zero_id
            }));
        }
        let res = ba.bitand_limit(bb, max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitand_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_bitor(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        let res = vm.heap.bigints[aid as usize]
            .bitor_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitor_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_bitxor(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        let res = vm.heap.bigints[aid as usize]
            .bitxor_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.bitxor_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_shl(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        if vm.heap.max_heap_bytes != 0 {
            let ba = &vm.heap.bigints[aid as usize];
            let bb = &vm.heap.bigints[bid as usize];
            if !bb.neg && !ba.is_zero() && bb.limbs.len() == 1 {
                let est_bits = ba.bit_len().saturating_add(bb.limbs[0] as usize);
                if est_bits <= max_bits {
                    let est_bytes = est_bits.div_ceil(8);
                    if est_bytes > 64 {
                        vm.ensure_heap_budget_or_oom(est_bytes)?;
                    }
                }
            }
        }
        let res = vm.heap.bigints[aid as usize]
            .shl_checked_limit(&vm.heap.bigints[bid as usize], max_bits);
        return match res {
            Ok(v) => Ok(alloc_bigint_val(vm, v)),
            Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
        };
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    match ba.shl_checked_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_shr(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return bigint_shr_ids(vm, aid, bid);
    }
    let (ba, bb) = require_both_bigints(vm, a, b)?;
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    match ba.shr_checked_limit(&bb, max_bits) {
        Ok(res) => Ok(alloc_bigint_val(vm, res)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_ushr(vm: &mut Vm, a: Value, b: Value) -> Result<Value, Value> {
    // Evaluate `ToNumeric(a)` and `ToNumeric(b)` first per ECMA-262 §13.15.3.
    let _ = require_both_bigints(vm, a, b)?;
    Err(vm.throw_type_error("BigInts have no unsigned right shift, use >> instead"))
}

#[inline(never)]
pub(crate) fn bigint_neg(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let bi = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].negate();
    Ok(alloc_bigint_val(vm, bi))
}

#[inline(never)]
pub(crate) fn bigint_bitnot(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    let res = vm.heap.bigints[a.as_bigint_id().unwrap() as usize].bitnot_limit(max_bits);
    match res {
        Ok(v) => Ok(alloc_bigint_val(vm, v)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_inc(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    let res = vm.heap.bigints[a.as_bigint_id().unwrap() as usize]
        .add_checked_limit(&BigIntVal::from_u64(1), max_bits);
    match res {
        Ok(v) => Ok(alloc_bigint_val(vm, v)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

#[inline(never)]
pub(crate) fn bigint_dec(vm: &mut Vm, a: Value) -> Result<Value, Value> {
    let (max_bits, enforced) = effective_max_bigint_bits(vm);
    let res = vm.heap.bigints[a.as_bigint_id().unwrap() as usize]
        .sub_checked_limit(&BigIntVal::from_u64(1), max_bits);
    match res {
        Ok(v) => Ok(alloc_bigint_val(vm, v)),
        Err(err) => Err(map_bigint_op_err(vm, err, max_bits, enforced)),
    }
}

/// ECMA-262 §7.2.13 `IsLessThan` ordering helper for mixed `BigInt`/`Number`/`String`/Object comparisons.
/// Returns `Ok(None)` when the comparison is indeterminate (`NaN` or unparseable string).
#[inline(never)]
fn bigint_compare(vm: &mut Vm, a: Value, b: Value) -> Result<Option<Ordering>, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return Ok(Some(
            vm.heap.bigints[aid as usize].cmp(&vm.heap.bigints[bid as usize]),
        ));
    }
    let px_val = to_primitive_with_hint(vm, a, PrimHint::Number)?;
    let px = snap_prim(vm, px_val);
    let py_val = to_primitive_with_hint(vm, b, PrimHint::Number)?;
    let py = snap_prim(vm, py_val);

    match (px, py) {
        (OwnedPrim::Str(sa), OwnedPrim::Str(sb)) => Ok(Some(sa.cmp(&sb))),
        (OwnedPrim::BigInt(ba), OwnedPrim::Str(sb)) => match BigIntVal::from_js_string(&sb) {
            Ok(bb) => Ok(Some(ba.cmp(&bb))),
            Err(ParseBigIntErr::Syntax) => Ok(None),
            Err(ParseBigIntErr::Range | ParseBigIntErr::BitLimit(_)) => {
                // Valid huge integer string exceeding MAX_BIGINT_BITS: compare by its sign.
                let s_neg = sb.trim_matches(is_js_whitespace).starts_with('-');
                Ok(Some(if s_neg { Ordering::Greater } else { Ordering::Less }))
            }
        },
        (OwnedPrim::Str(sa), OwnedPrim::BigInt(bb)) => match BigIntVal::from_js_string(&sa) {
            Ok(ba) => Ok(Some(ba.cmp(&bb))),
            Err(ParseBigIntErr::Syntax) => Ok(None),
            Err(ParseBigIntErr::Range | ParseBigIntErr::BitLimit(_)) => {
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

#[inline]
pub(crate) fn bigint_lt(vm: &mut Vm, a: Value, b: Value) -> Result<bool, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return Ok(bigint_lt_ids(vm, aid, bid));
    }
    Ok(bigint_compare(vm, a, b)? == Some(Ordering::Less))
}

#[inline]
pub(crate) fn bigint_lte(vm: &mut Vm, a: Value, b: Value) -> Result<bool, Value> {
    if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
        return Ok(bigint_lte_ids(vm, aid, bid));
    }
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

    #[test]
    fn div_rem_2by1_exhaustive_corners_and_fuzz() {
        let ds: &[u64] = &[
            1u64 << 63,
            (1u64 << 63) + 1,
            (1u64 << 63) + 2,
            0x8000_0000_ffff_ffff,
            0x8000_0001_0000_0000,
            0xabcd_ef01_2345_6789,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        let u0s: &[u64] = &[
            0,
            1,
            2,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &d in ds {
            let v = reciprocal_2by1(d);
            let u1s = [0u64, 1, 2, d / 2, d - 2, d - 1];
            for &u1 in &u1s {
                for &u0 in u0s {
                    let (q, r) = div_rem_2by1(u1, u0, d, v);
                    let num = ((u1 as u128) << 64) | (u0 as u128);
                    let eq = (num / (d as u128)) as u64;
                    let er = (num % (d as u128)) as u64;
                    assert_eq!((q, r), (eq, er), "mismatch for d={d:#x} u1={u1:#x} u0={u0:#x}");
                }
            }
        }
        // Deterministic xorshift64 fuzz across 100,000 random triples
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..100_000 {
            let d = next() | (1u64 << 63);
            let u1 = next() % d;
            let u0 = next();
            let v = reciprocal_2by1(d);
            let (q, r) = div_rem_2by1(u1, u0, d, v);
            let num = ((u1 as u128) << 64) | (u0 as u128);
            assert_eq!(q as u128, num / (d as u128));
            assert_eq!(r as u128, num % (d as u128));
        }
    }

    #[test]
    fn u64_knuth_d_and_sqr_large_and_inline() {
        // Test 256-bit, 512-bit, and >1024-bit (heap spill) squaring, multiplication, and div/rem
        let p25519 = bi("0x7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffed");
        let a = bi("0x123456789abcdef0fedcba9876543210a5a5a5a55a5a5a5a0123456789abcdef");
        let sq1 = a.sqr_checked().unwrap();
        let sq2 = a.mul_checked(&a).unwrap();
        assert_eq!(sq1, sq2);
        let (q, r) = sq1.div_rem(&p25519).unwrap();
        assert_eq!(r, sq1.rem_checked(&p25519).unwrap());
        assert_eq!(q.mul_checked(&p25519).unwrap().add_checked(&r).unwrap(), sq1);

        // > 1024-bit heap spill test (exercises Vec<u64> fallback of mul & Knuth D)
        let big_u = bi("1").shl_checked(&bi("1200")).unwrap().sub_checked(&bi("17")).unwrap();
        let big_v = bi("1").shl_checked(&bi("600")).unwrap().sub_checked(&bi("35")).unwrap();
        let (bq, br) = big_u.div_rem(&big_v).unwrap();
        assert_eq!(br, big_u.rem_checked(&big_v).unwrap());
        assert_eq!(bq.mul_checked(&big_v).unwrap().add_checked(&br).unwrap(), big_u);
        assert_eq!(big_v.sqr_checked().unwrap(), big_v.mul_checked(&big_v).unwrap());
        // Radix 16 fast nibble formatting matches decimal roundtrip
        let hex = sq1.to_str_radix(16);
        assert_eq!(BigIntVal::from_js_string(&format!("0x{hex}")).unwrap(), sq1);
    }

    #[test]
    fn crandall_and_barrett_256bit_exact_parity_with_knuth_d() {
        let mut seed = 0x517cc1b727220a95u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        // 1. Generalized Crandall moduli: 2^255-19 (Curve25519), 2^256-2^32-977 (secp256k1), 2^254-1, 2^256-189, 2^255-(2^59-1)
        let crandall_moduli = [
            bi("0x7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffed"),
            bi("0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f"),
            bi("0x3fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"),
            bi("0xffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff43"),
            bi("0x7ffffffffffffffffffffffffffffffffffffffffffffffff800000000000001"),
            bi("0x7ffffffffffffffffffffffffffffffffffffffffffffffff7fffffffffffff9"),
        ];
        for m in &crandall_moduli {
            let mut m_raw = [0u64; 4];
            unpack_u64_stack(m.limbs.as_slice(), &mut m_raw);
            let k = (192 + (64 - m_raw[3].leading_zeros() as usize)) as u16;
            let c = (!m_raw[0]).wrapping_add(1);
            // Extreme boundary test: all-1s 512-bit product, m-1, m, m+1, and 200 random 512-bit inputs
            let mut cases = vec![
                [u64::MAX; 8],
                [m_raw[0], m_raw[1], m_raw[2], m_raw[3], 0, 0, 0, 0],
                [m_raw[0].wrapping_add(1), m_raw[1], m_raw[2], m_raw[3], 0, 0, 0, 0],
            ];
            for _ in 0..200 {
                cases.push([next(), next(), next(), next(), next(), next(), next(), next()]);
            }
            for prod in cases {
                let fast = crandall_rem_4_words(&prod, k, c, m_raw);
                let fast_bi = BigIntVal {
                    neg: false,
                    limbs: InlineLimbs::from_u64_slice(&fast),
                };
                let prod_bi = BigIntVal {
                    neg: false,
                    limbs: InlineLimbs::from_u64_slice(&prod),
                };
                let ref_bi = prod_bi.rem_checked(m).unwrap();
                assert_eq!(fast_bi, ref_bi, "Crandall mismatch for k={k}, c={c}");
            }
        }

        // 2. Arbitrary 256-bit non-Crandall moduli: Barrett vs Knuth D across 200 random moduli & products
        for _ in 0..40 {
            let m_words = [next() | 1, next(), next(), (next() >> (next() & 63)) | 1];
            let m_bi = BigIntVal {
                neg: false,
                limbs: InlineLimbs::from_u64_slice(&m_words),
            };
            let shift = m_words[3].leading_zeros();
            let mut vn = [0u64; 4];
            if shift == 0 {
                vn = m_words;
            } else {
                let rshift = 64 - shift;
                vn[0] = m_words[0] << shift;
                vn[1] = (m_words[1] << shift) | (m_words[0] >> rshift);
                vn[2] = (m_words[2] << shift) | (m_words[1] >> rshift);
                vn[3] = (m_words[3] << shift) | (m_words[2] >> rshift);
            }
            let recip = reciprocal_2by1(vn[3]);
            let mut num = [0u64; 9];
            num[8] = 1;
            let mut mu = [0u64; 5];
            knuth_d_u64_core_with_recip(&mut num, &vn, recip, Some(&mut mu), 4);

            for _ in 0..20 {
                // Generate `a < m` and `b < m` so `prod = a * b < m^2` -> `prod << shift < vn * 2^256`
                let a = BigIntVal {
                    neg: false,
                    limbs: InlineLimbs::from_u64_slice(&[next(), next(), next(), next()]),
                }
                .rem_checked(&m_bi)
                .unwrap();
                let b = BigIntVal {
                    neg: false,
                    limbs: InlineLimbs::from_u64_slice(&[next(), next(), next(), next()]),
                }
                .rem_checked(&m_bi)
                .unwrap();
                let prod_bi = a.mul_checked(&b).unwrap();
                let mut prod = [0u64; 8];
                unpack_u64_stack(prod_bi.limbs.as_slice(), &mut prod);
                let mut un = [0u64; 8];
                if shift == 0 {
                    un = prod;
                } else {
                    let rshift = 64 - shift;
                    let mut carry = 0u64;
                    for i in 0..8 {
                        un[i] = (prod[i] << shift) | carry;
                        carry = prod[i] >> rshift;
                    }
                    assert_eq!(carry, 0);
                }
                assert_eq!(cmp_4_words([un[4], un[5], un[6], un[7]], vn), Ordering::Less);
                let mut r = barrett_rem_4_words(&un, vn, mu);
                if shift != 0 {
                    let lshift = 64 - shift;
                    r[0] = (r[0] >> shift) | (r[1] << lshift);
                    r[1] = (r[1] >> shift) | (r[2] << lshift);
                    r[2] = (r[2] >> shift) | (r[3] << lshift);
                    r[3] >>= shift;
                }
                let fast_bi = BigIntVal {
                    neg: false,
                    limbs: InlineLimbs::from_u64_slice(&r),
                };
                let ref_bi = prod_bi.rem_checked(&m_bi).unwrap();
                assert_eq!(fast_bi, ref_bi, "Barrett mismatch for shift={shift}");
            }
        }
    }
}

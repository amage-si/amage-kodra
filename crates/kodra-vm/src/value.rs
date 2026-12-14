use std::fmt;

/// 64-bit NaN-boxed JavaScript value (8 bytes, `Copy`).
///
/// Layout:
/// - `< TAG_INT` (`0xfff9_0000_0000_0000`): raw IEEE-754 `f64` (including canonical `NaN = 0x7ff8_...` and hardware `-NaN = 0xfff8_...`).
/// - `TAG_INT    (0xfff9_0000_0000_0000 | u32)`: inline signed `i32`.
/// - `TAG_PRIM   (0xfffa_0000_0000_0000 | u32)`: `undefined`, `null`, `false`, `true`, `empty`.
/// - `TAG_STR    (0xfffb_0000_0000_0000 | u32)`: arena string handle (`u32`).
/// - `TAG_OBJ    (0xfffc_0000_0000_0000 | u32)`: arena object handle (`u32`).
/// - `TAG_SYM    (0xfffd_0000_0000_0000 | u32)`: symbol handle (`u32`).
///
/// Notice:
/// - `is_f64()` is a single unsigned compare `bits < TAG_INT`.
/// - `is_number()` is a single unsigned compare `bits < TAG_PRIM`.
/// - Raw x86-64/ARM64 SSE/NEON `f64` results never collide with `TAG_INT..=TAG_SYM`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Value(pub u64);

pub const CANONICAL_NAN: u64 = 0x7ff8_0000_0000_0000;
pub const TAG_SHIFT: u32 = 48;
pub const TAG_MASK: u64 = 0xffff_0000_0000_0000;
pub const PAYLOAD_MASK: u64 = 0x0000_0000_ffff_ffff;

pub const TAG_INT: u64 = 0xfff9_0000_0000_0000;
pub const TAG_PRIM: u64 = 0xfffa_0000_0000_0000;
pub const TAG_STR: u64 = 0xfffb_0000_0000_0000;
pub const TAG_OBJ: u64 = 0xfffc_0000_0000_0000;
pub const TAG_SYM: u64 = 0xfffd_0000_0000_0000;
pub const TAG_BIGINT: u64 = 0xfffe_0000_0000_0000;

/// Special sentinel values returned by Cranelift JIT helpers / compiled functions.
pub const JIT_EXCEPTION_BITS: u64 = 0xffff_0000_0000_0001;
pub const JIT_BAILOUT_BITS: u64 = 0xffff_0000_0000_0002;

impl Value {
    pub const UNDEFINED: Self = Self(TAG_PRIM | 0);
    pub const NULL: Self = Self(TAG_PRIM | 1);
    pub const FALSE: Self = Self(TAG_PRIM | 2);
    pub const TRUE: Self = Self(TAG_PRIM | 3);
    pub const EMPTY: Self = Self(TAG_PRIM | 4);
    pub const NAN: Self = Self(CANONICAL_NAN);

    #[inline(always)]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub const fn from_int(i: i32) -> Self {
        Self(TAG_INT | (i as u32 as u64))
    }

    #[inline(always)]
    pub fn from_f64(f: f64) -> Self {
        if f.is_nan() {
            Self(CANONICAL_NAN)
        } else {
            Self(f.to_bits())
        }
    }

    /// Store an integer-valued `f64` as inline `i32` when lossless (preserving `-0.0` as `f64`).
    #[inline(always)]
    pub fn from_number(f: f64) -> Self {
        let i = f as i32;
        if (i as f64) == f && !(i == 0 && f.is_sign_negative()) {
            Self::from_int(i)
        } else {
            Self::from_f64(f)
        }
    }

    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        Self(TAG_PRIM | 2 | (b as u64))
    }

    #[inline(always)]
    pub const fn from_str_id(id: u32) -> Self {
        Self(TAG_STR | (id as u64))
    }

    #[inline(always)]
    pub const fn from_obj_id(id: u32) -> Self {
        Self(TAG_OBJ | (id as u64))
    }

    #[inline(always)]
    pub const fn from_sym_id(id: u32) -> Self {
        Self(TAG_SYM | (id as u64))
    }

    #[inline(always)]
    pub const fn from_bigint_id(id: u32) -> Self {
        Self(TAG_BIGINT | (id as u64))
    }

    #[inline(always)]
    pub const fn is_f64(self) -> bool {
        self.0 < TAG_INT
    }

    #[inline(always)]
    pub const fn is_int(self) -> bool {
        (self.0 & TAG_MASK) == TAG_INT
    }

    #[inline(always)]
    pub const fn is_number(self) -> bool {
        self.0 < TAG_PRIM
    }

    #[inline(always)]
    pub const fn is_undefined(self) -> bool {
        self.0 == Self::UNDEFINED.0
    }

    #[inline(always)]
    pub const fn is_null(self) -> bool {
        self.0 == Self::NULL.0
    }

    #[inline(always)]
    pub const fn is_nullish(self) -> bool {
        self.0 == Self::UNDEFINED.0 || self.0 == Self::NULL.0
    }

    #[inline(always)]
    pub const fn is_bool(self) -> bool {
        (self.0 & !1) == Self::FALSE.0
    }

    #[inline(always)]
    pub const fn is_str(self) -> bool {
        (self.0 & TAG_MASK) == TAG_STR
    }

    #[inline(always)]
    pub const fn is_obj(self) -> bool {
        (self.0 & TAG_MASK) == TAG_OBJ
    }

    #[inline(always)]
    pub const fn is_sym(self) -> bool {
        (self.0 & TAG_MASK) == TAG_SYM
    }

    #[inline(always)]
    pub const fn is_bigint(self) -> bool {
        (self.0 & TAG_MASK) == TAG_BIGINT
    }

    #[inline(always)]
    pub const fn as_int(self) -> Option<i32> {
        if self.is_int() {
            Some(self.0 as u32 as i32)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_int_unchecked(self) -> i32 {
        self.0 as u32 as i32
    }

    #[inline(always)]
    pub fn as_f64(self) -> Option<f64> {
        if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn as_number(self) -> Option<f64> {
        if self.is_int() {
            Some(self.as_int_unchecked() as f64)
        } else if self.is_f64() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_bool(self) -> Option<bool> {
        if self.is_bool() {
            Some((self.0 & 1) != 0)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_str_id(self) -> Option<u32> {
        if self.is_str() {
            Some(self.0 as u32)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_obj_id(self) -> Option<u32> {
        if self.is_obj() {
            Some(self.0 as u32)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_sym_id(self) -> Option<u32> {
        if self.is_sym() {
            Some(self.0 as u32)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_bigint_id(self) -> Option<u32> {
        if self.is_bigint() {
            Some(self.0 as u32)
        } else {
            None
        }
    }

    /// JavaScript `ToInt32` (ECMA-262 7.1.6).
    #[inline]
    pub fn to_i32_from_f64(f: f64) -> i32 {
        if !f.is_finite() || f == 0.0 {
            return 0;
        }
        let int = f.trunc();
        let m = int.rem_euclid(4294967296.0);
        (m as u32) as i32
    }
}

impl Default for Value {
    #[inline(always)]
    fn default() -> Self {
        Self::UNDEFINED
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_int() {
            write!(f, "Int({})", self.as_int_unchecked())
        } else if self.is_f64() {
            write!(f, "Float({})", f64::from_bits(self.0))
        } else if self.is_undefined() {
            write!(f, "undefined")
        } else if self.is_null() {
            write!(f, "null")
        } else if let Some(b) = self.as_bool() {
            write!(f, "{b}")
        } else if let Some(s) = self.as_str_id() {
            write!(f, "Str(#{s})")
        } else if let Some(o) = self.as_obj_id() {
            write!(f, "Obj(#{o})")
        } else if let Some(sy) = self.as_sym_id() {
            write!(f, "Sym(#{sy})")
        } else {
            write!(f, "Raw(0x{:016x})", self.0)
        }
    }
}

/// Format an IEEE-754 f64 using ECMAScript Number::toString(10) conventions.
pub fn format_js_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".to_owned();
    }
    if n == 0.0 {
        return "0".to_owned();
    }
    if n.is_infinite() {
        return if n.is_sign_negative() { "-Infinity" } else { "Infinity" }.to_owned();
    }
    // Fast exact integer formatting up to 1e20
    if n.fract() == 0.0 && n.abs() < 1e21 {
        if n >= i64::MIN as f64 && n <= i64::MAX as f64 && n.abs() < 9007199254740992.0 {
            return (n as i64).to_string();
        }
    }
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(n);
    // ryu outputs `1.0` for small integers and `1e21` without `+` sign; normalize to ECMAScript style:
    if let Some(stripped) = s.strip_suffix(".0") {
        return stripped.to_owned();
    }
    if let Some(e_pos) = s.find('e') {
        let (mant, exp_str) = s.split_at(e_pos);
        let exp: i32 = exp_str[1..].parse().unwrap_or(0);
        let mant_clean = mant.strip_suffix(".0").unwrap_or(mant);
        if (-6..21).contains(&exp) {
            return expand_decimal(mant_clean, exp);
        }
        if exp >= 0 {
            return format!("{mant_clean}e+{exp}");
        }
        return format!("{mant_clean}e{exp}");
    }
    s.to_owned()
}

fn expand_decimal(mant: &str, exp: i32) -> String {
    let neg = mant.starts_with('-');
    let body = if neg { &mant[1..] } else { mant };
    let mut digits = String::with_capacity(body.len());
    let mut frac_len = 0i32;
    let mut seen_dot = false;
    for ch in body.chars() {
        if ch == '.' {
            seen_dot = true;
        } else {
            digits.push(ch);
            if seen_dot {
                frac_len += 1;
            }
        }
    }
    let point = (digits.len() as i32) - frac_len + exp;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if point <= 0 {
        out.push_str("0.");
        for _ in 0..(-point) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if point as usize >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(point as usize - digits.len()) {
            out.push('0');
        }
    } else {
        let p = point as usize;
        out.push_str(&digits[..p]);
        out.push('.');
        out.push_str(&digits[p..]);
    }
    out
}

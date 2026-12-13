//! Internal pure-WebAssembly runtime helper functions embedded on demand in
//! compiled `.wasm` modules (zero host imports required!).

use crate::value::{CANONICAL_NAN, TAG_INT, TAG_PRIM, VAL_EMPTY, VAL_FALSE, VAL_NULL, VAL_TRUE, VAL_UNDEFINED};
use wasm_encoder::{BlockType, Function, Ieee64, ValType};

/// Indices of internal helper functions allocated in a module.
#[derive(Debug, Default, Clone, Copy)]
pub struct HelperIndices {
    pub to_f64: Option<u32>,
    pub to_i32: Option<u32>,
    pub is_truthy: Option<u32>,
    pub f64_rem: Option<u32>,
    pub f64_pow: Option<u32>,
    pub strict_eq: Option<u32>,
    pub abstract_eq: Option<u32>,
}

/// Helper: `$__to_f64(v: i64) -> f64`
/// Converts any NaN-boxed JS primitive (`f64`, `i32`, `bool`, `null`, `undefined`) to IEEE-754 `f64`.
pub fn build_to_f64_helper() -> Function {
    let mut f = Function::new([]);
    let mut ins = f.instructions();

    // if (v < TAG_INT) return f64.reinterpret_i64(v);
    ins.local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .local_get(0)
        .f64_reinterpret_i64()
        .return_()
        .end();

    // if (v < TAG_PRIM) return f64.convert_i32_s(i32.wrap_i64(v));
    ins.local_get(0)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .local_get(0)
        .i32_wrap_i64()
        .f64_convert_i32_s()
        .return_()
        .end();

    // if (v == VAL_TRUE) return 1.0;
    ins.local_get(0)
        .i64_const(VAL_TRUE as i64)
        .i64_eq()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::from(1.0))
        .return_()
        .end();

    // if (v == VAL_FALSE || v == VAL_NULL) return 0.0;
    ins.local_get(0)
        .i64_const(VAL_FALSE as i64)
        .i64_eq()
        .local_get(0)
        .i64_const(VAL_NULL as i64)
        .i64_eq()
        .i32_or()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::from(0.0))
        .return_()
        .end();

    // Otherwise (undefined, etc.) -> NaN
    ins.f64_const(Ieee64::new(CANONICAL_NAN)).end();
    f
}

/// Helper: `$__to_i32(v: i64) -> i32` (ECMA-262 7.1.6 `ToInt32`).
pub fn build_to_i32_helper(to_f64_idx: u32) -> Function {
    // local 0: v (i64)
    // local 1: f (f64)
    // local 2: t (f64)
    let mut f = Function::new([(2, ValType::F64)]);
    let mut ins = f.instructions();

    // Fast path: inline TAG_INT
    ins.local_get(0)
        .i64_const(48)
        .i64_shr_u()
        .i64_const(0xfff9)
        .i64_eq()
        .if_(BlockType::Empty)
        .local_get(0)
        .i32_wrap_i64()
        .return_()
        .end();

    // f = to_f64(v)
    ins.local_get(0).call(to_f64_idx).local_tee(1);

    // Fast range: -2147483648.0 <= f <= 2147483647.0 (rejects NaN & ±Inf automatically)
    ins.f64_const(Ieee64::from(-2147483648.0))
        .f64_ge()
        .local_get(1)
        .f64_const(Ieee64::from(2147483647.0))
        .f64_le()
        .i32_and()
        .if_(BlockType::Empty)
        .local_get(1)
        .i32_trunc_sat_f64_s()
        .return_()
        .end();

    // Non-finite check: (f - f) != 0.0 -> 0 (catches NaN, +Inf, -Inf)
    ins.local_get(1)
        .local_get(1)
        .f64_sub()
        .f64_const(Ieee64::from(0.0))
        .f64_ne()
        .if_(BlockType::Empty)
        .i32_const(0)
        .return_()
        .end();

    // t = trunc(f); m = t - floor(t / 2^32) * 2^32; return (m as u32) as i32
    ins.local_get(1)
        .f64_trunc()
        .local_tee(2)
        .local_get(2)
        .f64_const(Ieee64::from(4294967296.0))
        .f64_div()
        .f64_floor()
        .f64_const(Ieee64::from(4294967296.0))
        .f64_mul()
        .f64_sub()
        .i32_trunc_sat_f64_u()
        .end();
    f
}

/// Helper: `$__is_truthy(v: i64) -> i32` (returns 0 or 1).
pub fn build_is_truthy_helper() -> Function {
    // local 0: v (i64)
    // local 1: f (f64)
    let mut f = Function::new([(1, ValType::F64)]);
    let mut ins = f.instructions();

    // Fast path: inline TAG_INT -> low 32 bits != 0
    ins.local_get(0)
        .i64_const(48)
        .i64_shr_u()
        .i64_const(0xfff9)
        .i64_eq()
        .if_(BlockType::Empty)
        .local_get(0)
        .i32_wrap_i64()
        .i32_const(0)
        .i32_ne()
        .return_()
        .end();

    // IEEE-754 f64 (< TAG_INT): truthy iff (f < 0.0) | (f > 0.0) (rejects +0.0, -0.0, NaN)
    ins.local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .local_get(0)
        .f64_reinterpret_i64()
        .local_tee(1)
        .f64_const(Ieee64::from(0.0))
        .f64_lt()
        .local_get(1)
        .f64_const(Ieee64::from(0.0))
        .f64_gt()
        .i32_or()
        .return_()
        .end();

    // VAL_TRUE -> 1
    ins.local_get(0)
        .i64_const(VAL_TRUE as i64)
        .i64_eq()
        .if_(BlockType::Empty)
        .i32_const(1)
        .return_()
        .end();

    // VAL_FALSE | VAL_NULL | VAL_UNDEFINED | VAL_EMPTY -> 0
    ins.local_get(0)
        .i64_const(VAL_FALSE as i64)
        .i64_eq()
        .local_get(0)
        .i64_const(VAL_NULL as i64)
        .i64_eq()
        .i32_or()
        .local_get(0)
        .i64_const(VAL_UNDEFINED as i64)
        .i64_eq()
        .i32_or()
        .local_get(0)
        .i64_const(VAL_EMPTY as i64)
        .i64_eq()
        .i32_or()
        .if_(BlockType::Empty)
        .i32_const(0)
        .return_()
        .end();

    // Any object/symbol/other tag -> 1
    ins.i32_const(1).end();
    f
}

/// Helper: `$__f64_rem(a: f64, b: f64) -> f64`
/// Bit-exact IEEE-754 `fmod` (fdlibm algorithm using native Wasm `i64` & `i64.clz`).
pub fn build_f64_rem_helper() -> Function {
    // params: 0 = a (f64), 1 = b (f64)
    // locals:
    //   i64: 2 = hx, 3 = hy, 4 = sx, 5 = mx, 6 = my
    //   i32: 7 = ix, 8 = iy, 9 = n, 10 = shift
    let mut f = Function::new([(5, ValType::I64), (4, ValType::I32)]);
    let mut ins = f.instructions();

    const SIGN_BIT: i64 = i64::MIN; // 0x8000_0000_0000_0000
    const ABS_MASK: i64 = 0x7fff_ffff_ffff_ffff;
    const INF_BITS: i64 = 0x7ff0_0000_0000_0000;
    const MANT_MASK: i64 = 0x000f_ffff_ffff_ffff;
    const IMPLICIT_BIT: i64 = 0x0010_0000_0000_0000;

    // hx = reinterpret(a); sx = hx & SIGN_BIT; hx &= ABS_MASK
    ins.local_get(0)
        .i64_reinterpret_f64()
        .local_tee(2)
        .i64_const(SIGN_BIT)
        .i64_and()
        .local_set(4);
    ins.local_get(2).i64_const(ABS_MASK).i64_and().local_set(2);

    // hy = reinterpret(b) & ABS_MASK
    ins.local_get(1)
        .i64_reinterpret_f64()
        .i64_const(ABS_MASK)
        .i64_and()
        .local_set(3);

    // if hy == 0 || hx >= INF || hy > INF -> return NaN
    ins.local_get(3)
        .i64_eqz()
        .local_get(2)
        .i64_const(INF_BITS)
        .i64_ge_u()
        .i32_or()
        .local_get(3)
        .i64_const(INF_BITS)
        .i64_gt_u()
        .i32_or()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::new(CANONICAL_NAN))
        .return_()
        .end();

    // if hx <= hy: if hx < hy return a else return signed_zero(sx)
    ins.local_get(2)
        .local_get(3)
        .i64_le_u()
        .if_(BlockType::Empty)
        .local_get(2)
        .local_get(3)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .local_get(0)
        .return_()
        .end()
        .local_get(4)
        .f64_reinterpret_i64()
        .return_()
        .end();

    // Extract ix, mx from hx (normal vs subnormal)
    ins.local_get(2)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .local_tee(7)
        .i32_eqz()
        .if_(BlockType::Empty)
        // subnormal: shift = clz(hx) - 11; mx = hx << shift; ix = 1 - shift
        .local_get(2)
        .i64_clz()
        .i32_wrap_i64()
        .i32_const(11)
        .i32_sub()
        .local_tee(10)
        .i64_extend_i32_u()
        .local_set(5) // temp hold shift as i64 in mx
        .local_get(2)
        .local_get(5)
        .i64_shl()
        .local_set(5)
        .i32_const(1)
        .local_get(10)
        .i32_sub()
        .local_set(7)
        .else_()
        .local_get(2)
        .i64_const(MANT_MASK)
        .i64_and()
        .i64_const(IMPLICIT_BIT)
        .i64_or()
        .local_set(5)
        .end();

    // Extract iy, my from hy (normal vs subnormal)
    ins.local_get(3)
        .i64_const(52)
        .i64_shr_u()
        .i32_wrap_i64()
        .local_tee(8)
        .i32_eqz()
        .if_(BlockType::Empty)
        .local_get(3)
        .i64_clz()
        .i32_wrap_i64()
        .i32_const(11)
        .i32_sub()
        .local_tee(10)
        .i64_extend_i32_u()
        .local_set(6)
        .local_get(3)
        .local_get(6)
        .i64_shl()
        .local_set(6)
        .i32_const(1)
        .local_get(10)
        .i32_sub()
        .local_set(8)
        .else_()
        .local_get(3)
        .i64_const(MANT_MASK)
        .i64_and()
        .i64_const(IMPLICIT_BIT)
        .i64_or()
        .local_set(6)
        .end();

    // n = ix - iy
    ins.local_get(7).local_get(8).i32_sub().local_set(9);

    // Fixed-point long-division remainder loop
    ins.block(BlockType::Empty)
        .loop_(BlockType::Empty)
        // if mx >= my { mx -= my }
        .local_get(5)
        .local_get(6)
        .i64_ge_u()
        .if_(BlockType::Empty)
        .local_get(5)
        .local_get(6)
        .i64_sub()
        .local_set(5)
        .end()
        // if n == 0 break
        .local_get(9)
        .i32_eqz()
        .br_if(1)
        // mx <<= 1; n -= 1; continue
        .local_get(5)
        .i64_const(1)
        .i64_shl()
        .local_set(5)
        .local_get(9)
        .i32_const(1)
        .i32_sub()
        .local_set(9)
        .br(0)
        .end()
        .end();

    // if mx == 0 -> signed zero
    ins.local_get(5)
        .i64_eqz()
        .if_(BlockType::Empty)
        .local_get(4)
        .f64_reinterpret_i64()
        .return_()
        .end();

    // Normalize mx so leading 1 is at bit 52
    ins.local_get(5)
        .i64_clz()
        .i32_wrap_i64()
        .i32_const(11)
        .i32_sub()
        .local_set(10);
    ins.local_get(8).local_get(10).i32_sub().local_set(8);
    ins.local_get(5)
        .local_get(10)
        .i64_extend_i32_u()
        .i64_shl()
        .local_set(5);

    // Pack normal or subnormal IEEE-754 f64
    ins.local_get(8)
        .i32_const(0)
        .i32_gt_s()
        .if_(BlockType::Result(ValType::F64))
        // Normal: sx | (iy << 52) | (mx & MANT_MASK)
        .local_get(4)
        .local_get(8)
        .i64_extend_i32_u()
        .i64_const(52)
        .i64_shl()
        .i64_or()
        .local_get(5)
        .i64_const(MANT_MASK)
        .i64_and()
        .i64_or()
        .f64_reinterpret_i64()
        .else_()
        // Subnormal: shift = 1 - iy
        .i32_const(1)
        .local_get(8)
        .i32_sub()
        .local_tee(10)
        .i32_const(53)
        .i32_ge_s()
        .if_(BlockType::Result(ValType::F64))
        .local_get(4)
        .f64_reinterpret_i64()
        .else_()
        .local_get(4)
        .local_get(5)
        .local_get(10)
        .i64_extend_i32_u()
        .i64_shr_u()
        .i64_or()
        .f64_reinterpret_i64()
        .end()
        .end()
        .end();
    f
}

/// Helper: `$__f64_pow(base: f64, exp: f64) -> f64`
/// Handles ECMA-262 special cases, exact binary exponentiation for integer exponents,
/// and exact `f64.sqrt` for `exp == 0.5` / `1.0 / sqrt(base)` for `exp == -0.5`.
pub fn build_f64_pow_helper() -> Function {
    // params: 0 = base (f64), 1 = exp (f64)
    // locals:
    //   f64: 2 = acc, 3 = cur
    //   i64: 4 = n (u64 magnitude of integer exponent)
    //   i32: 5 = neg_exp
    let mut f = Function::new([(2, ValType::F64), (1, ValType::I64), (1, ValType::I32)]);
    let mut ins = f.instructions();

    // If exp == 0.0 -> 1.0 (even when base is NaN, per ECMA-262!)
    ins.local_get(1)
        .f64_const(Ieee64::from(0.0))
        .f64_eq()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::from(1.0))
        .return_()
        .end();

    // If exp is NaN or base is NaN -> NaN
    ins.local_get(1)
        .local_get(1)
        .f64_ne()
        .local_get(0)
        .local_get(0)
        .f64_ne()
        .i32_or()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::new(CANONICAL_NAN))
        .return_()
        .end();

    // Fast exact 0.5 / -0.5 using native f64.sqrt
    ins.local_get(1)
        .f64_const(Ieee64::from(0.5))
        .f64_eq()
        .if_(BlockType::Empty)
        .local_get(0)
        .f64_sqrt()
        .return_()
        .end();
    ins.local_get(1)
        .f64_const(Ieee64::from(-0.5))
        .f64_eq()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::from(1.0))
        .local_get(0)
        .f64_sqrt()
        .f64_div()
        .return_()
        .end();

    // Integer exponent binary exponentiation when exp == trunc(exp) && |exp| <= 2^52
    ins.local_get(1)
        .f64_trunc()
        .local_get(1)
        .f64_eq()
        .local_get(1)
        .f64_abs()
        .f64_const(Ieee64::from(4503599627370496.0)) // 2^52
        .f64_le()
        .i32_and()
        .if_(BlockType::Empty)
        // neg_exp = exp < 0.0
        .local_get(1)
        .f64_const(Ieee64::from(0.0))
        .f64_lt()
        .local_set(5)
        // n = trunc_sat_u(|exp|)
        .local_get(1)
        .f64_abs()
        .i64_trunc_sat_f64_u()
        .local_set(4)
        // acc = 1.0, cur = base
        .f64_const(Ieee64::from(1.0))
        .local_set(2)
        .local_get(0)
        .local_set(3)
        // while n > 0
        .block(BlockType::Empty)
        .loop_(BlockType::Empty)
        .local_get(4)
        .i64_eqz()
        .br_if(1)
        .local_get(4)
        .i64_const(1)
        .i64_and()
        .i64_const(0)
        .i64_ne()
        .if_(BlockType::Empty)
        .local_get(2)
        .local_get(3)
        .f64_mul()
        .local_set(2)
        .end()
        .local_get(4)
        .i64_const(1)
        .i64_shr_u()
        .local_tee(4)
        .i64_eqz()
        .br_if(1)
        .local_get(3)
        .local_get(3)
        .f64_mul()
        .local_set(3)
        .br(0)
        .end()
        .end()
        .local_get(5)
        .if_(BlockType::Result(ValType::F64))
        .f64_const(Ieee64::from(1.0))
        .local_get(2)
        .f64_div()
        .else_()
        .local_get(2)
        .end()
        .return_()
        .end();

    // Infinite exponent cases (ECMA-262)
    ins.local_get(1)
        .f64_abs()
        .f64_const(Ieee64::from(f64::INFINITY))
        .f64_eq()
        .if_(BlockType::Empty)
        .local_get(0)
        .f64_abs()
        .f64_const(Ieee64::from(1.0))
        .f64_eq()
        .if_(BlockType::Empty)
        .f64_const(Ieee64::new(CANONICAL_NAN))
        .return_()
        .end()
        .local_get(0)
        .f64_abs()
        .f64_const(Ieee64::from(1.0))
        .f64_gt()
        .local_get(1)
        .f64_const(Ieee64::from(0.0))
        .f64_gt()
        .i32_eq()
        .if_(BlockType::Result(ValType::F64))
        .f64_const(Ieee64::from(f64::INFINITY))
        .else_()
        .f64_const(Ieee64::from(0.0))
        .end()
        .return_()
        .end();

    // Unsupported non-integer finite exponent fallback -> NaN
    ins.f64_const(Ieee64::new(CANONICAL_NAN)).end();
    f
}

/// Helper: `$__strict_eq(a: i64, b: i64) -> i32`
pub fn build_strict_eq_helper() -> Function {
    // params: 0 = a (i64), 1 = b (i64)
    let mut f = Function::new([]);
    let mut ins = f.instructions();

    // Fast path: both TAG_INT -> a == b
    ins.local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .local_get(1)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .i64_or()
        .i64_const(48)
        .i64_shr_u()
        .i64_eqz()
        .if_(BlockType::Empty)
        .local_get(0)
        .local_get(1)
        .i64_eq()
        .return_()
        .end();

    // Both numbers (< TAG_PRIM): compare as f64 (handles 0 === -0, Int(2) === Float(2.0), NaN !== NaN)
    ins.local_get(0)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .local_get(1)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .i32_and()
        .if_(BlockType::Empty)
        // unbox a to f64
        .local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_ge_u()
        .if_(BlockType::Result(ValType::F64))
        .local_get(0)
        .i32_wrap_i64()
        .f64_convert_i32_s()
        .else_()
        .local_get(0)
        .f64_reinterpret_i64()
        .end()
        // unbox b to f64
        .local_get(1)
        .i64_const(TAG_INT as i64)
        .i64_ge_u()
        .if_(BlockType::Result(ValType::F64))
        .local_get(1)
        .i32_wrap_i64()
        .f64_convert_i32_s()
        .else_()
        .local_get(1)
        .f64_reinterpret_i64()
        .end()
        .f64_eq()
        .return_()
        .end();

    // Non-numbers (or mixed number / non-number): exact bit equality
    ins.local_get(0).local_get(1).i64_eq().end();
    f
}

/// Helper: `$__abstract_eq(a: i64, b: i64) -> i32` (ECMA-262 `==` for primitives/numbers).
pub fn build_abstract_eq_helper(to_f64_idx: u32, strict_eq_idx: u32) -> Function {
    // params: 0 = a (i64), 1 = b (i64)
    // locals: 2 = a_nullish (i32), 3 = b_nullish (i32)
    let mut f = Function::new([(2, ValType::I32)]);
    let mut ins = f.instructions();

    // Fast path: both numbers -> delegate to strict_eq
    ins.local_get(0)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .local_get(1)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .i32_and()
        .if_(BlockType::Empty)
        .local_get(0)
        .local_get(1)
        .call(strict_eq_idx)
        .return_()
        .end();

    // Check nullish: undefined == null is true, null/undefined == anything else is false
    ins.local_get(0)
        .i64_const(VAL_UNDEFINED as i64)
        .i64_eq()
        .local_get(0)
        .i64_const(VAL_NULL as i64)
        .i64_eq()
        .i32_or()
        .local_set(2);

    ins.local_get(1)
        .i64_const(VAL_UNDEFINED as i64)
        .i64_eq()
        .local_get(1)
        .i64_const(VAL_NULL as i64)
        .i64_eq()
        .i32_or()
        .local_set(3);

    ins.local_get(2)
        .local_get(3)
        .i32_or()
        .if_(BlockType::Empty)
        .local_get(2)
        .local_get(3)
        .i32_and()
        .return_()
        .end();

    // Otherwise compare via ToNumber (handles bool == number, bool == bool, etc.)
    ins.local_get(0)
        .call(to_f64_idx)
        .local_get(1)
        .call(to_f64_idx)
        .f64_eq()
        .end();
    f
}

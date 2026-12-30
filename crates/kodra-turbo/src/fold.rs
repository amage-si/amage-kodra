//! Whole-Function Constant Folding, Algebraic Simplification & Branch Folding for `kodra-turbo`.
//!
//! Runs in O(N) RPO over [`TurboFunc`] right after inlining, GVN, and PEA, folding:
//! - Constant `Int32` checked/wrapping/bitwise arithmetic and comparisons (preserving exact JS
//!   `-0`, overflow, and `i32::MIN` deopt semantics!).
//! - Constant `Float64` IEEE-754 arithmetic, unary math (`sqrt`/`floor`/`ceil`/`trunc`/`abs`/`neg`),
//!   and comparisons (preserving exact `NaN` & `-0.0` semantics!).
//! - Algebraic identities (`x + 0`, `x - 0`, `x - x`, `x * 1`, `x & -1`, `x & 0`, `x & x`,
//!   `x | 0`, `x | -1`, `x | x`, `x ^ 0`, `x ^ x`, `~~x`, `--f`, `f * 1.0`, `f / 1.0`,
//!   reflexive `CmpI32(x, x)`).
//! - Constant guards & conversions (`GuardI32`, `GuardNumberAsF64`, `GuardExactBits`,
//!   `I32ToF64`, `F64ToI32`, `TruncToI32`, `ToBool`, `StrictEqConstI32`, `GenericNot`).
//! - Constant & identical-target `Op::Branch` -> `Op::Jump` folding.

use crate::ir::{
    BlockId, FloatCc, Inst, InstId, IntCc, NumPred, Op, Repr, TurboFunc, TypeofTag, ValueId,
    ValueInfo, ValueType,
};
use crate::verify::{compute_domtree, dominates};
use kodra_vm::{Value, TAG_INT};
use rustc_hash::{FxHashMap, FxHashSet};

/// Run constant folding, algebraic simplification, and constant branch folding to a fixed point
/// (up to 3 O(N) rounds). Returns `true` iff any instruction or branch was simplified.
pub fn fold_constants(func: &mut TurboFunc) -> bool {
    let mut any_changed = false;
    for _round in 0..3 {
        if !fold_round(func) {
            break;
        }
        any_changed = true;
    }
    any_changed
}

#[inline]
fn def_op(func: &TurboFunc, v: ValueId) -> Option<Op> {
    if !v.is_valid() {
        return None;
    }
    let di = func.values[v.idx()].def_inst;
    if di == InstId::INVALID {
        None
    } else {
        Some(func.insts[di.idx()].op)
    }
}

#[inline]
fn const_i32(func: &TurboFunc, v: ValueId) -> Option<i32> {
    match def_op(func, v) {
        Some(Op::ConstI32(k)) => Some(k),
        _ => None,
    }
}

#[inline]
fn const_f64(func: &TurboFunc, v: ValueId) -> Option<f64> {
    match def_op(func, v) {
        Some(Op::ConstF64(bits)) => Some(f64::from_bits(bits)),
        _ => None,
    }
}

#[inline]
fn const_bool(func: &TurboFunc, v: ValueId) -> Option<bool> {
    match def_op(func, v) {
        Some(Op::ConstBool(b)) => Some(b),
        _ => None,
    }
}

#[inline]
fn const_tagged(func: &TurboFunc, v: ValueId) -> Option<u64> {
    match def_op(func, v) {
        Some(Op::ConstTagged(bits)) => Some(bits),
        _ => None,
    }
}

/// Exact ECMA-262 `ToInt32(f)` for IEEE-754 `f64`.
#[inline]
fn js_f64_to_i32(f: f64) -> i32 {
    if !f.is_finite() || f == 0.0 {
        return 0;
    }
    let int = f.trunc();
    let wrapped = int.rem_euclid(4_294_967_296.0);
    (wrapped as u32) as i32
}

#[inline]
fn eval_int_cc(cc: IntCc, a: i32, b: i32) -> bool {
    match cc {
        IntCc::Eq => a == b,
        IntCc::Ne => a != b,
        IntCc::Lt => a < b,
        IntCc::Le => a <= b,
        IntCc::Gt => a > b,
        IntCc::Ge => a >= b,
        IntCc::Ult => (a as u32) < (b as u32),
        IntCc::Ule => (a as u32) <= (b as u32),
        IntCc::Ugt => (a as u32) > (b as u32),
        IntCc::Uge => (a as u32) >= (b as u32),
    }
}

#[inline]
fn eval_float_cc(cc: FloatCc, a: f64, b: f64) -> bool {
    match cc {
        FloatCc::Eq => a == b,
        FloatCc::Ne => a != b,
        FloatCc::Lt => a < b,
        FloatCc::Le => a <= b,
        FloatCc::Gt => a > b,
        FloatCc::Ge => a >= b,
    }
}

/// Exact boolean negation of an integer comparison (total — integers are never `NaN`).
#[inline]
const fn invert_int_cc(cc: IntCc) -> IntCc {
    match cc {
        IntCc::Eq => IntCc::Ne,
        IntCc::Ne => IntCc::Eq,
        IntCc::Lt => IntCc::Ge,
        IntCc::Le => IntCc::Gt,
        IntCc::Gt => IntCc::Le,
        IntCc::Ge => IntCc::Lt,
        IntCc::Ult => IntCc::Uge,
        IntCc::Ule => IntCc::Ugt,
        IntCc::Ugt => IntCc::Ule,
        IntCc::Uge => IntCc::Ult,
    }
}

/// Returns `true` iff `v` (Repr::Tagged) is statically guaranteed NEVER to be IEEE-754 `NaN`.
#[inline]
fn is_proven_non_nan(func: &TurboFunc, v: ValueId) -> bool {
    if !v.is_valid() {
        return false;
    }
    if matches!(
        func.values[v.idx()].ty,
        ValueType::Int32
            | ValueType::Bool
            | ValueType::Null
            | ValueType::Undefined
            | ValueType::String
            | ValueType::Object
            | ValueType::PlainShape(_)
            | ValueType::DenseArray
    ) {
        return true;
    }
    match def_op(func, v) {
        Some(
            Op::BoxI32 { .. }
            | Op::BoxBool { .. }
            | Op::BoxObjPtr { .. }
            | Op::UshrI32ToVal { .. }
            | Op::StrCharCodeAt { .. }
            | Op::LoadConstStr { .. }
            | Op::ConcatStr { .. }
            | Op::GenericTypeof { .. }
            | Op::GenericNot { .. }
            | Op::GenericEq { .. }
            | Op::GenericNeq { .. }
            | Op::GenericStrictEq { .. }
            | Op::GenericStrictNeq { .. }
            | Op::GenericLt { .. }
            | Op::GenericLte { .. }
            | Op::GenericGt { .. }
            | Op::GenericGte { .. }
            | Op::GenericIn { .. }
            | Op::GenericInstanceof { .. }
            | Op::NewObjectLiteral { .. }
            | Op::NewObject
            | Op::NewEmptyArray
            | Op::NewArray { .. }
            | Op::CreateClosure { .. },
        ) => true,
        Some(Op::ConstTagged(bits)) => bits >= TAG_INT || !f64::from_bits(bits).is_nan(),
        Some(Op::BoxF64 { val }) => const_f64(func, val).is_some_and(|f| !f.is_nan()),
        _ => false,
    }
}

/// Returns `true` iff `v` (Repr::Tagged) is statically guaranteed to be a JS `boolean` (`true`/`false`).
#[inline]
fn is_proven_bool(func: &TurboFunc, v: ValueId) -> bool {
    if !v.is_valid() {
        return false;
    }
    if func.values[v.idx()].ty == ValueType::Bool {
        return true;
    }
    match def_op(func, v) {
        Some(
            Op::BoxBool { .. }
            | Op::GenericNot { .. }
            | Op::GenericEq { .. }
            | Op::GenericNeq { .. }
            | Op::GenericStrictEq { .. }
            | Op::GenericStrictNeq { .. }
            | Op::GenericLt { .. }
            | Op::GenericLte { .. }
            | Op::GenericGt { .. }
            | Op::GenericGte { .. }
            | Op::GenericIn { .. }
            | Op::GenericInstanceof { .. },
        ) => true,
        Some(Op::ConstTagged(bits)) => Value::from_bits(bits).as_bool().is_some(),
        _ => false,
    }
}

/// Returns `true` iff `v` (Repr::Tagged) is statically guaranteed NEVER to be `null` or `undefined`
/// (and never `document.all` — standard JS primitives/fresh objects/arrays/strings/numbers/bools).
#[inline]
fn is_proven_non_nullish(func: &TurboFunc, v: ValueId) -> bool {
    if !v.is_valid() {
        return false;
    }
    if matches!(
        func.values[v.idx()].ty,
        ValueType::Int32
            | ValueType::Number
            | ValueType::Bool
            | ValueType::String
            | ValueType::Object
            | ValueType::PlainShape(_)
            | ValueType::DenseArray
    ) {
        return true;
    }
    match def_op(func, v) {
        Some(
            Op::BoxI32 { .. }
            | Op::BoxF64 { .. }
            | Op::BoxBool { .. }
            | Op::BoxObjPtr { .. }
            | Op::UshrI32ToVal { .. }
            | Op::StrCharCodeAt { .. }
            | Op::LoadConstStr { .. }
            | Op::ConcatStr { .. }
            | Op::GenericTypeof { .. }
            | Op::GenericNot { .. }
            | Op::GenericEq { .. }
            | Op::GenericNeq { .. }
            | Op::GenericStrictEq { .. }
            | Op::GenericStrictNeq { .. }
            | Op::GenericLt { .. }
            | Op::GenericLte { .. }
            | Op::GenericGt { .. }
            | Op::GenericGte { .. }
            | Op::GenericIn { .. }
            | Op::GenericInstanceof { .. }
            | Op::NewObjectLiteral { .. }
            | Op::NewObject
            | Op::NewEmptyArray
            | Op::NewArray { .. }
            | Op::CreateClosure { .. },
        ) => true,
        Some(Op::ConstTagged(bits)) => {
            let tv = Value::from_bits(bits);
            !tv.is_null() && !tv.is_undefined() && bits != Value::EMPTY.bits()
        }
        _ => false,
    }
}

#[inline]
fn is_const_nan(func: &TurboFunc, v: ValueId) -> bool {
    match def_op(func, v) {
        Some(Op::ConstTagged(bits)) => bits < TAG_INT && f64::from_bits(bits).is_nan(),
        Some(Op::BoxF64 { val }) => const_f64(func, val).is_some_and(f64::is_nan),
        _ => false,
    }
}

#[inline]
fn is_const_nullish(func: &TurboFunc, v: ValueId) -> bool {
    const_tagged(func, v).is_some_and(|bits| {
        let tv = Value::from_bits(bits);
        tv.is_null() || tv.is_undefined()
    })
}

/// Statically evaluate `a === b` when provable without runtime heap/string inspection.
#[inline]
fn static_strict_eq(func: &TurboFunc, a: ValueId, b: ValueId) -> Option<bool> {
    if is_const_nan(func, a) || is_const_nan(func, b) {
        return Some(false);
    }
    if a == b && is_proven_non_nan(func, a) {
        return Some(true);
    }
    // Both statically known non-string/non-object primitives (number, bool, null, undefined).
    let prim_val = |v: ValueId| -> Option<Value> {
        match def_op(func, v)? {
            Op::ConstTagged(bits) => {
                let tv = Value::from_bits(bits);
                if tv.as_number().is_some()
                    || tv.as_bool().is_some()
                    || tv.is_null()
                    || tv.is_undefined()
                {
                    Some(tv)
                } else {
                    None
                }
            }
            Op::BoxI32 { val } => const_i32(func, val).map(Value::from_int),
            Op::BoxF64 { val } => const_f64(func, val).map(Value::from_f64),
            Op::BoxBool { val } => const_bool(func, val).map(Value::from_bool),
            _ => None,
        }
    };
    if let (Some(va), Some(vb)) = (prim_val(a), prim_val(b)) {
        return Some(if let (Some(fa), Some(fb)) = (va.as_number(), vb.as_number()) {
            fa == fb
        } else {
            va.bits() == vb.bits()
        });
    }
    None
}

/// Lossless `FloatCc -> IntCc` mapping when both operands are guaranteed `i32` (never `NaN`).
#[inline]
const fn float_to_int_cc(cc: FloatCc) -> IntCc {
    match cc {
        FloatCc::Eq => IntCc::Eq,
        FloatCc::Ne => IntCc::Ne,
        FloatCc::Lt => IntCc::Lt,
        FloatCc::Le => IntCc::Le,
        FloatCc::Gt => IntCc::Gt,
        FloatCc::Ge => IntCc::Ge,
    }
}

/// Allocate a `ConstI32(k)` instruction metadata entry belonging to `bb` without pushing it to
/// `func.blocks[bb].insts` yet (caller splices it right before its consumer in `bb`).
fn alloc_const_i32_detached(func: &mut TurboFunc, bb: BlockId, k: i32, pc: u32) -> (InstId, ValueId) {
    let iid = InstId(func.insts.len() as u32);
    let vid = ValueId(func.values.len() as u32);
    func.values.push(ValueInfo {
        repr: Repr::Int32,
        ty: ValueType::Int32,
        def_inst: iid,
        def_block: bb,
        param_index: u16::MAX,
    });
    func.insts.push(Inst {
        op: Op::ConstI32(k),
        result: vid,
        bytecode_pc: pc,
    });
    (iid, vid)
}

/// Evaluate JS `ToBoolean(v)` statically when `v` is a known constant / boxed constant.
#[inline]
fn static_to_bool(func: &TurboFunc, v: ValueId) -> Option<bool> {
    match def_op(func, v)? {
        Op::BoxBool { val } => const_bool(func, val),
        Op::BoxI32 { val } => const_i32(func, val).map(|k| k != 0),
        Op::BoxF64 { val } => const_f64(func, val).map(|f| f != 0.0 && !f.is_nan()),
        Op::ConstTagged(bits) => {
            let val = Value::from_bits(bits);
            if val.is_undefined() || val.is_null() {
                Some(false)
            } else if let Some(b) = val.as_bool() {
                Some(b)
            } else if let Some(k) = val.as_int() {
                Some(k != 0)
            } else if let Some(f) = val.as_f64() {
                Some(f != 0.0 && !f.is_nan())
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn resolve_subst(subst: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let mut hops = 0;
    let max_hops = subst.len();
    while let Some(&next) = subst.get(&v) {
        if next == v || hops >= max_hops {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

enum FoldAction {
    None,
    /// Rewrite instruction op in-place (must preserve `result_repr()`!).
    RewriteOp(Op),
    /// Splice a freshly allocated `ConstI32(k)` immediately before this instruction in the same
    /// block, then rewrite this instruction to `CmpI32` against it!
    RewriteCmpI32WithConst {
        cc: IntCc,
        var: ValueId,
        k: i32,
        var_on_lhs: bool,
    },
    /// Replace instruction's result `ValueId` with an existing dominating `ValueId` and delete it.
    ReplaceWith(ValueId),
    /// Delete a redundant void guard instruction.
    DeleteVoid,
}

fn fold_round(func: &mut TurboFunc) -> bool {
    func.rebuild_preds();
    let (idom, rpo) = compute_domtree(func);
    if rpo.is_empty() {
        return false;
    }

    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut removed: FxHashSet<InstId> = FxHashSet::default();
    let mut changed = false;
    let mut cfg_changed = false;

    for &bb in &rpo {
        let insts = func.blocks[bb.idx()].insts.clone();
        let mut spliced: Option<Vec<InstId>> = None;
        for (idx, iid) in insts.iter().copied().enumerate() {
            if !subst.is_empty() {
                func.rewrite_uses(iid, |v| resolve_subst(&subst, v));
            }
            let inst = func.insts[iid.idx()];
            let res = inst.result;

            let action = match inst.op {
                // ---- Conversions & Speculative Guards ----
                Op::GuardI32 { val, .. } => match def_op(func, val) {
                    Some(Op::BoxI32 { val: inner }) => FoldAction::ReplaceWith(inner),
                    Some(Op::BoxF64 { val: inner }) => match def_op(func, inner) {
                        // `I32ToF64(x)` is ALWAYS a finite exact i32 and NEVER `-0.0`!
                        Some(Op::I32ToF64 { val: raw_i }) => FoldAction::ReplaceWith(raw_i),
                        Some(Op::ConstF64(bits)) => {
                            let f = f64::from_bits(bits);
                            if bits != (-0.0f64).to_bits()
                                && f.is_finite()
                                && f.fract() == 0.0
                                && f >= (i32::MIN as f64)
                                && f <= (i32::MAX as f64)
                            {
                                FoldAction::RewriteOp(Op::ConstI32(f as i32))
                            } else {
                                FoldAction::None
                            }
                        }
                        _ => FoldAction::None,
                    },
                    Some(Op::ConstTagged(bits)) => match Value::from_bits(bits).as_int() {
                        Some(k) => FoldAction::RewriteOp(Op::ConstI32(k)),
                        None => FoldAction::None,
                    },
                    _ => FoldAction::None,
                },
                Op::GuardNumberAsF64 { val, .. } => match def_op(func, val) {
                    Some(Op::BoxF64 { val: inner }) => FoldAction::ReplaceWith(inner),
                    Some(Op::BoxI32 { val: inner }) => match const_i32(func, inner) {
                        Some(k) => FoldAction::RewriteOp(Op::ConstF64((k as f64).to_bits())),
                        None => FoldAction::RewriteOp(Op::I32ToF64 { val: inner }),
                    },
                    Some(Op::ConstTagged(bits)) => match Value::from_bits(bits).as_number() {
                        Some(f) => FoldAction::RewriteOp(Op::ConstF64(f.to_bits())),
                        None => FoldAction::None,
                    },
                    _ => FoldAction::None,
                },
                Op::GuardExactBits { val, expected, .. } => {
                    if const_tagged(func, val) == Some(expected) {
                        FoldAction::DeleteVoid
                    } else {
                        FoldAction::None
                    }
                }
                Op::I32ToF64 { val } => match const_i32(func, val) {
                    Some(k) => FoldAction::RewriteOp(Op::ConstF64((k as f64).to_bits())),
                    None => FoldAction::None,
                },
                Op::U32ToF64 { val } => match const_i32(func, val) {
                    Some(k) => FoldAction::RewriteOp(Op::ConstF64(((k as u32) as f64).to_bits())),
                    None => FoldAction::None,
                },
                Op::F64ToI32 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstI32(js_f64_to_i32(f64::from_bits(bits))))
                    }
                    Some(Op::I32ToF64 { val: inner }) => FoldAction::ReplaceWith(inner),
                    _ => FoldAction::None,
                },
                Op::TruncToI32 { val, .. } => match def_op(func, val) {
                    Some(Op::BoxI32 { val: inner }) => FoldAction::ReplaceWith(inner),
                    Some(Op::UshrI32ToVal { a, b }) if const_i32(func, b) == Some(0) => {
                        FoldAction::ReplaceWith(a)
                    }
                    Some(Op::BoxF64 { val: inner }) => match def_op(func, inner) {
                        Some(Op::ConstF64(bits)) => {
                            FoldAction::RewriteOp(Op::ConstI32(js_f64_to_i32(f64::from_bits(bits))))
                        }
                        // Exact TC39 identity: for any two i32 values `x, y`, `|x ± y| <= 2^32 < 2^53`,
                        // so IEEE-754 f64 add/sub has ZERO rounding and `ToInt32(x ± y) == x.wrapping_add/sub(y)`!
                        // (Never fold MulF64: `i32 * i32` up to `2^62` loses low bits above `2^53`!)
                        Some(Op::AddF64 { a, b }) | Some(Op::SubF64 { a, b }) => {
                            let is_add = matches!(def_op(func, inner), Some(Op::AddF64 { .. }));
                            let unwrap_i32_operand = |v: ValueId| -> Option<ValueId> {
                                match def_op(func, v) {
                                    Some(Op::I32ToF64 { val: raw_i }) => {
                                        let raw_i = resolve_subst(&subst, raw_i);
                                        dominates(&idom, func.values[raw_i.idx()].def_block, bb)
                                            .then_some(raw_i)
                                    }
                                    _ => None,
                                }
                            };
                            if let (Some(x), Some(y)) =
                                (unwrap_i32_operand(a), unwrap_i32_operand(b))
                            {
                                FoldAction::RewriteOp(if is_add {
                                    Op::AddI32Wrap { a: x, b: y }
                                } else {
                                    Op::SubI32Wrap { a: x, b: y }
                                })
                            } else {
                                FoldAction::None
                            }
                        }
                        _ => FoldAction::None,
                    },
                    Some(Op::BoxBool { val: inner }) => match const_bool(func, inner) {
                        Some(b) => FoldAction::RewriteOp(Op::ConstI32(i32::from(b))),
                        None => FoldAction::None,
                    },
                    Some(Op::ConstTagged(bits)) => {
                        let tv = Value::from_bits(bits);
                        if let Some(k) = tv.as_int() {
                            FoldAction::RewriteOp(Op::ConstI32(k))
                        } else if let Some(f) = tv.as_f64() {
                            FoldAction::RewriteOp(Op::ConstI32(js_f64_to_i32(f)))
                        } else if let Some(b) = tv.as_bool() {
                            FoldAction::RewriteOp(Op::ConstI32(i32::from(b)))
                        } else if tv.is_null() || tv.is_undefined() {
                            FoldAction::RewriteOp(Op::ConstI32(0))
                        } else {
                            FoldAction::None
                        }
                    }
                    _ => FoldAction::None,
                },
                Op::ToBool { val } => {
                    if let Some(Op::BoxBool { val: inner }) = def_op(func, val) {
                        FoldAction::ReplaceWith(inner)
                    } else if let Some(b) = static_to_bool(func, val) {
                        FoldAction::RewriteOp(Op::ConstBool(b))
                    } else if let Some(Op::GenericNot { val: inner }) = def_op(func, val) {
                        // `Boolean(!!x) === Boolean(x)` for EVERY JS value `x`!
                        // And `ToBool(GenericNot(BoxBool(CmpI32/StrictEqConstI32)))` inverts directly!
                        match def_op(func, inner) {
                            Some(Op::GenericNot { val: x }) => {
                                let x = resolve_subst(&subst, x);
                                if dominates(&idom, func.values[x.idx()].def_block, bb) {
                                    FoldAction::RewriteOp(Op::ToBool { val: x })
                                } else {
                                    FoldAction::None
                                }
                            }
                            Some(Op::BoxBool { val: raw_b }) => match def_op(func, raw_b) {
                                Some(Op::CmpI32 { cc, a, b }) => {
                                    let a = resolve_subst(&subst, a);
                                    let b = resolve_subst(&subst, b);
                                    if dominates(&idom, func.values[a.idx()].def_block, bb)
                                        && dominates(&idom, func.values[b.idx()].def_block, bb)
                                    {
                                        FoldAction::RewriteOp(Op::CmpI32 {
                                            cc: invert_int_cc(cc),
                                            a,
                                            b,
                                        })
                                    } else {
                                        FoldAction::None
                                    }
                                }
                                Some(Op::StrictEqConstI32 {
                                    val: sv,
                                    imm,
                                    invert,
                                }) => {
                                    let sv = resolve_subst(&subst, sv);
                                    if dominates(&idom, func.values[sv.idx()].def_block, bb) {
                                        FoldAction::RewriteOp(Op::StrictEqConstI32 {
                                            val: sv,
                                            imm,
                                            invert: !invert,
                                        })
                                    } else {
                                        FoldAction::None
                                    }
                                }
                                _ => FoldAction::None,
                            },
                            _ => FoldAction::None,
                        }
                    } else {
                        FoldAction::None
                    }
                }
                Op::GenericNot { val } => {
                    if let Some(b) = static_to_bool(func, val) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::from_bool(!b).bits()))
                    } else if let Some(Op::GenericNot { val: inner }) = def_op(func, val) {
                        // `!!b === b` when `b` is already proven JS boolean!
                        if is_proven_bool(func, inner) {
                            FoldAction::ReplaceWith(inner)
                        } else {
                            FoldAction::None
                        }
                    } else {
                        FoldAction::None
                    }
                }
                Op::GenericStrictEq { a, b, .. } => {
                    if let Some(eq) = static_strict_eq(func, a, b) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::from_bool(eq).bits()))
                    } else if const_tagged(func, b) == Some(Value::TRUE.bits())
                        && is_proven_bool(func, a)
                    {
                        FoldAction::ReplaceWith(a)
                    } else if const_tagged(func, a) == Some(Value::TRUE.bits())
                        && is_proven_bool(func, b)
                    {
                        FoldAction::ReplaceWith(b)
                    } else if const_tagged(func, b) == Some(Value::FALSE.bits())
                        && is_proven_bool(func, a)
                    {
                        FoldAction::RewriteOp(Op::GenericNot { val: a })
                    } else if const_tagged(func, a) == Some(Value::FALSE.bits())
                        && is_proven_bool(func, b)
                    {
                        FoldAction::RewriteOp(Op::GenericNot { val: b })
                    } else {
                        FoldAction::None
                    }
                }
                Op::GenericStrictNeq { a, b, .. } => {
                    if let Some(eq) = static_strict_eq(func, a, b) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::from_bool(!eq).bits()))
                    } else if const_tagged(func, b) == Some(Value::FALSE.bits())
                        && is_proven_bool(func, a)
                    {
                        FoldAction::ReplaceWith(a)
                    } else if const_tagged(func, a) == Some(Value::FALSE.bits())
                        && is_proven_bool(func, b)
                    {
                        FoldAction::ReplaceWith(b)
                    } else if const_tagged(func, b) == Some(Value::TRUE.bits())
                        && is_proven_bool(func, a)
                    {
                        FoldAction::RewriteOp(Op::GenericNot { val: a })
                    } else if const_tagged(func, a) == Some(Value::TRUE.bits())
                        && is_proven_bool(func, b)
                    {
                        FoldAction::RewriteOp(Op::GenericNot { val: b })
                    } else {
                        FoldAction::None
                    }
                }
                Op::GenericEq { a, b } => {
                    if is_const_nullish(func, a) && is_const_nullish(func, b) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::TRUE.bits()))
                    } else if (is_const_nullish(func, a) && is_proven_non_nullish(func, b))
                        || (is_const_nullish(func, b) && is_proven_non_nullish(func, a))
                    {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::FALSE.bits()))
                    } else if a == b && is_proven_non_nan(func, a) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::TRUE.bits()))
                    } else {
                        FoldAction::None
                    }
                }
                Op::GenericNeq { a, b } => {
                    if is_const_nullish(func, a) && is_const_nullish(func, b) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::FALSE.bits()))
                    } else if (is_const_nullish(func, a) && is_proven_non_nullish(func, b))
                        || (is_const_nullish(func, b) && is_proven_non_nullish(func, a))
                    {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::TRUE.bits()))
                    } else if a == b && is_proven_non_nan(func, a) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::FALSE.bits()))
                    } else {
                        FoldAction::None
                    }
                }

                // ---- Checked Int32 ALU (preserve overflow & `-0` deopt semantics!) ----
                Op::AddI32Checked { a, b, .. } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => match x.checked_add(y) {
                        Some(s) => FoldAction::RewriteOp(Op::ConstI32(s)),
                        None => FoldAction::None,
                    },
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    (Some(0), _) => FoldAction::ReplaceWith(b),
                    _ => FoldAction::None,
                },
                Op::SubI32Checked { a, b, .. } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => match x.checked_sub(y) {
                        Some(d) => FoldAction::RewriteOp(Op::ConstI32(d)),
                        None => FoldAction::None,
                    },
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    _ if a == b => FoldAction::RewriteOp(Op::ConstI32(0)),
                    _ => FoldAction::None,
                },
                Op::MulI32Checked { a, b, .. } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => match x.checked_mul(y) {
                        // Preserve JS `-0` deopt when multiplying negative * 0!
                        Some(p) if !(p == 0 && (x < 0 || y < 0)) => {
                            FoldAction::RewriteOp(Op::ConstI32(p))
                        }
                        _ => FoldAction::None,
                    },
                    (_, Some(1)) => FoldAction::ReplaceWith(a),
                    (Some(1), _) => FoldAction::ReplaceWith(b),
                    _ => FoldAction::None,
                },
                Op::ModI32Checked { a, b, .. } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) if y != 0 && !(x == i32::MIN && y == -1) => {
                        let r = x % y;
                        // Preserve JS `-0` deopt when `x < 0 && r == 0`!
                        if r == 0 && x < 0 {
                            FoldAction::None
                        } else {
                            FoldAction::RewriteOp(Op::ConstI32(r))
                        }
                    }
                    _ => FoldAction::None,
                },
                Op::NegI32Checked { val, .. } => match const_i32(func, val) {
                    // Preserve `-0` (`val == 0`) and `i32::MIN` overflow deopts!
                    Some(x) if x != 0 && x != i32::MIN => FoldAction::RewriteOp(Op::ConstI32(-x)),
                    _ => FoldAction::None,
                },
                Op::UshrI32Checked { a, b, .. } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => {
                        let u = (x as u32).wrapping_shr((y as u32) & 31);
                        if u <= i32::MAX as u32 {
                            FoldAction::RewriteOp(Op::ConstI32(u as i32))
                        } else {
                            FoldAction::None
                        }
                    }
                    _ => FoldAction::None,
                },
                Op::UshrI32ToVal { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => {
                        let u = (x as u32).wrapping_shr((y as u32) & 31);
                        let bits = if u <= i32::MAX as u32 {
                            Value::from_int(u as i32).bits()
                        } else {
                            Value::from_f64(u as f64).bits()
                        };
                        FoldAction::RewriteOp(Op::ConstTagged(bits))
                    }
                    _ => FoldAction::None,
                },

                // ---- Wrapping & Bitwise Int32 ALU (always total!) ----
                Op::AddI32Wrap { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x.wrapping_add(y))),
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    (Some(0), _) => FoldAction::ReplaceWith(b),
                    _ => FoldAction::None,
                },
                Op::SubI32Wrap { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x.wrapping_sub(y))),
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    _ if a == b => FoldAction::RewriteOp(Op::ConstI32(0)),
                    _ => FoldAction::None,
                },
                Op::MulI32Wrap { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x.wrapping_mul(y))),
                    (_, Some(0)) | (Some(0), _) => FoldAction::RewriteOp(Op::ConstI32(0)),
                    (_, Some(1)) => FoldAction::ReplaceWith(a),
                    (Some(1), _) => FoldAction::ReplaceWith(b),
                    _ => FoldAction::None,
                },
                Op::BitAndI32 { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x & y)),
                    (_, Some(0)) | (Some(0), _) => FoldAction::RewriteOp(Op::ConstI32(0)),
                    (_, Some(-1)) => FoldAction::ReplaceWith(a),
                    (Some(-1), _) => FoldAction::ReplaceWith(b),
                    _ if a == b => FoldAction::ReplaceWith(a),
                    _ => FoldAction::None,
                },
                Op::BitOrI32 { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x | y)),
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    (Some(0), _) => FoldAction::ReplaceWith(b),
                    (_, Some(-1)) | (Some(-1), _) => FoldAction::RewriteOp(Op::ConstI32(-1)),
                    _ if a == b => FoldAction::ReplaceWith(a),
                    _ => FoldAction::None,
                },
                Op::BitXorI32 { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstI32(x ^ y)),
                    (_, Some(0)) => FoldAction::ReplaceWith(a),
                    (Some(0), _) => FoldAction::ReplaceWith(b),
                    _ if a == b => FoldAction::RewriteOp(Op::ConstI32(0)),
                    _ => FoldAction::None,
                },
                Op::ShlI32 { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => {
                        FoldAction::RewriteOp(Op::ConstI32(x.wrapping_shl((y as u32) & 31)))
                    }
                    (_, Some(y)) if (y & 31) == 0 => FoldAction::ReplaceWith(a),
                    _ => FoldAction::None,
                },
                Op::ShrI32 { a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => {
                        FoldAction::RewriteOp(Op::ConstI32(x.wrapping_shr((y as u32) & 31)))
                    }
                    (_, Some(y)) if (y & 31) == 0 => FoldAction::ReplaceWith(a),
                    _ => FoldAction::None,
                },
                Op::BitNotI32 { val } => match def_op(func, val) {
                    Some(Op::ConstI32(x)) => FoldAction::RewriteOp(Op::ConstI32(!x)),
                    Some(Op::BitNotI32 { val: inner }) => FoldAction::ReplaceWith(inner),
                    _ => FoldAction::None,
                },

                // ---- Comparisons & StrictEqConstI32 ----
                Op::CmpI32 { cc, a, b } => match (const_i32(func, a), const_i32(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstBool(eval_int_cc(cc, x, y))),
                    _ if a == b => {
                        let result = matches!(
                            cc,
                            IntCc::Eq | IntCc::Le | IntCc::Ge | IntCc::Ule | IntCc::Uge
                        );
                        FoldAction::RewriteOp(Op::ConstBool(result))
                    }
                    _ => FoldAction::None,
                },
                Op::StrictEqConstI32 { val, imm, invert } => match def_op(func, val) {
                    Some(Op::BoxI32 { val: inner }) => match const_i32(func, inner) {
                        Some(k) => FoldAction::RewriteOp(Op::ConstBool((k == imm) ^ invert)),
                        None => FoldAction::None,
                    },
                    Some(Op::BoxF64 { val: inner }) => match const_f64(func, inner) {
                        // In JS `-0.0 === 0` is `true` and `NaN === imm` is `false` — matches Rust `==`!
                        Some(f) => FoldAction::RewriteOp(Op::ConstBool((f == (imm as f64)) ^ invert)),
                        None => FoldAction::None,
                    },
                    Some(Op::BoxBool { .. }) => FoldAction::RewriteOp(Op::ConstBool(invert)),
                    Some(Op::ConstTagged(bits)) => {
                        let tv = Value::from_bits(bits);
                        let eq = if let Some(k) = tv.as_int() {
                            k == imm
                        } else if let Some(f) = tv.as_f64() {
                            f == (imm as f64)
                        } else {
                            // Null, Undefined, Bool, String, Object, Symbol, BigInt are NEVER `===` to an i32!
                            false
                        };
                        FoldAction::RewriteOp(Op::ConstBool(eq ^ invert))
                    }
                    _ => FoldAction::None,
                },
                Op::IsNumberPred { val, pred } => {
                    let known = match def_op(func, val) {
                        Some(Op::BoxI32 { .. } | Op::UshrI32ToVal { .. }) => Some(match pred {
                            NumPred::IsInteger | NumPred::IsSafeInteger | NumPred::IsFinite => true,
                            NumPred::IsNaN => false,
                        }),
                        Some(Op::BoxF64 { val: fv }) => const_f64(func, fv).map(|f| match pred {
                            NumPred::IsFinite => f.is_finite(),
                            NumPred::IsNaN => f.is_nan(),
                            NumPred::IsInteger => f.is_finite() && f.trunc() == f,
                            NumPred::IsSafeInteger => {
                                f.is_finite()
                                    && f.trunc() == f
                                    && f.abs() <= 9_007_199_254_740_991.0
                            }
                        }),
                        Some(Op::ConstTagged(bits)) => {
                            let tv = Value::from_bits(bits);
                            if tv.as_int().is_some() {
                                Some(!matches!(pred, NumPred::IsNaN))
                            } else if let Some(f) = tv.as_f64() {
                                Some(match pred {
                                    NumPred::IsFinite => f.is_finite(),
                                    NumPred::IsNaN => f.is_nan(),
                                    NumPred::IsInteger => f.is_finite() && f.trunc() == f,
                                    NumPred::IsSafeInteger => {
                                        f.is_finite()
                                            && f.trunc() == f
                                            && f.abs() <= 9_007_199_254_740_991.0
                                    }
                                })
                            } else {
                                Some(false)
                            }
                        }
                        Some(
                            Op::BoxBool { .. }
                            | Op::LoadConstStr { .. }
                            | Op::ConcatStr { .. }
                            | Op::GenericTypeof { .. }
                            | Op::GenericNot { .. }
                            | Op::GenericEq { .. }
                            | Op::GenericNeq { .. }
                            | Op::GenericStrictEq { .. }
                            | Op::GenericStrictNeq { .. }
                            | Op::GenericLt { .. }
                            | Op::GenericLte { .. }
                            | Op::GenericGt { .. }
                            | Op::GenericGte { .. }
                            | Op::GenericIn { .. }
                            | Op::GenericInstanceof { .. }
                            | Op::NewObject
                            | Op::NewObjectLiteral { .. }
                            | Op::NewEmptyArray
                            | Op::NewArray { .. }
                            | Op::CreateClosure { .. }
                            | Op::NewRegExp { .. },
                        ) => Some(false),
                        _ => match func.values[val.idx()].ty {
                            ValueType::Int32 => Some(!matches!(pred, NumPred::IsNaN)),
                            ValueType::Undefined
                            | ValueType::Null
                            | ValueType::Bool
                            | ValueType::String
                            | ValueType::Object
                            | ValueType::PlainShape(_)
                            | ValueType::DenseArray => Some(false),
                            ValueType::Number | ValueType::Any => None,
                        },
                    };
                    match known {
                        Some(b) => FoldAction::RewriteOp(Op::ConstBool(b)),
                        None => FoldAction::None,
                    }
                }
                Op::IsTypeof { val, tag, negate } => {
                    let known_tag = match func.values[val.idx()].ty {
                        ValueType::Undefined => Some(TypeofTag::Undefined),
                        ValueType::Null => Some(TypeofTag::Object),
                        ValueType::Bool => Some(TypeofTag::Boolean),
                        ValueType::Int32 | ValueType::Number => Some(TypeofTag::Number),
                        ValueType::String => Some(TypeofTag::String),
                        ValueType::PlainShape(_) | ValueType::DenseArray => Some(TypeofTag::Object),
                        ValueType::Object | ValueType::Any => match def_op(func, val) {
                            Some(Op::ConstTagged(bits)) => {
                                let tv = Value::from_bits(bits);
                                if tv.is_undefined() {
                                    Some(TypeofTag::Undefined)
                                } else if tv.is_null() {
                                    Some(TypeofTag::Object)
                                } else if tv.as_bool().is_some() {
                                    Some(TypeofTag::Boolean)
                                } else if tv.as_number().is_some() {
                                    Some(TypeofTag::Number)
                                } else if tv.is_str() {
                                    Some(TypeofTag::String)
                                } else if tv.is_bigint() {
                                    Some(TypeofTag::BigInt)
                                } else if tv.is_sym() {
                                    Some(TypeofTag::Symbol)
                                } else {
                                    None
                                }
                            }
                            Some(
                                Op::BoxI32 { .. }
                                | Op::BoxF64 { .. }
                                | Op::UshrI32ToVal { .. }
                                | Op::StrCharCodeAt { .. },
                            ) => Some(TypeofTag::Number),
                            Some(
                                Op::BoxBool { .. }
                                | Op::GenericNot { .. }
                                | Op::GenericEq { .. }
                                | Op::GenericNeq { .. }
                                | Op::GenericStrictEq { .. }
                                | Op::GenericStrictNeq { .. }
                                | Op::GenericLt { .. }
                                | Op::GenericLte { .. }
                                | Op::GenericGt { .. }
                                | Op::GenericGte { .. }
                                | Op::GenericIn { .. }
                                | Op::GenericInstanceof { .. },
                            ) => Some(TypeofTag::Boolean),
                            Some(
                                Op::LoadConstStr { .. }
                                | Op::ConcatStr { .. }
                                | Op::GenericTypeof { .. },
                            ) => Some(TypeofTag::String),
                            Some(
                                Op::NewObject
                                | Op::NewObjectLiteral { .. }
                                | Op::NewEmptyArray
                                | Op::NewArray { .. }
                                | Op::NewRegExp { .. },
                            ) => Some(TypeofTag::Object),
                            Some(Op::CreateClosure { .. }) => Some(TypeofTag::Function),
                            _ => None,
                        },
                    };
                    if let Some(kt) = known_tag {
                        FoldAction::RewriteOp(Op::ConstBool((kt == tag) ^ negate))
                    } else {
                        FoldAction::None
                    }
                }
                Op::LoadLazyArrayLen { val, .. } => {
                    if const_tagged(func, val) == Some(Value::EMPTY.bits()) {
                        FoldAction::RewriteOp(Op::ConstI32(0))
                    } else {
                        FoldAction::None
                    }
                }
                Op::LoadLazyArrayLenVal { val } => {
                    if const_tagged(func, val) == Some(Value::EMPTY.bits()) {
                        FoldAction::RewriteOp(Op::ConstTagged(Value::from_int(0).bits()))
                    } else {
                        FoldAction::None
                    }
                }

                // ---- IEEE-754 Float64 ALU & Math (preserve exact `-0.0` & `NaN` semantics!) ----
                Op::AddF64 { a, b } => match (const_f64(func, a), const_f64(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstF64((x + y).to_bits())),
                    _ => FoldAction::None,
                },
                Op::SubF64 { a, b } => match (const_f64(func, a), const_f64(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstF64((x - y).to_bits())),
                    _ => FoldAction::None,
                },
                Op::MulF64 { a, b } => match (const_f64(func, a), const_f64(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstF64((x * y).to_bits())),
                    (_, Some(y)) if y.to_bits() == 1.0f64.to_bits() => FoldAction::ReplaceWith(a),
                    (Some(x), _) if x.to_bits() == 1.0f64.to_bits() => FoldAction::ReplaceWith(b),
                    _ => FoldAction::None,
                },
                Op::DivF64 { a, b } => match (const_f64(func, a), const_f64(func, b)) {
                    (Some(x), Some(y)) => FoldAction::RewriteOp(Op::ConstF64((x / y).to_bits())),
                    (_, Some(y)) if y.to_bits() == 1.0f64.to_bits() => FoldAction::ReplaceWith(a),
                    _ => FoldAction::None,
                },
                Op::NegF64 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstF64((-f64::from_bits(bits)).to_bits()))
                    }
                    Some(Op::NegF64 { val: inner }) => FoldAction::ReplaceWith(inner),
                    _ => FoldAction::None,
                },
                Op::SqrtF64 { val } => match const_f64(func, val) {
                    Some(x) => FoldAction::RewriteOp(Op::ConstF64(x.sqrt().to_bits())),
                    None => FoldAction::None,
                },
                Op::FloorF64 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstF64(f64::from_bits(bits).floor().to_bits()))
                    }
                    Some(Op::I32ToF64 { .. }) => FoldAction::ReplaceWith(val),
                    _ => FoldAction::None,
                },
                Op::CeilF64 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstF64(f64::from_bits(bits).ceil().to_bits()))
                    }
                    Some(Op::I32ToF64 { .. }) => FoldAction::ReplaceWith(val),
                    _ => FoldAction::None,
                },
                Op::TruncF64 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstF64(f64::from_bits(bits).trunc().to_bits()))
                    }
                    Some(Op::I32ToF64 { .. }) => FoldAction::ReplaceWith(val),
                    _ => FoldAction::None,
                },
                Op::AbsF64 { val } => match def_op(func, val) {
                    Some(Op::ConstF64(bits)) => {
                        FoldAction::RewriteOp(Op::ConstF64(f64::from_bits(bits).abs().to_bits()))
                    }
                    Some(Op::AbsF64 { .. }) => FoldAction::ReplaceWith(val),
                    _ => FoldAction::None,
                },
                Op::CmpF64 { cc, a, b } => match (def_op(func, a), def_op(func, b)) {
                    // Never fold `CmpF64(Eq, x, x)` when non-const because `NaN == NaN` is `false`!
                    (Some(Op::ConstF64(ab)), Some(Op::ConstF64(bb_bits))) => {
                        FoldAction::RewriteOp(Op::ConstBool(eval_float_cc(
                            cc,
                            f64::from_bits(ab),
                            f64::from_bits(bb_bits),
                        )))
                    }
                    (Some(Op::ConstF64(bits)), _) | (_, Some(Op::ConstF64(bits)))
                        if f64::from_bits(bits).is_nan() =>
                    {
                        FoldAction::RewriteOp(Op::ConstBool(matches!(cc, FloatCc::Ne)))
                    }
                    // Every `i32` converts losslessly to `f64` (never NaN) -> native GPR `CmpI32`!
                    (Some(Op::I32ToF64 { val: ai }), Some(Op::I32ToF64 { val: bi })) => {
                        FoldAction::RewriteOp(Op::CmpI32 {
                            cc: float_to_int_cc(cc),
                            a: resolve_subst(&subst, ai),
                            b: resolve_subst(&subst, bi),
                        })
                    }
                    (Some(Op::I32ToF64 { val: ai }), Some(Op::ConstF64(bits))) => {
                        let f = f64::from_bits(bits);
                        if f.is_finite()
                            && f.fract() == 0.0
                            && f >= (i32::MIN as f64)
                            && f <= (i32::MAX as f64)
                        {
                            FoldAction::RewriteCmpI32WithConst {
                                cc: float_to_int_cc(cc),
                                var: resolve_subst(&subst, ai),
                                k: f as i32,
                                var_on_lhs: true,
                            }
                        } else if f > (i32::MAX as f64) {
                            FoldAction::RewriteOp(Op::ConstBool(matches!(
                                cc,
                                FloatCc::Ne | FloatCc::Lt | FloatCc::Le
                            )))
                        } else if f < (i32::MIN as f64) {
                            FoldAction::RewriteOp(Op::ConstBool(matches!(
                                cc,
                                FloatCc::Ne | FloatCc::Gt | FloatCc::Ge
                            )))
                        } else {
                            FoldAction::None
                        }
                    }
                    (Some(Op::ConstF64(bits)), Some(Op::I32ToF64 { val: bi })) => {
                        let f = f64::from_bits(bits);
                        if f.is_finite()
                            && f.fract() == 0.0
                            && f >= (i32::MIN as f64)
                            && f <= (i32::MAX as f64)
                        {
                            FoldAction::RewriteCmpI32WithConst {
                                cc: float_to_int_cc(cc),
                                var: resolve_subst(&subst, bi),
                                k: f as i32,
                                var_on_lhs: false,
                            }
                        } else if f > (i32::MAX as f64) {
                            FoldAction::RewriteOp(Op::ConstBool(matches!(
                                cc,
                                FloatCc::Ne | FloatCc::Gt | FloatCc::Ge
                            )))
                        } else if f < (i32::MIN as f64) {
                            FoldAction::RewriteOp(Op::ConstBool(matches!(
                                cc,
                                FloatCc::Ne | FloatCc::Lt | FloatCc::Le
                            )))
                        } else {
                            FoldAction::None
                        }
                    }
                    _ => FoldAction::None,
                },

                // ---- Branch Folding ----
                Op::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    if let Some(b) = const_bool(func, cond) {
                        let (target, args) = if b {
                            (then_bb, then_args)
                        } else {
                            (else_bb, else_args)
                        };
                        cfg_changed = true;
                        FoldAction::RewriteOp(Op::Jump { target, args })
                    } else if then_bb == else_bb
                        && func.value_list(then_args) == func.value_list(else_args)
                    {
                        cfg_changed = true;
                        FoldAction::RewriteOp(Op::Jump {
                            target: then_bb,
                            args: then_args,
                        })
                    } else if let Some(Op::ToBool { val: not_v }) = def_op(func, cond) {
                        // Flip `Branch(ToBool(GenericNot(BoxBool(raw_b))), A, B)` -> `Branch(raw_b, B, A)`!
                        // Preserves exact IEEE-754 `NaN` semantics (even for `CmpF64`) while deleting
                        // `BoxBool` + `GenericNot` + `ToBool` on every `if (!(a < b))`!
                        if let Some(Op::GenericNot { val: inner }) = def_op(func, not_v) {
                            if let Some(Op::BoxBool { val: raw_b }) = def_op(func, inner) {
                                let raw_b = resolve_subst(&subst, raw_b);
                                if dominates(&idom, func.values[raw_b.idx()].def_block, bb) {
                                    FoldAction::RewriteOp(Op::Branch {
                                        cond: raw_b,
                                        then_bb: else_bb,
                                        then_args: else_args,
                                        else_bb: then_bb,
                                        else_args: then_args,
                                    })
                                } else {
                                    FoldAction::None
                                }
                            } else {
                                FoldAction::None
                            }
                        } else {
                            FoldAction::None
                        }
                    } else {
                        FoldAction::None
                    }
                }
                _ => FoldAction::None,
            };

            match action {
                FoldAction::None => {
                    if let Some(ref mut v) = spliced {
                        v.push(iid);
                    }
                }
                FoldAction::RewriteOp(new_op) => {
                    debug_assert_eq!(
                        new_op.result_repr(),
                        inst.op.result_repr(),
                        "fold_constants rewrite changed repr!"
                    );
                    func.insts[iid.idx()].op = new_op;
                    changed = true;
                    if let Some(ref mut v) = spliced {
                        v.push(iid);
                    }
                }
                FoldAction::RewriteCmpI32WithConst {
                    cc,
                    var,
                    k,
                    var_on_lhs,
                } => {
                    let (ciid, cvid) = alloc_const_i32_detached(func, bb, k, inst.bytecode_pc);
                    let (a, b) = if var_on_lhs { (var, cvid) } else { (cvid, var) };
                    func.insts[iid.idx()].op = Op::CmpI32 { cc, a, b };
                    let v = spliced.get_or_insert_with(|| insts[..idx].to_vec());
                    v.push(ciid);
                    v.push(iid);
                    changed = true;
                }
                FoldAction::ReplaceWith(repl) => {
                    let repl = resolve_subst(&subst, repl);
                    let rbb = func.values[repl.idx()].def_block;
                    if dominates(&idom, rbb, bb) && func.values[repl.idx()].repr == func.values[res.idx()].repr {
                        subst.insert(res, repl);
                        removed.insert(iid);
                        changed = true;
                    } else if let Some(ref mut v) = spliced {
                        v.push(iid);
                    }
                }
                FoldAction::DeleteVoid => {
                    removed.insert(iid);
                    changed = true;
                }
            }
        }
        if let Some(new_insts) = spliced {
            func.blocks[bb.idx()].insts = new_insts;
        }
    }

    if !subst.is_empty() {
        func.rewrite_all_deopts(|v| resolve_subst(&subst, v));
    }
    if !removed.is_empty() {
        for &bb in &rpo {
            func.blocks[bb.idx()]
                .insts
                .retain(|iid| !removed.contains(iid));
        }
    }
    if cfg_changed {
        func.rebuild_preds();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DeoptId, DeoptState, ValueRange};
    use crate::verify::verify_func;

    fn count_op(func: &TurboFunc, pred: impl Fn(&Op) -> bool) -> usize {
        let (_, rpo) = compute_domtree(func);
        rpo.into_iter()
            .flat_map(|bb| func.blocks[bb.idx()].insts.iter().copied())
            .filter(|&iid| pred(&func.insts[iid.idx()].op))
            .count()
    }

    #[test]
    fn fold_i32_constants_and_identities_and_branch() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 1,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, x) = f.push_inst(entry, Op::GuardI32 { val: arg0, deopt }, 1);
        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 2);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 3);
        let (_, cm1) = f.push_inst(entry, Op::ConstI32(-1), 4);
        let (_, c5) = f.push_inst(entry, Op::ConstI32(5), 5);
        let (_, c7) = f.push_inst(entry, Op::ConstI32(7), 6);

        // Algebraic identities: (((x + 0) * 1) & -1) | 0 -> x!
        let (_, a1) = f.push_inst(entry, Op::AddI32Checked { a: x, b: c0, deopt }, 7);
        let (_, a2) = f.push_inst(entry, Op::MulI32Checked { a: a1, b: c1, deopt }, 8);
        let (_, a3) = f.push_inst(entry, Op::BitAndI32 { a: a2, b: cm1 }, 9);
        let (_, a4) = f.push_inst(entry, Op::BitOrI32 { a: a3, b: c0 }, 10);
        // Constant fold: 5 + 7 == 12 -> CmpI32(Eq, 12, 12) -> true -> Branch folds to Jump(then_bb)!
        let (_, sum) = f.push_inst(entry, Op::AddI32Checked { a: c5, b: c7, deopt }, 11);
        let (_, c12) = f.push_inst(entry, Op::ConstI32(12), 12);
        let (_, cmp) = f.push_inst(entry, Op::CmpI32 { cc: IntCc::Eq, a: sum, b: c12 }, 13);
        f.push_inst(
            entry,
            Op::Branch {
                cond: cmp,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            14,
        );

        let (_, bx) = f.push_inst(then_bb, Op::BoxI32 { val: a4 }, 15);
        f.push_inst(then_bb, Op::Return { val: bx }, 16);
        f.push_inst(else_bb, Op::ReturnUndefined, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-fold IR must verify");

        assert!(fold_constants(&mut f));
        verify_func(&f).expect("post-fold IR must verify");

        assert_eq!(count_op(&f, |op| matches!(op, Op::Branch { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::AddI32Checked { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::MulI32Checked { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::BitAndI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::BitOrI32 { .. })), 0);
        // `then_bb` boxes `x` directly!
        assert_eq!(f.insts[f.blocks[then_bb.idx()].insts[0].idx()].op, Op::BoxI32 { val: x });
    }

    #[test]
    fn fold_preserves_neg_zero_and_overflow_deopts_in_checked_i32_ops() {
        let mut f = TurboFunc::new(0, 0, 4);
        let entry = f.new_block(0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 0,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, c_neg5) = f.push_inst(entry, Op::ConstI32(-5), 0);
        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 1);
        let (_, c_max) = f.push_inst(entry, Op::ConstI32(i32::MAX), 2);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 3);
        let (_, c_min) = f.push_inst(entry, Op::ConstI32(i32::MIN), 4);
        let (_, c_neg4) = f.push_inst(entry, Op::ConstI32(-4), 5);
        let (_, c2) = f.push_inst(entry, Op::ConstI32(2), 6);

        // ALL 5 of these MUST NOT fold because JS requires deopt (`-0` or f64 overflow)!
        let (_, _m) = f.push_inst(entry, Op::MulI32Checked { a: c_neg5, b: c0, deopt }, 7);
        let (_, _a) = f.push_inst(entry, Op::AddI32Checked { a: c_max, b: c1, deopt }, 8);
        let (_, _n0) = f.push_inst(entry, Op::NegI32Checked { val: c0, deopt }, 9);
        let (_, _nmin) = f.push_inst(entry, Op::NegI32Checked { val: c_min, deopt }, 10);
        let (_, _rem) = f.push_inst(entry, Op::ModI32Checked { a: c_neg4, b: c2, deopt }, 11);
        f.push_inst(entry, Op::ReturnUndefined, 12);

        f.rebuild_preds();
        verify_func(&f).unwrap();
        assert!(!fold_constants(&mut f));
        verify_func(&f).unwrap();
        assert_eq!(count_op(&f, |op| matches!(op, Op::MulI32Checked { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::AddI32Checked { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NegI32Checked { .. })), 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ModI32Checked { .. })), 1);
    }

    #[test]
    fn fold_strict_eq_const_i32_and_trunc_to_i32_and_f64_math() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, c7) = f.push_inst(entry, Op::ConstI32(7), 0);
        let (_, b7) = f.push_inst(entry, Op::BoxI32 { val: c7 }, 1);
        let (_, eq_true) = f.push_inst(
            entry,
            Op::StrictEqConstI32 {
                val: b7,
                imm: 7,
                invert: false,
            },
            2,
        );
        let (_, c_null) = f.push_inst(entry, Op::ConstTagged(Value::NULL.bits()), 3);
        let (_, eq_null) = f.push_inst(
            entry,
            Op::StrictEqConstI32 {
                val: c_null,
                imm: 0,
                invert: false,
            },
            4,
        );
        let (_, c_neg0) = f.push_inst(entry, Op::ConstF64((-0.0f64).to_bits()), 5);
        let (_, b_neg0) = f.push_inst(entry, Op::BoxF64 { val: c_neg0 }, 6);
        let (_, eq_neg0) = f.push_inst(
            entry,
            Op::StrictEqConstI32 {
                val: b_neg0,
                imm: 0,
                invert: false,
            },
            7,
        );
        let (_, c_f) = f.push_inst(entry, Op::ConstF64(4.75f64.to_bits()), 8);
        let (_, fl) = f.push_inst(entry, Op::FloorF64 { val: c_f }, 9);
        let (_, bfl) = f.push_inst(entry, Op::BoxF64 { val: fl }, 10);
        let (_, tr) = f.push_inst(
            entry,
            Op::TruncToI32 {
                val: bfl,
                deopt: DeoptId::NONE,
            },
            11,
        );
        let (_, out) = f.push_inst(entry, Op::BoxI32 { val: tr }, 12);
        let _ = (eq_true, eq_null, eq_neg0);
        f.push_inst(entry, Op::Return { val: out }, 13);

        f.rebuild_preds();
        verify_func(&f).unwrap();
        assert!(fold_constants(&mut f));
        verify_func(&f).unwrap();

        assert_eq!(count_op(&f, |op| matches!(op, Op::StrictEqConstI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::FloorF64 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::TruncToI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(true))), 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(false))), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstI32(4))), 1);
    }

    #[test]
    fn fold_does_not_fold_nan_self_equality_or_f64_add_zero() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 1,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, xf) = f.push_inst(entry, Op::GuardNumberAsF64 { val: arg0, deopt }, 1);
        let (_, c0f) = f.push_inst(entry, Op::ConstF64(0.0f64.to_bits()), 2);
        // `NaN == NaN` is false, and `-0.0 + 0.0` is `+0.0` -> NEITHER may fold!
        let (_, _cmp) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Eq, a: xf, b: xf }, 3);
        let (_, _add) = f.push_inst(entry, Op::AddF64 { a: xf, b: c0f }, 4);
        f.push_inst(entry, Op::ReturnUndefined, 5);

        f.rebuild_preds();
        verify_func(&f).unwrap();
        assert!(!fold_constants(&mut f));
        verify_func(&f).unwrap();
        assert_eq!(count_op(&f, |op| matches!(op, Op::CmpF64 { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::AddF64 { .. })), 1);
    }

    #[test]
    fn fold_reflexive_cmp_i32_and_xor_self_to_zero() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 1,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, x) = f.push_inst(entry, Op::GuardI32 { val: arg0, deopt }, 1);
        let (_, eq) = f.push_inst(entry, Op::CmpI32 { cc: IntCc::Eq, a: x, b: x }, 2);
        let (_, lt) = f.push_inst(entry, Op::CmpI32 { cc: IntCc::Lt, a: x, b: x }, 3);
        let (_, z) = f.push_inst(entry, Op::BitXorI32 { a: x, b: x }, 4);
        let (_, bx) = f.push_inst(entry, Op::BoxI32 { val: z }, 5);
        let _ = (eq, lt);
        f.push_inst(entry, Op::Return { val: bx }, 6);

        f.rebuild_preds();
        verify_func(&f).unwrap();
        assert!(fold_constants(&mut f));
        verify_func(&f).unwrap();

        assert_eq!(count_op(&f, |op| matches!(op, Op::CmpI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::BitXorI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(true))), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(false))), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstI32(0))), 1);
    }

    #[test]
    fn fold_cmp_f64_of_i32_to_f64_operands_to_native_cmp_i32() {
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 2,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, i0) = f.push_inst(entry, Op::GuardI32 { val: arg0, deopt }, 2);
        let (_, i1) = f.push_inst(entry, Op::GuardI32 { val: arg1, deopt }, 3);
        let (_, f0) = f.push_inst(entry, Op::I32ToF64 { val: i0 }, 4);
        let (_, f1) = f.push_inst(entry, Op::I32ToF64 { val: i1 }, 5);

        // Both operands from I32ToF64 -> direct CmpI32 across all 6 FloatCc variants!
        for (k, cc) in [
            FloatCc::Eq,
            FloatCc::Ne,
            FloatCc::Lt,
            FloatCc::Le,
            FloatCc::Gt,
            FloatCc::Ge,
        ]
        .into_iter()
        .enumerate()
        {
            f.push_inst(entry, Op::CmpF64 { cc, a: f0, b: f1 }, 10 + k as u32);
        }

        // I32ToF64 vs exact integer ConstF64 (e.g. `i < issues.length` or `len > 0` after I32ToF64(0) folds!)
        let (_, c0_f) = f.push_inst(entry, Op::ConstF64(0.0f64.to_bits()), 20);
        let (_, c10_f) = f.push_inst(entry, Op::ConstF64(10.0f64.to_bits()), 21);
        let (_, c_frac) = f.push_inst(entry, Op::ConstF64(1.5f64.to_bits()), 22);
        let (_, c_huge) = f.push_inst(entry, Op::ConstF64(1e15f64.to_bits()), 23);
        let (_, _gt0) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Gt, a: f0, b: c0_f }, 24);
        let (_, _le10) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Le, a: c10_f, b: f1 }, 25);
        // Fractional constant MUST stay CmpF64!
        let (_, _lt_frac) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Lt, a: f0, b: c_frac }, 26);
        // Out-of-i32-range constant folds straight to ConstBool(true)!
        let (_, _lt_huge) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Lt, a: f0, b: c_huge }, 27);

        // Round-trip `F64ToI32(I32ToF64(i0))` -> `i0`, and `FloorF64(I32ToF64(i0))` -> `f0`!
        let (_, rt) = f.push_inst(entry, Op::F64ToI32 { val: f0 }, 28);
        let (_, _fl) = f.push_inst(entry, Op::FloorF64 { val: f0 }, 29);
        let (_, out) = f.push_inst(entry, Op::BoxI32 { val: rt }, 30);
        f.push_inst(entry, Op::Return { val: out }, 31);

        f.rebuild_preds();
        verify_func(&f).expect("pre-fold CmpF64 IR must verify");

        assert!(fold_constants(&mut f));
        verify_func(&f).expect("post-fold CmpF64 IR must verify");

        // 6 (both I32ToF64) + 2 (exact int ConstF64) = 8 CmpI32; only the fractional 1.5 remains CmpF64!
        assert_eq!(count_op(&f, |op| matches!(op, Op::CmpI32 { .. })), 8);
        assert_eq!(count_op(&f, |op| matches!(op, Op::CmpF64 { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(true))), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::F64ToI32 { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::FloorF64 { .. })), 0);
        assert!(f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| f.insts[id.idx()].op == Op::BoxI32 { val: i0 }));
    }

    #[test]
    fn fold_v3_strict_eq_reflexive_non_nan_bool_chains_and_nullish_abstract_eq() {
        let mut f = TurboFunc::new(0, 3, 6);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 0,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, i0) = f.push_inst(entry, Op::GuardI32 { val: arg0, deopt }, 2);
        let (_, bi0) = f.push_inst(entry, Op::BoxI32 { val: i0 }, 3);
        let (_, s0) = f.push_inst(
            entry,
            Op::LoadConstStr {
                chunk_idx: 0,
                const_idx: 0,
            },
            4,
        );
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 5);
        let (_, c_true) = f.push_inst(entry, Op::ConstTagged(Value::TRUE.bits()), 6);
        let (_, c_false) = f.push_inst(entry, Op::ConstTagged(Value::FALSE.bits()), 7);
        let (_, c_null) = f.push_inst(entry, Op::ConstTagged(Value::NULL.bits()), 8);
        let (_, c_undef) = f.push_inst(entry, Op::ConstTagged(Value::UNDEFINED.bits()), 9);
        let (_, c_nan) = f.push_inst(entry, Op::ConstTagged(f64::NAN.to_bits()), 10);

        // 1. Reflexive non-NaN strict equality folds to TRUE / FALSE!
        let (_, eq_i) = f.push_inst(entry, Op::GenericStrictEq { a: bi0, b: bi0, deopt }, 11);
        let (_, neq_s) = f.push_inst(entry, Op::GenericStrictNeq { a: s0, b: s0, deopt }, 12);
        let (_, eq_arr) = f.push_inst(entry, Op::GenericStrictEq { a: arr, b: arr, deopt }, 13);
        // 2. Arbitrary `arg1 === arg1` MUST NOT fold (arg1 could be NaN!), while `arg1 === NaN` -> FALSE!
        let (_, _eq_any) = f.push_inst(entry, Op::GenericStrictEq { a: arg1, b: arg1, deopt }, 14);
        let (_, eq_nan) = f.push_inst(entry, Op::GenericStrictEq { a: arg1, b: c_nan, deopt }, 15);
        // 3. Abstract nullish checks: `arr == null` -> FALSE, `null == undefined` -> TRUE!
        let (_, eq_arr_null) = f.push_inst(entry, Op::GenericEq { a: arr, b: c_null }, 16);
        let (_, eq_nu) = f.push_inst(entry, Op::GenericEq { a: c_null, b: c_undef }, 17);
        // 4. `ToBool(GenericStrictEq(BoxBool(CmpI32(Lt, i0, i1)), FALSE))` -> `CmpI32(Ge, i0, i1)`!
        let (_, i1) = f.push_inst(entry, Op::GuardI32 { val: arg1, deopt }, 18);
        let (_, lt) = f.push_inst(entry, Op::CmpI32 { cc: IntCc::Lt, a: i0, b: i1 }, 19);
        let (_, blt) = f.push_inst(entry, Op::BoxBool { val: lt }, 20);
        let (_, eq_false) = f.push_inst(
            entry,
            Op::GenericStrictEq {
                a: blt,
                b: c_false,
                deopt,
            },
            21,
        );
        let (_, eq_true_on_not) = f.push_inst(
            entry,
            Op::GenericStrictEq {
                a: eq_false,
                b: c_true,
                deopt,
            },
            22,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: eq_true_on_not }, 23);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            24,
        );

        let _ = (eq_i, neq_s, eq_arr, eq_nan, eq_arr_null, eq_nu);
        f.push_inst(then_bb, Op::Return { val: eq_i }, 30);
        f.push_inst(else_bb, Op::Return { val: eq_nan }, 40);

        f.rebuild_preds();
        verify_func(&f).expect("pre-fold v3 IR must verify");

        assert!(fold_constants(&mut f));
        verify_func(&f).expect("post-fold v3 IR must verify");

        // Only the unknown `arg1 === arg1` survives among all 6 `GenericStrictEq`/`GenericStrictNeq`!
        assert_eq!(count_op(&f, |op| matches!(op, Op::GenericStrictEq { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GenericStrictNeq { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GenericEq { .. })), 0);
        // `ToBool(GenericStrictEq(BoxBool(CmpI32(Lt)), FALSE))` folded directly into `CmpI32(Ge)`!
        assert_eq!(count_op(&f, |op| matches!(op, Op::ToBool { .. })), 0);
        assert!(f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| f.insts[id.idx()].op == Op::CmpI32 { cc: IntCc::Ge, a: i0, b: i1 }));
    }

    #[test]
    fn fold_v3_flips_negated_f64_branch_preserving_nan_semantics() {
        // `if (!(f0 < f1)) goto then_bb else goto else_bb` -> `Branch(f0 < f1, else_bb, then_bb)`!
        // Preserves `NaN` (`NaN < 1` is false -> jumps to `then_bb`, exact match!).
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 0,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, f0) = f.push_inst(entry, Op::GuardNumberAsF64 { val: arg0, deopt }, 2);
        let (_, f1) = f.push_inst(entry, Op::GuardNumberAsF64 { val: arg1, deopt }, 3);
        let (_, cmp) = f.push_inst(entry, Op::CmpF64 { cc: FloatCc::Lt, a: f0, b: f1 }, 4);
        let (_, bcmp) = f.push_inst(entry, Op::BoxBool { val: cmp }, 5);
        let (_, neg) = f.push_inst(entry, Op::GenericNot { val: bcmp }, 6);
        let (_, tb) = f.push_inst(entry, Op::ToBool { val: neg }, 7);
        f.push_inst(
            entry,
            Op::Branch {
                cond: tb,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            8,
        );
        f.push_inst(then_bb, Op::Return { val: arg0 }, 10);
        f.push_inst(else_bb, Op::Return { val: arg1 }, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-fold f64 branch flip IR must verify");

        assert!(fold_constants(&mut f));
        verify_func(&f).expect("post-fold f64 branch flip IR must verify");

        assert_eq!(
            f.insts[f.blocks[entry.idx()].insts.last().unwrap().idx()].op,
            Op::Branch {
                cond: cmp,
                then_bb: else_bb,
                then_args: ValueRange::EMPTY,
                else_bb: then_bb,
                else_args: ValueRange::EMPTY,
            }
        );
    }

    #[test]
    fn fold_v3_guard_i32_from_exact_f64_preserves_neg_zero_frac_and_overflow_deopts() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 0,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, i0) = f.push_inst(entry, Op::GuardI32 { val: arg0, deopt }, 1);
        let (_, f_from_i) = f.push_inst(entry, Op::I32ToF64 { val: i0 }, 2);
        let (_, bf_from_i) = f.push_inst(entry, Op::BoxF64 { val: f_from_i }, 3);
        let (_, g_roundtrip) = f.push_inst(entry, Op::GuardI32 { val: bf_from_i, deopt }, 4);

        let (_, c42f) = f.push_inst(entry, Op::ConstF64(42.0f64.to_bits()), 5);
        let (_, b42f) = f.push_inst(entry, Op::BoxF64 { val: c42f }, 6);
        let (_, _g42) = f.push_inst(entry, Op::GuardI32 { val: b42f, deopt }, 7);

        // These 4 MUST NOT fold (`-0.0`, fractional `3.5`, out-of-range `1e12`, `NaN`)!
        for (k, bits) in [
            (-0.0f64).to_bits(),
            3.5f64.to_bits(),
            1e12f64.to_bits(),
            f64::NAN.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            let (_, cf) = f.push_inst(entry, Op::ConstF64(bits), 10 + (k as u32) * 3);
            let (_, bf) = f.push_inst(entry, Op::BoxF64 { val: cf }, 11 + (k as u32) * 3);
            let (_, _) = f.push_inst(entry, Op::GuardI32 { val: bf, deopt }, 12 + (k as u32) * 3);
        }
        let (_, out) = f.push_inst(entry, Op::BoxI32 { val: g_roundtrip }, 30);
        f.push_inst(entry, Op::Return { val: out }, 31);

        f.rebuild_preds();
        verify_func(&f).expect("pre-fold GuardI32(BoxF64) IR must verify");

        assert!(fold_constants(&mut f));
        verify_func(&f).expect("post-fold GuardI32(BoxF64) IR must verify");

        // `g_roundtrip` replaced with `i0`, `_g42` folded to `ConstI32(42)`,
        // while `i0` + 4 non-i32 BoxF64 guards = 5 `GuardI32` survive!
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardI32 { .. })), 5);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstI32(42))), 1);
        assert!(f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| f.insts[id.idx()].op == Op::BoxI32 { val: i0 }));
    }
}

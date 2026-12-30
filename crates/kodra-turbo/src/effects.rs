//! Region-Based Effect Lattice & NaN-Boxing Coercible-Primitive Classification for `kodra-turbo`.
//!
//! Replaces the coarse 5-level [`crate::ir::SideEffect`] enum with an orthogonal bitmask of heap
//! regions (`SHAPE`, `PROTO`, `OWN_PROP`, `ARRAY_LEN`, `ARRAY_ELEM`, `UPVALUE`, `GLOBAL`, `ALLOC`,
//! `THROW`, `ARBITRARY`) so GVN, LICM, and PEA can prove non-interference with surgical precision.
//!
//! Key mathematical invariant from Kodra's NaN-boxing layout (`kodra_vm::value`):
//! ```text
//!   f64       : bits <  0xfff9_0000_0000_0000
//!   TAG_INT   : 0xfff9_... (i32)
//!   TAG_PRIM  : 0xfffa_... (undefined, null, false, true)
//!   TAG_STR   : 0xfffb_... (string)
//!   ------------------------------------------- TAG_OBJ = 0xfffc_0000_0000_0000
//!   TAG_OBJ   : 0xfffc_... (object — may invoke valueOf/toString/Symbol.toPrimitive!)
//!   TAG_SYM   : 0xfffd_... (symbol — throws TypeError on ToNumber/ToString!)
//!   TAG_BIGINT: 0xfffe_... (bigint — throws TypeError when mixed with Number!)
//!   SENTINEL  : 0xffff_... (EMPTY / deopt sentinels)
//! ```
//! All 6 zero-side-effect, zero-throw coercible primitive types lie contiguously below `TAG_OBJ`
//! (`val_bits < TAG_OBJ`), allowing a single unsigned compare (`GuardCoerciblePrim`) to prove
//! that `GenericAdd`, `ConcatStr`, `TruncToI32`, and relational comparisons mutate ZERO JS heap
//! regions (`writes & !ALLOC == 0`)!

use crate::ir::{BlockId, InstId, Op, TurboFunc, ValueId, ValueType};
use kodra_vm::{Value, TAG_OBJ};
use rustc_hash::FxHashSet;

/// Contiguous upper bound of all 6 side-effect-free coercible JS primitives in NaN-boxing.
pub const COERCIBLE_PRIM_UPPER_BOUND: u64 = TAG_OBJ;

/// Orthogonal bitmask of observable JS heap & control regions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EffectMask(pub u16);

impl EffectMask {
    pub const NONE: Self = Self(0);
    /// Object hidden-class / shape transitions (`obj.shape`).
    pub const SHAPE: Self = Self(1 << 0);
    /// Prototype chain topology & `vm.proto_epoch`.
    pub const PROTO: Self = Self(1 << 1);
    /// Own inline/overflow property slots (`LoadOwnInline` / `StoreOwnInline` / overflow).
    pub const OWN_PROP: Self = Self(1 << 2);
    /// Dense array `.length` header field.
    pub const ARRAY_LEN: Self = Self(1 << 3);
    /// Dense array element storage.
    pub const ARRAY_ELEM: Self = Self(1 << 4);
    /// Closure upvalue cells.
    pub const UPVALUE: Self = Self(1 << 5);
    /// Global object bindings.
    pub const GLOBAL: Self = Self(1 << 6);
    /// Fresh heap bump allocation (mutates NO pre-existing JS object or shape!).
    pub const ALLOC: Self = Self(1 << 7);
    /// May throw a JS exception or trigger speculative deoptimization.
    pub const THROW_OR_DEOPT: Self = Self(1 << 8);
    /// Arbitrary JS execution (calls, getters, Proxies, `valueOf`/`toString`).
    pub const ARBITRARY: Self = Self(1 << 9);

    pub const ALL_MUTABLE_HEAP: Self = Self(
        Self::SHAPE.0
            | Self::PROTO.0
            | Self::OWN_PROP.0
            | Self::ARRAY_LEN.0
            | Self::ARRAY_ELEM.0
            | Self::UPVALUE.0
            | Self::GLOBAL.0,
    );

    pub const ALL: Self = Self(Self::ALL_MUTABLE_HEAP.0 | Self::ALLOC.0 | Self::THROW_OR_DEOPT.0 | Self::ARBITRARY.0);

    #[inline(always)]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` iff writes with this mask NEVER invalidate proven object shapes or
    /// prototype-epoch guards!
    #[inline(always)]
    pub const fn preserves_shapes_and_proto(self) -> bool {
        !self.intersects(Self(Self::SHAPE.0 | Self::PROTO.0 | Self::ARBITRARY.0))
    }

    /// Returns `true` iff writes with this mask NEVER mutate any pre-existing JS object, array,
    /// global, or upvalue (fresh allocations like strings/literals are allowed!).
    #[inline(always)]
    pub const fn preserves_all_existing_heap(self) -> bool {
        !self.intersects(Self(Self::ALL_MUTABLE_HEAP.0 | Self::ARBITRARY.0))
    }
}

/// Complete read/write region summary for a single SSA instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EffectSummary {
    pub reads: EffectMask,
    pub writes: EffectMask,
}

impl EffectSummary {
    pub const PURE: Self = Self {
        reads: EffectMask::NONE,
        writes: EffectMask::NONE,
    };

    pub const fn new(reads: EffectMask, writes: EffectMask) -> Self {
        Self { reads, writes }
    }

    /// Returns `true` iff an earlier read/guard `self` can be invalidated by a later write `writer`.
    #[inline(always)]
    pub const fn invalidated_by(self, writer: Self) -> bool {
        writer.writes.intersects(EffectMask::ARBITRARY)
            || self.reads.intersects(writer.writes)
    }
}

/// Returns `true` iff `bits` encodes one of the 6 side-effect-free coercible JS primitives
/// (`Float64`, `Int32`, `Undefined`, `Null`, `Bool`, `String` — strictly `< TAG_OBJ` and not the
/// internal `Value::EMPTY` hole sentinel at `TAG_PRIM | 4`).
/// Note: live JS values reaching `GuardCoerciblePrim` at runtime are never `Value::EMPTY`, so the
/// dynamic machine guard remains a single unsigned compare `val <u TAG_OBJ`!
#[inline(always)]
pub const fn is_const_coercible_prim(bits: u64) -> bool {
    bits < COERCIBLE_PRIM_UPPER_BOUND && bits != Value::EMPTY.bits()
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

/// Returns `true` iff `v` is statically proven to hold `null` or `undefined`.
#[inline]
pub fn is_null_or_undefined(func: &TurboFunc, v: ValueId) -> bool {
    if !v.is_valid() {
        return false;
    }
    if matches!(func.values[v.idx()].ty, ValueType::Null | ValueType::Undefined) {
        return true;
    }
    matches!(
        def_op(func, v),
        Some(Op::ConstTagged(bits)) if bits == Value::NULL.bits() || bits == Value::UNDEFINED.bits()
    )
}

/// Returns `true` iff `v` is statically proven to be a coercible primitive (`<u TAG_OBJ`),
/// meaning JS `ToPrimitive`, `ToString`, `ToNumber`, `ToInt32`, and `+` NEVER invoke user code
/// (`valueOf`/`toString`/`Symbol.toPrimitive`) and NEVER throw `TypeError`!
pub fn is_known_coercible_prim(
    func: &TurboFunc,
    v: ValueId,
    extra_prims: &FxHashSet<ValueId>,
) -> bool {
    if !v.is_valid() {
        return false;
    }
    if extra_prims.contains(&v) {
        return true;
    }
    let vi = func.values[v.idx()];
    if matches!(
        vi.ty,
        ValueType::Int32
            | ValueType::Number
            | ValueType::Bool
            | ValueType::Null
            | ValueType::Undefined
            | ValueType::String
    ) {
        return true;
    }
    match def_op(func, v) {
        Some(
            Op::BoxI32 { .. }
            | Op::BoxF64 { .. }
            | Op::BoxBool { .. }
            | Op::UshrI32ToVal { .. }
            | Op::StrCharCodeAt { .. }
            | Op::ConcatStr { .. }
            | Op::GenericAdd { prims_only: true, .. }
            | Op::GenericNot { .. }
            | Op::GenericTypeof { .. }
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
        Some(Op::ConstTagged(bits)) => is_const_coercible_prim(bits),
        _ => false,
    }
}

/// Compute the fine-grained region effect summary of `op` given proven primitive values and
/// fast-native proofs (`proven_readonly_native` for `Set.has`/`Map.get`/`Map.has`/`Array.isArray`,
/// `proven_dense_array_push` for local dense `Array.prototype.push`).
pub fn op_effects(
    func: &TurboFunc,
    op: Op,
    known_prims: &FxHashSet<ValueId>,
    proven_readonly_native: bool,
    proven_dense_array_push: bool,
) -> EffectSummary {
    match op {
        // ---- Pure Constants, Frame Reads & Unboxed/Total Arithmetic ----
        Op::ConstTagged(_)
        | Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::LoadArg { .. }
        | Op::LoadThis
        | Op::LoadConstStr { .. }
        | Op::ToBool { .. }
        | Op::I32ToF64 { .. }
        | Op::U32ToF64 { .. }
        | Op::F64ToI32 { .. }
        | Op::BoxI32 { .. }
        | Op::BoxF64 { .. }
        | Op::BoxBool { .. }
        | Op::BoxObjPtr { .. }
        | Op::AddI32Wrap { .. }
        | Op::SubI32Wrap { .. }
        | Op::MulI32Wrap { .. }
        | Op::BitAndI32 { .. }
        | Op::BitOrI32 { .. }
        | Op::BitXorI32 { .. }
        | Op::ShlI32 { .. }
        | Op::ShrI32 { .. }
        | Op::UshrI32ToVal { .. }
        | Op::BitNotI32 { .. }
        | Op::CmpI32 { .. }
        | Op::StrictEqConstI32 { .. }
        | Op::AddF64 { .. }
        | Op::SubF64 { .. }
        | Op::MulF64 { .. }
        | Op::DivF64 { .. }
        | Op::NegF64 { .. }
        | Op::SqrtF64 { .. }
        | Op::FloorF64 { .. }
        | Op::CeilF64 { .. }
        | Op::TruncF64 { .. }
        | Op::AbsF64 { .. }
        | Op::CmpF64 { .. }
        | Op::GenericNot { .. }
        | Op::GenericTypeof { .. }
        | Op::IsTypeof { .. }
        | Op::IsNumberPred { .. }
        | Op::GenericStrictEq { .. }
        | Op::GenericStrictNeq { .. }
        | Op::StrCharCodeAt { .. } => EffectSummary::PURE,

        // ---- Speculative Guards & Checked Int32 Ops ----
        Op::GuardI32 { .. }
        | Op::GuardNumberAsF64 { .. }
        | Op::GuardObjPtr { .. }
        | Op::GuardStr { .. }
        | Op::GuardExactBits { .. }
        | Op::GuardClosureChunk { .. }
        | Op::GuardCoerciblePrim { .. }
        | Op::AddI32Checked { .. }
        | Op::SubI32Checked { .. }
        | Op::MulI32Checked { .. }
        | Op::ModI32Checked { .. }
        | Op::NegI32Checked { .. }
        | Op::UshrI32Checked { .. }
        | Op::RequireObjectCoercible { .. } => {
            EffectSummary::new(EffectMask::NONE, EffectMask::THROW_OR_DEOPT)
        }
        Op::GuardShape { .. } | Op::GuardKind { .. } | Op::GuardDenseArray { .. } => {
            EffectSummary::new(EffectMask::SHAPE, EffectMask::THROW_OR_DEOPT)
        }
        Op::GuardArrayLen { .. } => {
            EffectSummary::new(EffectMask::ARRAY_LEN, EffectMask::THROW_OR_DEOPT)
        }
        Op::GuardRegExpLastIndexZero { .. } => {
            EffectSummary::new(EffectMask::OWN_PROP, EffectMask::THROW_OR_DEOPT)
        }
        Op::GuardProtoEpoch { .. } => {
            EffectSummary::new(EffectMask::PROTO, EffectMask::THROW_OR_DEOPT)
        }

        // ---- Coercible-Primitive-Aware Generic Operations ----
        Op::TruncToI32 { deopt, .. } => {
            if deopt.is_some() {
                EffectSummary::new(EffectMask::NONE, EffectMask::THROW_OR_DEOPT)
            } else {
                EffectSummary::PURE
            }
        }
        Op::GenericAdd {
            prims_only: true, ..
        } => EffectSummary::new(
            EffectMask::NONE,
            EffectMask::ALLOC.union(EffectMask::THROW_OR_DEOPT),
        ),
        Op::GenericLt {
            prims_only: true, ..
        }
        | Op::GenericLte {
            prims_only: true, ..
        }
        | Op::GenericGt {
            prims_only: true, ..
        }
        | Op::GenericGte {
            prims_only: true, ..
        } => EffectSummary::new(EffectMask::NONE, EffectMask::THROW_OR_DEOPT),
        Op::GenericEq { a, b } | Op::GenericNeq { a, b } => {
            // ECMA-262 §7.2.14: `x == null` / `x == undefined` NEVER invokes `ToPrimitive` or throws!
            if is_null_or_undefined(func, a)
                || is_null_or_undefined(func, b)
                || (is_known_coercible_prim(func, a, known_prims)
                    && is_known_coercible_prim(func, b, known_prims))
            {
                EffectSummary::PURE
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }
        Op::GenericAdd { a, b, .. } => {
            // Two coercible primitives (`<u TAG_OBJ`) NEVER throw or mutate any existing JS object!
            // (String concatenation may bump-allocate a fresh string -> `ALLOC` only.)
            if is_known_coercible_prim(func, a, known_prims)
                && is_known_coercible_prim(func, b, known_prims)
            {
                EffectSummary::new(EffectMask::NONE, EffectMask::ALLOC)
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }
        Op::ConcatStr { parts } => {
            let all_prims = func
                .value_list(parts)
                .iter()
                .all(|&v| is_known_coercible_prim(func, v, known_prims));
            if all_prims {
                EffectSummary::new(EffectMask::NONE, EffectMask::ALLOC)
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }
        Op::GenericSub { a, b }
        | Op::GenericMul { a, b }
        | Op::GenericDiv { a, b }
        | Op::GenericMod { a, b }
        | Op::GenericBitAnd { a, b }
        | Op::GenericBitOr { a, b }
        | Op::GenericBitXor { a, b }
        | Op::GenericShl { a, b }
        | Op::GenericShr { a, b }
        | Op::GenericUshr { a, b }
        | Op::GenericLt { a, b, .. }
        | Op::GenericLte { a, b, .. }
        | Op::GenericGt { a, b, .. }
        | Op::GenericGte { a, b, .. } => {
            if is_known_coercible_prim(func, a, known_prims)
                && is_known_coercible_prim(func, b, known_prims)
            {
                EffectSummary::PURE
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }
        Op::GenericNeg { val } | Op::GenericBitNot { val } | Op::GenericIncDec { val, .. } => {
            if is_known_coercible_prim(func, val, known_prims) {
                EffectSummary::PURE
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }

        // ---- Fine-Grained Heap Reads ----
        Op::LoadOwnInline { .. } | Op::LoadOwnOverflow { .. } => {
            EffectSummary::new(EffectMask::OWN_PROP, EffectMask::NONE)
        }
        Op::LoadProtoInline { .. } | Op::LoadProtoOverflow { .. } => {
            EffectSummary::new(EffectMask::PROTO.union(EffectMask::OWN_PROP), EffectMask::NONE)
        }
        Op::LoadArrayLen { .. } | Op::LoadLazyArrayLenVal { .. } => {
            EffectSummary::new(EffectMask::ARRAY_LEN, EffectMask::NONE)
        }
        Op::LoadLazyArrayLen { .. } => {
            EffectSummary::new(EffectMask::ARRAY_LEN, EffectMask::THROW_OR_DEOPT)
        }
        Op::LoadLength { .. } => {
            EffectSummary::new(EffectMask::ARRAY_LEN, EffectMask::THROW_OR_DEOPT)
        }
        Op::LoadArrayElem { .. } => {
            EffectSummary::new(EffectMask::ARRAY_ELEM, EffectMask::THROW_OR_DEOPT)
        }
        Op::LoadUpvalue { .. }
        | Op::LoadClosedUpvalue { .. }
        | Op::LoadCalleeUpvalue { .. } => EffectSummary::new(EffectMask::UPVALUE, EffectMask::NONE),
        Op::LoadGlobal { deopt, .. } if deopt.is_some() => {
            // Fast path reads `vm.global_slots_ptr[slot]` directly and deopts if uninitialized —
            // never invokes a `globalThis` getter or mutates any JS heap/shape!
            EffectSummary::new(EffectMask::GLOBAL, EffectMask::THROW_OR_DEOPT)
        }
        Op::LoadGlobal { .. } => {
            // Fallback global reads without a guard could hit a getter on `globalThis`, so
            // conservatively mark ARBITRARY.
            EffectSummary::new(
                EffectMask::GLOBAL,
                EffectMask::ARBITRARY.union(EffectMask::THROW_OR_DEOPT),
            )
        }

        // ---- Fine-Grained Heap Writes ----
        Op::StoreOwnInline { .. } | Op::StoreOwnOverflow { .. } => {
            EffectSummary::new(EffectMask::NONE, EffectMask::OWN_PROP)
        }
        Op::StoreArrayElem { .. } => EffectSummary::new(
            EffectMask::ARRAY_LEN,
            EffectMask::ARRAY_ELEM.union(EffectMask::THROW_OR_DEOPT),
        ),
        Op::ArrayPush { .. } => EffectSummary::new(
            EffectMask::ARRAY_LEN,
            EffectMask::ARRAY_LEN
                .union(EffectMask::ARRAY_ELEM)
                .union(EffectMask::ALLOC),
        ),
        Op::StoreUpvalue { .. } | Op::StoreCalleeUpvalue { .. } => {
            EffectSummary::new(EffectMask::NONE, EffectMask::UPVALUE)
        }

        // ---- Fresh Nursery Allocations (preserve ALL pre-existing shapes & heap slots!) ----
        Op::NewObject
        | Op::NewObjectLiteral { .. }
        | Op::NewEmptyArray
        | Op::NewArray { .. }
        | Op::EnsureArrayMaterialized { .. }
        | Op::CreateClosure { .. }
        | Op::NewRegExp { .. } => EffectSummary::new(EffectMask::NONE, EffectMask::ALLOC),

        // ---- Fast Natives ----
        Op::CallFastNative { .. } => {
            if proven_readonly_native {
                EffectSummary::new(EffectMask::OWN_PROP.union(EffectMask::ARRAY_ELEM), EffectMask::NONE)
            } else if proven_dense_array_push {
                EffectSummary::new(
                    EffectMask::ARRAY_LEN,
                    EffectMask::ARRAY_LEN
                        .union(EffectMask::ARRAY_ELEM)
                        .union(EffectMask::ALLOC),
                )
            } else {
                EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL)
            }
        }

        // ---- Safepoints & Terminators ----
        Op::GcSafepoint { .. } => EffectSummary::new(EffectMask::NONE, EffectMask::THROW_OR_DEOPT),
        Op::Jump { .. }
        | Op::Branch { .. }
        | Op::ShapeSwitch { .. }
        | Op::Return { .. }
        | Op::ReturnUndefined => EffectSummary::PURE,
        Op::ThrowJs { .. } | Op::Deopt { .. } => {
            EffectSummary::new(EffectMask::NONE, EffectMask::THROW_OR_DEOPT)
        }

        // Fresh unescaped `{}` property write guarded by `GuardProtoEpoch`: mutates ONLY own
        // properties/shape (never upvalues, globals, arrays, prototypes, or arbitrary JS!).
        Op::SetPropGeneric {
            fresh_plain: 2, ..
        } => EffectSummary::new(
            EffectMask::PROTO,
            EffectMask(
                EffectMask::OWN_PROP.0 | EffectMask::SHAPE.0 | EffectMask::THROW_OR_DEOPT.0,
            ),
        ),

        // ---- Arbitrary Generic / Call Operations ----
        Op::StoreGlobal { .. }
        | Op::GenericIn { .. }
        | Op::GenericInstanceof { .. }
        | Op::GetPropGeneric { .. }
        | Op::SetPropGeneric { .. }
        | Op::GetElemGeneric { .. }
        | Op::SetElemGeneric { .. }
        | Op::GetLengthGeneric { .. }
        | Op::ArraySpread { .. }
        | Op::ObjectSpread { .. }
        | Op::DefinePropGeneric { .. }
        | Op::CallJs { .. }
        | Op::CallSelf { .. }
        | Op::CallDirectChunk { .. }
        | Op::ConstructJs { .. } => EffectSummary::new(EffectMask::ALL_MUTABLE_HEAP, EffectMask::ALL),
    }
}

/// Union the write [`EffectMask`] of every instruction across `blocks` (e.g. a natural loop body).
///
/// Enables O(N) fine-grained LICM and loop Bounds-Check Elimination (`!writes.intersects(ARRAY_LEN)`
/// or `writes.preserves_shapes_and_proto()`) without losing precision when a loop writes own
/// properties (`StoreOwnInline`) or elements (`StoreArrayElem`) without altering array lengths or
/// object shapes!
pub fn region_write_mask(
    func: &TurboFunc,
    blocks: &[BlockId],
    known_prims: &FxHashSet<ValueId>,
    is_ro_native: impl Fn(Op) -> bool,
) -> EffectMask {
    let mut mask = EffectMask::NONE;
    for &bb in blocks {
        for &iid in &func.blocks[bb.idx()].insts {
            let op = func.insts[iid.idx()].op;
            let eff = op_effects(func, op, known_prims, is_ro_native(op), false);
            mask = mask.union(eff.writes);
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DeoptId, ValueRange};
    use kodra_vm::{TAG_BIGINT, TAG_INT, TAG_PRIM, TAG_STR, TAG_SYM};

    #[test]
    fn nan_boxing_coercible_prim_bound_exactly_partitions_six_primitives() {
        assert!(is_const_coercible_prim(0.0f64.to_bits()));
        assert!(is_const_coercible_prim((-3.14f64).to_bits()));
        assert!(is_const_coercible_prim(f64::INFINITY.to_bits()));
        assert!(is_const_coercible_prim(Value::from_int(42).bits()));
        assert!(is_const_coercible_prim(Value::from_int(-1).bits()));
        assert!(is_const_coercible_prim(TAG_INT));
        assert!(is_const_coercible_prim(TAG_PRIM));
        assert!(is_const_coercible_prim(Value::UNDEFINED.bits()));
        assert!(is_const_coercible_prim(Value::NULL.bits()));
        assert!(is_const_coercible_prim(Value::TRUE.bits()));
        assert!(is_const_coercible_prim(Value::FALSE.bits()));
        assert!(is_const_coercible_prim(TAG_STR | 7));

        // Objects, Symbols, BigInts, and the internal `Value::EMPTY` hole sentinel (`TAG_PRIM | 4`)
        // MUST return `false`!
        assert!(!is_const_coercible_prim(TAG_OBJ));
        assert!(!is_const_coercible_prim(Value::from_obj_id(1).bits()));
        assert!(!is_const_coercible_prim(TAG_SYM | 1));
        assert!(!is_const_coercible_prim(TAG_BIGINT | 1));
        assert!(!is_const_coercible_prim(Value::EMPTY.bits()));
    }

    #[test]
    fn generic_add_and_concat_over_known_prims_preserve_shapes_and_existing_heap() {
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, c_str) = f.push_inst(
            entry,
            Op::LoadConstStr {
                chunk_idx: 0,
                const_idx: 0,
            },
            2,
        );
        f.values[c_str.idx()].ty = ValueType::String;
        let (_, c_null) = f.push_inst(entry, Op::ConstTagged(Value::NULL.bits()), 3);

        let mut known_prims = FxHashSet::default();
        // Unknown `arg0`: `GenericAdd(c_str, arg0)` must stay conservative (`ARBITRARY`).
        let add_unknown = op_effects(
            &f,
            Op::GenericAdd {
                a: c_str,
                b: arg0,
                deopt: DeoptId::NONE,
                prims_only: false,
            },
            &known_prims,
            false,
            false,
        );
        assert!(!add_unknown.writes.preserves_shapes_and_proto());

        // `GenericEq(arg0, null)` is ALWAYS pure even for unknown `arg0`!
        let eq_null = op_effects(
            &f,
            Op::GenericEq { a: arg0, b: c_null },
            &known_prims,
            false,
            false,
        );
        assert_eq!(eq_null, EffectSummary::PURE);

        // ...unless it deopts on anything that could run user code.
        let add_prims_only = op_effects(
            &f,
            Op::GenericAdd {
                a: c_str,
                b: arg0,
                deopt: DeoptId(0),
                prims_only: true,
            },
            &known_prims,
            false,
            false,
        );
        assert!(add_prims_only.writes.preserves_all_existing_heap());

        // Once `arg0` is guarded `<u TAG_OBJ`, `GenericAdd(c_str, arg0)` & `ConcatStr` preserve ALL shapes!
        known_prims.insert(arg0);
        let add_prim = op_effects(
            &f,
            Op::GenericAdd {
                a: c_str,
                b: arg0,
                deopt: DeoptId::NONE,
                prims_only: false,
            },
            &known_prims,
            false,
            false,
        );
        assert!(add_prim.writes.preserves_shapes_and_proto());
        assert!(add_prim.writes.preserves_all_existing_heap());
        assert_eq!(add_prim.writes, EffectMask::ALLOC);

        let parts = f.push_value_list(&[c_str, arg0]);
        let concat_prim = op_effects(&f, Op::ConcatStr { parts }, &known_prims, false, false);
        assert!(concat_prim.writes.preserves_shapes_and_proto());

        // And `arg1` (not guarded!) still makes `ConcatStr([c_str, arg1])` conservative!
        let parts_bad = f.push_value_list(&[c_str, arg1]);
        let concat_bad = op_effects(&f, Op::ConcatStr { parts: parts_bad }, &known_prims, false, false);
        assert!(!concat_bad.writes.preserves_shapes_and_proto());
        let _ = ValueRange::EMPTY;
    }

    #[test]
    fn region_non_interference_between_own_props_arrays_and_shapes() {
        let f = TurboFunc::new(0, 0, 2);
        let prims = FxHashSet::default();
        let guard_shape = op_effects(
            &f,
            Op::GuardShape {
                obj_ptr: ValueId::INVALID,
                shape_id: 1,
                deopt: DeoptId::NONE,
            },
            &prims,
            false,
            false,
        );
        let load_len = op_effects(
            &f,
            Op::LoadArrayLen {
                obj_ptr: ValueId::INVALID,
            },
            &prims,
            false,
            false,
        );
        let load_own = op_effects(
            &f,
            Op::LoadOwnInline {
                obj_ptr: ValueId::INVALID,
                byte_off: 16,
            },
            &prims,
            false,
            false,
        );
        let store_own = op_effects(
            &f,
            Op::StoreOwnInline {
                obj_ptr: ValueId::INVALID,
                byte_off: 16,
                val: ValueId::INVALID,
                need_barrier: false,
            },
            &prims,
            false,
            false,
        );
        let arr_push = op_effects(
            &f,
            Op::ArrayPush {
                arr: ValueId::INVALID,
                val: ValueId::INVALID,
            },
            &prims,
            false,
            false,
        );

        // `StoreOwnInline` invalidates `LoadOwnInline`, NOT `GuardShape` or `LoadArrayLen`!
        assert!(load_own.invalidated_by(store_own));
        assert!(!guard_shape.invalidated_by(store_own));
        assert!(!load_len.invalidated_by(store_own));

        // `ArrayPush` invalidates `LoadArrayLen`, NOT `GuardShape` or `LoadOwnInline`!
        assert!(load_len.invalidated_by(arr_push));
        assert!(!guard_shape.invalidated_by(arr_push));
        assert!(!load_own.invalidated_by(arr_push));

        // Guarded `LoadGlobal { deopt.is_some() }` reads `GLOBAL` only (no getter call!), so it
        // preserves shapes/proto/heap AND is NOT invalidated by `StoreOwnInline` or `ArrayPush`!
        let load_global_fast = op_effects(
            &f,
            Op::LoadGlobal {
                atom: kodra_ast::Atom(1),
                deopt: DeoptId(0),
            },
            &prims,
            false,
            false,
        );
        assert_eq!(
            load_global_fast,
            EffectSummary::new(EffectMask::GLOBAL, EffectMask::THROW_OR_DEOPT)
        );
        assert!(load_global_fast.writes.preserves_shapes_and_proto());
        assert!(load_global_fast.writes.preserves_all_existing_heap());
        assert!(!load_global_fast.invalidated_by(store_own));
        assert!(!load_global_fast.invalidated_by(arr_push));

        // Unguarded `LoadGlobal { deopt: NONE }` remains conservative (`ARBITRARY`).
        let load_global_slow = op_effects(
            &f,
            Op::LoadGlobal {
                atom: kodra_ast::Atom(1),
                deopt: DeoptId::NONE,
            },
            &prims,
            false,
            false,
        );
        assert!(!load_global_slow.writes.preserves_shapes_and_proto());
    }
}

//! Flat CFG-based SSA Intermediate Representation (Turboshaft-inspired) for `kodra-turbo`.
//!
//! Design invariants:
//! - **Arena-indexed flat vectors** (`BlockId`, `ValueId`, `InstId`, `DeoptId`): zero per-node
//!   heap allocations, cache-local traversal, instant reset.
//! - **Explicit Block Parameters** (no loose Phi instructions): every edge carries exact
//!   `ValueRange` arguments matching the target block's `params`, making parallel-move
//!   resolution and Linear Scan register allocation clean and bug-free.
//! - **Explicit Native Representations (`Repr`)**: `Tagged` (NaN-boxed 64-bit), `Int32` (raw
//!   32-bit signed in GPR), `Float64` (raw IEEE-754 in XMM), `Bool` (0/1 in GPR), `ObjPtr`
//!   (validated `*mut JsObject` in GPR), and `Void`.
//! - **First-class Speculative Deoptimization (`DeoptId`)**: every speculative guard or checked
//!   arithmetic op references a compact bytecode-state snapshot (`resume_pc` + live bytecode
//!   register mappings) emitted strictly into the cold section with zero hot-path overhead.

use kodra_ast::Atom;

/// Basic block index inside [`TurboFunc::blocks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

impl BlockId {
    pub const ENTRY: Self = Self(0);
    pub const INVALID: Self = Self(u32::MAX);

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }
}

/// SSA value index inside [`TurboFunc::values`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

impl ValueId {
    pub const INVALID: Self = Self(u32::MAX);

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }
}

/// Instruction index inside [`TurboFunc::insts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstId(pub u32);

impl InstId {
    pub const INVALID: Self = Self(u32::MAX);

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }
}

/// Deopt snapshot index inside [`TurboFunc::deopts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeoptId(pub u32);

impl DeoptId {
    pub const NONE: Self = Self(u32::MAX);

    #[inline(always)]
    pub const fn idx(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.0 != u32::MAX
    }
}

/// Slice into [`TurboFunc::value_pool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ValueRange {
    pub start: u32,
    pub len: u16,
}

impl ValueRange {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Slice into [`TurboFunc::shape_cases`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ShapeCaseRange {
    pub start: u32,
    pub len: u16,
}

/// One arm of a first-class polymorphic [`Op::ShapeSwitch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeCase {
    pub shape_id: u32,
    pub target: BlockId,
    pub args: ValueRange,
}

/// Native machine representation of an SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Repr {
    /// Side-effect, guard, or terminator — produces no machine register.
    Void,
    /// Full 64-bit NaN-boxed JS `Value` in a general-purpose register.
    Tagged,
    /// Raw 32-bit signed integer (zero-extended in low 32 bits of a GPR).
    Int32,
    /// Raw 64-bit IEEE-754 double in an XMM register (`Xmm0..Xmm14`).
    Float64,
    /// Raw 0 / 1 boolean in a GPR.
    Bool,
    /// Validated `*mut JsObject` pointer (`objects_ptr + (oid << 6)`) in a GPR.
    ObjPtr,
}

impl Repr {
    #[inline(always)]
    pub const fn is_gpr(self) -> bool {
        matches!(self, Repr::Tagged | Repr::Int32 | Repr::Bool | Repr::ObjPtr)
    }

    #[inline(always)]
    pub const fn is_xmm(self) -> bool {
        matches!(self, Repr::Float64)
    }
}

/// Static knowledge / type lattice attached to an SSA value (propagated globally).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ValueType {
    #[default]
    Any,
    Int32,
    Number,
    Bool,
    Null,
    Undefined,
    String,
    Object,
    /// Proven exact `JsObject` shape ID (implies `Object` + `ObjKind::Plain` unless array).
    PlainShape(u32),
    /// Proven dense `ObjKind::Array`.
    DenseArray,
}

/// Integer comparison condition for `Op::CmpI32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntCc {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// Unsigned comparisons (used for bounds checks).
    Ult,
    Ule,
    Ugt,
    Uge,
}

/// IEEE-754 floating-point comparison condition for `Op::CmpF64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatCc {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Tag predicate for inline `typeof val === "<tag>"` / `!== "<tag>"` checks (`Op::IsTypeof`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeofTag {
    Undefined,
    Boolean,
    Number,
    String,
    BigInt,
    Symbol,
    Object,
    Function,
}

/// Pure bit-level `Number.is*` predicate (`Op::IsNumberPred`): zero C-ABI calls, zero register clobbers!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumPred {
    IsInteger,
    IsSafeInteger,
    IsNaN,
    IsFinite,
}

/// One scalar or nested-virtual-object reference inside a lazy deopt materialization plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeoptMatVal {
    /// Live SSA scalar value (kept alive by `for_each_use(iid, true)`, boxed in the cold stub).
    Ssa(ValueId),
    /// Reference to another virtual object `plan[idx]` in the SAME `DeoptState`
    /// (supports nested `{ value, issues: [] }` AND cyclic self-references via 2-phase materialization!).
    VirtualObj(u16),
}

/// Kind of virtual object/array lazily materialized ONLY inside the cold deopt stub.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VirtualDeoptKind {
    /// Plain empty object (`NewObject`).
    PlainObject,
    /// Object literal (`NewObjectLiteral`) with `chunk_idx`, `site_idx`, `shape_id`, and live field values.
    ObjectLiteral {
        chunk_idx: u32,
        site_idx: u32,
        shape_id: u32,
        fields: Vec<DeoptMatVal>,
    },
    /// Dense array (`NewEmptyArray` / `NewArray`) with live elements `0..len`.
    DenseArray { elems: Vec<DeoptMatVal> },
    /// Lazy empty array (`Value::EMPTY` sentinel on hot path, real `TAG_OBJ` dense array if
    /// mutated): materializes `[]` on deopt iff `src == Value::EMPTY`, else passes `src` as-is!
    LazyEmptyArray { src: DeoptMatVal },
}

/// One virtual object/array that was scalar-replaced on the hot path and is materialized
/// lazily ONLY if its `DeoptState` actually fires at runtime (`0` bytes on the hot path!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualDeoptObj {
    pub kind: VirtualDeoptKind,
    /// All bytecode vregs in this `DeoptState` that must receive this materialized object
    /// (preserves exact JS pointer identity `===` when multiple vregs alias the same object!).
    pub target_vregs: Vec<u16>,
    /// True if `this_val` of this `DeoptState` also receives this materialized object.
    pub is_this: bool,
}

/// Snapshot of live JS bytecode state needed to resume cleanly in `Vm::resume_from_jit_deopt`.
#[derive(Clone, Debug)]
pub struct DeoptState {
    /// Bytecode PC in the root chunk where `exec_loop` resumes.
    pub resume_pc: u32,
    /// Current `this` SSA value (always re-boxed to `Tagged` on deopt).
    pub this_val: ValueId,
    /// `(bytecode_vreg, ssa_value)` pairs for every live root register at `resume_pc`.
    pub vregs: Vec<(u16, ValueId)>,
}

/// Metadata for an SSA value in [`TurboFunc::values`].
#[derive(Clone, Copy, Debug)]
pub struct ValueInfo {
    pub repr: Repr,
    pub ty: ValueType,
    /// Defining instruction (or `InstId::INVALID` for `BlockParam`s).
    pub def_inst: InstId,
    /// Defining block.
    pub def_block: BlockId,
    /// If defined as a block parameter, its parameter index; else `u16::MAX`.
    pub param_index: u16,
}

/// Instruction flags / effect classification used by GVN, LICM, and DCE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideEffect {
    /// Pure value computation — freely eliminable by DCE, movable by LICM, deduped by GVN.
    Pure,
    /// Speculative guard — may deopt (cannot be removed if not dominated by an identical guard,
    /// CAN be hoisted by LICM if operands are loop-invariant and guard executes unconditionally
    /// or is proven safe, CAN be deduped by GVN!).
    Guard,
    /// Reads mutable JS heap memory (properties, array elements, globals, upvalues).
    /// Invalidated by `Write` or `Call`; dedupable by GVN between writes!
    ReadHeap,
    /// Writes mutable JS heap memory without invoking arbitrary JS (e.g. `StoreOwnInline`,
    /// `StoreArrayElem`, `ArrayPush`). Preserves non-transitioning object shapes!
    WriteHeap,
    /// Arbitrary JS execution / allocation / control transfer / terminator.
    CallOrControl,
}

/// Single flat SSA instruction.
#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub op: Op,
    /// Result `ValueId` (`ValueId::INVALID` iff `repr == Repr::Void`).
    pub result: ValueId,
    /// Originating bytecode PC (for diagnostics & profiling).
    pub bytecode_pc: u32,
}

/// CFG-SSA operation set for `kodra-turbo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    // ---- Constants & Frame Inputs ----
    ConstTagged(u64),
    ConstI32(i32),
    /// IEEE-754 `f64::to_bits()`.
    ConstF64(u64),
    ConstBool(bool),
    /// Load formal argument `index` (`args_ptr[index]` if `index < argc`, else `undefined`).
    LoadArg { index: u16 },
    /// Load root `this_bits`.
    LoadThis,
    /// GC-safe constant pool load of a string (`ValueType::String`) or BigInt
    /// (`jit_load_const(vm, chunk_idx, const_idx)`).
    LoadConstStr { chunk_idx: u32, const_idx: u32 },
    /// Load VM global variable by `Atom` (`deopt.is_some()` => 5-insn inline `global_slots_ptr`
    /// fast path with `SideEffect::ReadHeap` and zero C-ABI calls; `DeoptId::NONE` => full `jit_get_global`).
    LoadGlobal { atom: Atom, deopt: DeoptId },
    /// `mode`: `0` = `DefineGlobal`, `1` = `DefineGlobal` hoist (`flags == 1`),
    /// `2` = `SetGlobal` (sloppy), `3` = `SetGlobal` (strict).
    StoreGlobal { atom: Atom, val: ValueId, mode: u8 },
    /// Load closure upvalue by upvalue index in current closure.
    LoadUpvalue { index: u16 },
    StoreUpvalue { index: u16, val: ValueId },
    /// Direct load from permanent closed upvalue ID (`vm.upvalues_ptr[uv_id]`).
    LoadClosedUpvalue { uv_id: u32 },
    /// Load upvalue `index` from a specific inlined callee closure (`closure_ptr: ObjPtr`).
    LoadCalleeUpvalue { closure_ptr: ValueId, index: u16 },
    /// Store upvalue `index` into a specific inlined callee closure (`closure_ptr: ObjPtr`).
    StoreCalleeUpvalue { closure_ptr: ValueId, index: u16, val: ValueId },

    // ---- Conversions, Boxing & Speculative Guards ----
    /// Deopts unless `val` is `TAG_INT`; returns raw `Int32`.
    GuardI32 { val: ValueId, deopt: DeoptId },
    /// Deopts unless `val` is `f64` or `TAG_INT`; returns raw `Float64`.
    GuardNumberAsF64 { val: ValueId, deopt: DeoptId },
    /// Deopts unless `val` is `TAG_OBJ`; returns raw `*mut JsObject` (`ObjPtr`).
    GuardObjPtr { val: ValueId, deopt: DeoptId },
    /// Deopts unless `val` is `TAG_STR` (primitive JS string).
    GuardStr { val: ValueId, deopt: DeoptId },
    /// Deopts unless `obj_val` is a live `ObjKind::RegExp` with `last_index == 0`
    /// (turns `re.lastIndex = 0` on non-global/non-sticky RegExps into a pure zero-side-effect guard!).
    GuardRegExpLastIndexZero { obj_val: ValueId, deopt: DeoptId },
    /// Deopts unless `*(u32*)obj_ptr == shape_id` and `(flags & FLAG_GC_FREE) == 0`.
    GuardShape { obj_ptr: ValueId, shape_id: u32, deopt: DeoptId },
    /// Deopts unless `obj_ptr.kind == kind`.
    GuardKind { obj_ptr: ValueId, kind: u8, deopt: DeoptId },
    /// Deopts unless `obj_ptr` is a dense `ObjKind::Array`.
    GuardDenseArray { obj_ptr: ValueId, deopt: DeoptId },
    /// Deopts unless dense array `obj_ptr` has exact length `expected_len`.
    GuardArrayLen { obj_ptr: ValueId, expected_len: u32, deopt: DeoptId },
    /// Deopts unless `vm.proto_epoch == expected`.
    GuardProtoEpoch { expected: u64, deopt: DeoptId },
    /// Deopts unless `val == expected` (exact 64-bit NaN-boxed identity, e.g. callee/global).
    GuardExactBits { val: ValueId, expected: u64, deopt: DeoptId },
    /// Deopts unless `obj_ptr` is `ObjKind::Closure` with `chunk_idx == expected_chunk`.
    GuardClosureChunk { obj_ptr: ValueId, chunk_idx: u32, deopt: DeoptId },
    /// Pure JS `ToBoolean(val)` -> `Repr::Bool` (never deopts).
    ToBool { val: ValueId },
    /// Sign-convert raw `Int32` -> raw `Float64` (`cvtsi2sd`).
    I32ToF64 { val: ValueId },
    /// Zero-extend raw `Int32` (as unsigned `u32`) -> raw `Float64` (`mov r32 + cvtsi2sd r64`).
    U32ToF64 { val: ValueId },
    /// Truncate raw `Float64` -> raw `Int32` (JS `ToInt32`).
    F64ToI32 { val: ValueId },
    /// Exact JS `ToInt32(val)` for primitives (2 instructions for `Int32`, 4 SSE2 instructions for
    /// in-range `Float64`, cold `jit_to_i32` for out-of-range `f64`, strings, bools and nullish).
    /// Deopts on objects, symbols and BigInts; `DeoptId::NONE` => `val` is a proven primitive.
    TruncToI32 { val: ValueId, deopt: DeoptId },
    /// Deopts on objects, symbols and BigInts (`val >= TAG_OBJ`): past it, coercing `val` cannot
    /// run user code or throw.
    GuardCoerciblePrim { val: ValueId, deopt: DeoptId },
    /// Box raw `Int32` -> `TAG_INT` `Tagged`.
    BoxI32 { val: ValueId },
    /// Box raw `Float64` -> canonical IEEE-754 `Tagged`.
    BoxF64 { val: ValueId },
    /// Box raw `Bool` -> `TAG_PRIM | (2 + b)` `Tagged`.
    BoxBool { val: ValueId },
    /// Convert validated `ObjPtr` back to `TAG_OBJ | ((ptr - R12) >> 6)` `Tagged`.
    BoxObjPtr { obj_ptr: ValueId },

    // ---- Unboxed Int32 ALU (GPR, 1-2 x86-64 instructions) ----
    AddI32Checked { a: ValueId, b: ValueId, deopt: DeoptId },
    SubI32Checked { a: ValueId, b: ValueId, deopt: DeoptId },
    MulI32Checked { a: ValueId, b: ValueId, deopt: DeoptId },
    /// Signed 32-bit remainder (`a % b`); deopts on `b == 0`, `a == i32::MIN && b == -1`, or `-0` (`a < 0 && rem == 0`).
    ModI32Checked { a: ValueId, b: ValueId, deopt: DeoptId },
    NegI32Checked { val: ValueId, deopt: DeoptId },
    AddI32Wrap { a: ValueId, b: ValueId },
    SubI32Wrap { a: ValueId, b: ValueId },
    MulI32Wrap { a: ValueId, b: ValueId },
    BitAndI32 { a: ValueId, b: ValueId },
    BitOrI32 { a: ValueId, b: ValueId },
    BitXorI32 { a: ValueId, b: ValueId },
    ShlI32 { a: ValueId, b: ValueId },
    ShrI32 { a: ValueId, b: ValueId },
    UshrI32Checked { a: ValueId, b: ValueId, deopt: DeoptId },
    /// Total zero-deopt unsigned 32-bit right shift (`(a as u32) >> (b & 31)`), boxed directly as
    /// `TAG_INT` when `< 2^31` or canonical `f64` when `>= 2^31` (never deopts!).
    UshrI32ToVal { a: ValueId, b: ValueId },
    BitNotI32 { val: ValueId },
    CmpI32 { cc: IntCc, a: ValueId, b: ValueId },
    /// Zero-deopt, zero-C-ABI exact JS strict equality (`val === imm` or `!==` when `invert`)
    /// against an `i32` constant (handles ints, prims, strings, objects, and f64 via inline SSE2!).
    StrictEqConstI32 { val: ValueId, imm: i32, invert: bool },

    // ---- Unboxed Float64 ALU (XMM, 1 SSE2/SSE4.1 instruction) ----
    AddF64 { a: ValueId, b: ValueId },
    SubF64 { a: ValueId, b: ValueId },
    MulF64 { a: ValueId, b: ValueId },
    DivF64 { a: ValueId, b: ValueId },
    NegF64 { val: ValueId },
    SqrtF64 { val: ValueId },
    FloorF64 { val: ValueId },
    CeilF64 { val: ValueId },
    TruncF64 { val: ValueId },
    AbsF64 { val: ValueId },
    CmpF64 { cc: FloatCc, a: ValueId, b: ValueId },

    // ---- Generic Tagged JS Operations (Fast Inline + Cold C-ABI Helper) ----
    // `prims_only` (requires `deopt`): deopt on objects, symbols and BigInts instead of running
    // `valueOf`/`toString`, so the instruction has no side effect.
    GenericAdd { a: ValueId, b: ValueId, deopt: DeoptId, prims_only: bool },
    GenericSub { a: ValueId, b: ValueId },
    GenericMul { a: ValueId, b: ValueId },
    GenericDiv { a: ValueId, b: ValueId },
    GenericMod { a: ValueId, b: ValueId },
    GenericNeg { val: ValueId },
    GenericNot { val: ValueId },
    GenericTypeof { val: ValueId },
    /// Inline `typeof val === "<tag>"` (or `!==` when `negate == true`) -> `Repr::Bool`.
    IsTypeof { val: ValueId, tag: TypeofTag, negate: bool },
    /// Pure inline `Number.isInteger`/`isSafeInteger`/`isNaN`/`isFinite` -> `Repr::Bool`.
    IsNumberPred { val: ValueId, pred: NumPred },
    GenericBitAnd { a: ValueId, b: ValueId },
    GenericBitOr { a: ValueId, b: ValueId },
    GenericBitXor { a: ValueId, b: ValueId },
    GenericShl { a: ValueId, b: ValueId },
    GenericShr { a: ValueId, b: ValueId },
    GenericUshr { a: ValueId, b: ValueId },
    GenericBitNot { val: ValueId },
    /// `++val` / `--val` (`delta` = 1 / -1) or `ToNumeric(val)`, the result of a postfix update
    /// (`delta` = 0). BigInts stay BigInts and strings become numbers.
    GenericIncDec { val: ValueId, delta: i32 },
    GenericEq { a: ValueId, b: ValueId },
    GenericNeq { a: ValueId, b: ValueId },
    GenericStrictEq { a: ValueId, b: ValueId, deopt: DeoptId },
    GenericStrictNeq { a: ValueId, b: ValueId, deopt: DeoptId },
    GenericLt { a: ValueId, b: ValueId, deopt: DeoptId, prims_only: bool },
    GenericLte { a: ValueId, b: ValueId, deopt: DeoptId, prims_only: bool },
    GenericGt { a: ValueId, b: ValueId, deopt: DeoptId, prims_only: bool },
    GenericGte { a: ValueId, b: ValueId, deopt: DeoptId, prims_only: bool },
    GenericIn { key: ValueId, obj: ValueId },
    GenericInstanceof { lhs: ValueId, rhs: ValueId },

    // ---- Direct Object, Array & String Memory Access ----
    /// 1-instruction direct read `*(u64*)(obj_ptr + byte_off)` (`byte_off = 16 + slot*8`).
    LoadOwnInline { obj_ptr: ValueId, byte_off: i32 },
    /// Direct write `*(u64*)(obj_ptr + byte_off) = val` (+ optional L1 dirty-card write barrier).
    StoreOwnInline { obj_ptr: ValueId, byte_off: i32, val: ValueId, need_barrier: bool },
    /// Direct overflow slot read `overflow_slots[obj.overflow][ov_idx]`.
    LoadOwnOverflow { obj_ptr: ValueId, ov_idx: u32 },
    /// Direct overflow slot write (+ optional L1 dirty-card write barrier).
    StoreOwnOverflow { obj_ptr: ValueId, ov_idx: u32, val: ValueId, need_barrier: bool },
    /// Direct prototype inline slot read (guarded by `GuardProtoEpoch`).
    LoadProtoInline { proto_oid: u32, byte_off: i32 },
    /// Direct prototype overflow slot read (guarded by `GuardProtoEpoch`).
    LoadProtoOverflow { proto_oid: u32, ov_idx: u32 },
    /// Load dense array `.length` (`array_headers[obj.extra].len`) -> `Int32`.
    LoadArrayLen { obj_ptr: ValueId },
    /// Load `.length` of a lazy empty array (`Value::EMPTY => 0`, else dense array length) -> `Int32`;
    /// deopts if `vm.has_sparse_arrays != 0` or `len > i32::MAX`.
    LoadLazyArrayLen { val: ValueId, deopt: DeoptId },
    /// Load `.length` of a lazy empty array as a tagged `Value` (`Value::EMPTY => TAG_INT|0`,
    /// dense => `TAG_INT|len`, cold sparse/`> i32::MAX` => `jit_get_length`).
    LoadLazyArrayLenVal { val: ValueId },
    /// Ensure a lazy empty array is materialized (`Value::EMPTY` allocates `[]`, else returns `val`).
    EnsureArrayMaterialized { val: ValueId },
    /// Bounds-checked dense array read `elems[idx]`; deopts on OOB or hole (`EMPTY`).
    LoadArrayElem { obj_ptr: ValueId, idx: ValueId, deopt: DeoptId },
    /// Bounds-checked dense array write `elems[idx] = val`; deopts on OOB.
    StoreArrayElem { obj_ptr: ValueId, idx: ValueId, val: ValueId, deopt: DeoptId },
    /// Fast polymorphic/generic property lookup via C-ABI / IC.
    GetPropGeneric { obj: ValueId, atom: Atom, chunk_idx: u32, ic_idx: u16 },
    /// Fast polymorphic/generic property store via C-ABI / IC.
    /// `fresh_plain`: `0` = arbitrary, `1` = `Object.prototype` proven clean for `atom` (candidate
    /// awaiting SSA BlockParam collapse), `2` = proven unescaped fresh `Op::NewObject` write!
    SetPropGeneric {
        obj: ValueId,
        val: ValueId,
        atom: Atom,
        chunk_idx: u32,
        ic_idx: u16,
        fresh_plain: u8,
    },
    /// Generic element read `obj[key]`.
    GetElemGeneric { obj: ValueId, key: ValueId, deopt: DeoptId },
    /// Generic element write `obj[key] = val`.
    SetElemGeneric { obj: ValueId, key: ValueId, val: ValueId },
    /// Generic `.length` read.
    GetLengthGeneric { obj: ValueId },
    /// `.length` of a dense array or a string -> `Int32`; deopts on anything else (never runs a getter).
    LoadLength { obj: ValueId, deopt: DeoptId },
    /// Pure `str.charCodeAt(idx)` on a proven `TAG_STR` (`str_val`) and raw `Int32` (`idx`).
    /// Inline ASCII SWAR/byte fast path (0 spills, 0 calls); cold C-ABI for non-ASCII; OOB -> `NaN`.
    StrCharCodeAt { str_val: ValueId, idx: ValueId },

    // ---- Allocations (Immix Bump Nursery + PEA Candidates) ----
    /// Inline bump-pointer plain object literal with pre-resolved `shape_id` and `fields` (`<= 6` inline slots).
    NewObjectLiteral { shape_id: u32, chunk_idx: u32, site_idx: u16, fields: ValueRange },
    /// Empty plain object `{}` via bump nursery.
    NewObject,
    /// Copy-on-Write empty array `[]` via bump nursery.
    NewEmptyArray,
    /// Array literal `[e0, e1, ...]`.
    NewArray { elems: ValueRange },
    /// `arr.push(val)` fast path.
    ArrayPush { arr: ValueId, val: ValueId },
    /// `arr.push(...src)` (used in `[a, ...b]` array literals, e.g. Zod error paths!).
    ArraySpread { arr: ValueId, src: ValueId },
    /// `{ ...src }` copy own enumerable properties of `src` onto `dst`.
    ObjectSpread { dst: ValueId, src: ValueId },
    /// `{ k: val, ... }` define own enumerable data property `atom` on `obj` (`BcOp::DefineProp` `flags == 0`).
    DefinePropGeneric { obj: ValueId, val: ValueId, atom: Atom },
    /// Throws TypeError if `val` is `null` or `undefined` (4 instructions inline, cold throw).
    RequireObjectCoercible { val: ValueId },
    /// String/template concatenation `ConcatStr(parts...)`.
    ConcatStr { parts: ValueRange },
    /// Closure allocation for `target_chunk` (supports 0-upvalue and parent-upvalue closures!).
    CreateClosure { target_chunk: u32 },
    /// Regular-expression literal: a new object with its own `lastIndex` every time it runs.
    NewRegExp { chunk_idx: u32, const_idx: u32 },

    // ---- Calls & Safepoints ----
    /// General JS call (uses inline direct JIT->JIT dispatch + cold `jit_call_at`).
    CallJs {
        callee: ValueId,
        this_val: ValueId,
        args: ValueRange,
        is_method: bool,
        deopt: DeoptId,
        call_dst: u16,
    },
    /// Fast direct self-recursion call when `callee == TAG_OBJ | vm.jit_closure_obj` (skips
    /// `call_js_stub`, `TurboCallIc`, `ClosureHeader`, and `jit_closure_*` save/restore!).
    CallSelf {
        callee: ValueId,
        this_val: ValueId,
        args: ValueRange,
        deopt: DeoptId,
        call_dst: u16,
    },
    /// Direct call to known `chunk_idx` (uses direct register/JitFn dispatch).
    CallDirectChunk {
        chunk_idx: u32,
        callee_bits: u64,
        this_val: ValueId,
        args: ValueRange,
        deopt: DeoptId,
        call_dst: u16,
    },
    /// Zero-deopt guarded direct call to a `jit_fastpaths` builtin (`charCodeAt`, `slice`,
    /// `Array.push`, `RegExp.test/exec`, `Map.get/has/set`, `Set.has/add`, `Object.keys`, etc.).
    /// Falls back cleanly to cold `jit_call` if `callee != TAG_OBJ | expected_oid` or fastpath returns `EMPTY`.
    CallFastNative {
        callee: ValueId,
        expected_oid: u32,
        this_val: ValueId,
        args: ValueRange,
        /// 0 = (vm, this), 1 = (vm, this, a0), 2 = (vm, this, a0, a1),
        /// 3 = (vm, a0) [static], 4 = (vm, this, a0, EMPTY) [1-arg slice/indexOf/startsWith].
        fast_kind: u8,
        fn_addr: usize,
    },
    /// `new callee(...args)`.
    ConstructJs { callee: ValueId, args: ValueRange },
    /// Loop backedge interrupt / GC safepoint check (2 instructions hot, cold deopt on interrupt/GC).
    GcSafepoint { deopt: DeoptId },

    // ---- Block Terminators (always the last instruction of a Block) ----
    Jump { target: BlockId, args: ValueRange },
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        then_args: ValueRange,
        else_bb: BlockId,
        else_args: ValueRange,
    },
    /// First-class polymorphic shape switch: loads `*(u32*)obj_ptr` ONCE and dispatches to
    /// specialized shape arms (or `default_bb` on miss).
    ShapeSwitch {
        obj_ptr: ValueId,
        cases: ShapeCaseRange,
        default_bb: BlockId,
        default_args: ValueRange,
    },
    Return { val: ValueId },
    ReturnUndefined,
    /// Direct JS throw via `jit_throw` (used when throwing after side effects in an inlined callee).
    ThrowJs { val: ValueId },
    /// Unconditional cold deopt terminator (e.g. default arm of speculative switch).
    Deopt { deopt: DeoptId },
}

impl Op {
    /// Result representation produced by this instruction (`Repr::Void` if none).
    #[inline]
    pub const fn result_repr(&self) -> Repr {
        match *self {
            Op::ConstTagged(_)
            | Op::LoadArg { .. }
            | Op::LoadThis
            | Op::LoadConstStr { .. }
            | Op::LoadGlobal { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadClosedUpvalue { .. }
            | Op::LoadCalleeUpvalue { .. }
            | Op::BoxI32 { .. }
            | Op::BoxF64 { .. }
            | Op::BoxBool { .. }
            | Op::BoxObjPtr { .. }
            | Op::GenericAdd { .. }
            | Op::GenericSub { .. }
            | Op::GenericMul { .. }
            | Op::GenericDiv { .. }
            | Op::GenericMod { .. }
            | Op::GenericNeg { .. }
            | Op::GenericNot { .. }
            | Op::GenericTypeof { .. }
            | Op::GenericBitAnd { .. }
            | Op::GenericBitOr { .. }
            | Op::GenericBitXor { .. }
            | Op::GenericShl { .. }
            | Op::GenericShr { .. }
            | Op::GenericUshr { .. }
            | Op::GenericBitNot { .. }
            | Op::GenericIncDec { .. }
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
            | Op::LoadOwnInline { .. }
            | Op::LoadOwnOverflow { .. }
            | Op::LoadProtoInline { .. }
            | Op::LoadProtoOverflow { .. }
            | Op::LoadArrayElem { .. }
            | Op::GetPropGeneric { .. }
            | Op::GetElemGeneric { .. }
            | Op::GetLengthGeneric { .. }
            | Op::LoadLazyArrayLenVal { .. }
            | Op::StrCharCodeAt { .. }
            | Op::NewObjectLiteral { .. }
            | Op::NewObject
            | Op::NewEmptyArray
            | Op::NewArray { .. }
            | Op::EnsureArrayMaterialized { .. }
            | Op::ConcatStr { .. }
            | Op::CreateClosure { .. }
            | Op::NewRegExp { .. }
            | Op::CallJs { .. }
            | Op::CallSelf { .. }
            | Op::CallDirectChunk { .. }
            | Op::CallFastNative { .. }
            | Op::ConstructJs { .. }
            | Op::UshrI32ToVal { .. } => Repr::Tagged,

            Op::ConstI32(_)
            | Op::GuardI32 { .. }
            | Op::F64ToI32 { .. }
            | Op::TruncToI32 { .. }
            | Op::AddI32Checked { .. }
            | Op::SubI32Checked { .. }
            | Op::MulI32Checked { .. }
            | Op::ModI32Checked { .. }
            | Op::NegI32Checked { .. }
            | Op::AddI32Wrap { .. }
            | Op::SubI32Wrap { .. }
            | Op::MulI32Wrap { .. }
            | Op::BitAndI32 { .. }
            | Op::BitOrI32 { .. }
            | Op::BitXorI32 { .. }
            | Op::ShlI32 { .. }
            | Op::ShrI32 { .. }
            | Op::UshrI32Checked { .. }
            | Op::BitNotI32 { .. }
            | Op::LoadArrayLen { .. }
            | Op::LoadLazyArrayLen { .. }
            | Op::LoadLength { .. } => Repr::Int32,

            Op::ConstF64(_)
            | Op::GuardNumberAsF64 { .. }
            | Op::I32ToF64 { .. }
            | Op::U32ToF64 { .. }
            | Op::AddF64 { .. }
            | Op::SubF64 { .. }
            | Op::MulF64 { .. }
            | Op::DivF64 { .. }
            | Op::NegF64 { .. }
            | Op::SqrtF64 { .. }
            | Op::FloorF64 { .. }
            | Op::CeilF64 { .. }
            | Op::TruncF64 { .. }
            | Op::AbsF64 { .. } => Repr::Float64,

            Op::ConstBool(_)
            | Op::ToBool { .. }
            | Op::CmpI32 { .. }
            | Op::StrictEqConstI32 { .. }
            | Op::IsTypeof { .. }
            | Op::IsNumberPred { .. }
            | Op::CmpF64 { .. } => Repr::Bool,

            Op::GuardObjPtr { .. } => Repr::ObjPtr,

            Op::StoreGlobal { .. }
            | Op::StoreUpvalue { .. }
            | Op::StoreCalleeUpvalue { .. }
            | Op::GuardStr { .. }
            | Op::GuardRegExpLastIndexZero { .. }
            | Op::GuardShape { .. }
            | Op::GuardKind { .. }
            | Op::GuardDenseArray { .. }
            | Op::GuardArrayLen { .. }
            | Op::GuardProtoEpoch { .. }
            | Op::GuardExactBits { .. }
            | Op::GuardClosureChunk { .. }
            | Op::GuardCoerciblePrim { .. }
            | Op::StoreOwnInline { .. }
            | Op::StoreOwnOverflow { .. }
            | Op::StoreArrayElem { .. }
            | Op::SetPropGeneric { .. }
            | Op::SetElemGeneric { .. }
            | Op::ArrayPush { .. }
            | Op::ArraySpread { .. }
            | Op::ObjectSpread { .. }
            | Op::DefinePropGeneric { .. }
            | Op::RequireObjectCoercible { .. }
            | Op::GcSafepoint { .. }
            | Op::Jump { .. }
            | Op::Branch { .. }
            | Op::ShapeSwitch { .. }
            | Op::Return { .. }
            | Op::ReturnUndefined
            | Op::ThrowJs { .. }
            | Op::Deopt { .. } => Repr::Void,
        }
    }

    #[inline]
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Op::Jump { .. }
                | Op::Branch { .. }
                | Op::ShapeSwitch { .. }
                | Op::Return { .. }
                | Op::ReturnUndefined
                | Op::ThrowJs { .. }
                | Op::Deopt { .. }
        )
    }

    /// Coarse effect classification for GVN, LICM, and DCE.
    #[inline]
    pub const fn side_effect(&self) -> SideEffect {
        match *self {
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
            | Op::UshrI32ToVal { .. } => SideEffect::Pure,

            Op::GuardI32 { .. }
            | Op::GuardNumberAsF64 { .. }
            | Op::GuardObjPtr { .. }
            | Op::GuardStr { .. }
            | Op::GuardRegExpLastIndexZero { .. }
            | Op::GuardShape { .. }
            | Op::GuardKind { .. }
            | Op::GuardDenseArray { .. }
            | Op::GuardArrayLen { .. }
            | Op::GuardProtoEpoch { .. }
            | Op::GuardExactBits { .. }
            | Op::GuardClosureChunk { .. }
            | Op::GuardCoerciblePrim { .. }
            | Op::LoadLength { .. }
            | Op::GenericAdd { prims_only: true, .. }
            | Op::GenericLt { prims_only: true, .. }
            | Op::GenericLte { prims_only: true, .. }
            | Op::GenericGt { prims_only: true, .. }
            | Op::GenericGte { prims_only: true, .. }
            | Op::AddI32Checked { .. }
            | Op::SubI32Checked { .. }
            | Op::MulI32Checked { .. }
            | Op::ModI32Checked { .. }
            | Op::NegI32Checked { .. }
            | Op::UshrI32Checked { .. } => SideEffect::Guard,

            Op::TruncToI32 { deopt, .. } => {
                if deopt.is_some() {
                    SideEffect::Guard
                } else {
                    SideEffect::Pure
                }
            }

            Op::LoadOwnInline { .. }
            | Op::LoadOwnOverflow { .. }
            | Op::LoadProtoInline { .. }
            | Op::LoadProtoOverflow { .. }
            | Op::LoadArrayLen { .. }
            | Op::LoadLazyArrayLen { .. }
            | Op::LoadLazyArrayLenVal { .. }
            | Op::LoadArrayElem { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadClosedUpvalue { .. }
            | Op::LoadCalleeUpvalue { .. }
            | Op::StrCharCodeAt { .. } => SideEffect::ReadHeap,

            Op::LoadGlobal { deopt, .. } if deopt.is_some() => SideEffect::ReadHeap,

            Op::StoreOwnInline { .. }
            | Op::StoreOwnOverflow { .. }
            | Op::StoreArrayElem { .. }
            | Op::StoreUpvalue { .. }
            | Op::StoreCalleeUpvalue { .. }
            | Op::ArrayPush { .. } => SideEffect::WriteHeap,

            _ => SideEffect::CallOrControl,
        }
    }

    /// Returns `true` if this instruction may invoke a C-ABI helper or JS callee (clobbers
    /// caller-saved GPRs and XMMs in register allocation).
    #[inline]
    pub const fn clobbers_caller_saved(&self) -> bool {
        matches!(
            self,
            Op::StoreGlobal { .. }
                | Op::GenericAdd { .. }
                | Op::GenericSub { .. }
                | Op::GenericMul { .. }
                | Op::GenericDiv { .. }
                | Op::GenericMod { .. }
                | Op::GenericNeg { .. }
                | Op::GenericBitAnd { .. }
                | Op::GenericBitOr { .. }
                | Op::GenericBitXor { .. }
                | Op::GenericShl { .. }
                | Op::GenericShr { .. }
                | Op::GenericUshr { .. }
                | Op::GenericBitNot { .. }
                | Op::GenericIncDec { .. }
                | Op::GenericEq { .. }
                | Op::GenericNeq { .. }
                | Op::GenericIn { .. }
                | Op::SetElemGeneric { .. }
                | Op::NewArray { .. }
                | Op::ArrayPush { .. }
                | Op::ArraySpread { .. }
                | Op::ObjectSpread { .. }
                | Op::DefinePropGeneric { .. }
                | Op::ConcatStr { .. }
                | Op::CreateClosure { .. }
                | Op::NewRegExp { .. }
                | Op::CallJs { .. }
                | Op::CallSelf { .. }
                | Op::CallDirectChunk { .. }
                | Op::CallFastNative { .. }
                | Op::ConstructJs { .. }
        ) || matches!(self, Op::LoadGlobal { deopt, .. } if !deopt.is_some())
    }

    /// Optional `DeoptId` attached to this instruction.
    #[inline]
    pub const fn deopt_id(&self) -> DeoptId {
        match *self {
            Op::GuardI32 { deopt, .. }
            | Op::GuardNumberAsF64 { deopt, .. }
            | Op::GuardObjPtr { deopt, .. }
            | Op::GuardStr { deopt, .. }
            | Op::GuardRegExpLastIndexZero { deopt, .. }
            | Op::GuardShape { deopt, .. }
            | Op::GuardKind { deopt, .. }
            | Op::GuardDenseArray { deopt, .. }
            | Op::GuardArrayLen { deopt, .. }
            | Op::GuardProtoEpoch { deopt, .. }
            | Op::GuardExactBits { deopt, .. }
            | Op::GuardClosureChunk { deopt, .. }
            | Op::GuardCoerciblePrim { deopt, .. }
            | Op::TruncToI32 { deopt, .. }
            | Op::LoadLength { deopt, .. }
            | Op::LoadLazyArrayLen { deopt, .. }
            | Op::AddI32Checked { deopt, .. }
            | Op::SubI32Checked { deopt, .. }
            | Op::MulI32Checked { deopt, .. }
            | Op::ModI32Checked { deopt, .. }
            | Op::NegI32Checked { deopt, .. }
            | Op::UshrI32Checked { deopt, .. }
            | Op::LoadArrayElem { deopt, .. }
            | Op::StoreArrayElem { deopt, .. }
            | Op::GenericAdd { deopt, .. }
            | Op::GenericStrictEq { deopt, .. }
            | Op::GenericStrictNeq { deopt, .. }
            | Op::GenericLt { deopt, .. }
            | Op::GenericLte { deopt, .. }
            | Op::GenericGt { deopt, .. }
            | Op::GenericGte { deopt, .. }
            | Op::GetElemGeneric { deopt, .. }
            | Op::LoadGlobal { deopt, .. }
            | Op::CallJs { deopt, .. }
            | Op::CallSelf { deopt, .. }
            | Op::CallDirectChunk { deopt, .. }
            | Op::GcSafepoint { deopt }
            | Op::Deopt { deopt } => deopt,
            _ => DeoptId::NONE,
        }
    }

    /// Replace the `DeoptId` attached to this instruction (no-op if this op carries no deopt).
    #[inline]
    pub fn set_deopt_id(&mut self, new_deopt: DeoptId) {
        match self {
            Op::GuardI32 { deopt, .. }
            | Op::GuardNumberAsF64 { deopt, .. }
            | Op::GuardObjPtr { deopt, .. }
            | Op::GuardStr { deopt, .. }
            | Op::GuardRegExpLastIndexZero { deopt, .. }
            | Op::GuardShape { deopt, .. }
            | Op::GuardKind { deopt, .. }
            | Op::GuardDenseArray { deopt, .. }
            | Op::GuardArrayLen { deopt, .. }
            | Op::GuardProtoEpoch { deopt, .. }
            | Op::GuardExactBits { deopt, .. }
            | Op::GuardClosureChunk { deopt, .. }
            | Op::GuardCoerciblePrim { deopt, .. }
            | Op::TruncToI32 { deopt, .. }
            | Op::LoadLength { deopt, .. }
            | Op::LoadLazyArrayLen { deopt, .. }
            | Op::AddI32Checked { deopt, .. }
            | Op::SubI32Checked { deopt, .. }
            | Op::MulI32Checked { deopt, .. }
            | Op::ModI32Checked { deopt, .. }
            | Op::NegI32Checked { deopt, .. }
            | Op::UshrI32Checked { deopt, .. }
            | Op::LoadArrayElem { deopt, .. }
            | Op::StoreArrayElem { deopt, .. }
            | Op::GenericAdd { deopt, .. }
            | Op::GenericStrictEq { deopt, .. }
            | Op::GenericStrictNeq { deopt, .. }
            | Op::GenericLt { deopt, .. }
            | Op::GenericLte { deopt, .. }
            | Op::GenericGt { deopt, .. }
            | Op::GenericGte { deopt, .. }
            | Op::GetElemGeneric { deopt, .. }
            | Op::LoadGlobal { deopt, .. }
            | Op::CallJs { deopt, .. }
            | Op::CallSelf { deopt, .. }
            | Op::CallDirectChunk { deopt, .. }
            | Op::GcSafepoint { deopt }
            | Op::Deopt { deopt } => *deopt = new_deopt,
            _ => {}
        }
    }
}

/// Basic block in the CFG.
#[derive(Clone, Debug)]
pub struct Block {
    pub id: BlockId,
    pub params: Vec<ValueId>,
    pub insts: Vec<InstId>,
    pub preds: Vec<BlockId>,
    pub bytecode_pc: u32,
    pub loop_depth: u16,
    pub is_cold: bool,
}

impl Block {
    pub fn new(id: BlockId, bytecode_pc: u32) -> Self {
        Self {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            preds: Vec::new(),
            bytecode_pc,
            loop_depth: 0,
            is_cold: false,
        }
    }
}

/// Complete CFG-SSA function ready for whole-function optimization and Linear Scan regalloc.
#[derive(Clone, Debug)]
pub struct TurboFunc {
    pub chunk_idx: usize,
    pub num_params: u16,
    pub frame_regs: u16,
    pub blocks: Vec<Block>,
    pub insts: Vec<Inst>,
    pub values: Vec<ValueInfo>,
    pub value_pool: Vec<ValueId>,
    pub shape_cases: Vec<ShapeCase>,
    pub deopts: Vec<DeoptState>,
    /// Parallel lazy deopt materialization plans indexed 1:1 by [`DeoptId`] (`0` hot-path bytes!).
    pub deopt_mat_plans: Vec<Vec<VirtualDeoptObj>>,
    /// Parallel lists of bytecode vregs whose `Repr::Int32` deopt value holds an unsigned `u32`
    /// (`>>> 0` unboxed loop phis, boxed as `TAG_INT` or positive `f64` lazily in the cold stub!).
    pub deopt_u32_vregs: Vec<Vec<u16>>,
    /// Builtin `Array.prototype.push` object id (for PEA lazy empty-array materialization; `u32::MAX` in synthetic tests).
    pub orig_array_push_oid: u32,
    /// Snapshot of `vm.array_or_obj_proto_has_accessor` at compile time (guards `is_proven_dense_array_push`).
    pub array_or_obj_proto_has_accessor: bool,
}

impl TurboFunc {
    pub fn new(chunk_idx: usize, num_params: u16, frame_regs: u16) -> Self {
        Self {
            chunk_idx,
            num_params,
            frame_regs,
            blocks: Vec::with_capacity(16),
            insts: Vec::with_capacity(64),
            values: Vec::with_capacity(64),
            value_pool: Vec::with_capacity(64),
            shape_cases: Vec::new(),
            deopts: Vec::new(),
            deopt_mat_plans: Vec::new(),
            deopt_u32_vregs: Vec::new(),
            orig_array_push_oid: u32::MAX,
            array_or_obj_proto_has_accessor: false,
        }
    }

    pub fn new_block(&mut self, bytecode_pc: u32) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(Block::new(id, bytecode_pc));
        id
    }

    pub fn add_block_param(&mut self, bb: BlockId, repr: Repr, ty: ValueType) -> ValueId {
        let param_index = self.blocks[bb.idx()].params.len() as u16;
        let vid = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            repr,
            ty,
            def_inst: InstId::INVALID,
            def_block: bb,
            param_index,
        });
        self.blocks[bb.idx()].params.push(vid);
        vid
    }

    pub fn push_value_list(&mut self, vals: &[ValueId]) -> ValueRange {
        if vals.is_empty() {
            return ValueRange::EMPTY;
        }
        let start = self.value_pool.len() as u32;
        self.value_pool.extend_from_slice(vals);
        ValueRange {
            start,
            len: vals.len() as u16,
        }
    }

    #[inline]
    pub fn value_list(&self, range: ValueRange) -> &[ValueId] {
        if range.len == 0 {
            &[]
        } else {
            let s = range.start as usize;
            &self.value_pool[s..s + range.len as usize]
        }
    }

    #[inline]
    pub fn value_list_mut(&mut self, range: ValueRange) -> &mut [ValueId] {
        if range.len == 0 {
            &mut []
        } else {
            let s = range.start as usize;
            &mut self.value_pool[s..s + range.len as usize]
        }
    }

    pub fn push_shape_cases(&mut self, cases: &[ShapeCase]) -> ShapeCaseRange {
        let start = self.shape_cases.len() as u32;
        self.shape_cases.extend_from_slice(cases);
        ShapeCaseRange {
            start,
            len: cases.len() as u16,
        }
    }

    #[inline]
    pub fn shape_case_slice(&self, range: ShapeCaseRange) -> &[ShapeCase] {
        let s = range.start as usize;
        &self.shape_cases[s..s + range.len as usize]
    }

    pub fn add_deopt(&mut self, state: DeoptState) -> DeoptId {
        let id = DeoptId(self.deopts.len() as u32);
        self.deopts.push(state);
        self.deopt_mat_plans.push(Vec::new());
        self.deopt_u32_vregs.push(Vec::new());
        id
    }

    /// Clone an existing [`DeoptState`] AND its lazy materialization plan into a fresh [`DeoptId`].
    pub fn clone_deopt(&mut self, did: DeoptId) -> DeoptId {
        let state = self.deopts[did.idx()].clone();
        let plan = self
            .deopt_mat_plans
            .get(did.idx())
            .cloned()
            .unwrap_or_default();
        let u32s = self
            .deopt_u32_vregs
            .get(did.idx())
            .cloned()
            .unwrap_or_default();
        let id = DeoptId(self.deopts.len() as u32);
        self.deopts.push(state);
        self.deopt_mat_plans.push(plan);
        self.deopt_u32_vregs.push(u32s);
        id
    }

    #[inline]
    pub fn deopt_u32_vregs(&self, did: DeoptId) -> &[u16] {
        self.deopt_u32_vregs
            .get(did.idx())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn mark_deopt_vreg_u32(&mut self, did: DeoptId, vreg: u16) {
        if self.deopt_u32_vregs.len() <= did.idx() {
            self.deopt_u32_vregs.resize_with(self.deopts.len(), Vec::new);
        }
        let v = &mut self.deopt_u32_vregs[did.idx()];
        if !v.contains(&vreg) {
            v.push(vreg);
        }
    }

    /// Borrow the lazy materialization plan attached to `did` (empty slice if none).
    #[inline]
    pub fn deopt_mat_plan(&self, did: DeoptId) -> &[VirtualDeoptObj] {
        self.deopt_mat_plans
            .get(did.idx())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Replace/attach a lazy materialization plan on `did`.
    pub fn set_deopt_mat_plan(&mut self, did: DeoptId, objs: Vec<VirtualDeoptObj>) {
        if self.deopt_mat_plans.len() <= did.idx() {
            self.deopt_mat_plans.resize_with(self.deopts.len(), Vec::new);
        }
        self.deopt_mat_plans[did.idx()] = objs;
    }

    /// Append an instruction to `bb`, automatically allocating a `ValueId` when `repr != Void`.
    pub fn push_inst(&mut self, bb: BlockId, op: Op, bytecode_pc: u32) -> (InstId, ValueId) {
        let repr = op.result_repr();
        let iid = InstId(self.insts.len() as u32);
        let result = if repr == Repr::Void {
            ValueId::INVALID
        } else {
            let vid = ValueId(self.values.len() as u32);
            let ty = match repr {
                Repr::Int32 => ValueType::Int32,
                Repr::Float64 => ValueType::Number,
                Repr::Bool => ValueType::Bool,
                Repr::ObjPtr => ValueType::Object,
                Repr::Tagged | Repr::Void => ValueType::Any,
            };
            self.values.push(ValueInfo {
                repr,
                ty,
                def_inst: iid,
                def_block: bb,
                param_index: u16::MAX,
            });
            vid
        };
        self.insts.push(Inst {
            op,
            result,
            bytecode_pc,
        });
        self.blocks[bb.idx()].insts.push(iid);
        (iid, result)
    }

    /// Recompute `Block::preds` from block terminators.
    pub fn rebuild_preds(&mut self) {
        for b in &mut self.blocks {
            b.preds.clear();
        }
        let n = self.blocks.len();
        for bi in 0..n {
            let Some(&last_iid) = self.blocks[bi].insts.last() else {
                continue;
            };
            let bb = BlockId(bi as u32);
            match self.insts[last_iid.idx()].op {
                Op::Jump { target, .. } => self.blocks[target.idx()].preds.push(bb),
                Op::Branch {
                    then_bb, else_bb, ..
                } => {
                    self.blocks[then_bb.idx()].preds.push(bb);
                    if else_bb != then_bb {
                        self.blocks[else_bb.idx()].preds.push(bb);
                    }
                }
                Op::ShapeSwitch {
                    cases, default_bb, ..
                } => {
                    let s = cases.start as usize;
                    let e = s + cases.len as usize;
                    for ci in s..e {
                        let t = self.shape_cases[ci].target;
                        if !self.blocks[t.idx()].preds.contains(&bb) {
                            self.blocks[t.idx()].preds.push(bb);
                        }
                    }
                    if !self.blocks[default_bb.idx()].preds.contains(&bb) {
                        self.blocks[default_bb.idx()].preds.push(bb);
                    }
                }
                Op::Return { .. } | Op::ReturnUndefined | Op::ThrowJs { .. } | Op::Deopt { .. } => {}
                _ => {}
            }
        }
    }

    /// Visit every `ValueId` operand read by `inst` (excluding `DeoptState` snapshots unless
    /// `include_deopt` is set).
    pub fn for_each_use(&self, iid: InstId, include_deopt: bool, mut f: impl FnMut(ValueId)) {
        let inst = self.insts[iid.idx()];
        let mut emit = |v: ValueId| {
            if v.is_valid() {
                f(v);
            }
        };
        match inst.op {
            Op::ConstTagged(_)
            | Op::ConstI32(_)
            | Op::ConstF64(_)
            | Op::ConstBool(_)
            | Op::LoadArg { .. }
            | Op::LoadThis
            | Op::LoadConstStr { .. }
            | Op::LoadGlobal { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadClosedUpvalue { .. }
            | Op::GuardProtoEpoch { .. }
            | Op::LoadProtoInline { .. }
            | Op::LoadProtoOverflow { .. }
            | Op::NewObject
            | Op::NewEmptyArray
            | Op::CreateClosure { .. }
            | Op::NewRegExp { .. }
            | Op::GcSafepoint { .. }
            | Op::ReturnUndefined
            | Op::Deopt { .. } => {}

            Op::StoreGlobal { val, .. }
            | Op::StoreUpvalue { val, .. }
            | Op::GuardI32 { val, .. }
            | Op::GuardNumberAsF64 { val, .. }
            | Op::GuardObjPtr { val, .. }
            | Op::GuardStr { val, .. }
            | Op::GuardRegExpLastIndexZero { obj_val: val, .. }
            | Op::GuardExactBits { val, .. }
            | Op::GuardCoerciblePrim { val, .. }
            | Op::ToBool { val }
            | Op::I32ToF64 { val }
            | Op::U32ToF64 { val }
            | Op::F64ToI32 { val }
            | Op::TruncToI32 { val, .. }
            | Op::BoxI32 { val }
            | Op::BoxF64 { val }
            | Op::BoxBool { val }
            | Op::NegI32Checked { val, .. }
            | Op::BitNotI32 { val }
            | Op::NegF64 { val }
            | Op::SqrtF64 { val }
            | Op::FloorF64 { val }
            | Op::CeilF64 { val }
            | Op::TruncF64 { val }
            | Op::AbsF64 { val }
            | Op::GenericNeg { val }
            | Op::GenericNot { val }
            | Op::GenericTypeof { val }
            | Op::IsTypeof { val, .. }
            | Op::IsNumberPred { val, .. }
            | Op::GenericBitNot { val }
            | Op::GenericIncDec { val, .. }
            | Op::StrictEqConstI32 { val, .. }
            | Op::RequireObjectCoercible { val }
            | Op::LoadLazyArrayLen { val, .. }
            | Op::LoadLazyArrayLenVal { val }
            | Op::EnsureArrayMaterialized { val }
            | Op::Return { val }
            | Op::ThrowJs { val } => emit(val),

            Op::GuardShape { obj_ptr, .. }
            | Op::GuardKind { obj_ptr, .. }
            | Op::GuardDenseArray { obj_ptr, .. }
            | Op::GuardArrayLen { obj_ptr, .. }
            | Op::GuardClosureChunk { obj_ptr, .. }
            | Op::BoxObjPtr { obj_ptr }
            | Op::LoadOwnInline { obj_ptr, .. }
            | Op::LoadOwnOverflow { obj_ptr, .. }
            | Op::LoadArrayLen { obj_ptr }
            | Op::LoadCalleeUpvalue {
                closure_ptr: obj_ptr,
                ..
            } => emit(obj_ptr),

            Op::GetPropGeneric { obj, .. }
            | Op::GetLengthGeneric { obj }
            | Op::LoadLength { obj, .. } => emit(obj),

            Op::AddI32Checked { a, b, .. }
            | Op::SubI32Checked { a, b, .. }
            | Op::MulI32Checked { a, b, .. }
            | Op::ModI32Checked { a, b, .. }
            | Op::AddI32Wrap { a, b }
            | Op::SubI32Wrap { a, b }
            | Op::MulI32Wrap { a, b }
            | Op::BitAndI32 { a, b }
            | Op::BitOrI32 { a, b }
            | Op::BitXorI32 { a, b }
            | Op::ShlI32 { a, b }
            | Op::ShrI32 { a, b }
            | Op::UshrI32Checked { a, b, .. }
            | Op::UshrI32ToVal { a, b }
            | Op::CmpI32 { a, b, .. }
            | Op::AddF64 { a, b }
            | Op::SubF64 { a, b }
            | Op::MulF64 { a, b }
            | Op::DivF64 { a, b }
            | Op::CmpF64 { a, b, .. }
            | Op::GenericAdd { a, b, .. }
            | Op::GenericSub { a, b }
            | Op::GenericMul { a, b }
            | Op::GenericDiv { a, b }
            | Op::GenericMod { a, b }
            | Op::GenericBitAnd { a, b }
            | Op::GenericBitOr { a, b }
            | Op::GenericBitXor { a, b }
            | Op::GenericShl { a, b }
            | Op::GenericShr { a, b }
            | Op::GenericUshr { a, b }
            | Op::GenericEq { a, b }
            | Op::GenericNeq { a, b }
            | Op::GenericStrictEq { a, b, .. }
            | Op::GenericStrictNeq { a, b, .. }
            | Op::GenericLt { a, b, .. }
            | Op::GenericLte { a, b, .. }
            | Op::GenericGt { a, b, .. }
            | Op::GenericGte { a, b, .. } => {
                emit(a);
                emit(b);
            }

            Op::GenericIn { key, obj } => {
                emit(key);
                emit(obj);
            }
            Op::GenericInstanceof { lhs, rhs } => {
                emit(lhs);
                emit(rhs);
            }
            Op::StoreOwnInline { obj_ptr, val, .. }
            | Op::StoreOwnOverflow { obj_ptr, val, .. }
            | Op::StoreCalleeUpvalue {
                closure_ptr: obj_ptr,
                val,
                ..
            } => {
                emit(obj_ptr);
                emit(val);
            }
            Op::LoadArrayElem { obj_ptr, idx, .. } => {
                emit(obj_ptr);
                emit(idx);
            }
            Op::StrCharCodeAt { str_val, idx } => {
                emit(str_val);
                emit(idx);
            }
            Op::StoreArrayElem {
                obj_ptr, idx, val, ..
            } => {
                emit(obj_ptr);
                emit(idx);
                emit(val);
            }
            Op::SetPropGeneric { obj, val, .. } => {
                emit(obj);
                emit(val);
            }
            Op::GetElemGeneric { obj, key, .. } => {
                emit(obj);
                emit(key);
            }
            Op::SetElemGeneric { obj, key, val } => {
                emit(obj);
                emit(key);
                emit(val);
            }
            Op::NewObjectLiteral { fields, .. } => {
                for &v in self.value_list(fields) {
                    emit(v);
                }
            }
            Op::NewArray { elems } | Op::ConcatStr { parts: elems } => {
                for &v in self.value_list(elems) {
                    emit(v);
                }
            }
            Op::ArrayPush { arr, val } => {
                emit(arr);
                emit(val);
            }
            Op::ArraySpread { arr, src } => {
                emit(arr);
                emit(src);
            }
            Op::ObjectSpread { dst, src } => {
                emit(dst);
                emit(src);
            }
            Op::DefinePropGeneric { obj, val, .. } => {
                emit(obj);
                emit(val);
            }
            Op::CallJs {
                callee,
                this_val,
                args,
                ..
            }
            | Op::CallSelf {
                callee,
                this_val,
                args,
                ..
            }
            | Op::CallFastNative {
                callee,
                this_val,
                args,
                ..
            } => {
                emit(callee);
                emit(this_val);
                for &v in self.value_list(args) {
                    emit(v);
                }
            }
            Op::CallDirectChunk {
                this_val, args, ..
            } => {
                emit(this_val);
                for &v in self.value_list(args) {
                    emit(v);
                }
            }
            Op::ConstructJs { callee, args } => {
                emit(callee);
                for &v in self.value_list(args) {
                    emit(v);
                }
            }
            Op::Jump { args, .. } => {
                for &v in self.value_list(args) {
                    emit(v);
                }
            }
            Op::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                emit(cond);
                for &v in self.value_list(then_args) {
                    emit(v);
                }
                for &v in self.value_list(else_args) {
                    emit(v);
                }
            }
            Op::ShapeSwitch {
                obj_ptr,
                cases,
                default_args,
                ..
            } => {
                emit(obj_ptr);
                for c in self.shape_case_slice(cases) {
                    for &v in self.value_list(c.args) {
                        emit(v);
                    }
                }
                for &v in self.value_list(default_args) {
                    emit(v);
                }
            }
        }
        if include_deopt {
            let did = inst.op.deopt_id();
            if did.is_some() {
                let d = &self.deopts[did.idx()];
                emit(d.this_val);
                for &(_, v) in &d.vregs {
                    emit(v);
                }
                if let Some(plan) = self.deopt_mat_plans.get(did.idx()) {
                    for obj in plan {
                        match &obj.kind {
                            VirtualDeoptKind::PlainObject => {}
                            VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                                for fv in fields {
                                    if let DeoptMatVal::Ssa(v) = *fv {
                                        emit(v);
                                    }
                                }
                            }
                            VirtualDeoptKind::DenseArray { elems } => {
                                for ev in elems {
                                    if let DeoptMatVal::Ssa(v) = *ev {
                                        emit(v);
                                    }
                                }
                            }
                            VirtualDeoptKind::LazyEmptyArray { src } => {
                                if let DeoptMatVal::Ssa(v) = *src {
                                    emit(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Rewrite every `ValueId` operand in `inst` (and optionally its attached `DeoptState`) using `map`.
    pub fn rewrite_uses(&mut self, iid: InstId, mut map: impl FnMut(ValueId) -> ValueId) {
        let mut op = self.insts[iid.idx()].op;
        let mut r = |v: &mut ValueId| {
            if v.is_valid() {
                *v = map(*v);
            }
        };
        let mut ranges: [Option<ValueRange>; 2] = [None, None];
        let mut shape_cases_range: Option<ShapeCaseRange> = None;
        match &mut op {
            Op::ConstTagged(_)
            | Op::ConstI32(_)
            | Op::ConstF64(_)
            | Op::ConstBool(_)
            | Op::LoadArg { .. }
            | Op::LoadThis
            | Op::LoadConstStr { .. }
            | Op::LoadGlobal { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadClosedUpvalue { .. }
            | Op::GuardProtoEpoch { .. }
            | Op::LoadProtoInline { .. }
            | Op::LoadProtoOverflow { .. }
            | Op::NewObject
            | Op::NewEmptyArray
            | Op::CreateClosure { .. }
            | Op::NewRegExp { .. }
            | Op::GcSafepoint { .. }
            | Op::ReturnUndefined
            | Op::Deopt { .. } => {}

            Op::StoreGlobal { val, .. }
            | Op::StoreUpvalue { val, .. }
            | Op::GuardI32 { val, .. }
            | Op::GuardNumberAsF64 { val, .. }
            | Op::GuardObjPtr { val, .. }
            | Op::GuardStr { val, .. }
            | Op::GuardRegExpLastIndexZero { obj_val: val, .. }
            | Op::GuardExactBits { val, .. }
            | Op::GuardCoerciblePrim { val, .. }
            | Op::ToBool { val }
            | Op::I32ToF64 { val }
            | Op::U32ToF64 { val }
            | Op::F64ToI32 { val }
            | Op::TruncToI32 { val, .. }
            | Op::BoxI32 { val }
            | Op::BoxF64 { val }
            | Op::BoxBool { val }
            | Op::NegI32Checked { val, .. }
            | Op::BitNotI32 { val }
            | Op::NegF64 { val }
            | Op::SqrtF64 { val }
            | Op::FloorF64 { val }
            | Op::CeilF64 { val }
            | Op::TruncF64 { val }
            | Op::AbsF64 { val }
            | Op::GenericNeg { val }
            | Op::GenericNot { val }
            | Op::GenericTypeof { val }
            | Op::IsTypeof { val, .. }
            | Op::IsNumberPred { val, .. }
            | Op::GenericBitNot { val }
            | Op::GenericIncDec { val, .. }
            | Op::StrictEqConstI32 { val, .. }
            | Op::RequireObjectCoercible { val }
            | Op::LoadLazyArrayLen { val, .. }
            | Op::LoadLazyArrayLenVal { val }
            | Op::EnsureArrayMaterialized { val }
            | Op::Return { val }
            | Op::ThrowJs { val } => r(val),

            Op::GuardShape { obj_ptr, .. }
            | Op::GuardKind { obj_ptr, .. }
            | Op::GuardDenseArray { obj_ptr, .. }
            | Op::GuardArrayLen { obj_ptr, .. }
            | Op::GuardClosureChunk { obj_ptr, .. }
            | Op::BoxObjPtr { obj_ptr }
            | Op::LoadOwnInline { obj_ptr, .. }
            | Op::LoadOwnOverflow { obj_ptr, .. }
            | Op::LoadArrayLen { obj_ptr }
            | Op::LoadCalleeUpvalue {
                closure_ptr: obj_ptr,
                ..
            } => r(obj_ptr),

            Op::GetPropGeneric { obj, .. }
            | Op::GetLengthGeneric { obj }
            | Op::LoadLength { obj, .. } => r(obj),

            Op::AddI32Checked { a, b, .. }
            | Op::SubI32Checked { a, b, .. }
            | Op::MulI32Checked { a, b, .. }
            | Op::ModI32Checked { a, b, .. }
            | Op::AddI32Wrap { a, b }
            | Op::SubI32Wrap { a, b }
            | Op::MulI32Wrap { a, b }
            | Op::BitAndI32 { a, b }
            | Op::BitOrI32 { a, b }
            | Op::BitXorI32 { a, b }
            | Op::ShlI32 { a, b }
            | Op::ShrI32 { a, b }
            | Op::UshrI32Checked { a, b, .. }
            | Op::UshrI32ToVal { a, b }
            | Op::CmpI32 { a, b, .. }
            | Op::AddF64 { a, b }
            | Op::SubF64 { a, b }
            | Op::MulF64 { a, b }
            | Op::DivF64 { a, b }
            | Op::CmpF64 { a, b, .. }
            | Op::GenericAdd { a, b, .. }
            | Op::GenericSub { a, b }
            | Op::GenericMul { a, b }
            | Op::GenericDiv { a, b }
            | Op::GenericMod { a, b }
            | Op::GenericBitAnd { a, b }
            | Op::GenericBitOr { a, b }
            | Op::GenericBitXor { a, b }
            | Op::GenericShl { a, b }
            | Op::GenericShr { a, b }
            | Op::GenericUshr { a, b }
            | Op::GenericEq { a, b }
            | Op::GenericNeq { a, b }
            | Op::GenericStrictEq { a, b, .. }
            | Op::GenericStrictNeq { a, b, .. }
            | Op::GenericLt { a, b, .. }
            | Op::GenericLte { a, b, .. }
            | Op::GenericGt { a, b, .. }
            | Op::GenericGte { a, b, .. } => {
                r(a);
                r(b);
            }

            Op::GenericIn { key, obj } => {
                r(key);
                r(obj);
            }
            Op::GenericInstanceof { lhs, rhs } => {
                r(lhs);
                r(rhs);
            }
            Op::StoreOwnInline { obj_ptr, val, .. }
            | Op::StoreOwnOverflow { obj_ptr, val, .. }
            | Op::StoreCalleeUpvalue {
                closure_ptr: obj_ptr,
                val,
                ..
            } => {
                r(obj_ptr);
                r(val);
            }
            Op::LoadArrayElem { obj_ptr, idx, .. } => {
                r(obj_ptr);
                r(idx);
            }
            Op::StrCharCodeAt { str_val, idx } => {
                r(str_val);
                r(idx);
            }
            Op::StoreArrayElem {
                obj_ptr, idx, val, ..
            } => {
                r(obj_ptr);
                r(idx);
                r(val);
            }
            Op::SetPropGeneric { obj, val, .. } => {
                r(obj);
                r(val);
            }
            Op::GetElemGeneric { obj, key, .. } => {
                r(obj);
                r(key);
            }
            Op::SetElemGeneric { obj, key, val } => {
                r(obj);
                r(key);
                r(val);
            }
            Op::NewObjectLiteral { fields, .. } => {
                ranges[0] = Some(*fields);
            }
            Op::NewArray { elems } | Op::ConcatStr { parts: elems } => {
                ranges[0] = Some(*elems);
            }
            Op::ArrayPush { arr, val } => {
                r(arr);
                r(val);
            }
            Op::ArraySpread { arr, src } => {
                r(arr);
                r(src);
            }
            Op::ObjectSpread { dst, src } => {
                r(dst);
                r(src);
            }
            Op::DefinePropGeneric { obj, val, .. } => {
                r(obj);
                r(val);
            }
            Op::CallJs {
                callee,
                this_val,
                args,
                ..
            }
            | Op::CallSelf {
                callee,
                this_val,
                args,
                ..
            }
            | Op::CallFastNative {
                callee,
                this_val,
                args,
                ..
            } => {
                r(callee);
                r(this_val);
                ranges[0] = Some(*args);
            }
            Op::CallDirectChunk {
                this_val, args, ..
            } => {
                r(this_val);
                ranges[0] = Some(*args);
            }
            Op::ConstructJs { callee, args } => {
                r(callee);
                ranges[0] = Some(*args);
            }
            Op::Jump { args, .. } => {
                ranges[0] = Some(*args);
            }
            Op::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                r(cond);
                ranges[0] = Some(*then_args);
                ranges[1] = Some(*else_args);
            }
            Op::ShapeSwitch {
                obj_ptr,
                cases,
                default_args,
                ..
            } => {
                r(obj_ptr);
                shape_cases_range = Some(*cases);
                ranges[0] = Some(*default_args);
            }
        }
        self.insts[iid.idx()].op = op;
        for rng in ranges.into_iter().flatten() {
            for v in self.value_list_mut(rng) {
                if v.is_valid() {
                    *v = map(*v);
                }
            }
        }
        if let Some(cr) = shape_cases_range {
            let s = cr.start as usize;
            let e = s + cr.len as usize;
            for ci in s..e {
                let rng = self.shape_cases[ci].args;
                for v in self.value_list_mut(rng) {
                    if v.is_valid() {
                        *v = map(*v);
                    }
                }
            }
        }
    }

    /// Rewrite all `DeoptState` snapshots (and lazy `DeoptMatPlan` scalar refs) with `map`.
    pub fn rewrite_all_deopts(&mut self, mut map: impl FnMut(ValueId) -> ValueId) {
        for d in &mut self.deopts {
            if d.this_val.is_valid() {
                d.this_val = map(d.this_val);
            }
            for (_, v) in &mut d.vregs {
                if v.is_valid() {
                    *v = map(*v);
                }
            }
        }
        for plan in &mut self.deopt_mat_plans {
            for obj in plan {
                match &mut obj.kind {
                    VirtualDeoptKind::PlainObject => {}
                    VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                        for fv in fields {
                            if let DeoptMatVal::Ssa(v) = fv {
                                if v.is_valid() {
                                    *v = map(*v);
                                }
                            }
                        }
                    }
                    VirtualDeoptKind::DenseArray { elems } => {
                        for ev in elems {
                            if let DeoptMatVal::Ssa(v) = ev {
                                if v.is_valid() {
                                    *v = map(*v);
                                }
                            }
                        }
                    }
                    VirtualDeoptKind::LazyEmptyArray { src } => {
                        if let DeoptMatVal::Ssa(v) = src {
                            if v.is_valid() {
                                *v = map(*v);
                            }
                        }
                    }
                }
            }
        }
    }
}

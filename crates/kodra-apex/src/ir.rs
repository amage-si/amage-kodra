//! `kodra-apex` Flat Linear SSA IR (zero Phi nodes, zero Dominator Trees, O(N) DCE & liveness).
//!
//! Every [`ApexTrace`] represents a single hot execution path specialized for an observed
//! [`EntryKey`] (argument shapes/tags/object identities). Cold branches never merge back:
//! they exit cleanly via `APEX_DEOPT_BITS` before any external heap mutation occurs.

use kodra_vm::Value;

/// Sentinel returned by an Apex trace when a cold side-exit guard triggers before any external
/// heap side effect. Callers transparently re-run the function via Baseline/Tier-2/Interpreter.
pub const APEX_DEOPT_BITS: u64 = 0xffff_0000_0000_0003;

/// Primitive-identity bypass modes proved for an Apex chunk.
pub const PRIM_ID_NONE: u8 = 0;
/// Unconditionally returns `arg0` for all `JsonPrim` (`null | bool | int | any f64 | string`).
pub const PRIM_ID_JSON: u8 = 1;
/// Returns `arg0` for `SafeJsonPrim` (`null | bool | int | finite non-`-0.0` f64 | string`).
pub const PRIM_ID_SAFE_JSON: u8 = 2;

/// Opaque SSA value identifier inside an [`ApexTrace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IrId(pub u32);

/// Refined static type known for an SSA value along the linear trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    Unknown,
    Null,
    Undefined,
    Bool,
    Int,
    /// IEEE-754 `f64` or inline `i32` (`bits < TAG_PRIM`).
    Number,
    Str,
    /// `null | boolean | number | string` (`bits < TAG_OBJ && bits != UNDEFINED && bits != EMPTY`).
    JsonPrim,
    /// Verified clean `ObjKind::Plain` with exact `ShapeId` and no meta/arguments flags.
    PlainObj(u32),
    /// Verified clean dense `ObjKind::Array` (`has_sparse_arrays == 0`, no meta/frozen flags).
    Array,
    /// Verified `ObjKind::Closure` pointing to `chunk_idx`.
    Closure(u32),
    /// Non-null JS object (`bits >= TAG_OBJ && (bits >> 48) == 0xfffc`, excludes primitives/null).
    AnyObj,
}

/// Numeric / length comparison predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumCmpOp {
    Lt,
    Lte,
    Gt,
    Gte,
    Eq,
    Neq,
}

/// Specialization key used by the polymorphic [`crate::helpers::ShapeDispatchTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntryKey {
    /// 1-argument specialization keyed by observed `Plain` object `ShapeId`.
    Arg0PlainShape(u32),
    /// 1-argument specialization for clean dense `Array`.
    Arg0Array,
    /// 2-argument specialization keyed by `(arg0 exact obj OID, arg1 Plain ShapeId)` — e.g.
    /// schema/config object + data row (`parseObj(schema, row)`).
    Arg0ExactObjArg1PlainShape { arg0_oid: u32, arg1_shape: u32 },
    /// 2-argument specialization keyed by `(arg0 Plain ShapeId, arg1 Plain ShapeId)`.
    Arg0PlainShapeArg1PlainShape { arg0_shape: u32, arg1_shape: u32 },
    /// N-argument (`argc: 2..=4`) specialization keyed by `arg0`'s clean `Plain` `ShapeId`
    /// (e.g. Convex `convexToJsonInternal(row, orig, ctx, false)`).
    Arg0PlainShapeN { shape: u32, argc: u8 },
    /// N-argument (`argc: 2..=4`) specialization keyed by `arg0` being a clean dense `Array`.
    Arg0ArrayN { argc: u8 },
    /// Pinned-`this` pure method specialization (`this == this_oid`, `arg0` clean `Plain` `ShapeId`,
    /// `argc: 1..=4`) — e.g. class-based `zod` schemas or `superjson` serializer methods.
    ThisExactObjArg0PlainShape {
        this_oid: u32,
        arg0_shape: u32,
        argc: u8,
    },
}

/// Side-effect-free precondition verified in the compiled trace prologue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrologueGuard {
    /// `vm.proto_epoch == expected`
    ProtoEpoch(u64),
    /// `vm.global_slots[atom_id] == expected_bits` (guards globals such as `Object`, `Array`,
    /// or top-level helper functions against monkey-patching).
    GlobalEq { atom_id: u32, expected_bits: u64 },
    /// `entry_closure.upvalues[uv_idx]` is Closed and holds `expected_bits` (guards ESM bindings).
    UpvalueEq { uv_idx: u32, expected_bits: u64 },
    /// `this_bits == expected_bits` (pins receiver object identity for pure class methods).
    ThisExactBits(u64),
    /// `arg[arg_idx]` equals exact NaN-boxed `expected_bits`.
    ArgExactBits { arg_idx: u8, expected_bits: u64 },
    /// `arg[arg_idx]` is a clean `ObjKind::Plain` with exact `shape_id`.
    ArgPlainShape { arg_idx: u8, shape_id: u32 },
    /// `arg[arg_idx]` is a clean dense `ObjKind::Array`.
    ArgDenseArray { arg_idx: u8 },
    /// Verified slot value on a pinned schema/descriptor object `obj_oid` (`obj.shape == shape_id`
    /// and `slot(obj, slot) == expected_bits`). Sound even if user JS mutates a schema field later.
    ObjSlotEq {
        obj_oid: u32,
        shape_id: u32,
        slot: u16,
        expected_bits: u64,
    },
}

/// Single linear SSA operation inside [`ApexTrace::ops`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrOp {
    /// Formal parameter `0..argc`.
    LoadArg(u8),
    /// `this` value passed to the call.
    LoadThis,
    /// Constant NaN-boxed `Value` bits (any heap reference MUST be registered in `gc_roots`).
    Const(u64),

    /// Guard `val` is a clean `ObjKind::Plain` with exact `shape_id`.
    GuardPlainShape { val: IrId, shape_id: u32 },
    /// Guard `val` is a clean dense `ObjKind::Array`.
    GuardDenseArray { val: IrId },
    /// Guard `val` satisfies [`ValueType`].
    GuardType { val: IrId, ty: ValueType },
    /// Guard `val == expected_bits` (or `val != expected_bits` when `negate == true`).
    GuardEqBits {
        val: IrId,
        expected_bits: u64,
        negate: bool,
    },
    /// Guard `lhs <op> rhs` on numbers (`Int` or `f64`); deopts if non-numeric or false.
    GuardNumCmp {
        lhs: IrId,
        rhs: IrId,
        op: NumCmpOp,
    },
    /// Guard `val` (known/checked `Str`) has UTF-16/ASCII length satisfying `len <op> bound`.
    GuardStrLenCmp {
        val: IrId,
        op: NumCmpOp,
        bound: i32,
    },
    /// Guard that a number is finite (`!NaN && !Infinity && !-Infinity` — e.g. `Number.isFinite`).
    GuardFiniteNumber { val: IrId },
    /// Guard that a number is finite AND not `-0.0` (e.g. Convex `!isSpecial(n)`).
    GuardSafeNumber { val: IrId },
    /// Guard `RegExp.prototype.test(val) === expect_match` on a non-global, non-sticky built-in
    /// `RegExp` (`re_oid`) via `jit_regexp_test_fast` (deopts on mismatch or slow-path `EMPTY`).
    GuardRegExpTest {
        re_oid: u32,
        val: IrId,
        expect_match: bool,
    },

    /// Direct own slot load from a shape-guarded `Plain` object (inline `0..6` or overflow `>= 6`).
    LoadSlot { obj: IrId, slot: u16 },
    /// Direct dense array element load (bounds + non-hole checked; deopts on OOB/hole).
    LoadDenseElem { arr: IrId, idx: u32 },
    /// Length of a string or dense array as tagged `Int`.
    GetLength { val: IrId },

    /// Numeric arithmetic (`Int` fast path + `f64` / deopt fallback).
    AddNum { lhs: IrId, rhs: IrId },
    SubNum { lhs: IrId, rhs: IrId },
    MulNum { lhs: IrId, rhs: IrId },

    /// **Inline Primitive-Identity Self-Transform (`PRIM_ID_JSON`):**
    /// Evaluates `self(val)` when the specializer proved `self` returns `val` unchanged for every
    /// `JsonPrim` (`null | bool | int | f64 | string`). Emits a 3-instruction inline primitive
    /// bypass and calls `apex_dispatch_1(vm, self_table, val)` ONLY when `val` is an Object/Array.
    SelfCallOrPrimIdentity { val: IrId },

    /// **Inline Safe-JSON-Primitive Self-Transform (`PRIM_ID_SAFE_JSON`):**
    /// Evaluates `self(val, extra_args...)` when `self` returns `val` unchanged for every
    /// `SafeJsonPrim` (`null | bool | int | finite non-`-0.0` f64 | string`). Emits a 4–6
    /// instruction inline bypass and calls `apex_dispatch_n` ONLY for objects/arrays/specials.
    SelfCallOrSafeJsonPrim { val: IrId, extra_args: Vec<IrId> },

    /// Direct 1-arg Apex dispatch to `target_chunk` (or self when `target_chunk == trace.chunk_idx`).
    Dispatch1 { target_chunk: u32, arg0: IrId },
    /// Direct 2-arg Apex dispatch to `target_chunk`.
    Dispatch2 {
        target_chunk: u32,
        arg0: IrId,
        arg1: IrId,
    },
    /// Direct N-arg (`1..=4`) Apex dispatch to `target_chunk` preserving `this_val`.
    DispatchN {
        target_chunk: u32,
        this_val: IrId,
        args: Vec<IrId>,
    },

    /// Native tight loop over a dense array (`arr.map((v, i) => self(v, extra_args...))`).
    /// `prim_mode`: `0` = none, `1` = `JsonPrim`, `2` = `SafeJsonPrim` (copies primitives inline!).
    MapDenseArraySelf {
        arr: IrId,
        prim_mode: u8,
        extra_args: Vec<IrId>,
    },

    /// Bulk allocation of a `VirtualObj` with pre-resolved final `shape_id` and `slots`.
    MaterializeObj { shape_id: u32, slots: Vec<IrId> },
    /// Bulk allocation of a `VirtualArray` (`alloc_array_from_slice`).
    MaterializeArray { elems: Vec<IrId> },
    /// Fast empty-array allocation (`[]`, e.g. escaping `{ value, issues: [] }`) via `jit_new_array_fast`.
    AllocEmptyArray,

    /// Transactional in-place own-slot mutation on a shape-guarded, non-frozen writable `Plain`
    /// object (emitted ONLY after all read/type/shape guards pass and all allocations succeed,
    /// right before `Return`, writing directly to inline `[obj + 16 + slot_idx*8]` or overflow
    /// and marking the L1 generational card table `dirty_cards_ptr[(oid >> 9) & 8191] = 1`).
    StoreSlot {
        obj_reg: IrId,
        slot_idx: u16,
        val_reg: IrId,
        is_overflow: bool,
    },

    /// Trace completion returning `IrId`.
    Return(IrId),
}

/// Complete, self-contained linear SSA trace ready for direct x86-64 code generation.
#[derive(Debug, Clone)]
pub struct ApexTrace {
    pub chunk_idx: u32,
    pub key: EntryKey,
    pub expected_argc: u8,
    /// True iff the specializer proved this function is unconditionally pure-identity on all
    /// `JsonPrim` values (`prim_identity_mode == PRIM_ID_JSON`).
    pub is_prim_identity: bool,
    /// `PRIM_ID_NONE` (0), `PRIM_ID_JSON` (1), or `PRIM_ID_SAFE_JSON` (2).
    pub prim_identity_mode: u8,
    /// Bitmask of formal args `0..4` whose values (beyond `GuardType(Str)`) are observed by this
    /// trace. Populated cleanly via [`ApexTrace::compute_observed_args_mask`] after DCE.
    pub observed_args_mask: u8,
    /// Bitmask of formal args `1..4` erased to `""` on recursive self-calls (dead error-context
    /// strings like `context + "." + k`). Soundness requires `observed & erased == 0` table-wide!
    pub erased_str_args_mask: u8,
    pub guards: Vec<PrologueGuard>,
    pub ops: Vec<IrOp>,
    pub types: Vec<ValueType>,
    /// Heap values referenced by `Const` / `PrologueGuard` that must stay GC-rooted while this
    /// trace is live in the VM.
    pub gc_roots: Vec<Value>,
}

impl ApexTrace {
    pub fn new(chunk_idx: u32, key: EntryKey, expected_argc: u8) -> Self {
        Self {
            chunk_idx,
            key,
            expected_argc,
            is_prim_identity: false,
            prim_identity_mode: PRIM_ID_NONE,
            observed_args_mask: 0,
            erased_str_args_mask: 0,
            guards: Vec::new(),
            ops: Vec::new(),
            types: Vec::new(),
            gc_roots: Vec::new(),
        }
    }

    /// Append an instruction and return its SSA [`IrId`].
    #[inline]
    pub fn push(&mut self, op: IrOp, ty: ValueType) -> IrId {
        let id = IrId(self.ops.len() as u32);
        self.ops.push(op);
        self.types.push(ty);
        id
    }

    /// Add a deduplicated prologue guard.
    pub fn add_guard(&mut self, guard: PrologueGuard) {
        if !self.guards.contains(&guard) {
            self.guards.push(guard);
        }
    }

    /// Register a heap `Value` as a GC root for this trace (deduplicated).
    pub fn add_root(&mut self, v: Value) {
        if v.bits() >= kodra_vm::value::TAG_STR && !self.gc_roots.contains(&v) {
            self.gc_roots.push(v);
        }
    }

    /// Returns `true` if `op` has observable control-flow/allocation/guard effects and MUST NOT
    /// be deleted by dead-code elimination.
    #[inline]
    pub fn op_has_effect(op: &IrOp) -> bool {
        matches!(
            op,
            IrOp::GuardPlainShape { .. }
                | IrOp::GuardDenseArray { .. }
                | IrOp::GuardType { .. }
                | IrOp::GuardEqBits { .. }
                | IrOp::GuardNumCmp { .. }
                | IrOp::GuardStrLenCmp { .. }
                | IrOp::GuardFiniteNumber { .. }
                | IrOp::GuardSafeNumber { .. }
                | IrOp::GuardRegExpTest { .. }
                | IrOp::LoadDenseElem { .. }
                | IrOp::AddNum { .. }
                | IrOp::SubNum { .. }
                | IrOp::MulNum { .. }
                | IrOp::SelfCallOrPrimIdentity { .. }
                | IrOp::SelfCallOrSafeJsonPrim { .. }
                | IrOp::Dispatch1 { .. }
                | IrOp::Dispatch2 { .. }
                | IrOp::DispatchN { .. }
                | IrOp::MapDenseArraySelf { .. }
                | IrOp::StoreSlot { .. }
                | IrOp::Return(_)
        )
    }

    /// Visit every input [`IrId`] read by `op`.
    #[inline]
    pub fn for_each_use(op: &IrOp, mut f: impl FnMut(IrId)) {
        match op {
            IrOp::LoadArg(_) | IrOp::LoadThis | IrOp::Const(_) | IrOp::AllocEmptyArray => {}
            IrOp::GuardPlainShape { val, .. }
            | IrOp::GuardDenseArray { val }
            | IrOp::GuardType { val, .. }
            | IrOp::GuardEqBits { val, .. }
            | IrOp::GuardStrLenCmp { val, .. }
            | IrOp::GuardFiniteNumber { val }
            | IrOp::GuardSafeNumber { val }
            | IrOp::GuardRegExpTest { val, .. }
            | IrOp::LoadSlot { obj: val, .. }
            | IrOp::LoadDenseElem { arr: val, .. }
            | IrOp::GetLength { val }
            | IrOp::SelfCallOrPrimIdentity { val }
            | IrOp::Dispatch1 { arg0: val, .. }
            | IrOp::Return(val) => f(*val),
            IrOp::SelfCallOrSafeJsonPrim { val, extra_args } => {
                f(*val);
                for &a in extra_args {
                    f(a);
                }
            }
            IrOp::MapDenseArraySelf {
                arr, extra_args, ..
            } => {
                f(*arr);
                for &a in extra_args {
                    f(a);
                }
            }
            IrOp::DispatchN { this_val, args, .. } => {
                f(*this_val);
                for &a in args {
                    f(a);
                }
            }
            IrOp::GuardNumCmp { lhs, rhs, .. }
            | IrOp::AddNum { lhs, rhs }
            | IrOp::SubNum { lhs, rhs }
            | IrOp::MulNum { lhs, rhs }
            | IrOp::Dispatch2 {
                arg0: lhs,
                arg1: rhs,
                ..
            } => {
                f(*lhs);
                f(*rhs);
            }
            IrOp::MaterializeObj { slots, .. } => {
                for &s in slots {
                    f(s);
                }
            }
            IrOp::MaterializeArray { elems } => {
                for &e in elems {
                    f(e);
                }
            }
            IrOp::StoreSlot {
                obj_reg, val_reg, ..
            } => {
                f(*obj_reg);
                f(*val_reg);
            }
        }
    }

    /// Compute bitmask of formal parameters `0..4` whose values (beyond `GuardType(Str)` or
    /// same-position passthrough to a recursive self-call) are actually observed by this trace.
    pub fn compute_observed_args_mask(&self) -> u8 {
        let mut mask: u8 = 0;
        for g in &self.guards {
            match *g {
                PrologueGuard::ArgExactBits { arg_idx, .. }
                | PrologueGuard::ArgPlainShape { arg_idx, .. }
                | PrologueGuard::ArgDenseArray { arg_idx }
                    if arg_idx < 8 =>
                {
                    mask |= 1u8 << arg_idx;
                }
                _ => {}
            }
        }
        let arg_of = |id: IrId| -> Option<u8> {
            match self.ops.get(id.0 as usize) {
                Some(&IrOp::LoadArg(k)) if k < 8 => Some(k),
                _ => None,
            }
        };
        for op in &self.ops {
            match op {
                IrOp::LoadArg(_) | IrOp::LoadThis | IrOp::Const(_) => {}
                // Checking `typeof arg_k === "string"` holds for dummy `""` too.
                IrOp::GuardType {
                    val,
                    ty: ValueType::Str,
                } if arg_of(*val).is_some() => {}
                IrOp::SelfCallOrSafeJsonPrim { val, extra_args } => {
                    if let Some(k) = arg_of(*val) {
                        mask |= 1u8 << k;
                    }
                    for (j, &ea) in extra_args.iter().enumerate() {
                        if let Some(k) = arg_of(ea) {
                            if (k as usize) != j + 1 {
                                mask |= 1u8 << k;
                            }
                        }
                    }
                }
                IrOp::MapDenseArraySelf {
                    arr, extra_args, ..
                } => {
                    if let Some(k) = arg_of(*arr) {
                        mask |= 1u8 << k;
                    }
                    for (j, &ea) in extra_args.iter().enumerate() {
                        if let Some(k) = arg_of(ea) {
                            if (k as usize) != j + 1 {
                                mask |= 1u8 << k;
                            }
                        }
                    }
                }
                IrOp::DispatchN {
                    target_chunk,
                    this_val,
                    args,
                } if *target_chunk == self.chunk_idx => {
                    if let Some(k) = arg_of(*this_val) {
                        mask |= 1u8 << k;
                    }
                    for (j, &a) in args.iter().enumerate() {
                        if let Some(k) = arg_of(a) {
                            if j == 0 || (k as usize) != j {
                                mask |= 1u8 << k;
                            }
                        }
                    }
                }
                other => {
                    Self::for_each_use(other, |u| {
                        if let Some(k) = arg_of(u) {
                            mask |= 1u8 << k;
                        }
                    });
                }
            }
        }
        mask
    }

    /// O(N) Dead-Code Elimination: removes unused pure `LoadArg`, `LoadThis`, `Const`,
    /// `LoadSlot`, `GetLength`, `MaterializeObj`, and `MaterializeArray` nodes, compacting IDs.
    pub fn run_dce(&mut self) {
        let n = self.ops.len();
        if n == 0 {
            return;
        }
        let mut live = vec![false; n];
        for i in (0..n).rev() {
            if Self::op_has_effect(&self.ops[i]) {
                live[i] = true;
            }
            if live[i] {
                Self::for_each_use(&self.ops[i], |u| {
                    live[u.0 as usize] = true;
                });
            }
        }
        if live.iter().all(|&b| b) {
            return;
        }
        let mut remap = vec![IrId(u32::MAX); n];
        let mut new_ops = Vec::with_capacity(n);
        let mut new_types = Vec::with_capacity(n);
        for i in 0..n {
            if !live[i] {
                continue;
            }
            let new_id = IrId(new_ops.len() as u32);
            remap[i] = new_id;
            let mut op = self.ops[i].clone();
            remap_op_uses(&mut op, &remap);
            new_ops.push(op);
            new_types.push(self.types[i]);
        }
        self.ops = new_ops;
        self.types = new_types;
    }

    /// O(N) Backwards Liveness Analysis: returns `last_use[i]`, the last instruction index that
    /// reads `IrId(i)` (or `i` if unused / only defined at `i`).
    pub fn compute_last_uses(&self) -> Vec<usize> {
        let n = self.ops.len();
        let mut last_use: Vec<usize> = (0..n).collect();
        for (idx, op) in self.ops.iter().enumerate() {
            Self::for_each_use(op, |u| {
                let ui = u.0 as usize;
                if idx > last_use[ui] {
                    last_use[ui] = idx;
                }
            });
        }
        last_use
    }
}

fn remap_op_uses(op: &mut IrOp, remap: &[IrId]) {
    let r = |id: &mut IrId| {
        *id = remap[id.0 as usize];
    };
    match op {
        IrOp::LoadArg(_) | IrOp::LoadThis | IrOp::Const(_) | IrOp::AllocEmptyArray => {}
        IrOp::GuardPlainShape { val, .. }
        | IrOp::GuardDenseArray { val }
        | IrOp::GuardType { val, .. }
        | IrOp::GuardEqBits { val, .. }
        | IrOp::GuardStrLenCmp { val, .. }
        | IrOp::GuardFiniteNumber { val }
        | IrOp::GuardSafeNumber { val }
        | IrOp::GuardRegExpTest { val, .. }
        | IrOp::LoadSlot { obj: val, .. }
        | IrOp::LoadDenseElem { arr: val, .. }
        | IrOp::GetLength { val }
        | IrOp::SelfCallOrPrimIdentity { val }
        | IrOp::Dispatch1 { arg0: val, .. }
        | IrOp::Return(val) => r(val),
        IrOp::SelfCallOrSafeJsonPrim { val, extra_args } => {
            r(val);
            for a in extra_args.iter_mut() {
                r(a);
            }
        }
        IrOp::MapDenseArraySelf {
            arr, extra_args, ..
        } => {
            r(arr);
            for a in extra_args.iter_mut() {
                r(a);
            }
        }
        IrOp::DispatchN { this_val, args, .. } => {
            r(this_val);
            for a in args.iter_mut() {
                r(a);
            }
        }
        IrOp::GuardNumCmp { lhs, rhs, .. }
        | IrOp::AddNum { lhs, rhs }
        | IrOp::SubNum { lhs, rhs }
        | IrOp::MulNum { lhs, rhs }
        | IrOp::Dispatch2 {
            arg0: lhs,
            arg1: rhs,
            ..
        } => {
            r(lhs);
            r(rhs);
        }
        IrOp::MaterializeObj { slots, .. } => {
            for s in slots.iter_mut() {
                r(s);
            }
        }
        IrOp::MaterializeArray { elems } => {
            for e in elems.iter_mut() {
                r(e);
            }
        }
        IrOp::StoreSlot {
            obj_reg, val_reg, ..
        } => {
            r(obj_reg);
            r(val_reg);
        }
    }
}

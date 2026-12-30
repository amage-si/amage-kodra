//! Basic-Block Object-Pointer & Shape Value Numbering (`BB-ShapeCSE`).
//!
//! First-principles `O(N)` zero-SSA-graph compute multiplier for `kodra-apex::loop_compiler`:
//!
//! - On consecutive `GetProp` reads of the same object register in a basic block
//!   (e.g. `f.pago`, `f.valor`, `f.vencido`, `f.multa` in `04_resumo_cobranca`;
//!   `e.tenantId`, `e.kind`, `e.amountCents`, `e.meta` and `bucket.txCount`,
//!   `bucket.grossCents`, `bucket.feeCents`, `bucket.netCents` in `20_typescript`;
//!   `this.pos`, `this.type`, `this.value`, `this.start` in `acorn`; `zod` validators):
//!   - Access #1 (`CseSlotOp::StartGroup`) runs the normal monomorphic `TAG_OBJ + kind + shape == S`
//!     check and stores the verified `&objects[oid]` pointer (`RDX`) into `[Rsp + CSE_PTR_OFF + slot*8]`
//!     on its fast path (and `0` on its cold slow path!).
//!   - Accesses #2..#K (`CseSlotOp::UseGroup`) emit just:
//!     `mov rdx, [rsp + CSE_PTR_OFF + slot*8]; test rdx, rdx; jz slow_ic; mov rax, [rdx + byte_off]`
//!     — ZERO tag check, ZERO kind check, ZERO `oid << 6 + R12`, ZERO shape load/compare,
//!     ZERO IC cell read, while remaining 100% sound for polymorphic callers and cold slow paths!
//! - Inside `micro_inline` branches with an unconditionally proven `known_this_shape`,
//!   [`resolve_unconditional_shape_prop`] resolves every `this.prop` directly to a
//!   [`KnownSlotKind`] (`OwnInline` / `OwnOverflow` / `ProtoInline` / `ProtoOverflow`)
//!   requiring ZERO shape checks and ZERO `test rdx, rdx`!

use kodra_ast::{atoms, Atom};
use kodra_bytecode::{CallSiteFeedback, Chunk, Constant, Instr, Op, PropIc};
use kodra_vm::shape::{ShapeId, INVALID_OBJ};
use kodra_vm::{ObjKind, Value, Vm, FLAG_GC_FREE, FLAG_IS_PROTO, INLINE_SLOTS};

/// Maximum concurrent stack-cached verified-object-pointer CSE slots per basic block.
pub const MAX_CSE_SLOTS: usize = 4;

/// Fixed-size stack capacity of [`BbShapeTracker`] (zero heap allocations on hot queries).
pub const MAX_TRACKED_REGS: usize = 8;

/// Resolved direct memory layout for a proven-shape property access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnownSlotKind {
    /// Direct inline slot inside `JsObject::inline_slots` (`byte_off = 16 + slot * 8`).
    OwnInline { byte_off: i32 },
    /// Direct overflow slot inside `overflow_slots[obj.overflow][ov_idx]` (`byte_off = ov_idx * 8`).
    OwnOverflow { ov_idx: u32, byte_off: i32 },
    /// Prototype inline slot on `objects[proto_oid]` (requires `vm.proto_epoch` / `ic_valid_epoch` guard).
    ProtoInline { proto_oid: u32, byte_off: i32 },
    /// Prototype overflow slot on `objects[proto_oid]` (requires `vm.proto_epoch` / `ic_valid_epoch` guard).
    ProtoOverflow {
        proto_oid: u32,
        ov_idx: u32,
        byte_off: i32,
    },
}

impl KnownSlotKind {
    /// Returns `true` iff this slot reads from a prototype object and therefore requires
    /// a `proto_epoch` / `ic_valid_epoch` guard.
    #[inline(always)]
    pub const fn needs_proto_epoch(self) -> bool {
        matches!(
            self,
            KnownSlotKind::ProtoInline { .. } | KnownSlotKind::ProtoOverflow { .. }
        )
    }

    /// Construct an own slot layout from a `Shape` slot index.
    #[inline(always)]
    pub const fn from_own_slot(slot: u16) -> Self {
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            KnownSlotKind::OwnInline {
                byte_off: 16 + (idx as i32) * 8,
            }
        } else {
            let ov_idx = (idx - INLINE_SLOTS) as u32;
            KnownSlotKind::OwnOverflow {
                ov_idx,
                byte_off: (ov_idx * 8) as i32,
            }
        }
    }

    /// Construct a prototype slot layout from `(proto_oid, slot)`.
    #[inline(always)]
    pub const fn from_proto_slot(proto_oid: u32, slot: u16) -> Self {
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            KnownSlotKind::ProtoInline {
                proto_oid,
                byte_off: 16 + (idx as i32) * 8,
            }
        } else {
            let ov_idx = (idx - INLINE_SLOTS) as u32;
            KnownSlotKind::ProtoOverflow {
                proto_oid,
                ov_idx,
                byte_off: (ov_idx * 8) as i32,
            }
        }
    }
}

/// High-level action returned by [`BbShapeTracker::lookup_prop`] and [`analyze_chunk_bb_cse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropCseAction {
    /// Emit standard `GetProp` fast/IC path.
    Normal,
    /// Object register already has proven `shape_id`; reuse known slot layout directly.
    ReuseKnownShape {
        shape_id: u32,
        kind: KnownSlotKind,
        needs_proto_epoch: bool,
    },
}

/// Per-register known-shape state stored inside [`BbShapeTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownRegInfo {
    pub reg: u16,
    pub shape_id: u32,
    pub is_plain_clean: bool,
}

/// Returns `true` for special dynamic property names (`length`, `name`, `size`, `__proto__`)
/// that have non-Plain object overrides (Array/TypedArray/String/Function/Map/Set/accessor).
#[inline(always)]
pub fn is_special_prop(atom: Atom) -> bool {
    matches!(
        atom,
        atoms::LENGTH | atoms::NAME | atoms::SIZE | atoms::PROTO
    )
}

/// Walks the prototype chain of `shape_id` to resolve `atom` to `(proto_oid, slot)` ONLY when:
/// - `shape_id` is in-bounds, has `!has_own_accessor`, and does NOT have an own property `atom`
/// - every prototype along the chain is live (`!FLAG_GC_FREE`), has `FLAG_IS_PROTO`, is neither
///   `Proxy` nor `ModuleNamespace`, and has no accessor entry for `atom`.
#[inline]
pub fn resolve_proto_slot_clean(vm: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u16)> {
    let sh = vm.heap.shapes.shapes.get(shape_id as usize)?;
    if sh.may_have_own_accessor(atom) || sh.lookup(atom).is_some() {
        return None;
    }
    let mut cur = sh.proto;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let pobj = vm.heap.objects.get(cur as usize)?;
        if (pobj.flags & FLAG_GC_FREE) != 0 {
            return None;
        }
        if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
            return None;
        }
        if (pobj.flags & FLAG_IS_PROTO) == 0 {
            return None;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur, atom)) {
            return None;
        }
        let pshape = vm.heap.shapes.shapes.get(pobj.shape as usize)?;
        if let Some(slot) = pshape.lookup(atom) {
            return Some((cur, slot));
        }
        cur = pshape.proto;
        depth += 1;
    }
    None
}

/// Unconditional shape-property resolver for `micro_inline` branches where `this` is ALREADY
/// proven to be a plain/clean object of `shape_id`.
///
/// Returns `Some(KnownSlotKind)` when `atom` resolves cleanly to an own data slot (zero
/// `proto_epoch` check needed) or a clean prototype data slot (`kind.needs_proto_epoch() == true`).
/// Returns `None` on accessor shapes, prototype accessors, `Proxy`/`ModuleNamespace` prototypes,
/// special dynamic properties missing from own slots, or absent properties.
#[inline]
pub fn resolve_unconditional_shape_prop(
    vm: &Vm,
    shape_id: u32,
    atom: Atom,
) -> Option<KnownSlotKind> {
    let sh = vm.heap.shapes.shapes.get(shape_id as usize)?;
    if sh.has_own_accessor {
        return None;
    }
    if let Some(slot) = sh.lookup(atom) {
        return Some(KnownSlotKind::from_own_slot(slot));
    }
    if is_special_prop(atom) {
        return None;
    }
    let (proto_oid, slot) = resolve_proto_slot_clean(vm, shape_id, atom)?;
    Some(KnownSlotKind::from_proto_slot(proto_oid, slot))
}

/// Variant of [`resolve_unconditional_shape_prop`] that also returns the live prototype slot
/// [`Value`] when resolved on a clean prototype chain (used by `micro_inline` to resolve depth-2
/// `this.method()` calls directly at compile time without needing `CallSiteFeedback`!).
#[inline]
pub fn resolve_unconditional_shape_prop_with_proto_val(
    vm: &Vm,
    shape_id: u32,
    atom: Atom,
) -> Option<(KnownSlotKind, Option<Value>)> {
    let sh = vm.heap.shapes.shapes.get(shape_id as usize)?;
    if sh.has_own_accessor {
        return None;
    }
    if let Some(slot) = sh.lookup(atom) {
        return Some((KnownSlotKind::from_own_slot(slot), None));
    }
    if is_special_prop(atom) {
        return None;
    }
    let (proto_oid, slot) = resolve_proto_slot_clean(vm, shape_id, atom)?;
    let val = vm.heap.get_slot(proto_oid, slot);
    Some((KnownSlotKind::from_proto_slot(proto_oid, slot), Some(val)))
}

/// Online fixed-size stack-allocated basic-block shape tracker (`O(1)` per operation,
/// ZERO heap allocations on hot queries).
#[derive(Debug, Clone, Copy)]
pub struct BbShapeTracker {
    entries: [Option<KnownRegInfo>; MAX_TRACKED_REGS],
    next_evict: u8,
}

impl Default for BbShapeTracker {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl BbShapeTracker {
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [None; MAX_TRACKED_REGS],
            next_evict: 0,
        }
    }

    /// Clear all tracked shapes at any basic-block merge / jump target.
    #[inline]
    pub fn reset_on_label(&mut self) {
        self.entries = [None; MAX_TRACKED_REGS];
        self.next_evict = 0;
    }

    /// Number of currently tracked registers (`0..=MAX_TRACKED_REGS`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.is_none())
    }

    /// Query the known shape info for `reg`, if any.
    #[inline]
    pub fn get(&self, reg: u16) -> Option<KnownRegInfo> {
        for e in self.entries.iter().flatten() {
            if e.reg == reg {
                return Some(*e);
            }
        }
        None
    }

    /// Record (or update) that `reg` is known to hold an object of `shape_id`.
    #[inline]
    pub fn seed_known_shape(&mut self, reg: u16, shape_id: u32, is_plain_clean: bool) {
        if shape_id == u32::MAX {
            self.on_reg_written(reg);
            return;
        }
        let info = KnownRegInfo {
            reg,
            shape_id,
            is_plain_clean,
        };
        let mut free_idx: Option<usize> = None;
        for (i, slot) in self.entries.iter_mut().enumerate() {
            match slot {
                Some(existing) if existing.reg == reg => {
                    *existing = info;
                    return;
                }
                None if free_idx.is_none() => free_idx = Some(i),
                _ => {}
            }
        }
        if let Some(idx) = free_idx {
            self.entries[idx] = Some(info);
        } else {
            let victim = (self.next_evict as usize) % MAX_TRACKED_REGS;
            self.entries[victim] = Some(info);
            self.next_evict = self.next_evict.wrapping_add(1);
        }
    }

    /// Invalidate `reg` whenever ANY instruction overwrites `dst == reg`.
    #[inline]
    pub fn on_reg_written(&mut self, reg: u16) {
        for slot in &mut self.entries {
            if let Some(existing) = slot {
                if existing.reg == reg {
                    *slot = None;
                    return;
                }
            }
        }
    }

    /// Propagate known shape from `src` to `dst` on `Op::Move`.
    #[inline]
    pub fn on_move(&mut self, dst: u16, src: u16) {
        if dst == src {
            return;
        }
        if let Some(src_info) = self.get(src) {
            self.seed_known_shape(dst, src_info.shape_id, src_info.is_plain_clean);
        } else {
            self.on_reg_written(dst);
        }
    }

    /// Soundly update tracked shapes after a shape-transitioning `SetProp` (`old_shape -> new_shape`)
    /// on `obj_reg`:
    /// - Any OTHER tracked register with `shape_id == old_shape` could alias `obj_reg` and is
    ///   invalidated immediately (registers with a distinct `shape_id != old_shape` cannot alias
    ///   `obj_reg` because one object cannot have two different shapes simultaneously!).
    /// - `obj_reg` itself is updated to `new_shape`.
    #[inline]
    pub fn on_set_prop_transition(&mut self, obj_reg: u16, old_shape: u32, new_shape: u32) {
        let mut obj_plain_clean = true;
        let mut found_obj = false;
        for slot in &mut self.entries {
            if let Some(existing) = slot {
                if existing.reg == obj_reg {
                    obj_plain_clean = existing.is_plain_clean;
                    existing.shape_id = new_shape;
                    found_obj = true;
                } else if existing.shape_id == old_shape {
                    // May alias `obj_reg` whose shape just transitioned!
                    *slot = None;
                }
            }
        }
        if !found_obj && new_shape != u32::MAX {
            self.seed_known_shape(obj_reg, new_shape, obj_plain_clean);
        }
    }

    /// Notification for an in-place same-shape `SetProp` overwrite on `obj_reg`.
    /// No object changed shape, so `obj_reg` and all other tracked registers stay valid.
    #[inline]
    pub fn on_set_prop_same_shape(&mut self, _obj_reg: u16) {}

    /// Conservatively clear all tracked shapes on arbitrary mutations, allocations, or JS calls.
    #[inline]
    pub fn on_arbitrary_mutation_or_call(&mut self) {
        self.reset_on_label();
    }

    /// Query whether `GetProp(obj_reg, atom)` can reuse a known clean shape directly.
    #[inline]
    pub fn lookup_prop(&self, vm: &Vm, obj_reg: u16, atom: Atom) -> PropCseAction {
        let Some(info) = self.get(obj_reg) else {
            return PropCseAction::Normal;
        };
        if !info.is_plain_clean {
            return PropCseAction::Normal;
        }
        let Some(kind) = resolve_unconditional_shape_prop(vm, info.shape_id, atom) else {
            return PropCseAction::Normal;
        };
        PropCseAction::ReuseKnownShape {
            shape_id: info.shape_id,
            kind,
            needs_proto_epoch: kind.needs_proto_epoch(),
        }
    }
}

// ============================================================================
// Control-Flow & Instruction Classification Helpers (Shared with `micro_inline`)
// ============================================================================

/// Extract the branch target PC of any jump or fused compare-and-jump instruction.
#[inline(always)]
pub fn jump_target(ins: Instr) -> Option<usize> {
    match ins.op {
        Op::Jump
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
        Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse => Some(ins.b as usize),
        _ => None,
    }
}

/// Compute `is_jump_target[pc]` for every instruction in `chunk.code` (including `PushHandler`
/// catch and finally landing pads).
pub fn compute_jump_targets(chunk: &Chunk) -> Vec<bool> {
    let code_len = chunk.code.len();
    let mut is_target = vec![false; code_len];
    for &ins in &chunk.code {
        if let Some(tgt) = jump_target(ins) {
            if tgt < code_len {
                is_target[tgt] = true;
            }
        }
        if ins.op == Op::PushHandler {
            if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                is_target[ins.a as usize] = true;
            }
            if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                is_target[ins.b as usize] = true;
            }
        }
    }
    is_target
}

/// Returns up to two registers written by `ins` (`(primary_dst, secondary_dst)`).
/// Every `Op` in `kodra_bytecode::Op` is handled explicitly.
#[inline]
pub fn instr_written_regs(ins: Instr) -> (Option<u16>, Option<u16>) {
    match ins.op {
        // Loads & moves
        Op::Move
        | Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::LoadArguments
        | Op::LoadSuperProto
        | Op::GetGlobal
        | Op::TypeofGlobal
        | Op::GetUpvalue
        // Arithmetic & bitwise & unary
        | Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Mod
        | Op::Pow
        | Op::AddIntImm
        | Op::Inc
        | Op::Dec
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::Ushr
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::Typeof
        // Comparisons
        | Op::Eq
        | Op::Neq
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Lt
        | Op::Lte
        | Op::Gt
        | Op::Gte
        | Op::In
        | Op::Instanceof
        // Objects, arrays & property loads/deletes
        | Op::NewObject
        | Op::NewObjectLiteral
        | Op::NewArray
        | Op::GetProp
        | Op::DeleteProp
        | Op::GetElem
        | Op::DeleteElem
        | Op::GetLength
        // Calls & closures
        | Op::CreateClosure
        | Op::Call
        | Op::CallThis
        | Op::CallSpread
        | Op::Construct
        | Op::ConstructSpread
        // Iteration & strings & async/gen/classes/modules
        | Op::ForInKeys
        | Op::IterInit
        | Op::ConcatStr
        | Op::Await
        | Op::WrapPromise
        | Op::Yield
        | Op::YieldStar
        | Op::CreateClass
        | Op::DynamicImport
        | Op::LoadImportMeta => (Some(ins.dst), None),

        // `LoadSuperCtor` writes `dst` on every sub-op except flags 4, 6, 32, 37 (DefinePrivate), 39 (SetPrivate).
        Op::LoadSuperCtor => {
            if matches!(ins.flags, 4 | 6 | 32 | 37 | 39) {
                (None, None)
            } else {
                (Some(ins.dst), None)
            }
        }

        // `IterNext` writes BOTH `dst` (value) and `b` (done boolean)!
        Op::IterNext => (Some(ins.dst), Some(ins.b)),

        // Instructions that NEVER write any register (`dst` is either read or unused).
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetUpvalue
        | Op::CloseUpvalues
        | Op::Jump
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish
        | Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::SetProp
        | Op::DefineProp
        | Op::SetElem
        | Op::Return
        | Op::ReturnUndefined
        | Op::PushHandler
        | Op::PopHandler
        | Op::Throw
        | Op::EndFinally
        | Op::IterClose
        | Op::RequireObjectCoercible
        | Op::DefineMethod
        | Op::DefineComputedProp => (None, None),
    }
}

/// Primary written register of `ins` (convenience wrapper over [`instr_written_regs`]).
#[inline]
pub fn instr_written_reg(ins: Instr) -> Option<u16> {
    instr_written_regs(ins).0
}

/// Returns `true` iff `ins` reads virtual register `reg`.
/// Exhaustive across every `kodra_bytecode::Op` and every `Op::LoadSuperCtor` sub-op (`0..=27`).
#[inline]
pub fn instr_reads_reg(ins: Instr, reg: u16) -> bool {
    match ins.op {
        Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::LoadArguments
        | Op::LoadSuperProto
        | Op::GetGlobal
        | Op::TypeofGlobal
        | Op::GetUpvalue
        | Op::NewObject
        | Op::CreateClosure
        | Op::Jump
        | Op::ReturnUndefined
        | Op::CloseUpvalues
        | Op::PushHandler
        | Op::PopHandler
        | Op::EndFinally
        | Op::LoadImportMeta => false,

        Op::LoadSuperCtor => match ins.flags {
            0 | 1 | 2 | 5 | 6 | 11 | 12 | 14 | 16 | 17 | 18 | 19 | 24 | 34 | 36 => false,
            3 | 4 | 8 | 9 | 10 | 13 | 20 | 21 | 27 | 35 => ins.a == reg,
            7 | 32 => ins.a == reg || ins.b == reg,
            15 | 22 | 25 => ins.dst == reg || ins.a == reg,
            23 | 26 => ins.dst == reg || ins.a == reg || ins.b == reg,
            37 => ins.dst == reg || ins.a == reg || ins.a.wrapping_add(1) == reg,
            38 | 40 => ins.a == reg || ins.a.wrapping_add(1) == reg,
            39 => {
                ins.dst == reg
                    || ins.dst.wrapping_add(1) == reg
                    || ins.dst.wrapping_add(2) == reg
            }
            _ => ins.dst == reg || ins.a == reg || ins.b == reg,
        },

        Op::Move
        | Op::AddIntImm
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::Typeof
        | Op::GetProp
        | Op::DeleteProp
        | Op::GetLength
        | Op::SetUpvalue
        | Op::RequireObjectCoercible
        | Op::Return
        | Op::Throw
        | Op::ForInKeys
        | Op::IterInit
        | Op::IterNext
        | Op::Await
        | Op::WrapPromise
        | Op::Yield
        | Op::YieldStar
        | Op::DynamicImport => ins.a == reg,

        Op::IterClose => ins.a == reg || ins.b == reg,

        Op::SetGlobal
        | Op::DefineGlobal
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish
        | Op::Inc
        | Op::Dec => ins.dst == reg,

        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Mod
        | Op::Pow
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::Ushr
        | Op::Eq
        | Op::Neq
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Lt
        | Op::Lte
        | Op::Gt
        | Op::Gte
        | Op::In
        | Op::Instanceof
        | Op::GetElem
        | Op::DeleteElem => ins.a == reg || ins.b == reg,

        Op::CreateClass => ins.a == reg || (ins.b != 0xFFFF && ins.b == reg),

        Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::SetProp
        | Op::DefineProp
        | Op::DefineMethod
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread => ins.dst == reg || ins.a == reg,

        Op::SetElem | Op::DefineComputedProp => {
            ins.dst == reg || ins.a == reg || ins.b == reg
        }

        Op::CallSpread => ins.a == reg || ins.b == reg || (ins.flags != 0 && ins.dst == reg),
        Op::ConstructSpread => ins.a == reg || ins.b == reg,

        Op::NewObjectLiteral => {
            reg >= ins.b && reg < ins.b.saturating_add(ins.flags as u16)
        }
        Op::NewArray | Op::ConcatStr => {
            reg >= ins.a && reg < ins.a.saturating_add(ins.b)
        }
        Op::Call | Op::Construct => {
            ins.a == reg || (reg >= ins.b && reg < ins.b.saturating_add(ins.flags as u16))
        }
        Op::CallThis => {
            ins.a == reg
                || ins.b == reg
                || (reg > ins.b && reg <= ins.b.saturating_add(ins.flags as u16))
        }
    }
}

/// Exact register-write predicate including multi-output `LoadSuperCtor` sub-ops (`16`, `27`).
#[inline]
pub fn instr_writes_reg(ins: Instr, reg: u16) -> bool {
    if ins.op == Op::LoadSuperCtor {
        return match ins.flags {
            4 | 6 | 8 | 10 | 11 | 15 | 19 | 25 | 26 | 32 => false,
            16 => ins.dst == reg || ins.a == reg,
            27 => reg >= ins.dst && reg < ins.dst.saturating_add(3),
            _ => ins.dst == reg,
        };
    }
    let (w0, w1) = instr_written_regs(ins);
    w0 == Some(reg) || w1 == Some(reg)
}

/// Returns `true` iff `ins` unconditionally mutates shapes/objects, invokes arbitrary JS,
/// handles exceptions, or allocates heap objects (which could reallocate `objects_ptr` under
/// `Vec` fallback) and therefore MUST invalidate all active basic-block CSE slots.
#[inline]
fn is_unconditional_cse_barrier(chunk: &Chunk, ins: Instr) -> bool {
    match ins.op {
        Op::Call
        | Op::CallThis
        | Op::CallSpread
        | Op::Construct
        | Op::ConstructSpread
        | Op::SetElem
        | Op::DeleteProp
        | Op::DeleteElem
        | Op::DefineProp
        | Op::DefineComputedProp
        | Op::DefineMethod
        | Op::ObjectSpread
        | Op::ArraySpread
        | Op::ArrayPush
        | Op::NewObject
        | Op::NewObjectLiteral
        | Op::NewArray
        | Op::CreateClosure
        | Op::CreateClass
        | Op::ConcatStr
        | Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetUpvalue
        | Op::ForInKeys
        | Op::IterInit
        | Op::IterNext
        | Op::IterClose
        | Op::PushHandler
        | Op::PopHandler
        | Op::Throw
        | Op::EndFinally
        | Op::Await
        | Op::WrapPromise
        | Op::Yield
        | Op::YieldStar
        | Op::DynamicImport
        | Op::LoadImportMeta
        | Op::LoadArguments
        | Op::LoadSuperProto => true,
        Op::LoadConst => matches!(
            chunk.consts.get(ins.get_u32() as usize),
            Some(Constant::RegExp(_, _) | Constant::Func(_))
        ),
        Op::LoadSuperCtor => !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20),
        _ => false,
    }
}

/// Returns `true` iff `ins` does not fall through to `pc + 1`.
#[inline]
fn is_unconditional_terminator(ins: Instr) -> bool {
    matches!(
        ins.op,
        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
    )
}

/// Returns `true` iff `ins` (which is NOT an unconditional CSE barrier) has a cold slow path
/// capable of invoking arbitrary JS (`valueOf`, `toString`, getters, Proxy traps, etc.) or
/// reallocating `objects`. When `true` and CSE slots are live across `pc`, `loop_compiler.rs`
/// clears the bits in `slow_clear_mask[pc]` on the cold slow path ONLY (zero hot-path cost!).
#[inline]
fn instr_may_run_js_on_slow_path(chunk: &Chunk, ins: Instr) -> bool {
    match ins.op {
        Op::Move
        | Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadThis
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Not
        | Op::Typeof
        | Op::Jump
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::CloseUpvalues
        | Op::RequireObjectCoercible
        | Op::Return
        | Op::ReturnUndefined => false,
        Op::LoadConst => !matches!(
            chunk.consts.get(ins.get_u32() as usize),
            Some(Constant::Float(_) | Constant::Str(_))
        ),
        Op::LoadSuperCtor => !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20),
        _ => true,
    }
}

/// Extract a verified monomorphic warm `GetProp` snapshot `(shape_id, KnownSlotKind)` from
/// `chunk.prop_ics[ic_idx]`, returning `None` if cold, polymorphic, megamorphic, accessor-tainted,
/// or stale.
#[inline]
pub(crate) fn inspect_mono_get_prop_ic(
    vm: &Vm,
    chunk: &Chunk,
    ic_idx: usize,
) -> Option<(u32, KnownSlotKind)> {
    let ic = chunk.prop_ics.get(ic_idx)?;
    if ic.shape_id == u32::MAX {
        return None;
    }
    let sh = vm.heap.shapes.shapes.get(ic.shape_id as usize)?;
    if ic.state == 1 {
        if !sh.has_own_accessor && sh.lookup(ic.atom) == Some(ic.slot) {
            return Some((ic.shape_id, KnownSlotKind::from_own_slot(ic.slot)));
        }
    } else if ic.state == 3
        && !sh.has_own_accessor
        && !is_special_prop(ic.atom)
        && ic.proto_obj != u32::MAX
    {
        if let Some((poid, slot)) = resolve_proto_slot_clean(vm, ic.shape_id, ic.atom) {
            if poid == ic.proto_obj && slot == ic.slot {
                return Some((ic.shape_id, KnownSlotKind::from_proto_slot(poid, slot)));
            }
        }
    }
    None
}

/// Verify whether `SetProp` at `ic_idx` is a warm monomorphic clean own writable overwrite
/// (`ic.state == 1`, `!sh.may_have_own_accessor(ic.atom)`, `sh.is_writable(slot)` — zero shape transition!).
#[inline]
fn inspect_mono_writable_set_prop_ic(
    vm: &Vm,
    chunk: &Chunk,
    ic_idx: usize,
) -> Option<(u32, KnownSlotKind)> {
    let ic = chunk.prop_ics.get(ic_idx)?;
    if ic.state != 1 || ic.shape_id == u32::MAX {
        return None;
    }
    let sh = vm.heap.shapes.shapes.get(ic.shape_id as usize)?;
    if sh.has_own_accessor {
        return None;
    }
    if sh.lookup(ic.atom) != Some(ic.slot) {
        return None;
    }
    if !sh.is_writable(ic.slot) {
        return None;
    }
    Some((ic.shape_id, KnownSlotKind::from_own_slot(ic.slot)))
}

// ============================================================================
// Static Pre-Pass 1: Simple `PropCseAction` Stream (`analyze_chunk_bb_cse`)
// ============================================================================

/// Fast `O(N)` (`< 3 µs`) basic-block shape CSE pre-pass over `chunk.code` simulating
/// [`BbShapeTracker`] against warm monomorphic `chunk.prop_ics` snapshots.
///
/// For code generation in `loop_compiler.rs` (which requires 100%-sound stack-cached verified
/// object pointers handling polymorphic slow paths), prefer [`analyze_chunk_cse_slots`].
pub fn analyze_chunk_bb_cse(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
) -> Vec<PropCseAction> {
    let code_len = chunk.code.len();
    let mut actions = vec![PropCseAction::Normal; code_len];
    let mut tracker = BbShapeTracker::new();

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            tracker.reset_on_label();
        }

        match ins.op {
            Op::Move => {
                tracker.on_move(ins.dst, ins.a);
            }
            Op::GetProp => {
                let obj_reg = ins.a;
                let dst = ins.dst;
                let ic_idx = ins.b as usize;
                if let Some(ic) = chunk.prop_ics.get(ic_idx) {
                    let action = tracker.lookup_prop(vm, obj_reg, ic.atom);
                    if action != PropCseAction::Normal {
                        // Avoid mispredicting if warm IC explicitly proved a different mono shape.
                        let ic_conflicts = (ic.state == 1 || ic.state == 3)
                            && ic.shape_id != u32::MAX
                            && matches!(
                                action,
                                PropCseAction::ReuseKnownShape { shape_id, .. }
                                    if shape_id != ic.shape_id
                            );
                        if !ic_conflicts {
                            actions[pc] = action;
                        }
                    } else if let Some((shape_id, _)) = inspect_mono_get_prop_ic(vm, chunk, ic_idx)
                    {
                        tracker.seed_known_shape(obj_reg, shape_id, true);
                    }
                }
                tracker.on_reg_written(dst);
            }
            Op::SetProp => {
                let ic_idx = ins.b as usize;
                if inspect_mono_writable_set_prop_ic(vm, chunk, ic_idx).is_some() {
                    tracker.on_set_prop_same_shape(ins.dst);
                } else {
                    tracker.on_arbitrary_mutation_or_call();
                }
            }
            _ if is_unconditional_cse_barrier(chunk, ins) => {
                tracker.on_arbitrary_mutation_or_call();
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                if let Some(r) = w0 {
                    tracker.on_reg_written(r);
                }
                if let Some(r) = w1 {
                    tracker.on_reg_written(r);
                }
            }
        }

        if is_unconditional_terminator(ins) {
            tracker.reset_on_label();
        }
    }

    actions
}

// ============================================================================
// Static Pre-Pass 2: 100%-Sound Stack-Pointer Slot Planner (`CseSlotPlan`)
// ============================================================================

/// Per-PC instruction emitted by [`analyze_chunk_cse_slots`] for direct drop-in emission
/// in `loop_compiler.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CseSlotOp {
    /// No CSE state change at this PC.
    Normal,
    /// Monomorphic `GetProp` #1 starting a `ShapeGroup` in stack slot `slot` (`0..4`).
    /// - Fast path (`shape == shape_id`): stores verified `&objects[oid]` (`RDX`) into
    ///   `[Rsp + CSE_PTR_OFF + slot * 16]`. When `cache_ov_max_idx` is `Some(max_ov)`, also
    ///   resolves `ov_data_ptr` and checks `hdr.len > max_ov` ONCE, caching `ov_data_ptr` at
    ///   `[Rsp + CSE_PTR_OFF + slot * 16 + 8]`.
    /// - Cold slow path (`shape != shape_id`): stores `0` into BOTH `+0` and `+8`.
    /// - If `require_plain_kind` is `true`, the fast path MUST check `obj.kind == ObjKind::Plain`
    ///   (because at least one access in the group touches a special prop like `length`/`name`/`size`).
    StartGroup {
        slot: u8,
        shape_id: u32,
        kind: KnownSlotKind,
        needs_proto_epoch: bool,
        require_plain_kind: bool,
        cache_ov_max_idx: Option<u32>,
    },
    /// Subsequent `GetProp` #2..#K on the same object & shape in the same basic block!
    /// Emits 3-instruction fast path:
    ///   `mov rdx, [rsp + CSE_PTR_OFF + slot * 16]`
    ///   `test rdx, rdx; jz slow_ic`
    ///   `mov rax, [rdx + byte_off]` (or direct `[ov_data_ptr + byte_off]` when `ov_ptr_cached`!).
    UseGroup {
        slot: u8,
        shape_id: u32,
        kind: KnownSlotKind,
        needs_proto_epoch: bool,
        ov_ptr_cached: bool,
    },
    /// Polymorphic 2..3-way clean own-slot `GetProp` #1 starting a `PolyTableCSE` group
    /// in stack slot `slot` (`0..4`, 16B: `ptr @ +0`, `way ∈ {0,1,2} @ +8`).
    /// Bit `i` of `is_ov_mask` indicates whether way `i` is an overflow slot (`offs[i] = ov_idx`)
    /// or an inline slot (`offs[i] = 16 + slot * 8`), supporting mixed inline/overflow shapes!
    StartPolyGroup {
        slot: u8,
        count: u8,
        shapes: [u32; 3],
        is_ov_mask: u8,
        offs: [u8; 3],
        require_plain_kind: bool,
    },
    /// Subsequent `GetProp` #2..#K on the same polymorphic object (`0` tag/kind checks, direct
    /// slot/overflow load indexed by the cached `way ∈ {0, 1, 2}` from `StartPolyGroup`!).
    UsePolyGroup {
        slot: u8,
        count: u8,
        is_ov_mask: u8,
        offs: [u8; 3],
    },
    /// Redundant `GetProp(dst, obj, atom)` in the same basic block where `(slot, atom)` was
    /// ALREADY loaded into `src_reg` with no intervening `SetProp`/mutation/overwrite!
    /// Guards `[Rsp + cse_off + slot*16] != 0` and copies `src_reg -> dst` in 1 L1 move!
    UseCachedProp {
        slot: u8,
        src_reg: u16,
    },
    /// Monomorphic clean writable in-place `SetProp` (`ic.state == 1`, zero shape transition!).
    /// - Fast path preserves all active CSE slots at ZERO extra cost; when `ov_ptr_cached` is
    ///   `true`, stores straight into `[ov_data_ptr + byte_off]` using cached `cse_slot`.
    /// - Cold slow path zeroes every slot bit set in `clear_mask_on_slow`.
    SetPropFastPreserve {
        shape_id: u32,
        kind: KnownSlotKind,
        clear_mask_on_slow: u8,
        cse_slot: Option<u8>,
        ov_ptr_cached: bool,
    },
    /// Register overwrite that killed the last live alias of `slot`.
    InvalidateSlot(u8),
    /// Basic-block mutation / call / barrier invalidating all active CSE slots.
    InvalidateAll,
}

/// Live CSE slot proving a `CallThis` receiver's verified `&objects[oid]` pointer and
/// shape (or polymorphic way `0..count`) at `call_pc`, enabling `emit_inlined_call` to
/// dispatch 1..3-way `ReceiverShapeMethod` branches with ZERO tag/kind/oid/shape checks!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallRecvCse {
    pub slot: u8,
    pub count: u8,
    pub shapes: [u32; 3],
}

/// One property access requirement `(atom, kind, is_write)` belonging to a monomorphic
/// `StartGroup`, used at runtime to self-heal `StartGroup` to compatible descendant shapes
/// (e.g. a class lazily adding a field mid-run: `S_old -> S_new`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CseGroupMember {
    pub atom: Atom,
    pub kind: KnownSlotKind,
    pub is_write: bool,
}

/// Complete compatibility descriptor for one committed monomorphic `StartGroup` at `start_pc`.
#[derive(Debug, Clone, Default)]
pub struct CseGroupInfo {
    pub start_pc: usize,
    pub init_shape: u32,
    pub require_plain_kind: bool,
    pub has_proto_member: bool,
    pub members: Vec<CseGroupMember>,
    pub call_pcs: Vec<usize>,
}

/// Complete `O(N)` basic-block CSE plan ready for drop-in emission in `loop_compiler.rs`.
#[derive(Debug, Clone, Default)]
pub struct CseSlotPlan {
    /// One [`CseSlotOp`] per bytecode instruction `0..chunk.code.len()`.
    pub ops: Vec<CseSlotOp>,
    /// Per-PC bitmask (`bit s` for slot `0..4`) of active CSE slots that MUST be zeroed if `pc`
    /// takes a cold slow path capable of invoking arbitrary JS (getters, `valueOf`, Proxy traps).
    /// Zero on hot paths; zero when no CSE group is live across `pc`!
    pub slow_clear_mask: Vec<u8>,
    /// Live receiver CSE slot info at pure inlined `CallThis` PCs (`(call_pc, CallRecvCse)`).
    pub call_recv_cse: Vec<(usize, CallRecvCse)>,
    /// Compatibility info per committed monomorphic `StartGroup` for self-healing shape checks.
    pub group_infos: Vec<CseGroupInfo>,
    /// Number of stack pointer slots (`0..=MAX_CSE_SLOTS`) required by this chunk.
    /// Zero when `total_reuses == 0` (so chunks with no CSE groups reserve 0 extra stack bytes!).
    pub num_slots: u8,
    /// Total `UseGroup` eliminations discovered across the chunk.
    pub total_reuses: usize,
}

impl CseSlotPlan {
    #[inline]
    pub fn has_groups(&self) -> bool {
        self.total_reuses > 0
    }

    #[inline]
    pub fn call_recv_cse_at(&self, call_pc: usize) -> Option<CallRecvCse> {
        self.call_recv_cse
            .iter()
            .find(|&&(pc, _)| pc == call_pc)
            .map(|&(_, info)| info)
    }

    #[inline]
    pub fn group_info_at(&self, start_pc: usize) -> Option<&CseGroupInfo> {
        self.group_infos.iter().find(|g| g.start_pc == start_pc)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CseOrigin {
    None,
    This,
    Upvalue(u16),
}

#[derive(Clone, Copy)]
struct ActiveCseSlot {
    group_id: usize,
    shape_id: u32,
    /// `0` = monomorphic (`shape_id`); `2..=3` = polymorphic (`poly_shapes[..poly_count]`).
    poly_count: u8,
    poly_shapes: [u32; 3],
    /// Canonical invariant origin (`This` or `Upvalue(u)`) allowing subsequent `Op::LoadThis` /
    /// `Op::GetUpvalue(u)` loads into ANY register to rejoin this CSE slot without killing it!
    origin: CseOrigin,
    /// Virtual registers currently aliasing this verified `&objects[oid]` pointer.
    regs: [Option<u16>; 4],
    /// Already-loaded own data properties `(atom, value_reg)` valid until any `SetProp`/write.
    cached_props: [Option<(Atom, u16)>; 4],
    /// Monotonic touch tick for LRU eviction when > 4 objects are simultaneously live.
    last_touch: u32,
}

impl ActiveCseSlot {
    #[inline]
    fn find_cached_prop(&self, atom: Atom) -> Option<u16> {
        for entry in &self.cached_props {
            if let Some((a, r)) = *entry {
                if a == atom {
                    return Some(r);
                }
            }
        }
        None
    }

    #[inline]
    fn record_cached_prop(&mut self, atom: Atom, reg: u16) {
        for entry in &mut self.cached_props {
            if let Some((a, _)) = *entry {
                if a == atom {
                    *entry = Some((atom, reg));
                    return;
                }
            }
        }
        for entry in &mut self.cached_props {
            if entry.is_none() {
                *entry = Some((atom, reg));
                return;
            }
        }
    }

    #[inline]
    fn invalidate_cached_reg(&mut self, reg: u16) {
        for entry in &mut self.cached_props {
            if let Some((_, r)) = *entry {
                if r == reg {
                    *entry = None;
                }
            }
        }
    }

    #[inline]
    fn clear_cached_props(&mut self) {
        self.cached_props = [None; 4];
    }
}

impl ActiveCseSlot {
    #[inline]
    fn contains_reg(&self, reg: u16) -> bool {
        self.regs.iter().any(|&r| r == Some(reg))
    }

    #[inline]
    fn add_reg(&mut self, reg: u16) {
        if self.contains_reg(reg) {
            return;
        }
        for r in &mut self.regs {
            if r.is_none() {
                *r = Some(reg);
                return;
            }
        }
        // For invariant `This`/`Upvalue` slots whose alias table filled up, evict slot 0 so
        // the freshly loaded `LoadThis`/`GetUpvalue` register is always tracked!
        if self.origin != CseOrigin::None {
            self.regs[0] = Some(reg);
        }
    }

    /// Remove `reg` from this slot's alias list. Returns `true` if `reg` was present AND no live
    /// aliases remain (never kills invariant `This`/`Upvalue` slots whose stack pointer stays live!).
    #[inline]
    fn remove_reg(&mut self, reg: u16) -> bool {
        let mut removed = false;
        let mut any_left = false;
        for r in &mut self.regs {
            if *r == Some(reg) {
                *r = None;
                removed = true;
            } else if r.is_some() {
                any_left = true;
            }
        }
        removed && !any_left && self.origin == CseOrigin::None
    }
}

#[derive(Clone, Copy)]
struct GroupRecord {
    start_pc: usize,
    last_use_pc: usize,
    slot: u8,
    use_count: usize,
    require_plain_kind: bool,
    ov_access_count: usize,
    max_ov_idx: Option<u32>,
    set_prop_ov_uses: usize,
    last_set_prop_ov_pc: usize,
    set_prop_inline_uses: usize,
    last_set_prop_inline_pc: usize,
}

/// Analyze `chunk` in `O(N)` (`< 3 µs`) and assign up to [`MAX_CSE_SLOTS`] (`4`) concurrent
/// stack-cached verified object pointer slots per basic block.
///
/// Guarantees:
/// - Only emits `StartGroup` when at least one subsequent `UseGroup` actually reuses it (`use_count >= 1`).
/// - Invalidates all slots at every jump target, unconditional terminator, allocation, call,
///   non-monomorphic `SetProp`, `SetElem`, `DeleteProp`, `DefineProp`, `ObjectSpread`, `Throw`,
///   and `PushHandler`.
/// - Preserves live slots across clean monomorphic writable `SetProp` overwrites (`ic.state == 1`)
///   on the fast path while recording `clear_mask_on_slow` for 100% soundness on slow paths.
/// - Computes exact `slow_clear_mask[pc]` so any cold slow path (getter, `valueOf`, Proxy)
///   between `start_pc` and `last_use_pc` zeroes all live slots!
pub fn analyze_chunk_cse_slots(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
) -> CseSlotPlan {
    analyze_chunk_cse_slots_extended(vm, chunk, is_jump_target, None, None, false)
}

/// Variant of [`analyze_chunk_cse_slots`] accepting an optional slice `pure_inlined_calls`
/// marking `Call` / `CallThis` PCs that `micro_inline` will inline into strictly non-mutating
/// scalar bodies (allowing CSE slots to stay live across pure inlined calls such as
/// `this.computeFee(e.amountCents, cfg.feeBps)`!).
pub fn analyze_chunk_cse_slots_with_pure_calls(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    pure_inlined_calls: Option<&[bool]>,
) -> CseSlotPlan {
    analyze_chunk_cse_slots_extended(vm, chunk, is_jump_target, pure_inlined_calls, None, false)
}

/// Inspect a warm 2..3-way clean own-slot polymorphic `GetProp` IC (`state == 4`), returning
/// `(count, shapes, is_ov_mask, offs)` where bit `i` of `is_ov_mask` indicates whether way `i`
/// is an overflow slot (`ov_idx < 256`) or an inline slot (`byte_off = 16 + slot*8`).
#[inline]
fn inspect_poly_get_prop_ic(
    vm: &Vm,
    chunk: &Chunk,
    ic_idx: usize,
) -> Option<(u8, [u32; 3], u8, [u8; 3])> {
    let ic = chunk.prop_ics.get(ic_idx)?;
    if ic.state != 4 {
        return None;
    }
    let n = (ic.pic_len as usize).min(4);
    if n < 2 || n > 3 {
        return None;
    }
    let mut shapes = [0u32; 3];
    let mut offs = [0u8; 3];
    let mut is_ov_mask = 0u8;
    for i in 0..n {
        let e = ic.entries[i];
        if e.shape_id == u32::MAX || e.kind != 1 {
            return None;
        }
        if shapes[..i].contains(&e.shape_id) {
            return None;
        }
        let sh = vm.heap.shapes.shapes.get(e.shape_id as usize)?;
        if sh.may_have_own_accessor(ic.atom) || sh.lookup(ic.atom) != Some(e.slot) {
            return None;
        }
        let val = if (e.slot as usize) < INLINE_SLOTS {
            (16u32 + (e.slot as u32) * 8) as u8
        } else {
            let ov_idx = (e.slot as usize) - INLINE_SLOTS;
            if ov_idx >= 256 {
                return None;
            }
            is_ov_mask |= 1u8 << i;
            ov_idx as u8
        };
        shapes[i] = e.shape_id;
        offs[i] = val;
    }
    Some((n as u8, shapes, is_ov_mask, offs))
}

/// Resolve `atom` across all `count` shapes of an active `PolyGroup` into per-way `OwnInline`
/// byte offsets or `OwnOverflow` indices (`is_ov_mask` bit `i` marks overflow way `i`).
#[inline]
fn resolve_poly_shapes_prop(
    vm: &Vm,
    count: u8,
    shapes: [u32; 3],
    atom: Atom,
) -> Option<(u8, [u8; 3])> {
    let n = count as usize;
    let mut offs = [0u8; 3];
    let mut is_ov_mask = 0u8;
    for i in 0..n {
        let kind = resolve_unconditional_shape_prop(vm, shapes[i], atom)?;
        let val = match kind {
            KnownSlotKind::OwnInline { byte_off } if (0..256).contains(&byte_off) => {
                byte_off as u8
            }
            KnownSlotKind::OwnOverflow { ov_idx, .. } if ov_idx < 256 => {
                is_ov_mask |= 1u8 << i;
                ov_idx as u8
            }
            _ => return None,
        };
        offs[i] = val;
    }
    Some((is_ov_mask, offs))
}

/// Sound purity classification for a `Call` / `CallThis` PC with respect to `BB-ShapeCSE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CallPurity {
    /// Unknown or potentially mutating call: invalidates all active CSE slots.
    #[default]
    Impure,
    /// Verified pure inlined JS callee: preserves active CSE slots and records `CallRecvCse`
    /// when receiver is already cached in a CSE slot (slow paths still clear via `slow_clear_mask`).
    PureInlined,
    /// Verified pure built-in native call (`Map.prototype.{get,has}`, `Set.prototype.has`,
    /// `RegExp.prototype.test`, `String.prototype.charCodeAt`, `Math.*`, `Number.is*`,
    /// `Array.isArray`): preserves active CSE slots on unrelated receivers while recording
    /// `slow_clear_mask[pc]` so any cold fallback (`valueOf` / monkey-patch) clears them cleanly.
    PureNative,
}

/// Returns `true` iff `name` is a strictly pure `Math.*` numerical method.
#[inline]
fn is_pure_math_method(name: &str) -> bool {
    matches!(
        name,
        "floor"
            | "ceil"
            | "round"
            | "trunc"
            | "abs"
            | "min"
            | "max"
            | "sqrt"
            | "pow"
            | "sin"
            | "cos"
            | "tan"
            | "log"
            | "log2"
            | "log10"
            | "exp"
            | "imul"
            | "clz32"
            | "fround"
            | "sign"
            | "hypot"
            | "cbrt"
            | "atan"
            | "atan2"
            | "asin"
            | "acos"
            | "sinh"
            | "cosh"
            | "tanh"
            | "expm1"
            | "log1p"
    )
}

#[inline]
fn verify_clean_proto_native(vm: &Vm, proto_oid: u32, atom: Atom, expected_oid: u32) -> bool {
    if proto_oid == INVALID_OBJ || expected_oid == INVALID_OBJ {
        return false;
    }
    let Some(pobj) = vm.heap.objects.get(proto_oid as usize) else {
        return false;
    };
    if (pobj.flags & FLAG_GC_FREE) != 0 || (pobj.flags & FLAG_IS_PROTO) == 0 {
        return false;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(proto_oid, atom)) {
        return false;
    }
    vm.heap.get_own_prop(proto_oid, atom) == Some(Value::from_obj_id(expected_oid))
}

#[inline]
fn verify_clean_global_obj_native(
    vm: &Vm,
    global_name: &str,
    prop_atom: Atom,
    expected_oid: Option<u32>,
) -> bool {
    let Some(g_atom) = vm.interner.lookup(global_name) else {
        return false;
    };
    let Some(g_val) = vm.get_global(g_atom) else {
        return false;
    };
    let Some(g_oid) = g_val.as_obj_id() else {
        return false;
    };
    let Some(g_obj) = vm.heap.objects.get(g_oid as usize) else {
        return false;
    };
    if (g_obj.flags & FLAG_GC_FREE) != 0 {
        return false;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(g_oid, prop_atom)) {
        return false;
    }
    let Some(fn_val) = vm.heap.get_own_prop(g_oid, prop_atom) else {
        return false;
    };
    let Some(fn_oid) = fn_val.as_obj_id() else {
        return false;
    };
    if let Some(exp) = expected_oid {
        if exp == INVALID_OBJ || fn_oid != exp {
            return false;
        }
    }
    vm.heap
        .objects
        .get(fn_oid as usize)
        .is_some_and(|o| (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::NativeFn)
}

#[inline]
fn ic_matches_only_proto(ic: &PropIc, expected_proto: u32) -> bool {
    if expected_proto == INVALID_OBJ {
        return false;
    }
    if ic.state == 3 {
        return ic.proto_obj == expected_proto;
    }
    if ic.state == 4 && ic.pic_len > 0 {
        let n = (ic.pic_len as usize).min(ic.entries.len());
        return ic.entries[..n]
            .iter()
            .all(|e| e.kind == 3 && e.proto_obj == expected_proto);
    }
    false
}

/// Find the preceding `GetProp(fn_reg, recv_reg, ic_idx)` in the same basic block feeding
/// `CallThis` at `call_pc` (window `<= 24` ops, stops on jump targets / jumps / writes to
/// `fn_reg` or `recv_reg`).
fn find_bb_linked_get_prop(
    code: &[Instr],
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
    recv_reg: u16,
) -> Option<(usize, usize)> {
    let start = call_pc.saturating_sub(24);
    let mut pc = call_pc;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = code[pc];
        if ins.op == Op::GetProp && ins.dst == fn_reg && ins.a == recv_reg {
            return Some((pc, ins.b as usize));
        }
        if jump_target(ins).is_some()
            || instr_writes_reg(ins, fn_reg)
            || instr_writes_reg(ins, recv_reg)
        {
            return None;
        }
    }
    None
}

/// Find a preceding `GetGlobal(target_reg, atom)` in the same basic block before `before_pc`.
fn find_bb_linked_get_global(
    code: &[Instr],
    is_jump_target: &[bool],
    before_pc: usize,
    target_reg: u16,
) -> Option<Atom> {
    let start = before_pc.saturating_sub(24);
    let mut pc = before_pc;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = code[pc];
        if ins.op == Op::GetGlobal && ins.dst == target_reg {
            return Some(Atom(ins.get_u32()));
        }
        if jump_target(ins).is_some() || instr_writes_reg(ins, target_reg) {
            return None;
        }
    }
    None
}

/// Classify a single `Call` / `CallThis` instruction at `call_pc` as a verified pure built-in
/// native call (`Map.prototype.{get,has}`, `Set.prototype.has`, `RegExp.prototype.test`,
/// `String.prototype.charCodeAt`, `Math.*`, `Number.is*`, `Array.isArray`).
///
/// Soundness: only returns `true` when the built-in object/prototype slot is currently unmodified
/// in `vm`, AND `plan_bb_cse_with_purity` unconditionally sets `slow_clear_mask[call_pc]` so any
/// runtime slow-path fallback (monkey-patch, non-primitive `valueOf`, wrong receiver kind) clears
/// all live CSE slots before returning!
pub fn classify_pure_native_call_at(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
) -> bool {
    let Some(&ins) = chunk.code.get(call_pc) else {
        return false;
    };
    match ins.op {
        Op::CallThis => {
            let fn_reg = ins.a;
            let recv_reg = ins.b;
            let Some((get_pc, ic_idx)) =
                find_bb_linked_get_prop(&chunk.code, is_jump_target, call_pc, fn_reg, recv_reg)
            else {
                return false;
            };
            let Some(ic) = chunk.prop_ics.get(ic_idx) else {
                return false;
            };
            let prop_name = vm.interner.resolve(ic.atom);

            // 1. Static built-in object calls (`Math.*`, `Number.is*`, `Array.isArray`).
            if let Some(g_atom) =
                find_bb_linked_get_global(&chunk.code, is_jump_target, get_pc, recv_reg)
            {
                match vm.interner.resolve(g_atom) {
                    "Math" if is_pure_math_method(prop_name) => {
                        return verify_clean_global_obj_native(vm, "Math", ic.atom, None);
                    }
                    "Number"
                        if matches!(
                            prop_name,
                            "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"
                        ) =>
                    {
                        return verify_clean_global_obj_native(vm, "Number", ic.atom, None);
                    }
                    "Array" if prop_name == "isArray" => {
                        return verify_clean_global_obj_native(
                            vm,
                            "Array",
                            ic.atom,
                            Some(vm.orig_array_is_array_oid),
                        );
                    }
                    _ => {}
                }
            }

            // 2. Prototype built-in method calls (`Map.get`/`has`, `Set.has`, `RegExp.test`, `String.charCodeAt`).
            match prop_name {
                "get" => {
                    ic_matches_only_proto(ic, vm.heap.map_proto)
                        && verify_clean_proto_native(
                            vm,
                            vm.heap.map_proto,
                            ic.atom,
                            vm.orig_map_get_oid,
                        )
                }
                "has" => {
                    (ic_matches_only_proto(ic, vm.heap.map_proto)
                        && verify_clean_proto_native(
                            vm,
                            vm.heap.map_proto,
                            ic.atom,
                            vm.orig_map_has_oid,
                        ))
                        || (ic_matches_only_proto(ic, vm.heap.set_proto)
                            && verify_clean_proto_native(
                                vm,
                                vm.heap.set_proto,
                                ic.atom,
                                vm.orig_set_has_oid,
                            ))
                }
                "test" => {
                    ic_matches_only_proto(ic, vm.heap.regexp_proto)
                        && verify_clean_proto_native(
                            vm,
                            vm.heap.regexp_proto,
                            ic.atom,
                            vm.orig_regexp_test_oid,
                        )
                }
                "charCodeAt" => {
                    // Primitive strings do not populate plain-shape `PropIc` (`ic.state == 0`),
                    // while boxed `String` objects populate `ic.state == 3` on `string_proto`.
                    (ic.state == 0 || ic_matches_only_proto(ic, vm.heap.string_proto))
                        && verify_clean_proto_native(
                            vm,
                            vm.heap.string_proto,
                            ic.atom,
                            vm.orig_str_char_code_at_oid,
                        )
                }
                _ => false,
            }
        }
        Op::Call => {
            let fn_reg = ins.a;
            if let Some(g_atom) =
                find_bb_linked_get_global(&chunk.code, is_jump_target, call_pc, fn_reg)
            {
                if matches!(vm.interner.resolve(g_atom), "isNaN" | "isFinite") {
                    if let Some(val) = vm.get_global(g_atom) {
                        if let Some(oid) = val.as_obj_id() {
                            return vm.heap.objects.get(oid as usize).is_some_and(|o| {
                                (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::NativeFn
                            });
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Scan `chunk` in `O(N)` and return a per-PC bitvec marking verified pure built-in native calls
/// that preserve `BB-ShapeCSE` slots on unrelated receivers.
pub fn detect_pure_native_calls(vm: &Vm, chunk: &Chunk, is_jump_target: &[bool]) -> Vec<bool> {
    let mut out = vec![false; chunk.code.len()];
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if matches!(ins.op, Op::Call | Op::CallThis) {
            out[pc] = classify_pure_native_call_at(vm, chunk, is_jump_target, pc);
        }
    }
    out
}

/// Full-featured CSE slot planner for `loop_compiler.rs` (preserves existing signature!).
/// Delegates directly to [`plan_bb_cse_with_purity`].
pub fn analyze_chunk_cse_slots_extended(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    pure_inlined_calls: Option<&[bool]>,
    skip_get_props: Option<&[bool]>,
    propagate_single_pred_fwd: bool,
) -> CseSlotPlan {
    plan_bb_cse_with_purity(
        vm,
        chunk,
        is_jump_target,
        pure_inlined_calls,
        None,
        skip_get_props,
        propagate_single_pred_fwd,
    )
}

/// Convenience wrapper accepting a unified per-PC [`CallPurity`] table.
pub fn plan_bb_cse_with_call_purity(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_purity: &[CallPurity],
    skip_get_props: Option<&[bool]>,
    propagate_single_pred_fwd: bool,
) -> CseSlotPlan {
    let len = chunk.code.len();
    let mut pure_inlined = vec![false; len];
    let mut pure_native = vec![false; len];
    let mut any_inlined = false;
    let mut any_native = false;
    for (pc, &p) in call_purity.iter().enumerate().take(len) {
        match p {
            CallPurity::PureInlined => {
                pure_inlined[pc] = true;
                any_inlined = true;
            }
            CallPurity::PureNative => {
                pure_native[pc] = true;
                any_native = true;
            }
            CallPurity::Impure => {}
        }
    }
    plan_bb_cse_with_purity(
        vm,
        chunk,
        is_jump_target,
        any_inlined.then_some(pure_inlined.as_slice()),
        any_native.then_some(pure_native.as_slice()),
        skip_get_props,
        propagate_single_pred_fwd,
    )
}

/// Full-featured CSE slot planner with **Pure-Native CSE Preservation**:
/// - `pure_inlined_calls`: preserves live CSE slots across pure inlined `Call`/`CallThis` PCs
///   (and records `CallRecvCse` when receiver is cached in a CSE slot).
/// - `pure_native_calls`: preserves live CSE slots on unrelated receivers across verified pure
///   built-in native calls (`Map.prototype.get`, `Set.prototype.has`, `RegExp.prototype.test`,
///   `String.prototype.charCodeAt`, `Math.*`, `Number.is*`, `Array.isArray`), invalidating only
///   `ins.dst` (and any slot aliasing the native receiver itself) while automatically setting
///   `slow_clear_mask[pc]` so cold fallbacks clear all live slots!
/// - `skip_get_props`: skips fused `GetProp` PCs eliminated by `micro_inline`.
/// - `propagate_single_pred_fwd`: soundly propagates live CSE slots across forward
///   single-predecessor `else` / `else if` targets.
pub fn plan_bb_cse_with_purity(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    pure_inlined_calls: Option<&[bool]>,
    pure_native_calls: Option<&[bool]>,
    skip_get_props: Option<&[bool]>,
    propagate_single_pred_fwd: bool,
) -> CseSlotPlan {
    plan_bb_cse_with_purity_and_captured(
        vm,
        chunk,
        is_jump_target,
        pure_inlined_calls,
        pure_native_calls,
        skip_get_props,
        None,
        propagate_single_pred_fwd,
    )
}

/// Infer a unique dominant clean `shape_id` for `this` (`Op::LoadThis`, when `!chunk.is_derived_ctor`)
/// and for `upvalue[0]` (`Op::GetUpvalue(0)`, e.g. ESM `module_env`) from already-warmed
/// monomorphic `GetProp`/`SetProp` ICs (`state == 1 | 3`) in `chunk`.
///
/// 100% sound: every consumer still emits an explicit runtime `obj.shape == shape_id` guard;
/// this merely lets cold branches of large class methods (`Parser.prototype`, `Tokenizer.prototype`)
/// and ESM functions compile directly to monomorphic/CSE slot loads instead of bouncing through
/// `get_prop_thunk` / `set_prop_thunk` forever!
pub fn infer_dominant_origin_shapes(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
) -> (Option<u32>, Option<u32>) {
    let n_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
    if n_regs == 0 || chunk.prop_ics.is_empty() {
        return (None, None);
    }
    let allow_this = !chunk.is_derived_ctor;
    let has_set_uv0 = chunk
        .code
        .iter()
        .any(|ins| ins.op == Op::SetUpvalue && ins.dst == 0);

    // Precompute single-assignment entry-block invariant `this` / `upvalue[0]` registers so
    // jump targets (loops / branches) never wipe a local register written only once at entry!
    let mut write_cnt = vec![0u32; n_regs];
    let mut first_def_orig = vec![CseOrigin::None; n_regs];
    let mut in_entry = true;
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if pc > 0 && is_jump_target.get(pc).copied().unwrap_or(false) {
            in_entry = false;
        }
        let (w0, w1) = instr_written_regs(ins);
        if let Some(r) = w0 {
            let ri = r as usize;
            if ri < n_regs {
                write_cnt[ri] = write_cnt[ri].saturating_add(1);
                if write_cnt[ri] == 1 && in_entry {
                    if ins.op == Op::LoadThis && allow_this {
                        first_def_orig[ri] = CseOrigin::This;
                    } else if ins.op == Op::GetUpvalue && ins.a == 0 && !has_set_uv0 {
                        first_def_orig[ri] = CseOrigin::Upvalue(0);
                    }
                } else {
                    first_def_orig[ri] = CseOrigin::None;
                }
            }
        }
        if let Some(r) = w1 {
            let ri = r as usize;
            if ri < n_regs {
                write_cnt[ri] = write_cnt[ri].saturating_add(1);
                first_def_orig[ri] = CseOrigin::None;
            }
        }
        if in_entry && jump_target(ins).is_some() {
            in_entry = false;
        }
    }
    let mut inv_orig = vec![CseOrigin::None; n_regs];
    let mut inv_active_after = vec![usize::MAX; n_regs];
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if matches!(ins.op, Op::LoadThis | Op::GetUpvalue) {
            let ri = ins.dst as usize;
            if ri < n_regs && write_cnt[ri] == 1 && first_def_orig[ri] != CseOrigin::None {
                inv_orig[ri] = first_def_orig[ri];
                inv_active_after[ri] = pc;
            }
        }
    }

    let mut reg_orig = vec![CseOrigin::None; n_regs];
    struct ShapeVotes {
        buckets: [(u32, u32); 4],
        total: u32,
        disabled: bool,
    }
    impl ShapeVotes {
        const fn new() -> Self {
            Self {
                buckets: [(u32::MAX, 0); 4],
                total: 0,
                disabled: false,
            }
        }
        fn observe(&mut self, vm: &Vm, sid: u32, weight: u32) {
            if self.disabled || sid == u32::MAX {
                return;
            }
            let ok = vm
                .heap
                .shapes
                .shapes
                .get(sid as usize)
                .is_some_and(|sh| !sh.has_own_accessor);
            if !ok {
                return;
            }
            self.total = self.total.saturating_add(weight);
            for b in &mut self.buckets {
                if b.0 == sid {
                    b.1 = b.1.saturating_add(weight);
                    return;
                }
                if b.0 == u32::MAX {
                    *b = (sid, weight);
                    return;
                }
            }
        }
        fn dominant(&self) -> Option<u32> {
            if self.disabled || self.total == 0 {
                return None;
            }
            let mut best = (u32::MAX, 0u32);
            let mut second = 0u32;
            for &(sid, v) in &self.buckets {
                if sid == u32::MAX {
                    continue;
                }
                if v > best.1 {
                    second = best.1;
                    best = (sid, v);
                } else if v > second {
                    second = v;
                }
            }
            if best.0 != u32::MAX && best.1 > second && best.1 * 3 >= self.total * 2 {
                Some(best.0)
            } else {
                None
            }
        }
    }

    let mut this_votes = ShapeVotes::new();
    let mut uv0_votes = ShapeVotes::new();
    if has_set_uv0 {
        uv0_votes.disabled = true;
    }

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            for r in 0..n_regs {
                reg_orig[r] = if pc > inv_active_after[r] {
                    inv_orig[r]
                } else {
                    CseOrigin::None
                };
            }
        }
        match ins.op {
            Op::LoadThis if allow_this => {
                if (ins.dst as usize) < n_regs {
                    reg_orig[ins.dst as usize] = CseOrigin::This;
                }
            }
            Op::GetUpvalue if ins.a == 0 && !has_set_uv0 => {
                if (ins.dst as usize) < n_regs {
                    reg_orig[ins.dst as usize] = CseOrigin::Upvalue(0);
                }
            }
            Op::SetUpvalue if ins.dst == 0 => {
                uv0_votes.disabled = true;
            }
            Op::Move => {
                let s = reg_orig
                    .get(ins.a as usize)
                    .copied()
                    .unwrap_or(CseOrigin::None);
                if (ins.dst as usize) < n_regs {
                    reg_orig[ins.dst as usize] = s;
                }
            }
            Op::GetProp => {
                let orig = reg_orig.get(ins.a as usize).copied().unwrap_or(CseOrigin::None);
                if orig != CseOrigin::None {
                    if let Some(ic) = chunk.prop_ics.get(ins.b as usize) {
                        let target = match orig {
                            CseOrigin::This => Some(&mut this_votes),
                            CseOrigin::Upvalue(0) => Some(&mut uv0_votes),
                            _ => None,
                        };
                        if let Some(tv) = target {
                            if matches!(ic.state, 1 | 3) && ic.shape_id != u32::MAX {
                                tv.observe(vm, ic.shape_id, 2);
                            } else if ic.state == 4 {
                                let n = (ic.pic_len as usize).min(ic.entries.len());
                                for e in &ic.entries[..n] {
                                    if matches!(e.kind, 1 | 3) && e.shape_id != u32::MAX {
                                        tv.observe(vm, e.shape_id, 1);
                                    }
                                }
                            }
                        }
                    }
                }
                if (ins.dst as usize) < n_regs {
                    reg_orig[ins.dst as usize] = CseOrigin::None;
                }
            }
            Op::SetProp => {
                let orig = reg_orig
                    .get(ins.dst as usize)
                    .copied()
                    .unwrap_or(CseOrigin::None);
                if orig != CseOrigin::None {
                    if let Some(ic) = chunk.prop_ics.get(ins.b as usize) {
                        match orig {
                            CseOrigin::This => {
                                if ic.state == 1 && ic.shape_id != u32::MAX {
                                    this_votes.observe(vm, ic.shape_id, 2);
                                } else if ic.state == 2 {
                                    this_votes.disabled = true;
                                }
                            }
                            CseOrigin::Upvalue(0) => {
                                if ic.state == 1 && ic.shape_id != u32::MAX {
                                    uv0_votes.observe(vm, ic.shape_id, 2);
                                } else if ic.state == 2 {
                                    uv0_votes.disabled = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                if let Some(r) = w0 {
                    if (r as usize) < n_regs {
                        reg_orig[r as usize] = CseOrigin::None;
                    }
                }
                if let Some(r) = w1 {
                    if (r as usize) < n_regs {
                        reg_orig[r as usize] = CseOrigin::None;
                    }
                }
            }
        }
    }

    (this_votes.dominant(), uv0_votes.dominant())
}

/// Full-featured CSE slot planner with per-register `captured_locals` gating so functions with
/// cold closures still run `BB-ShapeCSE` on every non-captured register (`this`, `this.tokenizer`,
/// `options`, temps)!
#[allow(clippy::too_many_arguments)]
pub fn plan_bb_cse_with_purity_and_captured(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    pure_inlined_calls: Option<&[bool]>,
    pure_native_calls: Option<&[bool]>,
    skip_get_props: Option<&[bool]>,
    captured_locals: Option<&[bool]>,
    propagate_single_pred_fwd: bool,
) -> CseSlotPlan {
    let is_captured = |r: u16| -> bool {
        captured_locals
            .and_then(|c| c.get(r as usize))
            .copied()
            .unwrap_or(false)
    };
    let (dom_this_shape, dom_uv0_shape) =
        infer_dominant_origin_shapes(vm, chunk, is_jump_target);
    let code_len = chunk.code.len();
    let mut ops = vec![CseSlotOp::Normal; code_len];
    let mut op_group_id = vec![usize::MAX; code_len];
    let mut active: [Option<ActiveCseSlot>; MAX_CSE_SLOTS] = [None; MAX_CSE_SLOTS];
    // Tracks registers currently proven to hold `this` or `upvalue[u]` before any `StartGroup`
    // has been created for that origin (fixed-size Copy state snapshotted across single-pred `else`).
    let mut this_regs: [Option<u16>; 4] = [None; 4];
    let mut uv_regs: [Option<(u16, u16)>; 4] = [None; 4]; // (reg, uv_idx)
    let allow_this_origin = !chunk.is_derived_ctor;
    let mut groups: Vec<GroupRecord> = Vec::new();
    let mut call_recv_cse: Vec<(usize, CallRecvCse)> = Vec::new();
    let mut call_recv_gids: Vec<(usize, usize)> = Vec::new();
    let mut total_reuses = 0usize;
    let mut tick = 0u32;

    type SavedCseState = (
        [Option<ActiveCseSlot>; MAX_CSE_SLOTS],
        [Option<u16>; 4],
        [Option<(u16, u16)>; 4],
    );

    // Optional forward single-predecessor `else` / `else if` map:
    // `single_fwd_pred[tgt] == Some(src)` iff `tgt` has NO fallthrough from `tgt - 1`, is NOT
    // an exception handler pad, and has EXACLY ONE incoming jump edge `src -> tgt` with `src < tgt`.
    let mut single_fwd_pred: Vec<Option<usize>> = Vec::new();
    let mut saved_branch_state: Vec<Option<SavedCseState>> = Vec::new();
    if propagate_single_pred_fwd && code_len > 1 {
        let mut in_count = vec![0u32; code_len];
        let mut last_src = vec![0usize; code_len];
        let mut is_handler_pad = vec![false; code_len];
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if let Some(tgt) = jump_target(ins) {
                if tgt < code_len {
                    in_count[tgt] = in_count[tgt].saturating_add(1);
                    last_src[tgt] = pc;
                }
            }
            if ins.op == Op::PushHandler {
                if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                    is_handler_pad[ins.a as usize] = true;
                }
                if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                    is_handler_pad[ins.b as usize] = true;
                }
            }
        }
        single_fwd_pred.resize(code_len, None);
        saved_branch_state.resize(code_len, None);
        for pc in 1..code_len {
            if is_jump_target.get(pc).copied().unwrap_or(false)
                && !is_handler_pad[pc]
                && is_unconditional_terminator(chunk.code[pc - 1])
                && in_count[pc] == 1
                && last_src[pc] < pc
            {
                single_fwd_pred[pc] = Some(last_src[pc]);
            }
        }
    }

    let clear_reg_origins = |reg: u16,
                             this_regs: &mut [Option<u16>; 4],
                             uv_regs: &mut [Option<(u16, u16)>; 4]| {
        for r in this_regs.iter_mut() {
            if *r == Some(reg) {
                *r = None;
            }
        }
        for e in uv_regs.iter_mut() {
            if matches!(*e, Some((r, _)) if r == reg) {
                *e = None;
            }
        }
    };

    let reg_origin = |reg: u16,
                      this_regs: &[Option<u16>; 4],
                      uv_regs: &[Option<(u16, u16)>; 4]|
     -> CseOrigin {
        if this_regs.contains(&Some(reg)) {
            return CseOrigin::This;
        }
        for e in uv_regs.iter() {
            if let Some((r, uv)) = *e {
                if r == reg {
                    return CseOrigin::Upvalue(uv);
                }
            }
        }
        CseOrigin::None
    };

    let record_this_reg = |reg: u16, this_regs: &mut [Option<u16>; 4]| {
        if this_regs.contains(&Some(reg)) {
            return;
        }
        for slot in this_regs.iter_mut() {
            if slot.is_none() {
                *slot = Some(reg);
                return;
            }
        }
        this_regs[0] = Some(reg);
    };

    let record_uv_reg = |reg: u16, uv_idx: u16, uv_regs: &mut [Option<(u16, u16)>; 4]| {
        for slot in uv_regs.iter_mut() {
            if matches!(*slot, Some((r, _)) if r == reg) {
                *slot = Some((reg, uv_idx));
                return;
            }
        }
        for slot in uv_regs.iter_mut() {
            if slot.is_none() {
                *slot = Some((reg, uv_idx));
                return;
            }
        }
        uv_regs[0] = Some((reg, uv_idx));
    };

    let on_write_reg = |reg: u16,
                        active: &mut [Option<ActiveCseSlot>; MAX_CSE_SLOTS],
                        this_regs: &mut [Option<u16>; 4],
                        uv_regs: &mut [Option<(u16, u16)>; 4],
                        groups: &[GroupRecord]|
     -> Option<u8> {
        clear_reg_origins(reg, this_regs, uv_regs);
        let mut killed_slot: Option<u8> = None;
        for s in 0..MAX_CSE_SLOTS {
            if let Some(st) = active[s].as_mut() {
                st.invalidate_cached_reg(reg);
            }
            let empty_now = match active[s].as_mut() {
                Some(st) => st.remove_reg(reg),
                None => false,
            };
            if empty_now {
                let had_uses = active[s]
                    .is_some_and(|st| groups[st.group_id].use_count > 0);
                active[s] = None;
                if had_uses {
                    killed_slot = Some(s as u8);
                }
            }
        }
        killed_slot
    };

    let mut skipped_prop_cache: [Option<(u16, Atom, u16)>; 4] = [None; 4];
    let clear_skipped_reg = |r: u16, cache: &mut [Option<(u16, Atom, u16)>; 4]| {
        for e in cache.iter_mut() {
            if matches!(*e, Some((o, _, d)) if o == r || d == r) {
                *e = None;
            }
        }
    };

    for (pc, &ins) in chunk.code.iter().enumerate() {
        tick = tick.wrapping_add(1);
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            skipped_prop_cache = [None; 4];
            if propagate_single_pred_fwd {
                if let Some((saved_a, saved_t, saved_u)) =
                    saved_branch_state.get_mut(pc).and_then(Option::take)
                {
                    active = saved_a;
                    this_regs = saved_t;
                    uv_regs = saved_u;
                } else {
                    active = [None; MAX_CSE_SLOTS];
                    this_regs = [None; 4];
                    uv_regs = [None; 4];
                }
            } else {
                active = [None; MAX_CSE_SLOTS];
                this_regs = [None; 4];
                uv_regs = [None; 4];
            }
        }

        let is_pure_inlined_call = matches!(ins.op, Op::Call | Op::CallThis | Op::GetProp)
            && pure_inlined_calls
                .and_then(|s| s.get(pc))
                .copied()
                .unwrap_or(false);
        let is_pure_native_call = !is_pure_inlined_call
            && matches!(ins.op, Op::Call | Op::CallThis)
            && pure_native_calls
                .and_then(|s| s.get(pc))
                .copied()
                .unwrap_or(false);
        let is_skipped_get_prop = ins.op == Op::GetProp
            && skip_get_props
                .and_then(|s| s.get(pc))
                .copied()
                .unwrap_or(false);

        match ins.op {
            Op::Move => {
                let dst = ins.dst;
                let src = ins.a;
                if dst != src {
                    let src_origin = reg_origin(src, &this_regs, &uv_regs);
                    if let Some(killed) =
                        on_write_reg(dst, &mut active, &mut this_regs, &mut uv_regs, &groups)
                    {
                        ops[pc] = CseSlotOp::InvalidateSlot(killed);
                    }
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                    if !is_captured(dst) {
                        match src_origin {
                            CseOrigin::This => record_this_reg(dst, &mut this_regs),
                            CseOrigin::Upvalue(u) => record_uv_reg(dst, u, &mut uv_regs),
                            CseOrigin::None => {}
                        }
                        for s in 0..MAX_CSE_SLOTS {
                            if let Some(st) = active[s].as_mut() {
                                if st.contains_reg(src) {
                                    st.add_reg(dst);
                                    st.last_touch = tick;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            Op::LoadThis => {
                let dst = ins.dst;
                if !allow_this_origin || is_captured(dst) {
                    if let Some(killed) =
                        on_write_reg(dst, &mut active, &mut this_regs, &mut uv_regs, &groups)
                    {
                        ops[pc] = CseSlotOp::InvalidateSlot(killed);
                    }
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                } else {
                    clear_reg_origins(dst, &mut this_regs, &mut uv_regs);
                    let mut killed = None;
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            st.invalidate_cached_reg(dst);
                            if st.origin != CseOrigin::This {
                                if st.remove_reg(dst) {
                                    let had_uses = groups[st.group_id].use_count > 0;
                                    active[s] = None;
                                    if had_uses {
                                        killed = Some(s as u8);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(k) = killed {
                        ops[pc] = CseSlotOp::InvalidateSlot(k);
                    }
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                    record_this_reg(dst, &mut this_regs);
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            if st.origin == CseOrigin::This {
                                st.add_reg(dst);
                                st.last_touch = tick;
                                break;
                            }
                        }
                    }
                }
            }
            Op::GetUpvalue => {
                let dst = ins.dst;
                let uv_idx = ins.a;
                if is_captured(dst) {
                    if let Some(killed) =
                        on_write_reg(dst, &mut active, &mut this_regs, &mut uv_regs, &groups)
                    {
                        ops[pc] = CseSlotOp::InvalidateSlot(killed);
                    }
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                } else {
                    clear_reg_origins(dst, &mut this_regs, &mut uv_regs);
                    let mut killed = None;
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            st.invalidate_cached_reg(dst);
                            if st.origin != CseOrigin::Upvalue(uv_idx) {
                                if st.remove_reg(dst) {
                                    let had_uses = groups[st.group_id].use_count > 0;
                                    active[s] = None;
                                    if had_uses {
                                        killed = Some(s as u8);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(k) = killed {
                        ops[pc] = CseSlotOp::InvalidateSlot(k);
                    }
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                    record_uv_reg(dst, uv_idx, &mut uv_regs);
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            if st.origin == CseOrigin::Upvalue(uv_idx) {
                                st.add_reg(dst);
                                st.last_touch = tick;
                                break;
                            }
                        }
                    }
                }
            }
            Op::SetUpvalue => {
                // Writing upvalue `uv_idx` changes its binding (invalidates any `Upvalue(uv_idx)`
                // origin/slot, while keeping unrelated `This` and local CSE slots live!).
                let uv_idx = ins.dst;
                for e in uv_regs.iter_mut() {
                    if matches!(*e, Some((_, u)) if u == uv_idx) {
                        *e = None;
                    }
                }
                for s in 0..MAX_CSE_SLOTS {
                    if let Some(st) = active[s].as_mut() {
                        if st.origin == CseOrigin::Upvalue(uv_idx) {
                            st.origin = CseOrigin::None;
                        }
                    }
                }
            }
            Op::GetProp if is_skipped_get_prop && !is_pure_inlined_call => {
                // Skipped `GetProp` (e.g. `ShapeSplitRegion` own load on `recv_reg`): never
                // start/use a CSE slot directly, but track repeated `(obj, atom)` loads within
                // the same straight-line block so `ev.meta.priority + ev.meta.source` aliases
                // `r14` onto `r13`'s active CSE slot (`UsePolyGroup` instead of 2x shape check!).
                let dst = ins.dst;
                let obj = ins.a;
                let atom_opt = chunk.prop_ic_atom_opt(ins.b as usize);
                let prev_alias = atom_opt.and_then(|atom| {
                    if dst == obj || is_captured(dst) || is_captured(obj) {
                        return None;
                    }
                    skipped_prop_cache.iter().find_map(|e| match *e {
                        Some((o, a, prev_d)) if o == obj && a == atom && prev_d != dst => {
                            Some(prev_d)
                        }
                        _ => None,
                    })
                });
                let _ = on_write_reg(dst, &mut active, &mut this_regs, &mut uv_regs, &groups);
                clear_skipped_reg(dst, &mut skipped_prop_cache);
                if let Some(prev_d) = prev_alias {
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            if st.contains_reg(prev_d) {
                                st.add_reg(dst);
                                st.last_touch = tick;
                                break;
                            }
                        }
                    }
                } else if let Some(atom) = atom_opt {
                    if dst != obj && !is_captured(dst) && !is_captured(obj) {
                        if let Some(slot) = skipped_prop_cache.iter_mut().find(|e| e.is_none()) {
                            *slot = Some((obj, atom, dst));
                        } else {
                            skipped_prop_cache[0] = Some((obj, atom, dst));
                        }
                    }
                }
            }
            Op::GetProp if !is_pure_inlined_call => {
                let dst = ins.dst;
                let obj_reg = ins.a;
                let ic_idx = ins.b as usize;
                let mut handled = false;

                let mut record_prop_slot: Option<usize> = None;
                let mut alias_from_reg: Option<u16> = None;

                if let Some(ic) = chunk.prop_ics.get(ic_idx) {
                    let atom = ic.atom;
                    // 1. Check if `obj_reg` already aliases an active CSE slot!
                    let mut existing_slot: Option<usize> = None;
                    for (s, st_opt) in active.iter().enumerate() {
                        if let Some(st) = st_opt {
                            if st.contains_reg(obj_reg) {
                                existing_slot = Some(s);
                                break;
                            }
                        }
                    }

                    if let Some(s) = existing_slot {
                        let st_copy = active[s].unwrap();
                        // 1a. Redundant same-object same-atom value-CSE (`ev.meta.priority + ev.meta.source`!)
                        if propagate_single_pred_fwd {
                            if let Some(prev_reg) = st_copy.find_cached_prop(atom) {
                                let st = active[s].as_mut().unwrap();
                                st.last_touch = tick;
                                let g = &mut groups[st.group_id];
                                g.use_count += 1;
                                g.last_use_pc = g.last_use_pc.max(pc);
                                ops[pc] = CseSlotOp::UseCachedProp {
                                    slot: s as u8,
                                    src_reg: prev_reg,
                                };
                                total_reuses += 1;
                                alias_from_reg = Some(prev_reg);
                                handled = true;
                            }
                        }
                        if !handled && st_copy.poly_count == 0 {
                            let slot_shape = st_copy.shape_id;
                            let ic_conflicts = (ic.state == 1 || ic.state == 3)
                                && ic.shape_id != u32::MAX
                                && ic.shape_id != slot_shape;
                            if !ic_conflicts {
                                if let Some(kind) =
                                    resolve_unconditional_shape_prop(vm, slot_shape, atom)
                                {
                                    let st = active[s].as_mut().unwrap();
                                    st.last_touch = tick;
                                    let g = &mut groups[st.group_id];
                                    g.use_count += 1;
                                    g.last_use_pc = g.last_use_pc.max(pc);
                                    if is_special_prop(atom) {
                                        g.require_plain_kind = true;
                                    }
                                    if let KnownSlotKind::OwnOverflow { ov_idx, .. } = kind {
                                        g.ov_access_count += 1;
                                        g.max_ov_idx = Some(
                                            g.max_ov_idx.map_or(ov_idx, |m| m.max(ov_idx)),
                                        );
                                    }
                                    op_group_id[pc] = st.group_id;
                                    ops[pc] = CseSlotOp::UseGroup {
                                        slot: s as u8,
                                        shape_id: slot_shape,
                                        kind,
                                        needs_proto_epoch: kind.needs_proto_epoch(),
                                        ov_ptr_cached: false,
                                    };
                                    total_reuses += 1;
                                    if !kind.needs_proto_epoch() {
                                        record_prop_slot = Some(s);
                                    }
                                    handled = true;
                                }
                            }
                        } else if !handled {
                            if let Some((is_ov_mask, offs)) = resolve_poly_shapes_prop(
                                vm,
                                st_copy.poly_count,
                                st_copy.poly_shapes,
                                atom,
                            ) {
                                let st = active[s].as_mut().unwrap();
                                st.last_touch = tick;
                                let g = &mut groups[st.group_id];
                                g.use_count += 1;
                                g.last_use_pc = g.last_use_pc.max(pc);
                                if is_special_prop(atom) {
                                    g.require_plain_kind = true;
                                }
                                ops[pc] = CseSlotOp::UsePolyGroup {
                                    slot: s as u8,
                                    count: st_copy.poly_count,
                                    is_ov_mask,
                                    offs,
                                };
                                total_reuses += 1;
                                record_prop_slot = Some(s);
                                handled = true;
                            }
                        }
                    }

                    // 2. Otherwise, if this `GetProp` has a warm clean monomorphic or 2..3-way
                    //    polymorphic IC snapshot, tentatively start a new group (reverted if unused!).
                    //    Invariant `This`/`Upvalue` origins can start a group even when `dst == obj_reg`
                    //    because subsequent `LoadThis`/`GetUpvalue` loads rejoin the stack-cached pointer!
                    let obj_origin = reg_origin(obj_reg, &this_regs, &uv_regs);
                    if !handled
                        && (dst != obj_reg || obj_origin != CseOrigin::None)
                        && !is_captured(obj_reg)
                    {
                        let pick_slot = |active: &mut [Option<ActiveCseSlot>; MAX_CSE_SLOTS]| -> usize {
                            active
                                .iter()
                                .position(|s| s.is_none())
                                .unwrap_or_else(|| {
                                    let mut victim = 0usize;
                                    let mut best_tick = u32::MAX;
                                    for (idx, st) in active.iter().enumerate() {
                                        if let Some(s) = st {
                                            if s.last_touch < best_tick {
                                                best_tick = s.last_touch;
                                                victim = idx;
                                            }
                                        }
                                    }
                                    active[victim] = None;
                                    victim
                                })
                        };
                        let mono_hit = inspect_mono_get_prop_ic(vm, chunk, ic_idx).or_else(|| {
                            if ic.state != 0 {
                                return None;
                            }
                            let hint_sh = match obj_origin {
                                CseOrigin::This => dom_this_shape?,
                                CseOrigin::Upvalue(0) => dom_uv0_shape?,
                                _ => return None,
                            };
                            let kind = resolve_unconditional_shape_prop(vm, hint_sh, atom)?;
                            Some((hint_sh, kind))
                        });
                        if let Some((shape_id, kind)) = mono_hit {
                            // If `obj_reg` was shadowed by a wider `StartPolyGroup` (or stale
                            // conflicting `StartGroup`) that couldn't resolve this property,
                            // narrow `obj_reg` cleanly into the new monomorphic slot so subsequent
                            // reads (`node.right`, `node.op`) hit the mono slot + `UseCachedProp`!
                            if let Some(old_s) = existing_slot {
                                if let Some(st) = active[old_s].as_mut() {
                                    if st.remove_reg(obj_reg) {
                                        active[old_s] = None;
                                    }
                                }
                            }
                            let chosen = pick_slot(&mut active);
                            let req_plain = is_special_prop(atom);
                            let group_id = groups.len();
                            let (init_ov_count, init_max_ov) = match kind {
                                KnownSlotKind::OwnOverflow { ov_idx, .. } => (1usize, Some(ov_idx)),
                                _ => (0usize, None),
                            };
                            groups.push(GroupRecord {
                                start_pc: pc,
                                last_use_pc: pc,
                                slot: chosen as u8,
                                use_count: 0,
                                require_plain_kind: req_plain,
                                ov_access_count: init_ov_count,
                                max_ov_idx: init_max_ov,
                                set_prop_ov_uses: 0,
                                last_set_prop_ov_pc: pc,
                                set_prop_inline_uses: 0,
                                last_set_prop_inline_pc: pc,
                            });
                            active[chosen] = Some(ActiveCseSlot {
                                group_id,
                                shape_id,
                                poly_count: 0,
                                poly_shapes: [0; 3],
                                origin: obj_origin,
                                regs: [Some(obj_reg), None, None, None],
                                cached_props: [None; 4],
                                last_touch: tick,
                            });
                            op_group_id[pc] = group_id;
                            ops[pc] = CseSlotOp::StartGroup {
                                slot: chosen as u8,
                                shape_id,
                                kind,
                                needs_proto_epoch: kind.needs_proto_epoch(),
                                require_plain_kind: req_plain,
                                cache_ov_max_idx: None,
                            };
                            if !kind.needs_proto_epoch() {
                                record_prop_slot = Some(chosen);
                            }
                        } else if propagate_single_pred_fwd {
                            if let Some((count, shapes, is_ov_mask, offs)) =
                                inspect_poly_get_prop_ic(vm, chunk, ic_idx)
                            {
                                let chosen = pick_slot(&mut active);
                                let req_plain = is_special_prop(atom);
                                let group_id = groups.len();
                                groups.push(GroupRecord {
                                    start_pc: pc,
                                    last_use_pc: pc,
                                    slot: chosen as u8,
                                    use_count: 0,
                                    require_plain_kind: req_plain,
                                    ov_access_count: 0,
                                    max_ov_idx: None,
                                    set_prop_ov_uses: 0,
                                    last_set_prop_ov_pc: pc,
                                    set_prop_inline_uses: 0,
                                    last_set_prop_inline_pc: pc,
                                });
                                active[chosen] = Some(ActiveCseSlot {
                                    group_id,
                                    shape_id: u32::MAX,
                                    poly_count: count,
                                    poly_shapes: shapes,
                                    origin: obj_origin,
                                    regs: [Some(obj_reg), None, None, None],
                                    cached_props: [None; 4],
                                    last_touch: tick,
                                });
                                ops[pc] = CseSlotOp::StartPolyGroup {
                                    slot: chosen as u8,
                                    count,
                                    shapes,
                                    is_ov_mask,
                                    offs,
                                    require_plain_kind: req_plain,
                                };
                                record_prop_slot = Some(chosen);
                            }
                        }
                    }
                }

                // Always invalidate `dst` AFTER processing the read of `obj_reg`, EXCEPT when
                // `UseCachedProp` is a no-op self-move (`dst == prev_reg`) so the cached `(atom, dst)`
                // stays live for subsequent repeated reads (`node.op === 1`, `node.op === 2`)!
                if alias_from_reg != Some(dst) {
                    let _ = on_write_reg(dst, &mut active, &mut this_regs, &mut uv_regs, &groups);
                    clear_skipped_reg(dst, &mut skipped_prop_cache);
                }
                if let Some(src_r) = alias_from_reg {
                    if dst != src_r && !is_captured(dst) {
                        for s in 0..MAX_CSE_SLOTS {
                            if let Some(st) = active[s].as_mut() {
                                if st.contains_reg(src_r) {
                                    st.add_reg(dst);
                                    st.last_touch = tick;
                                    break;
                                }
                            }
                        }
                    }
                } else if let Some(s) = record_prop_slot {
                    if dst != obj_reg && !is_captured(dst) {
                        if let Some(ic) = chunk.prop_ics.get(ic_idx) {
                            if let Some(st) = active[s].as_mut() {
                                st.record_cached_prop(ic.atom, dst);
                            }
                        }
                    }
                }
            }
            Op::SetProp => {
                let ic_idx = ins.b as usize;
                skipped_prop_cache = [None; 4];
                // Any `SetProp` can overwrite a cached property value even without shape change!
                for st in active.iter_mut().flatten() {
                    st.clear_cached_props();
                }
                let set_hit = inspect_mono_writable_set_prop_ic(vm, chunk, ic_idx).or_else(|| {
                    let ic = chunk.prop_ics.get(ic_idx)?;
                    if ic.state != 0 {
                        return None;
                    }
                    let hint_sh = match reg_origin(ins.dst, &this_regs, &uv_regs) {
                        CseOrigin::This => dom_this_shape?,
                        CseOrigin::Upvalue(0) => dom_uv0_shape?,
                        _ => return None,
                    };
                    let sh = vm.heap.shapes.shapes.get(hint_sh as usize)?;
                    if sh.has_own_accessor || sh.may_have_own_accessor(ic.atom) {
                        return None;
                    }
                    let slot = sh.lookup(ic.atom)?;
                    if !sh.is_writable(slot) {
                        return None;
                    }
                    Some((hint_sh, KnownSlotKind::from_own_slot(slot)))
                });
                if let Some((shape_id, kind)) = set_hit {
                    let mut matched_slot: Option<u8> = None;
                    let obj_reg = ins.dst;
                    match kind {
                        KnownSlotKind::OwnOverflow { ov_idx, .. } => {
                            for (s, st_opt) in active.iter_mut().enumerate() {
                                if let Some(st) = st_opt.as_mut() {
                                    if st.poly_count == 0
                                        && st.shape_id == shape_id
                                        && st.contains_reg(obj_reg)
                                    {
                                        st.last_touch = tick;
                                        let g = &mut groups[st.group_id];
                                        g.ov_access_count += 1;
                                        g.max_ov_idx =
                                            Some(g.max_ov_idx.map_or(ov_idx, |m| m.max(ov_idx)));
                                        g.set_prop_ov_uses += 1;
                                        g.last_set_prop_ov_pc = g.last_set_prop_ov_pc.max(pc);
                                        op_group_id[pc] = st.group_id;
                                        matched_slot = Some(s as u8);
                                        break;
                                    }
                                }
                            }
                        }
                        KnownSlotKind::OwnInline { .. } => {
                            for (s, st_opt) in active.iter_mut().enumerate() {
                                if let Some(st) = st_opt.as_mut() {
                                    if st.poly_count == 0
                                        && st.shape_id == shape_id
                                        && st.contains_reg(obj_reg)
                                    {
                                        st.last_touch = tick;
                                        let g = &mut groups[st.group_id];
                                        g.set_prop_inline_uses += 1;
                                        g.last_set_prop_inline_pc =
                                            g.last_set_prop_inline_pc.max(pc);
                                        op_group_id[pc] = st.group_id;
                                        matched_slot = Some(s as u8);
                                        break;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    ops[pc] = CseSlotOp::SetPropFastPreserve {
                        shape_id,
                        kind,
                        clear_mask_on_slow: 0,
                        cse_slot: matched_slot,
                        ov_ptr_cached: false,
                    };
                } else {
                    active = [None; MAX_CSE_SLOTS];
                    this_regs = [None; 4];
                    uv_regs = [None; 4];
                    ops[pc] = CseSlotOp::InvalidateAll;
                }
            }
            _ if is_pure_inlined_call => {
                // If this is a pure inlined `CallThis` (or inlined pure prototype getter `GetProp`)
                // whose receiver is ALREADY live in a mono or poly CSE slot, record `CallRecvCse`
                // so `emit_inlined_call` dispatches directly off the cached `(ptr, way)` with ZERO
                // tag/kind/oid/shape checks!
                if propagate_single_pred_fwd && matches!(ins.op, Op::CallThis | Op::GetProp) {
                    let recv_reg = if ins.op == Op::GetProp { ins.a } else { ins.b };
                    for (s, st_opt) in active.iter_mut().enumerate() {
                        if let Some(st) = st_opt.as_mut() {
                            if st.contains_reg(recv_reg) {
                                st.last_touch = tick;
                                let g = &mut groups[st.group_id];
                                g.use_count += 1;
                                g.last_use_pc = g.last_use_pc.max(pc);
                                total_reuses += 1;
                                let (count, shapes) = if st.poly_count == 0 {
                                    (1u8, [st.shape_id, 0, 0])
                                } else {
                                    (st.poly_count, st.poly_shapes)
                                };
                                call_recv_cse.push((
                                    pc,
                                    CallRecvCse {
                                        slot: s as u8,
                                        count,
                                        shapes,
                                    },
                                ));
                                call_recv_gids.push((pc, st.group_id));
                                break;
                            }
                        }
                    }
                }
                // Pure inlined call cannot mutate shapes or run arbitrary JS on fast path,
                // only writes its return register `ins.dst`.
                if let Some(killed) =
                    on_write_reg(ins.dst, &mut active, &mut this_regs, &mut uv_regs, &groups)
                {
                    ops[pc] = CseSlotOp::InvalidateSlot(killed);
                }
                clear_skipped_reg(ins.dst, &mut skipped_prop_cache);
            }
            _ if is_pure_native_call => {
                // Verified pure built-in native call (`Map.get`, `Set.has`, `RegExp.test`,
                // `String.charCodeAt`, `Math.*`, `Number.is*`, `Array.isArray`):
                // preserves all CSE slots on unrelated receivers while conservatively clearing
                // any slot aliasing the native receiver (`ins.b`) and invalidating `ins.dst`.
                // `slow_clear_mask[pc]` is set during finalization so cold slow paths clear all!
                let mut killed = None;
                if ins.op == Op::CallThis {
                    let recv_reg = ins.b;
                    for s in 0..MAX_CSE_SLOTS {
                        if let Some(st) = active[s].as_mut() {
                            if st.contains_reg(recv_reg) {
                                let had_uses = groups[st.group_id].use_count > 0;
                                active[s] = None;
                                if had_uses {
                                    killed = Some(s as u8);
                                }
                            }
                        }
                    }
                }
                if let Some(k2) =
                    on_write_reg(ins.dst, &mut active, &mut this_regs, &mut uv_regs, &groups)
                {
                    killed = Some(k2);
                }
                if let Some(k) = killed {
                    ops[pc] = CseSlotOp::InvalidateSlot(k);
                }
                clear_skipped_reg(ins.dst, &mut skipped_prop_cache);
            }
            _ if is_unconditional_cse_barrier(chunk, ins) => {
                active = [None; MAX_CSE_SLOTS];
                this_regs = [None; 4];
                uv_regs = [None; 4];
                skipped_prop_cache = [None; 4];
                ops[pc] = CseSlotOp::InvalidateAll;
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                let mut killed = None;
                if let Some(r) = w0 {
                    killed = on_write_reg(r, &mut active, &mut this_regs, &mut uv_regs, &groups);
                    clear_skipped_reg(r, &mut skipped_prop_cache);
                }
                if let Some(r) = w1 {
                    if let Some(k2) =
                        on_write_reg(r, &mut active, &mut this_regs, &mut uv_regs, &groups)
                    {
                        killed = Some(k2);
                    }
                    clear_skipped_reg(r, &mut skipped_prop_cache);
                }
                if let Some(k) = killed {
                    ops[pc] = CseSlotOp::InvalidateSlot(k);
                }
            }
        }

        // Snapshot live CSE state for any dominated single-predecessor forward `else` target!
        if propagate_single_pred_fwd {
            if let Some(tgt) = jump_target(ins) {
                if tgt > pc && tgt < code_len && single_fwd_pred[tgt] == Some(pc) {
                    saved_branch_state[tgt] = Some((active, this_regs, uv_regs));
                }
            }
        }

        if is_unconditional_terminator(ins) {
            active = [None; MAX_CSE_SLOTS];
            this_regs = [None; 4];
            uv_regs = [None; 4];
        }
    }

    // Finalize: revert unused tentative `StartGroup`s, patch `require_plain_kind` and
    // overflow-pointer caching (`cache_ov_max_idx` / `ov_ptr_cached`) on committed groups,
    // compact slot count, and compute exact `slow_clear_mask[pc]` strictly inside
    // `(start_pc..eff_last_use_pc)`.
    let mut slow_clear_mask = vec![0u8; code_len];
    let mut num_slots = 0u8;
    let mut any_ov_cached = false;
    let mut any_set_prop_ov = false;
    let mut any_set_prop_inline = false;
    let mut group_ov_cached: Vec<bool> = Vec::new();
    let mut group_committed: Vec<bool> = vec![false; groups.len()];

    for (gid, g) in groups.iter().enumerate() {
        if g.set_prop_ov_uses > 0 {
            any_set_prop_ov = true;
        }
        if g.set_prop_inline_uses > 0 {
            any_set_prop_inline = true;
        }
        let ov_cached = g.ov_access_count >= 2 && g.max_ov_idx.is_some();
        let committed = g.use_count > 0
            || g.set_prop_inline_uses > 0
            || (ov_cached && g.set_prop_ov_uses > 0);
        if !committed {
            ops[g.start_pc] = CseSlotOp::Normal;
            continue;
        }
        group_committed[gid] = true;
        if ov_cached {
            if group_ov_cached.is_empty() {
                group_ov_cached.resize(groups.len(), false);
            }
            group_ov_cached[gid] = true;
            any_ov_cached = true;
            total_reuses += g.set_prop_ov_uses;
        }
        total_reuses += g.set_prop_inline_uses;
        if g.slot + 1 > num_slots {
            num_slots = g.slot + 1;
        }
        match &mut ops[g.start_pc] {
            CseSlotOp::StartGroup {
                require_plain_kind,
                cache_ov_max_idx,
                ..
            } => {
                *require_plain_kind = g.require_plain_kind;
                if ov_cached {
                    *cache_ov_max_idx = g.max_ov_idx;
                }
            }
            CseSlotOp::StartPolyGroup {
                require_plain_kind, ..
            } => {
                *require_plain_kind = g.require_plain_kind;
            }
            _ => {}
        }
        let mut eff_last_use = g.last_use_pc;
        if ov_cached {
            eff_last_use = eff_last_use.max(g.last_set_prop_ov_pc);
        }
        if g.set_prop_inline_uses > 0 {
            eff_last_use = eff_last_use.max(g.last_set_prop_inline_pc);
        }
        let bit = 1u8 << g.slot;
        for p in (g.start_pc + 1)..eff_last_use {
            if instr_may_run_js_on_slow_path(chunk, chunk.code[p]) {
                slow_clear_mask[p] |= bit;
                if let CseSlotOp::SetPropFastPreserve {
                    ref mut clear_mask_on_slow,
                    ..
                } = ops[p]
                {
                    *clear_mask_on_slow |= bit;
                }
            }
        }
    }

    if any_ov_cached || any_set_prop_ov || any_set_prop_inline {
        for (pc, op) in ops.iter_mut().enumerate() {
            let gid = op_group_id[pc];
            if gid == usize::MAX {
                continue;
            }
            let ov_cached = group_ov_cached.get(gid).copied().unwrap_or(false);
            let committed = group_committed.get(gid).copied().unwrap_or(false);
            match op {
                CseSlotOp::UseGroup {
                    kind,
                    ov_ptr_cached,
                    ..
                } if ov_cached && matches!(kind, KnownSlotKind::OwnOverflow { .. }) => {
                    *ov_ptr_cached = true;
                }
                CseSlotOp::SetPropFastPreserve {
                    kind,
                    cse_slot,
                    ov_ptr_cached,
                    ..
                } => match kind {
                    KnownSlotKind::OwnOverflow { .. } => {
                        if ov_cached {
                            *ov_ptr_cached = true;
                        } else {
                            *cse_slot = None;
                        }
                    }
                    KnownSlotKind::OwnInline { .. } => {
                        if !committed {
                            *cse_slot = None;
                        }
                    }
                    _ => {
                        *cse_slot = None;
                    }
                },
                _ => {}
            }
        }
    }

    let mut group_infos: Vec<CseGroupInfo> = Vec::new();
    if num_slots > 0 {
        let mut gid_to_info = vec![usize::MAX; groups.len()];
        for (gid, g) in groups.iter().enumerate() {
            if !group_committed[gid] {
                continue;
            }
            if let CseSlotOp::StartGroup {
                shape_id,
                kind,
                require_plain_kind,
                ..
            } = ops[g.start_pc]
            {
                let idx = group_infos.len();
                gid_to_info[gid] = idx;
                let mut members = Vec::new();
                if let Some(ic) = chunk.prop_ics.get(chunk.code[g.start_pc].b as usize) {
                    members.push(CseGroupMember {
                        atom: ic.atom,
                        kind,
                        is_write: false,
                    });
                }
                group_infos.push(CseGroupInfo {
                    start_pc: g.start_pc,
                    init_shape: shape_id,
                    require_plain_kind,
                    has_proto_member: kind.needs_proto_epoch(),
                    members,
                    call_pcs: Vec::new(),
                });
            }
        }
        if !group_infos.is_empty() {
            for (pc, op) in ops.iter().enumerate() {
                let gid = op_group_id[pc];
                if gid == usize::MAX {
                    continue;
                }
                let info_idx = gid_to_info[gid];
                if info_idx == usize::MAX {
                    continue;
                }
                let info = &mut group_infos[info_idx];
                match *op {
                    CseSlotOp::UseGroup { kind, .. } => {
                        if let Some(ic) = chunk.prop_ics.get(chunk.code[pc].b as usize) {
                            let m = CseGroupMember {
                                atom: ic.atom,
                                kind,
                                is_write: false,
                            };
                            if !info.members.contains(&m) {
                                info.members.push(m);
                            }
                            if kind.needs_proto_epoch() {
                                info.has_proto_member = true;
                            }
                        }
                    }
                    CseSlotOp::SetPropFastPreserve {
                        kind,
                        cse_slot: Some(_),
                        ..
                    } => {
                        if let Some(ic) = chunk.prop_ics.get(chunk.code[pc].b as usize) {
                            let m = CseGroupMember {
                                atom: ic.atom,
                                kind,
                                is_write: true,
                            };
                            if !info.members.contains(&m) {
                                info.members.push(m);
                            }
                        }
                    }
                    _ => {}
                }
            }
            for &(call_pc, gid) in &call_recv_gids {
                let info_idx = gid_to_info[gid];
                if info_idx != usize::MAX {
                    let info = &mut group_infos[info_idx];
                    if !info.call_pcs.contains(&call_pc) {
                        info.call_pcs.push(call_pc);
                    }
                }
            }
        }
    }

    CseSlotPlan {
        ops,
        slow_clear_mask,
        call_recv_cse,
        group_infos,
        num_slots,
        total_reuses,
    }
}

// ============================================================================
// Static Pre-Pass 3: CFG Reaching-Definitions Stack-Iterator Planner (`for..of`)
// ============================================================================

/// Maximum compact zero-allocation stack iterator slots (Array + Set) per function.
pub const MAX_STACK_ITER_SLOTS: usize = 16;

/// Maximum distinct sync `Op::IterInit` sites on a single virtual register tracked by the exact
/// 64-bit bitmask reaching-definitions lattice.
const MAX_INITS_PER_REG: usize = 64;

/// One eligible synchronous `Op::IterInit` site approved for zero-alloc stack iteration
/// (supporting BOTH dense `Array` AND clean `ObjKind::Set` in `loop_compiler`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackIterSite {
    /// Bytecode PC of the synchronous `Op::IterInit` (`flags == 0`).
    pub init_pc: usize,
    /// Virtual register holding the iterator state.
    pub iter_reg: u16,
    /// Compact stack iterator slot index (`0..slot_count`).
    pub slot: u8,
}

/// Complete CFG reaching-definitions stack-iterator plan produced by [`analyze_stack_iters_cfg`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StackIterPlan {
    /// Per-PC assigned stack iterator slot (`Some(slot)` at every eligible `IterInit`,
    /// `IterNext`, and `IterClose`; `None` elsewhere).
    pub pc_slot: Vec<Option<u8>>,
    /// All eligible `Op::IterInit` sites sorted ascending by `init_pc`.
    pub sites: Vec<StackIterSite>,
    /// Total compact stack slots needed (`0..=MAX_STACK_ITER_SLOTS`).
    pub slot_count: u8,
}

impl StackIterPlan {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    #[inline]
    pub fn slot_at_pc(&self, pc: usize) -> Option<u8> {
        self.pc_slot.get(pc).copied().flatten()
    }

    #[inline]
    pub fn has_eligible_init(&self, init_pc: usize) -> bool {
        self.sites.iter().any(|s| s.init_pc == init_pc)
    }

    #[inline]
    pub fn init_site(&self, init_pc: usize) -> Option<&StackIterSite> {
        self.sites.iter().find(|s| s.init_pc == init_pc)
    }
}

/// CFG reaching-definitions planner identifying synchronous `Op::IterInit` (`flags == 0`) loops
/// eligible for zero-allocation stack iteration (dense `Array` + clean `ObjKind::Set`).
///
/// Unlike a naive linear whole-chunk scan (which rejects `for (let p of s)` whenever a prior or
/// later temporary reuses `iter_reg`), this runs an exact bounded-worklist reaching-definitions
/// pass over the CFG (`< 15 µs` even for 1,200-op chunks):
/// - An `IterInit(iter_reg, iterable)` at `init_pc` is eligible iff:
///   1. `iter_reg` is never captured as an upvalue;
///   2. every reachable `IterNext`/`IterClose` that `init_pc` reaches sees ONLY `init_pc` as
///      the reaching definition of `iter_reg` (never function entry, non-`IterInit` write, or a
///      second distinct `IterInit`);
///   3. `iter_reg` is never read by any non-iter opcode while `init_pc` can reach that PC;
///   4. conservative exception edges from `Op::PushHandler` (`catch` & `finally`) are respected.
pub fn analyze_stack_iters_cfg(code: &[Instr], n_regs: usize) -> StackIterPlan {
    analyze_stack_iters_cfg_with_captured(code, n_regs, &[])
}

/// Chunk-aware convenience wrapper computing exact `captured_locals` from `Op::CreateClosure`
/// targets in `vm.program.chunks` before running [`analyze_stack_iters_cfg_with_captured`].
pub fn analyze_stack_iters_cfg_for_chunk(vm: &Vm, chunk: &Chunk) -> StackIterPlan {
    let n_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
    let mut captured_locals = vec![false; n_regs];
    for &ins in &chunk.code {
        if ins.op == Op::CreateClosure {
            let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
            if let Some(tch) = vm.program.chunks.get(target) {
                for u in &tch.upvalues {
                    if u.is_local {
                        if let Some(slot) = captured_locals.get_mut(u.index as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        }
    }
    analyze_stack_iters_cfg_with_captured(&chunk.code, n_regs, &captured_locals)
}

/// Exact CFG reaching-definitions stack-iterator planner with caller-supplied `captured_locals`.
pub fn analyze_stack_iters_cfg_with_captured(
    code: &[Instr],
    n_regs: usize,
    captured_locals: &[bool],
) -> StackIterPlan {
    let code_len = code.len();
    let mut plan = StackIterPlan {
        pc_slot: vec![None; code_len],
        sites: Vec::new(),
        slot_count: 0,
    };
    if code_len == 0 || n_regs == 0 {
        return plan;
    }

    // 1. Collect all sync `Op::IterInit` (`flags == 0`) PCs grouped by candidate `iter_reg`.
    let mut cand_regs: Vec<u16> = Vec::new();
    let mut init_pcs_by_reg: Vec<Vec<usize>> = Vec::new();
    for (pc, &ins) in code.iter().enumerate() {
        if ins.op == Op::IterInit && ins.flags == 0 {
            let r = ins.dst;
            let ri = r as usize;
            if ri >= n_regs || captured_locals.get(ri).copied().unwrap_or(false) {
                continue;
            }
            if let Some(pos) = cand_regs.iter().position(|&cr| cr == r) {
                init_pcs_by_reg[pos].push(pc);
            } else {
                cand_regs.push(r);
                init_pcs_by_reg.push(vec![pc]);
            }
        }
    }
    if cand_regs.is_empty() {
        return plan;
    }

    // 2. Collect all exception handlers (`PushHandler`: `dst = err_reg`, `a = catch`, `b = finally`).
    let handlers: Vec<(usize, u16, Option<usize>, Option<usize>)> = code
        .iter()
        .enumerate()
        .filter(|(_, ins)| ins.op == Op::PushHandler)
        .map(|(push_pc, ins)| {
            let catch_pc = (ins.a != 0xFFFF && (ins.a as usize) < code_len).then_some(ins.a as usize);
            let fin_pc = (ins.b != 0xFFFF && (ins.b as usize) < code_len).then_some(ins.b as usize);
            (push_pc, ins.dst, catch_pc, fin_pc)
        })
        .collect();

    // Reusable worklist buffers (allocated once across all candidate registers).
    let mut init_mask_in = vec![0u64; code_len];
    let mut other_in = vec![false; code_len];
    let mut reached = vec![false; code_len];
    let mut in_work = vec![false; code_len];
    let mut worklist: Vec<usize> = Vec::with_capacity(64);
    let mut pc_to_init_idx = vec![u8::MAX; code_len];

    for (cand_idx, &r) in cand_regs.iter().enumerate() {
        if (plan.slot_count as usize) >= MAX_STACK_ITER_SLOTS {
            break;
        }
        let init_pcs = &init_pcs_by_reg[cand_idx];
        if init_pcs.len() > MAX_INITS_PER_REG {
            continue;
        }

        // Map each `init_pc` on register `r` to bit index `0..init_pcs.len()`.
        for (bit_idx, &ipc) in init_pcs.iter().enumerate() {
            pc_to_init_idx[ipc] = bit_idx as u8;
        }

        init_mask_in.fill(0);
        other_in.fill(false);
        reached.fill(false);
        in_work.fill(false);
        worklist.clear();

        // Function entry: `r` holds an entry/undefined value (NOT an `IterInit`).
        other_in[0] = true;
        reached[0] = true;
        worklist.push(0);
        in_work[0] = true;

        // Forward CFG reaching-definitions fixpoint (monotone over `(init_mask: u64, other: bool)`).
        while let Some(pc) = worklist.pop() {
            in_work[pc] = false;
            let ins = code[pc];
            let m_in = init_mask_in[pc];
            let o_in = other_in[pc];

            let (m_out, o_out) = if ins.op == Op::IterInit && ins.flags == 0 && ins.dst == r {
                let bit_idx = pc_to_init_idx[pc];
                (1u64 << (bit_idx as u32), false)
            } else if instr_writes_reg(ins, r) {
                (0u64, true)
            } else {
                (m_in, o_in)
            };

            let mut push_edge = |tgt: usize, tm: u64, to: bool| {
                if tgt >= code_len {
                    return;
                }
                let mut changed = !reached[tgt];
                reached[tgt] = true;
                let next_m = init_mask_in[tgt] | tm;
                if next_m != init_mask_in[tgt] {
                    init_mask_in[tgt] = next_m;
                    changed = true;
                }
                if to && !other_in[tgt] {
                    other_in[tgt] = true;
                    changed = true;
                }
                if changed && !in_work[tgt] {
                    in_work[tgt] = true;
                    worklist.push(tgt);
                }
            };

            match ins.op {
                Op::Jump => push_edge(ins.get_u32() as usize, m_out, o_out),
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    push_edge(ins.get_u32() as usize, m_out, o_out);
                    push_edge(pc + 1, m_out, o_out);
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    push_edge(ins.b as usize, m_out, o_out);
                    push_edge(pc + 1, m_out, o_out);
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => push_edge(pc + 1, m_out, o_out),
            }

            // Conservative exception propagation to active catch/finally pads covering `pc`.
            for &(push_pc, err_reg, catch_opt, fin_opt) in &handlers {
                if pc <= push_pc {
                    continue;
                }
                if let Some(cpc) = catch_opt {
                    if cpc <= push_pc || pc < cpc {
                        if err_reg == r {
                            push_edge(cpc, 0, true);
                        } else {
                            push_edge(cpc, m_in, o_in);
                        }
                    }
                }
                if let Some(fpc) = fin_opt {
                    if fpc <= push_pc || pc < fpc {
                        push_edge(fpc, m_in, o_in);
                    }
                }
            }
        }

        // Verify each `init_pc` bit:
        // Disqualify any `init_k` if it reaches a non-iter read of `r` OR an `IterNext`/`IterClose`
        // that is also reached by `other` or by another distinct `IterInit`.
        let mut bad_mask: u64 = 0;
        let mut consumer_pcs: Vec<(usize, u8)> = Vec::new();
        for (bit_idx, &ipc) in init_pcs.iter().enumerate() {
            if !reached[ipc] {
                bad_mask |= 1u64 << (bit_idx as u32);
            }
        }

        for pc in 0..code_len {
            if !reached[pc] {
                continue;
            }
            let ins = code[pc];
            let m = init_mask_in[pc];
            let o = other_in[pc];
            if m == 0 || !instr_reads_reg(ins, r) {
                continue;
            }
            let valid_iter_consume = (ins.op == Op::IterNext
                && ins.flags == 0
                && ins.a == r
                && ins.dst != r
                && ins.b != r)
                || (ins.op == Op::IterClose
                    && (ins.flags & 2) == 0
                    && ins.a == r
                    && ins.b != r);
            if !valid_iter_consume {
                bad_mask |= m;
            } else if o || m.count_ones() != 1 {
                bad_mask |= m;
            } else {
                consumer_pcs.push((pc, m.trailing_zeros() as u8));
            }
        }

        // Clear temporary `pc_to_init_idx` entries for this register.
        for &ipc in init_pcs {
            pc_to_init_idx[ipc] = u8::MAX;
        }

        // Assign one compact stack slot for all surviving `IterInit`s sharing register `r`
        // (they live in the same register `r` and are proven pairwise non-interfering!).
        let valid_mask = if init_pcs.len() == 64 {
            !bad_mask
        } else {
            ((1u64 << (init_pcs.len() as u32)) - 1) & !bad_mask
        };
        if valid_mask == 0 {
            continue;
        }

        let slot = plan.slot_count;
        plan.slot_count += 1;
        for (bit_idx, &ipc) in init_pcs.iter().enumerate() {
            if (valid_mask & (1u64 << (bit_idx as u32))) != 0 {
                plan.pc_slot[ipc] = Some(slot);
                plan.sites.push(StackIterSite {
                    init_pc: ipc,
                    iter_reg: r,
                    slot,
                });
            }
        }
        for &(cpc, bit_idx) in &consumer_pcs {
            if (valid_mask & (1u64 << (bit_idx as u32))) != 0 {
                plan.pc_slot[cpc] = Some(slot);
            }
        }
    }

    plan.sites.sort_by_key(|s| s.init_pc);
    plan
}

// ============================================================================
// Static Pre-Pass 4: Receiver Shape-Splitting Planner (`plan_receiver_shape_splits`)
// ============================================================================

/// Maximum bytecode instruction span (`end_pc - start_pc`) for one shape-split sub-region.
pub const MAX_SHAPE_SPLIT_OPS: usize = 60;

/// Minimum polymorphic `GetProp`/`CallThis` uses of `recv_reg` inside a split region.
pub const MIN_SHAPE_SPLIT_USES: usize = 3;

/// Planned receiver shape-split sub-region inside a hot inner loop body.
///
/// Wave 2 (`loop_shapes.rs`) emits ONE shape dispatch on `recv_reg` at `start_pc` and
/// `shape_count` (`2..=3`) specialized monomorphic arms over `code[start_pc..end_pc]`,
/// plus a generic fallback arm joining cleanly at `end_pc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeSplitRegion {
    /// Inclusive start PC of the specialized sub-region.
    pub start_pc: usize,
    /// Exclusive end PC of the specialized sub-region (`end_pc - start_pc <= MAX_SHAPE_SPLIT_OPS`).
    pub end_pc: usize,
    /// Receiver virtual register whose `ShapeId` is dispatched once at `start_pc`.
    pub recv_reg: u16,
    /// 2..=3 dominant observed `ShapeId`s (unused trailing entries set to `u32::MAX`).
    pub shapes: [ShapeId; 3],
    /// Number of valid dominant shapes in `shapes` (`2` or `3`).
    pub shape_count: u8,
    /// Number of polymorphic `GetProp`/`CallThis` uses of `recv_reg` inside `[start_pc, end_pc)`.
    pub poly_use_count: u16,
}

#[inline]
fn is_shape_split_disallowed_op(op: Op) -> bool {
    matches!(
        op,
        Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally
            | Op::Yield
            | Op::YieldStar
            | Op::Await
            | Op::DeleteProp
            | Op::DeleteElem
            | Op::ObjectSpread
    )
}

/// Extract observed polymorphic `ShapeId`s `(shape_id, hits_weight)` for a single `GetProp` or
/// `CallThis` instruction on `recv_reg`. Returns `true` iff the site is genuinely polymorphic
/// (`2..=4` shapes, not cold / monomorphic / megamorphic).
fn collect_poly_site_shapes(
    ins: Instr,
    pc: usize,
    recv_reg: u16,
    prop_ics: &[PropIc],
    call_feedback: &[CallSiteFeedback],
    out: &mut [(ShapeId, u32); 4],
) -> usize {
    match ins.op {
        Op::GetProp if ins.a == recv_reg => {
            let Some(ic) = prop_ics.get(ins.b as usize) else {
                return 0;
            };
            if ic.state != 4 {
                return 0;
            }
            let n = (ic.pic_len as usize).min(ic.entries.len());
            if n < 2 {
                return 0;
            }
            let mut count = 0usize;
            for e in &ic.entries[..n] {
                if e.shape_id == u32::MAX || !matches!(e.kind, 1 | 3) {
                    continue;
                }
                if !out[..count].iter().any(|&(s, _)| s == e.shape_id) && count < 4 {
                    out[count] = (e.shape_id, 1);
                    count += 1;
                }
            }
            if count >= 2 { count } else { 0 }
        }
        Op::CallThis if ins.b == recv_reg => {
            let Some(fb) = call_feedback.iter().find(|s| s.pc == pc as u32) else {
                return 0;
            };
            if fb.state < 2 || fb.state == 255 {
                return 0;
            }
            let n = (fb.len as usize).min(fb.entries.len());
            let mut count = 0usize;
            for e in &fb.entries[..n] {
                if e.recv_shape == u32::MAX {
                    continue;
                }
                if let Some(slot) = out[..count].iter_mut().find(|(s, _)| *s == e.recv_shape) {
                    slot.1 = slot.1.saturating_add(e.hits.max(1));
                } else if count < 4 {
                    out[count] = (e.recv_shape, e.hits.max(1));
                    count += 1;
                }
            }
            if count >= 2 { count } else { 0 }
        }
        _ => 0,
    }
}

/// Identify hot inner loop sub-regions (`<= 60` ops, single-entry/single-exit) where a single
/// receiver register `recv_reg` has `>= 3` polymorphic `GetProp`/`CallThis` uses sharing
/// `2..=3` dominant `ShapeId`s (e.g., `ev` in `06_shapes_polymorphic`, `token` in `marked.parse`,
/// `node` in `acorn`).
pub fn plan_receiver_shape_splits(
    code: &[Instr],
    prop_ics: &[PropIc],
    call_feedback: &[CallSiteFeedback],
) -> Vec<ShapeSplitRegion> {
    let code_len = code.len();
    if code_len < MIN_SHAPE_SPLIT_USES {
        return Vec::new();
    }

    // 1. Collect all natural loops `(hdr_pc, back_pc)` from backward jumps and collect external
    //    jump-in target bounds for O(1) SESE validation.
    let mut loops: Vec<(usize, usize)> = Vec::new();
    let mut jump_sources_for_target: Vec<Vec<usize>> = vec![Vec::new(); code_len];
    let mut is_handler_target = vec![false; code_len];

    for (pc, &ins) in code.iter().enumerate() {
        if let Some(tgt) = jump_target(ins) {
            if tgt < code_len {
                jump_sources_for_target[tgt].push(pc);
                if tgt <= pc {
                    loops.push((tgt, pc));
                }
            }
        }
        if ins.op == Op::PushHandler {
            if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                is_handler_target[ins.a as usize] = true;
            }
            if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                is_handler_target[ins.b as usize] = true;
            }
        }
    }
    if loops.is_empty() {
        return Vec::new();
    }

    // Keep innermost loops (a loop that strictly contains another backward jump is outer;
    // scanning inner loops keeps split regions tight and avoids duplicating nested loops).
    loops.sort_unstable();
    loops.dedup();
    let inner_loops: Vec<(usize, usize)> = loops
        .iter()
        .copied()
        .filter(|&(h, b)| !loops.iter().any(|&(h2, b2)| (h2, b2) != (h, b) && h2 >= h && b2 <= b))
        .collect();

    let mut candidates: Vec<ShapeSplitRegion> = Vec::new();

    for (hdr_pc, back_pc) in inner_loops {
        // Collect all registers that appear as receiver in >= 1 polymorphic GetProp/CallThis
        // inside `(hdr_pc..back_pc)`.
        let mut poly_sites: Vec<(usize, u16)> = Vec::new();
        let mut tmp_shapes = [(u32::MAX, 0u32); 4];
        for pc in hdr_pc..back_pc {
            let ins = code[pc];
            let cand_reg = match ins.op {
                Op::GetProp => Some(ins.a),
                Op::CallThis => Some(ins.b),
                _ => None,
            };
            if let Some(r) = cand_reg {
                if collect_poly_site_shapes(ins, pc, r, prop_ics, call_feedback, &mut tmp_shapes)
                    >= 2
                {
                    poly_sites.push((pc, r));
                }
            }
        }
        if poly_sites.len() < MIN_SHAPE_SPLIT_USES {
            continue;
        }

        // Gather distinct candidate receiver registers inside this inner loop.
        let mut recv_regs: Vec<u16> = poly_sites.iter().map(|&(_, r)| r).collect();
        recv_regs.sort_unstable();
        recv_regs.dedup();

        for recv_reg in recv_regs {
            let reg_pcs: Vec<usize> = poly_sites
                .iter()
                .filter(|&&(_, r)| r == recv_reg)
                .map(|&(pc, _)| pc)
                .collect();
            if reg_pcs.len() < MIN_SHAPE_SPLIT_USES {
                continue;
            }

            // Try clean contiguous sub-ranges `[first_use..=last_use]` within the loop body
            // where `recv_reg` is never overwritten and span <= MAX_SHAPE_SPLIT_OPS.
            let mut best_for_reg: Option<ShapeSplitRegion> = None;

            for i in 0..reg_pcs.len() {
                let start_pc = reg_pcs[i];
                for j in (i + MIN_SHAPE_SPLIT_USES - 1)..reg_pcs.len() {
                    let mut end_pc = reg_pcs[j] + 1;
                    // Expand `end_pc` to close any internal forward branch whose target sits
                    // slightly past `reg_pcs[j]` (still within `back_pc` & `MAX_SHAPE_SPLIT_OPS`).
                    let mut expanded = true;
                    let mut valid_span = true;
                    while expanded {
                        expanded = false;
                        if end_pc > back_pc || end_pc - start_pc > MAX_SHAPE_SPLIT_OPS {
                            valid_span = false;
                            break;
                        }
                        for pc in start_pc..end_pc {
                            let ins = code[pc];
                            if is_shape_split_disallowed_op(ins.op)
                                || instr_writes_reg(ins, recv_reg)
                                || matches!(ins.op, Op::Return | Op::ReturnUndefined | Op::Throw)
                            {
                                valid_span = false;
                                break;
                            }
                            if let Some(tgt) = jump_target(ins) {
                                if tgt <= pc || tgt < start_pc || tgt > back_pc {
                                    valid_span = false;
                                    break;
                                }
                                if tgt > end_pc {
                                    end_pc = tgt;
                                    expanded = true;
                                }
                            }
                        }
                        if !valid_span {
                            break;
                        }
                    }
                    if !valid_span || end_pc - start_pc > MAX_SHAPE_SPLIT_OPS {
                        continue;
                    }

                    // Single-entry check: no instruction strictly inside `(start_pc..end_pc)` may
                    // be targeted by a jump originating outside `[start_pc, end_pc)` or a handler!
                    let mut single_entry = true;
                    for pc in (start_pc + 1)..end_pc {
                        if is_handler_target[pc]
                            || jump_sources_for_target[pc]
                                .iter()
                                .any(|&src| src < start_pc || src >= end_pc)
                        {
                            single_entry = false;
                            break;
                        }
                    }
                    if !single_entry {
                        continue;
                    }

                    // Aggregate dominant shapes across all polymorphic uses of `recv_reg` in `[start_pc, end_pc)`.
                    // Entry: `(shape_id, distinct_site_count, total_weight)`.
                    let mut shape_stats: Vec<(ShapeId, u16, u32)> = Vec::new();
                    let mut poly_use_count: u16 = 0;

                    for pc in start_pc..end_pc {
                        let ins = code[pc];
                        let n_sh = collect_poly_site_shapes(
                            ins,
                            pc,
                            recv_reg,
                            prop_ics,
                            call_feedback,
                            &mut tmp_shapes,
                        );
                        if n_sh >= 2 {
                            poly_use_count = poly_use_count.saturating_add(1);
                            for &(sh, w) in &tmp_shapes[..n_sh] {
                                if let Some(entry) = shape_stats.iter_mut().find(|e| e.0 == sh) {
                                    entry.1 = entry.1.saturating_add(1);
                                    entry.2 = entry.2.saturating_add(w);
                                } else {
                                    shape_stats.push((sh, 1, w));
                                }
                            }
                        }
                    }

                    if (poly_use_count as usize) < MIN_SHAPE_SPLIT_USES || shape_stats.len() < 2 {
                        continue;
                    }

                    // Sort dominant shapes by `(sites_seen_in DESC, hits_weight DESC, shape_id ASC)`.
                    shape_stats.sort_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| b.2.cmp(&a.2))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let kept = shape_stats.len().min(3);
                    // Require at least 2 dominant shapes to be shared across >= 2 polymorphic sites!
                    let shared_dominant = shape_stats[..kept].iter().filter(|e| e.1 >= 2).count();
                    if shared_dominant < 2 {
                        continue;
                    }

                    let mut shapes = [u32::MAX; 3];
                    for k in 0..kept {
                        shapes[k] = shape_stats[k].0;
                    }
                    let region = ShapeSplitRegion {
                        start_pc,
                        end_pc,
                        recv_reg,
                        shapes,
                        shape_count: kept as u8,
                        poly_use_count,
                    };

                    let is_better = match best_for_reg {
                        None => true,
                        Some(prev) => {
                            region.poly_use_count > prev.poly_use_count
                                || (region.poly_use_count == prev.poly_use_count
                                    && (region.end_pc - region.start_pc)
                                        < (prev.end_pc - prev.start_pc))
                        }
                    };
                    if is_better {
                        best_for_reg = Some(region);
                    }
                }
            }

            if let Some(region) = best_for_reg {
                candidates.push(region);
            }
        }
    }

    // Greedily pick highest-value non-overlapping regions, then return sorted by `start_pc`.
    candidates.sort_by(|a, b| {
        b.poly_use_count
            .cmp(&a.poly_use_count)
            .then_with(|| (a.end_pc - a.start_pc).cmp(&(b.end_pc - b.start_pc)))
            .then_with(|| a.start_pc.cmp(&b.start_pc))
    });
    let mut chosen: Vec<ShapeSplitRegion> = Vec::new();
    for c in candidates {
        let overlaps = chosen
            .iter()
            .any(|e| c.start_pc < e.end_pc && e.start_pc < c.end_pc);
        if !overlaps {
            chosen.push(c);
        }
    }
    chosen.sort_by_key(|r| r.start_pc);
    chosen
}

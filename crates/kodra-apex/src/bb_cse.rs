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
use kodra_bytecode::{Chunk, Constant, Instr, Op};
use kodra_vm::shape::INVALID_OBJ;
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
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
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

        // `LoadSuperCtor` writes `dst` on every sub-op except flag 6 (TDZ check only).
        Op::LoadSuperCtor => {
            if ins.flags == 6 {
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
fn inspect_mono_get_prop_ic(vm: &Vm, chunk: &Chunk, ic_idx: usize) -> Option<(u32, KnownSlotKind)> {
    let ic = chunk.prop_ics.get(ic_idx)?;
    if ic.shape_id == u32::MAX {
        return None;
    }
    let sh = vm.heap.shapes.shapes.get(ic.shape_id as usize)?;
    if sh.has_own_accessor {
        return None;
    }
    if ic.state == 1 {
        if sh.lookup(ic.atom) == Some(ic.slot) {
            return Some((ic.shape_id, KnownSlotKind::from_own_slot(ic.slot)));
        }
    } else if ic.state == 3 && !is_special_prop(ic.atom) && ic.proto_obj != u32::MAX {
        if let Some((poid, slot)) = resolve_proto_slot_clean(vm, ic.shape_id, ic.atom) {
            if poid == ic.proto_obj && slot == ic.slot {
                return Some((ic.shape_id, KnownSlotKind::from_proto_slot(poid, slot)));
            }
        }
    }
    None
}

/// Verify whether `SetProp` at `ic_idx` is a warm monomorphic clean own writable overwrite
/// (`ic.state == 1`, `!sh.has_own_accessor`, `sh.is_writable(slot)` — zero shape transition!).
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
    ///   `[Rsp + CSE_PTR_OFF + slot * 8]`.
    /// - Cold slow path (`shape != shape_id`): stores `0` into `[Rsp + CSE_PTR_OFF + slot * 8]`.
    /// - If `require_plain_kind` is `true`, the fast path MUST check `obj.kind == ObjKind::Plain`
    ///   (because at least one access in the group touches a special prop like `length`/`name`/`size`).
    StartGroup {
        slot: u8,
        shape_id: u32,
        kind: KnownSlotKind,
        needs_proto_epoch: bool,
        require_plain_kind: bool,
    },
    /// Subsequent `GetProp` #2..#K on the same object & shape in the same basic block!
    /// Emits 3-instruction fast path:
    ///   `mov rdx, [rsp + CSE_PTR_OFF + slot * 16]`
    ///   `test rdx, rdx; jz slow_ic`
    ///   `mov rax, [rdx + byte_off]` (or overflow / `proto_epoch`-guarded proto load).
    UseGroup {
        slot: u8,
        shape_id: u32,
        kind: KnownSlotKind,
        needs_proto_epoch: bool,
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
    /// - Fast path preserves all active CSE slots at ZERO extra cost.
    /// - Cold slow path zeroes every slot bit set in `clear_mask_on_slow`.
    SetPropFastPreserve {
        shape_id: u32,
        kind: KnownSlotKind,
        clear_mask_on_slow: u8,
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
}

#[derive(Clone, Copy)]
struct ActiveCseSlot {
    group_id: usize,
    shape_id: u32,
    /// `0` = monomorphic (`shape_id`); `2..=3` = polymorphic (`poly_shapes[..poly_count]`).
    poly_count: u8,
    poly_shapes: [u32; 3],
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
    }

    /// Remove `reg` from this slot's alias list. Returns `true` if `reg` was present AND no live
    /// aliases remain.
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
        removed && !any_left
    }
}

#[derive(Clone, Copy)]
struct GroupRecord {
    start_pc: usize,
    last_use_pc: usize,
    slot: u8,
    use_count: usize,
    require_plain_kind: bool,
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
        if sh.has_own_accessor || sh.lookup(ic.atom) != Some(e.slot) {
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

/// Full-featured CSE slot planner for `loop_compiler.rs`:
/// - `pure_inlined_calls`: preserves live CSE slots across pure inlined `Call`/`CallThis` PCs
///   (while recording `slow_clear_mask[pc]` so any cold guard-miss / slow path clears them!).
/// - `skip_get_props`: skips fused `GetProp` PCs eliminated by `micro_inline` so they never
///   create or reference CSE slots.
/// - `propagate_single_pred_fwd`: when `true`, soundly propagates live CSE slots across forward
///   single-predecessor `else` / `else if` targets (`!fallthrough && in_degree == 1 && src < tgt`),
///   eliminating redundant shape checks across `if (f.pago === 1) { ... } else { f.valor ... }`
///   and `if (e.kind === "credit") { ... } else if (e.kind === "refund") { ... } else { ... }`!
pub fn analyze_chunk_cse_slots_extended(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    pure_inlined_calls: Option<&[bool]>,
    skip_get_props: Option<&[bool]>,
    propagate_single_pred_fwd: bool,
) -> CseSlotPlan {
    let code_len = chunk.code.len();
    let mut ops = vec![CseSlotOp::Normal; code_len];
    let mut active: [Option<ActiveCseSlot>; MAX_CSE_SLOTS] = [None; MAX_CSE_SLOTS];
    let mut groups: Vec<GroupRecord> = Vec::new();
    let mut call_recv_cse: Vec<(usize, CallRecvCse)> = Vec::new();
    let mut total_reuses = 0usize;
    let mut tick = 0u32;

    // Optional forward single-predecessor `else` / `else if` map:
    // `single_fwd_pred[tgt] == Some(src)` iff `tgt` has NO fallthrough from `tgt - 1`, is NOT
    // an exception handler pad, and has EXACLY ONE incoming jump edge `src -> tgt` with `src < tgt`.
    let mut single_fwd_pred: Vec<Option<usize>> = Vec::new();
    let mut saved_branch_state: Vec<Option<[Option<ActiveCseSlot>; MAX_CSE_SLOTS]>> = Vec::new();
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

    let on_write_reg = |reg: u16,
                        active: &mut [Option<ActiveCseSlot>; MAX_CSE_SLOTS],
                        groups: &[GroupRecord]|
     -> Option<u8> {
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

    for (pc, &ins) in chunk.code.iter().enumerate() {
        tick = tick.wrapping_add(1);
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            if propagate_single_pred_fwd {
                if let Some(saved) = saved_branch_state.get_mut(pc).and_then(Option::take) {
                    active = saved;
                } else {
                    active = [None; MAX_CSE_SLOTS];
                }
            } else {
                active = [None; MAX_CSE_SLOTS];
            }
        }

        let is_pure_inlined_call = matches!(ins.op, Op::Call | Op::CallThis)
            && pure_inlined_calls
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
                    if let Some(killed) = on_write_reg(dst, &mut active, &groups) {
                        ops[pc] = CseSlotOp::InvalidateSlot(killed);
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
            Op::GetProp if is_skipped_get_prop => {
                // Fused `GetProp` eliminated by `micro_inline`: never start/use a CSE slot,
                // conservatively invalidate `ins.dst`.
                let _ = on_write_reg(ins.dst, &mut active, &groups);
            }
            Op::GetProp => {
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
                                    ops[pc] = CseSlotOp::UseGroup {
                                        slot: s as u8,
                                        shape_id: slot_shape,
                                        kind,
                                        needs_proto_epoch: kind.needs_proto_epoch(),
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
                    if !handled && dst != obj_reg {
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
                        if let Some((shape_id, kind)) = inspect_mono_get_prop_ic(vm, chunk, ic_idx)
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
                            });
                            active[chosen] = Some(ActiveCseSlot {
                                group_id,
                                shape_id,
                                poly_count: 0,
                                poly_shapes: [0; 3],
                                regs: [Some(obj_reg), None, None, None],
                                cached_props: [None; 4],
                                last_touch: tick,
                            });
                            ops[pc] = CseSlotOp::StartGroup {
                                slot: chosen as u8,
                                shape_id,
                                kind,
                                needs_proto_epoch: kind.needs_proto_epoch(),
                                require_plain_kind: req_plain,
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
                                });
                                active[chosen] = Some(ActiveCseSlot {
                                    group_id,
                                    shape_id: u32::MAX,
                                    poly_count: count,
                                    poly_shapes: shapes,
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

                // Always invalidate `dst` AFTER processing the read of `obj_reg`!
                let _ = on_write_reg(dst, &mut active, &groups);
                if let Some(src_r) = alias_from_reg {
                    if dst != src_r {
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
                    if dst != obj_reg {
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
                // Any `SetProp` can overwrite a cached property value even without shape change!
                for st in active.iter_mut().flatten() {
                    st.clear_cached_props();
                }
                if let Some((shape_id, kind)) = inspect_mono_writable_set_prop_ic(vm, chunk, ic_idx)
                {
                    ops[pc] = CseSlotOp::SetPropFastPreserve {
                        shape_id,
                        kind,
                        clear_mask_on_slow: 0,
                    };
                } else {
                    active = [None; MAX_CSE_SLOTS];
                    ops[pc] = CseSlotOp::InvalidateAll;
                }
            }
            _ if is_pure_inlined_call => {
                // If this is a pure inlined `CallThis` whose receiver `ins.b` is ALREADY live in
                // a mono or poly CSE slot, record `CallRecvCse` so `emit_inlined_call` dispatches
                // directly off the cached `(ptr, way)` with ZERO tag/kind/oid/shape checks!
                if propagate_single_pred_fwd && ins.op == Op::CallThis {
                    let recv_reg = ins.b;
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
                                break;
                            }
                        }
                    }
                }
                // Pure inlined call cannot mutate shapes or run arbitrary JS on fast path,
                // only writes its return register `ins.dst`.
                if let Some(killed) = on_write_reg(ins.dst, &mut active, &groups) {
                    ops[pc] = CseSlotOp::InvalidateSlot(killed);
                }
            }
            _ if is_unconditional_cse_barrier(chunk, ins) => {
                active = [None; MAX_CSE_SLOTS];
                ops[pc] = CseSlotOp::InvalidateAll;
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                let mut killed = None;
                if let Some(r) = w0 {
                    killed = on_write_reg(r, &mut active, &groups);
                }
                if let Some(r) = w1 {
                    if let Some(k2) = on_write_reg(r, &mut active, &groups) {
                        killed = Some(k2);
                    }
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
                    saved_branch_state[tgt] = Some(active);
                }
            }
        }

        if is_unconditional_terminator(ins) {
            active = [None; MAX_CSE_SLOTS];
        }
    }

    // Finalize: revert unused tentative `StartGroup`s, patch `require_plain_kind` on committed
    // `StartGroup`s, compact slot count, and compute exact `slow_clear_mask[pc]` for every PC
    // strictly inside `(start_pc..last_use_pc)`.
    let mut slow_clear_mask = vec![0u8; code_len];
    let mut num_slots = 0u8;

    for g in &groups {
        if g.use_count == 0 {
            ops[g.start_pc] = CseSlotOp::Normal;
            continue;
        }
        if g.slot + 1 > num_slots {
            num_slots = g.slot + 1;
        }
        match &mut ops[g.start_pc] {
            CseSlotOp::StartGroup {
                require_plain_kind, ..
            }
            | CseSlotOp::StartPolyGroup {
                require_plain_kind, ..
            } => {
                *require_plain_kind = g.require_plain_kind;
            }
            _ => {}
        }
        let bit = 1u8 << g.slot;
        for p in (g.start_pc + 1)..g.last_use_pc {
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

    CseSlotPlan {
        ops,
        slow_clear_mask,
        call_recv_cse,
        num_slots,
        total_reuses,
    }
}

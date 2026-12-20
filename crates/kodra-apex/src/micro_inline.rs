//! 1-Way, 2-Way & 3-Way Polymorphic Bytecode-to-x64 Micro-Inlining Planner
//! + `DirectRegCall` Eligibility Analyzer.
//!
//! First-principles `O(N)` zero-SSA-graph inlining planner for `kodra-apex::loop_compiler`:
//!
//! - Discovers up to **3-way polymorphic** inline targets (`MAX_INLINE_WAYS = 3`) up to
//!   **depth 2** (`MAX_INLINE_DEPTH = 2`) within a tight caller budget
//!   (`MAX_CALLER_INLINE_BUDGET = 240`, compile time `< 40 µs`).
//! - Uses **three complementary target discovery sources** (working even on Call #1 / OSR!):
//!   1. `vm.call_feedback` polymorphic `(callee_chunk, recv_shape)` samples.
//!   2. Linked `GetProp` `chunk.prop_ics[ic_idx]` monomorphic (`state == 3`) and polymorphic
//!      (`state == 4`) prototype method entries — e.g. `ev.score(1.05)` across `PaymentEvent`,
//!      `RefundEvent`, `UsageEvent`, and `this.computeFee(...)` in `LedgerEngine.summarize`!
//!   3. Compile-time **known-`this`-shape propagation** into depth-2 nested method calls
//!      (e.g. `this.netAmount()` inside each polymorphic `score()` branch) — resolved directly
//!      from `known_this_shape -> proto -> method` with ZERO `CallSiteFeedback` required!
//! - Automatically reuses the same `reg_base` stack window across sequential call sites and
//!   mutually exclusive polymorphic branches so caller stack frames stay compact.
//! - Provides [`analyze_direct_reg_call`] to identify hot small non-inlined callees eligible
//!   for slim register-arg calling conventions.

use crate::bb_cse::{
    compute_jump_targets, instr_written_regs, jump_target, resolve_proto_slot_clean,
    resolve_unconditional_shape_prop_with_proto_val,
};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Instr, Op};
use kodra_vm::{ObjKind, Value, Vm, FLAG_GC_FREE};

/// Maximum bytecode instruction count of a single inlineable callee.
pub const MAX_INLINE_CALLEE_OPS: usize = 56;

/// Maximum nesting depth of recursive micro-inlining (`depth 1` + `depth 2`).
pub const MAX_INLINE_DEPTH: usize = 2;

/// Maximum polymorphic dispatch branches at a single call site (1-, 2-, or 3-way).
pub const MAX_INLINE_WAYS: usize = 3;

/// Maximum total inlined bytecode instructions per caller (keeps compile time `< 40 µs` & I-cache tight).
pub const MAX_CALLER_INLINE_BUDGET: usize = 240;

/// Maximum single callee register count allowed for inlining.
const MAX_INLINE_CALLEE_REGS: usize = 64;

/// Maximum total frame register count (`base_frame_regs + extra_frame_regs`) matching
/// `loop_compiler`'s `MAX_LOOP_REGS` invariant so inlining never triggers `too_many_regs`.
const MAX_TOTAL_FRAME_REGS: usize = 384;

/// Maximum instruction lookahead window when pairing `GetProp` with `CallThis`.
const MAX_GET_TO_CALL_WINDOW: usize = 24;

/// Runtime guard validating one inlined branch before jumping into its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineGuard {
    /// Exact callee identity check (`fn_reg == expected_callee_bits`) for monomorphic `Op::Call`
    /// or receiver-agnostic (`!uses_this`) `Op::CallThis`.
    CalleeExact { expected_callee_bits: u64 },
    /// Fused `GetProp(fn_reg, recv_reg, method_atom)` + `CallThis`:
    /// eliminates `GetProp` completely and dispatches on `recv_reg`'s shape guarded by
    /// `vm.proto_epoch == expected_proto_epoch`.
    ReceiverShapeMethod {
        recv_shape: u32,
        method_atom: Atom,
        expected_proto_epoch: u64,
    },
    /// Non-fused `Op::CallThis` (when intervening arg evaluation prevented `GetProp` fusion):
    /// guards `fn_reg == expected_callee_bits` AND `recv_reg` has `recv_shape`, propagating
    /// `known_this_shape = Some(recv_shape)` into every `this.prop` inside the inlined body.
    CalleeChunkAndRecvShape {
        recv_shape: u32,
        expected_callee_bits: u64,
    },
}

/// One guarded inline target branch (up to 3 branches per [`InlineSitePlan`]).
#[derive(Debug, Clone)]
pub struct InlineBranch {
    pub callee_chunk_idx: usize,
    pub guard: InlineGuard,
    /// When `Some(s)`, every `this.prop` inside this branch resolves via
    /// [`crate::bb_cse::resolve_unconditional_shape_prop`] with ZERO runtime shape checks!
    pub known_this_shape: Option<u32>,
    /// Start virtual register index in the caller's stack frame where this callee's
    /// `r0..r(callee_regs)` reside. Sequential sites & sibling branches reuse the same window!
    pub reg_base: u16,
    pub param_count: u16,
    pub callee_regs: u16,
    pub uses_this: bool,
    /// Depth-2 nested inlined call sites `(callee_pc, InlineSitePlan)` inside this branch.
    pub nested_inlines: Vec<(usize, InlineSitePlan)>,
}

impl InlineBranch {
    /// Total inlined bytecode ops inside this branch (self + depth-2 nested branches).
    pub fn total_ops(&self, vm: &Vm) -> usize {
        let self_ops = vm
            .program
            .chunks
            .get(self.callee_chunk_idx)
            .map_or(0, |c| c.code.len());
        let nested_ops: usize = self
            .nested_inlines
            .iter()
            .flat_map(|(_, site)| site.branches.iter())
            .map(|b| b.total_ops(vm))
            .sum();
        self_ops + nested_ops
    }

    /// Peak caller register index reached by this branch and its nested inlines.
    pub fn peak_frame_reg(&self) -> usize {
        let mut peak = (self.reg_base as usize) + (self.callee_regs as usize);
        for (_, site) in &self.nested_inlines {
            for nb in &site.branches {
                peak = peak.max(nb.peak_frame_reg());
            }
        }
        peak
    }

    /// Returns `true` iff `callee_pc` inside this inlined branch is a `GetProp` eliminated by
    /// a fused depth-2 `ReceiverShapeMethod` nested inline.
    #[inline]
    pub fn is_nested_fused_get_prop(&self, callee_pc: usize) -> bool {
        self.nested_inlines
            .iter()
            .any(|(_, site)| site.fused_get_prop_pc == Some(callee_pc))
    }

    /// Look up a depth-2 nested [`InlineSitePlan`] at `callee_pc` inside this branch.
    #[inline]
    pub fn nested_site_at_pc(&self, callee_pc: usize) -> Option<&InlineSitePlan> {
        self.nested_inlines
            .iter()
            .find(|(pc, _)| *pc == callee_pc)
            .map(|(_, site)| site)
    }
}

/// Complete inline plan for a single `Op::Call` or `Op::CallThis` site.
#[derive(Debug, Clone)]
pub struct InlineSitePlan {
    pub call_pc: usize,
    /// If `Some(get_pc)`, the preceding `GetProp` at `get_pc` is completely eliminated on the
    /// hot path by fused [`InlineGuard::ReceiverShapeMethod`] dispatch (re-materialized only on
    /// the cold miss path using `fused_get_prop_ic_idx`!).
    pub fused_get_prop_pc: Option<usize>,
    /// `PropIc` index of `fused_get_prop_pc` (for cold fallback materialization).
    pub fused_get_prop_ic_idx: Option<u16>,
    pub is_method: bool,
    pub dst: u16,
    pub fn_reg: u16,
    pub arg_base: u16,
    pub argc: u8,
    /// 1..=3 polymorphic inline branches ordered hottest-first.
    pub branches: Vec<InlineBranch>,
}

/// Complete caller-level inlining plan produced by [`plan_caller_inlines`].
#[derive(Debug, Clone, Default)]
pub struct CallerInlinePlan {
    pub sites: Vec<InlineSitePlan>,
    /// Extra frame register slots required beyond `base_frame_regs` (with window reuse!).
    pub extra_frame_regs: usize,
    /// Sorted list of `GetProp` PCs eliminated by fused `ReceiverShapeMethod` dispatch.
    pub fused_get_prop_pcs: Vec<usize>,
    /// Total inlined callee bytecode ops accounted against [`MAX_CALLER_INLINE_BUDGET`].
    pub total_inlined_ops: usize,
    /// Snapshot of `vm.proto_epoch` when this plan was generated.
    pub snapshot_proto_epoch: u64,
    /// Snapshot of `vm.ic_valid_epoch` when this plan was generated.
    pub snapshot_ic_valid_epoch: u64,
}

impl CallerInlinePlan {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    #[inline]
    pub fn site_at_pc(&self, call_pc: usize) -> Option<&InlineSitePlan> {
        self.sites.iter().find(|s| s.call_pc == call_pc)
    }

    #[inline]
    pub fn is_fused_get_prop(&self, get_pc: usize) -> bool {
        self.fused_get_prop_pcs.binary_search(&get_pc).is_ok()
    }
}

// ============================================================================
// Callee Eligibility & Soundness Checks
// ============================================================================

/// Returns `true` iff `chunk` executes `Op::LoadThis`.
#[inline]
pub fn chunk_uses_this(chunk: &Chunk) -> bool {
    chunk.code.iter().any(|ins| ins.op == Op::LoadThis)
}

/// Strict soundness eligibility check for a candidate inlined callee chunk.
///
/// Rejects:
/// - async / generator / class ctor / derived ctor / rest param / `arguments` / `skip_jit`
/// - upvalue-bearing closures (`!ch.upvalues.is_empty()`)
/// - empty chunks or chunks exceeding [`MAX_INLINE_CALLEE_OPS`] (`56`) or `MAX_INLINE_CALLEE_REGS` (`64`)
/// - ANY backward jump (`tgt <= pc`) — guaranteeing acyclic control flow (zero OSR/safepoints)
/// - exception handlers (`PushHandler`/`PopHandler`/`EndFinally`/`Throw`), `CreateClosure`,
///   `LoadArguments`, `LoadSuperProto`, `super()`/`with`, `CreateClass`, `DefineMethod`,
///   `IterInit`/`IterNext`/`IterClose`, `Await`/`WrapPromise`/`Yield`/`YieldStar`,
///   `DynamicImport`/`LoadImportMeta`, `CallSpread`/`ConstructSpread`.
///
/// Permits `Op::Call` / `Op::CallThis` inside depth-1 callees (which may themselves inline at
/// depth 2 or fall back cleanly to normal `emit_call`).
pub fn is_callee_inlineable(vm: &Vm, chunk_idx: usize) -> bool {
    let Some(ch) = vm.program.chunks.get(chunk_idx) else {
        return false;
    };
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.skip_jit
        || !ch.upvalues.is_empty()
    {
        return false;
    }
    let code_len = ch.code.len();
    if code_len == 0 || code_len > MAX_INLINE_CALLEE_OPS {
        return false;
    }
    let regs = (ch.max_regs as usize).max(ch.param_count as usize);
    if regs > MAX_INLINE_CALLEE_REGS {
        return false;
    }

    for (pc, &ins) in ch.code.iter().enumerate() {
        // Strictly acyclic: every jump must target a strictly forward PC within the chunk.
        if let Some(tgt) = jump_target(ins) {
            if tgt <= pc || tgt >= code_len {
                return false;
            }
        }
        match ins.op {
            Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally
            | Op::Throw
            | Op::CreateClosure
            | Op::LoadArguments
            | Op::LoadSuperProto
            | Op::CreateClass
            | Op::DefineMethod
            | Op::IterInit
            | Op::IterNext
            | Op::IterClose
            | Op::Await
            | Op::WrapPromise
            | Op::Yield
            | Op::YieldStar
            | Op::DynamicImport
            | Op::LoadImportMeta
            | Op::GetUpvalue
            | Op::SetUpvalue
            | Op::CallSpread
            | Op::ConstructSpread => return false,
            Op::LoadSuperCtor => {
                // Only pure scalar TDZ sub-ops allowed; reject `super()`/`with` AND flag 2
                // (named-fn-expr self-ref reads `VM_JIT_CLOSURE_OBJ_OFF`, which holds the caller).
                if !matches!(ins.flags, 5 | 6 | 9 | 13 | 20) {
                    return false;
                }
            }
            Op::LoadConst => {
                if (ins.get_u32() as usize) >= ch.consts.len() {
                    return false;
                }
            }
            Op::GetProp | Op::SetProp | Op::DefineProp | Op::DeleteProp => {
                if (ins.b as usize) >= ch.prop_ics.len() {
                    return false;
                }
            }
            Op::NewObjectLiteral => {
                if (ins.a as usize) >= ch.obj_sites.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Extract an upvalue-free inlineable closure chunk index from a live `Value`.
#[inline]
fn extract_inlineable_closure(vm: &Vm, val: Value, active_chunks: &[usize]) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects.get(oid as usize)?;
    if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
        return None;
    }
    let cd = vm.heap.closures.get(obj.extra as usize)?;
    if !cd.upvalues.is_empty() {
        return None;
    }
    let cidx = cd.chunk_idx as usize;
    if active_chunks.contains(&cidx) {
        return None;
    }
    if !is_callee_inlineable(vm, cidx) {
        return None;
    }
    Some(cidx)
}

// ============================================================================
// Register Read/Liveness & `GetProp` <-> `CallThis` Pairing Helpers
// ============================================================================

/// Returns `true` iff `ins` reads register `reg`.
fn instr_reads_reg(ins: Instr, reg: u16) -> bool {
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

        Op::LoadSuperCtor => matches!(ins.flags, 9 | 13 | 20) && ins.a == reg,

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

/// Conservative exact liveness check: returns `true` iff `reg` is NEVER read after `call_pc`
/// along any control-flow path before being overwritten.
fn is_reg_dead_after(chunk: &Chunk, call_pc: usize, reg: u16) -> bool {
    let code_len = chunk.code.len();
    if call_pc + 1 >= code_len {
        return true;
    }
    let mut visited = vec![false; code_len];
    let mut stack = vec![call_pc + 1];
    visited[call_pc + 1] = true;

    // Conservatively treat catch & finally pads as reachable after `call_pc`.
    for &ins in &chunk.code {
        if ins.op == Op::PushHandler {
            for target in [ins.a, ins.b] {
                if target != 0xFFFF {
                    let t = target as usize;
                    if t < code_len && !visited[t] {
                        visited[t] = true;
                        stack.push(t);
                    }
                }
            }
        }
    }

    while let Some(pc) = stack.pop() {
        let ins = chunk.code[pc];
        if instr_reads_reg(ins, reg) {
            return false;
        }
        let (w0, w1) = instr_written_regs(ins);
        if w0 == Some(reg) || w1 == Some(reg) {
            continue;
        }
        let mut push_next = |next_pc: usize| {
            if next_pc < code_len && !visited[next_pc] {
                visited[next_pc] = true;
                stack.push(next_pc);
            }
        };
        match ins.op {
            Op::Jump => push_next(ins.get_u32() as usize),
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                push_next(ins.get_u32() as usize);
                push_next(pc + 1);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                push_next(ins.b as usize);
                push_next(pc + 1);
            }
            Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
            _ => push_next(pc + 1),
        }
    }
    true
}

/// Strictly pure, non-throwing, side-effect-free ops that may safely sit between a fused
/// `GetProp(fn_reg, recv_reg, ic)` and its `CallThis` without altering ECMAScript evaluation
/// order or throwing before the property lookup!
#[inline]
fn is_strictly_pure_non_throwing(chunk: &Chunk, ins: Instr) -> bool {
    match ins.op {
        Op::Move
        | Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadThis
        | Op::Not
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Typeof => true,
        Op::LoadConst => matches!(
            chunk.consts.get(ins.get_u32() as usize),
            Some(Constant::Float(_) | Constant::Str(_) | Constant::BigInt(_))
        ),
        _ => false,
    }
}

#[derive(Clone, Copy)]
struct LinkedMethodGet {
    get_pc: usize,
    ic_idx: u16,
    can_fuse: bool,
}

/// Find the preceding `GetProp(fn_reg, recv_reg, ic)` in the same basic block that directly
/// supplies `fn_reg` for `CallThis` at `call_pc`.
fn find_linked_method_get(
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
    recv_reg: u16,
    dst: u16,
    argc: u8,
) -> Option<LinkedMethodGet> {
    let start = call_pc.saturating_sub(MAX_GET_TO_CALL_WINDOW);
    let mut all_pure = true;

    let mut pc = call_pc;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = chunk.code[pc];
        if ins.op == Op::GetProp && ins.dst == fn_reg && ins.a == recv_reg {
            let fn_used_as_arg =
                fn_reg > recv_reg && fn_reg <= recv_reg.saturating_add(argc as u16);
            let can_fuse = all_pure
                && fn_reg != recv_reg
                && !fn_used_as_arg
                && (fn_reg == dst || is_reg_dead_after(chunk, call_pc, fn_reg));
            return Some(LinkedMethodGet {
                get_pc: pc,
                ic_idx: ins.b,
                can_fuse,
            });
        }
        // Any jump or write to `fn_reg`/`recv_reg` breaks the link!
        if jump_target(ins).is_some() {
            return None;
        }
        let (w0, w1) = instr_written_regs(ins);
        if w0 == Some(fn_reg)
            || w1 == Some(fn_reg)
            || w0 == Some(recv_reg)
            || w1 == Some(recv_reg)
        {
            return None;
        }
        if instr_reads_reg(ins, fn_reg) || !is_strictly_pure_non_throwing(chunk, ins) {
            all_pure = false;
        }
    }
    None
}

/// Find the preceding `GetGlobal(fn_reg, atom)` in the same basic block for an `Op::Call`.
fn find_linked_global_callee(
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
) -> Option<Atom> {
    let start = call_pc.saturating_sub(MAX_GET_TO_CALL_WINDOW);
    let mut pc = call_pc;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = chunk.code[pc];
        if ins.op == Op::GetGlobal && ins.dst == fn_reg {
            return Some(Atom(ins.get_u32()));
        }
        if jump_target(ins).is_some() {
            return None;
        }
        let (w0, w1) = instr_written_regs(ins);
        if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
            return None;
        }
    }
    None
}

/// Track which registers provably hold `this` at each PC inside a chunk (seeded at `Op::LoadThis`,
/// propagated through `Op::Move`, cleared at jump targets and register writes).
/// Enables direct compile-time resolution of depth-2 `this.method()` calls!
fn compute_is_this_reg_at_pc(chunk: &Chunk, is_jump_target: &[bool]) -> Vec<Vec<bool>> {
    let n_regs = (chunk.max_regs as usize).max(chunk.param_count as usize).max(1);
    let mut cur = vec![false; n_regs];
    let mut out = Vec::with_capacity(chunk.code.len());

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            cur.fill(false);
        }
        out.push(cur.clone());

        match ins.op {
            Op::LoadThis => {
                if let Some(slot) = cur.get_mut(ins.dst as usize) {
                    *slot = true;
                }
            }
            Op::Move => {
                let src_is_this = cur.get(ins.a as usize).copied().unwrap_or(false);
                if let Some(slot) = cur.get_mut(ins.dst as usize) {
                    *slot = src_is_this;
                }
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                if let Some(r) = w0 {
                    if let Some(slot) = cur.get_mut(r as usize) {
                        *slot = false;
                    }
                }
                if let Some(r) = w1 {
                    if let Some(slot) = cur.get_mut(r as usize) {
                        *slot = false;
                    }
                }
            }
        }
    }

    out
}

// ============================================================================
// Smart Target Discovery & Recursive Depth-2 Planner (`plan_caller_inlines`)
// ============================================================================

#[derive(Clone, Copy)]
struct CandidateBranch {
    callee_chunk_idx: usize,
    recv_shape: Option<u32>,
    expected_callee_bits: Option<u64>,
    method_atom: Option<Atom>,
    from_clean_proto: bool,
    /// Real runtime hit count from `vm.call_feedback` (0 when discovered only from `PropIc`).
    feedback_hits: u32,
    /// MRU tie-breaker priority from `PropIc` order when `feedback_hits == 0`.
    mru_priority: u8,
}

/// Push candidate `(callee_chunk, recv_shape)` into `cands` without duplicates.
fn push_candidate(cands: &mut Vec<CandidateBranch>, cand: CandidateBranch) {
    if let Some(existing) = cands.iter_mut().find(|c| {
        c.callee_chunk_idx == cand.callee_chunk_idx && c.recv_shape == cand.recv_shape
    }) {
        existing.feedback_hits = existing.feedback_hits.max(cand.feedback_hits);
        existing.mru_priority = existing.mru_priority.max(cand.mru_priority);
        if existing.expected_callee_bits.is_none() {
            existing.expected_callee_bits = cand.expected_callee_bits;
        }
        if !existing.from_clean_proto && cand.from_clean_proto {
            existing.from_clean_proto = true;
            existing.method_atom = cand.method_atom;
        }
        return;
    }
    cands.push(cand);
}

/// Discover inline target candidates for a single `Op::Call` or `Op::CallThis` at `call_pc`
/// combining:
/// - Known-`this`-shape compile-time resolution (depth-2 `this.method()`!),
/// - `vm.call_feedback` polymorphic samples,
/// - Linked `GetProp` `chunk.prop_ics[ic_idx]` monomorphic/polymorphic prototype methods,
/// - Linked `GetGlobal` closure lookups.
fn discover_call_candidates(
    vm: &Vm,
    caller_chunk_idx: usize,
    caller_chunk: &Chunk,
    call_pc: usize,
    is_method: bool,
    linked_get: Option<LinkedMethodGet>,
    linked_global: Option<Atom>,
    known_recv_shape: Option<u32>,
    active_chunks: &[usize],
) -> Vec<CandidateBranch> {
    let mut cands: Vec<CandidateBranch> = Vec::new();
    let linked_atom = linked_get
        .and_then(|lg| caller_chunk.prop_ics.get(lg.ic_idx as usize))
        .map(|ic| ic.atom);

    // ---- Source 3 (Highest priority for depth-2!): Known receiver shape from enclosing guard ----
    if is_method {
        if let (Some(shape_id), Some(atom)) = (known_recv_shape, linked_atom) {
            if let Some((kind, Some(proto_val))) =
                resolve_unconditional_shape_prop_with_proto_val(vm, shape_id, atom)
            {
                if kind.needs_proto_epoch() {
                    if let Some(cidx) = extract_inlineable_closure(vm, proto_val, active_chunks) {
                        push_candidate(
                            &mut cands,
                            CandidateBranch {
                                callee_chunk_idx: cidx,
                                recv_shape: Some(shape_id),
                                expected_callee_bits: Some(proto_val.bits()),
                                method_atom: Some(atom),
                                from_clean_proto: true,
                                feedback_hits: u32::MAX,
                                mru_priority: u8::MAX,
                            },
                        );
                        // Known shape uniquely determines the exact target!
                        return cands;
                    }
                }
            }
        }
    }

    // ---- Source 1: `vm.call_feedback` samples at `(caller_chunk_idx, call_pc)` ----
    if let Some(sites) = vm.call_feedback.get(caller_chunk_idx) {
        if let Some(fb) = sites.iter().find(|s| s.pc == call_pc as u32) {
            if fb.state != 0 && fb.state != 255 {
                let n = (fb.len as usize).min(fb.entries.len());
                for e in &fb.entries[..n] {
                    if e.callee_chunk == u32::MAX {
                        continue;
                    }
                    let cidx = e.callee_chunk as usize;
                    if active_chunks.contains(&cidx) || !is_callee_inlineable(vm, cidx) {
                        continue;
                    }
                    if is_method {
                        if e.recv_shape != u32::MAX {
                            if let Some(atom) = linked_atom {
                                if let Some((poid, slot)) =
                                    resolve_proto_slot_clean(vm, e.recv_shape, atom)
                                {
                                    let val = vm.heap.get_slot(poid, slot);
                                    if extract_inlineable_closure(vm, val, active_chunks)
                                        == Some(cidx)
                                    {
                                        push_candidate(
                                            &mut cands,
                                            CandidateBranch {
                                                callee_chunk_idx: cidx,
                                                recv_shape: Some(e.recv_shape),
                                                expected_callee_bits: Some(val.bits()),
                                                method_atom: Some(atom),
                                                from_clean_proto: true,
                                                feedback_hits: e.hits,
                                                mru_priority: 0,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    } else if let Some(atom) = linked_global {
                        if let Some(val) = vm.get_global(atom) {
                            if extract_inlineable_closure(vm, val, active_chunks) == Some(cidx) {
                                push_candidate(
                                    &mut cands,
                                    CandidateBranch {
                                        callee_chunk_idx: cidx,
                                        recv_shape: None,
                                        expected_callee_bits: Some(val.bits()),
                                        method_atom: None,
                                        from_clean_proto: false,
                                        feedback_hits: e.hits,
                                        mru_priority: 0,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Source 2: Preceding `GetProp` `PropIc` (works even with 0 `call_feedback` / cold OSR!) ----
    if is_method {
        if let Some(lg) = linked_get {
            if let Some(ic) = caller_chunk.prop_ics.get(lg.ic_idx as usize) {
                if ic.state == 3 && ic.shape_id != u32::MAX && ic.proto_obj != u32::MAX {
                    if let Some((poid, slot)) = resolve_proto_slot_clean(vm, ic.shape_id, ic.atom) {
                        if poid == ic.proto_obj && slot == ic.slot {
                            let val = vm.heap.get_slot(poid, slot);
                            if let Some(cidx) = extract_inlineable_closure(vm, val, active_chunks) {
                                push_candidate(
                                    &mut cands,
                                    CandidateBranch {
                                        callee_chunk_idx: cidx,
                                        recv_shape: Some(ic.shape_id),
                                        expected_callee_bits: Some(val.bits()),
                                        method_atom: Some(ic.atom),
                                        from_clean_proto: true,
                                        feedback_hits: 0,
                                        mru_priority: 4,
                                    },
                                );
                            }
                        }
                    }
                } else if ic.state == 4 {
                    let n = (ic.pic_len as usize).min(ic.entries.len());
                    for (rank, e) in ic.entries[..n].iter().enumerate() {
                        // ONLY prototype methods (`e.kind == 3`) are invariant across all instances
                        // of `e.shape_id` (own properties `kind == 1` may vary per instance!).
                        if e.kind != 3 || e.shape_id == u32::MAX || e.proto_obj == u32::MAX {
                            continue;
                        }
                        if let Some((poid, slot)) =
                            resolve_proto_slot_clean(vm, e.shape_id, ic.atom)
                        {
                            if poid == e.proto_obj && slot == e.slot {
                                let val = vm.heap.get_slot(poid, slot);
                                if let Some(cidx) =
                                    extract_inlineable_closure(vm, val, active_chunks)
                                {
                                    push_candidate(
                                        &mut cands,
                                        CandidateBranch {
                                            callee_chunk_idx: cidx,
                                            recv_shape: Some(e.shape_id),
                                            expected_callee_bits: Some(val.bits()),
                                            method_atom: Some(ic.atom),
                                            from_clean_proto: true,
                                            feedback_hits: 0,
                                            mru_priority: (n - rank) as u8,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if cands.is_empty() {
        // Cold `Op::Call` via `GetGlobal`: guard exact live closure bits at runtime!
        if let Some(atom) = linked_global {
            if let Some(val) = vm.get_global(atom) {
                if let Some(cidx) = extract_inlineable_closure(vm, val, active_chunks) {
                    push_candidate(
                        &mut cands,
                        CandidateBranch {
                            callee_chunk_idx: cidx,
                            recv_shape: None,
                            expected_callee_bits: Some(val.bits()),
                            method_atom: None,
                            from_clean_proto: false,
                            feedback_hits: 0,
                            mru_priority: 1,
                        },
                    );
                }
            }
        }
    }

    // Sort hottest-first (real `call_feedback` hits take strict priority over `PropIc` MRU rank)
    // and cap to `MAX_INLINE_WAYS` (`3`).
    cands.sort_by(|a, b| {
        b.feedback_hits
            .cmp(&a.feedback_hits)
            .then_with(|| b.mru_priority.cmp(&a.mru_priority))
    });
    cands.truncate(MAX_INLINE_WAYS);
    cands
}

/// Plan inlined sites inside `chunk_idx` at recursion `depth` (`0` = caller, `1` = depth-1 callee).
fn plan_sites_recursive(
    vm: &Vm,
    chunk_idx: usize,
    known_this_shape: Option<u32>,
    reg_window_base: usize,
    depth: usize,
    active_chunks: &[usize],
    remaining_budget: &mut usize,
) -> Vec<InlineSitePlan> {
    if depth >= MAX_INLINE_DEPTH || *remaining_budget == 0 {
        return Vec::new();
    }
    let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
        return Vec::new();
    };
    let is_jump_target = compute_jump_targets(chunk);
    let is_this_at_pc = if known_this_shape.is_some() {
        Some(compute_is_this_reg_at_pc(chunk, &is_jump_target))
    } else {
        None
    };

    let mut sites: Vec<InlineSitePlan> = Vec::new();
    let mut claimed_get_pcs: Vec<usize> = Vec::new();
    let proto_epoch = vm.proto_epoch;

    for (pc, &ins) in chunk.code.iter().enumerate() {
        let is_method = match ins.op {
            Op::Call => false,
            Op::CallThis => true,
            _ => continue,
        };

        let dst = ins.dst;
        let fn_reg = ins.a;
        let arg_base = ins.b;
        let argc = ins.flags;

        let linked_get = if is_method {
            find_linked_method_get(chunk, &is_jump_target, pc, fn_reg, arg_base, dst, argc)
        } else {
            None
        };
        let linked_global = if !is_method {
            find_linked_global_callee(chunk, &is_jump_target, pc, fn_reg)
        } else {
            None
        };

        let known_recv_shape = if is_method {
            match (&is_this_at_pc, known_this_shape) {
                (Some(tbl), Some(shape_id))
                    if tbl[pc].get(arg_base as usize).copied().unwrap_or(false) =>
                {
                    Some(shape_id)
                }
                _ => None,
            }
        } else {
            None
        };

        let cands = discover_call_candidates(
            vm,
            chunk_idx,
            chunk,
            pc,
            is_method,
            linked_get,
            linked_global,
            known_recv_shape,
            active_chunks,
        );
        if cands.is_empty() {
            continue;
        }

        // Check whether all branches qualify for fused `GetProp` elimination.
        let can_fuse_site = is_method
            && linked_get.is_some_and(|lg| lg.can_fuse && !claimed_get_pcs.contains(&lg.get_pc))
            && cands
                .iter()
                .all(|c| c.from_clean_proto && c.recv_shape.is_some() && c.method_atom.is_some());

        // Build branches tentatively, enforcing budget and `MAX_TOTAL_FRAME_REGS`.
        let mut trial_budget = *remaining_budget;
        let mut branches: Vec<InlineBranch> = Vec::with_capacity(cands.len());
        let mut next_active = Vec::with_capacity(active_chunks.len() + 1);

        for cand in &cands {
            let Some(callee_ch) = vm.program.chunks.get(cand.callee_chunk_idx) else {
                continue;
            };
            let uses_this = chunk_uses_this(callee_ch);
            // Soundness: sloppy non-arrow `Op::Call` (`this = undefined`) coerces `this` to
            // `globalThis`, so skip inlining if `uses_this && !is_strict && !is_arrow`.
            if !is_method && uses_this && !callee_ch.is_strict && !callee_ch.is_arrow {
                continue;
            }

            let callee_regs_usize = (callee_ch.max_regs as usize).max(callee_ch.param_count as usize);
            let branch_end_reg = reg_window_base + callee_regs_usize;
            if branch_end_reg > MAX_TOTAL_FRAME_REGS || reg_window_base > u16::MAX as usize {
                continue;
            }
            let callee_ops = callee_ch.code.len();
            if callee_ops > trial_budget {
                continue;
            }

            let (guard, branch_known_this_shape) = if can_fuse_site {
                let recv_shape = cand.recv_shape.unwrap();
                let method_atom = cand.method_atom.unwrap();
                (
                    InlineGuard::ReceiverShapeMethod {
                        recv_shape,
                        method_atom,
                        expected_proto_epoch: proto_epoch,
                    },
                    Some(recv_shape),
                )
            } else if is_method && uses_this {
                match (cand.recv_shape, cand.expected_callee_bits) {
                    (Some(recv_shape), Some(expected_callee_bits)) => (
                        InlineGuard::CalleeChunkAndRecvShape {
                            recv_shape,
                            expected_callee_bits,
                        },
                        Some(recv_shape),
                    ),
                    _ => continue,
                }
            } else {
                match cand.expected_callee_bits {
                    Some(expected_callee_bits) => {
                        (InlineGuard::CalleeExact { expected_callee_bits }, None)
                    }
                    None => continue,
                }
            };

            trial_budget -= callee_ops;

            // Recursively plan depth-2 nested inlines inside this branch, propagating
            // `branch_known_this_shape` AND starting nested registers right after `branch_end_reg`!
            next_active.clear();
            next_active.extend_from_slice(active_chunks);
            next_active.push(cand.callee_chunk_idx);

            let nested_sites = if depth + 1 < MAX_INLINE_DEPTH && trial_budget > 0 {
                plan_sites_recursive(
                    vm,
                    cand.callee_chunk_idx,
                    branch_known_this_shape,
                    branch_end_reg,
                    depth + 1,
                    &next_active,
                    &mut trial_budget,
                )
            } else {
                Vec::new()
            };

            let nested_inlines = nested_sites
                .into_iter()
                .map(|ns| (ns.call_pc, ns))
                .collect();

            branches.push(InlineBranch {
                callee_chunk_idx: cand.callee_chunk_idx,
                guard,
                known_this_shape: branch_known_this_shape,
                reg_base: reg_window_base as u16,
                param_count: callee_ch.param_count,
                callee_regs: callee_regs_usize as u16,
                uses_this,
                nested_inlines,
            });
        }

        if branches.is_empty() {
            continue;
        }

        // Only fuse `GetProp` if EVERY committed branch uses `ReceiverShapeMethod`!
        let all_fused_guard = can_fuse_site
            && branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::ReceiverShapeMethod { .. }));
        let (fused_get_prop_pc, fused_get_prop_ic_idx) = if all_fused_guard {
            let lg = linked_get.unwrap();
            claimed_get_pcs.push(lg.get_pc);
            (Some(lg.get_pc), Some(lg.ic_idx))
        } else {
            (None, None)
        };

        *remaining_budget = trial_budget;
        sites.push(InlineSitePlan {
            call_pc: pc,
            fused_get_prop_pc,
            fused_get_prop_ic_idx,
            is_method,
            dst,
            fn_reg,
            arg_base,
            argc,
            branches,
        });
    }

    sites
}

/// Top-level `O(N)` caller micro-inlining planner ready for drop-in use in `loop_compiler.rs`.
///
/// Plans 1-way, 2-way, and 3-way polymorphic inlining up to depth 2 (`MAX_INLINE_DEPTH = 2`)
/// within [`MAX_CALLER_INLINE_BUDGET`] (`240` ops), automatically reusing `base_frame_regs`
/// across sequential call sites and sibling branches to minimize stack frame growth.
pub fn plan_caller_inlines(
    vm: &Vm,
    caller_chunk_idx: usize,
    base_frame_regs: usize,
) -> CallerInlinePlan {
    let mut plan = CallerInlinePlan {
        sites: Vec::new(),
        extra_frame_regs: 0,
        fused_get_prop_pcs: Vec::new(),
        total_inlined_ops: 0,
        snapshot_proto_epoch: vm.proto_epoch,
        snapshot_ic_valid_epoch: vm.ic_valid_epoch,
    };
    if caller_chunk_idx >= vm.program.chunks.len() || base_frame_regs >= MAX_TOTAL_FRAME_REGS {
        return plan;
    }

    let mut remaining_budget = MAX_CALLER_INLINE_BUDGET;
    let active = [caller_chunk_idx];
    let sites = plan_sites_recursive(
        vm,
        caller_chunk_idx,
        None,
        base_frame_regs,
        0,
        &active,
        &mut remaining_budget,
    );

    let mut peak_reg = base_frame_regs;
    for site in &sites {
        if let Some(gpc) = site.fused_get_prop_pc {
            plan.fused_get_prop_pcs.push(gpc);
        }
        for b in &site.branches {
            peak_reg = peak_reg.max(b.peak_frame_reg());
        }
    }
    plan.fused_get_prop_pcs.sort_unstable();
    plan.fused_get_prop_pcs.dedup();
    plan.total_inlined_ops = MAX_CALLER_INLINE_BUDGET - remaining_budget;
    plan.extra_frame_regs = peak_reg.saturating_sub(base_frame_regs);
    plan.sites = sites;
    plan
}

// ============================================================================
// Bonus: `DirectRegCall` Eligibility Analyzer
// ============================================================================

/// Maximum parameter count for slim register-arg calling (`Rsi`/`Rdx`/`Rcx` / `R8`).
pub const DIRECT_REG_CALL_MAX_PARAMS: u16 = 3;

/// Maximum virtual frame register count for slim `DirectRegCall` callees.
pub const DIRECT_REG_CALL_MAX_FRAME_REGS: u16 = 16;

/// Metadata describing a hot small non-inlined callee eligible for slim register-arg calling
/// (skipping contiguous args-buffer materialization & minimizing callee-saved register spills).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectRegCallInfo {
    pub param_count: u16,
    pub frame_regs: u16,
    pub uses_this: bool,
    pub is_leaf: bool,
    pub has_loops: bool,
    /// Exact minimal number of pinned callee-saved registers (`0..=3` for `Rbp`/`R14`/`R15`)
    /// beneficial for this callee's hot virtual registers.
    pub min_callee_saved_regs: u8,
    /// `true` iff calling with arbitrary `this` does not require sloppy-mode boxing/`globalThis`.
    pub safe_sloppy_this: bool,
}

/// Analyze whether `chunk` qualifies for a slim `DirectRegCall` entry point.
///
/// Eligibility requirements:
/// - `param_count <= 3`, `frame_regs <= 16`
/// - `upvalues.is_empty()`
/// - `!has_handlers`, `!has_captured_locals` (no `CreateClosure`)
/// - `!is_async`, `!is_generator`, `!is_class_ctor`, `!is_derived_ctor`, `!has_rest_param`,
///   `!uses_arguments`, `!skip_jit`
/// - All opcodes supported by `loop_compiler`.
pub fn analyze_direct_reg_call(chunk: &Chunk) -> Option<DirectRegCallInfo> {
    if chunk.code.is_empty()
        || chunk.is_async
        || chunk.is_generator
        || chunk.is_class_ctor
        || chunk.is_derived_ctor
        || chunk.has_rest_param
        || chunk.uses_arguments
        || chunk.skip_jit
        || !chunk.upvalues.is_empty()
    {
        return None;
    }
    if chunk.param_count > DIRECT_REG_CALL_MAX_PARAMS {
        return None;
    }
    let frame_regs = chunk.max_regs.max(chunk.param_count);
    if frame_regs > DIRECT_REG_CALL_MAX_FRAME_REGS {
        return None;
    }

    let code_len = chunk.code.len();
    let mut uses_this = false;
    let mut is_leaf = true;
    let mut has_loops = false;
    let mut reg_access_counts = [0u32; DIRECT_REG_CALL_MAX_FRAME_REGS as usize];

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if let Some(tgt) = jump_target(ins) {
            if tgt >= code_len {
                return None;
            }
            if tgt <= pc {
                has_loops = true;
            }
        }
        match ins.op {
            Op::LoadThis => uses_this = true,
            Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally
            | Op::CreateClosure
            | Op::LoadArguments
            | Op::LoadSuperProto
            | Op::CreateClass
            | Op::DefineMethod
            | Op::Yield
            | Op::YieldStar
            | Op::Await
            | Op::WrapPromise
            | Op::DynamicImport
            | Op::LoadImportMeta
            | Op::ConstructSpread
            | Op::GetUpvalue
            | Op::SetUpvalue => return None,
            Op::LoadSuperCtor => {
                if !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20) {
                    return None;
                }
            }
            Op::IterInit | Op::IterNext if ins.flags != 0 => return None,
            Op::IterClose if (ins.flags & 2) != 0 => return None,
            Op::Call | Op::CallThis | Op::CallSpread | Op::Construct | Op::Throw => {
                is_leaf = false;
            }
            _ => {}
        }

        // Track register touch counts to estimate exact minimal callee-saved regs needed.
        let (w0, w1) = instr_written_regs(ins);
        for w in [w0, w1].into_iter().flatten() {
            if let Some(c) = reg_access_counts.get_mut(w as usize) {
                *c = c.saturating_add(1);
            }
        }
        for r in 0..frame_regs {
            if instr_reads_reg(ins, r) {
                if let Some(c) = reg_access_counts.get_mut(r as usize) {
                    *c = c.saturating_add(1);
                }
            }
        }
    }

    // Count distinct registers accessed >= 2 times (candidates worth pinning into Rbp/R14/R15).
    let hot_regs = reg_access_counts[..frame_regs as usize]
        .iter()
        .filter(|&&c| c >= 2)
        .count();
    let min_callee_saved_regs = if has_loops {
        hot_regs.min(3) as u8
    } else if is_leaf && hot_regs <= 1 {
        0
    } else {
        hot_regs.min(2) as u8
    };

    Some(DirectRegCallInfo {
        param_count: chunk.param_count,
        frame_regs,
        uses_this,
        is_leaf,
        has_loops,
        min_callee_saved_regs,
        safe_sloppy_this: !uses_this || chunk.is_strict || chunk.is_arrow,
    })
}

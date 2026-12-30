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
    compute_jump_targets, instr_reads_reg, instr_written_regs, instr_writes_reg, jump_target,
    resolve_proto_slot_clean, resolve_unconditional_shape_prop,
    resolve_unconditional_shape_prop_with_proto_val,
};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Instr, Op};
use kodra_vm::heap::UpvalueState;
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{ObjKind, Value, Vm, FLAG_GC_FREE};
use rustc_hash::FxHashMap;

/// Maximum bytecode instruction count of a single inlineable callee (legacy v0.10 cap).
pub const MAX_INLINE_CALLEE_OPS: usize = 56;

/// v1.0 maximum bytecode instruction count of a single inlineable callee (unlocking hot
/// real-world validators/parsers such as Zod `._zod.run` at 53–88 ops while staying acyclic
/// and bounded by `MAX_CALLER_INLINE_EXPANDED_OPS`).
pub const MAX_INLINE_CALLEE_OPS_V10: usize = 96;

/// Maximum nesting depth of recursive micro-inlining (`depth 1` + `depth 2`).
pub const MAX_INLINE_DEPTH: usize = 2;

/// Maximum polymorphic dispatch branches at a single call site (1-, 2-, or 3-way).
pub const MAX_INLINE_WAYS: usize = 3;

/// Maximum total inlined bytecode instructions per caller (legacy v0.10 budget).
pub const MAX_CALLER_INLINE_BUDGET: usize = 240;

/// v1.0 caller bytecode length cap enabling `$ZodObjectJIT`'s ~712-op generated validators to
/// inline their hot leaf helpers without exploding compile time.
pub const MAX_CALLER_OPS_V10: usize = 800;

/// Round-2 caller bytecode length cap unlocking large real-world parsers/validators (`marked`
/// `list` at 1,157 ops, `acorn` `parseExprAtom`) with hottest-first budget prioritization.
pub const MAX_CALLER_OPS_R2: usize = 1300;

/// v1.0 expanded inlined-op budget per caller (caps total inlined leaf ops).
pub const MAX_CALLER_INLINE_EXPANDED_OPS: usize = 320;

/// Round-2 expanded inlined-op budget per caller.
pub const MAX_CALLER_INLINE_EXPANDED_OPS_R2: usize = 440;

/// Maximum closed upvalues allowed per inlined ESM/closure callee.
const MAX_INLINE_CLOSED_UPVALUES: usize = 16;

/// Alias for [`CallerInlinePlan`] used by the v1.0 SROA & Wave-2 planner APIs.
pub type MicroInlinePlan = CallerInlinePlan;

/// Configuration knobs for [`plan_caller_inlines_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlinePlanConfig {
    /// Maximum caller bytecode length eligible for micro-inlining.
    pub max_caller_ops: usize,
    /// Maximum total expanded callee bytecode ops inlined into the caller.
    pub max_expanded_ops: usize,
    /// When `true`, unlocks ESM & factory closures whose referenced upvalues are ALL
    /// already in `UpvalueState::Closed(_)` (populating [`InlineBranch::closed_uv_ids`]).
    pub allow_closed_upvalues: bool,
    /// Optional explicit live closure OID of the caller (used to resolve `Op::GetUpvalue`
    /// module-level callees when multiple closures share `caller_chunk_idx`).
    pub caller_closure_oid: Option<u32>,
    /// Maximum bytecode ops for depth-2 nested callees (lets non-loop callers inline small
    /// leaf helpers at depth 2 without blowing up compile time on medium-sized depth-2 methods).
    pub max_depth2_callee_ops: usize,
}

impl InlinePlanConfig {
    /// Legacy v0.10 config (upvalue-free callees, 240-op budget) preserving 100% compatibility
    /// with unmodified `loop_compiler.rs`.
    #[inline]
    pub const fn legacy() -> Self {
        Self {
            max_caller_ops: usize::MAX,
            max_expanded_ops: MAX_CALLER_INLINE_BUDGET,
            allow_closed_upvalues: false,
            caller_closure_oid: None,
            max_depth2_callee_ops: MAX_INLINE_CALLEE_OPS,
        }
    }

    /// v1.0 config unlocking closed-upvalue ESM helpers (`superjson`, `zod`, `acorn`, `marked`,
    /// `yaml`, `11_closures`) and `$ZodObjectJIT`'s 712-op generated callers (`<= 800` ops,
    /// expanded budget `320` ops).
    #[inline]
    pub const fn v10() -> Self {
        Self {
            max_caller_ops: MAX_CALLER_OPS_V10,
            max_expanded_ops: MAX_CALLER_INLINE_EXPANDED_OPS,
            allow_closed_upvalues: true,
            caller_closure_oid: None,
            max_depth2_callee_ops: MAX_INLINE_CALLEE_OPS_V10,
        }
    }
}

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

/// Early-exit guard metadata for partial inlining of medium/large callees (`97..=512` ops)
/// whose straight-line side-effect-free entry prefix (`<= 16` ops) branches to a `1..=3`-op
/// pure return block; the non-early-exit path falls through directly to the call's `miss_lbl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EarlyExitInfo {
    /// Exclusive end PC of the straight-line side-effect-free entry prefix (`1..=16`).
    pub prefix_end_pc: usize,
    /// Start PC of the early-exit return block (`prefix_end_pc <= exit_block_pc < code.len()`).
    pub exit_block_pc: usize,
    /// Length (`1..=3`) of the early-exit block ending in `Op::Return` or `Op::ReturnUndefined`.
    pub exit_block_len: usize,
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
    /// Permanent heap `upvalues[uv_id]` indices for closed-upvalue ESM/closure callees
    /// (empty when callee has zero upvalues or uses dynamic per-instance `uv_ptr`).
    pub closed_uv_ids: Vec<u32>,
    /// When `true`, `emit_inlined_call` guards only `ClosureHeader.chunk_idx` (plus `uv_len`)
    /// and reads `chdr.uv_ptr` dynamically at call time (supporting ALL factory closure instances
    /// sharing `callee_chunk_idx` — e.g. `11_closures` & `L5_zod` — with 0 misses on instance #2+!).
    pub dynamic_uv: bool,
    /// Optional partial early-exit guard info for `97..=512`-op callees.
    pub early_exit: Option<EarlyExitInfo>,
    /// Depth-2 nested inlined call sites `(callee_pc, InlineSitePlan)` inside this branch.
    pub nested_inlines: Vec<(usize, InlineSitePlan)>,
}

impl InlineBranch {
    /// Total inlined bytecode ops inside this branch (self + depth-2 nested branches).
    pub fn total_ops(&self, vm: &Vm) -> usize {
        if let Some(ee) = self.early_exit {
            return ee.prefix_end_pc + ee.exit_block_len;
        }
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
    /// `PropIc` index of `fused_get_prop_pc` (or of `call_pc` itself when `is_getter` is `true`).
    pub fused_get_prop_ic_idx: Option<u16>,
    pub is_method: bool,
    /// `true` iff `call_pc` is an `Op::GetProp` site inlining a pure prototype getter (`<= 32` ops).
    pub is_getter: bool,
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
    is_callee_inlineable_inner(vm, chunk_idx, false)
}

/// v1.0 callee eligibility check permitting closed-upvalue ESM & closure helpers
/// (`Op::GetUpvalue` / `Op::SetUpvalue` on `<= 16` upvalues whose runtime cells are verified
/// `UpvalueState::Closed(_)` by [`extract_closed_upvalue_ids`]).
pub fn is_callee_inlineable_with_closed_upvalues(vm: &Vm, chunk_idx: usize) -> bool {
    is_callee_inlineable_inner(vm, chunk_idx, true)
}

fn is_callee_inlineable_inner(vm: &Vm, chunk_idx: usize, allow_closed_upvalues: bool) -> bool {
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
    {
        return false;
    }
    if !allow_closed_upvalues && !ch.upvalues.is_empty() {
        return false;
    }
    if ch.upvalues.len() > MAX_INLINE_CLOSED_UPVALUES {
        return false;
    }
    let code_len = ch.code.len();
    let max_callee_ops = if allow_closed_upvalues {
        MAX_INLINE_CALLEE_OPS_V10
    } else {
        MAX_INLINE_CALLEE_OPS
    };
    if code_len == 0 || code_len > max_callee_ops {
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
            Op::Throw => {
                // v1.0 inliner routes `Op::Throw` cleanly to the caller's exception landing pad
                // (`exc_lbl`), unlocking cold error branches like Zod's `if (c instanceof Promise) throw new ue;`.
                if !allow_closed_upvalues {
                    return false;
                }
            }
            Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally
            | Op::CreateClosure
            | Op::CloseUpvalues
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
            | Op::CallSpread
            | Op::ConstructSpread => return false,
            Op::GetUpvalue => {
                if !allow_closed_upvalues || (ins.a as usize) >= ch.upvalues.len() {
                    return false;
                }
            }
            Op::SetUpvalue => {
                if !allow_closed_upvalues || (ins.dst as usize) >= ch.upvalues.len() {
                    return false;
                }
            }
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

/// Inspect live closure `val` and return its closed heap upvalue IDs (`Vec<u32>`) iff `val` is a
/// live `ObjKind::Closure` whose EVERY upvalue is ALREADY in `UpvalueState::Closed(_)`.
///
/// Returns `None` if `val` is not a live closure or if ANY upvalue is still `UpvalueState::Open(_)`.
#[inline]
pub fn extract_closed_upvalue_ids(vm: &Vm, val: Value) -> Option<Vec<u32>> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects.get(oid as usize)?;
    if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
        return None;
    }
    let cd = vm.heap.closures.get(obj.extra as usize)?;
    if cd.upvalues.is_empty() {
        return Some(Vec::new());
    }
    if cd.upvalues.len() > MAX_INLINE_CLOSED_UPVALUES {
        return None;
    }
    for &uv_id in &cd.upvalues {
        if !matches!(
            vm.heap.upvalues.get(uv_id as usize),
            Some(UpvalueState::Closed(_))
        ) {
            return None;
        }
    }
    Some(cd.upvalues.clone())
}

/// Maximum callee bytecode length eligible for Early-Exit Guard Partial Inlining.
const MAX_EARLY_EXIT_CALLEE_OPS: usize = 512;

/// Maximum straight-line pure entry prefix length for Early-Exit Guard Partial Inlining.
const MAX_EARLY_EXIT_PREFIX_OPS: usize = 16;

/// Analyze whether a medium/large callee (`97..=512` ops) has a strictly side-effect-free entry
/// prefix (`<= 16` ops) ending in a conditional branch whose taken OR fallthrough arm is a `1..=3`-op
/// pure return block (guaranteeing ZERO observable side effects if the non-early-exit path bails
/// cleanly to `miss_lbl`!).
fn analyze_early_exit_prefix(
    vm: &Vm,
    chunk_idx: usize,
    allow_closed_upvalues: bool,
    known_this_shape: Option<u32>,
) -> Option<EarlyExitInfo> {
    let ch = vm.program.chunks.get(chunk_idx)?;
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.skip_jit
    {
        return None;
    }
    if !allow_closed_upvalues && !ch.upvalues.is_empty() {
        return None;
    }
    if ch.upvalues.len() > MAX_INLINE_CLOSED_UPVALUES {
        return None;
    }
    let max_callee_ops = if allow_closed_upvalues {
        MAX_INLINE_CALLEE_OPS_V10
    } else {
        MAX_INLINE_CALLEE_OPS
    };
    let code_len = ch.code.len();
    if code_len <= max_callee_ops || code_len > MAX_EARLY_EXIT_CALLEE_OPS {
        return None;
    }
    let regs = (ch.max_regs as usize).max(ch.param_count as usize);
    if regs > MAX_INLINE_CALLEE_REGS {
        return None;
    }

    let is_pure_exit_block = |start_pc: usize, end_limit: usize| -> Option<usize> {
        let max_end = (start_pc + 3).min(end_limit).min(code_len);
        for k in start_pc..max_end {
            let ins = ch.code[k];
            match ins.op {
                Op::Return | Op::ReturnUndefined => return Some(k - start_pc + 1),
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis => {}
                Op::GetUpvalue => {
                    if !allow_closed_upvalues || (ins.a as usize) >= ch.upvalues.len() {
                        return None;
                    }
                }
                Op::LoadConst => {
                    if !matches!(
                        ch.consts.get(ins.get_u32() as usize),
                        Some(Constant::Float(_) | Constant::Str(_))
                    ) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        None
    };

    let mut this_regs: u64 = 0;
    let limit = code_len.min(MAX_EARLY_EXIT_PREFIX_OPS);
    for pc in 0..limit {
        let ins = ch.code[pc];
        match ins.op {
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                let tgt = jump_target(ins)?;
                if tgt <= pc || tgt >= code_len {
                    return None;
                }
                if let Some(len) = is_pure_exit_block(tgt, code_len) {
                    return Some(EarlyExitInfo {
                        prefix_end_pc: pc + 1,
                        exit_block_pc: tgt,
                        exit_block_len: len,
                    });
                }
                if let Some(len) = is_pure_exit_block(pc + 1, tgt) {
                    return Some(EarlyExitInfo {
                        prefix_end_pc: pc + 1,
                        exit_block_pc: pc + 1,
                        exit_block_len: len,
                    });
                }
                return None;
            }
            Op::LoadThis => {
                if ins.dst < 64 {
                    this_regs |= 1u64 << ins.dst;
                }
            }
            Op::Move => {
                let src_is_this = ins.a < 64 && (this_regs & (1u64 << ins.a)) != 0;
                if ins.dst < 64 {
                    if src_is_this {
                        this_regs |= 1u64 << ins.dst;
                    } else {
                        this_regs &= !(1u64 << ins.dst);
                    }
                }
            }
            Op::GetProp => {
                let sh_id = known_this_shape?;
                if ins.a >= 64 || (this_regs & (1u64 << ins.a)) == 0 {
                    return None;
                }
                let ic = ch.prop_ics.get(ins.b as usize)?;
                // Must resolve unconditionally on `known_this_shape` (zero getters possible!).
                resolve_unconditional_shape_prop(vm, sh_id, ic.atom)?;
                if ins.dst < 64 {
                    this_regs &= !(1u64 << ins.dst);
                }
            }
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::StrictEq
            | Op::StrictNeq
            | Op::Not
            | Op::Typeof => {
                if ins.dst < 64 {
                    this_regs &= !(1u64 << ins.dst);
                }
            }
            Op::LoadConst => {
                if !matches!(
                    ch.consts.get(ins.get_u32() as usize),
                    Some(Constant::Float(_) | Constant::Str(_))
                ) {
                    return None;
                }
                if ins.dst < 64 {
                    this_regs &= !(1u64 << ins.dst);
                }
            }
            Op::GetUpvalue => {
                if !allow_closed_upvalues || (ins.a as usize) >= ch.upvalues.len() {
                    return None;
                }
                if ins.dst < 64 {
                    this_regs &= !(1u64 << ins.dst);
                }
            }
            Op::LoadSuperCtor if matches!(ins.flags, 5 | 13 | 20) => {
                if ins.dst < 64 {
                    this_regs &= !(1u64 << ins.dst);
                }
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn is_callee_inlineable_cached(
    vm: &Vm,
    chunk_idx: usize,
    allow_closed_upvalues: bool,
    cache: &mut FxHashMap<usize, bool>,
) -> bool {
    if let Some(&v) = cache.get(&chunk_idx) {
        return v;
    }
    let v = is_callee_inlineable_inner(vm, chunk_idx, allow_closed_upvalues);
    cache.insert(chunk_idx, v);
    v
}

/// Extract an inlineable closure `(chunk_idx, closed_uv_ids, early_exit)` from a live `Value`.
#[inline]
fn extract_inlineable_closure_ex(
    vm: &Vm,
    val: Value,
    active_chunks: &[usize],
    allow_closed_upvalues: bool,
    known_this_shape: Option<u32>,
    inlineable_cache: &mut FxHashMap<usize, bool>,
) -> Option<(usize, Vec<u32>, Option<EarlyExitInfo>)> {
    let oid = val.as_obj_id()?;
    let obj = vm.heap.objects.get(oid as usize)?;
    if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
        return None;
    }
    let cd = vm.heap.closures.get(obj.extra as usize)?;
    if !allow_closed_upvalues && !cd.upvalues.is_empty() {
        return None;
    }
    let cidx = cd.chunk_idx as usize;
    if active_chunks.contains(&cidx) {
        return None;
    }
    let early_exit = if is_callee_inlineable_cached(vm, cidx, allow_closed_upvalues, inlineable_cache) {
        None
    } else if let Some(ee) =
        analyze_early_exit_prefix(vm, cidx, allow_closed_upvalues, known_this_shape)
    {
        Some(ee)
    } else {
        return None;
    };
    let closed_uv_ids = if cd.upvalues.is_empty() {
        Vec::new()
    } else {
        extract_closed_upvalue_ids(vm, val)?
    };
    Some((cidx, closed_uv_ids, early_exit))
}

/// Extract an inlineable closure `(chunk_idx, closed_uv_ids)` from a live `Value`.
#[inline]
fn extract_inlineable_closure(
    vm: &Vm,
    val: Value,
    active_chunks: &[usize],
    allow_closed_upvalues: bool,
    inlineable_cache: &mut FxHashMap<usize, bool>,
) -> Option<(usize, Vec<u32>)> {
    let (cidx, uvs, ee) = extract_inlineable_closure_ex(
        vm,
        val,
        active_chunks,
        allow_closed_upvalues,
        None,
        inlineable_cache,
    )?;
    ee.is_none().then_some((cidx, uvs))
}

/// Resolve the live closure OID for `chunk_idx` in O(1) via explicit override, active
/// `vm.jit_closure_obj`, or active call frames — NEVER scanning 100k+ heap objects!
fn resolve_unique_live_closure_oid(
    vm: &Vm,
    chunk_idx: usize,
    explicit_oid: Option<u32>,
) -> Option<u32> {
    if let Some(oid) = explicit_oid {
        if let Some(obj) = vm.heap.objects.get(oid as usize) {
            if (obj.flags & FLAG_GC_FREE) == 0 && obj.kind == ObjKind::Closure {
                if vm
                    .heap
                    .closures
                    .get(obj.extra as usize)
                    .is_some_and(|cd| cd.chunk_idx as usize == chunk_idx)
                {
                    return Some(oid);
                }
            }
        }
    }
    if vm.jit_closure_obj != INVALID_OBJ {
        if let Some(obj) = vm.heap.objects.get(vm.jit_closure_obj as usize) {
            if (obj.flags & FLAG_GC_FREE) == 0 && obj.kind == ObjKind::Closure {
                if vm
                    .heap
                    .closures
                    .get(obj.extra as usize)
                    .is_some_and(|cd| cd.chunk_idx as usize == chunk_idx)
                {
                    return Some(vm.jit_closure_obj);
                }
            }
        }
    }
    for frame in vm.active_frames().iter().rev() {
        let oid = frame.closure_obj;
        if oid != INVALID_OBJ {
            if let Some(obj) = vm.heap.objects.get(oid as usize) {
                if (obj.flags & FLAG_GC_FREE) == 0 && obj.kind == ObjKind::Closure {
                    if vm
                        .heap
                        .closures
                        .get(obj.extra as usize)
                        .is_some_and(|cd| cd.chunk_idx as usize == chunk_idx)
                    {
                        return Some(oid);
                    }
                }
            }
        }
    }
    // Only scan heap objects on tiny heaps (offline unit tests before execution); never scan 100k+ objs!
    if vm.heap.objects.len() > 2048 {
        return None;
    }
    let mut found: Option<u32> = None;
    for (oid, obj) in vm.heap.objects.iter().enumerate() {
        if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
            continue;
        }
        if vm
            .heap
            .closures
            .get(obj.extra as usize)
            .is_some_and(|cd| cd.chunk_idx as usize == chunk_idx)
        {
            if found.is_some() {
                return None; // Ambiguous (> 1 live closure instance)
            }
            found = Some(oid as u32);
        }
    }
    found
}

// ============================================================================
// Register Read/Liveness & `GetProp` <-> `CallThis` Pairing Helpers
// ============================================================================

/// Conservative exact liveness check: returns `true` iff `reg` is NEVER read after `call_pc`
/// along any control-flow path before being overwritten.
fn is_reg_dead_after(chunk: &Chunk, call_pc: usize, reg: u16) -> bool {
    let code_len = chunk.code.len();
    if call_pc + 1 >= code_len {
        return true;
    }
    // Fast zero-alloc check: if no instruction after `call_pc` reads `reg` at all (the 95%+
    // common case for fresh temporary `fn_reg`s!), skip CFG walk & heap allocation completely!
    if !chunk.code[(call_pc + 1)..]
        .iter()
        .any(|&ins| instr_reads_reg(ins, reg))
    {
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
///
/// Inside a depth-1 branch (`known_this_shape.is_some()`), an intervening `Op::GetProp(dst, this, ic)`
/// whose property resolves unconditionally to a clean own data slot on `known_this_shape` (with no
/// prior side-effecting ops before `get_pc`) is strictly pure & non-throwing, allowing fused
/// zero-guard depth-2 inlining of `this.method(this.field)` (e.g. `this.fullCharCodeAt(this.pos)`)!
#[allow(clippy::too_many_arguments)]
fn find_linked_method_get(
    vm: &Vm,
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
    recv_reg: u16,
    dst: u16,
    argc: u8,
    known_this_shape: Option<u32>,
    is_this_at_pc: Option<&[u64]>,
) -> Option<LinkedMethodGet> {
    let start = call_pc.saturating_sub(MAX_GET_TO_CALL_WINDOW);
    let mut all_pure = true;
    let mut used_known_this_prop = false;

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
            let prefix_clean = !used_known_this_prop
                || chunk.code[..pc]
                    .iter()
                    .all(|&pi| is_strictly_pure_non_throwing(chunk, pi));
            let can_fuse = all_pure
                && prefix_clean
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
        if instr_reads_reg(ins, fn_reg) {
            all_pure = false;
        } else if !is_strictly_pure_non_throwing(chunk, ins) {
            let pure_known_this_get = ins.op == Op::GetProp
                && ins.a < 64
                && known_this_shape.is_some_and(|sh| {
                    is_this_at_pc
                        .and_then(|m| m.get(pc).copied())
                        .is_some_and(|mask| (mask & (1u64 << ins.a)) != 0)
                        && chunk.prop_ics.get(ins.b as usize).is_some_and(|ic| {
                            matches!(
                                crate::bb_cse::resolve_unconditional_shape_prop(vm, sh, ic.atom),
                                Some(
                                    crate::bb_cse::KnownSlotKind::OwnInline { .. }
                                        | crate::bb_cse::KnownSlotKind::OwnOverflow { .. }
                                )
                            )
                        })
                });
            if pure_known_this_get {
                used_known_this_prop = true;
            } else {
                all_pure = false;
            }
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

/// Find the preceding `GetUpvalue(fn_reg, uv_idx)` in the same basic block for an ESM `Op::Call`.
fn find_linked_upvalue_callee(
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
) -> Option<u16> {
    let start = call_pc.saturating_sub(MAX_GET_TO_CALL_WINDOW);
    let mut pc = call_pc;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = chunk.code[pc];
        if ins.op == Op::GetUpvalue && ins.dst == fn_reg {
            return Some(ins.a);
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

/// Find the preceding `GetUpvalue(env_reg, uv_idx) -> GetProp(fn_reg, env_reg, ic_idx)` chain
/// in the same basic block for ESM namespace/module-env `Op::Call` (e.g. `const fn = mod.helper; fn(...)`).
fn find_linked_esm_env_callee(
    chunk: &Chunk,
    is_jump_target: &[bool],
    call_pc: usize,
    fn_reg: u16,
) -> Option<(u16, Atom)> {
    let start = call_pc.saturating_sub(MAX_GET_TO_CALL_WINDOW);
    let mut pc = call_pc;
    let mut found_gp = None;
    while pc > start {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            return None;
        }
        pc -= 1;
        let ins = chunk.code[pc];
        if ins.op == Op::GetProp && ins.dst == fn_reg {
            let atom = chunk.prop_ics.get(ins.b as usize)?.atom;
            found_gp = Some((pc, ins.a, atom));
            break;
        }
        if jump_target(ins).is_some() || instr_writes_reg(ins, fn_reg) {
            return None;
        }
    }
    let (gp_pc, env_reg, atom) = found_gp?;
    let uv_idx = find_linked_upvalue_callee(chunk, is_jump_target, gp_pc, env_reg)?;
    Some((uv_idx, atom))
}

/// Resolve an ESM namespace/module-env object held in closed upvalue `uv_idx` to its own property `atom`.
fn resolve_esm_env_callee(
    vm: &Vm,
    caller_closure_oid: Option<u32>,
    uv_idx: u16,
    atom: Atom,
) -> Option<Value> {
    let env_val = resolve_caller_closed_upvalue(vm, caller_closure_oid, uv_idx)?;
    let env_oid = env_val.as_obj_id()?;
    let env_obj = vm.heap.objects.get(env_oid as usize)?;
    if (env_obj.flags & FLAG_GC_FREE) != 0 || env_obj.kind != ObjKind::Plain {
        return None;
    }
    let sh = vm.heap.shapes.get(env_obj.shape);
    if sh.may_have_own_accessor(atom) {
        return None;
    }
    vm.heap.get_own_prop(env_oid, atom)
}

/// Resolve a caller's closed upvalue index `uv_idx` to its current `Value` (when closed).
fn resolve_caller_closed_upvalue(
    vm: &Vm,
    caller_closure_oid: Option<u32>,
    uv_idx: u16,
) -> Option<Value> {
    let coid = caller_closure_oid?;
    let obj = vm.heap.objects.get(coid as usize)?;
    if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
        return None;
    }
    let cd = vm.heap.closures.get(obj.extra as usize)?;
    let &uv_id = cd.upvalues.get(uv_idx as usize)?;
    match vm.heap.upvalues.get(uv_id as usize) {
        Some(&UpvalueState::Closed(v)) => Some(v),
        _ => None,
    }
}

/// Track which registers (`0..64`, matching `MAX_INLINE_CALLEE_REGS`) provably hold `this`
/// at each PC inside a callee chunk using a single flat `Vec<u64>` bitmask (1 alloc vs N allocs!).
fn compute_is_this_reg_at_pc(chunk: &Chunk, is_jump_target: &[bool]) -> Vec<u64> {
    let mut cur: u64 = 0;
    let mut out = Vec::with_capacity(chunk.code.len());

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if is_jump_target.get(pc).copied().unwrap_or(false) {
            cur = 0;
        }
        out.push(cur);

        match ins.op {
            Op::LoadThis => {
                if ins.dst < 64 {
                    cur |= 1u64 << ins.dst;
                }
            }
            Op::Move => {
                let src_is_this = ins.a < 64 && (cur & (1u64 << ins.a)) != 0;
                if ins.dst < 64 {
                    if src_is_this {
                        cur |= 1u64 << ins.dst;
                    } else {
                        cur &= !(1u64 << ins.dst);
                    }
                }
            }
            _ => {
                let (w0, w1) = instr_written_regs(ins);
                if let Some(r) = w0 {
                    if r < 64 {
                        cur &= !(1u64 << r);
                    }
                }
                if let Some(r) = w1 {
                    if r < 64 {
                        cur &= !(1u64 << r);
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

#[derive(Clone)]
struct CandidateBranch {
    callee_chunk_idx: usize,
    recv_shape: Option<u32>,
    expected_callee_bits: Option<u64>,
    method_atom: Option<Atom>,
    from_clean_proto: bool,
    closed_uv_ids: Vec<u32>,
    early_exit: Option<EarlyExitInfo>,
    /// Real runtime hit count from `vm.call_feedback` (0 when discovered only from `PropIc`).
    feedback_hits: u32,
    /// MRU tie-breaker priority from `PropIc` order when `feedback_hits == 0`.
    mru_priority: u8,
}

/// Push candidate `(callee_chunk, recv_shape, expected_callee_bits)` into `cands` without duplicates.
fn push_candidate(cands: &mut Vec<CandidateBranch>, cand: CandidateBranch) {
    if let Some(existing) = cands.iter_mut().find(|c| {
        c.callee_chunk_idx == cand.callee_chunk_idx
            && c.recv_shape == cand.recv_shape
            && c.early_exit == cand.early_exit
            && (c.closed_uv_ids.is_empty()
                && cand.closed_uv_ids.is_empty()
                || c.expected_callee_bits == cand.expected_callee_bits)
    }) {
        existing.feedback_hits = existing.feedback_hits.max(cand.feedback_hits);
        existing.mru_priority = existing.mru_priority.max(cand.mru_priority);
        if existing.expected_callee_bits.is_none() {
            existing.expected_callee_bits = cand.expected_callee_bits;
        }
        if existing.closed_uv_ids.is_empty() && !cand.closed_uv_ids.is_empty() {
            existing.closed_uv_ids = cand.closed_uv_ids;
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
/// - `vm.call_feedback` polymorphic samples (both prototype methods AND own-property `ic.state == 1` closures!),
/// - Linked `GetProp` `chunk.prop_ics[ic_idx]` monomorphic/polymorphic prototype methods,
/// - Linked `GetGlobal`, ESM `GetUpvalue`, & ESM namespace `GetUpvalue -> GetProp` closure lookups,
/// - Early-Exit Guard Partial Inlining for `97..=512`-op callees with pure fast-return prefixes!
#[allow(clippy::too_many_arguments)]
fn discover_call_candidates(
    vm: &Vm,
    caller_chunk_idx: usize,
    caller_chunk: &Chunk,
    caller_closure_oid: Option<u32>,
    call_pc: usize,
    is_method: bool,
    linked_get: Option<LinkedMethodGet>,
    linked_global: Option<Atom>,
    linked_upvalue: Option<u16>,
    linked_esm_env: Option<(u16, Atom)>,
    known_recv_shape: Option<u32>,
    active_chunks: &[usize],
    allow_closed_upvalues: bool,
    allow_early_exit: bool,
    inlineable_cache: &mut FxHashMap<usize, bool>,
) -> Vec<CandidateBranch> {
    let mut cands: Vec<CandidateBranch> = Vec::new();
    let linked_ic = linked_get.and_then(|lg| caller_chunk.prop_ics.get(lg.ic_idx as usize));
    let linked_atom = linked_ic.map(|ic| ic.atom);

    let linked_uv_val = if !is_method && allow_closed_upvalues {
        linked_upvalue
            .and_then(|uv_idx| resolve_caller_closed_upvalue(vm, caller_closure_oid, uv_idx))
            .or_else(|| {
                linked_esm_env.and_then(|(uv_idx, atom)| {
                    resolve_esm_env_callee(vm, caller_closure_oid, uv_idx, atom)
                })
            })
    } else {
        None
    };

    // ---- Source 3 (Highest priority for depth-2!): Known receiver shape from enclosing guard ----
    if is_method {
        if let (Some(shape_id), Some(atom)) = (known_recv_shape, linked_atom) {
            if let Some((kind, Some(proto_val))) =
                resolve_unconditional_shape_prop_with_proto_val(vm, shape_id, atom)
            {
                if kind.needs_proto_epoch() {
                    if let Some((cidx, closed_uv_ids)) = extract_inlineable_closure(
                        vm,
                        proto_val,
                        active_chunks,
                        allow_closed_upvalues,
                        inlineable_cache,
                    ) {
                        push_candidate(
                            &mut cands,
                            CandidateBranch {
                                callee_chunk_idx: cidx,
                                recv_shape: Some(shape_id),
                                expected_callee_bits: Some(proto_val.bits()),
                                method_atom: Some(atom),
                                from_clean_proto: true,
                                closed_uv_ids,
                                early_exit: None,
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
                    if active_chunks.contains(&cidx) {
                        continue;
                    }
                    let recv_sh_opt = (e.recv_shape != u32::MAX).then_some(e.recv_shape);
                    let early_exit = if is_callee_inlineable_cached(
                        vm,
                        cidx,
                        allow_closed_upvalues,
                        inlineable_cache,
                    ) {
                        None
                    } else if allow_early_exit {
                        match analyze_early_exit_prefix(
                            vm,
                            cidx,
                            allow_closed_upvalues,
                            if is_method { recv_sh_opt } else { None },
                        ) {
                            Some(ee) => Some(ee),
                            None => continue,
                        }
                    } else {
                        continue;
                    };
                    if is_method {
                        if let Some(recv_sh) = recv_sh_opt {
                            let mut added_proto = false;
                            if let Some(atom) = linked_atom {
                                if let Some((poid, slot)) =
                                    resolve_proto_slot_clean(vm, recv_sh, atom)
                                {
                                    let val = vm.heap.get_slot(poid, slot);
                                    if let Some((found_cidx, closed_uv_ids, found_ee)) =
                                        extract_inlineable_closure_ex(
                                            vm,
                                            val,
                                            active_chunks,
                                            allow_closed_upvalues,
                                            Some(recv_sh),
                                            inlineable_cache,
                                        )
                                    {
                                        if found_cidx == cidx && (allow_early_exit || found_ee.is_none()) {
                                            push_candidate(
                                                &mut cands,
                                                CandidateBranch {
                                                    callee_chunk_idx: cidx,
                                                    recv_shape: Some(recv_sh),
                                                    expected_callee_bits: Some(val.bits()),
                                                    method_atom: Some(atom),
                                                    from_clean_proto: true,
                                                    closed_uv_ids,
                                                    early_exit: found_ee,
                                                    feedback_hits: e.hits,
                                                    mru_priority: 0,
                                                },
                                            );
                                            added_proto = true;
                                        }
                                    }
                                }
                            }
                            // Own-property method closure (`ic.state == 1` or own data slot on `recv_sh`,
                            // e.g. `schema._zod.run(payload)`): NOT fused with `GetProp`, guarded by
                            // `CalleeChunkAndRecvShape` (or `CalleeExact`) via `ClosureHeader.chunk_idx`!
                            if !added_proto && early_exit.is_none() {
                                let own_prop_ok = linked_ic.is_some_and(|ic| ic.state == 1)
                                    || linked_atom.is_some_and(|atom| {
                                        vm.heap.shapes.shapes.get(recv_sh as usize).is_some_and(
                                            |sh| {
                                                !sh.may_have_own_accessor(atom)
                                                    && sh.lookup(atom).is_some()
                                            },
                                        )
                                    });
                                if own_prop_ok {
                                    let resolved_own = if allow_closed_upvalues {
                                        resolve_unique_live_closure_oid(vm, cidx, None)
                                            .map(Value::from_obj_id)
                                    } else {
                                        None
                                    };
                                    if let Some(val) = resolved_own {
                                        if let Some((found_cidx, closed_uv_ids)) =
                                            extract_inlineable_closure(
                                                vm,
                                                val,
                                                active_chunks,
                                                allow_closed_upvalues,
                                                inlineable_cache,
                                            )
                                        {
                                            if found_cidx == cidx {
                                                push_candidate(
                                                    &mut cands,
                                                    CandidateBranch {
                                                        callee_chunk_idx: cidx,
                                                        recv_shape: Some(recv_sh),
                                                        expected_callee_bits: Some(val.bits()),
                                                        method_atom: linked_atom,
                                                        from_clean_proto: false,
                                                        closed_uv_ids,
                                                        early_exit: None,
                                                        feedback_hits: e.hits,
                                                        mru_priority: 0,
                                                    },
                                                );
                                                added_proto = true;
                                            }
                                        }
                                    }
                                    if !added_proto
                                        && allow_closed_upvalues
                                        && vm.program.chunks[cidx].upvalues.len()
                                            <= MAX_INLINE_CLOSED_UPVALUES
                                    {
                                        push_candidate(
                                            &mut cands,
                                            CandidateBranch {
                                                callee_chunk_idx: cidx,
                                                recv_shape: Some(recv_sh),
                                                expected_callee_bits: Some(Value::UNDEFINED.bits()),
                                                method_atom: linked_atom,
                                                from_clean_proto: false,
                                                closed_uv_ids: Vec::new(),
                                                early_exit: None,
                                                feedback_hits: e.hits,
                                                mru_priority: 0,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        // Resolve concrete live closure value via GetGlobal, ESM GetUpvalue / env,
                        // or unique live closure instance (guarded by exact `CalleeExact` OID!).
                        let resolved_val = linked_global
                            .and_then(|atom| vm.get_global(atom))
                            .or(linked_uv_val)
                            .or_else(|| {
                                if allow_closed_upvalues {
                                    resolve_unique_live_closure_oid(vm, cidx, None)
                                        .map(Value::from_obj_id)
                                } else {
                                    None
                                }
                            });
                        if let Some(val) = resolved_val {
                            if let Some((found_cidx, closed_uv_ids, found_ee)) =
                                extract_inlineable_closure_ex(
                                    vm,
                                    val,
                                    active_chunks,
                                    allow_closed_upvalues,
                                    None,
                                    inlineable_cache,
                                )
                            {
                                if found_cidx == cidx && (allow_early_exit || found_ee.is_none()) {
                                    push_candidate(
                                        &mut cands,
                                        CandidateBranch {
                                            callee_chunk_idx: cidx,
                                            recv_shape: None,
                                            expected_callee_bits: Some(val.bits()),
                                            method_atom: None,
                                            from_clean_proto: false,
                                            closed_uv_ids,
                                            early_exit: found_ee,
                                            feedback_hits: e.hits,
                                            mru_priority: 0,
                                        },
                                    );
                                }
                            }
                        } else if allow_closed_upvalues
                            && vm.program.chunks[cidx].upvalues.len() <= MAX_INLINE_CLOSED_UPVALUES
                        {
                            // Multi-instance factory/callback closure (e.g. `11_closures` `makeTaxPipeline`,
                            // `makeCounterAdder`, or Zod validator closures): inline via dynamic `chdr.uv_ptr`!
                            push_candidate(
                                &mut cands,
                                CandidateBranch {
                                    callee_chunk_idx: cidx,
                                    recv_shape: None,
                                    expected_callee_bits: Some(Value::UNDEFINED.bits()),
                                    method_atom: None,
                                    from_clean_proto: false,
                                    closed_uv_ids: Vec::new(),
                                    early_exit,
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

    // ---- Source 2: Preceding `GetProp` `PropIc` (works even with 0 `call_feedback` / cold OSR!) ----
    if is_method {
        if let Some(lg) = linked_get {
            if let Some(ic) = caller_chunk.prop_ics.get(lg.ic_idx as usize) {
                if ic.state == 3 && ic.shape_id != u32::MAX && ic.proto_obj != u32::MAX {
                    if let Some((poid, slot)) = resolve_proto_slot_clean(vm, ic.shape_id, ic.atom) {
                        if poid == ic.proto_obj && slot == ic.slot {
                            let val = vm.heap.get_slot(poid, slot);
                            if let Some((cidx, closed_uv_ids, found_ee)) =
                                extract_inlineable_closure_ex(
                                    vm,
                                    val,
                                    active_chunks,
                                    allow_closed_upvalues,
                                    Some(ic.shape_id),
                                    inlineable_cache,
                                )
                            {
                                if allow_early_exit || found_ee.is_none() {
                                    push_candidate(
                                        &mut cands,
                                        CandidateBranch {
                                            callee_chunk_idx: cidx,
                                            recv_shape: Some(ic.shape_id),
                                            expected_callee_bits: Some(val.bits()),
                                            method_atom: Some(ic.atom),
                                            from_clean_proto: true,
                                            closed_uv_ids,
                                            early_exit: found_ee,
                                            feedback_hits: 0,
                                            mru_priority: 4,
                                        },
                                    );
                                }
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
                                if let Some((cidx, closed_uv_ids, found_ee)) =
                                    extract_inlineable_closure_ex(
                                        vm,
                                        val,
                                        active_chunks,
                                        allow_closed_upvalues,
                                        Some(e.shape_id),
                                        inlineable_cache,
                                    )
                                {
                                    if allow_early_exit || found_ee.is_none() {
                                        push_candidate(
                                            &mut cands,
                                            CandidateBranch {
                                                callee_chunk_idx: cidx,
                                                recv_shape: Some(e.shape_id),
                                                expected_callee_bits: Some(val.bits()),
                                                method_atom: Some(ic.atom),
                                                from_clean_proto: true,
                                                closed_uv_ids,
                                                early_exit: found_ee,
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
        }
    } else if cands.is_empty() {
        // Cold `Op::Call` via `GetGlobal` or ESM `GetUpvalue` / ESM env: guard exact live closure bits!
        let direct_val = linked_global
            .and_then(|atom| vm.get_global(atom))
            .or(linked_uv_val);
        if let Some(val) = direct_val {
            if let Some((cidx, closed_uv_ids, found_ee)) = extract_inlineable_closure_ex(
                vm,
                val,
                active_chunks,
                allow_closed_upvalues,
                None,
                inlineable_cache,
            ) {
                if allow_early_exit || found_ee.is_none() {
                    push_candidate(
                        &mut cands,
                        CandidateBranch {
                            callee_chunk_idx: cidx,
                            recv_shape: None,
                            expected_callee_bits: Some(val.bits()),
                            method_atom: None,
                            from_clean_proto: false,
                            closed_uv_ids,
                            early_exit: found_ee,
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
#[allow(clippy::too_many_arguments)]
fn plan_sites_recursive(
    vm: &Vm,
    chunk_idx: usize,
    caller_closure_oid: Option<u32>,
    known_this_shape: Option<u32>,
    reg_window_base: usize,
    depth: usize,
    active_chunks: &[usize],
    allow_closed_upvalues: bool,
    max_depth2_callee_ops: usize,
    remaining_budget: &mut usize,
    inlineable_cache: &mut FxHashMap<usize, bool>,
    getter_summary: &mut GetterSummary,
) -> Vec<InlineSitePlan> {
    if depth >= MAX_INLINE_DEPTH
        || *remaining_budget == 0
        || (depth >= 1 && max_depth2_callee_ops == 0)
    {
        return Vec::new();
    }
    let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
        return Vec::new();
    };
    // O(1) bloom-filtered bailout: ZERO jump-target, dominant-shape, or `this`-tracking allocs
    // unless `chunk` actually has a `Call`/`CallThis` OR a cold `ic.state == 0` `GetProp` whose
    // atom matches an active `<= 32`-op JS prototype getter in `getter_summary.js_bloom`!
    let may_have_proto_getters = getter_summary.js_bloom != 0
        && chunk.code.iter().any(|ins| {
            ins.op == Op::GetProp
                && chunk.prop_ics.get(ins.b as usize).is_some_and(|ic| {
                    ic.state == 0 && (getter_summary.js_bloom & (1u64 << (ic.atom.0 & 63))) != 0
                })
        });
    if !may_have_proto_getters
        && !chunk
            .code
            .iter()
            .any(|ins| matches!(ins.op, Op::Call | Op::CallThis))
    {
        return Vec::new();
    }
    let is_jump_target = compute_jump_targets(chunk);
    let dom_this_shape = if may_have_proto_getters && known_this_shape.is_none() && !chunk.is_derived_ctor {
        crate::bb_cse::infer_dominant_origin_shapes(vm, chunk, &is_jump_target).0
    } else {
        None
    };
    let eff_getter_this_shape = if may_have_proto_getters {
        known_this_shape.or(dom_this_shape)
    } else {
        known_this_shape
    };
    let is_this_at_pc = if eff_getter_this_shape.is_some() {
        Some(compute_is_this_reg_at_pc(chunk, &is_jump_target))
    } else {
        None
    };

    let mut sites: Vec<InlineSitePlan> = Vec::new();
    let mut claimed_get_pcs: Vec<usize> = Vec::new();
    let proto_epoch = vm.proto_epoch;

    // Identify PCs inside loops via backward jump spans ONLY at `depth == 0`
    // (`depth >= 1` callees are strictly acyclic by construction -> 0 allocs!).
    let code_len = chunk.code.len();
    let mut in_loop: Vec<bool> = Vec::new();
    if depth == 0 {
        let mut any_loop = false;
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if let Some(tgt) = jump_target(ins) {
                if tgt <= pc && tgt < code_len {
                    any_loop = true;
                    break;
                }
            }
        }
        if any_loop {
            let mut loop_diff = vec![0i32; code_len + 1];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if let Some(tgt) = jump_target(ins) {
                    if tgt <= pc && tgt < code_len {
                        loop_diff[tgt] += 1;
                        loop_diff[pc + 1] -= 1;
                    }
                }
            }
            in_loop.resize(code_len, false);
            let mut cur = 0i32;
            for pc in 0..code_len {
                cur += loop_diff[pc];
                in_loop[pc] = cur > 0;
            }
        }
    }

    struct PendingSite {
        pc: usize,
        is_method: bool,
        is_getter: bool,
        getter_ic_idx: Option<u16>,
        dst: u16,
        fn_reg: u16,
        arg_base: u16,
        argc: u8,
        linked_get: Option<LinkedMethodGet>,
        cands: Vec<CandidateBranch>,
        max_hits: u32,
        is_in_loop: bool,
        min_callee_ops: usize,
    }

    let mut pending: Vec<PendingSite> = Vec::new();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if ins.op == Op::GetProp {
            if !may_have_proto_getters {
                continue;
            }
            let Some(ic) = chunk.prop_ics.get(ins.b as usize) else {
                continue;
            };
            // Prototype getters leave `PropIc.state == 0` in the VM; skip already-resolved data ICs
            // and any atom outside `getter_summary.js_bloom` in 1 bitwise op!
            if ic.state != 0 || (getter_summary.js_bloom & (1u64 << (ic.atom.0 & 63))) == 0 {
                continue;
            }
            let obj_reg = ins.a;
            let known_this_for_getter = match (&is_this_at_pc, eff_getter_this_shape) {
                (Some(tbl), Some(sh_id))
                    if obj_reg < 64 && (tbl[pc] & (1u64 << obj_reg)) != 0 =>
                {
                    Some(sh_id)
                }
                _ => None,
            };
            let cands = discover_getter_candidates(
                vm,
                ic.atom,
                known_this_for_getter,
                active_chunks,
                allow_closed_upvalues,
                inlineable_cache,
                getter_summary,
            );
            if cands.is_empty() {
                continue;
            }
            let max_hits = cands.iter().map(|c| c.feedback_hits).max().unwrap_or(0);
            let min_callee_ops = cands
                .iter()
                .filter_map(|c| vm.program.chunks.get(c.callee_chunk_idx).map(|ch| ch.code.len()))
                .min()
                .unwrap_or(usize::MAX);
            pending.push(PendingSite {
                pc,
                is_method: true,
                is_getter: true,
                getter_ic_idx: Some(ins.b),
                dst: ins.dst,
                fn_reg: ins.dst,
                arg_base: obj_reg,
                argc: 0,
                linked_get: None,
                cands,
                max_hits,
                is_in_loop: in_loop.get(pc).copied().unwrap_or(false),
                min_callee_ops,
            });
            continue;
        }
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
            find_linked_method_get(
                vm,
                chunk,
                &is_jump_target,
                pc,
                fn_reg,
                arg_base,
                dst,
                argc,
                known_this_shape,
                is_this_at_pc.as_deref(),
            )
        } else {
            None
        };
        let linked_global = if !is_method {
            find_linked_global_callee(chunk, &is_jump_target, pc, fn_reg)
        } else {
            None
        };
        let linked_upvalue = if !is_method && allow_closed_upvalues {
            find_linked_upvalue_callee(chunk, &is_jump_target, pc, fn_reg)
        } else {
            None
        };
        let linked_esm_env = if !is_method && allow_closed_upvalues && linked_upvalue.is_none() {
            find_linked_esm_env_callee(chunk, &is_jump_target, pc, fn_reg)
        } else {
            None
        };

        let known_recv_shape = if is_method {
            match (&is_this_at_pc, known_this_shape) {
                (Some(tbl), Some(shape_id))
                    if arg_base < 64 && (tbl[pc] & (1u64 << arg_base)) != 0 =>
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
            caller_closure_oid,
            pc,
            is_method,
            linked_get,
            linked_global,
            linked_upvalue,
            linked_esm_env,
            known_recv_shape,
            active_chunks,
            allow_closed_upvalues,
            depth == 0,
            inlineable_cache,
        );
        if cands.is_empty() {
            continue;
        }
        let max_hits = cands.iter().map(|c| c.feedback_hits).max().unwrap_or(0);
        let min_callee_ops = cands
            .iter()
            .filter_map(|c| {
                let ch = vm.program.chunks.get(c.callee_chunk_idx)?;
                Some(match c.early_exit {
                    Some(ee) => ee.prefix_end_pc + ee.exit_block_len,
                    None => ch.code.len(),
                })
            })
            .min()
            .unwrap_or(usize::MAX);
        pending.push(PendingSite {
            pc,
            is_method,
            is_getter: false,
            getter_ic_idx: None,
            dst,
            fn_reg,
            arg_base,
            argc,
            linked_get,
            cands,
            max_hits,
            is_in_loop: in_loop.get(pc).copied().unwrap_or(false),
            min_callee_ops,
        });
    }

    // Prioritize hottest call sites first (real feedback hits, then inside loops, then smallest
    // leaf helpers first so cold early branches never starve hot leaf calls later in large chunks!).
    pending.sort_by(|a, b| {
        b.max_hits
            .cmp(&a.max_hits)
            .then_with(|| b.is_in_loop.cmp(&a.is_in_loop))
            .then_with(|| a.is_getter.cmp(&b.is_getter))
            .then_with(|| a.min_callee_ops.cmp(&b.min_callee_ops))
            .then_with(|| a.pc.cmp(&b.pc))
    });

    for ps in pending {
        if *remaining_budget == 0 {
            break;
        }
        let PendingSite {
            pc,
            is_method,
            is_getter,
            getter_ic_idx,
            dst,
            fn_reg,
            arg_base,
            argc,
            linked_get,
            cands,
            ..
        } = ps;

        if is_getter && claimed_get_pcs.contains(&pc) {
            continue;
        }

        // Check whether all branches qualify for fused `GetProp` elimination (or prototype getter).
        let can_fuse_site = if is_getter {
            cands
                .iter()
                .all(|c| c.from_clean_proto && c.recv_shape.is_some() && c.method_atom.is_some())
        } else {
            is_method
                && linked_get.is_some_and(|lg| lg.can_fuse && !claimed_get_pcs.contains(&lg.get_pc))
                && cands
                    .iter()
                    .all(|c| c.from_clean_proto && c.recv_shape.is_some() && c.method_atom.is_some())
        };
        if is_getter && !can_fuse_site {
            continue;
        }

        // Build branches tentatively, enforcing budget and `MAX_TOTAL_FRAME_REGS`.
        let mut trial_budget = *remaining_budget;
        let mut branches: Vec<InlineBranch> = Vec::with_capacity(cands.len());
        let mut next_active = Vec::with_capacity(active_chunks.len() + 1);

        for cand in &cands {
            // The guards identify a callee by chunk index, which a restore reassigns.
            if vm.is_request_chunk(cand.callee_chunk_idx) {
                continue;
            }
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
            let callee_ops = match cand.early_exit {
                Some(ee) => ee.prefix_end_pc + ee.exit_block_len,
                None => callee_ch.code.len(),
            };
            if callee_ops > trial_budget || (depth >= 1 && callee_ops > max_depth2_callee_ops) {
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
            // `branch_known_this_shape` AND the pinned callee closure OID (for nested ESM upvalues!).
            // Early-exit partial branches never recurse.
            let nested_sites = if cand.early_exit.is_none()
                && depth + 1 < MAX_INLINE_DEPTH
                && trial_budget > 0
            {
                next_active.clear();
                next_active.extend_from_slice(active_chunks);
                next_active.push(cand.callee_chunk_idx);

                let callee_closure_oid = cand
                    .expected_callee_bits
                    .and_then(|b| Value::from_bits(b).as_obj_id());

                plan_sites_recursive(
                    vm,
                    cand.callee_chunk_idx,
                    callee_closure_oid,
                    branch_known_this_shape,
                    branch_end_reg,
                    depth + 1,
                    &next_active,
                    allow_closed_upvalues,
                    max_depth2_callee_ops,
                    &mut trial_budget,
                    inlineable_cache,
                    getter_summary,
                )
            } else {
                Vec::new()
            };

            let nested_inlines = nested_sites
                .into_iter()
                .map(|ns| (ns.call_pc, ns))
                .collect();

            let dynamic_uv = !callee_ch.upvalues.is_empty()
                && !matches!(guard, InlineGuard::ReceiverShapeMethod { .. });
            branches.push(InlineBranch {
                callee_chunk_idx: cand.callee_chunk_idx,
                guard,
                known_this_shape: branch_known_this_shape,
                reg_base: reg_window_base as u16,
                param_count: callee_ch.param_count,
                callee_regs: callee_regs_usize as u16,
                uses_this,
                closed_uv_ids: cand.closed_uv_ids.clone(),
                dynamic_uv,
                early_exit: cand.early_exit,
                nested_inlines,
            });
        }

        if branches.is_empty() {
            continue;
        }
        // Soundness for `bb_cse`: only inline pure read-only prototype getters (`<= 32` ops)!
        if is_getter && !branches.iter().all(|b| is_pure_getter_branch(vm, b)) {
            continue;
        }

        // Only fuse `GetProp` if EVERY committed branch uses `ReceiverShapeMethod`!
        let all_fused_guard = !is_getter
            && can_fuse_site
            && branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::ReceiverShapeMethod { .. }));
        let (fused_get_prop_pc, fused_get_prop_ic_idx) = if is_getter {
            claimed_get_pcs.push(pc);
            (None, getter_ic_idx)
        } else if all_fused_guard {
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
            is_getter,
            dst,
            fn_reg,
            arg_base,
            argc,
            branches,
        });
    }

    // Restore ascending `call_pc` order expected by binary search & callers!
    sites.sort_unstable_by_key(|s| s.call_pc);
    sites
}

/// Resolve `atom` along `shape_id`'s prototype chain to a clean JS `ObjKind::Closure` getter
/// (`!sh.has_own_accessor`, no own property shadowing `atom`, every prototype `FLAG_IS_PROTO` and
/// neither `Proxy` nor `ModuleNamespace`).
fn resolve_proto_getter_closure_clean(vm: &Vm, shape_id: u32, atom: Atom) -> Option<Value> {
    if vm.heap.accessors.is_empty() {
        return None;
    }
    let sh = vm.heap.shapes.shapes.get(shape_id as usize)?;
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
        return None;
    }
    let mut cur = sh.proto;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let pobj = vm.heap.objects.get(cur as usize)?;
        if (pobj.flags & FLAG_GC_FREE) != 0
            || (pobj.flags & kodra_vm::FLAG_IS_PROTO) == 0
            || matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
        {
            return None;
        }
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)) {
            let gval = acc.getter?;
            let goid = gval.as_obj_id()?;
            let gobj = vm.heap.objects.get(goid as usize)?;
            if (gobj.flags & FLAG_GC_FREE) != 0 || gobj.kind != ObjKind::Closure {
                return None;
            }
            return Some(gval);
        }
        if vm.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
            return None;
        }
        cur = vm.heap.shapes.get(pobj.shape).proto;
        depth += 1;
    }
    None
}

/// Returns `true` iff `br` (and any depth-2 nested inline inside `br`) is a strictly pure,
/// non-mutating, non-allocating prototype getter (`<= 32` ops).
fn is_pure_getter_branch(vm: &Vm, br: &InlineBranch) -> bool {
    if br.early_exit.is_some() {
        return false;
    }
    let Some(ch) = vm.program.chunks.get(br.callee_chunk_idx) else {
        return false;
    };
    if ch.code.len() > 32 {
        return false;
    }
    for (pc, &ins) in ch.code.iter().enumerate() {
        match ins.op {
            Op::Move
            | Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadThis
            | Op::GetGlobal
            | Op::GetUpvalue
            | Op::GetProp
            | Op::GetElem
            | Op::GetLength
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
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
            | Op::Eq
            | Op::Neq
            | Op::StrictEq
            | Op::StrictNeq
            | Op::Lt
            | Op::Lte
            | Op::Gt
            | Op::Gte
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
            | Op::Return
            | Op::ReturnUndefined => {}
            Op::LoadConst => {
                if !matches!(
                    ch.consts.get(ins.get_u32() as usize),
                    Some(Constant::Float(_) | Constant::Str(_))
                ) {
                    return false;
                }
            }
            Op::Call | Op::CallThis => {
                let Some(nsite) = br.nested_site_at_pc(pc) else {
                    return false;
                };
                if !nsite.branches.iter().all(|nb| is_pure_getter_branch(vm, nb)) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Per-compile O(1) summary of active `<= 32`-op JS prototype getters in `vm.heap.accessors`
/// (0 allocations when no JS prototype getters exist, plus memoized shape resolution per atom).
struct GetterSummary {
    js_bloom: u64,
    native_bloom: u64,
    shape_cache: FxHashMap<Atom, Vec<(u32, Value, usize, Vec<u32>)>>,
}

impl GetterSummary {
    fn build(vm: &Vm) -> Self {
        let mut js_bloom = 0u64;
        let mut native_bloom = 0u64;
        if vm.heap.accessors.len() <= 256 {
            for (&(poid, atom), acc) in &vm.heap.accessors {
                let Some(gval) = acc.getter else {
                    continue;
                };
                let Some(pobj) = vm.heap.objects.get(poid as usize) else {
                    continue;
                };
                if (pobj.flags & FLAG_GC_FREE) != 0
                    || (pobj.flags & kodra_vm::FLAG_IS_PROTO) == 0
                    || matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
                {
                    continue;
                }
                let Some(goid) = gval.as_obj_id() else {
                    continue;
                };
                let Some(gobj) = vm.heap.objects.get(goid as usize) else {
                    continue;
                };
                if (gobj.flags & FLAG_GC_FREE) != 0 {
                    continue;
                }
                let bit = 1u64 << (atom.0 & 63);
                if gobj.kind == ObjKind::NativeFn {
                    native_bloom |= bit;
                } else if gobj.kind == ObjKind::Closure {
                    if let Some(cd) = vm.heap.closures.get(gobj.extra as usize) {
                        if vm
                            .program
                            .chunks
                            .get(cd.chunk_idx as usize)
                            .is_some_and(|ch| ch.code.len() <= 32)
                        {
                            js_bloom |= bit;
                        }
                    }
                }
            }
        }
        Self {
            js_bloom,
            native_bloom,
            shape_cache: FxHashMap::default(),
        }
    }
}

/// Discover `1..=3` clean prototype-getter inline branches for `Op::GetProp` on `atom`.
fn discover_getter_candidates(
    vm: &Vm,
    atom: Atom,
    known_this_shape: Option<u32>,
    active_chunks: &[usize],
    allow_closed_upvalues: bool,
    inlineable_cache: &mut FxHashMap<usize, bool>,
    getter_summary: &mut GetterSummary,
) -> Vec<CandidateBranch> {
    let mut cands: Vec<CandidateBranch> = Vec::new();
    // 1. Known / dominant `this` shape (`this.inGenerator`, `this.inAsync`, `this.canAwait`)
    if let Some(sh_id) = known_this_shape {
        if let Some(gval) = resolve_proto_getter_closure_clean(vm, sh_id, atom) {
            if let Some((cidx, closed_uv_ids)) = extract_inlineable_closure(
                vm,
                gval,
                active_chunks,
                allow_closed_upvalues,
                inlineable_cache,
            ) {
                if vm.program.chunks[cidx].code.len() <= 32 {
                    push_candidate(
                        &mut cands,
                        CandidateBranch {
                            callee_chunk_idx: cidx,
                            recv_shape: Some(sh_id),
                            expected_callee_bits: Some(gval.bits()),
                            method_atom: Some(atom),
                            from_clean_proto: true,
                            closed_uv_ids,
                            early_exit: None,
                            feedback_hits: if active_chunks.len() > 1 { u32::MAX } else { 64 },
                            mru_priority: u8::MAX,
                        },
                    );
                    return cands;
                }
            }
        }
    }

    // 2. General receiver (`pool.count`, `node.type`): NEVER hijack atoms shared with a built-in
    //    `NativeFn` getter (`Map.prototype.size`, `Set.prototype.size`, `TypedArray.prototype.length`)
    //    when receiver shape is unknown — `emit_get_prop` handles built-in `.size` inline in 4 insns!
    let bit = 1u64 << (atom.0 & 63);
    if (getter_summary.native_bloom & bit) != 0 {
        let has_exact_native = vm.heap.accessors.iter().any(|(&(_, a_k), acc)| {
            a_k == atom
                && acc
                    .getter
                    .and_then(Value::as_obj_id)
                    .and_then(|id| vm.heap.objects.get(id as usize))
                    .is_some_and(|o| (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::NativeFn)
        });
        if has_exact_native {
            return cands;
        }
    }
    if vm.heap.accessors.len() > 256 || vm.heap.shapes.shapes.len() > 8192 {
        return cands;
    }

    let cached_entries = getter_summary
        .shape_cache
        .entry(atom)
        .or_insert_with(|| {
            let mut proto_getters: Vec<(u32, Value, usize, Vec<u32>)> = Vec::new();
            for (&(poid, a_k), acc) in &vm.heap.accessors {
                if a_k != atom {
                    continue;
                }
                let Some(pobj) = vm.heap.objects.get(poid as usize) else {
                    continue;
                };
                if (pobj.flags & FLAG_GC_FREE) != 0
                    || (pobj.flags & kodra_vm::FLAG_IS_PROTO) == 0
                    || matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
                {
                    continue;
                }
                let Some(gval) = acc.getter else {
                    continue;
                };
                let Some((cidx, closed_uv_ids)) = extract_inlineable_closure(
                    vm,
                    gval,
                    &[],
                    allow_closed_upvalues,
                    inlineable_cache,
                ) else {
                    continue;
                };
                if vm.program.chunks[cidx].code.len() <= 32 {
                    proto_getters.push((poid, gval, cidx, closed_uv_ids));
                    if proto_getters.len() > MAX_INLINE_WAYS {
                        return Vec::new();
                    }
                }
            }
            if proto_getters.is_empty() {
                return Vec::new();
            }
            // Fast O(shapes) direct `sh.proto` match (1 integer compare per shape, memoized per atom!).
            let mut matching_shapes: Vec<(u32, usize, Value, usize, Vec<u32>, bool)> = Vec::new();
            for (sh_idx, sh) in vm.heap.shapes.shapes.iter().enumerate() {
                if sh.has_own_accessor || sh.proto == INVALID_OBJ {
                    continue;
                }
                // Check direct 1-hop `sh.proto` first before walking deeper chains.
                let direct_hit = proto_getters.iter().find(|&&(poid, _, _, _)| sh.proto == poid);
                let resolved = if let Some(&(_, gval, cidx, ref uv_ids)) = direct_hit {
                    if sh.lookup(atom).is_some() {
                        None
                    } else {
                        Some((gval, cidx, uv_ids.clone()))
                    }
                } else if sh.lookup(atom).is_none() {
                    resolve_proto_getter_closure_clean(vm, sh_idx as u32, atom).and_then(|gv| {
                        proto_getters
                            .iter()
                            .find(|&&(_, pgv, _, _)| pgv == gv)
                            .map(|&(_, _, cidx, ref uv_ids)| (gv, cidx, uv_ids.clone()))
                    })
                } else {
                    None
                };
                if let Some((gval, cidx, uv_ids)) = resolved {
                    matching_shapes.push((
                        sh_idx as u32,
                        sh.prop_order.len(),
                        gval,
                        cidx,
                        uv_ids,
                        sh.prop_order.is_empty(),
                    ));
                }
            }
            let has_non_empty = matching_shapes.iter().any(|x| !x.5);
            if has_non_empty {
                matching_shapes.retain(|x| !x.5);
            }
            if matching_shapes.is_empty() || matching_shapes.len() > MAX_INLINE_WAYS {
                return Vec::new();
            }
            matching_shapes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            matching_shapes
                .into_iter()
                .map(|(sh_id, _, gval, cidx, uv_ids, _)| (sh_id, gval, cidx, uv_ids))
                .collect()
        })
        .clone();

    for (rank, (sh_id, gval, cidx, uv_ids)) in cached_entries.into_iter().enumerate() {
        if active_chunks.contains(&cidx) {
            continue;
        }
        push_candidate(
            &mut cands,
            CandidateBranch {
                callee_chunk_idx: cidx,
                recv_shape: Some(sh_id),
                expected_callee_bits: Some(gval.bits()),
                method_atom: Some(atom),
                from_clean_proto: true,
                closed_uv_ids: uv_ids,
                early_exit: None,
                feedback_hits: 32,
                mru_priority: (MAX_INLINE_WAYS - rank) as u8,
            },
        );
    }
    cands
}

/// Top-level `O(N)` caller micro-inlining planner (legacy v0.10 defaults: upvalue-free callees,
/// [`MAX_CALLER_INLINE_BUDGET`] = `240` ops). Preserves 100% compatibility with unmodified
/// `loop_compiler.rs`.
pub fn plan_caller_inlines(
    vm: &Vm,
    caller_chunk_idx: usize,
    base_frame_regs: usize,
) -> CallerInlinePlan {
    plan_caller_inlines_with_config(
        vm,
        caller_chunk_idx,
        base_frame_regs,
        InlinePlanConfig::legacy(),
    )
}

/// v1.0 caller micro-inlining planner unlocking closed-upvalue ESM/closure helpers (`superjson`,
/// `zod`, `acorn`, `marked`, `yaml`, `11_closures`) and `$ZodObjectJIT`'s ~712-op generated
/// callers ([`MAX_CALLER_OPS_V10`] = `800`, [`MAX_CALLER_INLINE_EXPANDED_OPS`] = `320`).
pub fn plan_caller_inlines_v10(
    vm: &Vm,
    caller_chunk_idx: usize,
    base_frame_regs: usize,
) -> CallerInlinePlan {
    plan_caller_inlines_with_config(
        vm,
        caller_chunk_idx,
        base_frame_regs,
        InlinePlanConfig::v10(),
    )
}

/// Configurable caller micro-inlining planner supporting custom caller/expanded op caps and
/// closed-upvalue ESM inlining.
pub fn plan_caller_inlines_with_config(
    vm: &Vm,
    caller_chunk_idx: usize,
    base_frame_regs: usize,
    cfg: InlinePlanConfig,
) -> CallerInlinePlan {
    let mut plan = CallerInlinePlan {
        sites: Vec::new(),
        extra_frame_regs: 0,
        fused_get_prop_pcs: Vec::new(),
        total_inlined_ops: 0,
        snapshot_proto_epoch: vm.proto_epoch,
        snapshot_ic_valid_epoch: vm.ic_valid_epoch,
    };
    let Some(caller_chunk) = vm.program.chunks.get(caller_chunk_idx) else {
        return plan;
    };
    if caller_chunk.code.len() > cfg.max_caller_ops || base_frame_regs >= MAX_TOTAL_FRAME_REGS {
        return plan;
    }

    let caller_closure_oid = if cfg.allow_closed_upvalues {
        resolve_unique_live_closure_oid(vm, caller_chunk_idx, cfg.caller_closure_oid)
    } else {
        None
    };

    let mut remaining_budget = cfg.max_expanded_ops;
    let active = [caller_chunk_idx];
    let mut inlineable_cache: FxHashMap<usize, bool> = FxHashMap::default();
    let mut getter_summary = GetterSummary::build(vm);
    let sites = plan_sites_recursive(
        vm,
        caller_chunk_idx,
        caller_closure_oid,
        None,
        base_frame_regs,
        0,
        &active,
        cfg.allow_closed_upvalues,
        cfg.max_depth2_callee_ops,
        &mut remaining_budget,
        &mut inlineable_cache,
        &mut getter_summary,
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
    plan.total_inlined_ops = cfg.max_expanded_ops - remaining_budget;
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

// ============================================================================
// Block / Inline SROA Planner (`plan_local_sroa`)
// ============================================================================

/// Maximum object-literal property count eligible for local/inline scalar replacement.
pub const MAX_SROA_FIELDS: u8 = 4;

/// Maximum forward CFG span analyzed for one short-lived SROA allocation.
const MAX_SROA_WINDOW_OPS: usize = 96;

/// Origin of a scalar-replaceable short-lived object allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SroaAllocKind {
    /// Direct `Op::NewObjectLiteral` at `alloc_pc` inside the caller chunk.
    LocalLiteral {
        site_idx: u16,
        base_reg: u16,
        field_count: u8,
    },
    /// Monomorphic inlined callee at `alloc_pc` returning a fresh `NewObjectLiteral`.
    InlinedReturnLiteral {
        callee_chunk_idx: usize,
        callee_alloc_pc: usize,
        site_idx: u16,
        field_count: u8,
    },
}

/// A known `GetProp` or `SetProp` on a scalar-replaced virtual object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SroaPropOp {
    pub pc: usize,
    pub is_set: bool,
    /// `PropIc` index in the caller chunk.
    pub ic_idx: u16,
    /// Destination reg (for `GetProp`) or source value reg (for `SetProp`).
    pub val_reg: u16,
    /// Exact field slot (`0..field_count`) inside `obj_sites[site_idx].keys` when chunk metadata
    /// is supplied via [`plan_local_sroa_for_chunk`].
    pub field_slot: Option<u8>,
}

/// Cold error-branch escape point where Wave 2 lazily materializes the scalar-replaced object
/// before returning/escaping (e.g. `if (issues.length) return payload;` in Zod).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SroaColdEscape {
    pub pc: usize,
    pub obj_reg: u16,
}

/// Single-branch inlined call site receiving a scalar-replaced virtual object as `param_idx`
/// where the callee only reads/writes known `literal_keys` on `param_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SroaInlinedCallArg {
    pub call_pc: usize,
    pub param_idx: u16,
    pub callee_chunk_idx: usize,
}

/// One scalar-replaceable short-lived `NewObjectLiteral` (<= 4 fields) candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SroaCandidate {
    /// Bytecode PC of `Op::NewObjectLiteral` (or monomorphic inlined call returning one).
    pub alloc_pc: usize,
    /// Exclusive end PC of the last use/escape of this object.
    pub end_pc: usize,
    /// Destination virtual register receiving the virtual object at `alloc_pc`.
    pub obj_reg: u16,
    pub kind: SroaAllocKind,
    /// Ordered `GetProp`/`SetProp` accesses replaced by direct scalar register moves.
    pub prop_ops: Vec<SroaPropOp>,
    /// Cold branch escape points requiring lazy materialization (empty => 0 heap allocs!).
    pub cold_escapes: Vec<SroaColdEscape>,
    /// Single-branch inlined calls whose parameter `param_idx` receives this virtual object.
    pub inlined_calls: Vec<SroaInlinedCallArg>,
}

/// Complete block/inline scalar-replacement plan produced by [`plan_local_sroa`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SroaPlan {
    pub candidates: Vec<SroaCandidate>,
}

impl SroaPlan {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    #[inline]
    pub fn candidate_at_pc(&self, alloc_pc: usize) -> Option<&SroaCandidate> {
        self.candidates.iter().find(|c| c.alloc_pc == alloc_pc)
    }
}

/// Detect whether `callee_ch` unconditionally returns a fresh `NewObjectLiteral` (`<= 4` fields)
/// along every reachable return instruction, returning `(callee_alloc_pc, site_idx, field_count)`.
fn detect_callee_return_literal(callee_ch: &Chunk) -> Option<(usize, u16, u8)> {
    let code_len = callee_ch.code.len();
    if code_len == 0 {
        return None;
    }
    // Compute reachable PCs from `pc = 0` so trailing unreachable `Op::ReturnUndefined` emitted by
    // the bytecode compiler never causes false rejections.
    let mut reachable = vec![false; code_len];
    let mut work = vec![0usize];
    reachable[0] = true;
    while let Some(pc) = work.pop() {
        let ins = callee_ch.code[pc];
        let mut push = |t: usize| {
            if t < code_len && !reachable[t] {
                reachable[t] = true;
                work.push(t);
            }
        };
        match ins.op {
            Op::Jump => push(ins.get_u32() as usize),
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                push(ins.get_u32() as usize);
                push(pc + 1);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                push(ins.b as usize);
                push(pc + 1);
            }
            Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
            _ => push(pc + 1),
        }
    }

    let mut found: Option<(usize, u16, u8)> = None;
    for (pc, &ins) in callee_ch.code.iter().enumerate() {
        if !reachable[pc] {
            continue;
        }
        if ins.op == Op::Return {
            let ret_reg = ins.a;
            // Walk back within the basic block to locate `NewObjectLiteral` supplying `ret_reg`.
            let mut cur_reg = ret_reg;
            let mut q = pc;
            let mut matched = None;
            while q > 0 {
                q -= 1;
                let prev = callee_ch.code[q];
                if prev.op == Op::NewObjectLiteral
                    && prev.dst == cur_reg
                    && prev.flags >= 1
                    && prev.flags <= MAX_SROA_FIELDS
                {
                    matched = Some((q, prev.a, prev.flags));
                    break;
                }
                if prev.op == Op::Move && prev.dst == cur_reg {
                    cur_reg = prev.a;
                    continue;
                }
                if jump_target(prev).is_some() || instr_writes_reg(prev, cur_reg) {
                    break;
                }
            }
            let m = matched?;
            if let Some(existing) = found {
                if existing.1 != m.1 || existing.2 != m.2 {
                    return None;
                }
            } else {
                found = Some(m);
            }
        } else if ins.op == Op::ReturnUndefined {
            return None;
        }
    }
    found
}

/// Check if an instruction is a conditional jump (opening a cold/hot branch split).
#[inline]
fn is_cond_jump(op: Op) -> bool {
    matches!(
        op,
        Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish
            | Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
    )
}

/// Block/Inline Scalar Replacement of Aggregates (SROA) planner.
///
/// Detects short-lived `NewObjectLiteral(shape, <= 4 fields)` objects (`{ value, issues }` in
/// Zod!) whose uses within a forward CFG region are purely known `GetProp`/`SetProp` and only
/// escape (if at all) on a cold conditional error branch (`if (issues.length) return payload;`),
/// marking them for Wave 2 scalar replacement + cold lazy materialization.
pub fn plan_local_sroa(code: &[Instr], inline_plan: &MicroInlinePlan) -> SroaPlan {
    plan_local_sroa_inner(code, None, None, inline_plan)
}

/// Chunk-aware variant of [`plan_local_sroa`] that additionally:
/// 1. resolves every `GetProp`/`SetProp` `ic_idx` to its exact `field_slot` (`0..field_count`)
///    inside `obj_sites[site_idx].keys` (rejecting any access to absent/prototype properties!);
/// 2. detects monomorphic inlined callees in `inline_plan` returning a fresh `NewObjectLiteral`
///    (e.g., `const r = checkStr(v); if (r.issues.length) return r; out.x = r.value;`).
pub fn plan_local_sroa_for_chunk(
    vm: &Vm,
    chunk: &Chunk,
    inline_plan: &MicroInlinePlan,
) -> SroaPlan {
    plan_local_sroa_inner(&chunk.code, Some(vm), Some(chunk), inline_plan)
}

fn plan_local_sroa_inner(
    code: &[Instr],
    vm_opt: Option<&Vm>,
    chunk_opt: Option<&Chunk>,
    inline_plan: &MicroInlinePlan,
) -> SroaPlan {
    let code_len = code.len();
    let mut candidates = Vec::new();
    if code_len < 2 {
        return SroaPlan { candidates };
    }

    // Collect potential allocation sites:
    // (alloc_pc, obj_reg, SroaAllocKind, optional literal key atoms).
    let mut allocs: Vec<(usize, u16, SroaAllocKind, Option<&[Atom]>)> = Vec::new();
    for (pc, &ins) in code.iter().enumerate() {
        if ins.op == Op::NewObjectLiteral
            && ins.flags >= 1
            && ins.flags <= MAX_SROA_FIELDS
        {
            let keys = chunk_opt
                .and_then(|ch| ch.obj_sites.get(ins.a as usize))
                .map(|s| s.keys.as_slice());
            allocs.push((
                pc,
                ins.dst,
                SroaAllocKind::LocalLiteral {
                    site_idx: ins.a,
                    base_reg: ins.b,
                    field_count: ins.flags,
                },
                keys,
            ));
        } else if matches!(ins.op, Op::Call | Op::CallThis) {
            if let (Some(vm), Some(site)) = (vm_opt, inline_plan.site_at_pc(pc)) {
                if site.branches.len() == 1 {
                    let br = &site.branches[0];
                    if let Some(callee_ch) = vm.program.chunks.get(br.callee_chunk_idx) {
                        if let Some((callee_alloc_pc, site_idx, field_count)) =
                            detect_callee_return_literal(callee_ch)
                        {
                            let keys = callee_ch
                                .obj_sites
                                .get(site_idx as usize)
                                .map(|s| s.keys.as_slice());
                            allocs.push((
                                pc,
                                site.dst,
                                SroaAllocKind::InlinedReturnLiteral {
                                    callee_chunk_idx: br.callee_chunk_idx,
                                    callee_alloc_pc,
                                    site_idx,
                                    field_count,
                                },
                                keys,
                            ));
                        }
                    }
                }
            }
        }
    }

    if allocs.is_empty() {
        return SroaPlan { candidates };
    }

    // Precompute incoming edges to reject objects whose aliases merge with an external path.
    let mut has_handler_pad = vec![false; code_len];
    for &ins in code {
        if ins.op == Op::PushHandler {
            if let Some(ch) = chunk_opt {
                let (c, f) = ch.handler_targets(ins);
                if let Some(pc) = c.map(|x| x as usize) {
                    if pc < code_len {
                        has_handler_pad[pc] = true;
                    }
                }
                if let Some(pc) = f.map(|x| x as usize) {
                    if pc < code_len {
                        has_handler_pad[pc] = true;
                    }
                }
            } else {
                if ins.flags != 0 {
                    return SroaPlan { candidates };
                }
                if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                    has_handler_pad[ins.a as usize] = true;
                }
                if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                    has_handler_pad[ins.b as usize] = true;
                }
            }
        }
    }

    for (alloc_pc, obj_reg, kind, literal_keys) in allocs {
        if let Some(cand) = analyze_single_sroa_alloc(
            code,
            vm_opt,
            chunk_opt,
            inline_plan,
            &has_handler_pad,
            alloc_pc,
            obj_reg,
            kind,
            literal_keys,
        ) {
            candidates.push(cand);
        }
    }

    SroaPlan { candidates }
}

/// Returns `true` iff `callee_ch` never writes `param_idx` and EVERY read of `param_idx` inside
/// `callee_ch` is strictly `Op::GetProp`/`Op::SetProp` on a key in `keys` (zero escapes/aliases).
fn callee_uses_param_only_as_known_props(
    callee_ch: &Chunk,
    param_idx: u16,
    keys: &[Atom],
) -> bool {
    if callee_ch.code.is_empty() || callee_ch.code.len() > MAX_INLINE_CALLEE_OPS_V10 {
        return false;
    }
    let mut saw_use = false;
    for (pc, &ins) in callee_ch.code.iter().enumerate() {
        if matches!(ins.op, Op::PushHandler | Op::PopHandler | Op::EndFinally) {
            return false;
        }
        if let Some(tgt) = jump_target(ins) {
            if tgt <= pc {
                return false;
            }
        }
        if instr_writes_reg(ins, param_idx) {
            return false;
        }
        if !instr_reads_reg(ins, param_idx) {
            continue;
        }
        match ins.op {
            Op::GetProp if ins.a == param_idx && ins.dst != param_idx => {
                let Some(ic) = callee_ch.prop_ics.get(ins.b as usize) else {
                    return false;
                };
                if !keys.contains(&ic.atom) {
                    return false;
                }
                saw_use = true;
            }
            Op::SetProp if ins.dst == param_idx && ins.a != param_idx => {
                let Some(ic) = callee_ch.prop_ics.get(ins.b as usize) else {
                    return false;
                };
                if !keys.contains(&ic.atom) {
                    return false;
                }
                saw_use = true;
            }
            _ => return false,
        }
    }
    saw_use
}

/// Exact forward liveness check: returns `true` iff `reg` is NEVER read along any path starting
/// at `start_pc` (inclusive) before being overwritten.
fn is_reg_dead_at_pc(code: &[Instr], start_pc: usize, reg: u16) -> bool {
    let code_len = code.len();
    if start_pc >= code_len {
        return true;
    }
    let mut visited = vec![false; code_len];
    let mut stack = vec![start_pc];
    visited[start_pc] = true;

    for &ins in code {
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
        let ins = code[pc];
        if instr_reads_reg(ins, reg) {
            return false;
        }
        if instr_writes_reg(ins, reg) {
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

#[allow(clippy::too_many_arguments)]
fn analyze_single_sroa_alloc(
    code: &[Instr],
    vm_opt: Option<&Vm>,
    chunk_opt: Option<&Chunk>,
    inline_plan: &MicroInlinePlan,
    has_handler_pad: &[bool],
    alloc_pc: usize,
    obj_reg: u16,
    kind: SroaAllocKind,
    literal_keys: Option<&[Atom]>,
) -> Option<SroaCandidate> {
    let code_len = code.len();
    let max_pc = (alloc_pc + MAX_SROA_WINDOW_OPS).min(code_len);

    // Compact alias set (at most 4 simultaneous register aliases for a local literal).
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct AliasSet {
        regs: [u16; 4],
        len: u8,
    }
    impl AliasSet {
        fn single(r: u16) -> Self {
            Self {
                regs: [r, u16::MAX, u16::MAX, u16::MAX],
                len: 1,
            }
        }
        fn contains(&self, r: u16) -> bool {
            self.regs[..self.len as usize].contains(&r)
        }
        fn add(&mut self, r: u16) -> bool {
            if self.contains(r) {
                return true;
            }
            if (self.len as usize) >= 4 {
                return false;
            }
            self.regs[self.len as usize] = r;
            self.len += 1;
            true
        }
        fn remove(&mut self, r: u16) {
            let n = self.len as usize;
            for i in 0..n {
                if self.regs[i] == r {
                    for j in i..(n - 1) {
                        self.regs[j] = self.regs[j + 1];
                    }
                    self.regs[n - 1] = u16::MAX;
                    self.len -= 1;
                    return;
                }
            }
        }
        fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    // Compute exact strict-dominance complement: `reachable_without_alloc[p] == true` iff
    // execution can reach `p` from function entry (or any exception handler pad) WITHOUT
    // executing `alloc_pc`. Any PC with `reachable_without_alloc[p] == true` is NOT strictly
    // dominated by `alloc_pc` (e.g. merge points of `prev ?? { v: 0 }` or `loc || { start: {} }`),
    // so live aliases reaching `p` may hold a different runtime object and MUST NOT be scalarized!
    let mut reachable_without_alloc = vec![false; code_len];
    {
        let mut bfs = Vec::with_capacity(64);
        if alloc_pc != 0 {
            reachable_without_alloc[0] = true;
            bfs.push(0usize);
        }
        for (pc, &is_pad) in has_handler_pad.iter().enumerate() {
            if is_pad && pc != alloc_pc && !reachable_without_alloc[pc] {
                reachable_without_alloc[pc] = true;
                bfs.push(pc);
            }
        }
        while let Some(p) = bfs.pop() {
            let ins = code[p];
            let mut push_succ = |nxt: usize| {
                if nxt < code_len && nxt != alloc_pc && !reachable_without_alloc[nxt] {
                    reachable_without_alloc[nxt] = true;
                    bfs.push(nxt);
                }
            };
            match ins.op {
                Op::Jump => push_succ(ins.get_u32() as usize),
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    push_succ(ins.get_u32() as usize);
                    push_succ(p + 1);
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    push_succ(ins.b as usize);
                    push_succ(p + 1);
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => push_succ(p + 1),
            }
        }
    }

    let mut prop_ops: Vec<SroaPropOp> = Vec::new();
    let mut cold_escapes: Vec<SroaColdEscape> = Vec::new();
    let mut inlined_calls: Vec<SroaInlinedCallArg> = Vec::new();
    let mut has_non_escaping_path = false;
    let mut last_pc = alloc_pc + 1;

    // Bounded state-space memoization `(pc, passed_cond, seen_inlined_call, aliases)` (guarantees O(N)).
    let mut visited_states: Vec<(usize, bool, bool, AliasSet)> = Vec::new();
    let mut stack: Vec<(usize, bool, bool, AliasSet)> = Vec::new();
    if alloc_pc + 1 < code_len {
        stack.push((alloc_pc + 1, false, false, AliasSet::single(obj_reg)));
    } else {
        return None;
    }

    let mut steps = 0usize;
    while let Some((pc, passed_cond, mut seen_inlined_call, mut aliases)) = stack.pop() {
        steps += 1;
        if steps > MAX_SROA_WINDOW_OPS * 8 || pc >= max_pc || has_handler_pad[pc] {
            return None;
        }
        if aliases.is_empty() {
            has_non_escaping_path = true;
            continue;
        }
        // Strict dominance check: if `pc` is reachable without executing `alloc_pc`, every active
        // alias MUST be strictly dead at `pc` (never read before overwrite). Otherwise an external
        // path can arrive at `pc` with a different value in the same register -> REJECT!
        if reachable_without_alloc[pc] {
            let all_dead = aliases.regs[..aliases.len as usize]
                .iter()
                .all(|&r| is_reg_dead_at_pc(code, pc, r));
            if !all_dead {
                return None;
            }
            has_non_escaping_path = true;
            continue;
        }
        if visited_states.contains(&(pc, passed_cond, seen_inlined_call, aliases)) {
            continue;
        }
        visited_states.push((pc, passed_cond, seen_inlined_call, aliases));

        let ins = code[pc];
        if matches!(
            ins.op,
            Op::PushHandler | Op::PopHandler | Op::EndFinally | Op::Yield | Op::YieldStar | Op::Await
        ) {
            return None;
        }

        // If a backward jump is reached while aliases are still in scope, allow it ONLY if every
        // alias is strictly DEAD at the loop header `tgt` (loop-local allocation); otherwise reject!
        if let Some(tgt) = jump_target(ins) {
            if tgt <= pc {
                let all_dead_at_hdr = aliases.regs[..aliases.len as usize]
                    .iter()
                    .all(|&r| is_reg_dead_at_pc(code, tgt, r));
                if !all_dead_at_hdr {
                    return None;
                }
                if ins.op == Op::Jump {
                    has_non_escaping_path = true;
                    continue;
                }
                has_non_escaping_path = true;
                if pc + 1 < code_len {
                    stack.push((pc + 1, true, seen_inlined_call, aliases));
                }
                continue;
            }
        }

        let reads_alias = aliases.regs[..aliases.len as usize]
            .iter()
            .copied()
            .find(|&r| instr_reads_reg(ins, r));

        if let Some(used_reg) = reads_alias {
            last_pc = last_pc.max(pc + 1);
            match ins.op {
                Op::Move if ins.a == used_reg => {
                    if ins.dst != ins.a {
                        aliases.remove(ins.dst);
                        if !aliases.add(ins.dst) {
                            return None;
                        }
                    }
                }
                Op::GetProp if ins.a == used_reg => {
                    let field_slot = if let (Some(ch), Some(keys)) = (chunk_opt, literal_keys) {
                        let ic = ch.prop_ics.get(ins.b as usize)?;
                        let pos = keys.iter().position(|&k| k == ic.atom)?;
                        Some(pos as u8)
                    } else {
                        None
                    };
                    let op_rec = SroaPropOp {
                        pc,
                        is_set: false,
                        ic_idx: ins.b,
                        val_reg: ins.dst,
                        field_slot,
                    };
                    if !prop_ops.iter().any(|p| p.pc == pc) {
                        prop_ops.push(op_rec);
                    }
                    aliases.remove(ins.dst);
                }
                Op::SetProp if ins.dst == used_reg && !aliases.contains(ins.a) => {
                    // Soundness: reject caller `SetProp` after an inlined call so cold `miss_lbl`
                    // lazy materialization + sync-back can never diverge from any escaped reference!
                    if seen_inlined_call {
                        return None;
                    }
                    let field_slot = if let (Some(ch), Some(keys)) = (chunk_opt, literal_keys) {
                        let ic = ch.prop_ics.get(ins.b as usize)?;
                        let pos = keys.iter().position(|&k| k == ic.atom)?;
                        Some(pos as u8)
                    } else {
                        None
                    };
                    let op_rec = SroaPropOp {
                        pc,
                        is_set: true,
                        ic_idx: ins.b,
                        val_reg: ins.a,
                        field_slot,
                    };
                    if !prop_ops.iter().any(|p| p.pc == pc) {
                        prop_ops.push(op_rec);
                    }
                }
                Op::Call | Op::CallThis
                    if matches!(kind, SroaAllocKind::LocalLiteral { .. }) =>
                {
                    let (Some(vm), Some(keys), Some(site)) =
                        (vm_opt, literal_keys, inline_plan.site_at_pc(pc))
                    else {
                        return None;
                    };
                    if site.branches.len() != 1 {
                        return None;
                    }
                    let br = &site.branches[0];
                    if br.early_exit.is_some() || !br.nested_inlines.is_empty() {
                        return None;
                    }
                    if aliases.contains(site.fn_reg)
                        || (site.is_method && aliases.contains(site.arg_base))
                    {
                        return None;
                    }
                    let first_arg = if site.is_method {
                        site.arg_base.wrapping_add(1)
                    } else {
                        site.arg_base
                    };
                    let mut matched_param: Option<u16> = None;
                    for k in 0..(site.argc as u16) {
                        let r = first_arg.wrapping_add(k);
                        if aliases.contains(r) {
                            if matched_param.is_some() {
                                return None; // Passed twice as two args -> reject
                            }
                            matched_param = Some(k);
                        }
                    }
                    let param_idx = matched_param?;
                    if param_idx >= br.param_count {
                        return None;
                    }
                    let callee_ch = vm.program.chunks.get(br.callee_chunk_idx)?;
                    if !callee_uses_param_only_as_known_props(callee_ch, param_idx, keys) {
                        return None;
                    }
                    if !inlined_calls.iter().any(|c| c.call_pc == pc) {
                        inlined_calls.push(SroaInlinedCallArg {
                            call_pc: pc,
                            param_idx,
                            callee_chunk_idx: br.callee_chunk_idx,
                        });
                    }
                    aliases.remove(ins.dst);
                    seen_inlined_call = true;
                }
                Op::Return | Op::Throw if ins.a == used_reg => {
                    if !passed_cond {
                        return None;
                    }
                    if !cold_escapes.iter().any(|e| e.pc == pc) {
                        cold_escapes.push(SroaColdEscape {
                            pc,
                            obj_reg: used_reg,
                        });
                    }
                    continue;
                }
                _ => {
                    return None;
                }
            }
        } else {
            for idx in (0..aliases.len as usize).rev() {
                let r = aliases.regs[idx];
                if instr_writes_reg(ins, r) {
                    aliases.remove(r);
                }
            }
        }

        if aliases.is_empty() {
            has_non_escaping_path = true;
            continue;
        }

        let next_cond = passed_cond || is_cond_jump(ins.op);
        match ins.op {
            Op::Jump => {
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len {
                    return None;
                }
                stack.push((tgt, next_cond, seen_inlined_call, aliases));
            }
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                let tgt = ins.get_u32() as usize;
                if tgt >= code_len || pc + 1 >= code_len {
                    return None;
                }
                stack.push((tgt, true, seen_inlined_call, aliases));
                stack.push((pc + 1, true, seen_inlined_call, aliases));
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                let tgt = ins.b as usize;
                if tgt >= code_len || pc + 1 >= code_len {
                    return None;
                }
                stack.push((tgt, true, seen_inlined_call, aliases));
                stack.push((pc + 1, true, seen_inlined_call, aliases));
            }
            Op::Return | Op::ReturnUndefined | Op::Throw => {
                has_non_escaping_path = true;
            }
            _ => {
                if pc + 1 < code_len {
                    stack.push((pc + 1, next_cond, seen_inlined_call, aliases));
                } else {
                    has_non_escaping_path = true;
                }
            }
        }
    }

    if !has_non_escaping_path || (prop_ops.is_empty() && inlined_calls.is_empty()) {
        return None;
    }

    // MUST-alias soundness verification inside the dominated region `[alloc_pc + 1, last_pc)`:
    // Even when `alloc_pc` strictly dominates a use PC `u`, a branch after `alloc_pc` could
    // overwrite the alias register (`let o = { v: 1 }; if (c) o = other; return o.v;`) so `u`
    // would be MAY-alias instead of MUST-alias. Re-walk ALL paths inside the dominated region up
    // to `last_pc` (WITHOUT stopping early when `aliases.is_empty()`) and verify that EVERY path
    // reaching any rewritten PC still has the rewritten register in `aliases`!
    {
        let mut required_checks: Vec<(usize, u16)> = Vec::with_capacity(
            prop_ops.len() + cold_escapes.len() + inlined_calls.len(),
        );
        for p in &prop_ops {
            let obj_r = if p.is_set {
                code[p.pc].dst
            } else {
                code[p.pc].a
            };
            required_checks.push((p.pc, obj_r));
        }
        for e in &cold_escapes {
            required_checks.push((e.pc, e.obj_reg));
        }
        for c in &inlined_calls {
            let Some(site) = inline_plan.site_at_pc(c.call_pc) else {
                return None;
            };
            let first_arg = if site.is_method {
                site.arg_base.wrapping_add(1)
            } else {
                site.arg_base
            };
            required_checks.push((c.call_pc, first_arg.wrapping_add(c.param_idx)));
        }

        let mut must_visited: Vec<(usize, AliasSet)> = Vec::new();
        let mut must_stack: Vec<(usize, AliasSet)> =
            vec![(alloc_pc + 1, AliasSet::single(obj_reg))];
        let mut must_steps = 0usize;
        while let Some((pc, mut aliases)) = must_stack.pop() {
            must_steps += 1;
            if must_steps > MAX_SROA_WINDOW_OPS * 16 {
                return None;
            }
            if pc >= last_pc || pc == alloc_pc || reachable_without_alloc[pc] {
                continue;
            }
            if must_visited.contains(&(pc, aliases)) {
                continue;
            }
            must_visited.push((pc, aliases));

            for &(req_pc, req_reg) in &required_checks {
                if req_pc == pc && !aliases.contains(req_reg) {
                    return None;
                }
            }

            let ins = code[pc];
            if ins.op == Op::Move && aliases.contains(ins.a) {
                if ins.dst != ins.a {
                    aliases.remove(ins.dst);
                    if !aliases.add(ins.dst) {
                        return None;
                    }
                }
            } else if ins.op == Op::GetProp && aliases.contains(ins.a) {
                aliases.remove(ins.dst);
            } else if ins.op == Op::SetProp && aliases.contains(ins.dst) {
                // Receiver remains an alias; written property does not clobber aliases.
            } else if matches!(ins.op, Op::Call | Op::CallThis)
                && inlined_calls.iter().any(|c| c.call_pc == pc)
            {
                aliases.remove(ins.dst);
            } else {
                for idx in (0..aliases.len as usize).rev() {
                    let r = aliases.regs[idx];
                    if instr_writes_reg(ins, r) {
                        aliases.remove(r);
                    }
                }
            }

            match ins.op {
                Op::Jump => {
                    let tgt = ins.get_u32() as usize;
                    if tgt < last_pc && tgt != alloc_pc && !reachable_without_alloc[tgt] {
                        must_stack.push((tgt, aliases));
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let tgt = ins.get_u32() as usize;
                    if tgt < last_pc && tgt != alloc_pc && !reachable_without_alloc[tgt] {
                        must_stack.push((tgt, aliases));
                    }
                    if pc + 1 < last_pc && !reachable_without_alloc[pc + 1] {
                        must_stack.push((pc + 1, aliases));
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let tgt = ins.b as usize;
                    if tgt < last_pc && tgt != alloc_pc && !reachable_without_alloc[tgt] {
                        must_stack.push((tgt, aliases));
                    }
                    if pc + 1 < last_pc && !reachable_without_alloc[pc + 1] {
                        must_stack.push((pc + 1, aliases));
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => {
                    if pc + 1 < last_pc && !reachable_without_alloc[pc + 1] {
                        must_stack.push((pc + 1, aliases));
                    }
                }
            }
        }
    }

    prop_ops.sort_by_key(|p| p.pc);
    cold_escapes.sort_by_key(|e| e.pc);
    inlined_calls.sort_by_key(|c| c.call_pc);

    Some(SroaCandidate {
        alloc_pc,
        end_pc: last_pc,
        obj_reg,
        kind,
        prop_ops,
        cold_escapes,
        inlined_calls,
    })
}

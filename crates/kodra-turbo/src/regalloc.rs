//! Wimmer-Franz Linear Scan Register Allocator for `kodra-turbo`.
//!
//! Allocates SSA values across:
//! - **11 GPRs** (`4` callee-saved `Rbp, R13, R14, R15` + `7` caller-saved `Rax, Rcx, Rdx, Rsi, Rdi, R8, R9`)
//!   leaving `Rbx` (`vm_ptr`), `R12` (`objects_ptr`), `Rsp`, and scratch `R10`/`R11` dedicated.
//! - **14 XMMs** (`Xmm0..Xmm13`), leaving `Xmm14`/`Xmm15` dedicated as scratch.
//!
//! Features:
//! - Hot-first loop-contiguous block linearization (cold/deopt blocks moved after hot loops).
//! - Exact backward SSA liveness including outgoing edge arguments and `DeoptState` snapshots.
//! - Loop-depth-weighted spill heuristics & callee-saved preference for call-crossing GPRs.
//! - Per-call exact live caller-saved register bitmasks (so cold-block calls NEVER force hot
//!   loop XMM/GPR accumulators to spill!).
//! - Conflict-free **Parallel Move Resolver** with cycle breaking via `R11` / `Xmm15`.

use crate::ir::{BlockId, InstId, Op, Repr, TurboFunc, ValueId};
use crate::verify::{block_succs, compute_domtree, dominates};
use kodra_x64::x64::{Reg, Xmm};
use rustc_hash::FxHashMap;

/// Callee-saved allocatable GPRs (survive C-ABI and JS calls with zero save/restore!).
pub const CALLEE_SAVED_GPRS: [Reg; 4] = [Reg::Rbp, Reg::R13, Reg::R14, Reg::R15];

/// Caller-saved allocatable GPRs.
pub const CALLER_SAVED_GPRS: [Reg; 7] = [
    Reg::Rax,
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rsi,
    Reg::Rdi,
    Reg::R8,
    Reg::R9,
];

/// Full pool of 11 allocatable GPRs (callee-saved first for call-crossing, caller-saved first otherwise).
pub const ALL_GPRS: [Reg; 11] = [
    Reg::R8,
    Reg::R9,
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rsi,
    Reg::Rdi,
    Reg::Rax,
    Reg::R13,
    Reg::R14,
    Reg::R15,
    Reg::Rbp,
];

/// Full pool of 14 allocatable XMM registers (`Xmm14`/`Xmm15` reserved as scratch).
pub const ALL_XMMS: [Xmm; 14] = [
    Xmm::Xmm0,
    Xmm::Xmm1,
    Xmm::Xmm2,
    Xmm::Xmm3,
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
    Xmm::Xmm8,
    Xmm::Xmm9,
    Xmm::Xmm10,
    Xmm::Xmm11,
    Xmm::Xmm12,
    Xmm::Xmm13,
];

pub const SCRATCH_GPR0: Reg = Reg::R10;
pub const SCRATCH_GPR1: Reg = Reg::R11;
pub const SCRATCH_XMM0: Xmm = Xmm::Xmm14;
pub const SCRATCH_XMM1: Xmm = Xmm::Xmm15;

/// Physical location assigned to one SSA `ValueId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loc {
    None,
    Gpr(Reg),
    Xmm(Xmm),
    /// 8-byte stack spill slot index `0..num_spill_slots` (for both GPR and XMM values).
    Spill(u16),
}

impl Loc {
    #[inline(always)]
    pub const fn is_reg(self) -> bool {
        matches!(self, Loc::Gpr(_) | Loc::Xmm(_))
    }
}

/// Bitmask of caller-saved physical registers live across a specific instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiveRegMask {
    /// Bit `r as u8` set iff GPR `r` is live across this instruction.
    pub gpr_mask: u16,
    /// Bit `x as u8` set iff XMM `x` is live across this instruction.
    pub xmm_mask: u16,
}

impl LiveRegMask {
    pub const CALLER_SAVED_GPR_BITS: u16 = (1 << (Reg::Rax as u8))
        | (1 << (Reg::Rcx as u8))
        | (1 << (Reg::Rdx as u8))
        | (1 << (Reg::Rsi as u8))
        | (1 << (Reg::Rdi as u8))
        | (1 << (Reg::R8 as u8))
        | (1 << (Reg::R9 as u8));

    #[inline(always)]
    pub fn insert_loc(&mut self, loc: Loc) {
        match loc {
            Loc::Gpr(r) => self.gpr_mask |= 1u16 << (r as u8),
            Loc::Xmm(x) => self.xmm_mask |= 1u16 << (x as u8),
            Loc::None | Loc::Spill(_) => {}
        }
    }

    #[inline(always)]
    pub fn caller_saved_gprs(self) -> u16 {
        self.gpr_mask & Self::CALLER_SAVED_GPR_BITS
    }
}

/// Complete register allocation output consumed by `codegen.rs`.
#[derive(Clone, Debug)]
pub struct RegAllocResult {
    /// Hot-first linearized block order for code emission.
    pub block_order: Vec<BlockId>,
    /// Assigned location per `ValueId`.
    pub locs: Vec<Loc>,
    /// Number of 8-byte spill slots allocated in the stack frame.
    pub num_spill_slots: u16,
    /// Exact live registers across every `InstId` that needs caller-save or fixed-reg protection
    /// (`clobbers_caller_saved()`, `ModI32Checked`, variable shifts).
    pub live_across_inst: FxHashMap<InstId, LiveRegMask>,
    /// Bitmask of callee-saved GPRs (`Rbp`, `R13`, `R14`, `R15`) actually used by this function.
    pub used_callee_saved_mask: u16,
}

#[derive(Clone, Copy, Debug)]
struct LiveInterval {
    val: ValueId,
    start: u32,
    end: u32,
    is_xmm: bool,
    crosses_call: bool,
    loop_weight: u32,
}

/// Compute hot-first loop-contiguous block ordering (placing `is_cold` blocks at the end).
pub fn compute_block_order(func: &TurboFunc) -> Vec<BlockId> {
    let (_, rpo) = compute_domtree(func);
    let mut hot = Vec::with_capacity(rpo.len());
    let mut cold = Vec::new();
    for bb in rpo {
        if func.blocks[bb.idx()].is_cold {
            cold.push(bb);
        } else {
            hot.push(bb);
        }
    }
    hot.extend(cold);
    hot
}

/// Run Linear Scan Register Allocation over `func`.
pub fn allocate_registers(func: &TurboFunc) -> RegAllocResult {
    let block_order = compute_block_order(func);
    let nb = func.blocks.len();
    let nv = func.values.len();
    let (idom, _) = compute_domtree(func);

    // 1. Assign linear positions `[bb_start[bi], bb_end[bi]]` and `inst_pos[iid]`.
    let mut bb_start = vec![0u32; nb];
    let mut bb_end = vec![0u32; nb];
    let mut inst_pos = vec![0u32; func.insts.len()];
    let mut call_positions: Vec<(u32, InstId)> = Vec::new();
    let mut clobber_insts: Vec<(u32, InstId)> = Vec::new();

    let mut cur_pos = 0u32;
    for &bb in &block_order {
        bb_start[bb.idx()] = cur_pos;
        cur_pos += 2; // slot for BlockParams at block entry
        for &iid in &func.blocks[bb.idx()].insts {
            inst_pos[iid.idx()] = cur_pos;
            let op = func.insts[iid.idx()].op;
            if op.clobbers_caller_saved() {
                call_positions.push((cur_pos, iid));
                clobber_insts.push((cur_pos, iid));
            } else if matches!(
                op,
                Op::ModI32Checked { .. }
                    | Op::ShlI32 { .. }
                    | Op::ShrI32 { .. }
                    | Op::UshrI32Checked { .. }
                    | Op::UshrI32ToVal { .. }
                    | Op::ToBool { .. }
                    | Op::TruncToI32 { .. }
                    | Op::GenericNot { .. }
                    | Op::GenericTypeof { .. }
                    | Op::IsTypeof {
                        tag: crate::ir::TypeofTag::Object | crate::ir::TypeofTag::Function,
                        ..
                    }
                    | Op::GenericInstanceof { .. }
                    | Op::GcSafepoint { .. }
                    | Op::LoadUpvalue { .. }
                    | Op::StoreUpvalue { .. }
                    | Op::LoadClosedUpvalue { .. }
                    | Op::LoadCalleeUpvalue { .. }
                    | Op::StoreCalleeUpvalue { .. }
                    | Op::GetLengthGeneric { .. }
                    | Op::LoadLength { .. }
                    | Op::LoadConstStr { .. }
                    | Op::GenericLt { .. }
                    | Op::GenericLte { .. }
                    | Op::GenericGt { .. }
                    | Op::GenericGte { .. }
                    | Op::StrCharCodeAt { .. }
                    | Op::GuardRegExpLastIndexZero { .. }
                    | Op::NewObjectLiteral { .. }
                    | Op::NewObject
                    | Op::NewEmptyArray
                    | Op::EnsureArrayMaterialized { .. }
                    | Op::RequireObjectCoercible { .. }
            ) {
                clobber_insts.push((cur_pos, iid));
            }
            cur_pos += 2;
        }
        bb_end[bb.idx()] = cur_pos;
    }

    // 2. Exact backward SSA liveness (`live_in[bi]`, `live_out[bi]`) using flat `u64` bitsets!
    //    `O(nb * words)` bitwise OR loops with zero per-block `FxHashSet` hashing/cloning.
    let words = (nv + 63) / 64;
    let mut live_in = vec![0u64; nb * words];
    let mut live_out = vec![0u64; nb * words];
    // Precompute per-block param mask to clear `succ`'s BlockParams in O(words) bitwise AND-NOT!
    let mut block_param_mask = vec![0u64; nb * words];
    for bi in 0..nb {
        let base = bi * words;
        for &p in &func.blocks[bi].params {
            let vi = p.idx();
            if vi < nv && func.values[vi].repr != Repr::Void {
                block_param_mask[base + (vi >> 6)] |= 1u64 << (vi & 63);
            }
        }
    }

    let mut cur_buf = vec![0u64; words];
    let mut out_buf = vec![0u64; words];
    if words > 0 {
        let mut changed = true;
        while changed {
            changed = false;
            for &bb in block_order.iter().rev() {
                out_buf.fill(0);
                for succ in block_succs(func, bb) {
                    let sbase = succ.idx() * words;
                    for w in 0..words {
                        // Values live into `succ` EXCEPT `succ`'s own BlockParams.
                        out_buf[w] |= live_in[sbase + w] & !block_param_mask[sbase + w];
                    }
                }
                cur_buf.copy_from_slice(&out_buf);
                for &iid in func.blocks[bb.idx()].insts.iter().rev() {
                    let res = func.insts[iid.idx()].result;
                    if res.is_valid() {
                        let vi = res.idx();
                        cur_buf[vi >> 6] &= !(1u64 << (vi & 63));
                    }
                    func.for_each_use(iid, true, |v| {
                        let vi = v.idx();
                        if vi < nv && func.values[vi].repr != Repr::Void {
                            cur_buf[vi >> 6] |= 1u64 << (vi & 63);
                        }
                    });
                }
                let bbase = bb.idx() * words;
                for w in 0..words {
                    cur_buf[w] |= block_param_mask[bbase + w];
                }
                let mut diff = false;
                for w in 0..words {
                    if cur_buf[w] != live_in[bbase + w] || out_buf[w] != live_out[bbase + w] {
                        live_in[bbase + w] = cur_buf[w];
                        live_out[bbase + w] = out_buf[w];
                        diff = true;
                    }
                }
                if diff {
                    changed = true;
                }
            }
        }
    }

    // 2b. Exact CFG-liveness `crosses_call` bitset: a value crosses a call ONLY if it is
    //     actually live across a `clobbers_caller_saved()` instruction along some CFG path,
    //     never merely because a sibling cold error block containing a call was linearized
    //     between its first and last uses!
    let mut exact_crosses_call = vec![0u64; words];
    if words > 0 && !call_positions.is_empty() {
        for &bb in &block_order {
            let bbase = bb.idx() * words;
            cur_buf.copy_from_slice(&live_out[bbase..bbase + words]);
            for &iid in func.blocks[bb.idx()].insts.iter().rev() {
                let res = func.insts[iid.idx()].result;
                if res.is_valid() {
                    let vi = res.idx();
                    cur_buf[vi >> 6] &= !(1u64 << (vi & 63));
                }
                if func.insts[iid.idx()].op.clobbers_caller_saved() {
                    for w in 0..words {
                        exact_crosses_call[w] |= cur_buf[w];
                    }
                }
                func.for_each_use(iid, true, |v| {
                    let vi = v.idx();
                    if vi < nv && func.values[vi].repr != Repr::Void {
                        cur_buf[vi >> 6] |= 1u64 << (vi & 63);
                    }
                });
            }
        }
    }

    // 3. Build conservative contiguous live intervals `[start, end]` for every non-Void value,
    //    separating real hot-loop & hot-straight-line uses from cold `is_cold`/`DeoptState` liveness!
    let mut iv_start = vec![u32::MAX; nv];
    let mut iv_end = vec![0u32; nv];
    let mut iv_weight = vec![0u32; nv];
    let mut iv_max_use_depth = vec![0u16; nv];
    let mut iv_hot_use_count = vec![0u32; nv];
    let mut iv_hot_depth0_uses = vec![0u32; nv];

    let mut touch = |v: ValueId, pos: u32, weight: u32| {
        let i = v.idx();
        if i < nv && func.values[i].repr != Repr::Void {
            if pos < iv_start[i] {
                iv_start[i] = pos;
            }
            if pos > iv_end[i] {
                iv_end[i] = pos;
            }
            iv_weight[i] = iv_weight[i].saturating_add(weight);
        }
    };

    // Precompute loop span `[loop_start..loop_end]` for backedges so loop-carried values extend
    // across the entire loop range in linear order!
    let mut header_max_end: FxHashMap<BlockId, u32> = FxHashMap::default();
    for &bb in &block_order {
        for succ in block_succs(func, bb) {
            if dominates(&idom, succ, bb) {
                let e = header_max_end.entry(succ).or_insert(0);
                *e = (*e).max(bb_end[bb.idx()]);
            }
        }
    }

    for &bb in &block_order {
        let bstart = bb_start[bb.idx()];
        let bend = bb_end[bb.idx()];
        let depth = func.blocks[bb.idx()].loop_depth;
        let is_cold = func.blocks[bb.idx()].is_cold;
        let w = if is_cold {
            1u32
        } else if depth == 0 {
            8u32
        } else {
            32u32 << (depth.min(4) * 3)
        };

        for &p in &func.blocks[bb.idx()].params {
            touch(p, bstart, w);
            touch(p, bstart + 1, 0);
        }
        let bbase = bb.idx() * words;
        for w_idx in 0..words {
            let mut bits = live_out[bbase + w_idx];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let v = ValueId(((w_idx << 6) + tz) as u32);
                touch(v, bstart, 0);
                touch(v, bend, 0);
            }
        }
        if let Some(&loop_end) = header_max_end.get(&bb) {
            for w_idx in 0..words {
                let mut bits = live_in[bbase + w_idx];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let v = ValueId(((w_idx << 6) + tz) as u32);
                    touch(v, bstart, 0);
                    touch(v, loop_end, 0);
                }
            }
        }
        for &iid in &func.blocks[bb.idx()].insts {
            let pos = inst_pos[iid.idx()];
            let res = func.insts[iid.idx()].result;
            if res.is_valid() {
                touch(res, pos, w);
                touch(res, pos + 1, 0);
            }
            // Normal operand uses get full loop weight (and record max hot-use depth!).
            func.for_each_use(iid, false, |v| {
                touch(v, pos, w);
                let vi = v.idx();
                if vi < nv && !is_cold {
                    if depth > iv_max_use_depth[vi] {
                        iv_max_use_depth[vi] = depth;
                    }
                    if depth > 0 {
                        iv_hot_use_count[vi] = iv_hot_use_count[vi].saturating_add(1);
                    } else {
                        iv_hot_depth0_uses[vi] = iv_hot_depth0_uses[vi].saturating_add(1);
                    }
                }
            });
            // Deopt snapshot uses: extend end to `pos + 1` so `res` NEVER clobbers a deopt-live
            // operand before a guard/overflow check fires, with weight=0 so cold deopt vars
            // (like `LoadThis`/`LoadArg` or boxed refs after `GuardObjPtr`) NEVER steal GPRs!
            let did = func.insts[iid.idx()].op.deopt_id();
            if did.is_some() {
                let d = &func.deopts[did.idx()];
                if d.this_val.is_valid() {
                    touch(d.this_val, pos + 1, 0);
                }
                for &(_, v) in &d.vregs {
                    if v.is_valid() {
                        touch(v, pos + 1, 0);
                    }
                }
                for obj in func.deopt_mat_plan(did) {
                    match &obj.kind {
                        crate::ir::VirtualDeoptKind::PlainObject => {}
                        crate::ir::VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                            for fv in fields {
                                if let crate::ir::DeoptMatVal::Ssa(v) = *fv {
                                    if v.is_valid() {
                                        touch(v, pos + 1, 0);
                                    }
                                }
                            }
                        }
                        crate::ir::VirtualDeoptKind::DenseArray { elems } => {
                            for ev in elems {
                                if let crate::ir::DeoptMatVal::Ssa(v) = *ev {
                                    if v.is_valid() {
                                        touch(v, pos + 1, 0);
                                    }
                                }
                            }
                        }
                        crate::ir::VirtualDeoptKind::LazyEmptyArray { src } => {
                            if let crate::ir::DeoptMatVal::Ssa(v) = *src {
                                if v.is_valid() {
                                    touch(v, pos + 1, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Separate GPR and XMM intervals & detect `crosses_call`.
    let mut gpr_intervals = Vec::new();
    let mut xmm_intervals = Vec::new();
    for vi in 0..nv {
        let repr = func.values[vi].repr;
        if repr == Repr::Void || iv_start[vi] == u32::MAX {
            continue;
        }
        let s = iv_start[vi];
        let e = iv_end[vi].max(s + 1);
        let crosses_call = words > 0
            && (exact_crosses_call[vi >> 6] & (1u64 << (vi & 63))) != 0;
        let def_op = if func.values[vi].def_inst != InstId::INVALID {
            Some(func.insts[func.values[vi].def_inst.idx()].op)
        } else {
            None
        };
        let def_depth = func.blocks[func.values[vi].def_block.idx()].loop_depth;
        let is_const = matches!(
            def_op,
            Some(Op::ConstI32(_) | Op::ConstF64(_) | Op::ConstBool(_) | Op::ConstTagged(_))
        );
        let is_const_str = matches!(def_op, Some(Op::LoadConstStr { .. }));
        let is_cheap_single_use_inv = iv_hot_use_count[vi] <= 1
            && matches!(
                def_op,
                Some(
                    Op::LoadThis
                        | Op::LoadArg { .. }
                        | Op::NewObjectLiteral { .. }
                        | Op::NewObject
                        | Op::NewEmptyArray
                        | Op::NewArray { .. }
                )
            );
        // Priority hierarchy (highest stays in register, lowest spills first):
        // - Loop-carried `BlockParam`s (`depth >= 1`): `6×`
        // - Hoisted/loop-invariant hot values (`GuardObjPtr`, `LoadArrayLen`, multi-use locals): `4×`
        // - Ordinary hot-loop body values (`def + uses`): `iv_weight` (`>= 16` at depth 1)
        // - Single-use `depth=0` entries (`LoadThis`, `LoadArg`, `out` literal): `base_w` (`~9`),
        //   so they NEVER pin all GPRs and starve short-lived inner-loop temps into 30+ spills!
        // - `LoadConstStr` / constants / cold deopt-only values: `1..2` (evicted FIRST!)
        let base_w = iv_weight[vi].max(1);
        let loop_weight = if is_const {
            1
        } else if is_const_str && iv_hot_use_count[vi] <= 2 {
            2
        } else if iv_max_use_depth[vi] == 0
            && (def_depth == 0 || matches!(def_op, Some(Op::LoadThis | Op::LoadArg { .. })))
        {
            if iv_hot_depth0_uses[vi] == 0 {
                1
            } else {
                // Length-normalized spill density for hot `depth == 0` intervals: short-lived
                // temps (e.g. `IsTypeof`, `LoadOwnInline` -> `Branch`, span 2..8) NEVER get
                // spilled in favor of 500-insn-long low-density intervals, while loop variables
                // (`depth >= 1`, `base_w >= 256`, `6×` = `>= 1536`) still strictly win!
                let span = (e - s).max(1);
                ((iv_hot_depth0_uses[vi].saturating_mul(256)) / span).clamp(2, 240)
            }
        } else if func.values[vi].param_index != u16::MAX && def_depth > 0 {
            base_w.saturating_mul(6)
        } else if iv_max_use_depth[vi] > def_depth && iv_hot_use_count[vi] > 0 {
            if is_cheap_single_use_inv {
                base_w
            } else {
                base_w.saturating_mul(4)
            }
        } else if func.values[vi].param_index != u16::MAX {
            base_w.saturating_mul(3)
        } else if iv_hot_use_count[vi] == 0 && def_depth > 0 && (e - s) > 8 {
            // Value defined inside a loop whose ONLY long-tail uses are cold `DeoptState`s
            // (e.g. `v102 = LoadArrayElem` kept alive after `GuardObjPtr` solely for deopt!):
            // spill it before ever spilling loop counters, `events`, or `events.length`!
            2
        } else {
            base_w
        };
        let iv = LiveInterval {
            val: ValueId(vi as u32),
            start: s,
            end: e,
            is_xmm: repr.is_xmm(),
            crosses_call,
            loop_weight,
        };
        if iv.is_xmm {
            xmm_intervals.push(iv);
        } else {
            gpr_intervals.push(iv);
        }
    }

    let mut locs = vec![Loc::None; nv];
    let mut next_spill = 0u16;
    let mut used_callee_saved_mask = 0u16;

    // 5. Linear Scan for GPRs (11 physical registers: prefer callee-saved for call-crossing!).
    gpr_intervals.sort_by_key(|iv| (iv.start, iv.end, iv.val.0));
    {
        let mut active: Vec<(LiveInterval, Reg)> = Vec::with_capacity(ALL_GPRS.len());
        let mut free_callee: Vec<Reg> = CALLEE_SAVED_GPRS.iter().copied().rev().collect();
        let mut free_caller: Vec<Reg> = CALLER_SAVED_GPRS.iter().copied().rev().collect();

        for iv in gpr_intervals {
            // Expire finished intervals.
            let mut i = 0;
            while i < active.len() {
                if active[i].0.end <= iv.start {
                    let (_, reg) = active.swap_remove(i);
                    if CALLEE_SAVED_GPRS.contains(&reg) {
                        free_callee.push(reg);
                    } else {
                        free_caller.push(reg);
                    }
                } else {
                    i += 1;
                }
            }

            let chosen = if iv.crosses_call {
                free_callee.pop().or_else(|| free_caller.pop())
            } else {
                free_caller.pop().or_else(|| free_callee.pop())
            };

            if let Some(reg) = chosen {
                locs[iv.val.idx()] = Loc::Gpr(reg);
                if CALLEE_SAVED_GPRS.contains(&reg) {
                    used_callee_saved_mask |= 1u16 << (reg as u8);
                }
                active.push((iv, reg));
            } else {
                // Spill heuristic: evict the active interval with the STRICTLY lowest `loop_weight`
                // (breaking ties by furthest `end`), NEVER evicting a higher-weight loop variable
                // for a lower-weight short temporary!
                let mut spill_idx = None;
                let mut worst_w = iv.loop_weight;
                let mut worst_end = iv.end;
                for (ai, (aiv, _)) in active.iter().enumerate() {
                    if aiv.loop_weight < worst_w
                        || (aiv.loop_weight == worst_w && aiv.end > worst_end)
                    {
                        worst_w = aiv.loop_weight;
                        worst_end = aiv.end;
                        spill_idx = Some(ai);
                    }
                }
                if let Some(si) = spill_idx {
                    let (victim, reg) = active.swap_remove(si);
                    locs[victim.val.idx()] = Loc::Spill(u16::MAX);
                    locs[iv.val.idx()] = Loc::Gpr(reg);
                    if CALLEE_SAVED_GPRS.contains(&reg) {
                        used_callee_saved_mask |= 1u16 << (reg as u8);
                    }
                    active.push((iv, reg));
                } else {
                    locs[iv.val.idx()] = Loc::Spill(u16::MAX);
                }
            }
        }
    }

    // 6. Linear Scan for XMMs (14 physical registers: Xmm0..Xmm13!).
    xmm_intervals.sort_by_key(|iv| (iv.start, iv.end, iv.val.0));
    {
        let mut active: Vec<(LiveInterval, Xmm)> = Vec::with_capacity(ALL_XMMS.len());
        let mut free_xmm: Vec<Xmm> = ALL_XMMS.iter().copied().rev().collect();

        for iv in xmm_intervals {
            let mut i = 0;
            while i < active.len() {
                if active[i].0.end <= iv.start {
                    let (_, reg) = active.swap_remove(i);
                    free_xmm.push(reg);
                } else {
                    i += 1;
                }
            }

            if let Some(reg) = free_xmm.pop() {
                locs[iv.val.idx()] = Loc::Xmm(reg);
                active.push((iv, reg));
            } else {
                let mut spill_idx = None;
                let mut worst_w = iv.loop_weight;
                let mut worst_end = iv.end;
                for (ai, (aiv, _)) in active.iter().enumerate() {
                    if aiv.loop_weight < worst_w
                        || (aiv.loop_weight == worst_w && aiv.end > worst_end)
                    {
                        worst_w = aiv.loop_weight;
                        worst_end = aiv.end;
                        spill_idx = Some(ai);
                    }
                }
                if let Some(si) = spill_idx {
                    let (victim, reg) = active.swap_remove(si);
                    locs[victim.val.idx()] = Loc::Spill(u16::MAX);
                    locs[iv.val.idx()] = Loc::Xmm(reg);
                    active.push((iv, reg));
                } else {
                    locs[iv.val.idx()] = Loc::Spill(u16::MAX);
                }
            }
        }
    }

    // 6b. Post-scan expired spill-slot recycling across ALL spilled GPR + XMM intervals!
    //     Sorting by `(start, end, vi)` after victim evictions guarantees zero interval overlap
    //     (strict `a_end < s` prevents sharing even at the same instruction boundary), cutting
    //     large-function frames by 5-10x (e.g. 344 slots -> ~25 slots) for L1 D-cache density!
    {
        let mut spilled: Vec<(u32, u32, usize)> = Vec::new();
        for vi in 0..nv {
            if matches!(locs[vi], Loc::Spill(_)) {
                let s = iv_start[vi];
                let e = iv_end[vi].max(s + 1);
                spilled.push((s, e, vi));
            }
        }
        spilled.sort_unstable_by_key(|&(s, e, vi)| (s, e, vi));
        let mut active_spills: Vec<(u32, u16)> = Vec::new();
        let mut free_spills: Vec<u16> = Vec::new();
        for (s, e, vi) in spilled {
            let mut i = 0;
            while i < active_spills.len() {
                if active_spills[i].0 < s {
                    let (_, slot) = active_spills.swap_remove(i);
                    free_spills.push(slot);
                } else {
                    i += 1;
                }
            }
            let slot = if let Some(recycled) = free_spills.pop() {
                recycled
            } else {
                let sl = next_spill;
                next_spill += 1;
                sl
            };
            locs[vi] = Loc::Spill(slot);
            active_spills.push((e, slot));
        }
    }

    // 7. Compute exact live physical registers across every call / fixed-reg instruction.
    let mut live_across_inst: FxHashMap<InstId, LiveRegMask> = FxHashMap::default();
    for &(cpos, iid) in &clobber_insts {
        let res = func.insts[iid.idx()].result;
        let mut mask = LiveRegMask::default();
        for vi in 0..nv {
            let v = ValueId(vi as u32);
            if v == res || iv_start[vi] == u32::MAX {
                continue;
            }
            // Value is live STRICTLY across `cpos` (defined before, used after!).
            if iv_start[vi] < cpos && iv_end[vi] > cpos {
                mask.insert_loc(locs[vi]);
            }
        }
        live_across_inst.insert(iid, mask);
    }

    RegAllocResult {
        block_order,
        locs,
        num_spill_slots: next_spill,
        live_across_inst,
        used_callee_saved_mask,
    }
}

/// One sequentialized move produced by [`resolve_parallel_moves`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqMove {
    /// Copy `src -> dst` (GPR or XMM depending on `is_xmm`).
    Copy { src: Loc, dst: Loc, is_xmm: bool },
    /// Save `src` into scratch register (`SCRATCH_GPR1` or `SCRATCH_XMM1`).
    SaveScratch { src: Loc, is_xmm: bool },
    /// Copy from scratch register (`SCRATCH_GPR1` or `SCRATCH_XMM1`) into `dst`.
    FromScratch { dst: Loc, is_xmm: bool },
}

/// Sequentialize a set of simultaneous parallel moves `(src, dst, is_xmm)` into an ordered list
/// of non-clobbering sequential moves using `SCRATCH_GPR1` / `SCRATCH_XMM1` to break cycles!
///
/// Precondition: all `dst` locations are distinct.
pub fn resolve_parallel_moves(moves: &[(Loc, Loc, bool)]) -> Vec<SeqMove> {
    let mut pending: Vec<(Loc, Loc, bool)> = moves
        .iter()
        .copied()
        .filter(|&(src, dst, _)| src != dst && src != Loc::None && dst != Loc::None)
        .collect();
    let mut out = Vec::with_capacity(pending.len() + 2);

    while !pending.is_empty() {
        // Find a move whose `dst` is NOT read as `src` by any remaining pending move.
        let mut ready_idx = None;
        for i in 0..pending.len() {
            let d = pending[i].1;
            let dst_is_source = pending.iter().any(|&(s, _, _)| s == d);
            if !dst_is_source {
                ready_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = ready_idx {
            let (src, dst, is_xmm) = pending.swap_remove(idx);
            out.push(SeqMove::Copy { src, dst, is_xmm });
        } else {
            // Pure cycle remains! Break cycle at `pending[0]` using scratch register!
            let (src0, dst0, is_xmm0) = pending[0];
            out.push(SeqMove::SaveScratch {
                src: dst0,
                is_xmm: is_xmm0,
            });
            // Now `dst0`'s old value lives in scratch: emit `src0 -> dst0`, remove `pending[0]`,
            // and rewrite any pending move reading `src == dst0` to finish via scratch!
            pending.remove(0);
            out.push(SeqMove::Copy {
                src: src0,
                dst: dst0,
                is_xmm: is_xmm0,
            });
            // Find the single pending move whose `src == dst0` (closing the cycle) and mark its dst.
            let mut cycle_chain_dst = None;
            let mut cur_free_dst = src0;
            // Drain the chain backwards until we reach the move reading `dst0`.
            loop {
                if let Some(pos) = pending.iter().position(|&(_, d, _)| d == cur_free_dst) {
                    let (s, d, xm) = pending.remove(pos);
                    if s == dst0 {
                        cycle_chain_dst = Some((d, xm));
                        break;
                    }
                    out.push(SeqMove::Copy {
                        src: s,
                        dst: d,
                        is_xmm: xm,
                    });
                    cur_free_dst = s;
                } else {
                    break;
                }
            }
            if let Some((d, xm)) = cycle_chain_dst {
                out.push(SeqMove::FromScratch { dst: d, is_xmm: xm });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simulate_moves(init: &[(Loc, u64)], moves: &[(Loc, Loc, bool)]) -> FxHashMap<Loc, u64> {
        let seq = resolve_parallel_moves(moves);
        let mut state: FxHashMap<Loc, u64> = init.iter().copied().collect();
        let mut scratch_gpr = 0u64;
        let mut scratch_xmm = 0u64;
        for m in seq {
            match m {
                SeqMove::Copy { src, dst, .. } => {
                    let v = state[&src];
                    state.insert(dst, v);
                }
                SeqMove::SaveScratch { src, is_xmm } => {
                    let v = state[&src];
                    if is_xmm {
                        scratch_xmm = v;
                    } else {
                        scratch_gpr = v;
                    }
                }
                SeqMove::FromScratch { dst, is_xmm } => {
                    state.insert(dst, if is_xmm { scratch_xmm } else { scratch_gpr });
                }
            }
        }
        state
    }

    #[test]
    fn parallel_move_resolver_handles_swaps_3cycles_and_chains() {
        let r8 = Loc::Gpr(Reg::R8);
        let r9 = Loc::Gpr(Reg::R9);
        let rcx = Loc::Gpr(Reg::Rcx);
        let sp0 = Loc::Spill(0);
        let sp1 = Loc::Spill(1);

        // 2-cycle swap + chain + spill-to-spill swap!
        let init = [(r8, 10), (r9, 20), (rcx, 30), (sp0, 40), (sp1, 50)];
        let moves = [
            (r8, r9, false),
            (r9, rcx, false),
            (rcx, r8, false),
            (sp0, sp1, false),
            (sp1, sp0, false),
        ];
        let res = simulate_moves(&init, &moves);
        assert_eq!(res[&r9], 10);
        assert_eq!(res[&rcx], 20);
        assert_eq!(res[&r8], 30);
        assert_eq!(res[&sp1], 40);
        assert_eq!(res[&sp0], 50);
    }
}

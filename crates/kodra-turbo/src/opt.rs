//! Whole-Function CFG-SSA Optimization Pipeline for `kodra-turbo`.
//!
//! Passes executed in fixed order (all O(N) / near-linear, zero Sea-of-Nodes scheduling bugs):
//! 1. **Trivial BlockParam Elimination & Unreachable Block Pruning** (`simplify_block_params`)
//! 2. **Natural Loop Detection & Loop-Depth Annotation** (`compute_loops`)
//! 3. **Speculative Loop-Param Unboxing** (`unbox_block_params`): promotes `Tagged` loop
//!    accumulators/counters directly to native `Int32` (GPR) or `Float64` (XMM), eliminating
//!    NaN-boxing inside hot loops!
//! 4. **Dominator-Tree GVN + Global Guard/Shape Elimination + Box/Unbox Folding + Load-Store
//!    Forwarding** (`gvn_and_guards`)
//! 5. **Loop-Invariant Code Motion (LICM)** (`licm`)
//! 6. **Dead Code Elimination (DCE)** (`dce`)

use crate::ir::{
    BlockId, DeoptId, FloatCc, InstId, IntCc, NumPred, Op, Repr, SideEffect, TurboFunc, ValueId,
    ValueRange, ValueType,
};
use crate::verify::{block_succs, compute_domtree, dominates, DomTree};
use rustc_hash::{FxHashMap, FxHashSet};

/// Run the full Tier-3 whole-function optimization pipeline on `func`.
pub fn optimize(func: &mut TurboFunc) {
    func.rebuild_preds();
    simplify_block_params(func);
    merge_linear_blocks(func);
    compute_loops(func);
    // Iterative unboxing + PEA + constant folding + CFG simplification + numeric/array
    // specialization + GVN fixed-point (up to 6 rounds).
    // Running `simplify_block_params_changed` + `merge_linear_blocks` INSIDE the loop ensures
    // pruned branches & diamond-threaded blocks immediately collapse trivial `BlockParam`s so
    // `fold_constants` and `pea::run_pea` cascade cleanly on the very next round!
    for _round in 0..6 {
        gvn_and_guards(func);
        let pea_stats = crate::pea::run_pea(func);
        let pea_changed = pea_stats.eliminated_allocs > 0
            || pea_stats.sunk_allocs > 0
            || pea_stats.forwarded_loads > 0
            || pea_stats.eliminated_ops > 0;
        let folded = crate::fold::fold_constants(func);
        let cfg_simplified = simplify_block_params_changed(func);
        let fused_sw = fuse_adjacent_shape_switches(func);
        if cfg_simplified || folded || pea_changed || fused_sw {
            merge_linear_blocks(func);
            compute_loops(func);
        }
        let unboxed = unbox_block_params(func);
        unwrap_deopt_boxes(func);
        if unboxed {
            dce(func);
        }
        let threaded = thread_const_branch_headers(func);
        if threaded {
            simplify_block_params_changed(func);
            merge_linear_blocks(func);
            compute_loops(func);
        }
        gvn_and_guards(func);
        let spec = specialize_generic_ops(func);
        if !unboxed && !threaded && !spec && !pea_changed && !folded && !cfg_simplified && !fused_sw {
            break;
        }
    }
    unwrap_deopt_boxes(func);
    gvn_and_guards(func);
    if fuse_adjacent_shape_switches(func) {
        simplify_block_params(func);
        merge_linear_blocks(func);
        gvn_and_guards(func);
    }
    crate::pea::run_pea(func);
    if crate::fold::fold_constants(func) || simplify_block_params_changed(func) {
        merge_linear_blocks(func);
        crate::fold::fold_constants(func);
        crate::pea::run_pea(func);
        simplify_block_params_changed(func);
        merge_linear_blocks(func);
    }
    if crate::pea::run_lazy_empty_array(func) > 0 {
        compute_loops(func);
        remove_non_loop_safepoints(func);
        gvn_and_guards(func);
        crate::fold::fold_constants(func);
        simplify_block_params_changed(func);
        merge_linear_blocks(func);
        for _ in 0..4 {
            let unb = unbox_block_params(func);
            let fld = crate::fold::fold_constants(func);
            dce(func);
            let th = thread_const_branch_headers(func);
            let simp = simplify_block_params_changed(func);
            if th || unb || fld || simp {
                merge_linear_blocks(func);
                compute_loops(func);
                remove_non_loop_safepoints(func);
                gvn_and_guards(func);
            } else {
                break;
            }
        }
        crate::pea::run_pea(func);
        simplify_block_params_changed(func);
        merge_linear_blocks(func);
    }
    compute_loops(func);
    remove_non_loop_safepoints(func);
    licm(func);
    // Second GVN + Sink exit-only boxes + strip un-specialized GetElemGeneric deopt snapshots + DCE!
    gvn_and_guards(func);
    unwrap_deopt_boxes(func);
    sink_loop_exit_boxes(func);
    // Any `GetElemGeneric` that survived `specialize_generic_ops` (e.g. string-indexed `obj[k]`)
    // executes via the shared stub and never deopts; drop its unused `DeoptId` so DCE & regalloc
    // do not keep dead deopt snapshot values alive!
    for inst in &mut func.insts {
        if let Op::GetElemGeneric { deopt, .. } = &mut inst.op {
            *deopt = DeoptId::NONE;
        }
    }
    dce(func);
    func.rebuild_preds();
    compute_loops(func);
    remove_non_loop_safepoints(func);
    mark_cold_blocks(func);
}

/// Drop orphaned `Op::GcSafepoint` instructions in blocks outside any loop (`loop_depth == 0`),
/// e.g. after inlined loop simplification/unrolling (eliminates dead interrupt/GC polls & deopt
/// live-range extensions on straight-line hot paths!).
fn remove_non_loop_safepoints(func: &mut TurboFunc) {
    for bb in &mut func.blocks {
        if bb.loop_depth == 0 {
            bb.insts
                .retain(|&iid| !matches!(func.insts[iid.idx()].op, Op::GcSafepoint { .. }));
        }
    }
}

/// Zero-duplication CFG jump-threading through tiny pure constant-evaluable merge headers
/// (e.g. `Q` lazy-empty-array length checks `0 < LoadLazyArrayLen(EMPTY)` -> `false` and
/// unboxed `Bool` diamond branches `Branch(ConstBool(false))`)!
fn thread_const_branch_headers(func: &mut TurboFunc) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum AbsVal {
        I32(i32),
        Bool(bool),
        Tagged(u64),
    }

    #[derive(Clone, Copy)]
    enum EdgeSlot {
        Jump,
        BranchThen,
        BranchElse,
    }

    let mut any_changed = false;
    for _pass in 0..8 {
        func.rebuild_preds();
        let dom = DomTree::compute(func);
        let nb = func.blocks.len();
        if nb <= 2 {
            break;
        }
        let mut reachable = vec![false; nb];
        for &bb in &dom.rpo {
            reachable[bb.idx()] = true;
        }

        let mut pass_changed = false;
        let mut touched_blocks = vec![false; nb];
        let mut dead_j_bbs = vec![false; nb];

        for &j_bb in &dom.rpo {
            if j_bb == BlockId::ENTRY || touched_blocks[j_bb.idx()] {
                continue;
            }
            let b = &func.blocks[j_bb.idx()];
            if b.preds.len() < 2 || b.params.is_empty() || b.insts.is_empty() || b.insts.len() > 6 {
                continue;
            }
            let Some(&term_iid) = b.insts.last() else {
                continue;
            };
            let Op::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = func.insts[term_iid.idx()].op
            else {
                continue;
            };
            if then_bb == j_bb || else_bb == j_bb || then_bb == else_bb {
                continue;
            }
            // Only allow pure tiny checks inside `j_bb` (plus `GcSafepoint` on loop headers,
            // which is skipped ONLY on non-backedge 0-iteration entry bypasses!).
            let mut has_safepoint = false;
            let body_ok = b.insts[..b.insts.len() - 1].iter().all(|&iid| {
                match func.insts[iid.idx()].op {
                    Op::ConstI32(_)
                    | Op::ConstBool(_)
                    | Op::ConstTagged(_)
                    | Op::LoadLazyArrayLen { .. }
                    | Op::LoadLazyArrayLenVal { .. }
                    | Op::BoxI32 { .. }
                    | Op::CmpI32 { .. }
                    | Op::ToBool { .. } => true,
                    Op::GcSafepoint { .. } => {
                        has_safepoint = true;
                        true
                    }
                    _ => false,
                }
            });
            if !body_ok {
                continue;
            }

            let j_params: Vec<ValueId> = b.params.clone();
            let j_defs: FxHashSet<ValueId> = b.insts[..b.insts.len() - 1]
                .iter()
                .filter_map(|&iid| {
                    let r = func.insts[iid.idx()].result;
                    r.is_valid().then_some(r)
                })
                .collect();
            let then_arg_list: Vec<ValueId> = func.value_list(then_args).to_vec();
            let else_arg_list: Vec<ValueId> = func.value_list(else_args).to_vec();
            if then_arg_list.iter().any(|v| j_defs.contains(v))
                || else_arg_list.iter().any(|v| j_defs.contains(v))
            {
                continue;
            }

            let eval_edge_env = |func: &TurboFunc,
                                 edge_args: &[ValueId],
                                 branch_fact: Option<(ValueId, bool)>|
             -> Option<(bool, FxHashMap<ValueId, AbsVal>)> {
                let mut env: FxHashMap<ValueId, AbsVal> = FxHashMap::default();
                for (&p, &a) in j_params.iter().zip(edge_args.iter()) {
                    if let Some((bc, bdir)) = branch_fact {
                        if a == bc {
                            env.insert(p, AbsVal::Bool(bdir));
                            continue;
                        }
                        if matches!(def_op(func, a), Some(Op::BoxBool { val }) if val == bc) {
                            env.insert(
                                p,
                                AbsVal::Tagged(kodra_vm::Value::from_bool(bdir).bits()),
                            );
                            continue;
                        }
                    }
                    match def_op(func, a) {
                        Some(Op::ConstI32(c)) => {
                            env.insert(p, AbsVal::I32(c));
                        }
                        Some(Op::ConstBool(bv)) => {
                            env.insert(p, AbsVal::Bool(bv));
                        }
                        Some(Op::ConstTagged(bits)) => {
                            env.insert(p, AbsVal::Tagged(bits));
                        }
                        _ => {}
                    }
                }
                    let lookup = |env: &FxHashMap<ValueId, AbsVal>, v: ValueId| -> Option<AbsVal> {
                        if let Some(&av) = env.get(&v) {
                            return Some(av);
                        }
                        match def_op(func, v) {
                            Some(Op::ConstI32(c)) => Some(AbsVal::I32(c)),
                            Some(Op::ConstBool(bv)) => Some(AbsVal::Bool(bv)),
                            Some(Op::ConstTagged(bits)) => Some(AbsVal::Tagged(bits)),
                            _ => None,
                        }
                    };
                    let insts = &func.blocks[j_bb.idx()].insts;
                    for &iid in &insts[..insts.len() - 1] {
                        let inst = func.insts[iid.idx()];
                        let res = inst.result;
                        match inst.op {
                            Op::ConstI32(c) => {
                                env.insert(res, AbsVal::I32(c));
                            }
                            Op::ConstBool(bv) => {
                                env.insert(res, AbsVal::Bool(bv));
                            }
                            Op::ConstTagged(bits) => {
                                env.insert(res, AbsVal::Tagged(bits));
                            }
                            Op::LoadLazyArrayLen { val, .. } => {
                                if matches!(
                                    lookup(&env, val),
                                    Some(AbsVal::Tagged(bits)) if bits == kodra_vm::Value::EMPTY.bits()
                                ) {
                                    env.insert(res, AbsVal::I32(0));
                                }
                            }
                            Op::LoadLazyArrayLenVal { val } => {
                                if matches!(
                                    lookup(&env, val),
                                    Some(AbsVal::Tagged(bits)) if bits == kodra_vm::Value::EMPTY.bits()
                                ) {
                                    env.insert(
                                        res,
                                        AbsVal::Tagged(kodra_vm::Value::from_int(0).bits()),
                                    );
                                }
                            }
                            Op::BoxI32 { val } => {
                                if let Some(AbsVal::I32(c)) = lookup(&env, val) {
                                    env.insert(res, AbsVal::Tagged(kodra_vm::Value::from_int(c).bits()));
                                }
                            }
                            Op::CmpI32 { cc, a, b } => {
                                if let (Some(AbsVal::I32(x)), Some(AbsVal::I32(y))) =
                                    (lookup(&env, a), lookup(&env, b))
                                {
                                    let r = match cc {
                                        IntCc::Eq => x == y,
                                        IntCc::Ne => x != y,
                                        IntCc::Lt => x < y,
                                        IntCc::Le => x <= y,
                                        IntCc::Gt => x > y,
                                        IntCc::Ge => x >= y,
                                        IntCc::Ult => (x as u32) < (y as u32),
                                        IntCc::Ule => (x as u32) <= (y as u32),
                                        IntCc::Ugt => (x as u32) > (y as u32),
                                        IntCc::Uge => (x as u32) >= (y as u32),
                                    };
                                    env.insert(res, AbsVal::Bool(r));
                                }
                            }
                            Op::ToBool { val } => match lookup(&env, val) {
                                Some(AbsVal::Bool(bv)) => {
                                    env.insert(res, AbsVal::Bool(bv));
                                }
                                Some(AbsVal::Tagged(bits)) => {
                                    let tv = kodra_vm::Value::from_bits(bits);
                                    if let Some(i) = tv.as_int() {
                                        env.insert(res, AbsVal::Bool(i != 0));
                                    } else if bits == kodra_vm::Value::TRUE.bits() {
                                        env.insert(res, AbsVal::Bool(true));
                                    } else if bits == kodra_vm::Value::FALSE.bits()
                                        || bits == kodra_vm::Value::NULL.bits()
                                        || bits == kodra_vm::Value::UNDEFINED.bits()
                                    {
                                        env.insert(res, AbsVal::Bool(false));
                                    }
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                    match lookup(&env, cond) {
                        Some(AbsVal::Bool(bv)) => Some((bv, env)),
                        _ => None,
                    }
                };

            // Fast-path edge-first evaluation: inspect incoming edges BEFORE doing any CFG
            // reachability or use scanning (eliminates >95% of wasted work on non-const headers!).
            struct IncomingEval {
                pred: BlockId,
                slot: EdgeSlot,
                eargs: Vec<ValueId>,
                is_backedge: bool,
                eval: Option<(bool, FxHashMap<ValueId, AbsVal>)>,
            }
            let preds = func.blocks[j_bb.idx()].preds.clone();
            let mut edges: Vec<IncomingEval> = Vec::with_capacity(preds.len());
            let mut has_unrewritable_non_backedge = false;
            let mut any_to_then = false;
            let mut any_to_else = false;

            for pred in preds {
                if !reachable[pred.idx()] || pred == j_bb || dead_j_bbs[pred.idx()] {
                    continue;
                }
                let is_backedge = dom.dominates(j_bb, pred);
                if touched_blocks[pred.idx()] {
                    if !is_backedge {
                        has_unrewritable_non_backedge = true;
                    }
                    continue;
                }
                let Some(&pterm) = func.blocks[pred.idx()].insts.last() else {
                    if !is_backedge {
                        has_unrewritable_non_backedge = true;
                    }
                    continue;
                };
                match func.insts[pterm.idx()].op {
                    Op::Jump { target, args } if target == j_bb => {
                        let eargs = func.value_list(args).to_vec();
                        let eval = if has_safepoint && is_backedge {
                            None
                        } else {
                            eval_edge_env(func, &eargs, None)
                        };
                        if let Some((dir, _)) = &eval {
                            if *dir {
                                any_to_then = true;
                            } else {
                                any_to_else = true;
                            }
                        }
                        edges.push(IncomingEval {
                            pred,
                            slot: EdgeSlot::Jump,
                            eargs,
                            is_backedge,
                            eval,
                        });
                    }
                    Op::Branch {
                        cond: pcond,
                        then_bb: pt,
                        then_args: pta,
                        else_bb: pe,
                        else_args: pea,
                    } => {
                        if pt == j_bb {
                            let eargs = func.value_list(pta).to_vec();
                            let eval = if has_safepoint && is_backedge {
                                None
                            } else {
                                eval_edge_env(func, &eargs, Some((pcond, true)))
                            };
                            if let Some((dir, _)) = &eval {
                                if *dir {
                                    any_to_then = true;
                                } else {
                                    any_to_else = true;
                                }
                            }
                            edges.push(IncomingEval {
                                pred,
                                slot: EdgeSlot::BranchThen,
                                eargs,
                                is_backedge,
                                eval,
                            });
                        }
                        if pe == j_bb {
                            let eargs = func.value_list(pea).to_vec();
                            let eval = if has_safepoint && is_backedge {
                                None
                            } else {
                                eval_edge_env(func, &eargs, Some((pcond, false)))
                            };
                            if let Some((dir, _)) = &eval {
                                if *dir {
                                    any_to_then = true;
                                } else {
                                    any_to_else = true;
                                }
                            }
                            edges.push(IncomingEval {
                                pred,
                                slot: EdgeSlot::BranchElse,
                                eargs,
                                is_backedge,
                                eval,
                            });
                        }
                    }
                    Op::ShapeSwitch {
                        cases, default_bb, ..
                    } => {
                        let hits_j = default_bb == j_bb
                            || func.shape_case_slice(cases).iter().any(|c| c.target == j_bb);
                        if hits_j && !is_backedge {
                            has_unrewritable_non_backedge = true;
                        }
                    }
                    _ => {}
                }
            }

            if !any_to_then && !any_to_else {
                continue;
            }

            let j_all_vals: FxHashSet<ValueId> =
                j_defs.iter().copied().chain(j_params.iter().copied()).collect();

            // Exact SSA-dominance reachability BFS from `start` WITHOUT traversing `j_bb`:
            // bypassing `pred -> j_bb` directly to `start` can bypass `j_bb`'s definitions iff
            // some block reachable from `start` (without traversing `j_bb`) uses a value in
            // `j_all_vals`. Also reports whether `j_bb` itself is reachable from `start`.
            let scan_arm = |func: &TurboFunc, start: BlockId| -> (Vec<BlockId>, FxHashSet<ValueId>, bool) {
                let mut vis = vec![false; nb];
                let mut q = Vec::with_capacity(16);
                let mut reached = Vec::with_capacity(16);
                let mut reaches_j = false;
                if start != j_bb {
                    vis[start.idx()] = true;
                    q.push(start);
                }
                while let Some(u) = q.pop() {
                    reached.push(u);
                    for s in block_succs(func, u) {
                        if s == j_bb {
                            reaches_j = true;
                        } else if !vis[s.idx()] {
                            vis[s.idx()] = true;
                            q.push(s);
                        }
                    }
                }
                let mut used = FxHashSet::default();
                for &u in &reached {
                    for &iid in &func.blocks[u.idx()].insts {
                        func.for_each_use(iid, true, |v| {
                            if j_all_vals.contains(&v) {
                                used.insert(v);
                            }
                        });
                    }
                }
                (reached, used, reaches_j)
            };

            let (then_reached, then_used, then_reaches_j) = if any_to_then {
                scan_arm(func, then_bb)
            } else {
                (Vec::new(), FxHashSet::default(), true)
            };
            let (else_reached, else_used, else_reaches_j) = if any_to_else {
                scan_arm(func, else_bb)
            } else {
                (Vec::new(), FxHashSet::default(), true)
            };

            let mut can_bypass_to_then = any_to_then && then_used.is_empty();
            let mut can_bypass_to_else = any_to_else && else_used.is_empty();

            // Partial single-predecessor `BlockParam` bypass: when `target_bb` (`else_bb` or
            // `then_bb`) has `j_bb` as its SOLE predecessor AND `target_bb` strictly dominates
            // every downstream use of `used_set` in `reached`, we can thread `used_set` as new
            // `BlockParam`s on `target_bb` so the happy-path constant edge bypasses `j_bb` even
            // when a cold path still enters `j_bb` (e.g. `bb259`/`bb383` in Zod)!
            let mut phi_bypass_dir: Option<bool> = None;
            let mut phi_bypass_vals: Vec<ValueId> = Vec::new();
            let mut phi_bypass_new_params: Vec<ValueId> = Vec::new();
            let mut phi_bypass_deopts: FxHashSet<DeoptId> = FxHashSet::default();

            let try_plan_phi_bypass = |func: &TurboFunc,
                                       dir: bool,
                                       target_bb: BlockId,
                                       reached: &[BlockId],
                                       used_set: &FxHashSet<ValueId>|
             -> Option<(Vec<ValueId>, FxHashSet<DeoptId>)> {
                if used_set.is_empty() || used_set.len() > 4 {
                    return None;
                }
                let tpreds = &func.blocks[target_bb.idx()].preds;
                if tpreds.len() != 1 || tpreds[0] != j_bb {
                    return None;
                }
                // Every block in `reached` using any `uv` in `used_set` MUST be dominated by `target_bb`!
                let mut reached_set = vec![false; nb];
                for &u in reached {
                    reached_set[u.idx()] = true;
                }
                let mut deopts_in_reached: FxHashSet<DeoptId> = FxHashSet::default();
                for &u in reached {
                    let mut u_uses_any = false;
                    for &iid in &func.blocks[u.idx()].insts {
                        func.for_each_use(iid, true, |v| {
                            if used_set.contains(&v) {
                                u_uses_any = true;
                            }
                        });
                        let did = func.insts[iid.idx()].op.deopt_id();
                        if did.is_some() {
                            deopts_in_reached.insert(did);
                        }
                    }
                    if u_uses_any && !dom.dominates(target_bb, u) {
                        return None;
                    }
                }
                // Reject if any DeoptId inside `reached` that references `used_set` is also shared
                // with an instruction OUTSIDE `reached` (prevents corrupting non-dominated deopts).
                if !deopts_in_reached.is_empty() {
                    let mut active_deopts: FxHashSet<DeoptId> = FxHashSet::default();
                    for &did in &deopts_in_reached {
                        let d = &func.deopts[did.idx()];
                        let mut hits = used_set.contains(&d.this_val)
                            || d.vregs.iter().any(|&(_, v)| used_set.contains(&v));
                        if !hits {
                            for obj in func.deopt_mat_plan(did) {
                                match &obj.kind {
                                    crate::ir::VirtualDeoptKind::PlainObject => {}
                                    crate::ir::VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                                        for fv in fields {
                                            if let crate::ir::DeoptMatVal::Ssa(v) = *fv {
                                                if used_set.contains(&v) {
                                                    hits = true;
                                                }
                                            }
                                        }
                                    }
                                    crate::ir::VirtualDeoptKind::DenseArray { elems } => {
                                        for ev in elems {
                                            if let crate::ir::DeoptMatVal::Ssa(v) = *ev {
                                                if used_set.contains(&v) {
                                                    hits = true;
                                                }
                                            }
                                        }
                                    }
                                    crate::ir::VirtualDeoptKind::LazyEmptyArray { src } => {
                                        if let crate::ir::DeoptMatVal::Ssa(v) = *src {
                                            if used_set.contains(&v) {
                                                hits = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if hits {
                            active_deopts.insert(did);
                        }
                    }
                    if !active_deopts.is_empty() {
                        for &ob in &dom.rpo {
                            if reached_set[ob.idx()] {
                                continue;
                            }
                            for &iid in &func.blocks[ob.idx()].insts {
                                let did = func.insts[iid.idx()].op.deopt_id();
                                if did.is_some() && active_deopts.contains(&did) {
                                    return None;
                                }
                            }
                        }
                    }
                    deopts_in_reached = active_deopts;
                }
                // Verify every edge redirecting to `dir` can supply every `uv` in `used_set`!
                let mut uvec: Vec<ValueId> = used_set.iter().copied().collect();
                uvec.sort_unstable_by_key(|v| v.0);
                let dir_edges: Vec<&IncomingEval> = edges
                    .iter()
                    .filter(|e| e.eval.as_ref().is_some_and(|(d, _)| *d == dir))
                    .collect();
                if dir_edges.is_empty() {
                    return None;
                }
                for &uv in &uvec {
                    let is_param = j_params.iter().position(|&p| p == uv).is_some();
                    if !is_param {
                        if !dir_edges
                            .iter()
                            .all(|e| e.eval.as_ref().unwrap().1.contains_key(&uv))
                        {
                            return None;
                        }
                    }
                }
                Some((uvec, deopts_in_reached))
            };

            // Total-bypass dead-loop elimination: if ALL reachable non-backedge incoming edges
            // evaluate to the SAME direction `dir` (and `j_bb` is NOT reachable from `target_bb`),
            // then redirecting all non-backedge entries renders `j_bb` 100% dead! In that case
            // any downstream use of a `j_bb` value that resolves to a unique constant (or unique
            // dominating incoming `ValueId`) can be safely substituted!
            let mut total_bypass_dir: Option<bool> = None;
            let mut total_bypass_subs: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            if !has_unrewritable_non_backedge {
                let non_back: Vec<&IncomingEval> =
                    edges.iter().filter(|e| !e.is_backedge).collect();
                if !non_back.is_empty() && non_back.iter().all(|e| e.eval.is_some()) {
                    let first_dir = non_back[0].eval.as_ref().unwrap().0;
                    if non_back.iter().all(|e| e.eval.as_ref().unwrap().0 == first_dir) {
                        let (used_set, reaches_j, already_ok) = if first_dir {
                            (&then_used, then_reaches_j, can_bypass_to_then)
                        } else {
                            (&else_used, else_reaches_j, can_bypass_to_else)
                        };
                        if !already_ok && !reaches_j && !used_set.is_empty() {
                            enum SubPlan {
                                Existing(ValueId),
                                Const(AbsVal),
                            }
                            let mut plans: Vec<(ValueId, SubPlan)> = Vec::with_capacity(used_set.len());
                            let mut all_resolved = true;
                            for &uv in used_set {
                                if let Some(pi) = j_params.iter().position(|&p| p == uv) {
                                    // Case 1: every non-backedge passes the exact same dominating ValueId.
                                    let first_arg = non_back[0].eargs[pi];
                                    let same_val = non_back.iter().all(|e| e.eargs[pi] == first_arg);
                                    let def_bb = func.values[first_arg.idx()].def_block;
                                    if same_val
                                        && first_arg != uv
                                        && def_bb != j_bb
                                        && !dead_j_bbs[def_bb.idx()]
                                        && dom.dominates(def_bb, j_bb)
                                    {
                                        plans.push((uv, SubPlan::Existing(first_arg)));
                                        continue;
                                    }
                                    // Case 2: every non-backedge resolves to the same constant AbsVal.
                                    if let Some(&av0) = non_back[0].eval.as_ref().unwrap().1.get(&uv) {
                                        if non_back
                                            .iter()
                                            .all(|e| e.eval.as_ref().unwrap().1.get(&uv) == Some(&av0))
                                        {
                                            plans.push((uv, SubPlan::Const(av0)));
                                            continue;
                                        }
                                    }
                                    all_resolved = false;
                                    break;
                                } else if j_defs.contains(&uv) {
                                    if let Some(&av0) = non_back[0].eval.as_ref().unwrap().1.get(&uv) {
                                        if non_back
                                            .iter()
                                            .all(|e| e.eval.as_ref().unwrap().1.get(&uv) == Some(&av0))
                                        {
                                            plans.push((uv, SubPlan::Const(av0)));
                                            continue;
                                        }
                                    }
                                    all_resolved = false;
                                    break;
                                } else {
                                    all_resolved = false;
                                    break;
                                }
                            }
                            if all_resolved {
                                for (uv, plan) in plans {
                                    let repl = match plan {
                                        SubPlan::Existing(v) => v,
                                        SubPlan::Const(av) => {
                                            let (op, repr, ty) = match av {
                                                AbsVal::I32(c) => {
                                                    (Op::ConstI32(c), Repr::Int32, ValueType::Int32)
                                                }
                                                AbsVal::Bool(bv) => {
                                                    (Op::ConstBool(bv), Repr::Bool, ValueType::Bool)
                                                }
                                                AbsVal::Tagged(bits) => (
                                                    Op::ConstTagged(bits),
                                                    Repr::Tagged,
                                                    ValueType::Any,
                                                ),
                                            };
                                            debug_assert_eq!(func.values[uv.idx()].repr, repr);
                                            let nid = InstId(func.insts.len() as u32);
                                            let nvid = ValueId(func.values.len() as u32);
                                            func.values.push(crate::ir::ValueInfo {
                                                repr,
                                                ty,
                                                def_inst: nid,
                                                def_block: BlockId::ENTRY,
                                                param_index: u16::MAX,
                                            });
                                            func.insts.push(crate::ir::Inst {
                                                op,
                                                result: nvid,
                                                bytecode_pc: 0,
                                            });
                                            func.blocks[BlockId::ENTRY.idx()].insts.insert(0, nid);
                                            nvid
                                        }
                                    };
                                    total_bypass_subs.insert(uv, repl);
                                }
                                total_bypass_dir = Some(first_dir);
                                if first_dir {
                                    can_bypass_to_then = true;
                                } else {
                                    can_bypass_to_else = true;
                                }
                            }
                        }
                    }
                }
            }

            if total_bypass_dir.is_none() {
                if !can_bypass_to_else && any_to_else {
                    if let Some((uvec, deopts)) =
                        try_plan_phi_bypass(func, false, else_bb, &else_reached, &else_used)
                    {
                        phi_bypass_dir = Some(false);
                        phi_bypass_vals = uvec;
                        phi_bypass_deopts = deopts;
                        can_bypass_to_else = true;
                    }
                } else if !can_bypass_to_then && any_to_then {
                    if let Some((uvec, deopts)) =
                        try_plan_phi_bypass(func, true, then_bb, &then_reached, &then_used)
                    {
                        phi_bypass_dir = Some(true);
                        phi_bypass_vals = uvec;
                        phi_bypass_deopts = deopts;
                        can_bypass_to_then = true;
                    }
                }
            }

            if !can_bypass_to_then && !can_bypass_to_else {
                continue;
            }

            let mut const_cache: Vec<(AbsVal, ValueId)> = Vec::new();
            let mut emit_entry_const = |func: &mut TurboFunc, av: AbsVal| -> ValueId {
                if let Some(&(_, v)) = const_cache.iter().find(|&&(k, _)| k == av) {
                    return v;
                }
                let (op, repr, ty) = match av {
                    AbsVal::I32(c) => (Op::ConstI32(c), Repr::Int32, ValueType::Int32),
                    AbsVal::Bool(bv) => (Op::ConstBool(bv), Repr::Bool, ValueType::Bool),
                    AbsVal::Tagged(bits) => (Op::ConstTagged(bits), Repr::Tagged, ValueType::Any),
                };
                let nid = InstId(func.insts.len() as u32);
                let nvid = ValueId(func.values.len() as u32);
                func.values.push(crate::ir::ValueInfo {
                    repr,
                    ty,
                    def_inst: nid,
                    def_block: BlockId::ENTRY,
                    param_index: u16::MAX,
                });
                func.insts.push(crate::ir::Inst {
                    op,
                    result: nvid,
                    bytecode_pc: 0,
                });
                func.blocks[BlockId::ENTRY.idx()].insts.insert(0, nid);
                const_cache.push((av, nvid));
                nvid
            };

            if let Some(pdir) = phi_bypass_dir {
                let target_bb = if pdir { then_bb } else { else_bb };
                for &uv in &phi_bypass_vals {
                    let repr = func.values[uv.idx()].repr;
                    let ty = func.values[uv.idx()].ty;
                    let p_new = func.add_block_param(target_bb, repr, ty);
                    phi_bypass_new_params.push(p_new);
                }
                // Append `phi_bypass_vals` to `j_bb`'s own edge targeting `target_bb`!
                let mut new_j_args = if pdir {
                    then_arg_list.clone()
                } else {
                    else_arg_list.clone()
                };
                new_j_args.extend_from_slice(&phi_bypass_vals);
                let new_j_rng = func.push_value_list(&new_j_args);
                if let Op::Branch {
                    then_args: ref mut ta,
                    else_args: ref mut ea,
                    ..
                } = func.insts[term_iid.idx()].op
                {
                    if pdir {
                        *ta = new_j_rng;
                    } else {
                        *ea = new_j_rng;
                    }
                }
            }

            let remap_args = |edge_args: &[ValueId], target_args: &[ValueId]| -> Vec<ValueId> {
                target_args
                    .iter()
                    .map(|&v| {
                        if let Some(pos) = j_params.iter().position(|&p| p == v) {
                            edge_args[pos]
                        } else {
                            v
                        }
                    })
                    .collect()
            };

            let mut redirected_any = false;
            for edge in &edges {
                let Some((dir, ref env_map)) = edge.eval else {
                    continue;
                };
                if total_bypass_dir.is_some() && edge.is_backedge {
                    continue;
                }
                let (new_t, targs, ok) = if dir {
                    (then_bb, &then_arg_list, can_bypass_to_then)
                } else {
                    (else_bb, &else_arg_list, can_bypass_to_else)
                };
                if !ok {
                    continue;
                }
                let Some(&pterm) = func.blocks[edge.pred.idx()].insts.last() else {
                    continue;
                };
                let mut remapped = remap_args(&edge.eargs, targs);
                if phi_bypass_dir == Some(dir) {
                    for &uv in &phi_bypass_vals {
                        let extra_val = if let Some(pos) = j_params.iter().position(|&p| p == uv) {
                            edge.eargs[pos]
                        } else {
                            let av = env_map[&uv];
                            emit_entry_const(func, av)
                        };
                        remapped.push(extra_val);
                    }
                }
                let new_rng = func.push_value_list(&remapped);
                match (edge.slot, &mut func.insts[pterm.idx()].op) {
                    (EdgeSlot::Jump, Op::Jump { target, args }) if *target == j_bb => {
                        *target = new_t;
                        *args = new_rng;
                        redirected_any = true;
                        touched_blocks[edge.pred.idx()] = true;
                    }
                    (
                        EdgeSlot::BranchThen,
                        Op::Branch {
                            then_bb: pt,
                            then_args: pta,
                            ..
                        },
                    ) if *pt == j_bb => {
                        *pt = new_t;
                        *pta = new_rng;
                        redirected_any = true;
                        touched_blocks[edge.pred.idx()] = true;
                    }
                    (
                        EdgeSlot::BranchElse,
                        Op::Branch {
                            else_bb: pe,
                            else_args: pea,
                            ..
                        },
                    ) if *pe == j_bb => {
                        *pe = new_t;
                        *pea = new_rng;
                        redirected_any = true;
                        touched_blocks[edge.pred.idx()] = true;
                    }
                    _ => {}
                }
            }

            if redirected_any {
                pass_changed = true;
                any_changed = true;
                touched_blocks[j_bb.idx()] = true;
                if let Some(pdir) = phi_bypass_dir {
                    let target_bb = if pdir { then_bb } else { else_bb };
                    touched_blocks[target_bb.idx()] = true;
                    let sub_map: FxHashMap<ValueId, ValueId> = phi_bypass_vals
                        .iter()
                        .copied()
                        .zip(phi_bypass_new_params.iter().copied())
                        .collect();
                    let reached = if pdir { &then_reached } else { &else_reached };
                    for &u in reached {
                        let insts: Vec<InstId> = func.blocks[u.idx()].insts.clone();
                        for iid in insts {
                            func.rewrite_uses(iid, |v| sub_map.get(&v).copied().unwrap_or(v));
                        }
                    }
                    for &did in &phi_bypass_deopts {
                        let d = &mut func.deopts[did.idx()];
                        if let Some(&nv) = sub_map.get(&d.this_val) {
                            d.this_val = nv;
                        }
                        for (_, v) in &mut d.vregs {
                            if let Some(&nv) = sub_map.get(v) {
                                *v = nv;
                            }
                        }
                        if let Some(plan) = func.deopt_mat_plans.get_mut(did.idx()) {
                            for obj in plan.iter_mut() {
                                match &mut obj.kind {
                                    crate::ir::VirtualDeoptKind::PlainObject => {}
                                    crate::ir::VirtualDeoptKind::ObjectLiteral {
                                        fields, ..
                                    } => {
                                        for fv in fields.iter_mut() {
                                            if let crate::ir::DeoptMatVal::Ssa(v) = fv {
                                                if let Some(&nv) = sub_map.get(v) {
                                                    *v = nv;
                                                }
                                            }
                                        }
                                    }
                                    crate::ir::VirtualDeoptKind::DenseArray { elems } => {
                                        for ev in elems.iter_mut() {
                                            if let crate::ir::DeoptMatVal::Ssa(v) = ev {
                                                if let Some(&nv) = sub_map.get(v) {
                                                    *v = nv;
                                                }
                                            }
                                        }
                                    }
                                    crate::ir::VirtualDeoptKind::LazyEmptyArray { src } => {
                                        if let crate::ir::DeoptMatVal::Ssa(v) = src {
                                            if let Some(&nv) = sub_map.get(v) {
                                                *v = nv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(dir) = total_bypass_dir {
                    dead_j_bbs[j_bb.idx()] = true;
                    let reached = if dir { &then_reached } else { &else_reached };
                    for &u in reached {
                        let insts: Vec<InstId> = func.blocks[u.idx()].insts.clone();
                        for iid in insts {
                            func.rewrite_uses(iid, |v| {
                                total_bypass_subs.get(&v).copied().unwrap_or(v)
                            });
                        }
                    }
                    func.rewrite_all_deopts(|v| {
                        total_bypass_subs.get(&v).copied().unwrap_or(v)
                    });
                }
            }
        }

        if !pass_changed {
            break;
        }
    }
    if any_changed {
        func.rebuild_preds();
    }
    any_changed
}

/// Classify cold error/fallback/materialization regions so `regalloc::compute_block_order`
/// groups the straight-line hot trace contiguously at the front (L1 I-cache & fallthrough
/// prediction!) and sinks cold error-handling blocks after hot exits.
fn mark_cold_blocks(func: &mut TurboFunc) {
    let nb = func.blocks.len();
    if nb <= 2 {
        return;
    }
    // 1. Seed cold blocks from unmistakable structural cold signals:
    //    - Already marked `is_cold` (Deopt, ThrowJs, arr.some slow arm)
    //    - Contains `Op::EnsureArrayMaterialized` (lazy empty-array cold mutating/error path)
    //    - Heavy/calling arm of a 2-way `Branch` whose sibling is a tiny pure fast-path (<= 3 insts,
    //      0 calls/allocs/writes) at `loop_depth == 0` (e.g. cold side-effect / guard-bail arms!).
    let is_light_fast_arm = |func: &TurboFunc, bb: BlockId| -> bool {
        let b = &func.blocks[bb.idx()];
        if b.is_cold || b.insts.is_empty() || b.insts.len() > 3 {
            return false;
        }
        b.insts.iter().all(|&iid| {
            let op = func.insts[iid.idx()].op;
            op.is_terminator()
                || matches!(
                    op.side_effect(),
                    SideEffect::Pure | SideEffect::ReadHeap
                )
        })
    };
    let is_heavy_cold_arm = |func: &TurboFunc, bb: BlockId| -> bool {
        let b = &func.blocks[bb.idx()];
        if b.loop_depth != 0 || b.preds.len() != 1 {
            return false;
        }
        b.insts.iter().any(|&iid| {
            matches!(
                func.insts[iid.idx()].op,
                Op::CallJs { .. }
                    | Op::CallSelf { .. }
                    | Op::CallDirectChunk { .. }
                    | Op::CallFastNative { .. }
                    | Op::ConstructJs { .. }
                    | Op::SetPropGeneric { .. }
                    | Op::NewObjectLiteral { .. }
                    | Op::EnsureArrayMaterialized { .. }
                    | Op::Deopt { .. }
                    | Op::ThrowJs { .. }
            )
        })
    };
    for bi in 1..nb {
        let has_cold_seed = func.blocks[bi].insts.iter().any(|&iid| {
            matches!(
                func.insts[iid.idx()].op,
                Op::EnsureArrayMaterialized { .. }
                    | Op::ThrowJs { .. }
                    | Op::Deopt { .. }
                    | Op::NewObjectLiteral {
                        shape_id: u32::MAX,
                        ..
                    }
            )
        });
        if has_cold_seed {
            func.blocks[bi].is_cold = true;
        }
    }
    for bi in 0..nb {
        let Some(&last_iid) = func.blocks[bi].insts.last() else {
            continue;
        };
        if let Op::Branch {
            then_bb, else_bb, ..
        } = func.insts[last_iid.idx()].op
        {
            if then_bb != else_bb {
                if is_light_fast_arm(func, then_bb) && is_heavy_cold_arm(func, else_bb) {
                    func.blocks[else_bb.idx()].is_cold = true;
                } else if is_light_fast_arm(func, else_bb) && is_heavy_cold_arm(func, then_bb) {
                    func.blocks[then_bb.idx()].is_cold = true;
                }
            }
        }
    }

    // 2. Fixed-point forward & backward propagation (never marks ENTRY or hot loop headers):
    //    - If ALL predecessors of `bb` are cold -> `bb` is cold.
    //    - If ALL successors of `bb` are cold (and `bb` has >= 1 successor, `loop_depth == 0`) -> `bb` is cold.
    for _ in 0..8 {
        let mut changed = false;
        for bi in 1..nb {
            if func.blocks[bi].is_cold {
                continue;
            }
            let preds = &func.blocks[bi].preds;
            if !preds.is_empty() && preds.iter().all(|&p| func.blocks[p.idx()].is_cold) {
                func.blocks[bi].is_cold = true;
                changed = true;
                continue;
            }
            if func.blocks[bi].loop_depth == 0 {
                let succs = block_succs(func, BlockId(bi as u32));
                if !succs.is_empty() && succs.iter().all(|&s| func.blocks[s.idx()].is_cold) {
                    func.blocks[bi].is_cold = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Sink `BoxI32` / `BoxF64` / `BoxBool` instructions out of hot loops when ALL their remaining
/// uses live outside the loop (e.g. `return { gross, weighted, ... }` at loop exit!).
fn sink_loop_exit_boxes(func: &mut TurboFunc) {
    let (idom, rpo) = compute_domtree(func);
    // Collect all use blocks for every ValueId (including DeoptStates).
    let mut use_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    for &bb in &rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            func.for_each_use(iid, true, |v| {
                use_blocks.entry(v).or_default().push(bb);
            });
        }
    }

    for &bb in &rpo {
        let def_depth = func.blocks[bb.idx()].loop_depth;
        if def_depth == 0 {
            continue;
        }
        let old_insts = func.blocks[bb.idx()].insts.clone();
        let mut keep = Vec::with_capacity(old_insts.len());
        for iid in old_insts {
            let inst = func.insts[iid.idx()];
            if matches!(inst.op, Op::BoxI32 { .. } | Op::BoxF64 { .. } | Op::BoxBool { .. }) {
                if let Some(ubs) = use_blocks.get(&inst.result) {
                    if !ubs.is_empty()
                        && ubs
                            .iter()
                            .all(|&ub| func.blocks[ub.idx()].loop_depth < def_depth)
                    {
                        // Compute lowest common dominator of all use blocks (if all uses are in one
                        // block or dominated by one block outside the loop, sink right there!).
                        let mut target = ubs[0];
                        for &ub in &ubs[1..] {
                            while !dominates(&idom, target, ub) {
                                target = idom[target.idx()];
                            }
                        }
                        if target != bb && func.blocks[target.idx()].loop_depth < def_depth {
                            func.blocks[target.idx()].insts.insert(0, iid);
                            func.values[inst.result.idx()].def_block = target;
                            continue;
                        }
                    }
                }
            }
            keep.push(iid);
        }
        func.blocks[bb.idx()].insts = keep;
    }
}

/// Unwrap `BoxI32` / `BoxF64` / `BoxBool` inside all `DeoptState` snapshots!
/// `codegen.rs` boxes raw `Int32`/`Float64`/`Bool` directly inside the cold deopt stub,
/// so keeping shadow `Box*` instructions alive inside hot loops is pure waste!
/// Unwrap `BoxI32`/`BoxF64`/`BoxBool` (and dominance-proven `GuardObjPtr`) inside `DeoptState`
/// snapshots so the cold deopt stub re-boxes directly from raw registers, eliminating dead
/// hot-loop box/tagged spills (e.g. `v102`/`v234` in `06_shapes_polymorphic`)!
fn unwrap_deopt_boxes(func: &mut TurboFunc) {
    let mut map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for inst in &func.insts {
        if inst.result.is_valid() {
            match inst.op {
                Op::BoxI32 { val } | Op::BoxF64 { val } | Op::BoxBool { val } => {
                    map.insert(inst.result, val);
                }
                _ => {}
            }
        }
    }
    if !map.is_empty() {
        let max_hops = map.len() + 1;
        func.rewrite_all_deopts(|mut v| {
            let mut hops = 0;
            while let Some(&inner) = map.get(&v) {
                if inner == v || hops > max_hops {
                    break;
                }
                v = inner;
                hops += 1;
            }
            v
        });
    }

    // Dominance-safe `GuardObjPtr` unwrapping: if `v_ptr = GuardObjPtr { val: v_tagged }` strictly
    // dominates EVERY instruction referencing `did`, rewrite `v_tagged -> v_ptr` inside `deopts[did]`!
    let (idom, rpo) = compute_domtree(func);
    let mut ptr_defs: FxHashMap<ValueId, (ValueId, BlockId, usize)> = FxHashMap::default();
    let mut deopt_users: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.deopts.len()];
    for &bb in &rpo {
        for (pos, &iid) in func.blocks[bb.idx()].insts.iter().enumerate() {
            let inst = func.insts[iid.idx()];
            if let Op::GuardObjPtr { val, .. } = inst.op {
                if inst.result.is_valid() && val.is_valid() {
                    ptr_defs.entry(val).or_insert((inst.result, bb, pos));
                }
            }
            let did = inst.op.deopt_id();
            if did.is_some() && did.idx() < deopt_users.len() {
                deopt_users[did.idx()].push((bb, pos));
            }
        }
    }
    if ptr_defs.is_empty() {
        return;
    }
    for (did_idx, users) in deopt_users.iter().enumerate() {
        if users.is_empty() {
            continue;
        }
        let strictly_dom_all = |def_bb: BlockId, def_pos: usize| -> bool {
            users.iter().all(|&(ubb, upos)| {
                if ubb == def_bb {
                    def_pos < upos
                } else {
                    dominates(&idom, def_bb, ubb)
                }
            })
        };
        let d = &mut func.deopts[did_idx];
        if d.this_val.is_valid() {
            if let Some(&(ptr_v, dbb, dpos)) = ptr_defs.get(&d.this_val) {
                if strictly_dom_all(dbb, dpos) {
                    d.this_val = ptr_v;
                }
            }
        }
        for (_, v) in &mut d.vregs {
            if v.is_valid() {
                if let Some(&(ptr_v, dbb, dpos)) = ptr_defs.get(v) {
                    if strictly_dom_all(dbb, dpos) {
                        *v = ptr_v;
                    }
                }
            }
        }
        if let Some(plan) = func.deopt_mat_plans.get_mut(did_idx) {
            for obj in plan.iter_mut() {
                match &mut obj.kind {
                    crate::ir::VirtualDeoptKind::PlainObject => {}
                    crate::ir::VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                        for fv in fields.iter_mut() {
                            if let crate::ir::DeoptMatVal::Ssa(v) = fv {
                                if v.is_valid() {
                                    if let Some(&(ptr_v, dbb, dpos)) = ptr_defs.get(v) {
                                        if strictly_dom_all(dbb, dpos) {
                                            *v = ptr_v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    crate::ir::VirtualDeoptKind::DenseArray { elems } => {
                        for ev in elems.iter_mut() {
                            if let crate::ir::DeoptMatVal::Ssa(v) = ev {
                                if v.is_valid() {
                                    if let Some(&(ptr_v, dbb, dpos)) = ptr_defs.get(v) {
                                        if strictly_dom_all(dbb, dpos) {
                                            *v = ptr_v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    crate::ir::VirtualDeoptKind::LazyEmptyArray { .. } => {}
                }
            }
        }
    }
}

/// Merge linear jump chains `bbA -> bbB` where `bbA` ends in `Jump(bbB, [])` and `bbB` has a
/// single predecessor and no block params. Runs in strict O(N) time (single DFS + in-place chain
/// splice + single `rebuild_preds()`, zero redundant dominator trees!).
fn merge_linear_blocks(func: &mut TurboFunc) {
    let nb = func.blocks.len();
    if nb <= 1 {
        func.rebuild_preds();
        return;
    }
    let mut reachable = vec![false; nb];
    let mut order: Vec<BlockId> = Vec::with_capacity(nb);
    let mut stack: Vec<BlockId> = Vec::with_capacity(nb.min(64));
    reachable[BlockId::ENTRY.idx()] = true;
    stack.push(BlockId::ENTRY);
    while let Some(bb) = stack.pop() {
        order.push(bb);
        for succ in block_succs(func, bb) {
            if !reachable[succ.idx()] {
                reachable[succ.idx()] = true;
                stack.push(succ);
            }
        }
    }
    let mut pred_count = vec![0u32; nb];
    for &bb in &order {
        for succ in block_succs(func, bb) {
            pred_count[succ.idx()] = pred_count[succ.idx()].saturating_add(1);
        }
    }
    for &bb in &order {
        if func.blocks[bb.idx()].insts.is_empty() {
            continue;
        }
        loop {
            let Some(&last_iid) = func.blocks[bb.idx()].insts.last() else {
                break;
            };
            let target = match func.insts[last_iid.idx()].op {
                Op::Jump { target, args } if args.is_empty() && target != bb => target,
                _ => break,
            };
            if target == BlockId::ENTRY
                || pred_count[target.idx()] != 1
                || !func.blocks[target.idx()].params.is_empty()
                || func.blocks[target.idx()].insts.is_empty()
                || func.blocks[bb.idx()].is_cold != func.blocks[target.idx()].is_cold
            {
                break;
            }
            // Pop the Jump from `bb` and append all instructions of `target` directly into `bb`!
            func.blocks[bb.idx()].insts.pop();
            let moved = std::mem::take(&mut func.blocks[target.idx()].insts);
            for &miid in &moved {
                let r = func.insts[miid.idx()].result;
                if r.is_valid() {
                    func.values[r.idx()].def_block = bb;
                }
            }
            func.blocks[bb.idx()].insts.extend(moved);
            pred_count[target.idx()] = 0;
        }
    }
    func.rebuild_preds();
}

/// Helper: collect edge argument lists targeting `target_bb` from all reachable predecessors.
fn collect_incoming_args_for_param(
    func: &TurboFunc,
    reachable: &[bool],
    target_bb: BlockId,
    param_idx: usize,
) -> Vec<(BlockId, ValueId)> {
    let mut out = Vec::new();
    for &pred in &func.blocks[target_bb.idx()].preds {
        if !reachable[pred.idx()] {
            continue;
        }
        let Some(&last_iid) = func.blocks[pred.idx()].insts.last() else {
            continue;
        };
        match func.insts[last_iid.idx()].op {
            Op::Jump { target, args } if target == target_bb => {
                out.push((pred, func.value_list(args)[param_idx]));
            }
            Op::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                if then_bb == target_bb {
                    out.push((pred, func.value_list(then_args)[param_idx]));
                }
                if else_bb == target_bb {
                    out.push((pred, func.value_list(else_args)[param_idx]));
                }
            }
            Op::ShapeSwitch {
                cases,
                default_bb,
                default_args,
                ..
            } => {
                for c in func.shape_case_slice(cases) {
                    if c.target == target_bb {
                        out.push((pred, func.value_list(c.args)[param_idx]));
                    }
                }
                if default_bb == target_bb {
                    out.push((pred, func.value_list(default_args)[param_idx]));
                }
            }
            _ => {}
        }
    }
    out
}

/// Remove block parameters at `keep_mask` indices on `target_bb` and update every incoming edge.
fn filter_block_params(func: &mut TurboFunc, target_bb: BlockId, keep: &[bool]) {
    let old_params = std::mem::take(&mut func.blocks[target_bb.idx()].params);
    let mut new_params = Vec::with_capacity(old_params.len());
    for (i, p) in old_params.into_iter().enumerate() {
        if keep[i] {
            let new_idx = new_params.len() as u16;
            func.values[p.idx()].param_index = new_idx;
            new_params.push(p);
        }
    }
    func.blocks[target_bb.idx()].params = new_params;

    // Rewrite every incoming edge's ValueRange to drop removed parameter slots.
    let preds = func.blocks[target_bb.idx()].preds.clone();
    for pred in preds {
        let Some(&last_iid) = func.blocks[pred.idx()].insts.last() else {
            continue;
        };
        let op = func.insts[last_iid.idx()].op;
        let filter_rng = |f: &mut TurboFunc, rng: ValueRange| -> ValueRange {
            let old = f.value_list(rng).to_vec();
            let mut filtered = Vec::with_capacity(old.len());
            for (i, v) in old.into_iter().enumerate() {
                if keep[i] {
                    filtered.push(v);
                }
            }
            f.push_value_list(&filtered)
        };
        match op {
            Op::Jump { target, args } if target == target_bb => {
                let new_args = filter_rng(func, args);
                func.insts[last_iid.idx()].op = Op::Jump {
                    target,
                    args: new_args,
                };
            }
            Op::Branch {
                cond,
                then_bb,
                mut then_args,
                else_bb,
                mut else_args,
            } => {
                if then_bb == target_bb {
                    then_args = filter_rng(func, then_args);
                }
                if else_bb == target_bb {
                    else_args = filter_rng(func, else_args);
                }
                func.insts[last_iid.idx()].op = Op::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                };
            }
            Op::ShapeSwitch {
                obj_ptr,
                cases,
                default_bb,
                mut default_args,
            } => {
                let s = cases.start as usize;
                let e = s + cases.len as usize;
                for ci in s..e {
                    if func.shape_cases[ci].target == target_bb {
                        let old_rng = func.shape_cases[ci].args;
                        func.shape_cases[ci].args = filter_rng(func, old_rng);
                    }
                }
                if default_bb == target_bb {
                    default_args = filter_rng(func, default_args);
                }
                func.insts[last_iid.idx()].op = Op::ShapeSwitch {
                    obj_ptr,
                    cases,
                    default_bb,
                    default_args,
                };
            }
            _ => {}
        }
    }
}

/// Apply a global `ValueId -> ValueId` substitution map across all reachable instructions & deopts.
fn apply_value_subst(func: &mut TurboFunc, subst: &FxHashMap<ValueId, ValueId>) {
    if subst.is_empty() {
        return;
    }
    let max_hops = subst.len() + 1;
    let resolve = |mut v: ValueId| -> ValueId {
        let mut hops = 0;
        while let Some(&next) = subst.get(&v) {
            if next == v || hops > max_hops {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };
    let nb = func.blocks.len();
    for bi in 0..nb {
        let insts = func.blocks[bi].insts.clone();
        for iid in insts {
            func.rewrite_uses(iid, resolve);
        }
    }
    func.rewrite_all_deopts(resolve);
}

/// Pass 1: Eliminate trivial block parameters (single-predecessor or identical incoming args).
pub fn simplify_block_params(func: &mut TurboFunc) {
    let _ = simplify_block_params_changed(func);
}

fn simplify_block_params_changed(func: &mut TurboFunc) -> bool {
    func.rebuild_preds();
    let (idom, rpo) = compute_domtree(func);
    let mut reachable = vec![false; func.blocks.len()];
    for &bb in &rpo {
        reachable[bb.idx()] = true;
    }

    let mut any_changed = false;
    // Clear unreachable block instructions so they never contribute stale preds/uses.
    for bi in 0..func.blocks.len() {
        if !reachable[bi]
            && (!func.blocks[bi].insts.is_empty() || !func.blocks[bi].params.is_empty())
        {
            func.blocks[bi].insts.clear();
            func.blocks[bi].params.clear();
            any_changed = true;
        }
    }
    func.rebuild_preds();

    // Iteratively eliminate trivial block params until fixed point.
    for _iter in 0..8 {
        let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut removed_any = false;

        for &bb in &rpo {
            if bb == BlockId::ENTRY || func.blocks[bb.idx()].params.is_empty() {
                continue;
            }
            let nparams = func.blocks[bb.idx()].params.len();
            let mut keep = vec![true; nparams];
            let mut bb_changed = false;

            for pi in 0..nparams {
                let pval = func.blocks[bb.idx()].params[pi];
                let incoming = collect_incoming_args_for_param(func, &reachable, bb, pi);
                let mut unique: Option<ValueId> = None;
                let mut trivial = !incoming.is_empty();
                for &(_pred, arg) in &incoming {
                    if arg == pval {
                        continue;
                    }
                    match unique {
                        None => unique = Some(arg),
                        Some(u) if u == arg => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial {
                    if let Some(u) = unique {
                        // Safety: `u` must dominate `bb`!
                        let def_bb = func.values[u.idx()].def_block;
                        if dominates(&idom, def_bb, bb) {
                            subst.insert(pval, u);
                            keep[pi] = false;
                            bb_changed = true;
                            removed_any = true;
                        }
                    }
                }
            }
            if bb_changed {
                filter_block_params(func, bb, &keep);
            }
        }
        if !removed_any {
            break;
        }
        any_changed = true;
        apply_value_subst(func, &subst);
    }
    any_changed
}

/// Natural loop descriptor computed by [`compute_loops`].
#[derive(Clone, Debug)]
pub struct LoopInfo {
    pub header: BlockId,
    pub body: FxHashSet<BlockId>,
    pub preheader: Option<BlockId>,
}

/// Pass 2: Detect natural loops and annotate `Block::loop_depth`.
pub fn compute_loops(func: &mut TurboFunc) -> Vec<LoopInfo> {
    for b in &mut func.blocks {
        b.loop_depth = 0;
    }
    let dom = DomTree::compute(func);
    let idom = &dom.idom;
    let rpo = &dom.rpo;
    let mut header_bodies: FxHashMap<BlockId, FxHashSet<BlockId>> = FxHashMap::default();

    for &bb in rpo {
        for succ in block_succs(func, bb) {
            if dom.dominates(succ, bb) {
                let body = header_bodies.entry(succ).or_default();
                body.insert(succ);
                if body.insert(bb) {
                    let mut work = vec![bb];
                    while let Some(cur) = work.pop() {
                        for &p in &func.blocks[cur.idx()].preds {
                            if idom[p.idx()] != BlockId::INVALID && body.insert(p) {
                                work.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut loops = Vec::with_capacity(header_bodies.len());
    for (header, body) in header_bodies {
        for &b in &body {
            func.blocks[b.idx()].loop_depth = func.blocks[b.idx()].loop_depth.saturating_add(1);
        }
        // Find unique outside predecessor (natural preheader) if one exists.
        let mut outside_preds: Vec<BlockId> = func.blocks[header.idx()]
            .preds
            .iter()
            .copied()
            .filter(|p| !body.contains(p) && idom[p.idx()] != BlockId::INVALID)
            .collect();
        outside_preds.sort_unstable();
        outside_preds.dedup();
        let preheader = if outside_preds.len() == 1 {
            let pre = outside_preds[0];
            // Safe preheader iff `pre` ends in an unconditional Jump to `header`.
            if func.blocks[pre.idx()]
                .insts
                .last()
                .is_some_and(|&iid| matches!(func.insts[iid.idx()].op, Op::Jump { target, .. } if target == header))
            {
                Some(pre)
            } else {
                None
            }
        } else {
            None
        };
        loops.push(LoopInfo {
            header,
            body,
            preheader,
        });
    }
    // Sort innermost loops first (smallest body size) for clean nested LICM.
    loops.sort_by_key(|l| l.body.len());
    loops
}

/// Insert `op` right before the terminator of `bb` and return its new `ValueId`.
fn insert_before_terminator(func: &mut TurboFunc, bb: BlockId, op: Op, pc: u32) -> ValueId {
    let repr = op.result_repr();
    let iid = InstId(func.insts.len() as u32);
    let result = if repr == Repr::Void {
        ValueId::INVALID
    } else {
        let vid = ValueId(func.values.len() as u32);
        let ty = match repr {
            Repr::Int32 => ValueType::Int32,
            Repr::Float64 => ValueType::Number,
            Repr::Bool => ValueType::Bool,
            Repr::ObjPtr => ValueType::Object,
            Repr::Tagged | Repr::Void => ValueType::Any,
        };
        func.values.push(crate::ir::ValueInfo {
            repr,
            ty,
            def_inst: iid,
            def_block: bb,
            param_index: u16::MAX,
        });
        vid
    };
    func.insts.push(crate::ir::Inst {
        op,
        result,
        bytecode_pc: pc,
    });
    let len = func.blocks[bb.idx()].insts.len();
    let pos = len.saturating_sub(1);
    func.blocks[bb.idx()].insts.insert(pos, iid);
    result
}

/// Insert `op` at the very start of `bb` (immediately after BlockParams) and return its `ValueId`.
fn insert_at_block_start(func: &mut TurboFunc, bb: BlockId, op: Op, pc: u32) -> ValueId {
    let repr = op.result_repr();
    let iid = InstId(func.insts.len() as u32);
    let result = if repr == Repr::Void {
        ValueId::INVALID
    } else {
        let vid = ValueId(func.values.len() as u32);
        let ty = match repr {
            Repr::Int32 => ValueType::Int32,
            Repr::Float64 => ValueType::Number,
            Repr::Bool => ValueType::Bool,
            Repr::ObjPtr => ValueType::Object,
            Repr::Tagged | Repr::Void => ValueType::Any,
        };
        func.values.push(crate::ir::ValueInfo {
            repr,
            ty,
            def_inst: iid,
            def_block: bb,
            param_index: u16::MAX,
        });
        vid
    };
    func.insts.push(crate::ir::Inst {
        op,
        result,
        bytecode_pc: pc,
    });
    func.blocks[bb.idx()].insts.insert(0, iid);
    result
}

/// Pass 3: Speculative Loop-Param Unboxing!
///
/// Promotes `Tagged` block parameters whose incoming edge values are all `BoxI32(...)` -> `Repr::Int32`,
/// or a mix of `BoxF64(...)` / `BoxI32(...)` -> `Repr::Float64`!
/// Non-unboxed consumers outside the loop (and any `Tagged` use) receive a cleanly boxed copy,
/// while inside the loop `GuardI32(BoxI32(p))` and `GuardNumberAsF64(BoxF64(p))` collapse to `p`
/// on the very next GVN pass — giving **ZERO NaN-boxing in hot loops**!
/// Pass 3: Fixed-Point Speculative BlockParam Unboxing!
///
/// Finds the maximal mutually-consistent set of `Tagged` block parameters (including cyclic
/// loop-header <-> merge-block pairs like `payments`/`refunds`/`usages` in `if/else` chains!)
/// whose incoming edges are all `BoxI32`/`BoxF64` or other numeric candidates, and unboxes the
/// entire group simultaneously to native `Int32` (GPR) or `Float64` (XMM)!
pub fn unbox_block_params(func: &mut TurboFunc) -> bool {
    let (_, rpo) = compute_domtree(func);
    let mut reachable = vec![false; func.blocks.len()];
    for &bb in &rpo {
        reachable[bb.idx()] = true;
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ParamKind {
        Unknown,
        /// Proven non-negative 31-bit integer (`0..=i32::MAX`): compatible with BOTH `Int32` and `Uint32`!
        NonNegInt32,
        Int32,
        /// Unsigned 32-bit integer (`0..=u32::MAX`, e.g. `>>> 0` hash accumulator).
        Uint32,
        Float64,
        /// Proven boolean (`BoxBool` / `ConstTagged(TRUE | FALSE)`).
        Bool,
        NotNumeric,
    }

    // Collect values forbidden from `Uint32` unboxing (used as `this_val` or in `deopt_mat_plans`).
    let mut forbid_u32: FxHashSet<ValueId> = FxHashSet::default();
    for (did, ds) in func.deopts.iter().enumerate() {
        if ds.this_val.is_valid() {
            forbid_u32.insert(ds.this_val);
        }
        if let Some(plan) = func.deopt_mat_plans.get(did) {
            for obj in plan {
                match &obj.kind {
                    crate::ir::VirtualDeoptKind::PlainObject => {}
                    crate::ir::VirtualDeoptKind::ObjectLiteral { fields, .. } => {
                        for fv in fields {
                            if let crate::ir::DeoptMatVal::Ssa(v) = *fv {
                                forbid_u32.insert(v);
                            }
                        }
                    }
                    crate::ir::VirtualDeoptKind::DenseArray { elems } => {
                        for ev in elems {
                            if let crate::ir::DeoptMatVal::Ssa(v) = *ev {
                                forbid_u32.insert(v);
                            }
                        }
                    }
                    crate::ir::VirtualDeoptKind::LazyEmptyArray { src } => {
                        if let crate::ir::DeoptMatVal::Ssa(v) = *src {
                            forbid_u32.insert(v);
                        }
                    }
                }
            }
        }
    }

    // 1. Collect all Tagged BlockParams and their incoming edge argument lists.
    let mut all_params: Vec<(BlockId, usize, ValueId, Vec<ValueId>)> = Vec::new();
    let mut param_kind: FxHashMap<ValueId, ParamKind> = FxHashMap::default();
    for &bb in &rpo {
        if bb == BlockId::ENTRY {
            continue;
        }
        for (pi, &pval) in func.blocks[bb.idx()].params.iter().enumerate() {
            if func.values[pval.idx()].repr != Repr::Tagged {
                continue;
            }
            let inc: Vec<ValueId> = collect_incoming_args_for_param(func, &reachable, bb, pi)
                .into_iter()
                .map(|(_, a)| a)
                .collect();
            if !inc.is_empty() {
                param_kind.insert(pval, ParamKind::Unknown);
                all_params.push((bb, pi, pval, inc));
            }
        }
    }
    if all_params.is_empty() {
        return false;
    }

    let is_const_zero_i32 = |v: ValueId| -> bool { matches!(def_op(func, v), Some(Op::ConstI32(0))) };
    let is_u32_f64_const = |v: ValueId| -> Option<u32> {
        if let Some(Op::ConstF64(bits)) = def_op(func, v) {
            if bits == (-0.0f64).to_bits() {
                return None;
            }
            let f = f64::from_bits(bits);
            if f.is_finite() && f.fract() == 0.0 && f >= 0.0 && f <= (u32::MAX as f64) {
                return Some(f as u32);
            }
        }
        None
    };

    // 2. Fixed-point lattice propagation over mutually recursive BlockParams!
    let join = |a: ParamKind, b: ParamKind| -> ParamKind {
        use ParamKind::*;
        match (a, b) {
            (NotNumeric, _) | (_, NotNumeric) => NotNumeric,
            (Unknown, x) | (x, Unknown) => x,
            (Bool, Bool) => Bool,
            (Bool, _) | (_, Bool) => NotNumeric,
            (Float64, _) | (_, Float64) => Float64,
            (NonNegInt32, x) | (x, NonNegInt32) => x,
            (Int32, Int32) => Int32,
            (Uint32, Uint32) => Uint32,
            (Int32, Uint32) | (Uint32, Int32) => Float64,
        }
    };
    for _iter in 0..16 {
        let mut changed = false;
        for &(_, _, pval, ref inc) in &all_params {
            let mut k = ParamKind::Unknown;
            for &arg in inc {
                if arg == pval {
                    continue;
                }
                let ak = if let Some(&pk) = param_kind.get(&arg) {
                    pk
                } else {
                    match def_op(func, arg) {
                        Some(Op::BoxI32 { val: inner }) => {
                            if matches!(def_op(func, inner), Some(Op::ConstI32(c)) if c >= 0) {
                                ParamKind::NonNegInt32
                            } else {
                                ParamKind::Int32
                            }
                        }
                        Some(Op::UshrI32ToVal { b, .. }) if is_const_zero_i32(b) => {
                            if forbid_u32.contains(&pval) {
                                ParamKind::Float64
                            } else {
                                ParamKind::Uint32
                            }
                        }
                        Some(Op::BoxF64 { val: inner }) => {
                            if is_u32_f64_const(inner).is_some() && !forbid_u32.contains(&pval) {
                                ParamKind::Uint32
                            } else {
                                ParamKind::Float64
                            }
                        }
                        Some(Op::BoxBool { .. }) => ParamKind::Bool,
                        Some(Op::ConstTagged(bits))
                            if bits == kodra_vm::Value::TRUE.bits()
                                || bits == kodra_vm::Value::FALSE.bits() =>
                        {
                            ParamKind::Bool
                        }
                        _ => ParamKind::NotNumeric,
                    }
                };
                k = join(k, ak);
            }
            if k == ParamKind::Uint32 && forbid_u32.contains(&pval) {
                k = ParamKind::Float64;
            }
            if param_kind[&pval] != k {
                param_kind.insert(pval, k);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Demote any `Uint32` param that has NO `UshrI32ToVal` incoming edge (i.e. pure `BoxF64`
    // integer constants like `0.0`, `1.0`) back to `Float64` so we don't emit needless `UshrI32ToVal`!
    let mut has_ushr_edge: FxHashSet<ValueId> = FxHashSet::default();
    for &(_, _, pval, ref inc) in &all_params {
        if inc
            .iter()
            .any(|&a| matches!(def_op(func, a), Some(Op::UshrI32ToVal { b, .. }) if is_const_zero_i32(b)))
        {
            has_ushr_edge.insert(pval);
        }
    }
    let mut u32_seeded = has_ushr_edge;
    for _ in 0..8 {
        let mut grew = false;
        for &(_, _, pval, ref inc) in &all_params {
            if param_kind[&pval] == ParamKind::Uint32
                && !u32_seeded.contains(&pval)
                && inc.iter().any(|a| u32_seeded.contains(a))
            {
                u32_seeded.insert(pval);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for &(_, _, pval, _) in &all_params {
        if param_kind[&pval] == ParamKind::Uint32 && !u32_seeded.contains(&pval) {
            param_kind.insert(pval, ParamKind::Float64);
        }
    }

    // 3. Allocate fresh unboxed BlockParams for all surviving `Int32` / `Uint32` / `Float64` params,
    //    and repurpose the old `pval` as `BoxI32` / `UshrI32ToVal(_, 0)` / `BoxF64` at block start!
    let mut unboxed_of: FxHashMap<ValueId, (ValueId, ParamKind)> = FxHashMap::default();
    let mut u32_params: Vec<(BlockId, ValueId, ValueId, InstId, InstId)> = Vec::new();
    for &(bb, pi, pval, _) in &all_params {
        let eff_kind = match param_kind[&pval] {
            ParamKind::NonNegInt32 | ParamKind::Int32 => ParamKind::Int32,
            ParamKind::Uint32 => ParamKind::Uint32,
            ParamKind::Float64 => ParamKind::Float64,
            ParamKind::Bool => ParamKind::Bool,
            _ => continue,
        };
        let new_repr = match eff_kind {
            ParamKind::Int32 | ParamKind::Uint32 => Repr::Int32,
            ParamKind::Float64 => Repr::Float64,
            ParamKind::Bool => Repr::Bool,
            _ => unreachable!(),
        };
        let new_ty = match eff_kind {
            ParamKind::Int32 => ValueType::Int32,
            ParamKind::Uint32 | ParamKind::Float64 => ValueType::Number,
            ParamKind::Bool => ValueType::Bool,
            _ => unreachable!(),
        };
        let unboxed_param = ValueId(func.values.len() as u32);
        func.values.push(crate::ir::ValueInfo {
            repr: new_repr,
            ty: new_ty,
            def_inst: InstId::INVALID,
            def_block: bb,
            param_index: pi as u16,
        });
        func.blocks[bb.idx()].params[pi] = unboxed_param;

        let pc = func.blocks[bb.idx()].bytecode_pc;
        if eff_kind == ParamKind::Uint32 {
            let zero_iid = InstId(func.insts.len() as u32);
            let zero_val = ValueId(func.values.len() as u32);
            func.values.push(crate::ir::ValueInfo {
                repr: Repr::Int32,
                ty: ValueType::Int32,
                def_inst: zero_iid,
                def_block: bb,
                param_index: u16::MAX,
            });
            func.insts.push(crate::ir::Inst {
                op: Op::ConstI32(0),
                result: zero_val,
                bytecode_pc: pc,
            });
            let box_iid = InstId(func.insts.len() as u32);
            func.insts.push(crate::ir::Inst {
                op: Op::UshrI32ToVal {
                    a: unboxed_param,
                    b: zero_val,
                },
                result: pval,
                bytecode_pc: pc,
            });
            func.values[pval.idx()].def_inst = box_iid;
            func.values[pval.idx()].param_index = u16::MAX;
            func.values[pval.idx()].ty = ValueType::Number;
            func.blocks[bb.idx()].insts.insert(0, box_iid);
            func.blocks[bb.idx()].insts.insert(0, zero_iid);
            u32_params.push((bb, pval, unboxed_param, zero_iid, box_iid));
        } else {
            let box_op = match eff_kind {
                ParamKind::Int32 => Op::BoxI32 { val: unboxed_param },
                ParamKind::Bool => Op::BoxBool { val: unboxed_param },
                _ => Op::BoxF64 { val: unboxed_param },
            };
            let box_iid = InstId(func.insts.len() as u32);
            func.insts.push(crate::ir::Inst {
                op: box_op,
                result: pval,
                bytecode_pc: pc,
            });
            func.values[pval.idx()].def_inst = box_iid;
            func.values[pval.idx()].param_index = u16::MAX;
            func.values[pval.idx()].ty = new_ty;
            func.blocks[bb.idx()].insts.insert(0, box_iid);
        }
        unboxed_of.insert(pval, (unboxed_param, eff_kind));
    }

    if unboxed_of.is_empty() {
        return false;
    }

    // 4. Rewrite every incoming edge argument for all unboxed params!
    for &(bb, pi, pval, _) in &all_params {
        let Some(&(_unboxed_param, eff_kind)) = unboxed_of.get(&pval) else {
            continue;
        };
        let pc = func.blocks[bb.idx()].bytecode_pc;
        let preds = func.blocks[bb.idx()].preds.clone();
        for pred in preds {
            if !reachable[pred.idx()] {
                continue;
            }
            let Some(&last_iid) = func.blocks[pred.idx()].insts.last() else {
                continue;
            };
            let unwrap_arg = |f: &mut TurboFunc, arg: ValueId| -> ValueId {
                // If `arg` was itself one of the unboxed BlockParams, its `def_inst` is now
                // `BoxI32(u)`, `UshrI32ToVal(u, 0)`, or `BoxF64(u)` — handled uniformly right here!
                let di = f.values[arg.idx()].def_inst;
                match f.insts[di.idx()].op {
                    Op::BoxI32 { val: inner } => {
                        if matches!(eff_kind, ParamKind::Int32 | ParamKind::Uint32) {
                            inner
                        } else {
                            let iv = f.values[inner.idx()];
                            if iv.def_inst != InstId::INVALID {
                                if let Op::ConstI32(c) = f.insts[iv.def_inst.idx()].op {
                                    return insert_before_terminator(
                                        f,
                                        pred,
                                        Op::ConstF64((c as f64).to_bits()),
                                        pc,
                                    );
                                }
                            }
                            insert_before_terminator(f, pred, Op::I32ToF64 { val: inner }, pc)
                        }
                    }
                    Op::UshrI32ToVal { a, .. } => {
                        if eff_kind == ParamKind::Uint32 {
                            a
                        } else {
                            debug_assert_eq!(eff_kind, ParamKind::Float64);
                            let iv = f.values[a.idx()];
                            if iv.def_inst != InstId::INVALID {
                                if let Op::ConstI32(c) = f.insts[iv.def_inst.idx()].op {
                                    return insert_before_terminator(
                                        f,
                                        pred,
                                        Op::ConstF64(((c as u32) as f64).to_bits()),
                                        pc,
                                    );
                                }
                            }
                            insert_before_terminator(f, pred, Op::U32ToF64 { val: a }, pc)
                        }
                    }
                    Op::BoxF64 { val: inner } => {
                        if eff_kind == ParamKind::Uint32 {
                            let iv = f.values[inner.idx()];
                            if iv.def_inst != InstId::INVALID {
                                if let Op::ConstF64(bits) = f.insts[iv.def_inst.idx()].op {
                                    let u = f64::from_bits(bits) as u32;
                                    return insert_before_terminator(
                                        f,
                                        pred,
                                        Op::ConstI32(u as i32),
                                        pc,
                                    );
                                }
                            }
                            unreachable!("verified Uint32 BoxF64 arg is u32 integer constant")
                        } else {
                            inner
                        }
                    }
                    Op::BoxBool { val: inner } => inner,
                    Op::ConstTagged(bits)
                        if eff_kind == ParamKind::Bool
                            && (bits == kodra_vm::Value::TRUE.bits()
                                || bits == kodra_vm::Value::FALSE.bits()) =>
                    {
                        insert_before_terminator(
                            f,
                            pred,
                            Op::ConstBool(bits == kodra_vm::Value::TRUE.bits()),
                            pc,
                        )
                    }
                    _ => unreachable!("verified all incoming args are boxed numeric/bool"),
                }
            };

            let op = func.insts[last_iid.idx()].op;
            match op {
                Op::Jump { target, args } if target == bb => {
                    let old = func.value_list(args)[pi];
                    let new_v = unwrap_arg(func, old);
                    func.value_list_mut(args)[pi] = new_v;
                }
                Op::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    if then_bb == bb {
                        let old = func.value_list(then_args)[pi];
                        let new_v = unwrap_arg(func, old);
                        func.value_list_mut(then_args)[pi] = new_v;
                    }
                    if else_bb == bb {
                        let old = func.value_list(else_args)[pi];
                        let new_v = unwrap_arg(func, old);
                        func.value_list_mut(else_args)[pi] = new_v;
                    }
                }
                Op::ShapeSwitch {
                    cases,
                    default_bb,
                    default_args,
                    ..
                } => {
                    let s = cases.start as usize;
                    let e = s + cases.len as usize;
                    for ci in s..e {
                        if func.shape_cases[ci].target == bb {
                            let rng = func.shape_cases[ci].args;
                            let old = func.value_list(rng)[pi];
                            let new_v = unwrap_arg(func, old);
                            func.value_list_mut(rng)[pi] = new_v;
                        }
                    }
                    if default_bb == bb {
                        let old = func.value_list(default_args)[pi];
                        let new_v = unwrap_arg(func, old);
                        func.value_list_mut(default_args)[pi] = new_v;
                    }
                }
                _ => {}
            }
        }
    }
    // 5. For every unboxed `Uint32` loop phi:
    //    - Rewrite `DeoptState` entries `(vreg, pval)` -> `(vreg, unboxed_param)` AND loop-latch
    //      `UshrI32ToVal(a, 0)` entries -> `(vreg, a)` + `mark_deopt_vreg_u32` so `GcSafepoint`
    //      never keeps `UshrI32ToVal` alive inside the hot loop!
    //    - Fold `TruncToI32(pval)` -> `unboxed_param` immediately.
    //    - If every remaining use of `pval` resides in a single lower-loop-depth block `exit_bb`
    //      (e.g. `return h` after the hash loop!), sink `ConstI32(0)` + `UshrI32ToVal` into `exit_bb`
    //      so ZERO `UshrI32ToVal` / 50%-mispredicted sign branches run inside the loop!
    if !u32_params.is_empty() {
        let mut u32_deopt_rewrites: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &(_bb, pval, unboxed_param, _, _) in &u32_params {
            u32_deopt_rewrites.insert(pval, unboxed_param);
        }
        for &(_, _, pval, ref inc) in &all_params {
            if param_kind[&pval] == ParamKind::Uint32 {
                for &arg in inc {
                    if let Some(Op::UshrI32ToVal { a, b }) = def_op(func, arg) {
                        if matches!(def_op(func, b), Some(Op::ConstI32(0))) && !forbid_u32.contains(&arg) {
                            u32_deopt_rewrites.insert(arg, a);
                        }
                    }
                }
            }
        }
        for did in 0..func.deopts.len() {
            let mut marked_vregs: Vec<u16> = Vec::new();
            for (vreg, v) in &mut func.deopts[did].vregs {
                if let Some(&raw_u32) = u32_deopt_rewrites.get(v) {
                    *v = raw_u32;
                    marked_vregs.push(*vreg);
                }
            }
            for vr in marked_vregs {
                func.mark_deopt_vreg_u32(DeoptId(did as u32), vr);
            }
        }
        let mut trunc_subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for &(_bb, pval, unboxed_param, _, _) in &u32_params {
            for &rbb in &rpo {
                for &iid in &func.blocks[rbb.idx()].insts {
                    if let Op::TruncToI32 { val, .. } = func.insts[iid.idx()].op {
                        if val == pval {
                            trunc_subst.insert(func.insts[iid.idx()].result, unboxed_param);
                        }
                    }
                }
            }
        }
        if !trunc_subst.is_empty() {
            apply_value_subst(func, &trunc_subst);
            for &rbb in &rpo {
                func.blocks[rbb.idx()].insts.retain(|&iid| {
                    let res = func.insts[iid.idx()].result;
                    !(res.is_valid() && trunc_subst.contains_key(&res))
                });
            }
        }
        let (idom_sink, rpo_sink) = compute_domtree(func);
        for &(bb, pval, _unboxed_param, zero_iid, box_iid) in &u32_params {
            let mut use_block: Option<BlockId> = None;
            let mut single_block = true;
            for &rbb in &rpo_sink {
                for &iid in &func.blocks[rbb.idx()].insts {
                    if iid == zero_iid || iid == box_iid {
                        continue;
                    }
                    let mut uses_p = false;
                    func.for_each_use(iid, true, |v| {
                        if v == pval {
                            uses_p = true;
                        }
                    });
                    if uses_p {
                        match use_block {
                            None => use_block = Some(rbb),
                            Some(prev) if prev == rbb => {}
                            Some(_) => {
                                single_block = false;
                                break;
                            }
                        }
                    }
                }
                if !single_block {
                    break;
                }
            }
            if single_block {
                if let Some(exit_bb) = use_block {
                    if exit_bb != bb
                        && func.blocks[exit_bb.idx()].loop_depth < func.blocks[bb.idx()].loop_depth
                        && dominates(&idom_sink, bb, exit_bb)
                    {
                        func.blocks[bb.idx()]
                            .insts
                            .retain(|&id| id != zero_iid && id != box_iid);
                        let zres = func.insts[zero_iid.idx()].result;
                        func.values[zres.idx()].def_block = exit_bb;
                        func.values[pval.idx()].def_block = exit_bb;
                        func.blocks[exit_bb.idx()].insts.insert(0, box_iid);
                        func.blocks[exit_bb.idx()].insts.insert(0, zero_iid);
                    }
                }
            }
        }
    }
    let _ = insert_at_block_start;
    true
}

/// Upgrade generic JS ops (`GenericAdd`, `GenericLt/Lte/Gt/Gte`, `GenericStrictEq/Neq`,
/// `GetElemGeneric`) into native unboxed `Int32`/`Float64`/`LoadArrayElem` ops once earlier
/// unboxing and dominator passes expose their operand types / dominating `GuardDenseArray`!
fn specialize_generic_ops(func: &mut TurboFunc) -> bool {
    let dom = DomTree::compute(func);
    let rpo = &dom.rpo;
    let mut reachable = vec![false; func.blocks.len()];
    for &bb in rpo {
        reachable[bb.idx()] = true;
    }

    // Track `BoxI32` (and constant `BoxI32(ConstI32(k))`!), `BoxF64`, strings, and dense arrays!
    let mut i32_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut const_i32_vals: FxHashMap<ValueId, i32> = FxHashMap::default();
    let mut numeric_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut str_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut guard_obj_ptr_of: FxHashMap<ValueId, (ValueId, BlockId)> = FxHashMap::default();
    let mut dense_array_block: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    let mut branch_numeric_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let mut branch_str_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();

    for &bb in rpo {
        if let Some(&last_iid) = func.blocks[bb.idx()].insts.last() {
            if let Op::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } = func.insts[last_iid.idx()].op
            {
                if then_bb != else_bb {
                    match def_op(func, cond) {
                        Some(Op::IsTypeof {
                            val,
                            tag: crate::ir::TypeofTag::Number,
                            negate,
                        }) => {
                            let proven_bb = if negate { else_bb } else { then_bb };
                            if func.blocks[proven_bb.idx()].preds.len() == 1 {
                                branch_numeric_blocks.entry(val).or_default().push(proven_bb);
                            }
                        }
                        Some(Op::IsTypeof {
                            val,
                            tag: crate::ir::TypeofTag::String,
                            negate,
                        }) => {
                            let proven_bb = if negate { else_bb } else { then_bb };
                            if func.blocks[proven_bb.idx()].preds.len() == 1 {
                                branch_str_blocks.entry(val).or_default().push(proven_bb);
                            }
                        }
                        Some(Op::IsNumberPred { val, .. }) => {
                            if func.blocks[then_bb.idx()].preds.len() == 1 {
                                branch_numeric_blocks.entry(val).or_default().push(then_bb);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for &iid in &func.blocks[bb.idx()].insts {
            let inst = func.insts[iid.idx()];
            match inst.op {
                Op::BoxI32 { val: inner } => {
                    i32_vals.insert(inst.result);
                    numeric_vals.insert(inst.result);
                    if let Some(Op::ConstI32(imm)) = def_op(func, inner) {
                        const_i32_vals.insert(inst.result, imm);
                    }
                }
                Op::BoxF64 { .. } => {
                    numeric_vals.insert(inst.result);
                }
                Op::LoadConstStr { .. } | Op::GenericTypeof { .. } => {
                    str_vals.insert(inst.result);
                }
                Op::ConstTagged(bits) if (bits >> 48) == (kodra_vm::TAG_STR >> 48) => {
                    str_vals.insert(inst.result);
                }
                Op::GuardObjPtr { val, .. } => {
                    guard_obj_ptr_of.entry(val).or_insert((inst.result, bb));
                }
                Op::GuardDenseArray { obj_ptr, .. } => {
                    dense_array_block.entry(obj_ptr).or_insert(bb);
                }
                _ => {}
            }
        }
    }
    for &bb in rpo {
        for (pi, &p) in func.blocks[bb.idx()].params.iter().enumerate() {
            if func.values[p.idx()].repr != Repr::Tagged {
                continue;
            }
            let incoming = collect_incoming_args_for_param(func, &reachable, bb, pi);
            if incoming.iter().any(|&(_, a)| a != p && numeric_vals.contains(&a)) {
                numeric_vals.insert(p);
            }
        }
    }

    let mut i32_demanded: FxHashSet<ValueId> = FxHashSet::default();
    let mut numeric_demanded: FxHashSet<ValueId> = FxHashSet::default();
    let mut guarded_numeric_block: FxHashMap<ValueId, BlockId> = FxHashMap::default();
    for &bb in rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            match func.insts[iid.idx()].op {
                Op::GuardI32 { val, .. } => {
                    i32_demanded.insert(val);
                    numeric_demanded.insert(val);
                    guarded_numeric_block.entry(val).or_insert(bb);
                }
                Op::GuardNumberAsF64 { val, .. } => {
                    numeric_demanded.insert(val);
                    guarded_numeric_block.entry(val).or_insert(bb);
                }
                _ => {}
            }
        }
    }
    let is_dom_numeric = |v: ValueId, bb: BlockId| -> bool {
        numeric_vals.contains(&v)
            || guarded_numeric_block
                .get(&v)
                .is_some_and(|&gbb| dom.dominates(gbb, bb))
            || branch_numeric_blocks
                .get(&v)
                .is_some_and(|bbs| bbs.iter().any(|&pbb| dom.dominates(pbb, bb)))
    };
    let is_dom_str = |v: ValueId, bb: BlockId| -> bool {
        str_vals.contains(&v)
            || branch_str_blocks
                .get(&v)
                .is_some_and(|bbs| bbs.iter().any(|&pbb| dom.dominates(pbb, bb)))
    };
    let is_upvalue_load = |f: &TurboFunc, v: ValueId| -> bool {
        matches!(
            def_op(f, v),
            Some(
                Op::LoadUpvalue { .. }
                    | Op::LoadClosedUpvalue { .. }
                    | Op::LoadCalleeUpvalue { .. }
            )
        )
    };
    let is_box_f64 = |f: &TurboFunc, v: ValueId| -> bool {
        matches!(def_op(f, v), Some(Op::BoxF64 { .. }))
    };

    let push_new = |f: &mut TurboFunc, bb: BlockId, pc: u32, op: Op, out: &mut Vec<InstId>| -> ValueId {
        let repr = op.result_repr();
        let nid = InstId(f.insts.len() as u32);
        let res = if repr == Repr::Void {
            ValueId::INVALID
        } else {
            let vid = ValueId(f.values.len() as u32);
            let ty = match repr {
                Repr::Float64 => ValueType::Number,
                Repr::Int32 => ValueType::Int32,
                Repr::Bool => ValueType::Bool,
                Repr::ObjPtr => ValueType::Object,
                _ => ValueType::Any,
            };
            f.values.push(crate::ir::ValueInfo {
                repr,
                ty,
                def_inst: nid,
                def_block: bb,
                param_index: u16::MAX,
            });
            vid
        };
        f.insts.push(crate::ir::Inst {
            op,
            result: res,
            bytecode_pc: pc,
        });
        out.push(nid);
        res
    };

    let mut changed = false;
    for &bb in rpo {
        let in_loop = func.blocks[bb.idx()].loop_depth > 0;
        let old_insts = func.blocks[bb.idx()].insts.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len() + 6);
        for iid in old_insts {
            let inst = func.insts[iid.idx()];
            let pc = inst.bytecode_pc;
            match inst.op {
                // 1a. GenericAdd demanded as Int32 (e.g. `(depth + seed) % 3` in `buildAst`!) ->
                //     keep in `Int32` (`AddI32Checked + BoxI32`) instead of widening to `BoxF64`!
                Op::GenericAdd { a, b, deopt, .. }
                    if deopt.is_some()
                        && !is_dom_str(a, bb)
                        && !is_dom_str(b, bb)
                        && i32_demanded.contains(&inst.result) =>
                {
                    let ai = push_new(func, bb, pc, Op::GuardI32 { val: a, deopt }, &mut new_insts);
                    let bi = push_new(func, bb, pc, Op::GuardI32 { val: b, deopt }, &mut new_insts);
                    let sum = push_new(
                        func,
                        bb,
                        pc,
                        Op::AddI32Checked { a: ai, b: bi, deopt },
                        &mut new_insts,
                    );
                    func.insts[iid.idx()].op = Op::BoxI32 { val: sum };
                    func.values[inst.result.idx()].ty = ValueType::Int32;
                    new_insts.push(iid);
                    changed = true;
                    continue;
                }
                // 1b. GenericAdd -> unboxed AddF64 when both sides are numeric, result is demanded
                // numeric, inside a hot numeric loop, or F64 + captured numeric upvalue (`amt + fee`)!
                Op::GenericAdd { a, b, deopt, .. }
                    if deopt.is_some()
                        && !is_dom_str(a, bb)
                        && !is_dom_str(b, bb)
                        && ((is_dom_numeric(a, bb) && is_dom_numeric(b, bb))
                            || numeric_demanded.contains(&inst.result)
                            || (in_loop && (is_dom_numeric(a, bb) || is_dom_numeric(b, bb)))
                            || (is_box_f64(func, a) && is_upvalue_load(func, b))
                            || (is_box_f64(func, b) && is_upvalue_load(func, a))) =>
                {
                    let af = push_new(func, bb, pc, Op::GuardNumberAsF64 { val: a, deopt }, &mut new_insts);
                    let bf = push_new(func, bb, pc, Op::GuardNumberAsF64 { val: b, deopt }, &mut new_insts);
                    let sum = push_new(func, bb, pc, Op::AddF64 { a: af, b: bf }, &mut new_insts);
                    func.insts[iid.idx()].op = Op::BoxF64 { val: sum };
                    func.values[inst.result.idx()].ty = ValueType::Number;
                    new_insts.push(iid);
                    changed = true;
                    continue;
                }
                // 2. GenericLt/Lte/Gt/Gte -> CmpI32 or CmpF64 when both sides are numeric, inside
                // a hot numeric loop, or numeric vs captured upvalue (`amt >= discountThreshold`)!
                Op::GenericLt { a, b, deopt, .. }
                | Op::GenericLte { a, b, deopt, .. }
                | Op::GenericGt { a, b, deopt, .. }
                | Op::GenericGte { a, b, deopt, .. }
                    if deopt.is_some()
                        && !is_dom_str(a, bb)
                        && !is_dom_str(b, bb)
                        && ((is_dom_numeric(a, bb) && is_dom_numeric(b, bb))
                            || (in_loop && (is_dom_numeric(a, bb) || is_dom_numeric(b, bb)))
                            || (is_dom_numeric(a, bb) && is_upvalue_load(func, b))
                            || (is_dom_numeric(b, bb) && is_upvalue_load(func, a))
                            || (is_dom_numeric(a, bb)
                                && matches!(
                                    def_op(func, b),
                                    Some(Op::LoadOwnInline { .. } | Op::LoadOwnOverflow { .. })
                                ))
                            || (is_dom_numeric(b, bb)
                                && matches!(
                                    def_op(func, a),
                                    Some(Op::LoadOwnInline { .. } | Op::LoadOwnOverflow { .. })
                                ))) =>
                {
                    let cmp_val = if i32_vals.contains(&a) && i32_vals.contains(&b) {
                        let ai = push_new(func, bb, pc, Op::GuardI32 { val: a, deopt }, &mut new_insts);
                        let bi = push_new(func, bb, pc, Op::GuardI32 { val: b, deopt }, &mut new_insts);
                        let cc = match inst.op {
                            Op::GenericLt { .. } => IntCc::Lt,
                            Op::GenericLte { .. } => IntCc::Le,
                            Op::GenericGt { .. } => IntCc::Gt,
                            _ => IntCc::Ge,
                        };
                        push_new(func, bb, pc, Op::CmpI32 { cc, a: ai, b: bi }, &mut new_insts)
                    } else {
                        let af = push_new(func, bb, pc, Op::GuardNumberAsF64 { val: a, deopt }, &mut new_insts);
                        let bf = push_new(func, bb, pc, Op::GuardNumberAsF64 { val: b, deopt }, &mut new_insts);
                        let cc = match inst.op {
                            Op::GenericLt { .. } => FloatCc::Lt,
                            Op::GenericLte { .. } => FloatCc::Le,
                            Op::GenericGt { .. } => FloatCc::Gt,
                            _ => FloatCc::Ge,
                        };
                        push_new(func, bb, pc, Op::CmpF64 { cc, a: af, b: bf }, &mut new_insts)
                    };
                    func.insts[iid.idx()].op = Op::BoxBool { val: cmp_val };
                    func.values[inst.result.idx()].ty = ValueType::Bool;
                    new_insts.push(iid);
                    changed = true;
                    continue;
                }
                // 3a. GenericStrictEq/Neq -> CmpI32 when BOTH sides are proven Int32!
                Op::GenericStrictEq { a, b, deopt } | Op::GenericStrictNeq { a, b, deopt }
                    if deopt.is_some() && i32_vals.contains(&a) && i32_vals.contains(&b) =>
                {
                    let is_eq = matches!(inst.op, Op::GenericStrictEq { .. });
                    let ai = push_new(func, bb, pc, Op::GuardI32 { val: a, deopt }, &mut new_insts);
                    let bi = push_new(func, bb, pc, Op::GuardI32 { val: b, deopt }, &mut new_insts);
                    let cc = if is_eq { IntCc::Eq } else { IntCc::Ne };
                    let cmp_val = push_new(func, bb, pc, Op::CmpI32 { cc, a: ai, b: bi }, &mut new_insts);
                    func.insts[iid.idx()].op = Op::BoxBool { val: cmp_val };
                    func.values[inst.result.idx()].ty = ValueType::Bool;
                    new_insts.push(iid);
                    changed = true;
                    continue;
                }
                // 3b. Zero-deopt, zero-C-ABI `StrictEqConstI32` when ONE side is a constant `Int32`!
                // (Fast 4-instruction x64 check for `this.settled === 1` & 38-case `switch(code)`!)
                Op::GenericStrictEq { a, b, .. } | Op::GenericStrictNeq { a, b, .. }
                    if const_i32_vals.contains_key(&a) || const_i32_vals.contains_key(&b) =>
                {
                    let invert = matches!(inst.op, Op::GenericStrictNeq { .. });
                    let (val, imm) = if let Some(&imm) = const_i32_vals.get(&b) {
                        (a, imm)
                    } else {
                        (b, const_i32_vals[&a])
                    };
                    let cmp_val = push_new(
                        func,
                        bb,
                        pc,
                        Op::StrictEqConstI32 { val, imm, invert },
                        &mut new_insts,
                    );
                    func.insts[iid.idx()].op = Op::BoxBool { val: cmp_val };
                    func.values[inst.result.idx()].ty = ValueType::Bool;
                    new_insts.push(iid);
                    changed = true;
                    continue;
                }
                // 4. GetElemGeneric(arr, BoxI32(i)) where `arr` has dominating GuardDenseArray -> LoadArrayElem!
                Op::GetElemGeneric { obj, key, deopt }
                    if deopt.is_some() && i32_vals.contains(&key) =>
                {
                    if let Some(&(obj_ptr, ptr_bb)) = guard_obj_ptr_of.get(&obj) {
                        if let Some(&da_bb) = dense_array_block.get(&obj_ptr) {
                            if dom.dominates(ptr_bb, bb) && dom.dominates(da_bb, bb) {
                                let ki = push_new(
                                    func,
                                    bb,
                                    pc,
                                    Op::GuardI32 { val: key, deopt },
                                    &mut new_insts,
                                );
                                func.insts[iid.idx()].op = Op::LoadArrayElem {
                                    obj_ptr,
                                    idx: ki,
                                    deopt,
                                };
                                new_insts.push(iid);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
                _ => {}
            }
            new_insts.push(iid);
        }
        func.blocks[bb.idx()].insts = new_insts;
    }
    changed
}

/// Value-numbering key for pure ops & guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GvnKey {
    ConstTagged(u64),
    ConstI32(i32),
    ConstF64(u64),
    ConstBool(bool),
    LoadThis,
    LoadArg(u16),
    LoadConstStr(u32, u32),
    GuardI32(ValueId),
    GuardNumberAsF64(ValueId),
    GuardObjPtr(ValueId),
    GuardStr(ValueId),
    TruncToI32(ValueId),
    I32ToF64(ValueId),
    U32ToF64(ValueId),
    BoxI32(ValueId),
    BoxF64(ValueId),
    BoxBool(ValueId),
    AddI32Wrap(ValueId, ValueId),
    AddF64(ValueId, ValueId),
    SubF64(ValueId, ValueId),
    MulF64(ValueId, ValueId),
    DivF64(ValueId, ValueId),
    NegF64(ValueId),
    CmpI32(IntCc, ValueId, ValueId),
    StrictEqConstI32(ValueId, i32, bool),
    IsTypeof(ValueId, crate::ir::TypeofTag, bool),
    IsNumberPred(ValueId, NumPred),
    CmpF64(FloatCc, ValueId, ValueId),
}

/// Heap-read value numbering key (invalidated cleanly on writes/calls).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HeapKey {
    OwnInline(ValueId, i32),
    OwnOverflow(ValueId, u32),
    ProtoInline(u32, i32),
    ProtoOverflow(u32, u32),
    ArrayLen(ValueId),
    ObjLength(ValueId),
    Upvalue(u16),
    ClosedUpvalue(u32),
    CalleeUpvalue(ValueId, u16),
    GlobalSlot(kodra_ast::Atom),
}

/// Scoped facts propagated down the dominator tree in Pass 4.
#[derive(Clone, Default)]
struct DomFacts {
    pure_gvn: FxHashMap<GvnKey, ValueId>,
    heap_gvn: FxHashMap<HeapKey, ValueId>,
    known_shapes: FxHashMap<ValueId, u32>,
    known_dense_arrays: FxHashSet<ValueId>,
    known_prims: FxHashSet<ValueId>,
    known_bool_vals: FxHashMap<ValueId, bool>,
    known_non_nullish: FxHashSet<ValueId>,
    proto_epoch_checked: Option<u64>,
    exact_bits_checked: FxHashSet<(ValueId, u64)>,
    closure_chunk_checked: FxHashSet<(ValueId, u32)>,
}

/// Returns `true` iff `op` is a `CallFastNative` to a strictly read-only builtin whose callee
/// identity is proven by `facts.exact_bits_checked` (never mutates heap, shapes, or prototypes!).
#[inline]
fn is_proven_readonly_fast_native(op: Op, facts: &DomFacts) -> bool {
    if let Op::CallFastNative {
        callee,
        expected_oid,
        fn_addr,
        ..
    } = op
    {
        use kodra_vm::jit_fastpaths as fp;
        let readonly = fn_addr == (fp::jit_set_has_fast as *const () as usize)
            || fn_addr == (fp::jit_map_get_fast as *const () as usize)
            || fn_addr == (fp::jit_map_has_fast as *const () as usize)
            || fn_addr == (fp::jit_array_is_array_fast as *const () as usize)
            || fn_addr == (crate::codegen::turbo_num_is_integer_fast as *const () as usize)
            || fn_addr == (crate::codegen::turbo_num_is_safe_integer_fast as *const () as usize)
            || fn_addr == (crate::codegen::turbo_num_is_nan_fast as *const () as usize)
            || fn_addr == (crate::codegen::turbo_num_is_finite_fast as *const () as usize);
        if readonly {
            let expected = kodra_vm::Value::from_obj_id(expected_oid).bits();
            return facts.exact_bits_checked.contains(&(callee, expected));
        }
    }
    false
}

/// Returns `true` iff `op` is a proven `Array.prototype.push` onto a fresh local dense array
/// with NO `Array.prototype`/`Object.prototype` accessors (protected by a dominating `GuardProtoEpoch`),
/// so it only modifies that array's length/elements and NEVER invokes user setters!
#[inline]
fn is_proven_dense_array_push(func: &TurboFunc, op: Op, facts: &DomFacts) -> bool {
    if func.array_or_obj_proto_has_accessor || facts.proto_epoch_checked.is_none() {
        return false;
    }
    if let Op::CallFastNative {
        callee,
        expected_oid,
        this_val,
        fn_addr,
        ..
    } = op
    {
        let push_addr = kodra_vm::jit_fastpaths::jit_array_push1_fast as *const () as usize;
        if fn_addr == push_addr {
            let expected = kodra_vm::Value::from_obj_id(expected_oid).bits();
            if facts.exact_bits_checked.contains(&(callee, expected))
                && matches!(
                    def_op(func, this_val),
                    Some(
                        Op::NewEmptyArray
                            | Op::NewArray { .. }
                            | Op::EnsureArrayMaterialized { .. }
                    )
                )
            {
                return true;
            }
        }
    }
    false
}

/// Conservatively checks whether `op` can EVER mutate an existing plain object's `ShapeId`
/// (used to separate shape invalidation from heap invalidation across diamond joins!).
#[inline]
fn op_may_mutate_existing_shapes(func: &TurboFunc, op: Op) -> bool {
    match op {
        Op::GcSafepoint { .. }
        | Op::NewObject
        | Op::NewObjectLiteral { .. }
        | Op::NewEmptyArray
        | Op::NewArray { .. }
        | Op::EnsureArrayMaterialized { .. }
        | Op::NewRegExp { .. }
        | Op::StoreOwnInline { .. }
        | Op::StoreOwnOverflow { .. }
        | Op::StoreArrayElem { .. }
        | Op::ArrayPush { .. }
        | Op::StoreUpvalue { .. }
        | Op::StoreCalleeUpvalue { .. } => false,
        Op::CallFastNative {
            this_val, fn_addr, ..
        } => {
            use kodra_vm::jit_fastpaths as fp;
            let readonly = fn_addr == (fp::jit_set_has_fast as *const () as usize)
                || fn_addr == (fp::jit_map_get_fast as *const () as usize)
                || fn_addr == (fp::jit_map_has_fast as *const () as usize)
                || fn_addr == (fp::jit_array_is_array_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_integer_fast as *const () as usize)
                || fn_addr
                    == (crate::codegen::turbo_num_is_safe_integer_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_nan_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_finite_fast as *const () as usize);
            let local_push = fn_addr == (fp::jit_array_push1_fast as *const () as usize)
                && matches!(
                    def_op(func, this_val),
                    Some(
                        Op::NewEmptyArray
                            | Op::NewArray { .. }
                            | Op::EnsureArrayMaterialized { .. }
                    )
                );
            // Note: only shape-safe if preceded by `GuardExactBits` in the function; verified conservatively
            // below via `has_exact_guard` check!
            !(readonly || local_push)
        }
        _ if op.is_terminator() => false,
        _ => matches!(op.side_effect(), SideEffect::CallOrControl),
    }
}

/// Pass 4: Dominator-Tree GVN, Global Guard/Shape Elimination, Box/Unbox Folding & Load-Store Forwarding.
pub fn gvn_and_guards(func: &mut TurboFunc) {
    let dom = DomTree::compute(func);
    let idom = &dom.idom;
    let rpo = &dom.rpo;
    if rpo.is_empty() {
        return;
    }

    // Build dominator tree children lists.
    let nb = func.blocks.len();
    let mut dom_children: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
    for &bb in rpo {
        if bb != BlockId::ENTRY {
            let p = idom[bb.idx()];
            if p != BlockId::INVALID {
                dom_children[p.idx()].push(bb);
            }
        }
    }

    // Identify single-predecessor ShapeSwitch and Branch arm blocks so we can seed dominated
    // shape / boolean / non-nullish facts!
    let mut switch_arm_shape: FxHashMap<BlockId, (ValueId, u32)> = FxHashMap::default();
    let mut branch_arm_cond: FxHashMap<BlockId, (ValueId, bool)> = FxHashMap::default();
    for &bb in rpo {
        let Some(&last_iid) = func.blocks[bb.idx()].insts.last() else {
            continue;
        };
        match func.insts[last_iid.idx()].op {
            Op::ShapeSwitch { obj_ptr, cases, .. } => {
                for c in func.shape_case_slice(cases) {
                    if func.blocks[c.target.idx()].preds.len() == 1 {
                        switch_arm_shape.insert(c.target, (obj_ptr, c.shape_id));
                    }
                }
            }
            Op::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } if then_bb != else_bb => {
                if func.blocks[then_bb.idx()].preds.len() == 1 {
                    branch_arm_cond.insert(then_bb, (cond, true));
                }
                if func.blocks[else_bb.idx()].preds.len() == 1 {
                    branch_arm_cond.insert(else_bb, (cond, false));
                }
            }
            _ => {}
        }
    }

    // Precompute per-site `SetPropGeneric { fresh_plain >= 1 }` and `DefinePropGeneric`
    // instructions whose receiver is a fresh `Op::NewObject` with NO preceding escape along any
    // CFG path to that site!
    let mut safe_fresh_set_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut safe_fresh_define_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut unobserved_fresh_plain: FxHashSet<ValueId> = FxHashSet::default();
    {
        let mut fresh_cands: FxHashMap<ValueId, (BlockId, usize)> = FxHashMap::default();
        for &bb in rpo {
            for (pos, &iid) in func.blocks[bb.idx()].insts.iter().enumerate() {
                if matches!(func.insts[iid.idx()].op, Op::NewObject) {
                    let r = func.insts[iid.idx()].result;
                    if r.is_valid() {
                        fresh_cands.insert(r, (bb, pos));
                    }
                }
            }
        }
        if !fresh_cands.is_empty() {
            // Propagate fresh `NewObject` roots across SSA `BlockParam` edge copies so passing
            // `newResult` through a diamond/loop terminator (`Jump`/`Branch`/`ShapeSwitch`) is NOT
            // misclassified as a JS escape (only real non-terminator uses escape!).
            let mut alias_to_root: FxHashMap<ValueId, ValueId> = fresh_cands
                .keys()
                .map(|&v| (v, v))
                .collect();
            for _ in 0..4 {
                let mut grew = false;
                for &bb in rpo {
                    let Some(&last_iid) = func.blocks[bb.idx()].insts.last() else {
                        continue;
                    };
                    let mut check_edge = |target: BlockId, args: ValueRange| {
                        let params = &func.blocks[target.idx()].params;
                        let avals = func.value_list(args);
                        for (&p, &a) in params.iter().zip(avals.iter()) {
                            if let Some(&root) = alias_to_root.get(&a) {
                                if !alias_to_root.contains_key(&p) {
                                    alias_to_root.insert(p, root);
                                    grew = true;
                                }
                            }
                        }
                    };
                    match func.insts[last_iid.idx()].op {
                        Op::Jump { target, args } => check_edge(target, args),
                        Op::Branch {
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                            ..
                        } => {
                            check_edge(then_bb, then_args);
                            check_edge(else_bb, else_args);
                        }
                        Op::ShapeSwitch {
                            cases,
                            default_bb,
                            default_args,
                            ..
                        } => {
                            for c in func.shape_case_slice(cases) {
                                check_edge(c.target, c.args);
                            }
                            check_edge(default_bb, default_args);
                        }
                        _ => {}
                    }
                }
                if !grew {
                    break;
                }
            }
            let mut set_sites: FxHashMap<ValueId, Vec<(BlockId, usize, InstId, bool)>> =
                FxHashMap::default();
            let mut escape_sites: FxHashMap<ValueId, Vec<(BlockId, usize)>> = FxHashMap::default();
            let mut has_obj_ptr: FxHashSet<ValueId> = FxHashSet::default();
            for &bb in rpo {
                for (pos, &iid) in func.blocks[bb.idx()].insts.iter().enumerate() {
                    let op = func.insts[iid.idx()].op;
                    if let Op::GuardObjPtr { val, .. } = op {
                        if let Some(&root) = alias_to_root.get(&val) {
                            has_obj_ptr.insert(root);
                        }
                    }
                    if let Op::SetPropGeneric {
                        obj,
                        val,
                        fresh_plain,
                        ..
                    } = op
                    {
                        if fresh_plain >= 1 {
                            if let Some(&root) = alias_to_root.get(&obj) {
                                // Only promote when `obj` itself is the `NewObject` root (post-collapse).
                                if obj == root {
                                    set_sites.entry(root).or_default().push((bb, pos, iid, false));
                                }
                                if let Some(&vroot) = alias_to_root.get(&val) {
                                    escape_sites.entry(vroot).or_default().push((bb, pos));
                                }
                                continue;
                            }
                        }
                    }
                    if let Op::DefinePropGeneric { obj, val, .. } = op {
                        if let Some(&root) = alias_to_root.get(&obj) {
                            if obj == root {
                                set_sites.entry(root).or_default().push((bb, pos, iid, true));
                            }
                            if let Some(&vroot) = alias_to_root.get(&val) {
                                escape_sites.entry(vroot).or_default().push((bb, pos));
                            }
                            continue;
                        }
                    }
                    // SSA edge-arg forwarding in `Jump`/`Branch`/`ShapeSwitch` is NOT a JS escape!
                    if matches!(
                        op,
                        Op::Jump { .. } | Op::Branch { .. } | Op::ShapeSwitch { .. }
                    ) {
                        continue;
                    }
                    func.for_each_use(iid, false, |v| {
                        if let Some(&root) = alias_to_root.get(&v) {
                            escape_sites.entry(root).or_default().push((bb, pos));
                        }
                    });
                }
            }
            for (&v_obj, sites) in &set_sites {
                let (def_bb, def_pos) = fresh_cands[&v_obj];
                let escapes = escape_sites.get(&v_obj);
                let esc_bbs: FxHashSet<BlockId> = escapes
                    .map(|escs| {
                        escs.iter()
                            .filter(|&&(eb, epos)| eb != def_bb || epos > def_pos)
                            .map(|&(eb, _)| eb)
                            .collect()
                    })
                    .unwrap_or_default();
                let mut any_safe = false;
                for &(sb, spos, siid, is_define) in sites {
                    let mut site_safe = true;
                    if let Some(escs) = escapes {
                        if escs.iter().any(|&(eb, epos)| eb == sb && epos <= spos) {
                            site_safe = false;
                        } else if sb != def_bb {
                            let mut work: Vec<BlockId> = func.blocks[sb.idx()].preds.clone();
                            let mut seen: FxHashSet<BlockId> = work.iter().copied().collect();
                            while let Some(cur) = work.pop() {
                                if esc_bbs.contains(&cur) {
                                    site_safe = false;
                                    break;
                                }
                                if cur == def_bb {
                                    continue;
                                }
                                for &p in &func.blocks[cur.idx()].preds {
                                    if idom[p.idx()] != BlockId::INVALID && seen.insert(p) {
                                        work.push(p);
                                    }
                                }
                            }
                        }
                    }
                    if site_safe {
                        if is_define {
                            safe_fresh_define_insts.insert(siid);
                        } else {
                            safe_fresh_set_insts.insert(siid);
                        }
                        any_safe = true;
                    }
                }
                if any_safe && !has_obj_ptr.contains(&v_obj) {
                    unobserved_fresh_plain.insert(v_obj);
                }
            }
        }
    }
    // Enforce soundness across ALL downstream passes (`effects::op_effects`, `licm`, `pea`):
    // promote proven escape-free `SetPropGeneric` to `2`, and retain `1` (candidate — treated
    // conservatively as `EffectMask::ALL` by `effects.rs`) so later optimization rounds can
    // still prove it once dead branches & BlockParams collapse!
    for &bb in rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            if let Op::SetPropGeneric {
                ref mut fresh_plain,
                ..
            } = func.insts[iid.idx()].op
            {
                if *fresh_plain >= 1 {
                    *fresh_plain = if safe_fresh_set_insts.contains(&iid) { 2 } else { 1 };
                }
            }
        }
    }

    // Identify merge blocks whose predecessor region since `idom[bb]` may mutate specific heap
    // regions (using true dominance for `GuardExactBits` and `GuardProtoEpoch`!).
    let mut exact_guard_locs: FxHashMap<(ValueId, u64), Vec<(BlockId, usize)>> =
        FxHashMap::default();
    let mut proto_guard_locs: Vec<(BlockId, usize)> = Vec::new();
    for &bb in rpo {
        for (pos, &iid) in func.blocks[bb.idx()].insts.iter().enumerate() {
            match func.insts[iid.idx()].op {
                Op::GuardExactBits { val, expected, .. } => {
                    exact_guard_locs
                        .entry((val, expected))
                        .or_default()
                        .push((bb, pos));
                }
                Op::GuardProtoEpoch { .. } => {
                    proto_guard_locs.push((bb, pos));
                }
                _ => {}
            }
        }
    }
    let has_dom_exact = |use_bb: BlockId, use_pos: usize, key: (ValueId, u64)| -> bool {
        exact_guard_locs.get(&key).is_some_and(|locs| {
            locs.iter().any(|&(gbb, gpos)| {
                (gbb == use_bb && gpos < use_pos)
                    || (gbb != use_bb && dom.dominates(gbb, use_bb))
            })
        })
    };
    let has_dom_proto = |use_bb: BlockId, use_pos: usize| -> bool {
        proto_guard_locs.iter().any(|&(gbb, gpos)| {
            (gbb == use_bb && gpos < use_pos)
                || (gbb != use_bb && dom.dominates(gbb, use_bb))
        })
    };
    use crate::effects::EffectMask;
    let empty_prims: FxHashSet<ValueId> = FxHashSet::default();
    let is_static_ro_native = |use_bb: BlockId, use_pos: usize, op: Op| -> bool {
        if let Op::CallFastNative {
            callee,
            expected_oid,
            fn_addr,
            ..
        } = op
        {
            use kodra_vm::jit_fastpaths as fp;
            let readonly = fn_addr == (fp::jit_set_has_fast as *const () as usize)
                || fn_addr == (fp::jit_map_get_fast as *const () as usize)
                || fn_addr == (fp::jit_map_has_fast as *const () as usize)
                || fn_addr == (fp::jit_array_is_array_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_integer_fast as *const () as usize)
                || fn_addr
                    == (crate::codegen::turbo_num_is_safe_integer_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_nan_fast as *const () as usize)
                || fn_addr == (crate::codegen::turbo_num_is_finite_fast as *const () as usize);
            if readonly {
                let exp = kodra_vm::Value::from_obj_id(expected_oid).bits();
                return has_dom_exact(use_bb, use_pos, (callee, exp));
            }
        }
        false
    };
    let is_static_dense_push = |use_bb: BlockId, use_pos: usize, op: Op| -> bool {
        if func.array_or_obj_proto_has_accessor || !has_dom_proto(use_bb, use_pos) {
            return false;
        }
        if let Op::CallFastNative {
            callee,
            expected_oid,
            this_val,
            fn_addr,
            ..
        } = op
        {
            let push_addr = kodra_vm::jit_fastpaths::jit_array_push1_fast as *const () as usize;
            if fn_addr == push_addr {
                let exp = kodra_vm::Value::from_obj_id(expected_oid).bits();
                if has_dom_exact(use_bb, use_pos, (callee, exp))
                    && matches!(
                        def_op(func, this_val),
                        Some(
                            Op::NewEmptyArray
                                | Op::NewArray { .. }
                                | Op::EnsureArrayMaterialized { .. }
                        )
                    )
                {
                    return true;
                }
            }
        }
        false
    };
    let mut block_write_mask = vec![EffectMask::NONE; nb];
    for &bb in rpo {
        let mut mask = EffectMask::NONE;
        for (pos, &iid) in func.blocks[bb.idx()].insts.iter().enumerate() {
            let op = func.insts[iid.idx()].op;
            if op.is_terminator() || matches!(op, Op::GcSafepoint { .. }) {
                continue;
            }
            let w = match op {
                Op::SetPropGeneric {
                    obj,
                    fresh_plain: 2,
                    ..
                } => {
                    if safe_fresh_set_insts.contains(&iid) && unobserved_fresh_plain.contains(&obj)
                    {
                        EffectMask::NONE
                    } else if safe_fresh_set_insts.contains(&iid) {
                        EffectMask(EffectMask::OWN_PROP.0 | EffectMask::SHAPE.0)
                    } else {
                        EffectMask::ALL
                    }
                }
                Op::DefinePropGeneric { obj, .. } if safe_fresh_define_insts.contains(&iid) => {
                    if unobserved_fresh_plain.contains(&obj) {
                        EffectMask::NONE
                    } else {
                        EffectMask(EffectMask::OWN_PROP.0 | EffectMask::SHAPE.0)
                    }
                }
                _ => {
                    let ro = is_static_ro_native(bb, pos, op);
                    let dp = is_static_dense_push(bb, pos, op);
                    crate::effects::op_effects(func, op, &empty_prims, ro, dp).writes
                }
            };
            mask = mask.union(w);
        }
        block_write_mask[bb.idx()] = mask;
    }
    let mut merge_write_mask = vec![EffectMask::NONE; nb];
    for &bb in rpo {
        if func.blocks[bb.idx()].preds.len() <= 1 {
            continue;
        }
        let d_bb = idom[bb.idx()];
        let is_loop_hdr = func.blocks[bb.idx()]
            .preds
            .iter()
            .any(|&p| idom[p.idx()] != BlockId::INVALID && dom.dominates(bb, p));
        let mut work: Vec<BlockId> = func.blocks[bb.idx()]
            .preds
            .iter()
            .copied()
            .filter(|&p| p != d_bb && idom[p.idx()] != BlockId::INVALID)
            .collect();
        let mut seen: FxHashSet<BlockId> = work.iter().copied().collect();
        let mut mask = if is_loop_hdr {
            block_write_mask[bb.idx()]
        } else {
            EffectMask::NONE
        };
        while let Some(cur) = work.pop() {
            mask = mask.union(block_write_mask[cur.idx()]);
            if mask.intersects(EffectMask::ARBITRARY) {
                break;
            }
            if is_loop_hdr && cur == bb {
                continue;
            }
            for &p in &func.blocks[cur.idx()].preds {
                if p != d_bb && idom[p.idx()] != BlockId::INVALID && seen.insert(p) {
                    work.push(p);
                }
            }
        }
        merge_write_mask[bb.idx()] = mask;
    }

    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut facts_stack: Vec<(BlockId, DomFacts)> = vec![(BlockId::ENTRY, DomFacts::default())];
    let mut any_cfg_rewritten = false;

    while let Some((bb, mut facts)) = facts_stack.pop() {
        let mw = merge_write_mask[bb.idx()];
        if mw.intersects(EffectMask::ARBITRARY) {
            facts.heap_gvn.clear();
            facts.known_shapes.clear();
            facts.known_dense_arrays.clear();
            facts.proto_epoch_checked = None;
        } else {
            if mw.intersects(EffectMask::OWN_PROP) {
                facts
                    .heap_gvn
                    .retain(|k, _| !matches!(*k, HeapKey::OwnInline(..) | HeapKey::OwnOverflow(..)));
            }
            if mw.intersects(EffectMask::ARRAY_LEN) {
                facts
                    .heap_gvn
                    .retain(|k, _| !matches!(*k, HeapKey::ArrayLen(..) | HeapKey::ObjLength(..)));
            }
            if mw.intersects(EffectMask::UPVALUE) {
                facts.heap_gvn.retain(|k, _| {
                    !matches!(
                        *k,
                        HeapKey::Upvalue(_)
                            | HeapKey::ClosedUpvalue(_)
                            | HeapKey::CalleeUpvalue(_, _)
                    )
                });
            }
            if mw.intersects(EffectMask::GLOBAL) {
                facts
                    .heap_gvn
                    .retain(|k, _| !matches!(*k, HeapKey::GlobalSlot(_)));
            }
            if mw.intersects(EffectMask::SHAPE) {
                facts.known_shapes.clear();
                facts.known_dense_arrays.clear();
            }
            if mw.intersects(EffectMask::PROTO) {
                facts.proto_epoch_checked = None;
            }
        }
        if let Some(&(ptr, sh)) = switch_arm_shape.get(&bb) {
            let ptr = resolve_subst(&subst, ptr);
            facts.known_shapes.insert(ptr, sh);
        }
        if let Some(&(cond, is_true)) = branch_arm_cond.get(&bb) {
            let cond = resolve_subst(&subst, cond);
            facts.known_bool_vals.insert(cond, is_true);
            match def_op(func, cond) {
                Some(Op::IsTypeof { val, tag, negate }) => {
                    let effective_eq = if negate { !is_true } else { is_true };
                    if effective_eq {
                        let rv = resolve_subst(&subst, val);
                        if !matches!(
                            tag,
                            crate::ir::TypeofTag::Undefined | crate::ir::TypeofTag::Object
                        ) {
                            facts.known_non_nullish.insert(rv);
                        }
                        if matches!(
                            tag,
                            crate::ir::TypeofTag::Undefined
                                | crate::ir::TypeofTag::Boolean
                                | crate::ir::TypeofTag::Number
                                | crate::ir::TypeofTag::String
                        ) {
                            facts.known_prims.insert(rv);
                        }
                    }
                }
                Some(Op::IsNumberPred { val, .. }) if is_true => {
                    let rv = resolve_subst(&subst, val);
                    facts.known_non_nullish.insert(rv);
                    facts.known_prims.insert(rv);
                }
                _ => {}
            }
        }

        let old_insts = func.blocks[bb.idx()].insts.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut cfg_rewritten = false;

        for iid in old_insts {
            // Rewrite uses of `iid` immediately with current substitutions.
            func.rewrite_uses(iid, |v| resolve_subst(&subst, v));
            let inst = func.insts[iid.idx()];
            let res = inst.result;

            // 1. Algebraic & Box/Unbox simplifications!
            match inst.op {
                Op::GuardI32 { val, .. } => {
                    facts.known_prims.insert(val);
                    if let Some(Op::BoxI32 { val: inner }) = def_op(func, val) {
                        subst.insert(res, resolve_subst(&subst, inner));
                        continue;
                    }
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::GuardI32(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::GuardI32(val), res);
                }
                Op::TruncToI32 { val, deopt } => {
                    if let Some(Op::BoxI32 { val: inner }) = def_op(func, val) {
                        subst.insert(res, resolve_subst(&subst, inner));
                        continue;
                    }
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::TruncToI32(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::TruncToI32(val), res);
                    if deopt.is_some() {
                        let nothing_else = FxHashSet::default();
                        if crate::effects::is_known_coercible_prim(func, val, &nothing_else) {
                            func.insts[iid.idx()].op = Op::TruncToI32 {
                                val,
                                deopt: DeoptId::NONE,
                            };
                        } else {
                            facts.known_prims.insert(val);
                        }
                    }
                }
                Op::GuardCoerciblePrim { val, .. } => {
                    if crate::effects::is_known_coercible_prim(func, val, &facts.known_prims) {
                        continue;
                    }
                    facts.known_prims.insert(val);
                }
                Op::GenericAdd {
                    a,
                    b,
                    prims_only: true,
                    ..
                }
                | Op::GenericLt {
                    a,
                    b,
                    prims_only: true,
                    ..
                }
                | Op::GenericLte {
                    a,
                    b,
                    prims_only: true,
                    ..
                }
                | Op::GenericGt {
                    a,
                    b,
                    prims_only: true,
                    ..
                }
                | Op::GenericGte {
                    a,
                    b,
                    prims_only: true,
                    ..
                } => {
                    facts.known_prims.insert(a);
                    facts.known_prims.insert(b);
                }
                Op::BitOrI32 { a, b } | Op::BitXorI32 { a, b } => {
                    if matches!(def_op(func, b), Some(Op::ConstI32(0))) {
                        subst.insert(res, a);
                        continue;
                    }
                    if matches!(def_op(func, a), Some(Op::ConstI32(0))) {
                        subst.insert(res, b);
                        continue;
                    }
                }
                Op::GuardNumberAsF64 { val, .. } => {
                    facts.known_prims.insert(val);
                    match def_op(func, val) {
                        Some(Op::BoxF64 { val: inner }) => {
                            subst.insert(res, resolve_subst(&subst, inner));
                            continue;
                        }
                        Some(Op::BoxI32 { val: inner }) => {
                            let inner = resolve_subst(&subst, inner);
                            if let Some(Op::ConstI32(c)) = def_op(func, inner) {
                                let bits = (c as f64).to_bits();
                                func.insts[iid.idx()].op = Op::ConstF64(bits);
                                if let Some(&prev) = facts.pure_gvn.get(&GvnKey::ConstF64(bits)) {
                                    subst.insert(res, prev);
                                    continue;
                                }
                                facts.pure_gvn.insert(GvnKey::ConstF64(bits), res);
                            } else {
                                func.insts[iid.idx()].op = Op::I32ToF64 { val: inner };
                                if let Some(&prev) = facts.pure_gvn.get(&GvnKey::I32ToF64(inner)) {
                                    subst.insert(res, prev);
                                    continue;
                                }
                                facts.pure_gvn.insert(GvnKey::I32ToF64(inner), res);
                            }
                            new_insts.push(iid);
                            continue;
                        }
                        _ => {}
                    }
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::GuardNumberAsF64(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::GuardNumberAsF64(val), res);
                }
                Op::I32ToF64 { val } => {
                    if let Some(Op::ConstI32(c)) = def_op(func, val) {
                        let bits = (c as f64).to_bits();
                        func.insts[iid.idx()].op = Op::ConstF64(bits);
                        if let Some(&prev) = facts.pure_gvn.get(&GvnKey::ConstF64(bits)) {
                            subst.insert(res, prev);
                            continue;
                        }
                        facts.pure_gvn.insert(GvnKey::ConstF64(bits), res);
                        new_insts.push(iid);
                        continue;
                    }
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::I32ToF64(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::I32ToF64(val), res);
                }
                Op::U32ToF64 { val } => {
                    if let Some(Op::ConstI32(c)) = def_op(func, val) {
                        let bits = ((c as u32) as f64).to_bits();
                        func.insts[iid.idx()].op = Op::ConstF64(bits);
                        if let Some(&prev) = facts.pure_gvn.get(&GvnKey::ConstF64(bits)) {
                            subst.insert(res, prev);
                            continue;
                        }
                        facts.pure_gvn.insert(GvnKey::ConstF64(bits), res);
                        new_insts.push(iid);
                        continue;
                    }
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::U32ToF64(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::U32ToF64(val), res);
                }
                Op::ToBool { val } => {
                    if let Some(Op::BoxBool { val: inner }) = def_op(func, val) {
                        subst.insert(res, resolve_subst(&subst, inner));
                        continue;
                    }
                }
                Op::GuardObjPtr { val, .. } => {
                    facts.known_non_nullish.insert(val);
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::GuardObjPtr(val)) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::GuardObjPtr(val), res);
                }
                Op::GuardStr { val, .. } => {
                    facts.known_prims.insert(val);
                    if facts.pure_gvn.contains_key(&GvnKey::GuardStr(val)) {
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::GuardStr(val), val);
                }
                Op::GuardShape {
                    obj_ptr, shape_id, ..
                } => {
                    if facts.known_shapes.get(&obj_ptr) == Some(&shape_id) {
                        continue; // Eliminated redundant shape guard!
                    }
                    facts.known_shapes.insert(obj_ptr, shape_id);
                }
                Op::GuardDenseArray { obj_ptr, .. } => {
                    if !facts.known_dense_arrays.insert(obj_ptr) {
                        continue; // Eliminated redundant dense-array guard!
                    }
                }
                Op::GuardProtoEpoch { expected, .. } => {
                    if facts.proto_epoch_checked == Some(expected) {
                        continue; // Eliminated redundant proto_epoch guard!
                    }
                    facts.proto_epoch_checked = Some(expected);
                }
                Op::GuardExactBits { val, expected, .. } => {
                    if !facts.exact_bits_checked.insert((val, expected)) {
                        continue;
                    }
                }
                Op::GuardClosureChunk {
                    obj_ptr, chunk_idx, ..
                } => {
                    if !facts.closure_chunk_checked.insert((obj_ptr, chunk_idx)) {
                        continue;
                    }
                }
                // Pure value numbering
                Op::ConstTagged(b) => {
                    let k = GvnKey::ConstTagged(b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::ConstI32(i) => {
                    let k = GvnKey::ConstI32(i);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::ConstF64(b) => {
                    let k = GvnKey::ConstF64(b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::ConstBool(b) => {
                    let k = GvnKey::ConstBool(b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::LoadThis => {
                    if let Some(&prev) = facts.pure_gvn.get(&GvnKey::LoadThis) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(GvnKey::LoadThis, res);
                }
                Op::LoadArg { index } => {
                    let k = GvnKey::LoadArg(index);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::LoadConstStr {
                    chunk_idx,
                    const_idx,
                } => {
                    let k = GvnKey::LoadConstStr(chunk_idx, const_idx);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::LoadGlobal { atom, deopt } if deopt.is_some() => {
                    let k = HeapKey::GlobalSlot(atom);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::BoxI32 { val } => {
                    let k = GvnKey::BoxI32(val);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::BoxF64 { val } => {
                    let k = GvnKey::BoxF64(val);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::BoxBool { val } => {
                    let k = GvnKey::BoxBool(val);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                // Constant folding for f64 arithmetic!
                Op::AddF64 { a, b } => {
                    if let (Some(Op::ConstF64(ab)), Some(Op::ConstF64(bb_))) =
                        (def_op(func, a), def_op(func, b))
                    {
                        let bits = (f64::from_bits(ab) + f64::from_bits(bb_)).to_bits();
                        func.insts[iid.idx()].op = Op::ConstF64(bits);
                    } else {
                        let k = GvnKey::AddF64(a, b);
                        if let Some(&prev) = facts.pure_gvn.get(&k) {
                            subst.insert(res, prev);
                            continue;
                        }
                        facts.pure_gvn.insert(k, res);
                    }
                }
                Op::SubF64 { a, b } => {
                    let k = GvnKey::SubF64(a, b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::MulF64 { a, b } => {
                    if let (Some(Op::ConstF64(ab)), Some(Op::ConstF64(bb_))) =
                        (def_op(func, a), def_op(func, b))
                    {
                        let bits = (f64::from_bits(ab) * f64::from_bits(bb_)).to_bits();
                        func.insts[iid.idx()].op = Op::ConstF64(bits);
                    } else {
                        let k = GvnKey::MulF64(a, b);
                        if let Some(&prev) = facts.pure_gvn.get(&k) {
                            subst.insert(res, prev);
                            continue;
                        }
                        facts.pure_gvn.insert(k, res);
                    }
                }
                Op::DivF64 { a, b } => {
                    let k = GvnKey::DivF64(a, b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::NegF64 { val } => {
                    let k = GvnKey::NegF64(val);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::AddI32Wrap { a, b } => {
                    let k = GvnKey::AddI32Wrap(a, b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::CmpI32 { cc, a, b } => {
                    let k = GvnKey::CmpI32(cc, a, b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::StrictEqConstI32 { val, imm, invert } => {
                    let k = GvnKey::StrictEqConstI32(val, imm, invert);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::IsTypeof { val, tag, negate } => {
                    let k = GvnKey::IsTypeof(val, tag, negate);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::IsNumberPred { val, pred } => {
                    let k = GvnKey::IsNumberPred(val, pred);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                Op::CmpF64 { cc, a, b } => {
                    let k = GvnKey::CmpF64(cc, a, b);
                    if let Some(&prev) = facts.pure_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.pure_gvn.insert(k, res);
                }
                // Heap read GVN (e.g. `ev.amount` & `ev.tenantId` reused across inlined methods!)
                Op::LoadOwnInline { obj_ptr, byte_off } => {
                    let k = HeapKey::OwnInline(obj_ptr, byte_off);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadOwnOverflow { obj_ptr, ov_idx } => {
                    let k = HeapKey::OwnOverflow(obj_ptr, ov_idx);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadProtoInline {
                    proto_oid,
                    byte_off,
                } => {
                    let k = HeapKey::ProtoInline(proto_oid, byte_off);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadProtoOverflow { proto_oid, ov_idx } => {
                    let k = HeapKey::ProtoOverflow(proto_oid, ov_idx);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::GenericStrictEq { a, b, .. }
                | Op::GenericStrictNeq { a, b, .. }
                | Op::GenericEq { a, b }
                | Op::GenericNeq { a, b } => {
                    let is_neq = matches!(
                        inst.op,
                        Op::GenericStrictNeq { .. } | Op::GenericNeq { .. }
                    );
                    let is_nullish_const = |v: ValueId| -> bool {
                        matches!(
                            def_op(func, v),
                            Some(Op::ConstTagged(bits))
                                if bits == kodra_vm::Value::NULL.bits()
                                    || bits == kodra_vm::Value::UNDEFINED.bits()
                        )
                    };
                    let other_non_nullish = (is_nullish_const(b)
                        && (facts.known_non_nullish.contains(&a)
                            || matches!(
                                func.values[a.idx()].ty,
                                ValueType::Int32
                                    | ValueType::Number
                                    | ValueType::Bool
                                    | ValueType::String
                            )))
                        || (is_nullish_const(a)
                            && (facts.known_non_nullish.contains(&b)
                                || matches!(
                                    func.values[b.idx()].ty,
                                    ValueType::Int32
                                        | ValueType::Number
                                        | ValueType::Bool
                                        | ValueType::String
                                )));
                    if other_non_nullish {
                        let bits = kodra_vm::Value::from_bool(is_neq).bits();
                        func.insts[iid.idx()].op = Op::ConstTagged(bits);
                        func.values[res.idx()].ty = ValueType::Bool;
                        if let Some(&prev) = facts.pure_gvn.get(&GvnKey::ConstTagged(bits)) {
                            subst.insert(res, prev);
                            continue;
                        }
                        facts.pure_gvn.insert(GvnKey::ConstTagged(bits), res);
                    }
                }
                Op::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    if let Some(&dir) = facts.known_bool_vals.get(&cond) {
                        func.insts[iid.idx()].op = Op::Jump {
                            target: if dir { then_bb } else { else_bb },
                            args: if dir { then_args } else { else_args },
                        };
                        cfg_rewritten = true;
                    }
                }
                Op::LoadArrayLen { obj_ptr } => {
                    let k = HeapKey::ArrayLen(obj_ptr);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadLength { obj, .. } => {
                    let k = HeapKey::ObjLength(obj);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadUpvalue { index } => {
                    let k = HeapKey::Upvalue(index);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadClosedUpvalue { uv_id } => {
                    let k = HeapKey::ClosedUpvalue(uv_id);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::LoadCalleeUpvalue { closure_ptr, index } => {
                    let k = HeapKey::CalleeUpvalue(closure_ptr, index);
                    if let Some(&prev) = facts.heap_gvn.get(&k) {
                        subst.insert(res, prev);
                        continue;
                    }
                    facts.heap_gvn.insert(k, res);
                }
                Op::StoreUpvalue { .. } => {
                    facts.heap_gvn.retain(|k, _| {
                        !matches!(
                            *k,
                            HeapKey::Upvalue(_)
                                | HeapKey::ClosedUpvalue(_)
                                | HeapKey::CalleeUpvalue(_, _)
                        )
                    });
                }
                Op::StoreCalleeUpvalue {
                    closure_ptr,
                    index,
                    val,
                } => {
                    facts.heap_gvn.retain(|k, _| {
                        !matches!(
                            *k,
                            HeapKey::Upvalue(_)
                                | HeapKey::ClosedUpvalue(_)
                                | HeapKey::CalleeUpvalue(_, _)
                        )
                    });
                    facts
                        .heap_gvn
                        .insert(HeapKey::CalleeUpvalue(closure_ptr, index), val);
                }
                // Load-Store Forwarding & Fine-Grained Invalidation!
                Op::StoreOwnInline {
                    obj_ptr,
                    byte_off,
                    val,
                    need_barrier,
                } => {
                    // Drop GC write barrier if later specialization turned `val` into a primitive!
                    if need_barrier
                        && matches!(
                            def_op(func, val),
                            Some(Op::BoxI32 { .. } | Op::BoxF64 { .. } | Op::BoxBool { .. })
                        )
                    {
                        func.insts[iid.idx()].op = Op::StoreOwnInline {
                            obj_ptr,
                            byte_off,
                            val,
                            need_barrier: false,
                        };
                    }
                    // Invalidate any potentially aliasing inline slot at `byte_off`, then record forward!
                    facts
                        .heap_gvn
                        .retain(|k, _| !matches!(*k, HeapKey::OwnInline(_, off) if off == byte_off));
                    facts
                        .heap_gvn
                        .insert(HeapKey::OwnInline(obj_ptr, byte_off), val);
                }
                Op::StoreOwnOverflow {
                    obj_ptr,
                    ov_idx,
                    val,
                    need_barrier,
                } => {
                    if need_barrier
                        && matches!(
                            def_op(func, val),
                            Some(Op::BoxI32 { .. } | Op::BoxF64 { .. } | Op::BoxBool { .. })
                        )
                    {
                        func.insts[iid.idx()].op = Op::StoreOwnOverflow {
                            obj_ptr,
                            ov_idx,
                            val,
                            need_barrier: false,
                        };
                    }
                    facts
                        .heap_gvn
                        .retain(|k, _| !matches!(*k, HeapKey::OwnOverflow(_, idx) if idx == ov_idx));
                    facts
                        .heap_gvn
                        .insert(HeapKey::OwnOverflow(obj_ptr, ov_idx), val);
                }
                Op::StoreArrayElem { .. } | Op::ArrayPush { .. } => {
                    facts
                        .heap_gvn
                        .retain(|k, _| !matches!(*k, HeapKey::ArrayLen(_) | HeapKey::ObjLength(_)));
                }
                Op::StoreGlobal { .. } => {
                    // Global stores on `globalThis` could hit a setter or be ignored if non-writable;
                    // never forward `GlobalSlot` and conservatively clear mutable shapes/heap.
                    facts.heap_gvn.clear();
                    facts.known_shapes.clear();
                    facts.known_dense_arrays.clear();
                    facts.proto_epoch_checked = None;
                }
                Op::SetPropGeneric {
                    obj,
                    fresh_plain: 2,
                    ..
                } if safe_fresh_set_insts.contains(&iid) && facts.proto_epoch_checked.is_some() => {
                    if !unobserved_fresh_plain.contains(&obj) {
                        facts.known_shapes.retain(|&p, _| {
                            !matches!(def_op(func, p), Some(Op::GuardObjPtr { val, .. }) if val == obj)
                        });
                        facts.heap_gvn.retain(|k, _| match *k {
                            HeapKey::OwnInline(p, _) | HeapKey::OwnOverflow(p, _) => !matches!(
                                def_op(func, p),
                                Some(Op::GuardObjPtr { val, .. }) if val == obj
                            ),
                            _ => true,
                        });
                    }
                }
                Op::DefinePropGeneric { obj, .. } if safe_fresh_define_insts.contains(&iid) => {
                    if !unobserved_fresh_plain.contains(&obj) {
                        facts.known_shapes.retain(|&p, _| {
                            !matches!(def_op(func, p), Some(Op::GuardObjPtr { val, .. }) if val == obj)
                        });
                        facts.heap_gvn.retain(|k, _| match *k {
                            HeapKey::OwnInline(p, _) | HeapKey::OwnOverflow(p, _) => !matches!(
                                def_op(func, p),
                                Some(Op::GuardObjPtr { val, .. }) if val == obj
                            ),
                            _ => true,
                        });
                    }
                }
                // Arbitrary calls / generic stores invalidate mutable heap facts & shapes,
                // guided by fine-grained Region Effect Lattice (`effects::op_effects`)!
                _ if matches!(inst.op.side_effect(), SideEffect::CallOrControl)
                    && !inst.op.is_terminator()
                    && !matches!(inst.op, Op::GcSafepoint { .. }) =>
                {
                    let ro_native = is_proven_readonly_fast_native(inst.op, &facts);
                    let dense_push = is_proven_dense_array_push(func, inst.op, &facts);
                    let eff = crate::effects::op_effects(
                        func,
                        inst.op,
                        &facts.known_prims,
                        ro_native,
                        dense_push,
                    );
                    if eff.writes.preserves_all_existing_heap() {
                        // Proven read-only native, fresh allocation, `GenericEq(x, null)`, or
                        // primitive-only `GenericAdd`/`ConcatStr`: preserves ALL
                        // existing heap GVN, shapes, dense arrays & proto_epoch!
                    } else if dense_push {
                        facts
                            .heap_gvn
                            .retain(|k, _| !matches!(*k, HeapKey::ArrayLen(_) | HeapKey::ObjLength(_)));
                    } else if eff.writes.preserves_shapes_and_proto() {
                        facts.heap_gvn.clear();
                    } else {
                        facts.heap_gvn.clear();
                        facts.known_shapes.clear();
                        facts.known_dense_arrays.clear();
                        facts.proto_epoch_checked = None;
                    }
                }
                _ => {}
            }

            new_insts.push(iid);
        }

        func.blocks[bb.idx()].insts = new_insts;
        if cfg_rewritten {
            any_cfg_rewritten = true;
        }

        // Push dominator-tree children in reverse order so first child is processed next;
        // MOVE `facts` into the primary child (zero FxHashMap cloning on ~70% of blocks!).
        let children = &dom_children[bb.idx()];
        if let Some((&first, rest)) = children.split_first() {
            for &child in rest.iter().rev() {
                facts_stack.push((child, facts.clone()));
            }
            facts_stack.push((first, facts));
        }
    }

    // Rewrite all DeoptStates with final substitutions so dead values are never referenced.
    func.rewrite_all_deopts(|v| resolve_subst(&subst, v));
    if any_cfg_rewritten {
        func.rebuild_preds();
    }
}

#[inline]
fn resolve_subst(subst: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let max_hops = subst.len() + 1;
    let mut hops = 0;
    while let Some(&next) = subst.get(&v) {
        if next == v || hops > max_hops {
            break;
        }
        v = next;
        hops += 1;
    }
    v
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

/// Pass 5: Loop-Invariant Code Motion (LICM).
///
/// Hoists loop-invariant pure ops, constants, `GuardObjPtr`, `GuardDenseArray`, `GuardProtoEpoch`,
/// and unaliased `LoadArrayLen`/`LoadProtoInline` out of natural loops into their preheader!
pub fn licm(func: &mut TurboFunc) {
    let loops = compute_loops(func);
    let (idom, _) = compute_domtree(func);

    for lp in &loops {
        let Some(pre) = lp.preheader else {
            continue;
        };
        // Check whether any instruction in the loop can mutate heap/arrays/prototypes/globals.
        let mut loop_has_call = false;
        let mut loop_has_array_write = false;
        let mut loop_has_prop_write = false;
        let mut loop_has_upvalue_write = false;
        let mut loop_has_global_write = false;
        let empty_prims = FxHashSet::default();
        // Collect `GuardExactBits` strictly dominating the loop (header + idom ancestors ONLY —
        // never non-dominating conditional blocks inside the loop body!).
        let mut exact_checked: FxHashSet<(ValueId, u64)> = FxHashSet::default();
        let mut dom_cur = lp.header;
        while dom_cur != BlockId::INVALID {
            for &iid in &func.blocks[dom_cur.idx()].insts {
                if let Op::GuardExactBits { val, expected, .. } = func.insts[iid.idx()].op {
                    exact_checked.insert((val, expected));
                }
            }
            if dom_cur == BlockId::ENTRY {
                break;
            }
            dom_cur = idom[dom_cur.idx()];
        }
        let licm_facts = DomFacts {
            exact_bits_checked: exact_checked,
            ..DomFacts::default()
        };
        for &b in &lp.body {
            for &iid in &func.blocks[b.idx()].insts {
                let op = func.insts[iid.idx()].op;
                if op.is_terminator() || matches!(op, Op::GcSafepoint { .. }) {
                    continue;
                }
                let ro_native = is_proven_readonly_fast_native(op, &licm_facts);
                let eff = crate::effects::op_effects(func, op, &empty_prims, ro_native, false);
                use crate::effects::EffectMask;
                if eff.writes.intersects(EffectMask::ARBITRARY) {
                    // Preserve read-only `LoadGlobal { deopt.is_some() }` (already `ReadHeap`)!
                    if !matches!(op, Op::LoadGlobal { deopt, .. } if deopt.is_some()) {
                        loop_has_call = true;
                        loop_has_array_write = true;
                        loop_has_prop_write = true;
                        loop_has_upvalue_write = true;
                        loop_has_global_write = true;
                    }
                } else {
                    if eff.writes.intersects(EffectMask::OWN_PROP) {
                        loop_has_prop_write = true;
                    }
                    if eff.writes.intersects(EffectMask::ARRAY_LEN.union(EffectMask::ARRAY_ELEM)) {
                        loop_has_array_write = true;
                    }
                    if eff.writes.intersects(EffectMask::UPVALUE) {
                        loop_has_upvalue_write = true;
                    }
                    if eff.writes.intersects(EffectMask::GLOBAL) {
                        loop_has_global_write = true;
                    }
                    if !eff.writes.preserves_shapes_and_proto() {
                        loop_has_call = true;
                    }
                }
            }
        }

        // Construct a loop-preheader `DeoptState` (`pre_deopt`) from the first side-effect-free
        // deopt snapshot in `lp.header` by substituting `lp.header.params[k] -> pre_jump_args[k]`.
        // This lets LICM hoist loop-invariant guards & loads (`LoadLength`, `GuardNumberAsF64`,
        // `GuardStr`, `LoadGlobal`, `GuardShape`, `LoadOwn*`, `LoadProto*`, `GuardExactBits`)
        // straight out of `lp.header` AND its clean entry body block (`preds == [lp.header]`)!
        let mut header_has_side_effect = false;
        let mut hdr_entry_deopt: Option<DeoptId> = None;
        for &iid in &func.blocks[lp.header.idx()].insts {
            let op = func.insts[iid.idx()].op;
            if hdr_entry_deopt.is_none() && !header_has_side_effect {
                let did = op.deopt_id();
                if did.is_some() && func.deopt_mat_plan(did).is_empty() {
                    hdr_entry_deopt = Some(did);
                }
            }
            if matches!(op.side_effect(), SideEffect::WriteHeap | SideEffect::CallOrControl)
                && !op.is_terminator()
                && !matches!(op, Op::GcSafepoint { .. })
            {
                header_has_side_effect = true;
            }
        }
        let mut pre_deopt: Option<DeoptId> = None;
        if let Some(hdr_did) = hdr_entry_deopt {
            if let Some(&pre_term) = func.blocks[pre.idx()].insts.last() {
                if let Op::Jump { target, args } = func.insts[pre_term.idx()].op {
                    if target == lp.header {
                        let hdr_params = &func.blocks[lp.header.idx()].params;
                        let init_args = func.value_list(args).to_vec();
                        if hdr_params.len() == init_args.len() {
                            let map_val = |v: ValueId| -> ValueId {
                                if !v.is_valid() {
                                    return v;
                                }
                                if let Some(pi) = hdr_params.iter().position(|&p| p == v) {
                                    init_args[pi]
                                } else {
                                    v
                                }
                            };
                            let mut ds = func.deopts[hdr_did.idx()].clone();
                            ds.this_val = map_val(ds.this_val);
                            for (_, v) in &mut ds.vregs {
                                *v = map_val(*v);
                            }
                            let mut valid_pre = !ds.this_val.is_valid()
                                || (!lp.body.contains(&func.values[ds.this_val.idx()].def_block)
                                    && dominates(
                                        &idom,
                                        func.values[ds.this_val.idx()].def_block,
                                        pre,
                                    ));
                            if valid_pre {
                                for &(_, v) in &ds.vregs {
                                    if v.is_valid() {
                                        let dbb = func.values[v.idx()].def_block;
                                        if lp.body.contains(&dbb) || !dominates(&idom, dbb, pre) {
                                            valid_pre = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if valid_pre {
                                let u32s = func.deopt_u32_vregs(hdr_did).to_vec();
                                let new_did = func.add_deopt(ds);
                                for vr in u32s {
                                    func.mark_deopt_vreg_u32(new_did, vr);
                                }
                                pre_deopt = Some(new_did);
                            }
                        }
                    }
                }
            }
        }

        // Fixed-point hoist from header (and clean single-pred loop body blocks entered directly
        // from `lp.header`!).
        let mut header_and_dom_blocks: Vec<BlockId> = vec![lp.header];
        for &b in &lp.body {
            if b != lp.header && dominates(&idom, lp.header, b) {
                header_and_dom_blocks.push(b);
            }
        }

        for _pass in 0..4 {
            let mut moved_any = false;
            for &b in &header_and_dom_blocks {
                let is_header = b == lp.header;
                let is_clean_entry_body = !is_header
                    && !header_has_side_effect
                    && pre_deopt.is_some()
                    && func.blocks[b.idx()].preds.len() == 1
                    && func.blocks[b.idx()].preds[0] == lp.header;
                let can_hoist_guard = is_header || is_clean_entry_body;
                let old_insts = func.blocks[b.idx()].insts.clone();
                let mut keep = Vec::with_capacity(old_insts.len());
                // Track whether a side-effecting op has occurred earlier in `b`; guards/reads
                // must NEVER be hoisted across an earlier side effect!
                let mut seen_side_effect = false;

                for iid in old_insts {
                    let inst = func.insts[iid.idx()];
                    let can_hoist_kind = match inst.op {
                        // Only hoist pure ops that actually compute/load (not tiny immediates that
                        // needlessly bloat register pressure across an entire loop!).
                        Op::LoadThis
                        | Op::LoadArg { .. }
                        | Op::LoadConstStr { .. }
                        | Op::I32ToF64 { .. }
                        | Op::U32ToF64 { .. } => true,
                        Op::GuardObjPtr { .. }
                        | Op::GuardStr { .. }
                        | Op::GuardI32 { .. }
                        | Op::GuardNumberAsF64 { .. }
                        | Op::GuardExactBits { .. } => can_hoist_guard && !seen_side_effect,
                        Op::GuardDenseArray { .. }
                        | Op::GuardShape { .. }
                        | Op::GuardProtoEpoch { .. } => {
                            can_hoist_guard && !seen_side_effect && !loop_has_call
                        }
                        Op::LoadArrayLen { .. }
                        | Op::LoadLazyArrayLen { .. }
                        | Op::LoadLazyArrayLenVal { .. } => {
                            can_hoist_guard && !seen_side_effect && !loop_has_array_write
                        }
                        Op::GuardArrayLen { .. } => {
                            can_hoist_guard
                                && !seen_side_effect
                                && !loop_has_array_write
                                && !loop_has_call
                        }
                        Op::LoadLength { .. } => {
                            is_header && !seen_side_effect && !loop_has_array_write && !loop_has_call
                        }
                        Op::LoadOwnInline { .. } | Op::LoadOwnOverflow { .. } => {
                            can_hoist_guard && !seen_side_effect && !loop_has_prop_write
                        }
                        Op::LoadProtoInline { .. } | Op::LoadProtoOverflow { .. } => {
                            can_hoist_guard && !seen_side_effect && !loop_has_call
                        }
                        Op::LoadUpvalue { .. }
                        | Op::LoadClosedUpvalue { .. }
                        | Op::LoadCalleeUpvalue { .. } => {
                            can_hoist_guard
                                && !seen_side_effect
                                && !loop_has_call
                                && !loop_has_upvalue_write
                        }
                        Op::LoadGlobal { deopt, .. } if deopt.is_some() => {
                            can_hoist_guard
                                && !seen_side_effect
                                && !loop_has_call
                                && !loop_has_global_write
                        }
                        _ => false,
                    };

                    if !can_hoist_kind {
                        if matches!(
                            inst.op.side_effect(),
                            SideEffect::WriteHeap | SideEffect::CallOrControl
                        ) && !inst.op.is_terminator()
                            && !matches!(inst.op, Op::GcSafepoint { .. })
                        {
                            seen_side_effect = true;
                        }
                        keep.push(iid);
                        continue;
                    }

                    // Every DATA operand must be defined outside `lp.body` and dominate `pre`.
                    let mut data_outside = true;
                    func.for_each_use(iid, false, |v| {
                        let dbb = func.values[v.idx()].def_block;
                        if lp.body.contains(&dbb) || !dominates(&idom, dbb, pre) {
                            data_outside = false;
                        }
                    });
                    if !data_outside {
                        keep.push(iid);
                        continue;
                    }

                    // If `iid` carries a `DeoptId`, either its own `DeoptState` is already outside
                    // the loop, OR we rebind it to `pre_deopt` (proven valid at `pre`!).
                    let has_deopt = inst.op.deopt_id().is_some();
                    let mut deopt_outside = true;
                    if has_deopt {
                        func.for_each_use(iid, true, |v| {
                            let dbb = func.values[v.idx()].def_block;
                            if lp.body.contains(&dbb) || !dominates(&idom, dbb, pre) {
                                deopt_outside = false;
                            }
                        });
                    }
                    let ok_hoist = if !has_deopt {
                        true
                    } else if is_header && deopt_outside {
                        true
                    } else if let Some(pdid) = pre_deopt {
                        func.insts[iid.idx()].op.set_deopt_id(pdid);
                        true
                    } else {
                        false
                    };
                    if ok_hoist {
                        // Move `iid` right before `pre`'s terminator!
                        let pre_len = func.blocks[pre.idx()].insts.len();
                        let pos = pre_len.saturating_sub(1);
                        func.blocks[pre.idx()].insts.insert(pos, iid);
                        if inst.result.is_valid() {
                            func.values[inst.result.idx()].def_block = pre;
                        }
                        moved_any = true;
                    } else {
                        keep.push(iid);
                    }
                }
                func.blocks[b.idx()].insts = keep;
            }
            if !moved_any {
                break;
            }
        }
    }
}

/// Pass 6: Dead Code Elimination (DCE).
///
/// Keeps all side-effecting ops (`Guard`, `WriteHeap`, `CallOrControl`, `GcSafepoint`, terminators)
/// and transitively marks every value they (or their live `DeoptState`s) depend on.
pub fn dce(func: &mut TurboFunc) {
    let (_, rpo) = compute_domtree(func);
    let mut live_inst = vec![false; func.insts.len()];
    let mut work: Vec<InstId> = Vec::with_capacity(func.insts.len());

    for &bb in &rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            let op = func.insts[iid.idx()].op;
            let is_root = !matches!(op.side_effect(), SideEffect::Pure | SideEffect::ReadHeap);
            if is_root && !live_inst[iid.idx()] {
                live_inst[iid.idx()] = true;
                work.push(iid);
            }
        }
    }

    while let Some(iid) = work.pop() {
        func.for_each_use(iid, true, |v| {
            let di = func.values[v.idx()].def_inst;
            if di != InstId::INVALID && !live_inst[di.idx()] {
                live_inst[di.idx()] = true;
                work.push(di);
            }
        });
    }

    for &bb in &rpo {
        func.blocks[bb.idx()]
            .insts
            .retain(|&iid| live_inst[iid.idx()]);
    }
}

/// Fuse adjacent `ShapeSwitch` diamonds on the exact same `ObjPtr`:
///
/// Pattern (e.g. `ev.meta.priority + ev.meta.weight` in `06_shapes_polymorphic`):
/// ```text
///   bb:      ShapeSwitch(P, [S0 -> arm1_0, S1 -> arm1_1, ...], default1)
///   arm1_i:  <shape-safe loads on P>; Jump(join1, a1_i)
///   join1(p1): ShapeSwitch(P, [S0 -> arm2_0, S1 -> arm2_1, ...], default2)
///   arm2_j:  <loads on P, not using p1>; Jump(join2, a2_j)
///   join2(p2): ...
/// ```
/// Fuses into ONE `ShapeSwitch(P)` where each `arm1_i` executes both `arm1_i` and `arm2_match(S_i)`
/// inline and jumps directly to `join2(a2_match, a1_i)` with `p1` appended to `join2.params`!
/// Eliminates 100% of redundant shape checks, branches, and merge blocks on multi-property reads.
fn fuse_adjacent_shape_switches(func: &mut TurboFunc) -> bool {
    let mut fused_any = false;

    for _round in 0..8 {
        func.rebuild_preds();
        let (_, rpo) = compute_domtree(func);
        let mut did_fuse = false;

        for &bb in &rpo {
            let Some(&term_iid) = func.blocks[bb.idx()].insts.last() else {
                continue;
            };
            let Op::ShapeSwitch {
                obj_ptr: p1,
                cases: c1_rng,
                ..
            } = func.insts[term_iid.idx()].op
            else {
                continue;
            };
            let c1_slice: Vec<crate::ir::ShapeCase> = func.shape_case_slice(c1_rng).to_vec();
            if c1_slice.len() < 2 {
                continue;
            }

            // Verify every arm of `bb`'s ShapeSwitch is a single-pred, param-free, shape-safe
            // block jumping to the exact same `join1`.
            let mut join1 = BlockId::INVALID;
            let mut arms1: Vec<(u32, BlockId, Vec<ValueId>)> = Vec::with_capacity(c1_slice.len());
            let mut ok = true;
            for c in &c1_slice {
                let arm = c.target;
                if arm == bb || !func.blocks[arm.idx()].params.is_empty()
                    || func.blocks[arm.idx()].preds.len() != 1
                    || func.blocks[arm.idx()].preds[0] != bb
                {
                    ok = false;
                    break;
                }
                let Some(&aterm) = func.blocks[arm.idx()].insts.last() else {
                    ok = false;
                    break;
                };
                let Op::Jump { target, args } = func.insts[aterm.idx()].op else {
                    ok = false;
                    break;
                };
                if target == bb || target == arm {
                    ok = false;
                    break;
                }
                if join1 == BlockId::INVALID {
                    join1 = target;
                } else if join1 != target {
                    ok = false;
                    break;
                }
                // No arm may mutate existing shapes!
                let body_len = func.blocks[arm.idx()].insts.len() - 1;
                for &iid in &func.blocks[arm.idx()].insts[..body_len] {
                    if op_may_mutate_existing_shapes(func, func.insts[iid.idx()].op) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
                arms1.push((c.shape_id, arm, func.value_list(args).to_vec()));
            }
            if !ok || join1 == BlockId::INVALID {
                continue;
            }

            // `join1` must be reached ONLY from `arms1` and contain ONLY `ShapeSwitch(p1, ...)`.
            if func.blocks[join1.idx()].preds.len() != arms1.len()
                || func.blocks[join1.idx()].insts.len() != 1
            {
                continue;
            }
            let j1_term = func.blocks[join1.idx()].insts[0];
            let Op::ShapeSwitch {
                obj_ptr: p2,
                cases: c2_rng,
                default_bb: def2,
                ..
            } = func.insts[j1_term.idx()].op
            else {
                continue;
            };
            if p2 != p1 {
                continue;
            }
            let c2_slice: Vec<crate::ir::ShapeCase> = func.shape_case_slice(c2_rng).to_vec();
            let j1_params: Vec<ValueId> = func.blocks[join1.idx()].params.clone();

            // Every shape `sh` in `arms1` must have a matching single-pred arm in `c2_slice`,
            // all jumping to the exact same `join2` (with no other predecessors to `join2`),
            // and none of `arm2`'s instructions may reference `j1_params`!
            let mut join2 = BlockId::INVALID;
            let mut matched_arms2: Vec<(BlockId, Vec<ValueId>)> = Vec::with_capacity(arms1.len());
            let mut used_arm2_bbs: FxHashSet<BlockId> = FxHashSet::default();
            for &(sh, _, _) in &arms1 {
                let Some(c2) = c2_slice.iter().find(|c| c.shape_id == sh) else {
                    ok = false;
                    break;
                };
                let arm2 = c2.target;
                if arm2 == bb
                    || arm2 == join1
                    || !func.blocks[arm2.idx()].params.is_empty()
                    || func.blocks[arm2.idx()].preds.len() != 1
                    || func.blocks[arm2.idx()].preds[0] != join1
                    || !used_arm2_bbs.insert(arm2)
                {
                    ok = false;
                    break;
                }
                let Some(&a2term) = func.blocks[arm2.idx()].insts.last() else {
                    ok = false;
                    break;
                };
                let Op::Jump { target, args } = func.insts[a2term.idx()].op else {
                    ok = false;
                    break;
                };
                if target == bb || target == join1 || target == arm2 {
                    ok = false;
                    break;
                }
                if join2 == BlockId::INVALID {
                    join2 = target;
                } else if join2 != target {
                    ok = false;
                    break;
                }
                // Ensure `arm2` never references any `join1.param` (so moving `j1_params` to
                // `join2.params` preserves 100% SSA dominance!).
                if !j1_params.is_empty() {
                    for &iid in &func.blocks[arm2.idx()].insts {
                        func.for_each_use(iid, true, |v| {
                            if j1_params.contains(&v) {
                                ok = false;
                            }
                        });
                        if !ok {
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
                matched_arms2.push((arm2, func.value_list(args).to_vec()));
            }
            if !ok || join2 == BlockId::INVALID {
                continue;
            }
            // All predecessors of `join2` must be strictly `c2_slice`'s arms (and matched 1:1 with `arms1`),
            // and `def2` must only have `join1` as predecessor (becomes unreachable dead block).
            if func.blocks[join2.idx()].preds.len() != c2_slice.len()
                || c2_slice.len() != arms1.len()
                || func.blocks[def2.idx()].preds.len() != 1
                || func.blocks[def2.idx()].preds[0] != join1
            {
                continue;
            }
            // Also make sure `def2` doesn't use any `j1_params`? Wait: `def2` becomes completely
            // unreachable once `join1` is removed, so clearing `def2.insts` removes its uses too!

            // Perform the fusion!
            // 1. Append `j1_params` onto `join2.params` and update their `def_block` / `param_index`.
            let old_j2_params = func.blocks[join2.idx()].params.len();
            for (k, &pv) in j1_params.iter().enumerate() {
                func.blocks[join2.idx()].params.push(pv);
                func.values[pv.idx()].def_block = join2;
                func.values[pv.idx()].param_index = (old_j2_params + k) as u16;
            }
            func.blocks[join1.idx()].params.clear();

            // 2. Splice each `arm2`'s body directly into its matching `arm1`, jumping straight to `join2`.
            for (i, &(_, arm1, ref a1_args)) in arms1.iter().enumerate() {
                let (arm2, ref a2_args) = matched_arms2[i];
                let a1_term = func.blocks[arm1.idx()].insts.pop().unwrap();
                let a2_len = func.blocks[arm2.idx()].insts.len();
                let moved_body: Vec<InstId> = func.blocks[arm2.idx()].insts[..a2_len - 1].to_vec();
                for &iid in &moved_body {
                    let res = func.insts[iid.idx()].result;
                    if res.is_valid() {
                        func.values[res.idx()].def_block = arm1;
                    }
                    func.blocks[arm1.idx()].insts.push(iid);
                }
                let mut combined_args = Vec::with_capacity(a2_args.len() + a1_args.len());
                combined_args.extend_from_slice(a2_args);
                combined_args.extend_from_slice(a1_args);
                let new_args = func.push_value_list(&combined_args);
                func.insts[a1_term.idx()].op = Op::Jump {
                    target: join2,
                    args: new_args,
                };
                func.blocks[arm1.idx()].insts.push(a1_term);
                func.blocks[arm2.idx()].insts.clear();
            }

            // 3. Clear dead `join1` and `def2`.
            func.blocks[join1.idx()].insts.clear();
            func.blocks[def2.idx()].insts.clear();

            did_fuse = true;
            fused_any = true;
            break; // Rebuild RPO/preds before next fusion!
        }

        if !did_fuse {
            break;
        }
    }

    if fused_any {
        func.rebuild_preds();
    }
    fused_any
}

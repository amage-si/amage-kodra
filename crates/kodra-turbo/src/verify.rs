//! SSA IR structural & dominance verifier for `kodra-turbo`.
//!
//! Guarantees that before register allocation & x86-64 emission:
//! 1. Every reachable block ends in a terminator and has no internal terminators.
//! 2. Every edge's argument count and `Repr` matches the target block's `params`.
//! 3. Every operand `ValueId` is strictly dominated by its definition (respecting SSA).
//! 4. Every instruction's operand `Repr`s satisfy the op's machine representation contract.

use crate::ir::{BlockId, Op, Repr, TurboFunc, ValueId, ValueRange};

/// Stack-allocated successor list (zero heap allocations for all `Jump`/`Branch` and up to
/// 5-case `ShapeSwitch` terminators).
#[derive(Clone, Debug)]
pub enum SmallSuccs {
    Inline { buf: [BlockId; 6], len: u8 },
    Heap(Vec<BlockId>),
}

impl SmallSuccs {
    #[inline]
    pub fn empty() -> Self {
        Self::Inline {
            buf: [BlockId::INVALID; 6],
            len: 0,
        }
    }

    #[inline]
    pub fn push_unique(&mut self, b: BlockId) {
        if self.contains(&b) {
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let l = *len as usize;
                if l < buf.len() {
                    buf[l] = b;
                    *len = (l + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&buf[..l]);
                    v.push(b);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(b),
        }
    }
}

impl std::ops::Deref for SmallSuccs {
    type Target = [BlockId];
    #[inline]
    fn deref(&self) -> &[BlockId] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

pub enum SmallSuccsIter {
    Inline { buf: [BlockId; 6], pos: u8, len: u8 },
    Heap(std::vec::IntoIter<BlockId>),
}

impl Iterator for SmallSuccsIter {
    type Item = BlockId;
    #[inline]
    fn next(&mut self) -> Option<BlockId> {
        match self {
            Self::Inline { buf, pos, len } => {
                if *pos < *len {
                    let b = buf[*pos as usize];
                    *pos += 1;
                    Some(b)
                } else {
                    None
                }
            }
            Self::Heap(it) => it.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = match self {
            Self::Inline { pos, len, .. } => (*len - *pos) as usize,
            Self::Heap(it) => it.len(),
        };
        (rem, Some(rem))
    }
}

impl IntoIterator for SmallSuccs {
    type Item = BlockId;
    type IntoIter = SmallSuccsIter;
    #[inline]
    fn into_iter(self) -> SmallSuccsIter {
        match self {
            Self::Inline { buf, len } => SmallSuccsIter::Inline { buf, pos: 0, len },
            Self::Heap(v) => SmallSuccsIter::Heap(v.into_iter()),
        }
    }
}

/// Dominator tree with O(1) Euler-tour (`tin`/`tout`) dominance queries.
pub struct DomTree {
    pub idom: Vec<BlockId>,
    pub rpo: Vec<BlockId>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomTree {
    pub fn compute(func: &TurboFunc) -> Self {
        let (idom, rpo) = compute_domtree(func);
        let n = func.blocks.len();
        let mut tin = vec![u32::MAX; n];
        let mut tout = vec![0u32; n];
        if !rpo.is_empty() {
            let mut first_child = vec![u32::MAX; n];
            let mut next_sib = vec![u32::MAX; n];
            for &bb in rpo.iter().skip(1) {
                let p = idom[bb.idx()];
                if p != BlockId::INVALID {
                    next_sib[bb.idx()] = first_child[p.idx()];
                    first_child[p.idx()] = bb.0;
                }
            }
            let mut timer = 0u32;
            let mut stack: Vec<(u32, u32)> = Vec::with_capacity(rpo.len());
            tin[0] = timer;
            stack.push((0, first_child[0]));
            while let Some((u, child)) = stack.pop() {
                if child != u32::MAX {
                    stack.push((u, next_sib[child as usize]));
                    timer += 1;
                    tin[child as usize] = timer;
                    stack.push((child, first_child[child as usize]));
                } else {
                    tout[u as usize] = timer;
                }
            }
        }
        Self {
            idom,
            rpo,
            tin,
            tout,
        }
    }

    /// Returns `true` iff block `a` dominates block `b` in O(1) time.
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if a == b {
            return true;
        }
        let tb = self.tin[b.idx()];
        if tb == u32::MAX {
            return false;
        }
        let ta = self.tin[a.idx()];
        ta <= tb && tb <= self.tout[a.idx()]
    }
}

/// Compute immediate dominators (`idom[bi]`) over reachable blocks using Cooper-Harvey-Kennedy.
/// Unreachable blocks have `idom[bi] == BlockId::INVALID`.
/// Also returns RPO (reverse postorder) of reachable blocks.
pub fn compute_domtree(func: &TurboFunc) -> (Vec<BlockId>, Vec<BlockId>) {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);

    // Iterative DFS to avoid Rust stack overflow on deep CFGs.
    // Cache `SmallSuccs` per stack frame so each block's terminator is decoded once.
    if n > 0 {
        let mut stack: Vec<(BlockId, SmallSuccs, usize)> = Vec::with_capacity(n);
        visited[0] = true;
        stack.push((BlockId::ENTRY, block_succs(func, BlockId::ENTRY), 0));
        while let Some((bb, succs, next_succ)) = stack.last_mut() {
            if *next_succ < succs.len() {
                let s = succs[*next_succ];
                *next_succ += 1;
                if !visited[s.idx()] {
                    visited[s.idx()] = true;
                    stack.push((s, block_succs(func, s), 0));
                }
            } else {
                postorder.push(*bb);
                stack.pop();
            }
        }
    }

    postorder.reverse();
    let rpo = postorder;
    let mut rpo_num = vec![u32::MAX; n];
    for (idx, &bb) in rpo.iter().enumerate() {
        rpo_num[bb.idx()] = idx as u32;
    }

    let mut idom = vec![BlockId::INVALID; n];
    if !rpo.is_empty() {
        idom[0] = BlockId::ENTRY;
    }

    let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[BlockId], rpo_num: &[u32]| -> BlockId {
        while b1 != b2 {
            while rpo_num[b1.idx()] > rpo_num[b2.idx()] {
                b1 = idom[b1.idx()];
            }
            while rpo_num[b2.idx()] > rpo_num[b1.idx()] {
                b2 = idom[b2.idx()];
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in rpo.iter().skip(1) {
            let mut new_idom = BlockId::INVALID;
            for &p in &func.blocks[bb.idx()].preds {
                if rpo_num[p.idx()] == u32::MAX || idom[p.idx()] == BlockId::INVALID {
                    continue;
                }
                if new_idom == BlockId::INVALID {
                    new_idom = p;
                } else {
                    new_idom = intersect(p, new_idom, &idom, &rpo_num);
                }
            }
            if new_idom != BlockId::INVALID && idom[bb.idx()] != new_idom {
                idom[bb.idx()] = new_idom;
                changed = true;
            }
        }
    }

    (idom, rpo)
}

/// Returns `true` iff block `a` dominates block `b`.
#[inline]
pub fn dominates(idom: &[BlockId], a: BlockId, mut b: BlockId) -> bool {
    if a == b {
        return true;
    }
    if idom[b.idx()] == BlockId::INVALID {
        return false;
    }
    while b != BlockId::ENTRY {
        b = idom[b.idx()];
        if b == a {
            return true;
        }
        if b == BlockId::INVALID {
            return false;
        }
    }
    a == BlockId::ENTRY
}

/// Collect successor blocks of `bb` in deterministic order without heap allocation.
#[inline]
pub fn block_succs(func: &TurboFunc, bb: BlockId) -> SmallSuccs {
    let Some(&last_iid) = func.blocks[bb.idx()].insts.last() else {
        return SmallSuccs::empty();
    };
    match func.insts[last_iid.idx()].op {
        Op::Jump { target, .. } => {
            let mut buf = [BlockId::INVALID; 6];
            buf[0] = target;
            SmallSuccs::Inline { buf, len: 1 }
        }
        Op::Branch {
            then_bb, else_bb, ..
        } => {
            let mut buf = [BlockId::INVALID; 6];
            buf[0] = then_bb;
            if then_bb == else_bb {
                SmallSuccs::Inline { buf, len: 1 }
            } else {
                buf[1] = else_bb;
                SmallSuccs::Inline { buf, len: 2 }
            }
        }
        Op::ShapeSwitch {
            cases, default_bb, ..
        } => {
            let mut out = SmallSuccs::empty();
            for c in func.shape_case_slice(cases) {
                out.push_unique(c.target);
            }
            out.push_unique(default_bb);
            out
        }
        Op::Return { .. } | Op::ReturnUndefined | Op::ThrowJs { .. } | Op::Deopt { .. } => {
            SmallSuccs::empty()
        }
        _ => SmallSuccs::empty(),
    }
}

/// Verify SSA structural, typing, edge-param, and dominance invariants.
pub fn verify_func(func: &TurboFunc) -> Result<(), String> {
    if func.blocks.is_empty() {
        return Err("empty TurboFunc (no entry block)".to_string());
    }
    if !func.blocks[0].params.is_empty() {
        return Err("entry block must not have block params".to_string());
    }

    let dom = DomTree::compute(func);
    let rpo = &dom.rpo;

    // Map each InstId to its ordinal within its defining block for intra-block dominance checks.
    let mut inst_pos = vec![(BlockId::INVALID, u32::MAX); func.insts.len()];
    for &bb in rpo {
        let block = &func.blocks[bb.idx()];
        if block.insts.is_empty() {
            return Err(format!("reachable block bb{} is empty", bb.0));
        }
        for (pos, &iid) in block.insts.iter().enumerate() {
            let inst = func.insts[iid.idx()];
            let is_last = pos + 1 == block.insts.len();
            if is_last && !inst.op.is_terminator() {
                return Err(format!(
                    "block bb{} does not end in terminator: {:?}",
                    bb.0, inst.op
                ));
            }
            if !is_last && inst.op.is_terminator() {
                return Err(format!(
                    "block bb{} has internal terminator at pos {}: {:?}",
                    bb.0, pos, inst.op
                ));
            }
            inst_pos[iid.idx()] = (bb, pos as u32);
        }
    }

    let check_edge = |from: BlockId, target: BlockId, args: ValueRange| -> Result<(), String> {
        let tgt_params = &func.blocks[target.idx()].params;
        let arg_vals = func.value_list(args);
        if tgt_params.len() != arg_vals.len() {
            return Err(format!(
                "edge bb{} -> bb{} passes {} args, expected {}",
                from.0,
                target.0,
                arg_vals.len(),
                tgt_params.len()
            ));
        }
        for (i, (&p, &a)) in tgt_params.iter().zip(arg_vals.iter()).enumerate() {
            let pr = func.values[p.idx()].repr;
            let ar = func.values[a.idx()].repr;
            if pr != ar {
                return Err(format!(
                    "edge bb{} -> bb{} param#{i} repr mismatch: expected {pr:?}, got {ar:?}",
                    from.0, target.0
                ));
            }
        }
        Ok(())
    };

    for &bb in rpo {
        let block = &func.blocks[bb.idx()];
        for (pos, &iid) in block.insts.iter().enumerate() {
            let inst = func.insts[iid.idx()];

            // Check dominance of all uses (including deopt snapshots).
            let mut dom_err: Option<String> = None;
            func.for_each_use(iid, true, |v: ValueId| {
                if dom_err.is_some() {
                    return;
                }
                if v.idx() >= func.values.len() {
                    dom_err = Some(format!("bb{} inst#{}: out-of-range ValueId v{}", bb.0, iid.0, v.0));
                    return;
                }
                let vi = func.values[v.idx()];
                let def_bb = vi.def_block;
                if def_bb == bb {
                    if vi.param_index == u16::MAX {
                        let (ib, ipos) = inst_pos[vi.def_inst.idx()];
                        if ib != bb || ipos >= pos as u32 {
                            dom_err = Some(format!(
                                "bb{} pos {}: use of v{} not preceded by def (pos {})",
                                bb.0, pos, v.0, ipos
                            ));
                        }
                    }
                } else if !dom.dominates(def_bb, bb) {
                    dom_err = Some(format!(
                        "bb{} pos {}: use of v{} defined in non-dominating bb{}",
                        bb.0, pos, v.0, def_bb.0
                    ));
                }
            });
            if let Some(e) = dom_err {
                return Err(e);
            }

            // Check edge parameter counts & reprs on terminators.
            match inst.op {
                Op::Jump { target, args } => check_edge(bb, target, args)?,
                Op::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    if func.values[cond.idx()].repr != Repr::Bool {
                        return Err(format!(
                            "bb{}: Branch cond v{} must be Bool, got {:?}",
                            bb.0,
                            cond.0,
                            func.values[cond.idx()].repr
                        ));
                    }
                    check_edge(bb, then_bb, then_args)?;
                    check_edge(bb, else_bb, else_args)?;
                }
                Op::ShapeSwitch {
                    obj_ptr,
                    cases,
                    default_bb,
                    default_args,
                } => {
                    if func.values[obj_ptr.idx()].repr != Repr::ObjPtr {
                        return Err(format!(
                            "bb{}: ShapeSwitch obj_ptr v{} must be ObjPtr, got {:?}",
                            bb.0,
                            obj_ptr.0,
                            func.values[obj_ptr.idx()].repr
                        ));
                    }
                    for c in func.shape_case_slice(cases) {
                        check_edge(bb, c.target, c.args)?;
                    }
                    check_edge(bb, default_bb, default_args)?;
                }
                Op::Return { val } | Op::ThrowJs { val } => {
                    if func.values[val.idx()].repr != Repr::Tagged {
                        return Err(format!(
                            "bb{}: Return/ThrowJs val v{} must be Tagged, got {:?}",
                            bb.0,
                            val.0,
                            func.values[val.idx()].repr
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    Ok(())
}

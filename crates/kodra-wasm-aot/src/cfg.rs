//! Control-flow graph (CFG) construction, dominator tree, natural loop detection,
//! and structured WebAssembly lowering (Ramsey "Beyond Relooper" with automatic
//! `loop` + `br_table` fallback for irreducible CFGs).

use kodra_bytecode::{Chunk, Instr, Op};
use rustc_hash::{FxHashMap, FxHashSet};

/// Branch condition carried by a basic block's conditional terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondKind {
    Truthy(u16),
    Nullish(u16),
    Lt(u16, u16),
    Lte(u16, u16),
    Gt(u16, u16),
    Gte(u16, u16),
    StrictEq(u16, u16),
    StrictNeq(u16, u16),
}

/// Terminator of a basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    Return(u16),
    ReturnUndefined,
    Jump(usize),
    Branch {
        cond: CondKind,
        then_blk: usize,
        else_blk: usize,
    },
}

/// A reachable basic block numbered in Reverse Post-Order (`id == rpo_index`).
#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: usize,
    pub start_pc: usize,
    /// Non-terminator instructions inside this block (exact PCs into `chunk.code`).
    pub body_pcs: Vec<usize>,
    /// PC of the terminator instruction, if it came from an explicit bytecode op.
    pub term_pc: Option<usize>,
    pub term: Terminator,
}

/// Complete CFG + dominator/loop analysis for a `Chunk`.
#[derive(Debug, Clone)]
pub struct Cfg {
    pub blocks: Vec<BasicBlock>,
    pub preds: Vec<Vec<usize>>,
    pub succs: Vec<Vec<usize>>,
    pub idom: Vec<usize>,
    pub dom_children: Vec<Vec<usize>>,
    pub loop_headers: FxHashSet<usize>,
    pub loop_members: FxHashMap<usize, FxHashSet<usize>>,
    pub is_merge: Vec<bool>,
    pub is_reducible: bool,
    /// Set of all reachable bytecode PCs in the original chunk.
    pub reachable_pcs: FxHashSet<usize>,
}

/// Structured WebAssembly control-flow IR emitted directly from a reducible CFG.
#[derive(Debug, Clone)]
pub enum StructuredNode {
    /// `(block $label <inner>)` followed by `<after>`.
    Block {
        target: usize,
        inner: Box<StructuredNode>,
        after: Box<StructuredNode>,
    },
    /// `(loop $header <body>)`
    Loop {
        header: usize,
        body: Box<StructuredNode>,
    },
    /// Emit basic block `blk` body instructions, followed by `term`.
    Basic {
        blk: usize,
        term: StructuredTerm,
    },
}

#[derive(Debug, Clone)]
pub enum StructuredTerm {
    Return(u16),
    ReturnUndefined,
    /// Unconditional branch to enclosing block/loop at Wasm relative `depth`.
    Br(u32),
    /// Fallthrough / inline emission of unique dominator child.
    Inline(Box<StructuredNode>),
    /// `if (cond) { br then_depth } else { br else_depth }`
    BranchBothBr {
        cond: CondKind,
        then_depth: u32,
        else_depth: u32,
    },
    /// `if (cond) { br then_depth }; <inline else_node>`
    BranchThenBr {
        cond: CondKind,
        then_depth: u32,
        else_node: Box<StructuredNode>,
    },
    /// `if (!cond) { br else_depth }; <inline then_node>`
    BranchElseBr {
        cond: CondKind,
        else_depth: u32,
        then_node: Box<StructuredNode>,
    },
    /// `if (cond) { <then_node> } else { <else_node> }`
    BranchIfElse {
        cond: CondKind,
        then_node: Box<StructuredNode>,
        else_node: Box<StructuredNode>,
    },
}

/// Chosen lowering strategy for a function's control flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowerStrategy {
    Structured,
    BrTable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawTerm {
    Return(u16),
    ReturnUndefined,
    JumpPc(usize),
    BranchPc {
        cond: CondKind,
        then_pc: usize,
        else_pc: usize,
    },
}

struct RawBlock {
    start_pc: usize,
    body_pcs: Vec<usize>,
    term_pc: Option<usize>,
    term: RawTerm,
}

fn classify_term(pc: usize, ins: Instr, code_len: usize) -> Option<RawTerm> {
    let next_pc = pc + 1;
    match ins.op {
        Op::Return => Some(RawTerm::Return(ins.a)),
        Op::ReturnUndefined => Some(RawTerm::ReturnUndefined),
        Op::Jump => Some(RawTerm::JumpPc(ins.get_u32() as usize)),
        Op::JumpIfFalse => Some(RawTerm::BranchPc {
            cond: CondKind::Truthy(ins.dst),
            then_pc: next_pc,
            else_pc: ins.get_u32() as usize,
        }),
        Op::JumpIfTrue => Some(RawTerm::BranchPc {
            cond: CondKind::Truthy(ins.dst),
            then_pc: ins.get_u32() as usize,
            else_pc: next_pc,
        }),
        Op::JumpIfNullish => Some(RawTerm::BranchPc {
            cond: CondKind::Nullish(ins.dst),
            then_pc: ins.get_u32() as usize,
            else_pc: next_pc,
        }),
        Op::JumpIfNotNullish => Some(RawTerm::BranchPc {
            cond: CondKind::Nullish(ins.dst),
            then_pc: next_pc,
            else_pc: ins.get_u32() as usize,
        }),
        Op::LtJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::Lt(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        Op::LteJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::Lte(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        Op::GtJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::Gt(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        Op::GteJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::Gte(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        Op::StrictEqJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::StrictEq(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        Op::StrictNeqJumpFalse => Some(RawTerm::BranchPc {
            cond: CondKind::StrictNeq(ins.dst, ins.a),
            then_pc: next_pc,
            else_pc: ins.b as usize,
        }),
        _ => {
            let _ = code_len;
            None
        }
    }
}

impl Cfg {
    /// Build a CFG with Reverse Post-Order block numbering, dominator tree,
    /// natural loop sets, and reducibility classification.
    pub fn build(chunk: &Chunk) -> Self {
        let code_len = chunk.code.len();
        if code_len == 0 {
            return Self {
                blocks: vec![BasicBlock {
                    id: 0,
                    start_pc: 0,
                    body_pcs: Vec::new(),
                    term_pc: None,
                    term: Terminator::ReturnUndefined,
                }],
                preds: vec![Vec::new()],
                succs: vec![Vec::new()],
                idom: vec![0],
                dom_children: vec![Vec::new()],
                loop_headers: FxHashSet::default(),
                loop_members: FxHashMap::default(),
                is_merge: vec![false],
                is_reducible: true,
                reachable_pcs: FxHashSet::default(),
            };
        }

        // 1. Discover basic block leaders.
        let mut leaders = FxHashSet::default();
        leaders.insert(0usize);
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if let Some(term) = classify_term(pc, ins, code_len) {
                match term {
                    RawTerm::JumpPc(t) => {
                        if t < code_len {
                            leaders.insert(t);
                        }
                        if pc + 1 < code_len {
                            leaders.insert(pc + 1);
                        }
                    }
                    RawTerm::BranchPc { then_pc, else_pc, .. } => {
                        if then_pc < code_len {
                            leaders.insert(then_pc);
                        }
                        if else_pc < code_len {
                            leaders.insert(else_pc);
                        }
                    }
                    RawTerm::Return(_) | RawTerm::ReturnUndefined => {
                        if pc + 1 < code_len {
                            leaders.insert(pc + 1);
                        }
                    }
                }
            }
        }

        let mut sorted_leaders: Vec<usize> = leaders.into_iter().collect();
        sorted_leaders.sort_unstable();

        // 2. Partition bytecode into raw blocks.
        let mut pc_to_raw: FxHashMap<usize, usize> = FxHashMap::default();
        let mut raw_blocks: Vec<RawBlock> = Vec::with_capacity(sorted_leaders.len());
        for (idx, &start_pc) in sorted_leaders.iter().enumerate() {
            let limit = sorted_leaders.get(idx + 1).copied().unwrap_or(code_len);
            pc_to_raw.insert(start_pc, idx);

            let mut body_pcs = Vec::new();
            let mut term_pc = None;
            let mut term = None;
            for pc in start_pc..limit {
                if let Some(t) = classify_term(pc, chunk.code[pc], code_len) {
                    term_pc = Some(pc);
                    term = Some(t);
                    break;
                }
                body_pcs.push(pc);
            }
            let final_term = match term {
                Some(t) => t,
                None => {
                    if limit < code_len {
                        RawTerm::JumpPc(limit)
                    } else {
                        RawTerm::ReturnUndefined
                    }
                }
            };
            raw_blocks.push(RawBlock {
                start_pc,
                body_pcs,
                term_pc,
                term: final_term,
            });
        }

        // 3. DFS post-order from raw block 0 (entry) -> Reverse Post-Order (RPO) over reachable blocks.
        let mut visited = vec![false; raw_blocks.len()];
        let mut postorder = Vec::with_capacity(raw_blocks.len());

        // Iterative DFS matching recursive order (visit else first, then then, so `then` gets lower RPO!).
        let mut dfs_stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((raw_id, expanded)) = dfs_stack.pop() {
            if expanded {
                postorder.push(raw_id);
                continue;
            }
            if visited[raw_id] {
                continue;
            }
            visited[raw_id] = true;
            dfs_stack.push((raw_id, true));

            match raw_blocks[raw_id].term {
                RawTerm::Return(_) | RawTerm::ReturnUndefined => {}
                RawTerm::JumpPc(t_pc) => {
                    if let Some(&t_raw) = pc_to_raw.get(&t_pc) {
                        if !visited[t_raw] {
                            dfs_stack.push((t_raw, false));
                        }
                    }
                }
                RawTerm::BranchPc { then_pc, else_pc, .. } => {
                    // Push `else` first, `then` second so `then` is popped & explored first!
                    if let Some(&e_raw) = pc_to_raw.get(&else_pc) {
                        if !visited[e_raw] {
                            dfs_stack.push((e_raw, false));
                        }
                    }
                    if let Some(&t_raw) = pc_to_raw.get(&then_pc) {
                        if !visited[t_raw] {
                            dfs_stack.push((t_raw, false));
                        }
                    }
                }
            }
        }

        postorder.reverse(); // Now in Reverse Post-Order!
        let n = postorder.len();
        let mut raw_to_rpo = vec![usize::MAX; raw_blocks.len()];
        for (rpo_id, &raw_id) in postorder.iter().enumerate() {
            raw_to_rpo[raw_id] = rpo_id;
        }

        // 4. Build final RPO-numbered blocks, edges, and reachable PC set.
        let mut blocks = Vec::with_capacity(n);
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        let mut reachable_pcs = FxHashSet::default();

        for (rpo_id, &raw_id) in postorder.iter().enumerate() {
            let rb = &raw_blocks[raw_id];
            for &pc in &rb.body_pcs {
                reachable_pcs.insert(pc);
            }
            if let Some(tpc) = rb.term_pc {
                reachable_pcs.insert(tpc);
            }
            let term = match rb.term {
                RawTerm::Return(r) => Terminator::Return(r),
                RawTerm::ReturnUndefined => Terminator::ReturnUndefined,
                RawTerm::JumpPc(t_pc) => match pc_to_raw.get(&t_pc).map(|&r| raw_to_rpo[r]) {
                    Some(t) if t < n => {
                        succs[rpo_id].push(t);
                        preds[t].push(rpo_id);
                        Terminator::Jump(t)
                    }
                    _ => Terminator::ReturnUndefined,
                },
                RawTerm::BranchPc { cond, then_pc, else_pc } => {
                    let t_id = pc_to_raw.get(&then_pc).map(|&r| raw_to_rpo[r]).unwrap_or(usize::MAX);
                    let e_id = pc_to_raw.get(&else_pc).map(|&r| raw_to_rpo[r]).unwrap_or(usize::MAX);
                    if t_id < n && e_id < n {
                        if t_id == e_id {
                            succs[rpo_id].push(t_id);
                            preds[t_id].push(rpo_id);
                            Terminator::Jump(t_id)
                        } else {
                            succs[rpo_id].push(t_id);
                            succs[rpo_id].push(e_id);
                            preds[t_id].push(rpo_id);
                            preds[e_id].push(rpo_id);
                            Terminator::Branch {
                                cond,
                                then_blk: t_id,
                                else_blk: e_id,
                            }
                        }
                    } else if t_id < n {
                        succs[rpo_id].push(t_id);
                        preds[t_id].push(rpo_id);
                        Terminator::Jump(t_id)
                    } else if e_id < n {
                        succs[rpo_id].push(e_id);
                        preds[e_id].push(rpo_id);
                        Terminator::Jump(e_id)
                    } else {
                        Terminator::ReturnUndefined
                    }
                }
            };

            blocks.push(BasicBlock {
                id: rpo_id,
                start_pc: rb.start_pc,
                body_pcs: rb.body_pcs.clone(),
                term_pc: rb.term_pc,
                term,
            });
        }

        // 5. Cooper-Harvey-Kennedy iterative immediate dominators.
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] != usize::MAX {
                        new_idom = if new_idom == usize::MAX {
                            p
                        } else {
                            intersect_dom(&idom, p, new_idom)
                        };
                    }
                }
                if new_idom != usize::MAX && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        let mut dom_children = vec![Vec::new(); n];
        for b in 1..n {
            if idom[b] < n {
                dom_children[idom[b]].push(b);
            }
        }

        // 6. Backedges, reducibility test, and natural loops.
        let mut loop_headers = FxHashSet::default();
        let mut is_reducible = true;
        for u in 0..n {
            for &v in &succs[u] {
                if dominates_in(&idom, v, u) {
                    loop_headers.insert(v);
                } else if v <= u {
                    // Retreating edge whose target does not dominate source -> irreducible CFG!
                    is_reducible = false;
                }
            }
        }

        let mut loop_members: FxHashMap<usize, FxHashSet<usize>> = FxHashMap::default();
        for &h in &loop_headers {
            let mut members = FxHashSet::default();
            members.insert(h);
            let mut work = Vec::new();
            for &p in &preds[h] {
                if dominates_in(&idom, h, p) && members.insert(p) {
                    work.push(p);
                }
            }
            while let Some(cur) = work.pop() {
                for &p in &preds[cur] {
                    if members.insert(p) {
                        work.push(p);
                    }
                }
            }
            loop_members.insert(h, members);
        }

        // 7. Merge nodes: blocks with >= 2 forward (non-backedge) predecessors.
        let mut is_merge = vec![false; n];
        for b in 0..n {
            let fwd_preds = preds[b]
                .iter()
                .filter(|&&p| !dominates_in(&idom, b, p))
                .count();
            if fwd_preds >= 2 {
                is_merge[b] = true;
            }
        }

        Self {
            blocks,
            preds,
            succs,
            idom,
            dom_children,
            loop_headers,
            loop_members,
            is_merge,
            is_reducible,
            reachable_pcs,
        }
    }

    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        dominates_in(&self.idom, a, b)
    }

    /// Lower this CFG to a Ramsey "Beyond Relooper" structured WebAssembly tree.
    /// Returns `None` if the CFG is irreducible (caller falls back to `loop` + `br_table`).
    pub fn build_structured(&self) -> Option<StructuredNode> {
        if !self.is_reducible || self.blocks.is_empty() {
            return None;
        }
        let mut ctx = Vec::new();
        self.do_tree(0, &mut ctx)
    }

    fn do_tree(&self, x: usize, ctx: &mut Vec<CtxFrame>) -> Option<StructuredNode> {
        let is_loop = self.loop_headers.contains(&x);
        if is_loop {
            let members = &self.loop_members[&x];
            let mut outer_blocks: Vec<usize> = self.dom_children[x]
                .iter()
                .copied()
                .filter(|y| !members.contains(y))
                .collect();
            let mut inner_merges: Vec<usize> = self.dom_children[x]
                .iter()
                .copied()
                .filter(|y| members.contains(y) && self.is_merge[*y])
                .collect();
            // Already sorted ascending by RPO because `dom_children[x]` was built in 1..n order.
            outer_blocks.sort_unstable();
            inner_merges.sort_unstable();
            self.wrap_blocks(x, &outer_blocks, true, &inner_merges, ctx)
        } else {
            let mut merge_children: Vec<usize> = self.dom_children[x]
                .iter()
                .copied()
                .filter(|&y| self.is_merge[y])
                .collect();
            merge_children.sort_unstable();
            self.wrap_blocks(x, &merge_children, false, &[], ctx)
        }
    }

    fn wrap_blocks(
        &self,
        x: usize,
        blocks_asc: &[usize],
        wrap_loop: bool,
        inner_merges: &[usize],
        ctx: &mut Vec<CtxFrame>,
    ) -> Option<StructuredNode> {
        if let Some((&last, rest)) = blocks_asc.split_last() {
            // Largest RPO goes outermost so earlier siblings can branch forward to it!
            ctx.push(CtxFrame::Block(last));
            let inner = self.wrap_blocks(x, rest, wrap_loop, inner_merges, ctx)?;
            ctx.pop();
            let after = self.do_tree(last, ctx)?;
            Some(StructuredNode::Block {
                target: last,
                inner: Box::new(inner),
                after: Box::new(after),
            })
        } else if wrap_loop {
            ctx.push(CtxFrame::Loop(x));
            let body = self.wrap_blocks(x, inner_merges, false, &[], ctx)?;
            ctx.pop();
            Some(StructuredNode::Loop {
                header: x,
                body: Box::new(body),
            })
        } else {
            self.emit_basic(x, ctx)
        }
    }

    fn emit_basic(&self, x: usize, ctx: &mut Vec<CtxFrame>) -> Option<StructuredNode> {
        let term = match self.blocks[x].term {
            Terminator::Return(r) => StructuredTerm::Return(r),
            Terminator::ReturnUndefined => StructuredTerm::ReturnUndefined,
            Terminator::Jump(dst) => match self.branch_target_depth(x, dst, ctx) {
                Some(depth) => StructuredTerm::Br(depth),
                None => {
                    if self.is_inline_child(x, dst) {
                        StructuredTerm::Inline(Box::new(self.do_tree(dst, ctx)?))
                    } else {
                        return None;
                    }
                }
            },
            Terminator::Branch {
                cond,
                then_blk,
                else_blk,
            } => {
                let then_br = self.branch_target_depth(x, then_blk, ctx);
                let else_br = self.branch_target_depth(x, else_blk, ctx);
                match (then_br, else_br) {
                    (Some(td), Some(ed)) => StructuredTerm::BranchBothBr {
                        cond,
                        then_depth: td,
                        else_depth: ed,
                    },
                    (Some(td), None) => {
                        if !self.is_inline_child(x, else_blk) {
                            return None;
                        }
                        let else_node = self.do_tree(else_blk, ctx)?;
                        StructuredTerm::BranchThenBr {
                            cond,
                            then_depth: td,
                            else_node: Box::new(else_node),
                        }
                    }
                    (None, Some(ed)) => {
                        if !self.is_inline_child(x, then_blk) {
                            return None;
                        }
                        let then_node = self.do_tree(then_blk, ctx)?;
                        StructuredTerm::BranchElseBr {
                            cond,
                            else_depth: ed,
                            then_node: Box::new(then_node),
                        }
                    }
                    (None, None) => {
                        if !self.is_inline_child(x, then_blk) || !self.is_inline_child(x, else_blk) {
                            return None;
                        }
                        ctx.push(CtxFrame::If);
                        let then_node = self.do_tree(then_blk, ctx)?;
                        let else_node = self.do_tree(else_blk, ctx)?;
                        ctx.pop();
                        StructuredTerm::BranchIfElse {
                            cond,
                            then_node: Box::new(then_node),
                            else_node: Box::new(else_node),
                        }
                    }
                }
            }
        };
        Some(StructuredNode::Basic { blk: x, term })
    }

    fn is_inline_child(&self, src: usize, dst: usize) -> bool {
        !self.dominates(dst, src) && !self.is_merge[dst] && self.idom[dst] == src
    }

    fn branch_target_depth(&self, src: usize, dst: usize, ctx: &[CtxFrame]) -> Option<u32> {
        let is_backedge = self.dominates(dst, src);
        for (depth, frame) in ctx.iter().rev().enumerate() {
            match *frame {
                CtxFrame::Loop(h) if is_backedge && h == dst => return Some(depth as u32),
                CtxFrame::Block(b) if !is_backedge && b == dst => return Some(depth as u32),
                _ => {}
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CtxFrame {
    Block(usize),
    Loop(usize),
    If,
}

fn intersect_dom(idom: &[usize], mut b1: usize, mut b2: usize) -> usize {
    while b1 != b2 {
        while b1 > b2 {
            b1 = idom[b1];
        }
        while b2 > b1 {
            b2 = idom[b2];
        }
    }
    b1
}

#[inline]
fn dominates_in(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a == b {
        return true;
    }
    while b > a {
        b = idom[b];
        if b == a {
            return true;
        }
        if b == 0 {
            break;
        }
    }
    a == b
}

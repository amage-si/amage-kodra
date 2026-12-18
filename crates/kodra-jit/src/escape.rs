//! Conservative, 100% sound Escape Analysis & Scalar Replacement of Aggregates (SROA)
//! for `Op::NewObjectLiteral` (and monomorphic inlined call return-literals).
//!
//! Proves via forward must-origin + may-hold + backward liveness fixed-point dataflow across
//! the chunk's full CFG (including `try/catch` handler landing pads) when a small object literal
//! (`count <= INLINE_SLOTS`, distinct non-`__proto__` keys) never escapes the function:
//! - Eliminates heap allocation completely (`live_objects` delta == 0!).
//! - Replaces every `Op::GetProp` / `Op::SetProp` for the literal's static keys with direct
//!   Cranelift SSA `Variable` reads/writes (`use_var`/`def_var`).
//! - Folds truthiness / nullish branches (`JumpIfFalse`/`JumpIfTrue`/`JumpIfNullish`/
//!   `JumpIfNotNullish`/`Not`/`RequireObjectCoercible`) directly since objects are always
//!   truthy, non-nullish, and object-coercible.
//! - Rejects any site where two dynamic instances could overlap across loop iterations,
//!   merge with another value at a CFG join, be captured by a closure, cross an OSR entry,
//!   or escape to any unknown instruction.

use crate::pic;
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Op, PropIc};
use kodra_vm::{Vm, INLINE_SLOTS};
use rustc_hash::{FxHashMap, FxHashSet};

const MAX_SROA_SITES: usize = 16;
const MAX_SROA_REGS: usize = 128;
const MAX_SROA_CODE_LEN: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RegOrigin {
    Uninit,
    Site(u8),
    Other,
}

impl RegOrigin {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (RegOrigin::Uninit, x) | (x, RegOrigin::Uninit) => x,
            (RegOrigin::Site(a), RegOrigin::Site(b)) if a == b => RegOrigin::Site(a),
            _ => RegOrigin::Other,
        }
    }
}

/// A verified non-escaping virtual object allocation eligible for scalar replacement.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SroaSite {
    pub site_id: usize,
    pub alloc_pc: usize,
    /// `chunk.obj_sites` index for local `Op::NewObjectLiteral` (`None` for inlined call return).
    pub obj_site_idx: Option<usize>,
    pub dst_reg: u16,
    pub keys: Vec<Atom>,
    /// `true` when produced by a monomorphic inlined call (guarded at runtime by `fallback_obj_var`).
    pub is_call_return: bool,
}

/// Complete SROA rewrite plan for `compile_boxed_body`.
#[derive(Debug, Clone, Default)]
pub struct SroaPlan {
    pub sites: Vec<SroaSite>,
    /// Local `Op::NewObjectLiteral` PC -> `site_id`
    pub alloc_by_pc: FxHashMap<usize, usize>,
    /// Monomorphic inlined call PC -> `site_id`
    pub call_ret_by_pc: FxHashMap<usize, usize>,
    /// `Op::GetProp` PC -> `(site_id, field_idx)`
    pub get_prop_at: FxHashMap<usize, (usize, usize)>,
    /// `Op::SetProp` PC -> `(site_id, field_idx)`
    pub set_prop_at: FxHashMap<usize, (usize, usize)>,
    /// `JumpIfFalse`/`JumpIfTrue`/`JumpIfNullish`/`JumpIfNotNullish`/`Not`/`RequireObjectCoercible` PC -> `site_id`
    pub truthy_or_coercible_at: FxHashMap<usize, usize>,
    /// For GC-safepoint spill blocks: `tgt_pc -> Vec<(reg, site_id)>` of live local-literal SROA regs
    /// that must be materialized before spilling back to interpreter.
    pub live_at_backedge: FxHashMap<usize, Vec<(usize, usize)>>,
}

impl SroaPlan {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }
}

struct Candidate {
    alloc_pc: usize,
    obj_site_idx: Option<usize>,
    dst_reg: u16,
    keys: Vec<Atom>,
    is_call_return: bool,
}

fn keys_valid_for_sroa(vm: &Vm, keys: &[Atom]) -> bool {
    if keys.len() > INLINE_SLOTS {
        return false;
    }
    for (i, &k) in keys.iter().enumerate() {
        if vm.interner.resolve(k) == "__proto__" {
            return false;
        }
        if keys[..i].contains(&k) {
            return false;
        }
    }
    true
}

/// Fast check used by `LazyCraneliftJit::compile_chunk_opt` to detect if a baseline chunk
/// has at least one non-escaping `Op::NewObjectLiteral` that Tier-2 SROA can eliminate.
pub fn has_sroa_candidate(vm: &Vm, chunk: &Chunk) -> bool {
    if chunk.code.len() > MAX_SROA_CODE_LEN || (chunk.max_regs as usize) > MAX_SROA_REGS {
        return false;
    }
    if !chunk.code.iter().any(|ins| ins.op == Op::NewObjectLiteral) {
        return false;
    }
    let max_regs = chunk.max_regs as usize;
    let mut captured_locals = vec![false; max_regs];
    for ins in &chunk.code {
        if ins.op == Op::CreateClosure {
            let target = ins.get_u32() as usize;
            if let Some(tch) = vm.program.chunks.get(target) {
                for uv in &tch.upvalues {
                    if uv.is_local && (uv.index as usize) < max_regs {
                        captured_locals[uv.index as usize] = true;
                    }
                }
            }
        }
    }
    let empty_ret = FxHashMap::default();
    !analyze_sroa(vm, chunk, &chunk.prop_ics, &captured_locals, &[], &empty_ret).is_empty()
}

/// Runs conservative escape analysis across `chunk`'s CFG and produces a sound `SroaPlan`.
pub fn analyze_sroa(
    vm: &Vm,
    chunk: &Chunk,
    prop_ics: &[PropIc],
    captured_locals: &[bool],
    osr_entries: &[usize],
    inlined_ret_literals: &FxHashMap<usize, Vec<Atom>>,
) -> SroaPlan {
    let code_len = chunk.code.len();
    let max_regs = chunk.max_regs as usize;
    if code_len == 0 || max_regs == 0 || code_len > MAX_SROA_CODE_LEN || max_regs > MAX_SROA_REGS {
        return SroaPlan::default();
    }

    // 1. Collect candidate allocation sites (local `NewObjectLiteral` + monomorphic inlined call returns).
    let mut cands: Vec<Candidate> = Vec::new();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if cands.len() >= MAX_SROA_SITES {
            break;
        }
        if ins.op == Op::NewObjectLiteral {
            let count = ins.flags as usize;
            let site_idx = ins.a as usize;
            let dst = ins.dst;
            if (dst as usize) >= max_regs || captured_locals[dst as usize] {
                continue;
            }
            let Some(site) = chunk.obj_sites.get(site_idx) else {
                continue;
            };
            if site.keys.len() != count || !keys_valid_for_sroa(vm, &site.keys) {
                continue;
            }
            cands.push(Candidate {
                alloc_pc: pc,
                obj_site_idx: Some(site_idx),
                dst_reg: dst,
                keys: site.keys.clone(),
                is_call_return: false,
            });
        } else if matches!(ins.op, Op::Call | Op::CallThis) {
            if let Some(keys) = inlined_ret_literals.get(&pc) {
                let dst = ins.dst;
                if (dst as usize) >= max_regs
                    || captured_locals[dst as usize]
                    || !keys_valid_for_sroa(vm, keys)
                {
                    continue;
                }
                cands.push(Candidate {
                    alloc_pc: pc,
                    obj_site_idx: None,
                    dst_reg: dst,
                    keys: keys.clone(),
                    is_call_return: true,
                });
            }
        }
    }
    if cands.is_empty() {
        return SroaPlan::default();
    }
    let n_cands = cands.len();
    let mut alloc_pc_to_cid: FxHashMap<usize, usize> = FxHashMap::default();
    for (cid, c) in cands.iter().enumerate() {
        alloc_pc_to_cid.insert(c.alloc_pc, cid);
    }

    // 2. Build CFG successors (including catch landing pads conservatively from every PC) & backedges.
    let mut catch_pads: Vec<(usize, u16)> = Vec::new();
    for ins in &chunk.code {
        if ins.op == Op::PushHandler && ins.a != 0xFFFF {
            let cpc = ins.a as usize;
            if cpc < code_len {
                catch_pads.push((cpc, ins.dst));
            }
        }
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); code_len];
    let mut backedge_targets: FxHashSet<usize> = FxHashSet::default();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        let s = &mut succs[pc];
        let mut push_s = |tgt: usize| {
            if tgt < code_len && !s.contains(&tgt) {
                s.push(tgt);
                if tgt <= pc {
                    backedge_targets.insert(tgt);
                }
            }
        };
        match ins.op {
            Op::Jump => push_s(ins.get_u32() as usize),
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                push_s(ins.get_u32() as usize);
                push_s(pc + 1);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                push_s(ins.b as usize);
                push_s(pc + 1);
            }
            Op::Return | Op::ReturnUndefined | Op::Throw => {}
            _ => push_s(pc + 1),
        }
    }

    // 3. Backward liveness (`live_in[pc][reg]`) over normal + catch edges.
    let mut live_in: Vec<Vec<bool>> = vec![vec![false; max_regs]; code_len];
    let mut wbuf: Vec<u16> = Vec::with_capacity(4);
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..code_len).rev() {
            let ins = chunk.code[pc];
            let mut cur = vec![false; max_regs];
            for &sp in &succs[pc] {
                for r in 0..max_regs {
                    cur[r] |= live_in[sp][r];
                }
            }
            for &(cpc, err_reg) in &catch_pads {
                for r in 0..max_regs {
                    if r != err_reg as usize {
                        cur[r] |= live_in[cpc][r];
                    }
                }
            }
            // Kill unconditionally written regs
            wbuf.clear();
            crate::collect_instr_written_regs(ins, &mut wbuf);
            if ins.op == Op::IterNext {
                wbuf.push(ins.dst);
                wbuf.push(ins.b);
            }
            for &w in &wbuf {
                if (w as usize) < max_regs {
                    cur[w as usize] = false;
                }
            }
            // Gen read regs
            for r in 0..max_regs {
                if pic::instr_reads_reg(ins, r as u16) {
                    cur[r] = true;
                }
            }
            if cur != live_in[pc] {
                live_in[pc] = cur;
                changed = true;
            }
        }
    }

    // 4. Forward fixed-point must-origin + may-hold dataflow.
    let mut may_in: Vec<Vec<u16>> = vec![vec![0u16; max_regs]; code_len];
    let mut must_in: Vec<Vec<RegOrigin>> = vec![vec![RegOrigin::Uninit; max_regs]; code_len];
    let mut reachable: Vec<bool> = vec![false; code_len];
    reachable[0] = true;
    for r in 0..max_regs {
        must_in[0][r] = RegOrigin::Other;
    }
    for &epc in osr_entries {
        if epc < code_len {
            reachable[epc] = true;
            for r in 0..max_regs {
                must_in[epc][r] = RegOrigin::Other;
            }
        }
    }

    let mut may_out = vec![0u16; max_regs];
    let mut must_out = vec![RegOrigin::Other; max_regs];
    let mut fwd_changed = true;
    while fwd_changed {
        fwd_changed = false;
        for pc in 0..code_len {
            if !reachable[pc] {
                continue;
            }
            may_out.copy_from_slice(&may_in[pc]);
            must_out.copy_from_slice(&must_in[pc]);

            let ins = chunk.code[pc];
            if let Some(&cid) = alloc_pc_to_cid.get(&pc) {
                let d = ins.dst as usize;
                may_out[d] = 1u16 << cid;
                must_out[d] = RegOrigin::Site(cid as u8);
            } else if ins.op == Op::Move {
                let s = ins.a as usize;
                let d = ins.dst as usize;
                if s < max_regs && d < max_regs {
                    may_out[d] = may_out[s];
                    must_out[d] = must_out[s];
                }
            } else {
                wbuf.clear();
                crate::collect_instr_written_regs(ins, &mut wbuf);
                if ins.op == Op::IterNext {
                    wbuf.push(ins.dst);
                    wbuf.push(ins.b);
                }
                for &w in &wbuf {
                    if (w as usize) < max_regs {
                        may_out[w as usize] = 0;
                        must_out[w as usize] = RegOrigin::Other;
                    }
                }
            }

            // Propagate along normal edges (skipping provably dead branches when testing a
            // local `NewObjectLiteral`, which is guaranteed truthy and non-nullish!).
            let skip_edge: Option<usize> = match ins.op {
                Op::JumpIfFalse | Op::JumpIfNullish => {
                    if let RegOrigin::Site(cid) = must_in[pc][ins.dst as usize] {
                        (!cands[cid as usize].is_call_return).then_some(ins.get_u32() as usize)
                    } else {
                        None
                    }
                }
                Op::JumpIfTrue | Op::JumpIfNotNullish => {
                    if let RegOrigin::Site(cid) = must_in[pc][ins.dst as usize] {
                        (!cands[cid as usize].is_call_return).then_some(pc + 1)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            for &sp in &succs[pc] {
                if Some(sp) == skip_edge {
                    continue;
                }
                if !reachable[sp] {
                    reachable[sp] = true;
                    fwd_changed = true;
                }
                for r in 0..max_regs {
                    let nm = may_in[sp][r] | may_out[r];
                    let no = must_in[sp][r].join(must_out[r]);
                    if nm != may_in[sp][r] || no != must_in[sp][r] {
                        may_in[sp][r] = nm;
                        must_in[sp][r] = no;
                        fwd_changed = true;
                    }
                }
            }
            // Propagate along conservative catch edges (from pre-instruction state, clearing err_reg)
            for &(cpc, err_reg) in &catch_pads {
                if !reachable[cpc] {
                    reachable[cpc] = true;
                    fwd_changed = true;
                }
                for r in 0..max_regs {
                    let (src_may, src_must) = if r == err_reg as usize {
                        (0u16, RegOrigin::Other)
                    } else {
                        (may_in[pc][r], must_in[pc][r])
                    };
                    let nm = may_in[cpc][r] | src_may;
                    let no = must_in[cpc][r].join(src_must);
                    if nm != may_in[cpc][r] || no != must_in[cpc][r] {
                        may_in[cpc][r] = nm;
                        must_in[cpc][r] = no;
                        fwd_changed = true;
                    }
                }
            }
        }
    }

    // 5. Soundness & Escape Validation Pass.
    let mut escaped = vec![false; n_cands];

    // Check 1: Unreachable alloc site, loop-carried overlap, OSR entries, captured locals,
    // and call-return candidates live across a backedge (GC-safepoint materialization needs obj_site_idx).
    for (cid, cand) in cands.iter().enumerate() {
        let bit = 1u16 << cid;
        if !reachable[cand.alloc_pc] {
            escaped[cid] = true;
            continue;
        }
        // Reject if any OTHER live register already holds this same site on entry to `alloc_pc`
        // (prevents two dynamic instances of the same allocation site from sharing one SSA tuple!).
        for r in 0..max_regs {
            if r != cand.dst_reg as usize
                && (may_in[cand.alloc_pc][r] & bit) != 0
                && live_in[cand.alloc_pc][r]
            {
                escaped[cid] = true;
                break;
            }
        }
        if escaped[cid] {
            continue;
        }
        // Reject if reachable at any OSR entry point.
        for &epc in osr_entries {
            if epc < code_len && (0..max_regs).any(|r| (may_in[epc][r] & bit) != 0) {
                escaped[cid] = true;
                break;
            }
        }
        if escaped[cid] {
            continue;
        }
        // Call-return virtual literals lack a caller `obj_site_idx` for GC-safepoint materialization,
        // so require them not to be live across a loop backedge header.
        if cand.is_call_return {
            for &bpc in &backedge_targets {
                if (0..max_regs).any(|r| (may_in[bpc][r] & bit) != 0 && live_in[bpc][r]) {
                    escaped[cid] = true;
                    break;
                }
            }
        }
    }

    // Check 2: Captured locals and every instruction use across all reachable PCs.
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if !reachable[pc] {
            continue;
        }
        // No virtual site may ever reside in a closure-captured local.
        for r in 0..max_regs {
            if captured_locals[r] && may_in[pc][r] != 0 {
                let mut m = may_in[pc][r];
                while m != 0 {
                    let cid = m.trailing_zeros() as usize;
                    escaped[cid] = true;
                    m &= m - 1;
                }
            }
        }

        for r in 0..max_regs {
            let mask = may_in[pc][r];
            if mask == 0 || !pic::instr_reads_reg(ins, r as u16) {
                continue;
            }
            let r16 = r as u16;
            let mut m = mask;
            while m != 0 {
                let cid = m.trailing_zeros() as usize;
                m &= m - 1;
                if escaped[cid] {
                    continue;
                }
                // Must be EXCLUSIVELY this virtual site on every path reaching `pc`!
                if must_in[pc][r] != RegOrigin::Site(cid as u8) {
                    escaped[cid] = true;
                    continue;
                }
                let ok = match ins.op {
                    Op::Move => ins.a == r16 && !captured_locals[ins.dst as usize],
                    Op::GetProp => {
                        if ins.a == r16 {
                            let atom = prop_ics[ins.b as usize].atom;
                            cands[cid].keys.contains(&atom)
                        } else {
                            false
                        }
                    }
                    Op::SetProp => {
                        // Must ONLY be the receiver (`ins.dst`), NEVER the stored value (`ins.a`)!
                        if ins.dst == r16 && ins.a != r16 {
                            let atom = prop_ics[ins.b as usize].atom;
                            cands[cid].keys.contains(&atom)
                        } else {
                            false
                        }
                    }
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => ins.dst == r16,
                    Op::Not | Op::RequireObjectCoercible => ins.a == r16,
                    _ => false,
                };
                if !ok {
                    escaped[cid] = true;
                }
            }
        }
    }

    // Check 3: Ensure no surviving candidate is live at a backedge with mixed origin.
    for &bpc in &backedge_targets {
        if !reachable[bpc] {
            continue;
        }
        for r in 0..max_regs {
            if !live_in[bpc][r] || may_in[bpc][r] == 0 {
                continue;
            }
            let mut m = may_in[bpc][r];
            while m != 0 {
                let cid = m.trailing_zeros() as usize;
                m &= m - 1;
                if !escaped[cid] && must_in[bpc][r] != RegOrigin::Site(cid as u8) {
                    escaped[cid] = true;
                }
            }
        }
    }

    // 6. Build the final compact `SroaPlan` for all surviving (non-escaping) sites!
    let mut plan = SroaPlan::default();
    let mut old_to_new: Vec<Option<usize>> = vec![None; n_cands];
    for (cid, cand) in cands.iter().enumerate() {
        if escaped[cid] {
            continue;
        }
        let new_id = plan.sites.len();
        old_to_new[cid] = Some(new_id);
        if cand.is_call_return {
            plan.call_ret_by_pc.insert(cand.alloc_pc, new_id);
        } else {
            plan.alloc_by_pc.insert(cand.alloc_pc, new_id);
        }
        plan.sites.push(SroaSite {
            site_id: new_id,
            alloc_pc: cand.alloc_pc,
            obj_site_idx: cand.obj_site_idx,
            dst_reg: cand.dst_reg,
            keys: cand.keys.clone(),
            is_call_return: cand.is_call_return,
        });
    }
    if plan.sites.is_empty() {
        return plan;
    }

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if !reachable[pc] {
            continue;
        }
        match ins.op {
            Op::GetProp => {
                if let RegOrigin::Site(old_c) = must_in[pc][ins.a as usize] {
                    if let Some(new_id) = old_to_new[old_c as usize] {
                        let atom = prop_ics[ins.b as usize].atom;
                        let fidx = plan.sites[new_id]
                            .keys
                            .iter()
                            .position(|&k| k == atom)
                            .expect("validated SROA GetProp key");
                        plan.get_prop_at.insert(pc, (new_id, fidx));
                    }
                }
            }
            Op::SetProp => {
                if let RegOrigin::Site(old_c) = must_in[pc][ins.dst as usize] {
                    if let Some(new_id) = old_to_new[old_c as usize] {
                        let atom = prop_ics[ins.b as usize].atom;
                        let fidx = plan.sites[new_id]
                            .keys
                            .iter()
                            .position(|&k| k == atom)
                            .expect("validated SROA SetProp key");
                        plan.set_prop_at.insert(pc, (new_id, fidx));
                    }
                }
            }
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                if let RegOrigin::Site(old_c) = must_in[pc][ins.dst as usize] {
                    if let Some(new_id) = old_to_new[old_c as usize] {
                        plan.truthy_or_coercible_at.insert(pc, new_id);
                    }
                }
            }
            Op::Not | Op::RequireObjectCoercible => {
                if let RegOrigin::Site(old_c) = must_in[pc][ins.a as usize] {
                    if let Some(new_id) = old_to_new[old_c as usize] {
                        plan.truthy_or_coercible_at.insert(pc, new_id);
                    }
                }
            }
            _ => {}
        }
    }

    for &bpc in &backedge_targets {
        if !reachable[bpc] {
            continue;
        }
        let mut live_list: Vec<(usize, usize)> = Vec::new();
        for r in 0..max_regs {
            if !live_in[bpc][r] {
                continue;
            }
            if let RegOrigin::Site(old_c) = must_in[bpc][r] {
                if let Some(new_id) = old_to_new[old_c as usize] {
                    live_list.push((r, new_id));
                }
            }
        }
        if !live_list.is_empty() {
            plan.live_at_backedge.insert(bpc, live_list);
        }
    }

    plan
}

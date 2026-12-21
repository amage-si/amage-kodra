//! Partial Escape Analysis (PEA) & Scalar Replacement of Aggregates (SROA) for `kodra-turbo`.
//!
//! Eliminates short-lived heap object AND array allocations (`Op::NewObjectLiteral`,
//! `Op::NewObject`, `Op::NewEmptyArray`, and `Op::NewArray`) produced by inlined methods,
//! parsers, validators (`zod`, `yaml`, `acorn`), and result wrappers (`{ value, issues: [] }`)
//! without compromising JS semantics or deoptimization soundness:
//!
//! 1. **Full Object & Array Scalar Replacement (0 bytes allocated):** when an allocation never
//!    escapes to a `Return`, call, external store, merge `BlockParam`, generic op, or live
//!    `DeoptState`:
//!    - Inline object loads (`LoadOwnInline`) fold directly to their scalar SSA values.
//!    - Array length reads (`LoadArrayLen`, `GetLengthGeneric`) fold to `ConstI32(len)` /
//!      `ConstTagged(TAG_INT | len)` and constant-index element reads (`LoadArrayElem`,
//!      `GetElemGeneric`) fold directly to their scalar SSA elements.
//!    - Sequential `StoreOwnInline`, `StoreArrayElem`, and `ArrayPush` (`len < 8`) update the
//!      virtual state along the dominator tree and vanish if the aggregate never escapes.
//!    - `ToBool` on a fresh object/array folds to `ConstBool(true)`, and constant `ToBool` /
//!      `CmpI32` / `Branch(ConstBool)` fold into unconditional `Jump`s so dead `if (issues.length)`
//!      error branches are pruned in the very next fixed-point round!
//! 2. **Nested Aggregate Cascade:** runs up to 4 fixed-point rounds so nested non-escaping
//!    aggregates (`{ value: x, issues: [] }`, `{ data: { x, y } }`) dissolve completely from
//!    outside in.
//! 3. **Pre-Escape Forwarding & Guard Elimination:** even when an object/array eventually escapes,
//!    dominating reads and redundant `GuardShape`/`GuardKind`/`GuardDenseArray` checks strictly
//!    prior to the escape are still folded away.
//! 4. **Partial Escape Sinking (Graal/Turboshaft style):** when a `NewObjectLiteral`,
//!    `NewEmptyArray`, or `NewArray` only escapes inside a single dominated cold/error subtree
//!    (never deeper in a loop than its definition) and its slots/elements are statically known
//!    on entry to that block, the allocation is sunk into the escape block with up-to-date
//!    values — giving **0 bytes allocated on the hot path** while preserving exact materialization
//!    on the escape path!

use crate::ir::{
    BlockId, DeoptId, DeoptState, FloatCc, InstId, IntCc, Op, Repr, TurboFunc, ValueId,
    ValueRange, ValueType,
};
use crate::verify::{block_succs, compute_domtree, dominates};
use kodra_vm::{ObjKind, Value, INLINE_SLOTS, TAG_INT};
use rustc_hash::{FxHashMap, FxHashSet};

/// Maximum array length whose individual elements are tracked virtually (must be `<= MAX_STAGED_ARGS`).
const MAX_VIRTUAL_ARRAY_ELEMS: usize = 8;

/// Maximum instructions in a join block eligible for PEA diamond jump-threading.
const MAX_THREAD_JOIN_INSTS: usize = 24;

/// Maximum diamond jump-threads performed per PEA round.
const MAX_DIAMOND_THREADS_PER_ROUND: usize = 24;

/// Telemetry returned by [`run_pea`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PeaStats {
    /// Total candidate allocations (`NewObjectLiteral` / `NewObject` / `NewEmptyArray` / `NewArray`)
    /// inspected across rounds.
    pub candidates: usize,
    /// Allocations completely eliminated (0 bytes allocated on heap).
    pub eliminated_allocs: usize,
    /// Allocations sunk from a hot dominating block into a cold/branch escape block.
    pub sunk_allocs: usize,
    /// `LoadOwnInline` / `LoadArrayLen` / `GetLengthGeneric` / `LoadArrayElem` / `GetElemGeneric`
    /// instructions replaced directly with scalar or constant SSA values.
    pub forwarded_loads: usize,
    /// `GuardObjPtr`, `GuardShape`, `GuardKind`, `GuardDenseArray`, `BoxObjPtr`, `StoreOwnInline`,
    /// `StoreArrayElem`, `ArrayPush`, `ToBool`, `CmpI32`, or `Branch` instructions eliminated/folded.
    pub eliminated_ops: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocKind {
    ObjectLiteral {
        shape_id: u32,
        chunk_idx: u32,
        site_idx: u16,
        field_count: u8,
    },
    EmptyObject,
    EmptyArray,
    ArrayLiteral {
        init_len: u32,
    },
}

impl AllocKind {
    #[inline]
    const fn is_array(self) -> bool {
        matches!(self, AllocKind::EmptyArray | AllocKind::ArrayLiteral { .. })
    }
}

#[derive(Clone, Debug)]
struct AllocCand {
    alloc_iid: InstId,
    alloc_val: ValueId,
    def_bb: BlockId,
    kind: AllocKind,
    init_slots: [Option<ValueId>; INLINE_SLOTS],
    init_arr_elems: [Option<ValueId>; MAX_VIRTUAL_ARRAY_ELEMS],
}

/// Virtual aggregate state tracked along a dominator-tree path.
#[derive(Clone, Copy, Debug)]
struct VirtualState {
    slots: [Option<ValueId>; INLINE_SLOTS],
    known_shape: Option<u32>,
    arr_len: Option<i32>,
    arr_elems: [Option<ValueId>; MAX_VIRTUAL_ARRAY_ELEMS],
    /// `true` once the aggregate has escaped along the current path (or in a predecessor/loop),
    /// meaning external code could mutate any slot/element/length or transition its shape.
    escaped_here: bool,
}

impl VirtualState {
    fn from_cand(cand: &AllocCand) -> Self {
        let (known_shape, arr_len) = match cand.kind {
            AllocKind::ObjectLiteral { shape_id, .. } => (Some(shape_id), None),
            AllocKind::EmptyObject => (None, None),
            AllocKind::EmptyArray => (None, Some(0)),
            AllocKind::ArrayLiteral { init_len, .. } => (None, Some(init_len as i32)),
        };
        Self {
            slots: cand.init_slots,
            known_shape,
            arr_len,
            arr_elems: cand.init_arr_elems,
            escaped_here: false,
        }
    }

    fn invalidate_all(&mut self) {
        self.slots = [None; INLINE_SLOTS];
        self.known_shape = None;
        self.arr_len = None;
        self.arr_elems = [None; MAX_VIRTUAL_ARRAY_ELEMS];
        self.escaped_here = true;
    }
}

#[inline]
fn inline_slot_from_off(byte_off: i32) -> Option<usize> {
    if byte_off >= 16 && (byte_off - 16) % 8 == 0 {
        let slot = ((byte_off - 16) / 8) as usize;
        if slot < INLINE_SLOTS {
            return Some(slot);
        }
    }
    None
}

#[inline]
fn resolve_subst(subst: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let mut hops = 0;
    let max_hops = subst.len();
    while let Some(&next) = subst.get(&v) {
        if next == v || hops >= max_hops {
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

#[inline]
fn const_i32_of(func: &TurboFunc, v: ValueId) -> Option<i32> {
    match def_op(func, v) {
        Some(Op::ConstI32(k)) => Some(k),
        _ => None,
    }
}

#[inline]
fn const_tagged_i32_of(func: &TurboFunc, v: ValueId) -> Option<i32> {
    match def_op(func, v) {
        Some(Op::BoxI32 { val }) => const_i32_of(func, val),
        Some(Op::ConstTagged(bits)) if (bits >> 48) == (TAG_INT >> 48) => Some(bits as u32 as i32),
        _ => None,
    }
}

#[inline]
fn eval_int_cc(cc: IntCc, a: i32, b: i32) -> bool {
    match cc {
        IntCc::Eq => a == b,
        IntCc::Ne => a != b,
        IntCc::Lt => a < b,
        IntCc::Le => a <= b,
        IntCc::Gt => a > b,
        IntCc::Ge => a >= b,
        IntCc::Ult => (a as u32) < (b as u32),
        IntCc::Ule => (a as u32) <= (b as u32),
        IntCc::Ugt => (a as u32) > (b as u32),
        IntCc::Uge => (a as u32) >= (b as u32),
    }
}

#[inline]
fn eval_float_cc(cc: FloatCc, a: f64, b: f64) -> bool {
    match cc {
        FloatCc::Eq => a == b,
        FloatCc::Ne => a != b,
        FloatCc::Lt => a < b,
        FloatCc::Le => a <= b,
        FloatCc::Gt => a > b,
        FloatCc::Ge => a >= b,
    }
}

/// Invalidate `root_cid` and every inner candidate transitively captured inside its fields/elems.
#[inline]
fn invalidate_with_children(
    states: &mut FxHashMap<usize, VirtualState>,
    captured_children: &[Vec<usize>],
    root_cid: usize,
) {
    if let Some(st) = states.get_mut(&root_cid) {
        st.invalidate_all();
    }
    if captured_children[root_cid].is_empty() {
        return;
    }
    let mut work: Vec<usize> = captured_children[root_cid].clone();
    while let Some(cid) = work.pop() {
        if let Some(st) = states.get_mut(&cid) {
            if !st.escaped_here {
                st.invalidate_all();
            }
        }
        for &child in &captured_children[cid] {
            if !work.contains(&child) {
                work.push(child);
            }
        }
    }
}

/// Run Partial Escape Analysis & Scalar Replacement (Objects + Arrays) on `func`.
///
/// Safe to invoke inside `opt::optimize` right after `gvn_and_guards` (and before `dce` / `licm`).
/// Maintains all [`crate::verify::verify_func`] SSA, typing, and dominance invariants.
pub fn run_pea(func: &mut TurboFunc) -> PeaStats {
    let mut total = PeaStats::default();
    // Up to 6 fixed-point rounds to dissolve nested non-escaping aggregates (`{ value, issues: [] }`),
    // thread Zod-style virtual length-check diamonds, and sink cold-only error allocations!
    for _round in 0..6 {
        let round_stats = run_pea_round(func);
        total.candidates += round_stats.candidates;
        total.eliminated_allocs += round_stats.eliminated_allocs;
        total.sunk_allocs += round_stats.sunk_allocs;
        total.forwarded_loads += round_stats.forwarded_loads;
        total.eliminated_ops += round_stats.eliminated_ops;
        let changed = round_stats.eliminated_allocs > 0
            || round_stats.sunk_allocs > 0
            || round_stats.forwarded_loads > 0
            || round_stats.eliminated_ops > 0;
        if !changed {
            break;
        }
    }
    total
}

fn run_pea_round(func: &mut TurboFunc) -> PeaStats {
    let mut stats = PeaStats::default();
    func.rebuild_preds();
    let (idom, rpo) = compute_domtree(func);
    if rpo.is_empty() {
        return stats;
    }

    // 1. Discover candidate object & array allocations in RPO (zero-overhead early exit if none!).
    let mut cands: Vec<AllocCand> = Vec::new();
    let mut alias_of: FxHashMap<ValueId, usize> = FxHashMap::default();

    for &bb in &rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            let inst = func.insts[iid.idx()];
            match inst.op {
                Op::NewObjectLiteral {
                    shape_id,
                    chunk_idx,
                    site_idx,
                    fields,
                } if shape_id != u32::MAX => {
                    let fvals = func.value_list(fields);
                    if fvals.len() <= INLINE_SLOTS {
                        let mut init_slots = [None; INLINE_SLOTS];
                        for (i, &fv) in fvals.iter().enumerate() {
                            init_slots[i] = Some(fv);
                        }
                        let cid = cands.len();
                        cands.push(AllocCand {
                            alloc_iid: iid,
                            alloc_val: inst.result,
                            def_bb: bb,
                            kind: AllocKind::ObjectLiteral {
                                shape_id,
                                chunk_idx,
                                site_idx,
                                field_count: fvals.len() as u8,
                            },
                            init_slots,
                            init_arr_elems: [None; MAX_VIRTUAL_ARRAY_ELEMS],
                        });
                        alias_of.insert(inst.result, cid);
                    }
                }
                Op::NewObject => {
                    let cid = cands.len();
                    cands.push(AllocCand {
                        alloc_iid: iid,
                        alloc_val: inst.result,
                        def_bb: bb,
                        kind: AllocKind::EmptyObject,
                        init_slots: [None; INLINE_SLOTS],
                        init_arr_elems: [None; MAX_VIRTUAL_ARRAY_ELEMS],
                    });
                    alias_of.insert(inst.result, cid);
                }
                Op::NewEmptyArray => {
                    let cid = cands.len();
                    cands.push(AllocCand {
                        alloc_iid: iid,
                        alloc_val: inst.result,
                        def_bb: bb,
                        kind: AllocKind::EmptyArray,
                        init_slots: [None; INLINE_SLOTS],
                        init_arr_elems: [None; MAX_VIRTUAL_ARRAY_ELEMS],
                    });
                    alias_of.insert(inst.result, cid);
                }
                Op::NewArray { elems } => {
                    let evals = func.value_list(elems);
                    let track_elems = evals.len() <= MAX_VIRTUAL_ARRAY_ELEMS;
                    let mut init_arr_elems = [None; MAX_VIRTUAL_ARRAY_ELEMS];
                    if track_elems {
                        for (i, &ev) in evals.iter().enumerate() {
                            init_arr_elems[i] = Some(ev);
                        }
                    }
                    let cid = cands.len();
                    cands.push(AllocCand {
                        alloc_iid: iid,
                        alloc_val: inst.result,
                        def_bb: bb,
                        kind: AllocKind::ArrayLiteral {
                            init_len: evals.len() as u32,
                        },
                        init_slots: [None; INLINE_SLOTS],
                        init_arr_elems,
                    });
                    alias_of.insert(inst.result, cid);
                }
                Op::GuardObjPtr { val, .. } => {
                    if let Some(&cid) = alias_of.get(&val) {
                        alias_of.insert(inst.result, cid);
                    }
                }
                Op::BoxObjPtr { obj_ptr } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        alias_of.insert(inst.result, cid);
                    }
                }
                _ => {}
            }
        }
    }

    if cands.is_empty() {
        stats.eliminated_ops += eliminate_dead_inline_stores(func, &rpo);
        return stats;
    }
    stats.candidates = cands.len();

    let nb = func.blocks.len();
    let nc = cands.len();

    // Build parent -> captured-child DAG (`{ value, issues: [] }` captures `issues` in `payload`).
    // Creating the parent does NOT mutate the child; the child only escapes/invalidates when
    // the parent itself escapes or has an ambiguous slot/element load!
    let mut captured_children: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for cid in 0..nc {
        match cands[cid].kind {
            AllocKind::ObjectLiteral { .. } => {
                for v in cands[cid].init_slots.into_iter().flatten() {
                    if let Some(&ocid) = alias_of.get(&v) {
                        if ocid != cid && !captured_children[cid].contains(&ocid) {
                            captured_children[cid].push(ocid);
                        }
                    }
                }
            }
            AllocKind::ArrayLiteral { init_len }
                if (init_len as usize) <= MAX_VIRTUAL_ARRAY_ELEMS =>
            {
                for v in cands[cid].init_arr_elems.into_iter().flatten() {
                    if let Some(&ocid) = alias_of.get(&v) {
                        if ocid != cid && !captured_children[cid].contains(&ocid) {
                            captured_children[cid].push(ocid);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Compute natural loop bodies so we accurately handle loop-header invalidation and
    //    guarantee we NEVER sink an allocation into a deeper loop.
    let mut loop_bodies: FxHashMap<BlockId, FxHashSet<BlockId>> = FxHashMap::default();
    let mut block_loop_depth = vec![0u16; nb];
    for &bb in &rpo {
        for succ in block_succs(func, bb) {
            if dominates(&idom, succ, bb) {
                let body = loop_bodies.entry(succ).or_default();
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
    for body in loop_bodies.values() {
        for &b in body {
            block_loop_depth[b.idx()] = block_loop_depth[b.idx()].saturating_add(1);
        }
    }

    // 3. Pre-scan per-block inline slot writes, array mutations, array pushes, and hard escapes
    //    per candidate so merge points & loop headers invalidate stale state with 100% precision.
    let mut block_slot_writes: Vec<FxHashMap<usize, u8>> = vec![FxHashMap::default(); nb];
    let mut block_arr_elem_writes: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); nb];
    let mut block_arr_pushed: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); nb];
    let mut block_escapes: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); nb];

    for &bb in &rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            let inst = func.insts[iid.idx()];
            if let Some(&cid) = alias_of.get(&inst.result) {
                if cands[cid].alloc_iid == iid {
                    // Tracked `ObjectLiteral` / small `ArrayLiteral` capture children lazily via
                    // `captured_children`; oversized `ArrayLiteral` (`> 8` elems) escapes children eagerly.
                    let eager_escape = matches!(
                        cands[cid].kind,
                        AllocKind::ArrayLiteral { init_len } if (init_len as usize) > MAX_VIRTUAL_ARRAY_ELEMS
                    );
                    if eager_escape {
                        func.for_each_use(iid, false, |v| {
                            if let Some(&ocid) = alias_of.get(&v) {
                                if ocid != cid {
                                    block_escapes[bb.idx()].insert(ocid);
                                }
                            }
                        });
                    }
                    continue;
                }
            }
            match inst.op {
                Op::GuardObjPtr { .. } | Op::BoxObjPtr { .. } | Op::ToBool { .. } => {
                    // Virtual-safe uses (checked individually in Phase 4).
                }
                Op::GuardShape {
                    obj_ptr, shape_id, ..
                } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let ok = matches!(
                            cands[cid].kind,
                            AllocKind::ObjectLiteral { shape_id: s, .. } if s == shape_id
                        );
                        if !ok {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::GuardKind { obj_ptr, kind, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let expected = if cands[cid].kind.is_array() {
                            ObjKind::Array as u8
                        } else {
                            ObjKind::Plain as u8
                        };
                        if kind != expected {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::GuardDenseArray { obj_ptr, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if !cands[cid].kind.is_array() {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::LoadOwnInline { obj_ptr, byte_off } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if cands[cid].kind.is_array() || inline_slot_from_off(byte_off).is_none() {
                            block_escapes[bb.idx()].insert(cid);
                        } else if let Some(slot) = inline_slot_from_off(byte_off) {
                            // Extracting a captured child via `LoadOwnInline` creates an unaliased
                            // `ValueId` in this round that could mutate the child in dominated blocks;
                            // mark the child escaped in this round (next round sees it aliased directly!).
                            if let Some(sv) = cands[cid].init_slots[slot] {
                                if let Some(&ocid) = alias_of.get(&sv) {
                                    if ocid != cid {
                                        block_escapes[bb.idx()].insert(ocid);
                                    }
                                }
                            }
                        }
                    }
                }
                Op::StoreOwnInline {
                    obj_ptr,
                    byte_off,
                    val,
                    ..
                } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        block_escapes[bb.idx()].insert(vcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if !cands[cid].kind.is_array() {
                            if let Some(slot) = inline_slot_from_off(byte_off) {
                                *block_slot_writes[bb.idx()].entry(cid).or_insert(0) |= 1u8 << slot;
                            } else {
                                block_escapes[bb.idx()].insert(cid);
                            }
                        } else {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::LoadArrayLen { obj_ptr } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if !cands[cid].kind.is_array() {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::GetLengthGeneric { obj } => {
                    if let Some(&cid) = alias_of.get(&obj) {
                        if !cands[cid].kind.is_array() {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::LoadArrayElem { obj_ptr, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if !cands[cid].kind.is_array() {
                            block_escapes[bb.idx()].insert(cid);
                        } else {
                            for &ocid in &captured_children[cid] {
                                block_escapes[bb.idx()].insert(ocid);
                            }
                        }
                    }
                }
                Op::GetElemGeneric { obj, key, .. } => {
                    if let Some(&kcid) = alias_of.get(&key) {
                        block_escapes[bb.idx()].insert(kcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj) {
                        if !cands[cid].kind.is_array()
                            || const_tagged_i32_of(func, key).is_none()
                        {
                            // Arbitrary key could invoke prototype getters/coercion.
                            block_escapes[bb.idx()].insert(cid);
                        } else {
                            for &ocid in &captured_children[cid] {
                                block_escapes[bb.idx()].insert(ocid);
                            }
                        }
                    }
                }
                Op::StoreArrayElem {
                    obj_ptr, val, ..
                } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        block_escapes[bb.idx()].insert(vcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if cands[cid].kind.is_array() {
                            block_arr_elem_writes[bb.idx()].insert(cid);
                        } else {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                Op::ArrayPush { arr, val } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        block_escapes[bb.idx()].insert(vcid);
                    }
                    if let Some(&cid) = alias_of.get(&arr) {
                        if cands[cid].kind.is_array() && alias_of.get(&val) != Some(&cid) {
                            block_arr_pushed[bb.idx()].insert(cid);
                        } else {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    }
                }
                _ => {
                    func.for_each_use(iid, false, |v| {
                        if let Some(&cid) = alias_of.get(&v) {
                            block_escapes[bb.idx()].insert(cid);
                        }
                    });
                }
            }
            // Note: `DeoptState` snapshots are cold side-exits that NEVER mutate or escape a
            // candidate along the continuing non-deopt path; Phase 5 audits `DeoptState`s with
            // `include_deopt = true` so live snapshots still block elimination and premature sinking.
        }
        // Propagate parent escapes transitively to captured inner candidates!
        if !block_escapes[bb.idx()].is_empty() {
            let mut work: Vec<usize> = block_escapes[bb.idx()].iter().copied().collect();
            while let Some(cid) = work.pop() {
                for &child in &captured_children[cid] {
                    if block_escapes[bb.idx()].insert(child) {
                        work.push(child);
                    }
                }
            }
        }
    }

    // Build dominator-tree children lists.
    let mut dom_children: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
    for &bb in &rpo {
        if bb != BlockId::ENTRY {
            let p = idom[bb.idx()];
            if p != BlockId::INVALID {
                dom_children[p.idx()].push(bb);
            }
        }
    }

    // Precompute merge-block invalidation summaries (slots/elems written, array pushes, & escapes
    // occurring between `idom[bb]` and `bb`, OR inside the loop body if `bb` is a loop header).
    let mut merge_written_slots: Vec<FxHashMap<usize, u8>> = vec![FxHashMap::default(); nb];
    let mut merge_arr_elem_writes: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); nb];
    let mut merge_escaped: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); nb];
    for &bb in &rpo {
        if func.blocks[bb.idx()].preds.len() <= 1 {
            continue;
        }
        let dom = idom[bb.idx()];
        let mut region: FxHashSet<BlockId> = FxHashSet::default();
        if let Some(body) = loop_bodies.get(&bb) {
            for &b in body {
                region.insert(b);
            }
        }
        let mut work: Vec<BlockId> = func.blocks[bb.idx()]
            .preds
            .iter()
            .copied()
            .filter(|&p| p != dom && idom[p.idx()] != BlockId::INVALID)
            .collect();
        for &p in &work {
            region.insert(p);
        }
        while let Some(cur) = work.pop() {
            for &p in &func.blocks[cur.idx()].preds {
                if p != dom && idom[p.idx()] != BlockId::INVALID && region.insert(p) {
                    work.push(p);
                }
            }
        }

        for rbb in region {
            for (&cid, &mask) in &block_slot_writes[rbb.idx()] {
                if dominates(&idom, cands[cid].def_bb, bb) && cands[cid].def_bb != bb {
                    *merge_written_slots[bb.idx()].entry(cid).or_insert(0) |= mask;
                    // Conservative aliasing protection: if a merged slot could hold a captured
                    // child and later be read via unforwarded `LoadOwnInline`, invalidate children.
                    let mut work: Vec<usize> = captured_children[cid].clone();
                    while let Some(child) = work.pop() {
                        if dominates(&idom, cands[child].def_bb, bb) && cands[child].def_bb != bb {
                            if merge_escaped[bb.idx()].insert(child) {
                                work.extend_from_slice(&captured_children[child]);
                            }
                        }
                    }
                }
            }
            for &cid in &block_arr_elem_writes[rbb.idx()] {
                if dominates(&idom, cands[cid].def_bb, bb) && cands[cid].def_bb != bb {
                    merge_arr_elem_writes[bb.idx()].insert(cid);
                    let mut work: Vec<usize> = captured_children[cid].clone();
                    while let Some(child) = work.pop() {
                        if dominates(&idom, cands[child].def_bb, bb) && cands[child].def_bb != bb {
                            if merge_escaped[bb.idx()].insert(child) {
                                work.extend_from_slice(&captured_children[child]);
                            }
                        }
                    }
                }
            }
            // Conditional/loop `ArrayPush` invalidates both `arr_len` and `arr_elems` at merge!
            for &cid in &block_arr_pushed[rbb.idx()] {
                if dominates(&idom, cands[cid].def_bb, bb) && cands[cid].def_bb != bb {
                    merge_escaped[bb.idx()].insert(cid);
                }
            }
            for &cid in &block_escapes[rbb.idx()] {
                if dominates(&idom, cands[cid].def_bb, bb) && cands[cid].def_bb != bb {
                    merge_escaped[bb.idx()].insert(cid);
                }
            }
        }
    }

    // 4. Dominator-tree traversal: forward inline loads, array lengths, array elements, fold
    //    guards & constant branches, and record virtual states at every block entry & exit!
    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut removed_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut virtualized_muts: FxHashSet<InstId> = FxHashSet::default();
    let mut entry_states: Vec<FxHashMap<usize, VirtualState>> = vec![FxHashMap::default(); nb];
    let mut exit_states: Vec<FxHashMap<usize, VirtualState>> = vec![FxHashMap::default(); nb];
    let mut forced_materialize = vec![false; nc];

    let mut stack: Vec<(BlockId, FxHashMap<usize, VirtualState>)> =
        vec![(BlockId::ENTRY, FxHashMap::default())];

    while let Some((bb, mut states)) = stack.pop() {
        // Apply merge invalidations at block entry.
        for (&cid, &mask) in &merge_written_slots[bb.idx()] {
            if let Some(st) = states.get_mut(&cid) {
                for slot in 0..INLINE_SLOTS {
                    if (mask & (1u8 << slot)) != 0 {
                        st.slots[slot] = None;
                    }
                }
            }
        }
        for &cid in &merge_arr_elem_writes[bb.idx()] {
            if let Some(st) = states.get_mut(&cid) {
                st.arr_elems = [None; MAX_VIRTUAL_ARRAY_ELEMS];
            }
        }
        for &cid in &merge_escaped[bb.idx()] {
            invalidate_with_children(&mut states, &captured_children, cid);
        }

        if !states.is_empty() {
            entry_states[bb.idx()] = states.clone();
        }

        let old_insts = func.blocks[bb.idx()].insts.clone();
        for iid in old_insts {
            if !subst.is_empty() {
                func.rewrite_uses(iid, |v| resolve_subst(&subst, v));
            }
            let inst = func.insts[iid.idx()];
            let res = inst.result;

            // Activate virtual state when reaching a candidate's defining instruction.
            // Tracked outer literals do NOT prematurely invalidate inner candidates (invalidation
            // propagates lazily via `captured_children` iff the outer literal actually escapes!).
            if let Some(&cid) = alias_of.get(&res) {
                if cands[cid].alloc_iid == iid {
                    if matches!(
                        cands[cid].kind,
                        AllocKind::ArrayLiteral { init_len }
                            if (init_len as usize) > MAX_VIRTUAL_ARRAY_ELEMS
                    ) {
                        let mut nested_escaped = Vec::new();
                        func.for_each_use(iid, false, |v| {
                            if let Some(&ocid) = alias_of.get(&v) {
                                if ocid != cid {
                                    nested_escaped.push(ocid);
                                }
                            }
                        });
                        for ocid in nested_escaped {
                            invalidate_with_children(&mut states, &captured_children, ocid);
                        }
                    }
                    let mut st = VirtualState::from_cand(&cands[cid]);
                    for s in &mut st.slots {
                        if let Some(v) = *s {
                            *s = Some(resolve_subst(&subst, v));
                        }
                    }
                    for e in &mut st.arr_elems {
                        if let Some(v) = *e {
                            *e = Some(resolve_subst(&subst, v));
                        }
                    }
                    states.insert(cid, st);
                    continue;
                }
            }

            match inst.op {
                Op::GuardObjPtr { .. } | Op::BoxObjPtr { .. } => {
                    // Kept during Phase 4 so any escaping use still has a valid pointer;
                    // Phase 6 strips dead aliases on eliminated allocations.
                }
                Op::GuardShape {
                    obj_ptr, shape_id, ..
                } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if let Some(st) = states.get(&cid) {
                            if !st.escaped_here && st.known_shape == Some(shape_id) {
                                removed_insts.insert(iid);
                                stats.eliminated_ops += 1;
                                continue;
                            }
                        }
                        invalidate_with_children(&mut states, &captured_children, cid);
                    }
                }
                Op::GuardDenseArray { obj_ptr, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if let Some(st) = states.get(&cid) {
                            if !st.escaped_here && cands[cid].kind.is_array() {
                                removed_insts.insert(iid);
                                stats.eliminated_ops += 1;
                                continue;
                            }
                        }
                        invalidate_with_children(&mut states, &captured_children, cid);
                    }
                }
                Op::GuardKind { obj_ptr, kind, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let expected = if cands[cid].kind.is_array() {
                            ObjKind::Array as u8
                        } else {
                            ObjKind::Plain as u8
                        };
                        if let Some(st) = states.get(&cid) {
                            if !st.escaped_here && kind == expected {
                                removed_insts.insert(iid);
                                stats.eliminated_ops += 1;
                                continue;
                            }
                        }
                        invalidate_with_children(&mut states, &captured_children, cid);
                    }
                }
                Op::ToBool { val } => {
                    if let Some(&cid) = alias_of.get(&val) {
                        if let Some(st) = states.get(&cid) {
                            if !st.escaped_here {
                                func.insts[iid.idx()].op = Op::ConstBool(true);
                                stats.eliminated_ops += 1;
                                continue;
                            }
                        }
                    }
                    // Fold `ToBool` on folded array length constants (`0` -> false, `>0` -> true)!
                    let folded_bool = match def_op(func, val) {
                        Some(Op::ConstTagged(bits)) => {
                            if bits == Value::from_int(0).bits()
                                || bits == Value::FALSE.bits()
                                || bits == Value::NULL.bits()
                                || bits == Value::UNDEFINED.bits()
                            {
                                Some(false)
                            } else if bits == Value::TRUE.bits()
                                || ((bits >> 48) == (TAG_INT >> 48) && (bits as u32) != 0)
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Some(Op::BoxI32 { val: inner }) => {
                            const_i32_of(func, inner).map(|k| k != 0)
                        }
                        Some(Op::BoxBool { val: inner }) => match def_op(func, inner) {
                            Some(Op::ConstBool(b)) => Some(b),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(b) = folded_bool {
                        func.insts[iid.idx()].op = Op::ConstBool(b);
                        stats.eliminated_ops += 1;
                        continue;
                    }
                }
                Op::CmpI32 { cc, a, b } => {
                    if let (Some(x), Some(y)) = (const_i32_of(func, a), const_i32_of(func, b)) {
                        func.insts[iid.idx()].op = Op::ConstBool(eval_int_cc(cc, x, y));
                        stats.eliminated_ops += 1;
                        continue;
                    }
                }
                Op::Branch {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    if let Some(Op::ConstBool(b)) = def_op(func, cond) {
                        let (target, args) = if b {
                            (then_bb, then_args)
                        } else {
                            (else_bb, else_args)
                        };
                        func.insts[iid.idx()].op = Op::Jump { target, args };
                        stats.eliminated_ops += 1;
                        // Still check edge args of the surviving jump for escapes!
                        let mut escaped_here_cids = Vec::new();
                        for &v in func.value_list(args) {
                            if let Some(&cid) = alias_of.get(&v) {
                                escaped_here_cids.push(cid);
                            }
                        }
                        for cid in escaped_here_cids {
                            invalidate_with_children(&mut states, &captured_children, cid);
                        }
                        continue;
                    }
                    let mut escaped_here_cids = Vec::new();
                    func.for_each_use(iid, false, |v| {
                        if let Some(&cid) = alias_of.get(&v) {
                            escaped_here_cids.push(cid);
                        }
                    });
                    for cid in escaped_here_cids {
                        invalidate_with_children(&mut states, &captured_children, cid);
                    }
                }
                Op::LoadOwnInline { obj_ptr, byte_off } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let forwarded = (!cands[cid].kind.is_array())
                            .then(|| inline_slot_from_off(byte_off))
                            .flatten()
                            .and_then(|slot| {
                                states.get(&cid).and_then(|st| {
                                    if !st.escaped_here {
                                        st.slots[slot]
                                    } else {
                                        None
                                    }
                                })
                            });
                        if let Some(scalar_v) = forwarded {
                            let scalar_v = resolve_subst(&subst, scalar_v);
                            let dbb = func.values[scalar_v.idx()].def_block;
                            if dominates(&idom, dbb, bb) {
                                subst.insert(res, scalar_v);
                                removed_insts.insert(iid);
                                stats.forwarded_loads += 1;
                                // Any unaliased consumer of `res` in this round wasn't in `alias_of`
                                // during Phase 3, so conservatively invalidate the extracted child
                                // for the remainder of this round (next round tracks it directly!).
                                if let Some(&ocid) = alias_of.get(&scalar_v) {
                                    if ocid != cid {
                                        invalidate_with_children(
                                            &mut states,
                                            &captured_children,
                                            ocid,
                                        );
                                    }
                                }
                                continue;
                            }
                        }
                        // Unforwarded load could yield an unaliased reference to a captured child!
                        for &child in &captured_children[cid] {
                            invalidate_with_children(&mut states, &captured_children, child);
                        }
                        forced_materialize[cid] = true;
                    }
                }
                Op::StoreOwnInline {
                    obj_ptr,
                    byte_off,
                    val,
                    ..
                } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        invalidate_with_children(&mut states, &captured_children, vcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if !cands[cid].kind.is_array() {
                            if let Some(slot) = inline_slot_from_off(byte_off) {
                                if let Some(st) = states.get_mut(&cid) {
                                    if !st.escaped_here {
                                        st.slots[slot] = Some(val);
                                        virtualized_muts.insert(iid);
                                        continue;
                                    }
                                }
                            }
                        }
                        invalidate_with_children(&mut states, &captured_children, cid);
                        forced_materialize[cid] = true;
                    }
                }
                Op::LoadArrayLen { obj_ptr } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        if cands[cid].kind.is_array() {
                            if let Some(st) = states.get(&cid) {
                                if !st.escaped_here {
                                    if let Some(len) = st.arr_len {
                                        func.insts[iid.idx()].op = Op::ConstI32(len);
                                        stats.forwarded_loads += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        forced_materialize[cid] = true;
                    }
                }
                Op::GetLengthGeneric { obj } => {
                    if let Some(&cid) = alias_of.get(&obj) {
                        if cands[cid].kind.is_array() {
                            if let Some(st) = states.get(&cid) {
                                if !st.escaped_here {
                                    if let Some(len) = st.arr_len {
                                        func.insts[iid.idx()].op =
                                            Op::ConstTagged(Value::from_int(len).bits());
                                        func.values[res.idx()].ty = ValueType::Int32;
                                        stats.forwarded_loads += 1;
                                        continue;
                                    }
                                }
                            }
                        }
                        forced_materialize[cid] = true;
                    }
                }
                Op::LoadArrayElem { obj_ptr, idx, .. } => {
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let forwarded = if cands[cid].kind.is_array() {
                            const_i32_of(func, idx).and_then(|k| {
                                states.get(&cid).and_then(|st| {
                                    if !st.escaped_here {
                                        let len = st.arr_len?;
                                        if k >= 0
                                            && k < len
                                            && (k as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                        {
                                            return st.arr_elems[k as usize];
                                        }
                                    }
                                    None
                                })
                            })
                        } else {
                            None
                        };
                        if let Some(elem_v) = forwarded {
                            let elem_v = resolve_subst(&subst, elem_v);
                            let dbb = func.values[elem_v.idx()].def_block;
                            if dominates(&idom, dbb, bb) {
                                subst.insert(res, elem_v);
                                removed_insts.insert(iid);
                                stats.forwarded_loads += 1;
                                if let Some(&ocid) = alias_of.get(&elem_v) {
                                    if ocid != cid {
                                        invalidate_with_children(
                                            &mut states,
                                            &captured_children,
                                            ocid,
                                        );
                                    }
                                }
                                continue;
                            }
                        }
                        for &child in &captured_children[cid] {
                            invalidate_with_children(&mut states, &captured_children, child);
                        }
                        forced_materialize[cid] = true;
                    }
                }
                Op::GetElemGeneric { obj, key, .. } => {
                    if let Some(&kcid) = alias_of.get(&key) {
                        invalidate_with_children(&mut states, &captured_children, kcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj) {
                        let forwarded = if cands[cid].kind.is_array() {
                            const_tagged_i32_of(func, key).and_then(|k| {
                                states.get(&cid).and_then(|st| {
                                    if !st.escaped_here {
                                        let len = st.arr_len?;
                                        if k >= 0
                                            && k < len
                                            && (k as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                        {
                                            return st.arr_elems[k as usize];
                                        }
                                    }
                                    None
                                })
                            })
                        } else {
                            None
                        };
                        if let Some(elem_v) = forwarded {
                            let elem_v = resolve_subst(&subst, elem_v);
                            let dbb = func.values[elem_v.idx()].def_block;
                            if dominates(&idom, dbb, bb) {
                                subst.insert(res, elem_v);
                                removed_insts.insert(iid);
                                stats.forwarded_loads += 1;
                                if let Some(&ocid) = alias_of.get(&elem_v) {
                                    if ocid != cid {
                                        invalidate_with_children(
                                            &mut states,
                                            &captured_children,
                                            ocid,
                                        );
                                    }
                                }
                                continue;
                            }
                        }
                        invalidate_with_children(&mut states, &captured_children, cid);
                        forced_materialize[cid] = true;
                    }
                }
                Op::StoreArrayElem {
                    obj_ptr, idx, val, ..
                } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        invalidate_with_children(&mut states, &captured_children, vcid);
                    }
                    if let Some(&cid) = alias_of.get(&obj_ptr) {
                        let mut handled = false;
                        if cands[cid].kind.is_array() {
                            if let Some(k) = const_i32_of(func, idx) {
                                if let Some(st) = states.get_mut(&cid) {
                                    if !st.escaped_here {
                                        if let Some(len) = st.arr_len {
                                            // Only virtualize in-bounds writes on non-empty arrays
                                            // (writing to CoW EmptyArray always deopts in codegen!).
                                            if len > 0
                                                && k >= 0
                                                && k < len
                                                && (k as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                            {
                                                st.arr_elems[k as usize] = Some(val);
                                                virtualized_muts.insert(iid);
                                                handled = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !handled {
                            let must_invalidate_all = states
                                .get(&cid)
                                .is_some_and(|st| st.arr_len == Some(0))
                                || !cands[cid].kind.is_array();
                            if must_invalidate_all {
                                invalidate_with_children(&mut states, &captured_children, cid);
                            } else {
                                if let Some(st) = states.get_mut(&cid) {
                                    st.arr_elems = [None; MAX_VIRTUAL_ARRAY_ELEMS];
                                }
                                for &child in &captured_children[cid] {
                                    invalidate_with_children(&mut states, &captured_children, child);
                                }
                            }
                            forced_materialize[cid] = true;
                        }
                    }
                }
                Op::ArrayPush { arr, val } => {
                    if let Some(&vcid) = alias_of.get(&val) {
                        invalidate_with_children(&mut states, &captured_children, vcid);
                    }
                    if let Some(&cid) = alias_of.get(&arr) {
                        let mut handled = false;
                        if cands[cid].kind.is_array() && alias_of.get(&val) != Some(&cid) {
                            if let Some(st) = states.get_mut(&cid) {
                                if !st.escaped_here {
                                    if let Some(len) = st.arr_len {
                                        if len >= 0 && (len as usize) < MAX_VIRTUAL_ARRAY_ELEMS {
                                            st.arr_elems[len as usize] = Some(val);
                                            st.arr_len = Some(len + 1);
                                            virtualized_muts.insert(iid);
                                            handled = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !handled {
                            invalidate_with_children(&mut states, &captured_children, cid);
                            forced_materialize[cid] = true;
                        }
                    }
                }
                _ => {
                    // Use `include_deopt = false`: a `DeoptState` is a cold side-exit that never
                    // mutates or escapes a candidate on the continuing path (Phase 5 audits all
                    // `DeoptState`s with `include_deopt = true` to protect live materialization).
                    let mut escaped_here_cids = Vec::new();
                    func.for_each_use(iid, false, |v| {
                        if let Some(&cid) = alias_of.get(&v) {
                            escaped_here_cids.push(cid);
                        }
                    });
                    for cid in escaped_here_cids {
                        invalidate_with_children(&mut states, &captured_children, cid);
                    }
                }
            }
        }

        if !states.is_empty() {
            exit_states[bb.idx()] = states.clone();
        }

        for &child in dom_children[bb.idx()].iter().rev() {
            stack.push((child, states.clone()));
        }
    }

    // Apply all forwarded-load substitutions to `DeoptState`s too.
    if !subst.is_empty() {
        func.rewrite_all_deopts(|v| resolve_subst(&subst, v));
    }

    // Drop instructions already eliminated during Phase 4 (forwarded loads & redundant guards).
    if !removed_insts.is_empty() {
        for &bb in &rpo {
            func.blocks[bb.idx()]
                .insts
                .retain(|iid| !removed_insts.contains(iid));
        }
    }

    // Recompute preds/rpo in case any `Branch(ConstBool)` folded into `Jump`, pruning dead blocks!
    func.rebuild_preds();

    // 4.5 PEA v4 — Zod Diamond Jump-Threading (runs BEFORE Phase 6 sinking so Phase 6 cannot
    //     sink an outer `NewObjectLiteral` into `join_bb` before we thread the diamond!):
    //     When a join block branches on a virtual array length / object slot (e.g.
    //     `if (key.issues.length) -> err_loop else -> happy_path`) and a predecessor reaches the
    //     join with the aggregate still unescaped & statically known (e.g. `ok_bb` with
    //     `issues.length == 0`, while `err_bb` called `issues.push(...)`), clone the join block's
    //     side-effect-safe prefix into a `split_bb` jumping straight to the known target (inserting
    //     `BlockParam`s on the target for any live join-defined values to preserve strict SSA
    //     dominance!). Returning immediately lets the next fixed-point round fold the threaded
    //     length check to 0 and sink the allocation(s) straight into the cold error block!
    if !subst.is_empty() {
        for map in &mut exit_states {
            for st in map.values_mut() {
                for s in &mut st.slots {
                    if let Some(v) = *s {
                        *s = Some(resolve_subst(&subst, v));
                    }
                }
                for e in &mut st.arr_elems {
                    if let Some(v) = *e {
                        *e = Some(resolve_subst(&subst, v));
                    }
                }
            }
        }
    }
    let threaded = thread_virtual_diamonds(func, &cands, &alias_of, &mut exit_states);
    if threaded > 0 {
        stats.eliminated_ops += threaded;
        return stats;
    }

    let (idom, rpo) = compute_domtree(func);

    // 5. Re-audit remaining uses of every candidate after forwarding, guard elimination & pruning!
    let mut escaping_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); nc];
    let mut mut_insts: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); nc];
    let mut surviving_alias_insts: Vec<Vec<(BlockId, InstId, ValueId)>> = vec![Vec::new(); nc];

    for &bb in &rpo {
        for &iid in &func.blocks[bb.idx()].insts {
            let inst = func.insts[iid.idx()];
            if let Some(&cid) = alias_of.get(&inst.result) {
                if cands[cid].alloc_iid == iid {
                    // Any OTHER candidate captured in this allocation's fields/elems (`{ a: inner }`,
                    // `[inner]`) MUST be treated as escaping here so it is NEVER deleted while the
                    // parent allocation survives! (If the parent is eliminated in Phase 6, the next
                    // fixed-point round dissolves the inner candidate cleanly.)
                    func.for_each_use(iid, true, |v| {
                        if let Some(&ocid) = alias_of.get(&v) {
                            if ocid != cid {
                                escaping_blocks[ocid].push(bb);
                            }
                        }
                    });
                    continue;
                }
                if matches!(inst.op, Op::GuardObjPtr { .. } | Op::BoxObjPtr { .. }) {
                    surviving_alias_insts[cid].push((bb, iid, inst.result));
                    let did = inst.op.deopt_id();
                    if did.is_some() {
                        let d = &func.deopts[did.idx()];
                        if d.this_val.is_valid() {
                            if let Some(&ocid) = alias_of.get(&d.this_val) {
                                if ocid != cid {
                                    escaping_blocks[ocid].push(bb);
                                }
                            }
                        }
                        for &(_, v) in &d.vregs {
                            if v.is_valid() {
                                if let Some(&ocid) = alias_of.get(&v) {
                                    if ocid != cid {
                                        escaping_blocks[ocid].push(bb);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            if virtualized_muts.contains(&iid) {
                match inst.op {
                    Op::StoreOwnInline { obj_ptr, val, .. } => {
                        if let Some(&vcid) = alias_of.get(&val) {
                            escaping_blocks[vcid].push(bb);
                        }
                        if let Some(&cid) = alias_of.get(&obj_ptr) {
                            mut_insts[cid].push((bb, iid));
                            continue;
                        }
                    }
                    Op::StoreArrayElem { obj_ptr, val, .. } => {
                        if let Some(&vcid) = alias_of.get(&val) {
                            escaping_blocks[vcid].push(bb);
                        }
                        if let Some(&cid) = alias_of.get(&obj_ptr) {
                            mut_insts[cid].push((bb, iid));
                            continue;
                        }
                    }
                    Op::ArrayPush { arr, val } => {
                        if let Some(&vcid) = alias_of.get(&val) {
                            escaping_blocks[vcid].push(bb);
                        }
                        if let Some(&cid) = alias_of.get(&arr) {
                            mut_insts[cid].push((bb, iid));
                            continue;
                        }
                    }
                    _ => {}
                }
            }

            // Any other surviving instruction using `cid` (normal operand OR DeoptState!) is a real use!
            func.for_each_use(iid, true, |v| {
                if let Some(&cid) = alias_of.get(&v) {
                    escaping_blocks[cid].push(bb);
                }
            });
        }
    }

    // 6. Decide per candidate:
    //    Case A: FULL ELIMINATION (0 escaping uses & not forced_materialize) -> delete alloc +
    //            all virtualized stores/pushes + all `GuardObjPtr`/`BoxObjPtr` of `cid`!
    //    Case B: PARTIAL ESCAPE SINKING (escapes ONLY inside a single dominated non-deeper
    //            subtree rooted at `sink_bb != def_bb`, with all fields/elements known on entry
    //            to `sink_bb`) -> sink `NewObjectLiteral` / `NewEmptyArray` / `NewArray` into `sink_bb`!
    let mut final_delete: FxHashSet<InstId> = FxHashSet::default();

    for cid in 0..nc {
        // If `def_bb` itself was pruned by a folded branch, skip!
        if idom[cands[cid].def_bb.idx()] == BlockId::INVALID {
            continue;
        }

        if !forced_materialize[cid] && escaping_blocks[cid].is_empty() {
            // Case A: Full Scalar Replacement — 0 bytes allocated!
            final_delete.insert(cands[cid].alloc_iid);
            stats.eliminated_allocs += 1;
            for &(_, miid) in &mut_insts[cid] {
                final_delete.insert(miid);
                stats.eliminated_ops += 1;
            }
            for &(_, aiid, _) in &surviving_alias_insts[cid] {
                final_delete.insert(aiid);
                stats.eliminated_ops += 1;
            }
            continue;
        }

        // Case B: Try Partial Escape Sinking for `NewObjectLiteral`, `NewEmptyArray`, or `NewArray`!
        if matches!(cands[cid].kind, AllocKind::EmptyObject) || escaping_blocks[cid].is_empty() {
            continue;
        }
        let def_bb = cands[cid].def_bb;

        // Compute Lowest Common Dominator (`sink_bb`) of all escaping use blocks, then climb up the
        // dominator tree out of any deeper loop so allocations whose escapes live inside a cold
        // error loop (e.g. Zod's `bb190 -> bb50 [preheader] -> bb51 [loop]`) sink right into the
        // cold preheader (`depth == def_depth`) instead of aborting!
        let mut sink_bb = escaping_blocks[cid][0];
        for &eb in &escaping_blocks[cid][1..] {
            while sink_bb != BlockId::INVALID && !dominates(&idom, sink_bb, eb) {
                sink_bb = idom[sink_bb.idx()];
            }
        }
        while sink_bb != BlockId::INVALID
            && sink_bb != def_bb
            && block_loop_depth[sink_bb.idx()] > block_loop_depth[def_bb.idx()]
        {
            sink_bb = idom[sink_bb.idx()];
        }
        if sink_bb == BlockId::INVALID
            || sink_bb == def_bb
            || !dominates(&idom, def_bb, sink_bb)
            || block_loop_depth[sink_bb.idx()] > block_loop_depth[def_bb.idx()]
        {
            continue;
        }

        let Some(entry_st) = entry_states[sink_bb.idx()].get(&cid).copied() else {
            continue;
        };
        if entry_st.escaped_here {
            continue;
        }

        // Compute the materialized `Op` to place at `sink_bb[0]` and check pre-sink mutations!
        let sunk_op: Option<Op> = match cands[cid].kind {
            AllocKind::ObjectLiteral {
                shape_id,
                chunk_idx,
                site_idx,
                field_count,
            } => {
                let fcount = field_count as usize;
                let mut sunk_fields = Vec::with_capacity(fcount);
                let mut ok = true;
                for slot in 0..fcount {
                    let Some(v) = entry_st.slots[slot] else {
                        ok = false;
                        break;
                    };
                    let v = resolve_subst(&subst, v);
                    let vi = func.values[v.idx()];
                    if vi.repr != Repr::Tagged {
                        ok = false;
                        break;
                    }
                    let avail = (vi.def_block != sink_bb
                        && dominates(&idom, vi.def_block, sink_bb))
                        || (vi.def_block == sink_bb && vi.param_index != u16::MAX);
                    if !avail {
                        ok = false;
                        break;
                    }
                    sunk_fields.push(v);
                }
                if ok {
                    for &(mbb, miid) in &mut_insts[cid] {
                        if !dominates(&idom, sink_bb, mbb) {
                            if let Op::StoreOwnInline { byte_off, .. } = func.insts[miid.idx()].op {
                                if inline_slot_from_off(byte_off).is_none_or(|s| s >= fcount) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if ok {
                    let new_fields: ValueRange = func.push_value_list(&sunk_fields);
                    Some(Op::NewObjectLiteral {
                        shape_id,
                        chunk_idx,
                        site_idx,
                        fields: new_fields,
                    })
                } else {
                    None
                }
            }
            AllocKind::EmptyArray | AllocKind::ArrayLiteral { .. } => {
                match entry_st.arr_len {
                    Some(0) => Some(Op::NewEmptyArray),
                    Some(len) if len > 0 && (len as usize) <= MAX_VIRTUAL_ARRAY_ELEMS => {
                        let n = len as usize;
                        let mut sunk_elems = Vec::with_capacity(n);
                        let mut ok = true;
                        for i in 0..n {
                            let Some(v) = entry_st.arr_elems[i] else {
                                ok = false;
                                break;
                            };
                            let v = resolve_subst(&subst, v);
                            let vi = func.values[v.idx()];
                            if vi.repr != Repr::Tagged {
                                ok = false;
                                break;
                            }
                            let avail = (vi.def_block != sink_bb
                                && dominates(&idom, vi.def_block, sink_bb))
                                || (vi.def_block == sink_bb && vi.param_index != u16::MAX);
                            if !avail {
                                ok = false;
                                break;
                            }
                            sunk_elems.push(v);
                        }
                        if ok {
                            let new_elems = func.push_value_list(&sunk_elems);
                            Some(Op::NewArray { elems: new_elems })
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            AllocKind::EmptyObject => None,
        };

        let Some(new_alloc_op) = sunk_op else {
            continue;
        };

        // Partition surviving aliases (`GuardObjPtr`/`BoxObjPtr`) outside `sink_bb`'s subtree.
        let mut can_sink_aliases = true;
        let mut pre_sink_aliases: Vec<(BlockId, InstId, ValueId)> = Vec::new();
        let mut dead_sibling_aliases: Vec<InstId> = Vec::new();
        for &(abb, aiid, aval) in &surviving_alias_insts[cid] {
            if dominates(&idom, sink_bb, abb) {
                continue;
            }
            if !dominates(&idom, abb, sink_bb) {
                dead_sibling_aliases.push(aiid);
                continue;
            }
            let mut deopt_ok = true;
            func.for_each_use(aiid, true, |v| {
                if v != cands[cid].alloc_val && alias_of.get(&v) != Some(&cid) {
                    let vi = func.values[v.idx()];
                    let avail = (vi.def_block != sink_bb
                        && dominates(&idom, vi.def_block, sink_bb))
                        || (vi.def_block == sink_bb && vi.param_index != u16::MAX);
                    if !avail {
                        deopt_ok = false;
                    }
                }
            });
            if !deopt_ok {
                can_sink_aliases = false;
                break;
            }
            pre_sink_aliases.push((abb, aiid, aval));
        }
        if !can_sink_aliases {
            continue;
        }

        // Perform the sink!
        func.insts[cands[cid].alloc_iid.idx()].op = new_alloc_op;
        func.blocks[def_bb.idx()]
            .insts
            .retain(|&id| id != cands[cid].alloc_iid);
        for &(mbb, miid) in &mut_insts[cid] {
            if !dominates(&idom, sink_bb, mbb) {
                final_delete.insert(miid);
                stats.eliminated_ops += 1;
            }
        }
        for aiid in dead_sibling_aliases {
            final_delete.insert(aiid);
            stats.eliminated_ops += 1;
        }
        for &(abb, aiid, _) in &pre_sink_aliases {
            func.blocks[abb.idx()].insts.retain(|&id| id != aiid);
        }
        let mut insert_pos = 0usize;
        func.blocks[sink_bb.idx()]
            .insts
            .insert(insert_pos, cands[cid].alloc_iid);
        func.values[cands[cid].alloc_val.idx()].def_block = sink_bb;
        insert_pos += 1;
        for &(_, aiid, aval) in &pre_sink_aliases {
            func.blocks[sink_bb.idx()].insts.insert(insert_pos, aiid);
            func.values[aval.idx()].def_block = sink_bb;
            insert_pos += 1;
        }
        stats.sunk_allocs += 1;
    }

    if !final_delete.is_empty() {
        for &bb in &rpo {
            func.blocks[bb.idx()]
                .insts
                .retain(|iid| !final_delete.contains(iid));
        }
    }

    // 7. PEA v3 — Case C: Intra-block Allocation Sinking + Init-Field / Push-to-Literal Folding!
    //    Turns `const n = { k: 0, s: 0 }; n.k = 1; n.s = pos; return n;` directly into
    //    `NewObjectLiteral([1, pos]); return n;` (0 StoreOwnInline, 0 write barriers!) and
    //    `const a = []; a.push(x); a.push(y); return a;` into `NewArray([x, y]); return a;`!
    //    Respects every escaping use and every `DeoptState` referencing `cid` as a hard barrier.
    for cid in 0..nc {
        if idom[cands[cid].def_bb.idx()] == BlockId::INVALID {
            continue;
        }
        if final_delete.contains(&cands[cid].alloc_iid) {
            continue;
        }
        if matches!(cands[cid].kind, AllocKind::EmptyObject) {
            continue;
        }
        // Only candidates that still reside in their original `def_bb` (not sunk inter-block)
        // and have at least one virtualized mutation in `def_bb` can benefit.
        let def_bb = cands[cid].def_bb;
        if func.values[cands[cid].alloc_val.idx()].def_block != def_bb {
            continue;
        }
        let has_local_mut = mut_insts[cid].iter().any(|&(mbb, _)| mbb == def_bb);
        if !has_local_mut {
            continue;
        }

        let Some(alloc_pos) = func.blocks[def_bb.idx()]
            .insts
            .iter()
            .position(|&id| id == cands[cid].alloc_iid)
        else {
            continue;
        };

        // Initialize virtual fields/elems from the current `alloc_iid` op.
        let mut cur_slots = [None; INLINE_SLOTS];
        let mut cur_arr_len: Option<i32> = None;
        let mut cur_arr_elems = [None; MAX_VIRTUAL_ARRAY_ELEMS];
        match func.insts[cands[cid].alloc_iid.idx()].op {
            Op::NewObjectLiteral { fields, .. } => {
                let fvals = func.value_list(fields);
                if fvals.len() > INLINE_SLOTS {
                    continue;
                }
                for (i, &fv) in fvals.iter().enumerate() {
                    cur_slots[i] = Some(fv);
                }
            }
            Op::NewEmptyArray => {
                cur_arr_len = Some(0);
            }
            Op::NewArray { elems } => {
                let evals = func.value_list(elems);
                if evals.len() > MAX_VIRTUAL_ARRAY_ELEMS {
                    continue;
                }
                cur_arr_len = Some(evals.len() as i32);
                for (i, &ev) in evals.iter().enumerate() {
                    cur_arr_elems[i] = Some(ev);
                }
            }
            _ => continue,
        }

        let insts_snap = func.blocks[def_bb.idx()].insts.clone();
        let last_idx = insts_snap.len().saturating_sub(1);
        let mut folded_muts: Vec<InstId> = Vec::new();
        let mut pre_aliases: Vec<(InstId, ValueId)> = Vec::new();
        let mut barrier_iid: Option<InstId> = None;

        for pos in (alloc_pos + 1)..insts_snap.len() {
            let iid = insts_snap[pos];
            let inst = func.insts[iid.idx()];

            // Keep track of simple aliases of `cid` (`GuardObjPtr`/`BoxObjPtr`) before barrier.
            if alias_of.get(&inst.result) == Some(&cid)
                && matches!(inst.op, Op::GuardObjPtr { .. } | Op::BoxObjPtr { .. })
            {
                pre_aliases.push((iid, inst.result));
                continue;
            }

            // Absorb virtualized in-block mutations of `cid` before the first observable barrier!
            if virtualized_muts.contains(&iid) {
                match inst.op {
                    Op::StoreOwnInline {
                        obj_ptr,
                        byte_off,
                        val,
                        ..
                    } if alias_of.get(&obj_ptr) == Some(&cid)
                        && alias_of.get(&val) != Some(&cid) =>
                    {
                        if let AllocKind::ObjectLiteral { field_count, .. } = cands[cid].kind {
                            if let Some(slot) = inline_slot_from_off(byte_off) {
                                if slot < field_count as usize
                                    && func.values[val.idx()].repr == Repr::Tagged
                                {
                                    cur_slots[slot] = Some(val);
                                    folded_muts.push(iid);
                                    continue;
                                }
                            }
                        }
                    }
                    Op::StoreArrayElem {
                        obj_ptr, idx, val, ..
                    } if alias_of.get(&obj_ptr) == Some(&cid)
                        && alias_of.get(&val) != Some(&cid) =>
                    {
                        if let (Some(len), Some(k)) = (cur_arr_len, const_i32_of(func, idx)) {
                            if len > 0
                                && k >= 0
                                && k < len
                                && (k as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                && func.values[val.idx()].repr == Repr::Tagged
                            {
                                cur_arr_elems[k as usize] = Some(val);
                                folded_muts.push(iid);
                                continue;
                            }
                        }
                    }
                    Op::ArrayPush { arr, val }
                        if alias_of.get(&arr) == Some(&cid)
                            && alias_of.get(&val) != Some(&cid) =>
                    {
                        if let Some(len) = cur_arr_len {
                            if len >= 0
                                && (len as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                && func.values[val.idx()].repr == Repr::Tagged
                            {
                                cur_arr_elems[len as usize] = Some(val);
                                cur_arr_len = Some(len + 1);
                                folded_muts.push(iid);
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Any instruction referencing `cid` (normal use OR DeoptState) OR the block terminator
            // is the materialization barrier!
            let mut uses_cid = false;
            func.for_each_use(iid, true, |v| {
                if alias_of.get(&v) == Some(&cid) {
                    uses_cid = true;
                }
            });
            if uses_cid || pos == last_idx {
                barrier_iid = Some(iid);
                break;
            }
        }

        let (Some(bar_iid), false) = (barrier_iid, folded_muts.is_empty()) else {
            continue;
        };

        // Construct the folded allocation op with all absorbed stores/pushes baked in!
        let new_op = match cands[cid].kind {
            AllocKind::ObjectLiteral {
                shape_id,
                chunk_idx,
                site_idx,
                field_count,
            } => {
                let fcount = field_count as usize;
                let mut fvals = Vec::with_capacity(fcount);
                let mut ok = true;
                for s in 0..fcount {
                    if let Some(v) = cur_slots[s] {
                        fvals.push(v);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let fields = func.push_value_list(&fvals);
                Op::NewObjectLiteral {
                    shape_id,
                    chunk_idx,
                    site_idx,
                    fields,
                }
            }
            AllocKind::EmptyArray | AllocKind::ArrayLiteral { .. } => match cur_arr_len {
                Some(0) => Op::NewEmptyArray,
                Some(len) if len > 0 && (len as usize) <= MAX_VIRTUAL_ARRAY_ELEMS => {
                    let n = len as usize;
                    let mut evals = Vec::with_capacity(n);
                    let mut ok = true;
                    for i in 0..n {
                        if let Some(v) = cur_arr_elems[i] {
                            evals.push(v);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let elems = func.push_value_list(&evals);
                    Op::NewArray { elems }
                }
                _ => continue,
            },
            AllocKind::EmptyObject => continue,
        };

        // Update allocation op, drop folded mutations, and relocate `alloc_iid` (+ still-used
        // pre-barrier aliases) right before `bar_iid`!
        let folded_set: FxHashSet<InstId> = folded_muts.iter().copied().collect();
        let alias_set: FxHashSet<InstId> = pre_aliases.iter().map(|&(id, _)| id).collect();
        func.insts[cands[cid].alloc_iid.idx()].op = new_op;
        stats.eliminated_ops += folded_muts.len();

        // Check which `pre_aliases` are actually still referenced by any remaining instruction
        // (dead `GuardObjPtr` used only by folded `StoreOwnInline`s vanishes immediately!).
        let mut used_vals: FxHashSet<ValueId> = FxHashSet::default();
        for &bb in &rpo {
            for &iid in &func.blocks[bb.idx()].insts {
                if folded_set.contains(&iid) || alias_set.contains(&iid) {
                    continue;
                }
                func.for_each_use(iid, true, |v| {
                    used_vals.insert(v);
                });
            }
        }
        // Keep transitive chain (if a live `BoxObjPtr` uses a `GuardObjPtr`, keep the `GuardObjPtr`).
        let mut live_pre_aliases: Vec<InstId> = Vec::new();
        for &(aiid, aval) in pre_aliases.iter().rev() {
            if used_vals.contains(&aval) {
                live_pre_aliases.push(aiid);
                func.for_each_use(aiid, false, |v| {
                    used_vals.insert(v);
                });
            } else {
                stats.eliminated_ops += 1;
            }
        }
        live_pre_aliases.reverse();

        let old_bb_insts = std::mem::take(&mut func.blocks[def_bb.idx()].insts);
        let mut new_bb_insts = Vec::with_capacity(old_bb_insts.len());
        for iid in old_bb_insts {
            if iid == cands[cid].alloc_iid
                || folded_set.contains(&iid)
                || alias_set.contains(&iid)
            {
                continue;
            }
            if iid == bar_iid {
                new_bb_insts.push(cands[cid].alloc_iid);
                new_bb_insts.extend_from_slice(&live_pre_aliases);
            }
            new_bb_insts.push(iid);
        }
        func.blocks[def_bb.idx()].insts = new_bb_insts;
    }

    // 8. PEA v3 — Intra-block Dead `StoreOwnInline` Elimination (DSE):
    //    Deletes any `StoreOwnInline(p, off, _)` that is unconditionally overwritten by a later
    //    `StoreOwnInline(p, off, _)` in the same block with no intervening load, guard/deopt, or call!
    stats.eliminated_ops += eliminate_dead_inline_stores(func, &rpo);

    stats
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredEdgeSlot {
    Jump,
    BranchThen,
    BranchElse,
}

/// Returns `true` iff `op` is a non-mutating, `ValueRange`-free instruction that can be safely
/// tail-duplicated along a single threaded predecessor edge (`pred_bb -> split_bb -> target_bb`).
#[inline]
fn is_cloneable_for_threading(op: Op) -> bool {
    matches!(
        op,
        Op::ConstTagged(_)
            | Op::ConstI32(_)
            | Op::ConstF64(_)
            | Op::ConstBool(_)
            | Op::LoadArg { .. }
            | Op::LoadThis
            | Op::LoadConstStr { .. }
            | Op::LoadGlobal { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadClosedUpvalue { .. }
            | Op::LoadCalleeUpvalue { .. }
            | Op::GuardI32 { .. }
            | Op::GuardNumberAsF64 { .. }
            | Op::GuardObjPtr { .. }
            | Op::GuardShape { .. }
            | Op::GuardKind { .. }
            | Op::GuardDenseArray { .. }
            | Op::GuardProtoEpoch { .. }
            | Op::GuardExactBits { .. }
            | Op::GuardClosureChunk { .. }
            | Op::ToBool { .. }
            | Op::I32ToF64 { .. }
            | Op::F64ToI32 { .. }
            | Op::TruncToI32 { .. }
            | Op::BoxI32 { .. }
            | Op::BoxF64 { .. }
            | Op::BoxBool { .. }
            | Op::BoxObjPtr { .. }
            | Op::AddI32Checked { .. }
            | Op::SubI32Checked { .. }
            | Op::MulI32Checked { .. }
            | Op::ModI32Checked { .. }
            | Op::NegI32Checked { .. }
            | Op::AddI32Wrap { .. }
            | Op::SubI32Wrap { .. }
            | Op::MulI32Wrap { .. }
            | Op::BitAndI32 { .. }
            | Op::BitOrI32 { .. }
            | Op::BitXorI32 { .. }
            | Op::ShlI32 { .. }
            | Op::ShrI32 { .. }
            | Op::UshrI32Checked { .. }
            | Op::BitNotI32 { .. }
            | Op::CmpI32 { .. }
            | Op::StrictEqConstI32 { .. }
            | Op::AddF64 { .. }
            | Op::SubF64 { .. }
            | Op::MulF64 { .. }
            | Op::DivF64 { .. }
            | Op::NegF64 { .. }
            | Op::SqrtF64 { .. }
            | Op::FloorF64 { .. }
            | Op::CeilF64 { .. }
            | Op::TruncF64 { .. }
            | Op::AbsF64 { .. }
            | Op::CmpF64 { .. }
            | Op::GenericAdd { .. }
            | Op::GenericSub { .. }
            | Op::GenericMul { .. }
            | Op::GenericDiv { .. }
            | Op::GenericMod { .. }
            | Op::GenericNeg { .. }
            | Op::GenericNot { .. }
            | Op::GenericTypeof { .. }
            | Op::GenericBitAnd { .. }
            | Op::GenericBitOr { .. }
            | Op::GenericBitXor { .. }
            | Op::GenericShl { .. }
            | Op::GenericShr { .. }
            | Op::GenericUshr { .. }
            | Op::GenericBitNot { .. }
            | Op::GenericEq { .. }
            | Op::GenericNeq { .. }
            | Op::GenericStrictEq { .. }
            | Op::GenericStrictNeq { .. }
            | Op::GenericLt { .. }
            | Op::GenericLte { .. }
            | Op::GenericGt { .. }
            | Op::GenericGte { .. }
            | Op::GenericIn { .. }
            | Op::GenericInstanceof { .. }
            | Op::LoadOwnInline { .. }
            | Op::LoadOwnOverflow { .. }
            | Op::LoadProtoInline { .. }
            | Op::LoadProtoOverflow { .. }
            | Op::LoadArrayLen { .. }
            | Op::LoadArrayElem { .. }
            | Op::GetPropGeneric { .. }
            | Op::GetElemGeneric { .. }
            | Op::GetLengthGeneric { .. }
    )
}

/// Replace the `DeoptId` field inside any deopt-carrying `Op`.
fn with_deopt_id(mut op: Op, new_deopt: DeoptId) -> Op {
    match &mut op {
        Op::GuardI32 { deopt, .. }
        | Op::GuardNumberAsF64 { deopt, .. }
        | Op::GuardObjPtr { deopt, .. }
        | Op::GuardShape { deopt, .. }
        | Op::GuardKind { deopt, .. }
        | Op::GuardDenseArray { deopt, .. }
        | Op::GuardProtoEpoch { deopt, .. }
        | Op::GuardExactBits { deopt, .. }
        | Op::GuardClosureChunk { deopt, .. }
        | Op::AddI32Checked { deopt, .. }
        | Op::SubI32Checked { deopt, .. }
        | Op::MulI32Checked { deopt, .. }
        | Op::ModI32Checked { deopt, .. }
        | Op::NegI32Checked { deopt, .. }
        | Op::UshrI32Checked { deopt, .. }
        | Op::LoadArrayElem { deopt, .. }
        | Op::StoreArrayElem { deopt, .. }
        | Op::GenericAdd { deopt, .. }
        | Op::GenericStrictEq { deopt, .. }
        | Op::GenericStrictNeq { deopt, .. }
        | Op::GenericLt { deopt, .. }
        | Op::GenericLte { deopt, .. }
        | Op::GenericGt { deopt, .. }
        | Op::GenericGte { deopt, .. }
        | Op::GetElemGeneric { deopt, .. }
        | Op::GcSafepoint { deopt }
        | Op::Deopt { deopt } => *deopt = new_deopt,
        _ => {}
    }
    op
}

/// Symbolically evaluate `join_bb`'s terminating `Branch` condition under `pred_exit`, returning
/// `Some(branch_dir)` iff a virtual unescaped aggregate state statically determines the branch!
fn eval_join_branch_under_state(
    func: &TurboFunc,
    join_bb: BlockId,
    pred_args: ValueRange,
    cond: ValueId,
    cands: &[AllocCand],
    alias_of: &FxHashMap<ValueId, usize>,
    pred_exit: &FxHashMap<usize, VirtualState>,
) -> Option<bool> {
    let mut sim_alias: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut sim_i32: FxHashMap<ValueId, i32> = FxHashMap::default();
    let mut sim_tagged_i32: FxHashMap<ValueId, i32> = FxHashMap::default();
    let mut sim_f64: FxHashMap<ValueId, f64> = FxHashMap::default();
    let mut sim_bool: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut sim_tagged_bool: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut sim_invalid: FxHashSet<usize> = FxHashSet::default();
    let mut used_virtual = false;

    for (&param_v, &arg_v) in func.blocks[join_bb.idx()]
        .params
        .iter()
        .zip(func.value_list(pred_args).iter())
    {
        sim_alias.insert(param_v, arg_v);
    }

    let resolve_val = |map: &FxHashMap<ValueId, ValueId>, mut v: ValueId| -> ValueId {
        let mut hops = 0;
        let max_hops = map.len();
        while let Some(&next) = map.get(&v) {
            if next == v || hops >= max_hops {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };

    let insts = &func.blocks[join_bb.idx()].insts;
    let body = &insts[..insts.len().saturating_sub(1)];

    for &iid in body {
        let inst = func.insts[iid.idx()];
        let res = inst.result;

        let get_cid = |v: ValueId, map: &FxHashMap<ValueId, ValueId>| -> Option<usize> {
            let rv = resolve_val(map, v);
            alias_of.get(&rv).copied()
        };
        let get_i32 = |v: ValueId,
                       map: &FxHashMap<ValueId, ValueId>,
                       si: &FxHashMap<ValueId, i32>|
         -> Option<i32> {
            si.get(&v)
                .copied()
                .or_else(|| {
                    let rv = resolve_val(map, v);
                    si.get(&rv).copied().or_else(|| const_i32_of(func, rv))
                })
        };
        let get_tagged_i32 = |v: ValueId,
                              map: &FxHashMap<ValueId, ValueId>,
                              sti: &FxHashMap<ValueId, i32>|
         -> Option<i32> {
            sti.get(&v).copied().or_else(|| {
                let rv = resolve_val(map, v);
                sti.get(&rv)
                    .copied()
                    .or_else(|| const_tagged_i32_of(func, rv))
            })
        };
        let get_f64 = |v: ValueId,
                       map: &FxHashMap<ValueId, ValueId>,
                       sf: &FxHashMap<ValueId, f64>|
         -> Option<f64> {
            sf.get(&v).copied().or_else(|| {
                let rv = resolve_val(map, v);
                sf.get(&rv).copied().or_else(|| match def_op(func, rv) {
                    Some(Op::ConstF64(bits)) => Some(f64::from_bits(bits)),
                    _ => None,
                })
            })
        };
        let get_bool = |v: ValueId,
                        map: &FxHashMap<ValueId, ValueId>,
                        sb: &FxHashMap<ValueId, bool>|
         -> Option<bool> {
            sb.get(&v).copied().or_else(|| {
                let rv = resolve_val(map, v);
                sb.get(&rv).copied().or_else(|| match def_op(func, rv) {
                    Some(Op::ConstBool(b)) => Some(b),
                    _ => None,
                })
            })
        };

        match inst.op {
            Op::ConstI32(k) => {
                sim_i32.insert(res, k);
            }
            Op::ConstF64(bits) => {
                sim_f64.insert(res, f64::from_bits(bits));
            }
            Op::ConstBool(b) => {
                sim_bool.insert(res, b);
            }
            Op::ConstTagged(bits) => {
                let tv = Value::from_bits(bits);
                if let Some(k) = tv.as_int() {
                    sim_tagged_i32.insert(res, k);
                } else if let Some(b) = tv.as_bool() {
                    sim_tagged_bool.insert(res, b);
                }
            }
            Op::GuardObjPtr { val, .. } => {
                sim_alias.insert(res, resolve_val(&sim_alias, val));
            }
            Op::BoxObjPtr { obj_ptr } => {
                sim_alias.insert(res, resolve_val(&sim_alias, obj_ptr));
            }
            Op::GuardShape { .. } | Op::GuardKind { .. } | Op::GuardDenseArray { .. } => {}
            Op::LoadOwnInline { obj_ptr, byte_off } => {
                if let Some(cid) = get_cid(obj_ptr, &sim_alias) {
                    if !sim_invalid.contains(&cid) && !cands[cid].kind.is_array() {
                        if let Some(st) = pred_exit.get(&cid) {
                            if !st.escaped_here {
                                if let Some(slot) = inline_slot_from_off(byte_off) {
                                    if let Some(sv) = st.slots[slot] {
                                        sim_alias.insert(res, resolve_val(&sim_alias, sv));
                                        used_virtual = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Op::LoadArrayLen { obj_ptr } => {
                if let Some(cid) = get_cid(obj_ptr, &sim_alias) {
                    if !sim_invalid.contains(&cid) && cands[cid].kind.is_array() {
                        if let Some(st) = pred_exit.get(&cid) {
                            if !st.escaped_here {
                                if let Some(len) = st.arr_len {
                                    sim_i32.insert(res, len);
                                    used_virtual = true;
                                }
                            }
                        }
                    }
                }
            }
            Op::GetLengthGeneric { obj } => {
                if let Some(cid) = get_cid(obj, &sim_alias) {
                    if !sim_invalid.contains(&cid) && cands[cid].kind.is_array() {
                        if let Some(st) = pred_exit.get(&cid) {
                            if !st.escaped_here {
                                if let Some(len) = st.arr_len {
                                    sim_tagged_i32.insert(res, len);
                                    used_virtual = true;
                                }
                            }
                        }
                    }
                }
            }
            Op::LoadArrayElem { obj_ptr, idx, .. } => {
                if let Some(cid) = get_cid(obj_ptr, &sim_alias) {
                    if !sim_invalid.contains(&cid) && cands[cid].kind.is_array() {
                        if let Some(k) = get_i32(idx, &sim_alias, &sim_i32) {
                            if let Some(st) = pred_exit.get(&cid) {
                                if !st.escaped_here {
                                    if let Some(len) = st.arr_len {
                                        if k >= 0
                                            && k < len
                                            && (k as usize) < MAX_VIRTUAL_ARRAY_ELEMS
                                        {
                                            if let Some(ev) = st.arr_elems[k as usize] {
                                                sim_alias.insert(res, resolve_val(&sim_alias, ev));
                                                used_virtual = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Op::BoxI32 { val } => {
                if let Some(k) = get_i32(val, &sim_alias, &sim_i32) {
                    sim_tagged_i32.insert(res, k);
                }
            }
            Op::GuardI32 { val, .. } | Op::TruncToI32 { val } => {
                if let Some(k) = get_tagged_i32(val, &sim_alias, &sim_tagged_i32) {
                    sim_i32.insert(res, k);
                }
            }
            Op::I32ToF64 { val } => {
                if let Some(k) = get_i32(val, &sim_alias, &sim_i32) {
                    sim_f64.insert(res, k as f64);
                }
            }
            Op::GuardNumberAsF64 { val, .. } => {
                if let Some(k) = get_tagged_i32(val, &sim_alias, &sim_tagged_i32) {
                    sim_f64.insert(res, k as f64);
                }
            }
            Op::BoxBool { val } => {
                if let Some(b) = get_bool(val, &sim_alias, &sim_bool) {
                    sim_tagged_bool.insert(res, b);
                }
            }
            Op::ToBool { val } => {
                if let Some(k) = get_tagged_i32(val, &sim_alias, &sim_tagged_i32) {
                    sim_bool.insert(res, k != 0);
                } else if let Some(b) = sim_tagged_bool.get(&val).copied() {
                    sim_bool.insert(res, b);
                } else if let Some(cid) = get_cid(val, &sim_alias) {
                    if !sim_invalid.contains(&cid)
                        && pred_exit.get(&cid).is_some_and(|st| !st.escaped_here)
                    {
                        sim_bool.insert(res, true);
                        used_virtual = true;
                    }
                }
            }
            Op::GenericNot { val } => {
                if let Some(k) = get_tagged_i32(val, &sim_alias, &sim_tagged_i32) {
                    sim_tagged_bool.insert(res, k == 0);
                } else if let Some(b) = sim_tagged_bool.get(&val).copied() {
                    sim_tagged_bool.insert(res, !b);
                } else if let Some(cid) = get_cid(val, &sim_alias) {
                    if !sim_invalid.contains(&cid)
                        && pred_exit.get(&cid).is_some_and(|st| !st.escaped_here)
                    {
                        sim_tagged_bool.insert(res, false);
                        used_virtual = true;
                    }
                }
            }
            Op::CmpI32 { cc, a, b } => {
                if let (Some(x), Some(y)) = (
                    get_i32(a, &sim_alias, &sim_i32),
                    get_i32(b, &sim_alias, &sim_i32),
                ) {
                    sim_bool.insert(res, eval_int_cc(cc, x, y));
                }
            }
            Op::CmpF64 { cc, a, b } => {
                if let (Some(x), Some(y)) = (
                    get_f64(a, &sim_alias, &sim_f64),
                    get_f64(b, &sim_alias, &sim_f64),
                ) {
                    sim_bool.insert(res, eval_float_cc(cc, x, y));
                }
            }
            Op::StrictEqConstI32 { val, imm, invert } => {
                if let Some(k) = get_tagged_i32(val, &sim_alias, &sim_tagged_i32) {
                    sim_bool.insert(res, (k == imm) ^ invert);
                }
            }
            Op::GenericStrictEq { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x == y);
                }
            }
            Op::GenericStrictNeq { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x != y);
                }
            }
            Op::GenericGt { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x > y);
                }
            }
            Op::GenericLt { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x < y);
                }
            }
            Op::GenericGte { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x >= y);
                }
            }
            Op::GenericLte { a, b, .. } => {
                if let (Some(x), Some(y)) = (
                    get_tagged_i32(a, &sim_alias, &sim_tagged_i32),
                    get_tagged_i32(b, &sim_alias, &sim_tagged_i32),
                ) {
                    sim_tagged_bool.insert(res, x <= y);
                }
            }
            _ => {
                // Any other op referencing a candidate conservatively invalidates it locally.
                func.for_each_use(iid, false, |v| {
                    if let Some(cid) = get_cid(v, &sim_alias) {
                        sim_invalid.insert(cid);
                    }
                });
            }
        }
    }

    if !used_virtual {
        return None;
    }
    sim_bool.get(&cond).copied()
}

/// Append `extra_args` to every outgoing edge of `pred_bb` that targets `target_bb`.
fn append_edge_args_to_target(
    func: &mut TurboFunc,
    pred_bb: BlockId,
    target_bb: BlockId,
    extra_args: &[ValueId],
) {
    let Some(&term_iid) = func.blocks[pred_bb.idx()].insts.last() else {
        return;
    };
    let mut op = func.insts[term_iid.idx()].op;
    match &mut op {
        Op::Jump { target, args } => {
            if *target == target_bb {
                let mut v = func.value_list(*args).to_vec();
                v.extend_from_slice(extra_args);
                *args = func.push_value_list(&v);
            }
        }
        Op::Branch {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } => {
            if *then_bb == target_bb {
                let mut v = func.value_list(*then_args).to_vec();
                v.extend_from_slice(extra_args);
                *then_args = func.push_value_list(&v);
            }
            if *else_bb == target_bb {
                let mut v = func.value_list(*else_args).to_vec();
                v.extend_from_slice(extra_args);
                *else_args = func.push_value_list(&v);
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
                if func.shape_cases[ci].target == target_bb {
                    let old_rng = func.shape_cases[ci].args;
                    let mut v = func.value_list(old_rng).to_vec();
                    v.extend_from_slice(extra_args);
                    let new_rng = func.push_value_list(&v);
                    func.shape_cases[ci].args = new_rng;
                }
            }
            if *default_bb == target_bb {
                let mut v = func.value_list(*default_args).to_vec();
                v.extend_from_slice(extra_args);
                *default_args = func.push_value_list(&v);
            }
        }
        _ => {}
    }
    func.insts[term_iid.idx()].op = op;
}

/// Thread predecessor edges past virtual-aggregate length/field join branches (Zod diamond pattern).
fn thread_virtual_diamonds(
    func: &mut TurboFunc,
    cands: &[AllocCand],
    alias_of: &FxHashMap<ValueId, usize>,
    exit_states: &mut [FxHashMap<usize, VirtualState>],
) -> usize {
    let mut threaded = 0usize;

    while threaded < MAX_DIAMOND_THREADS_PER_ROUND {
        func.rebuild_preds();
        let (idom, rpo) = compute_domtree(func);
        if rpo.len() < 4 {
            break;
        }

        // Identify loop headers so we never thread into a loop header.
        let mut loop_headers: FxHashSet<BlockId> = FxHashSet::default();
        for &bb in &rpo {
            for succ in block_succs(func, bb) {
                if dominates(&idom, succ, bb) {
                    loop_headers.insert(succ);
                }
            }
        }

        let mut did_thread = false;

        'join_search: for &join_bb in &rpo {
            if join_bb == BlockId::ENTRY || loop_headers.contains(&join_bb) {
                continue;
            }
            let join_insts = &func.blocks[join_bb.idx()].insts;
            if join_insts.is_empty() || join_insts.len() > MAX_THREAD_JOIN_INSTS {
                continue;
            }
            let term_iid = *join_insts.last().unwrap();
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
            if then_bb == else_bb || then_bb == join_bb || else_bb == join_bb {
                continue;
            }

            // Require all non-terminator instructions in `join_bb` to be cloneable.
            let body_len = join_insts.len() - 1;
            if join_insts[..body_len]
                .iter()
                .any(|&iid| !is_cloneable_for_threading(func.insts[iid.idx()].op))
            {
                continue;
            }

            // Collect reachable incoming edges to `join_bb`.
            let mut candidate_edges: Vec<(BlockId, PredEdgeSlot, ValueRange)> = Vec::new();
            let mut total_incoming = 0usize;
            for &p in &func.blocks[join_bb.idx()].preds {
                if idom[p.idx()] == BlockId::INVALID {
                    continue;
                }
                let Some(&p_term) = func.blocks[p.idx()].insts.last() else {
                    continue;
                };
                match func.insts[p_term.idx()].op {
                    Op::Jump { target, args } if target == join_bb => {
                        total_incoming += 1;
                        candidate_edges.push((p, PredEdgeSlot::Jump, args));
                    }
                    Op::Branch {
                        then_bb: pt,
                        then_args: pta,
                        else_bb: pe,
                        else_args: pea,
                        ..
                    } => {
                        if pt == join_bb && pe == join_bb {
                            total_incoming += 2;
                        } else if pt == join_bb {
                            total_incoming += 1;
                            candidate_edges.push((p, PredEdgeSlot::BranchThen, pta));
                        } else if pe == join_bb {
                            total_incoming += 1;
                            candidate_edges.push((p, PredEdgeSlot::BranchElse, pea));
                        }
                    }
                    Op::ShapeSwitch {
                        cases, default_bb, ..
                    } => {
                        for c in func.shape_case_slice(cases) {
                            if c.target == join_bb {
                                total_incoming += 1;
                            }
                        }
                        if default_bb == join_bb {
                            total_incoming += 1;
                        }
                    }
                    _ => {}
                }
            }
            // Only thread when `join_bb` has >= 2 incoming edges (leaving >= 1 edge into `join_bb`).
            if total_incoming < 2 || candidate_edges.is_empty() {
                continue;
            }

            // Try each candidate predecessor edge.
            for (pred_bb, edge_slot, pred_args) in candidate_edges {
                if pred_bb.idx() >= exit_states.len() || exit_states[pred_bb.idx()].is_empty() {
                    continue;
                }
                let Some(branch_dir) = eval_join_branch_under_state(
                    func,
                    join_bb,
                    pred_args,
                    cond,
                    cands,
                    alias_of,
                    &exit_states[pred_bb.idx()],
                ) else {
                    continue;
                };

                let (target_bb, orig_target_args) = if branch_dir {
                    (then_bb, then_args)
                } else {
                    (else_bb, else_args)
                };

                // Compute blocks reachable from `target_bb` in the CFG.
                let mut reach_from_target: FxHashSet<BlockId> = FxHashSet::default();
                let mut work = vec![target_bb];
                reach_from_target.insert(target_bb);
                while let Some(cur) = work.pop() {
                    for s in block_succs(func, cur) {
                        if reach_from_target.insert(s) {
                            work.push(s);
                        }
                    }
                }
                // Abort if `target_bb` can loop back to `join_bb`.
                if reach_from_target.contains(&join_bb) {
                    continue;
                }

                // Collect every SSA value defined in `join_bb` (block params + non-void insts).
                let mut join_def_set: FxHashSet<ValueId> = FxHashSet::default();
                for &pv in &func.blocks[join_bb.idx()].params {
                    join_def_set.insert(pv);
                }
                for &iid in &func.blocks[join_bb.idx()].insts {
                    let r = func.insts[iid.idx()].result;
                    if r.is_valid() {
                        join_def_set.insert(r);
                    }
                }

                // Audit all external uses of `join_def_set` across reachable blocks `!= join_bb`.
                let mut need_param_vals: Vec<ValueId> = Vec::new();
                let mut need_param_set: FxHashSet<ValueId> = FxHashSet::default();
                let mut target_deopts_to_rewrite: FxHashSet<DeoptId> = FxHashSet::default();
                let mut valid = true;

                'use_audit: for &u_bb in &rpo {
                    if u_bb == join_bb || !reach_from_target.contains(&u_bb) {
                        continue;
                    }
                    let dom_by_target = dominates(&idom, target_bb, u_bb);
                    for &u_iid in &func.blocks[u_bb.idx()].insts {
                        let mut uses_join_def = false;
                        func.for_each_use(u_iid, true, |v| {
                            if join_def_set.contains(&v) {
                                uses_join_def = true;
                                if need_param_set.insert(v) {
                                    need_param_vals.push(v);
                                }
                            }
                        });
                        if uses_join_def {
                            if !dom_by_target {
                                valid = false;
                                break 'use_audit;
                            }
                            let did = func.insts[u_iid.idx()].op.deopt_id();
                            if did.is_some() {
                                let d = &func.deopts[did.idx()];
                                let deopt_uses_join = (d.this_val.is_valid()
                                    && join_def_set.contains(&d.this_val))
                                    || d.vregs
                                        .iter()
                                        .any(|&(_, v)| v.is_valid() && join_def_set.contains(&v));
                                if deopt_uses_join {
                                    target_deopts_to_rewrite.insert(did);
                                }
                            }
                        }
                    }
                }
                if !valid {
                    continue;
                }

                // Ensure any `DeoptId` we would rewrite inside `target_bb`'s subtree is NOT shared
                // with an instruction outside `target_bb`'s dominated subtree!
                if !target_deopts_to_rewrite.is_empty() {
                    for &b in &rpo {
                        if dominates(&idom, target_bb, b) {
                            continue;
                        }
                        for &iid in &func.blocks[b.idx()].insts {
                            let did = func.insts[iid.idx()].op.deopt_id();
                            if did.is_some() && target_deopts_to_rewrite.contains(&did) {
                                valid = false;
                                break;
                            }
                        }
                        if !valid {
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }

                // If we need new `BlockParam`s on `target_bb`, verify `join_bb` dominates `target_bb`
                // and every reachable predecessor of `target_bb` is either outside `reach_from_target`
                // (still dominated by `join_bb`) or dominated by `target_bb` (backedge)!
                let target_reachable_preds: Vec<BlockId> = func.blocks[target_bb.idx()]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&tp| idom[tp.idx()] != BlockId::INVALID)
                    .collect();
                if !need_param_vals.is_empty() {
                    if !dominates(&idom, join_bb, target_bb) {
                        continue;
                    }
                    for &tp in &target_reachable_preds {
                        if reach_from_target.contains(&tp) && !dominates(&idom, target_bb, tp) {
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        continue;
                    }
                }

                // ---- COMMIT THE THREAD: `pred_bb -> split_bb -> target_bb`! ----
                let join_pc = func.blocks[join_bb.idx()].bytecode_pc;
                let split_bb = func.new_block(join_pc);
                func.blocks[split_bb.idx()].is_cold = func.blocks[pred_bb.idx()].is_cold;

                let mut clone_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
                let join_params = func.blocks[join_bb.idx()].params.clone();
                let pred_arg_vals = func.value_list(pred_args).to_vec();
                for (pv, av) in join_params.into_iter().zip(pred_arg_vals.into_iter()) {
                    clone_map.insert(pv, av);
                }

                let join_body: Vec<InstId> = func.blocks[join_bb.idx()].insts[..body_len].to_vec();
                for orig_iid in join_body {
                    let orig_inst = func.insts[orig_iid.idx()];
                    let mut cloned_op = orig_inst.op;
                    let orig_did = cloned_op.deopt_id();
                    if orig_did.is_some() {
                        let d = &func.deopts[orig_did.idx()];
                        let resume_pc = d.resume_pc;
                        let new_this = if d.this_val.is_valid() {
                            clone_map.get(&d.this_val).copied().unwrap_or(d.this_val)
                        } else {
                            ValueId::INVALID
                        };
                        let new_vregs: Vec<(u16, ValueId)> = d
                            .vregs
                            .iter()
                            .map(|&(vr, v)| {
                                let nv = if v.is_valid() {
                                    clone_map.get(&v).copied().unwrap_or(v)
                                } else {
                                    v
                                };
                                (vr, nv)
                            })
                            .collect();
                        let new_did = func.add_deopt(DeoptState {
                            resume_pc,
                            this_val: new_this,
                            vregs: new_vregs,
                        });
                        cloned_op = with_deopt_id(cloned_op, new_did);
                    }
                    let (new_iid, new_res) =
                        func.push_inst(split_bb, cloned_op, orig_inst.bytecode_pc);
                    func.rewrite_uses(new_iid, |v| clone_map.get(&v).copied().unwrap_or(v));
                    if orig_inst.result.is_valid() {
                        let orig_ty = func.values[orig_inst.result.idx()].ty;
                        func.values[new_res.idx()].ty = orig_ty;
                        clone_map.insert(orig_inst.result, new_res);
                    }
                }

                // Add `BlockParam`s on `target_bb` for any join-defined values used in `target_bb`'s subtree.
                let mut param_pairs: Vec<(ValueId, ValueId, ValueId)> =
                    Vec::with_capacity(need_param_vals.len());
                let mut rewrite_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
                for &orig_v in &need_param_vals {
                    let vi = func.values[orig_v.idx()];
                    let p_new = func.add_block_param(target_bb, vi.repr, vi.ty);
                    let cloned_v = clone_map.get(&orig_v).copied().unwrap_or(orig_v);
                    param_pairs.push((orig_v, p_new, cloned_v));
                    rewrite_map.insert(orig_v, p_new);
                }

                // Update existing reachable incoming edges to `target_bb`.
                if !param_pairs.is_empty() {
                    let orig_extra: Vec<ValueId> =
                        param_pairs.iter().map(|&(orig_v, _, _)| orig_v).collect();
                    let backedge_extra: Vec<ValueId> =
                        param_pairs.iter().map(|&(_, p_new, _)| p_new).collect();
                    for &tp in &target_reachable_preds {
                        let extra = if !reach_from_target.contains(&tp) {
                            &orig_extra
                        } else {
                            &backedge_extra
                        };
                        append_edge_args_to_target(func, tp, target_bb, extra);
                    }

                    // Rewrite all uses of `orig_v -> p_new` in `target_bb`'s dominated subtree.
                    for &u_bb in &rpo {
                        if !dominates(&idom, target_bb, u_bb) {
                            continue;
                        }
                        let u_insts = func.blocks[u_bb.idx()].insts.clone();
                        for u_iid in u_insts {
                            func.rewrite_uses(u_iid, |v| rewrite_map.get(&v).copied().unwrap_or(v));
                        }
                        if u_bb.idx() < exit_states.len() {
                            for st in exit_states[u_bb.idx()].values_mut() {
                                for s in &mut st.slots {
                                    if let Some(v) = *s {
                                        if let Some(&nv) = rewrite_map.get(&v) {
                                            *s = Some(nv);
                                        }
                                    }
                                }
                                for e in &mut st.arr_elems {
                                    if let Some(v) = *e {
                                        if let Some(&nv) = rewrite_map.get(&v) {
                                            *e = Some(nv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for &did in &target_deopts_to_rewrite {
                        let d = &mut func.deopts[did.idx()];
                        if d.this_val.is_valid() {
                            if let Some(&nv) = rewrite_map.get(&d.this_val) {
                                d.this_val = nv;
                            }
                        }
                        for (_, v) in &mut d.vregs {
                            if v.is_valid() {
                                if let Some(&nv) = rewrite_map.get(v) {
                                    *v = nv;
                                }
                            }
                        }
                    }
                }

                // Terminate `split_bb` with `Jump(target_bb, mapped_target_args + cloned_ext_vals)`.
                let mut split_args: Vec<ValueId> = func
                    .value_list(orig_target_args)
                    .iter()
                    .map(|&v| clone_map.get(&v).copied().unwrap_or(v))
                    .collect();
                for &(_, _, cloned_v) in &param_pairs {
                    split_args.push(cloned_v);
                }
                let split_args_rng = func.push_value_list(&split_args);
                let term_pc = func.insts[term_iid.idx()].bytecode_pc;
                func.push_inst(
                    split_bb,
                    Op::Jump {
                        target: target_bb,
                        args: split_args_rng,
                    },
                    term_pc,
                );

                // Redirect `(pred_bb, edge_slot)` from `join_bb` -> `split_bb`!
                let p_term = *func.blocks[pred_bb.idx()].insts.last().unwrap();
                let mut p_op = func.insts[p_term.idx()].op;
                match (&mut p_op, edge_slot) {
                    (Op::Jump { target, args }, PredEdgeSlot::Jump) => {
                        *target = split_bb;
                        *args = ValueRange::EMPTY;
                    }
                    (
                        Op::Branch {
                            then_bb: pt,
                            then_args: pta,
                            ..
                        },
                        PredEdgeSlot::BranchThen,
                    ) => {
                        *pt = split_bb;
                        *pta = ValueRange::EMPTY;
                    }
                    (
                        Op::Branch {
                            else_bb: pe,
                            else_args: pea,
                            ..
                        },
                        PredEdgeSlot::BranchElse,
                    ) => {
                        *pe = split_bb;
                        *pea = ValueRange::EMPTY;
                    }
                    _ => unreachable!(),
                }
                func.insts[p_term.idx()].op = p_op;

                threaded += 1;
                did_thread = true;
                break 'join_search;
            }
        }

        if !did_thread {
            break;
        }
    }

    if threaded > 0 {
        func.rebuild_preds();
    }
    threaded
}

fn eliminate_dead_inline_stores(func: &mut TurboFunc, rpo: &[BlockId]) -> usize {
    let mut removed = 0usize;
    for &bb in rpo {
        let insts = &func.blocks[bb.idx()].insts;
        if insts.len() < 3 {
            continue;
        }
        let mut overwritten: FxHashSet<(ValueId, i32)> = FxHashSet::default();
        let mut dead: FxHashSet<InstId> = FxHashSet::default();
        for &iid in insts.iter().rev() {
            let op = func.insts[iid.idx()].op;
            match op {
                Op::StoreOwnInline {
                    obj_ptr, byte_off, ..
                } => {
                    if overwritten.contains(&(obj_ptr, byte_off)) {
                        dead.insert(iid);
                    } else {
                        // A write to another `obj_ptr` at the same offset could alias `obj_ptr`
                        // unless we only record exact `(obj_ptr, byte_off)`; inserting `(obj_ptr, byte_off)`
                        // is strictly sound because any earlier write to `obj_ptr` at `byte_off`
                        // is guaranteed overwritten regardless of aliasing!
                        overwritten.insert((obj_ptr, byte_off));
                    }
                }
                Op::LoadOwnInline { byte_off, .. } => {
                    // Alias-safe: drop all pending overwrites at `byte_off`!
                    overwritten.retain(|&(_, off)| off != byte_off);
                }
                Op::LoadOwnOverflow { .. }
                | Op::StoreOwnOverflow { .. }
                | Op::LoadProtoInline { .. }
                | Op::LoadProtoOverflow { .. }
                | Op::LoadArrayLen { .. }
                | Op::LoadArrayElem { .. }
                | Op::StoreArrayElem { .. }
                | Op::ArrayPush { .. } => {
                    if op.deopt_id().is_some() {
                        overwritten.clear();
                    }
                }
                _ => {
                    if op.deopt_id().is_some()
                        || matches!(
                            op.side_effect(),
                            crate::ir::SideEffect::CallOrControl | crate::ir::SideEffect::Guard
                        )
                    {
                        overwritten.clear();
                    }
                }
            }
        }
        if !dead.is_empty() {
            removed += dead.len();
            func.blocks[bb.idx()]
                .insts
                .retain(|iid| !dead.contains(iid));
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::DeoptState;
    use crate::verify::verify_func;

    fn count_op(func: &TurboFunc, pred: impl Fn(&Op) -> bool) -> usize {
        let (_, rpo) = compute_domtree(func);
        rpo.into_iter()
            .flat_map(|bb| func.blocks[bb.idx()].insts.iter().copied())
            .filter(|&iid| pred(&func.insts[iid.idx()].op))
            .count()
    }

    #[test]
    fn pea_eliminates_non_escaping_object_literal_with_reads_writes_and_guards() {
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, c_true) = f.push_inst(entry, Op::ConstTagged(Value::TRUE.bits()), 2);
        let fields = f.push_value_list(&[c_true, arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 42,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            3,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![(0, obj)],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt }, 4);
        f.push_inst(
            entry,
            Op::GuardShape {
                obj_ptr: ptr,
                shape_id: 42,
                deopt,
            },
            5,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
                val: arg1,
                need_barrier: true,
            },
            6,
        );
        let (_, truthy) = f.push_inst(entry, Op::ToBool { val: obj }, 7);
        f.push_inst(
            entry,
            Op::Branch {
                cond: truthy,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            8,
        );

        let (_, loaded) = f.push_inst(
            then_bb,
            Op::LoadOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
            },
            10,
        );
        f.push_inst(then_bb, Op::Return { val: loaded }, 11);
        f.push_inst(else_bb, Op::ReturnUndefined, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA IR must verify");

        assert_eq!(stats.eliminated_allocs, 1);
        assert_eq!(stats.forwarded_loads, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreOwnInline { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardShape { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardObjPtr { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstBool(true))), 1);

        let ret_inst = f.insts[f.blocks[then_bb.idx()].insts.last().unwrap().idx()];
        assert_eq!(ret_inst.op, Op::Return { val: arg1 });
    }

    #[test]
    fn pea_dissolves_nested_non_escaping_objects_in_cascade() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);

        let f_inner = f.push_value_list(&[arg0]);
        let (_, inner) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 10,
                chunk_idx: 0,
                site_idx: 0,
                fields: f_inner,
            },
            1,
        );
        let f_outer = f.push_value_list(&[inner]);
        let (_, outer) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 11,
                chunk_idx: 0,
                site_idx: 1,
                fields: f_outer,
            },
            2,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 3,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, outer_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: outer, deopt }, 3);
        let (_, got_inner) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: outer_ptr,
                byte_off: 16,
            },
            4,
        );
        let (_, inner_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: got_inner, deopt }, 5);
        let (_, got_x) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: inner_ptr,
                byte_off: 16,
            },
            6,
        );
        f.push_inst(entry, Op::Return { val: got_x }, 7);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA nested IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA nested IR must verify");

        assert_eq!(stats.eliminated_allocs, 2);
        assert_eq!(stats.forwarded_loads, 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 0);
        let ret_inst = f.insts[f.blocks[entry.idx()].insts.last().unwrap().idx()];
        assert_eq!(ret_inst.op, Op::Return { val: arg0 });
    }

    #[test]
    fn pea_preserves_escaping_object_but_still_forwards_pre_escape_loads() {
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let fields = f.push_value_list(&[arg0, arg1]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 77,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            2,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 3,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt }, 3);
        f.push_inst(
            entry,
            Op::GuardShape {
                obj_ptr: ptr,
                shape_id: 77,
                deopt,
            },
            4,
        );
        let (_, x) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
            },
            5,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
                val: x,
                need_barrier: true,
            },
            6,
        );
        f.push_inst(entry, Op::Return { val: obj }, 7);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA escaping IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA escaping IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(stats.forwarded_loads, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardShape { .. })), 0);
        // PEA v3 folds `obj.b = arg0` straight into `NewObjectLiteral([arg0, arg0])`!
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreOwnInline { .. })), 0);
        let alloc_iid = f.blocks[entry.idx()]
            .insts
            .iter()
            .copied()
            .find(|&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. }))
            .unwrap();
        match f.insts[alloc_iid.idx()].op {
            Op::NewObjectLiteral { fields, .. } => assert_eq!(f.value_list(fields), &[arg0, arg0]),
            other => panic!("expected folded NewObjectLiteral([arg0, arg0]), got {other:?}"),
        }
    }

    #[test]
    fn pea_preserves_object_referenced_by_unrelated_live_deopt_state() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let fields = f.push_value_list(&[arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 88,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            1,
        );
        let live_deopt = f.add_deopt(DeoptState {
            resume_pc: 2,
            this_val: ValueId::INVALID,
            vregs: vec![(1, obj)],
        });
        let (_, i) = f.push_inst(
            entry,
            Op::GuardI32 {
                val: arg0,
                deopt: live_deopt,
            },
            2,
        );
        let (_, boxed) = f.push_inst(entry, Op::BoxI32 { val: i }, 3);
        f.push_inst(entry, Op::Return { val: boxed }, 4);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA deopt IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA deopt IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 1);
    }

    #[test]
    fn pea_does_not_forward_stale_slot_across_conditional_store_merge() {
        let mut f = TurboFunc::new(0, 3, 4);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);
        let merge_bb = f.new_block(30);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arg2) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let fields = f.push_value_list(&[arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 55,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            3,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt }, 4);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: arg2 }, 5);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            6,
        );

        f.push_inst(
            then_bb,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: arg1,
                need_barrier: true,
            },
            10,
        );
        f.push_inst(
            then_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            11,
        );
        f.push_inst(
            else_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            20,
        );

        let (_, loaded) = f.push_inst(
            merge_bb,
            Op::LoadOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
            },
            30,
        );
        f.push_inst(merge_bb, Op::Return { val: loaded }, 31);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA merge IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA merge IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(stats.forwarded_loads, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 1);
    }

    #[test]
    fn pea_sinks_allocation_to_cold_escape_path_with_updated_slot() {
        let mut f = TurboFunc::new(0, 3, 4);
        let entry = f.new_block(0);
        let hot_bb = f.new_block(10);
        let cold_bb = f.new_block(20);
        f.blocks[cold_bb.idx()].is_cold = true;

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arg2) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, c_false) = f.push_inst(entry, Op::ConstTagged(Value::FALSE.bits()), 3);
        let fields = f.push_value_list(&[c_false, arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 99,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            4,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 5,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt }, 5);
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
                val: arg1,
                need_barrier: true,
            },
            6,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: arg2 }, 7);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: hot_bb,
                then_args: ValueRange::EMPTY,
                else_bb: cold_bb,
                else_args: ValueRange::EMPTY,
            },
            8,
        );

        let (_, v_hot) = f.push_inst(
            hot_bb,
            Op::LoadOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
            },
            10,
        );
        f.push_inst(hot_bb, Op::Return { val: v_hot }, 11);
        f.push_inst(cold_bb, Op::Return { val: obj }, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA sink IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA sink IR must verify");

        assert_eq!(stats.sunk_allocs, 1);
        assert_eq!(stats.forwarded_loads, 1);
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. })));
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::StoreOwnInline { .. })));
        let cold_first = f.insts[f.blocks[cold_bb.idx()].insts[0].idx()];
        match cold_first.op {
            Op::NewObjectLiteral {
                shape_id, fields, ..
            } => {
                assert_eq!(shape_id, 99);
                assert_eq!(f.value_list(fields), &[c_false, arg1]);
            }
            other => panic!("expected sunk NewObjectLiteral at cold_bb[0], got {other:?}"),
        }
        assert_eq!(
            f.insts[f.blocks[hot_bb.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: arg1 }
        );
    }

    #[test]
    fn pea_never_sinks_allocation_into_deeper_loop() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let hdr = f.new_block(10);
        let exit = f.new_block(20);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 1);
        let (_, cn) = f.push_inst(entry, Op::ConstI32(10), 2);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 3);
        let fields = f.push_value_list(&[arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 12,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            4,
        );
        let jargs = f.push_value_list(&[c0]);
        f.push_inst(
            entry,
            Op::Jump {
                target: hdr,
                args: jargs,
            },
            5,
        );

        let p_i = f.add_block_param(hdr, Repr::Int32, ValueType::Int32);
        let cargs = f.push_value_list(&[obj]);
        f.push_inst(
            hdr,
            Op::CallJs {
                callee: arg0,
                this_val: obj,
                args: cargs,
                is_method: false,
            },
            10,
        );
        let (_, next_i) = f.push_inst(hdr, Op::AddI32Wrap { a: p_i, b: c1 }, 11);
        let (_, cond) = f.push_inst(
            hdr,
            Op::CmpI32 {
                cc: IntCc::Lt,
                a: next_i,
                b: cn,
            },
            12,
        );
        let back_args = f.push_value_list(&[next_i]);
        f.push_inst(
            hdr,
            Op::Branch {
                cond,
                then_bb: hdr,
                then_args: back_args,
                else_bb: exit,
                else_args: ValueRange::EMPTY,
            },
            13,
        );
        f.push_inst(exit, Op::ReturnUndefined, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA loop IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA loop IR must verify");

        assert_eq!(stats.sunk_allocs, 0);
        assert_eq!(stats.eliminated_allocs, 0);
        assert!(f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. })));
    }

    #[test]
    fn pea_does_not_forward_child_after_escaping_through_outer_literal() {
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, mutate_fn) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, undef) = f.push_inst(entry, Op::ConstTagged(Value::UNDEFINED.bits()), 2);

        let f_inner = f.push_value_list(&[arg0]);
        let (_, inner) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 21,
                chunk_idx: 0,
                site_idx: 0,
                fields: f_inner,
            },
            3,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, inner_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: inner, deopt }, 4);

        let f_outer = f.push_value_list(&[inner]);
        let (_, outer) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 22,
                chunk_idx: 0,
                site_idx: 1,
                fields: f_outer,
            },
            5,
        );
        let cargs = f.push_value_list(&[outer]);
        f.push_inst(
            entry,
            Op::CallJs {
                callee: mutate_fn,
                this_val: undef,
                args: cargs,
                is_method: false,
            },
            6,
        );
        let (_, loaded) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: inner_ptr,
                byte_off: 16,
            },
            7,
        );
        f.push_inst(entry, Op::Return { val: loaded }, 8);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA nested escape IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA nested escape IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(stats.forwarded_loads, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 1);
    }

    // ---- PEA v2: Array Escape Analysis Tests ----

    #[test]
    fn pea_eliminates_empty_array_and_folds_length_and_dense_guard() {
        // Equivalent JS:
        //   const iss = [];
        //   return iss.length;   // -> 0, 0 bytes allocated!
        let mut f = TurboFunc::new(0, 0, 4);
        let entry = f.new_block(0);
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 0);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 1,
            this_val: ValueId::INVALID,
            vregs: vec![(0, arr)],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: arr, deopt }, 1);
        f.push_inst(entry, Op::GuardDenseArray { obj_ptr: ptr, deopt }, 2);
        let (_, len_i32) = f.push_inst(entry, Op::LoadArrayLen { obj_ptr: ptr }, 3);
        let (_, len_gen) = f.push_inst(entry, Op::GetLengthGeneric { obj: arr }, 4);
        let (_, _boxed) = f.push_inst(entry, Op::BoxI32 { val: len_i32 }, 5);
        f.push_inst(entry, Op::Return { val: len_gen }, 6);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA empty array IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA empty array IR must verify");

        assert_eq!(stats.eliminated_allocs, 1);
        assert_eq!(stats.forwarded_loads, 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardDenseArray { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadArrayLen { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GetLengthGeneric { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstI32(0))), 1);
        assert_eq!(
            count_op(&f, |op| matches!(op, Op::ConstTagged(b) if *b == Value::from_int(0).bits())),
            1
        );
    }

    #[test]
    fn pea_eliminates_array_literal_with_elem_store_push_and_loads() {
        // Equivalent JS:
        //   const a = [arg0, arg1];
        //   a[1] = arg2;
        //   a.push(arg0);
        //   return a[1]; // -> arg2, 0 bytes allocated!
        let mut f = TurboFunc::new(0, 3, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arg2) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let elems = f.push_value_list(&[arg0, arg1]);
        let (_, arr) = f.push_inst(entry, Op::NewArray { elems }, 3);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: arr, deopt }, 4);
        f.push_inst(entry, Op::GuardDenseArray { obj_ptr: ptr, deopt }, 5);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 6);
        let (_, c2) = f.push_inst(entry, Op::ConstI32(2), 7);
        f.push_inst(
            entry,
            Op::StoreArrayElem {
                obj_ptr: ptr,
                idx: c1,
                val: arg2,
                deopt,
            },
            8,
        );
        f.push_inst(entry, Op::ArrayPush { arr, val: arg0 }, 9);
        let (_, _len_after) = f.push_inst(entry, Op::LoadArrayLen { obj_ptr: ptr }, 10);
        let (_, _elem2) = f.push_inst(
            entry,
            Op::LoadArrayElem {
                obj_ptr: ptr,
                idx: c2,
                deopt,
            },
            11,
        );
        let (_, elem1) = f.push_inst(
            entry,
            Op::LoadArrayElem {
                obj_ptr: ptr,
                idx: c1,
                deopt,
            },
            12,
        );
        f.push_inst(entry, Op::Return { val: elem1 }, 13);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA array literal IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA array literal IR must verify");

        assert_eq!(stats.eliminated_allocs, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewArray { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreArrayElem { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ArrayPush { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadArrayElem { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ConstI32(3))), 1);
        assert_eq!(
            f.insts[f.blocks[entry.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: arg2 }
        );
    }

    #[test]
    fn pea_dissolves_zod_payload_object_and_empty_issues_array_pruning_dead_error_branch() {
        // Classic Zod v4 inlined happy-path pattern:
        //   const iss = [];
        //   const payload = { value: arg0, issues: iss };
        //   if (payload.issues.length) {
        //     return payload.issues;  // dead branch once `issues.length` folds to 0!
        //   }
        //   return payload.value;     // -> arg0, ZERO object AND ZERO array allocations!
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let err_bb = f.new_block(10);
        let ok_bb = f.new_block(20);
        f.blocks[err_bb.idx()].is_cold = true;

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 1);
        let fields = f.push_value_list(&[arg0, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 303,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            2,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 3,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, p_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: payload, deopt }, 3);
        let (_, got_iss) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 24,
            },
            4,
        );
        let (_, len_tagged) = f.push_inst(entry, Op::GetLengthGeneric { obj: got_iss }, 5);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: len_tagged }, 6);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: err_bb,
                then_args: ValueRange::EMPTY,
                else_bb: ok_bb,
                else_args: ValueRange::EMPTY,
            },
            7,
        );

        f.push_inst(err_bb, Op::Return { val: got_iss }, 10);

        let (_, got_val) = f.push_inst(
            ok_bb,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 16,
            },
            20,
        );
        f.push_inst(ok_bb, Op::Return { val: got_val }, 21);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA Zod payload IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA Zod payload IR must verify");

        // Both `payload` AND `iss` MUST vanish completely, and `err_bb` is pruned!
        assert_eq!(stats.eliminated_allocs, 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::Branch { .. })), 0);
        assert_eq!(
            f.insts[f.blocks[ok_bb.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: arg0 }
        );
    }

    #[test]
    fn pea_sinks_empty_array_into_cold_push_and_return_branch() {
        // Equivalent JS:
        //   const iss = [];
        //   if (bad) {
        //     iss.push(err);
        //     return iss;       // COLD PATH: NewEmptyArray sunk here!
        //   }
        //   return iss.length;  // HOT PATH: 0 bytes allocated, returns 0!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let cold_bb = f.new_block(10);
        let hot_bb = f.new_block(20);
        f.blocks[cold_bb.idx()].is_cold = true;

        let (_, bad) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, err) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 2);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: bad }, 3);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: cold_bb,
                then_args: ValueRange::EMPTY,
                else_bb: hot_bb,
                else_args: ValueRange::EMPTY,
            },
            4,
        );

        f.push_inst(cold_bb, Op::ArrayPush { arr: iss, val: err }, 10);
        f.push_inst(cold_bb, Op::Return { val: iss }, 11);

        let (_, len_tagged) = f.push_inst(hot_bb, Op::GetLengthGeneric { obj: iss }, 20);
        f.push_inst(hot_bb, Op::Return { val: len_tagged }, 21);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA array sink IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA array sink IR must verify");

        assert_eq!(stats.sunk_allocs, 1);
        assert_eq!(stats.forwarded_loads, 1);
        // Entry block has ZERO array allocations!
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::NewEmptyArray | Op::NewArray { .. })));
        // PEA v2 sinks `NewEmptyArray` into `cold_bb`, then PEA v3 folds `NewEmptyArray + ArrayPush(err)`
        // directly into `NewArray([err])` with ZERO `ArrayPush` calls!
        assert_eq!(count_op(&f, |op| matches!(op, Op::ArrayPush { .. })), 0);
        match f.insts[f.blocks[cold_bb.idx()].insts[0].idx()].op {
            Op::NewArray { elems } => assert_eq!(f.value_list(elems), &[err]),
            other => panic!("expected sunk+folded NewArray([err]) at cold_bb[0], got {other:?}"),
        }
        // Hot block folded `GetLengthGeneric` -> `ConstTagged(0)`!
        assert_eq!(
            count_op(&f, |op| matches!(op, Op::GetLengthGeneric { .. })),
            0
        );
    }

    #[test]
    fn pea_sinks_pushed_empty_array_as_materialized_array_literal() {
        // Equivalent JS:
        //   const arr = [];
        //   arr.push(arg0);
        //   if (cold) return arr;  // COLD PATH: materialized as `NewArray([arg0])`!
        //   return arr[0];         // HOT PATH: returns arg0 directly, 0 allocs & 0 pushes!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let cold_bb = f.new_block(10);
        let hot_bb = f.new_block(20);
        f.blocks[cold_bb.idx()].is_cold = true;

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, cold) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 2);
        f.push_inst(entry, Op::ArrayPush { arr, val: arg0 }, 3);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: arr, deopt }, 4);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: cold }, 5);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: cold_bb,
                then_args: ValueRange::EMPTY,
                else_bb: hot_bb,
                else_args: ValueRange::EMPTY,
            },
            6,
        );

        f.push_inst(cold_bb, Op::Return { val: arr }, 10);

        let (_, c0) = f.push_inst(hot_bb, Op::ConstI32(0), 20);
        let (_, got0) = f.push_inst(
            hot_bb,
            Op::LoadArrayElem {
                obj_ptr: ptr,
                idx: c0,
                deopt,
            },
            21,
        );
        f.push_inst(hot_bb, Op::Return { val: got0 }, 22);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA pushed array sink IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA pushed array sink IR must verify");

        assert_eq!(stats.sunk_allocs, 1);
        assert_eq!(stats.forwarded_loads, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ArrayPush { .. })), 0);
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::NewEmptyArray | Op::NewArray { .. })));
        match f.insts[f.blocks[cold_bb.idx()].insts[0].idx()].op {
            Op::NewArray { elems } => assert_eq!(f.value_list(elems), &[arg0]),
            other => panic!("expected sunk NewArray([arg0]) at cold_bb[0], got {other:?}"),
        }
        assert_eq!(
            f.insts[f.blocks[hot_bb.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: arg0 }
        );
    }

    #[test]
    fn pea_does_not_fold_array_length_across_conditional_push_merge() {
        // Equivalent JS:
        //   const arr = [];
        //   if (cond) arr.push(arg0);
        //   return arr.length;  // MUST NOT fold to 0!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let push_bb = f.new_block(10);
        let skip_bb = f.new_block(20);
        let merge_bb = f.new_block(30);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, cond_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 2);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: cond_v }, 3);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: push_bb,
                then_args: ValueRange::EMPTY,
                else_bb: skip_bb,
                else_args: ValueRange::EMPTY,
            },
            4,
        );

        f.push_inst(push_bb, Op::ArrayPush { arr, val: arg0 }, 10);
        f.push_inst(
            push_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            11,
        );
        f.push_inst(
            skip_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            20,
        );

        let (_, len_v) = f.push_inst(merge_bb, Op::GetLengthGeneric { obj: arr }, 30);
        f.push_inst(merge_bb, Op::Return { val: len_v }, 31);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA conditional push IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA conditional push IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(stats.forwarded_loads, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GetLengthGeneric { .. })), 1);
    }

    #[test]
    fn pea_does_not_fold_array_length_or_sink_when_pushed_in_loop() {
        // Equivalent JS:
        //   const arr = [];
        //   for (let i = 0; i < 10; i++) arr.push(arg0);
        //   return arr.length; // MUST NOT fold to 0, MUST NOT sink into loop!
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let hdr = f.new_block(10);
        let exit = f.new_block(20);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 1);
        let (_, cn) = f.push_inst(entry, Op::ConstI32(10), 2);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 3);
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 4);
        let jargs = f.push_value_list(&[c0]);
        f.push_inst(
            entry,
            Op::Jump {
                target: hdr,
                args: jargs,
            },
            5,
        );

        let p_i = f.add_block_param(hdr, Repr::Int32, ValueType::Int32);
        f.push_inst(hdr, Op::ArrayPush { arr, val: arg0 }, 10);
        let (_, next_i) = f.push_inst(hdr, Op::AddI32Wrap { a: p_i, b: c1 }, 11);
        let (_, cond) = f.push_inst(
            hdr,
            Op::CmpI32 {
                cc: IntCc::Lt,
                a: next_i,
                b: cn,
            },
            12,
        );
        let back_args = f.push_value_list(&[next_i]);
        f.push_inst(
            hdr,
            Op::Branch {
                cond,
                then_bb: hdr,
                then_args: back_args,
                else_bb: exit,
                else_args: ValueRange::EMPTY,
            },
            13,
        );

        let (_, len_v) = f.push_inst(exit, Op::GetLengthGeneric { obj: arr }, 20);
        f.push_inst(exit, Op::Return { val: len_v }, 21);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA loop push IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA loop push IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(stats.sunk_allocs, 0);
        assert_eq!(stats.forwarded_loads, 0);
        assert!(f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::NewEmptyArray)));
        assert_eq!(count_op(&f, |op| matches!(op, Op::GetLengthGeneric { .. })), 1);
    }

    #[test]
    fn pea_preserves_inner_allocs_captured_by_returning_parent_object_and_array() {
        // Direct regression for `20_ts_svc` / `R1_zod` / `R6_yaml`:
        //   const innerObj = { x: arg0 };
        //   const innerArr = [];
        //   const parent = { a: innerObj, b: innerArr };
        //   return parent;   // Parent escapes -> BOTH innerObj AND innerArr MUST survive!
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);

        let f_inner = f.push_value_list(&[arg0]);
        let (_, inner_obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 101,
                chunk_idx: 0,
                site_idx: 0,
                fields: f_inner,
            },
            1,
        );
        let (_, inner_arr) = f.push_inst(entry, Op::NewEmptyArray, 2);
        let f_parent = f.push_value_list(&[inner_obj, inner_arr]);
        let (_, parent) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 102,
                chunk_idx: 0,
                site_idx: 1,
                fields: f_parent,
            },
            3,
        );
        let elems = f.push_value_list(&[parent]);
        let (_, wrap_arr) = f.push_inst(entry, Op::NewArray { elems }, 4);
        f.push_inst(entry, Op::Return { val: wrap_arr }, 5);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA escaping parent IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA escaping parent IR must verify");

        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewArray { .. })), 1);
    }

    #[test]
    fn pea_sinks_parent_and_child_together_into_cold_error_branch() {
        // Equivalent JS:
        //   const inner = { code: arg0 };
        //   const outer = { err: inner };
        //   if (ok) return arg0;  // HOT PATH: 0 bytes allocated (BOTH outer & inner sunk!)
        //   return outer;         // COLD PATH: inner allocated before outer, both valid!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let hot_bb = f.new_block(10);
        let cold_bb = f.new_block(20);
        f.blocks[cold_bb.idx()].is_cold = true;

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, ok_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let f_in = f.push_value_list(&[arg0]);
        let (_, inner) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 201,
                chunk_idx: 0,
                site_idx: 0,
                fields: f_in,
            },
            2,
        );
        let f_out = f.push_value_list(&[inner]);
        let (_, outer) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 202,
                chunk_idx: 0,
                site_idx: 1,
                fields: f_out,
            },
            3,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: ok_v }, 4);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: hot_bb,
                then_args: ValueRange::EMPTY,
                else_bb: cold_bb,
                else_args: ValueRange::EMPTY,
            },
            5,
        );
        f.push_inst(hot_bb, Op::Return { val: arg0 }, 10);
        f.push_inst(cold_bb, Op::Return { val: outer }, 20);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA nested sink IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA nested sink IR must verify");

        assert_eq!(stats.sunk_allocs, 2);
        assert_eq!(
            f.blocks[entry.idx()]
                .insts
                .iter()
                .filter(|&&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. }))
                .count(),
            0
        );
        // `inner` MUST appear before `outer` in `cold_bb` (verified by `verify_func` too!).
        assert_eq!(
            f.blocks[cold_bb.idx()]
                .insts
                .iter()
                .filter(|&&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. }))
                .count(),
            2
        );
    }

    // ---- PEA v3: Init-Field Folding, Push-to-Literal Folding & Dead Store Elimination ----

    #[test]
    fn pea_folds_init_stores_into_escaping_object_literal() {
        // Equivalent JS (`acorn` startNode/finishNode pattern!):
        //   const node = { kind: 0, start: 0, end: 0 };
        //   node.kind = 1;
        //   node.start = arg0;
        //   node.end = arg1;
        //   return node;  // -> NewObjectLiteral([1, arg0, arg1]), 0 stores, 0 GuardObjPtr!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, c0) = f.push_inst(entry, Op::ConstTagged(Value::from_int(0).bits()), 2);
        let (_, c1) = f.push_inst(entry, Op::ConstTagged(Value::from_int(1).bits()), 3);
        let fields = f.push_value_list(&[c0, c0, c0]);
        let (_, node) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 501,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            4,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 5,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: node, deopt }, 5);
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: c1,
                need_barrier: false,
            },
            6,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 24,
                val: arg0,
                need_barrier: true,
            },
            7,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 32,
                val: arg1,
                need_barrier: true,
            },
            8,
        );
        f.push_inst(entry, Op::Return { val: node }, 9);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA init-fold IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA init-fold IR must verify");

        assert!(stats.eliminated_ops >= 3);
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreOwnInline { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardObjPtr { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 1);
        let alloc_iid = f.blocks[entry.idx()]
            .insts
            .iter()
            .copied()
            .find(|&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. }))
            .unwrap();
        match f.insts[alloc_iid.idx()].op {
            Op::NewObjectLiteral { fields, .. } => assert_eq!(f.value_list(fields), &[c1, arg0, arg1]),
            other => panic!("unexpected op {other:?}"),
        }
    }

    #[test]
    fn pea_folds_sequential_pushes_into_escaping_array_literal() {
        // Equivalent JS:
        //   const arr = [];
        //   arr.push(arg0);
        //   arr.push(arg1);
        //   return arr;  // -> NewArray([arg0, arg1]), 0 ArrayPush calls!
        let mut f = TurboFunc::new(0, 2, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arr) = f.push_inst(entry, Op::NewEmptyArray, 2);
        f.push_inst(entry, Op::ArrayPush { arr, val: arg0 }, 3);
        f.push_inst(entry, Op::ArrayPush { arr, val: arg1 }, 4);
        f.push_inst(entry, Op::Return { val: arr }, 5);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA push-fold IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA push-fold IR must verify");

        assert!(stats.eliminated_ops >= 2);
        assert_eq!(count_op(&f, |op| matches!(op, Op::ArrayPush { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewArray { .. })), 1);
        let alloc_iid = f.blocks[entry.idx()]
            .insts
            .iter()
            .copied()
            .find(|&id| matches!(f.insts[id.idx()].op, Op::NewArray { .. }))
            .unwrap();
        match f.insts[alloc_iid.idx()].op {
            Op::NewArray { elems } => assert_eq!(f.value_list(elems), &[arg0, arg1]),
            other => panic!("unexpected op {other:?}"),
        }
    }

    #[test]
    fn pea_init_fold_stops_at_live_deopt_barrier() {
        // `o.a = arg1` BEFORE GuardI32(deopt=[o]) can fold into NewObjectLiteral([arg1]),
        // but `o.a = arg2` AFTER GuardI32 MUST NOT cross the deopt barrier!
        let mut f = TurboFunc::new(0, 3, 4);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, arg2) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let fields = f.push_value_list(&[arg0]);
        let (_, obj) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 502,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            3,
        );
        let empty_deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt: empty_deopt }, 4);
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: arg1,
                need_barrier: true,
            },
            5,
        );
        let live_deopt = f.add_deopt(DeoptState {
            resume_pc: 6,
            this_val: ValueId::INVALID,
            vregs: vec![(0, obj)],
        });
        let (_, _i) = f.push_inst(
            entry,
            Op::GuardI32 {
                val: arg0,
                deopt: live_deopt,
            },
            6,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: arg2,
                need_barrier: true,
            },
            7,
        );
        f.push_inst(entry, Op::Return { val: obj }, 8);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA deopt barrier IR must verify");

        run_pea(&mut f);
        verify_func(&f).expect("post-PEA deopt barrier IR must verify");

        // Pre-barrier store folded (`[arg1]`), post-barrier store (`arg2`) MUST survive!
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreOwnInline { .. })), 1);
        let alloc_iid = f.blocks[entry.idx()]
            .insts
            .iter()
            .copied()
            .find(|&id| matches!(f.insts[id.idx()].op, Op::NewObjectLiteral { .. }))
            .unwrap();
        match f.insts[alloc_iid.idx()].op {
            Op::NewObjectLiteral { fields, .. } => assert_eq!(f.value_list(fields), &[arg1]),
            other => panic!("unexpected op {other:?}"),
        }
    }

    #[test]
    fn pea_eliminates_dead_overwritten_inline_store_in_same_block() {
        // Even on an external object parameter (`this`/`arg0`), two back-to-back writes to
        // the exact same inline slot with no intervening load/guard/call fold to 1 write!
        let mut f = TurboFunc::new(0, 3, 4);
        let entry = f.new_block(0);
        let (_, obj) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, v1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, v2) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 3,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, ptr) = f.push_inst(entry, Op::GuardObjPtr { val: obj, deopt }, 3);
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: v1,
                need_barrier: true,
            },
            4,
        );
        f.push_inst(
            entry,
            Op::StoreOwnInline {
                obj_ptr: ptr,
                byte_off: 16,
                val: v2,
                need_barrier: true,
            },
            5,
        );
        f.push_inst(entry, Op::Return { val: obj }, 6);

        f.rebuild_preds();
        verify_func(&f).expect("pre-DSE IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-DSE IR must verify");

        assert_eq!(stats.eliminated_ops, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::StoreOwnInline { .. })), 1);
    }

    // ---- PEA v4: Zod Diamond Jump-Threading Tests ----

    #[test]
    fn pea_threads_zod_diamond_and_sinks_issues_array_into_cold_error_block() {
        // Exact `ZOD_DYN #1` post-inlining IR pattern (`bb189 [ok] / bb190 [err] -> bb192 [join] -> bb50 / bb64`):
        //   const iss = [];
        //   const r = { value: v_in, issues: iss };
        //   if (ok) { /* bb189 */ } else { r.issues.push(errObj); /* bb190 via CallFastNative! */ }
        //   // bb192 [join]:
        //   const key_present = "currency" in input;
        //   if (r.issues.length) {
        //     // bb50: cold error handler (uses r.issues, falls through to bb64!)
        //   }
        //   // bb64 [after-if]:
        //   if (key_present) return r.value;
        //   return undefined;
        //
        // Expected after PEA v4:
        //   - `r` (`NewObjectLiteral`) is ELIMINATED completely (0 bytes!).
        //   - `bb189` threads straight to `bb64` via `split_bb` (passing `key_present` via a new
        //     `BlockParam` on `bb64` — 100% SSA-valid!).
        //   - `iss` (`NewEmptyArray`) is SUNK out of `entry` straight into `bb190`!
        //   - Happy path `entry -> bb189 -> split_bb -> bb64` allocates **0 BYTES**!
        let mut f = TurboFunc::new(0, 4, 8);
        let entry = f.new_block(0);
        let ok_bb = f.new_block(10);
        let err_bb = f.new_block(20);
        let join_bb = f.new_block(30);
        let err_loop_bb = f.new_block(40);
        let after_bb = f.new_block(50);
        let ret_val_bb = f.new_block(60);
        let ret_undef_bb = f.new_block(70);
        f.blocks[err_bb.idx()].is_cold = true;
        f.blocks[err_loop_bb.idx()].is_cold = true;

        let (_, v_in) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, input_obj) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, cond_ok_v) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, err_obj) = f.push_inst(entry, Op::LoadArg { index: 3 }, 3);
        let (_, push_fn) = f.push_inst(entry, Op::LoadArg { index: 4 }, 4);

        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 5);
        let fields = f.push_value_list(&[v_in, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 7349,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            6,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 7,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, p_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: payload, deopt }, 7);
        f.push_inst(
            entry,
            Op::GuardShape {
                obj_ptr: p_ptr,
                shape_id: 7349,
                deopt,
            },
            8,
        );
        let (_, cond_ok) = f.push_inst(entry, Op::ToBool { val: cond_ok_v }, 9);
        f.push_inst(
            entry,
            Op::Branch {
                cond: cond_ok,
                then_bb: ok_bb,
                then_args: ValueRange::EMPTY,
                else_bb: err_bb,
                else_args: ValueRange::EMPTY,
            },
            10,
        );

        // bb189 [ok]:
        f.push_inst(
            ok_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            11,
        );

        // bb190 [err]: CallFastNative(Array.push, this=r.issues, args=[err_obj])
        let (_, err_iss) = f.push_inst(
            err_bb,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 24,
            },
            20,
        );
        let push_args = f.push_value_list(&[err_obj]);
        f.push_inst(
            err_bb,
            Op::CallFastNative {
                callee: push_fn,
                expected_oid: 10,
                this_val: err_iss,
                args: push_args,
                fast_kind: 1,
                fn_addr: 0x1000,
            },
            21,
        );
        f.push_inst(
            err_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            22,
        );

        // bb192 [join]:
        let (_, key_str) = f.push_inst(
            join_bb,
            Op::LoadConstStr {
                chunk_idx: 0,
                const_idx: 0,
            },
            30,
        );
        let (_, key_present) = f.push_inst(
            join_bb,
            Op::GenericIn {
                key: key_str,
                obj: input_obj,
            },
            31,
        );
        let (_, join_iss) = f.push_inst(
            join_bb,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 24,
            },
            32,
        );
        let (_, join_len) = f.push_inst(join_bb, Op::GetLengthGeneric { obj: join_iss }, 33);
        let (_, has_err) = f.push_inst(join_bb, Op::ToBool { val: join_len }, 34);
        f.push_inst(
            join_bb,
            Op::Branch {
                cond: has_err,
                then_bb: err_loop_bb,
                then_args: ValueRange::EMPTY,
                else_bb: after_bb,
                else_args: ValueRange::EMPTY,
            },
            35,
        );

        // bb50 [err_loop]: uses `join_iss` in a call, then falls through to `after_bb`!
        let report_args = f.push_value_list(&[join_iss]);
        f.push_inst(
            err_loop_bb,
            Op::CallJs {
                callee: push_fn,
                this_val: input_obj,
                args: report_args,
                is_method: false,
            },
            40,
        );
        f.push_inst(
            err_loop_bb,
            Op::Jump {
                target: after_bb,
                args: ValueRange::EMPTY,
            },
            41,
        );

        // bb64 [after]: uses `key_present` (defined in `join_bb`!) and `payload.value`!
        let (_, kp_b) = f.push_inst(after_bb, Op::ToBool { val: key_present }, 50);
        f.push_inst(
            after_bb,
            Op::Branch {
                cond: kp_b,
                then_bb: ret_val_bb,
                then_args: ValueRange::EMPTY,
                else_bb: ret_undef_bb,
                else_args: ValueRange::EMPTY,
            },
            51,
        );
        let (_, got_val) = f.push_inst(
            ret_val_bb,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 16,
            },
            60,
        );
        f.push_inst(ret_val_bb, Op::Return { val: got_val }, 61);
        f.push_inst(ret_undef_bb, Op::ReturnUndefined, 70);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA Zod diamond IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA Zod diamond IR must verify");

        // `payload` completely eliminated, `iss` sunk out of `entry` straight into `err_bb`!
        assert_eq!(stats.eliminated_allocs, 1);
        assert_eq!(stats.sunk_allocs, 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 0);
        // ZERO heap allocations in `entry` (hot path allocates 0 bytes)!
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(
                f.insts[id.idx()].op,
                Op::NewEmptyArray | Op::NewArray { .. } | Op::NewObjectLiteral { .. }
            )));
        // `NewEmptyArray` was sunk right to the top of `err_bb`!
        assert_eq!(
            f.insts[f.blocks[err_bb.idx()].insts[0].idx()].op,
            Op::NewEmptyArray
        );
        // `after_bb` received a BlockParam for `key_present`, and `ret_val_bb` returns `v_in`!
        assert_eq!(f.blocks[after_bb.idx()].params.len(), 1);
        assert_eq!(
            f.insts[f.blocks[ret_val_bb.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: v_in }
        );
    }

    #[test]
    fn pea_threads_zod_diamond_even_when_payload_escapes_in_error_branch() {
        // Scenario 2: BOTH `payload` (`{ value, issues }`) AND `iss` (`[]`) escape inside `err_bb`
        // (e.g. `err_bb` passes `payload` to an error helper), while `ok_bb` never touches them!
        // Both `iss` AND `payload` MUST sink into `err_bb` (0 bytes allocated in `entry`!).
        let mut f = TurboFunc::new(0, 3, 6);
        let entry = f.new_block(0);
        let ok_bb = f.new_block(10);
        let err_bb = f.new_block(20);
        let join_bb = f.new_block(30);
        let err_handle_bb = f.new_block(40);
        let happy_bb = f.new_block(50);

        let (_, v_in) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, ok_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, helper_fn) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 3);
        let fields = f.push_value_list(&[v_in, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 7350,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            4,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 5,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, p_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: payload, deopt }, 5);
        let (_, cond_ok) = f.push_inst(entry, Op::ToBool { val: ok_v }, 6);
        f.push_inst(
            entry,
            Op::Branch {
                cond: cond_ok,
                then_bb: ok_bb,
                then_args: ValueRange::EMPTY,
                else_bb: err_bb,
                else_args: ValueRange::EMPTY,
            },
            7,
        );

        f.push_inst(
            ok_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            10,
        );

        // `err_bb` escapes `payload` directly to a JS call!
        let hargs = f.push_value_list(&[payload]);
        f.push_inst(
            err_bb,
            Op::CallJs {
                callee: helper_fn,
                this_val: payload,
                args: hargs,
                is_method: false,
            },
            20,
        );
        f.push_inst(
            err_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            21,
        );

        // `join_bb` checks `payload.issues.length`!
        let (_, j_iss) = f.push_inst(
            join_bb,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 24,
            },
            30,
        );
        let (_, j_len) = f.push_inst(join_bb, Op::GetLengthGeneric { obj: j_iss }, 31);
        let (_, has_err) = f.push_inst(join_bb, Op::ToBool { val: j_len }, 32);
        f.push_inst(
            join_bb,
            Op::Branch {
                cond: has_err,
                then_bb: err_handle_bb,
                then_args: ValueRange::EMPTY,
                else_bb: happy_bb,
                else_args: ValueRange::EMPTY,
            },
            33,
        );

        f.push_inst(err_handle_bb, Op::Return { val: payload }, 40);
        f.push_inst(happy_bb, Op::Return { val: v_in }, 50);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA Scenario 2 IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA Scenario 2 IR must verify");

        assert_eq!(stats.sunk_allocs, 2);
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(
                f.insts[id.idx()].op,
                Op::NewEmptyArray | Op::NewObjectLiteral { .. }
            )));
        assert_eq!(
            f.blocks[err_bb.idx()]
                .insts
                .iter()
                .filter(|&&id| matches!(
                    f.insts[id.idx()].op,
                    Op::NewEmptyArray | Op::NewObjectLiteral { .. }
                ))
                .count(),
            2
        );
    }

    #[test]
    fn pea_does_not_misthread_when_join_has_call_or_post_merge_external_use() {
        // Soundness guard: if `join_bb` defines `v` used in a post-merge block `post_bb` NOT
        // dominated by `happy_bb` (reached from BOTH `err_side_bb` and `happy_bb`), threading must
        // bail out cleanly rather than breaking SSA dominance!
        let mut f = TurboFunc::new(0, 3, 6);
        let entry = f.new_block(0);
        let ok_bb = f.new_block(10);
        let err_bb = f.new_block(20);
        let join_bb = f.new_block(30);
        let err_side_bb = f.new_block(40);
        let happy_bb = f.new_block(50);
        let post_bb = f.new_block(60);

        let (_, ok_v) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, err_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, input) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 3);
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: ok_v }, 4);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: ok_bb,
                then_args: ValueRange::EMPTY,
                else_bb: err_bb,
                else_args: ValueRange::EMPTY,
            },
            5,
        );
        f.push_inst(
            ok_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            10,
        );
        f.push_inst(err_bb, Op::ArrayPush { arr: iss, val: err_v }, 20);
        f.push_inst(
            err_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            21,
        );

        let (_, join_val) = f.push_inst(join_bb, Op::GenericTypeof { val: input }, 30);
        let (_, len) = f.push_inst(join_bb, Op::GetLengthGeneric { obj: iss }, 31);
        let (_, has_err) = f.push_inst(join_bb, Op::ToBool { val: len }, 32);
        f.push_inst(
            join_bb,
            Op::Branch {
                cond: has_err,
                then_bb: err_side_bb,
                then_args: ValueRange::EMPTY,
                else_bb: happy_bb,
                else_args: ValueRange::EMPTY,
            },
            33,
        );
        f.push_inst(
            err_side_bb,
            Op::Jump {
                target: post_bb,
                args: ValueRange::EMPTY,
            },
            40,
        );
        f.push_inst(
            happy_bb,
            Op::Jump {
                target: post_bb,
                args: ValueRange::EMPTY,
            },
            50,
        );
        // `post_bb` uses `join_val` (NOT dominated by `happy_bb`!)
        f.push_inst(post_bb, Op::Return { val: join_val }, 60);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA negative diamond IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA negative diamond IR must verify");

        // Must NOT thread or break dominance!
        assert_eq!(stats.sunk_allocs, 0);
        assert_eq!(f.blocks.len(), 7);
    }

    #[test]
    fn pea_does_not_misforward_child_mutated_through_loaded_field_across_branch() {
        // Soundness guard for `captured_children` lazy invalidation:
        //   const inner = { x: arg0 };
        //   const outer = { a: inner };
        //   const p = outer.a;
        //   if (cond) { p.x = arg1; }
        //   return inner.x;  // MUST NOT fold to `arg0` because `p.x = arg1` mutates `inner`!
        let mut f = TurboFunc::new(0, 3, 6);
        let entry = f.new_block(0);
        let then_bb = f.new_block(10);
        let else_bb = f.new_block(20);
        let merge_bb = f.new_block(30);

        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, arg1) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, cond_v) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let f_in = f.push_value_list(&[arg0]);
        let (_, inner) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 901,
                chunk_idx: 0,
                site_idx: 0,
                fields: f_in,
            },
            3,
        );
        let f_out = f.push_value_list(&[inner]);
        let (_, outer) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 902,
                chunk_idx: 0,
                site_idx: 1,
                fields: f_out,
            },
            4,
        );
        let deopt = f.add_deopt(DeoptState {
            resume_pc: 5,
            this_val: ValueId::INVALID,
            vregs: vec![],
        });
        let (_, out_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: outer, deopt }, 5);
        let (_, in_ptr) = f.push_inst(entry, Op::GuardObjPtr { val: inner, deopt }, 6);
        let (_, p) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: out_ptr,
                byte_off: 16,
            },
            7,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: cond_v }, 8);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb,
                then_args: ValueRange::EMPTY,
                else_bb,
                else_args: ValueRange::EMPTY,
            },
            9,
        );

        let (_, p_ptr) = f.push_inst(then_bb, Op::GuardObjPtr { val: p, deopt }, 10);
        f.push_inst(
            then_bb,
            Op::StoreOwnInline {
                obj_ptr: p_ptr,
                byte_off: 16,
                val: arg1,
                need_barrier: true,
            },
            11,
        );
        f.push_inst(
            then_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            12,
        );
        f.push_inst(
            else_bb,
            Op::Jump {
                target: merge_bb,
                args: ValueRange::EMPTY,
            },
            20,
        );

        let (_, loaded) = f.push_inst(
            merge_bb,
            Op::LoadOwnInline {
                obj_ptr: in_ptr,
                byte_off: 16,
            },
            30,
        );
        f.push_inst(merge_bb, Op::Return { val: loaded }, 31);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA hidden alias IR must verify");

        run_pea(&mut f);
        verify_func(&f).expect("post-PEA hidden alias IR must verify");

        // `outer` can dissolve, but `inner` AND its final `LoadOwnInline` MUST survive!
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { shape_id: 901, .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 1);
    }

    #[test]
    fn pea_forwards_loads_and_guards_across_unrelated_guard_whose_deopt_captures_object() {
        // Regression from `ZOD_DYN #1` (`chunk=2750` pc=197):
        //   const iss = [];
        //   const payload = { value: arg0, issues: iss };
        //   GuardObjPtr(unrelated, DeoptState { vregs: [payload] })  // cold side-exit ONLY!
        //   GuardShape(payload, 7349)                                // MUST STILL BE ELIMINATED!
        //   return payload.value;                                    // MUST STILL FORWARD TO arg0!
        //
        // Meanwhile `payload` and `iss` MUST NOT be deleted because the live `DeoptState` needs them!
        let mut f = TurboFunc::new(0, 2, 6);
        let entry = f.new_block(0);
        let (_, arg0) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, unrelated) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 2);
        let fields = f.push_value_list(&[arg0, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 7349,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            3,
        );
        let live_deopt = f.add_deopt(DeoptState {
            resume_pc: 4,
            this_val: ValueId::INVALID,
            vregs: vec![(0, payload)],
        });
        // Unrelated guard whose DeoptState captures `payload`!
        let (_, _other_ptr) = f.push_inst(
            entry,
            Op::GuardObjPtr {
                val: unrelated,
                deopt: live_deopt,
            },
            4,
        );
        let (_, p_ptr) = f.push_inst(
            entry,
            Op::GuardObjPtr {
                val: payload,
                deopt: live_deopt,
            },
            5,
        );
        f.push_inst(
            entry,
            Op::GuardShape {
                obj_ptr: p_ptr,
                shape_id: 7349,
                deopt: live_deopt,
            },
            6,
        );
        let (_, got_val) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 16,
            },
            7,
        );
        let (_, got_iss) = f.push_inst(
            entry,
            Op::LoadOwnInline {
                obj_ptr: p_ptr,
                byte_off: 24,
            },
            8,
        );
        let (_, _len) = f.push_inst(entry, Op::GetLengthGeneric { obj: got_iss }, 9);
        f.push_inst(entry, Op::Return { val: got_val }, 10);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA live-deopt forward IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA live-deopt forward IR must verify");

        // Allocation stays alive for `live_deopt`, yet ALL loads, `GuardShape`, and `.length` fold!
        assert_eq!(stats.eliminated_allocs, 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewObjectLiteral { .. })), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::NewEmptyArray)), 1);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GuardShape { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::LoadOwnInline { .. })), 0);
        assert_eq!(count_op(&f, |op| matches!(op, Op::GetLengthGeneric { .. })), 0);
        assert_eq!(
            f.insts[f.blocks[entry.idx()].insts.last().unwrap().idx()].op,
            Op::Return { val: arg0 }
        );
    }

    #[test]
    fn pea_threads_diamond_before_phase6_can_sink_outer_object_into_join() {
        // Direct regression from real `ZOD_DYN #1` (`chunk=2750` `bb192`):
        // When `payload = { value, issues: iss }` has escaping uses in BOTH `err_loop_bb` and
        // `after_bb`, Phase 6 would sink `NewObjectLiteral` into `join_bb[0]` (their LCD).
        // Running `thread_virtual_diamonds` BEFORE Phase 6 guarantees `ok_bb` threads straight
        // past `join_bb` to `after_bb` first, folding `issues.length` on the happy path!
        let mut f = TurboFunc::new(0, 4, 8);
        let entry = f.new_block(0);
        let ok_bb = f.new_block(10);
        let err_bb = f.new_block(20);
        let join_bb = f.new_block(30);
        let err_loop_bb = f.new_block(40);
        let after_bb = f.new_block(50);

        let (_, v_in) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, ok_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, err_v) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, helper_fn) = f.push_inst(entry, Op::LoadArg { index: 3 }, 3);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 4);
        let fields = f.push_value_list(&[v_in, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 7349,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            5,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: ok_v }, 6);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: ok_bb,
                then_args: ValueRange::EMPTY,
                else_bb: err_bb,
                else_args: ValueRange::EMPTY,
            },
            7,
        );
        f.push_inst(
            ok_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            10,
        );
        let push_args = f.push_value_list(&[err_v]);
        f.push_inst(
            err_bb,
            Op::CallFastNative {
                callee: helper_fn,
                expected_oid: 10,
                this_val: iss,
                args: push_args,
                fast_kind: 1,
                fn_addr: 0x1000,
            },
            20,
        );
        f.push_inst(
            err_bb,
            Op::Jump {
                target: join_bb,
                args: ValueRange::EMPTY,
            },
            21,
        );
        let (_, j_len) = f.push_inst(join_bb, Op::GetLengthGeneric { obj: iss }, 30);
        let (_, has_err) = f.push_inst(join_bb, Op::ToBool { val: j_len }, 31);
        f.push_inst(
            join_bb,
            Op::Branch {
                cond: has_err,
                then_bb: err_loop_bb,
                then_args: ValueRange::EMPTY,
                else_bb: after_bb,
                else_args: ValueRange::EMPTY,
            },
            32,
        );
        let eargs = f.push_value_list(&[payload]);
        f.push_inst(
            err_loop_bb,
            Op::CallJs {
                callee: helper_fn,
                this_val: payload,
                args: eargs,
                is_method: false,
            },
            40,
        );
        f.push_inst(
            err_loop_bb,
            Op::Jump {
                target: after_bb,
                args: ValueRange::EMPTY,
            },
            41,
        );
        f.push_inst(after_bb, Op::Return { val: payload }, 50);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA phase-order IR must verify");

        run_pea(&mut f);
        verify_func(&f).expect("post-PEA phase-order IR must verify");

        // `ok_bb` MUST have threaded to a `split_bb` -> `after_bb` (not `join_bb`!),
        // and `split_bb` folded `GetLengthGeneric` away to `ConstTagged(0)`!
        assert_eq!(f.blocks.len(), 7);
        let ok_term = f.insts[f.blocks[ok_bb.idx()].insts.last().unwrap().idx()].op;
        let split_bb = match ok_term {
            Op::Jump { target, .. } => {
                assert_ne!(target, join_bb, "ok_bb must bypass join_bb!");
                target
            }
            other => panic!("expected ok_bb Jump to split_bb, got {other:?}"),
        };
        assert!(!f.blocks[split_bb.idx()]
            .insts
            .iter()
            .any(|&id| matches!(f.insts[id.idx()].op, Op::GetLengthGeneric { .. })));
        assert_eq!(
            f.insts[f.blocks[split_bb.idx()].insts.last().unwrap().idx()].op,
            Op::Jump {
                target: after_bb,
                args: ValueRange::EMPTY
            }
        );
    }

    #[test]
    fn pea_sinks_allocation_to_cold_loop_preheader_when_escapes_are_in_cold_loop() {
        // Direct regression from `ZOD_DYN #1` `currency` (`bb40 -> bb190 -> bb50 [preheader] -> bb51 [loop]`):
        //   const iss = [];
        //   const payload = { value: v_in, issues: iss };
        //   if (ok) { return v_in; }                       // happy path: 0 bytes allocated!
        //   // bb190 [cold err]:
        //   iss.push(err_v);
        //   // bb50 [cold loop preheader, depth 0] -> bb51 [cold error loop, depth 1]:
        //   for (let i = 0; i < 3; i++) { report(payload); }
        //   return v_in;
        //
        // Expected:
        //   - `payload`'s LCD is `bb51` (depth 1) -> climbs to `bb50` (depth 0) -> sinks `payload` to `bb50`!
        //   - Next round: `iss`'s escaping uses are `{bb190, bb50}` -> sinks `iss` to `bb190`!
        //   - `entry` allocates **0 bytes** AND `bb51` (depth 1 loop) allocates **0 bytes**!
        let mut f = TurboFunc::new(0, 4, 8);
        let entry = f.new_block(0);
        let ok_bb = f.new_block(10);
        let err_bb = f.new_block(20);
        let prehdr_bb = f.new_block(30);
        let loop_bb = f.new_block(40);
        let exit_bb = f.new_block(50);

        let (_, v_in) = f.push_inst(entry, Op::LoadArg { index: 0 }, 0);
        let (_, ok_v) = f.push_inst(entry, Op::LoadArg { index: 1 }, 1);
        let (_, err_v) = f.push_inst(entry, Op::LoadArg { index: 2 }, 2);
        let (_, report_fn) = f.push_inst(entry, Op::LoadArg { index: 3 }, 3);
        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 4);
        let (_, c1) = f.push_inst(entry, Op::ConstI32(1), 5);
        let (_, c3) = f.push_inst(entry, Op::ConstI32(3), 6);
        let (_, iss) = f.push_inst(entry, Op::NewEmptyArray, 7);
        let fields = f.push_value_list(&[v_in, iss]);
        let (_, payload) = f.push_inst(
            entry,
            Op::NewObjectLiteral {
                shape_id: 7349,
                chunk_idx: 0,
                site_idx: 0,
                fields,
            },
            8,
        );
        let (_, cond) = f.push_inst(entry, Op::ToBool { val: ok_v }, 9);
        f.push_inst(
            entry,
            Op::Branch {
                cond,
                then_bb: ok_bb,
                then_args: ValueRange::EMPTY,
                else_bb: err_bb,
                else_args: ValueRange::EMPTY,
            },
            10,
        );

        f.push_inst(ok_bb, Op::Return { val: v_in }, 15);

        let push_args = f.push_value_list(&[err_v]);
        f.push_inst(
            err_bb,
            Op::CallFastNative {
                callee: report_fn,
                expected_oid: 10,
                this_val: iss,
                args: push_args,
                fast_kind: 1,
                fn_addr: 0x1000,
            },
            20,
        );
        f.push_inst(
            err_bb,
            Op::Jump {
                target: prehdr_bb,
                args: ValueRange::EMPTY,
            },
            21,
        );

        let init_loop_args = f.push_value_list(&[c0]);
        f.push_inst(
            prehdr_bb,
            Op::Jump {
                target: loop_bb,
                args: init_loop_args,
            },
            30,
        );

        let p_i = f.add_block_param(loop_bb, Repr::Int32, ValueType::Int32);
        let rargs = f.push_value_list(&[payload]);
        f.push_inst(
            loop_bb,
            Op::CallJs {
                callee: report_fn,
                this_val: payload,
                args: rargs,
                is_method: false,
            },
            40,
        );
        let (_, next_i) = f.push_inst(loop_bb, Op::AddI32Wrap { a: p_i, b: c1 }, 41);
        let (_, lcond) = f.push_inst(
            loop_bb,
            Op::CmpI32 {
                cc: IntCc::Lt,
                a: next_i,
                b: c3,
            },
            42,
        );
        let back_args = f.push_value_list(&[next_i]);
        f.push_inst(
            loop_bb,
            Op::Branch {
                cond: lcond,
                then_bb: loop_bb,
                then_args: back_args,
                else_bb: exit_bb,
                else_args: ValueRange::EMPTY,
            },
            43,
        );
        f.push_inst(exit_bb, Op::Return { val: v_in }, 50);

        f.rebuild_preds();
        verify_func(&f).expect("pre-PEA cold-loop preheader IR must verify");

        let stats = run_pea(&mut f);
        verify_func(&f).expect("post-PEA cold-loop preheader IR must verify");

        assert_eq!(stats.sunk_allocs, 2);
        // Happy path (`entry`) allocates ZERO bytes!
        assert!(!f.blocks[entry.idx()]
            .insts
            .iter()
            .any(|&id| matches!(
                f.insts[id.idx()].op,
                Op::NewEmptyArray | Op::NewObjectLiteral { .. }
            )));
        // Cold loop body (`loop_bb`, depth 1) allocates ZERO bytes!
        assert!(!f.blocks[loop_bb.idx()]
            .insts
            .iter()
            .any(|&id| matches!(
                f.insts[id.idx()].op,
                Op::NewEmptyArray | Op::NewObjectLiteral { .. }
            )));
        // `iss` sunk to `err_bb[0]`, `payload` sunk to `prehdr_bb[0]`!
        assert_eq!(
            f.insts[f.blocks[err_bb.idx()].insts[0].idx()].op,
            Op::NewEmptyArray
        );
        assert!(matches!(
            f.insts[f.blocks[prehdr_bb.idx()].insts[0].idx()].op,
            Op::NewObjectLiteral { shape_id: 7349, .. }
        ));
    }
}

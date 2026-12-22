//! Bytecode -> CFG-SSA Builder for `kodra-turbo`.
//!
//! Features:
//! - Exact 256-register bitset liveness analysis (`live_in` / `live_out` / exact per-PC `DeoptState`).
//! - Single-pass block-parameter CFG construction (100% valid SSA on arbitrary CFGs).
//! - Warm IC lowering (`PropIc` monomorphic own/proto, `ObjectLiteralSite`, `CallSiteFeedback`).
//! - First-class **Whole-Block Polymorphic Shape Splitting** (`ShapeSwitch`) eliminating
//!   redundant shape checks and branch mispredictions on polymorphic loops (`06_shapes`, `acorn`, `zod`).
//! - **Multi-Level Method & Function Inlining** (up to depth 4, callees up to 160 ops, 650-op budget)
//!   with `known_shape` propagation into `this.*` and sound `can_deopt_to_caller` gating.

use crate::ir::{
    BlockId, DeoptId, DeoptState, FloatCc, IntCc, Op, Repr, ShapeCase, TurboFunc, ValueId,
    ValueRange, ValueType,
};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Instr, Op as BcOp, PicEntry, PropIc};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{ObjKind, Value, Vm, FLAG_GC_FREE, FLAG_IS_PROTO, INLINE_SLOTS};
use rustc_hash::FxHashMap;

/// Maximum bytecode virtual registers supported by the Tier-3 builder.
pub const MAX_TURBO_REGS: usize = 256;

/// Maximum bytecode instruction count of a root function eligible for Tier-3.
pub const MAX_TURBO_ROOT_OPS: usize = 1200;

/// Maximum inlining nesting depth.
pub const MAX_TURBO_INLINE_DEPTH: usize = 4;

/// Maximum bytecode ops in a single inlined callee.
pub const MAX_TURBO_INLINE_CALLEE_OPS: usize = 160;

/// Maximum total inlined bytecode ops per root function.
pub const MAX_TURBO_INLINE_BUDGET: usize = 800;

/// Upvalue access strategy for an inlined callee frame.
#[derive(Clone, Copy)]
enum InlineUpvalues<'a> {
    /// Callee has zero upvalues (or root frame).
    None,
    /// Prototype-pinned closure guarded by `GuardProtoEpoch` (0-indirection `LoadClosedUpvalue`).
    Pinned(&'a [u32]),
    /// Dynamic closure instance guarded by `GuardClosureChunk` (`LoadCalleeUpvalue` / `StoreCalleeUpvalue`).
    Dynamic(ValueId),
}

/// Compact 256-bit register liveness bitset (`4 × u64`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RegSet256([u64; 4]);

impl RegSet256 {
    #[inline(always)]
    fn insert(&mut self, r: u16) {
        let i = r as usize;
        if i < 256 {
            self.0[i >> 6] |= 1u64 << (i & 63);
        }
    }

    #[inline(always)]
    fn remove(&mut self, r: u16) {
        let i = r as usize;
        if i < 256 {
            self.0[i >> 6] &= !(1u64 << (i & 63));
        }
    }

    #[inline(always)]
    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for w in 0..4 {
            let next = self.0[w] | other.0[w];
            if next != self.0[w] {
                self.0[w] = next;
                changed = true;
            }
        }
        changed
    }

    fn to_vec(&self) -> Vec<u16> {
        let mut out = Vec::new();
        for w in 0..4 {
            let mut bits = self.0[w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as u16;
                out.push(((w as u16) << 6) | tz);
                bits &= bits - 1;
            }
        }
        out
    }
}

/// Extract bytecode registers read and written by one bytecode instruction.
fn bc_reads_writes(ins: Instr, reads: &mut Vec<u16>, writes: &mut Vec<u16>) {
    reads.clear();
    writes.clear();
    match ins.op {
        BcOp::Move => {
            reads.push(ins.a);
            writes.push(ins.dst);
        }
        BcOp::LoadUndefined
        | BcOp::LoadNull
        | BcOp::LoadBool
        | BcOp::LoadInt
        | BcOp::LoadConst
        | BcOp::LoadThis
        | BcOp::LoadArguments
        | BcOp::LoadSuperCtor
        | BcOp::LoadSuperProto
        | BcOp::GetGlobal
        | BcOp::TypeofGlobal
        | BcOp::GetUpvalue
        | BcOp::NewObject
        | BcOp::CreateClosure
        | BcOp::LoadImportMeta => {
            writes.push(ins.dst);
        }
        BcOp::SetGlobal | BcOp::DefineGlobal => {
            reads.push(ins.dst);
        }
        BcOp::SetUpvalue => {
            reads.push(ins.a);
        }
        BcOp::CloseUpvalues => {}
        BcOp::Add
        | BcOp::Sub
        | BcOp::Mul
        | BcOp::Div
        | BcOp::Mod
        | BcOp::Pow
        | BcOp::BitAnd
        | BcOp::BitOr
        | BcOp::BitXor
        | BcOp::Shl
        | BcOp::Shr
        | BcOp::Ushr
        | BcOp::Eq
        | BcOp::Neq
        | BcOp::StrictEq
        | BcOp::StrictNeq
        | BcOp::Lt
        | BcOp::Lte
        | BcOp::Gt
        | BcOp::Gte
        | BcOp::In
        | BcOp::Instanceof
        | BcOp::GetElem => {
            reads.push(ins.a);
            reads.push(ins.b);
            writes.push(ins.dst);
        }
        BcOp::AddIntImm
        | BcOp::Neg
        | BcOp::ToNumber
        | BcOp::Not
        | BcOp::BitNot
        | BcOp::Typeof
        | BcOp::GetProp
        | BcOp::GetLength
        | BcOp::DeleteProp
        | BcOp::ForInKeys
        | BcOp::IterInit
        | BcOp::WrapPromise
        | BcOp::Await
        | BcOp::DynamicImport => {
            reads.push(ins.a);
            writes.push(ins.dst);
        }
        BcOp::Inc | BcOp::Dec => {
            reads.push(ins.dst);
            writes.push(ins.dst);
        }
        BcOp::Jump | BcOp::ReturnUndefined | BcOp::PopHandler | BcOp::EndFinally => {}
        BcOp::JumpIfFalse
        | BcOp::JumpIfTrue
        | BcOp::JumpIfNullish
        | BcOp::JumpIfNotNullish => {
            reads.push(ins.dst);
        }
        BcOp::LtJumpFalse
        | BcOp::LteJumpFalse
        | BcOp::GtJumpFalse
        | BcOp::GteJumpFalse
        | BcOp::StrictEqJumpFalse
        | BcOp::StrictNeqJumpFalse => {
            reads.push(ins.dst);
            reads.push(ins.a);
        }
        BcOp::NewObjectLiteral => {
            for i in 0..(ins.flags as u16) {
                reads.push(ins.b + i);
            }
            writes.push(ins.dst);
        }
        BcOp::NewArray | BcOp::ConcatStr => {
            for i in 0..ins.b {
                reads.push(ins.a + i);
            }
            writes.push(ins.dst);
        }
        BcOp::ArrayPush | BcOp::ArraySpread | BcOp::ObjectSpread | BcOp::SetProp | BcOp::DefineProp => {
            reads.push(ins.dst);
            reads.push(ins.a);
        }
        BcOp::SetElem => {
            reads.push(ins.dst);
            reads.push(ins.a);
            reads.push(ins.b);
        }
        BcOp::DeleteElem => {
            reads.push(ins.a);
            reads.push(ins.b);
            writes.push(ins.dst);
        }
        BcOp::Call | BcOp::Construct => {
            reads.push(ins.a);
            for i in 0..(ins.flags as u16) {
                reads.push(ins.b + i);
            }
            writes.push(ins.dst);
        }
        BcOp::CallThis => {
            reads.push(ins.a);
            reads.push(ins.b); // this_reg
            for i in 0..(ins.flags as u16) {
                reads.push(ins.b + 1 + i);
            }
            writes.push(ins.dst);
        }
        BcOp::CallSpread => {
            if ins.flags != 0 {
                reads.push(ins.dst);
            }
            reads.push(ins.a);
            reads.push(ins.b);
            writes.push(ins.dst);
        }
        BcOp::ConstructSpread => {
            reads.push(ins.a);
            reads.push(ins.b);
            writes.push(ins.dst);
        }
        BcOp::Return | BcOp::Throw | BcOp::RequireObjectCoercible => {
            reads.push(ins.a);
        }
        BcOp::PushHandler => {}
        BcOp::IterNext => {
            reads.push(ins.a);
            writes.push(ins.dst);
            writes.push(ins.b);
        }
        BcOp::IterClose => {
            reads.push(ins.a);
            reads.push(ins.b);
        }
        BcOp::Yield | BcOp::YieldStar => {
            reads.push(ins.a);
            writes.push(ins.dst);
        }
        BcOp::CreateClass => {
            reads.push(ins.a);
            if ins.b != 0xFFFF {
                reads.push(ins.b);
            }
            writes.push(ins.dst);
        }
        BcOp::DefineMethod => {
            reads.push(ins.dst);
            reads.push(ins.a);
        }
        BcOp::DefineComputedProp => {
            reads.push(ins.dst);
            reads.push(ins.a);
            reads.push(ins.b);
        }
    }
}

/// Bytecode jump target helper.
#[inline]
fn bc_jump_target(ins: Instr) -> Option<usize> {
    match ins.op {
        BcOp::Jump
        | BcOp::JumpIfFalse
        | BcOp::JumpIfTrue
        | BcOp::JumpIfNullish
        | BcOp::JumpIfNotNullish => Some(ins.get_u32() as usize),
        BcOp::LtJumpFalse
        | BcOp::LteJumpFalse
        | BcOp::GtJumpFalse
        | BcOp::GteJumpFalse
        | BcOp::StrictEqJumpFalse
        | BcOp::StrictNeqJumpFalse => Some(ins.b as usize),
        _ => None,
    }
}

#[inline]
fn bc_is_uncond_term(op: BcOp) -> bool {
    matches!(
        op,
        BcOp::Jump | BcOp::Return | BcOp::ReturnUndefined | BcOp::Throw
    )
}

#[inline]
fn bc_is_cond_branch(op: BcOp) -> bool {
    matches!(
        op,
        BcOp::JumpIfFalse
            | BcOp::JumpIfTrue
            | BcOp::JumpIfNullish
            | BcOp::JumpIfNotNullish
            | BcOp::LtJumpFalse
            | BcOp::LteJumpFalse
            | BcOp::GtJumpFalse
            | BcOp::GteJumpFalse
            | BcOp::StrictEqJumpFalse
            | BcOp::StrictNeqJumpFalse
    )
}

/// Handler opcodes that can be frontier-cut when confined to cold non-entry blocks.
#[inline]
fn is_handler_op(op: BcOp) -> bool {
    matches!(
        op,
        BcOp::PushHandler | BcOp::PopHandler | BcOp::EndFinally
    )
}

/// Hard-reject bytecode ops that alter generator/upvalue scope or are unsupported in loops.
fn is_hard_unsupported_op(op: BcOp) -> bool {
    matches!(
        op,
        BcOp::PushHandler
            | BcOp::PopHandler
            | BcOp::EndFinally
            | BcOp::CloseUpvalues
            | BcOp::Yield
            | BcOp::YieldStar
            | BcOp::Await
            | BcOp::WrapPromise
            | BcOp::CreateClass
            | BcOp::DefineMethod
            | BcOp::DefineComputedProp
            | BcOp::DynamicImport
            | BcOp::LoadImportMeta
            | BcOp::LoadSuperCtor
            | BcOp::LoadSuperProto
            | BcOp::LoadArguments
            | BcOp::IterInit
            | BcOp::IterNext
            | BcOp::IterClose
            | BcOp::ForInKeys
            | BcOp::CallSpread
            | BcOp::ConstructSpread
            | BcOp::Pow
            | BcOp::DefineProp
            | BcOp::DeleteProp
            | BcOp::DeleteElem
    )
}

/// Compute cold non-entry `PushHandler` frontier-cut blocks (`cut_bb[bi] == true`) and reachable
/// blocks (`reachable[bi] == true`) when a root chunk contains `try/catch/finally` handlers.
///
/// Returns `Some((cut_bb, reachable))` iff:
/// 1. Entry block `bi == 0` contains NO `PushHandler`/`PopHandler`/`EndFinally`.
/// 2. Every block containing `PushHandler` is non-entry and NOT a loop header (`!is_loop_header[bi]`),
///    so it can be cut at its entry (`start_pc`) straight to `Op::Deopt { resume_pc: start_pc }`.
/// 3. No block reachable from `bi == 0` without traversing a cut block contains `PopHandler` or
///    `EndFinally`.
fn compute_handler_frontier_cuts(ch: &Chunk, cfg: &BcCfg) -> Option<(Vec<bool>, Vec<bool>)> {
    let nb = cfg.leaders.len();
    let mut cut_bb = vec![false; nb];
    let mut has_pop_or_end = vec![false; nb];
    let mut any_handler = false;

    for bi in 0..nb {
        for pc in cfg.leaders[bi]..cfg.block_ends[bi] {
            match ch.code[pc].op {
                BcOp::PushHandler => {
                    any_handler = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                BcOp::PopHandler | BcOp::EndFinally => {
                    any_handler = true;
                    if bi == 0 {
                        return None;
                    }
                    has_pop_or_end[bi] = true;
                }
                _ => {}
            }
        }
    }
    if !any_handler {
        return Some((cut_bb, vec![true; nb]));
    }

    // Forward BFS from entry block `bi == 0`, treating cut `PushHandler` blocks as sinks.
    let mut reachable = vec![false; nb];
    let mut work = Vec::with_capacity(nb);
    reachable[0] = true;
    work.push(0usize);
    while let Some(u) = work.pop() {
        if cut_bb[u] {
            continue;
        }
        if has_pop_or_end[u] {
            return None;
        }
        for &v in &cfg.succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                work.push(v);
            }
        }
    }
    Some((cut_bb, reachable))
}

/// Fast eligibility check for Tier-3 SSA compilation.
pub fn is_chunk_eligible(vm: &Vm, chunk_idx: usize) -> Result<(), &'static str> {
    if !vm.heap.objects.is_fixed_mmap() {
        return Err("non_fixed_objects_arena");
    }
    let Some(ch) = vm.program.chunks.get(chunk_idx) else {
        return Err("bad_chunk_idx");
    };
    if ch.code.is_empty() {
        return Err("empty_chunk");
    }
    if ch.code.len() > MAX_TURBO_ROOT_OPS {
        return Err("chunk_too_large");
    }
    if (ch.max_regs as usize) > MAX_TURBO_REGS {
        return Err("too_many_regs");
    }
    if ch.is_async
        || ch.is_generator
        || ch.is_derived_ctor
        || ch.is_class_ctor
        || ch.skip_jit
        || ch.has_rest_param
        || ch.uses_arguments
    {
        return Err("unsupported_chunk_kind");
    }
    let is_recompile = vm
        .jit_deopt_counts
        .get(chunk_idx)
        .copied()
        .unwrap_or(0)
        > 0;
    let mut has_handler = false;
    // Check unsupported ops (note: `Op::Throw` and cold non-entry `PushHandler`/`PopHandler`
    // blocks are supported via cold FrontierCut deopt on first compile!).
    for &ins in &ch.code {
        if is_handler_op(ins.op) {
            if is_recompile {
                return Err("unsupported_op");
            }
            has_handler = true;
            continue;
        }
        if is_hard_unsupported_op(ins.op) {
            return Err("unsupported_op");
        }
        // `LoadConst` supports Float, Str, RegExp, and BigInt (via `jit_load_const`).
        if ins.op == BcOp::LoadConst {
            let idx = ins.get_u32() as usize;
            if let Some(Constant::Func(_)) = ch.consts.get(idx) {
                return Err("unsupported_const");
            }
        }
        // `CreateClosure` supports 0-upvalue closures and parent-upvalue ESM closures (no local captures).
        if ins.op == BcOp::CreateClosure {
            let target = ins.get_u32() as usize;
            let ok = vm
                .program
                .chunks
                .get(target)
                .is_some_and(|tch| tch.upvalues.iter().all(|u| !u.is_local));
            if !ok {
                return Err("unsupported_local_closure");
            }
        }
        if ins.op == BcOp::ConcatStr && ins.b > 32 {
            return Err("concat_too_large");
        }
    }
    if has_handler {
        let cfg = analyze_bc_cfg(ch);
        if compute_handler_frontier_cuts(ch, &cfg).is_none() {
            return Err("unsupported_op");
        }
    }
    Ok(())
}

/// Precomputed bytecode CFG blocks & exact register liveness for a single chunk.
#[allow(dead_code)]
struct BcCfg {
    leaders: Vec<usize>,
    block_ends: Vec<usize>,
    pc_to_bc_bb: Vec<u32>,
    succs: Vec<Vec<usize>>,
    live_in: Vec<RegSet256>,
    live_out: Vec<RegSet256>,
    live_in_vecs: Vec<Vec<u16>>,
    is_loop_header: Vec<bool>,
    in_loop: Vec<bool>,
}

fn analyze_bc_cfg(ch: &Chunk) -> BcCfg {
    let n = ch.code.len();
    let mut is_leader = vec![false; n];
    if n > 0 {
        is_leader[0] = true;
    }
    for (pc, &ins) in ch.code.iter().enumerate() {
        if let Some(tgt) = bc_jump_target(ins) {
            if tgt < n {
                is_leader[tgt] = true;
            }
        }
        if ins.op == BcOp::PushHandler {
            if ins.a != 0xFFFF && (ins.a as usize) < n {
                is_leader[ins.a as usize] = true;
            }
            if ins.b != 0xFFFF && (ins.b as usize) < n {
                is_leader[ins.b as usize] = true;
            }
        }
        if (bc_is_cond_branch(ins.op) || bc_is_uncond_term(ins.op)) && pc + 1 < n {
            is_leader[pc + 1] = true;
        }
    }
    let mut leaders = Vec::new();
    let mut pc_to_bc_bb = vec![u32::MAX; n];
    for (pc, &flag) in is_leader.iter().enumerate() {
        if flag {
            leaders.push(pc);
        }
        pc_to_bc_bb[pc] = (leaders.len() - 1) as u32;
    }
    let nb = leaders.len();
    let mut block_ends = Vec::with_capacity(nb);
    for bi in 0..nb {
        let end = if bi + 1 < nb { leaders[bi + 1] } else { n };
        block_ends.push(end);
    }

    let mut succs = vec![Vec::new(); nb];
    let mut is_loop_header = vec![false; nb];
    let mut in_loop = vec![false; nb];
    for bi in 0..nb {
        let start = leaders[bi];
        let end = block_ends[bi];
        if start >= end {
            continue;
        }
        let last_pc = end - 1;
        let last = ch.code[last_pc];
        if let Some(tgt) = bc_jump_target(last) {
            if tgt < n {
                let tbb = pc_to_bc_bb[tgt] as usize;
                succs[bi].push(tbb);
                if tgt <= last_pc {
                    is_loop_header[tbb] = true;
                    for li in tbb..=bi {
                        in_loop[li] = true;
                    }
                }
            }
        }
        if !bc_is_uncond_term(last.op) && bi + 1 < nb {
            let fall = bi + 1;
            if !succs[bi].contains(&fall) {
                succs[bi].push(fall);
            }
        }
        // Propagate liveness from `catch`/`finally` handlers into any block installing a handler,
        // so FrontierCut `Op::Deopt` snapshots preserve every register live inside catch/finally!
        for pc in start..end {
            let ins = ch.code[pc];
            if ins.op == BcOp::PushHandler {
                if ins.a != 0xFFFF && (ins.a as usize) < n {
                    let hbb = pc_to_bc_bb[ins.a as usize] as usize;
                    if !succs[bi].contains(&hbb) {
                        succs[bi].push(hbb);
                    }
                }
                if ins.b != 0xFFFF && (ins.b as usize) < n {
                    let fbb = pc_to_bc_bb[ins.b as usize] as usize;
                    if !succs[bi].contains(&fbb) {
                        succs[bi].push(fbb);
                    }
                }
            }
        }
    }

    // Compute per-block use/def sets for backward liveness.
    let mut blk_use = vec![RegSet256::default(); nb];
    let mut blk_def = vec![RegSet256::default(); nb];
    let mut rbuf = Vec::with_capacity(8);
    let mut wbuf = Vec::with_capacity(4);
    for bi in 0..nb {
        let mut def = RegSet256::default();
        let mut ruse = RegSet256::default();
        for pc in leaders[bi]..block_ends[bi] {
            bc_reads_writes(ch.code[pc], &mut rbuf, &mut wbuf);
            for &r in &rbuf {
                let i = r as usize;
                if i < 256 && (def.0[i >> 6] & (1u64 << (i & 63))) == 0 {
                    ruse.insert(r);
                }
            }
            for &w in &wbuf {
                def.insert(w);
            }
        }
        blk_use[bi] = ruse;
        blk_def[bi] = def;
    }

    let mut live_in = vec![RegSet256::default(); nb];
    let mut live_out = vec![RegSet256::default(); nb];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let mut out = RegSet256::default();
            for &s in &succs[bi] {
                out.union_with(&live_in[s]);
            }
            let mut lin = blk_use[bi];
            for w in 0..4 {
                lin.0[w] |= out.0[w] & !blk_def[bi].0[w];
            }
            if lin != live_in[bi] || out != live_out[bi] {
                live_in[bi] = lin;
                live_out[bi] = out;
                changed = true;
            }
        }
    }

    let live_in_vecs = live_in.iter().map(|s| s.to_vec()).collect();
    BcCfg {
        leaders,
        block_ends,
        pc_to_bc_bb,
        succs,
        live_in,
        live_out,
        live_in_vecs,
        is_loop_header,
        in_loop,
    }
}

/// Compute exact live bytecode registers RIGHT BEFORE `target_pc` inside bytecode block `bc_bb`.
fn live_before_pc(ch: &Chunk, cfg: &BcCfg, bc_bb: usize, target_pc: usize) -> Vec<u16> {
    let mut live = cfg.live_out[bc_bb];
    let mut rbuf = Vec::with_capacity(8);
    let mut wbuf = Vec::with_capacity(4);
    for pc in (target_pc..cfg.block_ends[bc_bb]).rev() {
        bc_reads_writes(ch.code[pc], &mut rbuf, &mut wbuf);
        for &w in &wbuf {
            live.remove(w);
        }
        for &r in &rbuf {
            live.insert(r);
        }
    }
    live.to_vec()
}

/// Resolved clean property layout on a known `ShapeId`.
#[derive(Clone, Copy, Debug)]
enum ResolvedProp {
    OwnInline { byte_off: i32 },
    OwnOverflow { ov_idx: u32 },
    ProtoInline { proto_oid: u32, byte_off: i32 },
    ProtoOverflow { proto_oid: u32, ov_idx: u32 },
    Absent,
}

#[inline]
fn is_virtual_or_index_prop(name: &str) -> bool {
    matches!(
        name,
        "length" | "name" | "size" | "lastIndex" | "prototype" | "__proto__"
    ) || name.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
}

/// Resolve `(shape_id, atom)` on `vm.heap.shapes` when guaranteed clean (no own/proto accessors).
fn resolve_shape_prop(vm: &Vm, shape_id: u32, atom: Atom) -> Option<ResolvedProp> {
    if shape_id == u32::MAX || (shape_id as usize) >= vm.heap.shapes.shapes.len() {
        return None;
    }
    let sh = vm.heap.shapes.get(shape_id);
    if sh.may_have_own_accessor(atom) {
        return None;
    }
    if let Some(slot) = sh.lookup(atom) {
        let idx = slot as usize;
        return if idx < INLINE_SLOTS {
            Some(ResolvedProp::OwnInline {
                byte_off: 16 + (idx as i32) * 8,
            })
        } else {
            Some(ResolvedProp::OwnOverflow {
                ov_idx: (idx - INLINE_SLOTS) as u32,
            })
        };
    }
    // Walk prototype chain for clean inherited data property / method (or provably Absent!).
    let mut cur_proto = sh.proto;
    let mut depth = 0usize;
    while cur_proto != INVALID_OBJ && depth < 16 {
        depth += 1;
        let pobj = vm.heap.objects.get(cur_proto as usize)?;
        if (pobj.flags & FLAG_GC_FREE) != 0
            || (pobj.flags & FLAG_IS_PROTO) == 0
            || (pobj.kind as u8) >= (ObjKind::Proxy as u8)
        {
            return None;
        }
        let psh = vm.heap.shapes.get(pobj.shape);
        if psh.may_have_own_accessor(atom) {
            return None;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur_proto, atom)) {
            return None;
        }
        if let Some(slot) = psh.lookup(atom) {
            let idx = slot as usize;
            return if idx < INLINE_SLOTS {
                Some(ResolvedProp::ProtoInline {
                    proto_oid: cur_proto,
                    byte_off: 16 + (idx as i32) * 8,
                })
            } else {
                Some(ResolvedProp::ProtoOverflow {
                    proto_oid: cur_proto,
                    ov_idx: (idx - INLINE_SLOTS) as u32,
                })
            };
        }
        cur_proto = psh.proto;
    }
    if cur_proto == INVALID_OBJ && !is_virtual_or_index_prop(vm.interner.resolve(atom)) {
        return Some(ResolvedProp::Absent);
    }
    None
}

/// Read the concrete `Value` of a resolved prototype property (e.g. a class method closure).
fn read_proto_prop_val(vm: &Vm, prop: ResolvedProp) -> Option<Value> {
    match prop {
        ResolvedProp::ProtoInline {
            proto_oid,
            byte_off,
        } => {
            let pobj = vm.heap.objects.get(proto_oid as usize)?;
            let slot = ((byte_off - 16) / 8) as usize;
            pobj.inline_slots.get(slot).copied()
        }
        ResolvedProp::ProtoOverflow { proto_oid, ov_idx } => {
            let pobj = vm.heap.objects.get(proto_oid as usize)?;
            let ov = pobj.overflow as usize;
            vm.heap
                .overflow_slots
                .get(ov)
                .and_then(|v| v.get(ov_idx as usize))
                .copied()
        }
        _ => None,
    }
}

/// Check if an object's property is writable plain data slot (for `SetProp` fast path).
fn resolve_own_writable_slot(vm: &Vm, shape_id: u32, atom: Atom) -> Option<ResolvedProp> {
    if shape_id == u32::MAX || (shape_id as usize) >= vm.heap.shapes.shapes.len() {
        return None;
    }
    let sh = vm.heap.shapes.get(shape_id);
    if sh.may_have_own_accessor(atom) {
        return None;
    }
    let slot = sh.lookup(atom)?;
    if (sh.slot_attrs(slot) & kodra_vm::SHAPE_ATTR_WRITABLE) == 0 {
        return None;
    }
    let idx = slot as usize;
    if idx < INLINE_SLOTS {
        Some(ResolvedProp::OwnInline {
            byte_off: 16 + (idx as i32) * 8,
        })
    } else {
        Some(ResolvedProp::OwnOverflow {
            ov_idx: (idx - INLINE_SLOTS) as u32,
        })
    }
}

/// Active lowering environment within one CFG path (cloned on polymorphic shape split arms!).
#[derive(Clone)]
struct LowerEnv {
    /// Current SSA `ValueId` for each bytecode virtual register (always `Repr::Tagged`).
    vregs: Vec<ValueId>,
    /// Current `this` SSA value (`Repr::Tagged`).
    this_val: ValueId,
    /// Proven `ShapeId` per `Tagged` SSA value along this path.
    known_shapes: FxHashMap<ValueId, u32>,
    /// Validated `ObjPtr` per `Tagged` SSA value along this path.
    known_ptrs: FxHashMap<ValueId, ValueId>,
    /// Known `Atom` for `LoadConst(Constant::Str(atom))` SSA values (used to const-fold `BcOp::In`!).
    known_const_atoms: FxHashMap<ValueId, Atom>,
    /// Proven `ObjKind::Array` dense array per `ObjPtr` SSA value.
    known_dense_arrays: Vec<ValueId>,
    /// Whether `vm.proto_epoch` has already been guarded along this path.
    proto_epoch_checked: bool,
    /// Last `GetProp` linking `fn_vreg -> (recv_ssa, atom, ic_idx)` in this block (for fused `CallThis` inlining).
    linked_get_prop: FxHashMap<u16, (ValueId, Atom, u16)>,
}

/// Mutable compilation state for building a `TurboFunc` from bytecode.
pub struct SsaBuilder<'a> {
    vm: &'a Vm,
    root_chunk_idx: usize,
    pub func: TurboFunc,
    /// Root bytecode block -> SSA `BlockId`.
    root_blocks: Vec<BlockId>,
    /// Root bytecode CFG analysis.
    root_cfg: BcCfg,
    /// Total bytecode ops inlined so far (capped at `MAX_TURBO_INLINE_BUDGET`).
    inlined_ops: usize,
    /// Root `DeoptState` currently active when inside an inlined callee (only valid if `can_deopt_inline`).
    inline_deopt_id: DeoptId,
    /// `true` iff guards inside the current inlined callee may safely deopt to `inline_deopt_id`.
    can_deopt_inline: bool,
    /// Current inlining depth (`0` = root function).
    inline_depth: usize,
    /// Current polymorphic shape split nesting depth (`0` = unsplit).
    split_depth: usize,
    /// `true` if this root chunk has already deopted once in Tier-3 (uses zero-deopt `TurboPropIc`
    /// instead of fragile speculative guards on recompile so hot chunks never retire!).
    is_recompile: bool,
    /// Root `ConstTagged(UNDEFINED)` defined in entry block (reused everywhere).
    undef_val: ValueId,
    /// Maps any SSA `ValueId` defined by `Op::NewObjectLiteral { shape_id }` to its literal `shape_id`.
    lit_shapes: FxHashMap<ValueId, u32>,
    /// Speculative hint mapping root bytecode register -> literal `shape_id` (always guarded by
    /// `GuardShape` when used in a cold block, eliminated by PEA when unaliased!).
    vreg_lit_shapes: FxHashMap<u16, u32>,
    /// Tracks the last proven `ShapeId` for an SSA `ValueId` (used as a guarded speculative hint
    /// to constant-fold `BcOp::In` across joins with an explicit `GuardShape`).
    last_known_shape: FxHashMap<ValueId, u32>,
    /// Heap roots embedded as `ConstTagged` (tracked for watermark eviction & GC safety).
    pub embedded_roots: Vec<Value>,
}

impl<'a> SsaBuilder<'a> {
    /// Build a complete verified CFG-SSA [`TurboFunc`] from `vm.program.chunks[chunk_idx]`.
    pub fn build(vm: &'a Vm, chunk_idx: usize) -> Result<(TurboFunc, Vec<Value>), &'static str> {
        is_chunk_eligible(vm, chunk_idx)?;
        let ch = &vm.program.chunks[chunk_idx];
        let root_cfg = analyze_bc_cfg(ch);
        let mut func = TurboFunc::new(chunk_idx, ch.param_count, ch.max_regs);

        // Dedicated `BlockId::ENTRY` prologue block (NEVER has predecessors, even if bytecode
        // jumps back to `pc == 0` like `while (...)` at function start!).
        let entry_bb = func.new_block(0);
        debug_assert_eq!(entry_bb, BlockId::ENTRY);
        let (_, undef_val) =
            func.push_inst(BlockId::ENTRY, Op::ConstTagged(Value::UNDEFINED.bits()), 0);
        let (_, root_this) = func.push_inst(BlockId::ENTRY, Op::LoadThis, 0);
        let mut entry_vregs = vec![undef_val; ch.max_regs as usize];
        for p in 0..(ch.param_count as usize).min(ch.max_regs as usize) {
            let (_, v) = func.push_inst(BlockId::ENTRY, Op::LoadArg { index: p as u16 }, 0);
            entry_vregs[p] = v;
        }

        // Pre-allocate one SSA BlockId per bytecode basic block (including `bi == 0`).
        let nb = root_cfg.leaders.len();
        let mut root_blocks = Vec::with_capacity(nb);
        for bi in 0..nb {
            let bb = func.new_block(root_cfg.leaders[bi] as u32);
            root_blocks.push(bb);
        }
        // Populate BlockParams on EVERY bytecode block (including `bi == 0` if `pc == 0` is a loop header!).
        let bi0_has_backedge = root_cfg.is_loop_header.first().copied().unwrap_or(false);
        for bi in 0..nb {
            if bi == 0 && !bi0_has_backedge {
                continue;
            }
            let bb = root_blocks[bi];
            for _ in &root_cfg.live_in_vecs[bi] {
                func.add_block_param(bb, Repr::Tagged, ValueType::Any);
            }
        }
        // Jump from `BlockId::ENTRY` prologue into `root_blocks[0]`.
        let entry_args = if bi0_has_backedge {
            let vals: Vec<ValueId> = root_cfg.live_in_vecs[0]
                .iter()
                .map(|&vr| entry_vregs[vr as usize])
                .collect();
            func.push_value_list(&vals)
        } else {
            ValueRange::EMPTY
        };
        func.push_inst(
            BlockId::ENTRY,
            Op::Jump {
                target: root_blocks[0],
                args: entry_args,
            },
            0,
        );

        let is_recompile = vm
            .jit_deopt_counts
            .get(chunk_idx)
            .copied()
            .unwrap_or(0)
            > 0;
        let mut b = Self {
            vm,
            root_chunk_idx: chunk_idx,
            func,
            root_blocks,
            root_cfg,
            inlined_ops: 0,
            inline_deopt_id: DeoptId::NONE,
            can_deopt_inline: true,
            inline_depth: 0,
            split_depth: 0,
            is_recompile,
            undef_val,
            lit_shapes: FxHashMap::default(),
            vreg_lit_shapes: FxHashMap::default(),
            last_known_shape: FxHashMap::default(),
            embedded_roots: Vec::new(),
        };

        // Lower every reachable bytecode block.
        let (handler_cut_bb, handler_reachable) =
            compute_handler_frontier_cuts(ch, &b.root_cfg).ok_or("unsupported_op")?;
        let nb = b.root_cfg.leaders.len();
        let root_live_in_vecs = b.root_cfg.live_in_vecs.clone();
        for bi in 0..nb {
            let bb = b.root_blocks[bi];
            let start = b.root_cfg.leaders[bi];
            let end = b.root_cfg.block_ends[bi];
            // Unreachable try/catch/finally interior blocks behind a FrontierCut `PushHandler`
            // are pruned by `opt::simplify_block_params`; terminate them trivially for valid IR.
            if !handler_reachable[bi] {
                b.func.blocks[bb.idx()].is_cold = true;
                b.func.push_inst(bb, Op::ReturnUndefined, start as u32);
                continue;
            }
            let mut env = LowerEnv {
                vregs: if bi == 0 && !bi0_has_backedge {
                    entry_vregs.clone()
                } else {
                    let mut v = vec![b.undef_val; ch.max_regs as usize];
                    for (pi, &vr) in root_live_in_vecs[bi].iter().enumerate() {
                        v[vr as usize] = b.func.blocks[bb.idx()].params[pi];
                    }
                    v
                },
                this_val: root_this,
                known_shapes: FxHashMap::default(),
                known_ptrs: FxHashMap::default(),
                known_const_atoms: FxHashMap::default(),
                known_dense_arrays: Vec::new(),
                proto_epoch_checked: false,
                linked_get_prop: FxHashMap::default(),
            };
            // Cold non-entry `PushHandler` FrontierCut (e.g. `if (r.coerce) try { ... } catch {}`):
            // deopt cleanly at `start` BEFORE installing any exception handler!
            if handler_cut_bb[bi] {
                let deopt = b.make_deopt(ch, bi, start, &env);
                b.func.blocks[bb.idx()].is_cold = true;
                b.func.push_inst(bb, Op::Deopt { deopt }, start as u32);
                continue;
            }
            // FrontierCut: never spend compile time, IR nodes, or register pressure lowering
            // cold multi-op error-formatting + `BcOp::Throw` tails (`new TypeError("..." + x)`).
            // Cut straight to a single cold `Op::Deopt { resume_pc: start }` on first compile!
            if !b.is_recompile
                && bi > 0
                && !b.root_cfg.is_loop_header[bi]
                && end.saturating_sub(start) >= 3
                && ch.code[end - 1].op == BcOp::Throw
            {
                let deopt = b.make_deopt(ch, bi, start, &env);
                b.func.blocks[bb.idx()].is_cold = true;
                b.func.push_inst(bb, Op::Deopt { deopt }, start as u32);
                continue;
            }
            b.lower_bc_range(ch, chunk_idx, &root_live_in_vecs, bi, start, end, bb, &mut env, None)?;
        }

        b.func.rebuild_preds();
        Ok((b.func, b.embedded_roots))
    }

    /// Snapshot live root bytecode registers at `pc` inside root block `bc_bb` using explicit `vregs` & `this_val`.
    fn make_deopt_explicit(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        vregs: &[ValueId],
        this_val: ValueId,
    ) -> DeoptId {
        if self.inline_depth > 0 {
            return self.inline_deopt_id;
        }
        let live = live_before_pc(ch, &self.root_cfg, bc_bb, pc);
        let mut live_vregs = Vec::with_capacity(live.len());
        for r in live {
            let v = vregs[r as usize];
            if v.is_valid() {
                live_vregs.push((r, v));
            }
        }
        self.func.add_deopt(DeoptState {
            resume_pc: pc as u32,
            this_val,
            vregs: live_vregs,
        })
    }

    /// Snapshot live root bytecode registers at `pc` inside root block `bc_bb`.
    fn make_deopt(&mut self, ch: &Chunk, bc_bb: usize, pc: usize, env: &LowerEnv) -> DeoptId {
        self.make_deopt_explicit(ch, bc_bb, pc, &env.vregs, env.this_val)
    }

    #[inline]
    fn can_speculate(&self) -> bool {
        self.inline_depth == 0 || (self.can_deopt_inline && self.inline_deopt_id.is_some())
    }

    #[inline]
    fn note_side_effect(&mut self) {
        if self.inline_depth > 0 {
            self.can_deopt_inline = false;
        }
    }

    /// Collect edge arguments for jumping to a root bytecode block `target_bc_bb`.
    fn root_edge_args(&mut self, target_bc_bb: usize, env: &LowerEnv) -> ValueRange {
        if target_bc_bb == 0 && !self.root_cfg.is_loop_header.first().copied().unwrap_or(false) {
            return ValueRange::EMPTY;
        }
        let params: Vec<ValueId> = self.root_cfg.live_in_vecs[target_bc_bb]
            .iter()
            .map(|&vr| env.vregs[vr as usize])
            .collect();
        self.func.push_value_list(&params)
    }

    /// Ensure we have an `ObjPtr` for `obj_val`, emitting `GuardObjPtr` if not yet cached in `env`.
    fn ensure_obj_ptr(
        &mut self,
        bb: BlockId,
        obj_val: ValueId,
        deopt: DeoptId,
        pc: u32,
        env: &mut LowerEnv,
    ) -> ValueId {
        if let Some(&ptr) = env.known_ptrs.get(&obj_val) {
            return ptr;
        }
        let (_, ptr) = self.func.push_inst(
            bb,
            Op::GuardObjPtr {
                val: obj_val,
                deopt,
            },
            pc,
        );
        env.known_ptrs.insert(obj_val, ptr);
        ptr
    }

    /// Ensure `GuardProtoEpoch` has been checked along this path.
    fn ensure_proto_epoch(&mut self, bb: BlockId, deopt: DeoptId, pc: u32, env: &mut LowerEnv) {
        if !env.proto_epoch_checked {
            self.func.push_inst(
                bb,
                Op::GuardProtoEpoch {
                    expected: self.vm.proto_epoch,
                    deopt,
                },
                pc,
            );
            env.proto_epoch_checked = true;
        }
    }

    /// Emit direct slot read for an already-proven `ResolvedProp` on `obj_ptr`.
    fn emit_resolved_load(
        &mut self,
        bb: BlockId,
        obj_ptr: ValueId,
        prop: ResolvedProp,
        deopt: DeoptId,
        pc: u32,
        env: &mut LowerEnv,
    ) -> ValueId {
        match prop {
            ResolvedProp::OwnInline { byte_off } => {
                self.func
                    .push_inst(bb, Op::LoadOwnInline { obj_ptr, byte_off }, pc)
                    .1
            }
            ResolvedProp::OwnOverflow { ov_idx } => {
                self.func
                    .push_inst(bb, Op::LoadOwnOverflow { obj_ptr, ov_idx }, pc)
                    .1
            }
            ResolvedProp::ProtoInline {
                proto_oid,
                byte_off,
            } => {
                self.ensure_proto_epoch(bb, deopt, pc, env);
                self.func
                    .push_inst(bb, Op::LoadProtoInline { proto_oid, byte_off }, pc)
                    .1
            }
            ResolvedProp::ProtoOverflow { proto_oid, ov_idx } => {
                self.ensure_proto_epoch(bb, deopt, pc, env);
                self.func
                    .push_inst(bb, Op::LoadProtoOverflow { proto_oid, ov_idx }, pc)
                    .1
            }
            ResolvedProp::Absent => {
                self.ensure_proto_epoch(bb, deopt, pc, env);
                self.undef_val
            }
        }
    }

    /// Unwrap a `Tagged` value into `Int32` if statically known or via `GuardI32`.
    fn to_i32_val(&mut self, bb: BlockId, val: ValueId, deopt: DeoptId, pc: u32) -> ValueId {
        let vi = self.func.values[val.idx()];
        if vi.def_inst != crate::ir::InstId::INVALID {
            if let Op::BoxI32 { val: inner } = self.func.insts[vi.def_inst.idx()].op {
                return inner;
            }
        }
        self.func
            .push_inst(bb, Op::GuardI32 { val, deopt }, pc)
            .1
    }

    /// Zero-deopt exact JS `ToInt32(val)` for primitives; deopts on objects, symbols and BigInts
    /// when `deopt.is_some()` (and skips `deopt` when `val` is already a proven coercible primitive!).
    fn to_trunc_i32_val(&mut self, bb: BlockId, val: ValueId, deopt: DeoptId, pc: u32) -> ValueId {
        let vi = self.func.values[val.idx()];
        if vi.def_inst != crate::ir::InstId::INVALID {
            if let Op::BoxI32 { val: inner } = self.func.insts[vi.def_inst.idx()].op {
                return inner;
            }
        }
        let eff_deopt = if deopt.is_some() && self.is_coercible_prim(val) {
            DeoptId::NONE
        } else {
            deopt
        };
        self.func
            .push_inst(
                bb,
                Op::TruncToI32 {
                    val,
                    deopt: eff_deopt,
                },
                pc,
            )
            .1
    }

    #[inline]
    fn is_coercible_prim(&self, val: ValueId) -> bool {
        let empty = rustc_hash::FxHashSet::default();
        crate::effects::is_known_coercible_prim(&self.func, val, &empty)
    }

    #[inline]
    fn invalidate_env_after_arbitrary_js(env: &mut LowerEnv) {
        env.known_shapes.clear();
        env.known_dense_arrays.clear();
        env.proto_epoch_checked = false;
    }

    /// Lower `Math.{imul, floor, ceil, trunc, abs, sqrt}` directly into native x64/SSE4.1 ops
    /// guarded by `GuardExactBits(callee, orig_math_*_oid)` (hoisted by LICM/GVN!).
    #[allow(clippy::too_many_arguments)]
    fn try_inline_math_intrinsic(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        bb: BlockId,
        callee: ValueId,
        atom: Atom,
        args: &[ValueId],
        env: &LowerEnv,
    ) -> Option<ValueId> {
        let pc_u32 = pc as u32;
        let name = self.vm.interner.resolve(atom);
        let orig_oid = match (name, args.len()) {
            ("imul", 2) => self.vm.orig_math_imul_oid,
            ("floor", 1) => self.vm.orig_math_floor_oid,
            ("ceil", 1) => self.vm.orig_math_ceil_oid,
            ("trunc", 1) => self.vm.orig_math_trunc_oid,
            ("abs", 1) => self.vm.orig_math_abs_oid,
            ("sqrt", 1) => self.vm.orig_math_sqrt_oid,
            _ => return None,
        };
        if orig_oid == INVALID_OBJ {
            return None;
        }
        let deopt = self.make_deopt(ch, bc_bb, pc, env);
        let expected = Value::from_obj_id(orig_oid).bits();
        self.func.push_inst(
            bb,
            Op::GuardExactBits {
                val: callee,
                expected,
                deopt,
            },
            pc_u32,
        );
        if name == "imul" {
            let ai = self.to_trunc_i32_val(bb, args[0], deopt, pc_u32);
            let bi = self.to_trunc_i32_val(bb, args[1], deopt, pc_u32);
            let (_, prod) = self
                .func
                .push_inst(bb, Op::MulI32Wrap { a: ai, b: bi }, pc_u32);
            let (_, boxed) = self.func.push_inst(bb, Op::BoxI32 { val: prod }, pc_u32);
            self.func.values[boxed.idx()].ty = ValueType::Int32;
            return Some(boxed);
        }
        let xf = self.to_f64_val(bb, args[0], deopt, pc_u32);
        let op = match name {
            "floor" => Op::FloorF64 { val: xf },
            "ceil" => Op::CeilF64 { val: xf },
            "trunc" => Op::TruncF64 { val: xf },
            "abs" => Op::AbsF64 { val: xf },
            "sqrt" => Op::SqrtF64 { val: xf },
            _ => unreachable!(),
        };
        let (_, r) = self.func.push_inst(bb, op, pc_u32);
        let (_, boxed) = self.func.push_inst(bb, Op::BoxF64 { val: r }, pc_u32);
        self.func.values[boxed.idx()].ty = ValueType::Number;
        Some(boxed)
    }

    /// Resolve a `CallThis` property lookup to a zero-deopt direct `jit_fastpaths` C-ABI target!
    /// Uses exact runtime IC target `oid` when warm (resolving `Map.has` vs `Set.has`, `String.slice`
    /// vs `Array.slice` unambiguously), or unambiguous method names otherwise.
    fn match_fast_native(
        &self,
        ch: &Chunk,
        ic_idx: u16,
        atom: Atom,
        argc: usize,
    ) -> Option<(u32, u8, usize)> {
        use kodra_vm::jit_fastpaths as fp;
        let vm = self.vm;
        let warmed_oid: Option<u32> = ch.prop_ics.get(ic_idx as usize).and_then(|ic| {
            if ic.state == 3 && ic.shape_id != u32::MAX {
                let prop = resolve_shape_prop(vm, ic.shape_id, ic.atom)?;
                read_proto_prop_val(vm, prop)?.as_obj_id()
            } else {
                None
            }
        });
        let name = vm.interner.resolve(atom);
        let hit = match (name, argc) {
            ("charCodeAt", 1) => (
                vm.orig_str_char_code_at_oid,
                1u8,
                fp::jit_str_char_code_at_method_fast as *const () as usize,
            ),
            ("slice", 1) if warmed_oid.is_none() || warmed_oid == Some(vm.orig_str_slice_oid) => (
                vm.orig_str_slice_oid,
                4u8,
                fp::jit_str_slice2_fast as *const () as usize,
            ),
            ("slice", 2) if warmed_oid.is_none() || warmed_oid == Some(vm.orig_str_slice_oid) => (
                vm.orig_str_slice_oid,
                2u8,
                fp::jit_str_slice2_fast as *const () as usize,
            ),
            ("push", 1) => (
                vm.orig_array_push_oid,
                1u8,
                fp::jit_array_push1_fast as *const () as usize,
            ),
            ("pop", 0) => (
                vm.orig_array_pop_oid,
                0u8,
                fp::jit_array_pop_fast as *const () as usize,
            ),
            ("isArray", 1) => (
                vm.orig_array_is_array_oid,
                3u8,
                fp::jit_array_is_array_fast as *const () as usize,
            ),
            ("test", 1) => (
                vm.orig_regexp_test_oid,
                1u8,
                fp::jit_regexp_test_fast as *const () as usize,
            ),
            ("exec", 1) => (
                vm.orig_regexp_exec_oid,
                1u8,
                fp::jit_regexp_exec_fast as *const () as usize,
            ),
            ("get", 1) => (
                vm.orig_map_get_oid,
                1u8,
                fp::jit_map_get_fast as *const () as usize,
            ),
            ("set", 2) => (
                vm.orig_map_set_oid,
                2u8,
                fp::jit_map_set_fast as *const () as usize,
            ),
            ("has", 1) => {
                if warmed_oid == Some(vm.orig_set_has_oid) {
                    (
                        vm.orig_set_has_oid,
                        1u8,
                        fp::jit_set_has_fast as *const () as usize,
                    )
                } else {
                    (
                        vm.orig_map_has_oid,
                        1u8,
                        fp::jit_map_has_fast as *const () as usize,
                    )
                }
            }
            ("add", 1) => (
                vm.orig_set_add_oid,
                1u8,
                fp::jit_set_add_fast as *const () as usize,
            ),
            ("indexOf", 1)
                if warmed_oid.is_none() || warmed_oid == Some(vm.orig_str_index_of_oid) =>
            {
                (
                    vm.orig_str_index_of_oid,
                    1u8,
                    fp::jit_str_index_of_fast as *const () as usize,
                )
            }
            ("indexOf", 2)
                if warmed_oid.is_none() || warmed_oid == Some(vm.orig_str_index_of_oid) =>
            {
                (
                    vm.orig_str_index_of_oid,
                    2u8,
                    fp::jit_str_index_of_from_fast as *const () as usize,
                )
            }
            ("startsWith", 1) => (
                vm.orig_str_starts_with_oid,
                1u8,
                fp::jit_str_starts_with_fast as *const () as usize,
            ),
            ("startsWith", 2) => (
                vm.orig_str_starts_with_oid,
                2u8,
                fp::jit_str_starts_with_pos_fast as *const () as usize,
            ),
            ("endsWith", 1) => (
                vm.orig_str_ends_with_oid,
                1u8,
                fp::jit_str_ends_with_fast as *const () as usize,
            ),
            ("toLowerCase", 0) => (
                vm.orig_str_to_lower_oid,
                0u8,
                fp::jit_str_to_lower_fast as *const () as usize,
            ),
            ("trim", 0) => (
                vm.orig_str_trim_oid,
                0u8,
                fp::jit_str_trim_fast as *const () as usize,
            ),
            ("replace", 2) => (
                vm.orig_str_replace_oid,
                2u8,
                fp::jit_str_replace_fast as *const () as usize,
            ),
            ("match", 1) => (
                vm.orig_str_match_oid,
                1u8,
                fp::jit_str_match_fast as *const () as usize,
            ),
            ("split", 1) => (
                vm.orig_str_split_oid,
                1u8,
                fp::jit_str_split1_fast as *const () as usize,
            ),
            ("keys", 1) => (
                vm.orig_object_keys_oid,
                3u8,
                fp::jit_object_keys_fast as *const () as usize,
            ),
            ("values", 1) => (
                vm.orig_object_values_oid,
                3u8,
                fp::jit_object_values_fast as *const () as usize,
            ),
            ("entries", 1) => (
                vm.orig_object_entries_oid,
                3u8,
                fp::jit_object_entries_fast as *const () as usize,
            ),
            _ => return None,
        };
        if hit.0 == INVALID_OBJ {
            return None;
        }
        Some(hit)
    }

    /// Unwrap a `Tagged` value into `Float64` (accepting BOTH `Int32` and `Float64` without deopt!).
    fn to_f64_val(&mut self, bb: BlockId, val: ValueId, deopt: DeoptId, pc: u32) -> ValueId {
        let vi = self.func.values[val.idx()];
        if vi.def_inst != crate::ir::InstId::INVALID {
            match self.func.insts[vi.def_inst.idx()].op {
                Op::BoxF64 { val: inner } => return inner,
                Op::BoxI32 { val: inner } => {
                    return self.func.push_inst(bb, Op::I32ToF64 { val: inner }, pc).1;
                }
                _ => {}
            }
        }
        self.func
            .push_inst(bb, Op::GuardNumberAsF64 { val, deopt }, pc)
            .1
    }

    #[inline]
    fn is_known_i32(&self, val: ValueId) -> bool {
        let vi = self.func.values[val.idx()];
        if vi.ty == ValueType::Int32 {
            return true;
        }
        if vi.def_inst != crate::ir::InstId::INVALID {
            return matches!(self.func.insts[vi.def_inst.idx()].op, Op::BoxI32 { .. });
        }
        false
    }

    #[inline]
    fn is_known_number(&self, val: ValueId) -> bool {
        let vi = self.func.values[val.idx()];
        if matches!(vi.ty, ValueType::Int32 | ValueType::Number) {
            return true;
        }
        if vi.def_inst != crate::ir::InstId::INVALID {
            return matches!(
                self.func.insts[vi.def_inst.idx()].op,
                Op::BoxI32 { .. } | Op::BoxF64 { .. }
            );
        }
        false
    }

    /// Count how many remaining instructions in `start_pc..end_pc` use `obj_vreg` as the object
    /// of a `GetProp`/`SetProp` or `this_reg` of `CallThis` before `obj_vreg` is overwritten.
    fn count_future_obj_uses(ch: &Chunk, obj_vreg: u16, start_pc: usize, end_pc: usize) -> usize {
        let mut uses = 0usize;
        let mut rbuf = Vec::with_capacity(6);
        let mut wbuf = Vec::with_capacity(2);
        for pc in start_pc..end_pc {
            let ins = ch.code[pc];
            match ins.op {
                BcOp::GetProp if ins.a == obj_vreg => uses += 1,
                BcOp::SetProp if ins.dst == obj_vreg => uses += 1,
                BcOp::CallThis if ins.b == obj_vreg => uses += 2, // method call benefits massively!
                _ => {}
            }
            bc_reads_writes(ins, &mut rbuf, &mut wbuf);
            if wbuf.contains(&obj_vreg) {
                break;
            }
        }
        uses
    }

    /// Lower bytecode range `[start_pc..end_pc)` into SSA starting at `cur_bb`.
    /// When `inline_cont` is `Some((cont_bb, inline_cfg, inline_blocks))`, `Return`/`Jump` route
    /// within the inlined callee's CFG instead of the root chunk's CFG.
    #[allow(clippy::too_many_arguments)]
    fn lower_bc_range(
        &mut self,
        ch: &Chunk,
        chunk_idx: usize,
        cfg_live_in_vecs: &[Vec<u16>],
        bc_bb: usize,
        start_pc: usize,
        end_pc: usize,
        mut cur_bb: BlockId,
        env: &mut LowerEnv,
        inline_ctx: Option<(&BcCfg, &[BlockId], BlockId, InlineUpvalues<'_>)>,
    ) -> Result<(), &'static str> {
        let mut terminated = false;
        let mut pc = start_pc;
        // Rolling pre-allocation checkpoint `(pc, vregs, this_val)` in the root function across
        // consecutive pure allocation/move/const setup ops immediately preceding an inlined call
        // (e.g. `const r = { value, issues: [] }; shape.k._zod.run(r, ctx)`). Rewinding the inline
        // entry `DeoptState` to `pre_alloc_pc` removes `r` & `issues` from the deopt snapshot so
        // PEA v4 can dissolve & sink them to 0 bytes on the happy path!
        let mut pre_alloc_ckpt: Option<(usize, Vec<ValueId>, ValueId)> = None;

        while pc < end_pc {
            let ins = ch.code[pc];
            let pc_u32 = pc as u32;

            if self.inline_depth == 0 {
                match ins.op {
                    BcOp::NewObjectLiteral | BcOp::NewObject | BcOp::NewArray => {
                        if pre_alloc_ckpt.is_none() {
                            pre_alloc_ckpt = Some((pc, env.vregs.clone(), env.this_val));
                        }
                    }
                    BcOp::Move
                    | BcOp::LoadInt
                    | BcOp::LoadBool
                    | BcOp::LoadUndefined
                    | BcOp::LoadNull
                    | BcOp::LoadConst
                    | BcOp::Call
                    | BcOp::CallThis => {
                        // Keep `pre_alloc_ckpt` alive across pure arg-setup ops and into Call/CallThis.
                    }
                    _ => {
                        pre_alloc_ckpt = None;
                    }
                }
            }

            // Track linked `GetProp` -> `CallThis` invalidation on writes.
            match ins.op {
                BcOp::Move => {
                    let v = env.vregs[ins.a as usize];
                    env.vregs[ins.dst as usize] = v;
                    if self.inline_depth == 0 {
                        if let Some(&sh) = self.vreg_lit_shapes.get(&ins.a) {
                            self.vreg_lit_shapes.insert(ins.dst, sh);
                        } else if let Some(&sh) = self.lit_shapes.get(&v) {
                            self.vreg_lit_shapes.insert(ins.dst, sh);
                        }
                    }
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadUndefined => {
                    env.vregs[ins.dst as usize] = self.undef_val;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadNull => {
                    let (_, v) = self.func.push_inst(
                        cur_bb,
                        Op::ConstTagged(Value::NULL.bits()),
                        pc_u32,
                    );
                    self.func.values[v.idx()].ty = ValueType::Null;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadBool => {
                    let (_, b) = self
                        .func
                        .push_inst(cur_bb, Op::ConstBool(ins.flags != 0), pc_u32);
                    let (_, v) = self.func.push_inst(cur_bb, Op::BoxBool { val: b }, pc_u32);
                    self.func.values[v.idx()].ty = ValueType::Bool;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadInt => {
                    let (_, ci) = self
                        .func
                        .push_inst(cur_bb, Op::ConstI32(ins.get_i32()), pc_u32);
                    let (_, v) = self.func.push_inst(cur_bb, Op::BoxI32 { val: ci }, pc_u32);
                    self.func.values[v.idx()].ty = ValueType::Int32;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadConst => {
                    let idx = ins.get_u32() as usize;
                    let val = match ch.consts.get(idx) {
                        Some(Constant::Float(f)) => {
                            let (_, cf) = self
                                .func
                                .push_inst(cur_bb, Op::ConstF64(f.to_bits()), pc_u32);
                            let (_, v) =
                                self.func.push_inst(cur_bb, Op::BoxF64 { val: cf }, pc_u32);
                            self.func.values[v.idx()].ty = ValueType::Number;
                            v
                        }
                        Some(Constant::Str(s)) => {
                            let (_, v) = self.func.push_inst(
                                cur_bb,
                                Op::LoadConstStr {
                                    chunk_idx: chunk_idx as u32,
                                    const_idx: idx as u32,
                                },
                                pc_u32,
                            );
                            self.func.values[v.idx()].ty = ValueType::String;
                            if let Some(atom) = self.vm.interner.lookup(s) {
                                env.known_const_atoms.insert(v, atom);
                            }
                            v
                        }
                        Some(Constant::RegExp(_, _)) => {
                            self.func
                                .push_inst(
                                    cur_bb,
                                    Op::NewRegExp {
                                        chunk_idx: chunk_idx as u32,
                                        const_idx: idx as u32,
                                    },
                                    pc_u32,
                                )
                                .1
                        }
                        Some(Constant::BigInt(_)) => {
                            self.func
                                .push_inst(
                                    cur_bb,
                                    Op::LoadConstStr {
                                        chunk_idx: chunk_idx as u32,
                                        const_idx: idx as u32,
                                    },
                                    pc_u32,
                                )
                                .1
                        }
                        _ => return Err("unsupported_const"),
                    };
                    env.vregs[ins.dst as usize] = val;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::LoadThis => {
                    env.vregs[ins.dst as usize] = env.this_val;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    let deopt = if self.can_speculate()
                        && atom.0 < 0x1000_0000
                        && self.vm.get_global(atom).is_some()
                    {
                        self.make_deopt(ch, bc_bb, pc, env)
                    } else {
                        DeoptId::NONE
                    };
                    let (_, v) = self
                        .func
                        .push_inst(cur_bb, Op::LoadGlobal { atom, deopt }, pc_u32);
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::SetGlobal | BcOp::DefineGlobal => {
                    self.note_side_effect();
                    let atom = Atom(ins.get_u32());
                    let val = env.vregs[ins.dst as usize];
                    self.func
                        .push_inst(cur_bb, Op::StoreGlobal { atom, val }, pc_u32);
                }
                BcOp::GetUpvalue => {
                    let op = match inline_ctx {
                        Some((_, _, _, InlineUpvalues::Pinned(uv_ids))) => Op::LoadClosedUpvalue {
                            uv_id: uv_ids[ins.a as usize],
                        },
                        Some((_, _, _, InlineUpvalues::Dynamic(cptr))) => Op::LoadCalleeUpvalue {
                            closure_ptr: cptr,
                            index: ins.a,
                        },
                        _ => Op::LoadUpvalue { index: ins.a },
                    };
                    let (_, v) = self.func.push_inst(cur_bb, op, pc_u32);
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::SetUpvalue => {
                    self.note_side_effect();
                    let val = env.vregs[ins.a as usize];
                    let op = match inline_ctx {
                        Some((_, _, _, InlineUpvalues::Dynamic(cptr))) => Op::StoreCalleeUpvalue {
                            closure_ptr: cptr,
                            index: ins.dst,
                            val,
                        },
                        _ => Op::StoreUpvalue {
                            index: ins.dst,
                            val,
                        },
                    };
                    self.func.push_inst(cur_bb, op, pc_u32);
                }
                BcOp::Inc | BcOp::Dec => {
                    let a = env.vregs[ins.dst as usize];
                    let delta = if ins.op == BcOp::Inc { 1 } else { -1 };
                    let res = if self.can_speculate() && !matches!(self.func.values[a.idx()].ty, ValueType::Number) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                        let (_, c1) = self.func.push_inst(cur_bb, Op::ConstI32(delta), pc_u32);
                        let (_, sum) = self.func.push_inst(
                            cur_bb,
                            Op::AddI32Checked { a: ai, b: c1, deopt },
                            pc_u32,
                        );
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxI32 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else if self.can_speculate() {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let (_, c1) = self
                            .func
                            .push_inst(cur_bb, Op::ConstF64((delta as f64).to_bits()), pc_u32);
                        let (_, sum) =
                            self.func.push_inst(cur_bb, Op::AddF64 { a: af, b: c1 }, pc_u32);
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxF64 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else {
                        if !self.is_coercible_prim(a) {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        self.func
                            .push_inst(cur_bb, Op::GenericIncDec { val: a, delta }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::AddIntImm => {
                    let a = env.vregs[ins.a as usize];
                    let imm = ins.b as i16 as i32;
                    let res = if self.can_speculate() && matches!(self.func.values[a.idx()].ty, ValueType::Number) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let (_, cf) = self
                            .func
                            .push_inst(cur_bb, Op::ConstF64((imm as f64).to_bits()), pc_u32);
                        let (_, sum) =
                            self.func.push_inst(cur_bb, Op::AddF64 { a: af, b: cf }, pc_u32);
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxF64 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else if self.can_speculate() {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                        let (_, ci) = self.func.push_inst(cur_bb, Op::ConstI32(imm), pc_u32);
                        let (_, sum) = self.func.push_inst(
                            cur_bb,
                            Op::AddI32Checked { a: ai, b: ci, deopt },
                            pc_u32,
                        );
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxI32 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else {
                        if !self.is_coercible_prim(a) {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        let (_, ci) = self.func.push_inst(cur_bb, Op::ConstI32(imm), pc_u32);
                        let (_, cib) = self.func.push_inst(cur_bb, Op::BoxI32 { val: ci }, pc_u32);
                        self.func
                            .push_inst(
                                cur_bb,
                                Op::GenericAdd {
                                    a,
                                    b: cib,
                                    deopt: DeoptId::NONE,
                                    prims_only: false,
                                },
                                pc_u32,
                            )
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Add => {
                    let a = env.vregs[ins.a as usize];
                    let b = env.vregs[ins.b as usize];
                    let res = if self.can_speculate() && self.is_known_i32(a) && self.is_known_i32(b) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                        let bi = self.to_i32_val(cur_bb, b, deopt, pc_u32);
                        let (_, sum) = self.func.push_inst(
                            cur_bb,
                            Op::AddI32Checked { a: ai, b: bi, deopt },
                            pc_u32,
                        );
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxI32 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else if self.can_speculate() && (self.is_known_number(a) || self.is_known_number(b)) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let bf = self.to_f64_val(cur_bb, b, deopt, pc_u32);
                        let (_, sum) =
                            self.func.push_inst(cur_bb, Op::AddF64 { a: af, b: bf }, pc_u32);
                        let (_, boxed) =
                            self.func.push_inst(cur_bb, Op::BoxF64 { val: sum }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else {
                        let both_prims = self.is_coercible_prim(a) && self.is_coercible_prim(b);
                        let prims_only = self.can_speculate() && !self.is_recompile && !both_prims;
                        let deopt = if self.can_speculate() && !self.is_recompile {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        if !both_prims && !prims_only {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        self.func
                            .push_inst(
                                cur_bb,
                                Op::GenericAdd {
                                    a,
                                    b,
                                    deopt,
                                    prims_only,
                                },
                                pc_u32,
                            )
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Sub | BcOp::Mul | BcOp::Div => {
                    let a = env.vregs[ins.a as usize];
                    let b = env.vregs[ins.b as usize];
                    let res = if self.can_speculate()
                        && ins.op != BcOp::Div
                        && self.is_known_i32(a)
                        && self.is_known_i32(b)
                    {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                        let bi = self.to_i32_val(cur_bb, b, deopt, pc_u32);
                        let op = if ins.op == BcOp::Sub {
                            Op::SubI32Checked { a: ai, b: bi, deopt }
                        } else {
                            Op::MulI32Checked { a: ai, b: bi, deopt }
                        };
                        let (_, r) = self.func.push_inst(cur_bb, op, pc_u32);
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxI32 { val: r }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else if self.can_speculate() {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let bf = self.to_f64_val(cur_bb, b, deopt, pc_u32);
                        let op = match ins.op {
                            BcOp::Sub => Op::SubF64 { a: af, b: bf },
                            BcOp::Mul => Op::MulF64 { a: af, b: bf },
                            _ => Op::DivF64 { a: af, b: bf },
                        };
                        let (_, r) = self.func.push_inst(cur_bb, op, pc_u32);
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxF64 { val: r }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else {
                        if !(self.is_coercible_prim(a) && self.is_coercible_prim(b)) {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        let op = match ins.op {
                            BcOp::Sub => Op::GenericSub { a, b },
                            BcOp::Mul => Op::GenericMul { a, b },
                            _ => Op::GenericDiv { a, b },
                        };
                        self.func.push_inst(cur_bb, op, pc_u32).1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Mod => {
                    let a = env.vregs[ins.a as usize];
                    let b = env.vregs[ins.b as usize];
                    let res = if self.can_speculate() && self.is_known_i32(b) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                        let bi = self.to_i32_val(cur_bb, b, deopt, pc_u32);
                        let (_, r) = self.func.push_inst(
                            cur_bb,
                            Op::ModI32Checked { a: ai, b: bi, deopt },
                            pc_u32,
                        );
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxI32 { val: r }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else {
                        let both_prims = self.is_coercible_prim(a) && self.is_coercible_prim(b);
                        if !both_prims && self.can_speculate() && !self.is_recompile {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            if !self.is_coercible_prim(a) {
                                self.func
                                    .push_inst(cur_bb, Op::GuardCoerciblePrim { val: a, deopt }, pc_u32);
                            }
                            if !self.is_coercible_prim(b) {
                                self.func
                                    .push_inst(cur_bb, Op::GuardCoerciblePrim { val: b, deopt }, pc_u32);
                            }
                        } else if !both_prims {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        self.func
                            .push_inst(cur_bb, Op::GenericMod { a, b }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Neg => {
                    let a = env.vregs[ins.a as usize];
                    let res = if self.can_speculate() {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let (_, r) = self.func.push_inst(cur_bb, Op::NegF64 { val: af }, pc_u32);
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxF64 { val: r }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else {
                        if !self.is_coercible_prim(a) {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        self.func
                            .push_inst(cur_bb, Op::GenericNeg { val: a }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::ToNumber => {
                    let a = env.vregs[ins.a as usize];
                    let res = if self.can_speculate() {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let af = self.to_f64_val(cur_bb, a, deopt, pc_u32);
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxF64 { val: af }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Number;
                        boxed
                    } else {
                        if !self.is_coercible_prim(a) {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        if ins.flags != 0 {
                            // `ToNumeric` (postfix `t++` / `t--`): BigInts stay BigInts!
                            self.func
                                .push_inst(cur_bb, Op::GenericIncDec { val: a, delta: 0 }, pc_u32)
                                .1
                        } else {
                            // Unary `+x` (`ToNumber`): BigInts throw TypeError!
                            let (_, c0) = self.func.push_inst(cur_bb, Op::ConstI32(0), pc_u32);
                            let (_, c0b) = self.func.push_inst(cur_bb, Op::BoxI32 { val: c0 }, pc_u32);
                            self.func
                                .push_inst(cur_bb, Op::GenericSub { a, b: c0b }, pc_u32)
                                .1
                        }
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Not => {
                    let a = env.vregs[ins.a as usize];
                    let folded = if a.is_valid()
                        && self.func.values[a.idx()].def_inst != crate::ir::InstId::INVALID
                    {
                        match self.func.insts[self.func.values[a.idx()].def_inst.idx()].op {
                            Op::ConstTagged(bits) if bits == Value::TRUE.bits() => {
                                Some(Value::FALSE.bits())
                            }
                            Op::ConstTagged(bits) if bits == Value::FALSE.bits() => {
                                Some(Value::TRUE.bits())
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let op = match folded {
                        Some(bits) => Op::ConstTagged(bits),
                        None => Op::GenericNot { val: a },
                    };
                    let (_, v) = self.func.push_inst(cur_bb, op, pc_u32);
                    self.func.values[v.idx()].ty = ValueType::Bool;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Typeof => {
                    let a = env.vregs[ins.a as usize];
                    let (_, v) = self
                        .func
                        .push_inst(cur_bb, Op::GenericTypeof { val: a }, pc_u32);
                    self.func.values[v.idx()].ty = ValueType::String;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::BitAnd
                | BcOp::BitOr
                | BcOp::BitXor
                | BcOp::Shl
                | BcOp::Shr
                | BcOp::Ushr => {
                    let a = env.vregs[ins.a as usize];
                    let b = env.vregs[ins.b as usize];
                    let both_prims = self.is_coercible_prim(a) && self.is_coercible_prim(b);
                    let use_spec = (self.can_speculate() && !self.is_recompile)
                        || (both_prims && ins.op != BcOp::Ushr);
                    let res = if use_spec {
                        let deopt = if self.can_speculate() && (!both_prims || ins.op == BcOp::Ushr) {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        let ai = self.to_trunc_i32_val(cur_bb, a, deopt, pc_u32);
                        let bi = self.to_trunc_i32_val(cur_bb, b, deopt, pc_u32);
                        if ins.op == BcOp::Ushr {
                            if self.can_speculate() {
                                let (_, r) = self.func.push_inst(
                                    cur_bb,
                                    Op::UshrI32Checked { a: ai, b: bi, deopt },
                                    pc_u32,
                                );
                                let (_, boxed) =
                                    self.func.push_inst(cur_bb, Op::BoxI32 { val: r }, pc_u32);
                                self.func.values[boxed.idx()].ty = ValueType::Int32;
                                boxed
                            } else {
                                self.func
                                    .push_inst(cur_bb, Op::GenericUshr { a, b }, pc_u32)
                                    .1
                            }
                        } else {
                            let op = match ins.op {
                                BcOp::BitAnd => Op::BitAndI32 { a: ai, b: bi },
                                BcOp::BitOr => Op::BitOrI32 { a: ai, b: bi },
                                BcOp::BitXor => Op::BitXorI32 { a: ai, b: bi },
                                BcOp::Shl => Op::ShlI32 { a: ai, b: bi },
                                _ => Op::ShrI32 { a: ai, b: bi },
                            };
                            let (_, r) = self.func.push_inst(cur_bb, op, pc_u32);
                            let (_, boxed) =
                                self.func.push_inst(cur_bb, Op::BoxI32 { val: r }, pc_u32);
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            boxed
                        }
                    } else {
                        if !both_prims {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        let gop = match ins.op {
                            BcOp::BitAnd => Op::GenericBitAnd { a, b },
                            BcOp::BitOr => Op::GenericBitOr { a, b },
                            BcOp::BitXor => Op::GenericBitXor { a, b },
                            BcOp::Shl => Op::GenericShl { a, b },
                            BcOp::Shr => Op::GenericShr { a, b },
                            _ => Op::GenericUshr { a, b },
                        };
                        self.func.push_inst(cur_bb, gop, pc_u32).1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::BitNot => {
                    let a = env.vregs[ins.a as usize];
                    let is_prim = self.is_coercible_prim(a);
                    let res = if (self.can_speculate() && !self.is_recompile) || is_prim {
                        let deopt = if self.can_speculate() && !is_prim {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        let ai = self.to_trunc_i32_val(cur_bb, a, deopt, pc_u32);
                        let (_, r) =
                            self.func.push_inst(cur_bb, Op::BitNotI32 { val: ai }, pc_u32);
                        let (_, boxed) = self.func.push_inst(cur_bb, Op::BoxI32 { val: r }, pc_u32);
                        self.func.values[boxed.idx()].ty = ValueType::Int32;
                        boxed
                    } else {
                        self.note_side_effect();
                        Self::invalidate_env_after_arbitrary_js(env);
                        self.func
                            .push_inst(cur_bb, Op::GenericBitNot { val: a }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Eq
                | BcOp::Neq
                | BcOp::StrictEq
                | BcOp::StrictNeq
                | BcOp::Lt
                | BcOp::Lte
                | BcOp::Gt
                | BcOp::Gte => {
                    let a = env.vregs[ins.a as usize];
                    let b = env.vregs[ins.b as usize];
                    let res = self.emit_compare_tagged(ch, bc_bb, pc, cur_bb, ins.op, a, b, env);
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::In => {
                    let key = env.vregs[ins.a as usize];
                    let obj = env.vregs[ins.b as usize];
                    let mut folded: Option<ValueId> = None;
                    if let Some(&atom) = env.known_const_atoms.get(&key) {
                        let (hint_shape, already_proven) =
                            if let Some(&sh) = env.known_shapes.get(&obj) {
                                (Some(sh), true)
                            } else if self.can_speculate() && !self.is_recompile {
                                (self.last_known_shape.get(&obj).copied(), false)
                            } else {
                                (None, false)
                            };
                        if let Some(sh) = hint_shape {
                            match resolve_shape_prop(self.vm, sh, atom) {
                                Some(
                                    ResolvedProp::OwnInline { .. }
                                    | ResolvedProp::OwnOverflow { .. },
                                ) if already_proven || self.can_speculate() => {
                                    if !already_proven {
                                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                        let obj_ptr =
                                            self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                                        self.func.push_inst(
                                            cur_bb,
                                            Op::GuardShape {
                                                obj_ptr,
                                                shape_id: sh,
                                                deopt,
                                            },
                                            pc_u32,
                                        );
                                        env.known_shapes.insert(obj, sh);
                                    }
                                    let (_, v) = self.func.push_inst(
                                        cur_bb,
                                        Op::ConstTagged(Value::TRUE.bits()),
                                        pc_u32,
                                    );
                                    self.func.values[v.idx()].ty = ValueType::Bool;
                                    folded = Some(v);
                                }
                                Some(
                                    ResolvedProp::ProtoInline { .. }
                                    | ResolvedProp::ProtoOverflow { .. },
                                ) if self.can_speculate() => {
                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                    if !already_proven {
                                        let obj_ptr =
                                            self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                                        self.func.push_inst(
                                            cur_bb,
                                            Op::GuardShape {
                                                obj_ptr,
                                                shape_id: sh,
                                                deopt,
                                            },
                                            pc_u32,
                                        );
                                        env.known_shapes.insert(obj, sh);
                                    }
                                    self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                    let (_, v) = self.func.push_inst(
                                        cur_bb,
                                        Op::ConstTagged(Value::TRUE.bits()),
                                        pc_u32,
                                    );
                                    self.func.values[v.idx()].ty = ValueType::Bool;
                                    folded = Some(v);
                                }
                                _ => {}
                            }
                        }
                    }
                    let v = match folded {
                        Some(v) => v,
                        None => {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                            self.func
                                .push_inst(cur_bb, Op::GenericIn { key, obj }, pc_u32)
                                .1
                        }
                    };
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Instanceof => {
                    let lhs = env.vregs[ins.a as usize];
                    let rhs = env.vregs[ins.b as usize];
                    self.note_side_effect();
                    Self::invalidate_env_after_arbitrary_js(env);
                    let (_, v) = self
                        .func
                        .push_inst(cur_bb, Op::GenericInstanceof { lhs, rhs }, pc_u32);
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::GetProp => {
                    let obj_vreg = ins.a;
                    let obj_val = env.vregs[obj_vreg as usize];
                    let ic_idx = ins.b;
                    let ic = ch.prop_ics.get(ic_idx as usize).copied();

                    // Case 0: Already proven shape on `obj_val` along this path!
                    // Soundness: never emit a new `GuardObjPtr` or `GuardProtoEpoch` if we are
                    // inside an inlined callee that already performed side effects (`!can_speculate()`).
                    if let (Some(ic), Some(&known_shape)) = (ic, env.known_shapes.get(&obj_val)) {
                        if let Some(prop) = resolve_shape_prop(self.vm, known_shape, ic.atom) {
                            let is_proto = matches!(
                                prop,
                                ResolvedProp::ProtoInline { .. }
                                    | ResolvedProp::ProtoOverflow { .. }
                                    | ResolvedProp::Absent
                            );
                            let can_emit = (env.known_ptrs.contains_key(&obj_val) || self.can_speculate())
                                && (!is_proto || env.proto_epoch_checked || self.can_speculate());
                            if can_emit {
                                let deopt = if self.can_speculate() {
                                    self.make_deopt(ch, bc_bb, pc, env)
                                } else {
                                    DeoptId::NONE
                                };
                                let obj_ptr = self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
                                let v = self.emit_resolved_load(cur_bb, obj_ptr, prop, deopt, pc_u32, env);
                                env.vregs[ins.dst as usize] = v;
                                env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                pc += 1;
                                continue;
                            }
                        }
                    }

                    // Case 1: Whole-Block Polymorphic Shape Splitting!
                    // If `ic` is polymorphic (2..=4 distinct shapes) and `obj_vreg` is accessed
                    // multiple times in this block (or called via `CallThis`), split the REST of
                    // the basic block once into dedicated shape arms!
                    if let Some(ic) = ic {
                        if self.can_speculate()
                            && self.split_depth == 0
                            && ic.state == 4
                            && (2..=4).contains(&ic.pic_len)
                            && Self::count_future_obj_uses(ch, obj_vreg, pc, end_pc) >= 2
                        {
                            let mut shapes: Vec<u32> = Vec::with_capacity(ic.pic_len as usize);
                            let mut all_ok = true;
                            for e in &ic.entries[..ic.pic_len as usize] {
                                if e.shape_id == u32::MAX
                                    || shapes.contains(&e.shape_id)
                                    || resolve_shape_prop(self.vm, e.shape_id, ic.atom).is_none()
                                {
                                    all_ok = false;
                                    break;
                                }
                                shapes.push(e.shape_id);
                            }
                            if all_ok && shapes.len() >= 2 {
                                let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                let obj_ptr =
                                    self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
                                let deopt_bb = self.func.new_block(pc_u32);
                                self.func.blocks[deopt_bb.idx()].is_cold = true;
                                self.func.push_inst(deopt_bb, Op::Deopt { deopt }, pc_u32);

                                let mut cases = Vec::with_capacity(shapes.len());
                                let mut arm_bbs = Vec::with_capacity(shapes.len());
                                for &sh in &shapes {
                                    let arm_bb = self.func.new_block(pc_u32);
                                    cases.push(ShapeCase {
                                        shape_id: sh,
                                        target: arm_bb,
                                        args: ValueRange::EMPTY,
                                    });
                                    arm_bbs.push((sh, arm_bb));
                                }
                                let cases_rng = self.func.push_shape_cases(&cases);
                                self.func.push_inst(
                                    cur_bb,
                                    Op::ShapeSwitch {
                                        obj_ptr,
                                        cases: cases_rng,
                                        default_bb: deopt_bb,
                                        default_args: ValueRange::EMPTY,
                                    },
                                    pc_u32,
                                );

                                // Lower the remainder `[pc..end_pc)` into each specialized shape arm!
                                self.split_depth += 1;
                                let saved_can_deopt = self.can_deopt_inline;
                                let mut arms_can_deopt = saved_can_deopt;
                                for (sh, arm_bb) in arm_bbs {
                                    self.can_deopt_inline = saved_can_deopt;
                                    let mut arm_env = env.clone();
                                    arm_env.known_shapes.insert(obj_val, sh);
                                    arm_env.known_ptrs.insert(obj_val, obj_ptr);
                                    self.lower_bc_range(
                                        ch,
                                        chunk_idx,
                                        cfg_live_in_vecs,
                                        bc_bb,
                                        pc,
                                        end_pc,
                                        arm_bb,
                                        &mut arm_env,
                                        inline_ctx,
                                    )?;
                                    arms_can_deopt &= self.can_deopt_inline;
                                }
                                self.can_deopt_inline = arms_can_deopt;
                                self.split_depth -= 1;
                                return Ok(());
                            }
                        }

                        // Case 2: Monomorphic Own (`state == 1`), Proto (`state == 3`) warm IC, OR
                        // a local `NewObjectLiteral` read in a cold/secondary block (`state == 0`)!
                        // Priority order:
                        // 1. Exact SSA `self.lit_shapes.get(&obj_val)` (statically proven shape of `obj_val`,
                        //    even in completely cold blocks — feeds PEA scalar replacement!).
                        // 2. Live warmed IC (`ic.state == 1 || ic.state == 3`) — MUST take precedence over
                        //    cold register-name heuristics so a later `NewObjectLiteral` reusing the same
                        //    bytecode register NEVER clobbers an earlier warm IC (e.g. `allowed.has`!).
                        // 3. Cold-block (`ic.state == 0`) heuristic recovery for local object/array literals.
                        let ssa_lit_shape = self.lit_shapes.get(&obj_val).copied();
                        let cold_lit_shape = if ssa_lit_shape.is_none() && ic.state == 0 {
                            let from_vreg = (self.inline_depth == 0)
                                .then(|| self.vreg_lit_shapes.get(&ins.a).copied())
                                .flatten();
                            from_vreg.or_else(|| {
                                // Follow direct `NewObjectLiteral -> (optional Move) -> ins.a`
                                // for completely cold blocks where `ic.state == 0` (only preceding PCs!).
                                let mut src_reg = ins.a;
                                for _ in 0..2 {
                                    for &ci in &ch.code[..pc] {
                                        if ci.op == BcOp::NewObjectLiteral && ci.dst == src_reg {
                                            let sh = ch
                                                .obj_sites
                                                .get(ci.a as usize)
                                                .map_or(u32::MAX, |s| s.cached_shape_id);
                                            if sh != u32::MAX {
                                                return Some(sh);
                                            }
                                        }
                                    }
                                    let mut prev = None;
                                    for &ci in &ch.code[..pc] {
                                        if ci.op == BcOp::Move && ci.dst == src_reg {
                                            prev = Some(ci.a);
                                        }
                                    }
                                    if let Some(p) = prev {
                                        src_reg = p;
                                    } else {
                                        break;
                                    }
                                }
                                // Cold method read on a fresh `NewEmptyArray` / `NewArray` (direct or
                                // loaded from a `NewObjectLiteral` field like `r.issues.push` in `bb190`!):
                                // use `vm.array_shape_id` so `GuardShape + LoadProtoOverflow` replaces `GetPropGeneric`!
                                if self.vm.array_shape_id != u32::MAX {
                                    let is_fresh_arr = |v: ValueId| -> bool {
                                        v.is_valid()
                                            && self.func.values[v.idx()].def_inst
                                                != crate::ir::InstId::INVALID
                                            && matches!(
                                                self.func.insts
                                                    [self.func.values[v.idx()].def_inst.idx()]
                                                .op,
                                                Op::NewEmptyArray | Op::NewArray { .. }
                                            )
                                    };
                                    if is_fresh_arr(obj_val) {
                                        return Some(self.vm.array_shape_id);
                                    }
                                    if obj_val.is_valid()
                                        && self.func.values[obj_val.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                    {
                                        if let Op::LoadOwnInline { obj_ptr, byte_off } =
                                            self.func.insts
                                                [self.func.values[obj_val.idx()].def_inst.idx()]
                                            .op
                                        {
                                            let slot = ((byte_off - 16) / 8) as usize;
                                            let base_v = if obj_ptr.is_valid()
                                                && self.func.values[obj_ptr.idx()].def_inst
                                                    != crate::ir::InstId::INVALID
                                            {
                                                if let Op::GuardObjPtr { val, .. } =
                                                    self.func.insts[self.func.values[obj_ptr.idx()]
                                                        .def_inst
                                                        .idx()]
                                                    .op
                                                {
                                                    val
                                                } else {
                                                    ValueId::INVALID
                                                }
                                            } else {
                                                ValueId::INVALID
                                            };
                                            if base_v.is_valid()
                                                && self.func.values[base_v.idx()].def_inst
                                                    != crate::ir::InstId::INVALID
                                            {
                                                if let Op::NewObjectLiteral { fields, .. } =
                                                    self.func.insts[self.func.values[base_v.idx()]
                                                        .def_inst
                                                        .idx()]
                                                    .op
                                                {
                                                    let flist = self.func.value_list(fields);
                                                    if let Some(&fv) = flist.get(slot) {
                                                        if is_fresh_arr(fv) {
                                                            return Some(self.vm.array_shape_id);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                None
                            })
                        } else {
                            None
                        };
                        let spec_shape = if let Some(sh) = ssa_lit_shape {
                            Some(sh)
                        } else if matches!(ic.state, 1 | 3 | 5) {
                            Some(ic.shape_id)
                        } else {
                            cold_lit_shape
                        };
                        if self.can_speculate() {
                            if let Some(sh_id) = spec_shape {
                                if let Some(prop) = resolve_shape_prop(self.vm, sh_id, ic.atom) {
                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                    let obj_ptr =
                                        self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardShape {
                                            obj_ptr,
                                            shape_id: sh_id,
                                            deopt,
                                        },
                                        pc_u32,
                                    );
                                    env.known_shapes.insert(obj_val, sh_id);
                                    self.last_known_shape.insert(obj_val, sh_id);
                                    let v = self.emit_resolved_load(
                                        cur_bb, obj_ptr, prop, deopt, pc_u32, env,
                                    );
                                    env.vregs[ins.dst as usize] = v;
                                    env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                    pc += 1;
                                    continue;
                                }
                            }
                        }

                        // Case 3: Local compact Polymorphic `ShapeSwitch` (2..=4 shapes, e.g. `ev.meta.priority`!).
                        if self.can_speculate() && ic.state == 4 && (2..=4).contains(&ic.pic_len) {
                            let mut resolved: Vec<(u32, ResolvedProp)> =
                                Vec::with_capacity(ic.pic_len as usize);
                            let mut all_ok = true;
                            for e in &ic.entries[..ic.pic_len as usize] {
                                if e.shape_id == u32::MAX {
                                    all_ok = false;
                                    break;
                                }
                                if let Some(p) = resolve_shape_prop(self.vm, e.shape_id, ic.atom) {
                                    if !resolved.iter().any(|&(s, _)| s == e.shape_id) {
                                        resolved.push((e.shape_id, p));
                                    }
                                } else {
                                    all_ok = false;
                                    break;
                                }
                            }
                            if all_ok && resolved.len() >= 2 {
                                let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                let obj_ptr =
                                    self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
                                let join_bb = self.func.new_block(pc_u32);
                                let joined_val =
                                    self.func.add_block_param(join_bb, Repr::Tagged, ValueType::Any);
                                let default_bb = self.func.new_block(pc_u32);
                                self.func.blocks[default_bb.idx()].is_cold = true;
                                self.func
                                    .push_inst(default_bb, Op::Deopt { deopt }, pc_u32);

                                let mut cases = Vec::with_capacity(resolved.len());
                                for &(sh, prop) in &resolved {
                                    let arm = self.func.new_block(pc_u32);
                                    let mut arm_env = env.clone();
                                    let v = self.emit_resolved_load(
                                        arm,
                                        obj_ptr,
                                        prop,
                                        deopt,
                                        pc_u32,
                                        &mut arm_env,
                                    );
                                    let aargs = self.func.push_value_list(&[v]);
                                    self.func.push_inst(
                                        arm,
                                        Op::Jump {
                                            target: join_bb,
                                            args: aargs,
                                        },
                                        pc_u32,
                                    );
                                    cases.push(ShapeCase {
                                        shape_id: sh,
                                        target: arm,
                                        args: ValueRange::EMPTY,
                                    });
                                }
                                let cases_rng = self.func.push_shape_cases(&cases);
                                self.func.push_inst(
                                    cur_bb,
                                    Op::ShapeSwitch {
                                        obj_ptr,
                                        cases: cases_rng,
                                        default_bb,
                                        default_args: ValueRange::EMPTY,
                                    },
                                    pc_u32,
                                );
                                cur_bb = join_bb;
                                env.vregs[ins.dst as usize] = joined_val;
                                env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                pc += 1;
                                continue;
                            }
                        }

                        // Fallback: Generic property IC call (may invoke a getter or Proxy trap!).
                        // Do NOT link `linked_get_prop` here: `Source 1` method inlining assumes
                        // the preceding `GetProp` already proved the prototype/method binding!
                        self.note_side_effect();
                        Self::invalidate_env_after_arbitrary_js(env);
                        let (_, v) = self.func.push_inst(
                            cur_bb,
                            Op::GetPropGeneric {
                                obj: obj_val,
                                atom: ic.atom,
                                chunk_idx: chunk_idx as u32,
                                ic_idx,
                            },
                            pc_u32,
                        );
                        env.vregs[ins.dst as usize] = v;
                        env.linked_get_prop.remove(&ins.dst);
                    } else {
                        return Err("missing_prop_ic");
                    }
                }
                BcOp::SetProp => {
                    let obj_val = env.vregs[ins.dst as usize];
                    let val = env.vregs[ins.a as usize];
                    let ic_idx = ins.b;
                    let ic = ch.prop_ics.get(ic_idx as usize).copied();
                    let Some(ic) = ic else {
                        return Err("missing_set_prop_ic");
                    };
                    let mut emitted = false;
                    // Fast path: known shape OR monomorphic own writable property (`state == 1`).
                    // Emit any required guard BEFORE `note_side_effect()` so a failing guard in an
                    // inlined callee with no prior side effect can still deopt cleanly!
                    let target_shape = env
                        .known_shapes
                        .get(&obj_val)
                        .copied()
                        .or_else(|| (ic.state == 1 && self.can_speculate()).then_some(ic.shape_id));
                    if let Some(sh) = target_shape {
                        if let Some(slot) = resolve_own_writable_slot(self.vm, sh, ic.atom) {
                            let need_guard = env.known_shapes.get(&obj_val) != Some(&sh);
                            let need_ptr = !env.known_ptrs.contains_key(&obj_val);
                            if (!need_guard && !need_ptr) || self.can_speculate() {
                                let deopt = if need_guard || need_ptr {
                                    self.make_deopt(ch, bc_bb, pc, env)
                                } else {
                                    DeoptId::NONE
                                };
                                let obj_ptr =
                                    self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
                                if need_guard {
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardShape {
                                            obj_ptr,
                                            shape_id: sh,
                                            deopt,
                                        },
                                        pc_u32,
                                    );
                                    env.known_shapes.insert(obj_val, sh);
                                }
                                let need_barrier = !self.is_known_number(val);
                                match slot {
                                    ResolvedProp::OwnInline { byte_off } => {
                                        self.func.push_inst(
                                            cur_bb,
                                            Op::StoreOwnInline {
                                                obj_ptr,
                                                byte_off,
                                                val,
                                                need_barrier,
                                            },
                                            pc_u32,
                                        );
                                    }
                                    ResolvedProp::OwnOverflow { ov_idx } => {
                                        self.func.push_inst(
                                            cur_bb,
                                            Op::StoreOwnOverflow {
                                                obj_ptr,
                                                ov_idx,
                                                val,
                                                need_barrier,
                                            },
                                            pc_u32,
                                        );
                                    }
                                    _ => {}
                                }
                                emitted = true;
                            }
                        }
                    }
                    if !emitted {
                        self.func.push_inst(
                            cur_bb,
                            Op::SetPropGeneric {
                                obj: obj_val,
                                val,
                                atom: ic.atom,
                                chunk_idx: chunk_idx as u32,
                                ic_idx,
                            },
                            pc_u32,
                        );
                        // Generic SetProp may transition any alias's shape or run a setter!
                        Self::invalidate_env_after_arbitrary_js(env);
                    }
                    self.note_side_effect();
                }
                BcOp::GetLength => {
                    let obj = env.vregs[ins.a as usize];
                    let res = if self.can_speculate() {
                        // Look ahead: if `obj` is used in `GetElem` with an int index inside this
                        // function or already known dense array (and NOT used as a String via
                        // `startsWith`/`charCodeAt`/etc.!), guard dense array & load i32 len!
                        let already_arr = env
                            .known_ptrs
                            .get(&obj)
                            .is_some_and(|p| env.known_dense_arrays.contains(p));
                        let used_as_array = already_arr
                            || (!vreg_used_as_string(self.vm, ch, ins.a)
                                && ch.code.iter().any(|i| i.op == BcOp::GetElem && i.a == ins.a));
                        if used_as_array {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let ptr = self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                            if !env.known_dense_arrays.contains(&ptr) {
                                self.func.push_inst(
                                    cur_bb,
                                    Op::GuardDenseArray {
                                        obj_ptr: ptr,
                                        deopt,
                                    },
                                    pc_u32,
                                );
                                env.known_dense_arrays.push(ptr);
                            }
                            let (_, len_i32) = self
                                .func
                                .push_inst(cur_bb, Op::LoadArrayLen { obj_ptr: ptr }, pc_u32);
                            let (_, boxed) = self.func.push_inst(
                                cur_bb,
                                Op::BoxI32 { val: len_i32 },
                                pc_u32,
                            );
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            boxed
                        } else if !self.is_recompile {
                            // Handles dense arrays AND strings without C-ABI, and deopts on
                            // objects/getters BEFORE invoking any `get length()` side effect!
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let (_, len_i32) = self
                                .func
                                .push_inst(cur_bb, Op::LoadLength { obj, deopt }, pc_u32);
                            let (_, boxed) = self.func.push_inst(
                                cur_bb,
                                Op::BoxI32 { val: len_i32 },
                                pc_u32,
                            );
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            boxed
                        } else {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                            self.func
                                .push_inst(cur_bb, Op::GetLengthGeneric { obj }, pc_u32)
                                .1
                        }
                    } else {
                        self.note_side_effect();
                        Self::invalidate_env_after_arbitrary_js(env);
                        self.func
                            .push_inst(cur_bb, Op::GetLengthGeneric { obj }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::GetElem => {
                    let obj = env.vregs[ins.a as usize];
                    let key = env.vregs[ins.b as usize];
                    let known_arr = env
                        .known_ptrs
                        .get(&obj)
                        .is_some_and(|p| env.known_dense_arrays.contains(p));
                    let res = if self.can_speculate()
                        && (known_arr
                            || (self.is_known_i32(key)
                                && !vreg_used_as_string(self.vm, ch, ins.a)))
                    {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ptr = self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                        if !env.known_dense_arrays.contains(&ptr) {
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardDenseArray {
                                    obj_ptr: ptr,
                                    deopt,
                                },
                                pc_u32,
                            );
                            env.known_dense_arrays.push(ptr);
                        }
                        let idx_i32 = self.to_i32_val(cur_bb, key, deopt, pc_u32);
                        self.func
                            .push_inst(
                                cur_bb,
                                Op::LoadArrayElem {
                                    obj_ptr: ptr,
                                    idx: idx_i32,
                                    deopt,
                                },
                                pc_u32,
                            )
                            .1
                    } else {
                        let deopt = if self.can_speculate() {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        self.note_side_effect();
                        Self::invalidate_env_after_arbitrary_js(env);
                        self.func
                            .push_inst(cur_bb, Op::GetElemGeneric { obj, key, deopt }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::SetElem => {
                    let obj = env.vregs[ins.dst as usize];
                    let key = env.vregs[ins.a as usize];
                    let val = env.vregs[ins.b as usize];
                    if self.can_speculate() && self.is_known_i32(key) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let ptr = self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                        if !env.known_dense_arrays.contains(&ptr) {
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardDenseArray {
                                    obj_ptr: ptr,
                                    deopt,
                                },
                                pc_u32,
                            );
                            env.known_dense_arrays.push(ptr);
                        }
                        let idx_i32 = self.to_i32_val(cur_bb, key, deopt, pc_u32);
                        self.func.push_inst(
                            cur_bb,
                            Op::StoreArrayElem {
                                obj_ptr: ptr,
                                idx: idx_i32,
                                val,
                                deopt,
                            },
                            pc_u32,
                        );
                    } else {
                        self.func.push_inst(
                            cur_bb,
                            Op::SetElemGeneric { obj, key, val },
                            pc_u32,
                        );
                        // Dynamic `obj[key] = val` can add an own property shadowing a prototype
                        // or invoke a setter on any alias!
                        Self::invalidate_env_after_arbitrary_js(env);
                    }
                    self.note_side_effect();
                }
                BcOp::NewObject => {
                    let (_, v) = self.func.push_inst(cur_bb, Op::NewObject, pc_u32);
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::NewObjectLiteral => {
                    let site_idx = ins.a;
                    let count = ins.flags as usize;
                    let shape_id = ch
                        .obj_sites
                        .get(site_idx as usize)
                        .and_then(|s| {
                            let sid = s.cached_shape_id;
                            if sid == u32::MAX || (sid as usize) >= self.vm.heap.shapes.shapes.len() {
                                return None;
                            }
                            let sh = self.vm.heap.shapes.get(sid);
                            if sh.has_own_accessor
                                || sh.has_non_default_attrs()
                                || sh.proto != self.vm.heap.object_proto
                                || sh.prop_order.len() != count
                                || s.keys.len() != count
                            {
                                return None;
                            }
                            for (i, &k) in s.keys.iter().enumerate() {
                                if sh.lookup(k) != Some(i as u16) {
                                    return None;
                                }
                            }
                            Some(sid)
                        })
                        .unwrap_or(u32::MAX);
                    let mut fields = Vec::with_capacity(count);
                    for i in 0..count {
                        fields.push(env.vregs[ins.b as usize + i]);
                    }
                    let frng = self.func.push_value_list(&fields);
                    let (_, v) = self.func.push_inst(
                        cur_bb,
                        Op::NewObjectLiteral {
                            shape_id,
                            chunk_idx: chunk_idx as u32,
                            site_idx,
                            fields: frng,
                        },
                        pc_u32,
                    );
                    if shape_id != u32::MAX {
                        env.known_shapes.insert(v, shape_id);
                        self.lit_shapes.insert(v, shape_id);
                        if self.inline_depth == 0 {
                            self.vreg_lit_shapes.insert(ins.dst, shape_id);
                        }
                    }
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::NewArray => {
                    let len = ins.b as usize;
                    let (_, v) = if len == 0 {
                        self.func.push_inst(cur_bb, Op::NewEmptyArray, pc_u32)
                    } else {
                        let mut elems = Vec::with_capacity(len);
                        for i in 0..len {
                            elems.push(env.vregs[ins.a as usize + i]);
                        }
                        let rng = self.func.push_value_list(&elems);
                        self.func.push_inst(cur_bb, Op::NewArray { elems: rng }, pc_u32)
                    };
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::ArrayPush => {
                    self.note_side_effect();
                    let arr = env.vregs[ins.dst as usize];
                    let val = env.vregs[ins.a as usize];
                    self.func
                        .push_inst(cur_bb, Op::ArrayPush { arr, val }, pc_u32);
                }
                BcOp::ArraySpread => {
                    self.note_side_effect();
                    let arr = env.vregs[ins.dst as usize];
                    let src = env.vregs[ins.a as usize];
                    self.func
                        .push_inst(cur_bb, Op::ArraySpread { arr, src }, pc_u32);
                    env.known_shapes.clear();
                    env.proto_epoch_checked = false;
                }
                BcOp::ObjectSpread => {
                    self.note_side_effect();
                    let dst = env.vregs[ins.dst as usize];
                    let src = env.vregs[ins.a as usize];
                    self.func
                        .push_inst(cur_bb, Op::ObjectSpread { dst, src }, pc_u32);
                    env.known_shapes.clear();
                    env.proto_epoch_checked = false;
                }
                BcOp::RequireObjectCoercible => {
                    let val = env.vregs[ins.a as usize];
                    self.func
                        .push_inst(cur_bb, Op::RequireObjectCoercible { val }, pc_u32);
                }
                BcOp::ConcatStr => {
                    let count = ins.b as usize;
                    let mut parts = Vec::with_capacity(count);
                    let mut all_prims = true;
                    for i in 0..count {
                        let pv = env.vregs[ins.a as usize + i];
                        if !self.is_coercible_prim(pv) {
                            all_prims = false;
                        }
                        parts.push(pv);
                    }
                    if !all_prims {
                        if self.can_speculate() && !self.is_recompile {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            for &pv in &parts {
                                if !self.is_coercible_prim(pv) {
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardCoerciblePrim { val: pv, deopt },
                                        pc_u32,
                                    );
                                }
                            }
                        } else {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                    }
                    let prng = self.func.push_value_list(&parts);
                    let (_, v) = self
                        .func
                        .push_inst(cur_bb, Op::ConcatStr { parts: prng }, pc_u32);
                    self.func.values[v.idx()].ty = ValueType::String;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::CreateClosure => {
                    let target_chunk = ins.get_u32();
                    let (_, v) = self
                        .func
                        .push_inst(cur_bb, Op::CreateClosure { target_chunk }, pc_u32);
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Call | BcOp::CallThis => {
                    let is_method = ins.op == BcOp::CallThis;
                    let argc = ins.flags as usize;
                    let callee = env.vregs[ins.a as usize];
                    let (this_val, arg_start) = if is_method {
                        (env.vregs[ins.b as usize], ins.b as usize + 1)
                    } else {
                        (self.undef_val, ins.b as usize)
                    };
                    let mut arg_vals = Vec::with_capacity(argc);
                    for i in 0..argc {
                        arg_vals.push(env.vregs[arg_start + i]);
                    }

                    // Zero-call native `Math.{imul, floor, ceil, trunc, abs, sqrt}` intrinsics!
                    if is_method && self.can_speculate() {
                        if let Some(&(_, atom, _)) = env.linked_get_prop.get(&ins.a) {
                            if let Some(mres) = self.try_inline_math_intrinsic(
                                ch, bc_bb, pc, cur_bb, callee, atom, &arg_vals, env,
                            ) {
                                env.vregs[ins.dst as usize] = mres;
                                env.linked_get_prop.remove(&ins.dst);
                                pc += 1;
                                continue;
                            }
                        }
                    }

                    // Try multi-level SSA inlining (depth <= 4, callee <= 160 ops)!
                    let inline_ckpt = pre_alloc_ckpt.take();
                    if let Some((next_bb, ret_val)) = self.try_inline_call(
                        ch,
                        chunk_idx,
                        bc_bb,
                        pc,
                        cur_bb,
                        ins,
                        is_method,
                        callee,
                        this_val,
                        &arg_vals,
                        env,
                        inline_ckpt.as_ref().map(|(p, vr, tv)| (*p, vr.as_slice(), *tv)),
                    )? {
                        cur_bb = next_bb;
                        env.vregs[ins.dst as usize] = ret_val;
                        env.linked_get_prop.remove(&ins.dst);
                        pc += 1;
                        continue;
                    }

                    // Non-inlined call: use Zero-Deopt Direct Fast-Native Dispatch for top 24 hot JS
                    // builtins (`charCodeAt`, `slice`, `push`, `pop`, `isArray`, `RegExp.test/exec`,
                    // `Map.get/has/set`, `Set.has/add`, `indexOf`, `startsWith`, `toLowerCase`, etc.)!
                    let arng = self.func.push_value_list(&arg_vals);
                    let mut fast_native_oid: Option<u32> = None;
                    let call_op = if is_method {
                        if let Some(&(_, atom, ic_idx)) = env.linked_get_prop.get(&ins.a) {
                            if let Some((expected_oid, fast_kind, fn_addr)) =
                                self.match_fast_native(ch, ic_idx, atom, arg_vals.len())
                            {
                                fast_native_oid = Some(expected_oid);
                                Op::CallFastNative {
                                    callee,
                                    expected_oid,
                                    this_val,
                                    args: arng,
                                    fast_kind,
                                    fn_addr,
                                }
                            } else {
                                Op::CallJs {
                                    callee,
                                    this_val,
                                    args: arng,
                                    is_method,
                                }
                            }
                        } else {
                            Op::CallJs {
                                callee,
                                this_val,
                                args: arng,
                                is_method,
                            }
                        }
                    } else {
                        Op::CallJs {
                            callee,
                            this_val,
                            args: arng,
                            is_method,
                        }
                    };
                    // Strictly read-only native builtins (`Set.has`, `Map.get`, `Map.has`, `Array.isArray`)
                    // never mutate heap/shapes when `callee == expected_oid` is proven by `GuardExactBits`!
                    // Guarding `Array.push` also lets `opt::gvn_and_guards` prove shape preservation on fresh arrays!
                    let is_strictly_pure_native = fast_native_oid.is_some_and(|oid| {
                        oid == self.vm.orig_set_has_oid
                            || oid == self.vm.orig_map_get_oid
                            || oid == self.vm.orig_map_has_oid
                            || oid == self.vm.orig_array_is_array_oid
                    });
                    let is_array_push_native =
                        fast_native_oid == Some(self.vm.orig_array_push_oid);
                    let guarded_pure = if (is_strictly_pure_native || is_array_push_native)
                        && self.can_speculate()
                    {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let expected = Value::from_obj_id(fast_native_oid.unwrap()).bits();
                        self.func.push_inst(
                            cur_bb,
                            Op::GuardExactBits {
                                val: callee,
                                expected,
                                deopt,
                            },
                            pc_u32,
                        );
                        is_strictly_pure_native
                    } else {
                        false
                    };
                    if !guarded_pure {
                        self.note_side_effect();
                    }
                    let (_, ret) = self.func.push_inst(cur_bb, call_op, pc_u32);
                    if !guarded_pure {
                        Self::invalidate_env_after_arbitrary_js(env);
                    }
                    env.vregs[ins.dst as usize] = ret;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Construct => {
                    self.note_side_effect();
                    let callee = env.vregs[ins.a as usize];
                    let argc = ins.flags as usize;
                    let mut arg_vals = Vec::with_capacity(argc);
                    for i in 0..argc {
                        arg_vals.push(env.vregs[ins.b as usize + i]);
                    }
                    let arng = self.func.push_value_list(&arg_vals);
                    let (_, ret) = self.func.push_inst(
                        cur_bb,
                        Op::ConstructJs { callee, args: arng },
                        pc_u32,
                    );
                    Self::invalidate_env_after_arbitrary_js(env);
                    env.vregs[ins.dst as usize] = ret;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::Jump => {
                    let tgt_pc = ins.get_u32() as usize;
                    // Backedge GC/interrupt safepoint in root function!
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, tgt_pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    let (target, args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                    self.func
                        .push_inst(cur_bb, Op::Jump { target, args }, pc_u32);
                    terminated = true;
                }
                BcOp::JumpIfFalse | BcOp::JumpIfTrue => {
                    let cond_tagged = env.vregs[ins.dst as usize];
                    let tgt_pc = ins.get_u32() as usize;
                    let fall_pc = pc + 1;
                    let cond_b = self.to_bool_val(cur_bb, cond_tagged, pc_u32);
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    let (tgt_bb, tgt_args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                    let (fall_bb, fall_args) = self.resolve_jump_target(fall_pc, env, inline_ctx);
                    let (then_bb, then_args, else_bb, else_args) = if ins.op == BcOp::JumpIfTrue {
                        (tgt_bb, tgt_args, fall_bb, fall_args)
                    } else {
                        (fall_bb, fall_args, tgt_bb, tgt_args)
                    };
                    self.func.push_inst(
                        cur_bb,
                        Op::Branch {
                            cond: cond_b,
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                        },
                        pc_u32,
                    );
                    terminated = true;
                }
                BcOp::JumpIfNullish | BcOp::JumpIfNotNullish => {
                    let val = env.vregs[ins.dst as usize];
                    let tgt_pc = ins.get_u32() as usize;
                    let fall_pc = pc + 1;
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    let (_, c_null) =
                        self.func
                            .push_inst(cur_bb, Op::ConstTagged(Value::NULL.bits()), pc_u32);
                    let (_, eq_null) = self.func.push_inst(
                        cur_bb,
                        Op::GenericEq { a: val, b: c_null },
                        pc_u32,
                    );
                    let cond_b = self.to_bool_val(cur_bb, eq_null, pc_u32);
                    let (tgt_bb, tgt_args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                    let (fall_bb, fall_args) = self.resolve_jump_target(fall_pc, env, inline_ctx);
                    let (then_bb, then_args, else_bb, else_args) =
                        if ins.op == BcOp::JumpIfNullish {
                            (tgt_bb, tgt_args, fall_bb, fall_args)
                        } else {
                            (fall_bb, fall_args, tgt_bb, tgt_args)
                        };
                    self.func.push_inst(
                        cur_bb,
                        Op::Branch {
                            cond: cond_b,
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                        },
                        pc_u32,
                    );
                    terminated = true;
                }
                BcOp::LtJumpFalse
                | BcOp::LteJumpFalse
                | BcOp::GtJumpFalse
                | BcOp::GteJumpFalse
                | BcOp::StrictEqJumpFalse
                | BcOp::StrictNeqJumpFalse => {
                    let lhs = env.vregs[ins.dst as usize];
                    let rhs = env.vregs[ins.a as usize];
                    let tgt_pc = ins.b as usize;
                    let fall_pc = pc + 1;
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    let cond_b = self.emit_compare_bool(ch, bc_bb, pc, cur_bb, ins.op, lhs, rhs, env);
                    let (tgt_bb, tgt_args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                    let (fall_bb, fall_args) = self.resolve_jump_target(fall_pc, env, inline_ctx);
                    self.func.push_inst(
                        cur_bb,
                        Op::Branch {
                            cond: cond_b,
                            then_bb: fall_bb,
                            then_args: fall_args,
                            else_bb: tgt_bb,
                            else_args: tgt_args,
                        },
                        pc_u32,
                    );
                    terminated = true;
                }
                BcOp::Return => {
                    let v = env.vregs[ins.a as usize];
                    if let Some((_, _, cont_bb, _)) = inline_ctx {
                        let args = self.func.push_value_list(&[v]);
                        self.func
                            .push_inst(cur_bb, Op::Jump { target: cont_bb, args }, pc_u32);
                    } else {
                        self.func.push_inst(cur_bb, Op::Return { val: v }, pc_u32);
                    }
                    terminated = true;
                }
                BcOp::ReturnUndefined => {
                    if let Some((_, _, cont_bb, _)) = inline_ctx {
                        let args = self.func.push_value_list(&[self.undef_val]);
                        self.func
                            .push_inst(cur_bb, Op::Jump { target: cont_bb, args }, pc_u32);
                    } else {
                        self.func.push_inst(cur_bb, Op::ReturnUndefined, pc_u32);
                    }
                    terminated = true;
                }
                BcOp::Throw => {
                    self.func.blocks[cur_bb.idx()].is_cold = true;
                    if self.inline_depth > 0 && !self.can_deopt_inline {
                        // Already performed side effects inside an inlined callee: throw directly
                        // via `jit_throw` instead of deopting to the caller (which would replay them!).
                        let val = env.vregs[ins.a as usize];
                        self.func.push_inst(cur_bb, Op::ThrowJs { val }, pc_u32);
                    } else {
                        // Cold throw -> deopt to interpreter at `pc` to build full JS stack trace & unwind!
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::Deopt { deopt }, pc_u32);
                    }
                    terminated = true;
                }
                _ => return Err("unsupported_op"),
            }
            pc += 1;
        }

        if !terminated {
            // Fallthrough to next bytecode block (or implicit ReturnUndefined at chunk end).
            if end_pc < ch.code.len() {
                let (target, args) = self.resolve_jump_target(end_pc, env, inline_ctx);
                self.func
                    .push_inst(cur_bb, Op::Jump { target, args }, end_pc as u32);
            } else if let Some((_, _, cont_bb, _)) = inline_ctx {
                let args = self.func.push_value_list(&[self.undef_val]);
                self.func
                    .push_inst(cur_bb, Op::Jump { target: cont_bb, args }, end_pc as u32);
            } else {
                self.func
                    .push_inst(cur_bb, Op::ReturnUndefined, end_pc as u32);
            }
        }
        Ok(())
    }

    fn resolve_jump_target(
        &mut self,
        tgt_pc: usize,
        env: &LowerEnv,
        inline_ctx: Option<(&BcCfg, &[BlockId], BlockId, InlineUpvalues<'_>)>,
    ) -> (BlockId, ValueRange) {
        if let Some((icfg, iblocks, _, _)) = inline_ctx {
            let tbi = icfg.pc_to_bc_bb[tgt_pc] as usize;
            let target = iblocks[tbi];
            let args = if tbi == 0 {
                ValueRange::EMPTY
            } else {
                let vals: Vec<ValueId> = icfg.live_in_vecs[tbi]
                    .iter()
                    .map(|&vr| env.vregs[vr as usize])
                    .collect();
                self.func.push_value_list(&vals)
            };
            (target, args)
        } else {
            let tbi = self.root_cfg.pc_to_bc_bb[tgt_pc] as usize;
            let target = self.root_blocks[tbi];
            let args = self.root_edge_args(tbi, env);
            (target, args)
        }
    }

    fn to_bool_val(&mut self, bb: BlockId, val: ValueId, pc: u32) -> ValueId {
        let vi = self.func.values[val.idx()];
        if vi.def_inst != crate::ir::InstId::INVALID {
            if let Op::BoxBool { val: inner } = self.func.insts[vi.def_inst.idx()].op {
                return inner;
            }
        }
        self.func.push_inst(bb, Op::ToBool { val }, pc).1
    }

    fn emit_compare_bool(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        bb: BlockId,
        op: BcOp,
        lhs: ValueId,
        rhs: ValueId,
        env: &mut LowerEnv,
    ) -> ValueId {
        let pc_u32 = pc as u32;
        if self.can_speculate() {
            match op {
                BcOp::Lt | BcOp::Lte | BcOp::Gt | BcOp::Gte
                | BcOp::LtJumpFalse | BcOp::LteJumpFalse | BcOp::GtJumpFalse | BcOp::GteJumpFalse => {
                    if self.is_known_i32(lhs) && self.is_known_i32(rhs) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let li = self.to_i32_val(bb, lhs, deopt, pc_u32);
                        let ri = self.to_i32_val(bb, rhs, deopt, pc_u32);
                        let cc = match op {
                            BcOp::Lt | BcOp::LtJumpFalse => IntCc::Lt,
                            BcOp::Lte | BcOp::LteJumpFalse => IntCc::Le,
                            BcOp::Gt | BcOp::GtJumpFalse => IntCc::Gt,
                            _ => IntCc::Ge,
                        };
                        return self.func.push_inst(bb, Op::CmpI32 { cc, a: li, b: ri }, pc_u32).1;
                    }
                    if self.is_known_number(lhs) || self.is_known_number(rhs) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let lf = self.to_f64_val(bb, lhs, deopt, pc_u32);
                        let rf = self.to_f64_val(bb, rhs, deopt, pc_u32);
                        let cc = match op {
                            BcOp::Lt | BcOp::LtJumpFalse => FloatCc::Lt,
                            BcOp::Lte | BcOp::LteJumpFalse => FloatCc::Le,
                            BcOp::Gt | BcOp::GtJumpFalse => FloatCc::Gt,
                            _ => FloatCc::Ge,
                        };
                        return self.func.push_inst(bb, Op::CmpF64 { cc, a: lf, b: rf }, pc_u32).1;
                    }
                }
                BcOp::StrictEq | BcOp::StrictNeq | BcOp::StrictEqJumpFalse | BcOp::StrictNeqJumpFalse => {
                    if self.is_known_i32(lhs) && self.is_known_i32(rhs) {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        let li = self.to_i32_val(bb, lhs, deopt, pc_u32);
                        let ri = self.to_i32_val(bb, rhs, deopt, pc_u32);
                        let cc = if matches!(op, BcOp::StrictEq | BcOp::StrictEqJumpFalse) {
                            IntCc::Eq
                        } else {
                            IntCc::Ne
                        };
                        return self.func.push_inst(bb, Op::CmpI32 { cc, a: li, b: ri }, pc_u32).1;
                    }
                }
                _ => {}
            }
        }
        let both_prims = self.is_coercible_prim(lhs) && self.is_coercible_prim(rhs);
        let is_rel = matches!(
            op,
            BcOp::Lt
                | BcOp::Lte
                | BcOp::Gt
                | BcOp::Gte
                | BcOp::LtJumpFalse
                | BcOp::LteJumpFalse
                | BcOp::GtJumpFalse
                | BcOp::GteJumpFalse
        );
        let is_loose_eq = matches!(op, BcOp::Eq | BcOp::Neq);
        let loose_pure_nullish = is_loose_eq
            && (crate::effects::is_null_or_undefined(&self.func, lhs)
                || crate::effects::is_null_or_undefined(&self.func, rhs));
        let rel_prims_only = is_rel && self.can_speculate() && !self.is_recompile && !both_prims;
        let deopt = if self.can_speculate() && !self.is_recompile {
            self.make_deopt(ch, bc_bb, pc, env)
        } else {
            DeoptId::NONE
        };
        if is_loose_eq && !loose_pure_nullish && !both_prims {
            if self.can_speculate() && !self.is_recompile {
                if !self.is_coercible_prim(lhs) {
                    self.func
                        .push_inst(bb, Op::GuardCoerciblePrim { val: lhs, deopt }, pc_u32);
                }
                if !self.is_coercible_prim(rhs) {
                    self.func
                        .push_inst(bb, Op::GuardCoerciblePrim { val: rhs, deopt }, pc_u32);
                }
            } else {
                self.note_side_effect();
                Self::invalidate_env_after_arbitrary_js(env);
            }
        } else if is_rel && !both_prims && !rel_prims_only {
            self.note_side_effect();
            Self::invalidate_env_after_arbitrary_js(env);
        }
        let gop = match op {
            BcOp::Eq => Op::GenericEq { a: lhs, b: rhs },
            BcOp::Neq => Op::GenericNeq { a: lhs, b: rhs },
            BcOp::StrictEq | BcOp::StrictEqJumpFalse => Op::GenericStrictEq { a: lhs, b: rhs, deopt },
            BcOp::StrictNeq | BcOp::StrictNeqJumpFalse => Op::GenericStrictNeq { a: lhs, b: rhs, deopt },
            BcOp::Lt | BcOp::LtJumpFalse => Op::GenericLt { a: lhs, b: rhs, deopt, prims_only: rel_prims_only },
            BcOp::Lte | BcOp::LteJumpFalse => Op::GenericLte { a: lhs, b: rhs, deopt, prims_only: rel_prims_only },
            BcOp::Gt | BcOp::GtJumpFalse => Op::GenericGt { a: lhs, b: rhs, deopt, prims_only: rel_prims_only },
            BcOp::Gte | BcOp::GteJumpFalse => Op::GenericGte { a: lhs, b: rhs, deopt, prims_only: rel_prims_only },
            _ => unreachable!(),
        };
        let (_, tagged) = self.func.push_inst(bb, gop, pc_u32);
        self.to_bool_val(bb, tagged, pc_u32)
    }

    fn emit_compare_tagged(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        bb: BlockId,
        op: BcOp,
        lhs: ValueId,
        rhs: ValueId,
        env: &mut LowerEnv,
    ) -> ValueId {
        let b = self.emit_compare_bool(ch, bc_bb, pc, bb, op, lhs, rhs, env);
        let (_, boxed) = self.func.push_inst(bb, Op::BoxBool { val: b }, pc as u32);
        self.func.values[boxed.idx()].ty = ValueType::Bool;
        boxed
    }

    /// Discover & inline eligible JS callees directly into the current CFG-SSA graph.
    #[allow(clippy::too_many_arguments)]
    fn try_inline_call(
        &mut self,
        caller_ch: &Chunk,
        caller_chunk_idx: usize,
        caller_bc_bb: usize,
        call_pc: usize,
        cur_bb: BlockId,
        ins: Instr,
        is_method: bool,
        callee_val: ValueId,
        this_val: ValueId,
        arg_vals: &[ValueId],
        env: &mut LowerEnv,
        pre_alloc_ckpt: Option<(usize, &[ValueId], ValueId)>,
    ) -> Result<Option<(BlockId, ValueId)>, &'static str> {
        if self.inline_depth >= MAX_TURBO_INLINE_DEPTH || !self.can_speculate() {
            return Ok(None);
        }

        // Discover target callee chunk, guard requirement, and optional pinned upvalue IDs.
        let mut target_chunk: Option<usize> = None;
        let mut guard_callee_bits: Option<u64> = None;
        let mut known_this_shape: Option<u32> = None;
        let mut pinned_uv_ids: Option<Vec<u32>> = None;
        let mut pinned_fn_root: Option<Value> = None;

        if is_method {
            // Source 1: Known receiver shape + linked `GetProp` (works at arbitrary inline depth,
            // including ESM module methods with upvalues — `GuardProtoEpoch` pins the exact closure!).
            if let Some(&(recv_ssa, atom, _ic_idx)) = env.linked_get_prop.get(&ins.a) {
                if recv_ssa == this_val {
                    if let Some(&sh) = env.known_shapes.get(&this_val) {
                        if let Some(prop) = resolve_shape_prop(self.vm, sh, atom) {
                            if let Some(fn_val) = read_proto_prop_val(self.vm, prop) {
                                if let Some(oid) = fn_val.as_obj_id() {
                                    if let Some(obj) = self.vm.heap.objects.get(oid as usize) {
                                        if (obj.flags & FLAG_GC_FREE) == 0
                                            && obj.kind == ObjKind::Closure
                                        {
                                            let cid = obj.extra as usize;
                                            if let Some(cl) = self.vm.heap.closures.get(cid) {
                                                target_chunk = Some(cl.chunk_idx as usize);
                                                known_this_shape = Some(sh);
                                                if !cl.upvalues.is_empty() {
                                                    pinned_uv_ids = Some(cl.upvalues.clone());
                                                    pinned_fn_root = Some(fn_val);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Source 2: Monomorphic `vm.call_feedback` for `(caller_chunk_idx, call_pc)`:
        // - Standalone 0-upvalue functions: always eligible (matches classic helper inlining).
        // - Method / upvalue closures (e.g. Zod v4's `shape["k"]._zod.run({ value, issues: [] }, ctx)`):
        //   laser-targeted to calls passing a local allocation (`NewObjectLiteral`/`NewEmptyArray`)
        //   into compact callees (`<= 100` ops) so PEA v4 dissolves the aggregate without causing
        //   deopt storms or compile-time bloat on unrelated `acorn`/`marked` dynamic callbacks!
        let mut use_dynamic_uv = false;
        let has_local_alloc_arg = arg_vals.iter().any(|&av| {
            self.lit_shapes.contains_key(&av)
                || (av.is_valid()
                    && self.func.values[av.idx()].def_inst != crate::ir::InstId::INVALID
                    && matches!(
                        self.func.insts[self.func.values[av.idx()].def_inst.idx()].op,
                        Op::NewEmptyArray | Op::NewArray { .. } | Op::NewObject
                    ))
        });
        // Keep `Source 2` enabled even on `is_recompile` (`fb.state == 1` is already verified
        // live against `vm.call_feedback`, so monomorphic closure-factory targets like Zod v4's
        // `shape["k"]._zod.run` keep full 0-alloc PEA even after `input` turns polymorphic!).
        if target_chunk.is_none() {
            if let Some(fb) = self
                .vm
                .call_feedback
                .get(caller_chunk_idx)
                .and_then(|v| v.iter().find(|f| f.pc == call_pc as u32))
            {
                if fb.state == 1 && fb.entries[0].callee_chunk != u32::MAX {
                    let cidx = fb.entries[0].callee_chunk as usize;
                    if let Some(cch) = self.vm.program.chunks.get(cidx) {
                        let plain_helper = !is_method && cch.upvalues.is_empty();
                        let pea_closure_target = has_local_alloc_arg && cch.code.len() <= 100;
                        // Compact non-method closure helpers (e.g. `applyDiscount`/`applyTax`/
                        // `addFee` in higher-order middleware pipelines): inline directly via
                        // `GuardClosureChunk` + `LoadCalleeUpvalue`!
                        let tiny_closure_helper = !is_method && cch.code.len() <= 24;
                        if plain_helper || pea_closure_target || tiny_closure_helper {
                            target_chunk = Some(cidx);
                            guard_callee_bits = Some(0); // sentinel: use GuardClosureChunk
                            if !cch.upvalues.is_empty() {
                                use_dynamic_uv = true;
                            }
                            if is_method {
                                known_this_shape = env.known_shapes.get(&this_val).copied();
                            }
                        }
                    }
                }
            }
        }

        let Some(callee_idx) = target_chunk else {
            return Ok(None);
        };
        // Avoid self-recursion explosion.
        if callee_idx == caller_chunk_idx || callee_idx == self.root_chunk_idx {
            return Ok(None);
        }
        // `GuardClosureChunk` identifies the callee by chunk index, which a restore reassigns.
        if self.vm.is_request_chunk(callee_idx) {
            return Ok(None);
        }
        let Some(callee_ch) = self.vm.program.chunks.get(callee_idx) else {
            return Ok(None);
        };
        let has_uvs = !callee_ch.upvalues.is_empty();
        if callee_ch.code.is_empty()
            || callee_ch.code.len() > MAX_TURBO_INLINE_CALLEE_OPS
            || self.inlined_ops + callee_ch.code.len() > MAX_TURBO_INLINE_BUDGET
            || (callee_ch.max_regs as usize) > MAX_TURBO_REGS
            || (!use_dynamic_uv
                && callee_ch.upvalues.len() != pinned_uv_ids.as_ref().map_or(0, |v| v.len()))
            || callee_ch.is_async
            || callee_ch.is_generator
            || callee_ch.is_class_ctor
            || callee_ch.is_derived_ctor
            || callee_ch.has_rest_param
            || callee_ch.uses_arguments
        {
            return Ok(None);
        }
        let mut callee_uses_this = false;
        for &ci in &callee_ch.code {
            if is_hard_unsupported_op(ci.op) {
                return Ok(None);
            }
            if ci.op == BcOp::LoadThis {
                callee_uses_this = true;
            }
            if pinned_uv_ids.is_some() && !use_dynamic_uv && ci.op == BcOp::SetUpvalue {
                return Ok(None);
            }
            if ci.op == BcOp::CreateClosure {
                let target = ci.get_u32() as usize;
                let ok = self.vm.program.chunks.get(target).is_some_and(|tch| {
                    if has_uvs {
                        // Inlined callee's closures cannot read root `vm.jit_closure_uv_ptr`.
                        tch.upvalues.is_empty()
                    } else {
                        tch.upvalues.iter().all(|u| !u.is_local)
                    }
                });
                if !ok {
                    return Ok(None);
                }
            }
            if ci.op == BcOp::ConcatStr && ci.b > 32 {
                return Ok(None);
            }
        }
        // Sloppy non-arrow functions coerce non-object `this` to globalThis / wrapper objects.
        let need_obj_this_guard = if callee_uses_this && !callee_ch.is_strict && !callee_ch.is_arrow
        {
            if !is_method {
                return Ok(None);
            }
            true
        } else {
            false
        };
        for c in &callee_ch.consts {
            if matches!(c, Constant::Func(_)) {
                return Ok(None);
            }
        }

        let icfg = analyze_bc_cfg(callee_ch);
        // Never inline a callee that contains a loop backedge (avoids missing `GcSafepoint`
        // and `tbi == 0` loop-header re-entry in inlined CFGs).
        if icfg.is_loop_header.iter().any(|&h| h) {
            return Ok(None);
        }

        if let Some(root_v) = pinned_fn_root {
            self.embedded_roots.push(root_v);
        }

        let pc_u32 = call_pc as u32;
        let deopt = if let Some((pre_pc, pre_vregs, pre_this)) = pre_alloc_ckpt {
            self.make_deopt_explicit(caller_ch, caller_bc_bb, pre_pc, pre_vregs, pre_this)
        } else {
            self.make_deopt(caller_ch, caller_bc_bb, call_pc, env)
        };

        // Emit callee guard if needed (also supplies `closure_ptr` for dynamic upvalue loads!).
        let mut dynamic_closure_ptr = ValueId::INVALID;
        if guard_callee_bits.is_some() {
            let cptr = self.ensure_obj_ptr(cur_bb, callee_val, deopt, pc_u32, env);
            self.func.push_inst(
                cur_bb,
                Op::GuardClosureChunk {
                    obj_ptr: cptr,
                    chunk_idx: callee_idx as u32,
                    deopt,
                },
                pc_u32,
            );
            dynamic_closure_ptr = cptr;
        }
        if need_obj_this_guard {
            let _ = self.ensure_obj_ptr(cur_bb, this_val, deopt, pc_u32, env);
        }

        let inline_uvs = if use_dynamic_uv {
            InlineUpvalues::Dynamic(dynamic_closure_ptr)
        } else if let Some(uvs) = pinned_uv_ids.as_deref() {
            InlineUpvalues::Pinned(uvs)
        } else {
            InlineUpvalues::None
        };

        self.inlined_ops += callee_ch.code.len();
        let inb = icfg.leaders.len();
        let mut iblocks = Vec::with_capacity(inb);
        for _bi in 0..inb {
            let bb = self.func.new_block(call_pc as u32);
            iblocks.push(bb);
        }
        for bi in 1..inb {
            let bb = iblocks[bi];
            for _ in &icfg.live_in_vecs[bi] {
                self.func.add_block_param(bb, Repr::Tagged, ValueType::Any);
            }
        }
        let cont_bb = self.func.new_block(call_pc as u32);
        let ret_param = self.func.add_block_param(cont_bb, Repr::Tagged, ValueType::Any);

        // Jump from current caller block into callee entry block.
        self.func.push_inst(
            cur_bb,
            Op::Jump {
                target: iblocks[0],
                args: ValueRange::EMPTY,
            },
            pc_u32,
        );

        let mut callee_entry_vregs = vec![self.undef_val; callee_ch.max_regs as usize];
        for p in 0..(callee_ch.param_count as usize).min(callee_ch.max_regs as usize) {
            callee_entry_vregs[p] = arg_vals.get(p).copied().unwrap_or(self.undef_val);
        }

        let prev_depth = self.inline_depth;
        let prev_deopt = self.inline_deopt_id;
        let prev_can_deopt = self.can_deopt_inline;
        self.inline_depth += 1;
        if prev_depth == 0 {
            self.inline_deopt_id = deopt;
            self.can_deopt_inline = true;
        }

        let mut base_known_shapes = FxHashMap::default();
        let mut base_known_ptrs = FxHashMap::default();
        if let Some(sh) = known_this_shape {
            base_known_shapes.insert(this_val, sh);
        }
        if let Some(&ptr) = env.known_ptrs.get(&this_val) {
            base_known_ptrs.insert(this_val, ptr);
        }
        // Propagate known shapes & object pointers for ALL arguments (e.g. `{ value, issues: [] }`
        // passed into `_zod.run`) so reads/writes inside the callee stay 100% guard-free & visible to PEA!
        // Also detect read-only unmodified formal parameters whose shape cannot mutate inside `callee_ch`,
        // so secondary blocks (`bi > 0`, e.g. cold error branches like `bb190`) keep `known_shapes`/`known_ptrs`
        // on their SSA `BlockParam`s too!
        let mut ro_param_shape: Vec<Option<(u32, Option<ValueId>)>> =
            vec![None; callee_ch.param_count as usize];
        for (p, &av) in arg_vals
            .iter()
            .enumerate()
            .take(callee_ch.param_count as usize)
        {
            if let Some(&sh) = env.known_shapes.get(&av) {
                base_known_shapes.insert(av, sh);
                let ptr_opt = env.known_ptrs.get(&av).copied();
                if let Some(ptr) = ptr_opt {
                    base_known_ptrs.insert(av, ptr);
                }
                // Soundness check: verify param register `p` (and EVERY `BcOp::Move` alias of it!)
                // is never overwritten, never mutated by SetProp/SetElem/ObjectSpread/DeleteProp,
                // never stored into another object/array/global/upvalue, and never passed into a call.
                // Also, if `av` is NOT a fresh unescaped `NewObjectLiteral` allocated in this function,
                // any arbitrary call/SetProp/SetElem inside `callee_ch` could mutate an external alias!
                let pr = p as u16;
                let mut aliases = RegSet256::default();
                aliases.insert(pr);
                loop {
                    let mut grown = false;
                    for &ci in &callee_ch.code {
                        if ci.op == BcOp::Move {
                            let si = ci.a as usize;
                            let di = ci.dst as usize;
                            if si < 256
                                && di < 256
                                && (aliases.0[si >> 6] & (1u64 << (si & 63))) != 0
                                && (aliases.0[di >> 6] & (1u64 << (di & 63))) == 0
                            {
                                aliases.insert(ci.dst);
                                grown = true;
                            }
                        }
                    }
                    if !grown {
                        break;
                    }
                }
                let is_alias = |r: u16| -> bool {
                    let i = r as usize;
                    i < 256 && (aliases.0[i >> 6] & (1u64 << (i & 63))) != 0
                };
                let is_fresh_lit = self.lit_shapes.contains_key(&av);
                let mut rbuf = Vec::with_capacity(6);
                let mut wbuf = Vec::with_capacity(2);
                let mut immutable_shape = true;
                for &ci in &callee_ch.code {
                    bc_reads_writes(ci, &mut rbuf, &mut wbuf);
                    if wbuf.contains(&pr) {
                        immutable_shape = false;
                        break;
                    }
                    let reads_alias = rbuf.iter().any(|&r| is_alias(r));
                    let mutates_or_escapes = match ci.op {
                        BcOp::SetProp
                        | BcOp::SetElem
                        | BcOp::DefineProp
                        | BcOp::DeleteProp
                        | BcOp::DeleteElem
                        | BcOp::ObjectSpread
                        | BcOp::ArraySpread
                        | BcOp::ArrayPush
                        | BcOp::NewObjectLiteral
                        | BcOp::NewArray
                        | BcOp::SetGlobal
                        | BcOp::DefineGlobal
                        | BcOp::SetUpvalue
                        | BcOp::Throw
                        | BcOp::Call
                        | BcOp::CallThis
                        | BcOp::CallSpread
                        | BcOp::Construct
                        | BcOp::ConstructSpread => {
                            reads_alias
                                || (!is_fresh_lit
                                    && matches!(
                                        ci.op,
                                        BcOp::Call
                                            | BcOp::CallThis
                                            | BcOp::CallSpread
                                            | BcOp::Construct
                                            | BcOp::ConstructSpread
                                            | BcOp::SetProp
                                            | BcOp::SetElem
                                    ))
                        }
                        _ => false,
                    };
                    if mutates_or_escapes {
                        immutable_shape = false;
                        break;
                    }
                }
                if immutable_shape {
                    // Pre-unbox `ObjPtr` at callee entry `iblocks[0]` (which dominates every block
                    // of the callee and precedes any side effect!) so even post-side-effect blocks
                    // like Zod's cold `bb190` lower `r.issues` to `LoadOwnInline(ptr, 24)`!
                    let ptr = ptr_opt
                        .unwrap_or_else(|| self.ensure_obj_ptr(iblocks[0], av, deopt, pc_u32, env));
                    base_known_ptrs.insert(av, ptr);
                    ro_param_shape[p] = Some((sh, Some(ptr)));
                }
            } else if let Some(&ptr) = env.known_ptrs.get(&av) {
                base_known_ptrs.insert(av, ptr);
            }
        }

        // Compute topological DAG order of `icfg` (guaranteed acyclic: callees with loops are
        // rejected above!) so per-path `can_deopt_inline` and shape-preservation propagate
        // accurately along edges without a side-effect early exit poisoning sibling paths!
        let mut reachable = vec![false; inb];
        let mut postorder = Vec::with_capacity(inb);
        if inb > 0 {
            let mut dfs_stk: Vec<(usize, usize)> = vec![(0, 0)];
            reachable[0] = true;
            while let Some((u, si)) = dfs_stk.pop() {
                if si < icfg.succs[u].len() {
                    dfs_stk.push((u, si + 1));
                    let s = icfg.succs[u][si];
                    if !reachable[s] {
                        reachable[s] = true;
                        dfs_stk.push((s, 0));
                    }
                } else {
                    postorder.push(u);
                }
            }
        }
        postorder.reverse();
        let entry_can_deopt = if prev_depth == 0 { true } else { prev_can_deopt };
        let mut can_deopt_in = vec![entry_can_deopt; inb];
        let mut keep_shapes_in = vec![true; inb];
        let mut proto_checked_in = vec![env.proto_epoch_checked; inb];
        let mut cont_can_deopt = entry_can_deopt;
        let mut cont_keep_shapes = true;

        for &bi in &postorder {
            let bb = iblocks[bi];
            self.can_deopt_inline = can_deopt_in[bi];
            let (mut blk_shapes, mut blk_ptrs) = if bi == 0 || keep_shapes_in[bi] {
                (base_known_shapes.clone(), base_known_ptrs.clone())
            } else {
                // Earlier block on a reaching path may have mutated shapes (e.g. `this.cached = 42`):
                // do NOT re-seed stale `this` / argument shapes, only keep `ro_param_shape` (proven
                // unaliased/unmutated) and already-validated `ObjPtr`s!
                (FxHashMap::default(), base_known_ptrs.clone())
            };
            let vregs = if bi == 0 {
                callee_entry_vregs.clone()
            } else {
                let mut v = vec![self.undef_val; callee_ch.max_regs as usize];
                for (pi, &vr) in icfg.live_in_vecs[bi].iter().enumerate() {
                    let pv = self.func.blocks[bb.idx()].params[pi];
                    v[vr as usize] = pv;
                    if let Some(Some((sh, ptr_opt))) = ro_param_shape.get(vr as usize).copied() {
                        blk_shapes.insert(pv, sh);
                        if let Some(ptr) = ptr_opt {
                            blk_ptrs.insert(pv, ptr);
                        }
                    }
                }
                v
            };
            let mut cenv = LowerEnv {
                vregs,
                this_val,
                known_shapes: blk_shapes,
                known_ptrs: blk_ptrs,
                known_const_atoms: FxHashMap::default(),
                known_dense_arrays: Vec::new(),
                proto_epoch_checked: proto_checked_in[bi],
                linked_get_prop: FxHashMap::default(),
            };
            let start = icfg.leaders[bi];
            let end = icfg.block_ends[bi];
            let shapes_before = cenv.known_shapes.len();
            self.lower_bc_range(
                callee_ch,
                callee_idx,
                &icfg.live_in_vecs,
                bi,
                start,
                end,
                bb,
                &mut cenv,
                Some((&icfg, &iblocks, cont_bb, inline_uvs)),
            )?;
            let blk_can_deopt_out = self.can_deopt_inline;
            let blk_keep_shapes_out = keep_shapes_in[bi]
                && (shapes_before == 0 || !cenv.known_shapes.is_empty())
                && (cenv.proto_epoch_checked || !proto_checked_in[bi]);
            let blk_proto_out = cenv.proto_epoch_checked;
            for &s in &icfg.succs[bi] {
                can_deopt_in[s] &= blk_can_deopt_out;
                keep_shapes_in[s] &= blk_keep_shapes_out;
                proto_checked_in[s] &= blk_proto_out;
            }
            let exits_to_cont = end > start
                && matches!(
                    callee_ch.code[end - 1].op,
                    BcOp::Return | BcOp::ReturnUndefined
                )
                || (end == callee_ch.code.len()
                    && (end == start || !bc_is_uncond_term(callee_ch.code[end - 1].op)));
            if exits_to_cont {
                cont_can_deopt &= blk_can_deopt_out;
                cont_keep_shapes &= blk_keep_shapes_out;
            }
        }

        let side_effected = !cont_can_deopt;
        self.inline_depth = prev_depth;
        self.inline_deopt_id = prev_deopt;
        self.can_deopt_inline = prev_can_deopt && !side_effected;
        if side_effected || !cont_keep_shapes {
            Self::invalidate_env_after_arbitrary_js(env);
        }
        // If every reachable return edge into `cont_bb` returns a value with the exact same
        // known read-only shape & ObjPtr (e.g. Zod's `return payload;` — ignoring any unreachable
        // trailing `BcOp::ReturnUndefined` emitted by the bytecode compiler!), propagate its
        // shape & ObjPtr onto `ret_param` and `vreg_lit_shapes[ins.dst]` so post-call cold blocks
        // (`bb51`/`bb52`) lower `r.issues` straight to `LoadOwnInline`!
        let mut ret_known: Option<(u32, ValueId)> = None;
        let mut all_ret_same_ro = true;
        let mut saw_ret = false;
        let mut ro_val_map: FxHashMap<ValueId, (u32, ValueId)> = FxHashMap::default();
        for (p, &av) in arg_vals
            .iter()
            .enumerate()
            .take(callee_ch.param_count as usize)
        {
            if let Some((sh, Some(ptr))) = ro_param_shape[p] {
                ro_val_map.insert(av, (sh, ptr));
            }
        }
        for (bi, &ibb) in iblocks.iter().enumerate() {
            if bi > 0 {
                for (pi, &vr) in icfg.live_in_vecs[bi].iter().enumerate() {
                    if let Some(Some((sh, Some(ptr)))) = ro_param_shape.get(vr as usize).copied() {
                        ro_val_map.insert(self.func.blocks[ibb.idx()].params[pi], (sh, ptr));
                    }
                }
            }
        }
        // Only inspect blocks reachable from callee entry `bi = 0` (ignores unreachable trailing
        // `BcOp::ReturnUndefined` emitted by the bytecode compiler!).
        let mut reachable = vec![false; inb];
        if inb > 0 {
            let mut stk = vec![0usize];
            reachable[0] = true;
            while let Some(u) = stk.pop() {
                for &s in &icfg.succs[u] {
                    if !reachable[s] {
                        reachable[s] = true;
                        stk.push(s);
                    }
                }
            }
        }
        for (bi, &ibb) in iblocks.iter().enumerate() {
            if !reachable[bi] {
                continue;
            }
            if let Some(&last_iid) = self.func.blocks[ibb.idx()].insts.last() {
                if let Op::Jump { target, args } = self.func.insts[last_iid.idx()].op {
                    if target == cont_bb && args.len == 1 {
                        saw_ret = true;
                        let rv = self.func.value_list(args)[0];
                        if let Some(&pair) = ro_val_map.get(&rv) {
                            match ret_known {
                                None => ret_known = Some(pair),
                                Some(prev) if prev == pair => {}
                                Some(_) => {
                                    all_ret_same_ro = false;
                                    break;
                                }
                            }
                        } else {
                            all_ret_same_ro = false;
                            break;
                        }
                    }
                }
            }
        }
        if saw_ret && all_ret_same_ro {
            if let Some((sh, ptr)) = ret_known {
                self.lit_shapes.insert(ret_param, sh);
                env.known_shapes.insert(ret_param, sh);
                env.known_ptrs.insert(ret_param, ptr);
                if self.inline_depth == 0 {
                    self.vreg_lit_shapes.insert(ins.dst, sh);
                }
            }
        }

        Ok(Some((cont_bb, ret_param)))
    }
}

/// Returns `true` if virtual register `reg` (or any `BcOp::Move` copy of it, as emitted before
/// `CallThis` method calls like `s.startsWith("$")` or `s.charCodeAt(i)`) is used in `ch` with a
/// String-only method, preventing `BcOp::GetLength` and `BcOp::GetElem` from wrongly speculating
/// `GuardObjPtr + GuardDenseArray` on String values (e.g. Convex's `validateObjectField(k)`).
fn vreg_used_as_string(vm: &Vm, ch: &kodra_bytecode::Chunk, reg: u16) -> bool {
    let mut aliases = [false; 256];
    if (reg as usize) < aliases.len() {
        aliases[reg as usize] = true;
    }
    for i in &ch.code {
        match i.op {
            BcOp::Move => {
                let src = i.a as usize;
                let dst = i.dst as usize;
                if src < aliases.len() && dst < aliases.len() {
                    aliases[dst] = aliases[src];
                }
            }
            BcOp::GetProp => {
                let obj = i.a as usize;
                if obj < aliases.len()
                    && aliases[obj]
                    && ch.prop_ics.get(i.b as usize).is_some_and(|ic| {
                        matches!(
                            vm.interner.resolve(ic.atom),
                            "charCodeAt"
                                | "codePointAt"
                                | "charAt"
                                | "startsWith"
                                | "endsWith"
                                | "substring"
                                | "substr"
                                | "trim"
                                | "trimStart"
                                | "trimEnd"
                                | "toLowerCase"
                                | "toUpperCase"
                                | "normalize"
                                | "split"
                                | "replace"
                                | "replaceAll"
                                | "match"
                                | "matchAll"
                                | "search"
                                | "padStart"
                                | "padEnd"
                                | "repeat"
                                | "localeCompare"
                        )
                    })
                {
                    return true;
                }
                let dst = i.dst as usize;
                if dst < aliases.len() && dst != reg as usize {
                    aliases[dst] = false;
                }
            }
            _ => {
                let dst = i.dst as usize;
                if dst < aliases.len() && dst != reg as usize && !matches!(
                    i.op,
                    BcOp::Jump
                        | BcOp::JumpIfFalse
                        | BcOp::JumpIfTrue
                        | BcOp::JumpIfNullish
                        | BcOp::JumpIfNotNullish
                        | BcOp::LtJumpFalse
                        | BcOp::LteJumpFalse
                        | BcOp::GtJumpFalse
                        | BcOp::GteJumpFalse
                        | BcOp::StrictEqJumpFalse
                        | BcOp::StrictNeqJumpFalse
                        | BcOp::Return
                        | BcOp::ReturnUndefined
                        | BcOp::Throw
                        | BcOp::SetProp
                        | BcOp::SetElem
                        | BcOp::SetGlobal
                        | BcOp::SetUpvalue
                ) {
                    aliases[dst] = false;
                }
            }
        }
    }
    false
}

/// Silence unused helper warning if `PicEntry` / `PropIc` are inspected externally.
#[allow(dead_code)]
fn _touch_types(_: Option<PicEntry>, _: Option<PropIc>) {}

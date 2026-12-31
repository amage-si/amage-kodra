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
    BlockId, DeoptId, DeoptState, FloatCc, IntCc, NumPred, Op, Repr, ShapeCase, TurboFunc,
    TypeofTag, ValueId, ValueRange, ValueType,
};
use kodra_ast::Atom;
use kodra_bytecode::{Chunk, Constant, Instr, Op as BcOp, PicEntry, PropIc};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{ObjKind, Value, Vm, FLAG_GC_FREE, FLAG_IS_PROTO, INLINE_SLOTS};
use rustc_hash::{FxHashMap, FxHashSet};

/// Maximum bytecode virtual registers supported by the Tier-3 builder.
pub const MAX_TURBO_REGS: usize = 256;

/// Maximum bytecode instruction count of a root function eligible for Tier-3.
pub const MAX_TURBO_ROOT_OPS: usize = 1200;

/// Maximum inlining nesting depth.
pub const MAX_TURBO_INLINE_DEPTH: usize = 5;

/// Maximum bytecode ops in a single inlined callee.
pub const MAX_TURBO_INLINE_CALLEE_OPS: usize = 180;

/// Maximum bytecode ops in a single `Source 0` exact-closure-identity inlined callee
/// (e.g. schema element validators called inside array loops!).
pub const MAX_TURBO_INLINE_EXACT_CALLEE_OPS: usize = 400;

/// Maximum total inlined bytecode ops per root function.
pub const MAX_TURBO_INLINE_BUDGET: usize = 5000;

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

/// Extract bytecode registers read and written by one bytecode instruction, including implicit
/// local-variable captures of `BcOp::CreateClosure` so FrontierCut deopt snapshots preserve every
/// local variable captured by a cold closure!
fn bc_reads_writes_vm(vm: &Vm, ch: &Chunk, ins: Instr, reads: &mut Vec<u16>, writes: &mut Vec<u16>) {
    bc_reads_writes(ins, reads, writes);
    if ins.op == BcOp::CreateClosure {
        let target = ch.resolve_closure_chunk(ins.get_u32()) as usize;
        if let Some(tch) = vm.program.chunks.get(target) {
            for u in &tch.upvalues {
                if u.is_local {
                    reads.push(u.index);
                }
            }
        }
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

/// Cold opcodes (`PushHandler`/`PopHandler`/`EndFinally`, `IterInit`/`IterNext`/`IterClose`,
/// `DeleteProp`/`DeleteElem`, and class-field `DefineProp` with `flags != 0`) that can be
/// frontier-cut when confined to non-entry, non-loop-header blocks.
#[inline]
fn is_cold_cut_instr(ins: Instr) -> bool {
    matches!(
        ins.op,
        BcOp::PushHandler
            | BcOp::PopHandler
            | BcOp::EndFinally
            | BcOp::IterInit
            | BcOp::IterNext
            | BcOp::IterClose
            | BcOp::DeleteProp
            | BcOp::DeleteElem
    ) || (ins.op == BcOp::DefineProp && ins.flags != 0)
}

/// Hard-reject bytecode ops that alter generator scope or are unsupported in loops.
/// Note: `CloseUpvalues` is a 100% sound no-op whenever no reachable non-cut block executes a
/// local-capturing `CreateClosure` (enforced by `compute_handler_frontier_cuts`!).
fn is_hard_unsupported_op(op: BcOp) -> bool {
    matches!(
        op,
        BcOp::PushHandler
            | BcOp::PopHandler
            | BcOp::EndFinally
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
    )
}

/// Returns `true` iff `ins` is a `BcOp::CreateClosure` whose target captures local variables
/// (or parent upvalues inside an inlined upvalue callee) and therefore cannot run inline in Tier-3.
fn is_unsupported_local_closure(vm: &Vm, ch: &Chunk, callee_has_uvs: bool, ins: Instr) -> bool {
    if ins.op != BcOp::CreateClosure {
        return false;
    }
    let target = ch.resolve_closure_chunk(ins.get_u32()) as usize;
    !vm.program.chunks.get(target).is_some_and(|tch| {
        if callee_has_uvs {
            tch.upvalues.is_empty()
        } else {
            tch.upvalues.iter().all(|u| !u.is_local)
        }
    })
}

/// Returns `true` iff EVERY instruction in `ch` is strictly read-only (no heap writes, no calls,
/// no allocations, no throws, no handlers), so deopting on a `GcSafepoint` backedge is idempotent.
fn is_pure_readonly_chunk(ch: &Chunk) -> bool {
    ch.code.iter().all(|ins| {
        matches!(
            ins.op,
            BcOp::Move
                | BcOp::LoadUndefined
                | BcOp::LoadNull
                | BcOp::LoadBool
                | BcOp::LoadInt
                | BcOp::LoadConst
                | BcOp::LoadThis
                | BcOp::GetGlobal
                | BcOp::GetUpvalue
                | BcOp::CloseUpvalues
                | BcOp::Add
                | BcOp::AddIntImm
                | BcOp::Sub
                | BcOp::Mul
                | BcOp::Div
                | BcOp::Mod
                | BcOp::Neg
                | BcOp::Inc
                | BcOp::Dec
                | BcOp::BitAnd
                | BcOp::BitOr
                | BcOp::BitXor
                | BcOp::Shl
                | BcOp::Shr
                | BcOp::Ushr
                | BcOp::BitNot
                | BcOp::Not
                | BcOp::Typeof
                | BcOp::TypeofGlobal
                | BcOp::Eq
                | BcOp::Neq
                | BcOp::StrictEq
                | BcOp::StrictNeq
                | BcOp::Lt
                | BcOp::Lte
                | BcOp::Gt
                | BcOp::Gte
                | BcOp::In
                | BcOp::GetProp
                | BcOp::GetElem
                | BcOp::GetLength
                | BcOp::CallThis
                | BcOp::Jump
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
        )
    })
}

/// Find a live closure's upvalue IDs for `chunk_idx` (O(1) via `vm.jit_closure_obj`, with bounded
/// scan fallback for offline unit tests). Every downstream use is dynamically guarded by
/// `GuardExactBits`, so this is 100% sound even when multiple closures share `chunk_idx`.
fn find_live_closure_uvs(vm: &Vm, chunk_idx: usize) -> Option<Vec<u32>> {
    if vm.is_request_chunk(chunk_idx) {
        return None;
    }
    let ch = vm.program.chunks.get(chunk_idx)?;
    if ch.upvalues.is_empty() {
        return None;
    }
    let check_oid = |oid: u32| -> Option<Vec<u32>> {
        let obj = vm.heap.objects.get(oid as usize)?;
        if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::Closure {
            return None;
        }
        let cl = vm.heap.closures.get(obj.extra as usize)?;
        if cl.chunk_idx == chunk_idx as u32 && cl.upvalues.len() == ch.upvalues.len() {
            Some(cl.upvalues.clone())
        } else {
            None
        }
    };
    if vm.jit_closure_obj != INVALID_OBJ {
        if let Some(uvs) = check_oid(vm.jit_closure_obj) {
            return Some(uvs);
        }
    }
    if vm.heap.objects.len() <= 65_536 {
        for (_oid, obj) in vm.heap.objects.iter().enumerate() {
            if (obj.flags & FLAG_GC_FREE) == 0 && obj.kind == ObjKind::Closure {
                if let Some(cl) = vm.heap.closures.get(obj.extra as usize) {
                    if cl.chunk_idx == chunk_idx as u32 && cl.upvalues.len() == ch.upvalues.len() {
                        return Some(cl.upvalues.clone());
                    }
                }
            }
        }
    }
    None
}

/// Patch jump target on a single bytecode instruction (handles both `imm_u32` and fused `b` jumps).
#[inline]
fn bc_set_jump_target(ins: &mut Instr, target: usize) -> bool {
    match ins.op {
        BcOp::Jump
        | BcOp::JumpIfFalse
        | BcOp::JumpIfTrue
        | BcOp::JumpIfNullish
        | BcOp::JumpIfNotNullish => {
            ins.set_u32(target as u32);
            true
        }
        BcOp::LtJumpFalse
        | BcOp::LteJumpFalse
        | BcOp::GtJumpFalse
        | BcOp::GteJumpFalse
        | BcOp::StrictEqJumpFalse
        | BcOp::StrictNeqJumpFalse => {
            if target > u16::MAX as usize {
                return false;
            }
            ins.b = target as u16;
            true
        }
        _ => true,
    }
}

/// Unroll a single sync `for (let x of arr)` loop over a compile-time constant dense array
/// (`arr_len <= 4`, unmodified `Array.prototype[Symbol.iterator]`) into a straight-line acyclic
/// `Chunk` using `LoadInt(k) + GetElem(arr, k)`. Returns `None` if `ch` does not match cleanly.
fn try_unroll_const_for_of(ch: &Chunk, arr_param: usize, arr_len: usize) -> Option<Chunk> {
    if arr_len > 4 || (ch.max_regs as usize) + 1 > MAX_TURBO_REGS {
        return None;
    }
    let code = &ch.code;
    let n = code.len();
    // 1. Locate the unique sync `IterInit(flags=0, iter_reg, iterable_reg)`.
    let mut init_pc = None;
    for (pc, &ins) in code.iter().enumerate() {
        if ins.op == BcOp::IterInit {
            if init_pc.is_some() || ins.flags != 0 {
                return None;
            }
            init_pc = Some(pc);
        }
    }
    let init_pc = init_pc?;
    let init_ins = code[init_pc];
    let iter_reg = init_ins.dst;
    let iterable_reg = init_ins.a;

    // Verify `iterable_reg` aliases `arr_param` at `init_pc` and `arr_param` is never written
    // anywhere in `ch` (note: `iterable_reg` may be a compiler temp reused after the loop, so
    // unrolled `GetElem` reads directly from `arr_param`!).
    let mut cur_alias = arr_param as u16;
    let mut rbuf = Vec::with_capacity(6);
    let mut wbuf = Vec::with_capacity(2);
    for (pc, &ins) in code.iter().enumerate() {
        bc_reads_writes(ins, &mut rbuf, &mut wbuf);
        if pc < init_pc {
            if ins.op == BcOp::Move && ins.a == cur_alias && ins.dst == iterable_reg {
                cur_alias = iterable_reg;
            } else if wbuf.contains(&cur_alias) || wbuf.contains(&(arr_param as u16)) {
                return None;
            }
        } else if wbuf.contains(&(arr_param as u16)) {
            return None;
        }
    }
    if cur_alias != iterable_reg {
        return None;
    }

    // 2. Match `IterInit; LoadBool(false, done_reg); loop_pc: IterNext(val, iter, done); JumpIfTrue(done, exit_pc)`.
    if init_pc + 3 >= n {
        return None;
    }
    let done_ins = code[init_pc + 1];
    if done_ins.op != BcOp::LoadBool || done_ins.flags > 1 {
        return None;
    }
    let done_reg = done_ins.dst;
    let loop_pc = init_pc + 2;
    let next_ins = code[loop_pc];
    if next_ins.op != BcOp::IterNext
        || next_ins.flags != 0
        || next_ins.a != iter_reg
        || next_ins.b != done_reg
    {
        return None;
    }
    let val_reg = next_ins.dst;
    let exit_jmp = code[loop_pc + 1];
    if exit_jmp.op != BcOp::JumpIfTrue || exit_jmp.dst != done_reg {
        return None;
    }
    let exit_pc = exit_jmp.get_u32() as usize;
    if exit_pc <= loop_pc + 2 || exit_pc > n {
        return None;
    }
    let break_close_pc = exit_pc - 1;
    let close_ins = code[break_close_pc];
    if close_ins.op != BcOp::IterClose || close_ins.flags != 0 || close_ins.a != iter_reg {
        return None;
    }
    if break_close_pc <= loop_pc + 2 {
        return None;
    }
    let backedge_pc = break_close_pc - 1;
    if code[backedge_pc].op != BcOp::Jump || code[backedge_pc].get_u32() as usize != loop_pc {
        return None;
    }

    // 3. Verify no other iterator ops, no external jumps into loop interior, and no other backedges.
    let body_start = loop_pc + 2;
    for (pc, &ins) in code.iter().enumerate() {
        match ins.op {
            BcOp::IterInit if pc != init_pc => return None,
            BcOp::IterNext if pc != loop_pc => return None,
            BcOp::IterClose if ins.a != iter_reg || ins.flags != 0 => return None,
            _ => {}
        }
        if let Some(tgt) = bc_jump_target(ins) {
            if pc < loop_pc {
                if tgt > loop_pc && tgt < exit_pc {
                    return None;
                }
                if tgt <= pc {
                    return None;
                }
            } else if pc >= body_start && pc < backedge_pc {
                if tgt == loop_pc {
                    // `continue`: allowed!
                } else if tgt == break_close_pc || tgt == exit_pc {
                    // `break`: allowed!
                } else if tgt >= body_start && tgt < backedge_pc {
                    if tgt <= pc {
                        // Nested inner loop backedge: reject!
                        return None;
                    }
                } else if tgt >= exit_pc {
                    // Jump past loop: allowed!
                } else {
                    return None;
                }
            } else if pc >= exit_pc {
                if tgt < exit_pc || tgt <= pc {
                    return None;
                }
            }
        }
    }

    // 4. Emit unrolled bytecode with `idx_tmp_reg = ch.max_regs`.
    let idx_tmp_reg = ch.max_regs;
    let mut new_code: Vec<Instr> = Vec::with_capacity(n + arr_len * (backedge_pc - body_start + 2));
    // Track `(new_pc, orig_pc, copy_idx)` for jump patching (`copy_idx == usize::MAX` for prefix/suffix).
    let mut emitted_src: Vec<(usize, Option<usize>)> = Vec::new();
    let mut prefix_map = vec![0usize; n + 1];

    for pc in 0..init_pc {
        prefix_map[pc] = new_code.len();
        new_code.push(code[pc]);
        emitted_src.push((pc, None));
    }
    prefix_map[init_pc] = new_code.len();
    prefix_map[init_pc + 1] = new_code.len();
    prefix_map[loop_pc] = new_code.len();

    let mut iter_start_pcs = Vec::with_capacity(arr_len);
    let mut body_maps: Vec<Vec<usize>> = Vec::with_capacity(arr_len);

    for k in 0..arr_len {
        let start_new = new_code.len();
        iter_start_pcs.push(start_new);
        new_code.push(Instr::imm_i32(BcOp::LoadInt, idx_tmp_reg, k as i32));
        emitted_src.push((usize::MAX, Some(k)));
        new_code.push(Instr::new(BcOp::GetElem, val_reg, arr_param as u16, idx_tmp_reg));
        emitted_src.push((usize::MAX, Some(k)));

        let mut bmap = vec![0usize; backedge_pc - body_start + 1];
        for pc in body_start..backedge_pc {
            bmap[pc - body_start] = new_code.len();
            let ins = code[pc];
            if ins.op == BcOp::IterClose && ins.a == iter_reg {
                // Dense array iterator has no `.return()`: IterClose is a spec no-op!
                continue;
            }
            new_code.push(ins);
            emitted_src.push((pc, Some(k)));
        }
        bmap[backedge_pc - body_start] = new_code.len();
        body_maps.push(bmap);
    }

    let exit_new_pc = new_code.len();
    let mut suffix_map = vec![exit_new_pc; n + 1];
    for pc in exit_pc..n {
        suffix_map[pc] = new_code.len();
        new_code.push(code[pc]);
        emitted_src.push((pc, None));
    }
    suffix_map[n] = new_code.len();

    // 5. Patch all jump targets.
    for (new_pc, &(orig_pc, copy_opt)) in emitted_src.iter().enumerate() {
        if orig_pc == usize::MAX {
            continue;
        }
        let Some(old_tgt) = bc_jump_target(new_code[new_pc]) else {
            continue;
        };
        let new_tgt = match copy_opt {
            None => {
                if old_tgt < loop_pc {
                    prefix_map[old_tgt]
                } else if old_tgt == loop_pc {
                    iter_start_pcs.first().copied().unwrap_or(exit_new_pc)
                } else if old_tgt >= exit_pc {
                    suffix_map[old_tgt]
                } else {
                    return None;
                }
            }
            Some(k) => {
                if old_tgt == loop_pc || old_tgt == backedge_pc {
                    if k + 1 < arr_len {
                        iter_start_pcs[k + 1]
                    } else {
                        exit_new_pc
                    }
                } else if old_tgt == break_close_pc || old_tgt == exit_pc {
                    exit_new_pc
                } else if old_tgt >= body_start && old_tgt < backedge_pc {
                    body_maps[k][old_tgt - body_start]
                } else if old_tgt >= exit_pc {
                    suffix_map[old_tgt]
                } else {
                    return None;
                }
            }
        };
        if !bc_set_jump_target(&mut new_code[new_pc], new_tgt) {
            return None;
        }
    }

    let mut out = ch.clone();
    let shared = std::sync::Arc::make_mut(&mut out.shared);
    shared.code = new_code.into_boxed_slice();
    shared.max_regs = ch.max_regs + 1;
    Some(out)
}

/// Compute cold non-entry `PushHandler` and unsupported local-capturing `CreateClosure`
/// frontier-cut blocks (`cut_bb[bi] == true`) and reachable blocks (`reachable[bi] == true`).
///
/// Returns `Some((cut_bb, reachable, any_cut))` iff:
/// 1. Entry block `bi == 0` contains NO `PushHandler`/`PopHandler`/`EndFinally` or local-closure.
/// 2. Every block containing `PushHandler` or unsupported local-capturing `CreateClosure` is
///    non-entry and NOT a loop header (`!is_loop_header[bi]`), so it can be cut straight to
///    `Op::Deopt` (leaving zero open upvalues so `CloseUpvalues` is a 100% sound no-op!).
/// 3. No block reachable from `bi == 0` without traversing a cut block contains `PopHandler` or
///    `EndFinally`.
fn compute_handler_frontier_cuts(
    vm: &Vm,
    ch: &Chunk,
    cfg: &BcCfg,
    callee_has_uvs: bool,
) -> Option<(Vec<bool>, Vec<bool>, bool)> {
    let nb = cfg.leaders.len();
    let mut cut_bb = vec![false; nb];
    let mut has_pop_or_end = vec![false; nb];
    let mut any_cut = false;

    for bi in 0..nb {
        for pc in cfg.leaders[bi]..cfg.block_ends[bi] {
            let ins = ch.code[pc];
            match ins.op {
                BcOp::PushHandler => {
                    any_cut = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                BcOp::PopHandler | BcOp::EndFinally | BcOp::IterNext | BcOp::IterClose => {
                    any_cut = true;
                    if bi == 0 {
                        return None;
                    }
                    has_pop_or_end[bi] = true;
                }
                BcOp::IterInit => {
                    any_cut = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                BcOp::CreateClosure if is_unsupported_local_closure(vm, ch, callee_has_uvs, ins) => {
                    any_cut = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                BcOp::DeleteProp | BcOp::DeleteElem => {
                    any_cut = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                BcOp::DefineProp if ins.flags != 0 => {
                    any_cut = true;
                    if bi == 0 || cfg.is_loop_header[bi] {
                        return None;
                    }
                    cut_bb[bi] = true;
                }
                _ => {}
            }
        }
    }
    if !any_cut {
        return Some((cut_bb, vec![true; nb], false));
    }

    // Forward BFS from entry block `bi == 0`, treating cut blocks as sinks.
    // Require at least one reachable non-cut block to terminate normally (`Return` /
    // `ReturnUndefined`) so chunks where a `FrontierCut` post-dominates entry (100% deopt!)
    // are immediately rejected instead of compiling dead native code.
    let mut reachable = vec![false; nb];
    let mut work = Vec::with_capacity(nb);
    let mut has_normal_return = false;
    reachable[0] = true;
    work.push(0usize);
    while let Some(u) = work.pop() {
        if cut_bb[u] {
            continue;
        }
        if has_pop_or_end[u] {
            return None;
        }
        if cfg.block_ends[u] > cfg.leaders[u] {
            let last_op = ch.code[cfg.block_ends[u] - 1].op;
            if matches!(last_op, BcOp::Return | BcOp::ReturnUndefined) {
                has_normal_return = true;
            }
        }
        for &v in &cfg.succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                work.push(v);
            }
        }
    }
    if !has_normal_return {
        return None;
    }
    Some((cut_bb, reachable, true))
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
    let mut has_cut_op = false;
    // Check unsupported ops (note: `Op::Throw` and cold non-entry `PushHandler`/`PopHandler` or
    // local-capturing `CreateClosure` blocks are supported via cold FrontierCut deopt on first compile!).
    for &ins in &ch.code {
        if is_cold_cut_instr(ins) {
            if is_recompile {
                return Err("unsupported_op");
            }
            has_cut_op = true;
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
        // `CreateClosure` supports 0-upvalue & parent-upvalue closures inline, and cold non-entry
        // local-capturing closures via FrontierCut on first compile!
        if is_unsupported_local_closure(vm, ch, false, ins) {
            if is_recompile {
                return Err("unsupported_local_closure");
            }
            has_cut_op = true;
            continue;
        }
        if ins.op == BcOp::ConcatStr && ins.b > 32 {
            return Err("concat_too_large");
        }
    }
    if has_cut_op {
        let cfg = analyze_bc_cfg(vm, ch);
        if compute_handler_frontier_cuts(vm, ch, &cfg, false).is_none() {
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

fn analyze_bc_cfg(vm: &Vm, ch: &Chunk) -> BcCfg {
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
            bc_reads_writes_vm(vm, ch, ch.code[pc], &mut rbuf, &mut wbuf);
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
fn live_before_pc(vm: &Vm, ch: &Chunk, cfg: &BcCfg, bc_bb: usize, target_pc: usize) -> Vec<u16> {
    let mut live = cfg.live_out[bc_bb];
    let mut rbuf = Vec::with_capacity(8);
    let mut wbuf = Vec::with_capacity(4);
    for pc in (target_pc..cfg.block_ends[bc_bb]).rev() {
        bc_reads_writes_vm(vm, ch, ch.code[pc], &mut rbuf, &mut wbuf);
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
    /// Proven primitive JS strings (`TAG_STR`) guarded along this path.
    known_strs: FxHashSet<ValueId>,
    /// Proven JS numbers (`typeof v === "number"`) along this path.
    known_numbers: FxHashSet<ValueId>,
    /// Proven primitive JS BigInts (`typeof v === "bigint"`) along this path.
    known_bigints: FxHashSet<ValueId>,
    /// Own inline slots `(obj_oid, byte_off)` proven `typeof obj.prop === "bigint"` along this path.
    known_bigint_own_inline: Vec<(u32, i32)>,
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
    /// `true` iff currently lowering a small pure read-only loop helper (`has_callee_loop`).
    in_readonly_loop_inline: bool,
    /// `true` iff any enclosing inline frame requires rollback safety (`any_cut` / `has_callee_loop`
    /// / unrolled `for..of`), so cold never-executed `ic.state == 0` property accesses emit a cold
    /// `Deopt` FrontierCut instead of poisoning `can_deopt_inline` with `GetPropGeneric`.
    inline_needs_rollback: bool,
    /// Fresh unescaped local `NewEmptyArray`/`NewArray` values created after `pre_alloc_ckpt`
    /// before entering the top-level inlined call (for rollback-safe `Array.prototype.push`!).
    inline_ckpt_fresh_arrays: Vec<ValueId>,
    /// `true` iff every element pushed onto any `inline_ckpt_fresh_arrays` array since
    /// `pre_alloc_ckpt` was itself a fresh local object (allows rollback-safe element-prop writers!).
    inline_ckpt_arrays_only_fresh_elems: bool,
    /// `CallJs` instructions dynamically guarded by `GuardExactBits` to a JS chunk statically
    /// proven by `chunk_cannot_mutate_array_elems` never to mutate any dense array's length/elements.
    array_safe_calls: rustc_hash::FxHashSet<crate::ir::InstId>,
    /// `GetElemGeneric` instructions proven getter-free and guarded by
    /// `GuardExactBits + GuardShape + GuardProtoEpoch` (`pure_const_plain_str_get`).
    pure_elem_gets: rustc_hash::FxHashSet<crate::ir::InstId>,
    /// Current polymorphic shape split nesting depth (`0` = unsplit).
    split_depth: usize,
    /// `true` if this root chunk has already deopted once in Tier-3 (uses zero-deopt `TurboPropIc`
    /// instead of fragile speculative guards on recompile so hot chunks never retire!).
    is_recompile: bool,
    /// Specific bytecode PCs recorded by `TurboDeoptLog` for this chunk (empty => fallback to
    /// coarse `is_recompile`). Enables surgical per-PC bailout without disabling speculation across
    /// unrelated hot PCs in the same function!
    deopt_pcs: &'a [u32],
    /// Maps SSA `ValueId` produced by `Op::GetPropGeneric` -> `(atom, ic_idx)` (used ONLY for
    /// zero-deopt `CallFastNative` and guarded `Math.*` intrinsics — NEVER for `Source 1` method
    /// inlining which requires a proven prototype/shape lookup!).
    unproven_get_prop: FxHashMap<ValueId, (Atom, u16)>,
    /// Maps SSA `ValueId` produced by any proven `GetProp` -> `(atom, ic_idx)` across basic-block
    /// boundaries (e.g. `arr.push({ ...(cond ? a : b) })` where a ternary splits `GetProp` & `CallThis`).
    ssa_get_prop_hint: FxHashMap<ValueId, (Atom, u16)>,
    /// Live closure upvalue IDs observed for `root_chunk_idx` (speculative hint only — every
    /// downstream closure/array specialization emits a runtime `GuardExactBits`!).
    root_closure_uvs: Option<Vec<u32>>,
    /// Compile-time speculative heap-object identity hints (`ssa_val -> live obj_id`). NEVER
    /// trusted without emitting a runtime `GuardExactBits` (for calls / `for..of` unrolling) or
    /// `GuardShape` (for property access).
    known_const_objs: FxHashMap<ValueId, u32>,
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
    /// Fresh unescaped plain `{}` objects (`Op::NewObject`) across SSA blocks (persists across
    /// internal diamond branches like `...n ? { received: n } : {}` until the object escapes!).
    fresh_plain_objs: FxHashSet<ValueId>,
    /// True once any `Op::NewObject` has been emitted in this compilation (allows `SetPropGeneric`
    /// on a `BlockParam` that later simplifies to `NewObject` to keep `fresh_plain = 1`).
    seen_new_object: bool,
    /// Values proven `typeof v === "bigint"` on entry to single-predecessor blocks.
    block_known_bigints: FxHashMap<BlockId, Vec<ValueId>>,
    /// Values proven `typeof v === "number"` on entry to single-predecessor blocks.
    block_known_numbers: FxHashMap<BlockId, Vec<ValueId>>,
    /// Values proven `typeof v === "string"` on entry to single-predecessor blocks.
    block_known_strs: FxHashMap<BlockId, Vec<ValueId>>,
    /// Own inline slots `(obj_oid, byte_off)` proven `typeof obj.prop === "bigint"` on block entry.
    block_known_bigint_props: FxHashMap<BlockId, Vec<(u32, i32)>>,
    /// Heap roots embedded as `ConstTagged` (tracked for watermark eviction & GC safety).
    pub embedded_roots: Vec<Value>,
}

impl<'a> SsaBuilder<'a> {
    /// Build a complete verified CFG-SSA [`TurboFunc`] from `vm.program.chunks[chunk_idx]`.
    pub fn build(vm: &'a Vm, chunk_idx: usize) -> Result<(TurboFunc, Vec<Value>), &'static str> {
        Self::build_with_deopt_pcs(vm, chunk_idx, &[])
    }

    /// Build a complete verified CFG-SSA [`TurboFunc`] with surgical per-PC deopt history.
    pub fn build_with_deopt_pcs(
        vm: &'a Vm,
        chunk_idx: usize,
        deopt_pcs: &'a [u32],
    ) -> Result<(TurboFunc, Vec<Value>), &'static str> {
        is_chunk_eligible(vm, chunk_idx)?;
        let ch = &vm.program.chunks[chunk_idx];
        let root_cfg = analyze_bc_cfg(vm, ch);
        let mut func = TurboFunc::new(chunk_idx, ch.param_count, ch.max_regs);
        func.orig_array_push_oid = vm.orig_array_push_oid;
        func.array_or_obj_proto_has_accessor = vm.array_or_obj_proto_has_accessor;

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
        let root_closure_uvs = find_live_closure_uvs(vm, chunk_idx);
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
            in_readonly_loop_inline: false,
            inline_needs_rollback: false,
            inline_ckpt_fresh_arrays: Vec::new(),
            inline_ckpt_arrays_only_fresh_elems: true,
            array_safe_calls: rustc_hash::FxHashSet::default(),
            pure_elem_gets: rustc_hash::FxHashSet::default(),
            split_depth: 0,
            is_recompile,
            deopt_pcs,
            unproven_get_prop: FxHashMap::default(),
            ssa_get_prop_hint: FxHashMap::default(),
            root_closure_uvs,
            known_const_objs: FxHashMap::default(),
            undef_val,
            lit_shapes: FxHashMap::default(),
            vreg_lit_shapes: FxHashMap::default(),
            last_known_shape: FxHashMap::default(),
            fresh_plain_objs: FxHashSet::default(),
            seen_new_object: false,
            block_known_bigints: FxHashMap::default(),
            block_known_numbers: FxHashMap::default(),
            block_known_strs: FxHashMap::default(),
            block_known_bigint_props: FxHashMap::default(),
            embedded_roots: Vec::new(),
        };

        // Lower every reachable bytecode block.
        let (handler_cut_bb, handler_reachable, _) =
            compute_handler_frontier_cuts(vm, ch, &b.root_cfg, false).ok_or("unsupported_op")?;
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
                known_strs: b
                    .block_known_strs
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_numbers: b
                    .block_known_numbers
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_bigints: b
                    .block_known_bigints
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_bigint_own_inline: b
                    .block_known_bigint_props
                    .get(&bb)
                    .cloned()
                    .unwrap_or_default(),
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
            // Cut straight to a single cold `Op::Deopt { resume_pc: start }` unless `start` deopted!
            if !b.pc_deopted(start)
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

    /// Returns `true` iff speculative optimization at `pc` should be suppressed due to prior deopt.
    /// When `deopt_pcs` is populated (from `TurboDeoptLog`), ONLY the specific root PCs that actually
    /// deopted are suppressed (when inside an inlined callee, checks the root call-site `resume_pc`).
    #[inline]
    fn pc_deopted(&self, pc: usize) -> bool {
        if !self.is_recompile {
            return false;
        }
        if self.deopt_pcs.is_empty() {
            return true;
        }
        let check_pc = if self.inline_depth > 0 && self.inline_deopt_id.is_some() {
            self.func.deopts[self.inline_deopt_id.idx()].resume_pc
        } else {
            pc as u32
        };
        self.deopt_pcs.contains(&check_pc)
    }

    /// Return the live `ShapeId` of `obj_val`'s hinted constant heap object (if valid & non-Proxy).
    #[inline]
    fn const_obj_shape(&self, obj_val: ValueId) -> Option<u32> {
        let &oid = self.known_const_objs.get(&obj_val)?;
        let obj = self.vm.heap.objects.get(oid as usize)?;
        if (obj.flags & FLAG_GC_FREE) != 0 || (obj.kind as u8) >= (ObjKind::Proxy as u8) {
            return None;
        }
        Some(obj.shape)
    }

    /// Returns `true` iff `obj_id` or any object on its prototype chain defines an own accessor for `atom`.
    fn has_accessor_in_chain(vm: &Vm, obj_id: u32, atom: Atom) -> bool {
        if vm.heap.accessors.is_empty() || !vm.heap.may_have_accessor_atom(atom) {
            return false;
        }
        let mut cur = obj_id;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 32 {
            if vm.heap.accessors.contains_key(&(cur, atom)) {
                return true;
            }
            let Some(obj) = vm.heap.objects.get(cur as usize) else {
                return true;
            };
            cur = vm.heap.shapes.get(obj.shape).proto;
            depth += 1;
        }
        cur != INVALID_OBJ
    }

    /// Record a compile-time constant-object hint on `res_val` after reading property `atom` from
    /// a hinted object `obj_val` (no guards emitted yet — guarded dynamically at consumption!).
    fn propagate_const_obj_prop(&mut self, obj_val: ValueId, atom: Atom, res_val: ValueId) {
        let Some(&obj_oid) = self.known_const_objs.get(&obj_val) else {
            return;
        };
        let Some(&obj) = self.vm.heap.objects.get(obj_oid as usize) else {
            return;
        };
        if (obj.flags & FLAG_GC_FREE) != 0 || (obj.kind as u8) >= (ObjKind::Proxy as u8) {
            return;
        }
        if Self::has_accessor_in_chain(self.vm, obj_oid, atom) {
            return;
        }
        if let Some((val, _, _)) = self.vm.heap.get_prop_chain(obj_oid, atom) {
            if let Some(prop_oid) = val.as_obj_id() {
                if let Some(&pobj) = self.vm.heap.objects.get(prop_oid as usize) {
                    if (pobj.flags & FLAG_GC_FREE) == 0
                        && (pobj.kind as u8) < (ObjKind::Proxy as u8)
                    {
                        self.known_const_objs.insert(res_val, prop_oid);
                    }
                }
            }
        }
    }

    /// Statically fold `lhs instanceof rhs` when `rhs` is a standard constructor using default
    /// `Function.prototype[Symbol.hasInstance]` with a non-writable `prototype` (e.g. `Promise`,
    /// `Array`, `Map`, `Set`, `RegExp`, `Error`, ES6 classes), and `lhs` is either a proven
    /// primitive (`false`) or a known-shape object with a clean prototype chain (`true`/`false`)!
    #[allow(clippy::too_many_arguments)]
    fn try_fold_instanceof(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        cur_bb: BlockId,
        lhs: ValueId,
        rhs: ValueId,
        env: &mut LowerEnv,
    ) -> Option<ValueId> {
        if !self.can_speculate() || self.pc_deopted(pc) {
            return None;
        }
        let vm = self.vm;
        if vm.orig_fn_has_instance_oid == INVALID_OBJ {
            return None;
        }
        // Discover candidate `rhs` constructor OID from `LoadGlobal` or `known_const_objs`.
        let ctor_oid = self.known_const_objs.get(&rhs).copied().or_else(|| {
            let di = self.func.values[rhs.idx()].def_inst;
            if di == crate::ir::InstId::INVALID {
                return None;
            }
            if let Op::LoadGlobal { atom, .. } = self.func.insts[di.idx()].op {
                vm.get_global(atom)?.as_obj_id()
            } else {
                None
            }
        })?;
        let robj = *vm.heap.objects.get(ctor_oid as usize)?;
        if (robj.flags & FLAG_GC_FREE) != 0
            || !matches!(robj.kind, ObjKind::Closure | ObjKind::NativeFn)
        {
            return None;
        }
        // Verify `rhs`'s own prototype chain is clean & marked `FLAG_IS_PROTO` (epoch-tracked!).
        let rsh = vm.heap.shapes.get(robj.shape);
        let mut cur_r = rsh.proto;
        let mut rdepth = 0usize;
        while cur_r != INVALID_OBJ && rdepth < 32 {
            let co = *vm.heap.objects.get(cur_r as usize)?;
            if (co.flags & FLAG_GC_FREE) != 0
                || (co.flags & FLAG_IS_PROTO) == 0
                || co.kind == ObjKind::Proxy
            {
                return None;
            }
            cur_r = vm.heap.shapes.get(co.shape).proto;
            rdepth += 1;
        }
        if cur_r != INVALID_OBJ {
            return None;
        }
        // Verify `rhs` has NO own `[Symbol.hasInstance]` and inherits default `orig_fn_has_instance_oid`.
        let sym_id = vm.well_known_symbol_id("hasInstance")?;
        let sym_key = format!("\x01sym:{sym_id}");
        let sym_atom = vm.interner.lookup(&sym_key)?;
        if rsh.lookup(sym_atom).is_some()
            || Self::has_accessor_in_chain(vm, ctor_oid, sym_atom)
        {
            return None;
        }
        let hi_oid = vm
            .heap
            .get_prop_chain(ctor_oid, sym_atom)
            .and_then(|(v, _, _)| v.as_obj_id())?;
        if hi_oid != vm.orig_fn_has_instance_oid {
            return None;
        }
        // Verify `rhs.prototype` is an own non-writable data property pointing to `target_proto`!
        let proto_slot = rsh.lookup(kodra_ast::atoms::PROTOTYPE)?;
        if rsh.is_writable(proto_slot)
            || Self::has_accessor_in_chain(vm, ctor_oid, kodra_ast::atoms::PROTOTYPE)
        {
            return None;
        }
        let target_proto = vm
            .heap
            .get_own_prop(ctor_oid, kodra_ast::atoms::PROTOTYPE)?
            .as_obj_id()?;

        // Resolve `lhs instanceof rhs` statically for primitives OR known-shape objects!
        let mut need_lhs_shape_guard: Option<u32> = None;
        let result = if self.is_coercible_prim(lhs) {
            false
        } else {
            let lhs_sh = if let Some(&sh) = env.known_shapes.get(&lhs) {
                sh
            } else if let Some(&sh) = self.lit_shapes.get(&lhs) {
                sh
            } else if let Some(&sh) = self.last_known_shape.get(&lhs) {
                need_lhs_shape_guard = Some(sh);
                sh
            } else {
                return None;
            };
            let mut cur = vm.heap.shapes.get(lhs_sh).proto;
            let mut depth = 0usize;
            let mut matched = false;
            while cur != INVALID_OBJ && depth < 32 {
                if cur == target_proto {
                    matched = true;
                    break;
                }
                let co = *vm.heap.objects.get(cur as usize)?;
                if (co.flags & FLAG_GC_FREE) != 0
                    || (co.flags & FLAG_IS_PROTO) == 0
                    || co.kind == ObjKind::Proxy
                {
                    return None;
                }
                cur = vm.heap.shapes.get(co.shape).proto;
                depth += 1;
            }
            if !matched && cur != INVALID_OBJ {
                return None;
            }
            matched
        };

        let pc_u32 = pc as u32;
        let deopt = self.make_deopt(ch, bc_bb, pc, env);
        if let Some(lhs_sh) = need_lhs_shape_guard {
            let lhs_ptr = self.ensure_obj_ptr(cur_bb, lhs, deopt, pc_u32, env);
            self.func.push_inst(
                cur_bb,
                Op::GuardShape {
                    obj_ptr: lhs_ptr,
                    shape_id: lhs_sh,
                    deopt,
                },
                pc_u32,
            );
            env.known_shapes.insert(lhs, lhs_sh);
        }
        // Guard exact constructor identity, its shape (no own `[Symbol.hasInstance]` added), and `proto_epoch`!
        self.embedded_roots.push(Value::from_obj_id(ctor_oid));
        self.func.push_inst(
            cur_bb,
            Op::GuardExactBits {
                val: rhs,
                expected: Value::from_obj_id(ctor_oid).bits(),
                deopt,
            },
            pc_u32,
        );
        let rhs_ptr = self.ensure_obj_ptr(cur_bb, rhs, deopt, pc_u32, env);
        self.func.push_inst(
            cur_bb,
            Op::GuardShape {
                obj_ptr: rhs_ptr,
                shape_id: robj.shape,
                deopt,
            },
            pc_u32,
        );
        self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
        let (_, v) = self.func.push_inst(
            cur_bb,
            Op::ConstTagged(Value::from_bool(result).bits()),
            pc_u32,
        );
        self.func.values[v.idx()].ty = ValueType::Bool;
        Some(v)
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
        let live = live_before_pc(self.vm, ch, &self.root_cfg, bc_bb, pc);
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

    /// Snapshot live root bytecode registers for a post-call GC unwind site at `pc`:
    /// `resume_pc = pc + 1` (receiving callee's return value in `call_dst`) while preserving all
    /// registers live before `pc` so pre-exec deopt (`gc_unwind_reexec_pc`, backing up to `pc`)
    /// also has intact callee/receiver/arg registers!
    fn make_post_call_deopt(
        &mut self,
        ch: &Chunk,
        bc_bb: usize,
        pc: usize,
        env: &LowerEnv,
    ) -> DeoptId {
        if self.inline_depth > 0 {
            return DeoptId::NONE;
        }
        let live = live_before_pc(self.vm, ch, &self.root_cfg, bc_bb, pc);
        let mut live_vregs = Vec::with_capacity(live.len());
        for r in live {
            let v = env.vregs[r as usize];
            if v.is_valid() {
                live_vregs.push((r, v));
            }
        }
        self.func.add_deopt(DeoptState {
            resume_pc: (pc + 1) as u32,
            this_val: env.this_val,
            vregs: live_vregs,
        })
    }

    #[inline]
    fn can_speculate(&self) -> bool {
        self.inline_depth == 0 || (self.can_deopt_inline && self.inline_deopt_id.is_some())
    }

    #[inline]
    fn note_side_effect(&mut self) {
        if self.inline_depth > 0 {
            self.can_deopt_inline = false;
            self.inline_ckpt_fresh_arrays.clear();
            self.inline_ckpt_arrays_only_fresh_elems = false;
        }
    }

    /// Returns `true` iff `v` is provably a freshly allocated plain object (with zero custom
    /// getters/proxies, e.g. `NewObject`, `NewObjectLiteral`, or a `BlockParam` whose incoming
    /// edges are all `NewObject`/`NewObjectLiteral` such as `n ? { received: n } : {}`).
    fn is_fresh_plain_spread_src(&self, v: ValueId) -> bool {
        let is_plain_alloc = |val: ValueId| -> bool {
            if !val.is_valid() {
                return false;
            }
            let di = self.func.values[val.idx()].def_inst;
            di != crate::ir::InstId::INVALID
                && matches!(
                    self.func.insts[di.idx()].op,
                    Op::NewObject | Op::NewObjectLiteral { .. }
                )
        };
        if is_plain_alloc(v) {
            return true;
        }
        if !v.is_valid() {
            return false;
        }
        let vi = self.func.values[v.idx()];
        if vi.def_inst != crate::ir::InstId::INVALID || vi.param_index == u16::MAX {
            return false;
        }
        let pi = vi.param_index as usize;
        let target_bb = vi.def_block;
        let mut saw_edge = false;
        for b in &self.func.blocks {
            let Some(&last_iid) = b.insts.last() else {
                continue;
            };
            match self.func.insts[last_iid.idx()].op {
                Op::Jump { target, args } if target == target_bb => {
                    saw_edge = true;
                    let Some(&av) = self.func.value_list(args).get(pi) else {
                        return false;
                    };
                    if !is_plain_alloc(av) {
                        return false;
                    }
                }
                Op::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    if then_bb == target_bb {
                        saw_edge = true;
                        let Some(&av) = self.func.value_list(then_args).get(pi) else {
                            return false;
                        };
                        if !is_plain_alloc(av) {
                            return false;
                        }
                    }
                    if else_bb == target_bb {
                        saw_edge = true;
                        let Some(&av) = self.func.value_list(else_args).get(pi) else {
                            return false;
                        };
                        if !is_plain_alloc(av) {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        saw_edge
    }

    /// Returns `true` iff `v` is provably a fresh dense array (`NewEmptyArray`/`NewArray`, or
    /// loaded via `LoadOwnInline` from a `NewObjectLiteral` slot initialized with one!).
    fn is_known_fresh_array(&self, v: ValueId) -> bool {
        let is_arr_def = |val: ValueId| -> bool {
            val.is_valid()
                && self.func.values[val.idx()].def_inst != crate::ir::InstId::INVALID
                && matches!(
                    self.func.insts[self.func.values[val.idx()].def_inst.idx()].op,
                    Op::NewEmptyArray | Op::NewArray { .. }
                )
        };
        if is_arr_def(v) {
            return true;
        }
        if v.is_valid() && self.func.values[v.idx()].def_inst != crate::ir::InstId::INVALID {
            if let Op::LoadOwnInline { obj_ptr, byte_off } =
                self.func.insts[self.func.values[v.idx()].def_inst.idx()].op
            {
                let slot = ((byte_off - 16) / 8) as usize;
                let pdi = self.func.values[obj_ptr.idx()].def_inst;
                if pdi != crate::ir::InstId::INVALID {
                    if let Op::GuardObjPtr { val: lit_v, .. } = self.func.insts[pdi.idx()].op {
                        let ldi = self.func.values[lit_v.idx()].def_inst;
                        if ldi != crate::ir::InstId::INVALID {
                            if let Op::NewObjectLiteral { fields, .. } =
                                self.func.insts[ldi.idx()].op
                            {
                                if let Some(&fv) = self.func.value_list(fields).get(slot) {
                                    return is_arr_def(fv);
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Returns `true` iff `arr_val` is provably a fresh unescaped local array created after
    /// `pre_alloc_ckpt` (either directly in `inline_ckpt_fresh_arrays` or loaded from a field of a
    /// fresh `NewObjectLiteral` whose slot holds such an array!), so a guarded `Array.prototype.push`
    /// onto `arr_val` has ZERO observable external effects if we later deopt to `pre_alloc_ckpt`!
    fn is_rollback_safe_local_array(&self, arr_val: ValueId) -> bool {
        if self.inline_depth == 0 || self.inline_ckpt_fresh_arrays.is_empty() || !arr_val.is_valid()
        {
            return false;
        }
        if self.inline_ckpt_fresh_arrays.contains(&arr_val) {
            return true;
        }
        let di = self.func.values[arr_val.idx()].def_inst;
        if di != crate::ir::InstId::INVALID {
            if let Op::LoadOwnInline { obj_ptr, byte_off } = self.func.insts[di.idx()].op {
                let slot = ((byte_off - 16) / 8) as usize;
                let pdi = self.func.values[obj_ptr.idx()].def_inst;
                if pdi != crate::ir::InstId::INVALID {
                    if let Op::GuardObjPtr { val: lit_v, .. } = self.func.insts[pdi.idx()].op {
                        let ldi = self.func.values[lit_v.idx()].def_inst;
                        if ldi != crate::ir::InstId::INVALID {
                            if let Op::NewObjectLiteral { fields, .. } =
                                self.func.insts[ldi.idx()].op
                            {
                                if let Some(&fv) = self.func.value_list(fields).get(slot) {
                                    return self.inline_ckpt_fresh_arrays.contains(&fv);
                                }
                            }
                        }
                    }
                }
            }
        }
        false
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
                let v = self
                    .func
                    .push_inst(bb, Op::LoadOwnInline { obj_ptr, byte_off }, pc)
                    .1;
                if !env.known_bigint_own_inline.is_empty() && obj_ptr.is_valid() {
                    let pdi = self.func.values[obj_ptr.idx()].def_inst;
                    if pdi != crate::ir::InstId::INVALID {
                        if let Op::GuardObjPtr { val: obj_v, .. } = self.func.insts[pdi.idx()].op {
                            if let Some(&oid) = self.known_const_objs.get(&obj_v) {
                                if env.known_bigint_own_inline.contains(&(oid, byte_off)) {
                                    env.known_bigints.insert(v);
                                }
                            }
                        }
                    }
                }
                v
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
        env.known_bigint_own_inline.clear();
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
            ("substring", 1) => (
                vm.orig_str_substring_oid,
                4u8,
                fp::jit_str_substring_fast as *const () as usize,
            ),
            ("substring", 2) => (
                vm.orig_str_substring_oid,
                2u8,
                fp::jit_str_substring_fast as *const () as usize,
            ),
            ("substr", 1) => (
                vm.orig_str_substr_oid,
                4u8,
                crate::codegen::turbo_str_substr_fast as *const () as usize,
            ),
            ("substr", 2) => (
                vm.orig_str_substr_oid,
                2u8,
                crate::codegen::turbo_str_substr_fast as *const () as usize,
            ),
            ("at", 1) if warmed_oid.is_none() || warmed_oid == Some(vm.orig_arr_at_oid) => (
                vm.orig_arr_at_oid,
                1u8,
                fp::jit_array_at_fast as *const () as usize,
            ),
            ("some", 1) => (
                vm.orig_arr_some_oid,
                1u8,
                fp::jit_array_some_fast as *const () as usize,
            ),
            ("isInteger", 1) => (
                vm.orig_num_is_integer_oid,
                3u8,
                crate::codegen::turbo_num_is_integer_fast as *const () as usize,
            ),
            ("isSafeInteger", 1) => (
                vm.orig_num_is_safe_integer_oid,
                3u8,
                crate::codegen::turbo_num_is_safe_integer_fast as *const () as usize,
            ),
            ("isNaN", 1) => (
                vm.orig_num_is_nan_oid,
                3u8,
                crate::codegen::turbo_num_is_nan_fast as *const () as usize,
            ),
            ("isFinite", 1) => (
                vm.orig_num_is_finite_oid,
                3u8,
                crate::codegen::turbo_num_is_finite_fast as *const () as usize,
            ),
            ("round", 1) => (
                vm.orig_math_round_oid,
                3u8,
                crate::codegen::turbo_math_round_fast as *const () as usize,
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

    /// Peephole-match an immediately following `| 0` (`BitOr` with constant `0`) in the same
    /// basic block `[pc+1..end)` where `tmp_reg` is overwritten or dead right after `BitOr`.
    /// Returns `Some((bitor_pc, bitor_dst, loaded_zero_reg))` for `(a + b) | 0` / `(a - b) | 0`!
    #[allow(clippy::too_many_arguments)]
    fn match_fused_bitor_zero(
        &self,
        ch: &Chunk,
        cfg: &BcCfg,
        cfg_live_in_vecs: &[Vec<u16>],
        bc_bb: usize,
        pc: usize,
        end: usize,
        tmp_reg: u16,
        env: &LowerEnv,
    ) -> Option<(usize, u16, Option<u16>)> {
        let is_zero_val = |v: ValueId| -> bool {
            if !v.is_valid() {
                return false;
            }
            let di = self.func.values[v.idx()].def_inst;
            if di == crate::ir::InstId::INVALID {
                return false;
            }
            if let Op::BoxI32 { val: inner } = self.func.insts[di.idx()].op {
                let idi = self.func.values[inner.idx()].def_inst;
                return idi != crate::ir::InstId::INVALID
                    && matches!(self.func.insts[idi.idx()].op, Op::ConstI32(0));
            }
            false
        };
        let (bitor_pc, bitor, zero_reg) = if pc + 1 < end && ch.code[pc + 1].op == BcOp::BitOr {
            let bi = ch.code[pc + 1];
            let matched = (bi.a == tmp_reg && is_zero_val(env.vregs[bi.b as usize]))
                || (bi.b == tmp_reg && is_zero_val(env.vregs[bi.a as usize]));
            if !matched {
                return None;
            }
            (pc + 1, bi, None)
        } else if pc + 2 < end
            && ch.code[pc + 1].op == BcOp::LoadInt
            && ch.code[pc + 1].get_i32() == 0
            && ch.code[pc + 1].dst != tmp_reg
            && ch.code[pc + 2].op == BcOp::BitOr
        {
            let zr = ch.code[pc + 1].dst;
            let bi = ch.code[pc + 2];
            let matched = (bi.a == tmp_reg && bi.b == zr) || (bi.b == tmp_reg && bi.a == zr);
            if !matched {
                return None;
            }
            (pc + 2, bi, Some(zr))
        } else {
            return None;
        };

        // Ensure `tmp_reg` is overwritten by `bitor.dst` OR never read again after `bitor_pc`!
        if bitor.dst != tmp_reg {
            let mut rbuf = Vec::with_capacity(6);
            let mut wbuf = Vec::with_capacity(2);
            let mut overwritten = false;
            for ci in &ch.code[(bitor_pc + 1)..end] {
                bc_reads_writes(*ci, &mut rbuf, &mut wbuf);
                if rbuf.contains(&tmp_reg) {
                    return None;
                }
                if wbuf.contains(&tmp_reg) {
                    overwritten = true;
                    break;
                }
            }
            if !overwritten {
                for &s in &cfg.succs[bc_bb] {
                    if cfg_live_in_vecs[s].contains(&tmp_reg) {
                        return None;
                    }
                }
            }
        }
        Some((bitor_pc, bitor.dst, zero_reg))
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
                            // Empty string (`sid == 0`) is immortal in `Heap::strings[0]`; all other
                            // string constants use GC-epoch-cached `Op::LoadConstStr` (`TurboConstStrIc`:
                            // 5 inline insns, zero C-ABI on hit, zero caller-save clobber, 100% GC-safe!).
                            let (_, v) = if s.is_empty() {
                                self.func.push_inst(
                                    cur_bb,
                                    Op::ConstTagged(Value::from_str_id(0).bits()),
                                    pc_u32,
                                )
                            } else {
                                self.func.push_inst(
                                    cur_bb,
                                    Op::LoadConstStr {
                                        chunk_idx: chunk_idx as u32,
                                        const_idx: idx as u32,
                                    },
                                    pc_u32,
                                )
                            };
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
                    if let Some(oid) = self.vm.get_global(atom).and_then(Value::as_obj_id) {
                        if let Some(&obj) = self.vm.heap.objects.get(oid as usize) {
                            if (obj.flags & FLAG_GC_FREE) == 0
                                && (obj.kind as u8) < (ObjKind::Proxy as u8)
                            {
                                self.known_const_objs.insert(v, oid);
                            }
                        }
                    }
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::SetGlobal => {
                    self.note_side_effect();
                    let atom = Atom(ins.get_u32());
                    let val = env.vregs[ins.dst as usize];
                    self.fresh_plain_objs.remove(&val);
                    let mode = if ch.is_strict { 3 } else { 2 };
                    self.func
                        .push_inst(cur_bb, Op::StoreGlobal { atom, val, mode }, pc_u32);
                }
                BcOp::DefineGlobal => {
                    if ins.flags >= 2 {
                        return Err("lexical_define_global");
                    }
                    self.note_side_effect();
                    let atom = Atom(ins.get_u32());
                    if ins.flags == 1 {
                        let (_, undef) = self.func.push_inst(
                            cur_bb,
                            Op::ConstTagged(Value::UNDEFINED.bits()),
                            pc_u32,
                        );
                        self.func.push_inst(
                            cur_bb,
                            Op::StoreGlobal {
                                atom,
                                val: undef,
                                mode: 1,
                            },
                            pc_u32,
                        );
                    } else {
                        let val = env.vregs[ins.dst as usize];
                        self.fresh_plain_objs.remove(&val);
                        self.func
                            .push_inst(cur_bb, Op::StoreGlobal { atom, val, mode: 0 }, pc_u32);
                    }
                }
                BcOp::GetUpvalue => {
                    let (op, hint_uv_id) = match inline_ctx {
                        Some((_, _, _, InlineUpvalues::Pinned(uv_ids))) => {
                            let uv_id = uv_ids[ins.a as usize];
                            (Op::LoadClosedUpvalue { uv_id }, Some(uv_id))
                        }
                        Some((_, _, _, InlineUpvalues::Dynamic(cptr))) => (
                            Op::LoadCalleeUpvalue {
                                closure_ptr: cptr,
                                index: ins.a,
                            },
                            None,
                        ),
                        _ => (
                            Op::LoadUpvalue { index: ins.a },
                            self.root_closure_uvs
                                .as_ref()
                                .and_then(|u| u.get(ins.a as usize).copied()),
                        ),
                    };
                    let (_, v) = self.func.push_inst(cur_bb, op, pc_u32);
                    if let Some(uv_id) = hint_uv_id {
                        if let Some(&kodra_vm::heap::UpvalueState::Closed(val)) =
                            self.vm.heap.upvalues.get(uv_id as usize)
                        {
                            if let Some(oid) = val.as_obj_id() {
                                if let Some(&obj) = self.vm.heap.objects.get(oid as usize) {
                                    if (obj.flags & FLAG_GC_FREE) == 0
                                        && (obj.kind as u8) < (ObjKind::Proxy as u8)
                                    {
                                        self.known_const_objs.insert(v, oid);
                                    }
                                }
                            }
                        }
                    }
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::CloseUpvalues => {
                    // Sound no-op: `compute_handler_frontier_cuts` guarantees no reachable non-cut
                    // block creates a local-capturing closure, so this frame has zero open upvalues!
                }
                BcOp::SetUpvalue => {
                    self.note_side_effect();
                    let val = env.vregs[ins.a as usize];
                    self.fresh_plain_objs.remove(&val);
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
                    // Peephole `(a + imm) | 0` -> wrapping `AddI32Wrap(GuardI32(a), ConstI32(imm))`!
                    if self.can_speculate() && !self.pc_deopted(pc) {
                        if let Some((bitor_pc, bitor_dst, zero_reg)) = self.match_fused_bitor_zero(
                            ch,
                            inline_ctx.map_or(&self.root_cfg, |(c, _, _, _)| c),
                            cfg_live_in_vecs,
                            bc_bb,
                            pc,
                            end_pc,
                            ins.dst,
                            env,
                        ) {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                            let (_, ci) = self.func.push_inst(cur_bb, Op::ConstI32(imm), pc_u32);
                            let (_, sum) = self
                                .func
                                .push_inst(cur_bb, Op::AddI32Wrap { a: ai, b: ci }, pc_u32);
                            let (_, boxed) =
                                self.func.push_inst(cur_bb, Op::BoxI32 { val: sum }, pc_u32);
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            if let Some(zr) = zero_reg {
                                if zr != bitor_dst {
                                    let (_, z0) =
                                        self.func.push_inst(cur_bb, Op::ConstI32(0), pc_u32);
                                    let (_, zb) =
                                        self.func.push_inst(cur_bb, Op::BoxI32 { val: z0 }, pc_u32);
                                    self.func.values[zb.idx()].ty = ValueType::Int32;
                                    env.vregs[zr as usize] = zb;
                                    env.linked_get_prop.remove(&zr);
                                }
                            }
                            env.vregs[bitor_dst as usize] = boxed;
                            env.linked_get_prop.remove(&bitor_dst);
                            pc = bitor_pc + 1;
                            continue;
                        }
                    }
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
                    // Peephole `(a + b) | 0` -> wrapping `AddI32Wrap(GuardI32(a), GuardI32(b))`!
                    // 100% TC39-exact for i32 inputs (`|i32 + i32| <= 2^32 < 2^53`); deopts on non-i32.
                    if self.can_speculate() && !self.pc_deopted(pc) {
                        if let Some((bitor_pc, bitor_dst, zero_reg)) = self.match_fused_bitor_zero(
                            ch,
                            inline_ctx.map_or(&self.root_cfg, |(c, _, _, _)| c),
                            cfg_live_in_vecs,
                            bc_bb,
                            pc,
                            end_pc,
                            ins.dst,
                            env,
                        ) {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                            let bi = self.to_i32_val(cur_bb, b, deopt, pc_u32);
                            let (_, sum) = self
                                .func
                                .push_inst(cur_bb, Op::AddI32Wrap { a: ai, b: bi }, pc_u32);
                            let (_, boxed) =
                                self.func.push_inst(cur_bb, Op::BoxI32 { val: sum }, pc_u32);
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            if let Some(zr) = zero_reg {
                                if zr != bitor_dst {
                                    let (_, z0) =
                                        self.func.push_inst(cur_bb, Op::ConstI32(0), pc_u32);
                                    let (_, zb) =
                                        self.func.push_inst(cur_bb, Op::BoxI32 { val: z0 }, pc_u32);
                                    self.func.values[zb.idx()].ty = ValueType::Int32;
                                    env.vregs[zr as usize] = zb;
                                    env.linked_get_prop.remove(&zr);
                                }
                            }
                            env.vregs[bitor_dst as usize] = boxed;
                            env.linked_get_prop.remove(&bitor_dst);
                            pc = bitor_pc + 1;
                            continue;
                        }
                    }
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
                        let prims_only = self.can_speculate() && !self.pc_deopted(pc) && !both_prims;
                        let deopt = if self.can_speculate() && !self.pc_deopted(pc) {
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
                    // Peephole `(a - b) | 0` -> wrapping `SubI32Wrap(GuardI32(a), GuardI32(b))`!
                    // (Never fuse Mul: `i32 * i32` exceeds `2^53` precision!)
                    if ins.op == BcOp::Sub && self.can_speculate() && !self.pc_deopted(pc) {
                        if let Some((bitor_pc, bitor_dst, zero_reg)) = self.match_fused_bitor_zero(
                            ch,
                            inline_ctx.map_or(&self.root_cfg, |(c, _, _, _)| c),
                            cfg_live_in_vecs,
                            bc_bb,
                            pc,
                            end_pc,
                            ins.dst,
                            env,
                        ) {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let ai = self.to_i32_val(cur_bb, a, deopt, pc_u32);
                            let bi = self.to_i32_val(cur_bb, b, deopt, pc_u32);
                            let (_, diff) = self
                                .func
                                .push_inst(cur_bb, Op::SubI32Wrap { a: ai, b: bi }, pc_u32);
                            let (_, boxed) =
                                self.func.push_inst(cur_bb, Op::BoxI32 { val: diff }, pc_u32);
                            self.func.values[boxed.idx()].ty = ValueType::Int32;
                            if let Some(zr) = zero_reg {
                                if zr != bitor_dst {
                                    let (_, z0) =
                                        self.func.push_inst(cur_bb, Op::ConstI32(0), pc_u32);
                                    let (_, zb) =
                                        self.func.push_inst(cur_bb, Op::BoxI32 { val: z0 }, pc_u32);
                                    self.func.values[zb.idx()].ty = ValueType::Int32;
                                    env.vregs[zr as usize] = zb;
                                    env.linked_get_prop.remove(&zr);
                                }
                            }
                            env.vregs[bitor_dst as usize] = boxed;
                            env.linked_get_prop.remove(&bitor_dst);
                            pc = bitor_pc + 1;
                            continue;
                        }
                    }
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
                        if !both_prims && self.can_speculate() && !self.pc_deopted(pc) {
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
                    let use_spec = (self.can_speculate() && !self.pc_deopted(pc)) || both_prims;
                    let res = if use_spec {
                        let deopt = if self.can_speculate() && !both_prims {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        let ai = self.to_trunc_i32_val(cur_bb, a, deopt, pc_u32);
                        let bi = self.to_trunc_i32_val(cur_bb, b, deopt, pc_u32);
                        if ins.op == BcOp::Ushr {
                            // Zero-deopt total unsigned right shift (`< 2^31` => TAG_INT, `>= 2^31` => f64)!
                            let (_, boxed) = self.func.push_inst(
                                cur_bb,
                                Op::UshrI32ToVal { a: ai, b: bi },
                                pc_u32,
                            );
                            self.func.values[boxed.idx()].ty = ValueType::Number;
                            boxed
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
                    let res = if (self.can_speculate() && !self.pc_deopted(pc)) || is_prim {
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
                    if ins.flags == 0 {
                    if let Some(&atom) = env.known_const_atoms.get(&key) {
                        let (hint_shape, already_proven) =
                            if let Some(&sh) = env.known_shapes.get(&obj) {
                                (Some(sh), true)
                            } else if self.can_speculate() && !self.pc_deopted(pc) {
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
                    let v = if let Some(folded) =
                        self.try_fold_instanceof(ch, bc_bb, pc, cur_bb, lhs, rhs, env)
                    {
                        folded
                    } else {
                        self.note_side_effect();
                        Self::invalidate_env_after_arbitrary_js(env);
                        self.func
                            .push_inst(cur_bb, Op::GenericInstanceof { lhs, rhs }, pc_u32)
                            .1
                    };
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::GetProp => {
                    let obj_vreg = ins.a;
                    let obj_val = env.vregs[obj_vreg as usize];
                    let ic_idx = ins.b;
                    let ic = ch.prop_ic_or_empty_opt(ic_idx as usize);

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
                                self.propagate_const_obj_prop(obj_val, ic.atom, v);
                                env.vregs[ins.dst as usize] = v;
                                env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                self.ssa_get_prop_hint.insert(env.vregs[ins.dst as usize], (ic.atom, ic_idx));
                                pc += 1;
                                continue;
                            }
                        }
                    }

                    // Case 0b: Cold-IC fresh-array (`is_rollback_safe_local_array`) OR fresh
                    // `NewObjectLiteral` with known shape (e.g. cold error branches `payload.issues.push(...)`
                    // or `r0.issues` inside never-executed error loops!): speculate its known shape
                    // BEFORE falling back to `GetPropGeneric`, preserving `can_deopt_inline` & PEA!
                    if let Some(ic) = ic {
                        if self.can_speculate() && !self.pc_deopted(pc) {
                            let inferred_shape = if self.is_rollback_safe_local_array(obj_val) {
                                Some(self.vm.heap.array_root_shape)
                            } else if ic.state == 0 && obj_val.is_valid() {
                                let di = self.func.values[obj_val.idx()].def_inst;
                                if di != crate::ir::InstId::INVALID {
                                    if let Op::NewObjectLiteral { shape_id, .. } =
                                        self.func.insts[di.idx()].op
                                    {
                                        (shape_id != u32::MAX).then_some(shape_id)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(sh) = inferred_shape {
                                if let Some(prop) = resolve_shape_prop(self.vm, sh, ic.atom) {
                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                    let obj_ptr =
                                        self.ensure_obj_ptr(cur_bb, obj_val, deopt, pc_u32, env);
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
                                    let v = self.emit_resolved_load(
                                        cur_bb, obj_ptr, prop, deopt, pc_u32, env,
                                    );
                                    self.propagate_const_obj_prop(obj_val, ic.atom, v);
                                    env.vregs[ins.dst as usize] = v;
                                    env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                self.ssa_get_prop_hint.insert(env.vregs[ins.dst as usize], (ic.atom, ic_idx));
                                    pc += 1;
                                    continue;
                                }
                            }
                        }
                    }

                    // Case 1: Whole-Block Polymorphic Shape Splitting!
                    // If `ic` is polymorphic (2..=4 distinct shapes) and `obj_vreg` is accessed
                    // multiple times in this block (or called via `CallThis`), split the REST of
                    // the basic block once into dedicated shape arms (unless `obj_val` already has
                    // a single concrete hinted object shape from closure-identity specialization!).
                    if let Some(ic) = ic {
                        if self.can_speculate()
                            && self.split_depth == 0
                            && self.const_obj_shape(obj_val).is_none()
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
                                            let sh = ch.obj_site_cached_shape(ci.a as usize);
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
                        let const_obj_sh = (!self.pc_deopted(pc))
                            .then(|| self.const_obj_shape(obj_val))
                            .flatten();
                        let spec_shape = if let Some(sh) = ssa_lit_shape {
                            Some(sh)
                        } else if let Some(sh) = const_obj_sh {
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
                                    self.propagate_const_obj_prop(obj_val, ic.atom, v);
                                    env.vregs[ins.dst as usize] = v;
                                    env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                self.ssa_get_prop_hint.insert(env.vregs[ins.dst as usize], (ic.atom, ic_idx));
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
                                let all_absent = resolved
                                    .iter()
                                    .all(|&(_, p)| matches!(p, ResolvedProp::Absent));
                                let join_bb = self.func.new_block(pc_u32);
                                let default_bb = self.func.new_block(pc_u32);
                                self.func.blocks[default_bb.idx()].is_cold = true;
                                self.func
                                    .push_inst(default_bb, Op::Deopt { deopt }, pc_u32);

                                if all_absent {
                                    // Every observed shape lacks `ic.atom`! Guard `proto_epoch`
                                    // once before the `ShapeSwitch` and return `self.undef_val`
                                    // directly so downstream `if (obj.opt)` folds at build time!
                                    self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                    let mut cases = Vec::with_capacity(resolved.len());
                                    for &(sh, _) in &resolved {
                                        cases.push(ShapeCase {
                                            shape_id: sh,
                                            target: join_bb,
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
                                    env.vregs[ins.dst as usize] = self.undef_val;
                                    env.linked_get_prop.insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                self.ssa_get_prop_hint.insert(env.vregs[ins.dst as usize], (ic.atom, ic_idx));
                                    pc += 1;
                                    continue;
                                }

                                let joined_val =
                                    self.func.add_block_param(join_bb, Repr::Tagged, ValueType::Any);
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
                                self.ssa_get_prop_hint.insert(env.vregs[ins.dst as usize], (ic.atom, ic_idx));
                                pc += 1;
                                continue;
                            }
                        }

                        // Pure String.prototype property lookup (`s.charCodeAt`, `s.slice`, etc.)!
                        // Emits `GuardStr + GuardProtoEpoch + LoadProtoInline/Overflow` (zero side
                        // effects, 100% LICM-hoistable out of character loops like `fnv1a`!).
                        let prop_name = self.vm.interner.resolve(ic.atom);
                        if self.can_speculate()
                            && !self.pc_deopted(pc)
                            && (is_string_only_method(prop_name)
                                || env.known_strs.contains(&obj_val)
                                || matches!(self.func.values[obj_val.idx()].ty, ValueType::String)
                                || vreg_used_as_string(self.vm, ch, obj_vreg))
                        {
                            let is_special = prop_name == "length"
                                || prop_name.as_bytes().first().is_some_and(u8::is_ascii_digit);
                            let sp_oid = self.vm.heap.string_proto;
                            if !is_special && sp_oid != INVALID_OBJ {
                                if let Some(&sp_obj) = self.vm.heap.objects.get(sp_oid as usize) {
                                    if (sp_obj.flags & FLAG_GC_FREE) == 0
                                        && (sp_obj.flags & FLAG_IS_PROTO) != 0
                                        && !Self::has_accessor_in_chain(self.vm, sp_oid, ic.atom)
                                    {
                                        if let Some(prop) =
                                            resolve_shape_prop(self.vm, sp_obj.shape, ic.atom)
                                        {
                                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                            if !env.known_strs.contains(&obj_val) {
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardStr {
                                                        val: obj_val,
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                env.known_strs.insert(obj_val);
                                            }
                                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                            let load_op = match prop {
                                                ResolvedProp::OwnInline { byte_off } => {
                                                    Op::LoadProtoInline {
                                                        proto_oid: sp_oid,
                                                        byte_off,
                                                    }
                                                }
                                                ResolvedProp::OwnOverflow { ov_idx } => {
                                                    Op::LoadProtoOverflow {
                                                        proto_oid: sp_oid,
                                                        ov_idx,
                                                    }
                                                }
                                                ResolvedProp::ProtoInline {
                                                    proto_oid,
                                                    byte_off,
                                                } => Op::LoadProtoInline {
                                                    proto_oid,
                                                    byte_off,
                                                },
                                                ResolvedProp::ProtoOverflow {
                                                    proto_oid,
                                                    ov_idx,
                                                } => Op::LoadProtoOverflow {
                                                    proto_oid,
                                                    ov_idx,
                                                },
                                                ResolvedProp::Absent => {
                                                    Op::ConstTagged(Value::UNDEFINED.bits())
                                                }
                                            };
                                            let (_, v) = self.func.push_inst(cur_bb, load_op, pc_u32);
                                            env.vregs[ins.dst as usize] = v;
                                            env.linked_get_prop
                                                .insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                            pc += 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        // Pure BigInt.prototype property lookup on values proven `typeof v === "bigint"`
                        // (e.g. `if (typeof x === "bigint") x.toString()`): emits `GuardProtoEpoch +
                        // LoadProtoInline/Overflow` with zero side effects!
                        if self.can_speculate()
                            && !self.pc_deopted(pc)
                            && env.known_bigints.contains(&obj_val)
                        {
                            let bp_oid = self.vm.heap.bigint_proto;
                            if bp_oid != INVALID_OBJ {
                                if let Some(&bp_obj) = self.vm.heap.objects.get(bp_oid as usize) {
                                    if (bp_obj.flags & FLAG_GC_FREE) == 0
                                        && (bp_obj.flags & FLAG_IS_PROTO) != 0
                                        && !Self::has_accessor_in_chain(self.vm, bp_oid, ic.atom)
                                    {
                                        if let Some(prop) =
                                            resolve_shape_prop(self.vm, bp_obj.shape, ic.atom)
                                        {
                                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                            let load_op = match prop {
                                                ResolvedProp::OwnInline { byte_off } => {
                                                    Op::LoadProtoInline {
                                                        proto_oid: bp_oid,
                                                        byte_off,
                                                    }
                                                }
                                                ResolvedProp::OwnOverflow { ov_idx } => {
                                                    Op::LoadProtoOverflow {
                                                        proto_oid: bp_oid,
                                                        ov_idx,
                                                    }
                                                }
                                                ResolvedProp::ProtoInline {
                                                    proto_oid,
                                                    byte_off,
                                                } => Op::LoadProtoInline {
                                                    proto_oid,
                                                    byte_off,
                                                },
                                                ResolvedProp::ProtoOverflow {
                                                    proto_oid,
                                                    ov_idx,
                                                } => Op::LoadProtoOverflow {
                                                    proto_oid,
                                                    ov_idx,
                                                },
                                                ResolvedProp::Absent => {
                                                    Op::ConstTagged(Value::UNDEFINED.bits())
                                                }
                                            };
                                            let (_, v) = self.func.push_inst(cur_bb, load_op, pc_u32);
                                            if let Some((pval, _, _)) =
                                                self.vm.heap.get_prop_chain(bp_oid, ic.atom)
                                            {
                                                if let Some(prop_oid) = pval.as_obj_id() {
                                                    if let Some(&pobj) =
                                                        self.vm.heap.objects.get(prop_oid as usize)
                                                    {
                                                        if (pobj.flags & FLAG_GC_FREE) == 0
                                                            && (pobj.kind as u8)
                                                                < (ObjKind::Proxy as u8)
                                                        {
                                                            self.known_const_objs
                                                                .insert(v, prop_oid);
                                                        }
                                                    }
                                                }
                                            }
                                            env.vregs[ins.dst as usize] = v;
                                            env.linked_get_prop
                                                .insert(ins.dst, (obj_val, ic.atom, ic_idx));
                                            self.ssa_get_prop_hint.insert(v, (ic.atom, ic_idx));
                                            pc += 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        // Soft-deopt on completely uninitialized (`ic.state == 0`) cold property
                        // accesses inside rollback-sensitive inlined callees (read-only loops,
                        // FrontierCut callees, or unrolled `for..of`): avoids poisoning
                        // `can_deopt_inline` on never-executed branches (e.g. `typeof v === "object"
                        // ? v.getTime() : v` on numeric schemas) without affecting normal functions!
                        if (self.in_readonly_loop_inline || self.inline_needs_rollback)
                            && ic.state == 0
                            && self.can_speculate()
                            && !self.pc_deopted(pc)
                        {
                            let deopt = self.inline_deopt_id;
                            self.func.blocks[cur_bb.idx()].is_cold = true;
                            self.func.push_inst(cur_bb, Op::Deopt { deopt }, pc_u32);
                            terminated = true;
                            break;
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
                        self.propagate_const_obj_prop(obj_val, ic.atom, v);
                        env.vregs[ins.dst as usize] = v;
                        env.linked_get_prop.remove(&ins.dst);
                        self.unproven_get_prop.insert(v, (ic.atom, ic_idx));
                    } else {
                        return Err("missing_prop_ic");
                    }
                }
                BcOp::SetProp => {
                    let obj_val = env.vregs[ins.dst as usize];
                    let val = env.vregs[ins.a as usize];
                    self.fresh_plain_objs.remove(&val);
                    let ic_idx = ins.b;
                    let ic = ch.prop_ic_or_empty_opt(ic_idx as usize);
                    let Some(ic) = ic else {
                        return Err("missing_set_prop_ic");
                    };
                    let mut emitted = false;
                    // Zero-side-effect `re.lastIndex = 0` on non-global, non-sticky `ObjKind::RegExp`!
                    // When `re.lastIndex` is ALREADY `0` (verified by `GuardRegExpLastIndexZero`),
                    // writing `0` is an exact mathematical no-op: preserves `can_deopt_inline` & PEA!
                    if self.vm.interner.resolve(ic.atom) == "lastIndex"
                        && self.can_speculate()
                        && !self.pc_deopted(pc)
                    {
                        let val_is_zero = val.is_valid()
                            && self.func.values[val.idx()].def_inst != crate::ir::InstId::INVALID
                            && matches!(
                                self.func.insts[self.func.values[val.idx()].def_inst.idx()].op,
                                Op::BoxI32 { val: inner }
                                    if inner.is_valid()
                                        && self.func.values[inner.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                        && matches!(
                                            self.func.insts[self.func.values[inner.idx()]
                                                .def_inst
                                                .idx()]
                                            .op,
                                            Op::ConstI32(0)
                                        )
                            );
                        if val_is_zero {
                            if let Some(&re_oid) = self.known_const_objs.get(&obj_val) {
                                let re_clean =
                                    self.vm.heap.objects.get(re_oid as usize).is_some_and(|ro| {
                                        (ro.flags & FLAG_GC_FREE) == 0
                                            && ro.kind == ObjKind::RegExp
                                            && self.vm.heap.regexps.get(ro.extra as usize).is_some_and(
                                                |re| {
                                                    re.last_index == 0
                                                        && !re.flags.contains('g')
                                                        && !re.flags.contains('y')
                                                },
                                            )
                                    });
                                if re_clean {
                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                    self.embedded_roots.push(Value::from_obj_id(re_oid));
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardExactBits {
                                            val: obj_val,
                                            expected: Value::from_obj_id(re_oid).bits(),
                                            deopt,
                                        },
                                        pc_u32,
                                    );
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardRegExpLastIndexZero { obj_val, deopt },
                                        pc_u32,
                                    );
                                    pc += 1;
                                    continue;
                                }
                            }
                        }
                    }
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
                                        env.known_bigint_own_inline.clear();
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
                        let prop_name = self.vm.interner.resolve(ic.atom);
                        let is_new_obj_or_param = self.func.values.get(obj_val.idx()).is_some_and(|vi| {
                            if vi.def_inst != crate::ir::InstId::INVALID {
                                matches!(self.func.insts[vi.def_inst.idx()].op, Op::NewObject)
                            } else {
                                self.seen_new_object && vi.param_index != u16::MAX
                            }
                        });
                        let fresh_plain_cand = is_new_obj_or_param
                            && prop_name != "__proto__"
                            && !prop_name.starts_with("__kodra_priv_")
                            && !prop_name.as_bytes().first().is_some_and(u8::is_ascii_digit)
                            && self
                                .vm
                                .heap
                                .get_own_prop(self.vm.heap.object_proto, ic.atom)
                                .is_none()
                            && !Self::has_accessor_in_chain(
                                self.vm,
                                self.vm.heap.object_proto,
                                ic.atom,
                            )
                            && self.can_speculate()
                            && !self.pc_deopted(pc);
                        if fresh_plain_cand {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                        }
                        self.func.push_inst(
                            cur_bb,
                            Op::SetPropGeneric {
                                obj: obj_val,
                                val,
                                atom: ic.atom,
                                chunk_idx: chunk_idx as u32,
                                ic_idx,
                                fresh_plain: if fresh_plain_cand { 1 } else { 0 },
                            },
                            pc_u32,
                        );
                        if fresh_plain_cand && self.fresh_plain_objs.contains(&obj_val) {
                            env.known_shapes.remove(&obj_val);
                        } else {
                            // Generic SetProp may transition any alias's shape or run a setter!
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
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
                        } else if !self.pc_deopted(pc) {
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
                    let key_is_loop_idx = !self.pc_deopted(pc)
                        && !vreg_used_as_string(self.vm, ch, ins.a)
                        && ch.code.iter().any(|ci| {
                            matches!(ci.op, BcOp::Inc | BcOp::Dec) && ci.dst == ins.b
                        });
                    let known_arr = env
                        .known_ptrs
                        .get(&obj)
                        .is_some_and(|p| env.known_dense_arrays.contains(p))
                        || self.is_known_fresh_array(obj)
                        || key_is_loop_idx;
                    // Fast constant-string-key property read (`shape["eventId"]`, `input["plan"]`):
                    // lowers directly to `GuardShape + LoadOwnInline/Overflow` (zero `GetElemGeneric`
                    // side effect!) and propagates `known_const_objs` for closure specialization!
                    let const_str_prop_res = if self.can_speculate() && !self.pc_deopted(pc) {
                        if let Some(&atom) = env.known_const_atoms.get(&key) {
                            let target_sh = env
                                .known_shapes
                                .get(&obj)
                                .copied()
                                .or_else(|| self.const_obj_shape(obj));
                            if let Some(sh_id) = target_sh {
                                if let Some(prop) = resolve_shape_prop(self.vm, sh_id, atom) {
                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                    let obj_ptr =
                                        self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                                    if env.known_shapes.get(&obj) != Some(&sh_id) {
                                        self.func.push_inst(
                                            cur_bb,
                                            Op::GuardShape {
                                                obj_ptr,
                                                shape_id: sh_id,
                                                deopt,
                                            },
                                            pc_u32,
                                        );
                                        env.known_shapes.insert(obj, sh_id);
                                        self.last_known_shape.insert(obj, sh_id);
                                    }
                                    let v = self.emit_resolved_load(
                                        cur_bb, obj_ptr, prop, deopt, pc_u32, env,
                                    );
                                    self.propagate_const_obj_prop(obj, atom, v);
                                    Some(v)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let res = if let Some(v) = const_str_prop_res {
                        v
                    } else if self.can_speculate()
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
                        let v = self
                            .func
                            .push_inst(
                                cur_bb,
                                Op::LoadArrayElem {
                                    obj_ptr: ptr,
                                    idx: idx_i32,
                                    deopt,
                                },
                                pc_u32,
                            )
                            .1;
                        // Propagate `known_const_objs` for constant-index reads from a known dense
                        // array (devirtualizing `p = checks[k]` -> `p._zod.check` in unrolled `for..of`!).
                        let const_idx = if idx_i32.is_valid()
                            && self.func.values[idx_i32.idx()].def_inst
                                != crate::ir::InstId::INVALID
                        {
                            if let Op::ConstI32(k) =
                                self.func.insts[self.func.values[idx_i32.idx()].def_inst.idx()].op
                            {
                                (k >= 0).then_some(k as usize)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let (Some(k), Some(&arr_oid)) =
                            (const_idx, self.known_const_objs.get(&obj))
                        {
                            if let Some(&aobj) = self.vm.heap.objects.get(arr_oid as usize) {
                                if (aobj.flags & FLAG_GC_FREE) == 0
                                    && aobj.kind == ObjKind::Array
                                {
                                    if let Some(elems) =
                                        self.vm.heap.arrays.get(aobj.extra as usize)
                                    {
                                        if let Some(elem_oid) =
                                            elems.get(k).and_then(|e| e.as_obj_id())
                                        {
                                            if let Some(&eobj) =
                                                self.vm.heap.objects.get(elem_oid as usize)
                                            {
                                                if (eobj.flags & FLAG_GC_FREE) == 0
                                                    && (eobj.kind as u8) < (ObjKind::Proxy as u8)
                                                {
                                                    self.known_const_objs.insert(v, elem_oid);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        v
                    } else {
                        let deopt = if self.can_speculate() {
                            self.make_deopt(ch, bc_bb, pc, env)
                        } else {
                            DeoptId::NONE
                        };
                        // Pure string-keyed data-property lookup on a known plain non-Proxy object
                        // with zero accessors for the key domain on its shape or prototype chain
                        // (e.g. `map[typeof x]` or `nullProtoDict[str]`): guarded by
                        // `GuardExactBits + GuardShape + GuardProtoEpoch` -> 0 side effects!
                        let key_is_typeof = key.is_valid()
                            && self.func.values[key.idx()].def_inst != crate::ir::InstId::INVALID
                            && matches!(
                                self.func.insts[self.func.values[key.idx()].def_inst.idx()].op,
                                Op::GenericTypeof { .. }
                            );
                        let pure_const_plain_str_get = (self.can_speculate()
                            && !self.pc_deopted(pc)
                            && (key_is_typeof
                                || matches!(self.func.values[key.idx()].ty, ValueType::String)
                                || env.known_strs.contains(&key)))
                        .then(|| self.known_const_objs.get(&obj).copied())
                        .flatten()
                        .and_then(|oid| {
                            let ro = self.vm.heap.objects.get(oid as usize)?;
                            if (ro.flags & FLAG_GC_FREE) != 0 || ro.kind != ObjKind::Plain {
                                return None;
                            }
                            let sh = self.vm.heap.shapes.get(ro.shape);
                            if sh.has_own_accessor {
                                return None;
                            }
                            let mut cur = sh.proto;
                            let mut depth = 0usize;
                            while cur != INVALID_OBJ && depth < 16 {
                                let po = self.vm.heap.objects.get(cur as usize)?;
                                if (po.flags & FLAG_GC_FREE) != 0
                                    || (po.flags & FLAG_IS_PROTO) == 0
                                    || po.kind != ObjKind::Plain
                                {
                                    return None;
                                }
                                let psh = self.vm.heap.shapes.get(po.shape);
                                if !key_is_typeof && psh.has_own_accessor {
                                    return None;
                                }
                                cur = psh.proto;
                                depth += 1;
                            }
                            if cur != INVALID_OBJ {
                                return None;
                            }
                            if key_is_typeof {
                                const TYPEOF_KEYS: [&str; 8] = [
                                    "undefined",
                                    "boolean",
                                    "number",
                                    "string",
                                    "bigint",
                                    "symbol",
                                    "function",
                                    "object",
                                ];
                                for &tk in &TYPEOF_KEYS {
                                    if let Some(a) = self.vm.interner.lookup(tk) {
                                        if Self::has_accessor_in_chain(self.vm, oid, a) {
                                            return None;
                                        }
                                    }
                                }
                            }
                            Some((oid, ro.shape))
                        });
                        if let Some((oid, sh_id)) = pure_const_plain_str_get {
                            self.embedded_roots.push(Value::from_obj_id(oid));
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardExactBits {
                                    val: obj,
                                    expected: Value::from_obj_id(oid).bits(),
                                    deopt,
                                },
                                pc_u32,
                            );
                            let obj_ptr =
                                self.ensure_obj_ptr(cur_bb, obj, deopt, pc_u32, env);
                            if env.known_shapes.get(&obj) != Some(&sh_id) {
                                self.func.push_inst(
                                    cur_bb,
                                    Op::GuardShape {
                                        obj_ptr,
                                        shape_id: sh_id,
                                        deopt,
                                    },
                                    pc_u32,
                                );
                                env.known_shapes.insert(obj, sh_id);
                            }
                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                        } else {
                            self.note_side_effect();
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
                        let (elem_iid, elem_res) = self.func.push_inst(
                            cur_bb,
                            Op::GetElemGeneric { obj, key, deopt },
                            pc_u32,
                        );
                        if pure_const_plain_str_get.is_some() {
                            self.pure_elem_gets.insert(elem_iid);
                        }
                        elem_res
                    };
                    env.vregs[ins.dst as usize] = res;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::SetElem => {
                    let obj = env.vregs[ins.dst as usize];
                    let key = env.vregs[ins.a as usize];
                    let val = env.vregs[ins.b as usize];
                    self.fresh_plain_objs.remove(&val);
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
                    } else if let Some(&atom) = env.known_const_atoms.get(&key) {
                        // Constant-string-key property write (`out["sku"] = v`, `res["k"] = v`):
                        // lowers to `Op::SetPropGeneric` (`ic_idx = u16::MAX`) hitting our zero-C-ABI
                        // inline shape-transition IC (`kind == 3`) AND preserving shapes of unrelated
                        // objects when writing onto an unescaped fresh `{}` (`Op::NewObject`)!
                        let prop_name = self.vm.interner.resolve(atom);
                        let is_new_obj_or_param = self.func.values.get(obj.idx()).is_some_and(|vi| {
                            if vi.def_inst != crate::ir::InstId::INVALID {
                                matches!(self.func.insts[vi.def_inst.idx()].op, Op::NewObject)
                            } else {
                                self.seen_new_object && vi.param_index != u16::MAX
                            }
                        });
                        let fresh_plain_cand = is_new_obj_or_param
                            && prop_name != "__proto__"
                            && !prop_name.starts_with("__kodra_priv_")
                            && !prop_name.as_bytes().first().is_some_and(u8::is_ascii_digit)
                            && self
                                .vm
                                .heap
                                .get_own_prop(self.vm.heap.object_proto, atom)
                                .is_none()
                            && !Self::has_accessor_in_chain(
                                self.vm,
                                self.vm.heap.object_proto,
                                atom,
                            )
                            && self.can_speculate()
                            && !self.pc_deopted(pc);
                        if fresh_plain_cand {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                        }
                        self.func.push_inst(
                            cur_bb,
                            Op::SetPropGeneric {
                                obj,
                                val,
                                atom,
                                chunk_idx: chunk_idx as u32,
                                ic_idx: u16::MAX,
                                fresh_plain: if fresh_plain_cand { 1 } else { 0 },
                            },
                            pc_u32,
                        );
                        if fresh_plain_cand && self.fresh_plain_objs.contains(&obj) {
                            // Fresh `{}` cannot alias any other object and `GuardProtoEpoch` proves
                            // no setter on `Object.prototype` -> only invalidate `obj`'s own shape!
                            env.known_shapes.remove(&obj);
                        } else {
                            Self::invalidate_env_after_arbitrary_js(env);
                        }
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
                    self.fresh_plain_objs.insert(v);
                    self.seen_new_object = true;
                    env.vregs[ins.dst as usize] = v;
                    env.linked_get_prop.remove(&ins.dst);
                }
                BcOp::NewObjectLiteral => {
                    let site_idx = ins.a;
                    let count = ins.flags as usize;
                    let shape_id = ch
                        .obj_site_keys_opt(site_idx as usize)
                        .and_then(|keys| {
                            let sid = ch.obj_site_cached_shape(site_idx as usize);
                            if sid == u32::MAX || (sid as usize) >= self.vm.heap.shapes.shapes.len() {
                                return None;
                            }
                            let sh = self.vm.heap.shapes.get(sid);
                            if sh.has_own_accessor
                                || sh.has_non_default_attrs()
                                || sh.proto != self.vm.heap.object_proto
                                || sh.prop_order.len() != count
                                || keys.len() != count
                            {
                                return None;
                            }
                            for (i, &k) in keys.iter().enumerate() {
                                if sh.lookup(k) != Some(i as u16) {
                                    return None;
                                }
                            }
                            Some(sid)
                        })
                        .unwrap_or(u32::MAX);
                    let mut fields = Vec::with_capacity(count);
                    for i in 0..count {
                        let fv = env.vregs[ins.b as usize + i];
                        self.fresh_plain_objs.remove(&fv);
                        fields.push(fv);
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
                            let ev = env.vregs[ins.a as usize + i];
                            self.fresh_plain_objs.remove(&ev);
                            elems.push(ev);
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
                    self.fresh_plain_objs.remove(&val);
                    self.func
                        .push_inst(cur_bb, Op::ArrayPush { arr, val }, pc_u32);
                }
                BcOp::ArraySpread => {
                    self.note_side_effect();
                    let arr = env.vregs[ins.dst as usize];
                    let src = env.vregs[ins.a as usize];
                    self.fresh_plain_objs.remove(&src);
                    self.func
                        .push_inst(cur_bb, Op::ArraySpread { arr, src }, pc_u32);
                    env.known_shapes.clear();
                    env.proto_epoch_checked = false;
                }
                BcOp::ObjectSpread => {
                    let dst = env.vregs[ins.dst as usize];
                    let src = env.vregs[ins.a as usize];
                    let rollback_safe = self.fresh_plain_objs.contains(&dst)
                        && self.is_fresh_plain_spread_src(src);
                    if !rollback_safe {
                        self.note_side_effect();
                        self.fresh_plain_objs.remove(&dst);
                    }
                    self.fresh_plain_objs.remove(&src);
                    self.func
                        .push_inst(cur_bb, Op::ObjectSpread { dst, src }, pc_u32);
                    if rollback_safe {
                        env.known_shapes.remove(&dst);
                    } else {
                        env.known_shapes.clear();
                        env.proto_epoch_checked = false;
                    }
                }
                BcOp::DefineProp => {
                    let Some(atom) = ch.prop_ic_atom_opt(ins.b as usize) else {
                        return Err("missing_define_prop_ic");
                    };
                    let obj = env.vregs[ins.dst as usize];
                    let val = env.vregs[ins.a as usize];
                    self.fresh_plain_objs.remove(&val);
                    // `CreateDataProperty` onto an unescaped fresh `{}` NEVER invokes setters
                    // or mutates any external object -> 100% rollback-safe to `pre_alloc_ckpt`!
                    let rollback_safe = ins.flags == 0 && self.fresh_plain_objs.contains(&obj);
                    if !rollback_safe {
                        self.note_side_effect();
                    }
                    self.func.push_inst(
                        cur_bb,
                        Op::DefinePropGeneric {
                            obj,
                            val,
                            atom,
                        },
                        pc_u32,
                    );
                    env.known_shapes.remove(&obj);
                    if !rollback_safe {
                        env.proto_epoch_checked = false;
                    }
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
                        if self.can_speculate() && !self.pc_deopted(pc) {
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
                    let target_chunk = ch.resolve_closure_chunk(ins.get_u32());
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

                    // Pure LICM-hoistable `str.charCodeAt(idx)` intrinsic on proven `TAG_STR`!
                    // Zero side effects -> allows LICM to hoist `LoadLength`, `GuardStr`,
                    // `GuardProtoEpoch`, `charCodeAt`, and `Math.imul` completely out of hash loops!
                    if is_method
                        && self.can_speculate()
                        && !self.pc_deopted(pc)
                        && arg_vals.len() == 1
                        && (env.known_strs.contains(&this_val)
                            || matches!(self.func.values[this_val.idx()].ty, ValueType::String))
                        && self.vm.orig_str_char_code_at_oid != INVALID_OBJ
                    {
                        let cc_atom = env
                            .linked_get_prop
                            .get(&ins.a)
                            .and_then(|&(recv, atom, _)| (recv == this_val).then_some(atom));
                        if cc_atom.is_some_and(|a| self.vm.interner.resolve(a) == "charCodeAt") {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            if !env.known_strs.contains(&this_val) {
                                self.func.push_inst(
                                    cur_bb,
                                    Op::GuardStr {
                                        val: this_val,
                                        deopt,
                                    },
                                    pc_u32,
                                );
                                env.known_strs.insert(this_val);
                            }
                            let expected =
                                Value::from_obj_id(self.vm.orig_str_char_code_at_oid).bits();
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardExactBits {
                                    val: callee,
                                    expected,
                                    deopt,
                                },
                                pc_u32,
                            );
                            let idx_i32 = self.to_i32_val(cur_bb, arg_vals[0], deopt, pc_u32);
                            let (_, cc_val) = self.func.push_inst(
                                cur_bb,
                                Op::StrCharCodeAt {
                                    str_val: this_val,
                                    idx: idx_i32,
                                },
                                pc_u32,
                            );
                            self.func.values[cc_val.idx()].ty = ValueType::Number;
                            env.vregs[ins.dst as usize] = cc_val;
                            env.linked_get_prop.remove(&ins.dst);
                            pc += 1;
                            continue;
                        }
                    }

                    // Zero-call native `Math.{imul, floor, ceil, trunc, abs, sqrt}` intrinsics!
                    if is_method && self.can_speculate() && !self.pc_deopted(pc) {
                        let math_atom = env
                            .linked_get_prop
                            .get(&ins.a)
                            .map(|&(_, atom, _)| atom)
                            .or_else(|| self.unproven_get_prop.get(&callee).map(|&(atom, _)| atom));
                        if let Some(atom) = math_atom {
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

                    // Empty-array fast path + dead `CreateClosure` sinking for `arr.some(cb)`:
                    // Under TC39 §23.1.3.27, when `cb` is statically callable (`Op::CreateClosure`)
                    // and `arr` is a dense array with `len == 0`, `arr.some(cb)` returns `false`
                    // immediately without invoking `cb`, allocating `cb`, or escaping `arr`!
                    if is_method
                        && self.can_speculate()
                        && !self.pc_deopted(pc)
                        && arg_vals.len() == 1
                        && self.vm.orig_arr_some_oid != INVALID_OBJ
                    {
                        let some_atom = env
                            .linked_get_prop
                            .get(&ins.a)
                            .map(|&(_, atom, _)| atom)
                            .or_else(|| self.ssa_get_prop_hint.get(&callee).map(|&(a, _)| a))
                            .or_else(|| self.unproven_get_prop.get(&callee).map(|&(a, _)| a));
                        let cb = arg_vals[0];
                        let cb_closure_chunk = (cb.is_valid()
                            && self.func.values[cb.idx()].def_inst != crate::ir::InstId::INVALID)
                            .then(|| {
                                if let Op::CreateClosure { target_chunk } =
                                    self.func.insts[self.func.values[cb.idx()].def_inst.idx()].op
                                {
                                    Some((self.func.values[cb.idx()].def_inst, target_chunk))
                                } else {
                                    None
                                }
                            })
                            .flatten();
                        if some_atom.is_some_and(|a| self.vm.interner.resolve(a) == "some") {
                            if let Some((cb_iid, target_chunk)) = cb_closure_chunk {
                                let cb_reg = arg_start as u16;
                                let cfg_ref = match inline_ctx {
                                    Some((icfg, _, _, _)) => icfg,
                                    None => &self.root_cfg,
                                };
                                let cb_dead_after = if ins.dst == cb_reg {
                                    true
                                } else {
                                    let mut rbuf = Vec::with_capacity(6);
                                    let mut wbuf = Vec::with_capacity(2);
                                    let mut dead = true;
                                    let mut overwritten = false;
                                    for ci in &ch.code[(pc + 1)..end_pc] {
                                        bc_reads_writes(*ci, &mut rbuf, &mut wbuf);
                                        if rbuf.contains(&cb_reg) {
                                            dead = false;
                                            break;
                                        }
                                        if wbuf.contains(&cb_reg) {
                                            overwritten = true;
                                            break;
                                        }
                                    }
                                    dead && (overwritten
                                        || !cfg_ref.succs[bc_bb]
                                            .iter()
                                            .any(|&s| cfg_live_in_vecs[s].contains(&cb_reg)))
                                };
                                let can_sink_cb = pc > start_pc
                                    && ch.code[pc - 1].op == BcOp::CreateClosure
                                    && ch.code[pc - 1].dst == cb_reg
                                    && cb_reg != ins.a
                                    && cb_reg != ins.b
                                    && self
                                        .vm
                                        .program
                                        .chunks
                                        .get(target_chunk as usize)
                                        .is_some_and(|c| c.upvalues.is_empty())
                                    && self.func.blocks[cur_bb.idx()].insts.last() == Some(&cb_iid)
                                    && cb_dead_after
                                    && env
                                        .vregs
                                        .iter()
                                        .enumerate()
                                        .all(|(i, &v)| i == cb_reg as usize || v != cb)
                                    && env.this_val != cb;
                                let deopt = if can_sink_cb {
                                    self.make_deopt(ch, bc_bb, pc - 1, env)
                                } else {
                                    self.make_deopt(ch, bc_bb, pc, env)
                                };
                                if can_sink_cb {
                                    self.func.blocks[cur_bb.idx()].insts.pop();
                                }
                                let expected =
                                    Value::from_obj_id(self.vm.orig_arr_some_oid).bits();
                                self.func.push_inst(
                                    cur_bb,
                                    Op::GuardExactBits {
                                        val: callee,
                                        expected,
                                        deopt,
                                    },
                                    pc_u32,
                                );
                                let ptr =
                                    self.ensure_obj_ptr(cur_bb, this_val, deopt, pc_u32, env);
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
                                let (_, len_i32) = self.func.push_inst(
                                    cur_bb,
                                    Op::LoadArrayLen { obj_ptr: ptr },
                                    pc_u32,
                                );
                                let (_, c0) =
                                    self.func.push_inst(cur_bb, Op::ConstI32(0), pc_u32);
                                let (_, is_empty) = self.func.push_inst(
                                    cur_bb,
                                    Op::CmpI32 {
                                        cc: IntCc::Eq,
                                        a: len_i32,
                                        b: c0,
                                    },
                                    pc_u32,
                                );
                                let empty_bb = self.func.new_block(pc_u32);
                                let slow_bb = self.func.new_block(pc_u32);
                                self.func.blocks[slow_bb.idx()].is_cold = true;
                                let join_bb = self.func.new_block(pc_u32);
                                let joined_res = self.func.add_block_param(
                                    join_bb,
                                    Repr::Tagged,
                                    ValueType::Bool,
                                );
                                self.func.push_inst(
                                    cur_bb,
                                    Op::Branch {
                                        cond: is_empty,
                                        then_bb: empty_bb,
                                        then_args: ValueRange::EMPTY,
                                        else_bb: slow_bb,
                                        else_args: ValueRange::EMPTY,
                                    },
                                    pc_u32,
                                );
                                let (_, c_false) = self.func.push_inst(
                                    empty_bb,
                                    Op::ConstTagged(Value::FALSE.bits()),
                                    pc_u32,
                                );
                                let eargs = self.func.push_value_list(&[c_false]);
                                self.func.push_inst(
                                    empty_bb,
                                    Op::Jump {
                                        target: join_bb,
                                        args: eargs,
                                    },
                                    pc_u32,
                                );
                                if can_sink_cb {
                                    self.func.blocks[slow_bb.idx()].insts.push(cb_iid);
                                    self.func.values[cb.idx()].def_block = slow_bb;
                                }
                                let arng = self.func.push_value_list(&[cb]);
                                let (_, slow_ret) = self.func.push_inst(
                                    slow_bb,
                                    Op::CallFastNative {
                                        callee,
                                        expected_oid: self.vm.orig_arr_some_oid,
                                        this_val,
                                        args: arng,
                                        fast_kind: 1,
                                        fn_addr: kodra_vm::jit_fastpaths::jit_array_some_fast
                                            as *const ()
                                            as usize,
                                    },
                                    pc_u32,
                                );
                                let sargs = self.func.push_value_list(&[slow_ret]);
                                self.func.push_inst(
                                    slow_bb,
                                    Op::Jump {
                                        target: join_bb,
                                        args: sargs,
                                    },
                                    pc_u32,
                                );
                                cur_bb = join_bb;
                                self.fresh_plain_objs.remove(&this_val);
                                self.note_side_effect();
                                Self::invalidate_env_after_arbitrary_js(env);
                                if can_sink_cb {
                                    env.vregs[cb_reg as usize] = self.undef_val;
                                }
                                env.vregs[ins.dst as usize] = joined_res;
                                env.linked_get_prop.remove(&ins.dst);
                                pc += 1;
                                continue;
                            }
                        }
                    }

                    // Non-inlined call: any fresh `{}` passed in as `this` or argument escapes!
                    self.fresh_plain_objs.remove(&this_val);
                    for &av in &arg_vals {
                        self.fresh_plain_objs.remove(&av);
                    }
                    // Non-inlined call: use Zero-Deopt Direct Fast-Native Dispatch for top 24 hot JS
                    // builtins (`charCodeAt`, `slice`, `push`, `pop`, `isArray`, `RegExp.test/exec`,
                    // `Map.get/has/set`, `Set.has/add`, `indexOf`, `startsWith`, `toLowerCase`, etc.)!
                    let arng = self.func.push_value_list(&arg_vals);
                    let mut fast_native_oid: Option<u32> = None;
                    let call_op = if is_method {
                        let prop_hint = env
                            .linked_get_prop
                            .get(&ins.a)
                            .map(|&(_, atom, ic_idx)| (atom, ic_idx))
                            .or_else(|| self.ssa_get_prop_hint.get(&callee).copied())
                            .or_else(|| self.unproven_get_prop.get(&callee).copied());
                        if let Some((atom, ic_idx)) = prop_hint {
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
                                    deopt: DeoptId::NONE,
                                    call_dst: u16::MAX,
                                }
                            }
                        } else {
                            Op::CallJs {
                                callee,
                                this_val,
                                args: arng,
                                is_method,
                                deopt: DeoptId::NONE,
                                call_dst: u16::MAX,
                            }
                        }
                    } else {
                        let is_self_rec_call = self.inline_depth == 0
                            && !ch.is_class_ctor
                            && !ch.is_async
                            && !ch.is_generator
                            && ch.upvalues.len() <= 32
                            && !ch.code.iter().any(|i| i.op == BcOp::LoadThis)
                            && (self
                                .vm
                                .call_feedback
                                .get(chunk_idx)
                                .and_then(|v| v.iter().find(|f| f.pc == pc as u32))
                                .is_some_and(|fb| {
                                    fb.entries[..(fb.len as usize).min(4)]
                                        .iter()
                                        .any(|e| e.callee_chunk == chunk_idx as u32)
                                })
                                || ch.name.is_some_and(|sname| {
                                    callee.is_valid()
                                        && self.func.values[callee.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                        && matches!(
                                            self.func.insts
                                                [self.func.values[callee.idx()].def_inst.idx()]
                                            .op,
                                            Op::LoadGlobal { atom, .. } if atom == sname
                                        )
                                })
                                || ch.name.is_some_and(|sname| {
                                    env.linked_get_prop
                                        .get(&ins.a)
                                        .is_some_and(|&(_, atom, _)| atom == sname)
                                }));
                        if is_self_rec_call {
                            Op::CallSelf {
                                callee,
                                this_val,
                                args: arng,
                                deopt: DeoptId::NONE,
                                call_dst: u16::MAX,
                            }
                        } else {
                            Op::CallJs {
                                callee,
                                this_val,
                                args: arng,
                                is_method,
                                deopt: DeoptId::NONE,
                                call_dst: u16::MAX,
                            }
                        }
                    };
                    // Pure inline `Number.isInteger`/`isSafeInteger`/`isNaN`/`isFinite` (1 arg):
                    // emits `GuardExactBits + Op::IsNumberPred + BoxBool` with ZERO C-ABI calls,
                    // ZERO caller-saved register clobbers, and ZERO heap/shape invalidation!
                    if arg_vals.len() == 1 && self.can_speculate() && !self.pc_deopted(pc) {
                        let num_pred_oid = fast_native_oid
                            .or_else(|| self.known_const_objs.get(&callee).copied());
                        let num_pred = num_pred_oid.and_then(|oid| {
                            if oid == self.vm.orig_num_is_integer_oid {
                                Some((oid, NumPred::IsInteger))
                            } else if oid == self.vm.orig_num_is_safe_integer_oid {
                                Some((oid, NumPred::IsSafeInteger))
                            } else if oid == self.vm.orig_num_is_nan_oid {
                                Some((oid, NumPred::IsNaN))
                            } else if oid == self.vm.orig_num_is_finite_oid {
                                Some((oid, NumPred::IsFinite))
                            } else {
                                None
                            }
                        });
                        if let Some((expected_oid, pred)) = num_pred {
                            let deopt = self.make_deopt(ch, bc_bb, pc, env);
                            let expected = Value::from_obj_id(expected_oid).bits();
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardExactBits {
                                    val: callee,
                                    expected,
                                    deopt,
                                },
                                pc_u32,
                            );
                            let (_, bv) = self.func.push_inst(
                                cur_bb,
                                Op::IsNumberPred {
                                    val: arg_vals[0],
                                    pred,
                                },
                                pc_u32,
                            );
                            let (_, boxed) =
                                self.func.push_inst(cur_bb, Op::BoxBool { val: bv }, pc_u32);
                            env.vregs[ins.dst as usize] = boxed;
                            env.linked_get_prop.remove(&ins.dst);
                            pc += 1;
                            continue;
                        }
                    }
                    // Strictly read-only native builtins (`Set.has`, `Map.get`, `Map.has`, `Array.isArray`,
                    // `Number.is{Integer,SafeInteger,NaN,Finite}`, and String-receiver `charCodeAt` on
                    // coercible primitive index) never mutate heap/shapes when `callee == expected_oid`
                    // is proven by `GuardExactBits`!
                    // Guarding `Array.push` also lets `opt::gvn_and_guards` prove shape preservation on fresh arrays!
                    let is_strictly_pure_native = fast_native_oid.is_some_and(|oid| {
                        oid == self.vm.orig_set_has_oid
                            || oid == self.vm.orig_map_get_oid
                            || oid == self.vm.orig_map_has_oid
                            || oid == self.vm.orig_array_is_array_oid
                            || oid == self.vm.orig_num_is_integer_oid
                            || oid == self.vm.orig_num_is_safe_integer_oid
                            || oid == self.vm.orig_num_is_nan_oid
                            || oid == self.vm.orig_num_is_finite_oid
                            || (oid == self.vm.orig_str_char_code_at_oid
                                && matches!(self.func.values[this_val.idx()].ty, ValueType::String)
                                && arg_vals.iter().all(|&a| self.is_coercible_prim(a)))
                            || ((oid == self.vm.orig_str_to_lower_oid
                                || oid == self.vm.orig_str_trim_oid)
                                && arg_vals.is_empty()
                                && (env.known_strs.contains(&this_val)
                                    || matches!(
                                        self.func.values[this_val.idx()].ty,
                                        ValueType::String
                                    )))
                            || (oid == self.vm.orig_regexp_test_oid
                                && !arg_vals.is_empty()
                                && self.known_const_objs.get(&this_val).is_some_and(|&re_oid| {
                                    self.vm.heap.objects.get(re_oid as usize).is_some_and(|ro| {
                                        (ro.flags & FLAG_GC_FREE) == 0
                                            && ro.kind == ObjKind::RegExp
                                            && self.vm.heap.shapes.get(ro.shape).proto
                                                == self.vm.heap.regexp_proto
                                            && self.vm.heap.regexps.get(ro.extra as usize).is_some_and(
                                                |re| !re.flags.contains('g') && !re.flags.contains('y'),
                                            )
                                    })
                                }))
                    });
                    let is_array_push_native =
                        fast_native_oid == Some(self.vm.orig_array_push_oid);
                    let rollback_safe_push = is_array_push_native
                        && self.is_rollback_safe_local_array(this_val);
                    if rollback_safe_push {
                        // Track whether every pushed element is a fresh local object so
                        // `chunk_only_mutates_arg0_elem_props` helpers stay 100% rollback-safe!
                        let all_fresh = arg_vals.iter().all(|&av| {
                            self.fresh_plain_objs.contains(&av)
                                || self.is_fresh_plain_spread_src(av)
                        });
                        if !all_fresh {
                            self.inline_ckpt_arrays_only_fresh_elems = false;
                        }
                    }
                    let mut guarded_pure = if (is_strictly_pure_native || is_array_push_native)
                        && self.can_speculate()
                        && !self.pc_deopted(pc)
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
                        if fast_native_oid == Some(self.vm.orig_regexp_test_oid) {
                            let re_oid = self.known_const_objs[&this_val];
                            self.embedded_roots.push(Value::from_obj_id(re_oid));
                            self.func.push_inst(
                                cur_bb,
                                Op::GuardExactBits {
                                    val: this_val,
                                    expected: Value::from_obj_id(re_oid).bits(),
                                    deopt,
                                },
                                pc_u32,
                            );
                            if let Some(&arg0) = arg_vals.first() {
                                if !self.is_coercible_prim(arg0) {
                                    self.func.push_inst(
                                        cur_bb,
                                        Op::GuardCoerciblePrim { val: arg0, deopt },
                                        pc_u32,
                                    );
                                }
                            }
                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                        } else if is_array_push_native && !self.vm.array_or_obj_proto_has_accessor {
                            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                        }
                        is_strictly_pure_native || rollback_safe_push
                    } else {
                        false
                    };
                    // Guard known non-array-mutating JS callees, pure builtin `String(prim)`,
                    // pure builtin `RegExp.prototype.toString()`, and rollback-safe element-prop
                    // writers (`qt(u.issues, f, e)`) inside inlined callees!
                    let mut guarded_array_safe_js = false;
                    if matches!(call_op, Op::CallJs { .. })
                        && self.inline_depth > 0
                        && self.can_speculate()
                        && !self.pc_deopted(pc)
                    {
                        if let Some(&callee_oid) = self.known_const_objs.get(&callee) {
                            if let Some(cobj) = self.vm.heap.objects.get(callee_oid as usize) {
                                if (cobj.flags & FLAG_GC_FREE) == 0 {
                                    if cobj.kind == ObjKind::Closure {
                                        if let Some(cl) =
                                            self.vm.heap.closures.get(cobj.extra as usize)
                                        {
                                            if let Some(cch) =
                                                self.vm.program.chunks.get(cl.chunk_idx as usize)
                                            {
                                                if chunk_cannot_mutate_array_elems(self.vm, cch) {
                                                    let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                                    self.embedded_roots
                                                        .push(Value::from_obj_id(callee_oid));
                                                    self.func.push_inst(
                                                        cur_bb,
                                                        Op::GuardExactBits {
                                                            val: callee,
                                                            expected: Value::from_obj_id(
                                                                callee_oid,
                                                            )
                                                            .bits(),
                                                            deopt,
                                                        },
                                                        pc_u32,
                                                    );
                                                    self.ensure_proto_epoch(
                                                        cur_bb, deopt, pc_u32, env,
                                                    );
                                                    guarded_array_safe_js = true;
                                                    if self.inline_ckpt_arrays_only_fresh_elems
                                                        && !arg_vals.is_empty()
                                                        && self.is_rollback_safe_local_array(
                                                            arg_vals[0],
                                                        )
                                                        && chunk_only_mutates_arg0_elem_props(
                                                            self.vm, cch,
                                                        )
                                                    {
                                                        guarded_pure = true;
                                                    }
                                                }
                                            }
                                        }
                                    } else if cobj.kind == ObjKind::NativeFn {
                                        if let Some(nf) =
                                            self.vm.heap.native_fns.get(cobj.extra as usize)
                                        {
                                            let nf_name = self.vm.interner.resolve(nf.name);
                                            // 1. Builtin `String(prim)` (coercible prim -> pure!).
                                            let is_builtin_string_ctor = !is_method
                                                && arg_vals.len() == 1
                                                && nf_name == "String"
                                                && self.vm.heap.string_proto != INVALID_OBJ
                                                && self.vm.heap.get_own_prop(
                                                    callee_oid,
                                                    kodra_ast::atoms::PROTOTYPE,
                                                ) == Some(Value::from_obj_id(
                                                    self.vm.heap.string_proto,
                                                ));
                                            // 2. Builtin `RegExp.prototype.toString()` on clean RegExp.
                                            let is_builtin_re_tostring = is_method
                                                && arg_vals.is_empty()
                                                && nf_name == "toString"
                                                && self.vm.heap.regexp_proto != INVALID_OBJ
                                                && self.vm.interner.lookup("toString").is_some_and(
                                                    |ts_a| {
                                                        self.vm.heap.get_own_prop(
                                                            self.vm.heap.regexp_proto,
                                                            ts_a,
                                                        ) == Some(Value::from_obj_id(callee_oid))
                                                    },
                                                )
                                                && self.known_const_objs.get(&this_val).is_some_and(
                                                    |&re_oid| {
                                                        self.vm
                                                            .heap
                                                            .objects
                                                            .get(re_oid as usize)
                                                            .is_some_and(|ro| {
                                                                (ro.flags & FLAG_GC_FREE) == 0
                                                                    && ro.kind == ObjKind::RegExp
                                                                    && self
                                                                        .vm
                                                                        .heap
                                                                        .shapes
                                                                        .get(ro.shape)
                                                                        .proto
                                                                        == self.vm.heap.regexp_proto
                                                                    && ro.slot_len == 0
                                                            })
                                                    },
                                                );
                                            // 3. Builtin `BigInt.prototype.toString()` (0 args on proven primitive BigInt).
                                            let is_builtin_bigint_tostring = is_method
                                                && arg_vals.is_empty()
                                                && nf_name == "toString"
                                                && env.known_bigints.contains(&this_val)
                                                && self.vm.heap.bigint_proto != INVALID_OBJ
                                                && self.vm.interner.lookup("toString").is_some_and(
                                                    |ts_a| {
                                                        self.vm.heap.get_own_prop(
                                                            self.vm.heap.bigint_proto,
                                                            ts_a,
                                                        ) == Some(Value::from_obj_id(callee_oid))
                                                    },
                                                );
                                            if is_builtin_string_ctor {
                                                let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                                self.embedded_roots
                                                    .push(Value::from_obj_id(callee_oid));
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardExactBits {
                                                        val: callee,
                                                        expected: Value::from_obj_id(callee_oid)
                                                            .bits(),
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                if !self.is_coercible_prim(arg_vals[0]) {
                                                    self.func.push_inst(
                                                        cur_bb,
                                                        Op::GuardCoerciblePrim {
                                                            val: arg_vals[0],
                                                            deopt,
                                                        },
                                                        pc_u32,
                                                    );
                                                }
                                                guarded_pure = true;
                                                guarded_array_safe_js = true;
                                            } else if is_builtin_bigint_tostring {
                                                let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                                self.embedded_roots
                                                    .push(Value::from_obj_id(callee_oid));
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardExactBits {
                                                        val: callee,
                                                        expected: Value::from_obj_id(callee_oid)
                                                            .bits(),
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                                guarded_pure = true;
                                                guarded_array_safe_js = true;
                                            } else if is_builtin_re_tostring {
                                                let re_oid = self.known_const_objs[&this_val];
                                                let re_sh =
                                                    self.vm.heap.objects[re_oid as usize].shape;
                                                let deopt = self.make_deopt(ch, bc_bb, pc, env);
                                                self.embedded_roots
                                                    .push(Value::from_obj_id(callee_oid));
                                                self.embedded_roots
                                                    .push(Value::from_obj_id(re_oid));
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardExactBits {
                                                        val: callee,
                                                        expected: Value::from_obj_id(callee_oid)
                                                            .bits(),
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardExactBits {
                                                        val: this_val,
                                                        expected: Value::from_obj_id(re_oid).bits(),
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                let re_ptr = self.ensure_obj_ptr(
                                                    cur_bb, this_val, deopt, pc_u32, env,
                                                );
                                                self.func.push_inst(
                                                    cur_bb,
                                                    Op::GuardShape {
                                                        obj_ptr: re_ptr,
                                                        shape_id: re_sh,
                                                        deopt,
                                                    },
                                                    pc_u32,
                                                );
                                                self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
                                                guarded_pure = true;
                                                guarded_array_safe_js = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let mut call_op = call_op;
                    if self.inline_depth == 0
                        && matches!(
                            call_op,
                            Op::CallJs { .. } | Op::CallSelf { .. } | Op::CallDirectChunk { .. }
                        )
                    {
                        let post_deopt = self.make_post_call_deopt(ch, bc_bb, pc, env);
                        match &mut call_op {
                            Op::CallJs {
                                deopt, call_dst, ..
                            }
                            | Op::CallSelf {
                                deopt, call_dst, ..
                            }
                            | Op::CallDirectChunk {
                                deopt, call_dst, ..
                            } => {
                                *deopt = post_deopt;
                                *call_dst = ins.dst;
                            }
                            _ => {}
                        }
                    }
                    if !guarded_pure {
                        self.note_side_effect();
                    }
                    let (call_iid, ret) = self.func.push_inst(cur_bb, call_op, pc_u32);
                    if guarded_array_safe_js {
                        self.array_safe_calls.insert(call_iid);
                    }
                    if let Some(oid) = fast_native_oid {
                        if oid == self.vm.orig_array_is_array_oid
                            || oid == self.vm.orig_num_is_integer_oid
                            || oid == self.vm.orig_num_is_safe_integer_oid
                            || oid == self.vm.orig_num_is_nan_oid
                            || oid == self.vm.orig_num_is_finite_oid
                            || oid == self.vm.orig_regexp_test_oid
                            || oid == self.vm.orig_set_has_oid
                            || oid == self.vm.orig_map_has_oid
                            || oid == self.vm.orig_str_starts_with_oid
                            || oid == self.vm.orig_str_ends_with_oid
                        {
                            self.func.values[ret.idx()].ty = ValueType::Bool;
                        } else if oid == self.vm.orig_str_char_code_at_oid
                            || oid == self.vm.orig_str_index_of_oid
                        {
                            self.func.values[ret.idx()].ty = ValueType::Number;
                        }
                    }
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
                        let av = env.vregs[ins.b as usize + i];
                        self.fresh_plain_objs.remove(&av);
                        arg_vals.push(av);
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
                    // Early constant-branch folding (e.g. folded `instanceof Promise` -> `false`
                    // or `Absent` prop -> `undefined`): skips linking unreachable cold blocks (such
                    // as cold `Promise.then(l => ...)` local-closure tails) cleanly at build time!
                    let static_cond = if cond_tagged.is_valid()
                        && self.func.values[cond_tagged.idx()].def_inst
                            != crate::ir::InstId::INVALID
                    {
                        match self.func.insts[self.func.values[cond_tagged.idx()].def_inst.idx()].op
                        {
                            Op::ConstTagged(bits) => {
                                if bits == Value::TRUE.bits() {
                                    Some(true)
                                } else if bits == Value::FALSE.bits()
                                    || bits == Value::UNDEFINED.bits()
                                    || bits == Value::NULL.bits()
                                {
                                    Some(false)
                                } else {
                                    None
                                }
                            }
                            Op::BoxBool { val: inner } => {
                                if inner.is_valid()
                                    && self.func.values[inner.idx()].def_inst
                                        != crate::ir::InstId::INVALID
                                {
                                    if let Op::ConstBool(b) =
                                        self.func.insts[self.func.values[inner.idx()].def_inst.idx()]
                                            .op
                                    {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    if let Some(b) = static_cond {
                        let take_tgt = if ins.op == BcOp::JumpIfTrue { b } else { !b };
                        let chosen_pc = if take_tgt { tgt_pc } else { fall_pc };
                        let (target, args) = self.resolve_jump_target(chosen_pc, env, inline_ctx);
                        self.func
                            .push_inst(cur_bb, Op::Jump { target, args }, pc_u32);
                        terminated = true;
                    } else {
                        let cond_b = self.to_bool_val(cur_bb, cond_tagged, pc_u32);
                        let (tgt_bb, tgt_args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                        let (fall_bb, fall_args) =
                            self.resolve_jump_target(fall_pc, env, inline_ctx);
                        let (then_bb, then_args, then_pc, else_bb, else_args, else_pc) =
                            if ins.op == BcOp::JumpIfTrue {
                                (tgt_bb, tgt_args, tgt_pc, fall_bb, fall_args, fall_pc)
                            } else {
                                (fall_bb, fall_args, fall_pc, tgt_bb, tgt_args, tgt_pc)
                            };
                        self.record_typeof_bigint_branch(
                            cond_b, then_bb, then_args, then_pc, else_bb, else_args, else_pc,
                            inline_ctx,
                        );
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
                }
                BcOp::JumpIfNullish | BcOp::JumpIfNotNullish => {
                    let val = env.vregs[ins.dst as usize];
                    let tgt_pc = ins.get_u32() as usize;
                    let fall_pc = pc + 1;
                    if tgt_pc <= pc && self.inline_depth == 0 {
                        let deopt = self.make_deopt(ch, bc_bb, pc, env);
                        self.func.push_inst(cur_bb, Op::GcSafepoint { deopt }, pc_u32);
                    }
                    let static_nullish = if val.is_valid() {
                        match self.func.values[val.idx()].ty {
                            ValueType::Undefined | ValueType::Null => Some(true),
                            ValueType::Bool
                            | ValueType::Int32
                            | ValueType::Number
                            | ValueType::String
                            | ValueType::Object
                            | ValueType::PlainShape(_)
                            | ValueType::DenseArray => Some(false),
                            ValueType::Any => {
                                let di = self.func.values[val.idx()].def_inst;
                                if di != crate::ir::InstId::INVALID {
                                    match self.func.insts[di.idx()].op {
                                        Op::ConstTagged(bits) => Some(
                                            bits == Value::UNDEFINED.bits()
                                                || bits == Value::NULL.bits(),
                                        ),
                                        Op::NewObjectLiteral { .. }
                                        | Op::NewObject
                                        | Op::NewEmptyArray
                                        | Op::NewArray { .. }
                                        | Op::CreateClosure { .. }
                                        | Op::BoxBool { .. }
                                        | Op::BoxI32 { .. }
                                        | Op::BoxF64 { .. }
                                        | Op::BoxObjPtr { .. }
                                        | Op::LoadConstStr { .. } => Some(false),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            }
                        }
                    } else {
                        None
                    };
                    if let Some(is_nullish) = static_nullish {
                        let take_tgt = if ins.op == BcOp::JumpIfNullish {
                            is_nullish
                        } else {
                            !is_nullish
                        };
                        let chosen_pc = if take_tgt { tgt_pc } else { fall_pc };
                        let (target, args) = self.resolve_jump_target(chosen_pc, env, inline_ctx);
                        self.func
                            .push_inst(cur_bb, Op::Jump { target, args }, pc_u32);
                    } else {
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
                        let (fall_bb, fall_args) =
                            self.resolve_jump_target(fall_pc, env, inline_ctx);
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
                    }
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
                    let static_b = if cond_b.is_valid()
                        && self.func.values[cond_b.idx()].def_inst != crate::ir::InstId::INVALID
                    {
                        if let Op::ConstBool(b) =
                            self.func.insts[self.func.values[cond_b.idx()].def_inst.idx()].op
                        {
                            Some(b)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(b) = static_b {
                        let chosen_pc = if b { fall_pc } else { tgt_pc };
                        let (target, args) = self.resolve_jump_target(chosen_pc, env, inline_ctx);
                        self.func
                            .push_inst(cur_bb, Op::Jump { target, args }, pc_u32);
                    } else {
                        let (tgt_bb, tgt_args) = self.resolve_jump_target(tgt_pc, env, inline_ctx);
                        let (fall_bb, fall_args) =
                            self.resolve_jump_target(fall_pc, env, inline_ctx);
                        self.record_typeof_bigint_branch(
                            cond_b, fall_bb, fall_args, fall_pc, tgt_bb, tgt_args, tgt_pc,
                            inline_ctx,
                        );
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
                    }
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

    /// If `cond_b` tests `typeof inner === "<tag>"` (or `!==`), record `inner` (and any
    /// forwarded block param) as a proven BigInt, Number, or String on the unique-predecessor true arm.
    #[allow(clippy::too_many_arguments)]
    fn record_typeof_bigint_branch(
        &mut self,
        cond_b: ValueId,
        then_bb: BlockId,
        then_args: ValueRange,
        then_pc: usize,
        else_bb: BlockId,
        else_args: ValueRange,
        else_pc: usize,
        inline_ctx: Option<(&BcCfg, &[BlockId], BlockId, InlineUpvalues<'_>)>,
    ) {
        if !cond_b.is_valid() {
            return;
        }
        let cdi = self.func.values[cond_b.idx()].def_inst;
        if cdi == crate::ir::InstId::INVALID {
            return;
        }
        let (inner, tag, is_eq) = match self.func.insts[cdi.idx()].op {
            Op::IsTypeof { val, tag, negate } => (val, tag, !negate),
            Op::IsNumberPred { val, .. } => (val, TypeofTag::Number, true),
            _ => return,
        };
        if !matches!(tag, TypeofTag::BigInt | TypeofTag::Number | TypeofTag::String) {
            return;
        }
        let (proven_bb, proven_args, proven_pc) = if is_eq {
            (then_bb, then_args, then_pc)
        } else {
            (else_bb, else_args, else_pc)
        };
        let cfg = match inline_ctx {
            Some((icfg, _, _, _)) => icfg,
            None => &self.root_cfg,
        };
        let pbi = cfg.pc_to_bc_bb[proven_pc] as usize;
        let unique_pred = pbi != 0
            && cfg
                .succs
                .iter()
                .flat_map(|sv| sv.iter())
                .filter(|&&s| s == pbi)
                .count()
                == 1;
        if !unique_pred {
            return;
        }
        let mut vals = vec![inner];
        if proven_args.len > 0 {
            let s = proven_args.start as usize;
            let e = s + proven_args.len as usize;
            let params = &self.func.blocks[proven_bb.idx()].params;
            for (pi, &av) in self.func.value_pool[s..e].iter().enumerate() {
                if av == inner && pi < params.len() {
                    vals.push(params[pi]);
                }
            }
        }
        match tag {
            TypeofTag::BigInt => {
                self.block_known_bigints
                    .entry(proven_bb)
                    .or_default()
                    .extend(vals);
                if inner.is_valid() {
                    let idi = self.func.values[inner.idx()].def_inst;
                    if idi != crate::ir::InstId::INVALID {
                        if let Op::LoadOwnInline { obj_ptr, byte_off } =
                            self.func.insts[idi.idx()].op
                        {
                            if obj_ptr.is_valid() {
                                let pdi = self.func.values[obj_ptr.idx()].def_inst;
                                if pdi != crate::ir::InstId::INVALID {
                                    if let Op::GuardObjPtr { val: obj_v, .. } =
                                        self.func.insts[pdi.idx()].op
                                    {
                                        if let Some(&oid) = self.known_const_objs.get(&obj_v) {
                                            self.block_known_bigint_props
                                                .entry(proven_bb)
                                                .or_default()
                                                .push((oid, byte_off));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            TypeofTag::Number => {
                self.block_known_numbers
                    .entry(proven_bb)
                    .or_default()
                    .extend(vals);
            }
            TypeofTag::String => {
                self.block_known_strs
                    .entry(proven_bb)
                    .or_default()
                    .extend(vals);
            }
            _ => {}
        }
    }

    /// Resolve a constant string SSA value (`LoadConstStr` or interned `ConstTagged(sid)`) to `&str`.
    fn resolve_const_str(&self, v: ValueId) -> Option<&str> {
        if !v.is_valid() {
            return None;
        }
        let di = self.func.values[v.idx()].def_inst;
        if di == crate::ir::InstId::INVALID {
            return None;
        }
        match self.func.insts[di.idx()].op {
            Op::LoadConstStr {
                chunk_idx,
                const_idx,
            } => {
                let kodra_bytecode::Constant::Str(ref s) = *self
                    .vm
                    .program
                    .chunks
                    .get(chunk_idx as usize)?
                    .consts
                    .get(const_idx as usize)?
                else {
                    return None;
                };
                Some(s.as_ref())
            }
            Op::ConstTagged(bits) => {
                let sid = Value::from_bits(bits).as_str_id()?;
                self.vm.heap.strings.get(sid as usize).map(|s| s.as_str())
            }
            _ => None,
        }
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
        // Total zero-deopt fusion: `typeof x === "<tag>"` / `!== "<tag>"` -> 2-4 insn `Op::IsTypeof`!
        if matches!(
            op,
            BcOp::StrictEq
                | BcOp::StrictNeq
                | BcOp::StrictEqJumpFalse
                | BcOp::StrictNeqJumpFalse
        ) {
            let match_typeof = |x: ValueId, y: ValueId| -> Option<(ValueId, TypeofTag)> {
                let xdi = self.func.values.get(x.idx())?.def_inst;
                if xdi == crate::ir::InstId::INVALID {
                    return None;
                }
                let Op::GenericTypeof { val: inner } = self.func.insts[xdi.idx()].op else {
                    return None;
                };
                let tag = match self.resolve_const_str(y)? {
                    "undefined" => TypeofTag::Undefined,
                    "boolean" => TypeofTag::Boolean,
                    "number" => TypeofTag::Number,
                    "string" => TypeofTag::String,
                    "bigint" => TypeofTag::BigInt,
                    "symbol" => TypeofTag::Symbol,
                    "object" => TypeofTag::Object,
                    "function" => TypeofTag::Function,
                    _ => return None,
                };
                Some((inner, tag))
            };
            if let Some((inner, tag)) =
                match_typeof(lhs, rhs).or_else(|| match_typeof(rhs, lhs))
            {
                let negate = matches!(op, BcOp::StrictNeq | BcOp::StrictNeqJumpFalse);
                return self
                    .func
                    .push_inst(
                        bb,
                        Op::IsTypeof {
                            val: inner,
                            tag,
                            negate,
                        },
                        pc_u32,
                    )
                    .1;
            }
        }
        if self.can_speculate() {
            match op {
                BcOp::Lt | BcOp::Lte | BcOp::Gt | BcOp::Gte
                | BcOp::LtJumpFalse | BcOp::LteJumpFalse | BcOp::GtJumpFalse | BcOp::GteJumpFalse => {
                    if (self.is_known_i32(lhs) && self.is_known_i32(rhs))
                        || (!self.pc_deopted(pc)
                            && ((self.is_known_i32(lhs) && !self.is_known_number(rhs))
                                || (self.is_known_i32(rhs) && !self.is_known_number(lhs))))
                    {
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
                    if self.is_known_number(lhs)
                        || env.known_numbers.contains(&lhs)
                        || self.is_known_number(rhs)
                        || env.known_numbers.contains(&rhs)
                    {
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
                    // Static disjoint JS type-tag folding (e.g. Absent `undefined === "backward"`
                    // -> `false`!), pruning dead branches & cold local-closure tails at build time!
                    let static_tag = |v: ValueId| -> Option<u8> {
                        if !v.is_valid() {
                            return None;
                        }
                        match self.func.values[v.idx()].ty {
                            ValueType::Undefined => return Some(1),
                            ValueType::Null => return Some(2),
                            ValueType::Bool => return Some(3),
                            ValueType::Int32 | ValueType::Number => return Some(4),
                            ValueType::String => return Some(5),
                            ValueType::Object | ValueType::PlainShape(_) | ValueType::DenseArray => {
                                return Some(6);
                            }
                            ValueType::Any => {}
                        }
                        let di = self.func.values[v.idx()].def_inst;
                        if di == crate::ir::InstId::INVALID {
                            return None;
                        }
                        match self.func.insts[di.idx()].op {
                            Op::ConstTagged(bits) => {
                                let tv = Value::from_bits(bits);
                                if tv.is_undefined() {
                                    Some(1)
                                } else if tv.is_null() {
                                    Some(2)
                                } else if tv.as_bool().is_some() {
                                    Some(3)
                                } else if tv.as_number().is_some() {
                                    Some(4)
                                } else if tv.is_str() {
                                    Some(5)
                                } else if tv.is_obj() {
                                    Some(6)
                                } else {
                                    None
                                }
                            }
                            Op::BoxBool { .. }
                            | Op::GenericNot { .. }
                            | Op::GenericEq { .. }
                            | Op::GenericNeq { .. }
                            | Op::GenericStrictEq { .. }
                            | Op::GenericStrictNeq { .. }
                            | Op::GenericLt { .. }
                            | Op::GenericLte { .. }
                            | Op::GenericGt { .. }
                            | Op::GenericGte { .. }
                            | Op::GenericIn { .. }
                            | Op::GenericInstanceof { .. } => Some(3),
                            Op::BoxI32 { .. } | Op::BoxF64 { .. } | Op::UshrI32ToVal { .. } => {
                                Some(4)
                            }
                            Op::LoadConstStr { .. }
                            | Op::ConcatStr { .. }
                            | Op::GenericTypeof { .. } => Some(5),
                            Op::NewObjectLiteral { .. }
                            | Op::NewObject
                            | Op::NewEmptyArray
                            | Op::NewArray { .. }
                            | Op::CreateClosure { .. }
                            | Op::BoxObjPtr { .. } => Some(6),
                            _ => None,
                        }
                    };
                    if let (Some(tl), Some(tr)) = (static_tag(lhs), static_tag(rhs)) {
                        if tl != tr {
                            let is_neq = matches!(op, BcOp::StrictNeq | BcOp::StrictNeqJumpFalse);
                            return self.func.push_inst(bb, Op::ConstBool(is_neq), pc_u32).1;
                        }
                    }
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
        let rel_prims_only = is_rel && self.can_speculate() && !self.pc_deopted(pc) && !both_prims;
        let deopt = if self.can_speculate() && !self.pc_deopted(pc) {
            self.make_deopt(ch, bc_bb, pc, env)
        } else {
            DeoptId::NONE
        };
        if is_loose_eq && !loose_pure_nullish && !both_prims {
            if self.can_speculate() && !self.pc_deopted(pc) {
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
        // `None` = no callee guard (Source 1 proto-epoch pinned),
        // `Some(0)` = `GuardClosureChunk`,
        // `Some(exact_bits)` = `GuardExactBits` (Source 0 closure-identity specialization!).
        let mut guard_callee_bits: Option<u64> = None;
        let mut known_this_shape: Option<u32> = None;
        let mut pinned_uv_ids: Option<Vec<u32>> = None;
        let mut pinned_fn_root: Option<Value> = None;

        // Source 0: Closure-Identity Specialization (`known_const_objs[callee_val]`):
        // Resolves exact live closure OIDs through closed upvalues & constant object property
        // chains (e.g. `shape[k]._zod.run` -> `e._zod.parse` / `n` / `p._zod.check`, middleware
        // pipelines, parser combinators), guarded dynamically by a single 1-insn `GuardExactBits`!
        if !self.pc_deopted(call_pc) {
            if let Some(&callee_oid) = self.known_const_objs.get(&callee_val) {
                if let Some(obj) = self.vm.heap.objects.get(callee_oid as usize) {
                    if (obj.flags & FLAG_GC_FREE) == 0 && obj.kind == ObjKind::Closure {
                        if let Some(cl) = self.vm.heap.closures.get(obj.extra as usize) {
                            let cidx = cl.chunk_idx as usize;
                            if !self.vm.is_request_chunk(cidx)
                                && cidx != caller_chunk_idx
                                && cidx != self.root_chunk_idx
                            {
                                target_chunk = Some(cidx);
                                guard_callee_bits =
                                    Some(Value::from_obj_id(callee_oid).bits());
                                if is_method {
                                    known_this_shape = env.known_shapes.get(&this_val).copied();
                                }
                                if !cl.upvalues.is_empty() {
                                    pinned_uv_ids = Some(cl.upvalues.clone());
                                }
                                pinned_fn_root = Some(Value::from_obj_id(callee_oid));
                            }
                        }
                    }
                }
            }
        }

        if target_chunk.is_none() && is_method {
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
        let Some(raw_callee_ch) = self.vm.program.chunks.get(callee_idx) else {
            return Ok(None);
        };
        let has_uvs = !raw_callee_ch.upvalues.is_empty();
        let raw_op_cap = if guard_callee_bits.is_some_and(|b| b != 0) {
            MAX_TURBO_INLINE_EXACT_CALLEE_OPS
        } else {
            MAX_TURBO_INLINE_CALLEE_OPS
        };
        if raw_callee_ch.code.is_empty()
            || raw_callee_ch.code.len() > raw_op_cap
            || (raw_callee_ch.max_regs as usize) > MAX_TURBO_REGS
            || (!use_dynamic_uv
                && raw_callee_ch.upvalues.len() != pinned_uv_ids.as_ref().map_or(0, |v| v.len()))
            || raw_callee_ch.is_async
            || raw_callee_ch.is_generator
            || raw_callee_ch.is_class_ctor
            || raw_callee_ch.is_derived_ctor
            || raw_callee_ch.has_rest_param
            || raw_callee_ch.uses_arguments
        {
            return Ok(None);
        }

        // Constant Small-Array `for..of` Unrolling: if `raw_callee_ch` iterates over a parameter
        // backed by a known constant hole-free dense `ObjKind::Array` (`len <= 4`) with unmodified
        // `Array.prototype[Symbol.iterator]`, unroll `for..of` straight-line into an acyclic chunk!
        // If `IterInit` is NOT unrollable, fall through to cold non-entry FrontierCut (e.g. cold
        // slow-path iterators behind a guard branch like length-limit wrappers!).
        let mut unrolled_chunk: Option<Chunk> = None;
        let mut unrolled_arr_guard: Option<(ValueId, u32, usize)> = None;
        if raw_callee_ch.code.iter().any(|i| i.op == BcOp::IterInit) {
            if !self.pc_deopted(call_pc)
                && self.vm.array_iter_clean_epoch == self.vm.proto_epoch
            {
                for (p, &av) in arg_vals
                    .iter()
                    .enumerate()
                    .take(raw_callee_ch.param_count as usize)
                {
                    let Some(&arr_oid) = self.known_const_objs.get(&av) else {
                        continue;
                    };
                    let Some(&aobj) = self.vm.heap.objects.get(arr_oid as usize) else {
                        continue;
                    };
                    if (aobj.flags & FLAG_GC_FREE) != 0 || aobj.kind != ObjKind::Array {
                        continue;
                    }
                    if self.vm.heap.array_sparse_lengths.contains_key(&arr_oid) {
                        continue;
                    }
                    let Some(elems) = self.vm.heap.arrays.get(aobj.extra as usize) else {
                        continue;
                    };
                    if elems.len() > 4 || elems.iter().any(|&e| e == Value::EMPTY) {
                        continue;
                    }
                    if let Some(uch) = try_unroll_const_for_of(raw_callee_ch, p, elems.len()) {
                        unrolled_arr_guard = Some((av, arr_oid, elems.len()));
                        unrolled_chunk = Some(uch);
                        break;
                    }
                }
            }
        }
        let callee_ch: &Chunk = unrolled_chunk.as_ref().unwrap_or(raw_callee_ch);
        let max_ops = if unrolled_chunk.is_some() {
            raw_op_cap * 2
        } else {
            raw_op_cap
        };
        if callee_ch.code.len() > max_ops
            || self.inlined_ops + callee_ch.code.len() > MAX_TURBO_INLINE_BUDGET
        {
            return Ok(None);
        }

        let mut callee_uses_this = false;
        let mut has_cut_op = false;
        for &ci in &callee_ch.code {
            if is_cold_cut_instr(ci) {
                has_cut_op = true;
                continue;
            }
            if is_unsupported_local_closure(self.vm, callee_ch, has_uvs, ci) {
                has_cut_op = true;
                continue;
            }
            if is_hard_unsupported_op(ci.op) {
                return Ok(None);
            }
            if ci.op == BcOp::LoadThis {
                callee_uses_this = true;
            }
            if pinned_uv_ids.is_some() && !use_dynamic_uv && ci.op == BcOp::SetUpvalue {
                return Ok(None);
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

        let icfg = analyze_bc_cfg(self.vm, callee_ch);
        let (cut_bb, cut_reachable, any_cut) = if has_cut_op {
            match compute_handler_frontier_cuts(self.vm, callee_ch, &icfg, has_uvs) {
                Some(v) => v,
                None => return Ok(None),
            }
        } else {
            (vec![false; icfg.leaders.len()], vec![true; icfg.leaders.len()], false)
        };

        // Allow inlining small (`<= 48` ops), strictly read-only loop helpers (`Q`, `to`, `find`)
        // whose entry block is NOT a loop header by emitting `GcSafepoint { deopt }` at loop headers!
        let has_callee_loop = icfg.is_loop_header.iter().any(|&h| h);
        if has_callee_loop {
            if icfg.is_loop_header.first().copied().unwrap_or(false)
                || callee_ch.code.len() > 48
                || any_cut
                || !is_pure_readonly_chunk(callee_ch)
            {
                return Ok(None);
            }
        }

        // Snapshot `TurboFunc` & builder state before lowering when we may need to roll back
        // (reachable FrontierCut after side effect, pure-readonly loop with impure call, or
        // unrolled `for..of` array-mutation audit!).
        let need_rollback =
            any_cut || has_callee_loop || unrolled_arr_guard.is_some_and(|(_, _, len)| len > 0);
        let blocks_before_callee = self.func.blocks.len();
        let rb = need_rollback.then(|| {
            (
                self.func.blocks.len(),
                self.func.insts.len(),
                self.func.values.len(),
                self.func.value_pool.len(),
                self.func.shape_cases.len(),
                self.func.deopts.len(),
                self.func.deopt_mat_plans.len(),
                self.func.blocks[cur_bb.idx()].insts.len(),
                self.inlined_ops,
                self.embedded_roots.len(),
                env.clone(),
            )
        });

        if let Some(root_v) = pinned_fn_root {
            self.embedded_roots.push(root_v);
        }

        let pc_u32 = call_pc as u32;
        let deopt = if let Some((pre_pc, pre_vregs, pre_this)) = pre_alloc_ckpt {
            self.make_deopt_explicit(caller_ch, caller_bc_bb, pre_pc, pre_vregs, pre_this)
        } else {
            self.make_deopt(caller_ch, caller_bc_bb, call_pc, env)
        };

        // Emit callee guard if needed (`Some(0)` => `GuardClosureChunk`, `Some(bits)` => `GuardExactBits`).
        let mut dynamic_closure_ptr = ValueId::INVALID;
        if let Some(exact_bits) = guard_callee_bits {
            if exact_bits != 0 {
                self.func.push_inst(
                    cur_bb,
                    Op::GuardExactBits {
                        val: callee_val,
                        expected: exact_bits,
                        deopt,
                    },
                    pc_u32,
                );
            } else {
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

        // Emit entry guards for unrolled `for..of` (exact array identity, dense, clean iterator
        // epoch, and exact length == `arr_len`!) before entering `iblocks[0]`.
        let mut unrolled_arr_ptr = ValueId::INVALID;
        if let Some((arr_val, arr_oid, arr_len)) = unrolled_arr_guard {
            self.func.push_inst(
                cur_bb,
                Op::GuardExactBits {
                    val: arr_val,
                    expected: Value::from_obj_id(arr_oid).bits(),
                    deopt,
                },
                pc_u32,
            );
            let arr_ptr = self.ensure_obj_ptr(cur_bb, arr_val, deopt, pc_u32, env);
            if !env.known_dense_arrays.contains(&arr_ptr) {
                self.func.push_inst(
                    cur_bb,
                    Op::GuardDenseArray {
                        obj_ptr: arr_ptr,
                        deopt,
                    },
                    pc_u32,
                );
                env.known_dense_arrays.push(arr_ptr);
            }
            unrolled_arr_ptr = arr_ptr;
            self.ensure_proto_epoch(cur_bb, deopt, pc_u32, env);
            self.func.push_inst(
                cur_bb,
                Op::GuardArrayLen {
                    obj_ptr: arr_ptr,
                    expected_len: arr_len as u32,
                    deopt,
                },
                pc_u32,
            );
            self.func.push_inst(
                cur_bb,
                Op::Jump {
                    target: iblocks[0],
                    args: ValueRange::EMPTY,
                },
                pc_u32,
            );
        } else {
            // Jump from current caller block into callee entry block.
            self.func.push_inst(
                cur_bb,
                Op::Jump {
                    target: iblocks[0],
                    args: ValueRange::EMPTY,
                },
                pc_u32,
            );
        }

        let mut callee_entry_vregs = vec![self.undef_val; callee_ch.max_regs as usize];
        for p in 0..(callee_ch.param_count as usize).min(callee_ch.max_regs as usize) {
            callee_entry_vregs[p] = arg_vals.get(p).copied().unwrap_or(self.undef_val);
        }

        let prev_depth = self.inline_depth;
        let prev_in_ro_loop = self.in_readonly_loop_inline;
        let prev_needs_rb = self.inline_needs_rollback;
        let prev_deopt = self.inline_deopt_id;
        let prev_can_deopt = self.can_deopt_inline;
        let prev_ckpt_arrays = std::mem::take(&mut self.inline_ckpt_fresh_arrays);
        let prev_ckpt_fresh_elems = self.inline_ckpt_arrays_only_fresh_elems;
        self.inline_depth += 1;
        if has_callee_loop {
            self.in_readonly_loop_inline = true;
        }
        if need_rollback {
            self.inline_needs_rollback = true;
        }
        if prev_depth == 0 {
            self.inline_deopt_id = deopt;
            self.can_deopt_inline = true;
            self.inline_ckpt_arrays_only_fresh_elems = true;
            if let Some((pre_pc, _, _)) = pre_alloc_ckpt {
                // Collect every fresh `NewEmptyArray`/`NewArray` allocated in `[pre_pc..call_pc)`
                // that is passed directly (or inside a fresh `NewObjectLiteral`) into this call.
                let mut fresh_arrs = Vec::new();
                let mut collect_arr = |v: ValueId| {
                    if !v.is_valid() {
                        return;
                    }
                    let di = self.func.values[v.idx()].def_inst;
                    if di == crate::ir::InstId::INVALID {
                        return;
                    }
                    let inst = &self.func.insts[di.idx()];
                    if (inst.bytecode_pc as usize) < pre_pc
                        || (inst.bytecode_pc as usize) >= call_pc
                    {
                        return;
                    }
                    match inst.op {
                        Op::NewEmptyArray | Op::NewArray { .. } => {
                            if !fresh_arrs.contains(&v) {
                                fresh_arrs.push(v);
                            }
                        }
                        Op::NewObjectLiteral { fields, .. } => {
                            for &fv in self.func.value_list(fields) {
                                if fv.is_valid() {
                                    let fdi = self.func.values[fv.idx()].def_inst;
                                    if fdi != crate::ir::InstId::INVALID {
                                        let finst = &self.func.insts[fdi.idx()];
                                        if (finst.bytecode_pc as usize) >= pre_pc
                                            && (finst.bytecode_pc as usize) < call_pc
                                            && matches!(
                                                finst.op,
                                                Op::NewEmptyArray | Op::NewArray { .. }
                                            )
                                            && !fresh_arrs.contains(&fv)
                                        {
                                            fresh_arrs.push(fv);
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                };
                for &av in arg_vals {
                    collect_arr(av);
                }
                self.inline_ckpt_fresh_arrays = fresh_arrs;
            }
        } else {
            self.inline_ckpt_fresh_arrays = prev_ckpt_arrays.clone();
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
        let mut ro_param_const_obj: Vec<Option<u32>> = vec![None; callee_ch.param_count as usize];
        {
            let mut rbuf = Vec::with_capacity(6);
            let mut wbuf = Vec::with_capacity(2);
            for (p, &av) in arg_vals
                .iter()
                .enumerate()
                .take(callee_ch.param_count as usize)
            {
                if let Some(&oid) = self.known_const_objs.get(&av) {
                    let pr = p as u16;
                    let mut written = false;
                    for &ci in &callee_ch.code {
                        bc_reads_writes(ci, &mut rbuf, &mut wbuf);
                        if wbuf.contains(&pr) {
                            written = true;
                            break;
                        }
                    }
                    if !written {
                        ro_param_const_obj[p] = Some(oid);
                    }
                }
            }
        }

        let entry_can_deopt = if prev_depth == 0 { true } else { prev_can_deopt };
        let mut can_deopt_in = vec![entry_can_deopt; inb];
        let mut keep_shapes_in = vec![true; inb];
        let mut proto_checked_in = vec![env.proto_epoch_checked; inb];
        let mut cont_can_deopt = entry_can_deopt;
        let mut cont_keep_shapes = true;
        let mut live_cut_failed = false;

        // Track actual SSA-level reachability of `iblocks` and perform build-time trivial-phi
        // collapse (`param_single_val`) on acyclic callees so unmodified parameters (like `payload`
        // across branches) and never-assigned locals (`let d;` -> `undefined`) flow directly into
        // downstream blocks without losing `ValueType`, `known_shapes`, or `lit_shapes`!
        let mut ssa_reached = vec![false; inb];
        if inb > 0 {
            ssa_reached[0] = true;
        }
        let mut param_single_val: Vec<Vec<Option<ValueId>>> = (0..inb)
            .map(|i| vec![None; icfg.live_in_vecs[i].len()])
            .collect();
        let bb_to_bi: FxHashMap<BlockId, usize> = iblocks
            .iter()
            .enumerate()
            .map(|(i, &bb)| (bb, i))
            .collect();

        for &bi in &postorder {
            let bb = iblocks[bi];
            if !cut_reachable[bi] || !ssa_reached[bi] {
                self.func.blocks[bb.idx()].is_cold = true;
                self.func.push_inst(bb, Op::ReturnUndefined, pc_u32);
                continue;
            }
            if cut_bb[bi] {
                if !can_deopt_in[bi] {
                    live_cut_failed = true;
                    break;
                }
                self.func.blocks[bb.idx()].is_cold = true;
                self.func
                    .push_inst(bb, Op::Deopt { deopt: self.inline_deopt_id }, pc_u32);
                continue;
            }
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
                    let pv = if !has_callee_loop {
                        match param_single_val[bi][pi] {
                            Some(sv) if sv.is_valid() => sv,
                            _ => self.func.blocks[bb.idx()].params[pi],
                        }
                    } else {
                        self.func.blocks[bb.idx()].params[pi]
                    };
                    v[vr as usize] = pv;
                    if let Some(Some((sh, ptr_opt))) = ro_param_shape.get(vr as usize).copied() {
                        blk_shapes.insert(pv, sh);
                        if let Some(ptr) = ptr_opt {
                            blk_ptrs.insert(pv, ptr);
                        }
                    }
                    if let Some(Some(oid)) = ro_param_const_obj.get(vr as usize).copied() {
                        self.known_const_objs.insert(pv, oid);
                    }
                }
                v
            };
            let mut blk_dense = Vec::new();
            if unrolled_arr_ptr.is_valid() {
                blk_dense.push(unrolled_arr_ptr);
            }
            let mut cenv = LowerEnv {
                vregs,
                this_val,
                known_shapes: blk_shapes,
                known_ptrs: blk_ptrs,
                known_const_atoms: FxHashMap::default(),
                known_dense_arrays: blk_dense,
                known_strs: self
                    .block_known_strs
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_numbers: self
                    .block_known_numbers
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_bigints: self
                    .block_known_bigints
                    .get(&bb)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default(),
                known_bigint_own_inline: self
                    .block_known_bigint_props
                    .get(&bb)
                    .cloned()
                    .unwrap_or_default(),
                proto_epoch_checked: proto_checked_in[bi],
                linked_get_prop: FxHashMap::default(),
            };
            if has_callee_loop && icfg.is_loop_header[bi] {
                self.func
                    .push_inst(bb, Op::GcSafepoint { deopt: self.inline_deopt_id }, pc_u32);
            }
            let start = icfg.leaders[bi];
            let end = icfg.block_ends[bi];
            let shapes_before = cenv.known_shapes.len();
            let blocks_before_blk = self.func.blocks.len();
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
            // Mark every `iblocks[s]` actually targeted by `bb` (or any sub-block spawned while
            // lowering `bb`, e.g. nested inlines or shape splits) as SSA-reachable, and record
            // whether every incoming edge passes the exact same `ValueId` for each `BlockParam`!
            let mark_succ = |tgt: BlockId,
                             args: ValueRange,
                             reached: &mut [bool],
                             single_val: &mut [Vec<Option<ValueId>>],
                             pool: &[ValueId]| {
                if let Some(&sbi) = bb_to_bi.get(&tgt) {
                    reached[sbi] = true;
                    if args.len > 0 {
                        let s = args.start as usize;
                        let slice = &pool[s..s + args.len as usize];
                        for (pi, &av) in slice.iter().enumerate() {
                            if pi < single_val[sbi].len() {
                                match single_val[sbi][pi] {
                                    None => single_val[sbi][pi] = Some(av),
                                    Some(prev) if prev == av => {}
                                    Some(_) => single_val[sbi][pi] = Some(ValueId::INVALID),
                                }
                            }
                        }
                    }
                }
            };
            for bidx in std::iter::once(bb.idx()).chain(blocks_before_blk..self.func.blocks.len()) {
                if let Some(&last_iid) = self.func.blocks[bidx].insts.last() {
                    match self.func.insts[last_iid.idx()].op {
                        Op::Jump { target, args } => mark_succ(
                            target,
                            args,
                            &mut ssa_reached,
                            &mut param_single_val,
                            &self.func.value_pool,
                        ),
                        Op::Branch {
                            then_bb,
                            then_args,
                            else_bb,
                            else_args,
                            ..
                        } => {
                            mark_succ(
                                then_bb,
                                then_args,
                                &mut ssa_reached,
                                &mut param_single_val,
                                &self.func.value_pool,
                            );
                            mark_succ(
                                else_bb,
                                else_args,
                                &mut ssa_reached,
                                &mut param_single_val,
                                &self.func.value_pool,
                            );
                        }
                        Op::ShapeSwitch {
                            cases,
                            default_bb,
                            default_args,
                            ..
                        } => {
                            let cstart = cases.start as usize;
                            let clen = cases.len as usize;
                            for ci in cstart..cstart + clen {
                                let c = self.func.shape_cases[ci];
                                mark_succ(
                                    c.target,
                                    c.args,
                                    &mut ssa_reached,
                                    &mut param_single_val,
                                    &self.func.value_pool,
                                );
                            }
                            mark_succ(
                                default_bb,
                                default_args,
                                &mut ssa_reached,
                                &mut param_single_val,
                                &self.func.value_pool,
                            );
                        }
                        _ => {}
                    }
                }
            }
            let blk_can_deopt_out = self.can_deopt_inline;
            let blk_keep_shapes_out = keep_shapes_in[bi]
                && (shapes_before == 0 || !cenv.known_shapes.is_empty())
                && (cenv.proto_epoch_checked || !proto_checked_in[bi]);
            let blk_proto_out = cenv.proto_epoch_checked;
            for &s in &icfg.succs[bi] {
                if ssa_reached[s] {
                    can_deopt_in[s] &= blk_can_deopt_out;
                    keep_shapes_in[s] &= blk_keep_shapes_out;
                    proto_checked_in[s] &= blk_proto_out;
                }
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
        if has_callee_loop && !cont_can_deopt {
            live_cut_failed = true;
        }

        // Soundness audit for unrolled `for..of` (`arr_len > 0`): verify no reachable instruction
        // inside the unrolled callee can mutate `arr_oid` (its length or elements)!
        let mut unroll_audit_failed = false;
        if !live_cut_failed {
            if let Some((_arr_val, arr_oid, arr_len)) = unrolled_arr_guard {
                // Verify `arr_oid` itself carries no custom own accessors or non-standard shape.
                let arr_has_own_acc = !self.vm.heap.accessors.is_empty()
                    && self
                        .vm
                        .heap
                        .objects
                        .get(arr_oid as usize)
                        .is_some_and(|o| {
                            self.vm.heap.shapes.get(o.shape).has_own_accessor
                        });
                if arr_has_own_acc {
                    unroll_audit_failed = true;
                } else if arr_len > 0 {
                    // BFS over actually-reachable SSA blocks inside the inlined callee (stopping at `cont_bb`).
                    let mut vis: rustc_hash::FxHashSet<BlockId> = rustc_hash::FxHashSet::default();
                    let mut q = vec![iblocks[0]];
                    vis.insert(iblocks[0]);
                    let is_fresh_local_arr = |v: ValueId| -> bool {
                        let is_fresh_arr_def = |val: ValueId| -> bool {
                            val.is_valid()
                                && self.func.values[val.idx()].def_inst
                                    != crate::ir::InstId::INVALID
                                && matches!(
                                    self.func.insts[self.func.values[val.idx()].def_inst.idx()].op,
                                    Op::NewEmptyArray | Op::NewArray { .. }
                                )
                        };
                        if is_fresh_arr_def(v) {
                            return true;
                        }
                        if v.is_valid()
                            && self.func.values[v.idx()].def_inst != crate::ir::InstId::INVALID
                        {
                            if let Op::LoadOwnInline { obj_ptr, byte_off } =
                                self.func.insts[self.func.values[v.idx()].def_inst.idx()].op
                            {
                                let slot = ((byte_off - 16) / 8) as usize;
                                if obj_ptr.is_valid()
                                    && self.func.values[obj_ptr.idx()].def_inst
                                        != crate::ir::InstId::INVALID
                                {
                                    if let Op::GuardObjPtr { val: lit_v, .. } =
                                        self.func.insts[self.func.values[obj_ptr.idx()]
                                            .def_inst
                                            .idx()]
                                        .op
                                    {
                                        if lit_v.is_valid()
                                            && self.func.values[lit_v.idx()].def_inst
                                                != crate::ir::InstId::INVALID
                                        {
                                            if let Op::NewObjectLiteral { fields, .. } =
                                                self.func.insts[self.func.values[lit_v.idx()]
                                                    .def_inst
                                                    .idx()]
                                                .op
                                            {
                                                if let Some(&fv) =
                                                    self.func.value_list(fields).get(slot)
                                                {
                                                    return is_fresh_arr_def(fv);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        false
                    };
                    let vm = self.vm;
                    'audit: while let Some(b) = q.pop() {
                        if b == cont_bb {
                            continue;
                        }
                        for &iid in &self.func.blocks[b.idx()].insts {
                            match self.func.insts[iid.idx()].op {
                                // Strict whitelist of JS-reentrancy-free ops that CANNOT invoke
                                // user getters, `valueOf()`, `toString()`, Proxy traps, or
                                // `Array.prototype` setters that mutate the unrolled array!
                                Op::ConstI32(_)
                                | Op::ConstF64(_)
                                | Op::ConstBool(_)
                                | Op::ConstTagged(_)
                                | Op::LoadThis
                                | Op::LoadArg { .. }
                                | Op::LoadConstStr { .. }
                                | Op::LoadUpvalue { .. }
                                | Op::LoadClosedUpvalue { .. }
                                | Op::LoadCalleeUpvalue { .. }
                                | Op::GuardI32 { .. }
                                | Op::GuardNumberAsF64 { .. }
                                | Op::GuardObjPtr { .. }
                                | Op::GuardStr { .. }
                                | Op::GuardShape { .. }
                                | Op::GuardKind { .. }
                                | Op::GuardDenseArray { .. }
                                | Op::GuardArrayLen { .. }
                                | Op::GuardProtoEpoch { .. }
                                | Op::GuardExactBits { .. }
                                | Op::GuardClosureChunk { .. }
                                | Op::GuardCoerciblePrim { .. }
                                | Op::GuardRegExpLastIndexZero { .. }
                                | Op::BoxI32 { .. }
                                | Op::BoxF64 { .. }
                                | Op::BoxBool { .. }
                                | Op::BoxObjPtr { .. }
                                | Op::I32ToF64 { .. }
                                | Op::U32ToF64 { .. }
                                | Op::F64ToI32 { .. }
                                | Op::TruncToI32 { .. }
                                | Op::ToBool { .. }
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
                                | Op::UshrI32ToVal { .. }
                                | Op::BitNotI32 { .. }
                                | Op::CmpI32 { .. }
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
                                | Op::GenericNot { .. }
                                | Op::GenericTypeof { .. }
                                | Op::IsTypeof { .. }
                                | Op::IsNumberPred { .. }
                                | Op::StrictEqConstI32 { .. }
                                | Op::GenericStrictEq { .. }
                                | Op::GenericStrictNeq { .. }
                                | Op::RequireObjectCoercible { .. }
                                | Op::LoadOwnInline { .. }
                                | Op::LoadOwnOverflow { .. }
                                | Op::LoadProtoInline { .. }
                                | Op::LoadProtoOverflow { .. }
                                | Op::LoadArrayLen { .. }
                                | Op::LoadLazyArrayLen { .. }
                                | Op::LoadLazyArrayLenVal { .. }
                                | Op::LoadArrayElem { .. }
                                | Op::LoadLength { .. }
                                | Op::StrCharCodeAt { .. }
                                | Op::NewObject
                                | Op::NewObjectLiteral { .. }
                                | Op::NewEmptyArray
                                | Op::NewArray { .. }
                                | Op::EnsureArrayMaterialized { .. }
                                | Op::CreateClosure { .. }
                                | Op::NewRegExp { .. }
                                | Op::GcSafepoint { .. }
                                | Op::Deopt { .. }
                                | Op::Return { .. }
                                | Op::ReturnUndefined
                                | Op::ThrowJs { .. } => {}
                                Op::GetElemGeneric { .. }
                                    if self.pure_elem_gets.contains(&iid) => {}
                                Op::LoadGlobal { deopt, .. } if deopt.is_some() => {}
                                Op::GenericAdd {
                                    a,
                                    b,
                                    prims_only,
                                    ..
                                }
                                | Op::GenericLt {
                                    a,
                                    b,
                                    prims_only,
                                    ..
                                }
                                | Op::GenericLte {
                                    a,
                                    b,
                                    prims_only,
                                    ..
                                }
                                | Op::GenericGt {
                                    a,
                                    b,
                                    prims_only,
                                    ..
                                }
                                | Op::GenericGte {
                                    a,
                                    b,
                                    prims_only,
                                    ..
                                } if prims_only
                                    || (self.is_coercible_prim(a)
                                        && self.is_coercible_prim(b)) => {}
                                Op::GenericEq { a, b } | Op::GenericNeq { a, b }
                                    if crate::effects::is_null_or_undefined(&self.func, a)
                                        || crate::effects::is_null_or_undefined(&self.func, b)
                                        || (self.is_coercible_prim(a)
                                            && self.is_coercible_prim(b)) => {}
                                Op::CallJs { .. } if self.array_safe_calls.contains(&iid) => {}
                                Op::DefinePropGeneric { obj, .. }
                                    if obj.is_valid()
                                        && self.func.values[obj.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                        && matches!(
                                            self.func.insts[self.func.values[obj.idx()]
                                                .def_inst
                                                .idx()]
                                            .op,
                                            Op::NewObject
                                        ) => {}
                                Op::ObjectSpread { dst, src }
                                    if dst.is_valid()
                                        && self.func.values[dst.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                        && matches!(
                                            self.func.insts[self.func.values[dst.idx()]
                                                .def_inst
                                                .idx()]
                                            .op,
                                            Op::NewObject
                                        )
                                        && self.is_fresh_plain_spread_src(src) => {}
                                Op::StoreArrayElem { obj_ptr, .. } => {
                                    let ok = obj_ptr.is_valid()
                                        && self.func.values[obj_ptr.idx()].def_inst
                                            != crate::ir::InstId::INVALID
                                        && matches!(
                                            self.func.insts[self.func.values[obj_ptr.idx()]
                                                .def_inst
                                                .idx()]
                                            .op,
                                            Op::GuardObjPtr { val, .. } if is_fresh_local_arr(val)
                                        );
                                    if !ok {
                                        unroll_audit_failed = true;
                                        break 'audit;
                                    }
                                }
                                Op::ArrayPush { arr, .. } => {
                                    if !is_fresh_local_arr(arr) {
                                        unroll_audit_failed = true;
                                        break 'audit;
                                    }
                                }
                                Op::StoreOwnInline { obj_ptr, .. }
                                | Op::StoreOwnOverflow { obj_ptr, .. } => {
                                    if obj_ptr == unrolled_arr_ptr {
                                        unroll_audit_failed = true;
                                        break 'audit;
                                    }
                                }
                                Op::CallFastNative {
                                    expected_oid,
                                    this_val: tv,
                                    ..
                                } => {
                                    let safe_readonly = expected_oid == vm.orig_set_has_oid
                                        || expected_oid == vm.orig_map_get_oid
                                        || expected_oid == vm.orig_map_has_oid
                                        || expected_oid == vm.orig_array_is_array_oid
                                        || expected_oid == vm.orig_num_is_integer_oid
                                        || expected_oid == vm.orig_num_is_safe_integer_oid
                                        || expected_oid == vm.orig_num_is_nan_oid
                                        || expected_oid == vm.orig_num_is_finite_oid;
                                    let safe_fresh_push = expected_oid == vm.orig_array_push_oid
                                        && !vm.array_or_obj_proto_has_accessor
                                        && is_fresh_local_arr(tv);
                                    if !safe_readonly && !safe_fresh_push {
                                        unroll_audit_failed = true;
                                        break 'audit;
                                    }
                                }
                                Op::Jump { target, .. } => {
                                    if vis.insert(target) {
                                        q.push(target);
                                    }
                                }
                                Op::Branch {
                                    then_bb, else_bb, ..
                                } => {
                                    if vis.insert(then_bb) {
                                        q.push(then_bb);
                                    }
                                    if vis.insert(else_bb) {
                                        q.push(else_bb);
                                    }
                                }
                                Op::ShapeSwitch {
                                    cases, default_bb, ..
                                } => {
                                    for c in self.func.shape_case_slice(cases) {
                                        if vis.insert(c.target) {
                                            q.push(c.target);
                                        }
                                    }
                                    if vis.insert(default_bb) {
                                        q.push(default_bb);
                                    }
                                }
                                _ => {
                                    unroll_audit_failed = true;
                                    break 'audit;
                                }
                            }
                        }
                    }
                }
            }
        }

        if live_cut_failed || unroll_audit_failed {
            if let Some((
                n_blocks,
                n_insts,
                n_vals,
                n_pool,
                n_cases,
                n_deopts,
                n_mat,
                cur_len,
                prev_inlined_ops,
                prev_roots_len,
                prev_env,
            )) = rb
            {
                self.func.blocks.truncate(n_blocks);
                self.func.insts.truncate(n_insts);
                self.func.values.truncate(n_vals);
                self.func.value_pool.truncate(n_pool);
                self.func.shape_cases.truncate(n_cases);
                self.func.deopts.truncate(n_deopts);
                self.func.deopt_mat_plans.truncate(n_mat);
                self.func.deopt_u32_vregs.truncate(n_deopts);
                self.func.blocks[cur_bb.idx()].insts.truncate(cur_len);
                self.inlined_ops = prev_inlined_ops;
                self.embedded_roots.truncate(prev_roots_len);
                self.known_const_objs.retain(|v, _| v.idx() < n_vals);
                self.lit_shapes.retain(|v, _| v.idx() < n_vals);
                self.last_known_shape.retain(|v, _| v.idx() < n_vals);
                self.fresh_plain_objs.retain(|v| v.idx() < n_vals);
                self.block_known_bigints.retain(|bb, _| bb.idx() < n_blocks);
                self.block_known_numbers.retain(|bb, _| bb.idx() < n_blocks);
                self.block_known_strs.retain(|bb, _| bb.idx() < n_blocks);
                self.block_known_bigint_props
                    .retain(|bb, _| bb.idx() < n_blocks);
                self.unproven_get_prop.retain(|v, _| v.idx() < n_vals);
                self.ssa_get_prop_hint.retain(|v, _| v.idx() < n_vals);
                *env = prev_env;
            }
            self.inline_depth = prev_depth;
            self.in_readonly_loop_inline = prev_in_ro_loop;
            self.inline_needs_rollback = prev_needs_rb;
            self.inline_deopt_id = prev_deopt;
            self.can_deopt_inline = prev_can_deopt;
            self.inline_ckpt_fresh_arrays = prev_ckpt_arrays;
            self.inline_ckpt_arrays_only_fresh_elems = prev_ckpt_fresh_elems;
            return Ok(None);
        }

        let side_effected = !cont_can_deopt;
        self.inline_depth = prev_depth;
        self.in_readonly_loop_inline = prev_in_ro_loop;
        self.inline_needs_rollback = prev_needs_rb;
        self.inline_deopt_id = prev_deopt;
        self.can_deopt_inline = prev_can_deopt && !side_effected;
        if prev_depth == 0 || side_effected {
            self.inline_ckpt_fresh_arrays = if prev_depth == 0 {
                prev_ckpt_arrays
            } else {
                Vec::new()
            };
            self.inline_ckpt_arrays_only_fresh_elems = if prev_depth == 0 {
                prev_ckpt_fresh_elems
            } else {
                false
            };
        } else {
            self.inline_ckpt_fresh_arrays = prev_ckpt_arrays;
        }
        let saved_known_ptrs = env.known_ptrs.clone();
        if side_effected || !cont_keep_shapes {
            Self::invalidate_env_after_arbitrary_js(env);
        }

        // BFS over actually-reachable SSA blocks inside this inlined callee (stopping at `cont_bb`)
        // to perform generic trivial-phi return collapse AND precise shape preservation!
        let mut vis_ssa: rustc_hash::FxHashSet<BlockId> = rustc_hash::FxHashSet::default();
        let mut bfs_q = vec![iblocks[0]];
        vis_ssa.insert(iblocks[0]);
        let mut single_ret_val: Option<ValueId> = None;
        let mut single_ret_conflict = false;
        let mut any_non_jump_to_cont = false;
        let mut callee_may_mutate_shape = false;
        while let Some(b) = bfs_q.pop() {
            if b == cont_bb {
                continue;
            }
            for &iid in &self.func.blocks[b.idx()].insts {
                match self.func.insts[iid.idx()].op {
                    Op::CallJs { .. }
                    | Op::CallSelf { .. }
                    | Op::CallDirectChunk { .. }
                    | Op::ConstructJs { .. }
                    | Op::SetPropGeneric { .. }
                    | Op::SetElemGeneric { .. }
                    | Op::ObjectSpread { .. }
                    | Op::DefinePropGeneric { .. } => {
                        callee_may_mutate_shape = true;
                    }
                    Op::Jump { target, args } => {
                        if target == cont_bb {
                            if args.len == 1 {
                                let rv = self.func.value_list(args)[0];
                                match single_ret_val {
                                    None => single_ret_val = Some(rv),
                                    Some(prev) if prev == rv => {}
                                    Some(_) => single_ret_conflict = true,
                                }
                            } else {
                                any_non_jump_to_cont = true;
                            }
                        } else if vis_ssa.insert(target) {
                            bfs_q.push(target);
                        }
                    }
                    Op::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if then_bb == cont_bb || else_bb == cont_bb {
                            any_non_jump_to_cont = true;
                        }
                        if then_bb != cont_bb && vis_ssa.insert(then_bb) {
                            bfs_q.push(then_bb);
                        }
                        if else_bb != cont_bb && vis_ssa.insert(else_bb) {
                            bfs_q.push(else_bb);
                        }
                    }
                    Op::ShapeSwitch {
                        cases, default_bb, ..
                    } => {
                        for c in self.func.shape_case_slice(cases) {
                            if c.target == cont_bb {
                                any_non_jump_to_cont = true;
                            } else if vis_ssa.insert(c.target) {
                                bfs_q.push(c.target);
                            }
                        }
                        if default_bb == cont_bb {
                            any_non_jump_to_cont = true;
                        } else if vis_ssa.insert(default_bb) {
                            bfs_q.push(default_bb);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Check that no unreachable block inside `blocks_before_callee..` targets `cont_bb` via
        // non-Jump, and if every reachable return passes the EXACT SAME `ValueId` `rv`, collapse
        // the trivial return phi directly to `rv`!
        let mut all_cont_jumps = Vec::new();
        for bidx in blocks_before_callee..self.func.blocks.len() {
            if let Some(&last_iid) = self.func.blocks[bidx].insts.last() {
                match self.func.insts[last_iid.idx()].op {
                    Op::Jump { target, .. } if target == cont_bb => {
                        all_cont_jumps.push(last_iid);
                    }
                    Op::Branch {
                        then_bb, else_bb, ..
                    } if then_bb == cont_bb || else_bb == cont_bb => {
                        any_non_jump_to_cont = true;
                    }
                    Op::ShapeSwitch {
                        cases, default_bb, ..
                    } if default_bb == cont_bb
                        || self
                            .func
                            .shape_case_slice(cases)
                            .iter()
                            .any(|c| c.target == cont_bb) =>
                    {
                        any_non_jump_to_cont = true;
                    }
                    _ => {}
                }
            }
        }
        if !any_non_jump_to_cont && !single_ret_conflict {
            if let Some(rv) = single_ret_val {
                if rv.is_valid() {
                    self.func.blocks[cont_bb.idx()].params.clear();
                    for jiid in all_cont_jumps {
                        self.func.insts[jiid.idx()].op = Op::Jump {
                            target: cont_bb,
                            args: ValueRange::EMPTY,
                        };
                    }
                    if let Some(&sh) = self.lit_shapes.get(&rv) {
                        if self.inline_depth == 0 {
                            // Guarded speculative hint for cold blocks (always verified by
                            // `GuardObjPtr + GuardShape` when used -> 100% sound even if a cold
                            // error branch inside the callee contained a `CallJs`!).
                            self.vreg_lit_shapes.insert(ins.dst, sh);
                        }
                        if !callee_may_mutate_shape {
                            env.known_shapes.insert(rv, sh);
                            if let Some(&ptr) = saved_known_ptrs.get(&rv) {
                                env.known_ptrs.insert(rv, ptr);
                            }
                        }
                    }
                    return Ok(Some((cont_bb, rv)));
                }
            }
        }

        // Fallback when multiple distinct SSA values are returned: if every reachable return edge
        // into `cont_bb` returns a value with the exact same known read-only shape & ObjPtr,
        // propagate its shape & ObjPtr onto `ret_param` and `vreg_lit_shapes[ins.dst]`.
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
        for &b in &vis_ssa {
            if b == cont_bb {
                continue;
            }
            if let Some(&last_iid) = self.func.blocks[b.idx()].insts.last() {
                if let Op::Jump { target, args } = self.func.insts[last_iid.idx()].op {
                    if target == cont_bb && args.len == 1 {
                        saw_ret = true;
                        let rv = self.func.value_list(args)[0];
                        let pair_opt = ro_val_map.get(&rv).copied().or_else(|| {
                            if !callee_may_mutate_shape {
                                self.lit_shapes
                                    .get(&rv)
                                    .and_then(|&sh| saved_known_ptrs.get(&rv).map(|&ptr| (sh, ptr)))
                            } else {
                                None
                            }
                        });
                        if let Some(pair) = pair_opt {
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

#[inline]
fn is_string_only_method(name: &str) -> bool {
    matches!(
        name,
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
                if src < aliases.len() && dst < aliases.len() && dst != reg as usize {
                    aliases[dst] = aliases[src];
                }
            }
            BcOp::GetProp => {
                let obj = i.a as usize;
                if obj < aliases.len()
                    && aliases[obj]
                    && ch
                        .prop_ic_atom_opt(i.b as usize)
                        .is_some_and(|atom| is_string_only_method(vm.interner.resolve(atom)))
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

/// Returns `true` iff EVERY bytecode op in `ch` is statically guaranteed NEVER to mutate any
/// dense `ObjKind::Array`'s length, elements, sparsity, or `proto_epoch` (e.g. cold helper loops
/// that only read arrays and write non-`"length"` named object properties without accessors).
fn chunk_cannot_mutate_array_elems(vm: &Vm, ch: &Chunk) -> bool {
    ch.code.iter().all(|ins| match ins.op {
        BcOp::Move
        | BcOp::LoadUndefined
        | BcOp::LoadNull
        | BcOp::LoadBool
        | BcOp::LoadInt
        | BcOp::LoadConst
        | BcOp::LoadThis
        | BcOp::GetGlobal
        | BcOp::GetUpvalue
        | BcOp::CloseUpvalues
        | BcOp::Add
        | BcOp::AddIntImm
        | BcOp::Sub
        | BcOp::Mul
        | BcOp::Div
        | BcOp::Mod
        | BcOp::Neg
        | BcOp::Inc
        | BcOp::Dec
        | BcOp::BitAnd
        | BcOp::BitOr
        | BcOp::BitXor
        | BcOp::Shl
        | BcOp::Shr
        | BcOp::Ushr
        | BcOp::BitNot
        | BcOp::Not
        | BcOp::Typeof
        | BcOp::TypeofGlobal
        | BcOp::Eq
        | BcOp::Neq
        | BcOp::StrictEq
        | BcOp::StrictNeq
        | BcOp::Lt
        | BcOp::Lte
        | BcOp::Gt
        | BcOp::Gte
        | BcOp::In
        | BcOp::GetProp
        | BcOp::GetElem
        | BcOp::GetLength
        | BcOp::NewObject
        | BcOp::NewObjectLiteral
        | BcOp::NewArray
        | BcOp::ConcatStr
        | BcOp::Jump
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
        | BcOp::Throw => true,
        BcOp::SetProp => ch.prop_ics.get(ins.b as usize).is_some_and(|ic| {
            let name = vm.interner.resolve(ic.atom);
            name != "length"
                && !name.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                && !SsaBuilder::has_accessor_in_chain(vm, vm.heap.array_proto, ic.atom)
        }),
        _ => false,
    })
}

/// Returns `true` iff EVERY `BcOp::SetProp` in `ch` ONLY mutates a named data property on an
/// object loaded directly from `param 0` via `BcOp::GetElem` (with no calls, global/upvalue
/// writes, `SetElem`, or prototype setters) — e.g. cold helper loops that annotate newly pushed
/// items of a fresh local array (`for (let t = r; t < e.length; t++) (o = e[t]).schema ??= i`).
/// Rollback-safe whenever `param 0` is a fresh local array containing only fresh local objects!
fn chunk_only_mutates_arg0_elem_props(vm: &Vm, ch: &Chunk) -> bool {
    if ch.param_count == 0 || !chunk_cannot_mutate_array_elems(vm, ch) {
        return false;
    }
    let mut arg0_regs = [false; 256];
    let mut elem_regs = [false; 256];
    arg0_regs[0] = true;
    for ins in &ch.code {
        let dst = ins.dst as usize;
        match ins.op {
            BcOp::Move => {
                let src = ins.a as usize;
                if src < 256 && dst < 256 {
                    arg0_regs[dst] = arg0_regs[src];
                    elem_regs[dst] = elem_regs[src];
                }
            }
            BcOp::GetElem => {
                let obj = ins.a as usize;
                if dst < 256 {
                    elem_regs[dst] = obj < 256 && arg0_regs[obj];
                    arg0_regs[dst] = false;
                }
            }
            BcOp::SetProp => {
                let obj = ins.dst as usize;
                if obj >= 256 || !elem_regs[obj] {
                    return false;
                }
                let ok_prop = ch.prop_ics.get(ins.b as usize).is_some_and(|ic| {
                    let name = vm.interner.resolve(ic.atom);
                    name != "__proto__"
                        && !name.starts_with("__kodra_priv_")
                        && !SsaBuilder::has_accessor_in_chain(vm, vm.heap.object_proto, ic.atom)
                });
                if !ok_prop {
                    return false;
                }
            }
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
            | BcOp::Throw => {}
            _ => {
                if dst < 256 {
                    arg0_regs[dst] = false;
                    elem_regs[dst] = false;
                }
            }
        }
    }
    true
}

/// Silence unused helper warning if `PicEntry` / `PropIc` are inspected externally.
#[allow(dead_code)]
fn _touch_types(_: Option<PicEntry>, _: Option<PropIc>) {}

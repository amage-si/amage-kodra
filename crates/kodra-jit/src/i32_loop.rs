use crate::pic;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{types, Block, FuncRef, InstBuilder, Value as ClVal};
use cranelift_frontend::{FunctionBuilder, Variable};
use kodra_bytecode::{Chunk, Instr, Op};
use rustc_hash::FxHashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WrapReduceOp {
    Add,
    Xor,
    Or,
    And,
}

impl WrapReduceOp {
    #[inline]
    fn identity(self) -> i32 {
        match self {
            Self::Add | Self::Xor | Self::Or => 0,
            Self::And => -1,
        }
    }

    #[inline]
    fn emit(self, b: &mut FunctionBuilder, lhs: ClVal, rhs: ClVal) -> ClVal {
        match self {
            Self::Add => b.ins().iadd(lhs, rhs),
            Self::Xor => b.ins().bxor(lhs, rhs),
            Self::Or => b.ins().bor(lhs, rhs),
            Self::And => b.ins().band(lhs, rhs),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WrapReduction {
    pub acc_reg: u16,
    pub op: WrapReduceOp,
    pub op_pc: usize,
    pub rhs_reg: u16,
    pub copy_pc: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct CountedI32Loop {
    pub hdr_pc: usize,
    pub back_pc: usize,
    pub exit_pc: usize,
    pub idx_reg: u16,
    pub limit_reg: u16,
    pub inc_pc: usize,
    pub dead_pcs: Vec<bool>,
    pub reductions: Vec<WrapReduction>,
}

/// Exact conservative liveness: returns `true` if `reg` may be read at or after `start_pc`
/// along any control-flow path before being unconditionally overwritten.
fn is_reg_live_at(chunk: &Chunk, start_pc: usize, reg: u16) -> bool {
    let code_len = chunk.code.len();
    if start_pc >= code_len {
        return false;
    }
    let mut visited = vec![false; code_len];
    let mut stack = vec![start_pc];
    visited[start_pc] = true;

    while let Some(pc) = stack.pop() {
        let ins = chunk.code[pc];
        if pic::instr_reads_reg(ins, reg) {
            return true;
        }
        if pic::instr_writes_reg(ins) == Some(reg) {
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
            Op::Return | Op::ReturnUndefined | Op::Throw => {}
            _ => push_next(pc + 1),
        }
    }
    false
}

fn is_non_bailing_pure_i32_op(ins: Instr, bitwise_only_regs: &[bool]) -> bool {
    match ins.op {
        Op::LoadInt
        | Op::LoadUndefined
        | Op::Move
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::BitNot => true,
        Op::Add | Op::Sub | Op::AddIntImm => {
            bitwise_only_regs.get(ins.dst as usize).copied().unwrap_or(false)
        }
        _ => false,
    }
}

/// Detects a simple single-block counted `i32` loop starting at `hdr_pc` eligible for
/// overflow-free `Inc`, 4x unrolling, and wrapping associative reduction splitting.
pub(crate) fn detect_counted_i32_loop(
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    bitwise_only_regs: &[bool],
    hdr_pc: usize,
) -> Option<CountedI32Loop> {
    let hdr = *chunk.code.get(hdr_pc)?;
    if hdr.op != Op::LtJumpFalse {
        return None;
    }
    let idx_reg = hdr.dst;
    let limit_reg = hdr.a;
    if idx_reg == limit_reg {
        return None;
    }
    let exit_pc = hdr.b as usize;
    if exit_pc <= hdr_pc + 2 || exit_pc >= chunk.code.len() {
        return None;
    }
    let back_pc = exit_pc - 1;
    let body_len = back_pc - (hdr_pc + 1);
    if body_len == 0 || body_len > 24 {
        return None;
    }
    let back_ins = chunk.code[back_pc];
    if back_ins.op != Op::Jump || (back_ins.get_u32() as usize) != hdr_pc {
        return None;
    }

    // Ensure no external jumps enter the middle of the loop body and no branches/calls exist inside.
    for pc in (hdr_pc + 2)..=back_pc {
        if leaders.contains(&pc) {
            return None;
        }
    }
    // Also verify no jump in the chunk targets `hdr_pc + 1` directly.
    for (pc, ins) in chunk.code.iter().enumerate() {
        if pc == hdr_pc {
            continue;
        }
        let tgt = match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => Some(ins.b as usize),
            _ => None,
        };
        if tgt == Some(hdr_pc + 1) {
            return None;
        }
    }

    let max_regs = chunk.max_regs as usize;
    let mut inc_pc: Option<usize> = None;

    for pc in (hdr_pc + 1)..back_pc {
        let ins = chunk.code[pc];
        match ins.op {
            Op::LoadInt
            | Op::LoadUndefined
            | Op::Move
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Mod
            | Op::AddIntImm
            | Op::Inc
            | Op::Dec
            | Op::Neg
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr
            | Op::BitNot => {}
            _ => return None,
        }
        if pic::instr_writes_reg(ins) == Some(limit_reg) {
            return None;
        }
        if pic::instr_writes_reg(ins) == Some(idx_reg) {
            if ins.op == Op::Inc && inc_pc.is_none() {
                inc_pc = Some(pc);
            } else {
                return None;
            }
        }
    }
    let inc_pc = inc_pc?;

    // Compute which registers are read before being overwritten in the body.
    let mut written_so_far = vec![false; max_regs];
    let mut read_before_write = vec![false; max_regs];
    for pc in (hdr_pc + 1)..back_pc {
        let ins = chunk.code[pc];
        for r in 0..max_regs {
            if !written_so_far[r] && pic::instr_reads_reg(ins, r as u16) {
                read_before_write[r] = true;
            }
        }
        if let Some(w) = pic::instr_writes_reg(ins) {
            written_so_far[w as usize] = true;
        }
    }

    let mut live_at_exit = vec![false; max_regs];
    for r in 0..max_regs {
        live_at_exit[r] = is_reg_live_at(chunk, exit_pc, r as u16);
    }

    // Backward dead-code pass inside the straight-line loop body.
    let mut live = vec![false; max_regs];
    for r in 0..max_regs {
        live[r] = live_at_exit[r] || read_before_write[r];
    }
    live[idx_reg as usize] = true;
    live[limit_reg as usize] = true;

    let mut dead_pcs = vec![false; body_len];
    for pc in ((hdr_pc + 1)..back_pc).rev() {
        let ins = chunk.code[pc];
        let bi = pc - (hdr_pc + 1);
        if pc != inc_pc && is_non_bailing_pure_i32_op(ins, bitwise_only_regs) {
            if let Some(w) = pic::instr_writes_reg(ins) {
                if !live[w as usize] {
                    dead_pcs[bi] = true;
                    continue;
                }
            }
        }
        if let Some(w) = pic::instr_writes_reg(ins) {
            if !matches!(ins.op, Op::Inc | Op::Dec) {
                live[w as usize] = false;
            }
        }
        for r in 0..max_regs {
            if pic::instr_reads_reg(ins, r as u16) {
                live[r] = true;
            }
        }
    }

    // Ensure no live instruction after `inc_pc` reads `idx_reg`.
    for pc in (inc_pc + 1)..back_pc {
        if !dead_pcs[pc - (hdr_pc + 1)] && pic::instr_reads_reg(chunk.code[pc], idx_reg) {
            return None;
        }
    }

    // Identify general wrapping associative reductions `acc = acc op expr(i)` in the live body.
    let mut live_reads = vec![0usize; max_regs];
    let mut live_writes = vec![0usize; max_regs];
    let mut body_const_i32: Vec<Option<i32>> = vec![None; max_regs];
    let mut const_at_pc: Vec<Vec<Option<i32>>> = Vec::with_capacity(body_len);
    for pc in (hdr_pc + 1)..back_pc {
        let bi = pc - (hdr_pc + 1);
        const_at_pc.push(body_const_i32.clone());
        if dead_pcs[bi] {
            continue;
        }
        let ins = chunk.code[pc];
        for r in 0..max_regs {
            if pic::instr_reads_reg(ins, r as u16) {
                live_reads[r] += 1;
            }
        }
        if let Some(w) = pic::instr_writes_reg(ins) {
            live_writes[w as usize] += 1;
            body_const_i32[w as usize] = if ins.op == Op::LoadInt {
                Some(ins.get_i32())
            } else {
                None
            };
        }
    }

    let mut reductions = Vec::new();
    for acc in 0..max_regs {
        let acc_u16 = acc as u16;
        if acc_u16 == idx_reg || acc_u16 == limit_reg {
            continue;
        }
        if !read_before_write[acc] || live_reads[acc] != 1 || live_writes[acc] != 1 {
            continue;
        }
        // Find the single live instruction reading `acc`.
        let mut found_op_pc = None;
        for pc in (hdr_pc + 1)..back_pc {
            let bi = pc - (hdr_pc + 1);
            if !dead_pcs[bi] && pic::instr_reads_reg(chunk.code[pc], acc_u16) {
                found_op_pc = Some(pc);
                break;
            }
        }
        let Some(op_pc) = found_op_pc else {
            continue;
        };
        let op_ins = chunk.code[op_pc];
        let reduce_op = match op_ins.op {
            Op::Add if bitwise_only_regs[op_ins.dst as usize] => WrapReduceOp::Add,
            Op::BitXor => WrapReduceOp::Xor,
            Op::BitOr => WrapReduceOp::Or,
            Op::BitAnd => WrapReduceOp::And,
            _ => continue,
        };
        let rhs_reg = if op_ins.a == acc_u16 && op_ins.b != acc_u16 {
            op_ins.b
        } else if op_ins.b == acc_u16 && op_ins.a != acc_u16 {
            op_ins.a
        } else {
            continue;
        };

        if op_ins.dst == acc_u16 {
            reductions.push(WrapReduction {
                acc_reg: acc_u16,
                op: reduce_op,
                op_pc,
                rhs_reg,
                copy_pc: None,
            });
        } else {
            let tmp = op_ins.dst;
            if tmp == idx_reg
                || tmp == limit_reg
                || live_at_exit[tmp as usize]
                || read_before_write[tmp as usize]
                || live_reads[tmp as usize] != 1
                || live_writes[tmp as usize] != 1
            {
                continue;
            }
            // Look for the single reader of `tmp` writing back into `acc` via `Move` or `BitOr(_, 0)`.
            let mut found_copy_pc = None;
            for pc in (op_pc + 1)..back_pc {
                let bi = pc - (hdr_pc + 1);
                if dead_pcs[bi] {
                    continue;
                }
                let cins = chunk.code[pc];
                if !pic::instr_reads_reg(cins, tmp) {
                    continue;
                }
                let is_id_copy = match cins.op {
                    Op::Move => cins.dst == acc_u16 && cins.a == tmp,
                    Op::BitOr if cins.dst == acc_u16 => {
                        let cm = &const_at_pc[bi];
                        (cins.a == tmp && cm[cins.b as usize] == Some(0))
                            || (cins.b == tmp && cm[cins.a as usize] == Some(0))
                    }
                    _ => false,
                };
                if is_id_copy {
                    found_copy_pc = Some(pc);
                }
                break;
            }
            if let Some(copy_pc) = found_copy_pc {
                reductions.push(WrapReduction {
                    acc_reg: acc_u16,
                    op: reduce_op,
                    op_pc,
                    rhs_reg,
                    copy_pc: Some(copy_pc),
                });
            }
        }
        if reductions.len() >= 2 {
            break;
        }
    }

    Some(CountedI32Loop {
        hdr_pc,
        back_pc,
        exit_pc,
        idx_reg,
        limit_reg,
        inc_pc,
        dead_pcs,
        reductions,
    })
}

/// Emits a single pure-`i32` non-branch instruction inside a counted loop body.
fn emit_i32_body_instr(
    b: &mut FunctionBuilder,
    ins: Instr,
    i32_vars: &[Variable],
    bitwise_only_regs: &[bool],
    bail_block: Block,
    overflow_free_inc: bool,
) {
    match ins.op {
        Op::LoadUndefined => {}
        Op::LoadInt => {
            let c = b.ins().iconst(types::I32, ins.get_i32() as i64);
            b.def_var(i32_vars[ins.dst as usize], c);
        }
        Op::Move => {
            let v = b.use_var(i32_vars[ins.a as usize]);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::Add => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            if bitwise_only_regs[ins.dst as usize] {
                let sum = b.ins().iadd(lhs, rhs);
                b.def_var(i32_vars[ins.dst as usize], sum);
            } else {
                let (sum, ovf) = b.ins().sadd_overflow(lhs, rhs);
                let ok = b.create_block();
                b.ins().brif(ovf, bail_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(i32_vars[ins.dst as usize], sum);
            }
        }
        Op::Sub => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            if bitwise_only_regs[ins.dst as usize] {
                let diff = b.ins().isub(lhs, rhs);
                b.def_var(i32_vars[ins.dst as usize], diff);
            } else {
                let (diff, ovf) = b.ins().ssub_overflow(lhs, rhs);
                let ok = b.create_block();
                b.ins().brif(ovf, bail_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(i32_vars[ins.dst as usize], diff);
            }
        }
        Op::AddIntImm => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let imm = ins.b as i16 as i32;
            let ri = b.ins().iconst(types::I32, imm as i64);
            if bitwise_only_regs[ins.dst as usize] {
                let sum = b.ins().iadd(lhs, ri);
                b.def_var(i32_vars[ins.dst as usize], sum);
            } else {
                let (sum, ovf) = b.ins().sadd_overflow(lhs, ri);
                let ok = b.create_block();
                b.ins().brif(ovf, bail_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(i32_vars[ins.dst as usize], sum);
            }
        }
        Op::Inc | Op::Dec => {
            let delta = if ins.op == Op::Inc { 1i64 } else { -1i64 };
            let cur = b.use_var(i32_vars[ins.dst as usize]);
            if overflow_free_inc && ins.op == Op::Inc {
                let next_i = b.ins().iadd_imm_s(cur, 1);
                b.def_var(i32_vars[ins.dst as usize], next_i);
            } else {
                let dc = b.ins().iconst(types::I32, delta);
                let (next_i, ovf) = b.ins().sadd_overflow(cur, dc);
                let ok = b.create_block();
                b.ins().brif(ovf, bail_block, &[], ok, &[]);
                b.switch_to_block(ok);
                b.def_var(i32_vars[ins.dst as usize], next_i);
            }
        }
        Op::Mul => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let (prod, ovf) = b.ins().smul_overflow(lhs, rhs);
            let chk_nz = b.create_block();
            let ok = b.create_block();
            b.ins().brif(ovf, bail_block, &[], chk_nz, &[]);

            b.switch_to_block(chk_nz);
            let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
            let ored = b.ins().bor(lhs, rhs);
            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
            let neg_zero = b.ins().band(is_z, any_neg);
            b.ins().brif(neg_zero, bail_block, &[], ok, &[]);

            b.switch_to_block(ok);
            b.def_var(i32_vars[ins.dst as usize], prod);
        }
        Op::Mod => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, lhs, 0);
            let r_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, rhs, 0);
            let both_ok = b.ins().band(l_ok, r_ok);
            let ok = b.create_block();
            b.ins().brif(both_ok, ok, &[], bail_block, &[]);
            b.switch_to_block(ok);
            let rem = b.ins().srem(lhs, rhs);
            b.def_var(i32_vars[ins.dst as usize], rem);
        }
        Op::Neg => {
            let v = b.use_var(i32_vars[ins.a as usize]);
            let z = b.ins().iconst(types::I32, 0);
            let (nv, ovf) = b.ins().ssub_overflow(z, v);
            let is_z = b.ins().icmp_imm_s(IntCC::Equal, v, 0);
            let need_bail = b.ins().bor(ovf, is_z);
            let ok = b.create_block();
            b.ins().brif(need_bail, bail_block, &[], ok, &[]);
            b.switch_to_block(ok);
            b.def_var(i32_vars[ins.dst as usize], nv);
        }
        Op::BitAnd => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let v = b.ins().band(lhs, rhs);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::BitOr => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let v = b.ins().bor(lhs, rhs);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::BitXor => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let v = b.ins().bxor(lhs, rhs);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::Shl => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let mask = b.ins().band_imm_u(rhs, 31);
            let v = b.ins().ishl(lhs, mask);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::Shr => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let mask = b.ins().band_imm_u(rhs, 31);
            let v = b.ins().sshr(lhs, mask);
            b.def_var(i32_vars[ins.dst as usize], v);
        }
        Op::Ushr => {
            let lhs = b.use_var(i32_vars[ins.a as usize]);
            let rhs = b.use_var(i32_vars[ins.b as usize]);
            let mask = b.ins().band_imm_u(rhs, 31);
            let u = b.ins().ushr(lhs, mask);
            let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, u, 0);
            let ok = b.create_block();
            b.ins().brif(non_neg, ok, &[], bail_block, &[]);
            b.switch_to_block(ok);
            b.def_var(i32_vars[ins.dst as usize], u);
        }
        Op::BitNot => {
            let v = b.use_var(i32_vars[ins.a as usize]);
            let nv = b.ins().bnot(v);
            b.def_var(i32_vars[ins.dst as usize], nv);
        }
        _ => unreachable!("unexpected op in counted i32 loop"),
    }
}

/// Emits a 4x unrolled counted `i32` loop with optional 4-lane wrapping associative reduction
/// splitting, an overflow-free 0..3 remainder tail loop, and 2-level strip-mining (4096 JS
/// iterations per chunk) so the inner loop has ZERO added sandbox instructions while polling
/// interrupts/fuel once per chunk with exact tick accounting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_counted_i32_loop_unrolled4(
    b: &mut FunctionBuilder,
    chunk: &Chunk,
    i32_vars: &[Variable],
    bitwise_only_regs: &[bool],
    bail_block: Block,
    exit_block: Block,
    lp: &CountedI32Loop,
    ptr_ty: types::Type,
    vm_ptr: ClVal,
    int_word_ptr_offset: i32,
    f_check_int: FuncRef,
    interrupt_block: Block,
) {
    let idx_var = i32_vars[lp.idx_reg as usize];
    let limit_var = i32_vars[lp.limit_reg as usize];

    let idx0 = b.use_var(idx_var);
    let limit0 = b.use_var(limit_var);
    let has_any = b.ins().icmp(IntCC::SignedLessThan, idx0, limit0);

    let preheader = b.create_block();
    let outer_blk = b.create_block();
    let loop4_blk = b.create_block();
    let outer_check = b.create_block();
    let loop4_reduce = b.create_block();
    let tail_hdr = b.create_block();
    let tail_body = b.create_block();
    b.ins().brif(has_any, preheader, &[], exit_block, &[]);

    // Preheader: exact unsigned trip count `rem_u = (limit - idx) as u32` (never overflows for `idx < limit`)
    b.switch_to_block(preheader);
    let rem_u = b.ins().isub(limit0, idx0);
    let chunks4 = b.ins().ushr_imm_u(rem_u, 2);
    let has_chunks = b.ins().icmp_imm_s(IntCC::NotEqual, chunks4, 0);

    let k_rem_var = b.declare_var(types::I32);
    b.def_var(k_rem_var, chunks4);
    let chunk_k_var = b.declare_var(types::I32);

    let mut lane_vars: Vec<[Variable; 4]> = Vec::with_capacity(lp.reductions.len());
    for red in &lp.reductions {
        let v0 = b.declare_var(types::I32);
        let v1 = b.declare_var(types::I32);
        let v2 = b.declare_var(types::I32);
        let v3 = b.declare_var(types::I32);
        let init_acc = b.use_var(i32_vars[red.acc_reg as usize]);
        let id_c = b.ins().iconst(types::I32, red.op.identity() as i64);
        b.def_var(v0, init_acc);
        b.def_var(v1, id_c);
        b.def_var(v2, id_c);
        b.def_var(v3, id_c);
        lane_vars.push([v0, v1, v2, v3]);
    }
    b.ins().brif(has_chunks, outer_blk, &[], tail_hdr, &[]);

    // Strip-mining outer header: slice remaining 4x steps into strips of at most 1024 (4096 JS iters).
    b.switch_to_block(outer_blk);
    let k_rem = b.use_var(k_rem_var);
    let max_strip = b.ins().iconst(types::I32, 1024);
    let strip_k = b.ins().umin(k_rem, max_strip);
    let k_rem_next = b.ins().isub(k_rem, strip_k);
    b.def_var(k_rem_var, k_rem_next);
    b.def_var(chunk_k_var, strip_k);
    b.ins().jump(loop4_blk, &[]);

    // 4x unrolled inner loop body — ZERO sandbox instructions inside!
    b.switch_to_block(loop4_blk);
    let base_idx = b.use_var(idx_var);
    for lane in 0..4usize {
        let lane_idx = if lane == 0 {
            base_idx
        } else {
            b.ins().iadd_imm_s(base_idx, lane as i64)
        };
        b.def_var(idx_var, lane_idx);

        for pc in (lp.hdr_pc + 1)..lp.back_pc {
            let bi = pc - (lp.hdr_pc + 1);
            if lp.dead_pcs[bi] || pc == lp.inc_pc {
                continue;
            }
            if let Some((ri, red)) = lp
                .reductions
                .iter()
                .enumerate()
                .find(|(_, r)| r.op_pc == pc)
            {
                let acc_v = b.use_var(lane_vars[ri][lane]);
                let rhs_v = b.use_var(i32_vars[red.rhs_reg as usize]);
                let next_v = red.op.emit(b, acc_v, rhs_v);
                b.def_var(lane_vars[ri][lane], next_v);
                continue;
            }
            if lp.reductions.iter().any(|r| r.copy_pc == Some(pc)) {
                continue;
            }
            emit_i32_body_instr(
                b,
                chunk.code[pc],
                i32_vars,
                bitwise_only_regs,
                bail_block,
                false,
            );
        }
    }
    let next_idx4 = b.ins().iadd_imm_s(base_idx, 4);
    b.def_var(idx_var, next_idx4);
    let ck_cur = b.use_var(chunk_k_var);
    let ck_next = b.ins().iadd_imm_s(ck_cur, -1);
    b.def_var(chunk_k_var, ck_next);
    let ck_more = b.ins().icmp_imm_s(IntCC::NotEqual, ck_next, 0);
    b.ins().brif(ck_more, loop4_blk, &[], outer_check, &[]);

    // Outer strip boundary: poll interrupt once per 4096 JS iterations (or exact final strip).
    b.switch_to_block(outer_check);
    pic::emit_chunk_interrupt_poll_from_vm(
        b,
        ptr_ty,
        vm_ptr,
        int_word_ptr_offset,
        f_check_int,
        interrupt_block,
        |b| {
            let sk64 = b.ins().uextend(types::I64, strip_k);
            b.ins().ishl_imm_u(sk64, 2)
        },
    );
    let rem_cur = b.use_var(k_rem_var);
    let rem_more = b.ins().icmp_imm_s(IntCC::NotEqual, rem_cur, 0);
    b.ins().brif(rem_more, outer_blk, &[], loop4_reduce, &[]);

    // Balanced tree combine for 4 parallel reduction lanes
    b.switch_to_block(loop4_reduce);
    for (ri, red) in lp.reductions.iter().enumerate() {
        let a0 = b.use_var(lane_vars[ri][0]);
        let a1 = b.use_var(lane_vars[ri][1]);
        let a2 = b.use_var(lane_vars[ri][2]);
        let a3 = b.use_var(lane_vars[ri][3]);
        let lo = red.op.emit(b, a0, a1);
        let hi = red.op.emit(b, a2, a3);
        let total = red.op.emit(b, lo, hi);
        b.def_var(i32_vars[red.acc_reg as usize], total);
    }
    b.ins().jump(tail_hdr, &[]);

    // Remainder tail loop (0..3 iterations, provably overflow-free `Inc`)
    b.switch_to_block(tail_hdr);
    let tidx = b.use_var(idx_var);
    let tlim = b.use_var(limit_var);
    let tmore = b.ins().icmp(IntCC::SignedLessThan, tidx, tlim);
    b.ins().brif(tmore, tail_body, &[], exit_block, &[]);

    b.switch_to_block(tail_body);
    for pc in (lp.hdr_pc + 1)..lp.back_pc {
        let bi = pc - (lp.hdr_pc + 1);
        if lp.dead_pcs[bi] {
            continue;
        }
        emit_i32_body_instr(
            b,
            chunk.code[pc],
            i32_vars,
            bitwise_only_regs,
            bail_block,
            pc == lp.inc_pc,
        );
    }
    b.ins().jump(tail_hdr, &[]);
}

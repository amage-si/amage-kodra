//! Guarded 2-level inlining of small side-effect-free closures (including closures with upvalues!).
//!
//! When an `Op::Call` invokes a closure loaded from an upvalue (e.g. composed functional pipelines
//! like `x => calc(x)` -> `addFee(applyTax(applyDiscount(x.qty * x.unit)))`), we discover the
//! target `chunk_idx` from live closure instances on `vm.heap`, verify the callee is a small
//! side-effect-free DAG, and emit it inline guarded by:
//!   `is_obj(callee) && obj.kind == Closure && closure_hdr.chunk_idx == expected_chunk_idx`.
//! Any guard failure or non-number slow case bails cleanly to `slow_call` with zero side effects.

use crate::pic;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, InstBuilder, MemFlagsData, Value as ClVal};
use cranelift_frontend::FunctionBuilder;
use kodra_bytecode::{Chunk, Op};
use kodra_vm::heap::UpvalueState;
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{ObjKind, Value, Vm, INLINE_SLOTS, TAG_INT, TAG_OBJ, TAG_PRIM};
use rustc_hash::{FxHashMap, FxHashSet};

const MAX_INLINE_CLOSURE_OPS: usize = 24;
const MAX_INLINE_CLOSURE_REGS: usize = 16;
const MAX_INLINE_CLOSURE_DEPTH: usize = 2;

/// Byte offsets matching `crate::VM_*_OFFSET` (verified by compile-time assertions in `lib.rs`).
const VM_CLOSURE_HEADERS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const VM_REGS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;

pub struct InlinedClosurePlan {
    pub chunk_idx: usize,
    pub subcalls: FxHashMap<usize, InlinedClosurePlan>,
}

/// Inspects live closures of `caller_chunk_idx` on `vm.heap` to find a single unanimous
/// callee `chunk_idx` stored in upvalue slot `uv_idx`.
fn discover_upvalue_closure_chunk(vm: &Vm, caller_chunk_idx: usize, uv_idx: usize) -> Option<usize> {
    let mut found: Option<usize> = None;
    let total = vm.heap.closures.len();
    let start = total.saturating_sub(256);
    for cl in &vm.heap.closures[start..] {
        if cl.chunk_idx as usize != caller_chunk_idx || uv_idx >= cl.upvalues.len() {
            continue;
        }
        let uv_id = cl.upvalues[uv_idx] as usize;
        let val = match vm.heap.upvalues.get(uv_id)? {
            UpvalueState::Closed(v) => *v,
            UpvalueState::Open(slot) => *vm.regs.get(*slot)?,
        };
        let oid = val.as_obj_id()?;
        let obj = vm.heap.objects.get(oid as usize)?;
        if obj.kind != ObjKind::Closure {
            return None;
        }
        let target_chunk = vm.heap.closures.get(obj.extra as usize)?.chunk_idx as usize;
        match found {
            None => found = Some(target_chunk),
            Some(prev) if prev == target_chunk => {}
            Some(_) => return None,
        }
    }
    found
}

/// Finds the `GetUpvalue` index defining `fn_reg` within the same basic block as `call_pc`.
fn find_callee_upvalue_in_bb(
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    call_pc: usize,
    fn_reg: u16,
) -> Option<usize> {
    let mut k = call_pc;
    let mut cur_reg = fn_reg;
    while k > 0 && !leaders.contains(&k) {
        k -= 1;
        let prev = chunk.code[k];
        if pic::instr_writes_reg(prev) == Some(cur_reg) {
            match prev.op {
                Op::GetUpvalue => return Some(prev.a as usize),
                Op::Move => cur_reg = prev.a,
                _ => return None,
            }
        }
    }
    None
}

/// Recursively analyzes whether `callee_chunk_idx` is a small, pure, DAG closure that can be
/// safely inlined with zero side effects before any bailout.
pub fn analyze_inlined_closure(
    vm: &Vm,
    callee_chunk_idx: usize,
    argc: usize,
    depth: usize,
    call_stack: &[usize],
) -> Option<InlinedClosurePlan> {
    if depth > MAX_INLINE_CLOSURE_DEPTH || call_stack.contains(&callee_chunk_idx) {
        return None;
    }
    let chunk = vm.program.chunks.get(callee_chunk_idx)?;
    if chunk.code.is_empty()
        || chunk.code.len() > MAX_INLINE_CLOSURE_OPS
        || (chunk.max_regs as usize) > MAX_INLINE_CLOSURE_REGS
        || chunk.is_generator
        || chunk.is_async
        || chunk.uses_arguments
        || chunk.has_rest_param
        || argc > 4
    {
        return None;
    }

    let leaders = crate::collect_block_leaders(chunk);
    let mut subcalls = FxHashMap::default();
    let mut next_stack = Vec::with_capacity(call_stack.len() + 1);
    next_stack.extend_from_slice(call_stack);
    next_stack.push(callee_chunk_idx);

    for (pc, &ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::LoadUndefined | Op::LoadNull | Op::LoadBool | Op::LoadInt | Op::Move => {}
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                if !matches!(chunk.consts.get(ci), Some(kodra_bytecode::Constant::Float(_))) {
                    return None;
                }
            }
            Op::GetUpvalue => {
                if (ins.a as usize) >= chunk.upvalues.len() {
                    return None;
                }
            }
            Op::GetProp => {
                let ic = chunk.prop_ics.get(ins.b as usize)?;
                if ic.state != 1 || (ic.slot as usize) >= INLINE_SLOTS {
                    return None;
                }
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::AddIntImm
            | Op::Neg
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr
            | Op::BitNot => {}
            Op::Jump | Op::JumpIfFalse | Op::JumpIfTrue => {
                let tgt = ins.get_u32() as usize;
                if tgt <= pc || tgt >= chunk.code.len() {
                    return None;
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                let tgt = ins.b as usize;
                if tgt <= pc || tgt >= chunk.code.len() {
                    return None;
                }
            }
            Op::Call => {
                if depth >= MAX_INLINE_CLOSURE_DEPTH {
                    return None;
                }
                let uv_idx = find_callee_upvalue_in_bb(chunk, &leaders, pc, ins.a)?;
                let sub_chunk_idx = discover_upvalue_closure_chunk(vm, callee_chunk_idx, uv_idx)?;
                let sub_plan = analyze_inlined_closure(
                    vm,
                    sub_chunk_idx,
                    ins.flags as usize,
                    depth + 1,
                    &next_stack,
                )?;
                subcalls.insert(pc, sub_plan);
            }
            Op::Return | Op::ReturnUndefined => {}
            _ => return None,
        }
    }

    Some(InlinedClosurePlan {
        chunk_idx: callee_chunk_idx,
        subcalls,
    })
}

/// Scans `chunk` for `Op::Call` sites invoking upvalue-captured pure closures that can be
/// guarded and inlined (up to 2 levels deep).
pub fn scan_inlined_closure_calls(
    vm: &Vm,
    chunk: &Chunk,
    chunk_idx: usize,
    leaders: &FxHashSet<usize>,
    skip_call_pcs: &FxHashSet<usize>,
) -> FxHashMap<usize, InlinedClosurePlan> {
    let mut out = FxHashMap::default();
    if chunk.upvalues.is_empty() {
        return out;
    }
    let stack = [chunk_idx];
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if ins.op != Op::Call || skip_call_pcs.contains(&pc) {
            continue;
        }
        let Some(uv_idx) = find_callee_upvalue_in_bb(chunk, leaders, pc, ins.a) else {
            continue;
        };
        let Some(callee_chunk_idx) = discover_upvalue_closure_chunk(vm, chunk_idx, uv_idx) else {
            continue;
        };
        if let Some(plan) =
            analyze_inlined_closure(vm, callee_chunk_idx, ins.flags as usize, 0, &stack)
        {
            out.insert(pc, plan);
        }
    }
    out
}

#[inline]
fn emit_both_int(b: &mut FunctionBuilder, a: ClVal, c: ClVal) -> ClVal {
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let xa = b.ins().bxor(a, tag_c);
    let xc = b.ins().bxor(c, tag_c);
    let ored = b.ins().bor(xa, xc);
    let sh = b.ins().ushr_imm_u(ored, 48);
    b.ins().icmp_imm_s(IntCC::Equal, sh, 0)
}

#[inline]
fn emit_both_num(b: &mut FunctionBuilder, a: ClVal, c: ClVal) -> ClVal {
    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
    let mx = b.ins().umax(a, c);
    b.ins().icmp(IntCC::UnsignedLessThan, mx, prim_c)
}

#[inline]
fn emit_box_int(b: &mut FunctionBuilder, iv: ClVal) -> ClVal {
    let ext = b.ins().uextend(types::I64, iv);
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    b.ins().bor(ext, tag_c)
}

#[inline]
fn emit_unbox_f64(b: &mut FunctionBuilder, mem_plain: MemFlagsData, v: ClVal) -> ClVal {
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let is_i = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, tag_c);
    let iv = b.ins().ireduce(types::I32, v);
    let fi = b.ins().fcvt_from_sint(types::F64, iv);
    let ff = b.ins().bitcast(types::F64, mem_plain, v);
    b.ins().select(is_i, fi, ff)
}

#[inline]
fn emit_box_f64_canon(b: &mut FunctionBuilder, mem_plain: MemFlagsData, fv: ClVal) -> ClVal {
    let is_nan = b.ins().fcmp(FloatCC::NotEqual, fv, fv);
    let raw = b.ins().bitcast(types::I64, mem_plain, fv);
    let canon = b.ins().iconst(types::I64, CANONICAL_NAN as i64);
    b.ins().select(is_nan, canon, raw)
}

/// Emits a guarded inline expansion of `plan` called with `callee_val` and `arg_vals`.
/// On ANY guard/type mismatch, jumps cleanly to `bail_blk` with zero observable side effects.
/// Returns the boxed `I64` result on the fallthrough block.
#[allow(clippy::too_many_arguments)]
pub fn emit_inlined_closure(
    b: &mut FunctionBuilder,
    vm: &Vm,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_plain: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    upvalues_ptr: ClVal,
    callee_val: ClVal,
    arg_vals: &[ClVal],
    plan: &InlinedClosurePlan,
    bail_blk: Block,
) -> ClVal {
    // 1. Runtime guard: `is_obj(callee) && obj.kind == Closure && hdr.chunk_idx == plan.chunk_idx`
    let is_obj = pic::emit_is_tag(b, callee_val, TAG_OBJ);
    let chk_cl = b.create_block();
    b.ins().brif(is_obj, chk_cl, &[], bail_blk, &[]);

    b.switch_to_block(chk_cl);
    let oid32 = b.ins().ireduce(types::I32, callee_val);
    let oid = b.ins().uextend(ptr_ty, oid32);
    let obj_off = b.ins().ishl_imm_u(oid, 6);
    let obj_addr = b.ins().iadd(objs_ptr, obj_off);
    let kind = b.ins().load(types::I8, mem_trusted, obj_addr, 4);
    let is_cl = b
        .ins()
        .icmp_imm_s(IntCC::Equal, kind, ObjKind::Closure as i64);
    let chk_chunk = b.create_block();
    b.ins().brif(is_cl, chk_chunk, &[], bail_blk, &[]);

    b.switch_to_block(chk_chunk);
    let cid32 = b.ins().load(types::I32, mem_trusted, obj_addr, 8);
    let cid = b.ins().uextend(ptr_ty, cid32);
    let chdrs_ptr = b
        .ins()
        .load(ptr_ty, mem_trusted, vm_ptr, VM_CLOSURE_HEADERS_PTR_OFFSET);
    let hdr_off = b.ins().ishl_imm_u(cid, 4);
    let hdr_addr = b.ins().iadd(chdrs_ptr, hdr_off);
    let c_chunk32 = b.ins().load(types::I32, mem_trusted, hdr_addr, 0);
    let chunk_ok = b
        .ins()
        .icmp_imm_s(IntCC::Equal, c_chunk32, plan.chunk_idx as i64);
    let body_entry = b.create_block();
    b.ins().brif(chunk_ok, body_entry, &[], bail_blk, &[]);

    b.switch_to_block(body_entry);
    let chunk = &vm.program.chunks[plan.chunk_idx];
    let callee_uv_ptr = if !chunk.upvalues.is_empty() {
        Some(b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8))
    } else {
        None
    };

    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let max_regs = chunk.max_regs as usize;
    let mut vars = Vec::with_capacity(max_regs);
    for i in 0..max_regs {
        let v = b.declare_var(types::I64);
        let init = if i < (chunk.param_count as usize) {
            arg_vals.get(i).copied().unwrap_or(undef_c)
        } else {
            undef_c
        };
        b.def_var(v, init);
        vars.push(v);
    }

    let leaders = crate::collect_block_leaders(chunk);
    let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
    for &lpc in &leaders {
        if lpc < chunk.code.len() {
            pc_blocks.insert(lpc, b.create_block());
        }
    }
    let ret_blk = b.create_block();
    b.append_block_param(ret_blk, types::I64);
    b.ins().jump(pc_blocks[&0], &[]);

    let mut terminated = true;
    // Intra-block verified `(reg, shape_id) -> obj_addr` so repeated field reads (`x.qty`, `x.unit`)
    // share a single tag+shape check!
    let mut bb_shape_cache: Vec<(u16, u32, ClVal)> = Vec::new();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if let Some(&blk) = pc_blocks.get(&pc) {
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
            bb_shape_cache.clear();
        }
        if terminated {
            continue;
        }

        match ins.op {
            Op::LoadUndefined => {
                let c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::LoadNull => {
                let c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::LoadBool => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_bool(ins.flags != 0).bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::LoadInt => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_int(ins.get_i32()).bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                let kodra_bytecode::Constant::Float(f) = chunk.consts[ci] else {
                    unreachable!();
                };
                let c = b.ins().iconst(types::I64, Value::from_f64(f).bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Move => {
                let v = b.use_var(vars[ins.a as usize]);
                b.def_var(vars[ins.dst as usize], v);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::GetUpvalue => {
                let cuv_ptr = callee_uv_ptr.unwrap();
                let uv_idx = ins.a as usize;
                let uv_id = b
                    .ins()
                    .load(types::I32, mem_trusted, cuv_ptr, (uv_idx * 4) as i32);
                let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                let uv_addr = b.ins().iadd(upvalues_ptr, uv_off);
                let tag = b.ins().uload8(types::I32, mem_trusted, uv_addr, 0);
                let payload = b.ins().load(types::I64, mem_trusted, uv_addr, 8);
                let is_closed = b.ins().icmp_imm_s(IntCC::NotEqual, tag, 0);
                let open_blk = b.create_block();
                b.set_cold_block(open_blk);
                let done_uv = b.create_block();
                b.append_block_param(done_uv, types::I64);
                b.ins()
                    .brif(is_closed, done_uv, &[payload.into()], open_blk, &[]);

                b.switch_to_block(open_blk);
                let regs_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, VM_REGS_PTR_OFFSET);
                let slot_p = if ptr_ty == types::I64 {
                    payload
                } else {
                    b.ins().ireduce(ptr_ty, payload)
                };
                let reg_off = b.ins().ishl_imm_u(slot_p, 3);
                let reg_addr = b.ins().iadd(regs_ptr, reg_off);
                let open_val = b.ins().load(types::I64, mem_trusted, reg_addr, 0);
                b.ins().jump(done_uv, &[open_val.into()]);

                b.switch_to_block(done_uv);
                let val = b.block_params(done_uv)[0];
                b.def_var(vars[ins.dst as usize], val);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::GetProp => {
                let ic = chunk.prop_ics[ins.b as usize];
                let obj_addr = if let Some(&(_, _, cached_addr)) = bb_shape_cache
                    .iter()
                    .find(|&&(r, sid, _)| r == ins.a && sid == ic.shape_id)
                {
                    cached_addr
                } else {
                    let obj = b.use_var(vars[ins.a as usize]);
                    let (addr, shape) = pic::emit_unbox_obj_addr_and_shape(
                        b,
                        ptr_ty,
                        mem_trusted,
                        obj,
                        objs_ptr,
                        bail_blk,
                    );
                    let ok = b.ins().icmp_imm_s(IntCC::Equal, shape, ic.shape_id as i64);
                    let hit = b.create_block();
                    b.ins().brif(ok, hit, &[], bail_blk, &[]);
                    b.switch_to_block(hit);
                    bb_shape_cache.push((ins.a, ic.shape_id, addr));
                    addr
                };
                let val = b
                    .ins()
                    .load(types::I64, mem_trusted, obj_addr, 16 + (ic.slot as i32) * 8);
                b.def_var(vars[ins.dst as usize], val);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Add | Op::Sub | Op::Mul => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let both_i = emit_both_int(b, lhs, rhs);
                let fast_i = b.create_block();
                let chk_n = b.create_block();
                let fast_f = b.create_block();
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                b.ins().brif(both_i, fast_i, &[], chk_n, &[]);

                b.switch_to_block(fast_i);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().ireduce(types::I32, rhs);
                match ins.op {
                    Op::Add => {
                        let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                        let boxed = emit_box_int(b, sum);
                        b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                    }
                    Op::Sub => {
                        let (diff, ovf) = b.ins().ssub_overflow(li, ri);
                        let boxed = emit_box_int(b, diff);
                        b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                    }
                    Op::Mul => {
                        let (prod, ovf) = b.ins().smul_overflow(li, ri);
                        let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                        let ored = b.ins().bor(li, ri);
                        let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
                        let neg_z = b.ins().band(is_z, any_neg);
                        let need_f = b.ins().bor(ovf, neg_z);
                        let boxed = emit_box_int(b, prod);
                        b.ins().brif(need_f, fast_f, &[], done, &[boxed.into()]);
                    }
                    _ => unreachable!(),
                }

                b.switch_to_block(chk_n);
                let both_n = emit_both_num(b, lhs, rhs);
                b.ins().brif(both_n, fast_f, &[], bail_blk, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unbox_f64(b, mem_plain, lhs);
                let rf = emit_unbox_f64(b, mem_plain, rhs);
                let res_f = match ins.op {
                    Op::Add => b.ins().fadd(lf, rf),
                    Op::Sub => b.ins().fsub(lf, rf),
                    Op::Mul => b.ins().fmul(lf, rf),
                    _ => unreachable!(),
                };
                let fbits = emit_box_f64_canon(b, mem_plain, res_f);
                b.ins().jump(done, &[fbits.into()]);

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Div => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let both_n = emit_both_num(b, lhs, rhs);
                let fast_f = b.create_block();
                b.ins().brif(both_n, fast_f, &[], bail_blk, &[]);
                b.switch_to_block(fast_f);
                let lf = emit_unbox_f64(b, mem_plain, lhs);
                let rf = emit_unbox_f64(b, mem_plain, rhs);
                let qf = b.ins().fdiv(lf, rf);
                let fbits = emit_box_f64_canon(b, mem_plain, qf);
                b.def_var(vars[ins.dst as usize], fbits);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::AddIntImm => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let imm = ins.b as i16 as i32;
                let is_i = pic::emit_is_tag(b, lhs, TAG_INT);
                let fast_i = b.create_block();
                let chk_f = b.create_block();
                let fast_f = b.create_block();
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                b.ins().brif(is_i, fast_i, &[], chk_f, &[]);

                b.switch_to_block(fast_i);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().iconst(types::I32, imm as i64);
                let (sum, ovf) = b.ins().sadd_overflow(li, ri);
                let boxed = emit_box_int(b, sum);
                b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);

                b.switch_to_block(chk_f);
                let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                let is_f = b.ins().icmp(IntCC::UnsignedLessThan, lhs, tag_c);
                b.ins().brif(is_f, fast_f, &[], bail_blk, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unbox_f64(b, mem_plain, lhs);
                let rf = b.ins().f64const(imm as f64);
                let sf = b.ins().fadd(lf, rf);
                let fbits = emit_box_f64_canon(b, mem_plain, sf);
                b.ins().jump(done, &[fbits.into()]);

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Neg => {
                let v = b.use_var(vars[ins.a as usize]);
                let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                let is_n = b.ins().icmp(IntCC::UnsignedLessThan, v, prim_c);
                let ok = b.create_block();
                b.ins().brif(is_n, ok, &[], bail_blk, &[]);
                b.switch_to_block(ok);
                let fv = emit_unbox_f64(b, mem_plain, v);
                let nf = b.ins().fneg(fv);
                let bits = emit_box_f64_canon(b, mem_plain, nf);
                b.def_var(vars[ins.dst as usize], bits);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let both_i = emit_both_int(b, lhs, rhs);
                let ok = b.create_block();
                b.ins().brif(both_i, ok, &[], bail_blk, &[]);
                b.switch_to_block(ok);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().ireduce(types::I32, rhs);
                let res = match ins.op {
                    Op::BitAnd => {
                        let v = b.ins().band(li, ri);
                        emit_box_int(b, v)
                    }
                    Op::BitOr => {
                        let v = b.ins().bor(li, ri);
                        emit_box_int(b, v)
                    }
                    Op::BitXor => {
                        let v = b.ins().bxor(li, ri);
                        emit_box_int(b, v)
                    }
                    Op::Shl => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let v = b.ins().ishl(li, m);
                        emit_box_int(b, v)
                    }
                    Op::Shr => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let v = b.ins().sshr(li, m);
                        emit_box_int(b, v)
                    }
                    Op::Ushr => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let u = b.ins().ushr(li, m);
                        let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, u, 0);
                        let uok = b.create_block();
                        b.ins().brif(non_neg, uok, &[], bail_blk, &[]);
                        b.switch_to_block(uok);
                        emit_box_int(b, u)
                    }
                    _ => unreachable!(),
                };
                b.def_var(vars[ins.dst as usize], res);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::BitNot => {
                let v = b.use_var(vars[ins.a as usize]);
                let is_i = pic::emit_is_tag(b, v, TAG_INT);
                let ok = b.create_block();
                b.ins().brif(is_i, ok, &[], bail_blk, &[]);
                b.switch_to_block(ok);
                let iv = b.ins().ireduce(types::I32, v);
                let nv = b.ins().bnot(iv);
                let boxed = emit_box_int(b, nv);
                b.def_var(vars[ins.dst as usize], boxed);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Jump => {
                let tgt = pc_blocks[&(ins.get_u32() as usize)];
                b.ins().jump(tgt, &[]);
                terminated = true;
            }
            Op::JumpIfFalse | Op::JumpIfTrue => {
                let v = b.use_var(vars[ins.dst as usize]);
                let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                let is_t = b.ins().icmp(IntCC::Equal, v, true_c);
                let is_f = b.ins().icmp(IntCC::Equal, v, false_c);
                let is_bool = b.ins().bor(is_t, is_f);
                let chk_ok = b.create_block();
                b.ins().brif(is_bool, chk_ok, &[], bail_blk, &[]);
                b.switch_to_block(chk_ok);
                let tgt = pc_blocks[&(ins.get_u32() as usize)];
                let fall = pc_blocks[&(pc + 1)];
                if ins.op == Op::JumpIfFalse {
                    b.ins().brif(is_t, fall, &[], tgt, &[]);
                } else {
                    b.ins().brif(is_t, tgt, &[], fall, &[]);
                }
                terminated = true;
            }
            Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                let (lhs, rhs) = match ins.op {
                    Op::GtJumpFalse | Op::GteJumpFalse => {
                        (b.use_var(vars[ins.a as usize]), b.use_var(vars[ins.dst as usize]))
                    }
                    _ => (b.use_var(vars[ins.dst as usize]), b.use_var(vars[ins.a as usize])),
                };
                let is_lte = matches!(ins.op, Op::LteJumpFalse | Op::GteJumpFalse);
                let tgt = pc_blocks[&(ins.b as usize)];
                let fall = pc_blocks[&(pc + 1)];
                let both_i = emit_both_int(b, lhs, rhs);
                let fast_i = b.create_block();
                let chk_n = b.create_block();
                let fast_f = b.create_block();
                b.ins().brif(both_i, fast_i, &[], chk_n, &[]);

                b.switch_to_block(fast_i);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().ireduce(types::I32, rhs);
                let icc = if is_lte {
                    IntCC::SignedLessThanOrEqual
                } else {
                    IntCC::SignedLessThan
                };
                let ci = b.ins().icmp(icc, li, ri);
                b.ins().brif(ci, fall, &[], tgt, &[]);

                b.switch_to_block(chk_n);
                let both_n = emit_both_num(b, lhs, rhs);
                b.ins().brif(both_n, fast_f, &[], bail_blk, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unbox_f64(b, mem_plain, lhs);
                let rf = emit_unbox_f64(b, mem_plain, rhs);
                let fcc = if is_lte {
                    FloatCC::LessThanOrEqual
                } else {
                    FloatCC::LessThan
                };
                let cf = b.ins().fcmp(fcc, lf, rf);
                b.ins().brif(cf, fall, &[], tgt, &[]);
                terminated = true;
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                let lhs = b.use_var(vars[ins.dst as usize]);
                let rhs = b.use_var(vars[ins.a as usize]);
                let tgt = pc_blocks[&(ins.b as usize)];
                let fall = pc_blocks[&(pc + 1)];
                let (on_eq, on_neq) = if ins.op == Op::StrictEqJumpFalse {
                    (fall, tgt)
                } else {
                    (tgt, fall)
                };
                let both_i = emit_both_int(b, lhs, rhs);
                let fast_i = b.create_block();
                let chk_n = b.create_block();
                let fast_f = b.create_block();
                b.ins().brif(both_i, fast_i, &[], chk_n, &[]);

                b.switch_to_block(fast_i);
                let eq_i = b.ins().icmp(IntCC::Equal, lhs, rhs);
                b.ins().brif(eq_i, on_eq, &[], on_neq, &[]);

                b.switch_to_block(chk_n);
                let both_n = emit_both_num(b, lhs, rhs);
                b.ins().brif(both_n, fast_f, &[], bail_blk, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unbox_f64(b, mem_plain, lhs);
                let rf = emit_unbox_f64(b, mem_plain, rhs);
                let eq_f = b.ins().fcmp(FloatCC::Equal, lf, rf);
                b.ins().brif(eq_f, on_eq, &[], on_neq, &[]);
                terminated = true;
            }
            Op::Call => {
                let sub_plan = &plan.subcalls[&pc];
                let sub_callee = b.use_var(vars[ins.a as usize]);
                let argc = ins.flags as usize;
                let base = ins.b as usize;
                let mut sub_args = Vec::with_capacity(argc);
                for i in 0..argc {
                    sub_args.push(b.use_var(vars[base + i]));
                }
                let res = emit_inlined_closure(
                    b,
                    vm,
                    ptr_ty,
                    mem_trusted,
                    mem_plain,
                    vm_ptr,
                    objs_ptr,
                    upvalues_ptr,
                    sub_callee,
                    &sub_args,
                    sub_plan,
                    bail_blk,
                );
                b.def_var(vars[ins.dst as usize], res);
                bb_shape_cache.retain(|&(r, _, _)| r != ins.dst);
            }
            Op::Return => {
                let v = b.use_var(vars[ins.a as usize]);
                b.ins().jump(ret_blk, &[v.into()]);
                terminated = true;
            }
            Op::ReturnUndefined => {
                let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.ins().jump(ret_blk, &[u.into()]);
                terminated = true;
            }
            _ => unreachable!("unsupported op in InlinedClosurePlan"),
        }
    }
    if !terminated {
        let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
        b.ins().jump(ret_blk, &[u.into()]);
    }

    b.switch_to_block(ret_blk);
    b.block_params(ret_blk)[0]
}

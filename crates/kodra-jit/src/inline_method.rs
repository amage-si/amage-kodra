use crate::intrinsics::{classify_builtin, emit_box_f64_or_int, KnownBuiltin};
use crate::pic::{
    emit_fast_pos_mod_const, emit_is_not_f64, emit_is_not_num, emit_is_not_tag, emit_is_tag,
    emit_load_ic_given_obj, emit_load_slot, emit_unbox_obj_addr_and_shape,
    extract_upvalue_free_closure_chunk, find_fused_method_calls, flush_deferred_bail,
    has_accessor_on_shape_chain, record_deferred_bail, resolve_proto_prop_for_shape,
    sample_ic_num_kind, sample_shape_slot_kind, validate_get_prop_ic_for_inline, FusedCallMap,
    SlotSpecKind,
};
use crate::{collect_block_leaders, compute_bitwise_only_regs, needs_spec_coercion, SpecType};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, InstBuilder, MemFlagsData, Value as ClVal};
use cranelift_frontend::{FunctionBuilder, Variable};
use kodra_ast::atoms;
use kodra_bytecode::{Constant, Op};
use kodra_vm::{Value, Vm, INLINE_SLOTS, TAG_INT};
use rustc_hash::{FxHashMap, FxHashSet};

pub const MAX_INLINE_DEPTH: usize = 2;
const MAX_INLINE_CODE_LEN: usize = 48;
const MAX_INLINE_REGS: u16 = 16;

// ============================================================================
// 1. Unboxed Speculative Method Inlining (for `compile_spec_loop_kernel`)
// ============================================================================

#[derive(Clone, Copy)]
pub struct InlinedMathCall {
    pub builtin: KnownBuiltin,
    pub math_oid: u32,
    pub math_shape: u32,
    pub fn_slot: u16,
    pub expected_fn_bits: u64,
}

pub struct InlinedSpecMethodPlan {
    pub callee_chunk_idx: usize,
    pub entry_states: Vec<Option<Vec<SpecType>>>,
    pub out_states: Vec<Option<Vec<SpecType>>>,
    pub ret_type: SpecType,
    pub this_prop_slots: Vec<Option<u16>>,
    pub prop_spec_kinds: Vec<SlotSpecKind>,
    pub fused_get_pcs: FxHashSet<usize>,
    pub subcalls: FxHashMap<usize, InlinedSpecMethodPlan>,
    pub math_global_bits: FxHashMap<usize, u64>,
    pub math_calls: FxHashMap<usize, InlinedMathCall>,
    pub bitwise_only_regs: Vec<bool>,
}

impl InlinedSpecMethodPlan {
    /// Returns the maximum overflow slot index (`slot - INLINE_SLOTS`) read on `this`
    /// anywhere in this method or its recursively inlined subcalls.
    pub fn max_this_ov_idx(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for slot in self.this_prop_slots.iter().flatten().copied() {
            if (slot as usize) >= INLINE_SLOTS {
                let ov = (slot as usize) - INLINE_SLOTS;
                best = Some(best.map_or(ov, |b| b.max(ov)));
            }
        }
        for sub in self.subcalls.values() {
            if let Some(ov) = sub.max_this_ov_idx() {
                best = Some(best.map_or(ov, |b| b.max(ov)));
            }
        }
        best
    }
}

/// Optional dominating facts about `this` passed from a shape-specialized loop body.
pub struct InlinedThisFacts<'a> {
    pub ov_ptr: Option<ClVal>,
    pub dom_slot_val: &'a FxHashMap<u16, ClVal>,
    pub dom_slot_i32: &'a FxHashMap<u16, ClVal>,
    pub dom_slot_f64: &'a FxHashMap<u16, ClVal>,
}

/// Analyzes whether `callee_chunk_idx` can be recursively inlined (up to depth 2)
/// as a pure, side-effect-free unboxed `SpecType` IR body for a known `this` shape.
pub fn analyze_inlined_spec_method(
    vm: &Vm,
    callee_chunk_idx: usize,
    known_this_shape: u32,
    arg_types: &[SpecType],
    depth: usize,
    active_chunks: &[usize],
) -> Option<InlinedSpecMethodPlan> {
    if depth >= MAX_INLINE_DEPTH || active_chunks.contains(&callee_chunk_idx) {
        return None;
    }
    let chunk = vm.program.chunks.get(callee_chunk_idx)?;
    if chunk.has_rest_param
        || chunk.is_async
        || chunk.uses_arguments
        || !chunk.upvalues.is_empty()
        || chunk.code.is_empty()
        || chunk.code.len() > MAX_INLINE_CODE_LEN
        || chunk.max_regs > MAX_INLINE_REGS
    {
        return None;
    }

    let leaders = collect_block_leaders(chunk);
    let fused: FusedCallMap = find_fused_method_calls(chunk, &leaders);

    let max_regs = chunk.max_regs as usize;
    let code_len = chunk.code.len();
    let mut entry_states: Vec<Option<Vec<SpecType>>> = vec![None; code_len];
    let mut out_states: Vec<Option<Vec<SpecType>>> = vec![None; code_len];
    let mut entry_is_this: Vec<Option<Vec<bool>>> = vec![None; code_len];
    let mut entry_is_math: Vec<Option<Vec<bool>>> = vec![None; code_len];
    let mut this_prop_slots: Vec<Option<u16>> = vec![None; code_len];
    let mut prop_spec_kinds: Vec<SlotSpecKind> = vec![SlotSpecKind::Any; code_len];
    let mut fused_get_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut subcalls: FxHashMap<usize, InlinedSpecMethodPlan> = FxHashMap::default();
    let mut math_global_bits: FxHashMap<usize, u64> = FxHashMap::default();
    let mut math_calls: FxHashMap<usize, InlinedMathCall> = FxHashMap::default();

    let mut init_s = vec![SpecType::Uninit; max_regs];
    let mut init_this = vec![false; max_regs];
    let init_math = vec![false; max_regs];
    for i in 0..(chunk.param_count as usize) {
        init_s[i] = arg_types.get(i).copied().unwrap_or(SpecType::Dyn);
        init_this[i] = false;
    }
    entry_states[0] = Some(init_s);
    entry_is_this[0] = Some(init_this);
    entry_is_math[0] = Some(init_math);

    let mut ret_type: Option<SpecType> = None;

    let mut next_active = active_chunks.to_vec();
    next_active.push(callee_chunk_idx);

    let req_init = |s: &[SpecType], r: u16| -> Option<SpecType> {
        let t = *s.get(r as usize)?;
        if t == SpecType::Uninit {
            None
        } else {
            Some(t)
        }
    };

    // Single topological forward pass (all jumps strictly forward `tgt > pc`!)
    for pc in 0..code_len {
        let (Some(mut state), Some(mut is_this), Some(mut is_math)) = (
            entry_states[pc].clone(),
            entry_is_this[pc].clone(),
            entry_is_math[pc].clone(),
        ) else {
            continue;
        };
        let ins = chunk.code[pc];
        let mut succs: [Option<usize>; 2] = [None, None];
        let mut succ_n = 0usize;

        let mut push_fwd = |tgt: usize| -> Option<()> {
            if tgt <= pc || tgt >= code_len {
                return None;
            }
            succs[succ_n] = Some(tgt);
            succ_n += 1;
            Some(())
        };

        if let Some(info) = fused.by_get.get(&pc) {
            if is_this[info.recv_reg as usize] {
                let ic = chunk.prop_ics[info.ic_idx];
                if let Some((_, _, fn_val)) =
                    resolve_proto_prop_for_shape(vm, known_this_shape, ic.atom)
                {
                    if extract_upvalue_free_closure_chunk(vm, fn_val).is_some() {
                        fused_get_pcs.insert(pc);
                        out_states[pc] = Some(state.clone());
                        if pc + 1 < code_len {
                            push_fwd(pc + 1)?;
                        }
                        for next_pc in succs.iter().take(succ_n).flatten().copied() {
                            merge_spec_dag_state(
                                &mut entry_states[next_pc],
                                &mut entry_is_this[next_pc],
                                &mut entry_is_math[next_pc],
                                &state,
                                &is_this,
                                &is_math,
                            );
                        }
                        continue;
                    }
                }
            } else if is_math[info.recv_reg as usize] {
                let ic = chunk.prop_ics[info.ic_idx];
                if let Some(math_oid) = vm.get_global(atoms::MATH).and_then(Value::as_obj_id) {
                    let math_shape = vm.heap.objects[math_oid as usize].shape;
                    if let Some(slot) = vm.heap.shapes.get(math_shape).lookup(ic.atom) {
                        let fn_val = vm.heap.get_slot(math_oid, slot);
                        if matches!(
                            classify_builtin(vm, fn_val),
                            Some(
                                KnownBuiltin::MathFloor
                                    | KnownBuiltin::MathCeil
                                    | KnownBuiltin::MathTrunc
                                    | KnownBuiltin::MathAbs
                                    | KnownBuiltin::MathSqrt
                                    | KnownBuiltin::MathImul
                            )
                        ) {
                            fused_get_pcs.insert(pc);
                            out_states[pc] = Some(state.clone());
                            if pc + 1 < code_len {
                                push_fwd(pc + 1)?;
                            }
                            for next_pc in succs.iter().take(succ_n).flatten().copied() {
                                merge_spec_dag_state(
                                    &mut entry_states[next_pc],
                                    &mut entry_is_this[next_pc],
                                    &mut entry_is_math[next_pc],
                                    &state,
                                    &is_this,
                                    &is_math,
                                );
                            }
                            continue;
                        }
                    }
                }
            }
        }

        match ins.op {
            Op::GetGlobal => {
                if kodra_ast::Atom(ins.get_u32()) != atoms::MATH {
                    return None;
                }
                let math_val = vm.get_global(atoms::MATH)?;
                math_val.as_obj_id()?;
                math_global_bits.insert(pc, math_val.bits());
                state[ins.dst as usize] = SpecType::Dyn;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = true;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::LoadInt => {
                state[ins.dst as usize] = SpecType::Int;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                match chunk.consts.get(ci)? {
                    Constant::Float(_) => {
                        state[ins.dst as usize] = SpecType::Float;
                        is_this[ins.dst as usize] = false;
                        is_math[ins.dst as usize] = false;
                    }
                    _ => return None,
                }
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::LoadUndefined | Op::LoadNull | Op::LoadBool => {
                state[ins.dst as usize] = SpecType::Dyn;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::LoadThis => {
                state[ins.dst as usize] = SpecType::Dyn;
                is_this[ins.dst as usize] = true;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Move => {
                let t = req_init(&state, ins.a)?;
                state[ins.dst as usize] = t;
                is_this[ins.dst as usize] = is_this[ins.a as usize];
                is_math[ins.dst as usize] = is_math[ins.a as usize];
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::GetProp => {
                if req_init(&state, ins.a)? != SpecType::Dyn {
                    return None;
                }
                let ic = chunk.prop_ics[ins.b as usize];
                let spec_kind = if is_this[ins.a as usize] {
                    if has_accessor_on_shape_chain(vm, known_this_shape, ic.atom) {
                        return None;
                    }
                    let slot = vm.heap.shapes.get(known_this_shape).lookup(ic.atom)?;
                    this_prop_slots[pc] = Some(slot);
                    match sample_shape_slot_kind(vm, known_this_shape, slot) {
                        SlotSpecKind::AlwaysInt => SlotSpecKind::AlwaysInt,
                        SlotSpecKind::AlwaysF64 => SlotSpecKind::AlwaysF64,
                        _ => SlotSpecKind::Any,
                    }
                } else {
                    validate_get_prop_ic_for_inline(vm, ic)?;
                    sample_ic_num_kind(vm, ic)
                };
                prop_spec_kinds[pc] = spec_kind;
                state[ins.dst as usize] = match spec_kind {
                    SlotSpecKind::AlwaysInt => SpecType::Int,
                    SlotSpecKind::AlwaysF64 => SpecType::Float,
                    _ => SpecType::Dyn,
                };
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::CallThis => {
                let info = fused.by_call.get(&pc)?;
                if !fused_get_pcs.contains(&info.get_pc) {
                    return None;
                }
                let ic = chunk.prop_ics[info.ic_idx];
                let argc = ins.flags as usize;
                let arg_base = ins.b as usize + 1;
                if is_math[info.recv_reg as usize] {
                    let math_oid = vm.get_global(atoms::MATH)?.as_obj_id()?;
                    let math_shape = vm.heap.objects[math_oid as usize].shape;
                    let fn_slot = vm.heap.shapes.get(math_shape).lookup(ic.atom)?;
                    let fn_val = vm.heap.get_slot(math_oid, fn_slot);
                    let builtin = classify_builtin(vm, fn_val)?;
                    match builtin {
                        KnownBuiltin::MathFloor
                        | KnownBuiltin::MathCeil
                        | KnownBuiltin::MathTrunc
                        | KnownBuiltin::MathAbs
                        | KnownBuiltin::MathSqrt => {
                            if argc != 1 {
                                return None;
                            }
                            req_init(&state, arg_base as u16)?;
                            state[ins.dst as usize] = SpecType::Float;
                        }
                        KnownBuiltin::MathImul => {
                            if argc != 2 {
                                return None;
                            }
                            let t0 = req_init(&state, arg_base as u16)?;
                            let t1 = req_init(&state, (arg_base + 1) as u16)?;
                            if !matches!(t0, SpecType::Int | SpecType::Dyn)
                                || !matches!(t1, SpecType::Int | SpecType::Dyn)
                            {
                                return None;
                            }
                            state[ins.dst as usize] = SpecType::Int;
                        }
                        _ => return None,
                    }
                    is_this[ins.dst as usize] = false;
                    is_math[ins.dst as usize] = false;
                    math_calls.insert(
                        pc,
                        InlinedMathCall {
                            builtin,
                            math_oid,
                            math_shape,
                            fn_slot,
                            expected_fn_bits: fn_val.bits(),
                        },
                    );
                    if pc + 1 < code_len {
                        push_fwd(pc + 1)?;
                    }
                } else if is_this[info.recv_reg as usize] {
                    let (_, _, fn_val) =
                        resolve_proto_prop_for_shape(vm, known_this_shape, ic.atom)?;
                    let sub_chunk_idx = extract_upvalue_free_closure_chunk(vm, fn_val)?;
                    let mut sub_arg_types = Vec::with_capacity(argc);
                    for i in 0..argc {
                        sub_arg_types.push(req_init(&state, (arg_base + i) as u16)?);
                    }
                    let sub_plan = analyze_inlined_spec_method(
                        vm,
                        sub_chunk_idx,
                        known_this_shape,
                        &sub_arg_types,
                        depth + 1,
                        &next_active,
                    )?;
                    state[ins.dst as usize] = sub_plan.ret_type;
                    is_this[ins.dst as usize] = false;
                    is_math[ins.dst as usize] = false;
                    subcalls.insert(pc, sub_plan);
                    if pc + 1 < code_len {
                        push_fwd(pc + 1)?;
                    }
                } else {
                    return None;
                }
            }
            Op::Add | Op::Sub | Op::Mul => {
                let ta = req_init(&state, ins.a)?;
                let tb = req_init(&state, ins.b)?;
                state[ins.dst as usize] = if ta == SpecType::Int && tb == SpecType::Int {
                    SpecType::Int
                } else {
                    SpecType::Float
                };
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Div => {
                req_init(&state, ins.a)?;
                req_init(&state, ins.b)?;
                state[ins.dst as usize] = SpecType::Float;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Mod => {
                let ta = req_init(&state, ins.a)?;
                let tb = req_init(&state, ins.b)?;
                if !matches!(ta, SpecType::Int | SpecType::Dyn)
                    || !matches!(tb, SpecType::Int | SpecType::Dyn)
                {
                    return None;
                }
                state[ins.dst as usize] = SpecType::Int;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::AddIntImm => {
                let ta = req_init(&state, ins.a)?;
                state[ins.dst as usize] = if ta == SpecType::Int {
                    SpecType::Int
                } else {
                    SpecType::Float
                };
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Inc | Op::Dec => {
                let td = req_init(&state, ins.dst)?;
                state[ins.dst as usize] = if td == SpecType::Int {
                    SpecType::Int
                } else {
                    SpecType::Float
                };
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Neg => {
                req_init(&state, ins.a)?;
                state[ins.dst as usize] = SpecType::Float;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                let ta = req_init(&state, ins.a)?;
                let tb = req_init(&state, ins.b)?;
                if !matches!(ta, SpecType::Int | SpecType::Dyn)
                    || !matches!(tb, SpecType::Int | SpecType::Dyn)
                {
                    return None;
                }
                state[ins.dst as usize] = SpecType::Int;
                is_this[ins.dst as usize] = false;
                is_math[ins.dst as usize] = false;
                if pc + 1 < code_len {
                    push_fwd(pc + 1)?;
                }
            }
            Op::Jump => {
                push_fwd(ins.get_u32() as usize)?;
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                req_init(&state, ins.dst)?;
                req_init(&state, ins.a)?;
                push_fwd(ins.b as usize)?;
                push_fwd(pc + 1)?;
            }
            Op::Return => {
                let t = req_init(&state, ins.a)?;
                ret_type = Some(match ret_type {
                    None => t,
                    Some(prev) => prev.join(t),
                });
            }
            Op::ReturnUndefined => {
                ret_type = Some(match ret_type {
                    None => SpecType::Dyn,
                    Some(prev) => prev.join(SpecType::Dyn),
                });
            }
            _ => return None,
        }

        out_states[pc] = Some(state.clone());
        for next_pc in succs.iter().take(succ_n).flatten().copied() {
            merge_spec_dag_state(
                &mut entry_states[next_pc],
                &mut entry_is_this[next_pc],
                &mut entry_is_math[next_pc],
                &state,
                &is_this,
                &is_math,
            );
        }
    }

    let ret_type = ret_type.unwrap_or(SpecType::Dyn);
    if ret_type == SpecType::Uninit {
        return None;
    }

    Some(InlinedSpecMethodPlan {
        callee_chunk_idx,
        entry_states,
        out_states,
        ret_type,
        this_prop_slots,
        prop_spec_kinds,
        fused_get_pcs,
        subcalls,
        math_global_bits,
        math_calls,
        bitwise_only_regs: compute_bitwise_only_regs(chunk),
    })
}

fn merge_spec_dag_state(
    dst_s: &mut Option<Vec<SpecType>>,
    dst_this: &mut Option<Vec<bool>>,
    dst_math: &mut Option<Vec<bool>>,
    src_s: &[SpecType],
    src_this: &[bool],
    src_math: &[bool],
) {
    match dst_s {
        None => *dst_s = Some(src_s.to_vec()),
        Some(existing) => {
            for r in 0..existing.len() {
                existing[r] = existing[r].join(src_s[r]);
            }
        }
    }
    match dst_this {
        None => *dst_this = Some(src_this.to_vec()),
        Some(existing) => {
            for r in 0..existing.len() {
                existing[r] = existing[r] && src_this[r];
            }
        }
    }
    match dst_math {
        None => *dst_math = Some(src_math.to_vec()),
        Some(existing) => {
            for r in 0..existing.len() {
                existing[r] = existing[r] && src_math[r];
            }
        }
    }
}

pub fn spec_cl_type(t: SpecType) -> types::Type {
    match t {
        SpecType::Int => types::I32,
        SpecType::Float => types::F64,
        SpecType::Dyn | SpecType::Uninit => types::I64,
    }
}

pub fn emit_coerce_clval(
    b: &mut FunctionBuilder,
    from: SpecType,
    to: SpecType,
    val: ClVal,
    mem_plain: MemFlagsData,
) -> ClVal {
    if from == to {
        return val;
    }
    match (from, to) {
        (SpecType::Int, SpecType::Float) => b.ins().fcvt_from_sint(types::F64, val),
        (SpecType::Int, SpecType::Dyn) => {
            let ext = b.ins().uextend(types::I64, val);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            b.ins().bor(ext, tag_c)
        }
        (SpecType::Float, SpecType::Dyn) => b.ins().bitcast(types::I64, mem_plain, val),
        _ => unreachable!("invalid SpecType coercion"),
    }
}

/// Computes which `(reg, SpecType)` Cranelift `Variable`s are actually needed across `entry_states`
/// and `out_states`, avoiding declaring 3x unused SSA variables (cuts Cranelift compile time!).
pub fn compute_used_spec_vars(
    max_regs: usize,
    entry_states: &[Option<Vec<SpecType>>],
    out_states: &[Option<Vec<SpecType>>],
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let mut use_i = vec![false; max_regs];
    let mut use_f = vec![false; max_regs];
    let mut use_d = vec![false; max_regs];
    for s in entry_states.iter().chain(out_states.iter()).flatten() {
        for (r, &t) in s.iter().enumerate() {
            match t {
                SpecType::Int => use_i[r] = true,
                SpecType::Float => use_f[r] = true,
                SpecType::Dyn => use_d[r] = true,
                SpecType::Uninit => {}
            }
        }
    }
    (use_i, use_f, use_d)
}

pub fn emit_opt_spec_coercions(
    b: &mut FunctionBuilder,
    from: &[SpecType],
    to: &[SpecType],
    i32_vars: &[Option<Variable>],
    f64_vars: &[Option<Variable>],
    dyn_vars: &[Option<Variable>],
    mem_plain: MemFlagsData,
) {
    for r in 0..from.len() {
        if to[r] == SpecType::Uninit || from[r] == to[r] {
            continue;
        }
        match (from[r], to[r]) {
            (SpecType::Int, SpecType::Float) => {
                let iv = b.use_var(i32_vars[r].unwrap());
                let fv = b.ins().fcvt_from_sint(types::F64, iv);
                b.def_var(f64_vars[r].unwrap(), fv);
            }
            (SpecType::Int, SpecType::Dyn) => {
                let iv = b.use_var(i32_vars[r].unwrap());
                let ext = b.ins().uextend(types::I64, iv);
                let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                let dv = b.ins().bor(ext, tag_c);
                b.def_var(dyn_vars[r].unwrap(), dv);
            }
            (SpecType::Float, SpecType::Dyn) => {
                let fv = b.use_var(f64_vars[r].unwrap());
                let dv = b.ins().bitcast(types::I64, mem_plain, fv);
                b.def_var(dyn_vars[r].unwrap(), dv);
            }
            _ => {}
        }
    }
}

/// Branchless unbox of an ALREADY-VERIFIED numeric (`< TAG_PRIM`) NaN-boxed `Value` to `F64`.
#[inline]
pub fn emit_unchecked_num_to_f64(
    b: &mut FunctionBuilder,
    v: ClVal,
    mem_plain: MemFlagsData,
) -> ClVal {
    let is_i = emit_is_tag(b, v, TAG_INT);
    let i32v = b.ins().ireduce(types::I32, v);
    let fi = b.ins().fcvt_from_sint(types::F64, i32v);
    let ff = b.ins().bitcast(types::F64, mem_plain, v);
    b.ins().select(is_i, fi, ff)
}

/// Emits an inlined pure `InlinedSpecMethodPlan` directly into the caller's Cranelift `FunctionBuilder`.
#[allow(clippy::too_many_arguments)]
pub fn emit_inlined_spec_method(
    b: &mut FunctionBuilder,
    vm: &Vm,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_plain: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    ov_hdrs_ptr: ClVal,
    bail_block: Block,
    deferred_bail: &mut Option<ClVal>,
    this_val: ClVal,
    this_obj_addr: ClVal,
    this_facts: Option<&InlinedThisFacts<'_>>,
    args: &[(SpecType, ClVal)],
    plan: &InlinedSpecMethodPlan,
) -> ClVal {
    let chunk = &vm.program.chunks[plan.callee_chunk_idx];
    let leaders = collect_block_leaders(chunk);
    let max_regs = chunk.max_regs as usize;

    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let zero_i32 = b.ins().iconst(types::I32, 0);
    let zero_f64 = b.ins().f64const(0.0);

    let (use_i, use_f, use_d) =
        compute_used_spec_vars(max_regs, &plan.entry_states, &plan.out_states);
    let mut i32_vars: Vec<Option<Variable>> = vec![None; max_regs];
    let mut f64_vars: Vec<Option<Variable>> = vec![None; max_regs];
    let mut dyn_vars: Vec<Option<Variable>> = vec![None; max_regs];
    for r in 0..max_regs {
        if use_i[r] {
            let vi = b.declare_var(types::I32);
            b.def_var(vi, zero_i32);
            i32_vars[r] = Some(vi);
        }
        if use_f[r] {
            let vf = b.declare_var(types::F64);
            b.def_var(vf, zero_f64);
            f64_vars[r] = Some(vf);
        }
        if use_d[r] {
            let vd = b.declare_var(types::I64);
            b.def_var(vd, undef_c);
            dyn_vars[r] = Some(vd);
        }
    }

    for i in 0..(chunk.param_count as usize) {
        if let Some(&(ty, val)) = args.get(i) {
            match ty {
                SpecType::Int => {
                    if let Some(v) = i32_vars[i] {
                        b.def_var(v, val);
                    }
                }
                SpecType::Float => {
                    if let Some(v) = f64_vars[i] {
                        b.def_var(v, val);
                    }
                }
                SpecType::Dyn => {
                    if let Some(v) = dyn_vars[i] {
                        b.def_var(v, val);
                    }
                }
                SpecType::Uninit => {}
            }
        } else if let Some(v) = dyn_vars[i] {
            b.def_var(v, undef_c);
        }
    }

    let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
    for &pc in &leaders {
        if pc > 0 && pc < chunk.code.len() && plan.entry_states[pc].is_some() {
            pc_blocks.insert(pc, b.create_block());
        }
    }
    let ret_block = b.create_block();
    b.append_block_param(ret_block, spec_cl_type(plan.ret_type));

    // Local basic-block tracking of which register holds a slot loaded from `this`
    // and compile-time `i32` constants (for division-free constant `Mod`).
    let mut reg_this_slot: Vec<Option<u16>> = vec![None; max_regs];
    let mut const_i32: Vec<Option<i32>> = vec![None; max_regs];

    let emit_spec_as_f64 = |b: &mut FunctionBuilder,
                            reg: usize,
                            ty: SpecType,
                            reg_slots: &[Option<u16>],
                            def_bail: &mut Option<ClVal>|
     -> ClVal {
        match ty {
            SpecType::Int => {
                let iv = b.use_var(i32_vars[reg].unwrap());
                b.ins().fcvt_from_sint(types::F64, iv)
            }
            SpecType::Float => b.use_var(f64_vars[reg].unwrap()),
            SpecType::Dyn => {
                if let (Some(slot), Some(facts)) = (reg_slots[reg], this_facts) {
                    if let Some(&fv) = facts.dom_slot_f64.get(&slot) {
                        return fv;
                    }
                }
                let v = b.use_var(dyn_vars[reg].unwrap());
                let bad = emit_is_not_num(b, v);
                record_deferred_bail(b, def_bail, bad);
                emit_unchecked_num_to_f64(b, v, mem_plain)
            }
            SpecType::Uninit => unreachable!(),
        }
    };

    let emit_pair_as_f64 = |b: &mut FunctionBuilder,
                            ra: usize,
                            ta: SpecType,
                            rb: usize,
                            tb: SpecType,
                            reg_slots: &[Option<u16>],
                            def_bail: &mut Option<ClVal>|
     -> (ClVal, ClVal) {
        if ta == SpecType::Dyn && tb == SpecType::Dyn {
            let ca = reg_slots[ra]
                .and_then(|s| this_facts.and_then(|f| f.dom_slot_f64.get(&s).copied()));
            let cb = reg_slots[rb]
                .and_then(|s| this_facts.and_then(|f| f.dom_slot_f64.get(&s).copied()));
            if ca.is_none() && cb.is_none() {
                let va = b.use_var(dyn_vars[ra].unwrap());
                let vb = b.use_var(dyn_vars[rb].unwrap());
                let max_v = b.ins().umax(va, vb);
                let bad = emit_is_not_num(b, max_v);
                record_deferred_bail(b, def_bail, bad);
                return (
                    emit_unchecked_num_to_f64(b, va, mem_plain),
                    emit_unchecked_num_to_f64(b, vb, mem_plain),
                );
            }
        }
        (
            emit_spec_as_f64(b, ra, ta, reg_slots, def_bail),
            emit_spec_as_f64(b, rb, tb, reg_slots, def_bail),
        )
    };

    let emit_spec_as_i32 = |b: &mut FunctionBuilder,
                            reg: usize,
                            ty: SpecType,
                            def_bail: &mut Option<ClVal>|
     -> ClVal {
        match ty {
            SpecType::Int => b.use_var(i32_vars[reg].unwrap()),
            SpecType::Dyn => {
                let v = b.use_var(dyn_vars[reg].unwrap());
                let bad = emit_is_not_tag(b, v, TAG_INT);
                record_deferred_bail(b, def_bail, bad);
                b.ins().ireduce(types::I32, v)
            }
            _ => unreachable!(),
        }
    };

    let emit_branch_with_coercion =
        |b: &mut FunctionBuilder,
         cond: ClVal,
         out_s: &[SpecType],
         t_pc: usize,
         f_pc: usize| {
            let t_in = plan.entry_states[t_pc].as_ref().unwrap();
            let f_in = plan.entry_states[f_pc].as_ref().unwrap();
            let nt = needs_spec_coercion(out_s, t_in);
            let nf = needs_spec_coercion(out_s, f_in);
            let t_blk = if nt { b.create_block() } else { pc_blocks[&t_pc] };
            let f_blk = if nf { b.create_block() } else { pc_blocks[&f_pc] };
            b.ins().brif(cond, t_blk, &[], f_blk, &[]);
            if nt {
                b.switch_to_block(t_blk);
                emit_opt_spec_coercions(
                    b, out_s, t_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                );
                b.ins().jump(pc_blocks[&t_pc], &[]);
            }
            if nf {
                b.switch_to_block(f_blk);
                emit_opt_spec_coercions(
                    b, out_s, f_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                );
                b.ins().jump(pc_blocks[&f_pc], &[]);
            }
        };

    let mut terminated = false;
    let mut prev_out_state: Option<&[SpecType]> = None;

    for (pc, &ins) in chunk.code.iter().enumerate() {
        let Some(ref in_s) = plan.entry_states[pc] else {
            continue;
        };
        let out_s = plan.out_states[pc].as_ref().unwrap();
        if let Some(&blk) = pc_blocks.get(&pc) {
            if !terminated {
                flush_deferred_bail(b, deferred_bail, bail_block);
                if let Some(prev_s) = prev_out_state {
                    emit_opt_spec_coercions(
                        b, prev_s, in_s, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                    );
                }
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
            *deferred_bail = None;
            reg_this_slot.fill(None);
            const_i32.fill(None);
        }
        if terminated {
            continue;
        }

        if plan.fused_get_pcs.contains(&pc) {
            prev_out_state = Some(out_s);
            continue;
        }

        match ins.op {
            Op::GetGlobal => {
                let exp_bits = plan.math_global_bits[&pc];
                let atom_id = ins.get_u32();
                let g_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
                let idx_c = b.ins().iconst(ptr_ty, atom_id as i64);
                let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len);
                let load_g = b.create_block();
                b.ins().brif(in_b, load_g, &[], bail_block, &[]);
                b.switch_to_block(load_g);
                let g_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
                let g_val = b
                    .ins()
                    .load(types::I64, mem_trusted, g_ptr, (atom_id as i32) * 8);
                let exp_c = b.ins().iconst(types::I64, exp_bits as i64);
                let mismatch = b.ins().icmp(IntCC::NotEqual, g_val, exp_c);
                record_deferred_bail(b, deferred_bail, mismatch);
                if let Some(dv) = dyn_vars[ins.dst as usize] {
                    b.def_var(dv, g_val);
                }
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::LoadInt => {
                let imm = ins.get_i32();
                let c = b.ins().iconst(types::I32, imm as i64);
                b.def_var(i32_vars[ins.dst as usize].unwrap(), c);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = Some(imm);
            }
            Op::LoadConst => {
                if let Constant::Float(f) = chunk.consts[ins.get_u32() as usize] {
                    let c = b.ins().f64const(f);
                    b.def_var(f64_vars[ins.dst as usize].unwrap(), c);
                    reg_this_slot[ins.dst as usize] = None;
                    const_i32[ins.dst as usize] = None;
                }
            }
            Op::LoadUndefined => {
                let c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.def_var(dyn_vars[ins.dst as usize].unwrap(), c);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::LoadNull => {
                let c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                b.def_var(dyn_vars[ins.dst as usize].unwrap(), c);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::LoadBool => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_bool(ins.flags != 0).bits() as i64);
                b.def_var(dyn_vars[ins.dst as usize].unwrap(), c);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::LoadThis => {
                b.def_var(dyn_vars[ins.dst as usize].unwrap(), this_val);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Move => {
                let src = ins.a as usize;
                let dst = ins.dst as usize;
                match in_s[src] {
                    SpecType::Int => {
                        let v = b.use_var(i32_vars[src].unwrap());
                        b.def_var(i32_vars[dst].unwrap(), v);
                    }
                    SpecType::Float => {
                        let v = b.use_var(f64_vars[src].unwrap());
                        b.def_var(f64_vars[dst].unwrap(), v);
                    }
                    SpecType::Dyn => {
                        let v = b.use_var(dyn_vars[src].unwrap());
                        b.def_var(dyn_vars[dst].unwrap(), v);
                    }
                    SpecType::Uninit => unreachable!(),
                }
                reg_this_slot[dst] = reg_this_slot[src];
                const_i32[dst] = const_i32[src];
            }
            Op::GetProp => {
                let spec_kind = plan.prop_spec_kinds[pc];
                let dst = ins.dst as usize;
                let mut handled = false;
                let mut loaded_slot = None;

                if let (Some(slot), Some(facts)) = (plan.this_prop_slots[pc], this_facts) {
                    loaded_slot = Some(slot);
                    match spec_kind {
                        SlotSpecKind::AlwaysInt => {
                            if let Some(&iv) = facts.dom_slot_i32.get(&slot) {
                                b.def_var(i32_vars[dst].unwrap(), iv);
                                handled = true;
                            }
                        }
                        SlotSpecKind::AlwaysF64 => {
                            if let Some(&fv) = facts.dom_slot_f64.get(&slot) {
                                b.def_var(f64_vars[dst].unwrap(), fv);
                                handled = true;
                            }
                        }
                        _ => {}
                    }
                }

                if !handled {
                    let (raw, slot_opt) = if let Some(slot) = plan.this_prop_slots[pc] {
                        if let Some(facts) = this_facts {
                            if let Some(&cached_v) = facts.dom_slot_val.get(&slot) {
                                (cached_v, Some(slot))
                            } else if (slot as usize) >= INLINE_SLOTS {
                                if let Some(ov_ptr) = facts.ov_ptr {
                                    let ov_off = ((slot as usize - INLINE_SLOTS) * 8) as i32;
                                    (
                                        b.ins().load(types::I64, mem_trusted, ov_ptr, ov_off),
                                        Some(slot),
                                    )
                                } else {
                                    (
                                        emit_load_slot(
                                            b,
                                            ptr_ty,
                                            mem_trusted,
                                            this_obj_addr,
                                            ov_hdrs_ptr,
                                            slot,
                                            bail_block,
                                        ),
                                        Some(slot),
                                    )
                                }
                            } else {
                                (
                                    emit_load_slot(
                                        b,
                                        ptr_ty,
                                        mem_trusted,
                                        this_obj_addr,
                                        ov_hdrs_ptr,
                                        slot,
                                        bail_block,
                                    ),
                                    Some(slot),
                                )
                            }
                        } else {
                            (
                                emit_load_slot(
                                    b,
                                    ptr_ty,
                                    mem_trusted,
                                    this_obj_addr,
                                    ov_hdrs_ptr,
                                    slot,
                                    bail_block,
                                ),
                                Some(slot),
                            )
                        }
                    } else {
                        let obj = b.use_var(dyn_vars[ins.a as usize].unwrap());
                        let (obj_addr, obj_shape) = emit_unbox_obj_addr_and_shape(
                            b,
                            ptr_ty,
                            mem_trusted,
                            obj,
                            objs_ptr,
                            bail_block,
                        );
                        let ic = chunk.prop_ics[ins.b as usize];
                        (
                            emit_load_ic_given_obj(
                                b,
                                ptr_ty,
                                mem_trusted,
                                obj_addr,
                                obj_shape,
                                objs_ptr,
                                ov_hdrs_ptr,
                                ic,
                                false,
                                bail_block,
                            ),
                            None,
                        )
                    };
                    loaded_slot = slot_opt;
                    match spec_kind {
                        SlotSpecKind::AlwaysInt => {
                            let bad = emit_is_not_tag(b, raw, TAG_INT);
                            record_deferred_bail(b, deferred_bail, bad);
                            let iv = b.ins().ireduce(types::I32, raw);
                            b.def_var(i32_vars[dst].unwrap(), iv);
                        }
                        SlotSpecKind::AlwaysF64 => {
                            let bad = emit_is_not_f64(b, raw);
                            record_deferred_bail(b, deferred_bail, bad);
                            let fv = b.ins().bitcast(types::F64, mem_plain, raw);
                            b.def_var(f64_vars[dst].unwrap(), fv);
                        }
                        _ => {
                            b.def_var(dyn_vars[dst].unwrap(), raw);
                        }
                    }
                }
                reg_this_slot[dst] = loaded_slot;
                const_i32[dst] = None;
            }
            Op::CallThis => {
                if let Some(&mc) = plan.math_calls.get(&pc) {
                    let math_off = b.ins().iconst(ptr_ty, (mc.math_oid as i64) << 6);
                    let math_addr = b.ins().iadd(objs_ptr, math_off);
                    let cur_shape = b.ins().load(types::I32, mem_trusted, math_addr, 0);
                    let shape_bad =
                        b.ins()
                            .icmp_imm_s(IntCC::NotEqual, cur_shape, mc.math_shape as i64);
                    record_deferred_bail(b, deferred_bail, shape_bad);
                    flush_deferred_bail(b, deferred_bail, bail_block);
                    let cur_fn = emit_load_slot(
                        b,
                        ptr_ty,
                        mem_trusted,
                        math_addr,
                        ov_hdrs_ptr,
                        mc.fn_slot,
                        bail_block,
                    );
                    let exp_fn = b.ins().iconst(types::I64, mc.expected_fn_bits as i64);
                    let fn_bad = b.ins().icmp(IntCC::NotEqual, cur_fn, exp_fn);
                    record_deferred_bail(b, deferred_bail, fn_bad);

                    let arg_base = ins.b as usize + 1;
                    match mc.builtin {
                        KnownBuiltin::MathFloor
                        | KnownBuiltin::MathCeil
                        | KnownBuiltin::MathTrunc
                        | KnownBuiltin::MathAbs
                        | KnownBuiltin::MathSqrt => {
                            let fv = emit_spec_as_f64(
                                b,
                                arg_base,
                                in_s[arg_base],
                                &reg_this_slot,
                                deferred_bail,
                            );
                            let rf = match mc.builtin {
                                KnownBuiltin::MathFloor => b.ins().floor(fv),
                                KnownBuiltin::MathCeil => b.ins().ceil(fv),
                                KnownBuiltin::MathTrunc => b.ins().trunc(fv),
                                KnownBuiltin::MathAbs => b.ins().fabs(fv),
                                KnownBuiltin::MathSqrt => b.ins().sqrt(fv),
                                _ => unreachable!(),
                            };
                            b.def_var(f64_vars[ins.dst as usize].unwrap(), rf);
                        }
                        KnownBuiltin::MathImul => {
                            let a0 =
                                emit_spec_as_i32(b, arg_base, in_s[arg_base], deferred_bail);
                            let a1 = emit_spec_as_i32(
                                b,
                                arg_base + 1,
                                in_s[arg_base + 1],
                                deferred_bail,
                            );
                            let prod = b.ins().imul(a0, a1);
                            b.def_var(i32_vars[ins.dst as usize].unwrap(), prod);
                        }
                        _ => unreachable!(),
                    }
                    reg_this_slot[ins.dst as usize] = None;
                    const_i32[ins.dst as usize] = None;
                } else {
                    let sub_plan = &plan.subcalls[&pc];
                    let argc = ins.flags as usize;
                    let arg_base = ins.b as usize + 1;
                    let mut sub_args = Vec::with_capacity(argc);
                    for i in 0..argc {
                        let r = arg_base + i;
                        let ty = in_s[r];
                        let v = match ty {
                            SpecType::Int => b.use_var(i32_vars[r].unwrap()),
                            SpecType::Float => b.use_var(f64_vars[r].unwrap()),
                            SpecType::Dyn => b.use_var(dyn_vars[r].unwrap()),
                            SpecType::Uninit => unreachable!(),
                        };
                        sub_args.push((ty, v));
                    }
                    let res = emit_inlined_spec_method(
                        b,
                        vm,
                        ptr_ty,
                        mem_trusted,
                        mem_plain,
                        vm_ptr,
                        objs_ptr,
                        ov_hdrs_ptr,
                        bail_block,
                        deferred_bail,
                        this_val,
                        this_obj_addr,
                        this_facts,
                        &sub_args,
                        sub_plan,
                    );
                    match sub_plan.ret_type {
                        SpecType::Int => b.def_var(i32_vars[ins.dst as usize].unwrap(), res),
                        SpecType::Float => b.def_var(f64_vars[ins.dst as usize].unwrap(), res),
                        SpecType::Dyn => b.def_var(dyn_vars[ins.dst as usize].unwrap(), res),
                        SpecType::Uninit => unreachable!(),
                    }
                    reg_this_slot[ins.dst as usize] = None;
                    const_i32[ins.dst as usize] = None;
                }
            }
            Op::Add | Op::Sub | Op::Mul => {
                let ta = in_s[ins.a as usize];
                let tb = in_s[ins.b as usize];
                if ta == SpecType::Int && tb == SpecType::Int {
                    let li = b.use_var(i32_vars[ins.a as usize].unwrap());
                    let ri = b.use_var(i32_vars[ins.b as usize].unwrap());
                    match ins.op {
                        Op::Add => {
                            if plan.bitwise_only_regs[ins.dst as usize] {
                                let s = b.ins().iadd(li, ri);
                                b.def_var(i32_vars[ins.dst as usize].unwrap(), s);
                            } else {
                                let (s, ovf) = b.ins().sadd_overflow(li, ri);
                                record_deferred_bail(b, deferred_bail, ovf);
                                b.def_var(i32_vars[ins.dst as usize].unwrap(), s);
                            }
                        }
                        Op::Sub => {
                            if plan.bitwise_only_regs[ins.dst as usize] {
                                let d = b.ins().isub(li, ri);
                                b.def_var(i32_vars[ins.dst as usize].unwrap(), d);
                            } else {
                                let (d, ovf) = b.ins().ssub_overflow(li, ri);
                                record_deferred_bail(b, deferred_bail, ovf);
                                b.def_var(i32_vars[ins.dst as usize].unwrap(), d);
                            }
                        }
                        Op::Mul => {
                            let (p, ovf) = b.ins().smul_overflow(li, ri);
                            let is_z = b.ins().icmp_imm_s(IntCC::Equal, p, 0);
                            let ored = b.ins().bor(li, ri);
                            let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
                            let neg_z = b.ins().band(is_z, any_neg);
                            let bad = b.ins().bor(ovf, neg_z);
                            record_deferred_bail(b, deferred_bail, bad);
                            b.def_var(i32_vars[ins.dst as usize].unwrap(), p);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let (lf, rf) = emit_pair_as_f64(
                        b,
                        ins.a as usize,
                        ta,
                        ins.b as usize,
                        tb,
                        &reg_this_slot,
                        deferred_bail,
                    );
                    let res = match ins.op {
                        Op::Add => b.ins().fadd(lf, rf),
                        Op::Sub => b.ins().fsub(lf, rf),
                        Op::Mul => b.ins().fmul(lf, rf),
                        _ => unreachable!(),
                    };
                    b.def_var(f64_vars[ins.dst as usize].unwrap(), res);
                }
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Div => {
                let (lf, rf) = emit_pair_as_f64(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    ins.b as usize,
                    in_s[ins.b as usize],
                    &reg_this_slot,
                    deferred_bail,
                );
                let qf = b.ins().fdiv(lf, rf);
                b.def_var(f64_vars[ins.dst as usize].unwrap(), qf);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Mod => {
                let li = emit_spec_as_i32(b, ins.a as usize, in_s[ins.a as usize], deferred_bail);
                let rem = if let Some(d) = const_i32[ins.b as usize].filter(|&d| d > 0) {
                    let bad_l = b.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                    record_deferred_bail(b, deferred_bail, bad_l);
                    emit_fast_pos_mod_const(b, li, d)
                } else {
                    let ri =
                        emit_spec_as_i32(b, ins.b as usize, in_s[ins.b as usize], deferred_bail);
                    let l_bad = b.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                    let r_bad = b.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, ri, 0);
                    let bad_both = b.ins().bor(l_bad, r_bad);
                    record_deferred_bail(b, deferred_bail, bad_both);
                    flush_deferred_bail(b, deferred_bail, bail_block);
                    b.ins().srem(li, ri)
                };
                b.def_var(i32_vars[ins.dst as usize].unwrap(), rem);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::AddIntImm => {
                let imm = ins.b as i16 as i32;
                if in_s[ins.a as usize] == SpecType::Int {
                    let li = b.use_var(i32_vars[ins.a as usize].unwrap());
                    let ri = b.ins().iconst(types::I32, imm as i64);
                    if plan.bitwise_only_regs[ins.dst as usize] {
                        let s = b.ins().iadd(li, ri);
                        b.def_var(i32_vars[ins.dst as usize].unwrap(), s);
                    } else {
                        let (s, ovf) = b.ins().sadd_overflow(li, ri);
                        record_deferred_bail(b, deferred_bail, ovf);
                        b.def_var(i32_vars[ins.dst as usize].unwrap(), s);
                    }
                } else {
                    let lf = emit_spec_as_f64(
                        b,
                        ins.a as usize,
                        in_s[ins.a as usize],
                        &reg_this_slot,
                        deferred_bail,
                    );
                    let rf = b.ins().f64const(imm as f64);
                    let sf = b.ins().fadd(lf, rf);
                    b.def_var(f64_vars[ins.dst as usize].unwrap(), sf);
                }
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Inc | Op::Dec => {
                let delta = if ins.op == Op::Inc { 1i64 } else { -1i64 };
                if in_s[ins.dst as usize] == SpecType::Int {
                    let cur = b.use_var(i32_vars[ins.dst as usize].unwrap());
                    let dc = b.ins().iconst(types::I32, delta);
                    let (next_i, ovf) = b.ins().sadd_overflow(cur, dc);
                    record_deferred_bail(b, deferred_bail, ovf);
                    b.def_var(i32_vars[ins.dst as usize].unwrap(), next_i);
                } else {
                    let cf = emit_spec_as_f64(
                        b,
                        ins.dst as usize,
                        in_s[ins.dst as usize],
                        &reg_this_slot,
                        deferred_bail,
                    );
                    let df = b.ins().f64const(delta as f64);
                    let nf = b.ins().fadd(cf, df);
                    b.def_var(f64_vars[ins.dst as usize].unwrap(), nf);
                }
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Neg => {
                let fv = emit_spec_as_f64(
                    b,
                    ins.a as usize,
                    in_s[ins.a as usize],
                    &reg_this_slot,
                    deferred_bail,
                );
                let nf = b.ins().fneg(fv);
                b.def_var(f64_vars[ins.dst as usize].unwrap(), nf);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                let li = emit_spec_as_i32(b, ins.a as usize, in_s[ins.a as usize], deferred_bail);
                let ri = emit_spec_as_i32(b, ins.b as usize, in_s[ins.b as usize], deferred_bail);
                let v = match ins.op {
                    Op::BitAnd => b.ins().band(li, ri),
                    Op::BitOr => b.ins().bor(li, ri),
                    Op::BitXor => b.ins().bxor(li, ri),
                    Op::Shl => {
                        let mask = b.ins().band_imm_u(ri, 31);
                        b.ins().ishl(li, mask)
                    }
                    Op::Shr => {
                        let mask = b.ins().band_imm_u(ri, 31);
                        b.ins().sshr(li, mask)
                    }
                    _ => unreachable!(),
                };
                b.def_var(i32_vars[ins.dst as usize].unwrap(), v);
                reg_this_slot[ins.dst as usize] = None;
                const_i32[ins.dst as usize] = None;
            }
            Op::Jump => {
                flush_deferred_bail(b, deferred_bail, bail_block);
                let tgt = ins.get_u32() as usize;
                let tgt_in = plan.entry_states[tgt].as_ref().unwrap();
                emit_opt_spec_coercions(
                    b, out_s, tgt_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                );
                b.ins().jump(pc_blocks[&tgt], &[]);
                terminated = true;
            }
            Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                let tl = in_s[ins.dst as usize];
                let tr = in_s[ins.a as usize];
                let cond = if tl == SpecType::Int && tr == SpecType::Int {
                    let li = b.use_var(i32_vars[ins.dst as usize].unwrap());
                    let ri = b.use_var(i32_vars[ins.a as usize].unwrap());
                    let cc = match ins.op {
                        Op::LtJumpFalse => IntCC::SignedLessThan,
                        Op::LteJumpFalse => IntCC::SignedLessThanOrEqual,
                        Op::GtJumpFalse => IntCC::SignedGreaterThan,
                        Op::GteJumpFalse => IntCC::SignedGreaterThanOrEqual,
                        _ => unreachable!(),
                    };
                    b.ins().icmp(cc, li, ri)
                } else {
                    let (lf, rf) = emit_pair_as_f64(
                        b,
                        ins.dst as usize,
                        tl,
                        ins.a as usize,
                        tr,
                        &reg_this_slot,
                        deferred_bail,
                    );
                    let fcc = match ins.op {
                        Op::LtJumpFalse => FloatCC::LessThan,
                        Op::LteJumpFalse => FloatCC::LessThanOrEqual,
                        Op::GtJumpFalse => FloatCC::GreaterThan,
                        Op::GteJumpFalse => FloatCC::GreaterThanOrEqual,
                        _ => unreachable!(),
                    };
                    b.ins().fcmp(fcc, lf, rf)
                };
                flush_deferred_bail(b, deferred_bail, bail_block);
                emit_branch_with_coercion(b, cond, out_s, pc + 1, ins.b as usize);
                terminated = true;
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                let tl = in_s[ins.dst as usize];
                let tr = in_s[ins.a as usize];
                let (eq_pc, neq_pc) = if ins.op == Op::StrictEqJumpFalse {
                    (pc + 1, ins.b as usize)
                } else {
                    (ins.b as usize, pc + 1)
                };
                match (tl, tr) {
                    (SpecType::Int, SpecType::Int) => {
                        flush_deferred_bail(b, deferred_bail, bail_block);
                        let li = b.use_var(i32_vars[ins.dst as usize].unwrap());
                        let ri = b.use_var(i32_vars[ins.a as usize].unwrap());
                        let eq = b.ins().icmp(IntCC::Equal, li, ri);
                        emit_branch_with_coercion(b, eq, out_s, eq_pc, neq_pc);
                    }
                    (SpecType::Dyn, SpecType::Int) | (SpecType::Int, SpecType::Dyn) => {
                        flush_deferred_bail(b, deferred_bail, bail_block);
                        let (dyn_r, int_r) = if tl == SpecType::Dyn {
                            (ins.dst as usize, ins.a as usize)
                        } else {
                            (ins.a as usize, ins.dst as usize)
                        };
                        let dv = b.use_var(dyn_vars[dyn_r].unwrap());
                        let iv = b.use_var(i32_vars[int_r].unwrap());
                        let ext = b.ins().uextend(types::I64, iv);
                        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                        let boxed_i = b.ins().bor(ext, tag_c);

                        let eq_in = plan.entry_states[eq_pc].as_ref().unwrap();
                        let neq_in = plan.entry_states[neq_pc].as_ref().unwrap();
                        let eq_blk = if needs_spec_coercion(out_s, eq_in) {
                            b.create_block()
                        } else {
                            pc_blocks[&eq_pc]
                        };
                        let neq_blk = if needs_spec_coercion(out_s, neq_in) {
                            b.create_block()
                        } else {
                            pc_blocks[&neq_pc]
                        };

                        let is_eq = b.ins().icmp(IntCC::Equal, dv, boxed_i);
                        let not_eq = b.create_block();
                        b.ins().brif(is_eq, eq_blk, &[], not_eq, &[]);

                        b.switch_to_block(not_eq);
                        let is_tagged = b
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, dv, tag_c);
                        let cmp_f = b.create_block();
                        b.ins().brif(is_tagged, neq_blk, &[], cmp_f, &[]);

                        b.switch_to_block(cmp_f);
                        let df = b.ins().bitcast(types::F64, mem_plain, dv);
                        let rf = b.ins().fcvt_from_sint(types::F64, iv);
                        let feq = b.ins().fcmp(FloatCC::Equal, df, rf);
                        b.ins().brif(feq, eq_blk, &[], neq_blk, &[]);

                        if eq_blk != pc_blocks[&eq_pc] {
                            b.switch_to_block(eq_blk);
                            emit_opt_spec_coercions(
                                b, out_s, eq_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                            );
                            b.ins().jump(pc_blocks[&eq_pc], &[]);
                        }
                        if neq_blk != pc_blocks[&neq_pc] {
                            b.switch_to_block(neq_blk);
                            emit_opt_spec_coercions(
                                b, out_s, neq_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                            );
                            b.ins().jump(pc_blocks[&neq_pc], &[]);
                        }
                    }
                    (SpecType::Float, _) | (_, SpecType::Float) => {
                        let (lf, rf) = emit_pair_as_f64(
                            b,
                            ins.dst as usize,
                            tl,
                            ins.a as usize,
                            tr,
                            &reg_this_slot,
                            deferred_bail,
                        );
                        flush_deferred_bail(b, deferred_bail, bail_block);
                        let feq = b.ins().fcmp(FloatCC::Equal, lf, rf);
                        emit_branch_with_coercion(b, feq, out_s, eq_pc, neq_pc);
                    }
                    (SpecType::Dyn, SpecType::Dyn) => {
                        flush_deferred_bail(b, deferred_bail, bail_block);
                        let lv = b.use_var(dyn_vars[ins.dst as usize].unwrap());
                        let rv = b.use_var(dyn_vars[ins.a as usize].unwrap());
                        let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                        let eq_b = b.ins().icmp(IntCC::Equal, lv, rv);
                        let is_t = b
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, rv, tag_c);
                        let same_t = b.ins().band(eq_b, is_t);
                        let not_same = b.create_block();
                        let eq_in = plan.entry_states[eq_pc].as_ref().unwrap();
                        let neq_in = plan.entry_states[neq_pc].as_ref().unwrap();
                        let eq_blk = if needs_spec_coercion(out_s, eq_in) {
                            b.create_block()
                        } else {
                            pc_blocks[&eq_pc]
                        };
                        let neq_blk = if needs_spec_coercion(out_s, neq_in) {
                            b.create_block()
                        } else {
                            pc_blocks[&neq_pc]
                        };
                        b.ins().brif(same_t, eq_blk, &[], not_same, &[]);

                        b.switch_to_block(not_same);
                        let xa = b.ins().bxor(lv, tag_c);
                        let xc = b.ins().bxor(rv, tag_c);
                        let ored = b.ins().bor(xa, xc);
                        let sh = b.ins().ushr_imm_u(ored, 48);
                        let both_i = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
                        b.ins().brif(both_i, neq_blk, &[], bail_block, &[]);

                        if eq_blk != pc_blocks[&eq_pc] {
                            b.switch_to_block(eq_blk);
                            emit_opt_spec_coercions(
                                b, out_s, eq_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                            );
                            b.ins().jump(pc_blocks[&eq_pc], &[]);
                        }
                        if neq_blk != pc_blocks[&neq_pc] {
                            b.switch_to_block(neq_blk);
                            emit_opt_spec_coercions(
                                b, out_s, neq_in, &i32_vars, &f64_vars, &dyn_vars, mem_plain,
                            );
                            b.ins().jump(pc_blocks[&neq_pc], &[]);
                        }
                    }
                    _ => unreachable!(),
                }
                terminated = true;
            }
            Op::Return => {
                flush_deferred_bail(b, deferred_bail, bail_block);
                let src_t = in_s[ins.a as usize];
                let raw = match src_t {
                    SpecType::Int => b.use_var(i32_vars[ins.a as usize].unwrap()),
                    SpecType::Float => b.use_var(f64_vars[ins.a as usize].unwrap()),
                    SpecType::Dyn => b.use_var(dyn_vars[ins.a as usize].unwrap()),
                    SpecType::Uninit => unreachable!(),
                };
                let coerced = emit_coerce_clval(b, src_t, plan.ret_type, raw, mem_plain);
                b.ins().jump(ret_block, &[coerced.into()]);
                terminated = true;
            }
            Op::ReturnUndefined => {
                flush_deferred_bail(b, deferred_bail, bail_block);
                let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.ins().jump(ret_block, &[u.into()]);
                terminated = true;
            }
            _ => unreachable!(),
        }

        prev_out_state = Some(out_s);
    }

    if !terminated {
        flush_deferred_bail(b, deferred_bail, bail_block);
        let fallback = match plan.ret_type {
            SpecType::Int => zero_i32,
            SpecType::Float => zero_f64,
            SpecType::Dyn | SpecType::Uninit => undef_c,
        };
        b.ins().jump(ret_block, &[fallback.into()]);
    }

    *deferred_bail = None;
    b.switch_to_block(ret_block);
    b.block_params(ret_block)[0]
}

// ============================================================================
// 2. Boxed Pure Method Inlining (for `compile_boxed_body`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn emit_inlined_boxed_method(
    b: &mut FunctionBuilder,
    vm: &Vm,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    mem_plain: MemFlagsData,
    vm_ptr: ClVal,
    objs_ptr: ClVal,
    ov_hdrs_ptr: ClVal,
    slow_call_blk: Block,
    this_val: ClVal,
    this_obj_addr: ClVal,
    arg_vals: &[ClVal],
    plan: &InlinedSpecMethodPlan,
) -> ClVal {
    let typed_args: Vec<(SpecType, ClVal)> =
        arg_vals.iter().map(|&v| (SpecType::Dyn, v)).collect();
    let mut deferred_bail: Option<ClVal> = None;
    let res = emit_inlined_spec_method(
        b,
        vm,
        ptr_ty,
        mem_trusted,
        mem_plain,
        vm_ptr,
        objs_ptr,
        ov_hdrs_ptr,
        slow_call_blk,
        &mut deferred_bail,
        this_val,
        this_obj_addr,
        None,
        &typed_args,
        plan,
    );
    if plan.ret_type == SpecType::Float && !plan.math_calls.is_empty() {
        emit_box_f64_or_int(b, res, mem_plain)
    } else {
        emit_coerce_clval(b, plan.ret_type, SpecType::Dyn, res, mem_plain)
    }
}

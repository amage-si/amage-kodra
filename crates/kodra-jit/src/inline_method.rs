use crate::intrinsics::{classify_builtin, emit_box_f64_or_int, emit_math_intrinsic_boxed, KnownBuiltin};
use crate::pic::{
    emit_fast_pos_mod_const, emit_is_not_f64, emit_is_not_num, emit_is_not_tag, emit_is_tag,
    emit_load_ic_given_obj, emit_load_slot, emit_unbox_obj_addr_and_shape,
    extract_upvalue_free_closure_chunk, find_fused_method_calls, flush_deferred_bail,
    has_accessor_on_shape_chain, record_deferred_bail, resolve_proto_prop_for_shape,
    sample_ic_num_kind, sample_shape_slot_kind, validate_get_prop_ic_for_inline,
    validate_set_prop_overwrite_for_inline, validate_set_prop_transition_for_inline, FusedCallMap,
    SlotSpecKind,
};
use crate::{collect_block_leaders, compute_bitwise_only_regs, needs_spec_coercion, SpecType};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, FuncRef, InstBuilder, MemFlagsData, StackSlot, Value as ClVal};
use cranelift_frontend::{FunctionBuilder, Variable};
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Constant, Op};
use kodra_vm::heap::UpvalueState;
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{
    ObjKind, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, JIT_EXCEPTION_BITS, TAG_BIGINT, TAG_INT,
    TAG_OBJ, TAG_PRIM, TAG_STR, TAG_SYM,
};
use rustc_hash::{FxHashMap, FxHashSet};

pub const MAX_INLINE_DEPTH: usize = 2;
pub const MAX_BOXED_INLINE_DEPTH: usize = 3;
const MAX_INLINE_CODE_LEN: usize = 48;
const MAX_INLINE_REGS: u16 = 16;

pub const MAX_BOXED_INLINE_OPS: usize = 48;
pub const MAX_BOXED_INLINE_DEPTH2_OPS: usize = 36;
pub const MAX_BOXED_INLINE_COMBINED_OPS: usize = 112;
const MAX_BOXED_INLINE_REGS: usize = 24;
const BOXED_VM_CLOSURE_HEADERS_PTR_OFFSET: i32 =
    std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const BOXED_VM_REGS_PTR_OFFSET: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;
const BOXED_VM_TYPEOF_STR_BITS_OFFSET: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
const BOXED_SET_PROP_FORBIDDEN_FLAGS: u8 =
    FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS | FLAG_HAS_OWN_META;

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

// ============================================================================
// 3. Wave 6B Multi-Level Boxed Cross-Function Inliner (up to 48 / 72 ops)
// ============================================================================

/// Subcall target inlined at depth 1 inside a `BoxedInlinePlan`.
pub enum BoxedSubcall {
    Math {
        mc: InlinedMathCall,
        get_ic_idx: usize,
    },
    /// Guarded 1- or 2-way nested JS call (`Op::Call` or `Op::CallThis`), guided by
    /// `PropIc`, `GetUpvalue`, `GetGlobal`, or `vm.call_feedback` (`state in 1..=2`).
    InlineJs {
        /// `Some(pc)` if `GetProp` was fused with `CallThis` (only when `is_this_recv`).
        fused_get_pc: Option<usize>,
        targets: Vec<BoxedSubcallTarget>,
    },
}

pub struct BoxedSubcallTarget {
    /// Expected `callee_chunk_idx` (matched on `ClosureHeader.chunk_idx` when `fused_get_pc.is_none()`).
    pub expected_chunk_idx: usize,
    /// Optional fixed closure `cid` for prototype methods with upvalues.
    pub proto_closure_cid: Option<u32>,
    pub plan: BoxedInlinePlan,
}

/// Analyzed plan for a Wave 6B multi-level boxed inlined method or closure.
pub struct BoxedInlinePlan {
    pub callee_chunk_idx: usize,
    pub total_ops: usize,
    pub known_this_shape: Option<u32>,
    pub uses_upvalues: bool,
    pub uses_this_props: bool,
    pub uses_proto_epoch: bool,
    /// `true` if body executes `Op::SetProp` or a non-return-literal `Op::NewObjectLiteral`
    /// (or calls a subcall with side effects). When `false`, ANY unexpected guard miss bails
    /// cleanly to `slow_call_blk` with ZERO side effects and ZERO VM mutation!
    pub has_side_effects: bool,
    /// `true` when `may_mutate_vm` even when return-literal SROA is NOT active.
    pub has_non_sroa_alloc: bool,
    /// If every `Return` returns a fresh `NewObjectLiteral` with identical distinct non-`__proto__`
    /// keys (`<= INLINE_SLOTS`) that never escapes inside the callee, holds those keys so the
    /// caller's `escape.rs` SROA can scalar-replace the returned object with 0 heap allocations!
    pub ret_literal_keys: Option<Vec<Atom>>,
    pub ret_literal_alloc_pcs: FxHashSet<usize>,
    /// `this` property slots resolved statically when `known_this_shape.is_some()`.
    pub this_prop_slots: FxHashMap<usize, u16>,
    /// `SetProp` own slots (`(shape_id, slot, target_shape_opt)`) resolved statically.
    pub set_prop_slots: FxHashMap<usize, (u32, u16, Option<u32>)>,
    pub fused_get_pcs: FxHashSet<usize>,
    pub math_global_bits: FxHashMap<usize, u64>,
    pub subcalls: FxHashMap<usize, BoxedSubcall>,
}

impl BoxedInlinePlan {
    /// Returns `true` if emitting this plan (with `sroa_active` indicating whether
    /// `ret_literal_keys` is being scalar-replaced by the caller) never mutates VM state
    /// (`objects_ptr`, shapes, properties), so caller's caches stay 100% live!
    #[inline]
    pub fn is_vm_non_mutating(&self, sroa_active: bool) -> bool {
        if self.has_side_effects {
            return false;
        }
        if self.ret_literal_keys.is_some() && !sroa_active {
            return false;
        }
        !self.has_non_sroa_alloc
    }
}

/// Fast check for `LazyCraneliftJit::compile_chunk_opt`: does `chunk_idx` have at least one
/// actionable `vm.call_feedback` (`state in 1..=2`) target small enough for Tier-2 inlining?
#[allow(dead_code)]
pub fn has_actionable_call_feedback_inline(vm: &Vm, chunk_idx: usize) -> bool {
    let Some(sites) = vm.call_feedback.get(chunk_idx) else {
        return false;
    };
    for fb in sites {
        if !(1..=2).contains(&fb.state) || fb.len == 0 {
            continue;
        }
        let n = (fb.len as usize).min(fb.entries.len());
        for e in &fb.entries[..n] {
            let cid = e.callee_chunk as usize;
            if cid == chunk_idx {
                continue;
            }
            if let Some(ch) = vm.program.chunks.get(cid) {
                if !ch.code.is_empty()
                    && ch.code.len() <= MAX_BOXED_INLINE_OPS
                    && (ch.max_regs as usize) <= MAX_BOXED_INLINE_REGS
                    && !ch.is_async
                    && !ch.is_generator
                    && !ch.is_class_ctor
                    && !ch.uses_arguments
                    && !ch.has_rest_param
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Helper: discover a unanimous closure chunk stored in `caller_chunk_idx`'s upvalue slot `uv_idx`.
fn discover_uv_chunk(vm: &Vm, caller_chunk_idx: usize, uv_idx: usize) -> Option<usize> {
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

/// Detects whether every `Op::Return` in `chunk` returns an unescaped fresh `Op::NewObjectLiteral`
/// with the exact same distinct non-`__proto__` static keys (`<= INLINE_SLOTS`).
fn detect_ret_literal(vm: &Vm, chunk: &kodra_bytecode::Chunk) -> Option<(Vec<Atom>, FxHashSet<usize>)> {
    let code_len = chunk.code.len();
    let max_regs = chunk.max_regs as usize;
    if code_len == 0 || max_regs == 0 {
        return None;
    }
    if !chunk.code.iter().any(|ins| ins.op == Op::NewObjectLiteral) {
        return None;
    }
    // Simple DAG forward tracking (callee has strictly forward jumps!).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LitSrc {
        Alloc(usize),
        Other,
    }
    let join = |a: LitSrc, b: LitSrc| -> LitSrc {
        match (a, b) {
            (LitSrc::Alloc(x), LitSrc::Alloc(y)) if x == y => LitSrc::Alloc(x),
            _ => LitSrc::Other,
        }
    };
    let mut in_st: Vec<Option<Vec<LitSrc>>> = vec![None; code_len];
    in_st[0] = Some(vec![LitSrc::Other; max_regs]);

    let mut alloc_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut ret_alloc_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut saw_return = false;

    for pc in 0..code_len {
        let Some(mut st) = in_st[pc].clone() else {
            continue;
        };
        let ins = chunk.code[pc];
        // Check reads before overwrite: any read of a tracked `LitSrc::Alloc` other than
        // `Move` or `Return` disqualifies return-literal SROA.
        if !matches!(ins.op, Op::Move | Op::Return) {
            for r in 0..max_regs {
                if matches!(st[r], LitSrc::Alloc(_)) && crate::pic::instr_reads_reg(ins, r as u16) {
                    return None;
                }
            }
        }
        match ins.op {
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                let site_idx = ins.a as usize;
                let site = chunk.obj_sites.get(site_idx)?;
                if count <= INLINE_SLOTS && site.keys.len() == count {
                    st[ins.dst as usize] = LitSrc::Alloc(pc);
                    alloc_pcs.insert(pc);
                } else {
                    st[ins.dst as usize] = LitSrc::Other;
                }
            }
            Op::Move => {
                st[ins.dst as usize] = st[ins.a as usize];
            }
            Op::Return => {
                saw_return = true;
                let LitSrc::Alloc(apc) = st[ins.a as usize] else {
                    return None;
                };
                ret_alloc_pcs.insert(apc);
                continue;
            }
            Op::ReturnUndefined => return None,
            _ => {
                if let Some(w) = crate::pic::instr_writes_reg(ins) {
                    if (w as usize) < max_regs {
                        st[w as usize] = LitSrc::Other;
                    }
                }
            }
        }
        let mut push = |tgt: usize| {
            if tgt >= code_len {
                return;
            }
            match &mut in_st[tgt] {
                None => in_st[tgt] = Some(st.clone()),
                Some(prev) => {
                    for r in 0..max_regs {
                        prev[r] = join(prev[r], st[r]);
                    }
                }
            }
        };
        match ins.op {
            Op::Jump => push(ins.get_u32() as usize),
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                push(ins.get_u32() as usize);
                push(pc + 1);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                push(ins.b as usize);
                push(pc + 1);
            }
            _ => push(pc + 1),
        }
    }
    if !saw_return || ret_alloc_pcs.is_empty() {
        return None;
    }
    // Verify all returned literals share identical, distinct, non-`__proto__` keys.
    let mut canonical_keys: Option<Vec<Atom>> = None;
    for &apc in &ret_alloc_pcs {
        let ins = chunk.code[apc];
        let keys = &chunk.obj_sites[ins.a as usize].keys;
        if keys.len() > INLINE_SLOTS {
            return None;
        }
        for (i, &k) in keys.iter().enumerate() {
            if vm.interner.resolve(k) == "__proto__" || keys[..i].contains(&k) {
                return None;
            }
        }
        match &canonical_keys {
            None => canonical_keys = Some(keys.clone()),
            Some(prev) if prev.as_slice() == keys.as_slice() => {}
            Some(_) => return None,
        }
    }
    Some((canonical_keys?, ret_alloc_pcs))
}

/// Analyzes whether `callee_chunk_idx` can be inlined into a boxed Cranelift function
/// (up to 48 ops per function, up to 3-level nesting with combined budget <= 112 ops).
///
/// Supports `Math.*`, `typeof`, `if`/`else`, `GetProp` (including negative `state == 5`/`kind == 2`),
/// `SetProp`, `NewObjectLiteral`, `GetUpvalue`, `GetGlobal`, and 3-level nested calls guided by
/// BOTH `PropIc` and `vm.call_feedback`.
pub fn analyze_boxed_inline_plan(
    vm: &Vm,
    callee_chunk_idx: usize,
    known_this_shape: Option<u32>,
    is_method_call: bool,
    argc: usize,
    depth: usize,
    active_chunks: &[usize],
    used_ops: usize,
) -> Option<BoxedInlinePlan> {
    if depth >= MAX_BOXED_INLINE_DEPTH || active_chunks.contains(&callee_chunk_idx) {
        return None;
    }
    let chunk = vm.program.chunks.get(callee_chunk_idx)?;
    let max_ops_here = if depth >= 2 {
        MAX_BOXED_INLINE_DEPTH2_OPS
    } else {
        MAX_BOXED_INLINE_OPS
    };
    if chunk.code.is_empty()
        || chunk.code.len() > max_ops_here
        || used_ops + chunk.code.len() > MAX_BOXED_INLINE_COMBINED_OPS
        || (chunk.max_regs as usize) > MAX_BOXED_INLINE_REGS
        || chunk.is_async
        || chunk.is_generator
        || chunk.is_class_ctor
        || chunk.uses_arguments
        || chunk.has_rest_param
        || argc > 6
    {
        return None;
    }
    // For plain `Op::Call`, reject sloppy functions that read `LoadThis` (sloppy `this` -> globalThis).
    if !is_method_call
        && !chunk.is_strict
        && !chunk.is_arrow
        && chunk.code.iter().any(|ins| ins.op == Op::LoadThis)
    {
        return None;
    }

    let code_len = chunk.code.len();
    let max_regs = chunk.max_regs as usize;
    let leaders = collect_block_leaders(chunk);
    let fused = find_fused_method_calls(chunk, &leaders);

    let mut fb_by_pc: FxHashMap<usize, &kodra_bytecode::CallSiteFeedback> = FxHashMap::default();
    if let Some(sites) = vm.call_feedback.get(callee_chunk_idx) {
        for fb in sites {
            if (1..=2).contains(&fb.state) && fb.len > 0 {
                fb_by_pc.insert(fb.pc as usize, fb);
            }
        }
    }

    let mut next_active = Vec::with_capacity(active_chunks.len() + 1);
    next_active.extend_from_slice(active_chunks);
    next_active.push(callee_chunk_idx);

    let mut total_ops = chunk.code.len();
    let mut uses_upvalues = false;
    let mut uses_this_props = false;
    let mut uses_proto_epoch = false;
    let mut has_side_effects = false;
    let mut has_non_sroa_alloc = false;
    let mut has_bitwise = false;

    let mut this_prop_slots: FxHashMap<usize, u16> = FxHashMap::default();
    let mut set_prop_slots: FxHashMap<usize, (u32, u16, Option<u32>)> = FxHashMap::default();
    let mut fused_get_pcs: FxHashSet<usize> = FxHashSet::default();
    let mut math_global_bits: FxHashMap<usize, u64> = FxHashMap::default();
    let mut subcalls: FxHashMap<usize, BoxedSubcall> = FxHashMap::default();

    // Return-literal analysis only for top-level (depth 0) inlined calls!
    let (ret_literal_keys, ret_literal_alloc_pcs) = if depth == 0 {
        match detect_ret_literal(vm, chunk) {
            Some((keys, pcs)) => (Some(keys), pcs),
            None => (None, FxHashSet::default()),
        }
    } else {
        (None, FxHashSet::default())
    };

    // Track basic-block-local `is_this`, `is_math`, `uv_src`, `global_src` for subcall resolution.
    let mut is_this = vec![false; max_regs];
    let mut is_math = vec![false; max_regs];
    let mut uv_src: Vec<Option<usize>> = vec![None; max_regs];
    let mut global_src: Vec<Option<Atom>> = vec![None; max_regs];

    for (pc, &ins) in chunk.code.iter().enumerate() {
        if leaders.contains(&pc) {
            is_this.fill(false);
            is_math.fill(false);
            uv_src.fill(None);
            global_src.fill(None);
        }

        // Check fused `GetProp` feeding `CallThis` (either `Math.*` or `this.sub()`).
        if let Some(info) = fused.by_get.get(&pc) {
            if is_math[info.recv_reg as usize] {
                let ic = chunk.prop_ics.get(info.ic_idx)?;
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
                                    | KnownBuiltin::MathRound
                                    | KnownBuiltin::MathAbs
                                    | KnownBuiltin::MathSqrt
                                    | KnownBuiltin::MathMin
                                    | KnownBuiltin::MathMax
                                    | KnownBuiltin::MathImul
                                    | KnownBuiltin::MathClz32
                            )
                        ) {
                            fused_get_pcs.insert(pc);
                            continue;
                        }
                    }
                }
            } else if is_this[info.recv_reg as usize] {
                if let Some(this_sh) = known_this_shape {
                    let ic = chunk.prop_ics.get(info.ic_idx)?;
                    if let Some((_, _, fn_val)) = resolve_proto_prop_for_shape(vm, this_sh, ic.atom)
                    {
                        if crate::pic::extract_direct_jit_closure(vm, fn_val).is_some() {
                            fused_get_pcs.insert(pc);
                            continue;
                        }
                    }
                }
            }
        }

        let clear_dst = |d: usize,
                         it: &mut [bool],
                         im: &mut [bool],
                         uv: &mut [Option<usize>],
                         gl: &mut [Option<Atom>]| {
            if d < it.len() {
                it[d] = false;
                im[d] = false;
                uv[d] = None;
                gl[d] = None;
            }
        };

        match ins.op {
            Op::LoadUndefined | Op::LoadNull | Op::LoadBool | Op::LoadInt => {
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                match chunk.consts.get(ci)? {
                    Constant::Float(_) | Constant::Str(_) => {}
                    _ => return None,
                }
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::LoadThis => {
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
                is_this[ins.dst as usize] = true;
            }
            Op::Move => {
                let s = ins.a as usize;
                let d = ins.dst as usize;
                is_this[d] = is_this[s];
                is_math[d] = is_math[s];
                uv_src[d] = uv_src[s];
                global_src[d] = global_src[s];
            }
            Op::GetUpvalue => {
                let uvi = ins.a as usize;
                if uvi >= chunk.upvalues.len() {
                    return None;
                }
                uses_upvalues = true;
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
                uv_src[ins.dst as usize] = Some(uvi);
            }
            Op::GetGlobal => {
                let atom = Atom(ins.get_u32());
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
                global_src[ins.dst as usize] = Some(atom);
                if atom == atoms::MATH {
                    if let Some(mv) = vm.get_global(atoms::MATH) {
                        if mv.as_obj_id().is_some() {
                            math_global_bits.insert(pc, mv.bits());
                            is_math[ins.dst as usize] = true;
                        }
                    }
                } else if vm.get_global(atom).is_none() {
                    return None;
                }
            }
            Op::GetProp => {
                let ic = chunk.prop_ics.get(ins.b as usize)?;
                if is_this[ins.a as usize] {
                    if let Some(this_sh) = known_this_shape {
                        if has_accessor_on_shape_chain(vm, this_sh, ic.atom) {
                            return None;
                        }
                        if let Some(slot) = vm.heap.shapes.get(this_sh).lookup(ic.atom) {
                            this_prop_slots.insert(pc, slot);
                            uses_this_props = true;
                        } else if let Some(u_proto) = validate_get_prop_ic_for_inline(vm, *ic) {
                            uses_proto_epoch |= u_proto;
                        } else {
                            return None;
                        }
                    } else if let Some(u_proto) = validate_get_prop_ic_for_inline(vm, *ic) {
                        uses_proto_epoch |= u_proto;
                    } else {
                        return None;
                    }
                } else if let Some(u_proto) = validate_get_prop_ic_for_inline(vm, *ic) {
                    uses_proto_epoch |= u_proto;
                } else {
                    return None;
                }
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::SetProp => {
                let ic = chunk.prop_ics.get(ins.b as usize)?;
                if is_this[ins.dst as usize] {
                    if let Some(this_sh) = known_this_shape {
                        let slot = vm.heap.shapes.get(this_sh).lookup(ic.atom)?;
                        if !validate_set_prop_overwrite_for_inline(vm, this_sh, slot, ic.atom) {
                            return None;
                        }
                        set_prop_slots.insert(pc, (this_sh, slot, None));
                        uses_this_props = true;
                    } else if ic.state == 1
                        && validate_set_prop_overwrite_for_inline(vm, ic.shape_id, ic.slot, ic.atom)
                    {
                        set_prop_slots.insert(pc, (ic.shape_id, ic.slot, None));
                    } else if ic.state == 2
                        && validate_set_prop_transition_for_inline(
                            vm,
                            ic.shape_id,
                            ic.target_shape_id,
                            ic.slot,
                            ic.atom,
                        )
                    {
                        set_prop_slots.insert(pc, (ic.shape_id, ic.slot, Some(ic.target_shape_id)));
                        uses_proto_epoch = true;
                    } else {
                        return None;
                    }
                } else if ic.state == 1
                    && validate_set_prop_overwrite_for_inline(vm, ic.shape_id, ic.slot, ic.atom)
                {
                    set_prop_slots.insert(pc, (ic.shape_id, ic.slot, None));
                } else if ic.state == 2
                    && validate_set_prop_transition_for_inline(
                        vm,
                        ic.shape_id,
                        ic.target_shape_id,
                        ic.slot,
                        ic.atom,
                    )
                {
                    set_prop_slots.insert(pc, (ic.shape_id, ic.slot, Some(ic.target_shape_id)));
                    uses_proto_epoch = true;
                } else {
                    return None;
                }
                has_side_effects = true;
            }
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                let site_idx = ins.a as usize;
                let site = chunk.obj_sites.get(site_idx)?;
                if count > INLINE_SLOTS || site.keys.len() != count {
                    return None;
                }
                if !ret_literal_alloc_pcs.contains(&pc) {
                    has_non_sroa_alloc = true;
                    has_side_effects = true;
                }
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr
            | Op::BitNot => {
                has_bitwise = true;
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::AddIntImm
            | Op::Neg
            | Op::Not
            | Op::Typeof
            | Op::StrictEq
            | Op::StrictNeq
            | Op::Lt
            | Op::Lte
            | Op::Gt
            | Op::Gte => {
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::Inc | Op::Dec => {
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                let tgt = ins.get_u32() as usize;
                if tgt <= pc || tgt >= code_len {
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
                if tgt <= pc || tgt >= code_len {
                    return None;
                }
            }
            Op::CallThis => {
                let sub_argc = ins.flags as usize;
                let mut handled = false;
                if let Some(info) = fused.by_call.get(&pc) {
                    if fused_get_pcs.contains(&info.get_pc) {
                        let ic = chunk.prop_ics[info.ic_idx];
                        if is_math[info.recv_reg as usize] {
                            let math_oid = vm.get_global(atoms::MATH)?.as_obj_id()?;
                            let math_shape = vm.heap.objects[math_oid as usize].shape;
                            let fn_slot = vm.heap.shapes.get(math_shape).lookup(ic.atom)?;
                            let fn_val = vm.heap.get_slot(math_oid, fn_slot);
                            let builtin = classify_builtin(vm, fn_val)?;
                            let arity_ok = match builtin {
                                KnownBuiltin::MathFloor
                                | KnownBuiltin::MathCeil
                                | KnownBuiltin::MathTrunc
                                | KnownBuiltin::MathRound
                                | KnownBuiltin::MathAbs
                                | KnownBuiltin::MathSqrt
                                | KnownBuiltin::MathClz32 => sub_argc == 1,
                                KnownBuiltin::MathImul
                                | KnownBuiltin::MathMin
                                | KnownBuiltin::MathMax => sub_argc == 2,
                                _ => false,
                            };
                            if !arity_ok {
                                return None;
                            }
                            subcalls.insert(
                                pc,
                                BoxedSubcall::Math {
                                    mc: InlinedMathCall {
                                        builtin,
                                        math_oid,
                                        math_shape,
                                        fn_slot,
                                        expected_fn_bits: fn_val.bits(),
                                    },
                                    get_ic_idx: info.ic_idx,
                                },
                            );
                            handled = true;
                        } else if is_this[info.recv_reg as usize] {
                            let this_sh = known_this_shape?;
                            let (_, _, fn_val) = resolve_proto_prop_for_shape(vm, this_sh, ic.atom)?;
                            let dc = crate::pic::extract_direct_jit_closure(vm, fn_val)?;
                            let sub_plan = analyze_boxed_inline_plan(
                                vm,
                                dc.callee_chunk_idx,
                                Some(this_sh),
                                true,
                                sub_argc,
                                depth + 1,
                                &next_active,
                                used_ops + total_ops,
                            )?;
                            total_ops += sub_plan.total_ops;
                            uses_upvalues |= sub_plan.uses_upvalues;
                            uses_this_props |= sub_plan.uses_this_props;
                            uses_proto_epoch = true;
                            has_side_effects |= sub_plan.has_side_effects;
                            has_non_sroa_alloc |=
                                sub_plan.has_non_sroa_alloc || sub_plan.ret_literal_keys.is_some();
                            subcalls.insert(
                                pc,
                                BoxedSubcall::InlineJs {
                                    fused_get_pc: Some(info.get_pc),
                                    targets: vec![BoxedSubcallTarget {
                                        expected_chunk_idx: dc.callee_chunk_idx,
                                        proto_closure_cid: dc.has_upvalues.then_some(dc.cid),
                                        plan: sub_plan,
                                    }],
                                },
                            );
                            handled = true;
                        }
                    }
                }
                if !handled {
                    // Try `vm.call_feedback` (`state in 1..=2`, or mono at depth >= 1) for non-fused `CallThis` inside callee!
                    let fb = fb_by_pc.get(&pc)?;
                    if depth >= 1 && fb.len > 1 {
                        return None;
                    }
                    let n = (fb.len as usize).min(2);
                    let mut targets = Vec::with_capacity(n);
                    for e in &fb.entries[..n] {
                        if e.callee_chunk == u32::MAX {
                            continue;
                        }
                        let sub_cidx = e.callee_chunk as usize;
                        let rshape = (e.recv_shape != u32::MAX).then_some(e.recv_shape);
                        let sub_plan = analyze_boxed_inline_plan(
                            vm,
                            sub_cidx,
                            rshape,
                            true,
                            sub_argc,
                            depth + 1,
                            &next_active,
                            used_ops + total_ops,
                        )?;
                        total_ops += sub_plan.total_ops;
                        uses_upvalues |= sub_plan.uses_upvalues;
                        uses_proto_epoch |= sub_plan.uses_proto_epoch;
                        has_side_effects |= sub_plan.has_side_effects;
                        has_non_sroa_alloc |=
                            sub_plan.has_non_sroa_alloc || sub_plan.ret_literal_keys.is_some();
                        targets.push(BoxedSubcallTarget {
                            expected_chunk_idx: sub_cidx,
                            proto_closure_cid: None,
                            plan: sub_plan,
                        });
                    }
                    if targets.is_empty() {
                        return None;
                    }
                    subcalls.insert(
                        pc,
                        BoxedSubcall::InlineJs {
                            fused_get_pc: None,
                            targets,
                        },
                    );
                }
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::Call => {
                let sub_argc = ins.flags as usize;
                let mut cand_chunks: Vec<usize> = Vec::new();
                // 1. Prefer `vm.call_feedback` (`state in 1..=2`, or mono at depth >= 1)
                if let Some(fb) = fb_by_pc.get(&pc) {
                    if depth == 0 || fb.len == 1 {
                        let n = (fb.len as usize).min(2);
                        for e in &fb.entries[..n] {
                            if e.callee_chunk != u32::MAX {
                                let c = e.callee_chunk as usize;
                                if !cand_chunks.contains(&c) {
                                    cand_chunks.push(c);
                                }
                            }
                        }
                    }
                }
                // 2. Fallback: upvalue-captured helper or global helper!
                if cand_chunks.is_empty() {
                    if let Some(uvi) = uv_src[ins.a as usize] {
                        if let Some(c) = discover_uv_chunk(vm, callee_chunk_idx, uvi) {
                            cand_chunks.push(c);
                        }
                    } else if let Some(atom) = global_src[ins.a as usize] {
                        if let Some(gv) = vm.get_global(atom) {
                            if let Some(dc) = crate::pic::extract_direct_jit_closure(vm, gv) {
                                cand_chunks.push(dc.callee_chunk_idx);
                            }
                        }
                    }
                }
                if cand_chunks.is_empty() {
                    return None;
                }
                let mut targets = Vec::with_capacity(cand_chunks.len());
                for sub_cidx in cand_chunks {
                    let sub_plan = analyze_boxed_inline_plan(
                        vm,
                        sub_cidx,
                        None,
                        false,
                        sub_argc,
                        depth + 1,
                        &next_active,
                        used_ops + total_ops,
                    )?;
                    total_ops += sub_plan.total_ops;
                    uses_upvalues |= sub_plan.uses_upvalues;
                    uses_proto_epoch |= sub_plan.uses_proto_epoch;
                    has_side_effects |= sub_plan.has_side_effects;
                    has_non_sroa_alloc |=
                        sub_plan.has_non_sroa_alloc || sub_plan.ret_literal_keys.is_some();
                    targets.push(BoxedSubcallTarget {
                        expected_chunk_idx: sub_cidx,
                        proto_closure_cid: None,
                        plan: sub_plan,
                    });
                }
                subcalls.insert(
                    pc,
                    BoxedSubcall::InlineJs {
                        fused_get_pc: None,
                        targets,
                    },
                );
                clear_dst(ins.dst as usize, &mut is_this, &mut is_math, &mut uv_src, &mut global_src);
            }
            Op::Return | Op::ReturnUndefined => {}
            _ => return None,
        }
    }

    if used_ops + total_ops > MAX_BOXED_INLINE_COMBINED_OPS {
        return None;
    }
    // Bitwise ops rely on pure-bailout for BigInt/non-int coercion, so only allow in pure plans.
    if has_side_effects && has_bitwise {
        return None;
    }

    Some(BoxedInlinePlan {
        callee_chunk_idx,
        total_ops,
        known_this_shape,
        uses_upvalues,
        uses_this_props,
        uses_proto_epoch,
        has_side_effects,
        has_non_sroa_alloc,
        ret_literal_keys,
        ret_literal_alloc_pcs,
        this_prop_slots,
        set_prop_slots,
        fused_get_pcs,
        math_global_bits,
        subcalls,
    })
}

/// Shared caller context passed to `emit_boxed_inline_plan`.
pub struct BoxedInlineEmitCtx<'a> {
    pub vm: &'a Vm,
    pub ptr_ty: types::Type,
    pub mem_trusted: MemFlagsData,
    pub mem_plain: MemFlagsData,
    pub vm_ptr: ClVal,
    pub objs_ptr_var: Variable,
    pub ov_hdrs_ptr_var: Option<Variable>,
    pub upvalues_ptr_var: Option<Variable>,
    pub scratch_slot: StackSlot,
    pub exc_block: Block,
    pub expected_proto_epoch: u64,
    pub f_add: FuncRef,
    pub f_sub: FuncRef,
    pub f_mul: FuncRef,
    pub f_div: FuncRef,
    pub f_rem: FuncRef,
    pub f_inc_dec: FuncRef,
    pub f_neg_slow: FuncRef,
    pub f_lt: FuncRef,
    pub f_lte: FuncRef,
    pub f_strict_eq: FuncRef,
    pub f_is_truthy: FuncRef,
    pub f_js_typeof: FuncRef,
    pub f_get_global: FuncRef,
    pub f_get_prop: FuncRef,
    pub f_set_prop: FuncRef,
    pub f_load_str_const_fill: FuncRef,
    pub f_call: FuncRef,
    pub f_refill_obj_slab: FuncRef,
    pub f_resolve_obj_lit_shape: FuncRef,
    pub site_shape_cells: &'a mut Vec<Box<u32>>,
    pub str_const_cells: &'a mut Vec<Box<crate::pic::JitStrConstCell>>,
    pub str_const_cell_map: &'a mut FxHashMap<(usize, u32), usize>,
}

#[inline]
fn bi_both_int(b: &mut FunctionBuilder, a: ClVal, c: ClVal) -> ClVal {
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let xa = b.ins().bxor(a, tag_c);
    let xc = b.ins().bxor(c, tag_c);
    let ored = b.ins().bor(xa, xc);
    let sh = b.ins().ushr_imm_u(ored, 48);
    b.ins().icmp_imm_s(IntCC::Equal, sh, 0)
}

#[inline]
fn bi_both_num(b: &mut FunctionBuilder, a: ClVal, c: ClVal) -> ClVal {
    let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
    let mx = b.ins().umax(a, c);
    b.ins().icmp(IntCC::UnsignedLessThan, mx, prim_c)
}

#[inline]
fn bi_box_int(b: &mut FunctionBuilder, iv: ClVal) -> ClVal {
    let ext = b.ins().uextend(types::I64, iv);
    let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
    b.ins().bor(ext, tag_c)
}

#[inline]
fn bi_box_f64_canon(b: &mut FunctionBuilder, mem_plain: MemFlagsData, fv: ClVal) -> ClVal {
    let is_nan = b.ins().fcmp(FloatCC::NotEqual, fv, fv);
    let raw = b.ins().bitcast(types::I64, mem_plain, fv);
    let canon = b.ins().iconst(types::I64, CANONICAL_NAN as i64);
    b.ins().select(is_nan, canon, raw)
}

#[inline]
fn bi_reload_vm_ptrs(b: &mut FunctionBuilder, ctx: &BoxedInlineEmitCtx<'_>) {
    let fresh_objs = b.ins().load(ctx.ptr_ty, ctx.mem_trusted, ctx.vm_ptr, 0);
    b.def_var(ctx.objs_ptr_var, fresh_objs);
    if let Some(ov_v) = ctx.ov_hdrs_ptr_var {
        let fresh_ov = b.ins().load(ctx.ptr_ty, ctx.mem_trusted, ctx.vm_ptr, 48);
        b.def_var(ov_v, fresh_ov);
    }
    if let Some(uv_v) = ctx.upvalues_ptr_var {
        let fresh_uv = b.ins().load(
            ctx.ptr_ty,
            ctx.mem_trusted,
            ctx.vm_ptr,
            crate::VM_UPVALUES_PTR_OFFSET,
        );
        b.def_var(uv_v, fresh_uv);
    }
}

#[inline]
fn bi_check_exc(b: &mut FunctionBuilder, val: ClVal, exc_block: Block) {
    let exc_c = b.ins().iconst(types::I64, JIT_EXCEPTION_BITS as i64);
    let is_exc = b.ins().icmp(IntCC::Equal, val, exc_c);
    let ok = b.create_block();
    b.ins().brif(is_exc, exc_block, &[], ok, &[]);
    b.switch_to_block(ok);
}

/// Emits a `BoxedInlinePlan` directly into the caller's Cranelift `FunctionBuilder`.
///
/// - When `plan.has_side_effects == false`: any runtime guard/type miss jumps to `slow_call_blk`
///   with zero side effects (caller keeps `objs_ptr` & `shape_cache` live!).
/// - When `plan.has_side_effects == true`: ZERO branches back to `slow_call_blk` occur after
///   body entry; all slow cases execute inline VM helpers + `exc_block` so side effects are
///   NEVER double-executed.
/// - When `sroa_out_vars` is `Some(fields)` (matching `plan.ret_literal_keys`): the returned
///   `NewObjectLiteral` is scalar-replaced straight into `fields` with ZERO heap allocation!
#[allow(clippy::too_many_arguments)]
pub fn emit_boxed_inline_plan(
    b: &mut FunctionBuilder,
    ctx: &mut BoxedInlineEmitCtx<'_>,
    this_val: ClVal,
    this_obj_addr: Option<ClVal>,
    callee_uv_ptr: Option<ClVal>,
    arg_vals: &[ClVal],
    plan: &BoxedInlinePlan,
    slow_call_blk: Block,
    sroa_out_vars: Option<&[Variable]>,
) -> ClVal {
    let chunk = &ctx.vm.program.chunks[plan.callee_chunk_idx];
    let max_regs = chunk.max_regs as usize;
    let ptr_ty = ctx.ptr_ty;
    let mem_trusted = ctx.mem_trusted;
    let mem_plain = ctx.mem_plain;
    let vm_ptr = ctx.vm_ptr;
    let zero_ptr = b.ins().iconst(ptr_ty, 0);
    let undef_c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
    let pure_bail = !plan.has_side_effects;
    let sroa_count = sroa_out_vars.map_or(0, |v| v.len());

    let mut vars = Vec::with_capacity(max_regs);
    for r in 0..max_regs {
        let v = b.declare_var(types::I64);
        let init = if r < (chunk.param_count as usize) {
            arg_vals.get(r).copied().unwrap_or(undef_c)
        } else {
            undef_c
        };
        b.def_var(v, init);
        vars.push(v);
    }

    // If scalar-replacing the returned `NewObjectLiteral`, hold per-register field SSA tuples.
    let mut sroa_reg_fields: Vec<Option<Vec<Variable>>> = if sroa_count > 0 {
        vec![None; max_regs]
    } else {
        Vec::new()
    };

    let leaders = collect_block_leaders(chunk);
    let mut pc_blocks: FxHashMap<usize, Block> = FxHashMap::default();
    for &lpc in &leaders {
        if lpc < chunk.code.len() {
            pc_blocks.insert(lpc, b.create_block());
        }
    }
    let ret_blk = b.create_block();
    if sroa_count > 0 {
        for _ in 0..sroa_count {
            b.append_block_param(ret_blk, types::I64);
        }
    } else {
        b.append_block_param(ret_blk, types::I64);
    }
    b.ins().jump(pc_blocks[&0], &[]);

    let mut terminated = true;
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if let Some(&blk) = pc_blocks.get(&pc) {
            if !terminated {
                b.ins().jump(blk, &[]);
            }
            b.switch_to_block(blk);
            terminated = false;
        }
        if terminated {
            continue;
        }
        if plan.fused_get_pcs.contains(&pc) {
            continue;
        }

        let site_u64 = ((plan.callee_chunk_idx as u64) << 32) | (pc as u64);

        match ins.op {
            Op::LoadUndefined => {
                let c = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
            }
            Op::LoadNull => {
                let c = b.ins().iconst(types::I64, Value::NULL.bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
            }
            Op::LoadBool => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_bool(ins.flags != 0).bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
            }
            Op::LoadInt => {
                let c = b
                    .ins()
                    .iconst(types::I64, Value::from_int(ins.get_i32()).bits() as i64);
                b.def_var(vars[ins.dst as usize], c);
            }
            Op::LoadConst => {
                let ci = ins.get_u32();
                match chunk.consts[ci as usize] {
                    Constant::Float(f) => {
                        let c = b.ins().iconst(types::I64, Value::from_f64(f).bits() as i64);
                        b.def_var(vars[ins.dst as usize], c);
                    }
                    Constant::Str(_) => {
                        let cell_ptr = crate::pic::get_or_alloc_str_const_cell(
                            ctx.str_const_cells,
                            ctx.str_const_cell_map,
                            plan.callee_chunk_idx,
                            ci,
                        );
                        let sv = crate::pic::emit_load_str_const_inline(
                            b,
                            ptr_ty,
                            mem_trusted,
                            vm_ptr,
                            crate::VM_IC_VALID_EPOCH_OFFSET,
                            ctx.f_load_str_const_fill,
                            plan.callee_chunk_idx,
                            ci,
                            cell_ptr,
                        );
                        b.def_var(vars[ins.dst as usize], sv);
                    }
                    _ => unreachable!(),
                }
            }
            Op::LoadThis => {
                b.def_var(vars[ins.dst as usize], this_val);
            }
            Op::Move => {
                let s = ins.a as usize;
                let d = ins.dst as usize;
                if sroa_count > 0 && sroa_reg_fields[s].is_some() {
                    let src_f = sroa_reg_fields[s].clone().unwrap();
                    let dst_f: Vec<Variable> = src_f
                        .iter()
                        .map(|&sv| {
                            let val = b.use_var(sv);
                            let dv = b.declare_var(types::I64);
                            b.def_var(dv, val);
                            dv
                        })
                        .collect();
                    sroa_reg_fields[d] = Some(dst_f);
                } else {
                    let v = b.use_var(vars[s]);
                    b.def_var(vars[d], v);
                    if sroa_count > 0 {
                        sroa_reg_fields[d] = None;
                    }
                }
            }
            Op::GetUpvalue => {
                let cuv_ptr = callee_uv_ptr.expect("callee_uv_ptr required for GetUpvalue");
                let uvp = b.use_var(ctx.upvalues_ptr_var.expect("upvalues_ptr_var"));
                let uv_idx = ins.a as usize;
                let uv_id = b
                    .ins()
                    .load(types::I32, mem_trusted, cuv_ptr, (uv_idx * 4) as i32);
                let uv_id_p = b.ins().uextend(ptr_ty, uv_id);
                let uv_off = b.ins().ishl_imm_u(uv_id_p, 4);
                let uv_addr = b.ins().iadd(uvp, uv_off);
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
                let regs_ptr = b
                    .ins()
                    .load(ptr_ty, mem_trusted, vm_ptr, BOXED_VM_REGS_PTR_OFFSET);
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
            }
            Op::GetGlobal => {
                let atom_id = ins.get_u32();
                let slow_g = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let done_g = b.create_block();
                b.append_block_param(done_g, types::I64);

                let g_len = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 40);
                let idx_c = b.ins().iconst(ptr_ty, atom_id as i64);
                let in_b = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, g_len);
                let load_g = b.create_block();
                b.ins().brif(in_b, load_g, &[], slow_g, &[]);

                b.switch_to_block(load_g);
                let g_ptr = b.ins().load(ptr_ty, mem_trusted, vm_ptr, 24);
                let g_val = b
                    .ins()
                    .load(types::I64, mem_trusted, g_ptr, (atom_id as i32) * 8);
                if let Some(&exp_bits) = plan.math_global_bits.get(&pc) {
                    let exp_c = b.ins().iconst(types::I64, exp_bits as i64);
                    let ok = b.ins().icmp(IntCC::Equal, g_val, exp_c);
                    b.ins().brif(ok, done_g, &[g_val.into()], slow_g, &[]);
                } else {
                    let emp = b.ins().iconst(types::I64, Value::EMPTY.bits() as i64);
                    let ok = b.ins().icmp(IntCC::NotEqual, g_val, emp);
                    b.ins().brif(ok, done_g, &[g_val.into()], slow_g, &[]);
                }

                if !pure_bail {
                    b.switch_to_block(slow_g);
                    let atom_c = b.ins().iconst(types::I32, atom_id as i64);
                    let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                    let call = b.ins().call(ctx.f_get_global, &[vm_ptr, atom_c, site_c]);
                    let res = b.inst_results(call)[0];
                    bi_check_exc(b, res, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done_g, &[res.into()]);
                }

                b.switch_to_block(done_g);
                let val = b.block_params(done_g)[0];
                b.def_var(vars[ins.dst as usize], val);
            }
            Op::GetProp => {
                let objs_ptr = b.use_var(ctx.objs_ptr_var);
                let ov_hdrs_ptr = ctx.ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                let ic_idx = ins.b as usize;
                let ic = chunk.prop_ics[ic_idx];
                let miss_blk = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let done_gp = b.create_block();
                b.append_block_param(done_gp, types::I64);

                let obj = b.use_var(vars[ins.a as usize]);
                let val = if let (Some(&slot), Some(taddr)) =
                    (plan.this_prop_slots.get(&pc), this_obj_addr)
                {
                    if pure_bail {
                        emit_load_slot(b, ptr_ty, mem_trusted, taddr, ov_hdrs_ptr, slot, miss_blk)
                    } else {
                        // In mutating plans `objs_ptr` may have moved since entry; recompute `this` addr safely!
                        let (addr, shape) = emit_unbox_obj_addr_and_shape(
                            b,
                            ptr_ty,
                            mem_trusted,
                            this_val,
                            objs_ptr,
                            miss_blk,
                        );
                        let sm = b.ins().icmp_imm_s(
                            IntCC::Equal,
                            shape,
                            plan.known_this_shape.unwrap() as i64,
                        );
                        let ok = b.create_block();
                        b.ins().brif(sm, ok, &[], miss_blk, &[]);
                        b.switch_to_block(ok);
                        emit_load_slot(b, ptr_ty, mem_trusted, addr, ov_hdrs_ptr, slot, miss_blk)
                    }
                } else {
                    let (obj_addr, obj_shape) = emit_unbox_obj_addr_and_shape(
                        b,
                        ptr_ty,
                        mem_trusted,
                        obj,
                        objs_ptr,
                        miss_blk,
                    );
                    if matches!(ic.state, 3 | 5)
                        || (ic.state == 4
                            && ic.entries[..(ic.pic_len as usize).min(ic.entries.len())]
                                .iter()
                                .any(|e| e.kind == 2 || e.kind == 3))
                    {
                        let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                        let exp_ep = b.ins().iconst(types::I64, ctx.expected_proto_epoch as i64);
                        let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                        let ok = b.create_block();
                        b.ins().brif(ep_ok, ok, &[], miss_blk, &[]);
                        b.switch_to_block(ok);
                    }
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
                        miss_blk,
                    )
                };
                b.ins().jump(done_gp, &[val.into()]);

                if !pure_bail {
                    b.switch_to_block(miss_blk);
                    let ic_c = b.ins().iconst(types::I32, ic_idx as i64);
                    let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                    let call = b
                        .ins()
                        .call(ctx.f_get_prop, &[vm_ptr, obj, ic_c, site_c]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done_gp, &[sres.into()]);
                }

                b.switch_to_block(done_gp);
                let out = b.block_params(done_gp)[0];
                b.def_var(vars[ins.dst as usize], out);
            }
            Op::SetProp => {
                let (expected_shape, slot, target_shape_opt) = plan.set_prop_slots[&pc];
                let obj = b.use_var(vars[ins.dst as usize]);
                let val = b.use_var(vars[ins.a as usize]);
                let objs_ptr = b.use_var(ctx.objs_ptr_var);
                let ov_hdrs_ptr = ctx.ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                let slow_sp = b.create_block();
                b.set_cold_block(slow_sp);
                let done_sp = b.create_block();

                if target_shape_opt.is_some() {
                    let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                    let exp_ep = b.ins().iconst(types::I64, ctx.expected_proto_epoch as i64);
                    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                    let after_ep = b.create_block();
                    b.ins().brif(ep_ok, after_ep, &[], slow_sp, &[]);
                    b.switch_to_block(after_ep);
                }

                let (obj_addr, obj_shape) =
                    emit_unbox_obj_addr_and_shape(b, ptr_ty, mem_trusted, obj, objs_ptr, slow_sp);
                let kind_flags = b.ins().uload16(types::I32, mem_trusted, obj_addr, 4);
                let mask = ((BOXED_SET_PROP_FORBIDDEN_FLAGS as i64) << 8) | 0xFF;
                let kf_masked = b.ins().band_imm_u(kind_flags, mask);
                let kf_ok = b.ins().icmp_imm_s(IntCC::Equal, kf_masked, 0);
                let sh_ok = b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, obj_shape, expected_shape as i64);
                let fast_ok = b.ins().band(kf_ok, sh_ok);
                let do_store = b.create_block();
                b.ins().brif(fast_ok, do_store, &[], slow_sp, &[]);

                b.switch_to_block(do_store);
                if (slot as usize) < INLINE_SLOTS {
                    b.ins()
                        .store(mem_trusted, val, obj_addr, 16 + (slot as i32) * 8);
                    if let Some(target_shape) = target_shape_opt {
                        let ts = b.ins().iconst(types::I32, target_shape as i64);
                        b.ins().store(mem_trusted, ts, obj_addr, 0);
                        let new_len = b.ins().iconst(types::I16, (slot + 1) as i64);
                        b.ins().store(mem_trusted, new_len, obj_addr, 6);
                    }
                    b.ins().jump(done_sp, &[]);
                } else {
                    let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
                    let has_ov = b.ins().icmp_imm_s(IntCC::NotEqual, ov_id32, -1);
                    let ov_ok = b.create_block();
                    b.ins().brif(has_ov, ov_ok, &[], slow_sp, &[]);
                    b.switch_to_block(ov_ok);
                    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
                    let ov_off = b.ins().ishl_imm_u(ov_id, 4);
                    let ov_hdr = b.ins().iadd(ov_hdrs_ptr, ov_off);
                    let ov_len = b.ins().load(ptr_ty, mem_trusted, ov_hdr, 8);
                    let ov_idx = (slot as usize) - INLINE_SLOTS;
                    let ov_idx_c = b.ins().iconst(ptr_ty, ov_idx as i64);
                    let in_b = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx_c, ov_len);
                    let do_ov = b.create_block();
                    b.ins().brif(in_b, do_ov, &[], slow_sp, &[]);
                    b.switch_to_block(do_ov);
                    let ov_ptr = b.ins().load(ptr_ty, mem_trusted, ov_hdr, 0);
                    b.ins()
                        .store(mem_trusted, val, ov_ptr, (ov_idx * 8) as i32);
                    b.ins().jump(done_sp, &[]);
                }

                b.switch_to_block(slow_sp);
                let ic_c = b.ins().iconst(types::I32, ins.b as i64);
                let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                let call = b
                    .ins()
                    .call(ctx.f_set_prop, &[vm_ptr, obj, val, ic_c, site_c]);
                let status = b.inst_results(call)[0];
                bi_check_exc(b, status, ctx.exc_block);
                bi_reload_vm_ptrs(b, ctx);
                b.ins().jump(done_sp, &[]);

                b.switch_to_block(done_sp);
            }
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                let base_r = ins.b as usize;
                let site_idx = ins.a as usize;
                let mut slot_vals = Vec::with_capacity(count);
                for i in 0..count {
                    slot_vals.push(b.use_var(vars[base_r + i]));
                }
                if sroa_count > 0 && plan.ret_literal_alloc_pcs.contains(&pc) {
                    let fvars: Vec<Variable> = slot_vals
                        .into_iter()
                        .map(|v| {
                            let fv = b.declare_var(types::I64);
                            b.def_var(fv, v);
                            fv
                        })
                        .collect();
                    sroa_reg_fields[ins.dst as usize] = Some(fvars);
                } else {
                    let shape_arg =
                        if let Some(sid) = crate::resolve_obj_lit_shape_readonly(ctx.vm, chunk, site_idx) {
                            crate::ShapeIdArg::Static(sid)
                        } else {
                            let mut cell = Box::new(u32::MAX);
                            let cell_ptr = (&mut *cell as *mut u32) as usize;
                            ctx.site_shape_cells.push(cell);
                            crate::ShapeIdArg::DynamicCell {
                                cell_ptr,
                                chunk_idx: plan.callee_chunk_idx as u32,
                                site_idx: site_idx as u32,
                            }
                        };
                    let no_op = |_b: &mut FunctionBuilder| {};
                    let res = crate::emit_inline_alloc_plain_obj(
                        b,
                        ptr_ty,
                        mem_trusted,
                        vm_ptr,
                        ctx.objs_ptr_var,
                        ctx.f_refill_obj_slab,
                        ctx.f_resolve_obj_lit_shape,
                        shape_arg,
                        &slot_vals,
                        &no_op,
                    );
                    b.def_var(vars[ins.dst as usize], res);
                }
            }
            Op::Add | Op::Sub | Op::Mul => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let slow_ar = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let both_i = bi_both_int(b, lhs, rhs);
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
                        let boxed = bi_box_int(b, sum);
                        b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                    }
                    Op::Sub => {
                        let (diff, ovf) = b.ins().ssub_overflow(li, ri);
                        let boxed = bi_box_int(b, diff);
                        b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);
                    }
                    Op::Mul => {
                        let (prod, ovf) = b.ins().smul_overflow(li, ri);
                        let is_z = b.ins().icmp_imm_s(IntCC::Equal, prod, 0);
                        let ored = b.ins().bor(li, ri);
                        let any_neg = b.ins().icmp_imm_s(IntCC::SignedLessThan, ored, 0);
                        let neg_z = b.ins().band(is_z, any_neg);
                        let need_f = b.ins().bor(ovf, neg_z);
                        let boxed = bi_box_int(b, prod);
                        b.ins().brif(need_f, fast_f, &[], done, &[boxed.into()]);
                    }
                    _ => unreachable!(),
                }

                b.switch_to_block(chk_n);
                let both_n = bi_both_num(b, lhs, rhs);
                b.ins().brif(both_n, fast_f, &[], slow_ar, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unchecked_num_to_f64(b, lhs, mem_plain);
                let rf = emit_unchecked_num_to_f64(b, rhs, mem_plain);
                let res_f = match ins.op {
                    Op::Add => b.ins().fadd(lf, rf),
                    Op::Sub => b.ins().fsub(lf, rf),
                    Op::Mul => b.ins().fmul(lf, rf),
                    _ => unreachable!(),
                };
                let fbits = bi_box_f64_canon(b, mem_plain, res_f);
                b.ins().jump(done, &[fbits.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_ar);
                    let fref = match ins.op {
                        Op::Add => ctx.f_add,
                        Op::Sub => ctx.f_sub,
                        Op::Mul => ctx.f_mul,
                        _ => unreachable!(),
                    };
                    let call = b.ins().call(fref, &[vm_ptr, lhs, rhs]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Div => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let slow_d = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                let both_n = bi_both_num(b, lhs, rhs);
                let fast_f = b.create_block();
                b.ins().brif(both_n, fast_f, &[], slow_d, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unchecked_num_to_f64(b, lhs, mem_plain);
                let rf = emit_unchecked_num_to_f64(b, rhs, mem_plain);
                let qf = b.ins().fdiv(lf, rf);
                let fbits = bi_box_f64_canon(b, mem_plain, qf);
                b.ins().jump(done, &[fbits.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_d);
                    let call = b.ins().call(ctx.f_div, &[vm_ptr, lhs, rhs]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Mod => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let slow_m = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                let both_i = bi_both_int(b, lhs, rhs);
                let chk_pos = b.create_block();
                b.ins().brif(both_i, chk_pos, &[], slow_m, &[]);

                b.switch_to_block(chk_pos);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().ireduce(types::I32, rhs);
                let l_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, li, 0);
                let r_ok = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, ri, 0);
                let ok = b.ins().band(l_ok, r_ok);
                let do_rem = b.create_block();
                b.ins().brif(ok, do_rem, &[], slow_m, &[]);

                b.switch_to_block(do_rem);
                let rem = b.ins().srem(li, ri);
                let boxed = bi_box_int(b, rem);
                b.ins().jump(done, &[boxed.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_m);
                    let call = b.ins().call(ctx.f_rem, &[vm_ptr, lhs, rhs]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::AddIntImm => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let imm = ins.b as i16 as i32;
                let slow_ai = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let is_i = emit_is_tag(b, lhs, TAG_INT);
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
                let boxed = bi_box_int(b, sum);
                b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);

                b.switch_to_block(chk_f);
                let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                let is_f = b.ins().icmp(IntCC::UnsignedLessThan, lhs, tag_c);
                b.ins().brif(is_f, fast_f, &[], slow_ai, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unchecked_num_to_f64(b, lhs, mem_plain);
                let rf = b.ins().f64const(imm as f64);
                let sf = b.ins().fadd(lf, rf);
                let fbits = bi_box_f64_canon(b, mem_plain, sf);
                b.ins().jump(done, &[fbits.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_ai);
                    let rhs_c = b
                        .ins()
                        .iconst(types::I64, Value::from_int(imm).bits() as i64);
                    let call = b.ins().call(ctx.f_add, &[vm_ptr, lhs, rhs_c]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Inc | Op::Dec => {
                let delta = if ins.op == Op::Inc { 1i32 } else { -1i32 };
                let cur = b.use_var(vars[ins.dst as usize]);
                let slow_id = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let is_i = emit_is_tag(b, cur, TAG_INT);
                let fast_i = b.create_block();
                let chk_f = b.create_block();
                let fast_f = b.create_block();
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                b.ins().brif(is_i, fast_i, &[], chk_f, &[]);

                b.switch_to_block(fast_i);
                let li = b.ins().ireduce(types::I32, cur);
                let dc = b.ins().iconst(types::I32, delta as i64);
                let (sum, ovf) = b.ins().sadd_overflow(li, dc);
                let boxed = bi_box_int(b, sum);
                b.ins().brif(ovf, fast_f, &[], done, &[boxed.into()]);

                b.switch_to_block(chk_f);
                let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
                let is_f = b.ins().icmp(IntCC::UnsignedLessThan, cur, tag_c);
                b.ins().brif(is_f, fast_f, &[], slow_id, &[]);

                b.switch_to_block(fast_f);
                let lf = emit_unchecked_num_to_f64(b, cur, mem_plain);
                let df = b.ins().f64const(delta as f64);
                let sf = b.ins().fadd(lf, df);
                let fbits = bi_box_f64_canon(b, mem_plain, sf);
                b.ins().jump(done, &[fbits.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_id);
                    let dc = b.ins().iconst(types::I32, delta as i64);
                    let call = b.ins().call(ctx.f_inc_dec, &[vm_ptr, cur, dc]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Typeof => {
                let v = b.use_var(vars[ins.a as usize]);
                let load_idx_blk = b.create_block();
                b.append_block_param(load_idx_blk, ptr_ty);
                let done_t = b.create_block();
                b.append_block_param(done_t, types::I64);

                let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                let is_num = b.ins().icmp(IntCC::UnsignedLessThan, v, prim_c);
                let idx_num = b.ins().iconst(ptr_ty, 3);
                let chk_tag = b.create_block();
                b.ins()
                    .brif(is_num, load_idx_blk, &[idx_num.into()], chk_tag, &[]);

                b.switch_to_block(chk_tag);
                let hi = b.ins().ushr_imm_u(v, 48);
                let is_obj = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_OBJ >> 48) as i64);
                let obj_blk = b.create_block();
                let chk_str = b.create_block();
                b.ins().brif(is_obj, obj_blk, &[], chk_str, &[]);

                b.switch_to_block(obj_blk);
                let objs_ptr = b.use_var(ctx.objs_ptr_var);
                let oid32 = b.ins().ireduce(types::I32, v);
                let oid = b.ins().uextend(ptr_ty, oid32);
                let off = b.ins().ishl_imm_u(oid, 6);
                let addr = b.ins().iadd(objs_ptr, off);
                let kind = b.ins().uload8(types::I32, mem_trusted, addr, 4);
                let is_proxy = b
                    .ins()
                    .icmp_imm_s(IntCC::Equal, kind, ObjKind::Proxy as i64);
                let proxy_blk = b.create_block();
                b.set_cold_block(proxy_blk);
                let obj_non_proxy = b.create_block();
                b.ins().brif(is_proxy, proxy_blk, &[], obj_non_proxy, &[]);

                b.switch_to_block(obj_non_proxy);
                let k_sub = b.ins().iadd_imm_s(kind, -(ObjKind::Closure as i64));
                let is_fn = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, k_sub, 2);
                let idx_fn = b.ins().iconst(ptr_ty, 7);
                let idx_obj = b.ins().iconst(ptr_ty, 1);
                let oidx = b.ins().select(is_fn, idx_fn, idx_obj);
                b.ins().jump(load_idx_blk, &[oidx.into()]);

                b.switch_to_block(proxy_blk);
                let pcall = b.ins().call(ctx.f_js_typeof, &[vm_ptr, v]);
                let pres = b.inst_results(pcall)[0];
                b.ins().jump(done_t, &[pres.into()]);

                b.switch_to_block(chk_str);
                let is_str = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_STR >> 48) as i64);
                let idx_str = b.ins().iconst(ptr_ty, 4);
                let chk_prim = b.create_block();
                b.ins()
                    .brif(is_str, load_idx_blk, &[idx_str.into()], chk_prim, &[]);

                b.switch_to_block(chk_prim);
                let is_prim = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_PRIM >> 48) as i64);
                let prim_blk = b.create_block();
                let other_blk = b.create_block();
                b.set_cold_block(other_blk);
                b.ins().brif(is_prim, prim_blk, &[], other_blk, &[]);

                b.switch_to_block(prim_blk);
                let lo = b.ins().ireduce(types::I32, v);
                let is_null = b.ins().icmp_imm_s(IntCC::Equal, lo, 1);
                let lo_m2 = b.ins().iadd_imm_s(lo, -2);
                let is_bool = b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, lo_m2, 1);
                let idx_undef = b.ins().iconst(ptr_ty, 0);
                let idx_null = b.ins().iconst(ptr_ty, 1);
                let idx_bool = b.ins().iconst(ptr_ty, 2);
                let p0 = b.ins().select(is_null, idx_null, idx_undef);
                let pidx = b.ins().select(is_bool, idx_bool, p0);
                b.ins().jump(load_idx_blk, &[pidx.into()]);

                b.switch_to_block(other_blk);
                let is_sym = b.ins().icmp_imm_s(IntCC::Equal, hi, (TAG_SYM >> 48) as i64);
                let idx_sym = b.ins().iconst(ptr_ty, 5);
                let idx_bi = b.ins().iconst(ptr_ty, 6);
                let o_idx = b.ins().select(is_sym, idx_sym, idx_bi);
                b.ins().jump(load_idx_blk, &[o_idx.into()]);

                b.switch_to_block(load_idx_blk);
                let tidx = b.block_params(load_idx_blk)[0];
                let toff = b.ins().ishl_imm_u(tidx, 3);
                let tbase = b.ins().iadd_imm_s(vm_ptr, BOXED_VM_TYPEOF_STR_BITS_OFFSET as i64);
                let taddr = b.ins().iadd(tbase, toff);
                let tbits = b.ins().load(types::I64, mem_trusted, taddr, 0);
                b.ins().jump(done_t, &[tbits.into()]);

                b.switch_to_block(done_t);
                let res = b.block_params(done_t)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Neg => {
                let v = b.use_var(vars[ins.a as usize]);
                let slow_n = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
                let is_n = b.ins().icmp(IntCC::UnsignedLessThan, v, prim_c);
                let ok = b.create_block();
                b.ins().brif(is_n, ok, &[], slow_n, &[]);

                b.switch_to_block(ok);
                let fv = emit_unchecked_num_to_f64(b, v, mem_plain);
                let nf = b.ins().fneg(fv);
                let bits = emit_box_f64_or_int(b, nf, mem_plain);
                b.ins().jump(done, &[bits.into()]);

                if !pure_bail {
                    b.switch_to_block(slow_n);
                    let call = b.ins().call(ctx.f_neg_slow, &[vm_ptr, v]);
                    let sres = b.inst_results(call)[0];
                    bi_check_exc(b, sres, ctx.exc_block);
                    bi_reload_vm_ptrs(b, ctx);
                    b.ins().jump(done, &[sres.into()]);
                }

                b.switch_to_block(done);
                let res = b.block_params(done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                debug_assert!(pure_bail);
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let both_i = bi_both_int(b, lhs, rhs);
                let ok = b.create_block();
                b.ins().brif(both_i, ok, &[], slow_call_blk, &[]);
                b.switch_to_block(ok);
                let li = b.ins().ireduce(types::I32, lhs);
                let ri = b.ins().ireduce(types::I32, rhs);
                let res = match ins.op {
                    Op::BitAnd => {
                        let v = b.ins().band(li, ri);
                        bi_box_int(b, v)
                    }
                    Op::BitOr => {
                        let v = b.ins().bor(li, ri);
                        bi_box_int(b, v)
                    }
                    Op::BitXor => {
                        let v = b.ins().bxor(li, ri);
                        bi_box_int(b, v)
                    }
                    Op::Shl => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let v = b.ins().ishl(li, m);
                        bi_box_int(b, v)
                    }
                    Op::Shr => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let v = b.ins().sshr(li, m);
                        bi_box_int(b, v)
                    }
                    Op::Ushr => {
                        let m = b.ins().band_imm_u(ri, 31);
                        let u = b.ins().ushr(li, m);
                        let non_neg = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, u, 0);
                        let int_b = bi_box_int(b, u);
                        let uf = b.ins().fcvt_from_uint(types::F64, u);
                        let flt_b = b.ins().bitcast(types::I64, mem_plain, uf);
                        b.ins().select(non_neg, int_b, flt_b)
                    }
                    _ => unreachable!(),
                };
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::BitNot => {
                debug_assert!(pure_bail);
                let v = b.use_var(vars[ins.a as usize]);
                let is_i = emit_is_tag(b, v, TAG_INT);
                let ok = b.create_block();
                b.ins().brif(is_i, ok, &[], slow_call_blk, &[]);
                b.switch_to_block(ok);
                let iv = b.ins().ireduce(types::I32, v);
                let nv = b.ins().bnot(iv);
                let boxed = bi_box_int(b, nv);
                b.def_var(vars[ins.dst as usize], boxed);
            }
            Op::Not => {
                let v = b.use_var(vars[ins.a as usize]);
                let is_t = emit_bi_truthy(b, ctx, v);
                let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                let res = b.ins().select(is_t, false_c, true_c);
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::StrictEq | Op::StrictNeq => {
                let lhs = b.use_var(vars[ins.a as usize]);
                let rhs = b.use_var(vars[ins.b as usize]);
                let eq = emit_bi_strict_eq(b, ctx, lhs, rhs);
                let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                let res = if ins.op == Op::StrictEq {
                    b.ins().select(eq, true_c, false_c)
                } else {
                    b.ins().select(eq, false_c, true_c)
                };
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
                let (lhs, rhs) = match ins.op {
                    Op::Gt | Op::Gte => (b.use_var(vars[ins.b as usize]), b.use_var(vars[ins.a as usize])),
                    _ => (b.use_var(vars[ins.a as usize]), b.use_var(vars[ins.b as usize])),
                };
                let is_lte = matches!(ins.op, Op::Lte | Op::Gte);
                let flag = emit_bi_cmp(b, ctx, lhs, rhs, is_lte, pure_bail, slow_call_blk);
                let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
                let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
                let res = b.ins().select(flag, true_c, false_c);
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Jump => {
                let tgt = pc_blocks[&(ins.get_u32() as usize)];
                b.ins().jump(tgt, &[]);
                terminated = true;
            }
            Op::JumpIfFalse | Op::JumpIfTrue => {
                let v = b.use_var(vars[ins.dst as usize]);
                let is_t = emit_bi_truthy(b, ctx, v);
                let tgt = pc_blocks[&(ins.get_u32() as usize)];
                let fall = pc_blocks[&(pc + 1)];
                if ins.op == Op::JumpIfFalse {
                    b.ins().brif(is_t, fall, &[], tgt, &[]);
                } else {
                    b.ins().brif(is_t, tgt, &[], fall, &[]);
                }
                terminated = true;
            }
            Op::JumpIfNullish | Op::JumpIfNotNullish => {
                let v = b.use_var(vars[ins.dst as usize]);
                let masked = b.ins().band_imm_u(v, -2);
                let undef = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                let is_nullish = b.ins().icmp(IntCC::Equal, masked, undef);
                let tgt = pc_blocks[&(ins.get_u32() as usize)];
                let fall = pc_blocks[&(pc + 1)];
                if ins.op == Op::JumpIfNullish {
                    b.ins().brif(is_nullish, tgt, &[], fall, &[]);
                } else {
                    b.ins().brif(is_nullish, fall, &[], tgt, &[]);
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
                let flag = emit_bi_cmp(b, ctx, lhs, rhs, is_lte, pure_bail, slow_call_blk);
                let tgt = pc_blocks[&(ins.b as usize)];
                let fall = pc_blocks[&(pc + 1)];
                b.ins().brif(flag, fall, &[], tgt, &[]);
                terminated = true;
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                let lhs = b.use_var(vars[ins.dst as usize]);
                let rhs = b.use_var(vars[ins.a as usize]);
                let eq = emit_bi_strict_eq(b, ctx, lhs, rhs);
                let tgt = pc_blocks[&(ins.b as usize)];
                let fall = pc_blocks[&(pc + 1)];
                if ins.op == Op::StrictEqJumpFalse {
                    b.ins().brif(eq, fall, &[], tgt, &[]);
                } else {
                    b.ins().brif(eq, tgt, &[], fall, &[]);
                }
                terminated = true;
            }
            Op::Call | Op::CallThis => {
                let sub = &plan.subcalls[&pc];
                let argc = ins.flags as usize;
                let is_method = ins.op == Op::CallThis;
                let arg_base = if is_method {
                    ins.b as usize + 1
                } else {
                    ins.b as usize
                };
                let mut sub_args = Vec::with_capacity(argc);
                for i in 0..argc {
                    sub_args.push(b.use_var(vars[arg_base + i]));
                }
                let sub_recv = if is_method {
                    b.use_var(vars[ins.b as usize])
                } else {
                    undef_c
                };
                let sub_done = b.create_block();
                b.append_block_param(sub_done, types::I64);
                let sub_slow = if pure_bail {
                    slow_call_blk
                } else {
                    let sb = b.create_block();
                    b.set_cold_block(sb);
                    sb
                };

                match sub {
                    BoxedSubcall::Math { mc, get_ic_idx } => {
                        let objs_ptr = b.use_var(ctx.objs_ptr_var);
                        let ov_hdrs_ptr =
                            ctx.ov_hdrs_ptr_var.map_or(zero_ptr, |v| b.use_var(v));
                        let math_off = b.ins().iconst(ptr_ty, (mc.math_oid as i64) << 6);
                        let math_addr = b.ins().iadd(objs_ptr, math_off);
                        let cur_shape = b.ins().load(types::I32, mem_trusted, math_addr, 0);
                        let sh_ok =
                            b.ins()
                                .icmp_imm_s(IntCC::Equal, cur_shape, mc.math_shape as i64);
                        let chk_fn = b.create_block();
                        b.ins().brif(sh_ok, chk_fn, &[], sub_slow, &[]);

                        b.switch_to_block(chk_fn);
                        let cur_fn = emit_load_slot(
                            b,
                            ptr_ty,
                            mem_trusted,
                            math_addr,
                            ov_hdrs_ptr,
                            mc.fn_slot,
                            sub_slow,
                        );
                        let exp_fn = b.ins().iconst(types::I64, mc.expected_fn_bits as i64);
                        let fn_ok = b.ins().icmp(IntCC::Equal, cur_fn, exp_fn);
                        let run_m = b.create_block();
                        b.ins().brif(fn_ok, run_m, &[], sub_slow, &[]);

                        b.switch_to_block(run_m);
                        let res =
                            emit_math_intrinsic_boxed(b, mem_plain, mc.builtin, &sub_args, sub_slow);
                        b.ins().jump(sub_done, &[res.into()]);

                        if !pure_bail {
                            b.switch_to_block(sub_slow);
                            let ic_c = b.ins().iconst(types::I32, *get_ic_idx as i64);
                            let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                            let gp = b
                                .ins()
                                .call(ctx.f_get_prop, &[vm_ptr, sub_recv, ic_c, site_c]);
                            let live_fn = b.inst_results(gp)[0];
                            bi_check_exc(b, live_fn, ctx.exc_block);
                            bi_reload_vm_ptrs(b, ctx);
                            let buf_ptr = b.ins().stack_addr(ptr_ty, ctx.scratch_slot, 0);
                            for (ai, &av) in sub_args.iter().enumerate() {
                                b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                            }
                            let argc_c = b.ins().iconst(types::I32, argc as i64);
                            let call = b.ins().call(
                                ctx.f_call,
                                &[vm_ptr, live_fn, sub_recv, buf_ptr, argc_c, site_c],
                            );
                            let sres = b.inst_results(call)[0];
                            bi_check_exc(b, sres, ctx.exc_block);
                            bi_reload_vm_ptrs(b, ctx);
                            b.ins().jump(sub_done, &[sres.into()]);
                        }
                    }
                    BoxedSubcall::InlineJs {
                        fused_get_pc,
                        targets,
                        ..
                    } => {
                        if fused_get_pc.is_some() {
                            // Fused `this.sub(...)`: guard `proto_epoch` once!
                            let cur_ep = b.ins().load(types::I64, mem_trusted, vm_ptr, 56);
                            let exp_ep =
                                b.ins().iconst(types::I64, ctx.expected_proto_epoch as i64);
                            let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, exp_ep);
                            let run_sub = b.create_block();
                            b.ins().brif(ep_ok, run_sub, &[], sub_slow, &[]);
                            b.switch_to_block(run_sub);

                            let t = &targets[0];
                            let sub_this_addr = if pure_bail {
                                this_obj_addr
                            } else if let Some(rsh) = t.plan.known_this_shape {
                                // In mutating plans `objs_ptr` or `this`'s shape may have changed
                                // before `this.sub(...)`: recompute fresh address & verify shape!
                                let cur_objs = b.use_var(ctx.objs_ptr_var);
                                let (ra, rs) = emit_unbox_obj_addr_and_shape(
                                    b,
                                    ptr_ty,
                                    mem_trusted,
                                    this_val,
                                    cur_objs,
                                    sub_slow,
                                );
                                let sm = b.ins().icmp_imm_s(IntCC::Equal, rs, rsh as i64);
                                let ok = b.create_block();
                                b.ins().brif(sm, ok, &[], sub_slow, &[]);
                                b.switch_to_block(ok);
                                Some(ra)
                            } else {
                                None
                            };
                            let sub_uvp = if let Some(cid) = t.proto_closure_cid {
                                let chdrs = b.ins().load(
                                    ptr_ty,
                                    mem_trusted,
                                    vm_ptr,
                                    BOXED_VM_CLOSURE_HEADERS_PTR_OFFSET,
                                );
                                let off = b.ins().iconst(ptr_ty, ((cid as u64) * 16) as i64);
                                let had = b.ins().iadd(chdrs, off);
                                Some(b.ins().load(ptr_ty, mem_trusted, had, 8))
                            } else {
                                None
                            };
                            let r = emit_boxed_inline_plan(
                                b,
                                ctx,
                                this_val,
                                sub_this_addr,
                                sub_uvp,
                                &sub_args,
                                &t.plan,
                                sub_slow,
                                None,
                            );
                            b.ins().jump(sub_done, &[r.into()]);
                        } else {
                            // General 1- or 2-way chunk-guarded subcall (`Op::Call` or non-fused `CallThis`)!
                            let sub_callee = b.use_var(vars[ins.a as usize]);
                            let objs_ptr = b.use_var(ctx.objs_ptr_var);
                            let is_obj = emit_is_tag(b, sub_callee, TAG_OBJ);
                            let chk_cl = b.create_block();
                            b.ins().brif(is_obj, chk_cl, &[], sub_slow, &[]);

                            b.switch_to_block(chk_cl);
                            let oid32 = b.ins().ireduce(types::I32, sub_callee);
                            let oid = b.ins().uextend(ptr_ty, oid32);
                            let ooff = b.ins().ishl_imm_u(oid, 6);
                            let oaddr = b.ins().iadd(objs_ptr, ooff);
                            let kind = b.ins().load(types::I8, mem_trusted, oaddr, 4);
                            let is_cl =
                                b.ins().icmp_imm_s(IntCC::Equal, kind, ObjKind::Closure as i64);
                            let load_hdr = b.create_block();
                            b.ins().brif(is_cl, load_hdr, &[], sub_slow, &[]);

                            b.switch_to_block(load_hdr);
                            let cid32 = b.ins().load(types::I32, mem_trusted, oaddr, 8);
                            let cid = b.ins().uextend(ptr_ty, cid32);
                            let chdrs = b.ins().load(
                                ptr_ty,
                                mem_trusted,
                                vm_ptr,
                                BOXED_VM_CLOSURE_HEADERS_PTR_OFFSET,
                            );
                            let hoff = b.ins().ishl_imm_u(cid, 4);
                            let haddr = b.ins().iadd(chdrs, hoff);
                            let c_chunk = b.ins().load(types::I32, mem_trusted, haddr, 0);
                            let sub_uvp = b.ins().load(ptr_ty, mem_trusted, haddr, 8);

                            for (ti, t) in targets.iter().enumerate() {
                                let is_last = ti + 1 == targets.len();
                                let next_t = if is_last { sub_slow } else { b.create_block() };
                                let hit_t = b.create_block();
                                let cm = b.ins().icmp_imm_s(
                                    IntCC::Equal,
                                    c_chunk,
                                    t.expected_chunk_idx as i64,
                                );
                                b.ins().brif(cm, hit_t, &[], next_t, &[]);

                                b.switch_to_block(hit_t);
                                let sub_taddr = if t.plan.uses_this_props {
                                    if let Some(rsh) = t.plan.known_this_shape {
                                        let cur_objs = b.use_var(ctx.objs_ptr_var);
                                        let (ra, rs) = emit_unbox_obj_addr_and_shape(
                                            b,
                                            ptr_ty,
                                            mem_trusted,
                                            sub_recv,
                                            cur_objs,
                                            sub_slow,
                                        );
                                        let sm = b.ins().icmp_imm_s(IntCC::Equal, rs, rsh as i64);
                                        let ok = b.create_block();
                                        b.ins().brif(sm, ok, &[], sub_slow, &[]);
                                        b.switch_to_block(ok);
                                        Some(ra)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                let r = emit_boxed_inline_plan(
                                    b,
                                    ctx,
                                    sub_recv,
                                    sub_taddr,
                                    Some(sub_uvp),
                                    &sub_args,
                                    &t.plan,
                                    sub_slow,
                                    None,
                                );
                                b.ins().jump(sub_done, &[r.into()]);

                                if !is_last {
                                    b.switch_to_block(next_t);
                                }
                            }
                        }

                        if !pure_bail {
                            b.switch_to_block(sub_slow);
                            let buf_ptr = b.ins().stack_addr(ptr_ty, ctx.scratch_slot, 0);
                            for (ai, &av) in sub_args.iter().enumerate() {
                                b.ins().store(mem_trusted, av, buf_ptr, (ai * 8) as i32);
                            }
                            let sub_callee_v = if let Some(gpc) = fused_get_pc {
                                let g_ins = chunk.code[*gpc];
                                let ic_c = b.ins().iconst(types::I32, g_ins.b as i64);
                                let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                                let gp = b
                                    .ins()
                                    .call(ctx.f_get_prop, &[vm_ptr, sub_recv, ic_c, site_c]);
                                let fv = b.inst_results(gp)[0];
                                bi_check_exc(b, fv, ctx.exc_block);
                                bi_reload_vm_ptrs(b, ctx);
                                fv
                            } else {
                                b.use_var(vars[ins.a as usize])
                            };
                            let argc_c = b.ins().iconst(types::I32, argc as i64);
                            let site_c = b.ins().iconst(types::I64, site_u64 as i64);
                            let call = b.ins().call(
                                ctx.f_call,
                                &[vm_ptr, sub_callee_v, sub_recv, buf_ptr, argc_c, site_c],
                            );
                            let sres = b.inst_results(call)[0];
                            bi_check_exc(b, sres, ctx.exc_block);
                            bi_reload_vm_ptrs(b, ctx);
                            b.ins().jump(sub_done, &[sres.into()]);
                        }
                    }
                }

                b.switch_to_block(sub_done);
                let res = b.block_params(sub_done)[0];
                b.def_var(vars[ins.dst as usize], res);
            }
            Op::Return => {
                if sroa_count > 0 {
                    let fvars = sroa_reg_fields[ins.a as usize]
                        .as_ref()
                        .expect("Return must hold SROA literal tuple");
                    let args: Vec<_> = fvars.iter().map(|&fv| b.use_var(fv).into()).collect();
                    b.ins().jump(ret_blk, &args);
                } else {
                    let v = b.use_var(vars[ins.a as usize]);
                    b.ins().jump(ret_blk, &[v.into()]);
                }
                terminated = true;
            }
            Op::ReturnUndefined => {
                debug_assert_eq!(sroa_count, 0);
                let u = b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64);
                b.ins().jump(ret_blk, &[u.into()]);
                terminated = true;
            }
            _ => unreachable!("unsupported op {:?} in BoxedInlinePlan", ins.op),
        }
    }

    if !terminated {
        if sroa_count > 0 {
            let args: Vec<_> = (0..sroa_count).map(|_| undef_c.into()).collect();
            b.ins().jump(ret_blk, &args);
        } else {
            b.ins().jump(ret_blk, &[undef_c.into()]);
        }
    }

    b.switch_to_block(ret_blk);
    if let Some(out_vars) = sroa_out_vars {
        let params: Vec<ClVal> = b.block_params(ret_blk).to_vec();
        for (i, &ov) in out_vars.iter().enumerate() {
            b.def_var(ov, params[i]);
        }
        b.ins().iconst(types::I64, Value::EMPTY.bits() as i64)
    } else {
        b.block_params(ret_blk)[0]
    }
}

/// Self-contained inline truthiness evaluation (`I8`: 0 or 1), calling `f_is_truthy` on strings/BigInts.
fn emit_bi_truthy(b: &mut FunctionBuilder, ctx: &BoxedInlineEmitCtx<'_>, v: ClVal) -> ClVal {
    let is_i = emit_is_tag(b, v, TAG_INT);
    let int_blk = b.create_block();
    let chk_prim = b.create_block();
    let chk_f64 = b.create_block();
    let chk_obj = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let merge_blk = b.create_block();
    b.append_block_param(merge_blk, types::I8);
    b.ins().brif(is_i, int_blk, &[], chk_prim, &[]);

    b.switch_to_block(int_blk);
    let i32v = b.ins().ireduce(types::I32, v);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, i32v, 0);
    b.ins().jump(merge_blk, &[nz.into()]);

    b.switch_to_block(chk_prim);
    let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
    let is_true = b.ins().icmp(IntCC::Equal, v, true_c);
    let one8 = b.ins().iconst(types::I8, 1);
    let zero8 = b.ins().iconst(types::I8, 0);
    let chk_fp = b.create_block();
    b.ins()
        .brif(is_true, merge_blk, &[one8.into()], chk_fp, &[]);

    b.switch_to_block(chk_fp);
    let prim_lo = b.ins().iconst(types::I64, TAG_PRIM as i64);
    let false_hi = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
    let ge_lo = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, v, prim_lo);
    let le_hi = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, v, false_hi);
    let is_fp = b.ins().band(ge_lo, le_hi);
    b.ins()
        .brif(is_fp, merge_blk, &[zero8.into()], chk_f64, &[]);

    b.switch_to_block(chk_f64);
    let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let is_f = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_int_c);
    let f64_blk = b.create_block();
    b.ins().brif(is_f, f64_blk, &[], chk_obj, &[]);

    b.switch_to_block(f64_blk);
    let fv = b.ins().bitcast(types::F64, ctx.mem_plain, v);
    let zf = b.ins().f64const(0.0);
    let not_nan = b.ins().fcmp(FloatCC::Equal, fv, fv);
    let not_zero = b.ins().fcmp(FloatCC::NotEqual, fv, zf);
    let f_t = b.ins().band(not_nan, not_zero);
    b.ins().jump(merge_blk, &[f_t.into()]);

    b.switch_to_block(chk_obj);
    let is_obj = emit_is_tag(b, v, TAG_OBJ);
    b.ins()
        .brif(is_obj, merge_blk, &[one8.into()], slow_blk, &[]);

    b.switch_to_block(slow_blk);
    let call = b.ins().call(ctx.f_is_truthy, &[ctx.vm_ptr, v]);
    let res = b.inst_results(call)[0];
    let flag = b.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
    b.ins().jump(merge_blk, &[flag.into()]);

    b.switch_to_block(merge_blk);
    b.block_params(merge_blk)[0]
}

/// Self-contained inline `===` evaluation (`I8`: 0 or 1), calling `f_strict_eq` for strings/BigInts.
fn emit_bi_strict_eq(
    b: &mut FunctionBuilder,
    ctx: &BoxedInlineEmitCtx<'_>,
    lhs: ClVal,
    rhs: ClVal,
) -> ClVal {
    let done = b.create_block();
    b.append_block_param(done, types::I8);
    let one8 = b.ins().iconst(types::I8, 1);
    let zero8 = b.ins().iconst(types::I8, 0);

    let eq_bits = b.ins().icmp(IntCC::Equal, lhs, rhs);
    let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let is_tagged = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, rhs, tag_int_c);
    let same_tagged = b.ins().band(eq_bits, is_tagged);
    let not_same = b.create_block();
    b.ins()
        .brif(same_tagged, done, &[one8.into()], not_same, &[]);

    b.switch_to_block(not_same);
    let both_i = bi_both_int(b, lhs, rhs);
    let chk_num = b.create_block();
    b.ins().brif(both_i, done, &[zero8.into()], chk_num, &[]);

    b.switch_to_block(chk_num);
    let both_n = bi_both_num(b, lhs, rhs);
    let num_blk = b.create_block();
    let chk_str = b.create_block();
    b.ins().brif(both_n, num_blk, &[], chk_str, &[]);

    b.switch_to_block(num_blk);
    let lf = emit_unchecked_num_to_f64(b, lhs, ctx.mem_plain);
    let rf = emit_unchecked_num_to_f64(b, rhs, ctx.mem_plain);
    let meq = b.ins().fcmp(FloatCC::Equal, lf, rf);
    b.ins().jump(done, &[meq.into()]);

    b.switch_to_block(chk_str);
    let is_sl = emit_is_tag(b, lhs, TAG_STR);
    let is_sr = emit_is_tag(b, rhs, TAG_STR);
    let both_s = b.ins().band(is_sl, is_sr);
    let is_bl = emit_is_tag(b, lhs, TAG_BIGINT);
    let is_br = emit_is_tag(b, rhs, TAG_BIGINT);
    let both_bi = b.ins().band(is_bl, is_br);
    let need_slow = b.ins().bor(both_s, both_bi);
    let slow_eq = b.create_block();
    b.set_cold_block(slow_eq);
    b.ins()
        .brif(need_slow, slow_eq, &[], done, &[zero8.into()]);

    b.switch_to_block(slow_eq);
    let call = b.ins().call(ctx.f_strict_eq, &[ctx.vm_ptr, lhs, rhs]);
    let flag = b.inst_results(call)[0];
    let eq_s = b.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
    b.ins().jump(done, &[eq_s.into()]);

    b.switch_to_block(done);
    b.block_params(done)[0]
}

/// Inline `<` / `<=` comparison (`I8`: 0 or 1).
fn emit_bi_cmp(
    b: &mut FunctionBuilder,
    ctx: &BoxedInlineEmitCtx<'_>,
    lhs: ClVal,
    rhs: ClVal,
    is_lte: bool,
    pure_bail: bool,
    slow_call_blk: Block,
) -> ClVal {
    let both_i = bi_both_int(b, lhs, rhs);
    let fast_i = b.create_block();
    let chk_n = b.create_block();
    let fast_f = b.create_block();
    let slow_c = if pure_bail {
        slow_call_blk
    } else {
        let sb = b.create_block();
        b.set_cold_block(sb);
        sb
    };
    let done = b.create_block();
    b.append_block_param(done, types::I8);
    b.ins().brif(both_i, fast_i, &[], chk_n, &[]);

    b.switch_to_block(fast_i);
    let li = b.ins().ireduce(types::I32, lhs);
    let ri = b.ins().ireduce(types::I32, rhs);
    let cc = if is_lte {
        IntCC::SignedLessThanOrEqual
    } else {
        IntCC::SignedLessThan
    };
    let ci = b.ins().icmp(cc, li, ri);
    b.ins().jump(done, &[ci.into()]);

    b.switch_to_block(chk_n);
    let both_n = bi_both_num(b, lhs, rhs);
    b.ins().brif(both_n, fast_f, &[], slow_c, &[]);

    b.switch_to_block(fast_f);
    let lf = emit_unchecked_num_to_f64(b, lhs, ctx.mem_plain);
    let rf = emit_unchecked_num_to_f64(b, rhs, ctx.mem_plain);
    let fcc = if is_lte {
        FloatCC::LessThanOrEqual
    } else {
        FloatCC::LessThan
    };
    let cf = b.ins().fcmp(fcc, lf, rf);
    b.ins().jump(done, &[cf.into()]);

    if !pure_bail {
        b.switch_to_block(slow_c);
        let fref = if is_lte { ctx.f_lte } else { ctx.f_lt };
        let call = b.ins().call(fref, &[ctx.vm_ptr, lhs, rhs]);
        let sflag = b.inst_results(call)[0];
        let is_exc = b.ins().icmp_imm_s(IntCC::SignedLessThan, sflag, 0);
        let ok = b.create_block();
        b.ins().brif(is_exc, ctx.exc_block, &[], ok, &[]);
        b.switch_to_block(ok);
        bi_reload_vm_ptrs(b, ctx);
        let cs = b.ins().icmp_imm_s(IntCC::NotEqual, sflag, 0);
        b.ins().jump(done, &[cs.into()]);
    }

    b.switch_to_block(done);
    b.block_params(done)[0]
}

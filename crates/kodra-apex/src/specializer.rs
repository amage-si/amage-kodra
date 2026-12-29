//! First-principles Online Shape-Driven Bytecode Partial Evaluator for `kodra-apex`.
//!
//! Partially evaluates hot JS bytecode chunks specialized for an observed [`EntryKey`]
//! (argument shapes, dense arrays, or pinned schema objects), unrolling `Object.entries`,
//! `Object.keys`, and `for..in` loops virtually (`0` heap allocations), constant-folding
//! string/loop validation checks to `0` CPU instructions, inlining cross-function helpers
//! while keeping intermediate `{ status, value }` wrapper objects purely virtual, and
//! emitting a flat linear SSA [`ApexTrace`] with sound cold side-exit guards.

use crate::helpers::under_heap_pressure;
use crate::ir::{
    ApexTrace, EntryKey, IrId, IrOp, NumCmpOp, PrologueGuard, ValueType, PRIM_ID_JSON,
    PRIM_ID_NONE, PRIM_ID_SAFE_JSON,
};
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Constant, Instr, Op};
use kodra_vm::heap::{
    ObjKind, UpvalueState, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    INLINE_SLOTS,
};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{Value, Vm};
use rustc_hash::{FxHashMap, FxHashSet};

const MAX_CANDIDATE_OPS: usize = 768;
const MAX_PROBE_STEPS: usize = 160;
const MAX_TOTAL_STEPS: usize = 16384;
const MAX_FRAME_DEPTH: usize = 8;
const MAX_TRACE_OPS: usize = 512;
const MAX_VIRTUAL_PROPS: usize = 64;
const MAX_VIRTUAL_ARRAY_LEN: usize = 64;
const MAX_CALLBACK_STEPS: usize = 48;

// ============================================================================
// 1. Static Candidate Pre-Filter
// ============================================================================

/// Returns `true` iff `chunk_idx` reads `this` (`Op::LoadThis`).
pub fn chunk_uses_this(vm: &Vm, chunk_idx: u32) -> bool {
    vm.program
        .chunks
        .get(chunk_idx as usize)
        .is_some_and(|ch| ch.code.iter().any(|ins| ins.op == Op::LoadThis))
}

/// Returns `true` when a rejection reason from [`specialize_chunk`] represents a chunk-wide
/// deterministic failure (unsupported opcode, external mutation, step/trace overflow, etc.) that
/// should blacklist the chunk immediately when `table.len == 0` instead of retrying 16 times.
#[inline]
pub fn is_permanent_rejection(reason: &'static str) -> bool {
    matches!(
        reason,
        "invalid_chunk"
            | "chunk_ineligible"
            | "unsupported_opcode"
            | "unsupported_super_op"
            | "unsupported_const"
            | "async_iter_unsupported"
            | "external_mutation"
            | "external_array_push"
            | "callee_mutates_upvalue"
            | "max_specializer_steps"
            | "max_trace_ops"
            | "max_inline_depth"
            | "unsupported_native_call"
            | "dynamic_callee_unsupported"
            | "unsupported_callee_kind"
            | "missing_entry_upvalue"
            | "open_entry_upvalue"
            | "entry_closure_mismatch"
            | "erased_str_arg_observed"
            | "cannot_materialize_virtual"
            | "unsupported_get_elem_key"
            | "dyn_get_elem_key"
            | "dyn_set_elem_key"
            | "branch_dyn_no_sample"
            | "array_map_unsupported_cb"
            | "sort_cmp_emitted_ir"
            | "sort_cmp_non_const"
            | "dyn_num_binop"
            | "dyn_bitop"
            | "dyn_mod"
            | "dyn_neg"
            | "dyn_ushr"
            | "dyn_bitnot"
            | "const_length_non_str"
    )
}

/// Quick `< 1 µs` single-pass static pre-filter deciding whether `chunk_idx` can benefit from Apex
/// Shape-Driven Partial Evaluation / Virtual Objects without wasting compile time on chunks that
/// contain unsupported opcodes or mutate external state (`this` / formal parameters / globals).
pub fn is_chunk_apex_candidate(vm: &Vm, chunk_idx: u32) -> bool {
    let Some(ch) = vm.program.chunks.get(chunk_idx as usize) else {
        return false;
    };
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.code.is_empty()
        || ch.param_count == 0
        || ch.param_count > 4
        || ch.code.len() > MAX_CANDIDATE_OPS
    {
        return false;
    }

    let param_mask: u128 = (1u128 << (ch.param_count as u32)) - 1;
    let arg0_bit: u128 = 1u128;
    let other_param_mask: u128 = param_mask & !arg0_bit;
    let mut has_shape_iter = false;
    let mut has_object_spread = false;
    let mut has_new_obj = false;
    let mut has_any_alloc_or_call = false;
    let mut has_any_mutation = false;
    let mut has_in = false;
    let mut has_backedge = false;
    let mut has_branch = false;
    let mut seen_cond_branch = false;
    let mut has_post_guard_arg0_setprop = false;
    let mut has_throw = false;
    let mut has_handler = false;
    let mut has_iter_init = false;
    let mut arg0_getprops: u32 = 0;

    // Zero-allocation register tracking (regs 0..128) for sound definite-external-mutation rejection.
    // `cur_is_arg0` tracks `arg0` and its `Move` aliases within the current basic block;
    // `cur_is_other_ext` tracks `this` and `arg1..3` and their `Move` aliases.
    // Post-guard `arg0.prop = val` (`Op::SetProp` after a conditional branch on non-looping chunks)
    // is permitted for transactional `IrOp::StoreSlot` specialization; all other external mutations
    // are rejected statically in `< 1 µs`.
    let mut cur_is_arg0: u128 = arg0_bit;
    let mut cur_is_other_ext: u128 = other_param_mask;
    let mut redefined_regs: u128 = 0;
    let mut mutated_other_regs: u128 = 0;

    for (pc, &ins) in ch.code.iter().enumerate() {
        let dst_bit: u128 = if ins.dst < 128 {
            1u128 << (ins.dst as u32)
        } else {
            0
        };
        match ins.op {
            // Unconditionally unsupported opcodes / external state mutations.
            Op::LoadArguments
            | Op::LoadSuperProto
            | Op::SetGlobal
            | Op::DefineGlobal
            | Op::SetUpvalue
            | Op::DeleteProp
            | Op::DeleteElem
            | Op::EndFinally
            | Op::CallSpread
            | Op::ConstructSpread
            | Op::Pow
            | Op::CreateClass
            | Op::DefineMethod
            | Op::DefineComputedProp
            | Op::Await
            | Op::WrapPromise
            | Op::Yield
            | Op::YieldStar
            | Op::DynamicImport
            | Op::LoadImportMeta => return false,
            Op::LoadSuperCtor if !matches!(ins.flags, 2 | 5 | 9 | 13 | 20) => return false,
            Op::IterInit => {
                if ins.flags != 0 {
                    return false;
                }
                has_iter_init = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::IterNext if ins.flags != 0 => return false,
            Op::PushHandler | Op::PopHandler => {
                has_handler = true;
            }

            Op::LoadThis => {
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext |= dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::Move => {
                let src_bit = if ins.a < 128 {
                    1u128 << (ins.a as u32)
                } else {
                    0
                };
                let src_is_arg0 =
                    ((cur_is_arg0 | (arg0_bit & !redefined_regs)) & src_bit) != 0;
                let src_is_other =
                    ((cur_is_other_ext | (other_param_mask & !redefined_regs)) & src_bit) != 0;
                if src_is_arg0 {
                    cur_is_arg0 |= dst_bit;
                    cur_is_other_ext &= !dst_bit;
                } else if src_is_other {
                    cur_is_other_ext |= dst_bit;
                    cur_is_arg0 &= !dst_bit;
                } else {
                    cur_is_arg0 &= !dst_bit;
                    cur_is_other_ext &= !dst_bit;
                }
                redefined_regs |= dst_bit;
            }

            // Control-flow edges: detect backedges, guard branches, and reset temp alias masks
            // (keeping unmodified formal parameters marked external across basic-block boundaries).
            Op::Jump => {
                has_branch = true;
                if (ins.get_u32() as usize) <= pc {
                    has_backedge = true;
                }
                cur_is_arg0 = arg0_bit & !redefined_regs;
                cur_is_other_ext = other_param_mask & !redefined_regs;
            }
            Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                has_branch = true;
                seen_cond_branch = true;
                if (ins.get_u32() as usize) <= pc {
                    has_backedge = true;
                }
                cur_is_arg0 = arg0_bit & !redefined_regs;
                cur_is_other_ext = other_param_mask & !redefined_regs;
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                has_branch = true;
                seen_cond_branch = true;
                if (ins.b as usize) <= pc {
                    has_backedge = true;
                }
                cur_is_arg0 = arg0_bit & !redefined_regs;
                cur_is_other_ext = other_param_mask & !redefined_regs;
            }

            Op::Throw => {
                has_throw = true;
                cur_is_arg0 = arg0_bit & !redefined_regs;
                cur_is_other_ext = other_param_mask & !redefined_regs;
            }
            Op::Return | Op::ReturnUndefined => {
                cur_is_arg0 = arg0_bit & !redefined_regs;
                cur_is_other_ext = other_param_mask & !redefined_regs;
            }

            Op::NewObject | Op::NewObjectLiteral => {
                has_new_obj = true;
                has_any_alloc_or_call = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::NewArray => {
                has_any_alloc_or_call = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::Call | Op::CallThis => {
                has_any_alloc_or_call = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::ObjectSpread => {
                has_object_spread = true;
                has_any_mutation = true;
                if ((cur_is_arg0 | cur_is_other_ext) & dst_bit) != 0 {
                    return false;
                }
                mutated_other_regs |= dst_bit;
            }
            Op::SetProp => {
                has_any_mutation = true;
                if (cur_is_other_ext & dst_bit) != 0 {
                    return false;
                }
                if (cur_is_arg0 & dst_bit) != 0 {
                    if !seen_cond_branch {
                        return false;
                    }
                    has_post_guard_arg0_setprop = true;
                } else {
                    mutated_other_regs |= dst_bit;
                }
            }
            Op::DefineProp | Op::SetElem | Op::ArrayPush => {
                has_any_mutation = true;
                if ((cur_is_arg0 | cur_is_other_ext) & dst_bit) != 0 {
                    return false;
                }
                mutated_other_regs |= dst_bit;
            }

            Op::ForInKeys => {
                has_shape_iter = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::GetProp => {
                if ins.a == 0 {
                    arg0_getprops += 1;
                }
                if let Some(ic) = ch.prop_ics.get(ins.b as usize) {
                    if ic.atom == atoms::ENTRIES || ic.atom == atoms::KEYS {
                        has_shape_iter = true;
                    }
                }
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::In => {
                has_in = true;
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
            Op::CloseUpvalues | Op::IterClose | Op::RequireObjectCoercible | Op::ArraySpread => {}
            _ => {
                cur_is_arg0 &= !dst_bit;
                cur_is_other_ext &= !dst_bit;
                redefined_regs |= dst_bit;
            }
        }
    }

    // Unconditional throw with no branches can never specialize a hot path.
    if has_throw && !has_branch {
        return false;
    }
    // `try/catch` blocks (`PushHandler`) without iterator/destructuring `IterInit` cannot safely
    // catch exceptions inside Apex traces (whereas `for..of` / `[k, v] = ...` only use handlers
    // for abrupt `IterClose`).
    if has_handler && !has_iter_init {
        return false;
    }
    // Transactional post-guard `arg0.prop = val` is ONLY permitted on non-looping functions.
    if has_post_guard_arg0_setprop && has_backedge {
        return false;
    }
    // Mutating properties/elements without any local allocation, call, or post-guard `arg0` store
    // is guaranteed external mutation.
    if has_any_mutation && !has_any_alloc_or_call && !has_post_guard_arg0_setprop {
        return false;
    }
    // Mutating any non-`arg0` unmodified formal parameter (or `arg0` via SetElem/DefineProp/etc.)
    // is guaranteed `external_mutation` in Apex!
    if (mutated_other_regs & (param_mask & !redefined_regs)) != 0 {
        return false;
    }

    has_shape_iter
        || (!has_backedge && has_object_spread && has_new_obj)
        || (!has_backedge && arg0_getprops >= 4 && (has_in || has_new_obj))
        || (!has_backedge && has_post_guard_arg0_setprop)
}

// ============================================================================
// 2. Sound Static Primitive-Identity Prover (`probe_prim_identity_mode`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
enum ProbeVal<'a> {
    Arg0(ValueType),
    /// Any finite, non-`-0.0` number (`!NaN && isFinite && !Object.is(n, -0)`).
    Arg0SafeNumber,
    /// Unconstrained formal parameter `1..param_count` — reading it rejects primitive identity!
    UnknownArg,
    Const(Value),
    Str(&'a str),
}

/// Static abstract-interpretation probe proving that `chunk_idx` returns `arg0` directly
/// with zero side effects, zero globals/calls, and zero throws for ALL 4 `JsonPrim` types:
/// `Null`, `Bool`, `Number` (including `NaN`/`Infinity`), and `Str`.
pub fn probe_prim_identity(vm: &Vm, chunk_idx: u32) -> bool {
    probe_prim_identity_json(vm, chunk_idx)
}

/// Prove primitive-identity mode for `chunk_idx`:
/// - `PRIM_ID_JSON` (`1`): returns `arg0` for all `JsonPrim` (`null | bool | int | f64 | string`), zero guards.
/// - `PRIM_ID_SAFE_JSON` (`2`): returns `arg0` for `SafeJsonPrim` (`null | bool | int | finite non-`-0.0` f64 | string`).
/// - `PRIM_ID_NONE` (`0`): otherwise.
pub fn probe_prim_identity_mode(vm: &Vm, chunk_idx: u32) -> u8 {
    probe_prim_identity_with_guards(vm, chunk_idx).0
}

/// Same as [`probe_prim_identity_mode`], also returning any [`PrologueGuard`]s required for
/// `PRIM_ID_SAFE_JSON` soundness (e.g. `GlobalEq`/`UpvalueEq`/`ObjSlotEq` on `isSpecial`,
/// `Number.isNaN`, `Number.isFinite`, `Object.is`).
pub fn probe_prim_identity_with_guards(vm: &Vm, chunk_idx: u32) -> (u8, Vec<PrologueGuard>) {
    if probe_prim_identity_json(vm, chunk_idx) {
        return (PRIM_ID_JSON, Vec::new());
    }
    if let Some(guards) = probe_prim_identity_safe_json(vm, chunk_idx) {
        return (PRIM_ID_SAFE_JSON, guards);
    }
    (PRIM_ID_NONE, Vec::new())
}

fn probe_prim_identity_json(vm: &Vm, chunk_idx: u32) -> bool {
    let Some(ch) = vm.program.chunks.get(chunk_idx as usize) else {
        return false;
    };
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.code.is_empty()
        || ch.param_count == 0
        || ch.param_count > 4
        || ch.code.len() > MAX_CANDIDATE_OPS
    {
        return false;
    }

    const PRIM_TYPES: [ValueType; 4] = [
        ValueType::Null,
        ValueType::Bool,
        ValueType::Number,
        ValueType::Str,
    ];
    for ty in PRIM_TYPES {
        if !probe_single_prim_type(vm, ch, ty) {
            return false;
        }
    }
    true
}

fn probe_prim_identity_safe_json(vm: &Vm, chunk_idx: u32) -> Option<Vec<PrologueGuard>> {
    let ch = vm.program.chunks.get(chunk_idx as usize)?;
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.code.is_empty()
        || ch.param_count == 0
        || ch.param_count > 4
        || ch.code.len() > MAX_CANDIDATE_OPS
    {
        return None;
    }

    let mut guards = Vec::new();
    let test_vals = [
        ProbeVal::Arg0(ValueType::Null),
        ProbeVal::Arg0(ValueType::Bool),
        ProbeVal::Arg0SafeNumber,
        ProbeVal::Arg0(ValueType::Str),
    ];
    for arg0 in test_vals {
        let mut steps = 0usize;
        let ret = probe_eval_safe_frame(
            vm,
            chunk_idx,
            None,
            &[arg0],
            0,
            &mut steps,
            &mut guards,
        )?;
        let ok = match (arg0, ret) {
            (ProbeVal::Arg0(a), ProbeVal::Arg0(b)) => a == b,
            (ProbeVal::Arg0(ValueType::Null), ProbeVal::Const(v)) => v.is_null(),
            (ProbeVal::Arg0SafeNumber, ProbeVal::Arg0SafeNumber) => true,
            _ => false,
        };
        if !ok {
            return None;
        }
    }
    Some(guards)
}

fn probe_add_guard(guards: &mut Vec<PrologueGuard>, g: PrologueGuard) {
    if !guards.contains(&g) {
        guards.push(g);
    }
}

fn probe_eval_safe_frame<'a>(
    vm: &'a Vm,
    chunk_idx: u32,
    callee_coid: Option<u32>,
    args: &[ProbeVal<'a>],
    depth: usize,
    steps: &mut usize,
    guards: &mut Vec<PrologueGuard>,
) -> Option<ProbeVal<'a>> {
    if depth > 2 {
        return None;
    }
    let ch = vm.program.chunks.get(chunk_idx as usize)?;
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.code.is_empty()
        || ch.code.len() > MAX_CANDIDATE_OPS
    {
        return None;
    }
    let reg_count = (ch.max_regs as usize)
        .max(ch.param_count as usize)
        .max(args.len())
        .max(1);
    let mut regs = vec![ProbeVal::Const(Value::UNDEFINED); reg_count];
    for i in 0..(ch.param_count as usize) {
        regs[i] = args.get(i).copied().unwrap_or(ProbeVal::UnknownArg);
    }

    let code = &ch.code;
    let mut pc = 0usize;
    while pc < code.len() {
        *steps += 1;
        if *steps > MAX_PROBE_STEPS {
            return None;
        }
        let ins = code[pc];
        pc += 1;

        match ins.op {
            Op::Move => {
                let &v = regs.get(ins.a as usize)?;
                *regs.get_mut(ins.dst as usize)? = v;
            }
            Op::LoadUndefined => regs[ins.dst as usize] = ProbeVal::Const(Value::UNDEFINED),
            Op::LoadNull => regs[ins.dst as usize] = ProbeVal::Const(Value::NULL),
            Op::LoadBool => {
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(ins.flags != 0))
            }
            Op::LoadInt => regs[ins.dst as usize] = ProbeVal::Const(Value::from_int(ins.get_i32())),
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                let c = ch.consts.get(ci)?;
                regs[ins.dst as usize] = match c {
                    Constant::Float(f) => ProbeVal::Const(Value::from_f64(*f)),
                    Constant::Str(s) => ProbeVal::Str(s.as_ref()),
                    Constant::Func(cid) => ProbeVal::Const(Value::from_int(*cid as i32)),
                    _ => return None,
                };
            }
            Op::LoadSuperCtor => match ins.flags {
                5 => regs[ins.dst as usize] = ProbeVal::Const(Value::EMPTY),
                9 => {
                    let v = regs[ins.a as usize];
                    if matches!(v, ProbeVal::Const(c) if c == Value::EMPTY) {
                        return None;
                    }
                    regs[ins.dst as usize] = v;
                }
                13 => {
                    let v = regs[ins.a as usize];
                    let not_empty = !matches!(v, ProbeVal::Const(c) if c == Value::EMPTY);
                    regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(not_empty));
                }
                20 => {
                    let v = regs[ins.a as usize];
                    regs[ins.dst as usize] = if matches!(v, ProbeVal::Const(c) if c == Value::EMPTY)
                    {
                        ProbeVal::Const(Value::UNDEFINED)
                    } else {
                        v
                    };
                }
                _ => return None,
            },
            Op::CloseUpvalues => {}
            Op::GetGlobal => {
                let atom = Atom(ins.get_u32());
                let v = vm.get_global(atom)?;
                if vm.global_obj != INVALID_OBJ
                    && vm.heap.accessors.contains_key(&(vm.global_obj, atom))
                {
                    return None;
                }
                probe_add_guard(
                    guards,
                    PrologueGuard::GlobalEq {
                        atom_id: atom.0,
                        expected_bits: v.bits(),
                    },
                );
                regs[ins.dst as usize] = ProbeVal::Const(v);
            }
            Op::GetUpvalue => {
                let uv_idx = ins.a as usize;
                let v = if depth == 0 {
                    if vm.jit_closure_uv_ptr.is_null() || vm.jit_closure_obj == INVALID_OBJ {
                        return None;
                    }
                    let obj = *vm.heap.objects.get(vm.jit_closure_obj as usize)?;
                    if obj.kind != ObjKind::Closure {
                        return None;
                    }
                    let clos = vm.heap.closures.get(obj.extra as usize)?;
                    if clos.chunk_idx != chunk_idx || uv_idx >= clos.upvalues.len() {
                        return None;
                    }
                    let uv_id = unsafe { *vm.jit_closure_uv_ptr.add(uv_idx) };
                    match vm.heap.upvalues.get(uv_id as usize) {
                        Some(&UpvalueState::Closed(v)) => {
                            probe_add_guard(
                                guards,
                                PrologueGuard::UpvalueEq {
                                    uv_idx: uv_idx as u32,
                                    expected_bits: v.bits(),
                                },
                            );
                            v
                        }
                        _ => return None,
                    }
                } else {
                    let coid = callee_coid?;
                    let obj = *vm.heap.objects.get(coid as usize)?;
                    if obj.kind != ObjKind::Closure {
                        return None;
                    }
                    let clos = vm.heap.closures.get(obj.extra as usize)?;
                    let &uv_id = clos.upvalues.get(uv_idx)?;
                    match vm.heap.upvalues.get(uv_id as usize) {
                        Some(&UpvalueState::Closed(v)) => v,
                        _ => return None,
                    }
                };
                regs[ins.dst as usize] = ProbeVal::Const(v);
            }
            Op::GetProp => {
                let ProbeVal::Const(ov) = regs[ins.a as usize] else {
                    return None;
                };
                let oid = ov.as_obj_id()?;
                let atom = ch.prop_ics.get(ins.b as usize)?.atom;
                let obj = *vm.heap.objects.get(oid as usize)?;
                if matches!(obj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
                    || vm.heap.accessors.contains_key(&(oid, atom))
                {
                    return None;
                }
                let shape = vm.heap.shapes.get(obj.shape);
                let slot = shape.lookup(atom)?;
                let pv = vm.heap.get_slot(oid, slot);
                if (obj.flags & FLAG_IS_PROTO) != 0 {
                    probe_add_guard(guards, PrologueGuard::ProtoEpoch(vm.proto_epoch));
                } else {
                    probe_add_guard(
                        guards,
                        PrologueGuard::ObjSlotEq {
                            obj_oid: oid,
                            shape_id: obj.shape,
                            slot,
                            expected_bits: pv.bits(),
                        },
                    );
                }
                regs[ins.dst as usize] = ProbeVal::Const(pv);
            }
            Op::Neg => {
                let ProbeVal::Const(c) = regs[ins.a as usize] else {
                    return None;
                };
                let neg = if c.is_int() {
                    let i = c.as_int_unchecked();
                    if i == 0 {
                        Value::from_f64(-0.0)
                    } else if let Some(n) = i.checked_neg() {
                        Value::from_int(n)
                    } else {
                        Value::from_f64(-(i as f64))
                    }
                } else if let Some(f) = c.as_f64() {
                    Value::from_f64(-f)
                } else {
                    return None;
                };
                regs[ins.dst as usize] = ProbeVal::Const(neg);
            }
            Op::Typeof => {
                let s = probe_typeof(vm, regs[ins.a as usize])?;
                regs[ins.dst as usize] = ProbeVal::Str(s);
            }
            Op::Not => {
                let truthy = probe_truthy(vm, regs[ins.a as usize])?;
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!truthy));
            }
            Op::StrictEq => {
                let eq = probe_strict_eq(vm, regs[ins.a as usize], regs[ins.b as usize])?;
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(eq));
            }
            Op::StrictNeq => {
                let eq = probe_strict_eq(vm, regs[ins.a as usize], regs[ins.b as usize])?;
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!eq));
            }
            Op::Eq => {
                let eq = probe_abstract_eq(vm, regs[ins.a as usize], regs[ins.b as usize])?;
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(eq));
            }
            Op::Neq => {
                let eq = probe_abstract_eq(vm, regs[ins.a as usize], regs[ins.b as usize])?;
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!eq));
            }
            Op::Jump => pc = ins.get_u32() as usize,
            Op::JumpIfFalse => {
                if !probe_truthy(vm, regs[ins.dst as usize])? {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfTrue => {
                if probe_truthy(vm, regs[ins.dst as usize])? {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfNullish => {
                if probe_is_nullish(regs[ins.dst as usize])? {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfNotNullish => {
                if !probe_is_nullish(regs[ins.dst as usize])? {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::StrictEqJumpFalse => {
                if !probe_strict_eq(vm, regs[ins.dst as usize], regs[ins.a as usize])? {
                    pc = ins.b as usize;
                }
            }
            Op::StrictNeqJumpFalse => {
                if probe_strict_eq(vm, regs[ins.dst as usize], regs[ins.a as usize])? {
                    pc = ins.b as usize;
                }
            }
            Op::Call | Op::CallThis => {
                let ProbeVal::Const(fn_val) = regs[ins.a as usize] else {
                    return None;
                };
                let fn_oid = fn_val.as_obj_id()?;
                let obj = *vm.heap.objects.get(fn_oid as usize)?;
                let argc = ins.flags as usize;
                let arg_base = if ins.op == Op::CallThis {
                    ins.b as usize + 1
                } else {
                    ins.b as usize
                };
                let call_args: Vec<ProbeVal<'a>> =
                    regs.get(arg_base..arg_base + argc)?.to_vec();
                let res = match obj.kind {
                    ObjKind::NativeFn => {
                        if is_orig_number_is_nan(vm, fn_val) {
                            match call_args.first().copied() {
                                Some(ProbeVal::Arg0SafeNumber) => ProbeVal::Const(Value::FALSE),
                                Some(ProbeVal::Const(v)) => ProbeVal::Const(Value::from_bool(
                                    v.as_number().is_some_and(f64::is_nan),
                                )),
                                Some(ProbeVal::Arg0(
                                    ValueType::Null | ValueType::Bool | ValueType::Str,
                                )) => ProbeVal::Const(Value::FALSE),
                                _ => return None,
                            }
                        } else if is_orig_number_is_finite(vm, fn_val) {
                            match call_args.first().copied() {
                                Some(ProbeVal::Arg0SafeNumber) => ProbeVal::Const(Value::TRUE),
                                Some(ProbeVal::Const(v)) => ProbeVal::Const(Value::from_bool(
                                    v.as_number().is_some_and(f64::is_finite),
                                )),
                                Some(ProbeVal::Arg0(
                                    ValueType::Null | ValueType::Bool | ValueType::Str,
                                )) => ProbeVal::Const(Value::FALSE),
                                _ => return None,
                            }
                        } else if is_orig_object_is(vm, fn_val) {
                            let a = call_args
                                .first()
                                .copied()
                                .unwrap_or(ProbeVal::Const(Value::UNDEFINED));
                            let b = call_args
                                .get(1)
                                .copied()
                                .unwrap_or(ProbeVal::Const(Value::UNDEFINED));
                            match (a, b) {
                                (ProbeVal::Arg0SafeNumber, ProbeVal::Const(c))
                                | (ProbeVal::Const(c), ProbeVal::Arg0SafeNumber)
                                    if c.bits() == (-0.0f64).to_bits()
                                        || c.as_number().is_some_and(|f| !f.is_finite())
                                        || !c.is_number() =>
                                {
                                    ProbeVal::Const(Value::FALSE)
                                }
                                (ProbeVal::Const(va), ProbeVal::Const(vb)) => {
                                    ProbeVal::Const(Value::from_bool(same_value(vm, va, vb)))
                                }
                                _ => return None,
                            }
                        } else {
                            return None;
                        }
                    }
                    ObjKind::Closure => {
                        let callee_chunk = vm.heap.closures.get(obj.extra as usize)?.chunk_idx;
                        if callee_chunk == chunk_idx {
                            return None;
                        }
                        probe_eval_safe_frame(
                            vm,
                            callee_chunk,
                            Some(fn_oid),
                            &call_args,
                            depth + 1,
                            steps,
                            guards,
                        )?
                    }
                    _ => return None,
                };
                regs[ins.dst as usize] = res;
            }
            Op::Return => {
                return Some(regs[ins.a as usize]);
            }
            Op::ReturnUndefined => return Some(ProbeVal::Const(Value::UNDEFINED)),
            _ => return None,
        }
    }
    None
}

fn probe_single_prim_type(vm: &Vm, ch: &kodra_bytecode::Chunk, ty: ValueType) -> bool {
    let reg_count = (ch.max_regs as usize).max(ch.param_count as usize).max(1);
    let mut regs = vec![ProbeVal::Const(Value::UNDEFINED); reg_count];
    regs[0] = ProbeVal::Arg0(ty);
    for i in 1..(ch.param_count as usize) {
        regs[i] = ProbeVal::UnknownArg;
    }

    let code = &ch.code;
    let mut pc = 0usize;
    let mut steps = 0usize;

    while pc < code.len() {
        steps += 1;
        if steps > MAX_PROBE_STEPS {
            return false;
        }
        let ins = code[pc];
        pc += 1;

        match ins.op {
            Op::Move => {
                let Some(&v) = regs.get(ins.a as usize) else {
                    return false;
                };
                if let Some(dst) = regs.get_mut(ins.dst as usize) {
                    *dst = v;
                } else {
                    return false;
                }
            }
            Op::LoadUndefined => regs[ins.dst as usize] = ProbeVal::Const(Value::UNDEFINED),
            Op::LoadNull => regs[ins.dst as usize] = ProbeVal::Const(Value::NULL),
            Op::LoadBool => {
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(ins.flags != 0))
            }
            Op::LoadInt => regs[ins.dst as usize] = ProbeVal::Const(Value::from_int(ins.get_i32())),
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                let Some(c) = ch.consts.get(ci) else {
                    return false;
                };
                regs[ins.dst as usize] = match c {
                    Constant::Float(f) => ProbeVal::Const(Value::from_f64(*f)),
                    Constant::Str(s) => ProbeVal::Str(s.as_ref()),
                    Constant::Func(cid) => ProbeVal::Const(Value::from_int(*cid as i32)),
                    _ => return false,
                };
            }
            Op::LoadSuperCtor => match ins.flags {
                5 => regs[ins.dst as usize] = ProbeVal::Const(Value::EMPTY),
                9 => {
                    let v = regs[ins.a as usize];
                    if matches!(v, ProbeVal::Const(c) if c == Value::EMPTY) {
                        return false;
                    }
                    regs[ins.dst as usize] = v;
                }
                13 => {
                    let v = regs[ins.a as usize];
                    let not_empty = !matches!(v, ProbeVal::Const(c) if c == Value::EMPTY);
                    regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(not_empty));
                }
                20 => {
                    let v = regs[ins.a as usize];
                    regs[ins.dst as usize] = if matches!(v, ProbeVal::Const(c) if c == Value::EMPTY)
                    {
                        ProbeVal::Const(Value::UNDEFINED)
                    } else {
                        v
                    };
                }
                _ => return false,
            },
            Op::CloseUpvalues => {}
            Op::Typeof => {
                let s = match probe_typeof(vm, regs[ins.a as usize]) {
                    Some(s) => s,
                    None => return false,
                };
                regs[ins.dst as usize] = ProbeVal::Str(s);
            }
            Op::Not => {
                let Some(truthy) = probe_truthy(vm, regs[ins.a as usize]) else {
                    return false;
                };
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!truthy));
            }
            Op::StrictEq => {
                let Some(eq) = probe_strict_eq(vm, regs[ins.a as usize], regs[ins.b as usize])
                else {
                    return false;
                };
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(eq));
            }
            Op::StrictNeq => {
                let Some(eq) = probe_strict_eq(vm, regs[ins.a as usize], regs[ins.b as usize])
                else {
                    return false;
                };
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!eq));
            }
            Op::Eq => {
                let Some(eq) = probe_abstract_eq(vm, regs[ins.a as usize], regs[ins.b as usize])
                else {
                    return false;
                };
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(eq));
            }
            Op::Neq => {
                let Some(eq) = probe_abstract_eq(vm, regs[ins.a as usize], regs[ins.b as usize])
                else {
                    return false;
                };
                regs[ins.dst as usize] = ProbeVal::Const(Value::from_bool(!eq));
            }
            Op::Jump => {
                pc = ins.get_u32() as usize;
            }
            Op::JumpIfFalse => {
                let Some(t) = probe_truthy(vm, regs[ins.dst as usize]) else {
                    return false;
                };
                if !t {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfTrue => {
                let Some(t) = probe_truthy(vm, regs[ins.dst as usize]) else {
                    return false;
                };
                if t {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfNullish => {
                let Some(n) = probe_is_nullish(regs[ins.dst as usize]) else {
                    return false;
                };
                if n {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::JumpIfNotNullish => {
                let Some(n) = probe_is_nullish(regs[ins.dst as usize]) else {
                    return false;
                };
                if !n {
                    pc = ins.get_u32() as usize;
                }
            }
            Op::StrictEqJumpFalse => {
                let Some(eq) = probe_strict_eq(vm, regs[ins.dst as usize], regs[ins.a as usize])
                else {
                    return false;
                };
                if !eq {
                    pc = ins.b as usize;
                }
            }
            Op::StrictNeqJumpFalse => {
                let Some(eq) = probe_strict_eq(vm, regs[ins.dst as usize], regs[ins.a as usize])
                else {
                    return false;
                };
                if eq {
                    pc = ins.b as usize;
                }
            }
            Op::Return => {
                let ret = regs[ins.a as usize];
                return match ret {
                    ProbeVal::Arg0(rty) => rty == ty,
                    ProbeVal::Const(v) if ty == ValueType::Null && v.is_null() => true,
                    _ => false,
                };
            }
            Op::ReturnUndefined => return false,
            // Any global, upvalue, property read, call, throw, allocation, or value-dependent op
            // rejects primitive identity soundness.
            _ => return false,
        }
    }
    false
}

fn probe_typeof(vm: &Vm, v: ProbeVal<'_>) -> Option<&'static str> {
    match v {
        ProbeVal::Arg0(ty) => match ty {
            ValueType::Null => Some("object"),
            ValueType::Bool => Some("boolean"),
            ValueType::Number | ValueType::Int => Some("number"),
            ValueType::Str => Some("string"),
            _ => None,
        },
        ProbeVal::Arg0SafeNumber => Some("number"),
        ProbeVal::UnknownArg => None,
        ProbeVal::Str(_) => Some("string"),
        ProbeVal::Const(c) => typeof_str_of_const_val(vm, c),
    }
}

fn probe_truthy(vm: &Vm, v: ProbeVal<'_>) -> Option<bool> {
    match v {
        ProbeVal::Arg0(ValueType::Null) => Some(false),
        ProbeVal::Arg0(_) | ProbeVal::Arg0SafeNumber | ProbeVal::UnknownArg => None,
        ProbeVal::Const(c) => Some(vm.is_truthy(c)),
        ProbeVal::Str(s) => Some(!s.is_empty()),
    }
}

fn probe_is_nullish(v: ProbeVal<'_>) -> Option<bool> {
    match v {
        ProbeVal::Arg0(ValueType::Null) => Some(true),
        ProbeVal::Arg0(ValueType::Bool | ValueType::Number | ValueType::Str)
        | ProbeVal::Arg0SafeNumber => Some(false),
        ProbeVal::Const(c) => Some(c.is_nullish()),
        ProbeVal::Str(_) => Some(false),
        _ => None,
    }
}

fn probe_strict_eq(vm: &Vm, a: ProbeVal<'_>, b: ProbeVal<'_>) -> Option<bool> {
    match (a, b) {
        (ProbeVal::Str(sa), ProbeVal::Str(sb)) => Some(sa == sb),
        (ProbeVal::Const(va), ProbeVal::Const(vb)) => Some(vm.strict_eq(va, vb)),
        (ProbeVal::Str(sa), ProbeVal::Const(vb)) | (ProbeVal::Const(vb), ProbeVal::Str(sa)) => {
            if let Some(sid) = vb.as_str_id() {
                Some(sa == vm.heap.str_ref(sid))
            } else {
                Some(false)
            }
        }
        (ProbeVal::Arg0SafeNumber, ProbeVal::Const(c))
        | (ProbeVal::Const(c), ProbeVal::Arg0SafeNumber) => {
            if c.is_number() {
                if c.as_number().is_some_and(|f| !f.is_finite()) {
                    Some(false)
                } else {
                    None
                }
            } else {
                Some(false)
            }
        }
        (ProbeVal::Arg0SafeNumber, ProbeVal::Str(_))
        | (ProbeVal::Str(_), ProbeVal::Arg0SafeNumber) => Some(false),
        (ProbeVal::Arg0SafeNumber, ProbeVal::Arg0SafeNumber) => Some(true),
        (ProbeVal::Arg0(ty), ProbeVal::Const(c)) | (ProbeVal::Const(c), ProbeVal::Arg0(ty)) => {
            match ty {
                ValueType::Null => Some(c.is_null()),
                ValueType::Bool => {
                    if c.is_bool() {
                        None
                    } else {
                        Some(false)
                    }
                }
                ValueType::Number => {
                    if c.is_number() {
                        None
                    } else {
                        Some(false)
                    }
                }
                ValueType::Str => {
                    if c.is_str() {
                        None
                    } else {
                        Some(false)
                    }
                }
                _ => None,
            }
        }
        (ProbeVal::Arg0(ty), ProbeVal::Str(_)) | (ProbeVal::Str(_), ProbeVal::Arg0(ty)) => {
            if ty == ValueType::Str {
                None
            } else {
                Some(false)
            }
        }
        (ProbeVal::Arg0(t1), ProbeVal::Arg0(t2)) if t1 == t2 => {
            if t1 == ValueType::Number {
                None // NaN !== NaN
            } else {
                Some(true)
            }
        }
        _ => None,
    }
}

fn probe_abstract_eq(vm: &Vm, a: ProbeVal<'_>, b: ProbeVal<'_>) -> Option<bool> {
    match (a, b) {
        (ProbeVal::Arg0SafeNumber, ProbeVal::Const(c))
        | (ProbeVal::Const(c), ProbeVal::Arg0SafeNumber)
            if c.is_nullish() =>
        {
            Some(false)
        }
        (ProbeVal::Arg0(ty), ProbeVal::Const(c)) | (ProbeVal::Const(c), ProbeVal::Arg0(ty))
            if c.is_nullish() =>
        {
            match ty {
                ValueType::Null => Some(true),
                ValueType::Bool | ValueType::Number | ValueType::Str => Some(false),
                _ => None,
            }
        }
        (ProbeVal::Str(sa), ProbeVal::Str(sb)) => Some(sa == sb),
        (ProbeVal::Const(va), ProbeVal::Const(vb)) if !va.is_obj() && !vb.is_obj() => {
            Some(vm.abstract_eq(va, vb))
        }
        _ => None,
    }
}

// ============================================================================
// 3. Online Shape-Driven Bytecode Partial Evaluator (`specialize_chunk`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeofKind {
    Undefined,
    Object,
    Boolean,
    Number,
    String,
    Function,
    Symbol,
    BigInt,
    Other,
}

impl TypeofKind {
    fn from_str(s: &str) -> Self {
        match s {
            "undefined" => Self::Undefined,
            "object" => Self::Object,
            "boolean" => Self::Boolean,
            "number" => Self::Number,
            "string" => Self::String,
            "function" => Self::Function,
            "symbol" => Self::Symbol,
            "bigint" => Self::BigInt,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum GuardPred {
    TypeofEq {
        val: IrId,
        expected: TypeofKind,
        sample: Value,
        negate: bool,
    },
    EqBits {
        val: IrId,
        expected_bits: u64,
        can_negate: bool,
        negate: bool,
    },
    StrLenCmp {
        val: IrId,
        op: NumCmpOp,
        bound: i32,
    },
    NumCmp {
        lhs: IrId,
        rhs: IrId,
        op: NumCmpOp,
    },
    FiniteNumber {
        val: IrId,
        negate: bool,
    },
    SafeNumber {
        val: IrId,
        negate: bool,
    },
    IsDenseArray {
        val: IrId,
        sample: Value,
        negate: bool,
    },
    RegExpTest {
        re_oid: u32,
        val: IrId,
        negate: bool,
    },
}

impl GuardPred {
    fn negated(self) -> Self {
        match self {
            Self::TypeofEq {
                val,
                expected,
                sample,
                negate,
            } => Self::TypeofEq {
                val,
                expected,
                sample,
                negate: !negate,
            },
            Self::EqBits {
                val,
                expected_bits,
                can_negate,
                negate,
            } => Self::EqBits {
                val,
                expected_bits,
                can_negate,
                negate: !negate,
            },
            Self::StrLenCmp { val, op, bound } => Self::StrLenCmp {
                val,
                op: invert_cmp_op(op),
                bound,
            },
            Self::NumCmp { lhs, rhs, op } => Self::NumCmp {
                lhs,
                rhs,
                op: invert_cmp_op(op),
            },
            Self::FiniteNumber { val, negate } => Self::FiniteNumber {
                val,
                negate: !negate,
            },
            Self::SafeNumber { val, negate } => Self::SafeNumber {
                val,
                negate: !negate,
            },
            Self::IsDenseArray {
                val,
                sample,
                negate,
            } => Self::IsDenseArray {
                val,
                sample,
                negate: !negate,
            },
            Self::RegExpTest {
                re_oid,
                val,
                negate,
            } => Self::RegExpTest {
                re_oid,
                val,
                negate: !negate,
            },
        }
    }
}

/// Abstract + Concrete Value Lattice (`Copy` via arena handles so register aliasing is 100% exact).
#[derive(Debug, Clone, Copy)]
enum AVal {
    Const(Value),
    Dyn {
        id: IrId,
        ty: ValueType,
        sample: Option<Value>,
    },
    TypeofOf {
        src_id: IrId,
        src_ty: ValueType,
        src_sample: Option<Value>,
    },
    StrLenOf {
        str_id: IrId,
        str_sample: Option<Value>,
    },
    GuardCond {
        pred: GuardPred,
        sample_truth: bool,
    },
    /// Unmaterialized pure string concatenation involving a string-guarded arg (e.g. `context + "." + k`).
    /// Eliminated to ZERO allocations when only passed as an unused error-context arg to recursive self-calls!
    VirtualConcat,
    VirtualObj(u32),
    VirtualEntries(u32),
    VirtualKeys(u32),
    VirtualArray(u32),
    VirtualIter(u32),
    VirtualClosure(u32),
    /// Non-escaping inline non-global/non-sticky RegExp literal (`/pat/flags` -> `.test(str)` only).
    VirtualRegExp(u32),
}

struct VirtualObjState {
    shape: u32,
    slots: Vec<AVal>,
}

struct VirtualIterState {
    items: Vec<AVal>,
    index: usize,
}

struct VirtualClosureState {
    chunk_idx: u32,
    upvalues: Vec<AVal>,
}

#[derive(Clone, Copy)]
enum UpvalueSource {
    EntryRoot,
    ConcreteClosure(u32),
    Virtual(u32),
}

/// Partially evaluate `chunk_idx` specialized for `key` into a flat linear SSA [`ApexTrace`].
pub fn specialize_chunk(
    vm: &mut Vm,
    chunk_idx: u32,
    key: EntryKey,
    this_bits: u64,
    args: &[u64],
) -> Result<ApexTrace, &'static str> {
    specialize_chunk_with_prim(vm, chunk_idx, key, this_bits, args, None)
}

/// Variant of [`specialize_chunk`] accepting an optional cached `(prim_mode, prim_guards)` tuple
/// from the chunk's `ShapeDispatchTable` to avoid re-running `probe_prim_identity_with_guards`.
pub fn specialize_chunk_with_prim(
    vm: &mut Vm,
    chunk_idx: u32,
    key: EntryKey,
    this_bits: u64,
    args: &[u64],
    cached_prim: Option<(u8, &[PrologueGuard])>,
) -> Result<ApexTrace, &'static str> {
    let res = specialize_chunk_inner(vm, chunk_idx, key, this_bits, args, cached_prim);
    // Keep `Vm` heap pointers synchronized in case `alloc_str` or `alloc_regexp` reallocated arenas.
    vm.strings_ptr = vm.heap.strings.as_ptr();
    vm.objects_ptr = vm.heap.objects.as_ptr();
    vm.objects_len = vm.heap.objects.len();
    res
}

fn specialize_chunk_inner(
    vm: &mut Vm,
    chunk_idx: u32,
    key: EntryKey,
    this_bits: u64,
    args: &[u64],
    cached_prim: Option<(u8, &[PrologueGuard])>,
) -> Result<ApexTrace, &'static str> {
    if under_heap_pressure(vm) {
        return Err("heap_pressure");
    }
    let ch = vm
        .program
        .chunks
        .get(chunk_idx as usize)
        .ok_or("invalid_chunk")?;
    if ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.has_rest_param
        || ch.uses_arguments
        || ch.code.is_empty()
        || ch.code.len() > MAX_CANDIDATE_OPS
    {
        return Err("chunk_ineligible");
    }

    let (prim_identity_mode, prim_guards) = match cached_prim {
        Some((mode, gs)) => (mode, gs.to_vec()),
        None => probe_prim_identity_with_guards(vm, chunk_idx),
    };
    let expected_argc: u8 = match key {
        EntryKey::Arg0PlainShape(_) | EntryKey::Arg0Array => 1,
        EntryKey::Arg0ExactObjArg1PlainShape { .. }
        | EntryKey::Arg0PlainShapeArg1PlainShape { .. } => 2,
        EntryKey::Arg0PlainShapeN { argc, .. }
        | EntryKey::Arg0ArrayN { argc }
        | EntryKey::ThisExactObjArg0PlainShape { argc, .. } => argc,
    };

    let mut trace = ApexTrace::new(chunk_idx, key, expected_argc);
    trace.prim_identity_mode = prim_identity_mode;
    trace.is_prim_identity = prim_identity_mode == PRIM_ID_JSON;
    trace.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
    for g in prim_guards {
        match g {
            PrologueGuard::GlobalEq { expected_bits, .. }
            | PrologueGuard::UpvalueEq { expected_bits, .. } => {
                trace.add_root(Value::from_bits(expected_bits));
            }
            PrologueGuard::ObjSlotEq {
                obj_oid,
                expected_bits,
                ..
            } => {
                trace.add_root(Value::from_obj_id(obj_oid));
                trace.add_root(Value::from_bits(expected_bits));
            }
            _ => {}
        }
        trace.add_guard(g);
    }

    let mut entry_args = Vec::with_capacity(expected_argc as usize);
    let mut entry_frame_this: Option<AVal> = None;

    match key {
        EntryKey::Arg0PlainShape(shape_id) => {
            verify_valid_plain_shape(vm, shape_id)?;
            let sample0 = args.first().copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_plain_shape(vm, s0, shape_id)?;
            }
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 0,
                shape_id,
            });
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::PlainObj(shape_id));
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::PlainObj(shape_id),
                sample: sample0,
            });
        }
        EntryKey::Arg0Array => {
            if vm.has_sparse_arrays != 0 || !vm.heap.array_sparse_lengths.is_empty() {
                return Err("sparse_arrays_present");
            }
            let sample0 = args.first().copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_dense_array(vm, s0)?;
            }
            trace.add_guard(PrologueGuard::ArgDenseArray { arg_idx: 0 });
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::Array);
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::Array,
                sample: sample0,
            });
        }
        EntryKey::Arg0ExactObjArg1PlainShape {
            arg0_oid,
            arg1_shape,
        } => {
            if (arg0_oid as usize) >= vm.heap.objects.len() {
                return Err("invalid_arg0_oid");
            }
            verify_valid_plain_shape(vm, arg1_shape)?;
            let obj0_val = Value::from_obj_id(arg0_oid);
            let sample1 = args.get(1).copied().map(Value::from_bits);
            if let Some(s1) = sample1 {
                verify_sample_plain_shape(vm, s1, arg1_shape)?;
            }
            trace.add_guard(PrologueGuard::ArgExactBits {
                arg_idx: 0,
                expected_bits: obj0_val.bits(),
            });
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 1,
                shape_id: arg1_shape,
            });
            trace.add_root(obj0_val);
            entry_args.push(AVal::Const(obj0_val));
            let id1 = trace.push(IrOp::LoadArg(1), ValueType::PlainObj(arg1_shape));
            entry_args.push(AVal::Dyn {
                id: id1,
                ty: ValueType::PlainObj(arg1_shape),
                sample: sample1,
            });
        }
        EntryKey::Arg0PlainShapeArg1PlainShape {
            arg0_shape,
            arg1_shape,
        } => {
            verify_valid_plain_shape(vm, arg0_shape)?;
            verify_valid_plain_shape(vm, arg1_shape)?;
            let sample0 = args.first().copied().map(Value::from_bits);
            let sample1 = args.get(1).copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_plain_shape(vm, s0, arg0_shape)?;
            }
            if let Some(s1) = sample1 {
                verify_sample_plain_shape(vm, s1, arg1_shape)?;
            }
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 0,
                shape_id: arg0_shape,
            });
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 1,
                shape_id: arg1_shape,
            });
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::PlainObj(arg0_shape));
            let id1 = trace.push(IrOp::LoadArg(1), ValueType::PlainObj(arg1_shape));
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::PlainObj(arg0_shape),
                sample: sample0,
            });
            entry_args.push(AVal::Dyn {
                id: id1,
                ty: ValueType::PlainObj(arg1_shape),
                sample: sample1,
            });
        }
        EntryKey::Arg0PlainShapeN { shape: shape_id, argc } => {
            if argc < 2 || argc > 4 {
                return Err("bad_n_argc");
            }
            verify_valid_plain_shape(vm, shape_id)?;
            let sample0 = args.first().copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_plain_shape(vm, s0, shape_id)?;
            }
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 0,
                shape_id,
            });
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::PlainObj(shape_id));
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::PlainObj(shape_id),
                sample: sample0,
            });
            for k in 1..(argc as usize) {
                let sample_k = args.get(k).copied().map(Value::from_bits);
                let id_k = trace.push(IrOp::LoadArg(k as u8), ValueType::Unknown);
                entry_args.push(AVal::Dyn {
                    id: id_k,
                    ty: ValueType::Unknown,
                    sample: sample_k,
                });
            }
        }
        EntryKey::Arg0ArrayN { argc } => {
            if argc < 2 || argc > 4 {
                return Err("bad_n_argc");
            }
            if vm.has_sparse_arrays != 0 || !vm.heap.array_sparse_lengths.is_empty() {
                return Err("sparse_arrays_present");
            }
            let sample0 = args.first().copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_dense_array(vm, s0)?;
            }
            trace.add_guard(PrologueGuard::ArgDenseArray { arg_idx: 0 });
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::Array);
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::Array,
                sample: sample0,
            });
            for k in 1..(argc as usize) {
                let sample_k = args.get(k).copied().map(Value::from_bits);
                let id_k = trace.push(IrOp::LoadArg(k as u8), ValueType::Unknown);
                entry_args.push(AVal::Dyn {
                    id: id_k,
                    ty: ValueType::Unknown,
                    sample: sample_k,
                });
            }
        }
        EntryKey::ThisExactObjArg0PlainShape {
            this_oid,
            arg0_shape,
            argc,
        } => {
            if argc == 0 || argc > 4 {
                return Err("bad_this_argc");
            }
            if (this_oid as usize) >= vm.heap.objects.len() {
                return Err("invalid_this_oid");
            }
            let this_val = Value::from_obj_id(this_oid);
            if this_bits != this_val.bits() {
                return Err("this_bits_mismatch");
            }
            verify_valid_plain_shape(vm, arg0_shape)?;
            let sample0 = args.first().copied().map(Value::from_bits);
            if let Some(s0) = sample0 {
                verify_sample_plain_shape(vm, s0, arg0_shape)?;
            }
            trace.add_guard(PrologueGuard::ThisExactBits(this_val.bits()));
            trace.add_root(this_val);
            trace.add_guard(PrologueGuard::ArgPlainShape {
                arg_idx: 0,
                shape_id: arg0_shape,
            });
            entry_frame_this = Some(AVal::Const(this_val));
            let id0 = trace.push(IrOp::LoadArg(0), ValueType::PlainObj(arg0_shape));
            entry_args.push(AVal::Dyn {
                id: id0,
                ty: ValueType::PlainObj(arg0_shape),
                sample: sample0,
            });
            for k in 1..(argc as usize) {
                let sample_k = args.get(k).copied().map(Value::from_bits);
                let id_k = trace.push(IrOp::LoadArg(k as u8), ValueType::Unknown);
                entry_args.push(AVal::Dyn {
                    id: id_k,
                    ty: ValueType::Unknown,
                    sample: sample_k,
                });
            }
        }
    }

    let root_has_backedge = vm.program.chunks[chunk_idx as usize]
        .code
        .iter()
        .enumerate()
        .any(|(pc, &ins)| crate::bb_cse::jump_target(ins).is_some_and(|tgt| tgt <= pc));
    let arg0_mutable_ir = if !root_has_backedge {
        match entry_args.first().copied() {
            Some(AVal::Dyn {
                id,
                ty: ValueType::PlainObj(shape_id),
                sample,
            }) => {
                let sample_not_frozen = sample
                    .and_then(|s| s.as_obj_id())
                    .and_then(|oid| vm.heap.objects.get(oid as usize))
                    .is_none_or(|o| (o.flags & FLAG_FROZEN) == 0);
                if sample_not_frozen {
                    Some((id, shape_id))
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };

    let mut spec = Specializer {
        vm,
        root_chunk_idx: chunk_idx,
        trace,
        entry_this_bits: this_bits,
        entry_this_ir: None,
        total_steps: 0,
        refined_types: FxHashMap::default(),
        vobjs: Vec::new(),
        varrs: Vec::new(),
        viters: Vec::new(),
        ventries: Vec::new(),
        vkeys: Vec::new(),
        vclosures: Vec::new(),
        mat_vobjs: FxHashMap::default(),
        mat_varrs: FxHashMap::default(),
        visiting_vobjs: FxHashSet::default(),
        visiting_varrs: FxHashSet::default(),
        arg0_mutable_ir,
        pending_stores: Vec::new(),
    };

    // Seed refined_types for entry Dyn arguments.
    for &arg in &entry_args {
        if let AVal::Dyn { id, ty, .. } = arg {
            if ty != ValueType::Unknown {
                spec.refined_types.insert(id, ty);
            }
        }
    }

    let entry_coid = if spec.vm.jit_closure_obj != INVALID_OBJ
        && (spec.vm.jit_closure_obj as usize) < spec.vm.heap.objects.len()
        && spec.vm.heap.objects[spec.vm.jit_closure_obj as usize].kind == ObjKind::Closure
    {
        let extra = spec.vm.heap.objects[spec.vm.jit_closure_obj as usize].extra as usize;
        if spec
            .vm
            .heap
            .closures
            .get(extra)
            .is_some_and(|c| c.chunk_idx == chunk_idx)
        {
            Some(spec.vm.jit_closure_obj)
        } else {
            None
        }
    } else {
        None
    };

    let ret_val = spec.eval_frame(
        chunk_idx,
        UpvalueSource::EntryRoot,
        entry_coid,
        entry_frame_this,
        &entry_args,
        0,
    )?;

    let ret_id = spec.materialize(ret_val)?;
    // Materialize every pending transactional store value BEFORE emitting any `StoreSlot`,
    // guaranteeing that any allocation or guard failure deopts with ZERO heap mutations applied!
    if !spec.pending_stores.is_empty() {
        let stores = std::mem::take(&mut spec.pending_stores);
        let mut materialized_stores: Vec<(IrId, u16, IrId, bool)> =
            Vec::with_capacity(stores.len());
        for (obj_reg, slot_idx, val_aval, is_overflow) in stores {
            let val_reg = spec.materialize(val_aval)?;
            materialized_stores.push((obj_reg, slot_idx, val_reg, is_overflow));
        }
        for (obj_reg, slot_idx, val_reg, is_overflow) in materialized_stores {
            spec.push_op(
                IrOp::StoreSlot {
                    obj_reg,
                    slot_idx,
                    val_reg,
                    is_overflow,
                },
                ValueType::Unknown,
            )?;
        }
    }
    spec.push_op(IrOp::Return(ret_id), ValueType::Unknown)?;
    spec.trace.run_dce();
    spec.trace.observed_args_mask = spec.trace.compute_observed_args_mask();
    if (spec.trace.observed_args_mask & spec.trace.erased_str_args_mask) != 0 {
        return Err("erased_str_arg_observed");
    }
    Ok(spec.trace)
}

struct Specializer<'a> {
    vm: &'a mut Vm,
    root_chunk_idx: u32,
    trace: ApexTrace,
    entry_this_bits: u64,
    entry_this_ir: Option<IrId>,
    total_steps: usize,
    refined_types: FxHashMap<IrId, ValueType>,
    vobjs: Vec<VirtualObjState>,
    varrs: Vec<Vec<AVal>>,
    viters: Vec<VirtualIterState>,
    ventries: Vec<Vec<(u32, AVal)>>,
    vkeys: Vec<Vec<u32>>,
    vclosures: Vec<VirtualClosureState>,
    mat_vobjs: FxHashMap<u32, IrId>,
    mat_varrs: FxHashMap<u32, IrId>,
    visiting_vobjs: FxHashSet<u32>,
    visiting_varrs: FxHashSet<u32>,
    /// Root `arg0` `(IrId, PlainShapeId)` when eligible for transactional `IrOp::StoreSlot`
    /// (non-looping functions only).
    arg0_mutable_ir: Option<(IrId, u32)>,
    /// Deferred transactional `arg0.prop = val` writes applied ONLY after all guards & allocations
    /// succeed, right before `IrOp::Return`.
    pending_stores: Vec<(IrId, u16, AVal, bool)>,
}

impl<'a> Specializer<'a> {
    #[inline]
    fn push_op(&mut self, op: IrOp, ty: ValueType) -> Result<IrId, &'static str> {
        if self.trace.ops.len() >= MAX_TRACE_OPS {
            return Err("max_trace_ops");
        }
        Ok(self.trace.push(op, ty))
    }

    #[inline]
    fn refined_ty(&self, id: IrId, fallback: ValueType) -> ValueType {
        self.refined_types.get(&id).copied().unwrap_or(fallback)
    }

    #[inline]
    fn alloc_str_rooted(&mut self, s: &str) -> u32 {
        let sid = self.vm.heap.alloc_str(s);
        self.trace.add_root(Value::from_str_id(sid));
        sid
    }

    fn emit_const(&mut self, v: Value) -> Result<IrId, &'static str> {
        self.trace.add_root(v);
        let ty = value_type_of_const(self.vm, v);
        self.push_op(IrOp::Const(v.bits()), ty)
    }

    fn emit_guard_type(&mut self, val: IrId, ty: ValueType) -> Result<(), &'static str> {
        if self.refined_types.get(&val) == Some(&ty) {
            return Ok(());
        }
        if let ValueType::PlainObj(shape_id) = ty {
            self.push_op(IrOp::GuardPlainShape { val, shape_id }, ValueType::Unknown)?;
        } else if ty == ValueType::Array {
            self.push_op(IrOp::GuardDenseArray { val }, ValueType::Unknown)?;
        } else {
            self.push_op(IrOp::GuardType { val, ty }, ValueType::Unknown)?;
        }
        self.refined_types.insert(val, ty);
        Ok(())
    }

    fn guard_by_sample_type(&mut self, val: IrId, sample: Value) -> Result<ValueType, &'static str> {
        if sample.is_str() {
            self.emit_guard_type(val, ValueType::Str)?;
            Ok(ValueType::Str)
        } else if sample.is_number() {
            self.emit_guard_type(val, ValueType::Number)?;
            Ok(ValueType::Number)
        } else if sample.is_bool() {
            self.emit_guard_type(val, ValueType::Bool)?;
            Ok(ValueType::Bool)
        } else if sample.is_null() {
            self.emit_guard_type(val, ValueType::Null)?;
            Ok(ValueType::Null)
        } else if sample.is_undefined() {
            self.emit_guard_type(val, ValueType::Undefined)?;
            Ok(ValueType::Undefined)
        } else if let Some(oid) = sample.as_obj_id() {
            let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_sample_oid")?;
            match obj.kind {
                ObjKind::Plain if (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0 => {
                    verify_valid_plain_shape(self.vm, obj.shape)?;
                    self.emit_guard_type(val, ValueType::PlainObj(obj.shape))?;
                    Ok(ValueType::PlainObj(obj.shape))
                }
                ObjKind::Array
                    if (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
                        && self.vm.has_sparse_arrays == 0
                        && self.vm.heap.array_sparse_lengths.is_empty() =>
                {
                    self.emit_guard_type(val, ValueType::Array)?;
                    Ok(ValueType::Array)
                }
                ObjKind::Closure => {
                    let cid = self.vm.heap.closures[obj.extra as usize].chunk_idx;
                    self.emit_guard_type(val, ValueType::Closure(cid))?;
                    Ok(ValueType::Closure(cid))
                }
                _ => Err("unguardable_sample_obj"),
            }
        } else {
            Err("unguardable_sample")
        }
    }

    fn resolve_upvalue(&mut self, src: UpvalueSource, uv_idx: usize) -> Result<AVal, &'static str> {
        match src {
            UpvalueSource::EntryRoot => {
                if self.vm.jit_closure_uv_ptr.is_null() || self.vm.jit_closure_obj == INVALID_OBJ {
                    return Err("missing_entry_upvalue");
                }
                let coid = self.vm.jit_closure_obj as usize;
                let obj = *self.vm.heap.objects.get(coid).ok_or("bad_entry_closure")?;
                if obj.kind != ObjKind::Closure {
                    return Err("bad_entry_closure_kind");
                }
                let closure = self
                    .vm
                    .heap
                    .closures
                    .get(obj.extra as usize)
                    .ok_or("bad_entry_closure_data")?;
                if closure.chunk_idx != self.root_chunk_idx || uv_idx >= closure.upvalues.len() {
                    return Err("entry_closure_mismatch");
                }
                let uv_id = unsafe { *self.vm.jit_closure_uv_ptr.add(uv_idx) };
                match self.vm.heap.upvalues.get(uv_id as usize) {
                    Some(&UpvalueState::Closed(v)) => {
                        self.trace.add_guard(PrologueGuard::UpvalueEq {
                            uv_idx: uv_idx as u32,
                            expected_bits: v.bits(),
                        });
                        self.trace.add_root(v);
                        Ok(AVal::Const(v))
                    }
                    _ => Err("open_entry_upvalue"),
                }
            }
            UpvalueSource::ConcreteClosure(coid) => {
                let obj = *self
                    .vm
                    .heap
                    .objects
                    .get(coid as usize)
                    .ok_or("bad_callee_closure")?;
                if obj.kind != ObjKind::Closure {
                    return Err("bad_callee_closure_kind");
                }
                let closure = self
                    .vm
                    .heap
                    .closures
                    .get(obj.extra as usize)
                    .ok_or("bad_callee_closure_data")?;
                let &uv_id = closure.upvalues.get(uv_idx).ok_or("callee_uv_oob")?;
                match self.vm.heap.upvalues.get(uv_id as usize) {
                    Some(&UpvalueState::Closed(v)) => {
                        self.trace.add_root(v);
                        Ok(AVal::Const(v))
                    }
                    _ => Err("open_callee_upvalue"),
                }
            }
            UpvalueSource::Virtual(vcid) => self.vclosures[vcid as usize]
                .upvalues
                .get(uv_idx)
                .copied()
                .ok_or("virtual_uv_oob"),
        }
    }

    fn eval_frame(
        &mut self,
        chunk_idx: u32,
        uv_source: UpvalueSource,
        closure_oid: Option<u32>,
        frame_this: Option<AVal>,
        call_args: &[AVal],
        frame_depth: usize,
    ) -> Result<AVal, &'static str> {
        if frame_depth >= MAX_FRAME_DEPTH {
            return Err("max_inline_depth");
        }
        let (code_len, max_regs, param_count) = {
            let ch = self
                .vm
                .program
                .chunks
                .get(chunk_idx as usize)
                .ok_or("invalid_chunk")?;
            if ch.is_async
                || ch.is_generator
                || ch.is_class_ctor
                || ch.is_derived_ctor
                || ch.has_rest_param
                || ch.uses_arguments
                || ch.code.is_empty()
                || ch.code.len() > MAX_CANDIDATE_OPS
            {
                return Err("callee_ineligible");
            }
            if matches!(uv_source, UpvalueSource::ConcreteClosure(_))
                && ch.code.iter().any(|ins| ins.op == Op::SetUpvalue)
            {
                return Err("callee_mutates_upvalue");
            }
            (ch.code.len(), ch.max_regs as usize, ch.param_count as usize)
        };

        let reg_count = max_regs.max(param_count).max(call_args.len()).max(1);
        let mut regs = vec![AVal::Const(Value::UNDEFINED); reg_count];
        for (i, &arg) in call_args.iter().take(param_count).enumerate() {
            regs[i] = arg;
        }

        let mut pc = 0usize;
        let mut _handler_depth = 0usize;

        while pc < code_len {
            self.total_steps += 1;
            if self.total_steps > MAX_TOTAL_STEPS {
                return Err("max_specializer_steps");
            }
            let ins: Instr = self.vm.program.chunks[chunk_idx as usize].code[pc];
            pc += 1;

            match ins.op {
                Op::Move => {
                    regs[ins.dst as usize] = regs[ins.a as usize];
                }
                Op::LoadUndefined => {
                    regs[ins.dst as usize] = AVal::Const(Value::UNDEFINED);
                }
                Op::LoadNull => {
                    regs[ins.dst as usize] = AVal::Const(Value::NULL);
                }
                Op::LoadBool => {
                    regs[ins.dst as usize] = AVal::Const(Value::from_bool(ins.flags != 0));
                }
                Op::LoadInt => {
                    regs[ins.dst as usize] = AVal::Const(Value::from_int(ins.get_i32()));
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let aval = match self.vm.program.chunks[chunk_idx as usize]
                        .consts
                        .get(ci)
                        .ok_or("bad_const_idx")?
                    {
                        Constant::Float(f) => AVal::Const(Value::from_f64(*f)),
                        Constant::Str(s) => {
                            let s_owned = s.clone();
                            let sid = self.alloc_str_rooted(&s_owned);
                            AVal::Const(Value::from_str_id(sid))
                        }
                        Constant::Func(cid) => AVal::Const(Value::from_int(*cid as i32)),
                        Constant::RegExp(pat, flags)
                            if !flags.contains('g') && !flags.contains('y') =>
                        {
                            let pat_owned = pat.clone();
                            let flags_owned = flags.clone();
                            let re_oid = self.vm.heap.alloc_regexp(pat_owned, flags_owned);
                            self.vm.objects_ptr = self.vm.heap.objects.as_ptr();
                            self.vm.objects_len = self.vm.heap.objects.len();
                            let ex = self.vm.heap.objects[re_oid as usize].extra as usize;
                            if !self.vm.heap.has_regexp_compiled(ex)
                                && self.vm.heap.populate_regexp_compiled(ex).is_err()
                            {
                                return Err("bad_regexp_const");
                            }
                            self.trace.add_root(Value::from_obj_id(re_oid));
                            AVal::VirtualRegExp(re_oid)
                        }
                        Constant::BigInt(_) | Constant::RegExp(_, _) => {
                            return Err("unsupported_const");
                        }
                    };
                    regs[ins.dst as usize] = aval;
                }
                Op::LoadThis => {
                    regs[ins.dst as usize] = if let Some(t) = frame_this {
                        t
                    } else {
                        let id = match self.entry_this_ir {
                            Some(id) => id,
                            None => {
                                let id = self.push_op(IrOp::LoadThis, ValueType::Unknown)?;
                                self.entry_this_ir = Some(id);
                                id
                            }
                        };
                        AVal::Dyn {
                            id,
                            ty: ValueType::Unknown,
                            sample: Some(Value::from_bits(self.entry_this_bits)),
                        }
                    };
                }
                Op::LoadSuperCtor => match ins.flags {
                    2 => {
                        let coid = closure_oid.ok_or("load_callee_no_oid")?;
                        let v = Value::from_obj_id(coid);
                        self.trace.add_root(v);
                        regs[ins.dst as usize] = AVal::Const(v);
                    }
                    5 => regs[ins.dst as usize] = AVal::Const(Value::EMPTY),
                    9 => {
                        let v = regs[ins.a as usize];
                        if matches!(v, AVal::Const(c) if c == Value::EMPTY) {
                            return Err("tdz_error");
                        }
                        regs[ins.dst as usize] = v;
                    }
                    13 => {
                        let not_empty =
                            !matches!(regs[ins.a as usize], AVal::Const(c) if c == Value::EMPTY);
                        regs[ins.dst as usize] = AVal::Const(Value::from_bool(not_empty));
                    }
                    20 => {
                        let v = regs[ins.a as usize];
                        regs[ins.dst as usize] =
                            if matches!(v, AVal::Const(c) if c == Value::EMPTY) {
                                AVal::Const(Value::UNDEFINED)
                            } else {
                                v
                            };
                    }
                    _ => return Err("unsupported_super_op"),
                },
                Op::RequireObjectCoercible => {
                    self.eval_require_object_coercible(regs[ins.a as usize])?;
                }
                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    let v = self.vm.get_global(atom).ok_or("missing_global")?;
                    if self.vm.global_obj != INVALID_OBJ
                        && self.vm.heap.accessors.contains_key(&(self.vm.global_obj, atom))
                    {
                        return Err("global_accessor");
                    }
                    self.trace.add_guard(PrologueGuard::GlobalEq {
                        atom_id: atom.0,
                        expected_bits: v.bits(),
                    });
                    self.trace.add_root(v);
                    regs[ins.dst as usize] = AVal::Const(v);
                }
                Op::TypeofGlobal => {
                    let atom = Atom(ins.get_u32());
                    let v = self.vm.get_global(atom).ok_or("missing_typeof_global")?;
                    if self.vm.global_obj != INVALID_OBJ
                        && self.vm.heap.accessors.contains_key(&(self.vm.global_obj, atom))
                    {
                        return Err("global_accessor");
                    }
                    self.trace.add_guard(PrologueGuard::GlobalEq {
                        atom_id: atom.0,
                        expected_bits: v.bits(),
                    });
                    self.trace.add_root(v);
                    let ts = typeof_str_of_const_val(self.vm, v).ok_or("typeof_proxy")?;
                    let sid = self.alloc_str_rooted(ts);
                    regs[ins.dst as usize] = AVal::Const(Value::from_str_id(sid));
                }
                Op::GetUpvalue => {
                    let v = self.resolve_upvalue(uv_source, ins.a as usize)?;
                    regs[ins.dst as usize] = v;
                }
                Op::CloseUpvalues => {}
                Op::Typeof => {
                    regs[ins.dst as usize] = self.eval_typeof(regs[ins.a as usize])?;
                }
                Op::GetLength => {
                    regs[ins.dst as usize] = self.eval_get_length(regs[ins.a as usize])?;
                }
                Op::Add => {
                    regs[ins.dst as usize] =
                        self.eval_add(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::Sub => {
                    regs[ins.dst as usize] =
                        self.eval_sub(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::Mul => {
                    regs[ins.dst as usize] =
                        self.eval_mul(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::Div => {
                    regs[ins.dst as usize] =
                        self.eval_const_num_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| {
                            Value::from_f64(a / b)
                        })?;
                }
                Op::Mod => {
                    regs[ins.dst as usize] = self.eval_mod(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::AddIntImm => {
                    let imm = ins.b as i16 as i32;
                    regs[ins.dst as usize] =
                        self.eval_add(regs[ins.a as usize], AVal::Const(Value::from_int(imm)))?;
                }
                Op::Inc => {
                    let cur = regs[ins.dst as usize];
                    regs[ins.dst as usize] = self.eval_add(cur, AVal::Const(Value::from_int(1)))?;
                }
                Op::Dec => {
                    let cur = regs[ins.dst as usize];
                    regs[ins.dst as usize] = self.eval_sub(cur, AVal::Const(Value::from_int(1)))?;
                }
                Op::Neg => {
                    regs[ins.dst as usize] = self.eval_neg(regs[ins.a as usize])?;
                }
                Op::ToNumber => {
                    regs[ins.dst as usize] = self.eval_to_number(regs[ins.a as usize])?;
                }
                Op::BitAnd => {
                    regs[ins.dst as usize] =
                        self.eval_const_i32_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| a & b)?;
                }
                Op::BitOr => {
                    regs[ins.dst as usize] =
                        self.eval_const_i32_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| a | b)?;
                }
                Op::BitXor => {
                    regs[ins.dst as usize] =
                        self.eval_const_i32_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| a ^ b)?;
                }
                Op::Shl => {
                    regs[ins.dst as usize] =
                        self.eval_const_i32_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| {
                            a.wrapping_shl((b as u32) & 0x1F)
                        })?;
                }
                Op::Shr => {
                    regs[ins.dst as usize] =
                        self.eval_const_i32_binop(regs[ins.a as usize], regs[ins.b as usize], |a, b| {
                            a.wrapping_shr((b as u32) & 0x1F)
                        })?;
                }
                Op::Ushr => {
                    if let (AVal::Const(va), AVal::Const(vb)) =
                        (regs[ins.a as usize], regs[ins.b as usize])
                    {
                        if let (Some(fa), Some(fb)) = (va.as_number(), vb.as_number()) {
                            let a = Value::to_i32_from_f64(fa) as u32;
                            let b = (Value::to_i32_from_f64(fb) as u32) & 0x1F;
                            let r = a.wrapping_shr(b);
                            regs[ins.dst as usize] = AVal::Const(if r <= i32::MAX as u32 {
                                Value::from_int(r as i32)
                            } else {
                                Value::from_f64(r as f64)
                            });
                        } else {
                            return Err("non_num_ushr");
                        }
                    } else {
                        return Err("dyn_ushr");
                    }
                }
                Op::BitNot => {
                    if let AVal::Const(va) = regs[ins.a as usize] {
                        if let Some(fa) = va.as_number() {
                            regs[ins.dst as usize] =
                                AVal::Const(Value::from_int(!Value::to_i32_from_f64(fa)));
                        } else {
                            return Err("non_num_bitnot");
                        }
                    } else {
                        return Err("dyn_bitnot");
                    }
                }
                Op::Not => {
                    regs[ins.dst as usize] = self.eval_not(regs[ins.a as usize])?;
                }
                Op::StrictEq => {
                    regs[ins.dst as usize] =
                        self.eval_strict_eq(regs[ins.a as usize], regs[ins.b as usize], false)?;
                }
                Op::StrictNeq => {
                    regs[ins.dst as usize] =
                        self.eval_strict_eq(regs[ins.a as usize], regs[ins.b as usize], true)?;
                }
                Op::Eq => {
                    regs[ins.dst as usize] =
                        self.eval_abstract_eq(regs[ins.a as usize], regs[ins.b as usize], false)?;
                }
                Op::Neq => {
                    regs[ins.dst as usize] =
                        self.eval_abstract_eq(regs[ins.a as usize], regs[ins.b as usize], true)?;
                }
                Op::Lt => {
                    regs[ins.dst as usize] = self.eval_num_cmp(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        NumCmpOp::Lt,
                    )?;
                }
                Op::Lte => {
                    regs[ins.dst as usize] = self.eval_num_cmp(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        NumCmpOp::Lte,
                    )?;
                }
                Op::Gt => {
                    regs[ins.dst as usize] = self.eval_num_cmp(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        NumCmpOp::Gt,
                    )?;
                }
                Op::Gte => {
                    regs[ins.dst as usize] = self.eval_num_cmp(
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                        NumCmpOp::Gte,
                    )?;
                }
                Op::In => {
                    // For `flags == 1` (`for_in_key_alive`), `eval_in` only handles non-Proxy
                    // `VirtualObj`/`VirtualArray`/`PlainObj`/`Array` where `exec_for_in_key_alive`
                    // delegates directly to `exec_in_op` (and bails out for Proxy/primitives).
                    regs[ins.dst as usize] =
                        self.eval_in(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::Instanceof => {
                    regs[ins.dst as usize] =
                        self.eval_instanceof(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::Jump => {
                    pc = ins.get_u32() as usize;
                }
                Op::JumpIfFalse => {
                    if !self.eval_branch_truth(regs[ins.dst as usize])? {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::JumpIfTrue => {
                    if self.eval_branch_truth(regs[ins.dst as usize])? {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::JumpIfNullish => {
                    if self.eval_branch_nullish(regs[ins.dst as usize])? {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::JumpIfNotNullish => {
                    if !self.eval_branch_nullish(regs[ins.dst as usize])? {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::LtJumpFalse => {
                    let c = self.eval_num_cmp(
                        regs[ins.dst as usize],
                        regs[ins.a as usize],
                        NumCmpOp::Lt,
                    )?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::LteJumpFalse => {
                    let c = self.eval_num_cmp(
                        regs[ins.dst as usize],
                        regs[ins.a as usize],
                        NumCmpOp::Lte,
                    )?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::GtJumpFalse => {
                    let c = self.eval_num_cmp(
                        regs[ins.dst as usize],
                        regs[ins.a as usize],
                        NumCmpOp::Gt,
                    )?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::GteJumpFalse => {
                    let c = self.eval_num_cmp(
                        regs[ins.dst as usize],
                        regs[ins.a as usize],
                        NumCmpOp::Gte,
                    )?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::StrictEqJumpFalse => {
                    let c =
                        self.eval_strict_eq(regs[ins.dst as usize], regs[ins.a as usize], false)?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::StrictNeqJumpFalse => {
                    let c =
                        self.eval_strict_eq(regs[ins.dst as usize], regs[ins.a as usize], true)?;
                    if !self.eval_branch_truth(c)? {
                        pc = ins.b as usize;
                    }
                }
                Op::NewObject => {
                    let vid = self.vobjs.len() as u32;
                    self.vobjs.push(VirtualObjState {
                        shape: self.vm.heap.plain_root_shape,
                        slots: Vec::new(),
                    });
                    regs[ins.dst as usize] = AVal::VirtualObj(vid);
                }
                Op::NewObjectLiteral => {
                    let site_idx = ins.a as usize;
                    let val_base = ins.b as usize;
                    let count = ins.flags as usize;
                    if count > MAX_VIRTUAL_PROPS {
                        return Err("too_many_literal_props");
                    }
                    let keys = self.vm.program.chunks[chunk_idx as usize]
                        .obj_sites
                        .get(site_idx)
                        .ok_or("bad_obj_site")?
                        .keys
                        .clone();
                    if keys.len() != count {
                        return Err("obj_site_len_mismatch");
                    }
                    let mut shape = self.vm.heap.plain_root_shape;
                    let mut slots: Vec<AVal> = Vec::with_capacity(count);
                    for (i, &atom) in keys.iter().enumerate() {
                        verify_clean_virtual_key(self.vm.interner.resolve(atom))?;
                        let val = regs[val_base + i];
                        if let Some(existing_slot) = self.vm.heap.shapes.get(shape).lookup(atom) {
                            slots[existing_slot as usize] = val;
                        } else {
                            let (next_shape, slot) = self.vm.heap.shapes.transition_add(shape, atom);
                            shape = next_shape;
                            debug_assert_eq!(slot as usize, slots.len());
                            slots.push(val);
                        }
                    }
                    let vid = self.vobjs.len() as u32;
                    self.vobjs.push(VirtualObjState { shape, slots });
                    regs[ins.dst as usize] = AVal::VirtualObj(vid);
                }
                Op::NewArray => {
                    let base = ins.a as usize;
                    let len = ins.b as usize;
                    if len > MAX_VIRTUAL_ARRAY_LEN {
                        return Err("virtual_array_too_large");
                    }
                    let elems = regs[base..base + len].to_vec();
                    let aid = self.varrs.len() as u32;
                    self.varrs.push(elems);
                    regs[ins.dst as usize] = AVal::VirtualArray(aid);
                }
                Op::ArrayPush => {
                    if let AVal::VirtualArray(aid) = regs[ins.dst as usize] {
                        let arr = &mut self.varrs[aid as usize];
                        if arr.len() >= MAX_VIRTUAL_ARRAY_LEN {
                            return Err("virtual_array_too_large");
                        }
                        arr.push(regs[ins.a as usize]);
                        self.mat_varrs.remove(&aid);
                    } else {
                        return Err("external_array_push");
                    }
                }
                Op::ObjectSpread => {
                    self.eval_object_spread(regs[ins.dst as usize], regs[ins.a as usize])?;
                }
                Op::GetProp => {
                    let atom = self.vm.program.chunks[chunk_idx as usize]
                        .prop_ics
                        .get(ins.b as usize)
                        .ok_or("bad_prop_ic")?
                        .atom;
                    regs[ins.dst as usize] = self.eval_get_prop(regs[ins.a as usize], atom)?;
                }
                Op::SetProp => {
                    let atom = self.vm.program.chunks[chunk_idx as usize]
                        .prop_ics
                        .get(ins.b as usize)
                        .ok_or("bad_prop_ic")?
                        .atom;
                    self.eval_set_prop(regs[ins.dst as usize], atom, regs[ins.a as usize], true)?;
                }
                Op::DefineProp => {
                    let atom = self.vm.program.chunks[chunk_idx as usize]
                        .prop_ics
                        .get(ins.b as usize)
                        .ok_or("bad_prop_ic")?
                        .atom;
                    self.eval_set_prop(regs[ins.dst as usize], atom, regs[ins.a as usize], false)?;
                }
                Op::GetElem => {
                    regs[ins.dst as usize] =
                        self.eval_get_elem(regs[ins.a as usize], regs[ins.b as usize])?;
                }
                Op::SetElem => {
                    self.eval_set_elem(
                        regs[ins.dst as usize],
                        regs[ins.a as usize],
                        regs[ins.b as usize],
                    )?;
                }
                Op::ForInKeys => {
                    regs[ins.dst as usize] = self.eval_for_in_keys(regs[ins.a as usize])?;
                }
                Op::IterInit => {
                    if ins.flags != 0 {
                        return Err("async_iter_unsupported");
                    }
                    regs[ins.dst as usize] = self.eval_iter_init(regs[ins.a as usize])?;
                }
                Op::IterNext => {
                    if ins.flags != 0 {
                        return Err("async_iter_unsupported");
                    }
                    let (val, done) = self.eval_iter_next(regs[ins.a as usize])?;
                    regs[ins.dst as usize] = val;
                    regs[ins.b as usize] = AVal::Const(Value::from_bool(done));
                }
                Op::IterClose => {
                    match regs[ins.a as usize] {
                        AVal::VirtualIter(_) => {}
                        _ => {
                            if !matches!(regs[ins.b as usize], AVal::Const(v) if v == Value::TRUE) {
                                return Err("non_virtual_iter_close");
                            }
                        }
                    }
                }
                Op::CreateClosure => {
                    let target_chunk = ins.get_u32();
                    let uv_descs = self
                        .vm
                        .program
                        .chunks
                        .get(target_chunk as usize)
                        .ok_or("bad_closure_chunk")?
                        .upvalues
                        .clone();
                    let mut captured = Vec::with_capacity(uv_descs.len());
                    for desc in uv_descs {
                        if desc.is_local {
                            captured.push(regs[desc.index as usize]);
                        } else {
                            captured.push(self.resolve_upvalue(uv_source, desc.index as usize)?);
                        }
                    }
                    let vcid = self.vclosures.len() as u32;
                    self.vclosures.push(VirtualClosureState {
                        chunk_idx: target_chunk,
                        upvalues: captured,
                    });
                    regs[ins.dst as usize] = AVal::VirtualClosure(vcid);
                }
                Op::Call => {
                    let callee = regs[ins.a as usize];
                    let argc = ins.flags as usize;
                    let arg_base = ins.b as usize;
                    let args_slice = regs[arg_base..arg_base + argc].to_vec();
                    regs[ins.dst as usize] = self.eval_call(
                        callee,
                        AVal::Const(Value::UNDEFINED),
                        &args_slice,
                        frame_depth,
                    )?;
                }
                Op::CallThis => {
                    let callee = regs[ins.a as usize];
                    let argc = ins.flags as usize;
                    let this_arg = regs[ins.b as usize];
                    let arg_base = ins.b as usize + 1;
                    let args_slice = regs[arg_base..arg_base + argc].to_vec();
                    regs[ins.dst as usize] =
                        self.eval_call(callee, this_arg, &args_slice, frame_depth)?;
                }
                Op::ConcatStr => {
                    let start = ins.a as usize;
                    let count = ins.b as usize;
                    let all_const = (0..count).all(|i| matches!(regs[start + i], AVal::Const(_)));
                    if all_const {
                        let mut buf = String::new();
                        for i in 0..count {
                            let AVal::Const(v) = regs[start + i] else {
                                unreachable!();
                            };
                            append_const_to_string(self.vm, v, &mut buf)?;
                        }
                        let sid = self.alloc_str_rooted(&buf);
                        regs[ins.dst as usize] = AVal::Const(Value::from_str_id(sid));
                    } else {
                        for i in 0..count {
                            self.verify_pure_str_part(regs[start + i])?;
                        }
                        regs[ins.dst as usize] = AVal::VirtualConcat;
                    }
                }
                Op::PushHandler => {
                    _handler_depth += 1;
                }
                Op::PopHandler => {
                    _handler_depth = _handler_depth.saturating_sub(1);
                }
                Op::Throw => {
                    return Err("throw_on_hot_path");
                }
                Op::Return => {
                    return Ok(regs[ins.a as usize]);
                }
                Op::ReturnUndefined => {
                    return Ok(AVal::Const(Value::UNDEFINED));
                }
                _ => return Err("unsupported_opcode"),
            }
        }

        Ok(AVal::Const(Value::UNDEFINED))
    }

    // ------------------------------------------------------------------------
    // Op Evaluators
    // ------------------------------------------------------------------------

    fn eval_require_object_coercible(&mut self, val: AVal) -> Result<(), &'static str> {
        match val {
            AVal::Const(v) => {
                if v.is_nullish() {
                    Err("nullish_object_coercible")
                } else {
                    Ok(())
                }
            }
            AVal::VirtualObj(_)
            | AVal::VirtualArray(_)
            | AVal::VirtualEntries(_)
            | AVal::VirtualKeys(_)
            | AVal::VirtualClosure(_)
            | AVal::VirtualRegExp(_)
            | AVal::VirtualConcat
            | AVal::TypeofOf { .. }
            | AVal::StrLenOf { .. }
            | AVal::GuardCond { .. } => Ok(()),
            AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                ValueType::Null | ValueType::Undefined => Err("nullish_object_coercible"),
                ValueType::PlainObj(_)
                | ValueType::Array
                | ValueType::AnyObj
                | ValueType::Str
                | ValueType::Number
                | ValueType::Int
                | ValueType::Bool
                | ValueType::Closure(_) => Ok(()),
                ValueType::JsonPrim => {
                    let s = sample.ok_or("no_sample_coercible")?;
                    if s.is_nullish() {
                        return Err("nullish_object_coercible");
                    }
                    self.push_op(
                        IrOp::GuardEqBits {
                            val: id,
                            expected_bits: Value::NULL.bits(),
                            negate: true,
                        },
                        ValueType::Unknown,
                    )?;
                    Ok(())
                }
                ValueType::Unknown => {
                    let s = sample.ok_or("no_sample_coercible")?;
                    if s.is_nullish() {
                        return Err("nullish_object_coercible");
                    }
                    self.push_op(
                        IrOp::GuardEqBits {
                            val: id,
                            expected_bits: Value::NULL.bits(),
                            negate: true,
                        },
                        ValueType::Unknown,
                    )?;
                    self.push_op(
                        IrOp::GuardEqBits {
                            val: id,
                            expected_bits: Value::UNDEFINED.bits(),
                            negate: true,
                        },
                        ValueType::Unknown,
                    )?;
                    Ok(())
                }
            },
            AVal::VirtualIter(_) => Err("iter_not_coercible"),
        }
    }

    fn eval_typeof(&mut self, val: AVal) -> Result<AVal, &'static str> {
        let folded: Option<&'static str> = match val {
            AVal::Const(v) => Some(typeof_str_of_const_val(self.vm, v).ok_or("typeof_proxy")?),
            AVal::VirtualObj(_)
            | AVal::VirtualArray(_)
            | AVal::VirtualEntries(_)
            | AVal::VirtualKeys(_)
            | AVal::VirtualRegExp(_) => Some("object"),
            AVal::VirtualClosure(_) => Some("function"),
            AVal::TypeofOf { .. } | AVal::VirtualConcat => Some("string"),
            AVal::StrLenOf { .. } => Some("number"),
            AVal::GuardCond { .. } => Some("boolean"),
            AVal::Dyn { id, ty, sample } => {
                let rty = self.refined_ty(id, ty);
                match rty {
                    ValueType::Null | ValueType::PlainObj(_) | ValueType::Array => Some("object"),
                    ValueType::Undefined => Some("undefined"),
                    ValueType::Bool => Some("boolean"),
                    ValueType::Int | ValueType::Number => Some("number"),
                    ValueType::Str => Some("string"),
                    ValueType::Closure(_) => Some("function"),
                    ValueType::Unknown | ValueType::JsonPrim | ValueType::AnyObj => {
                        return Ok(AVal::TypeofOf {
                            src_id: id,
                            src_ty: rty,
                            src_sample: sample,
                        });
                    }
                }
            }
            AVal::VirtualIter(_) => return Err("typeof_iter"),
        };
        let s = folded.unwrap();
        let sid = self.alloc_str_rooted(s);
        Ok(AVal::Const(Value::from_str_id(sid)))
    }

    fn eval_get_length(&mut self, val: AVal) -> Result<AVal, &'static str> {
        match val {
            AVal::Const(v) => {
                if let Some(sid) = v.as_str_id() {
                    let len = str_utf16_len(self.vm, sid);
                    Ok(AVal::Const(Value::from_int(len as i32)))
                } else {
                    Err("const_length_non_str")
                }
            }
            AVal::VirtualEntries(eid) => Ok(AVal::Const(Value::from_int(
                self.ventries[eid as usize].len() as i32,
            ))),
            AVal::VirtualKeys(kid) => Ok(AVal::Const(Value::from_int(
                self.vkeys[kid as usize].len() as i32,
            ))),
            AVal::VirtualArray(aid) => Ok(AVal::Const(Value::from_int(
                self.varrs[aid as usize].len() as i32,
            ))),
            AVal::Dyn { id, ty, sample } => {
                let rty = self.refined_ty(id, ty);
                match rty {
                    ValueType::Str => Ok(AVal::StrLenOf {
                        str_id: id,
                        str_sample: sample,
                    }),
                    ValueType::Array => {
                        let len_sample = sample.and_then(|s| s.as_obj_id()).and_then(|oid| {
                            let obj = self.vm.heap.objects.get(oid as usize)?;
                            if obj.kind == ObjKind::Array {
                                Some(self.vm.heap.array_len_value(obj.extra as usize))
                            } else {
                                None
                            }
                        });
                        let len_id = self.push_op(IrOp::GetLength { val: id }, ValueType::Int)?;
                        self.refined_types.insert(len_id, ValueType::Int);
                        Ok(AVal::Dyn {
                            id: len_id,
                            ty: ValueType::Int,
                            sample: len_sample,
                        })
                    }
                    ValueType::Unknown | ValueType::JsonPrim | ValueType::AnyObj => {
                        let s = sample.ok_or("get_length_no_sample")?;
                        if s.is_str() {
                            self.emit_guard_type(id, ValueType::Str)?;
                            Ok(AVal::StrLenOf {
                                str_id: id,
                                str_sample: sample,
                            })
                        } else if verify_sample_dense_array(self.vm, s).is_ok() {
                            self.emit_guard_type(id, ValueType::Array)?;
                            let oid = s.as_obj_id().unwrap();
                            let len_sample = Some(
                                self.vm
                                    .heap
                                    .array_len_value(self.vm.heap.objects[oid as usize].extra as usize),
                            );
                            let len_id =
                                self.push_op(IrOp::GetLength { val: id }, ValueType::Int)?;
                            self.refined_types.insert(len_id, ValueType::Int);
                            Ok(AVal::Dyn {
                                id: len_id,
                                ty: ValueType::Int,
                                sample: len_sample,
                            })
                        } else {
                            Err("get_length_unsupported_type")
                        }
                    }
                    _ => Err("get_length_unsupported_type"),
                }
            }
            _ => Err("get_length_unsupported"),
        }
    }

    fn verify_pure_str_part(&mut self, part: AVal) -> Result<(), &'static str> {
        match part {
            AVal::VirtualConcat | AVal::TypeofOf { .. } | AVal::StrLenOf { .. } => Ok(()),
            AVal::Const(v) => {
                if v.is_str() || v.is_number() || v.is_bool() || v.is_null() || v.is_undefined() {
                    Ok(())
                } else {
                    Err("non_prim_concat_part")
                }
            }
            AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                ValueType::Str
                | ValueType::Int
                | ValueType::Number
                | ValueType::Bool
                | ValueType::Null
                | ValueType::Undefined => Ok(()),
                ValueType::Unknown | ValueType::JsonPrim => {
                    let s = sample.ok_or("dyn_concat_no_sample")?;
                    if s.is_str() {
                        self.emit_guard_type(id, ValueType::Str)?;
                        Ok(())
                    } else if s.is_number() {
                        self.emit_guard_type(id, ValueType::Number)?;
                        Ok(())
                    } else if s.is_bool() {
                        self.emit_guard_type(id, ValueType::Bool)?;
                        Ok(())
                    } else if s.is_null() {
                        self.emit_guard_type(id, ValueType::Null)?;
                        Ok(())
                    } else if s.is_undefined() {
                        self.emit_guard_type(id, ValueType::Undefined)?;
                        Ok(())
                    } else {
                        Err("dyn_concat_non_prim")
                    }
                }
                _ => Err("dyn_concat_non_prim"),
            },
            _ => Err("unsupported_concat_part"),
        }
    }

    fn eval_add(&mut self, lhs: AVal, rhs: AVal) -> Result<AVal, &'static str> {
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            if a.is_int() && b.is_int() {
                let ai = a.as_int_unchecked();
                let bi = b.as_int_unchecked();
                let v = match ai.checked_add(bi) {
                    Some(s) => Value::from_int(s),
                    None => Value::from_f64((ai as f64) + (bi as f64)),
                };
                return Ok(AVal::Const(v));
            }
            if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
                return Ok(AVal::Const(Value::from_f64(fa + fb)));
            }
            if a.is_str() || b.is_str() {
                let mut buf = String::new();
                append_const_to_string(self.vm, a, &mut buf)?;
                append_const_to_string(self.vm, b, &mut buf)?;
                let sid = self.alloc_str_rooted(&buf);
                return Ok(AVal::Const(Value::from_str_id(sid)));
            }
            return Err("unsupported_const_add");
        }
        // Pure string concatenation with at least one known string/VirtualConcat side (e.g.
        // `context + "." + k` in Convex `convexToJsonInternal`): keep virtual so DCE eliminates
        // all allocations when only passed as an unused error-context argument!
        let lhs_is_str = matches!(lhs, AVal::VirtualConcat | AVal::TypeofOf { .. })
            || matches!(lhs, AVal::Const(v) if v.is_str())
            || matches!(lhs, AVal::Dyn { id, ty, .. } if self.refined_ty(id, ty) == ValueType::Str);
        let rhs_is_str = matches!(rhs, AVal::VirtualConcat | AVal::TypeofOf { .. })
            || matches!(rhs, AVal::Const(v) if v.is_str())
            || matches!(rhs, AVal::Dyn { id, ty, .. } if self.refined_ty(id, ty) == ValueType::Str);
        if lhs_is_str || rhs_is_str {
            self.verify_pure_str_part(lhs)?;
            self.verify_pure_str_part(rhs)?;
            return Ok(AVal::VirtualConcat);
        }
        let (lid, ls) = self.ensure_num_ir(lhs)?;
        let (rid, rs) = self.ensure_num_ir(rhs)?;
        let out_id = self.push_op(IrOp::AddNum { lhs: lid, rhs: rid }, ValueType::Number)?;
        self.refined_types.insert(out_id, ValueType::Number);
        let sample = match (ls, rs) {
            (Some(a), Some(b)) => Some(Value::from_number(a + b)),
            _ => None,
        };
        Ok(AVal::Dyn {
            id: out_id,
            ty: ValueType::Number,
            sample,
        })
    }

    fn eval_sub(&mut self, lhs: AVal, rhs: AVal) -> Result<AVal, &'static str> {
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            if a.is_int() && b.is_int() {
                let ai = a.as_int_unchecked();
                let bi = b.as_int_unchecked();
                let v = match ai.checked_sub(bi) {
                    Some(d) => Value::from_int(d),
                    None => Value::from_f64((ai as f64) - (bi as f64)),
                };
                return Ok(AVal::Const(v));
            }
            if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
                return Ok(AVal::Const(Value::from_f64(fa - fb)));
            }
            return Err("unsupported_const_sub");
        }
        let (lid, ls) = self.ensure_num_ir(lhs)?;
        let (rid, rs) = self.ensure_num_ir(rhs)?;
        let out_id = self.push_op(IrOp::SubNum { lhs: lid, rhs: rid }, ValueType::Number)?;
        self.refined_types.insert(out_id, ValueType::Number);
        let sample = match (ls, rs) {
            (Some(a), Some(b)) => Some(Value::from_number(a - b)),
            _ => None,
        };
        Ok(AVal::Dyn {
            id: out_id,
            ty: ValueType::Number,
            sample,
        })
    }

    fn eval_mul(&mut self, lhs: AVal, rhs: AVal) -> Result<AVal, &'static str> {
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            if a.is_int() && b.is_int() {
                let ai = a.as_int_unchecked();
                let bi = b.as_int_unchecked();
                let v = if !(ai == 0 && bi < 0) && !(bi == 0 && ai < 0) {
                    match ai.checked_mul(bi) {
                        Some(p) => Value::from_int(p),
                        None => Value::from_f64((ai as f64) * (bi as f64)),
                    }
                } else {
                    Value::from_f64((ai as f64) * (bi as f64))
                };
                return Ok(AVal::Const(v));
            }
            if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
                return Ok(AVal::Const(Value::from_f64(fa * fb)));
            }
            return Err("unsupported_const_mul");
        }
        let (lid, ls) = self.ensure_num_ir(lhs)?;
        let (rid, rs) = self.ensure_num_ir(rhs)?;
        let out_id = self.push_op(IrOp::MulNum { lhs: lid, rhs: rid }, ValueType::Number)?;
        self.refined_types.insert(out_id, ValueType::Number);
        let sample = match (ls, rs) {
            (Some(a), Some(b)) => Some(Value::from_number(a * b)),
            _ => None,
        };
        Ok(AVal::Dyn {
            id: out_id,
            ty: ValueType::Number,
            sample,
        })
    }

    fn eval_mod(&self, lhs: AVal, rhs: AVal) -> Result<AVal, &'static str> {
        let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) else {
            return Err("dyn_mod");
        };
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            let v = if bi != 0 && !(ai == i32::MIN && bi == -1) && !(ai < 0 && ai % bi == 0) {
                Value::from_int(ai % bi)
            } else {
                Value::from_f64((ai as f64) % (bi as f64))
            };
            return Ok(AVal::Const(v));
        }
        if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
            return Ok(AVal::Const(Value::from_f64(fa % fb)));
        }
        Err("non_num_mod")
    }

    fn eval_neg(&self, v: AVal) -> Result<AVal, &'static str> {
        let AVal::Const(c) = v else {
            return Err("dyn_neg");
        };
        if c.is_int() {
            let i = c.as_int_unchecked();
            return Ok(AVal::Const(if i == 0 {
                Value::from_f64(-0.0)
            } else if let Some(n) = i.checked_neg() {
                Value::from_int(n)
            } else {
                Value::from_f64(-(i as f64))
            }));
        }
        if let Some(f) = c.as_f64() {
            return Ok(AVal::Const(Value::from_f64(-f)));
        }
        Err("non_num_neg")
    }

    fn eval_to_number(&self, v: AVal) -> Result<AVal, &'static str> {
        match v {
            AVal::Const(c) if c.is_number() => Ok(AVal::Const(c)),
            AVal::Const(c) if c.is_bool() || c.is_null() || c.is_undefined() => {
                Ok(AVal::Const(Value::from_number(self.vm.to_number(c))))
            }
            AVal::StrLenOf { .. } => Ok(v),
            AVal::Dyn { id, ty, sample } => {
                let rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Int | ValueType::Number) {
                    Ok(AVal::Dyn {
                        id,
                        ty: rty,
                        sample,
                    })
                } else {
                    Err("dyn_to_number")
                }
            }
            _ => Err("unsupported_to_number"),
        }
    }

    fn eval_const_num_binop(
        &self,
        lhs: AVal,
        rhs: AVal,
        f: impl FnOnce(f64, f64) -> Value,
    ) -> Result<AVal, &'static str> {
        let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) else {
            return Err("dyn_num_binop");
        };
        let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) else {
            return Err("non_num_binop");
        };
        Ok(AVal::Const(f(fa, fb)))
    }

    fn eval_const_i32_binop(
        &self,
        lhs: AVal,
        rhs: AVal,
        f: impl FnOnce(i32, i32) -> i32,
    ) -> Result<AVal, &'static str> {
        let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) else {
            return Err("dyn_bitop");
        };
        let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) else {
            return Err("non_num_bitop");
        };
        let ia = Value::to_i32_from_f64(fa);
        let ib = Value::to_i32_from_f64(fb);
        Ok(AVal::Const(Value::from_int(f(ia, ib))))
    }

    fn ensure_num_ir(&mut self, v: AVal) -> Result<(IrId, Option<f64>), &'static str> {
        match v {
            AVal::Const(c) => {
                let f = c.as_number().ok_or("const_not_number")?;
                let id = self.emit_const(c)?;
                Ok((id, Some(f)))
            }
            AVal::StrLenOf { str_id, str_sample } => {
                let id = self.push_op(IrOp::GetLength { val: str_id }, ValueType::Int)?;
                self.refined_types.insert(id, ValueType::Int);
                let len_f = str_sample
                    .and_then(|s| s.as_str_id())
                    .map(|sid| str_utf16_len(self.vm, sid) as f64);
                Ok((id, len_f))
            }
            AVal::Dyn { id, ty, sample } => {
                let rty = self.refined_ty(id, ty);
                match rty {
                    ValueType::Int | ValueType::Number => {
                        Ok((id, sample.and_then(|s| s.as_number())))
                    }
                    ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("dyn_num_no_sample")?;
                        let f = s.as_number().ok_or("dyn_sample_not_number")?;
                        self.emit_guard_type(id, ValueType::Number)?;
                        Ok((id, Some(f)))
                    }
                    _ => Err("dyn_not_number"),
                }
            }
            _ => Err("val_not_number"),
        }
    }

    fn eval_not(&mut self, val: AVal) -> Result<AVal, &'static str> {
        match val {
            AVal::Const(v) => Ok(AVal::Const(Value::from_bool(!self.vm.is_truthy(v)))),
            AVal::GuardCond { pred, sample_truth } => Ok(AVal::GuardCond {
                pred: pred.negated(),
                sample_truth: !sample_truth,
            }),
            AVal::VirtualObj(_)
            | AVal::VirtualArray(_)
            | AVal::VirtualEntries(_)
            | AVal::VirtualKeys(_)
            | AVal::VirtualClosure(_)
            | AVal::VirtualRegExp(_) => Ok(AVal::Const(Value::FALSE)),
            AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                ValueType::Null | ValueType::Undefined => Ok(AVal::Const(Value::TRUE)),
                ValueType::PlainObj(_)
                | ValueType::Array
                | ValueType::AnyObj
                | ValueType::Closure(_) => Ok(AVal::Const(Value::FALSE)),
                ValueType::Bool => {
                    let s = sample.ok_or("not_bool_no_sample")?;
                    let b = s.as_bool().ok_or("not_bool_bad_sample")?;
                    Ok(AVal::GuardCond {
                        pred: GuardPred::EqBits {
                            val: id,
                            expected_bits: Value::FALSE.bits(),
                            can_negate: true,
                            negate: false,
                        },
                        sample_truth: !b,
                    })
                }
                _ => {
                    let t = self.eval_branch_truth(val)?;
                    Ok(AVal::Const(Value::from_bool(!t)))
                }
            },
            _ => Err("unsupported_not"),
        }
    }

    fn eval_strict_eq(
        &mut self,
        lhs: AVal,
        rhs: AVal,
        negate: bool,
    ) -> Result<AVal, &'static str> {
        let mk_bool = |eq: bool| AVal::Const(Value::from_bool(if negate { !eq } else { eq }));

        // 1. Both Const
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            return Ok(mk_bool(self.vm.strict_eq(a, b)));
        }

        // 2. TypeofOf vs Const(Str)
        if let (
            AVal::TypeofOf {
                src_id,
                src_ty,
                src_sample,
            },
            AVal::Const(c),
        )
        | (
            AVal::Const(c),
            AVal::TypeofOf {
                src_id,
                src_ty,
                src_sample,
            },
        ) = (lhs, rhs)
        {
            let Some(sid) = c.as_str_id() else {
                return Ok(mk_bool(false));
            };
            let expected_str = self.vm.heap.str_ref(sid);
            let expected_kind = TypeofKind::from_str(expected_str);
            let rty = self.refined_ty(src_id, src_ty);
            if let Some(known_ts) = typeof_str_of_value_type(rty) {
                return Ok(mk_bool(known_ts == expected_str));
            }
            let sample = src_sample.ok_or("typeof_cmp_no_sample")?;
            let actual_ts = typeof_str_of_const_val(self.vm, sample).ok_or("typeof_proxy")?;
            let eq = actual_ts == expected_str;
            return Ok(AVal::GuardCond {
                pred: GuardPred::TypeofEq {
                    val: src_id,
                    expected: expected_kind,
                    sample,
                    negate,
                },
                sample_truth: if negate { !eq } else { eq },
            });
        }

        // 3. StrLenOf vs Const(number)
        if let (AVal::StrLenOf { str_id, str_sample }, AVal::Const(c))
        | (AVal::Const(c), AVal::StrLenOf { str_id, str_sample }) = (lhs, rhs)
        {
            let Some(f) = c.as_number() else {
                return Ok(mk_bool(false));
            };
            let Some(bound) = exact_i32_from_f64(f) else {
                return Ok(mk_bool(false));
            };
            let sample_len = str_sample
                .and_then(|s| s.as_str_id())
                .map(|sid| str_utf16_len(self.vm, sid) as i32)
                .ok_or("strlen_cmp_no_sample")?;
            let op = if negate { NumCmpOp::Neq } else { NumCmpOp::Eq };
            let truth = eval_i32_cmp(sample_len, op, bound);
            return Ok(AVal::GuardCond {
                pred: GuardPred::StrLenCmp {
                    val: str_id,
                    op,
                    bound,
                },
                sample_truth: truth,
            });
        }

        // 4. Virtual identity checks
        match (lhs, rhs) {
            (AVal::VirtualObj(a), AVal::VirtualObj(b)) => return Ok(mk_bool(a == b)),
            (AVal::VirtualArray(a), AVal::VirtualArray(b)) => return Ok(mk_bool(a == b)),
            (AVal::VirtualEntries(a), AVal::VirtualEntries(b)) => return Ok(mk_bool(a == b)),
            (AVal::VirtualKeys(a), AVal::VirtualKeys(b)) => return Ok(mk_bool(a == b)),
            (AVal::VirtualClosure(a), AVal::VirtualClosure(b)) => return Ok(mk_bool(a == b)),
            (
                AVal::VirtualObj(_)
                | AVal::VirtualArray(_)
                | AVal::VirtualEntries(_)
                | AVal::VirtualKeys(_)
                | AVal::VirtualClosure(_),
                _,
            )
            | (
                _,
                AVal::VirtualObj(_)
                | AVal::VirtualArray(_)
                | AVal::VirtualEntries(_)
                | AVal::VirtualKeys(_)
                | AVal::VirtualClosure(_),
            ) => return Ok(mk_bool(false)),
            _ => {}
        }

        // 5. Dyn vs Const
        if let (AVal::Dyn { id, ty, sample }, AVal::Const(c))
        | (AVal::Const(c), AVal::Dyn { id, ty, sample }) = (lhs, rhs)
        {
            let rty = self.refined_ty(id, ty);
            if c.is_null() {
                return match rty {
                    ValueType::Null => Ok(mk_bool(true)),
                    ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("null_cmp_no_sample")?;
                        let eq = s.is_null();
                        Ok(AVal::GuardCond {
                            pred: GuardPred::EqBits {
                                val: id,
                                expected_bits: Value::NULL.bits(),
                                can_negate: true,
                                negate,
                            },
                            sample_truth: if negate { !eq } else { eq },
                        })
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
            if c.is_undefined() {
                return match rty {
                    ValueType::Undefined => Ok(mk_bool(true)),
                    ValueType::Unknown => {
                        let s = sample.ok_or("undef_cmp_no_sample")?;
                        let eq = s.is_undefined();
                        Ok(AVal::GuardCond {
                            pred: GuardPred::EqBits {
                                val: id,
                                expected_bits: Value::UNDEFINED.bits(),
                                can_negate: true,
                                negate,
                            },
                            sample_truth: if negate { !eq } else { eq },
                        })
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
            if c.is_bool() {
                return match rty {
                    ValueType::Bool | ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("bool_cmp_no_sample")?;
                        let eq = s.bits() == c.bits();
                        Ok(AVal::GuardCond {
                            pred: GuardPred::EqBits {
                                val: id,
                                expected_bits: c.bits(),
                                can_negate: true,
                                negate,
                            },
                            sample_truth: if negate { !eq } else { eq },
                        })
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
            if let Some(cf) = c.as_number() {
                if cf.is_nan() {
                    return Ok(mk_bool(false));
                }
                return match rty {
                    ValueType::Int
                    | ValueType::Number
                    | ValueType::Unknown
                    | ValueType::JsonPrim => {
                        let s = sample.ok_or("num_eq_no_sample")?;
                        if let Some(sf) = s.as_number() {
                            if sf.is_nan() {
                                return Err("nan_sample_eq");
                            }
                            let eq = sf == cf;
                            let cid = self.emit_const(c)?;
                            let op = if negate { NumCmpOp::Neq } else { NumCmpOp::Eq };
                            Ok(AVal::GuardCond {
                                pred: GuardPred::NumCmp {
                                    lhs: id,
                                    rhs: cid,
                                    op,
                                },
                                sample_truth: if negate { !eq } else { eq },
                            })
                        } else if !rty_may_be_number(rty) {
                            Ok(mk_bool(false))
                        } else {
                            // Sample is non-numeric (e.g. Str compared to 0): guard sample's type.
                            self.guard_by_sample_type(id, s)?;
                            Ok(mk_bool(false))
                        }
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
            if c.is_str() {
                return match rty {
                    ValueType::Str | ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("str_eq_no_sample")?;
                        if !s.is_str() {
                            self.guard_by_sample_type(id, s)?;
                            return Ok(mk_bool(false));
                        }
                        let eq = self.vm.strict_eq(s, c);
                        Ok(AVal::GuardCond {
                            pred: GuardPred::EqBits {
                                val: id,
                                expected_bits: c.bits(),
                                // String bit-inequality is unsafe for uninterned strings.
                                can_negate: false,
                                negate,
                            },
                            sample_truth: if negate { !eq } else { eq },
                        })
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
            if c.is_obj() {
                return match rty {
                    ValueType::Unknown
                    | ValueType::AnyObj
                    | ValueType::PlainObj(_)
                    | ValueType::Array
                    | ValueType::Closure(_) => {
                        let s = sample.ok_or("obj_eq_no_sample")?;
                        let eq = s.bits() == c.bits();
                        Ok(AVal::GuardCond {
                            pred: GuardPred::EqBits {
                                val: id,
                                expected_bits: c.bits(),
                                can_negate: true,
                                negate,
                            },
                            sample_truth: if negate { !eq } else { eq },
                        })
                    }
                    _ => Ok(mk_bool(false)),
                };
            }
        }

        // 6. Both Dyn
        if let (
            AVal::Dyn {
                id: id1,
                ty: ty1,
                sample: s1,
            },
            AVal::Dyn {
                id: id2,
                ty: ty2,
                sample: s2,
            },
        ) = (lhs, rhs)
        {
            let r1 = self.refined_ty(id1, ty1);
            let r2 = self.refined_ty(id2, ty2);
            if id1 == id2 && !matches!(r1, ValueType::Number | ValueType::Unknown | ValueType::JsonPrim)
            {
                return Ok(mk_bool(true));
            }
            if types_disjoint(r1, r2) {
                return Ok(mk_bool(false));
            }
            if matches!(r1, ValueType::Int | ValueType::Number)
                && matches!(r2, ValueType::Int | ValueType::Number)
            {
                let (Some(f1), Some(f2)) = (
                    s1.and_then(|v| v.as_number()),
                    s2.and_then(|v| v.as_number()),
                ) else {
                    return Err("dyn_num_eq_no_sample");
                };
                if f1.is_nan() || f2.is_nan() {
                    return Err("nan_sample_eq");
                }
                let eq = f1 == f2;
                let op = if negate { NumCmpOp::Neq } else { NumCmpOp::Eq };
                return Ok(AVal::GuardCond {
                    pred: GuardPred::NumCmp {
                        lhs: id1,
                        rhs: id2,
                        op,
                    },
                    sample_truth: if negate { !eq } else { eq },
                });
            }
        }

        Err("unsupported_strict_eq")
    }

    fn eval_abstract_eq(
        &mut self,
        lhs: AVal,
        rhs: AVal,
        negate: bool,
    ) -> Result<AVal, &'static str> {
        let mk_bool = |eq: bool| AVal::Const(Value::from_bool(if negate { !eq } else { eq }));
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            if !a.is_obj() && !b.is_obj() {
                return Ok(mk_bool(self.vm.abstract_eq(a, b)));
            }
            if a.is_obj() && b.is_obj() {
                return Ok(mk_bool(a.bits() == b.bits()));
            }
            if a.is_nullish() || b.is_nullish() {
                return Ok(mk_bool(false));
            }
            return Err("abstract_eq_obj_prim");
        }
        // Handle `x == null` / `x == undefined` cleanly
        if let (other, AVal::Const(c)) | (AVal::Const(c), other) = (lhs, rhs) {
            if c.is_nullish() {
                return match other {
                    AVal::VirtualObj(_)
                    | AVal::VirtualArray(_)
                    | AVal::VirtualEntries(_)
                    | AVal::VirtualKeys(_)
                    | AVal::VirtualClosure(_)
                    | AVal::TypeofOf { .. }
                    | AVal::StrLenOf { .. }
                    | AVal::GuardCond { .. } => Ok(mk_bool(false)),
                    AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                        ValueType::Null | ValueType::Undefined => Ok(mk_bool(true)),
                        ValueType::Bool
                        | ValueType::Int
                        | ValueType::Number
                        | ValueType::Str
                        | ValueType::PlainObj(_)
                        | ValueType::Array
                        | ValueType::AnyObj
                        | ValueType::Closure(_) => Ok(mk_bool(false)),
                        ValueType::JsonPrim => {
                            // JsonPrim excludes Undefined, so `x == null` <=> `x === null`!
                            let s = sample.ok_or("nullish_eq_no_sample")?;
                            let eq = s.is_null();
                            Ok(AVal::GuardCond {
                                pred: GuardPred::EqBits {
                                    val: id,
                                    expected_bits: Value::NULL.bits(),
                                    can_negate: true,
                                    negate,
                                },
                                sample_truth: if negate { !eq } else { eq },
                            })
                        }
                        ValueType::Unknown => {
                            let is_nullish = self.eval_branch_nullish(other)?;
                            Ok(mk_bool(is_nullish))
                        }
                    },
                    _ => Err("unsupported_abstract_eq"),
                };
            }
        }
        // Delegate same-type comparisons (e.g. TypeofOf == "string") to strict_eq
        if matches!(lhs, AVal::TypeofOf { .. }) || matches!(rhs, AVal::TypeofOf { .. }) {
            return self.eval_strict_eq(lhs, rhs, negate);
        }
        Err("unsupported_abstract_eq")
    }

    fn eval_num_cmp(
        &mut self,
        lhs: AVal,
        rhs: AVal,
        op: NumCmpOp,
    ) -> Result<AVal, &'static str> {
        // 1. Both Const
        if let (AVal::Const(a), AVal::Const(b)) = (lhs, rhs) {
            if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
                return Ok(AVal::Const(Value::from_bool(eval_f64_cmp(fa, op, fb))));
            }
            if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
                let ord = self
                    .vm
                    .heap
                    .str_ref(sa)
                    .encode_utf16()
                    .cmp(self.vm.heap.str_ref(sb).encode_utf16());
                let ok = match op {
                    NumCmpOp::Lt => ord.is_lt(),
                    NumCmpOp::Lte => ord.is_le(),
                    NumCmpOp::Gt => ord.is_gt(),
                    NumCmpOp::Gte => ord.is_ge(),
                    NumCmpOp::Eq => ord.is_eq(),
                    NumCmpOp::Neq => ord.is_ne(),
                };
                return Ok(AVal::Const(Value::from_bool(ok)));
            }
            return Err("const_cmp_unsupported");
        }

        // 2. StrLenOf vs Const(int)
        if let (AVal::StrLenOf { str_id, str_sample }, AVal::Const(c)) = (lhs, rhs) {
            if let Some(bound) = c.as_number().and_then(exact_i32_from_f64) {
                let sample_len = str_sample
                    .and_then(|s| s.as_str_id())
                    .map(|sid| str_utf16_len(self.vm, sid) as i32)
                    .ok_or("strlen_cmp_no_sample")?;
                return Ok(AVal::GuardCond {
                    pred: GuardPred::StrLenCmp {
                        val: str_id,
                        op,
                        bound,
                    },
                    sample_truth: eval_i32_cmp(sample_len, op, bound),
                });
            }
        }
        if let (AVal::Const(c), AVal::StrLenOf { str_id, str_sample }) = (lhs, rhs) {
            if let Some(bound) = c.as_number().and_then(exact_i32_from_f64) {
                let flipped = flip_cmp_op(op);
                let sample_len = str_sample
                    .and_then(|s| s.as_str_id())
                    .map(|sid| str_utf16_len(self.vm, sid) as i32)
                    .ok_or("strlen_cmp_no_sample")?;
                return Ok(AVal::GuardCond {
                    pred: GuardPred::StrLenCmp {
                        val: str_id,
                        op: flipped,
                        bound,
                    },
                    sample_truth: eval_i32_cmp(sample_len, flipped, bound),
                });
            }
        }

        // 3. General numeric comparison with GuardNumCmp
        let (lid, lf) = self.ensure_num_ir(lhs)?;
        let (rid, rf) = self.ensure_num_ir(rhs)?;
        let (Some(a), Some(b)) = (lf, rf) else {
            return Err("num_cmp_no_sample");
        };
        if a.is_nan() || b.is_nan() {
            return Err("num_cmp_nan_sample");
        }
        Ok(AVal::GuardCond {
            pred: GuardPred::NumCmp {
                lhs: lid,
                rhs: rid,
                op,
            },
            sample_truth: eval_f64_cmp(a, op, b),
        })
    }

    fn eval_branch_truth(&mut self, cond: AVal) -> Result<bool, &'static str> {
        match cond {
            AVal::Const(v) => Ok(self.vm.is_truthy(v)),
            AVal::VirtualObj(_)
            | AVal::VirtualArray(_)
            | AVal::VirtualEntries(_)
            | AVal::VirtualKeys(_)
            | AVal::VirtualClosure(_)
            | AVal::VirtualRegExp(_) => Ok(true),
            AVal::GuardCond { pred, sample_truth } => {
                let effective = if sample_truth { pred } else { pred.negated() };
                self.emit_guard_pred(effective)?;
                Ok(sample_truth)
            }
            AVal::Dyn { id, ty, sample } => {
                let rty = self.refined_ty(id, ty);
                match rty {
                    ValueType::Null | ValueType::Undefined => Ok(false),
                    ValueType::PlainObj(_)
                    | ValueType::Array
                    | ValueType::AnyObj
                    | ValueType::Closure(_) => Ok(true),
                    ValueType::Bool => {
                        let s = sample.ok_or("branch_bool_no_sample")?;
                        let b = s.as_bool().ok_or("branch_bool_bad_sample")?;
                        self.emit_eq_bits_guard(id, s.bits(), false)?;
                        Ok(b)
                    }
                    ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("branch_dyn_no_sample")?;
                        if s.is_bool() || s.is_null() || s.is_undefined() {
                            self.emit_eq_bits_guard(id, s.bits(), false)?;
                            Ok(self.vm.is_truthy(s))
                        } else if s.is_obj() {
                            self.guard_by_sample_type(id, s)?;
                            Ok(true)
                        } else if s.is_str() {
                            self.emit_guard_type(id, ValueType::Str)?;
                            let non_empty = !self.vm.heap.str_ref(s.as_str_id().unwrap()).is_empty();
                            self.push_op(
                                IrOp::GuardStrLenCmp {
                                    val: id,
                                    op: if non_empty {
                                        NumCmpOp::Gt
                                    } else {
                                        NumCmpOp::Eq
                                    },
                                    bound: 0,
                                },
                                ValueType::Unknown,
                            )?;
                            Ok(non_empty)
                        } else {
                            Err("branch_dyn_unsupported_sample")
                        }
                    }
                    ValueType::Str => {
                        let s = sample.ok_or("branch_str_no_sample")?;
                        let sid = s.as_str_id().ok_or("branch_str_bad_sample")?;
                        let non_empty = !self.vm.heap.str_ref(sid).is_empty();
                        self.push_op(
                            IrOp::GuardStrLenCmp {
                                val: id,
                                op: if non_empty {
                                    NumCmpOp::Gt
                                } else {
                                    NumCmpOp::Eq
                                },
                                bound: 0,
                            },
                            ValueType::Unknown,
                        )?;
                        Ok(non_empty)
                    }
                    _ => Err("branch_dyn_unsupported"),
                }
            }
            _ => Err("branch_unsupported_aval"),
        }
    }

    fn eval_branch_nullish(&mut self, val: AVal) -> Result<bool, &'static str> {
        match val {
            AVal::Const(v) => Ok(v.is_nullish()),
            AVal::VirtualObj(_)
            | AVal::VirtualArray(_)
            | AVal::VirtualEntries(_)
            | AVal::VirtualKeys(_)
            | AVal::VirtualClosure(_)
            | AVal::VirtualRegExp(_)
            | AVal::VirtualConcat
            | AVal::TypeofOf { .. }
            | AVal::StrLenOf { .. }
            | AVal::GuardCond { .. } => Ok(false),
            AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                ValueType::Null | ValueType::Undefined => Ok(true),
                ValueType::Bool
                | ValueType::Int
                | ValueType::Number
                | ValueType::Str
                | ValueType::PlainObj(_)
                | ValueType::Array
                | ValueType::AnyObj
                | ValueType::Closure(_) => Ok(false),
                ValueType::JsonPrim => {
                    let s = sample.ok_or("nullish_no_sample")?;
                    if s.is_null() {
                        self.emit_guard_type(id, ValueType::Null)?;
                        Ok(true)
                    } else {
                        self.push_op(
                            IrOp::GuardEqBits {
                                val: id,
                                expected_bits: Value::NULL.bits(),
                                negate: true,
                            },
                            ValueType::Unknown,
                        )?;
                        Ok(false)
                    }
                }
                ValueType::Unknown => {
                    let s = sample.ok_or("nullish_no_sample")?;
                    if s.is_null() {
                        self.emit_guard_type(id, ValueType::Null)?;
                        Ok(true)
                    } else if s.is_undefined() {
                        self.emit_guard_type(id, ValueType::Undefined)?;
                        Ok(true)
                    } else {
                        self.push_op(
                            IrOp::GuardEqBits {
                                val: id,
                                expected_bits: Value::NULL.bits(),
                                negate: true,
                            },
                            ValueType::Unknown,
                        )?;
                        self.push_op(
                            IrOp::GuardEqBits {
                                val: id,
                                expected_bits: Value::UNDEFINED.bits(),
                                negate: true,
                            },
                            ValueType::Unknown,
                        )?;
                        Ok(false)
                    }
                }
            },
            AVal::VirtualIter(_) => Err("nullish_iter"),
        }
    }

    fn emit_eq_bits_guard(
        &mut self,
        val: IrId,
        expected_bits: u64,
        negate: bool,
    ) -> Result<(), &'static str> {
        let ev = Value::from_bits(expected_bits);
        self.trace.add_root(ev);
        // Hoist exact primitive checks on formal args `1..4` directly into the trace prologue!
        if !negate
            && (ev.is_bool() || ev.is_null() || ev.is_undefined() || ev.is_int())
            && matches!(self.trace.ops.get(val.0 as usize), Some(&IrOp::LoadArg(k)) if k >= 1)
        {
            if let Some(&IrOp::LoadArg(k)) = self.trace.ops.get(val.0 as usize) {
                self.trace.add_guard(PrologueGuard::ArgExactBits {
                    arg_idx: k,
                    expected_bits,
                });
                return Ok(());
            }
        }
        self.push_op(
            IrOp::GuardEqBits {
                val,
                expected_bits,
                negate,
            },
            ValueType::Unknown,
        )?;
        Ok(())
    }

    fn emit_guard_pred(&mut self, pred: GuardPred) -> Result<(), &'static str> {
        match pred {
            GuardPred::TypeofEq {
                val,
                expected,
                sample,
                negate: false,
            } => match expected {
                TypeofKind::String => self.emit_guard_type(val, ValueType::Str),
                TypeofKind::Number => self.emit_guard_type(val, ValueType::Number),
                TypeofKind::Boolean => self.emit_guard_type(val, ValueType::Bool),
                TypeofKind::Undefined => self.emit_guard_type(val, ValueType::Undefined),
                TypeofKind::Object => {
                    if sample.is_null() {
                        self.emit_guard_type(val, ValueType::Null)
                    } else {
                        let ty = self.guard_by_sample_type(val, sample)?;
                        if matches!(ty, ValueType::PlainObj(_) | ValueType::Array) {
                            Ok(())
                        } else {
                            Err("typeof_object_non_plain")
                        }
                    }
                }
                TypeofKind::Function => {
                    let ty = self.guard_by_sample_type(val, sample)?;
                    if matches!(ty, ValueType::Closure(_)) {
                        Ok(())
                    } else {
                        Err("typeof_func_non_closure")
                    }
                }
                TypeofKind::Symbol | TypeofKind::BigInt | TypeofKind::Other => {
                    Err("typeof_unsupported_kind")
                }
            },
            GuardPred::TypeofEq {
                val,
                expected,
                sample,
                negate: true,
            } => {
                if expected == TypeofKind::Undefined {
                    self.push_op(
                        IrOp::GuardEqBits {
                            val,
                            expected_bits: Value::UNDEFINED.bits(),
                            negate: true,
                        },
                        ValueType::Unknown,
                    )?;
                    Ok(())
                } else {
                    self.guard_by_sample_type(val, sample)?;
                    Ok(())
                }
            }
            GuardPred::EqBits {
                val,
                expected_bits,
                can_negate,
                negate,
            } => {
                if negate && !can_negate {
                    return Err("cannot_guard_negated_bits");
                }
                let ev = Value::from_bits(expected_bits);
                self.emit_eq_bits_guard(val, expected_bits, negate)?;
                if !negate {
                    if ev.is_null() {
                        self.refined_types.insert(val, ValueType::Null);
                    } else if ev.is_undefined() {
                        self.refined_types.insert(val, ValueType::Undefined);
                    } else if ev.is_bool() {
                        self.refined_types.insert(val, ValueType::Bool);
                    } else if ev.is_str() {
                        self.refined_types.insert(val, ValueType::Str);
                    }
                }
                Ok(())
            }
            GuardPred::StrLenCmp { val, op, bound } => {
                self.push_op(IrOp::GuardStrLenCmp { val, op, bound }, ValueType::Unknown)?;
                Ok(())
            }
            GuardPred::NumCmp { lhs, rhs, op } => {
                self.push_op(IrOp::GuardNumCmp { lhs, rhs, op }, ValueType::Unknown)?;
                Ok(())
            }
            GuardPred::FiniteNumber { val, negate } => {
                if negate {
                    return Err("cannot_guard_non_finite");
                }
                self.push_op(IrOp::GuardFiniteNumber { val }, ValueType::Unknown)?;
                self.refined_types.insert(val, ValueType::Number);
                Ok(())
            }
            GuardPred::SafeNumber { val, negate } => {
                if negate {
                    return Err("cannot_guard_non_safe_number");
                }
                self.push_op(IrOp::GuardSafeNumber { val }, ValueType::Unknown)?;
                self.refined_types.insert(val, ValueType::Number);
                Ok(())
            }
            GuardPred::IsDenseArray {
                val,
                sample,
                negate,
            } => {
                if !negate {
                    self.emit_guard_type(val, ValueType::Array)
                } else {
                    let ty = self.guard_by_sample_type(val, sample)?;
                    if ty == ValueType::Array {
                        Err("sample_is_array_on_negated")
                    } else {
                        Ok(())
                    }
                }
            }
            GuardPred::RegExpTest {
                re_oid,
                val,
                negate,
            } => {
                self.trace.add_root(Value::from_obj_id(re_oid));
                self.push_op(
                    IrOp::GuardRegExpTest {
                        re_oid,
                        val,
                        expect_match: !negate,
                    },
                    ValueType::Unknown,
                )?;
                Ok(())
            }
        }
    }

    fn has_prop_on_proto_chain(
        &self,
        start_proto: u32,
        atom_opt: Option<Atom>,
    ) -> Result<bool, &'static str> {
        let mut cur = start_proto;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let co = *self
                .vm
                .heap
                .objects
                .get(cur as usize)
                .ok_or("in_bad_proto")?;
            if co.kind == ObjKind::Proxy {
                return Err("in_proxy_proto");
            }
            if (co.flags & FLAG_IS_PROTO) == 0 && cur != self.vm.heap.object_proto {
                return Err("in_non_proto_in_chain");
            }
            let cs = self.vm.heap.shapes.get(co.shape);
            if let Some(atom) = atom_opt {
                if cs.lookup(atom).is_some() || self.vm.heap.accessors.contains_key(&(cur, atom)) {
                    return Ok(true);
                }
            }
            cur = cs.proto;
            depth += 1;
        }
        if cur != INVALID_OBJ {
            return Err("in_proto_chain_too_deep");
        }
        Ok(false)
    }

    fn eval_in(&mut self, key: AVal, obj: AVal) -> Result<AVal, &'static str> {
        let AVal::Const(kv) = key else {
            return Err("dyn_in_key");
        };
        if let Some(i) = kv.as_int() {
            if let AVal::VirtualArray(aid) = obj {
                let has = i >= 0 && (i as usize) < self.varrs[aid as usize].len();
                return Ok(AVal::Const(Value::from_bool(has)));
            }
            return Err("non_str_in_key");
        }
        let Some(ksid) = kv.as_str_id() else {
            return Err("non_str_in_key");
        };
        let key_str = self.vm.heap.str_ref(ksid).to_owned();
        if key_str == "__proto__" || key_str.starts_with('\x01') {
            return Err("special_property_key");
        }
        let atom_opt = self.vm.interner.lookup(&key_str);

        match obj {
            AVal::VirtualObj(vid) => {
                let shape_id = self.vobjs[vid as usize].shape;
                let shape = self.vm.heap.shapes.get(shape_id);
                let own = atom_opt.is_some_and(|a| shape.lookup(a).is_some());
                let has = if own {
                    true
                } else {
                    self.has_prop_on_proto_chain(shape.proto, atom_opt)?
                };
                Ok(AVal::Const(Value::from_bool(has)))
            }
            AVal::VirtualArray(aid) => {
                if key_str == "length" {
                    return Ok(AVal::Const(Value::TRUE));
                }
                if let Some(idx) = parse_canonical_array_index(&key_str) {
                    let has = (idx as usize) < self.varrs[aid as usize].len();
                    return Ok(AVal::Const(Value::from_bool(has)));
                }
                let has = self.has_prop_on_proto_chain(self.vm.heap.array_proto, atom_opt)?;
                Ok(AVal::Const(Value::from_bool(has)))
            }
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                    let s = sample.ok_or("in_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                match rty {
                    ValueType::PlainObj(shape_id) => {
                        let shape = self.vm.heap.shapes.get(shape_id);
                        if shape.has_own_accessor {
                            return Err("in_unclean_shape");
                        }
                        let own = atom_opt.is_some_and(|a| shape.lookup(a).is_some());
                        let has = if own {
                            true
                        } else {
                            self.has_prop_on_proto_chain(shape.proto, atom_opt)?
                        };
                        Ok(AVal::Const(Value::from_bool(has)))
                    }
                    ValueType::Array => {
                        if key_str == "length" {
                            return Ok(AVal::Const(Value::TRUE));
                        }
                        if parse_canonical_array_index(&key_str).is_some() {
                            return Err("in_dyn_array_index");
                        }
                        let has =
                            self.has_prop_on_proto_chain(self.vm.heap.array_proto, atom_opt)?;
                        Ok(AVal::Const(Value::from_bool(has)))
                    }
                    _ => Err("in_non_plain"),
                }
            }
            AVal::Const(ov) => {
                let oid = ov.as_obj_id().ok_or("in_const_non_obj")?;
                let o = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                if o.kind != ObjKind::Plain
                    || (o.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
                {
                    return Err("in_const_unclean");
                }
                let shape = self.vm.heap.shapes.get(o.shape);
                if shape.has_own_accessor {
                    return Err("in_const_unclean_shape");
                }
                let proto = shape.proto;
                let own = atom_opt.is_some_and(|a| shape.lookup(a).is_some());
                self.guard_const_obj_shape(oid, o.shape)?;
                let has = if own {
                    true
                } else {
                    self.has_prop_on_proto_chain(proto, atom_opt)?
                };
                Ok(AVal::Const(Value::from_bool(has)))
            }
            _ => Err("unsupported_in"),
        }
    }

    fn eval_instanceof(&mut self, lhs: AVal, rhs: AVal) -> Result<AVal, &'static str> {
        let AVal::Const(rhs_val) = rhs else {
            return Err("dyn_instanceof_rhs");
        };
        let rhs_oid = rhs_val.as_obj_id().ok_or("instanceof_rhs_non_obj")?;
        let rhs_obj = *self
            .vm
            .heap
            .objects
            .get(rhs_oid as usize)
            .ok_or("bad_rhs_oid")?;
        if !matches!(rhs_obj.kind, ObjKind::Closure | ObjKind::NativeFn) {
            return Err("instanceof_rhs_not_callable");
        }

        // Verify `[Symbol.hasInstance]` is unmodified `Function.prototype[Symbol.hasInstance]`
        // (and not shadowed or overridden by an accessor on `rhs` or its prototype chain).
        let sym_id = self
            .vm
            .well_known_symbol_id("hasInstance")
            .ok_or("missing_has_instance_sym")?;
        let sym_atom = self.vm.symbol_key_atom(sym_id);
        if self.vm.heap.accessors.contains_key(&(rhs_oid, sym_atom))
            || self
                .vm
                .heap
                .accessors
                .contains_key(&(rhs_oid, atoms::PROTOTYPE))
        {
            return Err("instanceof_rhs_accessor");
        }
        let rhs_shape = self.vm.heap.shapes.get(rhs_obj.shape);
        if rhs_shape.lookup(sym_atom).is_some() {
            return Err("instanceof_custom_has_instance");
        }
        let proto_slot = rhs_shape
            .lookup(atoms::PROTOTYPE)
            .ok_or("instanceof_no_own_prototype")?;
        let proto_val = self.vm.heap.get_slot(rhs_oid, proto_slot);
        let target_proto = proto_val
            .as_obj_id()
            .ok_or("instanceof_non_obj_prototype")?;

        // Walk `rhs`'s own prototype chain up to `Function.prototype` confirming no intermediate
        // object overrides `[Symbol.hasInstance]`.
        let mut cur_r = rhs_shape.proto;
        let mut r_depth = 0usize;
        let mut found_orig_has_instance = false;
        while cur_r != INVALID_OBJ && r_depth < 64 {
            let co = *self
                .vm
                .heap
                .objects
                .get(cur_r as usize)
                .ok_or("bad_rhs_proto")?;
            if co.kind == ObjKind::Proxy
                || self.vm.heap.accessors.contains_key(&(cur_r, sym_atom))
            {
                return Err("instanceof_proto_has_instance_override");
            }
            if let Some(s) = self.vm.heap.shapes.get(co.shape).lookup(sym_atom) {
                let v = self.vm.heap.get_slot(cur_r, s);
                if cur_r == self.vm.heap.function_proto
                    && v == Value::from_obj_id(self.vm.orig_fn_has_instance_oid)
                {
                    found_orig_has_instance = true;
                    break;
                }
                return Err("instanceof_custom_proto_has_instance");
            }
            if (co.flags & FLAG_IS_PROTO) == 0 {
                self.guard_const_obj_shape(cur_r, co.shape)?;
            }
            cur_r = self.vm.heap.shapes.get(co.shape).proto;
            r_depth += 1;
        }
        if !found_orig_has_instance && cur_r != INVALID_OBJ {
            return Err("instanceof_rhs_chain_too_deep");
        }

        // Guard `rhs_oid.shape` + `rhs_oid.prototype` slot (catches both `rhs[Symbol.hasInstance] = ...`
        // and `rhs.prototype = ...` mutations!). `FLAG_IS_PROTO` built-ins are guarded by `ProtoEpoch`.
        if (rhs_obj.flags & FLAG_IS_PROTO) == 0 {
            self.trace.add_guard(PrologueGuard::ObjSlotEq {
                obj_oid: rhs_oid,
                shape_id: rhs_obj.shape,
                slot: proto_slot,
                expected_bits: proto_val.bits(),
            });
            self.trace.add_root(rhs_val);
            self.trace.add_root(proto_val);
        }

        // Helper walking a verified prototype chain to check membership of `target_proto`.
        let check_proto_chain = |vm: &Vm, start_proto: u32| -> Result<bool, &'static str> {
            let mut cur = start_proto;
            let mut depth = 0usize;
            while cur != INVALID_OBJ && depth < 64 {
                if cur == target_proto {
                    return Ok(true);
                }
                let o = *vm.heap.objects.get(cur as usize).ok_or("bad_lhs_proto")?;
                if o.kind == ObjKind::Proxy {
                    return Err("instanceof_lhs_proxy_proto");
                }
                if (o.flags & FLAG_IS_PROTO) == 0 && cur != vm.heap.object_proto {
                    return Err("instanceof_non_proto_in_chain");
                }
                cur = vm.heap.shapes.get(o.shape).proto;
                depth += 1;
            }
            if cur != INVALID_OBJ {
                return Err("instanceof_lhs_chain_too_deep");
            }
            Ok(false)
        };

        match lhs {
            AVal::Const(v) => {
                let Some(loid) = v.as_obj_id() else {
                    return Ok(AVal::Const(Value::FALSE));
                };
                let lo = *self
                    .vm
                    .heap
                    .objects
                    .get(loid as usize)
                    .ok_or("bad_lhs_oid")?;
                if lo.kind == ObjKind::Proxy {
                    return Err("instanceof_lhs_proxy");
                }
                if (lo.flags & FLAG_IS_PROTO) == 0 {
                    self.guard_const_obj_shape(loid, lo.shape)?;
                }
                let start = self.vm.heap.shapes.get(lo.shape).proto;
                Ok(AVal::Const(Value::from_bool(check_proto_chain(
                    self.vm, start,
                )?)))
            }
            AVal::TypeofOf { .. }
            | AVal::StrLenOf { .. }
            | AVal::GuardCond { .. }
            | AVal::VirtualConcat => Ok(AVal::Const(Value::FALSE)),
            AVal::VirtualObj(vid) => {
                let sh = self.vobjs[vid as usize].shape;
                let start = self.vm.heap.shapes.get(sh).proto;
                Ok(AVal::Const(Value::from_bool(check_proto_chain(
                    self.vm, start,
                )?)))
            }
            AVal::VirtualArray(_) | AVal::VirtualEntries(_) | AVal::VirtualKeys(_) => {
                Ok(AVal::Const(Value::from_bool(check_proto_chain(
                    self.vm,
                    self.vm.heap.array_proto,
                )?)))
            }
            AVal::VirtualClosure(_) => Ok(AVal::Const(Value::from_bool(check_proto_chain(
                self.vm,
                self.vm.heap.function_proto,
            )?))),
            AVal::VirtualRegExp(_) => Ok(AVal::Const(Value::from_bool(check_proto_chain(
                self.vm,
                self.vm.heap.regexp_proto,
            )?))),
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                    let s = sample.ok_or("instanceof_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                match rty {
                    ValueType::Null
                    | ValueType::Undefined
                    | ValueType::Bool
                    | ValueType::Int
                    | ValueType::Number
                    | ValueType::Str
                    | ValueType::JsonPrim => Ok(AVal::Const(Value::FALSE)),
                    ValueType::PlainObj(shape_id) => {
                        let start = self.vm.heap.shapes.get(shape_id).proto;
                        Ok(AVal::Const(Value::from_bool(check_proto_chain(
                            self.vm, start,
                        )?)))
                    }
                    ValueType::Array => Ok(AVal::Const(Value::from_bool(check_proto_chain(
                        self.vm,
                        self.vm.heap.array_proto,
                    )?))),
                    ValueType::Closure(_) => Ok(AVal::Const(Value::from_bool(check_proto_chain(
                        self.vm,
                        self.vm.heap.function_proto,
                    )?))),
                    _ => Err("instanceof_unsupported_lhs_ty"),
                }
            }
            AVal::VirtualIter(_) => Err("instanceof_iter"),
        }
    }

    fn guard_const_obj_shape(&mut self, oid: u32, shape_id: u32) -> Result<(), &'static str> {
        let obj = self.vm.heap.objects[oid as usize];
        if (obj.flags & FLAG_IS_PROTO) != 0 {
            return Ok(());
        }
        // `inline_slots[0]` is always initialized (`Value::UNDEFINED` when `slot_len == 0`), so
        // `ObjSlotEq { slot: 0 }` soundly pins `obj.shape == shape_id` even for empty class instances!
        let slot0 = self.vm.heap.get_slot(oid, 0);
        self.trace.add_guard(PrologueGuard::ObjSlotEq {
            obj_oid: oid,
            shape_id,
            slot: 0,
            expected_bits: slot0.bits(),
        });
        self.trace.add_root(Value::from_obj_id(oid));
        self.trace.add_root(slot0);
        Ok(())
    }

    fn eval_get_prop(&mut self, obj_val: AVal, atom: Atom) -> Result<AVal, &'static str> {
        match obj_val {
            AVal::VirtualObj(vid) => {
                let shape_id = self.vobjs[vid as usize].shape;
                if let Some(slot) = self.vm.heap.shapes.get(shape_id).lookup(atom) {
                    return Ok(self.vobjs[vid as usize].slots[slot as usize]);
                }
                if self.vm.array_or_obj_proto_has_accessor {
                    return Err("proto_accessor");
                }
                match self.vm.heap.get_prop_chain(self.vm.heap.object_proto, atom) {
                    None => Ok(AVal::Const(Value::UNDEFINED)),
                    Some((pv, owner, _))
                        if !self.vm.heap.accessors.contains_key(&(owner, atom)) =>
                    {
                        self.trace.add_root(pv);
                        Ok(AVal::Const(pv))
                    }
                    _ => Err("virtual_obj_proto_accessor"),
                }
            }
            AVal::Const(v) => {
                if let Some(oid) = v.as_obj_id() {
                    let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                    if matches!(obj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                        return Err("const_prop_proxy");
                    }
                    let shape = self.vm.heap.shapes.get(obj.shape);
                    if self.vm.heap.accessors.contains_key(&(oid, atom))
                        || ((obj.flags & FLAG_IS_PROTO) == 0 && shape.has_own_accessor)
                    {
                        return Err("const_prop_accessor");
                    }
                    if let Some(slot) = shape.lookup(atom) {
                        let slot_val = self.vm.heap.get_slot(oid, slot);
                        if (obj.flags & FLAG_IS_PROTO) == 0 {
                            self.trace.add_guard(PrologueGuard::ObjSlotEq {
                                obj_oid: oid,
                                shape_id: obj.shape,
                                slot,
                                expected_bits: slot_val.bits(),
                            });
                            self.trace.add_root(v);
                        }
                        self.trace.add_root(slot_val);
                        return Ok(AVal::Const(slot_val));
                    }
                    if obj.kind == ObjKind::RegExp
                        && atom == atoms::TEST
                        && obj.shape == self.vm.heap.regexp_root_shape
                        && (obj.flags & (FLAG_HAS_OWN_META | FLAG_FROZEN)) == 0
                        && self.vm.heap.regexp_proto != INVALID_OBJ
                        && self.vm.orig_regexp_test_oid != INVALID_OBJ
                        && !self
                            .vm
                            .heap
                            .accessors
                            .contains_key(&(self.vm.heap.regexp_proto, atoms::TEST))
                    {
                        let expected_test = Value::from_obj_id(self.vm.orig_regexp_test_oid);
                        if self
                            .vm
                            .heap
                            .get_own_prop(self.vm.heap.regexp_proto, atoms::TEST)
                            == Some(expected_test)
                        {
                            self.guard_const_obj_shape(oid, obj.shape)?;
                            self.trace.add_root(expected_test);
                            return Ok(AVal::Const(expected_test));
                        }
                    }
                    if obj.kind == ObjKind::Plain && !self.vm.array_or_obj_proto_has_accessor {
                        // Inherited property/method lookup on `FLAG_IS_PROTO` prototype chain
                        // (e.g. `validator.parse` on a class instance -> guarded by `ProtoEpoch` + `guard_const_obj_shape`).
                        let mut cur = shape.proto;
                        let mut depth = 0usize;
                        let mut all_protos = true;
                        let mut found: Option<Value> = None;
                        while cur != INVALID_OBJ && depth < 64 {
                            let co = *self
                                .vm
                                .heap
                                .objects
                                .get(cur as usize)
                                .ok_or("bad_const_proto")?;
                            if co.kind == ObjKind::Proxy
                                || self.vm.heap.accessors.contains_key(&(cur, atom))
                            {
                                all_protos = false;
                                break;
                            }
                            if (co.flags & FLAG_IS_PROTO) == 0 && cur != self.vm.heap.object_proto {
                                all_protos = false;
                                break;
                            }
                            let cs = self.vm.heap.shapes.get(co.shape);
                            if let Some(pslot) = cs.lookup(atom) {
                                found = Some(self.vm.heap.get_slot(cur, pslot));
                                break;
                            }
                            cur = cs.proto;
                            depth += 1;
                        }
                        if all_protos && (found.is_some() || cur == INVALID_OBJ) {
                            self.guard_const_obj_shape(oid, obj.shape)?;
                            let pv = found.unwrap_or(Value::UNDEFINED);
                            self.trace.add_root(pv);
                            return Ok(AVal::Const(pv));
                        }
                    }
                    return Err("const_obj_prop_miss");
                }
                if let Some(sid) = v.as_str_id() {
                    if atom == atoms::LENGTH {
                        let len = str_utf16_len(self.vm, sid);
                        return Ok(AVal::Const(Value::from_int(len as i32)));
                    }
                    let sp = self.vm.heap.string_proto;
                    if self.vm.heap.accessors.contains_key(&(sp, atom)) {
                        return Err("str_proto_accessor");
                    }
                    let pv = self
                        .vm
                        .heap
                        .get_own_prop(sp, atom)
                        .ok_or("str_proto_prop_miss")?;
                    self.trace.add_root(pv);
                    return Ok(AVal::Const(pv));
                }
                Err("const_get_prop_unsupported")
            }
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj | ValueType::JsonPrim) {
                    let s = sample.ok_or("dyn_get_prop_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                match rty {
                    ValueType::PlainObj(shape_id) => {
                        let shape = self.vm.heap.shapes.get(shape_id);
                        if shape.has_own_accessor {
                            return Err("dyn_prop_accessor");
                        }
                        if let Some(slot) = shape.lookup(atom) {
                            if let Some(pending) = self.lookup_pending_store(id, slot) {
                                return Ok(pending);
                            }
                            let res_id = self.push_op(
                                IrOp::LoadSlot { obj: id, slot },
                                ValueType::Unknown,
                            )?;
                            let slot_sample = sample
                                .and_then(|s| s.as_obj_id())
                                .map(|oid| self.vm.heap.get_slot(oid, slot));
                            Ok(AVal::Dyn {
                                id: res_id,
                                ty: ValueType::Unknown,
                                sample: slot_sample,
                            })
                        } else if shape.proto == self.vm.heap.object_proto
                            && !self.vm.array_or_obj_proto_has_accessor
                            && self
                                .vm
                                .heap
                                .get_prop_chain(self.vm.heap.object_proto, atom)
                                .is_none()
                        {
                            Ok(AVal::Const(Value::UNDEFINED))
                        } else {
                            Err("dyn_plain_prop_miss")
                        }
                    }
                    ValueType::Array => {
                        if atom == atoms::LENGTH {
                            return self.eval_get_length(AVal::Dyn {
                                id,
                                ty: ValueType::Array,
                                sample,
                            });
                        }
                        if atom == atoms::MAP_FN && !self.vm.array_or_obj_proto_has_accessor {
                            let map_fn = self
                                .vm
                                .heap
                                .get_own_prop(self.vm.heap.array_proto, atoms::MAP_FN)
                                .ok_or("missing_array_map")?;
                            if is_orig_array_map(self.vm, map_fn) {
                                self.trace.add_root(map_fn);
                                return Ok(AVal::Const(map_fn));
                            }
                        }
                        Err("dyn_array_prop_unsupported")
                    }
                    ValueType::Str => {
                        if atom == atoms::LENGTH {
                            return Ok(AVal::StrLenOf {
                                str_id: id,
                                str_sample: sample,
                            });
                        }
                        let sp = self.vm.heap.string_proto;
                        if self.vm.heap.accessors.contains_key(&(sp, atom)) {
                            return Err("str_proto_accessor");
                        }
                        let pv = self
                            .vm
                            .heap
                            .get_own_prop(sp, atom)
                            .ok_or("str_proto_prop_miss")?;
                        self.trace.add_root(pv);
                        Ok(AVal::Const(pv))
                    }
                    _ => Err("dyn_get_prop_unsupported_ty"),
                }
            }
            AVal::VirtualEntries(eid) if atom == atoms::LENGTH => Ok(AVal::Const(Value::from_int(
                self.ventries[eid as usize].len() as i32,
            ))),
            AVal::VirtualKeys(kid) if atom == atoms::LENGTH => Ok(AVal::Const(Value::from_int(
                self.vkeys[kid as usize].len() as i32,
            ))),
            AVal::VirtualArray(aid) if atom == atoms::LENGTH => Ok(AVal::Const(Value::from_int(
                self.varrs[aid as usize].len() as i32,
            ))),
            AVal::VirtualEntries(_) | AVal::VirtualKeys(_) | AVal::VirtualArray(_)
                if atom == atoms::SORT && !self.vm.array_or_obj_proto_has_accessor =>
            {
                let sort_fn = self
                    .vm
                    .heap
                    .get_own_prop(self.vm.heap.array_proto, atoms::SORT)
                    .ok_or("missing_array_sort")?;
                if is_orig_array_sort(self.vm, sort_fn) {
                    self.trace.add_root(sort_fn);
                    Ok(AVal::Const(sort_fn))
                } else {
                    Err("patched_array_sort")
                }
            }
            AVal::VirtualRegExp(_)
                if atom == atoms::TEST
                    && self.vm.heap.regexp_proto != INVALID_OBJ
                    && self.vm.orig_regexp_test_oid != INVALID_OBJ
                    && !self
                        .vm
                        .heap
                        .accessors
                        .contains_key(&(self.vm.heap.regexp_proto, atoms::TEST)) =>
            {
                let expected_test = Value::from_obj_id(self.vm.orig_regexp_test_oid);
                if self
                    .vm
                    .heap
                    .get_own_prop(self.vm.heap.regexp_proto, atoms::TEST)
                    == Some(expected_test)
                {
                    self.trace.add_root(expected_test);
                    Ok(AVal::Const(expected_test))
                } else {
                    Err("patched_regexp_test")
                }
            }
            _ => Err("get_prop_unsupported"),
        }
    }

    #[inline]
    fn lookup_pending_store(&self, obj_id: IrId, slot: u16) -> Option<AVal> {
        self.pending_stores
            .iter()
            .rev()
            .find(|&&(o, s, _, _)| o == obj_id && s == slot)
            .map(|&(_, _, v, _)| v)
    }

    fn eval_set_prop(
        &mut self,
        target: AVal,
        atom: Atom,
        val: AVal,
        allow_arg0_store: bool,
    ) -> Result<(), &'static str> {
        if let AVal::VirtualObj(vid) = target {
            if self.vm.array_or_obj_proto_has_accessor {
                return Err("proto_accessor_on_set");
            }
            verify_clean_virtual_key(self.vm.interner.resolve(atom))?;
            let vobj = &mut self.vobjs[vid as usize];
            if let Some(slot) = self.vm.heap.shapes.get(vobj.shape).lookup(atom) {
                vobj.slots[slot as usize] = val;
                self.mat_vobjs.remove(&vid);
                return Ok(());
            }
            if vobj.slots.len() >= MAX_VIRTUAL_PROPS {
                return Err("too_many_virtual_props");
            }
            let (next_shape, slot) = self.vm.heap.shapes.transition_add(vobj.shape, atom);
            vobj.shape = next_shape;
            debug_assert_eq!(slot as usize, vobj.slots.len());
            vobj.slots.push(val);
            self.mat_vobjs.remove(&vid);
            return Ok(());
        }

        // Transactional in-place own writable slot write on shape-guarded `arg0`
        // (non-looping functions only; emitted right before `Return` after all read guards pass).
        if allow_arg0_store {
            if let (AVal::Dyn { id, .. }, Some((arg0_id, shape_id))) = (target, self.arg0_mutable_ir)
            {
                if id == arg0_id {
                    if self.vm.array_or_obj_proto_has_accessor {
                        return Err("proto_accessor_on_set");
                    }
                    let shape = self.vm.heap.shapes.get(shape_id);
                    if shape.has_own_accessor {
                        return Err("external_mutation");
                    }
                    let Some(slot) = shape.lookup(atom) else {
                        return Err("external_mutation");
                    };
                    if !shape.is_writable(slot) {
                        return Err("external_mutation");
                    }
                    let is_overflow = (slot as usize) >= INLINE_SLOTS;
                    if let Some(existing) = self
                        .pending_stores
                        .iter_mut()
                        .find(|(o, s, _, _)| *o == id && *s == slot)
                    {
                        existing.2 = val;
                    } else {
                        self.pending_stores.push((id, slot, val, is_overflow));
                    }
                    return Ok(());
                }
            }
        }

        Err("external_mutation")
    }

    fn eval_object_spread(&mut self, dst: AVal, src: AVal) -> Result<(), &'static str> {
        let AVal::VirtualObj(vid) = dst else {
            return Err("external_mutation");
        };
        if self.vm.array_or_obj_proto_has_accessor {
            return Err("proto_accessor_on_set");
        }
        match src {
            AVal::Const(v) if v.is_nullish() || v.is_bool() || v.is_number() => Ok(()),
            AVal::GuardCond { .. } | AVal::StrLenOf { .. } => Ok(()),
            AVal::VirtualObj(src_vid) => {
                let src_shape = self.vobjs[src_vid as usize].shape;
                let prop_atoms = verify_clean_spreadable_shape(self.vm, src_shape)?;
                let src_slots = self.vobjs[src_vid as usize].slots.clone();
                for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                    self.eval_set_prop(AVal::VirtualObj(vid), atom, src_slots[slot_idx], false)?;
                }
                Ok(())
            }
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj | ValueType::JsonPrim) {
                    let s = sample.ok_or("spread_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                match rty {
                    ValueType::Null
                    | ValueType::Undefined
                    | ValueType::Bool
                    | ValueType::Int
                    | ValueType::Number => Ok(()),
                    ValueType::PlainObj(src_shape) => {
                        let prop_atoms = verify_clean_spreadable_shape(self.vm, src_shape)?;
                        let sample_oid = sample.and_then(|s| s.as_obj_id());
                        for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                            let slot = slot_idx as u16;
                            let slot_aval = if let Some(pending) =
                                self.lookup_pending_store(id, slot)
                            {
                                pending
                            } else {
                                let slot_id = self.push_op(
                                    IrOp::LoadSlot { obj: id, slot },
                                    ValueType::Unknown,
                                )?;
                                let slot_sample =
                                    sample_oid.map(|oid| self.vm.heap.get_slot(oid, slot));
                                AVal::Dyn {
                                    id: slot_id,
                                    ty: ValueType::Unknown,
                                    sample: slot_sample,
                                }
                            };
                            self.eval_set_prop(AVal::VirtualObj(vid), atom, slot_aval, false)?;
                        }
                        Ok(())
                    }
                    _ => Err("unsupported_object_spread_src"),
                }
            }
            AVal::Const(v) => {
                let oid = v.as_obj_id().ok_or("unsupported_object_spread_const")?;
                let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                if obj.kind != ObjKind::Plain
                    || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
                {
                    return Err("unclean_const_spread_src");
                }
                let prop_atoms = verify_clean_spreadable_shape(self.vm, obj.shape)?;
                self.trace.add_root(v);
                if prop_atoms.is_empty() {
                    self.guard_const_obj_shape(oid, obj.shape)?;
                }
                for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                    let slot = slot_idx as u16;
                    let slot_val = self.vm.heap.get_slot(oid, slot);
                    if (obj.flags & FLAG_IS_PROTO) == 0 {
                        self.trace.add_guard(PrologueGuard::ObjSlotEq {
                            obj_oid: oid,
                            shape_id: obj.shape,
                            slot,
                            expected_bits: slot_val.bits(),
                        });
                    }
                    self.trace.add_root(slot_val);
                    self.eval_set_prop(AVal::VirtualObj(vid), atom, AVal::Const(slot_val), false)?;
                }
                Ok(())
            }
            _ => Err("unsupported_object_spread_src"),
        }
    }

    fn eval_get_elem(&mut self, obj_val: AVal, key_val: AVal) -> Result<AVal, &'static str> {
        let AVal::Const(kv) = key_val else {
            return Err("dyn_get_elem_key");
        };

        // Integer index paths (supports both inline Int and exact-integer f64)
        if let Some(i) = kv
            .as_int()
            .or_else(|| kv.as_f64().and_then(exact_i32_from_f64))
        {
            if i < 0 {
                return Err("neg_elem_idx");
            }
            let idx = i as usize;
            match obj_val {
                AVal::VirtualArray(aid) => {
                    return Ok(self.varrs[aid as usize]
                        .get(idx)
                        .copied()
                        .unwrap_or(AVal::Const(Value::UNDEFINED)));
                }
                AVal::VirtualEntries(eid) => {
                    return match self.ventries[eid as usize].get(idx).copied() {
                        Some((ksid, v)) => {
                            let pair_id = self.varrs.len() as u32;
                            self.varrs
                                .push(vec![AVal::Const(Value::from_str_id(ksid)), v]);
                            Ok(AVal::VirtualArray(pair_id))
                        }
                        None => Ok(AVal::Const(Value::UNDEFINED)),
                    };
                }
                AVal::VirtualKeys(kid) => {
                    return Ok(match self.vkeys[kid as usize].get(idx).copied() {
                        Some(ksid) => AVal::Const(Value::from_str_id(ksid)),
                        None => AVal::Const(Value::UNDEFINED),
                    });
                }
                AVal::Dyn { id, ty, sample } => {
                    let mut rty = self.refined_ty(id, ty);
                    if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                        let s = sample.ok_or("dyn_elem_no_sample")?;
                        rty = self.guard_by_sample_type(id, s)?;
                    }
                    if rty == ValueType::Array {
                        let elem_sample = sample.and_then(|s| s.as_obj_id()).and_then(|oid| {
                            let obj = self.vm.heap.objects.get(oid as usize)?;
                            if obj.kind != ObjKind::Array {
                                return None;
                            }
                            let v = *self.vm.heap.arrays.get(obj.extra as usize)?.get(idx)?;
                            if v == Value::EMPTY { None } else { Some(v) }
                        });
                        let elem_id = self.push_op(
                            IrOp::LoadDenseElem {
                                arr: id,
                                idx: idx as u32,
                            },
                            ValueType::Unknown,
                        )?;
                        return Ok(AVal::Dyn {
                            id: elem_id,
                            ty: ValueType::Unknown,
                            sample: elem_sample,
                        });
                    }
                    return Err("dyn_int_elem_non_array");
                }
                AVal::Const(sv) if sv.is_str() => {
                    let sid = sv.as_str_id().unwrap();
                    let s = self.vm.heap.str_ref(sid);
                    let ch_opt = if self.vm.heap.strings[sid as usize].is_ascii_fast() {
                        s.as_bytes().get(idx).map(|&b| {
                            Value::from_str_id(self.vm.heap.ascii_char_sids[b as usize])
                        })
                    } else {
                        s.encode_utf16().nth(idx).map(|u| {
                            let tmp = String::from_utf16_lossy(&[u]);
                            Value::from_str_id(self.alloc_str_rooted(&tmp))
                        })
                    };
                    return Ok(AVal::Const(ch_opt.unwrap_or(Value::UNDEFINED)));
                }
                _ => return Err("unsupported_int_get_elem"),
            }
        }

        // String property key paths
        if let Some(ksid) = kv.as_str_id() {
            let key_str = self.vm.heap.str_ref(ksid).to_owned();
            verify_clean_virtual_key(&key_str)?;
            if let Some(atom) = self.vm.interner.lookup(&key_str) {
                return self.eval_get_prop(obj_val, atom);
            }
            // Key does not exist in `vm.interner` at all -> guaranteed absent from every shape!
            return match obj_val {
                AVal::VirtualObj(_) => Ok(AVal::Const(Value::UNDEFINED)),
                AVal::Dyn { id, ty, sample } => {
                    let mut rty = self.refined_ty(id, ty);
                    if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                        let s = sample.ok_or("dyn_get_elem_no_sample")?;
                        rty = self.guard_by_sample_type(id, s)?;
                    }
                    match rty {
                        ValueType::PlainObj(shape_id)
                            if !self.vm.heap.shapes.get(shape_id).has_own_accessor
                                && self.vm.heap.shapes.get(shape_id).proto
                                    == self.vm.heap.object_proto
                                && !self.vm.array_or_obj_proto_has_accessor =>
                        {
                            Ok(AVal::Const(Value::UNDEFINED))
                        }
                        _ => Err("uninterned_elem_non_plain"),
                    }
                }
                AVal::Const(v) => {
                    let oid = v.as_obj_id().ok_or("uninterned_const_non_obj")?;
                    let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                    let shape = self.vm.heap.shapes.get(obj.shape);
                    if obj.kind == ObjKind::Plain
                        && !shape.has_own_accessor
                        && shape.proto == self.vm.heap.object_proto
                        && !self.vm.array_or_obj_proto_has_accessor
                    {
                        self.guard_const_obj_shape(oid, obj.shape)?;
                        Ok(AVal::Const(Value::UNDEFINED))
                    } else {
                        Err("uninterned_const_unclean")
                    }
                }
                _ => Err("uninterned_elem_unsupported"),
            };
        }

        Err("unsupported_get_elem_key")
    }

    fn eval_set_elem(
        &mut self,
        target: AVal,
        key: AVal,
        val: AVal,
    ) -> Result<(), &'static str> {
        let AVal::Const(kv) = key else {
            return Err("dyn_set_elem_key");
        };
        match target {
            AVal::VirtualObj(_) => {
                let ksid = kv.as_str_id().ok_or("non_str_virtual_obj_key")?;
                let key_str = self.vm.heap.str_ref(ksid).to_owned();
                verify_clean_virtual_key(&key_str)?;
                let atom = self.vm.interner.intern(&key_str);
                self.eval_set_prop(target, atom, val, false)
            }
            AVal::VirtualArray(aid) => {
                let i = kv.as_int().ok_or("non_int_virtual_arr_key")?;
                if i < 0 || (i as usize) >= MAX_VIRTUAL_ARRAY_LEN {
                    return Err("virtual_arr_idx_oob");
                }
                let idx = i as usize;
                let arr = &mut self.varrs[aid as usize];
                if idx >= arr.len() {
                    arr.resize(idx + 1, AVal::Const(Value::UNDEFINED));
                }
                arr[idx] = val;
                self.mat_varrs.remove(&aid);
                Ok(())
            }
            _ => Err("external_mutation"),
        }
    }

    fn eval_for_in_keys(&mut self, target: AVal) -> Result<AVal, &'static str> {
        if self.vm.array_or_obj_proto_has_accessor || !object_proto_has_no_enumerable_props(self.vm)
        {
            return Err("object_proto_dirty");
        }
        self.build_virtual_keys(target)
    }

    fn build_virtual_keys(&mut self, target: AVal) -> Result<AVal, &'static str> {
        if self.vm.array_or_obj_proto_has_accessor {
            return Err("proto_accessor");
        }
        match target {
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                    let s = sample.ok_or("keys_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                let ValueType::PlainObj(shape_id) = rty else {
                    return Err("keys_non_plain");
                };
                let prop_atoms = verify_clean_enumerable_shape(self.vm, shape_id)?;
                let mut key_sids = Vec::with_capacity(prop_atoms.len());
                for atom in prop_atoms {
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let sid = self.alloc_str_rooted(&ks);
                    key_sids.push(sid);
                }
                let kid = self.vkeys.len() as u32;
                self.vkeys.push(key_sids);
                Ok(AVal::VirtualKeys(kid))
            }
            AVal::Const(v) => {
                let oid = v.as_obj_id().ok_or("keys_const_non_obj")?;
                let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                if obj.kind != ObjKind::Plain
                    || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
                {
                    return Err("keys_const_unclean");
                }
                let prop_atoms = verify_clean_enumerable_shape(self.vm, obj.shape)?;
                self.guard_const_obj_shape(oid, obj.shape)?;
                let mut key_sids = Vec::with_capacity(prop_atoms.len());
                for atom in prop_atoms {
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let sid = self.alloc_str_rooted(&ks);
                    key_sids.push(sid);
                }
                let kid = self.vkeys.len() as u32;
                self.vkeys.push(key_sids);
                Ok(AVal::VirtualKeys(kid))
            }
            AVal::VirtualObj(vid) => {
                let shape_id = self.vobjs[vid as usize].shape;
                let prop_atoms = verify_clean_enumerable_shape(self.vm, shape_id)?;
                let mut key_sids = Vec::with_capacity(prop_atoms.len());
                for atom in prop_atoms {
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let sid = self.alloc_str_rooted(&ks);
                    key_sids.push(sid);
                }
                let kid = self.vkeys.len() as u32;
                self.vkeys.push(key_sids);
                Ok(AVal::VirtualKeys(kid))
            }
            _ => Err("keys_unsupported_target"),
        }
    }

    fn build_virtual_entries(&mut self, target: AVal) -> Result<AVal, &'static str> {
        if self.vm.array_or_obj_proto_has_accessor {
            return Err("proto_accessor");
        }
        match target {
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                    let s = sample.ok_or("entries_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                let ValueType::PlainObj(shape_id) = rty else {
                    return Err("entries_non_plain");
                };
                let prop_atoms = verify_clean_enumerable_shape(self.vm, shape_id)?;
                let sample_oid = sample.and_then(|s| s.as_obj_id());
                let mut pairs = Vec::with_capacity(prop_atoms.len());
                for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let key_sid = self.alloc_str_rooted(&ks);
                    let slot = slot_idx as u16;
                    let slot_aval = if let Some(pending) = self.lookup_pending_store(id, slot) {
                        pending
                    } else {
                        let slot_id =
                            self.push_op(IrOp::LoadSlot { obj: id, slot }, ValueType::Unknown)?;
                        let slot_sample = sample_oid.map(|oid| self.vm.heap.get_slot(oid, slot));
                        AVal::Dyn {
                            id: slot_id,
                            ty: ValueType::Unknown,
                            sample: slot_sample,
                        }
                    };
                    pairs.push((key_sid, slot_aval));
                }
                let eid = self.ventries.len() as u32;
                self.ventries.push(pairs);
                Ok(AVal::VirtualEntries(eid))
            }
            AVal::Const(v) => {
                let oid = v.as_obj_id().ok_or("entries_const_non_obj")?;
                let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                if obj.kind != ObjKind::Plain
                    || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
                {
                    return Err("entries_const_unclean");
                }
                let prop_atoms = verify_clean_enumerable_shape(self.vm, obj.shape)?;
                self.trace.add_root(v);
                if prop_atoms.is_empty() {
                    self.guard_const_obj_shape(oid, obj.shape)?;
                }
                let mut pairs = Vec::with_capacity(prop_atoms.len());
                for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                    let slot = slot_idx as u16;
                    let slot_val = self.vm.heap.get_slot(oid, slot);
                    if (obj.flags & FLAG_IS_PROTO) == 0 {
                        self.trace.add_guard(PrologueGuard::ObjSlotEq {
                            obj_oid: oid,
                            shape_id: obj.shape,
                            slot,
                            expected_bits: slot_val.bits(),
                        });
                    }
                    self.trace.add_root(slot_val);
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let key_sid = self.alloc_str_rooted(&ks);
                    pairs.push((key_sid, AVal::Const(slot_val)));
                }
                let eid = self.ventries.len() as u32;
                self.ventries.push(pairs);
                Ok(AVal::VirtualEntries(eid))
            }
            AVal::VirtualObj(vid) => {
                let shape_id = self.vobjs[vid as usize].shape;
                let prop_atoms = verify_clean_enumerable_shape(self.vm, shape_id)?;
                let slots = self.vobjs[vid as usize].slots.clone();
                let mut pairs = Vec::with_capacity(prop_atoms.len());
                for (slot_idx, atom) in prop_atoms.into_iter().enumerate() {
                    let ks = self.vm.interner.resolve(atom).to_owned();
                    let key_sid = self.alloc_str_rooted(&ks);
                    pairs.push((key_sid, slots[slot_idx]));
                }
                let eid = self.ventries.len() as u32;
                self.ventries.push(pairs);
                Ok(AVal::VirtualEntries(eid))
            }
            _ => Err("entries_unsupported_target"),
        }
    }

    fn eval_iter_init(&mut self, iterable: AVal) -> Result<AVal, &'static str> {
        let items: Vec<AVal> = match iterable {
            AVal::VirtualEntries(eid) => {
                let pairs = self.ventries[eid as usize].clone();
                let mut out = Vec::with_capacity(pairs.len());
                for (ksid, val) in pairs {
                    let pair_id = self.varrs.len() as u32;
                    self.varrs
                        .push(vec![AVal::Const(Value::from_str_id(ksid)), val]);
                    out.push(AVal::VirtualArray(pair_id));
                }
                out
            }
            AVal::VirtualKeys(kid) => self.vkeys[kid as usize]
                .iter()
                .map(|&ksid| AVal::Const(Value::from_str_id(ksid)))
                .collect(),
            AVal::VirtualArray(aid) => self.varrs[aid as usize].clone(),
            _ => return Err("non_virtual_iter_init"),
        };
        let iid = self.viters.len() as u32;
        self.viters.push(VirtualIterState { items, index: 0 });
        Ok(AVal::VirtualIter(iid))
    }

    fn eval_iter_next(&mut self, iter_val: AVal) -> Result<(AVal, bool), &'static str> {
        let AVal::VirtualIter(iid) = iter_val else {
            return Err("non_virtual_iter_next");
        };
        let it = &mut self.viters[iid as usize];
        if it.index < it.items.len() {
            let item = it.items[it.index];
            it.index += 1;
            Ok((item, false))
        } else {
            Ok((AVal::Const(Value::UNDEFINED), true))
        }
    }

    // ------------------------------------------------------------------------
    // Builtin & JS Closure Calls
    // ------------------------------------------------------------------------

    fn eval_call(
        &mut self,
        callee: AVal,
        this_arg: AVal,
        call_args: &[AVal],
        frame_depth: usize,
    ) -> Result<AVal, &'static str> {
        match callee {
            AVal::Const(fn_val) => {
                let fn_oid = fn_val.as_obj_id().ok_or("call_non_obj")?;
                let obj = *self
                    .vm
                    .heap
                    .objects
                    .get(fn_oid as usize)
                    .ok_or("bad_callee_oid")?;
                match obj.kind {
                    ObjKind::NativeFn => {
                        self.eval_native_call(fn_val, fn_oid, this_arg, call_args)
                    }
                    ObjKind::Closure => {
                        let callee_chunk = self.vm.heap.closures[obj.extra as usize].chunk_idx;
                        self.eval_js_call(
                            callee_chunk,
                            UpvalueSource::ConcreteClosure(fn_oid),
                            Some(fn_oid),
                            this_arg,
                            call_args,
                            frame_depth,
                        )
                    }
                    _ => Err("unsupported_callee_kind"),
                }
            }
            AVal::VirtualClosure(vcid) => {
                let callee_chunk = self.vclosures[vcid as usize].chunk_idx;
                self.eval_js_call(
                    callee_chunk,
                    UpvalueSource::Virtual(vcid),
                    None,
                    this_arg,
                    call_args,
                    frame_depth,
                )
            }
            _ => Err("dynamic_callee_unsupported"),
        }
    }

    fn eval_native_call(
        &mut self,
        fn_val: Value,
        fn_oid: u32,
        this_arg: AVal,
        call_args: &[AVal],
    ) -> Result<AVal, &'static str> {
        // 1. Object.entries(target)
        if fn_oid == self.vm.orig_object_entries_oid {
            let target = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return self.build_virtual_entries(target);
        }

        // 2. Object.keys(target)
        if fn_oid == self.vm.orig_object_keys_oid {
            let target = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return self.build_virtual_keys(target);
        }

        // 3. Array.isArray(target)
        if fn_oid == self.vm.orig_array_is_array_oid {
            let target = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return match target {
                AVal::VirtualArray(_) | AVal::VirtualEntries(_) | AVal::VirtualKeys(_) => {
                    Ok(AVal::Const(Value::TRUE))
                }
                AVal::VirtualObj(_)
                | AVal::VirtualClosure(_)
                | AVal::VirtualRegExp(_)
                | AVal::VirtualConcat
                | AVal::TypeofOf { .. }
                | AVal::StrLenOf { .. }
                | AVal::GuardCond { .. } => Ok(AVal::Const(Value::FALSE)),
                AVal::Const(v) => {
                    if let Some(oid) = v.as_obj_id() {
                        let o = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                        if o.kind == ObjKind::Proxy {
                            return Err("is_array_proxy");
                        }
                        Ok(AVal::Const(Value::from_bool(o.kind == ObjKind::Array)))
                    } else {
                        Ok(AVal::Const(Value::FALSE))
                    }
                }
                AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                    ValueType::Array => Ok(AVal::Const(Value::TRUE)),
                    ValueType::Unknown | ValueType::AnyObj => {
                        let s = sample.ok_or("is_array_no_sample")?;
                        let is_arr = s.as_obj_id().is_some_and(|oid| {
                            self.vm
                                .heap
                                .objects
                                .get(oid as usize)
                                .is_some_and(|o| o.kind == ObjKind::Array)
                        });
                        if is_arr {
                            verify_sample_dense_array(self.vm, s)?;
                        }
                        Ok(AVal::GuardCond {
                            pred: GuardPred::IsDenseArray {
                                val: id,
                                sample: s,
                                negate: false,
                            },
                            sample_truth: is_arr,
                        })
                    }
                    _ => Ok(AVal::Const(Value::FALSE)),
                },
                AVal::VirtualIter(_) => Err("is_array_iter"),
            };
        }

        // 4. String.prototype.startsWith(prefix[, pos])
        if fn_oid == self.vm.orig_str_starts_with_oid {
            let (AVal::Const(tv), Some(&AVal::Const(pv))) = (this_arg, call_args.first()) else {
                return Err("dyn_str_starts_with");
            };
            let (Some(tsid), Some(psid)) = (tv.as_str_id(), pv.as_str_id()) else {
                return Err("non_str_starts_with");
            };
            let pos_arg = match call_args.get(1) {
                None => None,
                Some(&AVal::Const(v)) if v.is_undefined() => None,
                Some(&AVal::Const(v)) => Some(v.as_number().ok_or("non_num_starts_with_pos")?),
                Some(_) => return Err("dyn_starts_with_pos"),
            };
            let ok = const_str_starts_with(self.vm, tsid, psid, pos_arg);
            return Ok(AVal::Const(Value::from_bool(ok)));
        }

        // 5. String.prototype.endsWith(suffix[, endPos])
        if is_orig_str_ends_with(self.vm, fn_val) {
            let (AVal::Const(tv), Some(&AVal::Const(sv))) = (this_arg, call_args.first()) else {
                return Err("dyn_str_ends_with");
            };
            let (Some(tsid), Some(ssid)) = (tv.as_str_id(), sv.as_str_id()) else {
                return Err("non_str_ends_with");
            };
            let end_arg = match call_args.get(1) {
                None => None,
                Some(&AVal::Const(v)) if v.is_undefined() => None,
                Some(&AVal::Const(v)) => Some(v.as_number().ok_or("non_num_ends_with_pos")?),
                Some(_) => return Err("dyn_ends_with_pos"),
            };
            let ok = const_str_ends_with(self.vm, tsid, ssid, end_arg);
            return Ok(AVal::Const(Value::from_bool(ok)));
        }

        // 6. String.prototype.charCodeAt([idx])
        if fn_oid == self.vm.orig_str_char_code_at_oid {
            let AVal::Const(tv) = this_arg else {
                return Err("dyn_str_char_code_at");
            };
            let tsid = tv.as_str_id().ok_or("non_str_char_code_at")?;
            let idx_f = match call_args.first() {
                None => 0.0,
                Some(&AVal::Const(v)) if v.is_undefined() => 0.0,
                Some(&AVal::Const(v)) => {
                    to_integer_or_infinity(v.as_number().ok_or("non_num_char_code_at_idx")?)
                }
                Some(_) => return Err("dyn_char_code_at_idx"),
            };
            let res = const_str_char_code_at(self.vm, tsid, idx_f);
            return Ok(AVal::Const(res));
        }

        // 7. String.prototype.indexOf(needle[, from])
        if fn_oid == self.vm.orig_str_index_of_oid {
            let (AVal::Const(tv), Some(&AVal::Const(nv))) = (this_arg, call_args.first()) else {
                return Err("dyn_str_index_of");
            };
            let (Some(tsid), Some(nsid)) = (tv.as_str_id(), nv.as_str_id()) else {
                return Err("non_str_index_of");
            };
            let from_f = match call_args.get(1) {
                None => 0.0,
                Some(&AVal::Const(v)) if v.is_undefined() => 0.0,
                Some(&AVal::Const(v)) => {
                    to_integer_or_infinity(v.as_number().ok_or("non_num_index_of_from")?)
                }
                Some(_) => return Err("dyn_index_of_from"),
            };
            let pos = const_str_index_of(self.vm, tsid, nsid, from_f);
            return Ok(AVal::Const(Value::from_int(pos)));
        }

        // 8. Number.isFinite(x) / Number.isNaN(x) / Object.is(a, b)
        if is_orig_number_is_nan(self.vm, fn_val) {
            let x = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return match x {
                AVal::Const(v) => Ok(AVal::Const(Value::from_bool(
                    v.as_number().is_some_and(f64::is_nan),
                ))),
                AVal::StrLenOf { .. }
                | AVal::VirtualObj(_)
                | AVal::VirtualArray(_)
                | AVal::VirtualEntries(_)
                | AVal::VirtualKeys(_)
                | AVal::VirtualClosure(_)
                | AVal::VirtualRegExp(_)
                | AVal::VirtualConcat
                | AVal::TypeofOf { .. }
                | AVal::GuardCond { .. } => Ok(AVal::Const(Value::FALSE)),
                AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                    ValueType::Int
                    | ValueType::Null
                    | ValueType::Undefined
                    | ValueType::Bool
                    | ValueType::Str
                    | ValueType::PlainObj(_)
                    | ValueType::Array
                    | ValueType::AnyObj
                    | ValueType::Closure(_) => Ok(AVal::Const(Value::FALSE)),
                    ValueType::Number | ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("is_nan_no_sample")?;
                        if let Some(f) = s.as_number() {
                            if f.is_nan() {
                                return Err("is_nan_sample_nan");
                            }
                            if f.is_finite() {
                                Ok(AVal::GuardCond {
                                    pred: GuardPred::FiniteNumber {
                                        val: id,
                                        negate: true,
                                    },
                                    sample_truth: false,
                                })
                            } else {
                                Err("is_nan_sample_inf")
                            }
                        } else {
                            self.guard_by_sample_type(id, s)?;
                            Ok(AVal::Const(Value::FALSE))
                        }
                    }
                },
                AVal::VirtualIter(_) => Err("is_nan_iter"),
            };
        }

        if is_orig_object_is(self.vm, fn_val) {
            let a = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            let b = call_args
                .get(1)
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            if let (AVal::Const(va), AVal::Const(vb)) = (a, b) {
                return Ok(AVal::Const(Value::from_bool(same_value(self.vm, va, vb))));
            }
            if let (AVal::Dyn { id, ty, sample }, AVal::Const(c))
            | (AVal::Const(c), AVal::Dyn { id, ty, sample }) = (a, b)
            {
                let rty = self.refined_ty(id, ty);
                // `Object.is(x, -0)` — exact check used in Convex `isSpecial(n)`!
                if c.bits() == (-0.0f64).to_bits() {
                    return match rty {
                        ValueType::Int
                        | ValueType::Null
                        | ValueType::Undefined
                        | ValueType::Bool
                        | ValueType::Str
                        | ValueType::PlainObj(_)
                        | ValueType::Array
                        | ValueType::AnyObj
                        | ValueType::Closure(_) => Ok(AVal::Const(Value::FALSE)),
                        ValueType::Number | ValueType::Unknown | ValueType::JsonPrim => {
                            let s = sample.ok_or("object_is_neg0_no_sample")?;
                            let eq = s.bits() == (-0.0f64).to_bits();
                            Ok(AVal::GuardCond {
                                pred: GuardPred::EqBits {
                                    val: id,
                                    expected_bits: (-0.0f64).to_bits(),
                                    can_negate: true,
                                    negate: false,
                                },
                                sample_truth: eq,
                            })
                        }
                    };
                }
                if c.is_null() || c.is_undefined() || c.is_bool() || c.is_obj() {
                    return self.eval_strict_eq(a, b, false);
                }
            }
            return Err("unsupported_object_is");
        }

        if is_orig_number_is_finite(self.vm, fn_val) {
            let x = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return match x {
                AVal::Const(v) => Ok(AVal::Const(Value::from_bool(
                    v.as_number().is_some_and(f64::is_finite),
                ))),
                AVal::StrLenOf { .. } => Ok(AVal::Const(Value::TRUE)),
                AVal::Dyn { id, ty, sample } => match self.refined_ty(id, ty) {
                    ValueType::Int => Ok(AVal::Const(Value::TRUE)),
                    ValueType::Number | ValueType::Unknown | ValueType::JsonPrim => {
                        let s = sample.ok_or("is_finite_no_sample")?;
                        let is_fin = s.as_number().is_some_and(f64::is_finite);
                        Ok(AVal::GuardCond {
                            pred: GuardPred::FiniteNumber {
                                val: id,
                                negate: false,
                            },
                            sample_truth: is_fin,
                        })
                    }
                    _ => Ok(AVal::Const(Value::FALSE)),
                },
                AVal::VirtualObj(_)
                | AVal::VirtualArray(_)
                | AVal::VirtualEntries(_)
                | AVal::VirtualKeys(_)
                | AVal::VirtualClosure(_)
                | AVal::VirtualRegExp(_)
                | AVal::VirtualConcat
                | AVal::TypeofOf { .. }
                | AVal::GuardCond { .. } => Ok(AVal::Const(Value::FALSE)),
                AVal::VirtualIter(_) => Err("is_finite_iter"),
            };
        }

        // 9. Object.getPrototypeOf(target)
        if is_orig_object_get_proto(self.vm, fn_val) {
            let target = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            let proto_oid = match target {
                AVal::Dyn { id, ty, sample } => {
                    let mut rty = self.refined_ty(id, ty);
                    if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                        let s = sample.ok_or("get_proto_no_sample")?;
                        rty = self.guard_by_sample_type(id, s)?;
                    }
                    match rty {
                        ValueType::PlainObj(shape_id) => self.vm.heap.shapes.get(shape_id).proto,
                        ValueType::Array => self.vm.heap.array_proto,
                        ValueType::Str => self.vm.heap.string_proto,
                        ValueType::Number | ValueType::Int => self.vm.heap.number_proto,
                        ValueType::Bool => self.vm.heap.boolean_proto,
                        _ => return Err("get_proto_unsupported_ty"),
                    }
                }
                AVal::VirtualObj(vid) => {
                    let sh = self.vobjs[vid as usize].shape;
                    self.vm.heap.shapes.get(sh).proto
                }
                AVal::VirtualArray(_) | AVal::VirtualEntries(_) | AVal::VirtualKeys(_) => {
                    self.vm.heap.array_proto
                }
                AVal::Const(v) => {
                    if let Some(oid) = v.as_obj_id() {
                        let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                        if obj.kind == ObjKind::Proxy {
                            return Err("get_proto_proxy");
                        }
                        self.guard_const_obj_shape(oid, obj.shape)?;
                        self.vm.heap.shapes.get(obj.shape).proto
                    } else if v.is_str() {
                        self.vm.heap.string_proto
                    } else if v.is_number() {
                        self.vm.heap.number_proto
                    } else if v.is_bool() {
                        self.vm.heap.boolean_proto
                    } else {
                        return Err("get_proto_nullish");
                    }
                }
                _ => return Err("get_proto_unsupported"),
            };
            let res = if proto_oid == INVALID_OBJ {
                Value::NULL
            } else {
                let pv = Value::from_obj_id(proto_oid);
                self.trace.add_root(pv);
                pv
            };
            return Ok(AVal::Const(res));
        }

        // 10. Object.hasOwn(target, key) / Object.prototype.hasOwnProperty(key)
        if is_orig_object_has_own(self.vm, fn_val) {
            let target = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            let key = call_args
                .get(1)
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return self.eval_has_own(target, key);
        }
        if is_orig_obj_has_own_prop(self.vm, fn_val) {
            let key = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            return self.eval_has_own(this_arg, key);
        }

        // 11. Array.prototype.sort([compareFn]) at COMPILE TIME on VirtualEntries / VirtualKeys / VirtualArray!
        if is_orig_array_sort(self.vm, fn_val) {
            if self.vm.array_or_obj_proto_has_accessor {
                return Err("array_sort_proto_accessor");
            }
            return self.eval_virtual_sort(this_arg, call_args);
        }

        // 12. Array.prototype.map(cb)
        if is_orig_array_map(self.vm, fn_val) {
            if self.vm.array_or_obj_proto_has_accessor
                || self.vm.has_sparse_arrays != 0
                || !self.vm.heap.array_sparse_lengths.is_empty()
            {
                return Err("array_map_unclean");
            }
            let ok_argc = call_args.len() == 1
                || (call_args.len() == 2
                    && matches!(call_args[1], AVal::Const(v) if v.is_undefined()));
            if !ok_argc {
                return Err("array_map_this_arg");
            }
            let AVal::Dyn { id: arr_id, ty, sample } = this_arg else {
                return Err("array_map_non_dyn_recv");
            };
            let mut rty = self.refined_ty(arr_id, ty);
            if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                let s = sample.ok_or("array_map_no_sample")?;
                rty = self.guard_by_sample_type(arr_id, s)?;
            }
            if rty != ValueType::Array {
                return Err("array_map_non_array");
            }
            let cb = call_args[0];
            if let Some(extra_args) = self.match_self_map_callback(cb)? {
                if !self.pending_stores.is_empty() {
                    return Err("external_mutation");
                }
                let prim_mode = self.trace.prim_identity_mode;
                let res_id = self.push_op(
                    IrOp::MapDenseArraySelf {
                        arr: arr_id,
                        prim_mode,
                        extra_args,
                    },
                    ValueType::Array,
                )?;
                self.refined_types.insert(res_id, ValueType::Array);
                return Ok(AVal::Dyn {
                    id: res_id,
                    ty: ValueType::Array,
                    sample: None,
                });
            }
            if crate::apex_debug() {
                if let AVal::VirtualClosure(vcid) = cb {
                    let cc = self.vclosures[vcid as usize].chunk_idx;
                    let ch = &self.vm.program.chunks[cc as usize];
                    eprintln!(
                        "[APEX] map_cb_reject cb_chunk={cc} params={} code_len={} ops={:?}",
                        ch.param_count,
                        ch.code.len(),
                        ch.code.iter().map(|i| i.op).collect::<Vec<_>>()
                    );
                } else {
                    eprintln!("[APEX] map_cb_reject non-virtual cb");
                }
            }
            return Err("array_map_unsupported_cb");
        }

        // 13. RegExp.prototype.test(str) for pure (non-global, non-sticky) built-in RegExp!
        if self.vm.orig_regexp_test_oid != INVALID_OBJ && fn_oid == self.vm.orig_regexp_test_oid {
            if self.vm.heap.max_regexp_steps != 0 {
                return Err("regexp_step_limit_active");
            }
            let re_oid = match this_arg {
                AVal::Const(rv) => {
                    let oid = rv.as_obj_id().ok_or("regexp_test_non_obj")?;
                    let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_re_oid")?;
                    if obj.kind != ObjKind::RegExp
                        || obj.shape != self.vm.heap.regexp_root_shape
                        || (obj.flags & (FLAG_HAS_OWN_META | FLAG_FROZEN)) != 0
                    {
                        return Err("regexp_test_unclean_receiver");
                    }
                    self.guard_const_obj_shape(oid, obj.shape)?;
                    oid
                }
                AVal::VirtualRegExp(oid) => oid,
                _ => return Err("regexp_test_dyn_receiver"),
            };
            let re_ex = self.vm.heap.objects[re_oid as usize].extra as usize;
            let flags_is_stateful = self
                .vm
                .heap
                .regexps
                .get(re_ex)
                .map(|r| r.flags.contains('g') || r.flags.contains('y'))
                .unwrap_or(true);
            if flags_is_stateful {
                return Err("regexp_test_stateful");
            }
            let re_val = Value::from_obj_id(re_oid);
            self.trace.add_root(re_val);

            let input = call_args
                .first()
                .copied()
                .unwrap_or(AVal::Const(Value::UNDEFINED));
            match input {
                AVal::Const(sv) if sv.is_str() => {
                    let r = kodra_vm::jit_fastpaths::jit_regexp_test_fast(
                        self.vm as *mut Vm,
                        re_val.bits(),
                        sv.bits(),
                    );
                    if r == Value::TRUE.bits() {
                        return Ok(AVal::Const(Value::TRUE));
                    } else if r == Value::FALSE.bits() {
                        return Ok(AVal::Const(Value::FALSE));
                    } else {
                        return Err("regexp_test_slow");
                    }
                }
                AVal::Dyn { id, ty, sample } => {
                    let mut rty = self.refined_ty(id, ty);
                    if matches!(rty, ValueType::Unknown | ValueType::JsonPrim) {
                        let s = sample.ok_or("regexp_test_no_sample")?;
                        if !s.is_str() {
                            return Err("regexp_test_non_str");
                        }
                        self.emit_guard_type(id, ValueType::Str)?;
                        rty = ValueType::Str;
                    }
                    if rty != ValueType::Str {
                        return Err("regexp_test_non_str");
                    }
                    let s = sample.ok_or("regexp_test_no_sample")?;
                    if !s.is_str() {
                        return Err("regexp_test_non_str");
                    }
                    let r = kodra_vm::jit_fastpaths::jit_regexp_test_fast(
                        self.vm as *mut Vm,
                        re_val.bits(),
                        s.bits(),
                    );
                    let sample_truth = if r == Value::TRUE.bits() {
                        true
                    } else if r == Value::FALSE.bits() {
                        false
                    } else {
                        return Err("regexp_test_slow");
                    };
                    return Ok(AVal::GuardCond {
                        pred: GuardPred::RegExpTest {
                            re_oid,
                            val: id,
                            negate: false,
                        },
                        sample_truth,
                    });
                }
                _ => return Err("regexp_test_unsupported_arg"),
            }
        }

        Err("unsupported_native_call")
    }

    /// Compile-time stable sort of `VirtualEntries`, `VirtualKeys`, or `VirtualArray` of `Const`
    /// strings, mutating the virtual collection in place and returning `this_arg` (`0` runtime ops!).
    fn eval_virtual_sort(
        &mut self,
        this_arg: AVal,
        call_args: &[AVal],
    ) -> Result<AVal, &'static str> {
        let cmp_opt = match call_args.first().copied() {
            None => None,
            Some(AVal::Const(v)) if v.is_undefined() => None,
            Some(cmp) => Some(cmp),
        };

        // Case A: default JS UTF-16 lexicographical sort (`argc == 0` or `undefined` comparator).
        if cmp_opt.is_none() {
            match this_arg {
                AVal::VirtualKeys(kid) => {
                    let vm_ref = &*self.vm;
                    self.vkeys[kid as usize].sort_by(|&a, &b| {
                        vm_ref
                            .heap
                            .str_ref(a)
                            .encode_utf16()
                            .cmp(vm_ref.heap.str_ref(b).encode_utf16())
                    });
                    return Ok(this_arg);
                }
                AVal::VirtualArray(aid) => {
                    let all_str = self.varrs[aid as usize]
                        .iter()
                        .all(|e| matches!(e, AVal::Const(v) if v.is_str()));
                    if !all_str {
                        return Err("sort_default_non_str_arr");
                    }
                    let vm_ref = &*self.vm;
                    self.varrs[aid as usize].sort_by(|&a, &b| {
                        let AVal::Const(va) = a else { unreachable!() };
                        let AVal::Const(vb) = b else { unreachable!() };
                        vm_ref
                            .heap
                            .str_ref(va.as_str_id().unwrap())
                            .encode_utf16()
                            .cmp(vm_ref.heap.str_ref(vb.as_str_id().unwrap()).encode_utf16())
                    });
                    self.mat_varrs.remove(&aid);
                    return Ok(this_arg);
                }
                AVal::VirtualEntries(eid) => {
                    // JS default `[k, v].toString()` is `k + "," + v`. When all keys are distinct
                    // and no key contains `,`, comparing `k + ","` in UTF-16 is 100% independent of `v`!
                    for &(ksid, _) in &self.ventries[eid as usize] {
                        if self.vm.heap.str_ref(ksid).contains(',') {
                            return Err("sort_entries_default_comma_key");
                        }
                    }
                    let vm_ref = &*self.vm;
                    self.ventries[eid as usize].sort_by(|&(ka, _), &(kb, _)| {
                        let ia = vm_ref
                            .heap
                            .str_ref(ka)
                            .encode_utf16()
                            .chain(std::iter::once(b',' as u16));
                        let ib = vm_ref
                            .heap
                            .str_ref(kb)
                            .encode_utf16()
                            .chain(std::iter::once(b',' as u16));
                        ia.cmp(ib)
                    });
                    return Ok(this_arg);
                }
                _ => return Err("sort_non_virtual"),
            }
        }

        // Case B: user-supplied JS comparator closure (e.g. `([k1, _v1], [k2, _v2]) => ...`).
        let cmp_fn = cmp_opt.unwrap();
        let (cmp_chunk, cmp_uv, cmp_oid) = match cmp_fn {
            AVal::VirtualClosure(vcid) => (
                self.vclosures[vcid as usize].chunk_idx,
                UpvalueSource::Virtual(vcid),
                None,
            ),
            AVal::Const(v) => {
                let oid = v.as_obj_id().ok_or("sort_cmp_non_obj")?;
                let o = *self
                    .vm
                    .heap
                    .objects
                    .get(oid as usize)
                    .ok_or("bad_cmp_oid")?;
                if o.kind != ObjKind::Closure {
                    return Err("sort_cmp_not_closure");
                }
                let cid = self.vm.heap.closures[o.extra as usize].chunk_idx;
                (cid, UpvalueSource::ConcreteClosure(oid), Some(oid))
            }
            _ => return Err("sort_cmp_unsupported"),
        };

        // Helper running `cmp_fn(a, b)` purely at compile time; rejects if ANY runtime IR op is
        // emitted or if result is not a compile-time `Const(Number)`.
        let eval_cmp_pair = |spec: &mut Self, a: AVal, b: AVal| -> Result<std::cmp::Ordering, &'static str> {
            let ops_before = spec.trace.ops.len();
            let vobjs_before = spec.vobjs.len();
            let varrs_before = spec.varrs.len();
            let viters_before = spec.viters.len();
            let ret = spec.eval_frame(
                cmp_chunk,
                cmp_uv,
                cmp_oid,
                Some(AVal::Const(Value::UNDEFINED)),
                &[a, b],
                1,
            )?;
            // Reclaim temporary virtual containers created inside the pure comparator.
            spec.vobjs.truncate(vobjs_before);
            spec.varrs.truncate(varrs_before);
            spec.viters.truncate(viters_before);
            if spec.trace.ops.len() != ops_before {
                return Err("sort_cmp_emitted_ir");
            }
            let AVal::Const(rv) = ret else {
                return Err("sort_cmp_non_const");
            };
            let n = rv.as_number().ok_or("sort_cmp_non_num")?;
            if n < 0.0 {
                Ok(std::cmp::Ordering::Less)
            } else if n > 0.0 {
                Ok(std::cmp::Ordering::Greater)
            } else {
                Ok(std::cmp::Ordering::Equal)
            }
        };

        // Stable bottom-up merge sort on index permutation `order = [0..n]`.
        let stable_merge_sort = |spec: &mut Self,
                                 n: usize,
                                 mk_arg: &dyn Fn(&mut Self, usize) -> AVal|
         -> Result<Vec<usize>, &'static str> {
            let mut order: Vec<usize> = (0..n).collect();
            let mut buf = vec![0usize; n];
            let mut width = 1usize;
            while width < n {
                let mut left = 0usize;
                while left < n {
                    let mid = (left + width).min(n);
                    let right = (left + 2 * width).min(n);
                    let mut i = left;
                    let mut j = mid;
                    let mut k = left;
                    while i < mid && j < right {
                        let va = mk_arg(spec, order[i]);
                        let vb = mk_arg(spec, order[j]);
                        let ord = eval_cmp_pair(spec, va, vb)?;
                        if ord != std::cmp::Ordering::Greater {
                            buf[k] = order[i];
                            i += 1;
                        } else {
                            buf[k] = order[j];
                            j += 1;
                        }
                        k += 1;
                    }
                    while i < mid {
                        buf[k] = order[i];
                        i += 1;
                        k += 1;
                    }
                    while j < right {
                        buf[k] = order[j];
                        j += 1;
                        k += 1;
                    }
                    order[left..right].copy_from_slice(&buf[left..right]);
                    left += 2 * width;
                }
                width *= 2;
            }
            Ok(order)
        };

        match this_arg {
            AVal::VirtualEntries(eid) => {
                let orig = self.ventries[eid as usize].clone();
                let n = orig.len();
                if n <= 1 {
                    return Ok(this_arg);
                }
                // Pass an opaque `Dyn { sample: None }` for `_v` so any comparator that reads
                // runtime slot values immediately fails instead of silently sorting on stale data!
                let mk_arg = |spec: &mut Self, idx: usize| -> AVal {
                    let (ksid, v) = orig[idx];
                    let opaque_v = match v {
                        AVal::Const(cv) => AVal::Const(cv),
                        AVal::Dyn { id, .. } => AVal::Dyn {
                            id,
                            ty: ValueType::Unknown,
                            sample: None,
                        },
                        _ => AVal::Dyn {
                            id: IrId(0),
                            ty: ValueType::Unknown,
                            sample: None,
                        },
                    };
                    let pid = spec.varrs.len() as u32;
                    spec.varrs
                        .push(vec![AVal::Const(Value::from_str_id(ksid)), opaque_v]);
                    AVal::VirtualArray(pid)
                };
                let order = stable_merge_sort(self, n, &mk_arg)?;
                let sorted: Vec<(u32, AVal)> = order.into_iter().map(|i| orig[i]).collect();
                self.ventries[eid as usize] = sorted;
                Ok(this_arg)
            }
            AVal::VirtualKeys(kid) => {
                let orig = self.vkeys[kid as usize].clone();
                let n = orig.len();
                if n <= 1 {
                    return Ok(this_arg);
                }
                let mk_arg = |_spec: &mut Self, idx: usize| -> AVal {
                    AVal::Const(Value::from_str_id(orig[idx]))
                };
                let order = stable_merge_sort(self, n, &mk_arg)?;
                self.vkeys[kid as usize] = order.into_iter().map(|i| orig[i]).collect();
                Ok(this_arg)
            }
            AVal::VirtualArray(aid) => {
                let orig = self.varrs[aid as usize].clone();
                let n = orig.len();
                if n <= 1 {
                    return Ok(this_arg);
                }
                if !orig.iter().all(|e| matches!(e, AVal::Const(_))) {
                    return Err("sort_varr_non_const");
                }
                let mk_arg = |_spec: &mut Self, idx: usize| -> AVal { orig[idx] };
                let order = stable_merge_sort(self, n, &mk_arg)?;
                self.varrs[aid as usize] = order.into_iter().map(|i| orig[i]).collect();
                self.mat_varrs.remove(&aid);
                Ok(this_arg)
            }
            _ => Err("sort_non_virtual"),
        }
    }

    fn eval_has_own(&mut self, target: AVal, key: AVal) -> Result<AVal, &'static str> {
        let AVal::Const(kv) = key else {
            return Err("dyn_has_own_key");
        };
        let ksid = kv.as_str_id().ok_or("non_str_has_own_key")?;
        let key_str = self.vm.heap.str_ref(ksid).to_owned();
        verify_clean_virtual_key(&key_str)?;
        let atom_opt = self.vm.interner.lookup(&key_str);

        match target {
            AVal::VirtualObj(vid) => {
                let shape_id = self.vobjs[vid as usize].shape;
                let has = atom_opt
                    .is_some_and(|a| self.vm.heap.shapes.get(shape_id).lookup(a).is_some());
                Ok(AVal::Const(Value::from_bool(has)))
            }
            AVal::Dyn { id, ty, sample } => {
                let mut rty = self.refined_ty(id, ty);
                if matches!(rty, ValueType::Unknown | ValueType::AnyObj) {
                    let s = sample.ok_or("has_own_no_sample")?;
                    rty = self.guard_by_sample_type(id, s)?;
                }
                let ValueType::PlainObj(shape_id) = rty else {
                    return Err("has_own_non_plain");
                };
                let has = atom_opt
                    .is_some_and(|a| self.vm.heap.shapes.get(shape_id).lookup(a).is_some());
                Ok(AVal::Const(Value::from_bool(has)))
            }
            AVal::Const(v) => {
                let oid = v.as_obj_id().ok_or("has_own_const_non_obj")?;
                let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_oid")?;
                if obj.kind != ObjKind::Plain
                    || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
                {
                    return Err("has_own_const_unclean");
                }
                self.guard_const_obj_shape(oid, obj.shape)?;
                let has = atom_opt
                    .is_some_and(|a| self.vm.heap.shapes.get(obj.shape).lookup(a).is_some());
                Ok(AVal::Const(Value::from_bool(has)))
            }
            _ => Err("has_own_unsupported_target"),
        }
    }

    /// Verify that `cb` is either `root_chunk_idx` directly or a pure 1- or 2-arg passthrough
    /// wrapper `(v[, i]) => root_fn(v, extra_args...)` (such as Convex's
    /// `(value, i) => convexToJsonInternal(value, originalValue, context + \`[${i}]\`, false)`),
    /// returning the materialized `extra_args` (empty for 1-arg `jsonToConvex`).
    fn match_self_map_callback(&mut self, cb: AVal) -> Result<Option<Vec<IrId>>, &'static str> {
        let (cb_chunk, uv_source) = match cb {
            AVal::Const(v) => {
                let Some(oid) = v.as_obj_id() else {
                    return Ok(None);
                };
                let obj = *self.vm.heap.objects.get(oid as usize).ok_or("bad_cb_oid")?;
                if obj.kind != ObjKind::Closure {
                    return Ok(None);
                }
                let cid = self.vm.heap.closures[obj.extra as usize].chunk_idx;
                if cid == self.root_chunk_idx {
                    return Ok(Some(Vec::new()));
                }
                (cid, UpvalueSource::ConcreteClosure(oid))
            }
            AVal::VirtualClosure(vcid) => {
                let cid = self.vclosures[vcid as usize].chunk_idx;
                if cid == self.root_chunk_idx {
                    return Ok(Some(Vec::new()));
                }
                (cid, UpvalueSource::Virtual(vcid))
            }
            _ => return Ok(None),
        };

        let (code_len, max_regs, param_count) = {
            let Some(ch) = self.vm.program.chunks.get(cb_chunk as usize) else {
                return Ok(None);
            };
            if ch.is_async
                || ch.is_generator
                || ch.is_class_ctor
                || ch.is_derived_ctor
                || ch.has_rest_param
                || ch.uses_arguments
                || ch.param_count == 0
                || ch.param_count > 2
                || ch.code.is_empty()
                || ch.code.len() > MAX_CALLBACK_STEPS
            {
                return Ok(None);
            }
            (ch.code.len(), ch.max_regs as usize, ch.param_count as usize)
        };

        #[derive(Clone, Copy)]
        enum CbVal {
            Empty,
            Arg0,
            Arg1Index,
            RootFn,
            Const(Value),
            ConstStr,
            Captured(AVal),
            PureStr,
            CallResult,
            Other,
        }

        enum CbExtra {
            Const(Value),
            Captured(AVal),
            ErasedStr,
        }

        let reg_count = max_regs.max(param_count).max(1);
        let mut regs = vec![CbVal::Other; reg_count];
        regs[0] = CbVal::Arg0;
        if param_count >= 2 {
            regs[1] = CbVal::Arg1Index;
        }
        let mut called_once = false;
        let mut pending_global_guards: Vec<(u32, Value)> = Vec::new();
        let mut pending_obj_slot_guards: Vec<(u32, u32, u16, Value)> = Vec::new();
        let mut pure_str_captures: Vec<AVal> = Vec::new();
        let mut call_extras: Vec<CbExtra> = Vec::new();

        for pc in 0..code_len {
            let ins = self.vm.program.chunks[cb_chunk as usize].code[pc];
            match ins.op {
                Op::Move => {
                    regs[ins.dst as usize] = regs[ins.a as usize];
                }
                Op::LoadUndefined => regs[ins.dst as usize] = CbVal::Const(Value::UNDEFINED),
                Op::LoadNull => regs[ins.dst as usize] = CbVal::Const(Value::NULL),
                Op::LoadBool => {
                    regs[ins.dst as usize] = CbVal::Const(Value::from_bool(ins.flags != 0))
                }
                Op::LoadInt => regs[ins.dst as usize] = CbVal::Const(Value::from_int(ins.get_i32())),
                Op::Not => {
                    let CbVal::Const(v) = regs[ins.a as usize] else {
                        return Ok(None);
                    };
                    regs[ins.dst as usize] = CbVal::Const(Value::from_bool(!self.vm.is_truthy(v)));
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let Some(c) = self.vm.program.chunks[cb_chunk as usize].consts.get(ci) else {
                        return Ok(None);
                    };
                    regs[ins.dst as usize] = match c {
                        Constant::Float(f) => CbVal::Const(Value::from_f64(*f)),
                        Constant::Str(_) => CbVal::ConstStr,
                        _ => return Ok(None),
                    };
                }
                Op::CloseUpvalues => {}
                Op::LoadSuperCtor => match ins.flags {
                    5 => regs[ins.dst as usize] = CbVal::Empty,
                    9 => {
                        if matches!(regs[ins.a as usize], CbVal::Empty) {
                            return Ok(None);
                        }
                        regs[ins.dst as usize] = regs[ins.a as usize];
                    }
                    _ => return Ok(None),
                },
                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    let Some(v) = self.vm.get_global(atom) else {
                        return Ok(None);
                    };
                    if self.vm.global_obj != INVALID_OBJ
                        && self.vm.heap.accessors.contains_key(&(self.vm.global_obj, atom))
                    {
                        return Ok(None);
                    }
                    pending_global_guards.push((atom.0, v));
                    if self.is_root_closure_val(AVal::Const(v)) {
                        regs[ins.dst as usize] = CbVal::RootFn;
                    } else {
                        regs[ins.dst as usize] = CbVal::Const(v);
                    }
                }
                Op::GetUpvalue => {
                    let Ok(uv_val) = self.resolve_upvalue(uv_source, ins.a as usize) else {
                        return Ok(None);
                    };
                    if self.is_root_closure_val(uv_val) {
                        regs[ins.dst as usize] = CbVal::RootFn;
                    } else {
                        regs[ins.dst as usize] = CbVal::Captured(uv_val);
                    }
                }
                Op::GetProp => {
                    let obj_v = match regs[ins.a as usize] {
                        CbVal::Const(v) | CbVal::Captured(AVal::Const(v)) => v,
                        _ => return Ok(None),
                    };
                    let Some(oid) = obj_v.as_obj_id() else {
                        return Ok(None);
                    };
                    let Some(atom) = self.vm.program.chunks[cb_chunk as usize]
                        .prop_ics
                        .get(ins.b as usize)
                        .map(|ic| ic.atom)
                    else {
                        return Ok(None);
                    };
                    let Some(obj) = self.vm.heap.objects.get(oid as usize).copied() else {
                        return Ok(None);
                    };
                    if matches!(obj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                        return Ok(None);
                    }
                    let shape = self.vm.heap.shapes.get(obj.shape);
                    if self.vm.heap.accessors.contains_key(&(oid, atom))
                        || ((obj.flags & FLAG_IS_PROTO) == 0 && shape.has_own_accessor)
                    {
                        return Ok(None);
                    }
                    let Some(slot) = shape.lookup(atom) else {
                        return Ok(None);
                    };
                    let slot_val = self.vm.heap.get_slot(oid, slot);
                    if (obj.flags & FLAG_IS_PROTO) == 0 {
                        pending_obj_slot_guards.push((oid, obj.shape, slot, slot_val));
                    }
                    if self.is_root_closure_val(AVal::Const(slot_val)) {
                        regs[ins.dst as usize] = CbVal::RootFn;
                    } else {
                        regs[ins.dst as usize] = CbVal::Const(slot_val);
                    }
                }
                Op::ConcatStr => {
                    let start = ins.a as usize;
                    let count = ins.b as usize;
                    for i in 0..count {
                        match regs[start + i] {
                            CbVal::ConstStr | CbVal::Arg1Index | CbVal::PureStr => {}
                            CbVal::Const(v)
                                if v.is_str()
                                    || v.is_number()
                                    || v.is_bool()
                                    || v.is_null()
                                    || v.is_undefined() => {}
                            CbVal::Captured(av) => pure_str_captures.push(av),
                            _ => return Ok(None),
                        }
                    }
                    regs[ins.dst as usize] = CbVal::PureStr;
                }
                Op::Add => {
                    let la = regs[ins.a as usize];
                    let rb = regs[ins.b as usize];
                    let has_str = matches!(la, CbVal::ConstStr | CbVal::PureStr)
                        || matches!(rb, CbVal::ConstStr | CbVal::PureStr)
                        || matches!(la, CbVal::Const(v) if v.is_str())
                        || matches!(rb, CbVal::Const(v) if v.is_str());
                    if !has_str {
                        return Ok(None);
                    }
                    for part in [la, rb] {
                        match part {
                            CbVal::ConstStr | CbVal::Arg1Index | CbVal::PureStr => {}
                            CbVal::Const(v)
                                if v.is_str()
                                    || v.is_number()
                                    || v.is_bool()
                                    || v.is_null()
                                    || v.is_undefined() => {}
                            CbVal::Captured(av) => pure_str_captures.push(av),
                            _ => return Ok(None),
                        }
                    }
                    regs[ins.dst as usize] = CbVal::PureStr;
                }
                Op::Call => {
                    let argc = ins.flags as usize;
                    if called_once
                        || argc == 0
                        || argc > 4
                        || !matches!(regs[ins.a as usize], CbVal::RootFn)
                        || !matches!(regs[ins.b as usize], CbVal::Arg0)
                    {
                        return Ok(None);
                    }
                    call_extras.clear();
                    for k in 1..argc {
                        match regs[ins.b as usize + k] {
                            CbVal::Const(v) => call_extras.push(CbExtra::Const(v)),
                            CbVal::Captured(av) => call_extras.push(CbExtra::Captured(av)),
                            CbVal::PureStr => call_extras.push(CbExtra::ErasedStr),
                            _ => return Ok(None),
                        }
                    }
                    called_once = true;
                    regs[ins.dst as usize] = CbVal::CallResult;
                }
                Op::Return => {
                    if called_once && matches!(regs[ins.a as usize], CbVal::CallResult) {
                        for cap in pure_str_captures {
                            self.verify_pure_str_part(cap)?;
                        }
                        for (atom_id, v) in pending_global_guards {
                            self.trace.add_guard(PrologueGuard::GlobalEq {
                                atom_id,
                                expected_bits: v.bits(),
                            });
                            self.trace.add_root(v);
                        }
                        for (obj_oid, shape_id, slot, slot_val) in pending_obj_slot_guards {
                            self.trace.add_guard(PrologueGuard::ObjSlotEq {
                                obj_oid,
                                shape_id,
                                slot,
                                expected_bits: slot_val.bits(),
                            });
                            self.trace.add_root(Value::from_obj_id(obj_oid));
                            self.trace.add_root(slot_val);
                        }
                        let mut mat_extras = Vec::with_capacity(call_extras.len());
                        for (j, ex) in call_extras.into_iter().enumerate() {
                            let arg_pos = (j + 1) as u8;
                            match ex {
                                CbExtra::Const(v) => mat_extras.push(self.emit_const(v)?),
                                CbExtra::Captured(AVal::VirtualConcat) | CbExtra::ErasedStr => {
                                    self.trace.erased_str_args_mask |= 1u8 << arg_pos;
                                    let empty_sid = self.alloc_str_rooted("");
                                    mat_extras
                                        .push(self.emit_const(Value::from_str_id(empty_sid))?);
                                }
                                CbExtra::Captured(av) => {
                                    mat_extras.push(self.materialize(av)?);
                                }
                            }
                        }
                        return Ok(Some(mat_extras));
                    }
                    return Ok(None);
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    fn is_root_closure_val(&self, v: AVal) -> bool {
        match v {
            AVal::Const(val) => val.as_obj_id().is_some_and(|oid| {
                self.vm.heap.objects.get(oid as usize).is_some_and(|o| {
                    o.kind == ObjKind::Closure
                        && self
                            .vm
                            .heap
                            .closures
                            .get(o.extra as usize)
                            .is_some_and(|c| c.chunk_idx == self.root_chunk_idx)
                })
            }),
            AVal::VirtualClosure(vcid) => {
                self.vclosures[vcid as usize].chunk_idx == self.root_chunk_idx
            }
            _ => false,
        }
    }

    fn eval_js_call(
        &mut self,
        callee_chunk: u32,
        uv_source: UpvalueSource,
        callee_oid: Option<u32>,
        this_arg: AVal,
        call_args: &[AVal],
        frame_depth: usize,
    ) -> Result<AVal, &'static str> {
        // Recursive self-call (unless calling a DIFFERENT concrete `this` instance of a class
        // method, e.g. nested `z.object({ meta: z.object({...}) })` — which we inline cleanly!).
        let is_distinct_const_this = matches!(this_arg, AVal::Const(v) if v.is_obj() && v.bits() != self.entry_this_bits);
        if callee_chunk == self.root_chunk_idx && !is_distinct_const_this {
            if call_args.is_empty() || call_args.len() > 4 {
                return Err("unsupported_self_call_arity");
            }
            let a0 = call_args[0];
            if self.trace.prim_identity_mode == PRIM_ID_JSON
                && call_args.len() == 1
                && self.is_known_json_prim(a0)
            {
                return Ok(a0);
            }
            let a0_id = self.materialize(a0)?;
            let mut extra_ids = Vec::with_capacity(call_args.len() - 1);
            for (j, &arg) in call_args[1..].iter().enumerate() {
                let arg_pos = (j + 1) as u8;
                if matches!(arg, AVal::VirtualConcat) {
                    // Dead error-context string (`context + "." + k`): pass `""` and record in
                    // `erased_str_args_mask` so `compile_for_key` enforces zero-observation soundness!
                    self.trace.erased_str_args_mask |= 1u8 << arg_pos;
                    let empty_sid = self.alloc_str_rooted("");
                    extra_ids.push(self.emit_const(Value::from_str_id(empty_sid))?);
                } else {
                    extra_ids.push(self.materialize(arg)?);
                }
            }
            if !self.pending_stores.is_empty() {
                return Err("external_mutation");
            }
            let res_id = if self.trace.prim_identity_mode == PRIM_ID_SAFE_JSON {
                self.push_op(
                    IrOp::SelfCallOrSafeJsonPrim {
                        val: a0_id,
                        extra_args: extra_ids,
                    },
                    ValueType::Unknown,
                )?
            } else if self.trace.prim_identity_mode == PRIM_ID_JSON && call_args.len() == 1 {
                self.push_op(
                    IrOp::SelfCallOrPrimIdentity { val: a0_id },
                    ValueType::Unknown,
                )?
            } else if call_args.len() == 1
                && matches!(this_arg, AVal::Const(v) if v.is_undefined())
            {
                self.push_op(
                    IrOp::Dispatch1 {
                        target_chunk: self.root_chunk_idx,
                        arg0: a0_id,
                    },
                    ValueType::Unknown,
                )?
            } else if call_args.len() == 2
                && matches!(this_arg, AVal::Const(v) if v.is_undefined())
            {
                self.push_op(
                    IrOp::Dispatch2 {
                        target_chunk: self.root_chunk_idx,
                        arg0: a0_id,
                        arg1: extra_ids[0],
                    },
                    ValueType::Unknown,
                )?
            } else {
                let this_id = self.materialize(this_arg)?;
                let mut all_args = Vec::with_capacity(call_args.len());
                all_args.push(a0_id);
                all_args.extend(extra_ids);
                self.push_op(
                    IrOp::DispatchN {
                        target_chunk: self.root_chunk_idx,
                        this_val: this_id,
                        args: all_args,
                    },
                    ValueType::Unknown,
                )?
            };
            return Ok(AVal::Dyn {
                id: res_id,
                ty: ValueType::Unknown,
                sample: None,
            });
        }

        // Helper closure call -> inline directly, keeping VirtualObj/VirtualArray virtual!
        self.eval_frame(
            callee_chunk,
            uv_source,
            callee_oid,
            Some(this_arg),
            call_args,
            frame_depth + 1,
        )
    }

    fn is_known_json_prim(&self, v: AVal) -> bool {
        match v {
            AVal::Const(c) => crate::helpers::is_json_prim_bits(c.bits()),
            AVal::TypeofOf { .. } | AVal::StrLenOf { .. } | AVal::GuardCond { .. } => true,
            AVal::Dyn { id, ty, .. } => matches!(
                self.refined_ty(id, ty),
                ValueType::Null
                    | ValueType::Bool
                    | ValueType::Int
                    | ValueType::Number
                    | ValueType::Str
                    | ValueType::JsonPrim
            ),
            _ => false,
        }
    }

    // ------------------------------------------------------------------------
    // Recursive Materialization (Virtual -> Linear SSA IR)
    // ------------------------------------------------------------------------

    fn materialize(&mut self, val: AVal) -> Result<IrId, &'static str> {
        match val {
            AVal::Dyn { id, .. } => Ok(id),
            AVal::Const(v) => self.emit_const(v),
            AVal::StrLenOf { str_id, .. } => {
                let id = self.push_op(IrOp::GetLength { val: str_id }, ValueType::Int)?;
                self.refined_types.insert(id, ValueType::Int);
                Ok(id)
            }
            AVal::GuardCond { .. } => {
                let b = self.eval_branch_truth(val)?;
                self.emit_const(Value::from_bool(b))
            }
            AVal::VirtualObj(vid) => {
                if let Some(&cached) = self.mat_vobjs.get(&vid) {
                    return Ok(cached);
                }
                if !self.visiting_vobjs.insert(vid) {
                    return Err("cyclic_virtual_obj");
                }
                let shape_id = self.vobjs[vid as usize].shape;
                let slots_aval = self.vobjs[vid as usize].slots.clone();
                let mut slot_ids = Vec::with_capacity(slots_aval.len());
                for s in slots_aval {
                    slot_ids.push(self.materialize(s)?);
                }
                self.visiting_vobjs.remove(&vid);
                let id = self.push_op(
                    IrOp::MaterializeObj {
                        shape_id,
                        slots: slot_ids,
                    },
                    ValueType::PlainObj(shape_id),
                )?;
                self.refined_types.insert(id, ValueType::PlainObj(shape_id));
                self.mat_vobjs.insert(vid, id);
                Ok(id)
            }
            AVal::VirtualArray(aid) => {
                if let Some(&cached) = self.mat_varrs.get(&aid) {
                    return Ok(cached);
                }
                if !self.visiting_varrs.insert(aid) {
                    return Err("cyclic_virtual_array");
                }
                let elems_aval = self.varrs[aid as usize].clone();
                let id = if elems_aval.is_empty() {
                    self.visiting_varrs.remove(&aid);
                    self.push_op(IrOp::AllocEmptyArray, ValueType::Array)?
                } else {
                    let mut elem_ids = Vec::with_capacity(elems_aval.len());
                    for e in elems_aval {
                        elem_ids.push(self.materialize(e)?);
                    }
                    self.visiting_varrs.remove(&aid);
                    self.push_op(IrOp::MaterializeArray { elems: elem_ids }, ValueType::Array)?
                };
                self.refined_types.insert(id, ValueType::Array);
                self.mat_varrs.insert(aid, id);
                Ok(id)
            }
            AVal::VirtualKeys(kid) => {
                let sids = self.vkeys[kid as usize].clone();
                let mut elem_ids = Vec::with_capacity(sids.len());
                for sid in sids {
                    elem_ids.push(self.emit_const(Value::from_str_id(sid))?);
                }
                let id =
                    self.push_op(IrOp::MaterializeArray { elems: elem_ids }, ValueType::Array)?;
                self.refined_types.insert(id, ValueType::Array);
                Ok(id)
            }
            AVal::VirtualEntries(eid) => {
                let pairs = self.ventries[eid as usize].clone();
                let mut outer = Vec::with_capacity(pairs.len());
                for (ksid, v) in pairs {
                    let kid = self.emit_const(Value::from_str_id(ksid))?;
                    let vid = self.materialize(v)?;
                    let pair_id = self.push_op(
                        IrOp::MaterializeArray {
                            elems: vec![kid, vid],
                        },
                        ValueType::Array,
                    )?;
                    outer.push(pair_id);
                }
                let id = self.push_op(IrOp::MaterializeArray { elems: outer }, ValueType::Array)?;
                self.refined_types.insert(id, ValueType::Array);
                Ok(id)
            }
            AVal::TypeofOf { .. }
            | AVal::VirtualConcat
            | AVal::VirtualIter(_)
            | AVal::VirtualClosure(_)
            | AVal::VirtualRegExp(_) => Err("cannot_materialize_virtual"),
        }
    }
}

// ============================================================================
// 4. Pure Helper Functions (Shape, Builtin, UTF-16, Numeric, Type Utilities)
// ============================================================================

fn verify_valid_plain_shape(vm: &Vm, shape_id: u32) -> Result<(), &'static str> {
    let shape = vm
        .heap
        .shapes
        .shapes
        .get(shape_id as usize)
        .ok_or("invalid_shape_id")?;
    if shape.has_own_accessor {
        return Err("shape_has_accessor");
    }
    Ok(())
}

fn verify_sample_plain_shape(vm: &Vm, sample: Value, shape_id: u32) -> Result<(), &'static str> {
    let oid = sample.as_obj_id().ok_or("sample_not_obj")?;
    let obj = *vm.heap.objects.get(oid as usize).ok_or("sample_bad_oid")?;
    if obj.kind != ObjKind::Plain
        || obj.shape != shape_id
        || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0
    {
        return Err("sample_shape_mismatch");
    }
    Ok(())
}

fn verify_sample_dense_array(vm: &Vm, sample: Value) -> Result<(), &'static str> {
    if vm.has_sparse_arrays != 0 || !vm.heap.array_sparse_lengths.is_empty() {
        return Err("sparse_arrays_present");
    }
    let oid = sample.as_obj_id().ok_or("sample_not_arr")?;
    let obj = *vm.heap.objects.get(oid as usize).ok_or("sample_bad_oid")?;
    if obj.kind != ObjKind::Array || (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) != 0 {
        return Err("sample_not_clean_array");
    }
    Ok(())
}

fn verify_clean_virtual_key(s: &str) -> Result<(), &'static str> {
    if s == "__proto__" || s.starts_with('\x01') || parse_canonical_array_index(s).is_some() {
        return Err("special_property_key");
    }
    Ok(())
}

fn verify_clean_spreadable_shape(vm: &Vm, shape_id: u32) -> Result<Vec<Atom>, &'static str> {
    let shape = vm
        .heap
        .shapes
        .shapes
        .get(shape_id as usize)
        .ok_or("invalid_shape_id")?;
    if shape.has_own_accessor
        || shape.has_non_enumerable()
        || (shape.proto != vm.heap.object_proto && shape.proto != INVALID_OBJ)
        || shape.prop_order.len() > MAX_VIRTUAL_PROPS
    {
        return Err("unclean_shape_for_spread");
    }
    for &atom in &shape.prop_order {
        let s = vm.interner.resolve(atom);
        if s == "__proto__" || s.starts_with('\x01') || parse_canonical_array_index(s).is_some() {
            return Err("shape_has_special_or_index_key");
        }
    }
    Ok(shape.prop_order.clone())
}

fn verify_clean_enumerable_shape(vm: &Vm, shape_id: u32) -> Result<Vec<Atom>, &'static str> {
    let shape = vm
        .heap
        .shapes
        .shapes
        .get(shape_id as usize)
        .ok_or("invalid_shape_id")?;
    if shape.has_own_accessor
        || shape.has_non_enumerable()
        || shape.proto != vm.heap.object_proto
        || shape.prop_order.len() > MAX_VIRTUAL_PROPS
    {
        return Err("unclean_shape_for_enum");
    }
    for &atom in &shape.prop_order {
        let s = vm.interner.resolve(atom);
        if s.starts_with('\x01') || parse_canonical_array_index(s).is_some() {
            return Err("shape_has_special_or_index_key");
        }
    }
    Ok(shape.prop_order.clone())
}

fn object_proto_has_no_enumerable_props(vm: &Vm) -> bool {
    let proto_oid = vm.heap.object_proto;
    if proto_oid == INVALID_OBJ {
        return false;
    }
    let obj = vm.heap.objects[proto_oid as usize];
    let shape = vm.heap.shapes.get(obj.shape);
    if shape.proto != INVALID_OBJ {
        return false;
    }
    // Check every own property on Object.prototype against Shape attributes and `\x01store:pmeta`.
    let pmeta_oid = vm
        .interner
        .lookup("\x01store:pmeta")
        .and_then(|a| vm.get_global(a))
        .and_then(Value::as_obj_id)
        .and_then(|map_oid| {
            let map_obj = vm.heap.objects.get(map_oid as usize)?;
            if map_obj.kind != ObjKind::Map {
                return None;
            }
            let key_hash = kodra_vm::heap::map_key_hash(&vm.heap, Value::from_int(proto_oid as i32));
            let m = &vm.heap.maps[map_obj.extra as usize];
            m.index
                .get(&key_hash)
                .and_then(|&idx| m.entries.get(idx))
                .and_then(|&(_, v)| v.as_obj_id())
        });
    const ATTR_ENUMERABLE: i32 = 1 << 1;
    const ATTR_DELETED: i32 = 1 << 3;
    for (slot_idx, &atom) in shape.prop_order.iter().enumerate() {
        if !shape.is_enumerable(slot_idx as u16) {
            continue;
        }
        let Some(meta_oid) = pmeta_oid else {
            return false;
        };
        // Non-enumerable if pmeta records `enumerable == false` (bit 1 == 0, not deleted).
        let Some(bits) = vm.heap.get_own_prop(meta_oid, atom).and_then(Value::as_int) else {
            return false;
        };
        if (bits & ATTR_DELETED) != 0 || (bits & ATTR_ENUMERABLE) != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn parse_canonical_array_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b.len() > 1 && b[0] == b'0' {
        return None;
    }
    let mut v: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
    }
    if v < u32::MAX as u64 {
        Some(v as u32)
    } else {
        None
    }
}

fn is_orig_str_ends_with(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    native.name == atoms::ENDS_WITH
        && vm.heap.get_own_prop(vm.heap.string_proto, atoms::ENDS_WITH) == Some(fn_val)
}

fn same_value(vm: &Vm, a: Value, b: Value) -> bool {
    if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
        if fa.is_nan() && fb.is_nan() {
            return true;
        }
        return fa.to_bits() == fb.to_bits();
    }
    vm.strict_eq(a, b)
}

fn is_orig_number_is_nan(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    if native.name != atoms::IS_NAN {
        return false;
    }
    let Some(num_oid) = vm.get_global(atoms::NUMBER).and_then(Value::as_obj_id) else {
        return false;
    };
    vm.heap.get_own_prop(num_oid, atoms::IS_NAN) == Some(fn_val)
        && vm.get_global(atoms::IS_NAN) != Some(fn_val)
}

fn is_orig_object_is(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    if native.name != atoms::IS {
        return false;
    }
    let Some(obj_ctor) = vm.get_global(atoms::OBJECT).and_then(Value::as_obj_id) else {
        return false;
    };
    vm.heap.get_own_prop(obj_ctor, atoms::IS) == Some(fn_val)
}

fn is_orig_array_sort(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    native.name == atoms::SORT
        && vm.heap.get_own_prop(vm.heap.array_proto, atoms::SORT) == Some(fn_val)
        && vm
            .heap
            .get_own_prop(vm.heap.typed_array_proto, atoms::SORT)
            != Some(fn_val)
}

fn is_orig_number_is_finite(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    if native.name != atoms::IS_FINITE {
        return false;
    }
    let Some(num_oid) = vm.get_global(atoms::NUMBER).and_then(Value::as_obj_id) else {
        return false;
    };
    // Distinguish `Number.isFinite` from `globalThis.isFinite` (which coerces strings!).
    vm.heap.get_own_prop(num_oid, atoms::IS_FINITE) == Some(fn_val)
        && vm.get_global(atoms::IS_FINITE) != Some(fn_val)
}

fn is_orig_object_get_proto(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    if native.name != atoms::GET_PROTOTYPE_OF {
        return false;
    }
    let Some(obj_ctor) = vm.get_global(atoms::OBJECT).and_then(Value::as_obj_id) else {
        return false;
    };
    vm.heap.get_own_prop(obj_ctor, atoms::GET_PROTOTYPE_OF) == Some(fn_val)
}

fn is_orig_object_has_own(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    if native.name != atoms::HAS_OWN {
        return false;
    }
    let Some(obj_ctor) = vm.get_global(atoms::OBJECT).and_then(Value::as_obj_id) else {
        return false;
    };
    vm.heap.get_own_prop(obj_ctor, atoms::HAS_OWN) == Some(fn_val)
}

fn is_orig_obj_has_own_prop(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    native.name == atoms::HAS_OWN_PROPERTY
        && vm
            .heap
            .get_own_prop(vm.heap.object_proto, atoms::HAS_OWN_PROPERTY)
            == Some(fn_val)
}

fn is_orig_array_map(vm: &Vm, fn_val: Value) -> bool {
    let Some(oid) = fn_val.as_obj_id() else {
        return false;
    };
    let Some(obj) = vm.heap.objects.get(oid as usize) else {
        return false;
    };
    if obj.kind != ObjKind::NativeFn {
        return false;
    }
    let Some(native) = vm.heap.native_fns.get(obj.extra as usize) else {
        return false;
    };
    native.name == atoms::MAP_FN
        && vm.heap.get_own_prop(vm.heap.array_proto, atoms::MAP_FN) == Some(fn_val)
        && vm
            .heap
            .get_own_prop(vm.heap.typed_array_proto, atoms::MAP_FN)
            != Some(fn_val)
}

fn str_utf16_len(vm: &Vm, sid: u32) -> usize {
    let js = &vm.heap.strings[sid as usize];
    if js.is_ascii_fast() {
        js.len()
    } else {
        vm.heap.str_ref(sid).encode_utf16().count()
    }
}

fn to_integer_or_infinity(f: f64) -> f64 {
    if f.is_nan() || f == 0.0 {
        0.0
    } else if !f.is_finite() {
        f
    } else {
        f.trunc()
    }
}

fn clamp_f64_to_usize(f: f64, max: usize) -> usize {
    if f.is_nan() || f <= 0.0 {
        0
    } else if !f.is_finite() || f >= max as f64 {
        max
    } else {
        f as usize
    }
}

fn const_str_starts_with(vm: &Vm, sid: u32, pid: u32, pos_opt: Option<f64>) -> bool {
    let s = vm.heap.str_ref(sid);
    let p = vm.heap.str_ref(pid);
    let Some(pos_raw) = pos_opt else {
        return s.starts_with(p);
    };
    let pos_f = to_integer_or_infinity(pos_raw);
    if vm.heap.strings[sid as usize].is_ascii_fast() {
        let pos = clamp_f64_to_usize(pos_f, s.len());
        return s.as_bytes()[pos..].starts_with(p.as_bytes());
    }
    let s_u16: Vec<u16> = s.encode_utf16().collect();
    let p_u16: Vec<u16> = p.encode_utf16().collect();
    let pos = clamp_f64_to_usize(pos_f, s_u16.len());
    s_u16[pos..].starts_with(&p_u16)
}

fn const_str_ends_with(vm: &Vm, sid: u32, suf_id: u32, end_opt: Option<f64>) -> bool {
    let s = vm.heap.str_ref(sid);
    let suf = vm.heap.str_ref(suf_id);
    let Some(end_raw) = end_opt else {
        return s.ends_with(suf);
    };
    let end_f = to_integer_or_infinity(end_raw);
    if vm.heap.strings[sid as usize].is_ascii_fast() {
        let end = clamp_f64_to_usize(end_f, s.len());
        return s.as_bytes()[..end].ends_with(suf.as_bytes());
    }
    let s_u16: Vec<u16> = s.encode_utf16().collect();
    let suf_u16: Vec<u16> = suf.encode_utf16().collect();
    let end = clamp_f64_to_usize(end_f, s_u16.len());
    s_u16[..end].ends_with(&suf_u16)
}

fn const_str_char_code_at(vm: &Vm, sid: u32, idx_f: f64) -> Value {
    if !idx_f.is_finite() || idx_f < 0.0 || idx_f > (usize::MAX as f64) {
        return Value::NAN;
    }
    let idx = idx_f as usize;
    let s = vm.heap.str_ref(sid);
    if vm.heap.strings[sid as usize].is_ascii_fast() {
        return match s.as_bytes().get(idx) {
            Some(&b) => Value::from_int(b as i32),
            None => Value::NAN,
        };
    }
    match s.encode_utf16().nth(idx) {
        Some(u) => Value::from_int(u as i32),
        None => Value::NAN,
    }
}

fn const_str_index_of(vm: &Vm, sid: u32, nid: u32, from_f: f64) -> i32 {
    let s = vm.heap.str_ref(sid);
    let needle = vm.heap.str_ref(nid);
    if vm.heap.strings[sid as usize].is_ascii_fast()
        && vm.heap.strings[nid as usize].is_ascii_fast()
    {
        let start = clamp_f64_to_usize(from_f, s.len());
        if needle.is_empty() {
            return start as i32;
        }
        return match s[start..].find(needle) {
            Some(rel) => (start + rel) as i32,
            None => -1,
        };
    }
    let s_u16: Vec<u16> = s.encode_utf16().collect();
    let n_u16: Vec<u16> = needle.encode_utf16().collect();
    let start = clamp_f64_to_usize(from_f, s_u16.len());
    if n_u16.is_empty() {
        return start as i32;
    }
    if start + n_u16.len() > s_u16.len() {
        return -1;
    }
    match s_u16[start..]
        .windows(n_u16.len())
        .position(|w| w == n_u16.as_slice())
    {
        Some(rel) => (start + rel) as i32,
        None => -1,
    }
}

fn append_const_to_string(vm: &Vm, v: Value, out: &mut String) -> Result<(), &'static str> {
    if let Some(sid) = v.as_str_id() {
        out.push_str(vm.heap.str_ref(sid));
    } else if let Some(i) = v.as_int() {
        out.push_str(&i.to_string());
    } else if let Some(f) = v.as_f64() {
        out.push_str(&kodra_vm::format_js_number(f));
    } else if v.is_null() {
        out.push_str("null");
    } else if v.is_undefined() {
        out.push_str("undefined");
    } else if let Some(b) = v.as_bool() {
        out.push_str(if b { "true" } else { "false" });
    } else {
        return Err("non_prim_to_string");
    }
    Ok(())
}

fn typeof_str_of_const_val(vm: &Vm, v: Value) -> Option<&'static str> {
    if v.is_undefined() {
        Some("undefined")
    } else if v.is_null() {
        Some("object")
    } else if v.is_bool() {
        Some("boolean")
    } else if v.is_number() {
        Some("number")
    } else if v.is_str() {
        Some("string")
    } else if v.is_sym() {
        Some("symbol")
    } else if v.is_bigint() {
        Some("bigint")
    } else if let Some(oid) = v.as_obj_id() {
        let obj = vm.heap.objects.get(oid as usize)?;
        match obj.kind {
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => Some("function"),
            ObjKind::Proxy => None,
            _ => Some("object"),
        }
    } else {
        None
    }
}

fn typeof_str_of_value_type(ty: ValueType) -> Option<&'static str> {
    match ty {
        ValueType::Undefined => Some("undefined"),
        ValueType::Null | ValueType::PlainObj(_) | ValueType::Array => Some("object"),
        ValueType::Bool => Some("boolean"),
        ValueType::Int | ValueType::Number => Some("number"),
        ValueType::Str => Some("string"),
        ValueType::Closure(_) => Some("function"),
        ValueType::Unknown | ValueType::JsonPrim | ValueType::AnyObj => None,
    }
}

fn value_type_of_const(vm: &Vm, v: Value) -> ValueType {
    if v.is_null() {
        ValueType::Null
    } else if v.is_undefined() {
        ValueType::Undefined
    } else if v.is_bool() {
        ValueType::Bool
    } else if v.is_int() {
        ValueType::Int
    } else if v.is_f64() {
        ValueType::Number
    } else if v.is_str() {
        ValueType::Str
    } else if let Some(oid) = v.as_obj_id() {
        if let Some(obj) = vm.heap.objects.get(oid as usize) {
            match obj.kind {
                ObjKind::Plain if (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0 => {
                    ValueType::PlainObj(obj.shape)
                }
                ObjKind::Array => ValueType::Array,
                ObjKind::Closure => {
                    ValueType::Closure(vm.heap.closures[obj.extra as usize].chunk_idx)
                }
                _ => ValueType::AnyObj,
            }
        } else {
            ValueType::Unknown
        }
    } else {
        ValueType::Unknown
    }
}

fn rty_may_be_number(ty: ValueType) -> bool {
    matches!(
        ty,
        ValueType::Int | ValueType::Number | ValueType::Unknown | ValueType::JsonPrim
    )
}

fn types_disjoint(a: ValueType, b: ValueType) -> bool {
    use ValueType::*;
    if a == b || matches!(a, Unknown) || matches!(b, Unknown) {
        return false;
    }
    match (a, b) {
        (Int, Number) | (Number, Int) => false,
        (JsonPrim, Null | Bool | Int | Number | Str)
        | (Null | Bool | Int | Number | Str, JsonPrim) => false,
        (AnyObj, PlainObj(_) | Array | Closure(_))
        | (PlainObj(_) | Array | Closure(_), AnyObj) => false,
        _ => true,
    }
}

#[inline]
fn exact_i32_from_f64(f: f64) -> Option<i32> {
    if !f.is_finite() {
        return None;
    }
    let i = f as i32;
    if (i as f64) == f {
        Some(i)
    } else {
        None
    }
}

#[inline]
fn invert_cmp_op(op: NumCmpOp) -> NumCmpOp {
    match op {
        NumCmpOp::Lt => NumCmpOp::Gte,
        NumCmpOp::Lte => NumCmpOp::Gt,
        NumCmpOp::Gt => NumCmpOp::Lte,
        NumCmpOp::Gte => NumCmpOp::Lt,
        NumCmpOp::Eq => NumCmpOp::Neq,
        NumCmpOp::Neq => NumCmpOp::Eq,
    }
}

#[inline]
fn flip_cmp_op(op: NumCmpOp) -> NumCmpOp {
    match op {
        NumCmpOp::Lt => NumCmpOp::Gt,
        NumCmpOp::Lte => NumCmpOp::Gte,
        NumCmpOp::Gt => NumCmpOp::Lt,
        NumCmpOp::Gte => NumCmpOp::Lte,
        NumCmpOp::Eq => NumCmpOp::Eq,
        NumCmpOp::Neq => NumCmpOp::Neq,
    }
}

#[inline]
fn eval_i32_cmp(a: i32, op: NumCmpOp, b: i32) -> bool {
    match op {
        NumCmpOp::Lt => a < b,
        NumCmpOp::Lte => a <= b,
        NumCmpOp::Gt => a > b,
        NumCmpOp::Gte => a >= b,
        NumCmpOp::Eq => a == b,
        NumCmpOp::Neq => a != b,
    }
}

#[inline]
fn eval_f64_cmp(a: f64, op: NumCmpOp, b: f64) -> bool {
    match op {
        NumCmpOp::Lt => a < b,
        NumCmpOp::Lte => a <= b,
        NumCmpOp::Gt => a > b,
        NumCmpOp::Gte => a >= b,
        NumCmpOp::Eq => a == b,
        NumCmpOp::Neq => a != b,
    }
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn global_closure_chunk(vm: &mut Vm, name: &str) -> u32 {
        let atom = vm.interner.intern(name);
        let v = vm.get_global(atom).expect("global function must exist");
        let oid = v.as_obj_id().expect("global must be closure obj");
        let obj = vm.heap.objects[oid as usize];
        assert_eq!(obj.kind, ObjKind::Closure);
        vm.heap.closures[obj.extra as usize].chunk_idx
    }

    #[test]
    fn specializes_json_to_convex_demands_shape_with_zero_entries_and_zero_validate_ops() {
        let mut vm = Vm::new();
        let src = r#"
            function validateField(k) {
                if (k.length > 1024) throw new Error("Field too long");
                if (k.startsWith("$")) throw new Error("Reserved prefix");
                for (let i = 0; i < k.length; i++) {
                    const c = k.charCodeAt(i);
                    if (c < 32 || c >= 127) throw new Error("Invalid char");
                }
            }
            function jsonToConvex(value) {
                if (value === null) return value;
                if (typeof value === "boolean") return value;
                if (typeof value === "number") return value;
                if (typeof value === "string") return value;
                if (Array.isArray(value)) return value.map((v) => jsonToConvex(v));
                if (typeof value !== "object") throw new Error("Unsupported");

                const entries = Object.entries(value);
                if (entries.length === 1) {
                    const [k, v] = entries[0];
                    if (k === "$bytes") throw new Error("Bytes sentinel");
                }
                const out = {};
                for (const [k, v] of entries) {
                    validateField(k);
                    out[k] = jsonToConvex(v);
                }
                return out;
            }
            const sampleDemand = {
                _id: "dem_001",
                _creationTime: 1700000000000,
                title: "Landing page redesign",
                status: "in_progress",
                priority: 2,
                archived: false,
                clientId: "cli_42",
                ownerId: "usr_7",
                budgetCents: 450000,
                hoursEstimated: 18.5,
                hoursLogged: 6.25,
                dueDate: "2026-12-31",
                notes: null,
                meta: { source: "crm", campaign: "q4" },
                tags: ["design", "urgent", "vip"],
            };
            const sampleArr = [sampleDemand];
        "#;
        vm.eval(src).expect("eval jsonToConvex script");

        let chunk_idx = global_closure_chunk(&mut vm, "jsonToConvex");
        assert!(is_chunk_apex_candidate(&vm, chunk_idx));
        assert!(probe_prim_identity(&vm, chunk_idx));

        let sample_atom = vm.interner.intern("sampleDemand");
        let sample_val = vm.get_global(sample_atom).unwrap();
        let sample_oid = sample_val.as_obj_id().unwrap();
        let shape_id = vm.heap.objects[sample_oid as usize].shape;

        let trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShape(shape_id),
            Value::UNDEFINED.bits(),
            &[sample_val.bits()],
        )
        .expect("specialize demands shape");

        assert!(trace.is_prim_identity);

        let load_slots = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::LoadSlot { .. }))
            .count();
        let self_calls = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::SelfCallOrPrimIdentity { .. }))
            .count();
        let mat_objs = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::MaterializeObj { .. }))
            .count();
        let mat_arrs = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::MaterializeArray { .. }))
            .count();
        let len_or_cmp_ops = trace
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    IrOp::GetLength { .. }
                        | IrOp::GuardStrLenCmp { .. }
                        | IrOp::GuardNumCmp { .. }
                        | IrOp::AddNum { .. }
                )
            })
            .count();

        assert_eq!(load_slots, 15, "expected 15 LoadSlot ops, trace: {:?}", trace.ops);
        assert_eq!(self_calls, 15, "expected 15 SelfCallOrPrimIdentity ops");
        assert_eq!(mat_objs, 1, "expected exactly 1 MaterializeObj op");
        assert_eq!(mat_arrs, 0, "expected 0 MaterializeArray ops (no Object.entries array)");
        assert_eq!(len_or_cmp_ops, 0, "expected 0 loop/charCodeAt/length ops from validateField");

        // Verify materialized output preserves the exact 15-field shape!
        let mat_shape = trace
            .ops
            .iter()
            .find_map(|op| match op {
                IrOp::MaterializeObj { shape_id, slots } => Some((*shape_id, slots.len())),
                _ => None,
            })
            .unwrap();
        assert_eq!(mat_shape, (shape_id, 15));

        // Now specialize EntryKey::Arg0Array -> must emit MapDenseArraySelf { prim_identity: true }!
        let arr_atom = vm.interner.intern("sampleArr");
        let arr_val = vm.get_global(arr_atom).unwrap();
        let arr_trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0Array,
            Value::UNDEFINED.bits(),
            &[arr_val.bits()],
        )
        .expect("specialize array entry");

        assert!(arr_trace.is_prim_identity);
        assert!(
            arr_trace.ops.iter().any(|op| matches!(
                op,
                IrOp::MapDenseArraySelf {
                    prim_mode: PRIM_ID_JSON,
                    ..
                }
            )),
            "expected MapDenseArraySelf {{ prim_mode: PRIM_ID_JSON }}, got: {:?}",
            arr_trace.ops
        );
    }

    #[test]
    fn specializes_zod_style_parse_obj_eliminating_all_wrapper_objects() {
        let mut vm = Vm::new();
        let src = r#"
            function parseStr(v) {
                if (typeof v !== "string") return { status: "invalid" };
                if (v.length < 2) return { status: "invalid" };
                return { status: "valid", value: v };
            }
            function parseNum(v) {
                if (typeof v !== "number") return { status: "invalid" };
                if (!Number.isFinite(v)) return { status: "invalid" };
                return { status: "valid", value: v };
            }
            function parseObj(schema, input) {
                if (input === null || typeof input !== "object" || Array.isArray(input)) {
                    return { status: "invalid" };
                }
                const out = {};
                for (const [k, parser] of Object.entries(schema)) {
                    const res = parser(input[k]);
                    if (res.status !== "valid") return res;
                    out[k] = res.value;
                }
                return { status: "valid", value: out };
            }
            const userSchema = {
                name: parseStr,
                email: parseStr,
                age: parseNum,
                score: parseNum,
            };
            const sampleUser = {
                name: "Ian",
                email: "ian@amage.dev",
                age: 29,
                score: 98.5,
            };
        "#;
        vm.eval(src).expect("eval zod-style script");

        let chunk_idx = global_closure_chunk(&mut vm, "parseObj");
        assert!(is_chunk_apex_candidate(&vm, chunk_idx));
        assert!(!probe_prim_identity(&vm, chunk_idx));

        let schema_atom = vm.interner.intern("userSchema");
        let schema_val = vm.get_global(schema_atom).unwrap();
        let schema_oid = schema_val.as_obj_id().unwrap();

        let user_atom = vm.interner.intern("sampleUser");
        let user_val = vm.get_global(user_atom).unwrap();
        let user_oid = user_val.as_obj_id().unwrap();
        let user_shape = vm.heap.objects[user_oid as usize].shape;

        let trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0ExactObjArg1PlainShape {
                arg0_oid: schema_oid,
                arg1_shape: user_shape,
            },
            Value::UNDEFINED.bits(),
            &[schema_val.bits(), user_val.bits()],
        )
        .expect("specialize parseObj");

        let mat_objs = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::MaterializeObj { .. }))
            .count();
        assert_eq!(
            mat_objs, 2,
            "all intermediate {{ status, value }} wrappers must be eliminated; got ops: {:?}",
            trace.ops
        );

        let schema_slot_guards = trace
            .guards
            .iter()
            .filter(|g| matches!(g, PrologueGuard::ObjSlotEq { obj_oid, .. } if *obj_oid == schema_oid))
            .count();
        assert_eq!(
            schema_slot_guards, 4,
            "expected 4 ObjSlotEq guards on schema, got: {:?}",
            trace.guards
        );

        let str_guards = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::GuardType { ty: ValueType::Str, .. }))
            .count();
        let num_guards = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::GuardType { ty: ValueType::Number, .. }))
            .count();
        let str_len_guards = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::GuardStrLenCmp { .. }))
            .count();
        let finite_guards = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::GuardFiniteNumber { .. }))
            .count();

        assert_eq!(str_guards, 2, "expected 2 GuardType(Str) ops");
        assert_eq!(num_guards, 2, "expected 2 GuardType(Number) ops");
        assert_eq!(str_len_guards, 2, "expected 2 GuardStrLenCmp ops");
        assert_eq!(finite_guards, 2, "expected 2 GuardFiniteNumber ops");
    }

    #[test]
    fn rejects_bad_key_and_bytes_sentinel_cleanly() {
        let mut vm = Vm::new();
        let src = r#"
            function validateField(k) {
                if (k.startsWith("$")) throw new Error("Invalid field: " + k);
                for (let i = 0; i < k.length; i++) {
                    const c = k.charCodeAt(i);
                    if (c < 32 || c >= 127) throw new Error("Control char");
                }
            }
            function decodeBytes(b64) {
                return new Uint8Array(4);
            }
            function jsonToConvex(value) {
                if (value === null) return value;
                if (typeof value === "boolean") return value;
                if (typeof value === "number") return value;
                if (typeof value === "string") return value;
                if (Array.isArray(value)) return value.map((v) => jsonToConvex(v));
                if (typeof value !== "object") throw new Error("Unsupported");

                const entries = Object.entries(value);
                if (entries.length === 1) {
                    const [k, v] = entries[0];
                    if (k === "$bytes") return decodeBytes(v);
                }
                const out = {};
                for (const [k, v] of entries) {
                    validateField(k);
                    out[k] = jsonToConvex(v);
                }
                return out;
            }
            const badObj = { ok: 1, "$bad": 2 };
            const bytesObj = { "$bytes": "AQIDBA==" };
        "#;
        vm.eval(src).expect("eval script");

        let chunk_idx = global_closure_chunk(&mut vm, "jsonToConvex");

        let bad_atom = vm.interner.intern("badObj");
        let bad_val = vm.get_global(bad_atom).unwrap();
        let bad_shape = vm.heap.objects[bad_val.as_obj_id().unwrap() as usize].shape;
        let bad_res = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShape(bad_shape),
            Value::UNDEFINED.bits(),
            &[bad_val.bits()],
        );
        assert!(
            bad_res.is_err(),
            "bad key '$bad' throwing in validateField must reject specialization cleanly"
        );

        let bytes_atom = vm.interner.intern("bytesObj");
        let bytes_val = vm.get_global(bytes_atom).unwrap();
        let bytes_shape = vm.heap.objects[bytes_val.as_obj_id().unwrap() as usize].shape;
        let bytes_res = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShape(bytes_shape),
            Value::UNDEFINED.bits(),
            &[bytes_val.bits()],
        );
        assert!(
            bytes_res.is_err(),
            "1-key {{ $bytes: ... }} sentinel calling Construct must reject specialization cleanly"
        );
    }

    #[test]
    fn convex_to_json_is_not_prim_identity_but_specializes_cleanly() {
        let mut vm = Vm::new();
        let src = r#"
            function convexToJson(value) {
                if (value === null) return null;
                if (typeof value === "boolean") return value;
                if (typeof value === "number") {
                    if (!Number.isFinite(value)) return { "$float": "NaN" };
                    return value;
                }
                if (typeof value === "string") return value;
                if (Array.isArray(value)) return value.map((v) => convexToJson(v));
                const out = {};
                for (const [k, v] of Object.entries(value)) {
                    out[k] = convexToJson(v);
                }
                return out;
            }
            const row = { a: 1, b: "ok", c: true };
        "#;
        vm.eval(src).expect("eval convexToJson");

        let chunk_idx = global_closure_chunk(&mut vm, "convexToJson");
        assert!(is_chunk_apex_candidate(&vm, chunk_idx));
        // Soundness check: NaN/Infinity are NOT unconditional JsonPrim identity, so probe MUST
        // return false for JsonPrim (1) and PRIM_ID_SAFE_JSON (2) for SafeJsonPrim!
        assert!(!probe_prim_identity(&vm, chunk_idx));
        assert_eq!(probe_prim_identity_mode(&vm, chunk_idx), PRIM_ID_SAFE_JSON);

        let row_atom = vm.interner.intern("row");
        let row_val = vm.get_global(row_atom).unwrap();
        let row_shape = vm.heap.objects[row_val.as_obj_id().unwrap() as usize].shape;
        let trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShape(row_shape),
            Value::UNDEFINED.bits(),
            &[row_val.bits()],
        )
        .expect("specialize convexToJson");

        assert!(!trace.is_prim_identity);
        assert_eq!(trace.prim_identity_mode, PRIM_ID_SAFE_JSON);
        let safe_self_count = trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::SelfCallOrSafeJsonPrim { .. }))
            .count();
        assert_eq!(safe_self_count, 3, "expected 3 SelfCallOrSafeJsonPrim self-calls");
    }

    #[test]
    fn specializes_convex_is_simple_object_for_in_and_object_keys() {
        let mut vm = Vm::new();
        let src = r#"
            function isSimpleObject(value) {
                if (typeof value !== "object" || value === null) return false;
                const proto = Object.getPrototypeOf(value);
                return proto === null || proto === Object.prototype;
            }
            function cloneViaKeys(obj) {
                if (!isSimpleObject(obj)) throw new Error("Not simple");
                const keys = Object.keys(obj);
                const out = {};
                for (let i = 0; i < keys.length; i++) {
                    const k = keys[i];
                    if (Object.hasOwn(obj, k)) {
                        out[k] = obj[k];
                    }
                }
                return out;
            }
            function cloneViaForIn(obj) {
                const out = {};
                for (const k in obj) {
                    out[k] = obj[k];
                }
                return out;
            }
            const item = { id: "x1", count: 7, active: true };
        "#;
        vm.eval(src).expect("eval helpers");

        let item_atom = vm.interner.intern("item");
        let item_val = vm.get_global(item_atom).unwrap();
        let item_shape = vm.heap.objects[item_val.as_obj_id().unwrap() as usize].shape;

        let keys_chunk = global_closure_chunk(&mut vm, "cloneViaKeys");
        assert!(is_chunk_apex_candidate(&vm, keys_chunk));
        let keys_trace = specialize_chunk(
            &mut vm,
            keys_chunk,
            EntryKey::Arg0PlainShape(item_shape),
            Value::UNDEFINED.bits(),
            &[item_val.bits()],
        )
        .expect("specialize cloneViaKeys");

        assert_eq!(
            keys_trace
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::LoadSlot { .. }))
                .count(),
            3
        );
        assert_eq!(
            keys_trace
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::MaterializeObj { shape_id, slots } if *shape_id == item_shape && slots.len() == 3))
                .count(),
            1
        );

        let forin_chunk = global_closure_chunk(&mut vm, "cloneViaForIn");
        assert!(is_chunk_apex_candidate(&vm, forin_chunk));
        let forin_trace = specialize_chunk(
            &mut vm,
            forin_chunk,
            EntryKey::Arg0PlainShape(item_shape),
            Value::UNDEFINED.bits(),
            &[item_val.bits()],
        )
        .expect("specialize cloneViaForIn");

        assert_eq!(
            forin_trace
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::LoadSlot { .. }))
                .count(),
            3
        );
        assert_eq!(
            forin_trace
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::MaterializeObj { shape_id, slots } if *shape_id == item_shape && slots.len() == 3))
                .count(),
            1
        );
    }

    #[test]
    fn specializes_module_closure_with_upvalue_eq_guards() {
        let mut vm = Vm::new();
        let src = r#"
            const exported = (() => {
                function checkKey(k) {
                    if (k.startsWith("$") || k.endsWith("~") || k.indexOf("\0") !== -1) {
                        throw new Error("Bad key");
                    }
                }
                function convert(v) {
                    if (v === null || typeof v === "boolean" || typeof v === "number" || typeof v === "string") {
                        return v;
                    }
                    if (Array.isArray(v)) return v.map((x) => convert(x));
                    const out = {};
                    for (const [k, val] of Object.entries(v)) {
                        checkKey(k);
                        out[k] = convert(val);
                    }
                    return out;
                }
                return convert;
            })();
            const doc = { a: 1, b: "hi", c: null };
            const arr = [doc];
        "#;
        vm.eval(src).expect("eval module IIFE");

        let exp_atom = vm.interner.intern("exported");
        let exp_val = vm.get_global(exp_atom).unwrap();
        let exp_oid = exp_val.as_obj_id().unwrap();
        let exp_extra = vm.heap.objects[exp_oid as usize].extra as usize;
        let chunk_idx = vm.heap.closures[exp_extra].chunk_idx;

        let doc_atom = vm.interner.intern("doc");
        let doc_val = vm.get_global(doc_atom).unwrap();
        let doc_shape = vm.heap.objects[doc_val.as_obj_id().unwrap() as usize].shape;
        let arr_atom = vm.interner.intern("arr");
        let arr_val = vm.get_global(arr_atom).unwrap();

        // Simulate runtime entry where `vm.jit_closure_obj` and `vm.jit_closure_uv_ptr` are bound.
        let prev_obj = vm.jit_closure_obj;
        let prev_ptr = vm.jit_closure_uv_ptr;
        vm.jit_closure_obj = exp_oid;
        vm.jit_closure_uv_ptr = vm.heap.closures[exp_extra].upvalues.as_ptr();

        let obj_trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShape(doc_shape),
            Value::UNDEFINED.bits(),
            &[doc_val.bits()],
        )
        .expect("specialize closure with upvalues");

        let arr_trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0Array,
            Value::UNDEFINED.bits(),
            &[arr_val.bits()],
        )
        .expect("specialize closure array map with upvalues");

        vm.jit_closure_obj = prev_obj;
        vm.jit_closure_uv_ptr = prev_ptr;

        assert!(obj_trace.is_prim_identity);
        assert!(
            obj_trace
                .guards
                .iter()
                .any(|g| matches!(g, PrologueGuard::UpvalueEq { .. })),
            "expected UpvalueEq prologue guards for captured checkKey/convert, got: {:?}",
            obj_trace.guards
        );
        assert_eq!(
            obj_trace
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::SelfCallOrPrimIdentity { .. }))
                .count(),
            3
        );
        assert!(arr_trace.ops.iter().any(|op| matches!(
            op,
            IrOp::MapDenseArraySelf {
                prim_mode: PRIM_ID_JSON,
                ..
            }
        )));
    }

    #[test]
    fn specializes_real_convex_to_json_internal_4_params_sort_instanceof_zero_concat() {
        let mut vm = Vm::new();
        let src = r#"
            class CommitTsPlaceholder {}
            function isSpecial(n) {
                return Number.isNaN(n) || !Number.isFinite(n) || Object.is(n, -0);
            }
            function isSimpleObject(value) {
                const isObject = typeof value === "object";
                const prototype = Object.getPrototypeOf(value);
                const isSimple =
                    prototype === null ||
                    prototype === Object.prototype ||
                    prototype?.constructor?.name === "Object";
                return isObject && isSimple;
            }
            function validateObjectField(k) {
                if (k.length > 1024) throw new Error("too long");
                if (k.startsWith("$")) throw new Error("reserved");
                for (let i = 0; i < k.length; i += 1) {
                    const c = k.charCodeAt(i);
                    if (c < 32 || c >= 127) throw new Error("non-ascii");
                }
            }
            function convexToJsonInternal(value, originalValue, context, includeTopLevelUndefined) {
                if (value === undefined) throw new Error("undef " + context);
                if (value === null) return value;
                if (typeof value === "bigint") throw new Error("bigint");
                if (typeof value === "number") {
                    if (isSpecial(value)) return { $float: "special" };
                    return value;
                }
                if (typeof value === "boolean") return value;
                if (typeof value === "string") return value;
                if (value instanceof ArrayBuffer) return { $bytes: "b64" };
                if (value instanceof CommitTsPlaceholder) return { $commitTs: null };
                if (Array.isArray(value)) {
                    return value.map((v, i) =>
                        convexToJsonInternal(v, originalValue, context + `[${i}]`, false),
                    );
                }
                if (value instanceof Set) throw new Error("Set");
                if (value instanceof Map) throw new Error("Map");
                if (!isSimpleObject(value)) throw new Error("Not simple");
                const out = {};
                const entries = Object.entries(value);
                entries.sort(([k1, _v1], [k2, _v2]) => (k1 === k2 ? 0 : k1 < k2 ? -1 : 1));
                for (const [k, v] of entries) {
                    if (v !== undefined) {
                        validateObjectField(k);
                        out[k] = convexToJsonInternal(v, originalValue, context + `.${k}`, false);
                    } else if (includeTopLevelUndefined) {
                        validateObjectField(k);
                        out[k] = { $undefined: null };
                    }
                }
                return out;
            }
            const sample = { z: "last", m: 42, a: true, _id: "doc1" };
            const sampleArr = [sample];
            const emptyCtx = "";
        "#;
        vm.eval(src).expect("eval convexToJsonInternal");

        let chunk_idx = global_closure_chunk(&mut vm, "convexToJsonInternal");
        assert!(is_chunk_apex_candidate(&vm, chunk_idx));
        assert!(!chunk_uses_this(&vm, chunk_idx));
        assert!(!probe_prim_identity(&vm, chunk_idx));
        assert_eq!(probe_prim_identity_mode(&vm, chunk_idx), PRIM_ID_SAFE_JSON);

        let sample_atom = vm.interner.intern("sample");
        let sample_val = vm.get_global(sample_atom).unwrap();
        let arr_atom = vm.interner.intern("sampleArr");
        let arr_val = vm.get_global(arr_atom).unwrap();
        let ctx_atom = vm.interner.intern("emptyCtx");
        let empty_ctx = vm.get_global(ctx_atom).unwrap();
        let in_shape = vm.heap.objects[sample_val.as_obj_id().unwrap() as usize].shape;

        let obj_trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0PlainShapeN {
                shape: in_shape,
                argc: 4,
            },
            Value::UNDEFINED.bits(),
            &[
                sample_val.bits(),
                sample_val.bits(),
                empty_ctx.bits(),
                Value::FALSE.bits(),
            ],
        )
        .expect("specialize convexToJsonInternal PlainObj");

        assert_eq!(obj_trace.prim_identity_mode, PRIM_ID_SAFE_JSON);
        assert_eq!(obj_trace.erased_str_args_mask, 1 << 2);
        assert_eq!(obj_trace.observed_args_mask & (1 << 2), 0);

        let safe_calls = obj_trace
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::SelfCallOrSafeJsonPrim { extra_args, .. } if extra_args.len() == 3))
            .count();
        assert_eq!(safe_calls, 4, "expected 4 SelfCallOrSafeJsonPrim ops");

        // Verify output shape keys are sorted: ["_id", "a", "m", "z"]!
        let out_shape = obj_trace
            .ops
            .iter()
            .find_map(|op| match op {
                IrOp::MaterializeObj { shape_id, slots } if slots.len() == 4 => Some(*shape_id),
                _ => None,
            })
            .expect("expected 1 4-slot MaterializeObj");
        let sorted_keys: Vec<&str> = vm
            .heap
            .shapes
            .get(out_shape)
            .prop_order
            .iter()
            .map(|&a| vm.interner.resolve(a))
            .collect();
        assert_eq!(sorted_keys, vec!["_id", "a", "m", "z"]);

        let arr_trace = specialize_chunk(
            &mut vm,
            chunk_idx,
            EntryKey::Arg0ArrayN { argc: 4 },
            Value::UNDEFINED.bits(),
            &[
                arr_val.bits(),
                arr_val.bits(),
                empty_ctx.bits(),
                Value::FALSE.bits(),
            ],
        )
        .expect("specialize convexToJsonInternal Array");
        assert!(arr_trace.ops.iter().any(|op| matches!(
            op,
            IrOp::MapDenseArraySelf {
                prim_mode: PRIM_ID_SAFE_JSON,
                extra_args,
                ..
            } if extra_args.len() == 3
        )));
    }

    #[test]
    fn rejects_value_dependent_sort_comparator_and_specializes_pinned_this_method() {
        let mut vm = Vm::new();
        let src = r#"
            function sortByValue(obj) {
                const entries = Object.entries(obj);
                entries.sort(([k1, v1], [k2, v2]) => v1 - v2);
                const out = {};
                for (const [k, v] of entries) out[k] = v;
                return out;
            }
            class Checker {
                constructor(fields) { this.fields = fields; }
                run(row) {
                    const out = {};
                    for (const [k, kind] of Object.entries(this.fields)) {
                        const v = row[k];
                        if (typeof v !== kind) return { ok: false };
                        out[k] = v;
                    }
                    return { ok: true, value: out };
                }
            }
            const checker = new Checker({ name: "string", age: "number" });
            const row = { name: "Ian", age: 29 };
            const nums = { a: 5, b: 2, c: 9 };
        "#;
        vm.eval(src).expect("eval script");

        let sort_chunk = global_closure_chunk(&mut vm, "sortByValue");
        let nums_atom = vm.interner.intern("nums");
        let nums_val = vm.get_global(nums_atom).unwrap();
        let nums_shape = vm.heap.objects[nums_val.as_obj_id().unwrap() as usize].shape;
        assert!(
            specialize_chunk(
                &mut vm,
                sort_chunk,
                EntryKey::Arg0PlainShape(nums_shape),
                Value::UNDEFINED.bits(),
                &[nums_val.bits()],
            )
            .is_err(),
            "comparator inspecting runtime slot values MUST reject compile-time sort"
        );

        let checker_atom = vm.interner.intern("checker");
        let checker_val = vm.get_global(checker_atom).unwrap();
        let checker_oid = checker_val.as_obj_id().unwrap();
        let row_atom = vm.interner.intern("row");
        let row_val = vm.get_global(row_atom).unwrap();
        let row_shape = vm.heap.objects[row_val.as_obj_id().unwrap() as usize].shape;
        let run_atom = vm.interner.intern("run");
        let run_fn = vm
            .heap
            .get_prop_chain(checker_oid, run_atom)
            .unwrap()
            .0
            .as_obj_id()
            .unwrap();
        let run_chunk = vm.heap.closures[vm.heap.objects[run_fn as usize].extra as usize].chunk_idx;
        assert!(is_chunk_apex_candidate(&vm, run_chunk));
        assert!(chunk_uses_this(&vm, run_chunk));

        let trace = specialize_chunk(
            &mut vm,
            run_chunk,
            EntryKey::ThisExactObjArg0PlainShape {
                this_oid: checker_oid,
                arg0_shape: row_shape,
                argc: 1,
            },
            checker_val.bits(),
            &[row_val.bits()],
        )
        .expect("specialize pinned-this Checker.run");
        assert!(trace
            .guards
            .iter()
            .any(|g| matches!(g, PrologueGuard::ThisExactBits(b) if *b == checker_val.bits())));
    }
}

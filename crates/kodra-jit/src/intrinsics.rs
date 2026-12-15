use crate::inline_method;
use crate::pic;
use crate::SpecType;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, InstBuilder, MemFlagsData, Value as ClVal};
use cranelift_frontend::FunctionBuilder;
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, Op, PicEntry, PropIc, PIC_MAX};
use kodra_vm::heap::{map_key_hash, UpvalueState};
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{
    ObjKind, TypedArrayKind, Value, Vm, FLAG_HAS_OWN_META, INLINE_SLOTS, JIT_EXCEPTION_BITS,
    TAG_INT, TAG_PRIM,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// Builtin functions recognized at compile time and guarded at runtime by `callee == expected_bits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownBuiltin {
    DataViewGet(TypedArrayKind),
    DataViewSet(TypedArrayKind),
    MathImul,
    MathFloor,
    MathCeil,
    MathTrunc,
    MathRound,
    MathAbs,
    MathSqrt,
    MathMin,
    MathMax,
    MathClz32,
    MapGet,
    MapSet,
    MapHas,
    SetHas,
    SetAdd,
    WeakMapGet,
    WeakMapSet,
    WeakMapHas,
}

/// Compile-time resolved target for a `Call` or `CallThis` site, guarded at runtime by
/// `callee == expected_bits` (100% sound regardless of arbitrary argument expressions in between!).
pub enum CalleeGuardedTarget {
    Builtin {
        expected_bits: u64,
        builtin: KnownBuiltin,
    },
    InlinedMethod {
        expected_bits: u64,
        recv_shape: u32,
        needs_recv_shape_guard: bool,
        plan: inline_method::InlinedSpecMethodPlan,
    },
    DirectJitClosure {
        expected_bits: u64,
        callee_chunk_idx: usize,
    },
}

/// Checks whether a prototype `KnownBuiltin` matches a `CallThis` argument count.
pub fn is_proto_builtin_arity_ok(kb: KnownBuiltin, argc: usize) -> bool {
    match kb {
        KnownBuiltin::DataViewGet(_) => argc == 1 || argc == 2,
        KnownBuiltin::DataViewSet(_) => argc == 2 || argc == 3,
        KnownBuiltin::MapGet
        | KnownBuiltin::MapHas
        | KnownBuiltin::SetHas
        | KnownBuiltin::SetAdd
        | KnownBuiltin::WeakMapGet
        | KnownBuiltin::WeakMapHas => argc == 1,
        KnownBuiltin::MapSet | KnownBuiltin::WeakMapSet => argc == 2,
        _ => false,
    }
}

/// Checks whether a `Math.*` `KnownBuiltin` matches a `CallThis` argument count.
pub fn is_math_builtin_arity_ok(kb: KnownBuiltin, argc: usize) -> bool {
    match kb {
        KnownBuiltin::MathImul | KnownBuiltin::MathMin | KnownBuiltin::MathMax => argc == 2,
        KnownBuiltin::MathFloor
        | KnownBuiltin::MathCeil
        | KnownBuiltin::MathTrunc
        | KnownBuiltin::MathRound
        | KnownBuiltin::MathAbs
        | KnownBuiltin::MathSqrt
        | KnownBuiltin::MathClz32 => argc == 1,
        _ => false,
    }
}

/// Resolves a fused `GetGlobal 'Math'` + `GetProp` + `CallThis` site (even when `ic.state == 0`)
/// to `(math_bits, math_oid, math_shape_id, slot, expected_fn_bits, KnownBuiltin)`.
pub fn resolve_fused_math_own_builtin(
    vm: &Vm,
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    get_pc: usize,
    atom: Atom,
    argc: usize,
) -> Option<(u64, u32, u32, u16, u64, KnownBuiltin)> {
    let recv_reg = chunk.code[get_pc].a;
    let mut k = get_pc;
    let mut is_math_global = false;
    while k > 0 && !leaders.contains(&k) {
        k -= 1;
        let prev = chunk.code[k];
        if pic::instr_writes_reg(prev) == Some(recv_reg) {
            is_math_global = prev.op == Op::GetGlobal && Atom(prev.get_u32()) == atoms::MATH;
            break;
        }
    }
    if !is_math_global {
        return None;
    }
    let math_val = vm.get_global(atoms::MATH)?;
    let math_oid = math_val.as_obj_id()?;
    let math_obj = vm.heap.objects.get(math_oid as usize)?;
    if math_obj.kind != ObjKind::Plain {
        return None;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(math_oid, atom)) {
        return None;
    }
    let slot = vm.heap.shapes.get(math_obj.shape).lookup(atom)?;
    let fn_val = vm.heap.get_slot(math_oid, slot);
    let kb = classify_builtin(vm, fn_val)?;
    if !is_math_builtin_arity_ok(kb, argc) {
        return None;
    }
    Some((
        math_val.bits(),
        math_oid,
        math_obj.shape,
        slot,
        fn_val.bits(),
        kb,
    ))
}

/// Classifies a compile-time `Value` pointing to a built-in `NativeFn` into a `KnownBuiltin`.
pub fn classify_builtin(vm: &Vm, fn_val: Value) -> Option<KnownBuiltin> {
    let fn_oid = fn_val.as_obj_id()?;
    let obj = vm.heap.objects.get(fn_oid as usize)?;
    if obj.kind != ObjKind::NativeFn {
        return None;
    }
    let native = vm.heap.native_fns.get(obj.extra as usize)?;

    // 1. Exact function-pointer match for DataView.prototype.get*/set*
    if let Some((kind, is_set)) = kodra_vm::typed_array::classify_dataview_method(native.func) {
        return Some(if is_set {
            KnownBuiltin::DataViewSet(kind)
        } else {
            KnownBuiltin::DataViewGet(kind)
        });
    }

    // 2. Exact identity match against initial `Math.*` properties + native name
    if let Some(math_oid) = vm.get_global(atoms::MATH).and_then(Value::as_obj_id) {
        let math_candidates: [(Atom, KnownBuiltin); 10] = [
            (atoms::IMUL, KnownBuiltin::MathImul),
            (atoms::FLOOR, KnownBuiltin::MathFloor),
            (atoms::CEIL, KnownBuiltin::MathCeil),
            (atoms::TRUNC, KnownBuiltin::MathTrunc),
            (atoms::ROUND, KnownBuiltin::MathRound),
            (atoms::ABS, KnownBuiltin::MathAbs),
            (atoms::SQRT, KnownBuiltin::MathSqrt),
            (atoms::MIN, KnownBuiltin::MathMin),
            (atoms::MAX, KnownBuiltin::MathMax),
            (atoms::CLZ32, KnownBuiltin::MathClz32),
        ];
        for (atom, kb) in math_candidates {
            if native.name == atom && vm.heap.get_own_prop(math_oid, atom) == Some(fn_val) {
                return Some(kb);
            }
        }
    }

    // 3. Exact identity match against `Map.prototype.{get,set,has}` & `Set.prototype.{has,add}`
    let mp = vm.heap.map_proto;
    if mp != u32::MAX {
        if native.name == atoms::GET && vm.heap.get_own_prop(mp, atoms::GET) == Some(fn_val) {
            return Some(KnownBuiltin::MapGet);
        }
        if native.name == atoms::SET_FN && vm.heap.get_own_prop(mp, atoms::SET_FN) == Some(fn_val) {
            return Some(KnownBuiltin::MapSet);
        }
        if native.name == atoms::HAS && vm.heap.get_own_prop(mp, atoms::HAS) == Some(fn_val) {
            return Some(KnownBuiltin::MapHas);
        }
    }
    let sp = vm.heap.set_proto;
    if sp != u32::MAX {
        if native.name == atoms::HAS && vm.heap.get_own_prop(sp, atoms::HAS) == Some(fn_val) {
            return Some(KnownBuiltin::SetHas);
        }
        if native.name == atoms::ADD && vm.heap.get_own_prop(sp, atoms::ADD) == Some(fn_val) {
            return Some(KnownBuiltin::SetAdd);
        }
    }
    let wmp = vm.heap.weak_map_proto;
    if wmp != u32::MAX {
        if native.name == atoms::GET && vm.heap.get_own_prop(wmp, atoms::GET) == Some(fn_val) {
            return Some(KnownBuiltin::WeakMapGet);
        }
        if native.name == atoms::SET_FN && vm.heap.get_own_prop(wmp, atoms::SET_FN) == Some(fn_val) {
            return Some(KnownBuiltin::WeakMapSet);
        }
        if native.name == atoms::HAS && vm.heap.get_own_prop(wmp, atoms::HAS) == Some(fn_val) {
            return Some(KnownBuiltin::WeakMapHas);
        }
    }

    None
}

/// Resolves a compile-time `GetProp` `PropIc` (either own property on a known global receiver
/// like `Math.floor`, or a monomorphic prototype property like `dv.setUint32`, `map.get`,
/// `this.computeFee`) to `(fn_val, optional_recv_shape)`.
fn resolve_getprop_callee_at_pc(
    vm: &Vm,
    chunk: &Chunk,
    prop_ics: &[PropIc],
    leaders: &FxHashSet<usize>,
    get_pc: usize,
) -> Option<(Value, Option<u32>)> {
    let ins = chunk.code[get_pc];
    debug_assert_eq!(ins.op, Op::GetProp);
    let recv_reg = ins.a;
    let ic = prop_ics[ins.b as usize];

    match ic.state {
        3 => {
            let (proto_obj, slot, val) =
                pic::resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)?;
            if proto_obj == ic.proto_obj && slot == ic.slot {
                return Some((val, Some(ic.shape_id)));
            }
            None
        }
        1 => {
            // Walk back within the same basic block to see if `recv_reg` came from `GetGlobal`
            // (e.g. `Math.floor`, `Math.imul`, `Math.round`).
            let mut k = get_pc;
            while k > 0 && !leaders.contains(&k) {
                k -= 1;
                let prev = chunk.code[k];
                if pic::instr_writes_reg(prev) == Some(recv_reg) {
                    if prev.op == Op::GetGlobal {
                        let gv = vm.get_global(Atom(prev.get_u32()))?;
                        let oid = gv.as_obj_id()?;
                        let obj = vm.heap.objects.get(oid as usize)?;
                        if obj.shape == ic.shape_id {
                            return Some((vm.heap.get_slot(oid, ic.slot), Some(ic.shape_id)));
                        }
                    }
                    break;
                }
            }
            None
        }
        0 => {
            // Even if `ic` is still cold (`state == 0`), if `recv_reg` came directly from
            // `GetGlobal 'Math'`, we can still resolve `Math.<prop>` cleanly (still guarded by
            // `callee == expected_bits` at runtime!).
            let mut k = get_pc;
            while k > 0 && !leaders.contains(&k) {
                k -= 1;
                let prev = chunk.code[k];
                if pic::instr_writes_reg(prev) == Some(recv_reg) {
                    if prev.op == Op::GetGlobal {
                        let atom = Atom(prev.get_u32());
                        if atom == atoms::MATH {
                            let gv = vm.get_global(atom)?;
                            let oid = gv.as_obj_id()?;
                            let val = vm.heap.get_own_prop(oid, ic.atom)?;
                            return Some((val, None));
                        }
                    }
                    break;
                }
            }
            None
        }
        _ => None,
    }
}

/// Scans `chunk` for `Op::Call` and `Op::CallThis` sites (skipping sites in `skip_call_pcs`)
/// whose callee register can be resolved at compile time to a `KnownBuiltin`, an inlineable
/// pure JS method, or an upvalue-free `DirectJitClosure`.
///
/// Every returned target is guarded at runtime by `callee == expected_bits`, so arbitrary
/// argument expressions between the callee load and the call are 100% safe!
pub fn scan_callee_guarded_calls(
    vm: &Vm,
    chunk: &Chunk,
    chunk_idx: usize,
    prop_ics: &[PropIc],
    leaders: &FxHashSet<usize>,
    skip_call_pcs: &FxHashSet<usize>,
) -> FxHashMap<usize, CalleeGuardedTarget> {
    let mut out = FxHashMap::default();
    for (pc, &ins) in chunk.code.iter().enumerate() {
        if skip_call_pcs.contains(&pc) {
            continue;
        }
        let is_call_this = match ins.op {
            Op::CallThis => true,
            Op::Call => false,
            _ => continue,
        };
        let fn_reg = ins.a;
        let argc = ins.flags as usize;

        // Walk back in the same basic block to find the defining instruction of `fn_reg`.
        let mut def_pc = None;
        let mut k = pc;
        while k > 0 && !leaders.contains(&k) {
            k -= 1;
            if pic::instr_writes_reg(chunk.code[k]) == Some(fn_reg) {
                def_pc = Some(k);
                break;
            }
        }
        let Some(dpc) = def_pc else {
            continue;
        };
        let def_ins = chunk.code[dpc];
        let resolved: Option<(Value, Option<u32>)> = match def_ins.op {
            Op::GetProp => resolve_getprop_callee_at_pc(vm, chunk, prop_ics, leaders, dpc),
            Op::GetGlobal => vm
                .get_global(Atom(def_ins.get_u32()))
                .map(|v| (v, None)),
            _ => None,
        };
        let Some((fn_val, recv_shape_opt)) = resolved else {
            continue;
        };

        if let Some(kb) = classify_builtin(vm, fn_val) {
            // Check arity compatibility for Math/DataView/Map/Set fast paths
            let arity_ok = match kb {
                KnownBuiltin::MathImul | KnownBuiltin::MathMin | KnownBuiltin::MathMax => argc == 2,
                KnownBuiltin::MathFloor
                | KnownBuiltin::MathCeil
                | KnownBuiltin::MathTrunc
                | KnownBuiltin::MathRound
                | KnownBuiltin::MathAbs
                | KnownBuiltin::MathSqrt
                | KnownBuiltin::MathClz32 => argc == 1,
                KnownBuiltin::DataViewGet(_) => is_call_this && (argc == 1 || argc == 2),
                KnownBuiltin::DataViewSet(_) => is_call_this && (argc == 2 || argc == 3),
                KnownBuiltin::MapGet
                | KnownBuiltin::MapHas
                | KnownBuiltin::SetHas
                | KnownBuiltin::SetAdd
                | KnownBuiltin::WeakMapGet
                | KnownBuiltin::WeakMapHas => is_call_this && argc == 1,
                KnownBuiltin::MapSet | KnownBuiltin::WeakMapSet => is_call_this && argc == 2,
            };
            if arity_ok {
                out.insert(
                    pc,
                    CalleeGuardedTarget::Builtin {
                        expected_bits: fn_val.bits(),
                        builtin: kb,
                    },
                );
                continue;
            }
        }

        if let Some(callee_chunk_idx) = pic::extract_upvalue_free_closure_chunk(vm, fn_val) {
            // Try pure method inlining for `CallThis` (e.g. `this.computeFee(e.amountCents, cfg.feeBps)`)
            if is_call_this {
                if let Some(recv_shape) = recv_shape_opt {
                    let dyn_arg_types = vec![SpecType::Dyn; argc];
                    if let Some(mplan) = inline_method::analyze_inlined_spec_method(
                        vm,
                        callee_chunk_idx,
                        recv_shape,
                        &dyn_arg_types,
                        0,
                        &[chunk_idx],
                    ) {
                        let needs_recv_shape_guard =
                            mplan.this_prop_slots.iter().any(|s| s.is_some())
                                || !mplan.subcalls.is_empty();
                        out.insert(
                            pc,
                            CalleeGuardedTarget::InlinedMethod {
                                expected_bits: fn_val.bits(),
                                recv_shape,
                                needs_recv_shape_guard,
                                plan: mplan,
                            },
                        );
                        continue;
                    }
                }
            }
            // Direct JIT-to-JIT dispatch for sibling chunks (self-recursion already handled via `self_bits_opt`)
            if callee_chunk_idx != chunk_idx {
                out.insert(
                    pc,
                    CalleeGuardedTarget::DirectJitClosure {
                        expected_bits: fn_val.bits(),
                        callee_chunk_idx,
                    },
                );
            }
        }
    }
    out
}

/// Propagates observed shapes from warm `GetProp`/`SetProp` ICs on a register to COLD (`state == 0`)
/// ICs on the same register (e.g. cold `if`/`else` branches when a function compiles early at `hot=2`
/// like `cmpRecord` in `15_array_sort_objects`!).
///
/// 100% sound: every synthesized IC still performs the exact runtime `obj.shape == shape_id` check
/// and falls back to `h.get_prop` / `h.set_prop` on any mismatch.
pub fn synthesize_cold_prop_ics(vm: &Vm, chunk: &Chunk) -> Vec<PropIc> {
    let mut ics = chunk.prop_ics.clone();
    if ics.is_empty() {
        return ics;
    }

    let max_regs = chunk.max_regs as usize;
    let mut reg_shapes: Vec<Vec<u32>> = vec![Vec::new(); max_regs];
    let add_shape = |vec: &mut Vec<u32>, sid: u32| {
        if sid != u32::MAX && !vec.contains(&sid) && vec.len() < PIC_MAX {
            vec.push(sid);
        }
    };

    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => {
                let ic = ics[ins.b as usize];
                let r = ins.a as usize;
                match ic.state {
                    1 | 3 => add_shape(&mut reg_shapes[r], ic.shape_id),
                    4 => {
                        let n = (ic.pic_len as usize).min(PIC_MAX);
                        for e in &ic.entries[..n] {
                            add_shape(&mut reg_shapes[r], e.shape_id);
                        }
                    }
                    _ => {}
                }
            }
            Op::SetProp => {
                let ic = ics[ins.b as usize];
                let r = ins.dst as usize;
                match ic.state {
                    1 => add_shape(&mut reg_shapes[r], ic.shape_id),
                    4 => {
                        let n = (ic.pic_len as usize).min(PIC_MAX);
                        for e in &ic.entries[..n] {
                            if e.kind == 1 {
                                add_shape(&mut reg_shapes[r], e.shape_id);
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    // Infer known builtin root shapes from `GetGlobal("DataView"/"Map"/"Set"/"WeakMap") + Construct`
    // (propagated through `Move`) so cold (`state == 0`) prototype method ICs work seamlessly on
    // early Loop-1 OSR before later loops have ever run!
    let mut ctor_root_shape: Vec<Option<u32>> = vec![None; max_regs];
    let mut last_global: Vec<Option<Atom>> = vec![None; max_regs];
    for ins in &chunk.code {
        let dst = ins.dst as usize;
        match ins.op {
            Op::GetGlobal => {
                if dst < max_regs {
                    last_global[dst] = Some(Atom(ins.get_u32()));
                }
            }
            Op::Construct => {
                if dst < max_regs {
                    let root = last_global
                        .get(ins.a as usize)
                        .copied()
                        .flatten()
                        .and_then(|atom| match vm.interner.resolve(atom) {
                            "DataView" if vm.heap.data_view_proto != u32::MAX => {
                                Some(vm.heap.data_view_root_shape)
                            }
                            "Map" if vm.heap.map_proto != u32::MAX => Some(vm.heap.map_root_shape),
                            "Set" if vm.heap.set_proto != u32::MAX => Some(vm.heap.set_root_shape),
                            "WeakMap" if vm.heap.weak_map_proto != u32::MAX => {
                                Some(vm.heap.weak_map_root_shape)
                            }
                            _ => None,
                        });
                    if let Some(rs) = root {
                        ctor_root_shape[dst] = Some(rs);
                    }
                    last_global[dst] = None;
                }
            }
            Op::Move => {
                let src = ins.a as usize;
                if dst < max_regs && src < max_regs {
                    if ctor_root_shape[dst].is_none() {
                        ctor_root_shape[dst] = ctor_root_shape[src];
                    }
                    last_global[dst] = last_global[src];
                }
            }
            _ => {
                if let Some(w) = pic::instr_writes_reg(*ins) {
                    if (w as usize) < max_regs {
                        last_global[w as usize] = None;
                    }
                }
            }
        }
    }

    // One pass of copy propagation across `Move` instructions (only when target has no shapes yet)
    for ins in &chunk.code {
        if ins.op == Op::Move {
            let src = ins.a as usize;
            let dst = ins.dst as usize;
            if reg_shapes[dst].is_empty() && !reg_shapes[src].is_empty() {
                let cloned = reg_shapes[src].clone();
                reg_shapes[dst] = cloned;
            }
        }
    }

    // Fill cold (`state == 0`) GetProp / SetProp ICs from observed shapes on the same register,
    // or synthesized builtin prototype ICs (`state == 3`) from constructor root shapes.
    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => {
                let ic_idx = ins.b as usize;
                if ics[ic_idx].state != 0 {
                    continue;
                }
                let shapes = &reg_shapes[ins.a as usize];
                let atom = ics[ic_idx].atom;
                if shapes.is_empty() {
                    if let Some(root_sid) = ctor_root_shape[ins.a as usize] {
                        if let Some((proto_obj, slot, fn_val)) =
                            pic::resolve_proto_prop_for_shape(vm, root_sid, atom)
                        {
                            if classify_builtin(vm, fn_val).is_some() {
                                ics[ic_idx].state = 3;
                                ics[ic_idx].shape_id = root_sid;
                                ics[ic_idx].proto_obj = proto_obj;
                                ics[ic_idx].slot = slot;
                            }
                        }
                    }
                    continue;
                }
                let mut resolved_entries: Vec<(u32, u16)> = Vec::with_capacity(shapes.len());
                let mut all_ok = true;
                for &sid in shapes {
                    if pic::has_accessor_on_shape_chain(vm, sid, atom) {
                        all_ok = false;
                        break;
                    }
                    if let Some(slot) = vm.heap.shapes.get(sid).lookup(atom) {
                        resolved_entries.push((sid, slot));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || resolved_entries.is_empty() {
                    continue;
                }
                if resolved_entries.len() == 1 {
                    ics[ic_idx].state = 1;
                    ics[ic_idx].shape_id = resolved_entries[0].0;
                    ics[ic_idx].slot = resolved_entries[0].1;
                } else if resolved_entries.len() <= PIC_MAX {
                    ics[ic_idx].state = 4;
                    ics[ic_idx].pic_len = resolved_entries.len() as u8;
                    for (i, &(sid, slot)) in resolved_entries.iter().enumerate() {
                        ics[ic_idx].entries[i] = PicEntry {
                            shape_id: sid,
                            target_shape_id: u32::MAX,
                            proto_obj: u32::MAX,
                            slot,
                            kind: 1,
                            _pad: 0,
                        };
                    }
                }
            }
            Op::SetProp => {
                let ic_idx = ins.b as usize;
                if ics[ic_idx].state != 0 {
                    continue;
                }
                let shapes = &reg_shapes[ins.dst as usize];
                if shapes.len() != 1 {
                    continue;
                }
                let sid = shapes[0];
                let atom = ics[ic_idx].atom;
                if pic::has_accessor_on_shape_chain(vm, sid, atom) {
                    continue;
                }
                if let Some(slot) = vm.heap.shapes.get(sid).lookup(atom) {
                    ics[ic_idx].state = 1;
                    ics[ic_idx].shape_id = sid;
                    ics[ic_idx].slot = slot;
                }
            }
            _ => {}
        }
    }

    ics
}

// ============================================================================
// Inline Cranelift IR Emitters for `Math.*` Builtins
// ============================================================================

#[inline]
fn emit_box_i32(b: &mut FunctionBuilder, iv: ClVal) -> ClVal {
    let ext = b.ins().uextend(types::I64, iv);
    let tag = b.ins().iconst(types::I64, TAG_INT as i64);
    b.ins().bor(ext, tag)
}

#[inline]
fn emit_box_f64_canon(b: &mut FunctionBuilder, fv: ClVal, mem_plain: MemFlagsData) -> ClVal {
    let is_nan = b.ins().fcmp(FloatCC::NotEqual, fv, fv);
    let raw = b.ins().bitcast(types::I64, mem_plain, fv);
    let canon = b.ins().iconst(types::I64, CANONICAL_NAN as i64);
    b.ins().select(is_nan, canon, raw)
}

/// Boxes an `f64` matching `Value::from_number`: stores lossless `i32` (excluding `-0.0`)
/// as `TAG_INT`, otherwise canonical IEEE-754 `f64`.
pub fn emit_box_f64_or_int(b: &mut FunctionBuilder, fv: ClVal, mem_plain: MemFlagsData) -> ClVal {
    let iv = b.ins().fcvt_to_sint_sat(types::I32, fv);
    let back = b.ins().fcvt_from_sint(types::F64, iv);
    let eq = b.ins().fcmp(FloatCC::Equal, back, fv);
    let raw = b.ins().bitcast(types::I64, mem_plain, fv);
    let neg_zero_bits = b.ins().iconst(types::I64, (-0.0f64).to_bits() as i64);
    let not_neg_zero = b.ins().icmp(IntCC::NotEqual, raw, neg_zero_bits);
    let as_int = b.ins().band(eq, not_neg_zero);
    let int_bits = emit_box_i32(b, iv);
    let flt_bits = emit_box_f64_canon(b, fv, mem_plain);
    b.ins().select(as_int, int_bits, flt_bits)
}

/// Emits an inline `Math.*` intrinsic on boxed `I64` arguments, jumping to `slow_blk` on
/// non-fast-path types/edge cases. Returns the boxed `I64` result.
pub fn emit_math_intrinsic_boxed(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    builtin: KnownBuiltin,
    args: &[ClVal],
    slow_blk: Block,
) -> ClVal {
    match builtin {
        KnownBuiltin::MathImul => {
            let a = args[0];
            let c = args[1];
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let xa = b.ins().bxor(a, tag_c);
            let xc = b.ins().bxor(c, tag_c);
            let ored = b.ins().bor(xa, xc);
            let sh = b.ins().ushr_imm_u(ored, 48);
            let both_i = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
            let ok = b.create_block();
            b.ins().brif(both_i, ok, &[], slow_blk, &[]);
            b.switch_to_block(ok);
            let ai = b.ins().ireduce(types::I32, a);
            let ci = b.ins().ireduce(types::I32, c);
            let prod = b.ins().imul(ai, ci);
            emit_box_i32(b, prod)
        }
        KnownBuiltin::MathFloor | KnownBuiltin::MathCeil | KnownBuiltin::MathTrunc => {
            let x = args[0];
            let is_i = pic::emit_is_tag(b, x, TAG_INT);
            let chk_f = b.create_block();
            let flt_blk = b.create_block();
            let done = b.create_block();
            b.append_block_param(done, types::I64);
            b.ins().brif(is_i, done, &[x.into()], chk_f, &[]);

            b.switch_to_block(chk_f);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_f = b.ins().icmp(IntCC::UnsignedLessThan, x, tag_c);
            b.ins().brif(is_f, flt_blk, &[], slow_blk, &[]);

            b.switch_to_block(flt_blk);
            let fv = b.ins().bitcast(types::F64, mem_plain, x);
            let res_f = match builtin {
                KnownBuiltin::MathFloor => b.ins().floor(fv),
                KnownBuiltin::MathCeil => b.ins().ceil(fv),
                KnownBuiltin::MathTrunc => b.ins().trunc(fv),
                _ => unreachable!(),
            };
            let boxed = emit_box_f64_or_int(b, res_f, mem_plain);
            b.ins().jump(done, &[boxed.into()]);

            b.switch_to_block(done);
            b.block_params(done)[0]
        }
        KnownBuiltin::MathRound => {
            let x = args[0];
            let is_i = pic::emit_is_tag(b, x, TAG_INT);
            let chk_f = b.create_block();
            let flt_blk = b.create_block();
            let pos_blk = b.create_block();
            let done = b.create_block();
            b.append_block_param(done, types::I64);
            b.ins().brif(is_i, done, &[x.into()], chk_f, &[]);

            b.switch_to_block(chk_f);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_f = b.ins().icmp(IntCC::UnsignedLessThan, x, tag_c);
            b.ins().brif(is_f, flt_blk, &[], slow_blk, &[]);

            // Exact ECMA-262 Math.round for non-negative finite `0.0 <= x < 2^52`:
            // `f = floor(x); r = (x - f >= 0.5) ? f + 1.0 : f` (zero double-rounding bug!).
            // Negative / `-0.0` / `>= 2^52` / NaN / Inf fall through cleanly to `slow_blk`.
            b.switch_to_block(flt_blk);
            let fv = b.ins().bitcast(types::F64, mem_plain, x);
            let z_c = b.ins().f64const(0.0);
            let max_c = b.ins().f64const(4503599627370496.0);
            let gt_z = b.ins().fcmp(FloatCC::GreaterThan, fv, z_c);
            let lt_max = b.ins().fcmp(FloatCC::LessThan, fv, max_c);
            let fast_pos = b.ins().band(gt_z, lt_max);
            b.ins().brif(fast_pos, pos_blk, &[], slow_blk, &[]);

            b.switch_to_block(pos_blk);
            let fl = b.ins().floor(fv);
            let frac = b.ins().fsub(fv, fl);
            let half = b.ins().f64const(0.5);
            let one = b.ins().f64const(1.0);
            let up = b.ins().fcmp(FloatCC::GreaterThanOrEqual, frac, half);
            let fl_p1 = b.ins().fadd(fl, one);
            let rf = b.ins().select(up, fl_p1, fl);
            let boxed = emit_box_f64_or_int(b, rf, mem_plain);
            b.ins().jump(done, &[boxed.into()]);

            b.switch_to_block(done);
            b.block_params(done)[0]
        }
        KnownBuiltin::MathAbs => {
            let x = args[0];
            let is_i = pic::emit_is_tag(b, x, TAG_INT);
            let int_blk = b.create_block();
            let chk_f = b.create_block();
            let flt_blk = b.create_block();
            let done = b.create_block();
            b.append_block_param(done, types::I64);
            b.ins().brif(is_i, int_blk, &[], chk_f, &[]);

            b.switch_to_block(int_blk);
            let iv = b.ins().ireduce(types::I32, x);
            let is_min = b.ins().icmp_imm_s(IntCC::Equal, iv, i32::MIN as i64);
            let int_ok = b.create_block();
            b.ins().brif(is_min, slow_blk, &[], int_ok, &[]);
            b.switch_to_block(int_ok);
            let av = b.ins().iabs(iv);
            let boxed = emit_box_i32(b, av);
            b.ins().jump(done, &[boxed.into()]);

            b.switch_to_block(chk_f);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_f = b.ins().icmp(IntCC::UnsignedLessThan, x, tag_c);
            b.ins().brif(is_f, flt_blk, &[], slow_blk, &[]);

            b.switch_to_block(flt_blk);
            let fv = b.ins().bitcast(types::F64, mem_plain, x);
            let af = b.ins().fabs(fv);
            let boxed = emit_box_f64_or_int(b, af, mem_plain);
            b.ins().jump(done, &[boxed.into()]);

            b.switch_to_block(done);
            b.block_params(done)[0]
        }
        KnownBuiltin::MathSqrt => {
            let x = args[0];
            let prim_c = b.ins().iconst(types::I64, TAG_PRIM as i64);
            let is_num = b.ins().icmp(IntCC::UnsignedLessThan, x, prim_c);
            let ok = b.create_block();
            b.ins().brif(is_num, ok, &[], slow_blk, &[]);
            b.switch_to_block(ok);
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let is_i = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, x, tag_c);
            let iv = b.ins().ireduce(types::I32, x);
            let fi = b.ins().fcvt_from_sint(types::F64, iv);
            let ff = b.ins().bitcast(types::F64, mem_plain, x);
            let fv = b.ins().select(is_i, fi, ff);
            let sf = b.ins().sqrt(fv);
            emit_box_f64_canon(b, sf, mem_plain)
        }
        KnownBuiltin::MathMin | KnownBuiltin::MathMax => {
            let a = args[0];
            let c = args[1];
            let tag_c = b.ins().iconst(types::I64, TAG_INT as i64);
            let xa = b.ins().bxor(a, tag_c);
            let xc = b.ins().bxor(c, tag_c);
            let ored = b.ins().bor(xa, xc);
            let sh = b.ins().ushr_imm_u(ored, 48);
            let both_i = b.ins().icmp_imm_s(IntCC::Equal, sh, 0);
            let ok = b.create_block();
            b.ins().brif(both_i, ok, &[], slow_blk, &[]);
            b.switch_to_block(ok);
            let ai = b.ins().ireduce(types::I32, a);
            let ci = b.ins().ireduce(types::I32, c);
            let res = if builtin == KnownBuiltin::MathMin {
                b.ins().smin(ai, ci)
            } else {
                b.ins().smax(ai, ci)
            };
            emit_box_i32(b, res)
        }
        KnownBuiltin::MathClz32 => {
            let x = args[0];
            let is_i = pic::emit_is_tag(b, x, TAG_INT);
            let ok = b.create_block();
            b.ins().brif(is_i, ok, &[], slow_blk, &[]);
            b.switch_to_block(ok);
            let iv = b.ins().ireduce(types::I32, x);
            let lz = b.ins().clz(iv);
            emit_box_i32(b, lz)
        }
        _ => unreachable!("non-Math builtin passed to emit_math_intrinsic_boxed"),
    }
}

// ============================================================================
// Non-Object-Mutating Fast Helpers for Map, Set, String GetElem, Object Literal, Iterators
// ============================================================================

#[inline(always)]
fn canonicalize_zero_key(v: Value) -> Value {
    if v.bits() == (-0.0f64).to_bits() {
        Value::from_int(0)
    } else {
        v
    }
}

/// Fast inline key hash for `Map`/`Set` hot paths (avoids cold float/BigInt branches for
/// the 99% string/int cases while preserving exact `SameValueZero` semantics).
#[inline(always)]
fn fast_map_key_hash(vm: &Vm, key_bits: u64) -> u64 {
    let key = Value::from_bits(key_bits);
    if let Some(sid) = key.as_str_id() {
        let s = vm.heap.str_ref(sid);
        if s.len() <= 32 {
            return key_bits;
        }
        return map_key_hash(&vm.heap, key);
    }
    if key.is_int() {
        let i = key.as_int_unchecked();
        return if i == 0 { 0u64 } else { key_bits };
    }
    map_key_hash(&vm.heap, key)
}

/// Fast `Map.prototype.get(key)` without `active_frames`, `sync_jit_ptrs`, or JIT cache invalidation.
/// Returns `Value::EMPTY.bits()` iff `map_bits` is not an `ObjKind::Map` (caller falls back to slow path).
pub extern "C" fn jit_map_get_fast(vm: *const Vm, map_bits: u64, key_bits: u64) -> u64 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let kh = fast_map_key_hash(vm, key_bits);
    let m = unsafe { vm.heap.maps.get_unchecked(obj.extra as usize) };
    if let Some(&idx) = m.index.get(&kh) {
        unsafe { m.entries.get_unchecked(idx).1.bits() }
    } else {
        Value::UNDEFINED.bits()
    }
}

/// Fast `Map.prototype.has(key)` without `active_frames` or JIT cache invalidation.
pub extern "C" fn jit_map_has_fast(vm: *const Vm, map_bits: u64, key_bits: u64) -> u64 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let kh = fast_map_key_hash(vm, key_bits);
    let m = unsafe { vm.heap.maps.get_unchecked(obj.extra as usize) };
    Value::from_bool(m.index.contains_key(&kh)).bits()
}

/// Fast `Map.prototype.set(key, val)` — mutates ONLY `vm.heap.maps[mid]` (never touches
/// `objects`/`array_headers`/`overflow_headers`/`shapes`, so NO JIT cache invalidation needed!).
pub extern "C" fn jit_map_set_fast(
    vm: *mut Vm,
    map_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(map_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
    if obj.kind != ObjKind::Map {
        return Value::EMPTY.bits();
    }
    let key = canonicalize_zero_key(Value::from_bits(key_bits));
    let val = Value::from_bits(val_bits);
    let kh = fast_map_key_hash(vm, key.bits());
    let m = unsafe { vm.heap.maps.get_unchecked_mut(obj.extra as usize) };
    match m.index.entry(kh) {
        std::collections::hash_map::Entry::Occupied(e) => {
            unsafe { m.entries.get_unchecked_mut(*e.get()).1 = val };
        }
        std::collections::hash_map::Entry::Vacant(e) => {
            let idx = m.entries.len();
            m.entries.push((key, val));
            e.insert(idx);
            m.live_count += 1;
        }
    }
    map_bits
}

/// Fast `Set.prototype.has(val)` without `active_frames` or JIT cache invalidation.
pub extern "C" fn jit_set_has_fast(vm: *const Vm, set_bits: u64, val_bits: u64) -> u64 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Set {
        return Value::EMPTY.bits();
    }
    let key = Value::from_bits(val_bits);
    let kh = map_key_hash(&vm.heap, key);
    Value::from_bool(vm.heap.sets[obj.extra as usize].index.contains_key(&kh)).bits()
}

/// Fast `Set.prototype.add(val)` — mutates ONLY `vm.heap.sets[sid]`.
pub extern "C" fn jit_set_add_fast(vm: *mut Vm, set_bits: u64, val_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Set {
        return Value::EMPTY.bits();
    }
    let val = canonicalize_zero_key(Value::from_bits(val_bits));
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[obj.extra as usize];
    if let std::collections::hash_map::Entry::Vacant(e) = s.index.entry(kh) {
        let idx = s.items.len();
        s.items.push(val);
        e.insert(idx);
        s.live_count += 1;
    }
    set_bits
}

/// Fast `WeakMap.prototype.get(key)` for object keys using the 1-entry inline MRU slot.
/// Returns `Value::EMPTY.bits()` on non-WeakMap receiver or non-object key (caller falls back).
pub extern "C" fn jit_weak_map_get_fast(vm: *mut Vm, wm_bits: u64, key_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let wm = &mut vm.heap.weak_maps[obj.extra as usize];
    if wm.inline_key == key_bits {
        return wm.inline_val.bits();
    }
    if wm.entries.is_empty() {
        return Value::UNDEFINED.bits();
    }
    if let Some(&v) = wm.entries.get(&key_bits) {
        wm.inline_key = key_bits;
        wm.inline_val = v;
        v.bits()
    } else {
        Value::UNDEFINED.bits()
    }
}

/// Fast `WeakMap.prototype.has(key)` for object keys.
pub extern "C" fn jit_weak_map_has_fast(vm: *const Vm, wm_bits: u64, key_bits: u64) -> u64 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let wm = &vm.heap.weak_maps[obj.extra as usize];
    if wm.inline_key == key_bits {
        return Value::TRUE.bits();
    }
    if wm.entries.is_empty() {
        return Value::FALSE.bits();
    }
    Value::from_bool(wm.entries.contains_key(&key_bits)).bits()
}

/// Fast `WeakMap.prototype.set(key, val)` for object keys — mutates ONLY `vm.heap.weak_maps[wmid]`.
pub extern "C" fn jit_weak_map_set_fast(
    vm: *mut Vm,
    wm_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::WeakMap {
        return Value::EMPTY.bits();
    }
    if !Value::from_bits(key_bits).is_obj() {
        return Value::EMPTY.bits();
    }
    let val = Value::from_bits(val_bits);
    let wm = &mut vm.heap.weak_maps[obj.extra as usize];
    if wm.inline_key == 0 || wm.inline_key == key_bits {
        wm.inline_key = key_bits;
        wm.inline_val = val;
        if !wm.entries.is_empty() {
            wm.entries.insert(key_bits, val);
        }
    } else {
        if wm.entries.is_empty() {
            wm.entries.insert(wm.inline_key, wm.inline_val);
        }
        wm.entries.insert(key_bits, val);
        wm.inline_key = key_bits;
        wm.inline_val = val;
    }
    wm_bits
}

/// Fast read-only own-property lookup for `obj[str_key]` on plain objects (e.g. `out[cfg.plan]`).
/// Writes the inline slot (`< INLINE_SLOTS`) into `*out_slot` (or `u32::MAX` if overflow/non-cacheable)
/// so the JIT can populate an inline `(shape_id, key_bits) -> inline_slot` cache.
/// Returns `Value::EMPTY.bits()` on miss / non-plain / accessor so caller falls back to `jit_get_elem`.
/// Never allocates, never throws, never invalidates JIT caches!
pub extern "C" fn jit_get_own_str_prop_slot(
    vm: *const Vm,
    obj_bits: u64,
    key_bits: u64,
    out_slot: *mut u32,
) -> u64 {
    let vm = unsafe { &*vm };
    unsafe {
        *out_slot = u32::MAX;
    }
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return Value::EMPTY.bits();
    };
    let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Plain || (obj.flags & FLAG_HAS_OWN_META) != 0 {
        return Value::EMPTY.bits();
    }
    let s = vm.heap.str_ref(sid);
    let Some(atom) = vm.interner.lookup(s) else {
        return Value::EMPTY.bits();
    };
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(oid, atom)) {
        return Value::EMPTY.bits();
    }
    if let Some(slot) = vm.heap.shapes.get(obj.shape).lookup(atom) {
        if (slot as usize) < INLINE_SLOTS {
            unsafe {
                *out_slot = slot as u32;
            }
        }
        return vm.heap.get_slot(oid, slot).bits();
    }
    Value::EMPTY.bits()
}

/// Fast non-reallocating overwrite of an existing own writable property on a plain object
/// (`obj[str_key] = val`). Returns `1` on hit, `0` on miss (caller falls back to `jit_set_elem`).
/// Never allocates, never mutates shapes, never invalidates JIT caches!
pub extern "C" fn jit_set_own_str_prop(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u32 {
    let vm = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return 0;
    };
    let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
        return 0;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Plain || obj.flags != 0 {
        return 0;
    }
    let s = vm.heap.str_ref(sid);
    let Some(atom) = vm.interner.lookup(s) else {
        return 0;
    };
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(oid, atom)) {
        return 0;
    }
    if let Some(slot) = vm.heap.shapes.get(obj.shape).lookup(atom) {
        vm.heap.set_slot(oid, slot, Value::from_bits(val_bits));
        return 1;
    }
    0
}

// ============================================================================
// Captured-Local Upvalue Cell Helpers (Step 4A/4B: Closures with Upvalues)
// ============================================================================

/// Allocates a nested closure whose upvalues capture locals and/or outer upvalues of a JITted
/// function. `cell_ids[0..max_regs]` holds each captured local's current heap `UpvalueId`
/// (`u32::MAX` if not yet boxed); any newly captured local gets a fresh `UpvalueState::Closed`
/// cell and writes its new `UpvalueId` back into `cell_ids[r]`. Non-local captures (`!d.is_local`)
/// reuse the caller's existing upvalue ID directly via `vm.jit_closure_uv_ptr`.
pub extern "C" fn jit_create_closure_with_cells(
    vm: *mut Vm,
    target_chunk: u32,
    cell_ids: *mut u32,
    reg_vals: *const u64,
    max_regs: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let descs = vm_ref.program.chunks[target_chunk as usize].upvalues.clone();
    let max_r = max_regs as usize;
    let mut uvs = Vec::with_capacity(descs.len());
    for d in descs {
        let uv_id = if d.is_local {
            let r = d.index as usize;
            debug_assert!(r < max_r && !cell_ids.is_null() && !reg_vals.is_null());
            let cell_slot = unsafe { &mut *cell_ids.add(r) };
            if *cell_slot != u32::MAX {
                *cell_slot
            } else {
                let init_bits = unsafe { *reg_vals.add(r) };
                let id = vm_ref
                    .heap
                    .alloc_upvalue(UpvalueState::Closed(Value::from_bits(init_bits)));
                *cell_slot = id;
                id
            }
        } else {
            debug_assert!(!vm_ref.jit_closure_uv_ptr.is_null());
            unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) }
        };
        uvs.push(uv_id);
    }
    let oid = vm_ref.heap.alloc_closure(target_chunk, uvs);
    vm_ref.init_closure_proto(oid, target_chunk as usize);
    vm_ref.sync_jit_ptrs();
    Value::from_obj_id(oid).bits()
}

// ============================================================================
// Synchronous Iterator Helpers (`Op::IterInit`, `Op::IterNext`, `Op::IterClose`)
// ============================================================================

pub extern "C" fn jit_iter_init(vm: *mut Vm, iterable_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    match vm.iter_init(Value::from_bits(iterable_bits)) {
        Ok(iter) => {
            vm.sync_jit_ptrs();
            iter.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            JIT_EXCEPTION_BITS
        }
    }
}

/// Steps `iter_bits`, writing `Value::from_bool(done).bits()` into `*done_out`, and returning
/// the yielded value's bits (or `JIT_EXCEPTION_BITS` on exception).
pub extern "C" fn jit_iter_next(vm: *mut Vm, iter_bits: u64, done_out: *mut u64) -> u64 {
    let vm = unsafe { &mut *vm };
    unsafe {
        *done_out = Value::TRUE.bits();
    }
    match vm.iter_next(Value::from_bits(iter_bits)) {
        Ok((val, done)) => {
            vm.sync_jit_ptrs();
            unsafe {
                *done_out = Value::from_bool(done).bits();
            }
            val.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            JIT_EXCEPTION_BITS
        }
    }
}

/// Synchronous `IteratorClose` helper when `!done` (`is_abrupt = flags & 1`).
pub extern "C" fn jit_iter_close(vm: *mut Vm, iter_bits: u64, done_bits: u64, flags: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    if vm.is_truthy(Value::from_bits(done_bits)) {
        return 0;
    }
    let iter_val = Value::from_bits(iter_bits);
    if !iter_val.is_obj() {
        return 0;
    }
    let is_abrupt = (flags & 1) != 0;
    let ret_key = Value::from_str_id(vm.heap.alloc_str("return"));
    let ret_fn = match vm.get_elem(iter_val, ret_key) {
        Ok(v) => v,
        Err(e) => {
            vm.sync_jit_ptrs();
            if is_abrupt {
                return 0;
            }
            vm.pending_exception_bits = e.bits();
            return JIT_EXCEPTION_BITS;
        }
    };
    if ret_fn.is_nullish() {
        vm.sync_jit_ptrs();
        return 0;
    }
    match vm.call_value(ret_fn, iter_val, &[]) {
        Ok(res) => {
            vm.sync_jit_ptrs();
            if !is_abrupt && !res.is_obj() {
                let err = vm.throw_type_error("Iterator result is not an object");
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = err.bits();
                return JIT_EXCEPTION_BITS;
            }
            0
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            if is_abrupt {
                return 0;
            }
            vm.pending_exception_bits = e.bits();
            JIT_EXCEPTION_BITS
        }
    }
}

use crate::inline_method;
use crate::pic;
use crate::SpecType;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, InstBuilder, MemFlagsData, Value as ClVal};
use cranelift_frontend::FunctionBuilder;
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, Op, PicEntry, PropIc, PIC_MAX};
use kodra_vm::heap::UpvalueState;
use kodra_vm::value::CANONICAL_NAN;
use kodra_vm::{
    ObjKind, TypedArrayKind, Value, Vm, INLINE_SLOTS, JIT_EXCEPTION_BITS, TAG_INT, TAG_PRIM,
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
    StrTrim,
    StrToLower,
    StrStartsWith,
    StrEndsWith,
    StrIndexOf,
    StrCharCodeAt,
    StrCodePointAt,
    StrCharAt,
    StrSlice,
    StrSubstring,
    StrReplaceAll,
    ArrJoin,
    ArrPush,
    ArrPop,
    ArrIsArray,
    RegExpTest,
    RegExpExec,
    ObjectKeys,
    ObjectEntries,
    ReflectOwnKeys,
}

impl KnownBuiltin {
    /// Returns `true` iff this builtin's fast C-ABI helper can allocate in `vm.heap.objects`
    /// (potentially moving `vm.objects_ptr` / `vm.array_headers_ptr`), requiring
    /// `on_vm_mutating_call` and exclusion from `non_mutating_calls`.
    #[inline]
    pub const fn allocates_objects(self) -> bool {
        matches!(
            self,
            Self::RegExpExec | Self::ObjectKeys | Self::ObjectEntries | Self::ReflectOwnKeys
        )
    }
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
        KnownBuiltin::ArrJoin => argc == 0 || argc == 1,
        KnownBuiltin::ArrPop => argc == 0,
        KnownBuiltin::ArrPush | KnownBuiltin::RegExpTest | KnownBuiltin::RegExpExec => argc == 1,
        _ => false,
    }
}

/// Checks whether a `String.prototype.*` `KnownBuiltin` matches a `CallThis` argument count.
pub fn is_string_proto_builtin_arity_ok(kb: KnownBuiltin, argc: usize) -> bool {
    match kb {
        KnownBuiltin::StrTrim | KnownBuiltin::StrToLower => argc == 0,
        KnownBuiltin::StrEndsWith => argc == 1,
        KnownBuiltin::StrStartsWith | KnownBuiltin::StrIndexOf => argc == 1 || argc == 2,
        KnownBuiltin::StrCharCodeAt | KnownBuiltin::StrCodePointAt | KnownBuiltin::StrCharAt => {
            argc == 0 || argc == 1
        }
        KnownBuiltin::StrSlice => argc <= 2,
        KnownBuiltin::StrSubstring => argc == 1 || argc == 2,
        KnownBuiltin::StrReplaceAll => argc == 2,
        _ => false,
    }
}

/// Resolves an unmodified `String.prototype.<atom>` native builtin to `(fn_val, KnownBuiltin)`.
pub fn resolve_string_proto_builtin_fn(vm: &Vm, atom: Atom) -> Option<(Value, KnownBuiltin)> {
    let sp = vm.heap.string_proto;
    if sp == u32::MAX {
        return None;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(sp, atom)) {
        return None;
    }
    let fn_val = vm.heap.get_own_prop(sp, atom)?;
    let kb = classify_builtin(vm, fn_val)?;
    if matches!(
        kb,
        KnownBuiltin::StrTrim
            | KnownBuiltin::StrToLower
            | KnownBuiltin::StrStartsWith
            | KnownBuiltin::StrEndsWith
            | KnownBuiltin::StrIndexOf
            | KnownBuiltin::StrCharCodeAt
            | KnownBuiltin::StrCodePointAt
            | KnownBuiltin::StrCharAt
            | KnownBuiltin::StrSlice
            | KnownBuiltin::StrSubstring
            | KnownBuiltin::StrReplaceAll
    ) {
        Some((fn_val, kb))
    } else {
        None
    }
}

/// Resolves a fused `GetProp` + `CallThis` on a primitive string receiver.
pub fn resolve_fused_string_proto_builtin(
    vm: &Vm,
    atom: Atom,
    argc: usize,
) -> Option<KnownBuiltin> {
    let (_, kb) = resolve_string_proto_builtin_fn(vm, atom)?;
    is_string_proto_builtin_arity_ok(kb, argc).then_some(kb)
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

/// Resolves a fused `GetGlobal 'Math'|'Array'` + `GetProp` + `CallThis` site (even when `ic.state == 0`)
/// to `(recv_bits, recv_oid, recv_shape_id, slot, expected_fn_bits, KnownBuiltin)`.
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
    let mut global_atom: Option<Atom> = None;
    while k > 0 && !leaders.contains(&k) {
        k -= 1;
        let prev = chunk.code[k];
        if pic::instr_writes_reg(prev) == Some(recv_reg) {
            if prev.op == Op::GetGlobal {
                let a = Atom(prev.get_u32());
                if a == atoms::MATH
                    || a == atoms::ARRAY
                    || a == atoms::OBJECT
                    || a == atoms::REFLECT
                {
                    global_atom = Some(a);
                }
            }
            break;
        }
    }
    let g_atom = global_atom?;
    let recv_val = vm.get_global(g_atom)?;
    let recv_oid = recv_val.as_obj_id()?;
    let recv_obj = vm.heap.objects.get(recv_oid as usize)?;
    if g_atom == atoms::MATH || g_atom == atoms::REFLECT {
        if recv_obj.kind != ObjKind::Plain
            || vm.heap.shapes.get(recv_obj.shape).has_own_accessor
        {
            return None;
        }
    } else if g_atom == atoms::OBJECT {
        if recv_obj.kind != ObjKind::NativeFn
            || vm.heap.shapes.get(recv_obj.shape).has_own_accessor
        {
            return None;
        }
    } else if recv_obj.kind != ObjKind::NativeFn || !vm.heap.is_proto(recv_oid) {
        return None;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(recv_oid, atom)) {
        return None;
    }
    let slot = vm.heap.shapes.get(recv_obj.shape).lookup(atom)?;
    let fn_val = vm.heap.get_slot(recv_oid, slot);
    let kb = classify_builtin(vm, fn_val)?;
    let arity_ok = if g_atom == atoms::MATH {
        is_math_builtin_arity_ok(kb, argc)
    } else if g_atom == atoms::ARRAY {
        kb == KnownBuiltin::ArrIsArray && argc == 1
    } else if g_atom == atoms::OBJECT {
        matches!(kb, KnownBuiltin::ObjectKeys | KnownBuiltin::ObjectEntries) && argc == 1
    } else {
        kb == KnownBuiltin::ReflectOwnKeys && argc == 1
    };
    if !arity_ok {
        return None;
    }
    Some((
        recv_val.bits(),
        recv_oid,
        recv_obj.shape,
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
    if fn_oid != u32::MAX {
        if fn_oid == vm.orig_regexp_test_oid {
            return Some(KnownBuiltin::RegExpTest);
        }
        if fn_oid == vm.orig_regexp_exec_oid {
            return Some(KnownBuiltin::RegExpExec);
        }
        if fn_oid == vm.orig_array_push_oid {
            return Some(KnownBuiltin::ArrPush);
        }
        if fn_oid == vm.orig_array_pop_oid {
            return Some(KnownBuiltin::ArrPop);
        }
        if fn_oid == vm.orig_array_is_array_oid {
            return Some(KnownBuiltin::ArrIsArray);
        }
        if fn_oid == vm.orig_object_keys_oid {
            return Some(KnownBuiltin::ObjectKeys);
        }
        if fn_oid == vm.orig_object_entries_oid {
            return Some(KnownBuiltin::ObjectEntries);
        }
        if fn_oid == vm.orig_reflect_own_keys_oid {
            return Some(KnownBuiltin::ReflectOwnKeys);
        }
        if fn_oid == vm.orig_str_slice_oid {
            return Some(KnownBuiltin::StrSlice);
        }
        if fn_oid == vm.orig_str_char_code_at_oid {
            return Some(KnownBuiltin::StrCharCodeAt);
        }
        if fn_oid == vm.orig_str_index_of_oid {
            return Some(KnownBuiltin::StrIndexOf);
        }
        if fn_oid == vm.orig_str_starts_with_oid {
            return Some(KnownBuiltin::StrStartsWith);
        }
        if fn_oid == vm.orig_map_get_oid {
            return Some(KnownBuiltin::MapGet);
        }
        if fn_oid == vm.orig_set_has_oid {
            return Some(KnownBuiltin::SetHas);
        }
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
    let strp = vm.heap.string_proto;
    if strp != u32::MAX {
        let kb = match vm.interner.resolve(native.name) {
            "trim" => Some(KnownBuiltin::StrTrim),
            "toLowerCase" => Some(KnownBuiltin::StrToLower),
            "startsWith" => Some(KnownBuiltin::StrStartsWith),
            "endsWith" => Some(KnownBuiltin::StrEndsWith),
            "indexOf" => Some(KnownBuiltin::StrIndexOf),
            "charCodeAt" => Some(KnownBuiltin::StrCharCodeAt),
            "codePointAt" => Some(KnownBuiltin::StrCodePointAt),
            "charAt" => Some(KnownBuiltin::StrCharAt),
            "slice" => Some(KnownBuiltin::StrSlice),
            "substring" => Some(KnownBuiltin::StrSubstring),
            "replaceAll" => Some(KnownBuiltin::StrReplaceAll),
            _ => None,
        };
        if let Some(kb) = kb {
            if vm.heap.get_own_prop(strp, native.name) == Some(fn_val) {
                return Some(kb);
            }
        }
    }
    let ap = vm.heap.array_proto;
    if ap != u32::MAX
        && vm.interner.resolve(native.name) == "join"
        && vm.heap.get_own_prop(ap, native.name) == Some(fn_val)
    {
        return Some(KnownBuiltin::ArrJoin);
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
        4 => {
            let n = (ic.pic_len as usize).min(ic.entries.len());
            if n == 0 {
                return None;
            }
            let mut common: Option<Value> = None;
            for i in 0..n {
                let e = ic.entries[i];
                if e.kind != 3 {
                    return None;
                }
                let (proto_obj, slot, val) =
                    pic::resolve_proto_prop_for_shape(vm, e.shape_id, ic.atom)?;
                if proto_obj != e.proto_obj || slot != e.slot {
                    return None;
                }
                match common {
                    None => common = Some(val),
                    Some(prev) if prev == val => {}
                    Some(_) => return None,
                }
            }
            common.map(|v| (v, None))
        }
        0 | 255 => {
            // Even if `ic` is cold (`state == 0`) or megamorphic (`state == 255`), resolve known
            // built-in callees — EVERY returned target is guarded at runtime by `callee == expected_bits`!
            let mut k = get_pc;
            while k > 0 && !leaders.contains(&k) {
                k -= 1;
                let prev = chunk.code[k];
                if pic::instr_writes_reg(prev) == Some(recv_reg) {
                    if prev.op == Op::GetGlobal {
                        let atom = Atom(prev.get_u32());
                        if atom == atoms::MATH
                            || atom == atoms::ARRAY
                            || atom == atoms::OBJECT
                            || atom == atoms::REFLECT
                        {
                            let gv = vm.get_global(atom)?;
                            let oid = gv.as_obj_id()?;
                            let val = vm.heap.get_own_prop(oid, ic.atom)?;
                            return Some((val, None));
                        }
                    }
                    break;
                }
            }
            if ic.atom == atoms::PUSH && vm.orig_array_push_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_array_push_oid), None));
            }
            if ic.atom == atoms::POP && vm.orig_array_pop_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_array_pop_oid), None));
            }
            if ic.atom == atoms::TEST && vm.orig_regexp_test_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_regexp_test_oid), None));
            }
            if ic.atom == atoms::EXEC && vm.orig_regexp_exec_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_regexp_exec_oid), None));
            }
            if ic.atom == atoms::IS_ARRAY && vm.orig_array_is_array_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_array_is_array_oid), None));
            }
            if ic.atom == atoms::KEYS && vm.orig_object_keys_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_object_keys_oid), None));
            }
            if vm.interner.resolve(ic.atom) == "entries" && vm.orig_object_entries_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_object_entries_oid), None));
            }
            if vm.interner.resolve(ic.atom) == "ownKeys" && vm.orig_reflect_own_keys_oid != u32::MAX
            {
                return Some((Value::from_obj_id(vm.orig_reflect_own_keys_oid), None));
            }
            if ic.atom == atoms::GET && vm.orig_map_get_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_map_get_oid), None));
            }
            if ic.atom == atoms::HAS && vm.orig_set_has_oid != u32::MAX {
                return Some((Value::from_obj_id(vm.orig_set_has_oid), None));
            }
            if let Some((fn_val, _)) = resolve_string_proto_builtin_fn(vm, ic.atom) {
                return Some((fn_val, None));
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
                KnownBuiltin::ArrJoin => is_call_this && (argc == 0 || argc == 1),
                KnownBuiltin::ArrPop => is_call_this && argc == 0,
                KnownBuiltin::ArrPush | KnownBuiltin::RegExpTest | KnownBuiltin::RegExpExec => {
                    is_call_this && argc == 1
                }
                KnownBuiltin::ArrIsArray
                | KnownBuiltin::ObjectKeys
                | KnownBuiltin::ObjectEntries
                | KnownBuiltin::ReflectOwnKeys => argc == 1,
                KnownBuiltin::StrTrim
                | KnownBuiltin::StrToLower
                | KnownBuiltin::StrStartsWith
                | KnownBuiltin::StrEndsWith
                | KnownBuiltin::StrIndexOf
                | KnownBuiltin::StrCharCodeAt
                | KnownBuiltin::StrCodePointAt
                | KnownBuiltin::StrCharAt
                | KnownBuiltin::StrSlice
                | KnownBuiltin::StrSubstring
                | KnownBuiltin::StrReplaceAll => {
                    is_call_this && is_string_proto_builtin_arity_ok(kb, argc)
                }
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
            // Direct JIT-to-JIT dispatch for sibling chunks (self-recursion already handled via `self_bits_opt`).
            // For plain `Op::Call`, require strict/arrow or no `LoadThis` so sloppy `this` coercion stays exact.
            let callee_ch = &vm.program.chunks[callee_chunk_idx];
            let call_this_ok = is_call_this
                || callee_ch.is_strict
                || callee_ch.is_arrow
                || !callee_ch.code.iter().any(|ci| ci.op == Op::LoadThis);
            if callee_chunk_idx != chunk_idx && call_this_ok {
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

    // Also seed cold `reg_shapes` from:
    //  (a) `GetGlobal(arr) + GetElem` when the global is currently a non-empty dense Array whose
    //      first element is a plain object (e.g. `const o = ORDERS[i]` on early Loop-1 OSR!), and
    //  (b) `map.set(k, val)` -> `map.get(k)` value shape propagation on local `new Map()` vars
    //      (e.g. `custById.set(..., CUSTOMERS[i])` -> `const c = custById.get(...)`!).
    // 100% sound: every synthesized `state == 1` IC still executes the exact runtime shape guard!
    let mut ctor_root_shape: Vec<Option<u32>> = vec![None; max_regs];
    let mut last_global: Vec<Option<Atom>> = vec![None; max_regs];
    let mut map_val_shape: Vec<Option<u32>> = vec![None; max_regs];
    let mut reg_alias: Vec<Option<u16>> = vec![None; max_regs];
    let mut last_getprop_atom: Vec<Option<Atom>> = vec![None; max_regs];
    for ins in &chunk.code {
        let dst = ins.dst as usize;
        match ins.op {
            Op::GetGlobal => {
                if dst < max_regs {
                    last_global[dst] = Some(Atom(ins.get_u32()));
                    ctor_root_shape[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = None;
                }
            }
            Op::GetElem => {
                if dst < max_regs {
                    if let Some(atom) = last_global.get(ins.a as usize).copied().flatten() {
                        if let Some(gv) = vm.get_global(atom) {
                            if let Some(oid) = gv.as_obj_id() {
                                if let Some(obj) = vm.heap.objects.get(oid as usize) {
                                    if obj.kind == ObjKind::Array {
                                        if let Some(arr) = vm.heap.arrays.get(obj.extra as usize) {
                                            if let Some(elem_oid) = arr.first().and_then(|v| v.as_obj_id()) {
                                                if let Some(eobj) = vm.heap.objects.get(elem_oid as usize) {
                                                    if eobj.kind == ObjKind::Plain {
                                                        add_shape(&mut reg_shapes[dst], eobj.shape);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    last_global[dst] = None;
                    ctor_root_shape[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = None;
                }
            }
            Op::NewArray => {
                if dst < max_regs {
                    ctor_root_shape[dst] =
                        (vm.heap.array_proto != u32::MAX).then_some(vm.heap.array_root_shape);
                    last_global[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = None;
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
                            "RegExp" if vm.heap.regexp_proto != u32::MAX => {
                                Some(vm.heap.regexp_root_shape)
                            }
                            _ => None,
                        });
                    ctor_root_shape[dst] = root;
                    last_global[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = None;
                }
            }
            Op::Move => {
                let src = ins.a as usize;
                if dst < max_regs && src < max_regs {
                    ctor_root_shape[dst] = ctor_root_shape[src];
                    last_global[dst] = last_global[src];
                    reg_alias[dst] = Some(reg_alias[src].unwrap_or(ins.a));
                    last_getprop_atom[dst] = last_getprop_atom[src];
                }
            }
            Op::GetProp => {
                let ic_idx = ins.b as usize;
                let recv = ins.a as usize;
                let atom = ics[ic_idx].atom;
                if ics[ic_idx].state == 0 {
                    if let Some(root_sid) = ctor_root_shape.get(recv).copied().flatten() {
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
                }
                if dst < max_regs {
                    last_global[dst] = None;
                    ctor_root_shape[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = Some(atom);
                }
            }
            Op::CallThis => {
                let fn_r = ins.a as usize;
                let recv_r = ins.b as usize;
                let argc = ins.flags as usize;
                let root_recv = reg_alias.get(recv_r).copied().flatten().unwrap_or(ins.b) as usize;
                let is_map = ctor_root_shape.get(recv_r).copied().flatten()
                    == Some(vm.heap.map_root_shape);
                if is_map && root_recv < max_regs {
                    if let Some(atom) = last_getprop_atom.get(fn_r).copied().flatten() {
                        if atom == atoms::SET_FN && argc == 2 {
                            let val_r = recv_r + 2;
                            if val_r < max_regs && reg_shapes[val_r].len() == 1 {
                                let vs = reg_shapes[val_r][0];
                                match map_val_shape[root_recv] {
                                    None => map_val_shape[root_recv] = Some(vs),
                                    Some(prev) if prev == vs => {}
                                    Some(_) => map_val_shape[root_recv] = Some(u32::MAX),
                                }
                            }
                        } else if atom == atoms::GET && argc == 1 && dst < max_regs {
                            if let Some(vs) = map_val_shape[root_recv].filter(|&s| s != u32::MAX) {
                                add_shape(&mut reg_shapes[dst], vs);
                            }
                        }
                    }
                }
                if dst < max_regs {
                    last_global[dst] = None;
                    ctor_root_shape[dst] = None;
                    reg_alias[dst] = None;
                    last_getprop_atom[dst] = None;
                }
            }
            _ => {
                if let Some(w) = pic::instr_writes_reg(*ins) {
                    if (w as usize) < max_regs {
                        last_global[w as usize] = None;
                        ctor_root_shape[w as usize] = None;
                        reg_alias[w as usize] = None;
                        last_getprop_atom[w as usize] = None;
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
                let mut has_accessor = false;
                for &sid in shapes {
                    if pic::has_accessor_on_shape_chain(vm, sid, atom) {
                        has_accessor = true;
                        break;
                    }
                    if let Some(slot) = vm.heap.shapes.get(sid).lookup(atom) {
                        resolved_entries.push((sid, slot));
                    }
                }
                if has_accessor || resolved_entries.is_empty() {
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
// Non-Object-Mutating Fast Helpers for WeakMap, String Prop Slot, Closures, Iterators
// (Map & Set fast paths now live in `kodra_vm::jit_fastpaths`)
// ============================================================================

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
    if obj.kind != ObjKind::Plain || vm.heap.shapes.get(obj.shape).has_own_accessor {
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


// ============================================================================
// Multi-Op Peephole Fusion Plans (Chained `replaceAll` & Pure `filter.map.reduce`)
// ============================================================================

/// Guarded single-pass fusion for `s.replaceAll(c0, r0).replaceAll(c1, r1).replaceAll(c2, r2)`
/// where `c0, c1, c2` are distinct single ASCII bytes and `r0/r1/r2` are disjoint literal strings.
#[derive(Clone, Copy, Debug)]
pub struct ChainedReplaceAll3Plan {
    pub end_pc: usize, // inclusive: PC of the 3rd CallThis
    pub recv_reg: u16,
    pub dst_reg: u16,
    pub packed_bytes: u32,
    pub r0_ci: u32,
    pub r1_ci: u32,
    pub r2_ci: u32,
}

/// Scans `chunk` for 3-step disjoint literal `.replaceAll(c, r)` chains (e.g. `escapeHtml`).
pub fn scan_chained_replace_all3(
    vm: &Vm,
    chunk: &Chunk,
    prop_ics: &[PropIc],
    leaders: &FxHashSet<usize>,
) -> FxHashMap<usize, ChainedReplaceAll3Plan> {
    let mut out = FxHashMap::default();
    let code = &chunk.code;
    if code.len() < 12 {
        return out;
    }
    let Some(ra_atom) = vm.interner.lookup("replaceAll") else {
        return out;
    };
    if resolve_fused_string_proto_builtin(vm, ra_atom, 2) != Some(KnownBuiltin::StrReplaceAll) {
        return out;
    }

    let mut pc = 0usize;
    while pc + 12 <= code.len() {
        // Ensure no jump targets land inside the 12-op chain.
        if (pc + 1..pc + 12).any(|k| leaders.contains(&k)) {
            pc += 1;
            continue;
        }
        let match_step = |base_pc: usize| -> Option<(u16, u16, u16, u16, u16, u8, u32, &str)> {
            let i0 = code[base_pc];
            let i1 = code[base_pc + 1];
            let i2 = code[base_pc + 2];
            let i3 = code[base_pc + 3];
            if i0.op != Op::GetProp
                || i1.op != Op::LoadConst
                || i2.op != Op::LoadConst
                || i3.op != Op::CallThis
                || i3.flags != 2
            {
                return None;
            }
            if prop_ics[i0.b as usize].atom != ra_atom {
                return None;
            }
            let fn_r = i0.dst;
            let recv_r = i0.a;
            if i3.a != fn_r || i3.b != recv_r {
                return None;
            }
            if i1.dst != recv_r.checked_add(1)? || i2.dst != recv_r.checked_add(2)? {
                return None;
            }
            let s_ci = i1.get_u32();
            let r_ci = i2.get_u32();
            let kodra_bytecode::Constant::Str(s_str) = chunk.consts.get(s_ci as usize)? else {
                return None;
            };
            let kodra_bytecode::Constant::Str(r_str) = chunk.consts.get(r_ci as usize)? else {
                return None;
            };
            let sb = s_str.as_bytes();
            if sb.len() != 1 || sb[0] >= 0x80 || r_str.as_bytes().contains(&b'$') {
                return None;
            }
            Some((fn_r, recv_r, i1.dst, i2.dst, i3.dst, sb[0], r_ci, &**r_str))
        };

        if let (
            Some((fn0, recv0, a0, b0_r, dst0, ch0, r0_ci, r0_s)),
            Some((fn1, recv1, a1, b1_r, dst1, ch1, r1_ci, r1_s)),
            Some((fn2, recv2, a2, b2_r, dst2, ch2, r2_ci, _r2_s)),
        ) = (match_step(pc), match_step(pc + 4), match_step(pc + 8))
        {
            let disjoint = recv1 == dst0
                && recv2 == dst1
                && ch0 != ch1
                && ch0 != ch2
                && ch1 != ch2
                && !r0_s.as_bytes().contains(&ch1)
                && !r0_s.as_bytes().contains(&ch2)
                && !r1_s.as_bytes().contains(&ch2);
            let end_pc = pc + 11;
            let dead_ok = [fn0, a0, b0_r, dst0, fn1, a1, b1_r, dst1, fn2, a2, b2_r]
                .iter()
                .all(|&r| r == dst2 || pic::is_reg_dead_after(chunk, end_pc, r));
            if disjoint && dead_ok {
                let packed = (ch0 as u32) | ((ch1 as u32) << 8) | ((ch2 as u32) << 16);
                out.insert(
                    pc,
                    ChainedReplaceAll3Plan {
                        end_pc,
                        recv_reg: recv0,
                        dst_reg: dst2,
                        packed_bytes: packed,
                        r0_ci,
                        r1_ci,
                        r2_ci,
                    },
                );
                pc += 12;
                continue;
            }
        }
        pc += 1;
    }
    out
}

/// Pure initializer expression for `FusedFilterMapReducePlan`.
#[derive(Clone, Copy, Debug)]
pub enum PureInitExpr {
    Int(i32),
    Float(f64),
    Reg(u16),
}

/// Guarded single-pass fusion for `arr.filter(f).map(g).reduce(h, init)` when `f, g, h` are pure.
#[derive(Clone, Copy, Debug)]
pub struct FusedFilterMapReducePlan {
    pub end_pc: usize, // inclusive: PC of `.reduce` CallThis
    pub arr_reg: u16,
    pub dst_reg: u16,
    pub f_chunk: u32,
    pub g_chunk: u32,
    pub h_chunk: u32,
    pub init_expr: PureInitExpr,
}

/// Scans `chunk` for pure `arr.filter(f).map(g).reduce(h, init)` chains.
pub fn scan_fused_filter_map_reduce(
    vm: &Vm,
    chunk: &Chunk,
    chunk_idx: usize,
    prop_ics: &[PropIc],
    leaders: &FxHashSet<usize>,
) -> FxHashMap<usize, FusedFilterMapReducePlan> {
    let mut out = FxHashMap::default();
    let code = &chunk.code;
    if code.len() < 10 {
        return out;
    }
    let ap = vm.heap.array_proto;
    if ap == u32::MAX {
        return out;
    }
    let (Some(a_filter), Some(a_map), Some(a_reduce)) = (
        vm.interner.lookup("filter"),
        vm.interner.lookup("map"),
        vm.interner.lookup("reduce"),
    ) else {
        return out;
    };
    if !vm.heap.accessors.is_empty()
        && (vm.heap.accessors.contains_key(&(ap, a_filter))
            || vm.heap.accessors.contains_key(&(ap, a_map))
            || vm.heap.accessors.contains_key(&(ap, a_reduce)))
    {
        return out;
    }
    // Verify `Array.prototype.{filter, map, reduce}` are original built-in native functions.
    let is_native_named = |atom: Atom| -> bool {
        let Some(fv) = vm.heap.get_own_prop(ap, atom) else {
            return false;
        };
        let Some(oid) = fv.as_obj_id() else {
            return false;
        };
        let Some(obj) = vm.heap.objects.get(oid as usize) else {
            return false;
        };
        obj.kind == ObjKind::NativeFn
            && vm
                .heap
                .native_fns
                .get(obj.extra as usize)
                .is_some_and(|nf| nf.name == atom)
    };
    if !is_native_named(a_filter) || !is_native_named(a_map) || !is_native_named(a_reduce) {
        return out;
    }
    // Verify `Array.prototype.constructor === Array` and `Array[Symbol.species]` is unmodified
    // (both `array_proto` and `Array` carry `FLAG_IS_PROTO`, so any later mutation bumps `proto_epoch`).
    let Some(array_ctor) = vm.get_global(atoms::ARRAY) else {
        return out;
    };
    if vm.heap.get_own_prop(ap, atoms::CONSTRUCTOR) != Some(array_ctor)
        || vm.heap.accessors.contains_key(&(ap, atoms::CONSTRUCTOR))
    {
        return out;
    }
    let Some(ctor_oid) = array_ctor.as_obj_id() else {
        return out;
    };
    // Verify `Array` ctor has no JS-closure accessor overriding `Symbol.species`
    if vm.heap.accessors.iter().any(|(&(oid, _), acc)| {
        oid == ctor_oid
            && acc.getter.and_then(Value::as_obj_id).is_some_and(|gid| {
                vm.heap
                    .objects
                    .get(gid as usize)
                    .is_some_and(|o| o.kind != ObjKind::NativeFn)
            })
    }) {
        return out;
    }

    let mut pc = 0usize;
    while pc + 10 <= code.len() {
        if (pc + 1..pc + 10).any(|k| leaders.contains(&k)) {
            pc += 1;
            continue;
        }
        let i0 = code[pc];
        let i1 = code[pc + 1];
        let i2 = code[pc + 2];
        let i3 = code[pc + 3];
        let i4 = code[pc + 4];
        let i5 = code[pc + 5];
        let i6 = code[pc + 6];
        let i7 = code[pc + 7];
        let i8 = code[pc + 8];
        let i9 = code[pc + 9];

        let shape_ok = i0.op == Op::GetProp
            && prop_ics[i0.b as usize].atom == a_filter
            && i1.op == Op::CreateClosure
            && i2.op == Op::CallThis
            && i2.flags == 1
            && i2.a == i0.dst
            && i2.b == i0.a
            && i1.dst == i2.b.wrapping_add(1)
            && i3.op == Op::GetProp
            && prop_ics[i3.b as usize].atom == a_map
            && i3.a == i2.dst
            && i4.op == Op::CreateClosure
            && i5.op == Op::CallThis
            && i5.flags == 1
            && i5.a == i3.dst
            && i5.b == i3.a
            && i4.dst == i5.b.wrapping_add(1)
            && i6.op == Op::GetProp
            && prop_ics[i6.b as usize].atom == a_reduce
            && i6.a == i5.dst
            && i7.op == Op::CreateClosure
            && i9.op == Op::CallThis
            && i9.flags == 2
            && i9.a == i6.dst
            && i9.b == i6.a
            && i7.dst == i9.b.wrapping_add(1)
            && i8.dst == i9.b.wrapping_add(2);

        if !shape_ok {
            pc += 1;
            continue;
        }
        let init_expr = match i8.op {
            Op::LoadInt => Some(PureInitExpr::Int(i8.get_i32())),
            Op::LoadConst => match chunk.consts.get(i8.get_u32() as usize) {
                Some(kodra_bytecode::Constant::Float(f)) => Some(PureInitExpr::Float(*f)),
                _ => None,
            },
            Op::Move => Some(PureInitExpr::Reg(i8.a)),
            _ => None,
        };
        let Some(init_expr) = init_expr else {
            pc += 1;
            continue;
        };

        let f_chunk = i1.get_u32();
        let g_chunk = i4.get_u32();
        let h_chunk = i7.get_u32();
        let (Some(fc), Some(gc), Some(hc)) = (
            vm.program.chunks.get(f_chunk as usize),
            vm.program.chunks.get(g_chunk as usize),
            vm.program.chunks.get(h_chunk as usize),
        ) else {
            pc += 1;
            continue;
        };
        // Callbacks must not inspect post-filter index or intermediate array!
        if fc.param_count > 1 || gc.param_count > 1 || hc.param_count > 2 {
            pc += 1;
            continue;
        }
        let stack = [chunk_idx];
        let pure_ok =
            crate::closure_inline::analyze_inlined_closure(vm, f_chunk as usize, 1, 0, &stack)
                .is_some()
                && crate::closure_inline::analyze_inlined_closure(vm, g_chunk as usize, 1, 0, &stack)
                    .is_some()
                && crate::closure_inline::analyze_inlined_closure(vm, h_chunk as usize, 2, 0, &stack)
                    .is_some();
        let end_pc = pc + 9;
        let dst_reg = i9.dst;
        let dead_ok = [i0.dst, i1.dst, i2.dst, i3.dst, i4.dst, i5.dst, i6.dst, i7.dst, i8.dst]
            .iter()
            .all(|&r| r == dst_reg || pic::is_reg_dead_after(chunk, end_pc, r));
        if pure_ok && dead_ok {
            out.insert(
                pc,
                FusedFilterMapReducePlan {
                    end_pc,
                    arr_reg: i0.a,
                    dst_reg,
                    f_chunk,
                    g_chunk,
                    h_chunk,
                    init_expr,
                },
            );
            pc += 10;
            continue;
        }
        pc += 1;
    }
    out
}

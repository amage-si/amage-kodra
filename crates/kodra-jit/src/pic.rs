use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, Block, FuncRef, InstBuilder, MemFlagsData, Value as ClVal};
use cranelift_frontend::FunctionBuilder;
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, Op, PropIc};
use kodra_vm::{
    JitFn, ObjKind, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE, FLAG_HAS_OWN_META,
    FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, TAG_INT, TAG_OBJ, TAG_PRIM,
};
use rustc_hash::{FxHashMap, FxHashSet};

/// Mask of `JsObject.flags` bits that disqualify an object from direct in-place `SetProp` /
/// `SetElem` IC writes or inline shape transitions (matching Tier-1 Baseline).
pub const SET_PROP_FORBIDDEN_FLAGS: u8 =
    FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS | FLAG_HAS_OWN_META;

/// Little-endian 16-bit mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 ensuring
/// `obj.kind == ObjKind::Plain (0)` AND `(obj.flags & SET_PROP_FORBIDDEN_FLAGS) == 0`.
pub const SET_PROP_KIND_FLAGS_MASK: u16 = ((SET_PROP_FORBIDDEN_FLAGS as u16) << 8) | 0x00FFu16;

/// Non-hoistable volatile load flags for cross-thread `AtomicU32` interrupt-word polling.
/// Compiles to a plain aligned load on x86-64/ARM64 (no barrier, no trap) while preventing
/// Cranelift LICM/GVN from hoisting the check out of `while (true) {}` loops.
#[inline]
pub fn mem_interrupt_volatile() -> MemFlagsData {
    MemFlagsData::trusted().with_volatile(true)
}

/// Emit a backedge interrupt poll branching directly to `cont_block` on the zero-overhead fast
/// path (`*int_word_ptr == 0`) or via a cold helper call `f_check_int(vm_ptr, ticks)` to
/// `exc_block` on termination.
pub fn emit_interrupt_poll_to_block(
    b: &mut FunctionBuilder,
    vm_ptr: ClVal,
    int_word_ptr: ClVal,
    f_check_int: FuncRef,
    ticks: u64,
    exc_block: Block,
    cont_block: Block,
) {
    let w = b
        .ins()
        .load(types::I32, mem_interrupt_volatile(), int_word_ptr, 0);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
    let cold_blk = b.create_block();
    b.set_cold_block(cold_blk);
    b.ins().brif(nz, cold_blk, &[], cont_block, &[]);

    b.switch_to_block(cold_blk);
    let ticks_c = b.ins().iconst(types::I64, ticks as i64);
    let call = b.ins().call(f_check_int, &[vm_ptr, ticks_c]);
    let stop = b.inst_results(call)[0];
    let is_stop = b.ins().icmp_imm_s(IntCC::NotEqual, stop, 0);
    b.ins().brif(is_stop, exc_block, &[], cont_block, &[]);
}

/// Emit an inline strided interrupt poll for fast self-recursion:
/// hot path executes ONLY `(counter & mask) == 0`; `int_word_ptr` load, volatile interrupt
/// load, and `compute_ticks` live strictly in cold blocks so unrestricted functions pay zero
/// prologue load and zero callee-saved register pressure across recursive calls.
/// Leaves `b` positioned in a fresh continuation block.
#[allow(clippy::too_many_arguments)]
pub fn emit_strided_interrupt_poll_from_vm(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    vm_ptr: ClVal,
    int_word_ptr_offset: i32,
    f_check_int: FuncRef,
    counter: ClVal,
    mask: i64,
    exc_block: Block,
    compute_ticks: impl FnOnce(&mut FunctionBuilder) -> ClVal,
) {
    let masked = b.ins().band_imm_u(counter, mask);
    let hit = b.ins().icmp_imm_s(IntCC::Equal, masked, 0);
    let stride_blk = b.create_block();
    b.set_cold_block(stride_blk);
    let cont_blk = b.create_block();
    b.ins().brif(hit, stride_blk, &[], cont_blk, &[]);

    b.switch_to_block(stride_blk);
    let int_word_ptr = b
        .ins()
        .load(ptr_ty, MemFlagsData::trusted(), vm_ptr, int_word_ptr_offset);
    let w = b
        .ins()
        .load(types::I32, mem_interrupt_volatile(), int_word_ptr, 0);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
    let call_blk = b.create_block();
    b.set_cold_block(call_blk);
    b.ins().brif(nz, call_blk, &[], cont_blk, &[]);

    b.switch_to_block(call_blk);
    let ticks_v = compute_ticks(b);
    let call = b.ins().call(f_check_int, &[vm_ptr, ticks_v]);
    let stop = b.inst_results(call)[0];
    let is_stop = b.ins().icmp_imm_s(IntCC::NotEqual, stop, 0);
    b.ins().brif(is_stop, exc_block, &[], cont_blk, &[]);

    b.switch_to_block(cont_blk);
}

/// Emit an outer-chunk interrupt poll for 2-level strip-mined loops (executed once per ~4096
/// iterations, keeping the inner loop 100% free of interrupt instructions and live `int_word_ptr`).
/// Leaves `b` positioned in a fresh continuation block.
pub fn emit_chunk_interrupt_poll_from_vm(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    vm_ptr: ClVal,
    int_word_ptr_offset: i32,
    f_check_int: FuncRef,
    exc_block: Block,
    compute_ticks: impl FnOnce(&mut FunctionBuilder) -> ClVal,
) {
    let int_word_ptr = b
        .ins()
        .load(ptr_ty, MemFlagsData::trusted(), vm_ptr, int_word_ptr_offset);
    let w = b
        .ins()
        .load(types::I32, mem_interrupt_volatile(), int_word_ptr, 0);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
    let call_blk = b.create_block();
    b.set_cold_block(call_blk);
    let cont_blk = b.create_block();
    b.ins().brif(nz, call_blk, &[], cont_blk, &[]);

    b.switch_to_block(call_blk);
    let ticks_v = compute_ticks(b);
    let call = b.ins().call(f_check_int, &[vm_ptr, ticks_v]);
    let stop = b.inst_results(call)[0];
    let is_stop = b.ins().icmp_imm_s(IntCC::NotEqual, stop, 0);
    b.ins().brif(is_stop, exc_block, &[], cont_blk, &[]);

    b.switch_to_block(cont_blk);
}

const _: () = assert!(std::mem::size_of::<Option<JitFn>>() == std::mem::size_of::<usize>());

/// Describes a fused `GetProp` + `CallThis` method call site (`obj.method(args...)`).
#[derive(Debug, Clone, Copy)]
pub struct FusedCallInfo {
    pub get_pc: usize,
    pub ic_idx: usize,
    pub recv_reg: u16,
}

pub struct FusedCallMap {
    /// Maps `get_pc` -> `FusedCallInfo`
    pub by_get: FxHashMap<usize, FusedCallInfo>,
    /// Maps `call_pc` -> `FusedCallInfo`
    pub by_call: FxHashMap<usize, FusedCallInfo>,
}

/// Resolved compile-time prototype method target for a specific instance `shape_id`.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedMethodTarget {
    pub shape_id: u32,
    pub callee_chunk_idx: usize,
}

/// Resolved compile-time JS closure metadata (including module closures with upvalues and rest params)
/// for direct native JIT-to-JIT dispatch.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedDirectClosure {
    pub callee_chunk_idx: usize,
    pub fn_oid: u32,
    pub cid: u32,
    pub has_upvalues: bool,
    pub can_inline_method: bool,
}

/// Fast 2-instruction NaN-box tag check (`(v >> 48) == (tag >> 48)`), avoiding 64-bit `movabs`.
#[inline]
pub fn emit_is_tag(b: &mut FunctionBuilder, v: ClVal, tag: u64) -> ClVal {
    let hi = b.ins().ushr_imm_u(v, 48);
    b.ins().icmp_imm_s(IntCC::Equal, hi, (tag >> 48) as i64)
}

/// Negated tag check (`(v >> 48) != (tag >> 48)`), for deferred-bailout flag accumulation.
#[inline]
pub fn emit_is_not_tag(b: &mut FunctionBuilder, v: ClVal, tag: u64) -> ClVal {
    let hi = b.ins().ushr_imm_u(v, 48);
    b.ins().icmp_imm_s(IntCC::NotEqual, hi, (tag >> 48) as i64)
}

/// Negated `Value::is_f64` check (`(v >> 48) >= (TAG_INT >> 48)`), for deferred-bailout accumulation.
#[inline]
pub fn emit_is_not_f64(b: &mut FunctionBuilder, v: ClVal) -> ClVal {
    let hi = b.ins().ushr_imm_u(v, 48);
    b.ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, hi, (TAG_INT >> 48) as i64)
}

/// Negated `Value::is_number` check (`(v >> 48) >= (TAG_PRIM >> 48)`), for deferred-bailout accumulation.
#[inline]
pub fn emit_is_not_num(b: &mut FunctionBuilder, v: ClVal) -> ClVal {
    let hi = b.ins().ushr_imm_u(v, 48);
    b.ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, hi, (TAG_PRIM >> 48) as i64)
}

/// Accumulates a pure failure flag (`1 = bail`) into `deferred_bail` without creating a basic block.
#[inline]
pub fn record_deferred_bail(b: &mut FunctionBuilder, deferred: &mut Option<ClVal>, bad: ClVal) {
    *deferred = Some(match *deferred {
        None => bad,
        Some(prev) => b.ins().bor(prev, bad),
    });
}

/// Flushes any accumulated `deferred_bail` flag with a single `brif(..., bail_block, cont)`.
#[inline]
pub fn flush_deferred_bail(
    b: &mut FunctionBuilder,
    deferred: &mut Option<ClVal>,
    bail_block: Block,
) {
    if let Some(bad) = deferred.take() {
        let cont = b.create_block();
        b.ins().brif(bad, bail_block, &[], cont, &[]);
        b.switch_to_block(cont);
    }
}

/// Checks whether any prototype along `shape_id`'s prototype chain has an accessor for `atom`.
pub fn has_accessor_on_shape_chain(vm: &Vm, shape_id: u32, atom: Atom) -> bool {
    let sh = vm.heap.shapes.get(shape_id);
    if sh.has_own_accessor {
        return true;
    }
    if vm.heap.accessors.is_empty() {
        return false;
    }
    let mut cur = sh.proto;
    let mut depth = 0;
    while cur != u32::MAX && depth < 64 {
        if vm.heap.accessors.contains_key(&(cur, atom)) {
            return true;
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    false
}

/// Statically resolves a prototype property `atom` for instances of `shape_id`,
/// verifying:
/// - `shape_id` does NOT have an own property `atom`
/// - every prototype along the chain up to and including the owner has `FLAG_IS_PROTO` set
/// - no accessor exists for `atom` along the chain.
///
/// If valid at compile time, guarded by `vm.proto_epoch == snapshot_proto_epoch` at runtime.
pub fn resolve_proto_prop_for_shape(
    vm: &Vm,
    shape_id: u32,
    atom: Atom,
) -> Option<(u32, u16, Value)> {
    let sh = vm.heap.shapes.get(shape_id);
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
        return None;
    }
    let mut cur = sh.proto;
    let mut depth = 0;
    while cur != u32::MAX && depth < 64 {
        if !vm.heap.is_proto(cur) {
            return None;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur, atom)) {
            return None;
        }
        let cur_shape = vm.heap.objects[cur as usize].shape;
        if let Some(slot) = vm.heap.shapes.get(cur_shape).lookup(atom) {
            let val = vm.heap.get_slot(cur, slot);
            return Some((cur, slot, val));
        }
        cur = vm.heap.shapes.get(cur_shape).proto;
        depth += 1;
    }
    None
}

/// Resolves a `GetProp` `PropIc` (`state == 3` mono proto OR `state == 4` poly where all entries
/// have `kind == 3`) into compile-time closure targets.
pub fn resolve_ic_proto_methods(vm: &Vm, ic: PropIc) -> Option<Vec<ResolvedMethodTarget>> {
    let mut out = Vec::new();
    match ic.state {
        3 => {
            let (proto_obj, slot, val) = resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)?;
            if proto_obj != ic.proto_obj || slot != ic.slot {
                return None;
            }
            let callee_chunk_idx = extract_upvalue_free_closure_chunk(vm, val)?;
            out.push(ResolvedMethodTarget {
                shape_id: ic.shape_id,
                callee_chunk_idx,
            });
            Some(out)
        }
        4 => {
            let n = ic.pic_len as usize;
            if n == 0 || n > ic.entries.len() {
                return None;
            }
            for i in 0..n {
                let e = ic.entries[i];
                if e.kind != 3 {
                    return None;
                }
                let (proto_obj, slot, val) =
                    resolve_proto_prop_for_shape(vm, e.shape_id, ic.atom)?;
                if proto_obj != e.proto_obj || slot != e.slot {
                    return None;
                }
                let callee_chunk_idx = extract_upvalue_free_closure_chunk(vm, val)?;
                out.push(ResolvedMethodTarget {
                    shape_id: e.shape_id,
                    callee_chunk_idx,
                });
            }
            Some(out)
        }
        _ => None,
    }
}

pub fn extract_upvalue_free_closure_chunk(vm: &Vm, val: Value) -> Option<usize> {
    let fn_oid = val.as_obj_id()?;
    let fn_obj = vm.heap.objects.get(fn_oid as usize)?;
    if fn_obj.kind != ObjKind::Closure {
        return None;
    }
    let cd = vm.heap.closures.get(fn_obj.extra as usize)?;
    if !cd.upvalues.is_empty() {
        return None;
    }
    let cidx = cd.chunk_idx as usize;
    let ch = vm.program.chunks.get(cidx)?;
    if ch.has_rest_param
        || ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.uses_arguments
        || !ch.upvalues.is_empty()
        || ch.code.is_empty()
    {
        return None;
    }
    Some(cidx)
}

/// Extracts a direct-JIT-callable JS closure target from `val` (including ES module closures
/// that capture upvalues or use `...rest` parameters, excluding async/generator/class constructors).
pub fn extract_direct_jit_closure(vm: &Vm, val: Value) -> Option<ResolvedDirectClosure> {
    let fn_oid = val.as_obj_id()?;
    let fn_obj = vm.heap.objects.get(fn_oid as usize)?;
    if fn_obj.kind != ObjKind::Closure {
        return None;
    }
    let cid = fn_obj.extra;
    let cd = vm.heap.closures.get(cid as usize)?;
    let cidx = cd.chunk_idx as usize;
    let ch = vm.program.chunks.get(cidx)?;
    if ch.is_async || ch.is_generator || ch.is_class_ctor || ch.code.is_empty() {
        return None;
    }
    let has_upvalues = !cd.upvalues.is_empty() || !ch.upvalues.is_empty();
    let can_inline_method = !has_upvalues && !ch.has_rest_param && !ch.uses_arguments;
    Some(ResolvedDirectClosure {
        callee_chunk_idx: cidx,
        fn_oid,
        cid,
        has_upvalues,
        can_inline_method,
    })
}

/// Resolves a `GetProp` `PropIc` (`state == 3` mono proto OR `state == 4` poly where all entries
/// have `kind == 3`) into direct-JIT-callable closure targets (including closures with upvalues!).
pub fn resolve_ic_proto_methods_any(
    vm: &Vm,
    ic: PropIc,
) -> Option<Vec<(u32, ResolvedDirectClosure)>> {
    let mut out = Vec::new();
    match ic.state {
        3 => {
            let (proto_obj, slot, val) = resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)?;
            if proto_obj != ic.proto_obj || slot != ic.slot {
                return None;
            }
            let dc = extract_direct_jit_closure(vm, val)?;
            out.push((ic.shape_id, dc));
            Some(out)
        }
        4 => {
            let n = ic.pic_len as usize;
            if n == 0 || n > ic.entries.len() {
                return None;
            }
            for i in 0..n {
                let e = ic.entries[i];
                if e.kind != 3 {
                    return None;
                }
                let (proto_obj, slot, val) =
                    resolve_proto_prop_for_shape(vm, e.shape_id, ic.atom)?;
                if proto_obj != e.proto_obj || slot != e.slot {
                    return None;
                }
                let dc = extract_direct_jit_closure(vm, val)?;
                out.push((e.shape_id, dc));
            }
            Some(out)
        }
        _ => None,
    }
}

/// Verifies at compile time that instances of `shape_id` cleanly lack `atom` along their entire
/// prototype chain (no own property, no own accessor, no prototype property or accessor, no Proxy/
/// ModuleNamespace/TypedArray prototype, and every prototype carries `FLAG_IS_PROTO`).
/// Excludes virtual properties (`length`, `name`, `size`, `lastIndex`), private fields, and
/// ASCII-digit keys (array indices).
pub fn is_shape_clean_missing(vm: &Vm, shape_id: u32, atom: Atom) -> bool {
    if matches!(
        atom,
        kodra_ast::atoms::LENGTH
            | kodra_ast::atoms::NAME
            | kodra_ast::atoms::SIZE
            | kodra_ast::atoms::LAST_INDEX
    ) {
        return false;
    }
    let resolved = vm.interner.resolve(atom);
    if resolved.starts_with("__kodra_priv_")
        || resolved.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        return false;
    }
    let sh = vm.heap.shapes.get(shape_id);
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
        return false;
    }
    let mut cur = sh.proto;
    let mut depth = 0usize;
    while cur != u32::MAX && depth < 64 {
        let co = vm.heap.objects[cur as usize];
        if !vm.heap.is_proto(cur)
            || matches!(
                co.kind,
                ObjKind::Proxy | ObjKind::ModuleNamespace | ObjKind::TypedArray
            )
        {
            return false;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur, atom)) {
            return false;
        }
        let cur_sh = vm.heap.shapes.get(co.shape);
        if cur_sh.lookup(atom).is_some() {
            return false;
        }
        cur = cur_sh.proto;
        depth += 1;
    }
    cur == u32::MAX
}

/// Verifies that the entire prototype chain of `shape_id` is clean for adding a new own data
/// property `atom` via an inline shape transition (strictly rejecting `Proxy`, `ModuleNamespace`,
/// `TypedArray`, non-`FLAG_IS_PROTO` prototypes, accessors, and any existing property `atom` on
/// any prototype along the chain, as well as `"__proto__"`, private fields, and numeric keys).
#[inline]
pub fn proto_chain_clean_for_transition(vm: &Vm, shape_id: u32, atom: Atom) -> bool {
    let s = vm.interner.resolve(atom);
    if s == "__proto__"
        || s.starts_with("__kodra_priv_")
        || s.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        return false;
    }
    let mut cur = vm.heap.shapes.get(shape_id).proto;
    let mut depth = 0usize;
    while cur != u32::MAX && depth < 64 {
        let Some(pobj) = vm.heap.objects.get(cur as usize) else {
            return false;
        };
        if matches!(
            pobj.kind,
            ObjKind::Proxy | ObjKind::ModuleNamespace | ObjKind::TypedArray
        ) {
            return false;
        }
        if (pobj.flags & FLAG_IS_PROTO) == 0 {
            return false;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur, atom)) {
            return false;
        }
        let psh = vm.heap.shapes.get(pobj.shape);
        if psh.lookup(atom).is_some() {
            return false;
        }
        cur = psh.proto;
        depth += 1;
    }
    cur == u32::MAX
}

/// Validates at compile time that an `Op::SetProp` overwrite (`shape_id`, `slot`, `atom`) is
/// eligible for direct inline storage on a `Plain` object with `(flags & SET_PROP_FORBIDDEN_FLAGS) == 0`.
#[inline]
pub fn validate_set_prop_overwrite_for_inline(vm: &Vm, shape_id: u32, slot: u16, atom: Atom) -> bool {
    if shape_id == u32::MAX || vm.interner.resolve(atom) == "__proto__" {
        return false;
    }
    let sh = vm.heap.shapes.get(shape_id);
    !sh.has_own_accessor && sh.lookup(atom) == Some(slot)
}

/// Validates at compile time that an `Op::SetProp` inline shape transition (`old_shape -> new_shape`,
/// `slot`, `atom`) is 100% sound for direct inline emission (guarded at runtime by `vm.proto_epoch`).
#[inline]
pub fn validate_set_prop_transition_for_inline(
    vm: &Vm,
    old_shape: u32,
    new_shape: u32,
    slot: u16,
    atom: Atom,
) -> bool {
    if (slot as usize) >= INLINE_SLOTS
        || old_shape == u32::MAX
        || new_shape == u32::MAX
        || old_shape == new_shape
    {
        return false;
    }
    let old_sh = vm.heap.shapes.get(old_shape);
    let new_sh = vm.heap.shapes.get(new_shape);
    !old_sh.has_own_accessor
        && !new_sh.has_own_accessor
        && old_sh.proto == new_sh.proto
        && old_sh.lookup(atom).is_none()
        && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
        && new_sh.lookup(atom) == Some(slot)
        && (slot as usize) == old_sh.prop_order.len()
        && proto_chain_clean_for_transition(vm, old_shape, atom)
}

/// Validates that all prototype / negative entries in `ic` (for non-call `GetProp`) have
/// `FLAG_IS_PROTO` on their chain and no accessors. Returns `Some(uses_proto_guard)` if `ic`
/// can be lowered inline.
pub fn validate_get_prop_ic_for_inline(vm: &Vm, ic: PropIc) -> Option<bool> {
    match ic.state {
        1 => {
            if has_accessor_on_shape_chain(vm, ic.shape_id, ic.atom) {
                return None;
            }
            Some(false)
        }
        3 => {
            let (proto_obj, slot, _) = resolve_proto_prop_for_shape(vm, ic.shape_id, ic.atom)?;
            if proto_obj != ic.proto_obj || slot != ic.slot {
                return None;
            }
            Some(true)
        }
        5 => {
            if !is_shape_clean_missing(vm, ic.shape_id, ic.atom) {
                return None;
            }
            Some(true)
        }
        4 => {
            let n = ic.pic_len as usize;
            if n == 0 || n > ic.entries.len() {
                return None;
            }
            let mut uses_proto = false;
            for i in 0..n {
                let e = ic.entries[i];
                match e.kind {
                    1 => {
                        if has_accessor_on_shape_chain(vm, e.shape_id, ic.atom) {
                            return None;
                        }
                    }
                    2 => {
                        if !is_shape_clean_missing(vm, e.shape_id, ic.atom) {
                            return None;
                        }
                        uses_proto = true;
                    }
                    3 => {
                        let (proto_obj, slot, _) =
                            resolve_proto_prop_for_shape(vm, e.shape_id, ic.atom)?;
                        if proto_obj != e.proto_obj || slot != e.slot {
                            return None;
                        }
                        uses_proto = true;
                    }
                    _ => return None,
                }
            }
            Some(uses_proto)
        }
        _ => None,
    }
}

/// Checks if register `reg` is read by instruction `ins`.
pub fn instr_reads_reg(ins: kodra_bytecode::Instr, reg: u16) -> bool {
    match ins.op {
        Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::LoadArguments
        | Op::LoadImportMeta
        | Op::LoadSuperCtor
        | Op::LoadSuperProto
        | Op::GetGlobal
        | Op::TypeofGlobal
        | Op::GetUpvalue
        | Op::CloseUpvalues
        | Op::NewObject
        | Op::CreateClosure
        | Op::Jump
        | Op::ReturnUndefined
        | Op::PopHandler
        | Op::EndFinally
        | Op::PushHandler => false,

        Op::Move
        | Op::AddIntImm
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::Typeof
        | Op::GetLength
        | Op::GetProp
        | Op::DeleteProp
        | Op::Return
        | Op::Throw
        | Op::ForInKeys
        | Op::IterInit
        | Op::IterNext
        | Op::Await
        | Op::WrapPromise
        | Op::Yield
        | Op::YieldStar
        | Op::DynamicImport
        | Op::RequireObjectCoercible
        | Op::SetUpvalue => ins.a == reg,

        Op::SetGlobal
        | Op::DefineGlobal
        | Op::Inc
        | Op::Dec
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish => ins.dst == reg,

        Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Mod
        | Op::Pow
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::Ushr
        | Op::Eq
        | Op::Neq
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Lt
        | Op::Lte
        | Op::Gt
        | Op::Gte
        | Op::In
        | Op::Instanceof
        | Op::GetElem
        | Op::DeleteElem
        | Op::IterClose => ins.a == reg || ins.b == reg,

        Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::SetProp
        | Op::DefineProp
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::DefineMethod => ins.dst == reg || ins.a == reg,

        Op::SetElem | Op::DefineComputedProp => ins.dst == reg || ins.a == reg || ins.b == reg,

        Op::NewObjectLiteral => {
            let base = ins.b;
            let end = base.saturating_add(ins.flags as u16);
            reg >= base && reg < end
        }
        Op::NewArray | Op::ConcatStr => {
            let base = ins.a;
            let end = base.saturating_add(ins.b);
            reg >= base && reg < end
        }
        Op::Call | Op::Construct => {
            if ins.a == reg {
                return true;
            }
            let base = ins.b;
            let end = base.saturating_add(ins.flags as u16);
            reg >= base && reg < end
        }
        Op::CallThis => {
            if ins.a == reg {
                return true;
            }
            let base = ins.b;
            let end = base.saturating_add(1 + ins.flags as u16);
            reg >= base && reg < end
        }
        Op::CallSpread => {
            ins.a == reg || ins.b == reg || (ins.flags != 0 && ins.dst == reg)
        }
        Op::ConstructSpread => ins.a == reg || ins.b == reg,
        Op::CreateClass => ins.a == reg || (ins.b != 0xFFFF && ins.b == reg),
    }
}

/// Returns the register unconditionally overwritten by `ins`, if any.
pub fn instr_writes_reg(ins: kodra_bytecode::Instr) -> Option<u16> {
    match ins.op {
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetUpvalue
        | Op::CloseUpvalues
        | Op::Jump
        | Op::JumpIfFalse
        | Op::JumpIfTrue
        | Op::JumpIfNullish
        | Op::JumpIfNotNullish
        | Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::SetProp
        | Op::DefineProp
        | Op::DefineComputedProp
        | Op::SetElem
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::Return
        | Op::ReturnUndefined
        | Op::PushHandler
        | Op::PopHandler
        | Op::Throw
        | Op::EndFinally
        | Op::DefineMethod
        | Op::IterClose
        | Op::RequireObjectCoercible
        | Op::Yield
        | Op::YieldStar => None,
        Op::IterNext => None, // writes both dst and b; treat conservatively
        _ => Some(ins.dst),
    }
}

/// Conservative exact liveness check: returns `true` iff `reg` is NEVER read after `call_pc`
/// along any control-flow path before being overwritten.
pub fn is_reg_dead_after(chunk: &Chunk, call_pc: usize, reg: u16) -> bool {
    let code_len = chunk.code.len();
    if call_pc + 1 >= code_len {
        return true;
    }
    let mut visited = vec![false; code_len];
    let mut stack = vec![call_pc + 1];
    visited[call_pc + 1] = true;
    // Conservatively treat any catch landing pad in the chunk as potentially reachable after
    // `call_pc` so exception edges never observe an eliminated temporary register.
    for ins in &chunk.code {
        if ins.op == Op::PushHandler && ins.a != 0xFFFF {
            let cpc = ins.a as usize;
            if cpc < code_len && !visited[cpc] {
                visited[cpc] = true;
                stack.push(cpc);
            }
        }
    }

    while let Some(pc) = stack.pop() {
        let ins = chunk.code[pc];
        if instr_reads_reg(ins, reg) {
            return false;
        }
        if instr_writes_reg(ins) == Some(reg) {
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
    true
}

fn is_pure_non_throwing_between_get_and_call(chunk: &Chunk, ins: kodra_bytecode::Instr) -> bool {
    match ins.op {
        Op::Move
        | Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadThis
        | Op::Add
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Mod
        | Op::AddIntImm
        | Op::Inc
        | Op::Dec
        | Op::BitAnd
        | Op::BitOr
        | Op::BitXor
        | Op::Shl
        | Op::Shr
        | Op::Ushr
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::StrictEq
        | Op::StrictNeq
        | Op::Lt
        | Op::Lte
        | Op::Gt
        | Op::Gte => true,
        Op::LoadConst => matches!(
            chunk.consts.get(ins.get_u32() as usize),
            Some(kodra_bytecode::Constant::Float(_) | kodra_bytecode::Constant::Str(_))
        ),
        _ => false,
    }
}

/// Scans `chunk` for `GetProp fn_reg, recv_reg, ic` paired with a matching
/// `CallThis dst, fn=fn_reg, base=recv_reg, argc` in the same basic block,
/// with only pure non-throwing argument-prep instructions in between.
pub fn find_fused_method_calls(chunk: &Chunk, leaders: &FxHashSet<usize>) -> FusedCallMap {
    let mut by_get = FxHashMap::default();
    let mut by_call = FxHashMap::default();
    let code_len = chunk.code.len();

    for pc in 0..code_len {
        let ins = chunk.code[pc];
        if ins.op != Op::GetProp {
            continue;
        }
        let fn_reg = ins.dst;
        let recv_reg = ins.a;
        let ic_idx = ins.b as usize;
        if fn_reg == recv_reg {
            continue;
        }

        let limit = (pc + 20).min(code_len);
        for k in (pc + 1)..limit {
            if leaders.contains(&k) {
                break;
            }
            let kins = chunk.code[k];
            if kins.op == Op::CallThis && kins.a == fn_reg && kins.b == recv_reg {
                let fn_used_as_arg =
                    fn_reg > kins.b && fn_reg <= kins.b.saturating_add(kins.flags as u16);
                if !fn_used_as_arg && (fn_reg == kins.dst || is_reg_dead_after(chunk, k, fn_reg)) {
                    let info = FusedCallInfo {
                        get_pc: pc,
                        ic_idx,
                        recv_reg,
                    };
                    by_get.insert(pc, info);
                    by_call.insert(k, info);
                }
                break;
            }
            if !is_pure_non_throwing_between_get_and_call(chunk, kins) {
                break;
            }
            if instr_reads_reg(kins, fn_reg) {
                break;
            }
            if let Some(w) = instr_writes_reg(kins) {
                if w == fn_reg || w == recv_reg {
                    break;
                }
            }
        }
    }

    FusedCallMap { by_get, by_call }
}

/// Loads `Value` from `obj_addr`'s property `slot` (either inline `< 6` or overflow `>= 6`).
/// Jumps to `fail_blk` if an overflow slot is missing or out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn emit_load_slot(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_addr: ClVal,
    ov_hdrs_ptr: ClVal,
    slot: u16,
    fail_blk: Block,
) -> ClVal {
    let idx = slot as usize;
    if idx < INLINE_SLOTS {
        let off = 16 + (idx as i32) * 8;
        b.ins().load(types::I64, mem_trusted, obj_addr, off)
    } else {
        let ov_idx = idx - INLINE_SLOTS;
        let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
        let no_ov_c = b.ins().iconst(types::I32, -1);
        let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
        let chk_len = b.create_block();
        b.ins().brif(is_no_ov, fail_blk, &[], chk_len, &[]);

        b.switch_to_block(chk_len);
        let ov_id = b.ins().uextend(ptr_ty, ov_id32);
        let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
        let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
        let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
        let ov_idx_c = b.ins().iconst(ptr_ty, ov_idx as i64);
        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx_c, ov_len);
        let do_load = b.create_block();
        b.ins().brif(in_bounds, do_load, &[], fail_blk, &[]);

        b.switch_to_block(do_load);
        let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
        b.ins()
            .load(types::I64, mem_trusted, ov_ptr, (ov_idx * 8) as i32)
    }
}

/// Stores `val` into `obj_addr`'s property `slot` (inline `< 6` or overflow `>= 6`),
/// checking `obj.kind == ObjKind::Plain && (obj.flags & SET_PROP_FORBIDDEN_FLAGS) == 0` first
/// so non-plain, prototype, frozen, sealed, non-extensible, arguments, or metadata-restricted
/// mutations ALWAYS go through the slow path.
///
/// When `target_shape_opt` is `Some(target_shape)`, performs an inline shape transition
/// (only valid for `slot < INLINE_SLOTS`), storing `val`, updating `shape`, and updating `slot_len`
/// for GC soundness. Caller MUST guard `vm.proto_epoch` before transitions.
#[allow(clippy::too_many_arguments)]
pub fn emit_store_slot_guarded(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_addr: ClVal,
    ov_hdrs_ptr: ClVal,
    slot: u16,
    val: ClVal,
    target_shape_opt: Option<u32>,
    fail_blk: Block,
) {
    // Guard: Plain object with none of SET_PROP_FORBIDDEN_FLAGS set (single 16-bit load & mask on LE).
    let plain_writable = b.create_block();
    #[cfg(target_endian = "little")]
    {
        let kf16 = b.ins().uload16(types::I32, mem_trusted, obj_addr, 4);
        let masked = b.ins().band_imm_u(kf16, SET_PROP_KIND_FLAGS_MASK as i64);
        let ok = b.ins().icmp_imm_s(IntCC::Equal, masked, 0);
        b.ins().brif(ok, plain_writable, &[], fail_blk, &[]);
    }
    #[cfg(target_endian = "big")]
    {
        let kind = b.ins().uload8(types::I32, mem_trusted, obj_addr, 4);
        let flags = b.ins().uload8(types::I32, mem_trusted, obj_addr, 5);
        let is_plain = b.ins().icmp_imm_s(IntCC::Equal, kind, 0);
        let restr = b.ins().band_imm_u(flags, SET_PROP_FORBIDDEN_FLAGS as i64);
        let ok_flags = b.ins().icmp_imm_s(IntCC::Equal, restr, 0);
        let ok = b.ins().band(is_plain, ok_flags);
        b.ins().brif(ok, plain_writable, &[], fail_blk, &[]);
    }
    b.switch_to_block(plain_writable);

    emit_store_slot_unchecked(
        b,
        ptr_ty,
        mem_trusted,
        obj_addr,
        ov_hdrs_ptr,
        slot,
        val,
        target_shape_opt,
        fail_blk,
    );
}

/// Stores `val` into `obj_addr`'s property `slot` (inline `< 6` or overflow `>= 6`)
/// when the caller has ALREADY dominatingly verified `Plain && (obj.flags & SET_PROP_FORBIDDEN_FLAGS) == 0`!
#[allow(clippy::too_many_arguments)]
pub fn emit_store_slot_unchecked(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_addr: ClVal,
    ov_hdrs_ptr: ClVal,
    slot: u16,
    val: ClVal,
    target_shape_opt: Option<u32>,
    fail_blk: Block,
) {
    let idx = slot as usize;
    if idx < INLINE_SLOTS {
        let off = 16 + (idx as i32) * 8;
        b.ins().store(mem_trusted, val, obj_addr, off);
        if let Some(target_shape) = target_shape_opt {
            let ts = b.ins().iconst(types::I32, target_shape as i64);
            b.ins().store(mem_trusted, ts, obj_addr, 0);
            let new_len = b.ins().iconst(types::I16, (slot + 1) as i64);
            b.ins().store(mem_trusted, new_len, obj_addr, 6);
        }
    } else {
        debug_assert!(target_shape_opt.is_none());
        let ov_idx = idx - INLINE_SLOTS;
        let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
        let no_ov_c = b.ins().iconst(types::I32, -1);
        let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
        let chk_len = b.create_block();
        b.ins().brif(is_no_ov, fail_blk, &[], chk_len, &[]);

        b.switch_to_block(chk_len);
        let ov_id = b.ins().uextend(ptr_ty, ov_id32);
        let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
        let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
        let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
        let ov_idx_c = b.ins().iconst(ptr_ty, ov_idx as i64);
        let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx_c, ov_len);
        let do_store = b.create_block();
        b.ins().brif(in_bounds, do_store, &[], fail_blk, &[]);

        b.switch_to_block(do_store);
        let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
        b.ins()
            .store(mem_trusted, val, ov_ptr, (ov_idx * 8) as i32);
    }
}

/// Loads and validates `ov_ptr` for `obj_addr` up to `max_ov_idx` (inclusive) ONCE,
/// jumping to `fail_blk` if `obj.overflow == NO_OVERFLOW` or `ov_len <= max_ov_idx`.
#[allow(clippy::too_many_arguments)]
pub fn emit_load_ov_ptr_guarded(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_addr: ClVal,
    ov_hdrs_ptr: ClVal,
    max_ov_idx: usize,
    fail_blk: Block,
) -> ClVal {
    let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
    let no_ov_c = b.ins().iconst(types::I32, -1);
    let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
    let chk_len = b.create_block();
    b.ins().brif(is_no_ov, fail_blk, &[], chk_len, &[]);

    b.switch_to_block(chk_len);
    let ov_id = b.ins().uextend(ptr_ty, ov_id32);
    let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
    let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
    let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
    let idx_c = b.ins().iconst(ptr_ty, max_ov_idx as i64);
    let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, idx_c, ov_len);
    let ok = b.create_block();
    b.ins().brif(in_bounds, ok, &[], fail_blk, &[]);

    b.switch_to_block(ok);
    b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0)
}

/// Emits an inline-cached `GetProp` load given an ALREADY-VERIFIED `(obj_addr, obj_shape)`.
///
/// Uses branchless `select` (`cmov`) for homogeneous own-inline or own-overflow 2..=4-way PICs
/// (zero mispredicted branches, single block, ideal for Cranelift GVN!), and a compact shape
/// cascade for mixed or prototype PICs.
///
/// When `skip_shape_guard` is `true`, the caller has ALREADY proven `obj_shape` is in `ic`'s
/// shape set, eliminating the `any` check and bailout branch completely!
///
/// Caller MUST have already checked `proto_epoch` if any entry has `kind == 3` (or `state == 3`).
#[allow(clippy::too_many_arguments)]
pub fn emit_load_ic_given_obj(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_addr: ClVal,
    obj_shape: ClVal,
    objs_ptr: ClVal,
    ov_hdrs_ptr: ClVal,
    ic: PropIc,
    skip_shape_guard: bool,
    fail_blk: Block,
) -> ClVal {
    match ic.state {
        1 => {
            if !skip_shape_guard {
                let ok_s = b.ins().icmp_imm_s(IntCC::Equal, obj_shape, ic.shape_id as i64);
                let hit = b.create_block();
                b.ins().brif(ok_s, hit, &[], fail_blk, &[]);
                b.switch_to_block(hit);
            }
            emit_load_slot(b, ptr_ty, mem_trusted, obj_addr, ov_hdrs_ptr, ic.slot, fail_blk)
        }
        3 => {
            if !skip_shape_guard {
                let ok_s = b.ins().icmp_imm_s(IntCC::Equal, obj_shape, ic.shape_id as i64);
                let hit = b.create_block();
                b.ins().brif(ok_s, hit, &[], fail_blk, &[]);
                b.switch_to_block(hit);
            }
            let proto_off = b.ins().iconst(ptr_ty, (ic.proto_obj as i64) << 6);
            let proto_addr = b.ins().iadd(objs_ptr, proto_off);
            emit_load_slot(b, ptr_ty, mem_trusted, proto_addr, ov_hdrs_ptr, ic.slot, fail_blk)
        }
        5 => {
            if !skip_shape_guard {
                let ok_s = b.ins().icmp_imm_s(IntCC::Equal, obj_shape, ic.shape_id as i64);
                let hit = b.create_block();
                b.ins().brif(ok_s, hit, &[], fail_blk, &[]);
                b.switch_to_block(hit);
            }
            b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64)
        }
        4 => {
            let n = ic.pic_len as usize;
            let entries = &ic.entries[..n];
            let all_missing = entries.iter().all(|e| e.kind == 2);
            let all_own = entries.iter().all(|e| e.kind == 1);
            let all_inline = entries.iter().all(|e| (e.slot as usize) < INLINE_SLOTS);
            let all_overflow = entries.iter().all(|e| (e.slot as usize) >= INLINE_SLOTS);

            if all_missing {
                if !skip_shape_guard {
                    let mut any = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, obj_shape, entries[0].shape_id as i64);
                    for e in &entries[1..] {
                        let m = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                        any = b.ins().bor(any, m);
                    }
                    let hit = b.create_block();
                    b.ins().brif(any, hit, &[], fail_blk, &[]);
                    b.switch_to_block(hit);
                }
                b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64)
            } else if all_own && all_inline {
                let same_slot = entries.iter().all(|e| e.slot == entries[0].slot);
                if same_slot {
                    if !skip_shape_guard {
                        let mut any = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, obj_shape, entries[0].shape_id as i64);
                        for e in &entries[1..] {
                            let m = b
                                .ins()
                                .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                            any = b.ins().bor(any, m);
                        }
                        let hit = b.create_block();
                        b.ins().brif(any, hit, &[], fail_blk, &[]);
                        b.switch_to_block(hit);
                    }
                    let off = 16 + (entries[0].slot as i32) * 8;
                    b.ins().load(types::I64, mem_trusted, obj_addr, off)
                } else {
                    // Branchless cmov offset selection: 0 mispredicted branches!
                    let mut off = b
                        .ins()
                        .iconst(ptr_ty, 16 + (entries[0].slot as i64) * 8);
                    if skip_shape_guard {
                        for e in &entries[1..] {
                            let m = b
                                .ins()
                                .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                            let eo = b.ins().iconst(ptr_ty, 16 + (e.slot as i64) * 8);
                            off = b.ins().select(m, eo, off);
                        }
                    } else {
                        let mut any = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, obj_shape, entries[0].shape_id as i64);
                        for e in &entries[1..] {
                            let m = b
                                .ins()
                                .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                            any = b.ins().bor(any, m);
                            let eo = b.ins().iconst(ptr_ty, 16 + (e.slot as i64) * 8);
                            off = b.ins().select(m, eo, off);
                        }
                        let hit = b.create_block();
                        b.ins().brif(any, hit, &[], fail_blk, &[]);
                        b.switch_to_block(hit);
                    }
                    let slot_addr = b.ins().iadd(obj_addr, off);
                    b.ins().load(types::I64, mem_trusted, slot_addr, 0)
                }
            } else if all_own && all_overflow {
                // Branchless cmov overflow-index selection: 1 ov_id load, 1 bounds check!
                let mut ov_idx = b
                    .ins()
                    .iconst(ptr_ty, (entries[0].slot as usize - INLINE_SLOTS) as i64);
                if skip_shape_guard {
                    for e in &entries[1..] {
                        let m = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                        let ei = b
                            .ins()
                            .iconst(ptr_ty, (e.slot as usize - INLINE_SLOTS) as i64);
                        ov_idx = b.ins().select(m, ei, ov_idx);
                    }
                } else {
                    let mut any = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, obj_shape, entries[0].shape_id as i64);
                    for e in &entries[1..] {
                        let m = b
                            .ins()
                            .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                        any = b.ins().bor(any, m);
                        let ei = b
                            .ins()
                            .iconst(ptr_ty, (e.slot as usize - INLINE_SLOTS) as i64);
                        ov_idx = b.ins().select(m, ei, ov_idx);
                    }
                    let chk_ov = b.create_block();
                    b.ins().brif(any, chk_ov, &[], fail_blk, &[]);
                    b.switch_to_block(chk_ov);
                }

                let ov_id32 = b.ins().load(types::I32, mem_trusted, obj_addr, 12);
                let no_ov_c = b.ins().iconst(types::I32, -1);
                let is_no_ov = b.ins().icmp(IntCC::Equal, ov_id32, no_ov_c);
                let chk_len = b.create_block();
                b.ins().brif(is_no_ov, fail_blk, &[], chk_len, &[]);

                b.switch_to_block(chk_len);
                let ov_id = b.ins().uextend(ptr_ty, ov_id32);
                let hdr_off = b.ins().ishl_imm_u(ov_id, 4);
                let hdr_addr = b.ins().iadd(ov_hdrs_ptr, hdr_off);
                let ov_len = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 8);
                let in_bounds = b.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
                let do_load = b.create_block();
                b.ins().brif(in_bounds, do_load, &[], fail_blk, &[]);

                b.switch_to_block(do_load);
                let ov_ptr = b.ins().load(ptr_ty, mem_trusted, hdr_addr, 0);
                let byte_off = b.ins().ishl_imm_u(ov_idx, 3);
                let slot_addr = b.ins().iadd(ov_ptr, byte_off);
                b.ins().load(types::I64, mem_trusted, slot_addr, 0)
            } else {
                // Mixed inline/overflow or own/proto shape cascade
                let done = b.create_block();
                b.append_block_param(done, types::I64);
                for (i, e) in entries.iter().enumerate() {
                    let is_last = i + 1 == entries.len();
                    let m = b
                        .ins()
                        .icmp_imm_s(IntCC::Equal, obj_shape, e.shape_id as i64);
                    let hit = b.create_block();
                    let next = if is_last { fail_blk } else { b.create_block() };
                    b.ins().brif(m, hit, &[], next, &[]);

                    b.switch_to_block(hit);
                    let v = if e.kind == 2 {
                        b.ins().iconst(types::I64, Value::UNDEFINED.bits() as i64)
                    } else {
                        let target_addr = if e.kind == 1 {
                            obj_addr
                        } else {
                            let proto_off = b.ins().iconst(ptr_ty, (e.proto_obj as i64) << 6);
                            b.ins().iadd(objs_ptr, proto_off)
                        };
                        emit_load_slot(
                            b,
                            ptr_ty,
                            mem_trusted,
                            target_addr,
                            ov_hdrs_ptr,
                            e.slot,
                            fail_blk,
                        )
                    };
                    b.ins().jump(done, &[v.into()]);

                    if !is_last {
                        b.switch_to_block(next);
                    }
                }
                b.switch_to_block(done);
                b.block_params(done)[0]
            }
        }
        _ => unreachable!(),
    }
}

/// Heap-sampled runtime representation of a property slot on a specific shape,
/// used for speculative unboxing (guarded at runtime with bailout to interpreter).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSpecKind {
    Any,
    AlwaysInt,
    AlwaysF64,
    AlwaysObjShape(u32),
}

/// Samples up to ~48 live objects across the start, middle, and end of `vm.heap.objects`
/// matching `shape_id` to observe whether `slot` consistently holds `Int`, `F64`, or a
/// single child `Obj(child_shape)`.
pub fn sample_shape_slot_kind(vm: &Vm, shape_id: u32, slot: u16) -> SlotSpecKind {
    let objs = &vm.heap.objects;
    let len = objs.len();
    if len == 0 {
        return SlotSpecKind::Any;
    }

    let mut sampled = 0usize;
    let mut all_int = true;
    let mut all_f64 = true;
    let mut all_obj = true;
    let mut obj_shape: Option<u32> = None;

    let mut visit = |oid: usize| -> bool {
        let o = objs[oid];
        if o.shape != shape_id || (o.flags & FLAG_GC_FREE) != 0 {
            return true;
        }
        if (slot as usize) >= INLINE_SLOTS {
            if o.overflow == u32::MAX {
                return true;
            }
            let ov_idx = (slot as usize) - INLINE_SLOTS;
            let Some(ov) = vm.heap.overflow_slots.get(o.overflow as usize) else {
                return true;
            };
            if ov_idx >= ov.len() {
                return true;
            }
        }
        let v = vm.heap.get_slot(oid as u32, slot);
        sampled += 1;
        if !v.is_int() {
            all_int = false;
        }
        if !v.is_f64() {
            all_f64 = false;
        }
        if all_obj {
            if let Some(child_oid) = v.as_obj_id() {
                let cs = objs[child_oid as usize].shape;
                match obj_shape {
                    None => obj_shape = Some(cs),
                    Some(prev) if prev != cs => all_obj = false,
                    _ => {}
                }
            } else {
                all_obj = false;
            }
        }
        all_int || all_f64 || all_obj
    };

    if len <= 96 {
        for oid in 0..len {
            if !visit(oid) {
                return SlotSpecKind::Any;
            }
        }
    } else {
        // Sample start, middle, and end windows + stride across the entire arena
        for oid in 0..32 {
            if !visit(oid) {
                return SlotSpecKind::Any;
            }
        }
        let mid = len / 2;
        for oid in mid.saturating_sub(16)..(mid + 16).min(len) {
            if !visit(oid) {
                return SlotSpecKind::Any;
            }
        }
        for oid in (len - 32)..len {
            if !visit(oid) {
                return SlotSpecKind::Any;
            }
        }
        let step = (len / 16).max(1);
        let mut oid = 0;
        while oid < len {
            if !visit(oid) {
                return SlotSpecKind::Any;
            }
            oid += step;
        }
    }

    if sampled == 0 {
        SlotSpecKind::Any
    } else if all_int {
        SlotSpecKind::AlwaysInt
    } else if all_f64 {
        SlotSpecKind::AlwaysF64
    } else if all_obj {
        match obj_shape {
            Some(cs) => SlotSpecKind::AlwaysObjShape(cs),
            None => SlotSpecKind::Any,
        }
    } else {
        SlotSpecKind::Any
    }
}

/// Samples a `GetProp` `PropIc` to see if all entries consistently hold `Int` or `F64`.
pub fn sample_ic_num_kind(vm: &Vm, ic: PropIc) -> SlotSpecKind {
    match ic.state {
        1 => match sample_shape_slot_kind(vm, ic.shape_id, ic.slot) {
            SlotSpecKind::AlwaysInt => SlotSpecKind::AlwaysInt,
            SlotSpecKind::AlwaysF64 => SlotSpecKind::AlwaysF64,
            _ => SlotSpecKind::Any,
        },
        4 => {
            let n = ic.pic_len as usize;
            if n == 0 || n > ic.entries.len() {
                return SlotSpecKind::Any;
            }
            let mut merged: Option<SlotSpecKind> = None;
            for i in 0..n {
                let e = ic.entries[i];
                if e.kind != 1 {
                    return SlotSpecKind::Any;
                }
                let k = sample_shape_slot_kind(vm, e.shape_id, e.slot);
                let k_num = match k {
                    SlotSpecKind::AlwaysInt | SlotSpecKind::AlwaysF64 => k,
                    _ => return SlotSpecKind::Any,
                };
                match merged {
                    None => merged = Some(k_num),
                    Some(prev) if prev != k_num => return SlotSpecKind::Any,
                    _ => {}
                }
            }
            merged.unwrap_or(SlotSpecKind::Any)
        }
        _ => SlotSpecKind::Any,
    }
}

/// Exact fast modulo `li % d` for non-negative `li: I32` (`0 <= li <= i32::MAX`) and
/// compile-time positive constant `d >= 1`, avoiding slow x86-64 `idiv` even at `opt_level = "none"`.
pub fn emit_fast_pos_mod_const(b: &mut FunctionBuilder, li: ClVal, d: i32) -> ClVal {
    if d <= 1 {
        return b.ins().iconst(types::I32, 0);
    }
    let du = d as u32;
    if du.is_power_of_two() {
        return b.ins().band_imm_u(li, (du - 1) as i64);
    }
    if du <= (1u32 << 30) {
        let p = 32 - (du - 1).leading_zeros();
        let k = 31 + p;
        let m = ((1u64 << k) + (du as u64) - 1) / (du as u64);
        let x64 = b.ins().uextend(types::I64, li);
        let mc = b.ins().iconst(types::I64, m as i64);
        let prod = b.ins().imul(x64, mc);
        let q64 = b.ins().ushr_imm_u(prod, k as i64);
        let q32 = b.ins().ireduce(types::I32, q64);
        let dc = b.ins().iconst(types::I32, d as i64);
        let qd = b.ins().imul(q32, dc);
        b.ins().isub(li, qd)
    } else {
        let dc = b.ins().iconst(types::I32, d as i64);
        b.ins().srem(li, dc)
    }
}

/// Checks `v` is `TAG_OBJ` (branching to `fail_blk` otherwise), then computes `obj_addr` and loads `obj_shape`.
#[inline]
pub fn emit_unbox_obj_addr_and_shape(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    obj_val: ClVal,
    objs_ptr: ClVal,
    fail_blk: Block,
) -> (ClVal, ClVal) {
    let is_obj = emit_is_tag(b, obj_val, TAG_OBJ);
    let ok = b.create_block();
    b.ins().brif(is_obj, ok, &[], fail_blk, &[]);
    b.switch_to_block(ok);
    let obj_id32 = b.ins().ireduce(types::I32, obj_val);
    let obj_id = b.ins().uextend(ptr_ty, obj_id32);
    let offset = b.ins().ishl_imm_u(obj_id, 6);
    let obj_addr = b.ins().iadd(objs_ptr, offset);
    let obj_shape = b.ins().load(types::I32, mem_trusted, obj_addr, 0);
    (obj_addr, obj_shape)
}

/// Pinned 16-byte GC-safe inline cache cell for `Op::LoadConst (Constant::Str)`.
/// Guarded by `vm.ic_valid_epoch` (incremented unconditionally on every Minor GC, Major GC,
/// prototype mutation, and `RequestCheckpoint::restore_request_checkpoint`) so a cached
/// `TAG_STR` `Value` can NEVER outlive a collected or restored `JsStr` ID.
#[repr(C)]
pub struct JitStrConstCell {
    pub epoch: u64,
    pub val_bits: u64,
}

const _: () = assert!(std::mem::size_of::<JitStrConstCell>() == 16);
const _: () = assert!(std::mem::offset_of!(JitStrConstCell, epoch) == 0);
const _: () = assert!(std::mem::offset_of!(JitStrConstCell, val_bits) == 8);

impl JitStrConstCell {
    pub const EMPTY: Self = Self {
        epoch: u64::MAX,
        val_bits: Value::EMPTY.bits(),
    };
}

/// Returns the pinned `JitStrConstCell` address for `(chunk_idx, const_idx)`, reusing an
/// existing cell in `cell_map` when the same string literal appears multiple times in one
/// compiled function (or its inlined callees).
#[inline]
pub fn get_or_alloc_str_const_cell(
    cells: &mut Vec<Box<JitStrConstCell>>,
    cell_map: &mut FxHashMap<(usize, u32), usize>,
    chunk_idx: usize,
    const_idx: u32,
) -> usize {
    *cell_map.entry((chunk_idx, const_idx)).or_insert_with(|| {
        let mut cell = Box::new(JitStrConstCell::EMPTY);
        let ptr = (&mut *cell as *mut JitStrConstCell) as usize;
        cells.push(cell);
        ptr
    })
}

/// Emits a 2-block inline `JitStrConstCell` string constant load guarded by `vm.ic_valid_epoch`.
/// Hot path executes zero C-ABI calls and preserves all caller-saved registers; cold miss calls
/// `f_load_str_const_fill(vm, chunk_idx, const_idx, cell_ptr)`.
#[allow(clippy::too_many_arguments)]
pub fn emit_load_str_const_inline(
    b: &mut FunctionBuilder,
    ptr_ty: types::Type,
    mem_trusted: MemFlagsData,
    vm_ptr: ClVal,
    ic_valid_epoch_offset: i32,
    f_load_str_const_fill: FuncRef,
    chunk_idx: usize,
    const_idx: u32,
    cell_ptr: usize,
) -> ClVal {
    let cptr = b.ins().iconst(ptr_ty, cell_ptr as i64);
    let cur_ep = b
        .ins()
        .load(types::I64, mem_trusted, vm_ptr, ic_valid_epoch_offset);
    let cell_ep = b.ins().load(types::I64, mem_trusted, cptr, 0);
    let cached_v = b.ins().load(types::I64, mem_trusted, cptr, 8);
    let ep_ok = b.ins().icmp(IntCC::Equal, cur_ep, cell_ep);
    let miss_blk = b.create_block();
    b.set_cold_block(miss_blk);
    let done_blk = b.create_block();
    b.append_block_param(done_blk, types::I64);
    b.ins()
        .brif(ep_ok, done_blk, &[cached_v.into()], miss_blk, &[]);

    b.switch_to_block(miss_blk);
    let ch_c = b.ins().iconst(types::I32, chunk_idx as i64);
    let ci_c = b.ins().iconst(types::I32, const_idx as i64);
    let call = b
        .ins()
        .call(f_load_str_const_fill, &[vm_ptr, ch_c, ci_c, cptr]);
    let fresh_v = b.inst_results(call)[0];
    b.ins().jump(done_blk, &[fresh_v.into()]);

    b.switch_to_block(done_blk);
    b.block_params(done_blk)[0]
}

/// Pure, side-effect-free `Number.*` static predicate builtins inlined directly into Tier-2 IR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumberStaticKind {
    IsNaN,
    IsFinite,
    IsInteger,
    IsSafeInteger,
}

/// Classifies `fn_val` if it is one of the 4 unmodified built-in `Number.{isNaN,isFinite,isInteger,isSafeInteger}` functions.
pub fn classify_number_static_builtin(vm: &Vm, fn_val: Value) -> Option<(NumberStaticKind, u32)> {
    let fn_oid = fn_val.as_obj_id()?;
    let obj = vm.heap.objects.get(fn_oid as usize)?;
    if obj.kind != ObjKind::NativeFn {
        return None;
    }
    let native = vm.heap.native_fns.get(obj.extra as usize)?;
    let num_oid = vm.get_global(atoms::NUMBER)?.as_obj_id()?;
    let kind = if native.name == atoms::IS_INTEGER
        && vm.heap.get_own_prop(num_oid, atoms::IS_INTEGER) == Some(fn_val)
    {
        NumberStaticKind::IsInteger
    } else if native.name == atoms::IS_SAFE_INTEGER
        && vm.heap.get_own_prop(num_oid, atoms::IS_SAFE_INTEGER) == Some(fn_val)
    {
        NumberStaticKind::IsSafeInteger
    } else if native.name == atoms::IS_FINITE
        && vm.heap.get_own_prop(num_oid, atoms::IS_FINITE) == Some(fn_val)
    {
        NumberStaticKind::IsFinite
    } else if native.name == atoms::IS_NAN
        && vm.heap.get_own_prop(num_oid, atoms::IS_NAN) == Some(fn_val)
    {
        NumberStaticKind::IsNaN
    } else {
        return None;
    };
    Some((kind, obj.extra))
}

/// Resolves a fused `GetGlobal 'Number'` + `GetProp` + `CallThis` (1 arg) site for inline codegen.
pub fn resolve_fused_number_static(
    vm: &Vm,
    chunk: &Chunk,
    leaders: &FxHashSet<usize>,
    get_pc: usize,
    atom: Atom,
    argc: usize,
) -> Option<(u64, u32, u32, u16, u64, NumberStaticKind)> {
    if argc != 1
        || !matches!(
            atom,
            atoms::IS_INTEGER | atoms::IS_SAFE_INTEGER | atoms::IS_FINITE | atoms::IS_NAN
        )
    {
        return None;
    }
    let recv_reg = chunk.code[get_pc].a;
    let mut k = get_pc;
    let mut is_number_global = false;
    while k > 0 && !leaders.contains(&k) {
        k -= 1;
        let prev = chunk.code[k];
        if instr_writes_reg(prev) == Some(recv_reg) {
            if prev.op == Op::GetGlobal && Atom(prev.get_u32()) == atoms::NUMBER {
                is_number_global = true;
            }
            break;
        }
    }
    if !is_number_global {
        return None;
    }
    let recv_val = vm.get_global(atoms::NUMBER)?;
    let recv_oid = recv_val.as_obj_id()?;
    let recv_obj = vm.heap.objects.get(recv_oid as usize)?;
    if recv_obj.kind != ObjKind::NativeFn || vm.heap.shapes.get(recv_obj.shape).has_own_accessor {
        return None;
    }
    if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(recv_oid, atom)) {
        return None;
    }
    let slot = vm.heap.shapes.get(recv_obj.shape).lookup(atom)?;
    let fn_val = vm.heap.get_slot(recv_oid, slot);
    let (kind, _) = classify_number_static_builtin(vm, fn_val)?;
    Some((
        recv_val.bits(),
        recv_oid,
        recv_obj.shape,
        slot,
        fn_val.bits(),
        kind,
    ))
}

/// Emits 100% ECMA-262-exact inline machine code for `Number.{isNaN,isFinite,isInteger,isSafeInteger}(v)`.
pub fn emit_number_static_inline(
    b: &mut FunctionBuilder,
    mem_plain: MemFlagsData,
    kind: NumberStaticKind,
    v: ClVal,
) -> ClVal {
    let true_c = b.ins().iconst(types::I64, Value::TRUE.bits() as i64);
    let false_c = b.ins().iconst(types::I64, Value::FALSE.bits() as i64);
    let tag_int_c = b.ins().iconst(types::I64, TAG_INT as i64);
    let abs_mask = b.ins().iconst(types::I64, 0x7FFF_FFFF_FFFF_FFFFu64 as i64);
    let inf_bits = b.ins().iconst(types::I64, 0x7FF0_0000_0000_0000u64 as i64);

    match kind {
        NumberStaticKind::IsNaN => {
            // IEEE-754 f64 NaN iff `v < TAG_INT` AND `(v & 0x7FFF...) > 0x7FF0...`
            let is_f64 = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_int_c);
            let abs_v = b.ins().band(v, abs_mask);
            let gt_inf = b.ins().icmp(IntCC::UnsignedGreaterThan, abs_v, inf_bits);
            let ok = b.ins().band(is_f64, gt_inf);
            b.ins().select(ok, true_c, false_c)
        }
        NumberStaticKind::IsFinite => {
            // Finite number iff `TAG_INT` OR (`v < TAG_INT` AND `(v & 0x7FFF...) < 0x7FF0...`)
            let is_int = emit_is_tag(b, v, TAG_INT);
            let is_f64 = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_int_c);
            let abs_v = b.ins().band(v, abs_mask);
            let lt_inf = b.ins().icmp(IntCC::UnsignedLessThan, abs_v, inf_bits);
            let fin_f64 = b.ins().band(is_f64, lt_inf);
            let ok = b.ins().bor(is_int, fin_f64);
            b.ins().select(ok, true_c, false_c)
        }
        NumberStaticKind::IsInteger | NumberStaticKind::IsSafeInteger => {
            let is_int = emit_is_tag(b, v, TAG_INT);
            let chk_f64 = b.create_block();
            let done = b.create_block();
            b.append_block_param(done, types::I64);
            b.ins().brif(is_int, done, &[true_c.into()], chk_f64, &[]);

            b.switch_to_block(chk_f64);
            let is_f64 = b.ins().icmp(IntCC::UnsignedLessThan, v, tag_int_c);
            let abs_v = b.ins().band(v, abs_mask);
            let bound_ok = if kind == NumberStaticKind::IsSafeInteger {
                // `9007199254740991.0_f64.to_bits() == 0x433F_FFFF_FFFF_FFFF` (implies finite!)
                let max_safe = b.ins().iconst(types::I64, 0x433F_FFFF_FFFF_FFFFu64 as i64);
                b.ins().icmp(IntCC::UnsignedLessThanOrEqual, abs_v, max_safe)
            } else {
                b.ins().icmp(IntCC::UnsignedLessThan, abs_v, inf_bits)
            };
            let cand_f64 = b.ins().band(is_f64, bound_ok);
            let trunc_blk = b.create_block();
            b.ins()
                .brif(cand_f64, trunc_blk, &[], done, &[false_c.into()]);

            b.switch_to_block(trunc_blk);
            let fv = b.ins().bitcast(types::F64, mem_plain, v);
            let tv = b.ins().trunc(fv);
            let eq = b.ins().fcmp(FloatCC::Equal, tv, fv);
            let res = b.ins().select(eq, true_c, false_c);
            b.ins().jump(done, &[res.into()]);

            b.switch_to_block(done);
            b.block_params(done)[0]
        }
    }
}

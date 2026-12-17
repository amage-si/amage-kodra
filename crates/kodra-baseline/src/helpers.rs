//! `extern "C"` runtime helpers owned by `kodra-baseline`.
//!
//! Uses only public APIs of `kodra-vm` and follows Kodra's JIT exception ABI:
//! returns `Value::bits()` (or `0` for void ops) on success, or `JIT_EXCEPTION_BITS`
//! after storing the thrown `Value` in `vm.pending_exception_bits` and syncing JIT pointers.

use kodra_ast::Atom;
use kodra_vm::heap::{ObjKind, UpvalueState};
use kodra_vm::{
    jit_helpers, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, JIT_EXCEPTION_BITS,
};

const INVALID_OBJ: u32 = u32::MAX;

/// Mask of `JsObject.flags` bits that disqualify an object from direct in-place `SetProp` IC writes.
pub const SET_PROP_FORBIDDEN_FLAGS: u8 =
    FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS | FLAG_HAS_OWN_META;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `SetProp` IC.
pub const SET_PROP_KIND_FLAGS_MASK: u32 = ((SET_PROP_FORBIDDEN_FLAGS as u32) << 8) | 0x00FF;

/// 16-bit little-endian mask over `(kind: u8, flags: u8)` at `JsObject` offset 4 for `GetProp` IC.
pub const GET_PROP_KIND_FLAGS_MASK: u32 = ((FLAG_HAS_OWN_META as u32) << 8) | 0x00FF;

/// 2-way runtime inline cache cell for `Op::GetProp` (supports inline own, overflow own, & prototype).
///
/// Encoding of `off0` / `off1`:
/// - `bit 31 == 0 && bit 30 == 0`: inline own slot byte offset (`16..=56`).
/// - `bit 31 == 1`: overflow own slot byte offset = `off & 0x7FFF_FFFF`.
/// - `bit 30 == 1`: prototype property lookup (`slot = off & 0x3FFF_FFFF`, guarded by `vm.proto_epoch == epoch`).
#[repr(C)]
pub struct PropIcCell {
    pub shape0: u32,
    pub off0: u32,
    pub proto_oid0: u32,
    pub shape1: u32,
    pub off1: u32,
    pub proto_oid1: u32,
    pub epoch0: u64,
    pub epoch1: u64,
}

const _: () = assert!(std::mem::size_of::<PropIcCell>() == 40);
const _: () = assert!(std::mem::offset_of!(PropIcCell, shape0) == 0);
const _: () = assert!(std::mem::offset_of!(PropIcCell, off0) == 4);
const _: () = assert!(std::mem::offset_of!(PropIcCell, proto_oid0) == 8);
const _: () = assert!(std::mem::offset_of!(PropIcCell, shape1) == 12);
const _: () = assert!(std::mem::offset_of!(PropIcCell, off1) == 16);
const _: () = assert!(std::mem::offset_of!(PropIcCell, proto_oid1) == 20);
const _: () = assert!(std::mem::offset_of!(PropIcCell, epoch0) == 24);
const _: () = assert!(std::mem::offset_of!(PropIcCell, epoch1) == 32);

impl PropIcCell {
    pub const EMPTY: Self = Self {
        shape0: u32::MAX,
        off0: 0,
        proto_oid0: u32::MAX,
        shape1: u32::MAX,
        off1: 0,
        proto_oid1: u32::MAX,
        epoch0: 0,
        epoch1: 0,
    };
}

#[inline(always)]
fn fail(vm: &mut Vm, err: Value) -> u64 {
    vm.pending_exception_bits = err.bits();
    JIT_EXCEPTION_BITS
}

/// Slow-path `GetProp` that populates a 2-way `PropIcCell` (inline own, overflow own, or prototype).
pub extern "C" fn baseline_get_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut PropIcCell,
) -> u64 {
    let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind == ObjKind::Plain && (hdr.flags & FLAG_HAS_OWN_META) == 0 {
            let chunk_idx = (site >> 32) as usize;
            let ic = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize];
            let atom = ic.atom;
            if !vm_ref.heap.accessors.is_empty()
                && vm_ref.heap.accessors.contains_key(&(oid, atom))
            {
                return res;
            }
            let cell = unsafe { &mut *cell_ptr };
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                if cell.shape0 == hdr.shape || cell.shape0 == u32::MAX {
                    cell.shape0 = hdr.shape;
                    cell.off0 = enc;
                    cell.proto_oid0 = u32::MAX;
                    cell.epoch0 = 0;
                } else if cell.shape1 == hdr.shape || cell.shape1 == u32::MAX {
                    cell.shape1 = hdr.shape;
                    cell.off1 = enc;
                    cell.proto_oid1 = u32::MAX;
                    cell.epoch1 = 0;
                }
            } else {
                // Check if `get_prop_ic` resolved a clean prototype property for this shape.
                let proto_hit = if ic.state == 3 && ic.shape_id == hdr.shape {
                    Some((ic.proto_obj, ic.slot))
                } else if ic.state == 4 {
                    let n = (ic.pic_len as usize).min(kodra_bytecode::PIC_MAX);
                    ic.entries[..n]
                        .iter()
                        .find(|e| e.kind == 3 && e.shape_id == hdr.shape)
                        .map(|e| (e.proto_obj, e.slot))
                } else {
                    None
                };
                if let Some((proto_oid, slot)) = proto_hit {
                    if let Some(pobj) = vm_ref.heap.objects.get(proto_oid as usize) {
                        if pobj.kind == ObjKind::Plain
                            && (pobj.flags & FLAG_IS_PROTO) != 0
                            && (pobj.flags & FLAG_HAS_OWN_META) == 0
                            && (vm_ref.heap.accessors.is_empty()
                                || !vm_ref.heap.accessors.contains_key(&(proto_oid, atom)))
                            && vm_ref.heap.shapes.get(pobj.shape).lookup(atom) == Some(slot)
                        {
                            let enc = 0x4000_0000 | (slot as u32);
                            let epoch = vm_ref.proto_epoch;
                            if cell.shape0 == hdr.shape || cell.shape0 == u32::MAX {
                                cell.shape0 = hdr.shape;
                                cell.off0 = enc;
                                cell.proto_oid0 = proto_oid;
                                cell.epoch0 = epoch;
                            } else if cell.shape1 == hdr.shape || cell.shape1 == u32::MAX {
                                cell.shape1 = hdr.shape;
                                cell.off1 = enc;
                                cell.proto_oid1 = proto_oid;
                                cell.epoch1 = epoch;
                            }
                        }
                    }
                }
            }
        }
    }
    res
}

/// Slow-path `SetProp` that populates a 2-way `[shape0, off0, shape1, off1]` IC cell
/// for in-place writable own data properties (both inline & overflow).
pub extern "C" fn baseline_set_prop_fill_ic(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    ic_idx: u32,
    site: u64,
    cell_ptr: *mut [u32; 4],
) -> u64 {
    let res = jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site);
    if res == JIT_EXCEPTION_BITS {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0 {
            let chunk_idx = (site >> 32) as usize;
            let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
            if !vm_ref.heap.accessors.is_empty()
                && vm_ref.heap.accessors.contains_key(&(oid, atom))
            {
                return res;
            }
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                let cell = unsafe { &mut *cell_ptr };
                if cell[0] == hdr.shape || cell[0] == u32::MAX {
                    cell[0] = hdr.shape;
                    cell[1] = enc;
                } else if cell[2] == hdr.shape || cell[2] == u32::MAX {
                    cell[2] = hdr.shape;
                    cell[3] = enc;
                }
            }
        }
    }
    res
}

/// `Op::DefineProp`: defines an own data property directly (including private field double-init check).
pub extern "C" fn baseline_define_prop(
    vm: *mut Vm,
    obj: u64,
    val: u64,
    chunk_idx: u32,
    ic_idx: u32,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let atom = vm.program.chunks[chunk_idx as usize].prop_ics[ic_idx as usize].atom;
    if let Some(oid) = Value::from_bits(obj).as_obj_id() {
        if flags == 1
            && vm.interner.resolve(atom).starts_with("__kodra_priv_")
            && (vm.heap.get_own_prop(oid, atom).is_some()
                || vm.heap.accessors.contains_key(&(oid, atom)))
        {
            let err =
                vm.throw_type_error("Cannot initialize private field twice on the same object");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        }
        if !vm.heap.accessors.is_empty() {
            vm.heap.accessors.remove(&(oid, atom));
        }
        vm.heap.set_own_prop(oid, atom, Value::from_bits(val));
        vm.note_proto_mutation(oid);
        vm.sync_jit_ptrs();
    }
    0
}

/// `Op::SetGlobal`: handles strict-mode undeclared `ReferenceError` and `globalThis` setters.
pub extern "C" fn baseline_set_global(
    vm: *mut Vm,
    atom_raw: u32,
    val_bits: u64,
    is_strict: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let atom = Atom(atom_raw);
    let val = Value::from_bits(val_bits);
    let g = vm_ref.global_obj;
    if g != INVALID_OBJ && !vm_ref.heap.accessors.is_empty() {
        if let Some(acc) = vm_ref.heap.accessors.get(&(g, atom)).cloned() {
            if let Some(setter) = acc.setter {
                let r = vm_ref.call_value(setter, Value::from_obj_id(g), &[val]);
                vm_ref.sync_jit_ptrs();
                return match r {
                    Ok(_) => 0,
                    Err(e) => fail(vm_ref, e),
                };
            }
            if acc.getter.is_some() {
                if is_strict != 0 {
                    let name = vm_ref.interner.resolve(atom).to_owned();
                    let err = vm_ref.throw_type_error(format!(
                        "Cannot set property '{name}' which has only a getter"
                    ));
                    vm_ref.sync_jit_ptrs();
                    return fail(vm_ref, err);
                }
                return 0;
            }
        }
    }
    if is_strict != 0 {
        let exists = vm_ref.get_global(atom).is_some()
            || (g != INVALID_OBJ && vm_ref.heap.get_prop_chain(g, atom).is_some());
        if !exists {
            let name = vm_ref.interner.resolve(atom).to_owned();
            let err = vm_ref.throw_reference_error(format!("{name} is not defined"));
            vm_ref.sync_jit_ptrs();
            return fail(vm_ref, err);
        }
    }
    jit_helpers::jit_set_global(vm, atom_raw, val_bits);
    vm_ref.sync_jit_ptrs();
    0
}

/// `Op::DefineGlobal` with `flags == 1`: hoist global `var` as `undefined` only if absent.
pub extern "C" fn baseline_define_global_hoist(vm: *mut Vm, atom_raw: u32) {
    let vm_ref = unsafe { &mut *vm };
    let atom = Atom(atom_raw);
    let g = vm_ref.global_obj;
    let has_on_obj = g != INVALID_OBJ
        && (vm_ref.heap.get_own_prop(g, atom).is_some()
            || vm_ref.heap.accessors.contains_key(&(g, atom)));
    if vm_ref.get_global(atom).is_none() && !has_on_obj {
        jit_helpers::jit_set_global(vm, atom_raw, Value::UNDEFINED.bits());
        vm_ref.sync_jit_ptrs();
    }
}

/// Zero-clone string constant loader (does not touch `objects_ptr`).
pub extern "C" fn baseline_load_str_const(vm: *mut Vm, chunk_idx: u32, const_idx: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    if let kodra_bytecode::Constant::Str(ref s) =
        vm.program.chunks[chunk_idx as usize].consts[const_idx as usize]
    {
        let sid = vm.heap.alloc_str(s);
        Value::from_str_id(sid).bits()
    } else {
        Value::UNDEFINED.bits()
    }
}

/// Checked `<` returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_lt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_lt_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `<=` returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_lte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_lte_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `>` (exact ECMAScript evaluation order) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_gt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_gt_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked `>=` (exact ECMAScript evaluation order) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_gte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    match vm.try_gte_values(Value::from_bits(a), Value::from_bits(b)) {
        Ok(f) => {
            vm.sync_jit_ptrs();
            i32::from(f)
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = e.bits();
            -1
        }
    }
}

/// Checked abstract equality (`==`) returning `0`, `1`, or `-1` on exception.
pub extern "C" fn baseline_eq_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a);
    let bv = Value::from_bits(b);
    if av.is_obj() ^ bv.is_obj() {
        match vm.try_abstract_eq(av, bv) {
            Ok(f) => {
                vm.sync_jit_ptrs();
                i32::from(f)
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                vm.pending_exception_bits = e.bits();
                -1
            }
        }
    } else {
        i32::from(vm.abstract_eq(av, bv))
    }
}

/// Bitwise slow-path helper (`op`: 0=And, 1=Or, 2=Xor, 3=Shl, 4=Shr, 5=Ushr, 6=BitNot).
/// Handles `BigInt`, `ToInt32`, `Symbol` TypeError, and `valueOf()` exceptions.
pub extern "C" fn baseline_bit_op(vm: *mut Vm, op: u32, a_bits: u64, b_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a_bits);
    let bv = Value::from_bits(b_bits);

    if op == 6 {
        // BitNot
        if let Some(aid) = av.as_bigint_id() {
            let ba = vm.heap.bigints[aid as usize].clone();
            let res = if vm.heap.max_bigint_bits != 0 {
                ba.bitnot_limit(vm.heap.max_bigint_bits)
                    .map_err(|_| "Maximum BigInt size exceeded")
            } else {
                ba.bitnot()
            };
            let out = match res {
                Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
                Err(msg) => {
                    let err = vm.throw_range_error(msg);
                    fail(vm, err)
                }
            };
            vm.sync_jit_ptrs();
            return out;
        }
        let res = vm.try_to_i32(av);
        vm.sync_jit_ptrs();
        return match res {
            Ok(i) => Value::from_int(!i).bits(),
            Err(e) => fail(vm, e),
        };
    }

    if av.is_bigint() || bv.is_bigint() {
        let (Some(aid), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) else {
            let err =
                vm.throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        };
        if op == 5 {
            let err = vm.throw_type_error("BigInts have no unsigned right shift, use >> instead");
            vm.sync_jit_ptrs();
            return fail(vm, err);
        }
        let ba = vm.heap.bigints[aid as usize].clone();
        let bb = vm.heap.bigints[bid as usize].clone();
        let lim = vm.heap.max_bigint_bits;
        let res = match op {
            0 => {
                if lim != 0 {
                    ba.bitand_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitand(&bb)
                }
            }
            1 => {
                if lim != 0 {
                    ba.bitor_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitor(&bb)
                }
            }
            2 => {
                if lim != 0 {
                    ba.bitxor_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.bitxor(&bb)
                }
            }
            3 => {
                if lim != 0 {
                    ba.shl_checked_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.shl_checked(&bb)
                }
            }
            4 => {
                if lim != 0 {
                    ba.shr_checked_limit(&bb, lim)
                        .map_err(|_| "Maximum BigInt size exceeded")
                } else {
                    ba.shr_checked(&bb)
                }
            }
            _ => unreachable!(),
        };
        let out = match res {
            Ok(bi) => Value::from_bigint_id(vm.heap.alloc_bigint(bi)).bits(),
            Err(msg) => {
                let err = vm.throw_range_error(msg);
                fail(vm, err)
            }
        };
        vm.sync_jit_ptrs();
        return out;
    }

    let a_i32 = match vm.try_to_i32(av) {
        Ok(i) => i,
        Err(e) => {
            vm.sync_jit_ptrs();
            return fail(vm, e);
        }
    };
    let b_i32 = match vm.try_to_i32(bv) {
        Ok(i) => i,
        Err(e) => {
            vm.sync_jit_ptrs();
            return fail(vm, e);
        }
    };
    vm.sync_jit_ptrs();
    let out = match op {
        0 => Value::from_int(a_i32 & b_i32),
        1 => Value::from_int(a_i32 | b_i32),
        2 => Value::from_int(a_i32 ^ b_i32),
        3 => Value::from_int(a_i32.wrapping_shl((b_i32 as u32) & 0x1F)),
        4 => Value::from_int(a_i32.wrapping_shr((b_i32 as u32) & 0x1F)),
        5 => {
            let r = (a_i32 as u32).wrapping_shr((b_i32 as u32) & 0x1F);
            if r <= i32::MAX as u32 {
                Value::from_int(r as i32)
            } else {
                Value::from_f64(r as f64)
            }
        }
        _ => unreachable!(),
    };
    out.bits()
}

/// `Op::ToNumber` / `ToNumeric` (`is_numeric == 1` preserves BigInt).
pub extern "C" fn baseline_to_number(vm: *mut Vm, val_bits: u64, is_numeric: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    let v = Value::from_bits(val_bits);
    if is_numeric != 0 && (v.is_number() || v.is_bigint()) {
        return val_bits;
    }
    let res = vm.try_to_number(v);
    vm.sync_jit_ptrs();
    match res {
        Ok(n) => Value::from_number(n).bits(),
        Err(e) => fail(vm, e),
    }
}

/// Allocates a nested closure capturing locals (boxed into `UpvalueState::Closed` cells)
/// and/or outer upvalues from `vm.jit_closure_uv_ptr`.
pub extern "C" fn baseline_create_closure_with_cells(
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

/// Synchronous `Op::IterInit`.
pub extern "C" fn baseline_iter_init(vm: *mut Vm, iterable_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    match vm.iter_init(Value::from_bits(iterable_bits)) {
        Ok(iter) => {
            vm.sync_jit_ptrs();
            iter.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            fail(vm, e)
        }
    }
}

/// Synchronous `Op::IterNext`. Writes `done` (`Value::TRUE`/`Value::FALSE`) into `*done_out`.
pub extern "C" fn baseline_iter_next(vm: *mut Vm, iter_bits: u64, done_out: *mut u64) -> u64 {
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
            fail(vm, e)
        }
    }
}

/// Synchronous `Op::IterClose` (`is_abrupt = (flags & 1) != 0`).
pub extern "C" fn baseline_iter_close(
    vm: *mut Vm,
    iter_bits: u64,
    done_bits: u64,
    flags: u32,
) -> u64 {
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
            return fail(vm, e);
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
                return fail(vm, err);
            }
            0
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            if is_abrupt {
                return 0;
            }
            fail(vm, e)
        }
    }
}

/// Throw `RangeError: Maximum call stack size exceeded` cleanly from direct baseline calls.
#[cold]
pub extern "C" fn baseline_throw_stack_overflow(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_range_error("Maximum call stack size exceeded");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `TypeError: Assignment to constant variable.` (`Op::LoadSuperCtor` flags == 6).
#[cold]
pub extern "C" fn baseline_throw_const_assign(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_type_error("Assignment to constant variable.");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

/// Throw `ReferenceError: Cannot access variable before initialization` (`Op::LoadSuperCtor` flags == 9).
#[cold]
pub extern "C" fn baseline_throw_tdz(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let err = vm.throw_reference_error("Cannot access variable before initialization");
    vm.sync_jit_ptrs();
    fail(vm, err)
}

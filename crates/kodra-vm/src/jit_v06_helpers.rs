//! v0.6 C-ABI helpers for Tier-1 Baseline JIT (`kodra-baseline`) and full-opcode Tier-2 JIT (`kodra-jit`).
//!
//! Every helper follows the Kodra JIT ABI convention: returns `Value::bits()` on success, or
//! `JIT_EXCEPTION_BITS` after storing the thrown `Value` into `vm.pending_exception_bits` and
//! syncing JIT pointers via `vm.sync_jit_ptrs()`.

use crate::heap::ObjKind;
use crate::value::{Value, JIT_EXCEPTION_BITS};
use crate::vm::Vm;
use kodra_ast::Atom;

#[inline]
fn fail_v06(vm: &mut Vm, err: Value) -> u64 {
    vm.pending_exception_bits = err.bits();
    JIT_EXCEPTION_BITS
}

/// Promote a hot Tier-1 baseline chunk to Tier-2 optimizing JIT.
/// Updates `vm.jit_entries[chunk_idx]` in place and returns the new function pointer (or 0).
#[cold]
pub extern "C" fn jit_promote_chunk(vm: *mut Vm, chunk_idx: u32) -> usize {
    let vm = unsafe { &mut *vm };
    match vm.promote_chunk_to_opt(chunk_idx as usize) {
        Some(f) => f as usize,
        None => 0,
    }
}

/// Promote a hot Tier-1 baseline chunk at loop backedge `target_pc` AND immediately transfer
/// execution mid-loop into the newly compiled Tier-2 OSR entry (`JitOsrFn`) when supported!
///
/// Returns `Value::EMPTY.bits()` if OSR transfer was not taken (caller resumes Tier-1 normally),
/// or the completed function result / `JIT_EXCEPTION_BITS` / `JIT_GC_SAFEPOINT_BITS` to return
/// directly out of the Tier-1 frame epilogue.
#[cold]
pub extern "C" fn jit_promote_chunk_osr(
    vm: *mut Vm,
    chunk_idx: u32,
    target_pc: u32,
    this_val: u64,
    regs_ptr: *const u64,
    max_regs: u32,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let cidx = chunk_idx as usize;
    let _ = vm_ref.promote_chunk_to_opt(cidx);
    if vm_ref.jit_tiers.get(cidx).copied() != Some(crate::vm::JIT_TIER_OPT) {
        return Value::EMPTY.bits();
    }
    let Some((_, osr_fn)) = vm_ref.jit_osr_entries.get(cidx).copied().flatten() else {
        return Value::EMPTY.bits();
    };
    let mr = max_regs as usize;
    if mr <= 128 {
        let mut buf = [Value::UNDEFINED.bits(); 129];
        if mr > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(regs_ptr, buf.as_mut_ptr(), mr);
            }
        }
        buf[mr] = this_val;
        osr_fn(vm, buf.as_mut_ptr(), target_pc)
    } else {
        let mut buf = vec![Value::UNDEFINED.bits(); mr + 1];
        unsafe {
            std::ptr::copy_nonoverlapping(regs_ptr, buf.as_mut_ptr(), mr);
        }
        buf[mr] = this_val;
        osr_fn(vm, buf.as_mut_ptr(), target_pc)
    }
}

/// Record polymorphic call-site target feedback from JIT slow paths for Tier-2 cross-function inlining.
#[cold]
pub extern "C" fn jit_record_call_feedback(
    vm: *mut Vm,
    caller_chunk: u32,
    pc: u32,
    callee_chunk: u32,
    recv_shape: u32,
) {
    let vm = unsafe { &mut *vm };
    vm.record_call_feedback(caller_chunk as usize, pc, callee_chunk, recv_shape);
}

/// Returns `1` iff the VM sandbox has recorded an uncatchable termination (`timeout`, `fuel`, `oom`, etc.).
#[inline]
pub extern "C" fn jit_is_sandbox_terminated(vm: *const Vm) -> u32 {
    let vm = unsafe { &*vm };
    u32::from(vm.sandbox.termination.is_some())
}

/// `Op::Throw`: record thrown value in `vm.pending_exception_bits` and return `JIT_EXCEPTION_BITS`.
pub extern "C" fn jit_throw(vm: *mut Vm, err_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let err_val = Value::from_bits(err_bits);
    fail_v06(vm, err_val)
}

/// `Op::TypeofGlobal`: `typeof globalName` without throwing `ReferenceError` on undeclared globals.
pub extern "C" fn jit_typeof_global(vm: *mut Vm, atom: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    let a = Atom(atom);
    let v = if let Some(v) = vm.get_global(a) {
        v
    } else {
        match vm.get_global_obj_fallback(a) {
            Ok(opt) => opt.unwrap_or(Value::UNDEFINED),
            Err(e) => {
                vm.sync_jit_ptrs();
                return fail_v06(vm, e);
            }
        }
    };
    let out = vm.js_typeof(v);
    vm.sync_jit_ptrs();
    out.bits()
}

/// `Op::Pow`: `a ** b` (handles numbers, BigInt, and coercive `ToNumeric`).
pub extern "C" fn jit_pow(vm: *mut Vm, a_bits: u64, b_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a_bits);
    let bv = Value::from_bits(b_bits);
    if av.is_number() && bv.is_number() {
        return Value::from_f64(av.as_number().unwrap().powf(bv.as_number().unwrap())).bits();
    }
    let res = if av.is_bigint() || bv.is_bigint() {
        crate::bigint::bigint_pow(vm, av, bv)
    } else {
        vm.try_to_number(av)
            .and_then(|a| vm.try_to_number(bv).map(|b| Value::from_f64(a.powf(b))))
    };
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::In`: `key in obj`.
pub extern "C" fn jit_in(vm: *mut Vm, key_bits: u64, obj_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.exec_in_op(Value::from_bits(key_bits), Value::from_bits(obj_bits));
    vm.sync_jit_ptrs();
    match res {
        Ok(b) => Value::from_bool(b).bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::Instanceof`: `lhs instanceof rhs`.
pub extern "C" fn jit_instanceof(vm: *mut Vm, lhs_bits: u64, rhs_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.eval_instanceof(Value::from_bits(lhs_bits), Value::from_bits(rhs_bits));
    vm.sync_jit_ptrs();
    match res {
        Ok(b) => Value::from_bool(b).bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::ArrayPush`: push `val` onto array literal `arr` (used during `[a, ...b, c]` construction).
pub extern "C" fn jit_array_push(vm: *mut Vm, arr_bits: u64, val_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let arr_val = Value::from_bits(arr_bits);
    let val = Value::from_bits(val_bits);
    if let Some(oid) = arr_val.as_obj_id() {
        let extra = vm.heap.ensure_owned_array_id_with_cap(oid, 4) as usize;
        let prev_cap = vm.heap.arrays[extra].capacity();
        vm.heap.arrays[extra].push(val);
        let new_cap = vm.heap.arrays[extra].capacity();
        if new_cap != prev_cap && vm.heap.max_heap_bytes != 0 {
            vm.heap.charge_bytes(
                (new_cap - prev_cap).saturating_mul(std::mem::size_of::<Value>()),
            );
        }
        vm.heap.sync_array_header(extra);
        vm.array_headers_ptr = vm.heap.array_headers.as_ptr();
    }
    Value::UNDEFINED.bits()
}

/// `Op::ArraySpread`: append iterable `src` onto array `arr`.
pub extern "C" fn jit_array_spread(vm: *mut Vm, arr_bits: u64, src_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let arr_val = Value::from_bits(arr_bits);
    let src = Value::from_bits(src_bits);
    let res = vm.collect_strict_iterable(src);
    match res {
        Ok(items) => {
            if !items.is_empty() {
                if let Some(oid) = arr_val.as_obj_id() {
                    let extra = vm.heap.ensure_owned_array_id_with_cap(oid, items.len()) as usize;
                    vm.heap.arrays[extra].extend(items);
                    vm.heap.sync_array_header(extra);
                }
            }
            vm.sync_jit_ptrs();
            Value::UNDEFINED.bits()
        }
        Err(e) => {
            vm.sync_jit_ptrs();
            fail_v06(vm, e)
        }
    }
}

/// `Op::ObjectSpread`: copy own enumerable properties of `src` onto `dst`.
pub extern "C" fn jit_object_spread(vm: *mut Vm, dst_bits: u64, src_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.exec_object_spread(Value::from_bits(dst_bits), Value::from_bits(src_bits));
    vm.sync_jit_ptrs();
    match res {
        Ok(()) => Value::UNDEFINED.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::DeleteProp`: `delete obj.prop` respecting strict mode.
pub extern "C" fn jit_delete_prop(
    vm: *mut Vm,
    obj_bits: u64,
    chunk_idx: u32,
    ic_idx: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let (atom, is_strict) = {
        let ch = &vm.program.chunks[chunk_idx as usize];
        (ch.prop_ics[ic_idx as usize].atom, ch.is_strict)
    };
    let res = vm.exec_delete_prop(Value::from_bits(obj_bits), atom);
    vm.sync_jit_ptrs();
    match res {
        Ok(ok) => {
            if !ok && is_strict {
                let name = vm.interner.resolve(atom).to_owned();
                let err = vm.throw_type_error(format!("Cannot delete property '{name}' of object"));
                vm.sync_jit_ptrs();
                return fail_v06(vm, err);
            }
            Value::from_bool(ok).bits()
        }
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::DeleteElem`: `delete obj[key]` respecting strict mode.
pub extern "C" fn jit_delete_elem(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    is_strict: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.exec_delete_elem(Value::from_bits(obj_bits), Value::from_bits(key_bits));
    vm.sync_jit_ptrs();
    match res {
        Ok(ok) => {
            if !ok && is_strict != 0 {
                let err = vm.throw_type_error("Cannot delete property of object");
                vm.sync_jit_ptrs();
                return fail_v06(vm, err);
            }
            Value::from_bool(ok).bits()
        }
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::CallSpread`: `callee.apply(recv, args_arr)`.
pub extern "C" fn jit_call_spread(
    vm: *mut Vm,
    callee_bits: u64,
    recv_bits: u64,
    args_bits: u64,
    is_method: u32,
    site: u64,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let chunk_idx = (site >> 32) as usize;
    let op_pc = (site as u32) as usize;
    let recv = if is_method != 0 {
        Value::from_bits(recv_bits)
    } else {
        Value::UNDEFINED
    };
    let res = vm.exec_call_spread(
        chunk_idx,
        op_pc,
        Value::from_bits(callee_bits),
        recv,
        Value::from_bits(args_bits),
        is_method != 0,
    );
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::ConstructSpread`: `new callee(...args_arr)` (or `super(...args_arr)` when `flags == 1`).
pub extern "C" fn jit_construct_spread(
    vm: *mut Vm,
    callee_bits: u64,
    args_bits: u64,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let callee = Value::from_bits(callee_bits);
    let args_val = Value::from_bits(args_bits);
    let res = if flags == 1 {
        let nt = if !vm.pending_super_new_target.is_undefined() {
            let v = vm.pending_super_new_target;
            vm.pending_super_new_target = Value::UNDEFINED;
            v
        } else {
            vm.current_new_target
        };
        vm.exec_construct_spread_with_nt(callee, args_val, nt)
    } else {
        vm.exec_construct_spread(callee, args_val)
    };
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::ForInKeys`: enumerate keys for `for (const k in obj)`.
pub extern "C" fn jit_for_in_keys(vm: *mut Vm, obj_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.exec_for_in_keys(Value::from_bits(obj_bits));
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::RequireObjectCoercible`: throws `TypeError` if `val` is `null` or `undefined`.
pub extern "C" fn jit_require_object_coercible(vm: *mut Vm, val_bits: u64) -> u64 {
    let val = Value::from_bits(val_bits);
    if !val.is_nullish() {
        return Value::UNDEFINED.bits();
    }
    let vm = unsafe { &mut *vm };
    let err = vm.throw_type_error("Cannot destructure property of 'undefined' or 'null'");
    vm.sync_jit_ptrs();
    fail_v06(vm, err)
}

/// `Op::CreateClass`: build class constructor & prototype chain.
pub extern "C" fn jit_create_class(
    vm: *mut Vm,
    ctor_bits: u64,
    super_bits: u64,
    has_super: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let super_val = if has_super != 0 {
        Some(Value::from_bits(super_bits))
    } else {
        None
    };
    let res = vm.exec_create_class(Value::from_bits(ctor_bits), super_val);
    vm.sync_jit_ptrs();
    match res {
        Ok(v) => v.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// `Op::DefineMethod`: install method/getter/setter on class or prototype.
pub extern "C" fn jit_define_method(
    vm: *mut Vm,
    target_bits: u64,
    func_bits: u64,
    chunk_idx: u32,
    ic_idx: u32,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let atom = vm.program.chunks[chunk_idx as usize].prop_ics[ic_idx as usize].atom;
    if let Some(oid) = Value::from_bits(target_bits).as_obj_id() {
        let res = vm.define_method_on_obj(oid, atom, None, Value::from_bits(func_bits), flags as u8);
        vm.sync_jit_ptrs();
        return match res {
            Ok(()) => Value::UNDEFINED.bits(),
            Err(e) => fail_v06(vm, e),
        };
    }
    Value::UNDEFINED.bits()
}

/// `Op::DefineComputedProp`: define computed data property or method on object/class.
pub extern "C" fn jit_define_computed_prop(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
    flags: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let obj = Value::from_bits(obj_bits);
    let key = Value::from_bits(key_bits);
    let val = Value::from_bits(val_bits);
    let res = if flags == 0 {
        vm.define_elem(obj, key, val)
    } else {
        vm.define_computed_method(obj, key, val, flags as u8)
    };
    vm.sync_jit_ptrs();
    match res {
        Ok(()) => Value::UNDEFINED.bits(),
        Err(e) => fail_v06(vm, e),
    }
}

/// Build rest-parameter JS array from `args_ptr[fixed_params..argc]` (used by JIT prologue when `has_rest_param`).
pub extern "C" fn jit_pack_rest_args(
    vm: *mut Vm,
    args_ptr: *const u64,
    argc: u32,
    fixed_params: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let start = fixed_params as usize;
    let total = argc as usize;
    let elems = if total > start {
        unsafe { std::slice::from_raw_parts(args_ptr.add(start) as *const Value, total - start) }
            .to_vec()
    } else {
        Vec::new()
    };
    let id = vm.heap.alloc_array(elems);
    vm.sync_jit_ptrs();
    Value::from_obj_id(id).bits()
}

/// Read `vm.pending_exception_bits` and clear it (used by JIT `try/catch` landing pads).
#[inline]
pub extern "C" fn jit_take_pending_exception(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let bits = vm.pending_exception_bits;
    vm.pending_exception_bits = 0;
    let _ = ObjKind::Error; // keep import used cleanly if needed
    bits
}

/// Universal cold deoptimization resume entry point for Tier-3 (`kodra-turbo`).
/// Resumes `chunk_idx` in the interpreter at `resume_pc` with reconstructed bytecode registers
/// `regs_ptr[0..num_regs]` and `this_bits`, returning the final JS value or `JIT_EXCEPTION_BITS`.
#[cold]
#[inline(never)]
pub extern "C" fn jit_deopt_resume(
    vm: *mut Vm,
    chunk_idx: u32,
    resume_pc: u32,
    regs_ptr: *const u64,
    num_regs: u32,
    this_bits: u64,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let slice = if num_regs == 0 || regs_ptr.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regs_ptr, num_regs as usize) }
    };
    vm.resume_from_jit_deopt(chunk_idx as usize, resume_pc as usize, slice, this_bits)
}

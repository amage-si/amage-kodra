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

/// `Op::TypeofGlobal`: `typeof globalName` without throwing `ReferenceError` on undeclared globals
/// (still throws `ReferenceError` when accessing a top-level lexical `let`/`const`/`class` in TDZ!).
pub extern "C" fn jit_typeof_global(vm: *mut Vm, atom: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    let a = Atom(atom);
    let v = if let Some(v) = vm.get_global(a) {
        v
    } else if vm.global_lex_flags.get(&a).is_some_and(|&f| (f & 4) != 0) {
        let name = vm.interner.resolve(a).to_owned();
        let err = vm.throw_reference_error(format!("Cannot access '{name}' before initialization"));
        vm.sync_jit_ptrs();
        return fail_v06(vm, err);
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

/// ECMA-262 §6.1.6.1.3 `Number::exponentiate(base, exponent)`.
/// Rust's `f64::powf` returns `1.0` for `(±1.0).powf(±Inf)` and `1.0.powf(NaN)`,
/// whereas JS mandates `NaN` in all three cases.
#[inline(always)]
pub fn js_pow(a: f64, b: f64) -> f64 {
    if b.is_nan() {
        f64::NAN
    } else if b == 0.0 {
        1.0
    } else if a.abs() == 1.0 && b.is_infinite() {
        f64::NAN
    } else {
        a.powf(b)
    }
}

/// `Op::Pow`: `a ** b` (handles numbers, BigInt, and coercive `ToNumeric`).
pub extern "C" fn jit_pow(vm: *mut Vm, a_bits: u64, b_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let av = Value::from_bits(a_bits);
    let bv = Value::from_bits(b_bits);
    if av.is_number() && bv.is_number() {
        return Value::from_f64(js_pow(av.as_number().unwrap(), bv.as_number().unwrap())).bits();
    }
    let res = if av.is_bigint() || bv.is_bigint() {
        crate::bigint::bigint_pow(vm, av, bv)
    } else {
        vm.try_to_number(av)
            .and_then(|a| vm.try_to_number(bv).map(|b| Value::from_f64(js_pow(a, b))))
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

/// `Op::In` (`flags == 1`): ECMA-262 §14.7.5.9 `for..in` key-still-exists check.
pub extern "C" fn jit_for_in_key_alive(vm: *mut Vm, key_bits: u64, obj_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let res = vm.exec_for_in_key_alive(Value::from_bits(key_bits), Value::from_bits(obj_bits));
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
///
/// Fast-paths clean ASCII/UTF-8 strings, clean dense `Array`, `Set`, `Map`, and collection
/// iterators directly into `vm.heap.arrays[dst_extra]` with ZERO temporary `Vec` or iterator
/// object allocations, falling back to full `collect_strict_iterable` on any custom/sparse/holey case.
pub extern "C" fn jit_array_spread(vm: *mut Vm, arr_bits: u64, src_bits: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    let arr_val = Value::from_bits(arr_bits);
    let src = Value::from_bits(src_bits);

    if let Some(arr_oid) = arr_val.as_obj_id() {
        let sym_iter_atom = vm.sym_iter_atom.or_else(|| {
            vm.well_known_symbol_id("iterator")
                .map(|id| vm.symbol_key_atom(id))
        });

        // Fast path 1: `[...str]` (ASCII fills `ascii_char_sids` directly — zero `StringIterator`!)
        if let Some(sid) = src.as_str_id() {
            if !vm.proto_iter_overridden(vm.heap.string_proto, vm.orig_string_iter, sym_iter_atom)
            {
                let (len, is_ascii) = {
                    let js = unsafe { vm.heap.strings.get_unchecked(sid as usize) };
                    (js.len(), js.is_ascii_fast())
                };
                if len > 0 {
                    if is_ascii {
                        let dst_extra =
                            vm.heap.ensure_owned_array_id_with_cap(arr_oid, len) as usize;
                        let heap = &mut vm.heap;
                        let bytes = unsafe { heap.strings.get_unchecked(sid as usize) }.as_bytes();
                        let ascii_sids = &heap.ascii_char_sids;
                        let dst = &mut heap.arrays[dst_extra];
                        dst.reserve(len);
                        for &b in bytes {
                            dst.push(Value::from_str_id(unsafe {
                                *ascii_sids.get_unchecked(b as usize)
                            }));
                        }
                        heap.sync_array_header(dst_extra);
                        vm.array_headers_ptr = vm.heap.array_headers.as_ptr();
                    } else {
                        let s_owned = vm.heap.str_ref(sid).to_owned();
                        let dst_extra = vm
                            .heap
                            .ensure_owned_array_id_with_cap(arr_oid, s_owned.len().min(64))
                            as usize;
                        if kodra_ast::wtf16::has_sentinel(s_owned.as_bytes()) {
                            let mut pos = 0usize;
                            while let Some((piece, next)) =
                                kodra_ast::wtf16::next_code_point_slice(&s_owned, pos)
                            {
                                let pb = piece.as_bytes();
                                let csid = if pb.len() == 1 && pb[0] < 0x80 {
                                    vm.heap.ascii_char_sids[pb[0] as usize]
                                } else {
                                    vm.heap.alloc_str(piece)
                                };
                                vm.heap.arrays[dst_extra].push(Value::from_str_id(csid));
                                pos = next;
                            }
                        } else {
                            let mut buf = [0u8; 4];
                            for ch in s_owned.chars() {
                                let csid = if (ch as u32) < 0x80 {
                                    vm.heap.ascii_char_sids[ch as usize]
                                } else {
                                    vm.heap.alloc_str(ch.encode_utf8(&mut buf))
                                };
                                vm.heap.arrays[dst_extra].push(Value::from_str_id(csid));
                            }
                        }
                        vm.heap.sync_array_header(dst_extra);
                        vm.sync_jit_ptrs();
                    }
                }
                return Value::UNDEFINED.bits();
            }
        } else if let Some(oid) = src.as_obj_id() {
            let o = vm.heap.objects[oid as usize];
            let has_own_override = (o.slot_len > 0 || !vm.heap.accessors.is_empty())
                && sym_iter_atom.is_some_and(|sa| {
                    vm.heap.get_own_prop(oid, sa).is_some()
                        || (!vm.heap.accessors.is_empty()
                            && vm.heap.accessors.contains_key(&(oid, sa)))
                });
            if !has_own_override {
                // Fast path 2: clean collection iterator (`map.keys()`, `set.values()`, etc.)
                if (o.flags & crate::builtins::FLAG_IS_ITERATOR) != 0 {
                    let dst_extra = vm.heap.ensure_owned_array_id_with_cap(arr_oid, 0) as usize;
                    if crate::builtins::try_fast_drain_collection_iter_into(
                        vm,
                        oid,
                        sym_iter_atom,
                        dst_extra,
                    )
                    .is_some()
                    {
                        vm.sync_jit_ptrs();
                        return Value::UNDEFINED.bits();
                    }
                }
                let proto = vm.heap.get_proto(oid);
                match o.kind {
                    // Fast path 3: clean dense `Array` (zero temp `Vec`!)
                    ObjKind::Array
                        if proto == vm.heap.array_proto
                            && vm.array_iter_clean_epoch == vm.proto_epoch
                            && (vm.heap.array_sparse_lengths.is_empty()
                                || !vm.heap.array_sparse_lengths.contains_key(&o.extra)) =>
                    {
                        let src_extra = o.extra as usize;
                        if !vm.heap.arrays[src_extra].contains(&Value::EMPTY) {
                            let src_len = vm.heap.arrays[src_extra].len();
                            if src_len > 0 {
                                let dst_extra = vm
                                    .heap
                                    .ensure_owned_array_id_with_cap(arr_oid, src_len)
                                    as usize;
                                if src_extra != dst_extra {
                                    vm.heap.arrays[dst_extra].reserve(src_len);
                                    let src_ptr = vm.heap.arrays[src_extra].as_ptr();
                                    let dst = &mut vm.heap.arrays[dst_extra];
                                    let old_len = dst.len();
                                    // SAFETY: `src_extra != dst_extra`, capacity reserved, non-overlapping.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src_ptr,
                                            dst.as_mut_ptr().add(old_len),
                                            src_len,
                                        );
                                        dst.set_len(old_len + src_len);
                                    }
                                } else {
                                    let cloned = vm.heap.arrays[src_extra].clone();
                                    vm.heap.arrays[dst_extra].extend(cloned);
                                }
                                vm.heap.sync_array_header(dst_extra);
                                vm.array_headers_ptr = vm.heap.array_headers.as_ptr();
                            }
                            return Value::UNDEFINED.bits();
                        }
                    }
                    // Fast path 4: clean `Set` (zero temp `Vec`!)
                    ObjKind::Set
                        if proto == vm.heap.set_proto
                            && !vm.proto_iter_overridden(
                                vm.heap.set_proto,
                                vm.orig_set_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let sid = o.extra as usize;
                        let live = vm.heap.sets[sid].live_count;
                        if live > 0 {
                            let dst_extra =
                                vm.heap.ensure_owned_array_id_with_cap(arr_oid, live) as usize;
                            let heap = &mut vm.heap;
                            let items = &heap.sets[sid].items;
                            let dst = &mut heap.arrays[dst_extra];
                            dst.reserve(live);
                            for &v in items {
                                if v != Value::EMPTY {
                                    dst.push(v);
                                }
                            }
                            heap.sync_array_header(dst_extra);
                            vm.array_headers_ptr = vm.heap.array_headers.as_ptr();
                        }
                        return Value::UNDEFINED.bits();
                    }
                    // Fast path 5: clean `Map` (zero temp `Vec`!)
                    ObjKind::Map
                        if proto == vm.heap.map_proto
                            && !vm.proto_iter_overridden(
                                vm.heap.map_proto,
                                vm.orig_map_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let mid = o.extra as usize;
                        let live = vm.heap.maps[mid].live_count;
                        if live > 0 {
                            let dst_extra =
                                vm.heap.ensure_owned_array_id_with_cap(arr_oid, live) as usize;
                            let total_entries = vm.heap.maps[mid].entries.len();
                            vm.heap.arrays[dst_extra].reserve(live);
                            for i in 0..total_entries {
                                let (k, v) = vm.heap.maps[mid].entries[i];
                                if k != Value::EMPTY {
                                    let pair_oid = vm.heap.alloc_array_from_slice(&[k, v]);
                                    vm.heap.arrays[dst_extra].push(Value::from_obj_id(pair_oid));
                                }
                            }
                            vm.heap.sync_array_header(dst_extra);
                            vm.sync_jit_ptrs();
                        }
                        return Value::UNDEFINED.bits();
                    }
                    _ => {}
                }
            }
        }
    }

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
        (ch.prop_ic_atom(ic_idx as usize), ch.is_strict)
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

/// Unwind-safe variant of `jit_call_spread` used by `baseline` and `loop_compiler` call sites
/// that handle a `JIT_GC_SAFEPOINT_BITS` return by spilling their frame down to `jit_depth == 0`.
pub extern "C" fn jit_call_spread_unwindable(
    vm: *mut Vm,
    callee_bits: u64,
    recv_bits: u64,
    args_bits: u64,
    is_method: u32,
    site: u64,
) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    let callee_v = Value::from_bits(callee_bits);
    if vm_ref.heap.max_heap_bytes != 0
        && vm_ref.can_unwind_nested_for_gc()
        && callee_v.as_obj_id().is_some_and(|oid| {
            vm_ref.heap.objects[oid as usize].kind == crate::heap::ObjKind::Proxy
        })
    {
        vm_ref.gc_unwind_reexec_pc = true;
        vm_ref.gc_unwinding = true;
        vm_ref.pending_exception_bits = 0;
        return crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS;
    }
    let inc_safe = vm_ref.is_unwind_safe_callee(callee_v);
    if inc_safe {
        vm_ref.gc_unwind_safe_depth = vm_ref.gc_unwind_safe_depth.wrapping_add(1);
    }
    let ret = jit_call_spread(vm, callee_bits, recv_bits, args_bits, is_method, site);
    if inc_safe {
        vm_ref.gc_unwind_safe_depth = vm_ref.gc_unwind_safe_depth.wrapping_sub(1);
        if vm_ref.gc_unwinding {
            vm_ref.pending_exception_bits = 0;
            return crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS;
        }
    }
    ret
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
    let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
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

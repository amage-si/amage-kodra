    // ========================================================================
    // Self-Contained C-ABI Cold / IC-Fill Runtime Helpers
    // ========================================================================

    #[inline(always)]
    fn fail(vm: &mut Vm, err: Value) -> u64 {
        vm.pending_exception_bits = err.bits();
        JIT_EXCEPTION_BITS
    }

    #[inline]
    fn resolve_proto_slot_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u16)> {
        let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let pobj = vm_ref.heap.objects.get(cur as usize)?;
            if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return None;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return None;
            }
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return None;
            }
            if let Some(slot) = vm_ref.heap.shapes.get(pobj.shape).lookup(atom) {
                return Some((cur, slot));
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        None
    }

    #[inline]
    fn resolve_str_proto_clean(vm_ref: &Vm, atom: Atom) -> bool {
        let mut cur = vm_ref.heap.string_proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(pobj) = vm_ref.heap.objects.get(cur as usize) else {
                return false;
            };
            if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return false;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return false;
            }
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return false;
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return true;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        false
    }

    #[inline]
    fn proto_chain_clean_for_transition(vm_ref: &Vm, shape_id: u32, atom: Atom) -> bool {
        let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(pobj) = vm_ref.heap.objects.get(cur as usize) else {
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
            if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(cur, atom))
            {
                return false;
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return false;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        depth < 64
    }

    #[inline]
    fn resolve_proto_getter_clean(vm_ref: &Vm, shape_id: u32, atom: Atom) -> Option<(u32, u32)> {
        if vm_ref.heap.accessors.is_empty() {
            return None;
        }
        let mut cur = vm_ref.heap.shapes.get(shape_id).proto;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            let pobj = vm_ref.heap.objects.get(cur as usize)?;
            if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return None;
            }
            if (pobj.flags & FLAG_IS_PROTO) == 0 {
                return None;
            }
            if let Some(acc) = vm_ref.heap.accessors.get(&(cur, atom)) {
                let gval = acc.getter?;
                let goid = gval.as_obj_id()?;
                let gobj = vm_ref.heap.objects.get(goid as usize)?;
                if gobj.kind != ObjKind::Closure {
                    return None;
                }
                let gchunk = vm_ref.heap.closures.get(gobj.extra as usize)?.chunk_idx;
                let tch = vm_ref.program.chunks.get(gchunk as usize)?;
                if tch.is_class_ctor || tch.is_async || tch.is_generator || gchunk >= 0x3FFF_FFFF {
                    return None;
                }
                return Some((goid, gchunk));
            }
            if vm_ref.heap.shapes.get(pobj.shape).lookup(atom).is_some() {
                return None;
            }
            cur = vm_ref.heap.shapes.get(pobj.shape).proto;
            depth += 1;
        }
        None
    }

    extern "C" fn loop_get_prop_fill_ic(
        vm: *mut Vm,
        obj: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopPropIcCell,
    ) -> u64 {
        let res = jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let val = Value::from_bits(obj);
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
        let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
        let cell = unsafe { &mut *cell_ptr };

        if val.is_str() {
            if atom != atoms::LENGTH && resolve_str_proto_clean(vm_ref, atom) {
                cell.str_val = res;
                cell.str_epoch = vm_ref.ic_valid_epoch;
            }
            return res;
        }

        if let Some(oid) = val.as_obj_id() {
            let hdr = vm_ref.heap.objects[oid as usize];
            if (hdr.kind as u8) < (ObjKind::Proxy as u8)
                && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
            {
                if !vm_ref.heap.accessors.is_empty()
                    && vm_ref.heap.accessors.contains_key(&(oid, atom))
                {
                    return res;
                }
                if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                    if !is_special || hdr.kind == ObjKind::Plain {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            16u32 + (slot as u32) * 8
                        } else {
                            0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell.insert_mru(hdr.shape, enc, u32::MAX, 0);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                    }
                } else if !is_special {
                    if let Some((proto_oid, slot)) =
                        resolve_proto_slot_clean(vm_ref, hdr.shape, atom)
                    {
                        let enc = 0x4000_0000 | (slot as u32);
                        let epoch = vm_ref.ic_valid_epoch;
                        cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                    } else if let Some((getter_oid, getter_chunk)) =
                        resolve_proto_getter_clean(vm_ref, hdr.shape, atom)
                    {
                        let enc = 0xC000_0000 | getter_chunk;
                        let epoch = vm_ref.ic_valid_epoch;
                        cell.insert_mru(hdr.shape, enc, getter_oid, epoch);
                    } else if res == Value::UNDEFINED.bits()
                        && !vm_ref.interner.resolve(atom).starts_with("__kodra_priv_")
                        && vm_ref.proto_chain_is_clean_missing(oid, atom)
                    {
                        let epoch = vm_ref.ic_valid_epoch;
                        cell.insert_mru(hdr.shape, 0x4000_0000, PROP_STUB_MISSING, epoch);
                        if vm_ref.missing_stub_enabled {
                            vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
                        }
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_set_prop_fill_ic(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
    ) -> u64 {
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj).as_obj_id().and_then(|oid| {
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                    .then_some((oid, hdr.shape))
            })
        };
        let res = jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let Some((oid, old_shape)) = pre_info else {
            return res;
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0 {
            return res;
        }
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ics[ic_idx as usize].atom;
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        if hdr.shape == old_shape {
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                cell.insert_mru(old_shape, old_shape, enc, 0);
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if (slot as usize) < INLINE_SLOTS
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                        cell.insert_mru(old_shape, hdr.shape, enc, vm_ref.proto_epoch);
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_array_is_array_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_array_is_array_fast(vm, arg0)
    }

    extern "C" fn loop_object_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_object_keys_fast(vm, arg0)
    }

    extern "C" fn loop_object_entries_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_object_entries_fast(vm, arg0)
    }

    extern "C" fn loop_reflect_own_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_reflect_own_keys_fast(vm, arg0)
    }

    extern "C" fn loop_str_substring_method(
        vm: *mut Vm,
        str_bits: u64,
        start_bits: u64,
        end_bits: u64,
    ) -> u64 {
        let empty = Value::EMPTY.bits();
        let undef = Value::UNDEFINED.bits();
        let s = if start_bits == empty { undef } else { start_bits };
        let e = if end_bits == empty { undef } else { end_bits };
        jit_str_substring_fast(vm, str_bits, s, e)
    }

    extern "C" fn loop_str_substr_method(
        vm: *mut Vm,
        str_bits: u64,
        start_bits: u64,
        len_bits: u64,
    ) -> u64 {
        let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let vm_ref = unsafe { &mut *vm };
        let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
        if !js.is_ascii_fast() {
            return Value::EMPTY.bits();
        }
        let len = js.len();
        let sv = Value::from_bits(start_bits);
        let start = if sv.is_undefined() || sv == Value::EMPTY {
            0usize
        } else if sv.is_int() {
            let i = sv.as_int_unchecked();
            if i < 0 {
                (len as isize + i as isize).max(0) as usize
            } else {
                (i as usize).min(len)
            }
        } else {
            return Value::EMPTY.bits();
        };
        let max_len = len - start;
        let lv = Value::from_bits(len_bits);
        let count = if lv.is_undefined() || lv == Value::EMPTY {
            max_len
        } else if lv.is_int() {
            let i = lv.as_int_unchecked();
            if i <= 0 {
                0usize
            } else {
                (i as usize).min(max_len)
            }
        } else {
            return Value::EMPTY.bits();
        };
        if count == 0 {
            return Value::from_str_id(0).bits();
        }
        if start == 0 && count == len {
            return str_bits;
        }
        if count == 1 {
            let b = unsafe {
                *vm_ref
                    .heap
                    .strings
                    .get_unchecked(sid as usize)
                    .as_bytes()
                    .get_unchecked(start)
            };
            let csid = unsafe { *vm_ref.heap.ascii_char_sids.get_unchecked(b as usize) };
            return Value::from_str_id(csid).bits();
        }
        if (vm_ref.heap.max_heap_bytes != 0
            && (vm_ref.heap.oom_triggered
                || vm_ref.heap.allocated_bytes.saturating_mul(2) >= vm_ref.heap.max_heap_bytes))
            || (vm_ref.heap.max_string_bytes != 0 && count > vm_ref.heap.max_string_bytes)
        {
            return Value::EMPTY.bits();
        }
        let out_sid = if count <= STR_INTERN_MAX_LEN {
            let mut buf = [0u8; STR_INTERN_MAX_LEN];
            let src = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) }.as_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(start), buf.as_mut_ptr(), count);
            }
            let s = unsafe { std::str::from_utf8_unchecked(&buf[..count]) };
            vm_ref.heap.alloc_str(s)
        } else {
            vm_ref.heap.alloc_str_slice(sid, start, start + count)
        };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        vm_ref.poll_jit_gc_request();
        Value::from_str_id(out_sid).bits()
    }

    extern "C" fn loop_str_char_at_method(vm: *mut Vm, str_bits: u64, idx_bits: u64) -> u64 {
        let idx = if idx_bits == Value::EMPTY.bits() {
            Value::UNDEFINED.bits()
        } else {
            idx_bits
        };
        jit_str_char_at_fast(vm, str_bits, idx)
    }

    extern "C" fn loop_arr_join_method(vm: *mut Vm, arr_bits: u64, sep_bits: u64) -> u64 {
        let sep = if sep_bits == Value::EMPTY.bits() {
            Value::UNDEFINED.bits()
        } else {
            sep_bits
        };
        jit_arr_join_fast(vm, arr_bits, sep)
    }

    extern "C" fn loop_weak_map_get_method(vm: *mut Vm, wm_bits: u64, key_bits: u64) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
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

    extern "C" fn loop_weak_map_has_method(vm: *const Vm, wm_bits: u64, key_bits: u64) -> u64 {
        let vm_ref = unsafe { &*vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked(obj.extra as usize) };
        if wm.inline_key == key_bits {
            return Value::TRUE.bits();
        }
        if wm.entries.is_empty() {
            return Value::FALSE.bits();
        }
        Value::from_bool(wm.entries.contains_key(&key_bits)).bits()
    }

    extern "C" fn loop_weak_map_set_method(
        vm: *mut Vm,
        wm_bits: u64,
        key_bits: u64,
        val_bits: u64,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        if !Value::from_bits(key_bits).is_obj() {
            return Value::EMPTY.bits();
        }
        let val = Value::from_bits(val_bits);
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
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

    extern "C" fn loop_object_get_proto_fast(vm: *const Vm, target_bits: u64) -> u64 {
        let target = Value::from_bits(target_bits);
        if target.is_nullish() {
            return Value::EMPTY.bits();
        }
        let vm_ref = unsafe { &*vm };
        if let Some(oid) = target.as_obj_id() {
            let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
            if obj.kind == ObjKind::Proxy {
                return Value::EMPTY.bits();
            }
            let p = vm_ref.heap.get_proto(oid);
            return if p == INVALID_OBJ {
                Value::NULL.bits()
            } else {
                Value::from_obj_id(p).bits()
            };
        }
        if target.is_str() {
            Value::from_obj_id(vm_ref.heap.string_proto).bits()
        } else if target.is_number() {
            Value::from_obj_id(vm_ref.heap.number_proto).bits()
        } else if target.is_bool() {
            Value::from_obj_id(vm_ref.heap.boolean_proto).bits()
        } else if target.is_sym() {
            Value::from_obj_id(vm_ref.heap.symbol_proto).bits()
        } else if target.is_bigint() {
            Value::from_obj_id(vm_ref.heap.bigint_proto).bits()
        } else {
            Value::EMPTY.bits()
        }
    }

    extern "C" fn loop_object_get_proto_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_object_get_proto_fast(vm, arg0)
    }

    #[inline(always)]
    fn math_round_f64_ecma(x: f64) -> f64 {
        if !x.is_finite() || x == 0.0 || x.abs() >= 4503599627370496.0 {
            x
        } else if x < 0.0 && x >= -0.5 {
            -0.0
        } else if x > 0.0 && x < 0.5 {
            0.0
        } else if x > 0.0 {
            let f = x.floor();
            if x - f >= 0.5 { f + 1.0 } else { f }
        } else {
            let c = x.ceil();
            let res = if c - x > 0.5 { c - 1.0 } else { c };
            if res == 0.0 { -0.0 } else { res }
        }
    }

    extern "C" fn loop_math_floor_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.floor()).bits()
    }
    extern "C" fn loop_math_floor_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_floor_fn(vm, arg0)
    }

    extern "C" fn loop_math_ceil_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.ceil()).bits()
    }
    extern "C" fn loop_math_ceil_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_ceil_fn(vm, arg0)
    }

    extern "C" fn loop_math_trunc_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.trunc()).bits()
    }
    extern "C" fn loop_math_trunc_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_trunc_fn(vm, arg0)
    }

    extern "C" fn loop_math_round_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if v.is_int() {
            return arg0;
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(math_round_f64_ecma(f)).bits()
    }
    extern "C" fn loop_math_round_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_round_fn(vm, arg0)
    }

    extern "C" fn loop_math_abs_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let v = Value::from_bits(arg0);
        if let Some(i) = v.as_int() {
            return if i == i32::MIN {
                Value::from_f64(2147483648.0).bits()
            } else {
                Value::from_int(i.abs()).bits()
            };
        }
        let Some(f) = v.as_f64() else {
            return Value::EMPTY.bits();
        };
        Value::from_number(f.abs()).bits()
    }
    extern "C" fn loop_math_abs_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_abs_fn(vm, arg0)
    }

    extern "C" fn loop_math_sqrt_fn(_vm: *const Vm, arg0: u64) -> u64 {
        let Some(f) = Value::from_bits(arg0).as_number() else {
            return Value::EMPTY.bits();
        };
        Value::from_f64(f.sqrt()).bits()
    }
    extern "C" fn loop_math_sqrt_method(vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        loop_math_sqrt_fn(vm, arg0)
    }

    extern "C" fn loop_math_imul_fn(_vm: *const Vm, arg0: u64, arg1: u64) -> u64 {
        let (Some(a), Some(b)) = (
            Value::from_bits(arg0).as_number(),
            Value::from_bits(arg1).as_number(),
        ) else {
            return Value::EMPTY.bits();
        };
        let ai = Value::to_i32_from_f64(a);
        let bi = Value::to_i32_from_f64(b);
        Value::from_int(ai.wrapping_mul(bi)).bits()
    }
    extern "C" fn loop_math_imul_method(vm: *const Vm, _this: u64, arg0: u64, arg1: u64) -> u64 {
        loop_math_imul_fn(vm, arg0, arg1)
    }

    #[cold]
    extern "C" fn loop_call_ic_resolve_native(
        vm: *const Vm,
        cell_ptr: *mut LoopCallIcCell,
        callee_bits: u64,
        packed_meta: u32,
    ) -> u32 {
        let cell = unsafe { &mut *cell_ptr };
        if cell.mega != 0 {
            return 0;
        }
        let Some(oid) = Value::from_bits(callee_bits).as_obj_id() else {
            return 0;
        };
        let vm_ref = unsafe { &*vm };
        let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if hdr.kind != ObjKind::NativeFn {
            return 0;
        }
        let is_method = (packed_meta >> 8) != 0;
        let argc = (packed_meta & 0xFF) as u8;
        let callee_val = Value::from_obj_id(oid);
        let native_name = vm_ref
            .heap
            .native_fns
            .get(hdr.extra as usize)
            .map(|nf| nf.name);
        let is_str_proto_fn = |name: &str| -> bool {
            let Some(na) = native_name else { return false };
            vm_ref.interner.resolve(na) == name
                && vm_ref.heap.string_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.string_proto, na) == Some(callee_val)
        };
        let is_wm_proto_fn = |atom: Atom| -> bool {
            native_name == Some(atom)
                && vm_ref.heap.weak_map_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.weak_map_proto, atom) == Some(callee_val)
        };
        let is_obj_get_proto = || -> bool {
            native_name == Some(atoms::GET_PROTOTYPE_OF)
                && vm_ref
                    .get_global(atoms::OBJECT)
                    .and_then(Value::as_obj_id)
                    .and_then(|o| vm_ref.heap.get_own_prop(o, atoms::GET_PROTOTYPE_OF))
                    == Some(callee_val)
        };
        let is_arr_join = || -> bool {
            let Some(na) = native_name else { return false };
            vm_ref.interner.resolve(na) == "join"
                && vm_ref.heap.array_proto != INVALID_OBJ
                && vm_ref.heap.get_own_prop(vm_ref.heap.array_proto, na) == Some(callee_val)
        };
        let is_math_fn = |atom: Atom| -> bool {
            native_name == Some(atom)
                && vm_ref
                    .get_global(atoms::MATH)
                    .and_then(Value::as_obj_id)
                    .and_then(|o| vm_ref.heap.get_own_prop(o, atom))
                    == Some(callee_val)
        };
        let mut extra_flag: u32 = 0;
        let hit: Option<usize> = if is_method {
            match argc {
                0 => {
                    if oid == vm_ref.orig_array_pop_oid {
                        Some(jit_array_pop_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_str_proto_fn("trim") {
                        Some(jit_str_trim_fast as *const () as usize)
                    } else if is_str_proto_fn("toLowerCase") {
                        Some(jit_str_to_lower_fast as *const () as usize)
                    } else if is_str_proto_fn("charAt") {
                        Some(loop_str_char_at_method as *const () as usize)
                    } else if is_arr_join() {
                        Some(loop_arr_join_method as *const () as usize)
                    } else {
                        None
                    }
                }
                1 => {
                    if oid == vm_ref.orig_array_push_oid {
                        Some(jit_array_push1_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_test_oid {
                        Some(jit_regexp_test_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_exec_oid {
                        Some(jit_regexp_exec_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_map_get_oid {
                        Some(jit_map_get_fast as *const () as usize)
                    } else if oid == vm_ref.orig_map_has_oid {
                        Some(jit_map_has_fast as *const () as usize)
                    } else if oid == vm_ref.orig_set_has_oid {
                        Some(jit_set_has_fast as *const () as usize)
                    } else if oid == vm_ref.orig_set_add_oid {
                        Some(jit_set_add_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else if oid == vm_ref.orig_array_is_array_oid {
                        Some(loop_array_is_array_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_keys_oid {
                        Some(loop_object_keys_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_entries_oid {
                        Some(loop_object_entries_method as *const () as usize)
                    } else if oid == vm_ref.orig_reflect_own_keys_oid {
                        Some(loop_reflect_own_keys_method as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if is_math_fn(atoms::FLOOR) {
                        extra_flag = MATH_TAG_FLOOR;
                        Some(loop_math_floor_method as *const () as usize)
                    } else if is_math_fn(atoms::CEIL) {
                        extra_flag = MATH_TAG_CEIL;
                        Some(loop_math_ceil_method as *const () as usize)
                    } else if is_math_fn(atoms::TRUNC) {
                        extra_flag = MATH_TAG_TRUNC;
                        Some(loop_math_trunc_method as *const () as usize)
                    } else if is_math_fn(atoms::ROUND) {
                        extra_flag = MATH_TAG_ROUND;
                        Some(loop_math_round_method as *const () as usize)
                    } else if is_math_fn(atoms::ABS) {
                        extra_flag = MATH_TAG_ABS;
                        Some(loop_math_abs_method as *const () as usize)
                    } else if is_math_fn(atoms::SQRT) {
                        extra_flag = MATH_TAG_SQRT;
                        Some(loop_math_sqrt_method as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_str_proto_fn("charAt") {
                        Some(loop_str_char_at_method as *const () as usize)
                    } else if is_str_proto_fn("endsWith") {
                        Some(jit_str_ends_with_fast as *const () as usize)
                    } else if is_wm_proto_fn(atoms::GET) {
                        Some(loop_weak_map_get_method as *const () as usize)
                    } else if is_wm_proto_fn(atoms::HAS) {
                        Some(loop_weak_map_has_method as *const () as usize)
                    } else if is_obj_get_proto() {
                        Some(loop_object_get_proto_method as *const () as usize)
                    } else if is_arr_join() {
                        Some(loop_arr_join_method as *const () as usize)
                    } else {
                        None
                    }
                }
                2 => {
                    if oid == vm_ref.orig_map_set_oid {
                        Some(jit_map_set_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint32_oid {
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        Some(jit_dv_set_float64_fast as *const () as usize)
                    } else if is_math_fn(atoms::IMUL) {
                        extra_flag = MATH_TAG_IMUL;
                        Some(loop_math_imul_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else if is_str_proto_fn("substring") {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if is_str_proto_fn("substr") {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if is_wm_proto_fn(atoms::SET_FN) {
                        Some(loop_weak_map_set_method as *const () as usize)
                    } else {
                        None
                    }
                }
                3 => {
                    if oid == vm_ref.orig_dv_set_uint32_oid {
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        Some(jit_dv_set_float64_fast as *const () as usize)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else if argc == 1 {
            if oid == vm_ref.orig_array_is_array_oid {
                Some(jit_array_is_array_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_keys_oid {
                Some(jit_object_keys_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_entries_oid {
                Some(jit_object_entries_fast as *const () as usize)
            } else if oid == vm_ref.orig_reflect_own_keys_oid {
                Some(jit_reflect_own_keys_fast as *const () as usize)
            } else if is_math_fn(atoms::FLOOR) {
                extra_flag = MATH_TAG_FLOOR;
                Some(loop_math_floor_fn as *const () as usize)
            } else if is_math_fn(atoms::CEIL) {
                extra_flag = MATH_TAG_CEIL;
                Some(loop_math_ceil_fn as *const () as usize)
            } else if is_math_fn(atoms::TRUNC) {
                extra_flag = MATH_TAG_TRUNC;
                Some(loop_math_trunc_fn as *const () as usize)
            } else if is_math_fn(atoms::ROUND) {
                extra_flag = MATH_TAG_ROUND;
                Some(loop_math_round_fn as *const () as usize)
            } else if is_math_fn(atoms::ABS) {
                extra_flag = MATH_TAG_ABS;
                Some(loop_math_abs_fn as *const () as usize)
            } else if is_math_fn(atoms::SQRT) {
                extra_flag = MATH_TAG_SQRT;
                Some(loop_math_sqrt_fn as *const () as usize)
            } else if is_obj_get_proto() {
                Some(loop_object_get_proto_fast as *const () as usize)
            } else {
                None
            }
        } else if argc == 2 {
            if is_math_fn(atoms::IMUL) {
                extra_flag = MATH_TAG_IMUL;
                Some(loop_math_imul_fn as *const () as usize)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(fn_addr) = hit {
            cell.insert_mru(
                vm_ref.heap.total_gc_runs as u64,
                callee_bits,
                fn_addr as u64,
                u32::MAX,
                CALL_IC_FLAG_NATIVE | extra_flag,
            );
            return 1;
        }
        0
    }

    extern "C" fn loop_in_fill_ic(
        vm: *mut Vm,
        kv: u64,
        ov: u64,
        cell_ptr: *mut LoopInIcCell,
    ) -> u64 {
        let res = jit_v06_helpers::jit_in(vm, kv, ov);
        if res == JIT_EXCEPTION_BITS || cell_ptr.is_null() {
            return res;
        }
        if res != Value::TRUE.bits() && res != Value::FALSE.bits() {
            return res;
        }
        let kval = Value::from_bits(kv);
        if !kval.is_str() && !kval.is_int() && !kval.is_sym() {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(ov).as_obj_id() else {
            return res;
        };
        let Some(&hdr) = vm_ref.heap.objects.get(oid as usize) else {
            return res;
        };
        if hdr.kind != ObjKind::Plain || (hdr.flags & FLAG_GC_FREE) != 0 || hdr.shape == u32::MAX {
            return res;
        }
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if sh.has_own_accessor {
            return res;
        }
        let mut cur = sh.proto;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let Some(&co) = vm_ref.heap.objects.get(cur as usize) else {
                return res;
            };
            if co.kind != ObjKind::Plain || co.shape == u32::MAX {
                return res;
            }
            cur = vm_ref.heap.shapes.get(co.shape).proto;
            depth += 1;
        }
        if cur != INVALID_OBJ {
            return res;
        }
        let mut mark_cur = vm_ref.heap.shapes.get(hdr.shape).proto;
        let mut mark_depth = 0usize;
        while mark_cur != INVALID_OBJ && mark_depth < 64 {
            vm_ref.heap.mark_as_proto(mark_cur);
            let co_shape = vm_ref.heap.objects[mark_cur as usize].shape;
            mark_cur = vm_ref.heap.shapes.get(co_shape).proto;
            mark_depth += 1;
        }
        unsafe { &mut *cell_ptr }.insert_mru(
            kv,
            hdr.shape,
            res == Value::TRUE.bits(),
            vm_ref.ic_valid_epoch,
        );
        res
    }

    #[inline]
    fn chain_has_accessor(vm_ref: &Vm, start_oid: u32, atom: Atom) -> bool {
        if vm_ref.heap.accessors.is_empty() {
            return false;
        }
        let mut cur = start_oid;
        let mut depth = 0u32;
        while cur != INVALID_OBJ && depth < 64 {
            if vm_ref.heap.accessors.contains_key(&(cur, atom)) {
                return true;
            }
            let Some(co) = vm_ref.heap.objects.get(cur as usize) else {
                return true;
            };
            cur = vm_ref.heap.shapes.get(co.shape).proto;
            depth += 1;
        }
        cur != INVALID_OBJ
    }

    extern "C" fn loop_instanceof_fill_ic(
        vm: *mut Vm,
        cell: *mut LoopInstanceofIcCell,
        lhs_bits: u64,
        rhs_bits: u64,
    ) -> u64 {
        let lhs = Value::from_bits(lhs_bits);
        let rhs = Value::from_bits(rhs_bits);
        {
            let vm_ref = unsafe { &*vm };
            let cell_ref = unsafe { &mut *cell };
            if let Some(roid) = rhs.as_obj_id() {
                if cell_ref.rhs_oid == roid && cell_ref.epoch == vm_ref.ic_valid_epoch {
                    let Some(loid) = lhs.as_obj_id() else {
                        return Value::FALSE.bits();
                    };
                    let lobj = unsafe { *vm_ref.heap.objects.get_unchecked(loid as usize) };
                    if lobj.kind != ObjKind::Proxy {
                        let target_proto = cell_ref.target_proto;
                        let mut cur = vm_ref.heap.shapes.get(lobj.shape).proto;
                        let mut depth = 0u32;
                        let mut found_proxy = false;
                        let mut matched = false;
                        while cur != INVALID_OBJ && depth < 64 {
                            if cur == target_proto {
                                matched = true;
                                break;
                            }
                            let cobj = unsafe { *vm_ref.heap.objects.get_unchecked(cur as usize) };
                            if cobj.kind == ObjKind::Proxy {
                                found_proxy = true;
                                break;
                            }
                            cur = vm_ref.heap.shapes.get(cobj.shape).proto;
                            depth += 1;
                        }
                        if !found_proxy && (matched || cur == INVALID_OBJ) {
                            cell_ref.insert_shape_mru(lobj.shape, matched);
                            return Value::from_bool(matched).bits();
                        }
                    }
                }
            }
        }

        let res = jit_v06_helpers::jit_instanceof(vm, lhs_bits, rhs_bits);
        if res == JIT_EXCEPTION_BITS || (res != Value::TRUE.bits() && res != Value::FALSE.bits()) {
            return res;
        }
        let b = res == Value::TRUE.bits();
        let vm_ref = unsafe { &mut *vm };
        let cell_ref = unsafe { &mut *cell };
        if let Some(roid) = rhs.as_obj_id() {
            let robj = vm_ref.heap.objects[roid as usize];
            if matches!(robj.kind, ObjKind::Closure | ObjKind::NativeFn)
                && vm_ref.orig_fn_has_instance_oid != INVALID_OBJ
            {
                let mut rhs_chain_clean = true;
                let mut cur_r = vm_ref.heap.shapes.get(robj.shape).proto;
                let mut rdepth = 0u32;
                while cur_r != INVALID_OBJ && rdepth < 64 {
                    let co = unsafe { *vm_ref.heap.objects.get_unchecked(cur_r as usize) };
                    if co.kind == ObjKind::Proxy {
                        rhs_chain_clean = false;
                        break;
                    }
                    cur_r = vm_ref.heap.shapes.get(co.shape).proto;
                    rdepth += 1;
                }
                if cur_r != INVALID_OBJ {
                    rhs_chain_clean = false;
                }
                if rhs_chain_clean {
                    if let Some(sym_id) = vm_ref.well_known_symbol_id("hasInstance") {
                        let sym_atom = vm_ref.symbol_key_atom(sym_id);
                        let default_hi = !chain_has_accessor(vm_ref, roid, sym_atom)
                            && vm_ref
                                .heap
                                .get_prop_chain(roid, sym_atom)
                                .and_then(|(v, _, _)| v.as_obj_id())
                                == Some(vm_ref.orig_fn_has_instance_oid);
                        if default_hi && !chain_has_accessor(vm_ref, roid, atoms::PROTOTYPE) {
                            if let Some(tp) = vm_ref
                                .heap
                                .get_prop_chain(roid, atoms::PROTOTYPE)
                                .and_then(|(v, _, _)| v.as_obj_id())
                            {
                                vm_ref.heap.mark_as_proto(roid);
                                if cell_ref.rhs_oid != roid
                                    || cell_ref.epoch != vm_ref.ic_valid_epoch
                                    || cell_ref.target_proto != tp
                                {
                                    *cell_ref = LoopInstanceofIcCell::EMPTY;
                                    cell_ref.rhs_oid = roid;
                                    cell_ref.target_proto = tp;
                                    cell_ref.epoch = vm_ref.ic_valid_epoch;
                                    cell_ref.builtin_root_shape =
                                        if tp == vm_ref.heap.promise_proto {
                                            vm_ref.heap.promise_root_shape
                                        } else if tp == vm_ref.heap.array_proto {
                                            vm_ref.heap.array_root_shape
                                        } else if tp == vm_ref.heap.regexp_proto {
                                            vm_ref.heap.regexp_root_shape
                                        } else if tp == vm_ref.heap.date_proto {
                                            vm_ref.heap.date_root_shape
                                        } else if tp == vm_ref.heap.map_proto {
                                            vm_ref.heap.map_root_shape
                                        } else if tp == vm_ref.heap.set_proto {
                                            vm_ref.heap.set_root_shape
                                        } else {
                                            u32::MAX
                                        };
                                }
                                if let Some(loid) = lhs.as_obj_id() {
                                    let lobj = vm_ref.heap.objects[loid as usize];
                                    if lobj.kind != ObjKind::Proxy {
                                        let mut cur = vm_ref.heap.shapes.get(lobj.shape).proto;
                                        let mut depth = 0u32;
                                        let mut lhs_clean = true;
                                        while cur != INVALID_OBJ && depth < 64 {
                                            if cur == tp {
                                                break;
                                            }
                                            let co = unsafe {
                                                *vm_ref.heap.objects.get_unchecked(cur as usize)
                                            };
                                            if co.kind == ObjKind::Proxy {
                                                lhs_clean = false;
                                                break;
                                            }
                                            cur = vm_ref.heap.shapes.get(co.shape).proto;
                                            depth += 1;
                                        }
                                        if cur != INVALID_OBJ && cur != tp {
                                            lhs_clean = false;
                                        }
                                        if lhs_clean {
                                            cell_ref.insert_shape_mru(lobj.shape, b);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        res
    }

    extern "C" fn loop_get_sym_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopSymElemIcCell,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let Some(sym_id) = Value::from_bits(key_bits).as_sym_id() else {
            return Value::EMPTY.bits();
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if (hdr.kind as u8) >= (ObjKind::Proxy as u8)
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return Value::EMPTY.bits();
        }
        let atom = vm_ref.symbol_key_atom(sym_id);
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let cell = unsafe { &mut *cell_ptr };
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            if (slot as usize) < INLINE_SLOTS {
                cell.insert_mru(
                    vm_ref.ic_valid_epoch,
                    hdr.shape,
                    sym_id,
                    16u32 + (slot as u32) * 8,
                    u32::MAX,
                );
                return hdr.inline_slots[slot as usize].bits();
            }
            return Value::EMPTY.bits();
        }
        if let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm_ref, hdr.shape, atom) {
            if (slot as usize) < INLINE_SLOTS {
                cell.insert_mru(
                    vm_ref.ic_valid_epoch,
                    hdr.shape,
                    sym_id,
                    0x4000_0000 | (16u32 + (slot as u32) * 8),
                    proto_oid,
                );
                return vm_ref.heap.objects[proto_oid as usize].inline_slots[slot as usize].bits();
            }
            return Value::EMPTY.bits();
        }
        if vm_ref.proto_chain_is_clean_missing(oid, atom) {
            cell.insert_mru(
                vm_ref.ic_valid_epoch,
                hdr.shape,
                sym_id,
                0x4000_0000,
                PROP_STUB_MISSING,
            );
            return Value::UNDEFINED.bits();
        }
        Value::EMPTY.bits()
    }

    extern "C" fn loop_iter_init(vm: *mut Vm, iterable_bits: u64) -> u64 {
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

    extern "C" fn loop_iter_next(vm: *mut Vm, iter_bits: u64, done_out: *mut u64) -> u64 {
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

    extern "C" fn loop_iter_close(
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

    extern "C" fn loop_load_str_const_cached(
        vm: *mut Vm,
        chunk_idx: u32,
        const_idx: u32,
        cell_ptr: *mut LoopStrConstCell,
    ) -> u64 {
        let bits = jit_helpers::jit_load_const(vm, chunk_idx, const_idx);
        let vm_ref = unsafe { &*vm };
        let cell = unsafe { &mut *cell_ptr };
        cell.val_bits = bits;
        cell.gc_gen = vm_ref.heap.total_gc_runs as u64;
        bits
    }

    extern "C" fn loop_get_str_elem_fill_ic(
        vm: *const Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopStrElemIcCell,
    ) -> u64 {
        let vm_ref = unsafe { &*vm };
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain
            || (hdr.flags & FLAG_HAS_OWN_META) != 0
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return Value::EMPTY.bits();
        }
        let s = vm_ref.heap.str_ref(sid);
        let Some(atom) = vm_ref.interner.lookup(s) else {
            return Value::EMPTY.bits();
        };
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) else {
            return Value::EMPTY.bits();
        };
        if (slot as usize) < INLINE_SLOTS {
            let cell = unsafe { &mut *cell_ptr };
            let cur_gc = vm_ref.heap.total_gc_runs as u64;
            if cell.gc_gen != cur_gc {
                cell.entries = [LoopStrElemIcCell::EMPTY_ENTRY; 3];
                cell.gc_gen = cur_gc;
            }
            cell.entries[2] = cell.entries[1];
            cell.entries[1] = cell.entries[0];
            cell.entries[0] = LoopStrElemIcEntry {
                shape_id: hdr.shape,
                str_id: sid,
                byte_off: 16u32 + (slot as u32) * 8,
                _pad: 0,
            };
            return hdr.inline_slots[slot as usize].bits();
        }
        let ov_idx = (slot as usize) - INLINE_SLOTS;
        if hdr.overflow != NO_OVERFLOW {
            if let Some(ov) = vm_ref.heap.overflow_slots.get(hdr.overflow as usize) {
                if let Some(&v) = ov.get(ov_idx) {
                    let cell = unsafe { &mut *cell_ptr };
                    let cur_gc = vm_ref.heap.total_gc_runs as u64;
                    if cell.gc_gen != cur_gc {
                        cell.entries = [LoopStrElemIcCell::EMPTY_ENTRY; 3];
                        cell.gc_gen = cur_gc;
                    }
                    cell.entries[2] = cell.entries[1];
                    cell.entries[1] = cell.entries[0];
                    cell.entries[0] = LoopStrElemIcEntry {
                        shape_id: hdr.shape,
                        str_id: sid,
                        byte_off: 0x8000_0000 | ((ov_idx as u32) * 8),
                        _pad: 0,
                    };
                    return v.bits();
                }
            }
        }
        Value::EMPTY.bits()
    }

    extern "C" fn loop_set_str_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        val_bits: u64,
        cell_ptr: *mut LoopSetStrElemIcCell,
    ) -> u64 {
        {
            let vm_ref = unsafe { &*vm };
            let cell = unsafe { &*cell_ptr };
            if cell.valid_epoch == vm_ref.ic_valid_epoch && cell.entries[2].shape_id != u32::MAX {
                let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
                let vm_mut = unsafe { &mut *vm };
                vm_mut.strings_ptr = vm_mut.heap.strings.as_ptr();
                return res;
            }
        }
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
                let sid = Value::from_bits(key_bits).as_str_id()?;
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain
                    && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0
                    && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor)
                    .then_some((oid, hdr.shape, sid))
            })
        };
        let res = jit_helpers::jit_set_elem(vm, obj_bits, key_bits, val_bits);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let Some((oid, old_shape, sid)) = pre_info else {
            return res;
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if hdr.kind != ObjKind::Plain
            || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
            || vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
        {
            return res;
        }
        let s = vm_ref.heap.str_ref(sid);
        if s == "__proto__" {
            return res;
        }
        let Some(atom) = vm_ref.interner.lookup(s) else {
            return res;
        };
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        if hdr.shape == old_shape {
            if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
                let enc = if (slot as usize) < INLINE_SLOTS {
                    16u32 + (slot as u32) * 8
                } else {
                    0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                };
                cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, old_shape);
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if (slot as usize) < INLINE_SLOTS
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        let enc = 0x4000_0000 | (16u32 + (slot as u32) * 8);
                        cell.insert_mru(vm_ref.ic_valid_epoch, old_shape, sid, enc, hdr.shape);
                    }
                }
            }
        }
        res
    }

    #[cold]
    extern "C" fn loop_resolve_obj_lit_shape(
        vm: *mut Vm,
        chunk_idx: u32,
        site_idx: u32,
        count: u32,
        cell_ptr: *mut LoopObjLitIcCell,
    ) -> u32 {
        let vm_ref = unsafe { &mut *vm };
        let count_u = count as usize;
        if count_u > INLINE_SLOTS {
            return u32::MAX;
        }
        let Some(site) = vm_ref
            .program
            .chunks
            .get(chunk_idx as usize)
            .and_then(|c| c.obj_sites.get(site_idx as usize))
        else {
            return u32::MAX;
        };
        if site.keys.len() != count_u {
            return u32::MAX;
        }
        let mut shape = site.cached_shape_id;
        if shape == u32::MAX {
            let keys = site.keys.clone();
            shape = vm_ref
                .heap
                .shapes
                .shape_for_keys(vm_ref.heap.object_proto, &keys);
            vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id =
                shape;
        }
        let sh = vm_ref.heap.shapes.get(shape);
        let keys = &vm_ref.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].keys;
        if sh.has_own_accessor
            || sh.proto != vm_ref.heap.object_proto
            || sh.prop_order.len() != count_u
        {
            return u32::MAX;
        }
        for (i, &k) in keys.iter().enumerate() {
            if sh.lookup(k) != Some(i as u16) {
                return u32::MAX;
            }
        }
        unsafe {
            (*cell_ptr).shape = shape;
        }
        shape
    }

    extern "C" fn loop_create_closure_arrow_no_uv(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let oid = vm_ref.heap.alloc_closure(target_chunk, Vec::new());
        vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
        vm_ref.objects_len = vm_ref.heap.objects.len();
        vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
        vm_ref.poll_jit_gc_request();
        Value::from_obj_id(oid).bits()
    }

    extern "C" fn loop_create_closure_outer_uv(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let tch = &vm_ref.program.chunks[target_chunk as usize];
        let no_proto_init = (tch.is_arrow || tch.is_method)
            && !tch.is_generator
            && !tch.is_async
            && tch.fn_length == tch.param_count;
        let mut uvs = Vec::with_capacity(tch.upvalues.len());
        for &d in &tch.upvalues {
            debug_assert!(!d.is_local && !vm_ref.jit_closure_uv_ptr.is_null());
            uvs.push(unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) });
        }
        let oid = vm_ref.heap.alloc_closure(target_chunk, uvs);
        if no_proto_init {
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
            vm_ref.poll_jit_gc_request();
        } else {
            vm_ref.init_closure_proto(oid, target_chunk as usize);
            vm_ref.sync_jit_ptrs();
        }
        Value::from_obj_id(oid).bits()
    }

    extern "C" fn loop_create_closure_with_cells(
        vm: *mut Vm,
        target_chunk: u32,
        cell_ids: *mut u32,
        reg_vals: *const u64,
        max_regs: u32,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let tch = &vm_ref.program.chunks[target_chunk as usize];
        let no_proto_init = (tch.is_arrow || tch.is_method)
            && !tch.is_generator
            && !tch.is_async
            && tch.fn_length == tch.param_count;
        let max_r = max_regs as usize;
        let mut uvs = Vec::with_capacity(tch.upvalues.len());
        for &d in &tch.upvalues {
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
        if no_proto_init {
            vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
            vm_ref.objects_len = vm_ref.heap.objects.len();
            vm_ref.closure_headers_ptr = vm_ref.heap.closure_headers.as_ptr();
            vm_ref.upvalues_ptr = vm_ref.heap.upvalues.as_mut_ptr();
            vm_ref.poll_jit_gc_request();
        } else {
            vm_ref.init_closure_proto(oid, target_chunk as usize);
            vm_ref.sync_jit_ptrs();
        }
        Value::from_obj_id(oid).bits()
    }

    extern "C" fn loop_define_prop(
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
                let err = vm
                    .throw_type_error("Cannot initialize private field twice on the same object");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            }
            if !vm.heap.accessors.is_empty() && vm.heap.remove_accessor(oid, atom).is_some() {
                vm.heap.maybe_clear_obj_accessor(oid);
            }
            vm.heap.set_own_prop(oid, atom, Value::from_bits(val));
            vm.note_proto_mutation(oid);
            vm.sync_jit_ptrs();
        }
        0
    }

    extern "C" fn loop_set_global(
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

    extern "C" fn loop_define_global_hoist(vm: *mut Vm, atom_raw: u32) {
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

    extern "C" fn loop_lt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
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

    extern "C" fn loop_lte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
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

    extern "C" fn loop_gt_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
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

    extern "C" fn loop_gte_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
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

    extern "C" fn loop_eq_checked(vm: *mut Vm, a: u64, b: u64) -> i32 {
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

    extern "C" fn loop_bit_op(vm: *mut Vm, op: u32, a_bits: u64, b_bits: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let av = Value::from_bits(a_bits);
        let bv = Value::from_bits(b_bits);

        if op == 6 {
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
                let err = vm
                    .throw_type_error("Cannot mix BigInt and other types, use explicit conversions");
                vm.sync_jit_ptrs();
                return fail(vm, err);
            };
            if op == 5 {
                let err =
                    vm.throw_type_error("BigInts have no unsigned right shift, use >> instead");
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

    extern "C" fn loop_to_number(vm: *mut Vm, val_bits: u64, is_numeric: u32) -> u64 {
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

    extern "C" fn loop_add_slow(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let res = jit_helpers::jit_add(vm, a, b);
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        res
    }

    extern "C" fn loop_concat_str(vm: *mut Vm, vals_ptr: *const u64, count: u32) -> u64 {
        let res = jit_helpers::jit_concat_str(vm, vals_ptr, count);
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        res
    }

    #[cold]
    extern "C" fn loop_throw_stack_overflow(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_range_error("Maximum call stack size exceeded");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_const_assign(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_type_error("Assignment to constant variable.");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_tdz(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_reference_error("Cannot access variable before initialization");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_record_call_feedback(
        vm: *mut Vm,
        caller_chunk: u32,
        pc: u32,
        callee_chunk: u32,
        recv_val: u64,
    ) {
        let vm_ref = unsafe { &mut *vm };
        let recv_shape = Value::from_bits(recv_val)
            .as_obj_id()
            .and_then(|oid| vm_ref.heap.objects.get(oid as usize))
            .map(|o| o.shape)
            .unwrap_or(u32::MAX);
        vm_ref.record_call_feedback(caller_chunk as usize, pc, callee_chunk, recv_shape);
    }

    // ========================================================================
    // Pass 1: O(N) Eligibility, Loop-Weighted Pinning, Int32 & TAG_U48 Analysis
    // ========================================================================


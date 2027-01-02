    // ========================================================================
    // Self-Contained C-ABI Cold / IC-Fill Runtime Helpers
    // ========================================================================

    const _: () = assert!(std::mem::size_of::<DataViewHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(DataViewHeader, ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(DataViewHeader, byte_len) == 8);
    const _: () = assert!(std::mem::offset_of!(DataViewHeader, flags) == 12);
    const _: () = assert!(ObjKind::DataView as u8 == 15);
    const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);

    const CALL_IC_FLAG_NATIVE_VARARGS: u32 = 1 << 9;
    const CALL_IC_V10_SPECIAL_MASK: u32 = CALL_IC_SPECIAL_MASK
        | CALL_IC_FLAG_BOUND_FN
        | CALL_IC_FLAG_GENERIC_NATIVE
        | CALL_IC_FLAG_DV_INLINE;

    const NUM_TAG_IS_INTEGER: u32 = 8;
    const NUM_TAG_IS_SAFE_INTEGER: u32 = 9;
    const NUM_TAG_IS_NAN: u32 = 10;
    const NUM_TAG_IS_FINITE: u32 = 11;
    const REGEXP_EXEC_TAG: u32 = 12;
    const INLINE_TAG_CHAR_CODE_AT: u32 = 13;
    const INLINE_TAG_IS_ARRAY: u32 = 14;
    const INLINE_TAG_ARR_AT: u32 = 15;
    const INLINE_TAG_ARR_SOME: u32 = 16;
    const INLINE_TAG_ARR_EVERY: u32 = 17;
    const INLINE_TAG_ARR_FOR_EACH: u32 = 18;
    const INLINE_TAG_ARR_MAP: u32 = 19;
    const INLINE_TAG_FN_CALL: u32 = 20;

    /// Internal sentinel stored in `vk.keys_reg` while `VirtualKeysSlot` is active so
    /// `emit_loop_gc_spill_and_exit` materializes the exact JS `Array` before spilling to interpreter.
    pub(super) const JIT_VKEYS_SENTINEL: u64 = 0xffff_0000_0000_0005;

    /// One-time outer binding check for `HoistedSelfBinding` (`UpvalueProp`) when the module env
    /// object's shape transitioned after compile time (e.g. subsequent top-level `let`/`const`
    /// declarations in ESM!). Returns `0` iff `uv[uv_idx]` is a plain non-Proxy, non-accessor
    /// object whose own property `atom` equals `TAG_OBJ | vm.jit_closure_obj`, else `1` (dirty).
    extern "C" fn loop_check_hoisted_uv_prop(vm: *const Vm, uv_idx: u32, atom: u32) -> u32 {
        let vm_ref = unsafe { &*vm };
        if vm_ref.jit_closure_uv_ptr.is_null() {
            return 1;
        }
        let uv_id = unsafe { *vm_ref.jit_closure_uv_ptr.add(uv_idx as usize) };
        let Some(uv) = vm_ref.heap.upvalues.get(uv_id as usize) else {
            return 1;
        };
        let ns_val = match *uv {
            UpvalueState::Closed(v) => v,
            UpvalueState::Open(reg_idx) => match vm_ref.regs.get(reg_idx) {
                Some(&v) => v,
                None => return 1,
            },
        };
        let Some(ns_oid) = ns_val.as_obj_id() else {
            return 1;
        };
        let Some(obj) = vm_ref.heap.objects.get(ns_oid as usize) else {
            return 1;
        };
        // Note: ESM module environment objects with `import` bindings carry `FLAG_HAS_OWN_META`
        // (for live-binding accessors on *other* keys), so check `!accessors.contains_key(&(ns_oid, key))`
        // explicitly rather than rejecting `FLAG_HAS_OWN_META`!
        if (obj.flags & FLAG_GC_FREE) != 0 || (obj.kind as u8) >= (ObjKind::Proxy as u8) {
            return 1;
        }
        let key = Atom(atom);
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(ns_oid, key))
        {
            return 1;
        }
        if vm_ref.heap.get_own_prop(ns_oid, key) == Some(Value::from_obj_id(vm_ref.jit_closure_obj))
        {
            0
        } else {
            1
        }
    }

    const DV_TAG_GET_U16: u32 = 1;
    const DV_TAG_GET_U32: u32 = 2;
    const DV_TAG_GET_I32: u32 = 3;
    const DV_TAG_GET_F64: u32 = 4;
    const DV_TAG_SET_U16: u32 = 5;
    const DV_TAG_SET_U32: u32 = 6;
    const DV_TAG_SET_I32: u32 = 7;
    const DV_TAG_SET_F64: u32 = 8;

    #[cfg(test)]
    static LOOP_CALL_IC_RESOLVE_NATIVE_COUNT: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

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
    fn resolve_str_proto_native_clean(vm_ref: &Vm, atom: Atom) -> Option<(u64, bool)> {
        if atom == atoms::LENGTH {
            return None;
        }
        let sp = vm_ref.heap.string_proto;
        if sp == INVALID_OBJ {
            return None;
        }
        let pobj = vm_ref.heap.objects.get(sp as usize)?;
        if (pobj.flags & FLAG_GC_FREE) != 0
            || (pobj.flags & FLAG_IS_PROTO) == 0
            || matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
        {
            return None;
        }
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(sp, atom)) {
            return None;
        }
        let sh = vm_ref.heap.shapes.shapes.get(pobj.shape as usize)?;
        if sh.may_have_own_accessor(atom) {
            return None;
        }
        let slot = sh.lookup(atom)?;
        let val = vm_ref.heap.get_slot(sp, slot);
        let fn_oid = val.as_obj_id()?;
        let fn_obj = vm_ref.heap.objects.get(fn_oid as usize)?;
        if (fn_obj.flags & FLAG_GC_FREE) != 0 || fn_obj.kind != ObjKind::NativeFn {
            return None;
        }
        let is_str_only = !matches!(
            vm_ref.interner.resolve(atom),
            "slice"
                | "indexOf"
                | "lastIndexOf"
                | "includes"
                | "concat"
                | "at"
                | "toString"
                | "valueOf"
                | "toLocaleString"
        );
        Some((val.bits(), is_str_only))
    }

    /// Cold self-healing refresh for `LoopFusedCharCodeAtCell`: when an unrelated prototype bump
    /// (or `RequestCheckpoint` restore) invalidated `cell.valid_proto_epoch`, re-verify that
    /// `String.prototype.charCodeAt` is still the unmodified original builtin and refresh
    /// `cell.valid_proto_epoch = vm.proto_epoch`. Returns `1` if clean (retry fast path!), `0` if patched.
    #[cold]
    extern "C" fn loop_refresh_fused_char_code_at(
        vm: *const Vm,
        cell_ptr: *mut LoopFusedCharCodeAtCell,
    ) -> u32 {
        let vm_ref = unsafe { &*vm };
        if vm_ref.orig_str_char_code_at_oid == INVALID_OBJ {
            return 0;
        }
        let Some(cca_atom) = vm_ref.interner.lookup("charCodeAt") else {
            return 0;
        };
        let expected = Value::from_obj_id(vm_ref.orig_str_char_code_at_oid).bits();
        if resolve_str_proto_native_clean(vm_ref, cca_atom)
            .is_some_and(|(bits, _)| bits == expected)
        {
            unsafe {
                (*cell_ptr).valid_proto_epoch = vm_ref.proto_epoch;
            }
            1
        } else {
            0
        }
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
        loop_get_prop_fill_ic_inner(vm, obj, ic_idx, site, cell_ptr, false)
    }

    extern "C" fn loop_get_prop_fill_ic_unwindable(
        vm: *mut Vm,
        obj: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopPropIcCell,
    ) -> u64 {
        loop_get_prop_fill_ic_inner(vm, obj, ic_idx, site, cell_ptr, true)
    }

    #[inline]
    fn loop_get_prop_fill_ic_inner(
        vm: *mut Vm,
        obj: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopPropIcCell,
        unwindable: bool,
    ) -> u64 {
        let res = if unwindable {
            jit_helpers::jit_get_prop_at_unwindable(vm, obj, ic_idx, site)
        } else {
            jit_helpers::jit_get_prop_at(vm, obj, ic_idx, site)
        };
        if res == JIT_GC_SAFEPOINT_BITS {
            if unwindable {
                jit_gc_unwind_prepare_from_site(vm, site, false);
            }
            return res;
        }
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let val = Value::from_bits(obj);
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ic_atom(ic_idx as usize);
        let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
        let cell_opt = if cell_ptr.is_null() {
            None
        } else {
            Some(unsafe { &mut *cell_ptr })
        };

        if val.is_str() {
            if let Some(cell) = cell_opt {
                if atom != atoms::LENGTH && resolve_str_proto_clean(vm_ref, atom) {
                    vm_ref.watch_proto_atom(atom);
                    cell.str_val = res;
                    cell.str_epoch = vm_ref.ic_valid_epoch;
                }
            }
            return res;
        }

        if let Some(oid) = val.as_obj_id() {
            let hdr = vm_ref.heap.objects[oid as usize];
            if (hdr.kind as u8) < (ObjKind::Proxy as u8) {
                if !vm_ref.heap.accessors.is_empty()
                    && vm_ref.heap.accessors.contains_key(&(oid, atom))
                {
                    return res;
                }
                let (own_slot, may_have_own_acc) = {
                    let sh = vm_ref.heap.shapes.get(hdr.shape);
                    (sh.lookup(atom), sh.may_have_own_accessor(atom))
                };
                if let Some(slot) = own_slot {
                    // Own data slots are safe to cache whenever `!may_have_own_accessor(atom)`
                    // and the stored slot is non-EMPTY (guards against TDZ/deleted slots on
                    // null-proto ESM `env_oid` and `FLAG_HAS_OWN_META` objects!).
                    let own_data_ok =
                        !may_have_own_acc && vm_ref.heap.get_slot(oid, slot) != Value::EMPTY;
                    if own_data_ok && (!is_special || hdr.kind == ObjKind::Plain) {
                        if let Some(cell) = cell_opt {
                            let enc = if (slot as usize) < INLINE_SLOTS {
                                16u32 + (slot as u32) * 8
                            } else {
                                0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                            };
                            cell.insert_mru(hdr.shape, enc, u32::MAX, 0);
                        }
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
                    }
                } else if (!is_special || hdr.kind == ObjKind::Plain) && !may_have_own_acc {
                    // Probe the VM-wide 2-way `PropStubCache` BEFORE re-walking prototype chains!
                    if vm_ref.prop_stub_epoch == vm_ref.proto_epoch {
                        if let Some(stub) = vm_ref.lookup_prop_stub(hdr.shape, atom.0) {
                            if stub.proto_oid == PROP_STUB_MISSING && res == Value::UNDEFINED.bits()
                            {
                                if let Some(cell) = cell_opt {
                                    cell.insert_mru(
                                        hdr.shape,
                                        0x4000_0000,
                                        PROP_STUB_MISSING,
                                        vm_ref.ic_valid_epoch,
                                    );
                                }
                                return res;
                            }
                            if stub.proto_oid != INVALID_OBJ
                                && stub.proto_oid != PROP_STUB_MISSING
                            {
                                if let Some(cell) = cell_opt {
                                    cell.insert_mru(
                                        hdr.shape,
                                        0x4000_0000 | stub.enc,
                                        stub.proto_oid,
                                        vm_ref.ic_valid_epoch,
                                    );
                                }
                                return res;
                            }
                        }
                    }
                    if let Some((proto_oid, slot)) =
                        resolve_proto_slot_clean(vm_ref, hdr.shape, atom)
                    {
                        if let Some(cell) = cell_opt {
                            let enc = 0x4000_0000 | (slot as u32);
                            let epoch = vm_ref.ic_valid_epoch;
                            cell.insert_mru(hdr.shape, enc, proto_oid, epoch);
                        }
                        vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, proto_oid, oid);
                    } else if let Some((getter_oid, getter_chunk)) =
                        resolve_proto_getter_clean(vm_ref, hdr.shape, atom)
                    {
                        vm_ref.watch_proto_atom(atom);
                        if let Some(cell) = cell_opt {
                            let enc = 0xC000_0000 | getter_chunk;
                            let epoch = vm_ref.ic_valid_epoch;
                            cell.insert_mru(hdr.shape, enc, getter_oid, epoch);
                        }
                    } else if res == Value::UNDEFINED.bits()
                        && !vm_ref.interner.resolve(atom).starts_with("__kodra_priv_")
                        && vm_ref.proto_chain_is_clean_missing(oid, atom)
                    {
                        if let Some(cell) = cell_opt {
                            let epoch = vm_ref.ic_valid_epoch;
                            cell.insert_mru(hdr.shape, 0x4000_0000, PROP_STUB_MISSING, epoch);
                        }
                        if vm_ref.missing_stub_enabled {
                            vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
                        }
                    }
                }
            }
        }
        res
    }

    struct OrigMapSetSizeGetters {
        map_size_fn: NativeFnPtr,
        set_size_fn: NativeFnPtr,
    }

    fn orig_map_set_size_getters(vm: &Vm) -> &'static OrigMapSetSizeGetters {
        static PTRS: std::sync::OnceLock<OrigMapSetSizeGetters> = std::sync::OnceLock::new();
        PTRS.get_or_init(|| {
            let extract = |v: &Vm| -> Option<OrigMapSetSizeGetters> {
                let getter_ptr = |proto: u32| -> Option<NativeFnPtr> {
                    let acc = v.heap.accessors.get(&(proto, atoms::SIZE))?;
                    let oid = acc.getter.and_then(Value::as_obj_id)?;
                    let obj = v.heap.objects.get(oid as usize)?;
                    if obj.kind != ObjKind::NativeFn {
                        return None;
                    }
                    Some(v.heap.native_fns.get(obj.extra as usize)?.func)
                };
                Some(OrigMapSetSizeGetters {
                    map_size_fn: getter_ptr(v.heap.map_proto)?,
                    set_size_fn: getter_ptr(v.heap.set_proto)?,
                })
            };
            if vm.proto_epoch == 1 {
                if let Some(g) = extract(vm) {
                    return g;
                }
            }
            let fresh = Vm::new();
            extract(&fresh).expect("fresh Vm has Map/Set.prototype.size accessor")
        })
    }

    #[inline]
    fn check_proto_size_getter(vm: &Vm, proto: u32, expected: NativeFnPtr) -> bool {
        if proto == INVALID_OBJ || !vm.heap.is_proto(proto) {
            return false;
        }
        let Some(acc) = vm.heap.accessors.get(&(proto, atoms::SIZE)) else {
            return false;
        };
        let Some(oid) = acc.getter.and_then(Value::as_obj_id) else {
            return false;
        };
        let Some(obj) = vm.heap.objects.get(oid as usize) else {
            return false;
        };
        (obj.flags & FLAG_GC_FREE) == 0
            && obj.kind == ObjKind::NativeFn
            && vm
                .heap
                .native_fns
                .get(obj.extra as usize)
                .is_some_and(|nf| nf.func as usize == expected as usize)
    }

    #[inline]
    fn check_map_set_size_clean(vm: &Vm) -> (bool, bool) {
        let ptrs = orig_map_set_size_getters(vm);
        let map_ok = vm.heap.map_root_shape != u32::MAX
            && !vm.heap.shapes.get(vm.heap.map_root_shape).has_own_accessor
            && vm.heap.shapes.get(vm.heap.map_root_shape).proto == vm.heap.map_proto
            && check_proto_size_getter(vm, vm.heap.map_proto, ptrs.map_size_fn);
        let set_ok = vm.heap.set_root_shape != u32::MAX
            && !vm.heap.shapes.get(vm.heap.set_root_shape).has_own_accessor
            && vm.heap.shapes.get(vm.heap.set_root_shape).proto == vm.heap.set_proto
            && check_proto_size_getter(vm, vm.heap.set_proto, ptrs.set_size_fn);
        (map_ok, set_ok)
    }

    extern "C" fn loop_get_map_set_size_unchecked(vm: *const Vm, oid: u32) -> u64 {
        let vm_ref = unsafe { &*vm };
        let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        let len = if hdr.kind == ObjKind::Map {
            unsafe { vm_ref.heap.maps.get_unchecked(hdr.extra as usize) }.live_count
        } else if hdr.kind == ObjKind::Set {
            unsafe { vm_ref.heap.sets.get_unchecked(hdr.extra as usize) }.live_count
        } else {
            return Value::EMPTY.bits();
        };
        if len <= i32::MAX as usize {
            Value::from_int(len as i32).bits()
        } else {
            Value::from_f64(len as f64).bits()
        }
    }

    extern "C" fn loop_set_regexp_last_index(vm: *mut Vm, oid: u32, val_bits: u64) -> u32 {
        let Some(li) = Value::from_bits(val_bits).as_int() else {
            return 1;
        };
        if li < 0 {
            return 1;
        }
        let vm_ref = unsafe { &mut *vm };
        let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if hdr.kind != ObjKind::RegExp
            || hdr.shape != vm_ref.heap.regexp_root_shape
            || (hdr.flags & (FLAG_FROZEN | FLAG_HAS_OWN_META)) != 0
        {
            return 1;
        }
        unsafe { vm_ref.heap.regexps.get_unchecked_mut(hdr.extra as usize) }.last_index =
            li as usize;
        0
    }

    extern "C" fn loop_set_prop_overflow_transition(
        vm: *mut Vm,
        oid: u32,
        val_bits: u64,
        new_shape: u32,
        ov_idx: u32,
    ) -> u32 {
        let vm_ref = unsafe { &mut *vm };
        let oi = oid as usize;
        let expected_slot_len = INLINE_SLOTS + (ov_idx as usize);
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oi) };
        if (obj.slot_len as usize) != expected_slot_len {
            return 1;
        }
        let val = Value::from_bits(val_bits);
        if obj.overflow == NO_OVERFLOW {
            if ov_idx != 0 {
                return 1;
            }
            let ov_id = vm_ref.heap.alloc_overflow_from_slice(&[val]);
            let obj_mut = unsafe { vm_ref.heap.objects.get_unchecked_mut(oi) };
            obj_mut.overflow = ov_id;
            obj_mut.shape = new_shape;
            obj_mut.slot_len = (expected_slot_len + 1) as u16;
            // Newly attached young overflow vector on an OLD_GEN object must dirty its card
            // even when `val` is a primitive so Minor GC marks `ov_id` (0 work for young nursery objs!).
            vm_ref.heap.write_barrier_obj(oid, Value::from_str_id(0));
            vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
            vm_ref.poll_jit_gc_request();
            return 0;
        }
        let ov_id = obj.overflow as usize;
        let ov = unsafe { vm_ref.heap.overflow_slots.get_unchecked_mut(ov_id) };
        if ov.len() != (ov_idx as usize) {
            return 1;
        }
        ov.push(val);
        vm_ref.heap.sync_overflow_header(ov_id);
        let obj_mut = unsafe { vm_ref.heap.objects.get_unchecked_mut(oi) };
        obj_mut.shape = new_shape;
        obj_mut.slot_len = (expected_slot_len + 1) as u16;
        vm_ref.heap.write_barrier_obj(oid, val);
        vm_ref.overflow_headers_ptr = vm_ref.heap.overflow_headers.as_ptr();
        0
    }

    extern "C" fn loop_set_prop_fill_ic(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
    ) -> u64 {
        loop_set_prop_fill_ic_with_stub_inner(
            vm,
            obj,
            val,
            ic_idx,
            site,
            cell_ptr,
            std::ptr::null_mut(),
            false,
        )
    }

    extern "C" fn loop_set_prop_fill_ic_unwindable(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
    ) -> u64 {
        loop_set_prop_fill_ic_with_stub_inner(
            vm,
            obj,
            val,
            ic_idx,
            site,
            cell_ptr,
            std::ptr::null_mut(),
            true,
        )
    }

    extern "C" fn loop_set_prop_fill_ic_with_stub(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
        set_stub_ptr: *mut SetPropStubEntry,
    ) -> u64 {
        loop_set_prop_fill_ic_with_stub_inner(
            vm,
            obj,
            val,
            ic_idx,
            site,
            cell_ptr,
            set_stub_ptr,
            false,
        )
    }

    extern "C" fn loop_set_prop_fill_ic_with_stub_unwindable(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
        set_stub_ptr: *mut SetPropStubEntry,
    ) -> u64 {
        loop_set_prop_fill_ic_with_stub_inner(
            vm,
            obj,
            val,
            ic_idx,
            site,
            cell_ptr,
            set_stub_ptr,
            true,
        )
    }

    #[inline]
    fn loop_set_prop_fill_ic_with_stub_inner(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
        cell_ptr: *mut LoopSetPropIcCell,
        set_stub_ptr: *mut SetPropStubEntry,
        unwindable: bool,
    ) -> u64 {
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj).as_obj_id().and_then(|oid| {
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
                    .then_some((oid, hdr.shape))
            })
        };
        let res = if unwindable {
            jit_helpers::jit_set_prop_at_unwindable(vm, obj, val, ic_idx, site)
        } else {
            jit_helpers::jit_set_prop_at(vm, obj, val, ic_idx, site)
        };
        if res == JIT_GC_SAFEPOINT_BITS {
            if unwindable {
                jit_gc_unwind_prepare_from_site(vm, site, true);
            }
            return res;
        }
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        let Some((oid, old_shape)) = pre_info else {
            return res;
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        if oid == vm_ref.global_obj
            || hdr.kind != ObjKind::Plain
            || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
        {
            return res;
        }
        let chunk_idx = (site >> 32) as usize;
        let atom = vm_ref.program.chunks[chunk_idx].prop_ic_atom(ic_idx as usize);
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        if hdr.shape == old_shape {
            let sh = vm_ref.heap.shapes.get(hdr.shape);
            if !sh.may_have_own_accessor(atom) {
                if let Some(slot) = sh.lookup(atom) {
                    if sh.is_writable(slot) {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            16u32 + (slot as u32) * 8
                        } else {
                            0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell.insert_mru(old_shape, old_shape, enc, 0);
                        if !set_stub_ptr.is_null() {
                            let idx = (old_shape.wrapping_mul(PROP_STUB_HASH_MULT) ^ atom.0)
                                & SET_PROP_STUB_MASK;
                            unsafe {
                                *set_stub_ptr.add(idx as usize) = SetPropStubEntry {
                                    shape_id: old_shape,
                                    atom_id: atom.0,
                                    enc,
                                    _pad: 0,
                                };
                            }
                        }
                    }
                }
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if !old_sh.may_have_own_accessor(atom)
                && !new_sh.may_have_own_accessor(atom)
                && old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if new_sh.is_writable(slot)
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        vm_ref.watch_proto_atom(atom);
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            0x4000_0000 | (16u32 + (slot as u32) * 8)
                        } else {
                            0xC000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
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

    extern "C" fn loop_object_values_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_object_values_fast(vm, arg0)
    }

    extern "C" fn loop_object_create1_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_object_create1_fast(vm, arg0)
    }

    extern "C" fn loop_object_has_own_method(
        vm: *const Vm,
        _this: u64,
        arg0: u64,
        arg1: u64,
    ) -> u64 {
        kodra_vm::jit_fastpaths::jit_object_has_own_fast(vm, arg0, arg1)
    }

    extern "C" fn loop_object_assign2_method(
        vm: *mut Vm,
        _this: u64,
        arg0: u64,
        arg1: u64,
    ) -> u64 {
        kodra_vm::jit_fastpaths::jit_object_assign2_fast(vm, arg0, arg1)
    }

    extern "C" fn loop_reflect_own_keys_method(vm: *mut Vm, _this: u64, arg0: u64) -> u64 {
        jit_reflect_own_keys_fast(vm, arg0)
    }

    extern "C" fn loop_num_is_integer_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_integer_fast(arg0)
    }
    extern "C" fn loop_num_is_integer_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_integer_fast(arg0)
    }

    extern "C" fn loop_num_is_safe_integer_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_safe_integer_fast(arg0)
    }
    extern "C" fn loop_num_is_safe_integer_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_safe_integer_fast(arg0)
    }

    extern "C" fn loop_num_is_nan_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_nan_fast(arg0)
    }
    extern "C" fn loop_num_is_nan_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_nan_fast(arg0)
    }

    extern "C" fn loop_num_is_finite_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_finite_fast(arg0)
    }
    extern "C" fn loop_num_is_finite_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_num_is_finite_fast(arg0)
    }

    extern "C" fn loop_date_utc_varargs(
        _vm: *mut Vm,
        _this: u64,
        args_ptr: *const u64,
        argc: u32,
    ) -> u64 {
        kodra_vm::jit_fastpaths::jit_date_utc_fast(args_ptr, argc)
    }

    /// Zero-alloc `RegExp.prototype.exec(str)` for call sites whose result is ONLY tested for
    /// match/no-match (`if (re.exec(s))`, `re.exec(s) !== null`), bypassing match Array & slice allocs.
    extern "C" fn loop_regexp_exec_spans_bool(vm: *mut Vm, re_bits: u64, str_bits: u64) -> u64 {
        let mut caps = [0i32; 32];
        let rc = kodra_vm::jit_fastpaths::jit_regexp_exec_spans_fast(
            vm,
            re_bits,
            str_bits,
            caps.as_mut_ptr(),
            16,
        );
        if rc >= 0 {
            Value::TRUE.bits()
        } else if rc == -1 {
            Value::NULL.bits()
        } else {
            Value::EMPTY.bits()
        }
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

    extern "C" fn loop_weak_map_delete_method(vm: *mut Vm, wm_bits: u64, key_bits: u64) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(wm_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::WeakMap {
            return Value::EMPTY.bits();
        }
        let key_v = Value::from_bits(key_bits);
        if key_v.is_sym() {
            // Non-registered symbols are valid WeakMap keys in ES2023 -> defer to full builtin.
            return Value::EMPTY.bits();
        }
        if !key_v.is_obj() {
            return Value::FALSE.bits();
        }
        let wm = unsafe { vm_ref.heap.weak_maps.get_unchecked_mut(obj.extra as usize) };
        if wm.entries.is_empty() {
            if wm.inline_key == key_bits {
                wm.inline_key = 0;
                wm.inline_val = Value::UNDEFINED;
                return Value::TRUE.bits();
            }
            return Value::FALSE.bits();
        }
        if wm.inline_key == key_bits {
            wm.inline_key = 0;
            wm.inline_val = Value::UNDEFINED;
        }
        Value::from_bool(wm.entries.remove(&key_bits).is_some()).bits()
    }

    extern "C" fn loop_array_buffer_is_view_fn(vm: *const Vm, arg0: u64) -> u64 {
        let Some(oid) = Value::from_bits(arg0).as_obj_id() else {
            return Value::FALSE.bits();
        };
        let vm_ref = unsafe { &*vm };
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        Value::from_bool(matches!(obj.kind, ObjKind::TypedArray | ObjKind::DataView)).bits()
    }

    extern "C" fn loop_array_buffer_is_view_method(
        vm: *const Vm,
        _this: u64,
        arg0: u64,
    ) -> u64 {
        loop_array_buffer_is_view_fn(vm, arg0)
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

    extern "C" fn loop_math_floor_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_floor_fast(arg0)
    }
    extern "C" fn loop_math_floor_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_floor_fast(arg0)
    }

    extern "C" fn loop_math_ceil_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_ceil_fast(arg0)
    }
    extern "C" fn loop_math_ceil_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_ceil_fast(arg0)
    }

    extern "C" fn loop_math_trunc_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_trunc_fast(arg0)
    }
    extern "C" fn loop_math_trunc_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_trunc_fast(arg0)
    }

    extern "C" fn loop_math_round_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_round_fast(arg0)
    }
    extern "C" fn loop_math_round_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_round_fast(arg0)
    }

    extern "C" fn loop_math_abs_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_abs_fast(arg0)
    }
    extern "C" fn loop_math_abs_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_abs_fast(arg0)
    }

    extern "C" fn loop_math_sqrt_fn(_vm: *const Vm, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_sqrt_fast(arg0)
    }
    extern "C" fn loop_math_sqrt_method(_vm: *const Vm, _this: u64, arg0: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_sqrt_fast(arg0)
    }

    extern "C" fn loop_math_imul_fn(_vm: *const Vm, arg0: u64, arg1: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_imul_fast(arg0, arg1)
    }
    extern "C" fn loop_math_imul_method(_vm: *const Vm, _this: u64, arg0: u64, arg1: u64) -> u64 {
        kodra_vm::jit_fastpaths::jit_math_imul_fast(arg0, arg1)
    }

    #[inline(always)]
    fn math_min_max2_fast(arg0: u64, arg1: u64, is_max: bool) -> u64 {
        let v0 = Value::from_bits(arg0);
        let v1 = Value::from_bits(arg1);
        if let (Some(a), Some(b)) = (v0.as_int(), v1.as_int()) {
            let r = if is_max { a.max(b) } else { a.min(b) };
            return Value::from_int(r).bits();
        }
        let Some(a) = v0.as_f64() else {
            return Value::EMPTY.bits();
        };
        let Some(b) = v1.as_f64() else {
            return Value::EMPTY.bits();
        };
        if a.is_nan() || b.is_nan() {
            return Value::NAN.bits();
        }
        let res = if a == 0.0 && b == 0.0 {
            let ab = a.to_bits();
            let bb = b.to_bits();
            f64::from_bits(if is_max { ab & bb } else { ab | bb })
        } else if is_max {
            if a > b { a } else { b }
        } else if a < b {
            a
        } else {
            b
        };
        if res == 0.0 && res.is_sign_negative() {
            (-0.0f64).to_bits()
        } else {
            Value::from_number(res).bits()
        }
    }

    extern "C" fn loop_math_min2_fn(_vm: *const Vm, arg0: u64, arg1: u64) -> u64 {
        math_min_max2_fast(arg0, arg1, false)
    }
    extern "C" fn loop_math_min2_method(_vm: *const Vm, _this: u64, arg0: u64, arg1: u64) -> u64 {
        math_min_max2_fast(arg0, arg1, false)
    }
    extern "C" fn loop_math_max2_fn(_vm: *const Vm, arg0: u64, arg1: u64) -> u64 {
        math_min_max2_fast(arg0, arg1, true)
    }
    extern "C" fn loop_math_max2_method(_vm: *const Vm, _this: u64, arg0: u64, arg1: u64) -> u64 {
        math_min_max2_fast(arg0, arg1, true)
    }

    #[inline(always)]
    fn array_push_slice_fast(vm: *mut Vm, this_bits: u64, vals: &[u64]) -> u64 {
        let Some(oid) = Value::from_bits(this_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let vm_ref = unsafe { &mut *vm };
        if vm_ref.has_sparse_arrays != 0
            || (vm_ref.heap.max_heap_bytes != 0
                && (vm_ref.heap.oom_triggered
                    || vm_ref.heap.allocated_bytes.saturating_mul(2)
                        >= vm_ref.heap.max_heap_bytes))
        {
            return Value::EMPTY.bits();
        }
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Array
            || (obj.flags & (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR)) != 0
        {
            return Value::EMPTY.bits();
        }
        let aid = if obj.extra == EMPTY_ARRAY_HEADER_ID {
            let new_aid = vm_ref
                .heap
                .materialize_empty_array_with_first(oid, Value::from_bits(vals[0]), vals.len());
            let arr = unsafe { vm_ref.heap.arrays.get_unchecked_mut(new_aid as usize) };
            for &vb in &vals[1..] {
                arr.push(Value::from_bits(vb));
            }
            new_aid as usize
        } else {
            let aid_u = obj.extra as usize;
            let arr = unsafe { vm_ref.heap.arrays.get_unchecked_mut(aid_u) };
            for &vb in vals {
                arr.push(Value::from_bits(vb));
            }
            aid_u
        };
        let new_len = unsafe { vm_ref.heap.arrays.get_unchecked(aid) }.len();
        vm_ref.heap.sync_array_header(aid);
        vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
        vm_ref.heap.mark_card_dirty(oid);
        vm_ref.poll_jit_gc_request();
        if new_len <= i32::MAX as usize {
            Value::from_int(new_len as i32).bits()
        } else {
            Value::from_f64(new_len as f64).bits()
        }
    }

    extern "C" fn loop_array_push2_fast(vm: *mut Vm, this_bits: u64, arg0: u64, arg1: u64) -> u64 {
        array_push_slice_fast(vm, this_bits, &[arg0, arg1])
    }

    extern "C" fn loop_array_push3_fast(
        vm: *mut Vm,
        this_bits: u64,
        arg0: u64,
        arg1: u64,
        arg2: u64,
    ) -> u64 {
        array_push_slice_fast(vm, this_bits, &[arg0, arg1, arg2])
    }

    /// Cold O(1) OID-dispatched native / `BoundFn` IC resolver with negative caching:
    /// - Return `1`: fast native installed (`CALL_IC_FLAG_NATIVE | ...`, dispatch via `native_dispatch`).
    /// - Return `2`: `BoundFn` (`bound_args.is_empty()` + clean `Closure` target) installed
    ///   (`CALL_IC_FLAG_BOUND_FN`, `target0 = bound_this`, `chunk0 = target_oid`, dispatch via `bound_dispatch`).
    /// - Return `0`: fallback to `slow_call` — AND any non-fast `NativeFn` / unsupported `BoundFn`
    ///   is negative-cached with `CALL_IC_FLAG_GENERIC_NATIVE` so this resolver NEVER runs twice
    ///   at the same call site!
    #[cold]
    extern "C" fn loop_call_ic_resolve_native(
        vm: *const Vm,
        cell_ptr: *mut LoopCallIcCell,
        callee_bits: u64,
        packed_meta: u32,
    ) -> u32 {
        #[cfg(test)]
        LOOP_CALL_IC_RESOLVE_NATIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cell = unsafe { &mut *cell_ptr };
        if cell.mega != 0 {
            return 0;
        }
        let Some(oid) = Value::from_bits(callee_bits).as_obj_id() else {
            return 0;
        };
        let vm_ref = unsafe { &*vm };
        let cur_gc = vm_ref.heap.total_gc_runs as u64;
        if cell.gc_gen == cur_gc && cell.miss_count >= 12 {
            cell.gc_gen = u64::MAX;
            cell.mega = 1;
            return 0;
        }
        let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };

        // ---- 1. Fast `ObjKind::BoundFn` IC (`fn.bind(thisObj)` with empty `bound_args`) ----
        if hdr.kind == ObjKind::BoundFn {
            if let Some(bf) = vm_ref.heap.bound_fns.get(hdr.extra as usize) {
                if bf.bound_args.is_empty() {
                    if let Some(tobj) = vm_ref.heap.objects.get(bf.target as usize) {
                        if tobj.kind == ObjKind::Closure {
                            if let Some(cd) = vm_ref.heap.closures.get(tobj.extra as usize) {
                                let tchunk = cd.chunk_idx as usize;
                                if let Some(&eflags) = vm_ref.jit_entry_flags.get(tchunk) {
                                    let disallowed = (eflags
                                        & (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN))
                                        != 0;
                                    let this_ok = (eflags
                                        & (JIT_ENTRY_FLAG_STRICT_OR_ARROW
                                            | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL))
                                        != 0
                                        || bf.bound_this.is_obj();
                                    if !disallowed && this_ok {
                                        cell.insert_mru(
                                            cur_gc,
                                            callee_bits,
                                            bf.bound_this.bits(),
                                            bf.target,
                                            CALL_IC_FLAG_BOUND_FN,
                                        );
                                        return 2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Unsupported BoundFn (bound_args, bound native, or sloppy primitive this):
            // negative-cache straight to `slow_call` so this resolver never thrashes!
            cell.insert_mru(
                cur_gc,
                callee_bits,
                0,
                u32::MAX,
                CALL_IC_FLAG_GENERIC_NATIVE,
            );
            return 0;
        }

        if hdr.kind != ObjKind::NativeFn {
            return 0;
        }

        let is_method = (packed_meta >> 8) != 0;
        let argc = (packed_meta & 0xFF) as u8;
        let mut extra_flag: u32 = 0;
        let mut chunk_tag: u32 = u32::MAX;

        // ---- 2. Varargs O(1) OID fast paths (any `argc` `0..=255`) ----
        if oid == vm_ref.orig_date_utc_oid {
            cell.insert_mru(
                cur_gc,
                callee_bits,
                loop_date_utc_varargs as *const () as usize as u64,
                u32::MAX,
                CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_NATIVE_VARARGS,
            );
            return 1;
        }
        if is_method && oid == vm_ref.orig_fn_call_oid {
            cell.insert_mru(
                cur_gc,
                callee_bits,
                kodra_vm::jit_fastpaths::jit_fn_call_fast as *const () as usize as u64,
                u32::MAX,
                CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_NATIVE_VARARGS | INLINE_TAG_FN_CALL,
            );
            return 1;
        }

        // ---- 3. Fixed-arity O(1) OID fast paths ----
        let hit: Option<usize> = if is_method {
            match argc {
                0 => {
                    if oid == vm_ref.orig_array_pop_oid {
                        Some(jit_array_pop_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some(jit_str_char_code_at_method_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_substring_oid {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_substr_oid {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_trim_oid {
                        Some(jit_str_trim_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_to_lower_oid {
                        Some(jit_str_to_lower_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_repeat_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_repeat_fast as *const () as usize)
                    } else if oid == vm_ref.orig_arr_join_oid {
                        Some(loop_arr_join_method as *const () as usize)
                    } else if oid == vm_ref.orig_arr_at_oid {
                        Some(kodra_vm::jit_fastpaths::jit_array_at_fast as *const () as usize)
                    } else if oid == vm_ref.orig_array_slice_oid {
                        Some(kodra_vm::jit_fastpaths::jit_array_slice_fast as *const () as usize)
                    } else if oid == vm_ref.orig_date_get_utc_full_year_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_full_year_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_month_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_month_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_date_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_date_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_hours_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_hours_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_minutes_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_minutes_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_seconds_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_seconds_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_date_get_utc_ms_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_date_get_utc_ms_fast
                                as *const () as usize,
                        )
                    } else {
                        let native_name = vm_ref
                            .heap
                            .native_fns
                            .get(hdr.extra as usize)
                            .map(|nf| nf.name);
                        if let Some(na) = native_name {
                            if vm_ref.interner.resolve(na) == "charAt"
                                && vm_ref.heap.string_proto != INVALID_OBJ
                                && vm_ref.heap.get_own_prop(vm_ref.heap.string_proto, na)
                                    == Some(Value::from_obj_id(oid))
                            {
                                Some(loop_str_char_at_method as *const () as usize)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
                1 => {
                    if oid == vm_ref.orig_array_push_oid {
                        Some(jit_array_push1_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_test_oid {
                        Some(jit_regexp_test_fast as *const () as usize)
                    } else if oid == vm_ref.orig_regexp_exec_oid {
                        extra_flag = REGEXP_EXEC_TAG;
                        Some(jit_regexp_exec_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        extra_flag = INLINE_TAG_CHAR_CODE_AT;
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
                    } else if oid == vm_ref.orig_str_includes_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_includes_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_match_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_match_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_split_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_split1_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_search_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_search_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_repeat_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_repeat_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_substring_oid {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_substr_oid {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_ends_with_oid {
                        Some(jit_str_ends_with_fast as *const () as usize)
                    } else if oid == vm_ref.orig_array_is_array_oid {
                        extra_flag = INLINE_TAG_IS_ARRAY;
                        Some(loop_array_is_array_method as *const () as usize)
                    } else if oid == vm_ref.orig_arr_at_oid {
                        extra_flag = INLINE_TAG_ARR_AT;
                        Some(kodra_vm::jit_fastpaths::jit_array_at_fast as *const () as usize)
                    } else if oid == vm_ref.orig_arr_some_oid {
                        extra_flag = INLINE_TAG_ARR_SOME;
                        Some(kodra_vm::jit_fastpaths::jit_array_some_fast as *const () as usize)
                    } else if oid == vm_ref.orig_arr_join_oid {
                        Some(loop_arr_join_method as *const () as usize)
                    } else if oid == vm_ref.orig_array_slice_oid {
                        Some(kodra_vm::jit_fastpaths::jit_array_slice_fast as *const () as usize)
                    } else if oid == vm_ref.orig_array_includes_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_array_includes1_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_array_index_of_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_array_index_of1_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_num_is_integer_oid {
                        extra_flag = NUM_TAG_IS_INTEGER;
                        Some(loop_num_is_integer_method as *const () as usize)
                    } else if oid == vm_ref.orig_num_is_safe_integer_oid {
                        extra_flag = NUM_TAG_IS_SAFE_INTEGER;
                        Some(loop_num_is_safe_integer_method as *const () as usize)
                    } else if oid == vm_ref.orig_num_is_nan_oid {
                        extra_flag = NUM_TAG_IS_NAN;
                        Some(loop_num_is_nan_method as *const () as usize)
                    } else if oid == vm_ref.orig_num_is_finite_oid {
                        extra_flag = NUM_TAG_IS_FINITE;
                        Some(loop_num_is_finite_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_keys_oid {
                        Some(loop_object_keys_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_values_oid {
                        Some(loop_object_values_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_entries_oid {
                        Some(loop_object_entries_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_create_oid {
                        Some(loop_object_create1_method as *const () as usize)
                    } else if oid == vm_ref.orig_obj_has_own_prop_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_object_has_own_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_obj_get_proto_oid {
                        Some(loop_object_get_proto_method as *const () as usize)
                    } else if oid == vm_ref.orig_reflect_own_keys_oid {
                        Some(loop_reflect_own_keys_method as *const () as usize)
                    } else if oid == vm_ref.orig_weak_map_get_oid {
                        Some(loop_weak_map_get_method as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_U32;
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_U16;
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_I32;
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_F64;
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if oid == vm_ref.orig_math_floor_oid {
                        extra_flag = MATH_TAG_FLOOR;
                        Some(loop_math_floor_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_ceil_oid {
                        extra_flag = MATH_TAG_CEIL;
                        Some(loop_math_ceil_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_trunc_oid {
                        extra_flag = MATH_TAG_TRUNC;
                        Some(loop_math_trunc_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_round_oid {
                        extra_flag = MATH_TAG_ROUND;
                        Some(loop_math_round_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_abs_oid {
                        extra_flag = MATH_TAG_ABS;
                        Some(loop_math_abs_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_sqrt_oid {
                        extra_flag = MATH_TAG_SQRT;
                        Some(loop_math_sqrt_method as *const () as usize)
                    } else {
                        let native_name = vm_ref
                            .heap
                            .native_fns
                            .get(hdr.extra as usize)
                            .map(|nf| nf.name);
                        let callee_val = Value::from_obj_id(oid);
                        if native_name == Some(atoms::HAS)
                            && vm_ref.heap.weak_map_proto != INVALID_OBJ
                            && vm_ref
                                .heap
                                .get_own_prop(vm_ref.heap.weak_map_proto, atoms::HAS)
                                == Some(callee_val)
                        {
                            Some(loop_weak_map_has_method as *const () as usize)
                        } else if let Some(na) = native_name {
                            let nstr = vm_ref.interner.resolve(na);
                            if nstr == "delete"
                                && vm_ref.heap.weak_map_proto != INVALID_OBJ
                                && vm_ref.heap.get_own_prop(vm_ref.heap.weak_map_proto, na)
                                    == Some(callee_val)
                            {
                                Some(loop_weak_map_delete_method as *const () as usize)
                            } else if nstr == "isView"
                                && vm_ref
                                    .interner
                                    .lookup("ArrayBuffer")
                                    .and_then(|ab| vm_ref.get_global(ab))
                                    .and_then(Value::as_obj_id)
                                    .is_some_and(|ab_oid| {
                                        vm_ref.heap.get_own_prop(ab_oid, na) == Some(callee_val)
                                    })
                            {
                                Some(loop_array_buffer_is_view_method as *const () as usize)
                            } else if nstr == "charAt"
                                && vm_ref.heap.string_proto != INVALID_OBJ
                                && vm_ref.heap.get_own_prop(vm_ref.heap.string_proto, na)
                                    == Some(callee_val)
                            {
                                Some(loop_str_char_at_method as *const () as usize)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
                2 => {
                    if oid == vm_ref.orig_array_push_oid {
                        Some(loop_array_push2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_map_set_oid {
                        Some(jit_map_set_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_U32;
                        Some(jit_dv_get_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_uint16_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_U16;
                        Some(jit_dv_get_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_int32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_I32;
                        Some(jit_dv_get_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_get_float64_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_GET_F64;
                        Some(jit_dv_get_float64_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_U32;
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_U16;
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_I32;
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_F64;
                        Some(jit_dv_set_float64_fast as *const () as usize)
                    } else if oid == vm_ref.orig_math_imul_oid {
                        extra_flag = MATH_TAG_IMUL;
                        Some(loop_math_imul_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some(jit_str_slice2_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some(jit_str_index_of_from_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some(jit_str_starts_with_pos_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_includes_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_includes_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_replace_oid {
                        Some(kodra_vm::jit_fastpaths::jit_str_replace_fast as *const () as usize)
                    } else if oid == vm_ref.orig_str_replace_all_oid {
                        Some(
                            kodra_vm::jit_fastpaths::jit_str_replace_all_fast
                                as *const () as usize,
                        )
                    } else if oid == vm_ref.orig_str_substring_oid {
                        Some(loop_str_substring_method as *const () as usize)
                    } else if oid == vm_ref.orig_str_substr_oid {
                        Some(loop_str_substr_method as *const () as usize)
                    } else if oid == vm_ref.orig_array_slice_oid {
                        Some(kodra_vm::jit_fastpaths::jit_array_slice_fast as *const () as usize)
                    } else if oid == vm_ref.orig_object_has_own_oid {
                        Some(loop_object_has_own_method as *const () as usize)
                    } else if oid == vm_ref.orig_object_assign_oid {
                        Some(loop_object_assign2_method as *const () as usize)
                    } else if oid == vm_ref.orig_weak_map_set_oid {
                        Some(loop_weak_map_set_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_min_oid {
                        extra_flag = MATH_TAG_MIN;
                        Some(loop_math_min2_method as *const () as usize)
                    } else if oid == vm_ref.orig_math_max_oid {
                        extra_flag = MATH_TAG_MAX;
                        Some(loop_math_max2_method as *const () as usize)
                    } else {
                        None
                    }
                }
                3 => {
                    if oid == vm_ref.orig_array_push_oid {
                        Some(loop_array_push3_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_U32;
                        Some(jit_dv_set_uint32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_uint16_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_U16;
                        Some(jit_dv_set_uint16_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_int32_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_I32;
                        Some(jit_dv_set_int32_fast as *const () as usize)
                    } else if oid == vm_ref.orig_dv_set_float64_oid {
                        extra_flag = CALL_IC_FLAG_DV_INLINE;
                        chunk_tag = DV_TAG_SET_F64;
                        Some(jit_dv_set_float64_fast as *const () as usize)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else if argc == 1 {
            if oid == vm_ref.orig_array_is_array_oid {
                extra_flag = INLINE_TAG_IS_ARRAY;
                Some(jit_array_is_array_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_keys_oid {
                Some(jit_object_keys_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_values_oid {
                Some(kodra_vm::jit_fastpaths::jit_object_values_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_entries_oid {
                Some(jit_object_entries_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_create_oid {
                Some(kodra_vm::jit_fastpaths::jit_object_create1_fast as *const () as usize)
            } else if oid == vm_ref.orig_obj_get_proto_oid {
                Some(loop_object_get_proto_fast as *const () as usize)
            } else if oid == vm_ref.orig_reflect_own_keys_oid {
                Some(jit_reflect_own_keys_fast as *const () as usize)
            } else if oid == vm_ref.orig_num_is_integer_oid {
                extra_flag = NUM_TAG_IS_INTEGER;
                Some(loop_num_is_integer_fn as *const () as usize)
            } else if oid == vm_ref.orig_num_is_safe_integer_oid {
                extra_flag = NUM_TAG_IS_SAFE_INTEGER;
                Some(loop_num_is_safe_integer_fn as *const () as usize)
            } else if oid == vm_ref.orig_num_is_nan_oid {
                extra_flag = NUM_TAG_IS_NAN;
                Some(loop_num_is_nan_fn as *const () as usize)
            } else if oid == vm_ref.orig_num_is_finite_oid {
                extra_flag = NUM_TAG_IS_FINITE;
                Some(loop_num_is_finite_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_floor_oid {
                extra_flag = MATH_TAG_FLOOR;
                Some(loop_math_floor_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_ceil_oid {
                extra_flag = MATH_TAG_CEIL;
                Some(loop_math_ceil_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_trunc_oid {
                extra_flag = MATH_TAG_TRUNC;
                Some(loop_math_trunc_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_round_oid {
                extra_flag = MATH_TAG_ROUND;
                Some(loop_math_round_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_abs_oid {
                extra_flag = MATH_TAG_ABS;
                Some(loop_math_abs_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_sqrt_oid {
                extra_flag = MATH_TAG_SQRT;
                Some(loop_math_sqrt_fn as *const () as usize)
            } else {
                let callee_val = Value::from_obj_id(oid);
                let native_name = vm_ref
                    .heap
                    .native_fns
                    .get(hdr.extra as usize)
                    .map(|nf| nf.name);
                if let Some(na) = native_name {
                    if vm_ref.interner.resolve(na) == "isView"
                        && vm_ref
                            .interner
                            .lookup("ArrayBuffer")
                            .and_then(|ab| vm_ref.get_global(ab))
                            .and_then(Value::as_obj_id)
                            .is_some_and(|ab_oid| {
                                vm_ref.heap.get_own_prop(ab_oid, na) == Some(callee_val)
                            })
                    {
                        Some(loop_array_buffer_is_view_fn as *const () as usize)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        } else if argc == 2 {
            if oid == vm_ref.orig_math_imul_oid {
                extra_flag = MATH_TAG_IMUL;
                Some(loop_math_imul_fn as *const () as usize)
            } else if oid == vm_ref.orig_object_has_own_oid {
                Some(kodra_vm::jit_fastpaths::jit_object_has_own_fast as *const () as usize)
            } else if oid == vm_ref.orig_object_assign_oid {
                Some(kodra_vm::jit_fastpaths::jit_object_assign2_fast as *const () as usize)
            } else if oid == vm_ref.orig_math_min_oid {
                extra_flag = MATH_TAG_MIN;
                Some(loop_math_min2_fn as *const () as usize)
            } else if oid == vm_ref.orig_math_max_oid {
                extra_flag = MATH_TAG_MAX;
                Some(loop_math_max2_fn as *const () as usize)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(fn_addr) = hit {
            cell.insert_mru(
                cur_gc,
                callee_bits,
                fn_addr as u64,
                chunk_tag,
                CALL_IC_FLAG_NATIVE | extra_flag,
            );
            return 1;
        }

        // Tag `Array.prototype.{every, forEach, map}` (and 2-arg `some`) with
        // `CALL_IC_FLAG_GENERIC_NATIVE | INLINE_TAG_ARR_*` so `arr.length === 0` short-circuits
        // inline in ~8 insns while non-empty arrays go straight to `slow_call` (no thrashing!).
        let mut generic_extra: u32 = 0;
        if is_method && (argc == 1 || argc == 2) {
            if oid == vm_ref.orig_arr_some_oid && argc == 2 {
                generic_extra = INLINE_TAG_ARR_SOME;
            } else if let Some(nf) = vm_ref.heap.native_fns.get(hdr.extra as usize) {
                let faddr = nf.func as usize;
                let hofs = orig_array_hof_ptrs(vm_ref);
                if faddr == hofs.every_fn as usize {
                    generic_extra = INLINE_TAG_ARR_EVERY;
                } else if faddr == hofs.for_each_fn as usize {
                    generic_extra = INLINE_TAG_ARR_FOR_EACH;
                } else if faddr == hofs.map_fn as usize {
                    generic_extra = INLINE_TAG_ARR_MAP;
                }
            }
        }

        // CRITICAL NEGATIVE CACHE: record non-fast `NativeFn` in `LoopCallIcCell` with
        // `CALL_IC_FLAG_GENERIC_NATIVE` so Way 0..3 jumps straight to `slow_call` and NEVER
        // invokes `loop_call_ic_resolve_native` a second time at this call site!
        cell.insert_mru(
            cur_gc,
            callee_bits,
            0,
            u32::MAX,
            CALL_IC_FLAG_GENERIC_NATIVE | generic_extra,
        );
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
        let combined_epoch = vm_ref
            .ic_valid_epoch
            .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
        unsafe { &mut *cell_ptr }.insert_mru(
            kv,
            hdr.shape,
            res == Value::TRUE.bits(),
            combined_epoch,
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
        if (hdr.kind as u8) >= (ObjKind::Proxy as u8) {
            return Value::EMPTY.bits();
        }
        let atom = vm_ref.symbol_key_atom(sym_id);
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if sh.may_have_own_accessor(atom) {
            return Value::EMPTY.bits();
        }
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let cell = unsafe { &mut *cell_ptr };
        cell.cached_sym_id = sym_id;
        cell.cached_atom_id = atom.0;
        if let Some(slot) = vm_ref.heap.shapes.get(hdr.shape).lookup(atom) {
            if (slot as usize) < INLINE_SLOTS {
                let v = hdr.inline_slots[slot as usize];
                if v == Value::EMPTY {
                    return Value::EMPTY.bits();
                }
                cell.insert_mru(
                    vm_ref.ic_valid_epoch,
                    hdr.shape,
                    sym_id,
                    16u32 + (slot as u32) * 8,
                    u32::MAX,
                );
                return v.bits();
            }
            return Value::EMPTY.bits();
        }
        if let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm_ref, hdr.shape, atom) {
            if (slot as usize) < INLINE_SLOTS {
                vm_ref.watch_proto_atom(atom);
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
        let iter_val = Value::from_bits(iter_bits);
        if let Some(oid) = iter_val.as_obj_id() {
            if let Some(hdr) = vm.heap.objects.get(oid as usize) {
                if hdr.kind == ObjKind::Generator {
                    if let Some(step) = vm.try_step_native_gen_iter(oid) {
                        vm.sync_jit_ptrs();
                        return match step {
                            Ok(Some(v)) => {
                                unsafe {
                                    *done_out = Value::FALSE.bits();
                                }
                                v.bits()
                            }
                            Ok(None) => Value::UNDEFINED.bits(),
                            Err(e) => fail(vm, e),
                        };
                    }
                }
            }
        }
        match vm.iter_next(iter_val) {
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
        let mut iter_val = Value::from_bits(iter_bits);
        let Some(iter_oid) = iter_val.as_obj_id() else {
            return 0;
        };
        if vm.heap.objects[iter_oid as usize].kind == ObjKind::Iterator {
            if let kodra_vm::heap::IterKind::Custom { target, .. } =
                vm.heap.iters[vm.heap.objects[iter_oid as usize].extra as usize].kind
            {
                iter_val = Value::from_obj_id(target);
            }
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

    /// Abrupt iterator close invoked while unwinding an exception out of a `for..of` region:
    /// preserves any pending JS exception across the `.return()` call (ECMA-262 §7.4.6).
    extern "C" fn loop_iter_close_abrupt_preserving_exc(
        vm: *mut Vm,
        iter_bits: u64,
        done_bits: u64,
    ) {
        let vm_ref = unsafe { &mut *vm };
        let saved_exc = vm_ref.pending_exception_bits;
        vm_ref.pending_exception_bits = 0;
        let _ = loop_iter_close(vm, iter_bits, done_bits, 1);
        vm_ref.pending_exception_bits = saved_exc;
        vm_ref.sync_jit_ptrs();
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

    /// Per-VM O(1) GC- and checkpoint-safe `sid -> Atom` read-only cache via `Vm::lookup_str_atom_cached`
    /// (zero TLS ABA or `RequestCheckpoint` string-truncation collisions!).
    #[inline]
    fn lookup_str_atom_cached_local(vm_ref: &mut Vm, sid: u32) -> Option<Atom> {
        vm_ref.lookup_str_atom_cached(sid)
    }

    /// Parse canonical 1..=2 digit ASCII array index (`"0".."99"`, never `"00"`/`"01"`).
    #[inline(always)]
    fn parse_small_ascii_array_index(bytes: &[u8]) -> Option<usize> {
        match bytes.len() {
            1 => {
                let d0 = bytes[0].wrapping_sub(b'0');
                (d0 <= 9).then_some(d0 as usize)
            }
            2 => {
                let d0 = bytes[0].wrapping_sub(b'0');
                let d1 = bytes[1].wrapping_sub(b'0');
                (d0 >= 1 && d0 <= 9 && d1 <= 9).then_some((d0 as usize) * 10 + (d1 as usize))
            }
            _ => None,
        }
    }

    extern "C" fn loop_get_str_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopStrElemIcCell,
    ) -> u64 {
        loop_get_str_elem_fill_ic_with_stub(vm, obj_bits, key_bits, cell_ptr, std::ptr::null_mut())
    }

    extern "C" fn loop_get_str_elem_fill_ic_with_stub(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        cell_ptr: *mut LoopStrElemIcCell,
        stub_ptr: *mut StrElemStubEntry,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let Some(sid) = Value::from_bits(key_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let hdr = vm_ref.heap.objects[oid as usize];
        // Fast path: 1–2 digit ASCII numeric-string index on dense `ObjKind::Array` (`arr["0"]`, `arr["12"]`!)
        if hdr.kind == ObjKind::Array {
            if (hdr.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
                && hdr.extra != EMPTY_ARRAY_HEADER_ID
            {
                let bytes = vm_ref.heap.str_ref(sid).as_bytes();
                if let Some(idx) = parse_small_ascii_array_index(bytes) {
                    let arr = unsafe { vm_ref.heap.arrays.get_unchecked(hdr.extra as usize) };
                    if let Some(&v) = arr.get(idx) {
                        if v != Value::EMPTY {
                            return v.bits();
                        }
                    }
                }
            }
            return Value::EMPTY.bits();
        }
        if hdr.kind != ObjKind::Plain {
            return Value::EMPTY.bits();
        }
        let Some(atom) = lookup_str_atom_cached_local(vm_ref, sid) else {
            return Value::EMPTY.bits();
        };
        let sh = vm_ref.heap.shapes.get(hdr.shape);
        if sh.may_have_own_accessor(atom) {
            return Value::EMPTY.bits();
        }
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return Value::EMPTY.bits();
        }
        let Some(slot) = sh.lookup(atom) else {
            return Value::EMPTY.bits();
        };
        let cur_gc = vm_ref.heap.total_gc_runs as u64;
        if (slot as usize) < INLINE_SLOTS {
            let v = hdr.inline_slots[slot as usize];
            if v == Value::EMPTY {
                return Value::EMPTY.bits();
            }
            let enc = 16u32 + (slot as u32) * 8;
            let cell = unsafe { &mut *cell_ptr };
            cell.insert_mru(cur_gc, hdr.shape, sid, enc);
            if !stub_ptr.is_null() {
                let idx = (hdr.shape.wrapping_mul(PROP_STUB_HASH_MULT) ^ sid) & STR_ELEM_STUB_MASK;
                unsafe {
                    *stub_ptr.add(idx as usize) = StrElemStubEntry {
                        shape_id: hdr.shape,
                        str_id: sid,
                        enc,
                        gc_gen: cur_gc as u32,
                    };
                }
            }
            return v.bits();
        }
        let ov_idx = (slot as usize) - INLINE_SLOTS;
        if hdr.overflow != NO_OVERFLOW {
            if let Some(ov) = vm_ref.heap.overflow_slots.get(hdr.overflow as usize) {
                if let Some(&v) = ov.get(ov_idx) {
                    if v == Value::EMPTY {
                        return Value::EMPTY.bits();
                    }
                    let enc = 0x8000_0000 | ((ov_idx as u32) * 8);
                    let cell = unsafe { &mut *cell_ptr };
                    cell.insert_mru(cur_gc, hdr.shape, sid, enc);
                    if !stub_ptr.is_null() {
                        let idx = (hdr.shape.wrapping_mul(PROP_STUB_HASH_MULT) ^ sid)
                            & STR_ELEM_STUB_MASK;
                        unsafe {
                            *stub_ptr.add(idx as usize) = StrElemStubEntry {
                                shape_id: hdr.shape,
                                str_id: sid,
                                enc,
                                gc_gen: cur_gc as u32,
                            };
                        }
                    }
                    return v.bits();
                }
            }
        }
        Value::EMPTY.bits()
    }

    /// Sound `SetElem` slow-path helper for `loop_compiler`:
    /// When `vm.array_or_obj_proto_has_accessor` is set and the target is a dense `Array`
    /// with a hole (`Value::EMPTY`) at integer index `idx`, route directly to `vm.set_elem`
    /// so inherited `Array.prototype`/`Object.prototype` numeric setters are ALWAYS invoked
    /// (bypassing `jit_helpers::jit_set_elem`'s fast dense-array overwrite).
    /// Otherwise delegate straight to `jit_helpers::jit_set_elem`.
    extern "C" fn loop_set_elem_slow(vm: *mut Vm, obj: u64, key: u64, val: u64) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        if vm_ref.array_or_obj_proto_has_accessor {
            let obj_val = Value::from_bits(obj);
            let key_val = Value::from_bits(key);
            if let Some(oid) = obj_val.as_obj_id() {
                if let Some(&o) = vm_ref.heap.objects.get(oid as usize) {
                    if o.kind == ObjKind::Array {
                        if let Some(idx) = key_val.as_int() {
                            if idx >= 0 {
                                let arr = &vm_ref.heap.arrays[o.extra as usize];
                                if (idx as usize) < arr.len()
                                    && arr[idx as usize] == Value::EMPTY
                                {
                                    let res = vm_ref.set_elem(
                                        obj_val,
                                        key_val,
                                        Value::from_bits(val),
                                    );
                                    vm_ref.sync_jit_ptrs();
                                    return match res {
                                        Ok(()) => 0,
                                        Err(exc) => {
                                            vm_ref.pending_exception_bits = exc.bits();
                                            JIT_EXCEPTION_BITS
                                        }
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
        jit_helpers::jit_set_elem(vm, obj, key, val)
    }

    extern "C" fn loop_set_str_elem_fill_ic(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        val_bits: u64,
        cell_ptr: *mut LoopSetStrElemIcCell,
    ) -> u64 {
        loop_set_str_elem_fill_ic_with_stub(
            vm,
            obj_bits,
            key_bits,
            val_bits,
            cell_ptr,
            std::ptr::null_mut(),
        )
    }

    extern "C" fn loop_set_str_elem_fill_ic_with_stub(
        vm: *mut Vm,
        obj_bits: u64,
        key_bits: u64,
        val_bits: u64,
        cell_ptr: *mut LoopSetStrElemIcCell,
        stub_ptr: *mut SetStrElemStubEntry,
    ) -> u64 {
        // Fast path: 1–2 digit ASCII numeric-string write on clean dense `ObjKind::Array` (`arr["0"] = v`)
        {
            let vm_ref = unsafe { &mut *vm };
            if !vm_ref.array_or_obj_proto_has_accessor && vm_ref.has_sparse_arrays == 0 {
                if let (Some(oid), Some(sid)) = (
                    Value::from_bits(obj_bits).as_obj_id(),
                    Value::from_bits(key_bits).as_str_id(),
                ) {
                    let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
                    if hdr.kind == ObjKind::Array
                        && (hdr.flags & (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR)) == 0
                        && hdr.extra != EMPTY_ARRAY_HEADER_ID
                    {
                        let bytes = vm_ref.heap.str_ref(sid).as_bytes();
                        if let Some(idx) = parse_small_ascii_array_index(bytes) {
                            let extra = hdr.extra as usize;
                            let val = Value::from_bits(val_bits);
                            let cur_len =
                                unsafe { vm_ref.heap.arrays.get_unchecked(extra) }.len();
                            if idx < cur_len {
                                let arr =
                                    unsafe { vm_ref.heap.arrays.get_unchecked_mut(extra) };
                                if arr[idx] != Value::EMPTY {
                                    arr[idx] = val;
                                    vm_ref.heap.write_barrier_obj(oid, val);
                                    return 0;
                                }
                            } else if idx == cur_len
                                && (hdr.flags & FLAG_NON_EXTENSIBLE) == 0
                                && vm_ref.heap.shapes.get(hdr.shape).proto
                                    == vm_ref.heap.array_proto
                                && !vm_ref.heap.shapes.get(hdr.shape).has_own_accessor
                            {
                                unsafe { vm_ref.heap.arrays.get_unchecked_mut(extra) }.push(val);
                                vm_ref.heap.sync_array_header(extra);
                                vm_ref.array_headers_ptr = vm_ref.heap.array_headers.as_ptr();
                                vm_ref.heap.write_barrier_obj(oid, val);
                                vm_ref.poll_jit_gc_request();
                                return 0;
                            }
                        }
                    }
                }
            }
        }
        let pre_info = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(obj_bits).as_obj_id().and_then(|oid| {
                let sid = Value::from_bits(key_bits).as_str_id()?;
                let hdr = vm_ref.heap.objects.get(oid as usize)?;
                (hdr.kind == ObjKind::Plain && (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) == 0)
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
        if oid == vm_ref.global_obj
            || hdr.kind != ObjKind::Plain
            || (hdr.flags & SET_PROP_FORBIDDEN_FLAGS) != 0
        {
            return res;
        }
        if vm_ref.heap.str_ref(sid) == "__proto__" {
            return res;
        }
        let Some(atom) = lookup_str_atom_cached_local(vm_ref, sid) else {
            return res;
        };
        if !vm_ref.heap.accessors.is_empty() && vm_ref.heap.accessors.contains_key(&(oid, atom)) {
            return res;
        }
        let cell = unsafe { &mut *cell_ptr };
        let cur_epoch = vm_ref
            .proto_epoch
            .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
        if hdr.shape == old_shape {
            let sh = vm_ref.heap.shapes.get(hdr.shape);
            if !sh.may_have_own_accessor(atom) {
                if let Some(slot) = sh.lookup(atom) {
                    if sh.is_writable(slot) {
                        let enc = if (slot as usize) < INLINE_SLOTS {
                            16u32 + (slot as u32) * 8
                        } else {
                            0x8000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell.insert_mru(cur_epoch, old_shape, sid, enc, old_shape);
                        if !stub_ptr.is_null() {
                            let idx = (old_shape.wrapping_mul(PROP_STUB_HASH_MULT) ^ sid)
                                & SET_STR_ELEM_STUB_MASK;
                            unsafe {
                                *stub_ptr.add(idx as usize) = SetStrElemStubEntry {
                                    shape_id: old_shape,
                                    str_id: sid,
                                    enc,
                                    new_shape: old_shape,
                                    valid_epoch: cur_epoch,
                                    _pad: 0,
                                };
                            }
                        }
                    }
                }
            }
        } else {
            let old_sh = vm_ref.heap.shapes.get(old_shape);
            let new_sh = vm_ref.heap.shapes.get(hdr.shape);
            if !old_sh.may_have_own_accessor(atom)
                && !new_sh.may_have_own_accessor(atom)
                && old_sh.proto == new_sh.proto
                && old_sh.lookup(atom).is_none()
                && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
            {
                if let Some(slot) = new_sh.lookup(atom) {
                    if new_sh.is_writable(slot)
                        && (slot as usize) == old_sh.prop_order.len()
                        && hdr.slot_len == (slot as u16) + 1
                        && proto_chain_clean_for_transition(vm_ref, old_shape, atom)
                    {
                        vm_ref.watch_proto_atom(atom);
                        let is_inline = (slot as usize) < INLINE_SLOTS;
                        let enc = if is_inline {
                            0x4000_0000 | (16u32 + (slot as u32) * 8)
                        } else {
                            0xC000_0000 | (((slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell.insert_mru(cur_epoch, old_shape, sid, enc, hdr.shape);
                        if !stub_ptr.is_null() {
                            let idx = (old_shape.wrapping_mul(PROP_STUB_HASH_MULT) ^ sid)
                                & SET_STR_ELEM_STUB_MASK;
                            unsafe {
                                *stub_ptr.add(idx as usize) = SetStrElemStubEntry {
                                    shape_id: old_shape,
                                    str_id: sid,
                                    enc,
                                    new_shape: hdr.shape,
                                    valid_epoch: cur_epoch,
                                    _pad: 0,
                                };
                            }
                        }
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
        let Some(keys_len) = vm_ref
            .program
            .chunks
            .get(chunk_idx as usize)
            .and_then(|c| c.obj_site_keys_opt(site_idx as usize))
            .map(|k| k.len())
        else {
            return u32::MAX;
        };
        if keys_len != count_u {
            return u32::MAX;
        }
        let mut shape = vm_ref.program.chunks[chunk_idx as usize].obj_site_cached_shape(site_idx as usize);
        if shape == u32::MAX {
            shape = {
                let keys = &vm_ref.program.chunks[chunk_idx as usize].shared.obj_site_keys[site_idx as usize];
                vm_ref
                    .heap
                    .shapes
                    .shape_for_keys(vm_ref.heap.object_proto, keys)
            };
            vm_ref.program.chunks[chunk_idx as usize].set_obj_site_cached_shape(site_idx as usize, shape);
        }
        let sh = vm_ref.heap.shapes.get(shape);
        let keys = &vm_ref.program.chunks[chunk_idx as usize].shared.obj_site_keys[site_idx as usize];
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
        let oid = vm_ref.heap.alloc_closure_from_slice(target_chunk, &[]);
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
        let uv_len = tch.upvalues.len();
        let oid = if uv_len <= 16 {
            let mut stack_uvs = [0u32; 16];
            for (dst, &d) in stack_uvs.iter_mut().zip(tch.upvalues.iter()) {
                debug_assert!(!d.is_local && !vm_ref.jit_closure_uv_ptr.is_null());
                *dst = unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) };
            }
            vm_ref
                .heap
                .alloc_closure_from_slice(target_chunk, &stack_uvs[..uv_len])
        } else {
            let mut uvs = Vec::with_capacity(uv_len);
            for &d in &tch.upvalues {
                debug_assert!(!d.is_local && !vm_ref.jit_closure_uv_ptr.is_null());
                uvs.push(unsafe { *vm_ref.jit_closure_uv_ptr.add(d.index as usize) });
            }
            vm_ref.heap.alloc_closure_from_slice(target_chunk, &uvs)
        };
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
        let uv_len = tch.upvalues.len();
        let oid = if uv_len <= 16 {
            let mut stack_uvs = [0u32; 16];
            for i in 0..uv_len {
                let d = vm_ref.program.chunks[target_chunk as usize].upvalues[i];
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
                stack_uvs[i] = uv_id;
            }
            vm_ref
                .heap
                .alloc_closure_from_slice(target_chunk, &stack_uvs[..uv_len])
        } else {
            let mut uvs = Vec::with_capacity(uv_len);
            for i in 0..uv_len {
                let d = vm_ref.program.chunks[target_chunk as usize].upvalues[i];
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
            vm_ref.heap.alloc_closure_from_slice(target_chunk, &uvs)
        };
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
        let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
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
        let res = jit_helpers::jit_set_global_checked(vm, atom_raw, val_bits, is_strict);
        vm_ref.sync_jit_ptrs();
        res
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

    /// Cold sync-back after a materialized SROA object returns from a guard-missed call:
    /// reads each field `obj_sites[site_idx].keys[k]` from `obj_bits` back into `scalar_out[k]`.
    #[cold]
    extern "C" fn loop_sroa_sync_back(
        vm: *mut Vm,
        obj_bits: u64,
        chunk_idx: u32,
        site_idx: u32,
        scalar_out: *mut u64,
        field_count: u32,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let obj_val = Value::from_bits(obj_bits);
        let keys: [Atom; 4] = {
            let site_keys = vm_ref.program.chunks[chunk_idx as usize].obj_site_keys(site_idx as usize);
            let mut ks = [atoms::LENGTH; 4];
            let n = (field_count as usize).min(4).min(site_keys.len());
            for i in 0..n {
                ks[i] = site_keys[i];
            }
            ks
        };
        let n = (field_count as usize).min(4);
        for (i, &atom) in keys.iter().enumerate().take(n) {
            let key_name = vm_ref.interner.resolve(atom).to_string();
            match vm_ref.get_prop_str(obj_val, &key_name) {
                Ok(v) => unsafe {
                    *scalar_out.add(i) = v.bits();
                },
                Err(e) => {
                    vm_ref.sync_jit_ptrs();
                    return fail(vm_ref, e);
                }
            }
        }
        vm_ref.sync_jit_ptrs();
        Value::UNDEFINED.bits()
    }

    fn orig_regexp_li_accessors(vm: &Vm) -> (NativeFnPtr, NativeFnPtr) {
        static PTRS: std::sync::OnceLock<(NativeFnPtr, NativeFnPtr)> = std::sync::OnceLock::new();
        *PTRS.get_or_init(|| {
            let extract = |v: &Vm| -> Option<(NativeFnPtr, NativeFnPtr)> {
                let acc = v.heap.accessors.get(&(v.heap.regexp_proto, atoms::LAST_INDEX))?;
                let get_oid = acc.getter.and_then(Value::as_obj_id)?;
                let set_oid = acc.setter.and_then(Value::as_obj_id)?;
                let gobj = v.heap.objects.get(get_oid as usize)?;
                let sobj = v.heap.objects.get(set_oid as usize)?;
                if gobj.kind != ObjKind::NativeFn || sobj.kind != ObjKind::NativeFn {
                    return None;
                }
                Some((
                    v.heap.native_fns.get(gobj.extra as usize)?.func,
                    v.heap.native_fns.get(sobj.extra as usize)?.func,
                ))
            };
            if vm.proto_epoch == 1 {
                if let Some(p) = extract(vm) {
                    return p;
                }
            }
            let fresh = Vm::new();
            extract(&fresh).expect("fresh Vm RegExp.prototype.lastIndex accessor")
        })
    }

    /// TLS-cached clean `RegExp.prototype` check (keyed by `(vm_instance_id, proto_epoch)`).
    #[inline]
    fn check_clean_regexp_proto(vm_ref: &Vm) -> bool {
        thread_local! {
            static CACHE: std::cell::Cell<(u64, u64, bool)> =
                const { std::cell::Cell::new((0, u64::MAX, false)) };
        }
        let addr = vm_ref.vm_instance_id;
        let epoch = vm_ref.proto_epoch;
        let cached = CACHE.with(|c| c.get());
        if cached.0 == addr && cached.1 == epoch {
            return cached.2;
        }
        let rp = vm_ref.heap.regexp_proto;
        let op = vm_ref.heap.object_proto;
        let (li_get, li_set) = orig_regexp_li_accessors(vm_ref);
        let is_fn = |val: Option<Value>, target: NativeFnPtr| -> bool {
            val.and_then(Value::as_obj_id).is_some_and(|oid| {
                let o = vm_ref.heap.objects[oid as usize];
                o.kind == ObjKind::NativeFn
                    && std::ptr::fn_addr_eq(vm_ref.heap.native_fns[o.extra as usize].func, target)
            })
        };
        let clean = rp != INVALID_OBJ
            && op != INVALID_OBJ
            && vm_ref.orig_regexp_exec_oid != INVALID_OBJ
            && vm_ref.heap.is_proto(rp)
            && vm_ref.heap.is_proto(op)
            && vm_ref.heap.get_proto(rp) == op
            && vm_ref.heap.get_proto(op) == INVALID_OBJ
            && !vm_ref.heap.accessors.contains_key(&(rp, atoms::EXEC))
            && !vm_ref.heap.accessors.contains_key(&(op, atoms::EXEC))
            && !vm_ref.heap.accessors.contains_key(&(op, atoms::LAST_INDEX))
            && vm_ref
                .heap
                .accessors
                .get(&(rp, atoms::LAST_INDEX))
                .is_some_and(|acc| is_fn(acc.getter, li_get) && is_fn(acc.setter, li_set))
            && vm_ref
                .heap
                .get_own_prop(rp, atoms::EXEC)
                .and_then(Value::as_obj_id)
                == Some(vm_ref.orig_regexp_exec_oid);
        CACHE.with(|c| c.set((addr, epoch, clean)));
        clean
    }

    /// Zero-alloc `re.exec(str)` stack-span fast path for `VirtualMatch`:
    /// identical to `jit_regexp_exec_spans_fast` EXCEPT permits `c.has_named_groups()` (since
    /// `VirtualMatch` statically proves `m.groups` is never accessed!) and supports up to 32 captures.
    extern "C" fn loop_regexp_exec_spans_fast(
        vm: *mut Vm,
        re_bits: u64,
        str_bits: u64,
        caps_out: *mut i32,
        max_caps: u32,
    ) -> i32 {
        if caps_out.is_null() {
            return -2;
        }
        let (Some(re_oid), Some(str_sid)) = (
            Value::from_bits(re_bits).as_obj_id(),
            Value::from_bits(str_bits).as_str_id(),
        ) else {
            return -2;
        };
        let vm_ref = unsafe { &mut *vm };
        if vm_ref.heap.max_regexp_steps != 0 || vm_ref.sandbox.config.timeout_ms.is_some() {
            return -2;
        }
        let obj = unsafe { *vm_ref.heap.objects.get_unchecked(re_oid as usize) };
        if obj.kind != ObjKind::RegExp
            || obj.shape != vm_ref.heap.regexp_root_shape
            || (obj.flags & (FLAG_HAS_OWN_META | FLAG_FROZEN)) != 0
        {
            return -2;
        }
        if !check_clean_regexp_proto(vm_ref) {
            return -2;
        }
        let js = unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) };
        if !js.is_ascii_fast() {
            return -2;
        }
        let ex = obj.extra as usize;
        if !vm_ref.heap.has_regexp_compiled(ex) && vm_ref.heap.populate_regexp_compiled(ex).is_err()
        {
            return -2;
        }
        let max_slots = (max_caps as usize).saturating_mul(2);
        let caps_slice = unsafe { std::slice::from_raw_parts_mut(caps_out, max_slots) };
        let (update_li, slots_written) = {
            let c = unsafe {
                vm_ref
                    .heap
                    .regexp_compiled
                    .get_unchecked(ex)
                    .as_ref()
                    .unwrap_unchecked()
            };
            if c.flags.has_indices {
                return -2;
            }
            let needed_slots = (1 + c.num_captures) * 2;
            if needed_slots > max_slots {
                return -2;
            }
            let s_bytes =
                unsafe { vm_ref.heap.strings.get_unchecked(str_sid as usize) }.as_bytes();
            if s_bytes.len() > i32::MAX as usize {
                return -2;
            }
            let stored_li = unsafe { vm_ref.heap.regexps.get_unchecked(ex) }.last_index;
            let global = c.flags.global;
            let sticky = c.flags.sticky;
            let li = if global || sticky { stored_li } else { 0 };
            let slots = if li <= s_bytes.len() {
                c.exec_ascii_spans_fast(s_bytes, li, &mut caps_slice[..needed_slots])
            } else {
                None
            };
            (global || sticky, slots)
        };
        let Some(slots) = slots_written else {
            if update_li {
                unsafe { vm_ref.heap.regexps.get_unchecked_mut(ex) }.last_index = 0;
            }
            return -1;
        };
        if update_li {
            unsafe { vm_ref.heap.regexps.get_unchecked_mut(ex) }.last_index =
                caps_slice[1] as usize;
        }
        (slots / 2) as i32
    }

    // ---- Derived Class Constructor & `super(...)` Helpers ----

    #[cold]
    extern "C" fn loop_throw_this_uninit(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_reference_error(
            "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
        );
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_super_twice(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_reference_error("Super constructor may only be called once");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    #[cold]
    extern "C" fn loop_throw_derived_return_type(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let err = vm.throw_type_error("Derived constructors may only return object or undefined");
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    extern "C" fn loop_load_super_ctor(vm: *mut Vm) -> u64 {
        let vm_ref = unsafe { &*vm };
        let coid = vm_ref.jit_closure_obj;
        if coid == INVALID_OBJ {
            return Value::UNDEFINED.bits();
        }
        let proto = vm_ref.heap.get_proto(coid);
        if proto != INVALID_OBJ {
            Value::from_obj_id(proto).bits()
        } else {
            Value::NULL.bits()
        }
    }

    #[inline]
    fn resolve_clean_new_target_proto_local(vm_ref: &Vm, nt_oid: u32) -> Option<u32> {
        let obj = *vm_ref.heap.objects.get(nt_oid as usize)?;
        if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind == ObjKind::Proxy {
            return None;
        }
        let sh = vm_ref.heap.shapes.get(obj.shape);
        if sh.may_have_own_accessor(atoms::PROTOTYPE) {
            return None;
        }
        let slot = sh.lookup(atoms::PROTOTYPE)?;
        let val = vm_ref.heap.get_slot(nt_oid, slot);
        let poid = val.as_obj_id()?;
        let pobj = *vm_ref.heap.objects.get(poid as usize)?;
        if (pobj.flags & FLAG_GC_FREE) != 0 {
            return None;
        }
        Some(poid)
    }

    fn loop_super_construct_with_ic(
        vm: *mut Vm,
        cell_ptr: *mut LoopSuperIcCell,
        super_ctor_bits: u64,
        new_target_bits: u64,
        args_ptr: *const u64,
        argc: u32,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let cell = unsafe { &mut *cell_ptr };
        let is_fused = super_ctor_bits == Value::EMPTY.bits();

        if vm_ref.jit_enabled
            && vm_ref.heap.max_heap_bytes == 0
            && vm_ref.jit_depth > 0
            && vm_ref.jit_depth < 1024
            && vm_ref.jit_depth < vm_ref.effective_max_call_depth
            && unsafe { (*vm_ref.interrupt_word_ptr).load(std::sync::atomic::Ordering::Relaxed) }
                == 0
            && cell.epoch == vm_ref.ic_valid_epoch
        {
            if let Some(nt_oid) = Value::from_bits(new_target_bits).as_obj_id() {
                let key_lo_opt = if is_fused {
                    let coid = vm_ref.jit_closure_obj;
                    (coid != INVALID_OBJ).then_some(coid)
                } else {
                    Value::from_bits(super_ctor_bits).as_obj_id()
                };
                if let Some(key_lo) = key_lo_opt {
                    let key = ((nt_oid as u64) << 32) | (key_lo as u64);
                    let hit = if cell.key0 == key {
                        Some((cell.target0, cell.chunk0, cell.mode0))
                    } else if cell.key1 == key {
                        Some((cell.target1, cell.chunk1, cell.mode1))
                    } else {
                        None
                    };
                    if let Some((target, super_chunk, mode_flags)) = hit {
                        if let Some(jit_fn) = vm_ref
                            .jit_entries
                            .get(super_chunk as usize)
                            .copied()
                            .flatten()
                        {
                            let super_oid = target as u32;
                            let cid = unsafe {
                                vm_ref.heap.objects.get_unchecked(super_oid as usize).extra as usize
                            };
                            let prev_cobj = vm_ref.jit_closure_obj;
                            let prev_uv = vm_ref.jit_closure_uv_ptr;
                            let prev_nt = vm_ref.current_new_target;
                            vm_ref.jit_closure_obj = super_oid;
                            vm_ref.jit_closure_uv_ptr = unsafe {
                                vm_ref.heap.closures.get_unchecked(cid).upvalues.as_ptr()
                            };
                            vm_ref.current_new_target = Value::from_bits(new_target_bits);
                            vm_ref.pending_exception_bits = 0;
                            vm_ref.jit_depth += 1;
                            vm_ref.jit_stats.jit_entry_calls += 1;

                            let ret_bits = if mode_flags == 1 {
                                let inst_shape = (target >> 32) as u32;
                                let inst = vm_ref.heap.alloc_obj(
                                    inst_shape,
                                    ObjKind::Plain,
                                    kodra_vm::heap::NO_EXTRA,
                                );
                                let inst_val = Value::from_obj_id(inst);
                                vm_ref.objects_ptr = vm_ref.heap.objects.as_ptr();
                                vm_ref.objects_len = vm_ref.heap.objects.len();

                                let r = jit_fn(vm, inst_val.bits(), args_ptr, argc);
                                vm_ref.jit_depth -= 1;
                                vm_ref.current_new_target = prev_nt;
                                vm_ref.jit_closure_obj = prev_cobj;
                                vm_ref.jit_closure_uv_ptr = prev_uv;
                                vm_ref.poll_jit_gc_request();
                                if r == JIT_EXCEPTION_BITS {
                                    return JIT_EXCEPTION_BITS;
                                }
                                if Value::from_bits(r).is_obj() {
                                    r
                                } else {
                                    inst_val.bits()
                                }
                            } else {
                                let r = jit_fn(vm, Value::EMPTY.bits(), args_ptr, argc);
                                vm_ref.jit_depth -= 1;
                                vm_ref.current_new_target = prev_nt;
                                vm_ref.jit_closure_obj = prev_cobj;
                                vm_ref.jit_closure_uv_ptr = prev_uv;
                                r
                            };
                            return ret_bits;
                        }
                    }
                }
            }
        }

        let ctor_oid = vm_ref.jit_closure_obj;
        let super_ctor_val = if is_fused {
            if ctor_oid == INVALID_OBJ {
                Value::UNDEFINED
            } else {
                let p = vm_ref.heap.get_proto(ctor_oid);
                if p != INVALID_OBJ {
                    Value::from_obj_id(p)
                } else {
                    Value::NULL
                }
            }
        } else {
            Value::from_bits(super_ctor_bits)
        };
        let args: &[Value] = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        let nt_val = Value::from_bits(new_target_bits);
        let res = vm_ref.construct_value_with_new_target(super_ctor_val, args, nt_val);
        vm_ref.sync_jit_ptrs();
        let out_val = match res {
            Ok(v) => v,
            Err(e) => return fail(vm_ref, e),
        };

        if let (Some(super_oid), Some(nt_oid)) = (super_ctor_val.as_obj_id(), nt_val.as_obj_id()) {
            let super_obj = vm_ref.heap.objects[super_oid as usize];
            if super_obj.kind == ObjKind::Closure && super_obj.extra != kodra_vm::heap::NO_EXTRA {
                let cidx = vm_ref.heap.closures[super_obj.extra as usize].chunk_idx as usize;
                let (elig, is_derived_super) = {
                    let ch = &vm_ref.program.chunks[cidx];
                    (
                        !ch.is_generator && !ch.is_arrow && !ch.is_async && !ch.is_method,
                        ch.is_derived_ctor,
                    )
                };
                if elig && vm_ref.jit_entries.get(cidx).copied().flatten().is_some() {
                    let key_lo_ok = if is_fused {
                        ctor_oid != INVALID_OBJ
                            && vm_ref.heap.objects[ctor_oid as usize].kind == ObjKind::Closure
                            && vm_ref.heap.get_proto(ctor_oid) == super_oid
                    } else {
                        true
                    };
                    if key_lo_ok {
                        let key_lo = if is_fused { ctor_oid } else { super_oid };
                        let key = ((nt_oid as u64) << 32) | (key_lo as u64);
                        if is_derived_super {
                            if is_fused {
                                vm_ref.heap.mark_as_proto(ctor_oid);
                            }
                            let target = ((u32::MAX as u64) << 32) | (super_oid as u64);
                            cell.insert_mru(vm_ref.ic_valid_epoch, key, target, cidx as u32, 2);
                        } else if let Some(proto_oid) =
                            resolve_clean_new_target_proto_local(vm_ref, nt_oid)
                        {
                            if is_fused {
                                vm_ref.heap.mark_as_proto(ctor_oid);
                            }
                            vm_ref.heap.mark_as_proto(nt_oid);
                            vm_ref.heap.mark_as_proto(proto_oid);
                            let inst_shape = vm_ref.heap.shapes.root_for_proto(proto_oid);
                            let target = ((inst_shape as u64) << 32) | (super_oid as u64);
                            cell.insert_mru(vm_ref.ic_valid_epoch, key, target, cidx as u32, 1);
                        }
                    }
                }
            }
        }
        out_val.bits()
    }

    extern "C" fn loop_super_call_spread(
        vm: *mut Vm,
        cell_ptr: *mut LoopSuperIcCell,
        callee_bits: u64,
        args_arr_bits: u64,
        new_target_bits: u64,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        if vm_ref.proto_epoch == vm_ref.array_iter_clean_epoch && vm_ref.has_sparse_arrays == 0 {
            if let Some(arr_oid) = Value::from_bits(args_arr_bits).as_obj_id() {
                let arr_obj = vm_ref.heap.objects[arr_oid as usize];
                if arr_obj.kind == ObjKind::Array
                    && arr_obj.extra != kodra_vm::heap::NO_EXTRA
                    && (arr_obj.flags & (FLAG_IS_ITERATOR | FLAG_HAS_OWN_META)) == 0
                    && vm_ref.heap.get_proto(arr_oid) == vm_ref.heap.array_proto
                {
                    let arr = &vm_ref.heap.arrays[arr_obj.extra as usize];
                    let len = arr.len();
                    if len <= 8 && !arr.contains(&Value::EMPTY) {
                        let mut stack_args = [0u64; 8];
                        for (dst, &v) in stack_args.iter_mut().zip(arr.iter()) {
                            *dst = v.bits();
                        }
                        return loop_super_construct_with_ic(
                            vm,
                            cell_ptr,
                            callee_bits,
                            new_target_bits,
                            stack_args.as_ptr(),
                            len as u32,
                        );
                    }
                }
            }
        }
        let collected = match vm_ref.collect_strict_iterable(Value::from_bits(args_arr_bits)) {
            Ok(v) => v,
            Err(e) => {
                vm_ref.sync_jit_ptrs();
                return fail(vm_ref, e);
            }
        };
        loop_super_construct_with_ic(
            vm,
            cell_ptr,
            callee_bits,
            new_target_bits,
            collected.as_ptr() as *const u64,
            collected.len() as u32,
        )
    }

    /// Wrapper over `jit_construct_fill_ic_with_uv` that also sets `direct_ok = 2` for compiled
    /// derived class constructors (with or without upvalues!) so `new Derived(...)` stays 100% JIT-to-JIT!
    extern "C" fn loop_construct_fill_ic_with_uv(
        vm: *mut Vm,
        cell: *mut ConstructIcCell,
        callee_bits: u64,
        args_ptr: *const u64,
        argc: u32,
        site: u64,
    ) -> u64 {
        let is_derived_closure = {
            let vm_ref = unsafe { &*vm };
            Value::from_bits(callee_bits).as_obj_id().and_then(|oid| {
                let obj = vm_ref.heap.objects.get(oid as usize)?;
                if obj.kind != ObjKind::Closure || obj.extra == kodra_vm::heap::NO_EXTRA {
                    return None;
                }
                let cidx = vm_ref.heap.closures[obj.extra as usize].chunk_idx as usize;
                let ch = vm_ref.program.chunks.get(cidx)?;
                ch.is_derived_ctor.then_some((oid, cidx))
            })
        };
        let Some((ctor_oid, cidx)) = is_derived_closure else {
            return jit_construct_fill_ic_with_uv(vm, cell, callee_bits, args_ptr, argc, site);
        };
        let res = jit_helpers::jit_construct_at(vm, callee_bits, args_ptr, argc, site);
        if res == JIT_EXCEPTION_BITS {
            return res;
        }
        let vm_ref = unsafe { &mut *vm };
        let eligible_direct = {
            let ch = &vm_ref.program.chunks[cidx];
            ch.is_derived_ctor
                && !ch.is_generator
                && !ch.is_arrow
                && !ch.is_async
                && !ch.is_method
                && vm_ref.jit_entries.get(cidx).copied().flatten().is_some()
        };
        if eligible_direct {
            let cell_ref = unsafe { &mut *cell };
            cell_ref.ctor_oid = ctor_oid;
            cell_ref.instance_shape = u32::MAX;
            cell_ref.ctor_chunk_idx = cidx as u32;
            cell_ref.direct_ok = 2;
            cell_ref.epoch = vm_ref.ic_valid_epoch;
        }
        res
    }

    // ---- Wave 3 Helpers: Array HOF Native Ptrs, String Switch Table Init, Fused RegExp & Spread ----

    struct OrigArrayHofPtrs {
        every_fn: NativeFnPtr,
        for_each_fn: NativeFnPtr,
        map_fn: NativeFnPtr,
        array_ctor_fn: NativeFnPtr,
        species_getter_fn: NativeFnPtr,
    }

    fn orig_array_hof_ptrs(vm: &Vm) -> &'static OrigArrayHofPtrs {
        static PTRS: std::sync::OnceLock<OrigArrayHofPtrs> = std::sync::OnceLock::new();
        PTRS.get_or_init(|| {
            let extract_readonly = |v: &Vm| -> Option<OrigArrayHofPtrs> {
                let lookup = |name: &str| -> Option<NativeFnPtr> {
                    let a = v.interner.lookup(name)?;
                    let oid = v.heap.get_own_prop(v.heap.array_proto, a).and_then(Value::as_obj_id)?;
                    let obj = v.heap.objects.get(oid as usize)?;
                    if obj.kind != ObjKind::NativeFn {
                        return None;
                    }
                    Some(v.heap.native_fns.get(obj.extra as usize)?.func)
                };
                let array_ctor_oid = v
                    .heap
                    .get_own_prop(v.heap.array_proto, atoms::CONSTRUCTOR)
                    .and_then(Value::as_obj_id)?;
                let ctor_obj = v.heap.objects.get(array_ctor_oid as usize)?;
                if ctor_obj.kind != ObjKind::NativeFn {
                    return None;
                }
                let array_ctor_fn = v.heap.native_fns.get(ctor_obj.extra as usize)?.func;
                let sp_id = v.well_known_symbol_id("species")?;
                let sp_key = format!("\x01sym:{sp_id}");
                let mut species_getter_fn = None;
                for (&(oid, atom), acc) in &v.heap.accessors {
                    if oid == array_ctor_oid && v.interner.resolve(atom) == sp_key {
                        let goid = acc.getter.and_then(Value::as_obj_id)?;
                        let gobj = v.heap.objects.get(goid as usize)?;
                        if gobj.kind == ObjKind::NativeFn {
                            species_getter_fn =
                                v.heap.native_fns.get(gobj.extra as usize).map(|nf| nf.func);
                        }
                        break;
                    }
                }
                Some(OrigArrayHofPtrs {
                    every_fn: lookup("every")?,
                    for_each_fn: lookup("forEach")?,
                    map_fn: lookup("map")?,
                    array_ctor_fn,
                    species_getter_fn: species_getter_fn?,
                })
            };
            if vm.proto_epoch == 1 {
                if let Some(p) = extract_readonly(vm) {
                    return p;
                }
            }
            let fresh = Vm::new();
            extract_readonly(&fresh).expect("fresh Vm Array.prototype HOFs")
        })
    }

    /// Compile-time `&Vm` check that `Array.prototype.constructor === %Array%` and
    /// `%Array%[Symbol.species]` is still the unmodified default getter. Combined with a
    /// runtime `vm.proto_epoch == snapshot_proto_epoch` guard (both `array_proto` and `%Array%`
    /// carry `FLAG_IS_PROTO`), this makes empty-array `.map()` 100% sound under ES2023 `ArraySpeciesCreate`.
    fn is_array_species_clean_at_compile(vm: &Vm) -> bool {
        let ap = vm.heap.array_proto;
        if ap == INVALID_OBJ || !vm.heap.is_proto(ap) {
            return false;
        }
        if !vm.heap.accessors.is_empty()
            && vm.heap.accessors.contains_key(&(ap, atoms::CONSTRUCTOR))
        {
            return false;
        }
        let Some(ctor_oid) = vm
            .heap
            .get_own_prop(ap, atoms::CONSTRUCTOR)
            .and_then(Value::as_obj_id)
        else {
            return false;
        };
        if !vm.heap.is_proto(ctor_oid) {
            return false;
        }
        let ctor_obj = vm.heap.objects[ctor_oid as usize];
        let ptrs = orig_array_hof_ptrs(vm);
        if ctor_obj.kind != ObjKind::NativeFn
            || !std::ptr::fn_addr_eq(
                vm.heap.native_fns[ctor_obj.extra as usize].func,
                ptrs.array_ctor_fn,
            )
        {
            return false;
        }
        let Some(sp_id) = vm.well_known_symbol_id("species") else {
            return false;
        };
        let sp_key = format!("\x01sym:{sp_id}");
        let mut found_clean_species = false;
        for (&(oid, atom), acc) in &vm.heap.accessors {
            if oid == ctor_oid && vm.interner.resolve(atom) == sp_key {
                if vm.heap.get_own_prop(ctor_oid, atom).is_some() {
                    return false;
                }
                found_clean_species = acc.getter.and_then(Value::as_obj_id).is_some_and(|goid| {
                    let gobj = vm.heap.objects[goid as usize];
                    gobj.kind == ObjKind::NativeFn
                        && std::ptr::fn_addr_eq(
                            vm.heap.native_fns[gobj.extra as usize].func,
                            ptrs.species_getter_fn,
                        )
                });
                break;
            }
        }
        found_clean_species
    }

    /// Lazily intern all case strings of a `LoopStrSwitchCell` and populate its open-addressed
    /// linear-probing table (`(case_idx << 32) | sid`) for the current GC generation.
    extern "C" fn loop_str_switch_init(vm: *mut Vm, cell_ptr: *mut LoopStrSwitchCell) {
        let vm_ref = unsafe { &mut *vm };
        let cell = unsafe { &mut *cell_ptr };
        let mask = cell.mask as usize;
        cell.table_buf.fill(u64::MAX);
        let cidx = cell.chunk_idx as usize;
        let num = cell.const_indices.len();
        for case_i in 0..num {
            let ci = cell.const_indices[case_i] as usize;
            let sid = {
                let s: &str = match &vm_ref.program.chunks[cidx].consts[ci] {
                    Constant::Str(s) => &**s,
                    _ => continue,
                };
                // Copy into stack buffer (`<= STR_INTERN_MAX_LEN = 24`) to release immutable borrow of `vm_ref`!
                let bytes = s.as_bytes();
                let len = bytes.len().min(STR_INTERN_MAX_LEN);
                let mut buf = [0u8; STR_INTERN_MAX_LEN];
                buf[..len].copy_from_slice(&bytes[..len]);
                let ss = unsafe { std::str::from_utf8_unchecked(&buf[..len]) };
                vm_ref.heap.alloc_str(ss)
            };
            let mut slot = ((sid.wrapping_mul(0x9E37_79B1)) >> 16) as usize & mask;
            loop {
                let cur = cell.table_buf[slot];
                if cur == u64::MAX {
                    cell.table_buf[slot] = ((case_i as u64) << 32) | (sid as u64);
                    break;
                }
                if (cur as u32) == sid {
                    // Duplicate case string: first case wins!
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
        cell.table_ptr = cell.table_buf.as_mut_ptr();
        cell.gc_gen = vm_ref.heap.total_gc_runs as u64;
    }

    /// Populate or refresh a self-healing `LoopPropSwitchCell` (`DenseObj`, `DenseInt`, or
    /// `HashBits`). Marks inspected container objects with `FLAG_IS_PROTO` and watches every
    /// inspected property atom so any mutation/deletion/accessor installation automatically
    /// bumps `vm.proto_epoch` and triggers re-initialization or `mode = 0` spec fallback!
    #[cold]
    extern "C" fn loop_prop_switch_init(vm: *mut Vm, cell_ptr: *mut LoopPropSwitchCell) {
        let vm_ref = unsafe { &mut *vm };
        let cell = unsafe { &mut *cell_ptr };
        cell.mode = 0;
        cell.table_ptr = std::ptr::null();
        cell.vals_ptr = std::ptr::null();
        let combined_epoch = vm_ref
            .proto_epoch
            .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));

        let root_val = if cell.root_is_global != 0 {
            let Some(v) = vm_ref.get_global(Atom(cell.root_atom)) else {
                return;
            };
            v
        } else {
            if vm_ref.jit_closure_uv_ptr.is_null() {
                return;
            }
            let uv_id = unsafe { *vm_ref.jit_closure_uv_ptr.add(cell.root_uv_idx as usize) };
            match vm_ref.heap.upvalues.get(uv_id as usize) {
                Some(&UpvalueState::Closed(v)) => v,
                _ => return,
            }
        };

        let Some(root_oid) = root_val.as_obj_id() else {
            return;
        };
        let Some(&root_hdr) = vm_ref.heap.objects.get(root_oid as usize) else {
            return;
        };
        if (root_hdr.flags & (FLAG_GC_FREE | FLAG_ARGUMENTS)) != 0
            || root_hdr.kind != ObjKind::Plain
            || vm_ref.heap.shapes.get(root_hdr.shape).has_own_accessor
        {
            return;
        }
        vm_ref.heap.mark_as_proto(root_oid);

        let container_oid = if cell.mid_atom != u32::MAX {
            let mid_a = Atom(cell.mid_atom);
            if vm_ref
                .heap
                .shapes
                .get(root_hdr.shape)
                .may_have_own_accessor(mid_a)
            {
                return;
            }
            let Some(mid_val) = vm_ref.heap.get_own_prop(root_oid, mid_a) else {
                return;
            };
            let Some(moid) = mid_val.as_obj_id() else {
                return;
            };
            let Some(&mhdr) = vm_ref.heap.objects.get(moid as usize) else {
                return;
            };
            if (mhdr.flags & (FLAG_GC_FREE | FLAG_ARGUMENTS)) != 0
                || mhdr.kind != ObjKind::Plain
                || vm_ref.heap.shapes.get(mhdr.shape).has_own_accessor
            {
                return;
            }
            vm_ref.watch_proto_atom(mid_a);
            vm_ref.heap.mark_as_proto(moid);
            moid
        } else {
            root_oid
        };

        let cont_shape = vm_ref.heap.objects[container_oid as usize].shape;
        let num = cell.num_cases as usize;
        let mut vals: Vec<Value> = Vec::with_capacity(num);
        for i in 0..num {
            let a = Atom(cell.leaf_atoms[i]);
            if vm_ref.heap.shapes.get(cont_shape).may_have_own_accessor(a) {
                return;
            }
            let v = if let Some(own_v) = vm_ref.heap.get_own_prop(container_oid, a) {
                own_v
            } else if proto_chain_clean_for_transition(vm_ref, cont_shape, a) {
                Value::UNDEFINED
            } else {
                return;
            };
            vm_ref.watch_proto_atom(a);
            vals.push(v);
        }

        // 1. Check `Mode 1 (DenseObj)`: all values are `TAG_OBJ` with `max_oid - min_oid <= 1024`
        if vals.iter().all(|v| v.as_obj_id().is_some()) {
            let mut min_o = u32::MAX;
            let mut max_o = 0u32;
            for v in &vals {
                let o = v.as_obj_id().unwrap();
                min_o = min_o.min(o);
                max_o = max_o.max(o);
            }
            let span = max_o.saturating_sub(min_o);
            if span <= 1024 && min_o <= i32::MAX as u32 {
                let len = (span as usize) + 1;
                cell.dense_buf.clear();
                cell.dense_buf.resize(len, 0u16);
                for (i, v) in vals.iter().enumerate() {
                    let idx = (v.as_obj_id().unwrap() - min_o) as usize;
                    if cell.dense_buf[idx] == 0 {
                        cell.dense_buf[idx] = (i + 1) as u16;
                    }
                }
                cell.table_ptr = cell.dense_buf.as_ptr() as *const u64;
                cell.vals_ptr = cell.dense_buf.as_ptr();
                cell.min_key = min_o as i32;
                cell.span_or_mask = span;
                cell.mode = 1;
                cell.expected_root_bits = root_val.bits();
                cell.valid_epoch = vm_ref
                    .proto_epoch
                    .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
                let _ = combined_epoch;
                return;
            }
        }

        // 2. Check `Mode 2 (DenseInt)`: all values are `TAG_INT` (or exact-i32 `f64`) with `span <= 1024`
        let mut int_vals: Vec<i32> = Vec::with_capacity(num);
        let mut all_ints = true;
        for v in &vals {
            if let Some(iv) = v.as_int() {
                int_vals.push(iv);
            } else if let Some(f) = v.as_f64() {
                let iv = f as i32;
                if (iv as f64) == f {
                    int_vals.push(iv);
                } else {
                    all_ints = false;
                    break;
                }
            } else {
                all_ints = false;
                break;
            }
        }
        if all_ints && !int_vals.is_empty() {
            let min_i = *int_vals.iter().min().unwrap();
            let max_i = *int_vals.iter().max().unwrap();
            let span_i64 = (max_i as i64) - (min_i as i64);
            if (0..=1024).contains(&span_i64) {
                let span = span_i64 as u32;
                let len = (span as usize) + 1;
                cell.dense_buf.clear();
                cell.dense_buf.resize(len, 0u16);
                for (i, &iv) in int_vals.iter().enumerate() {
                    let idx = ((iv as i64) - (min_i as i64)) as usize;
                    if cell.dense_buf[idx] == 0 {
                        cell.dense_buf[idx] = (i + 1) as u16;
                    }
                }
                cell.table_ptr = cell.dense_buf.as_ptr() as *const u64;
                cell.vals_ptr = cell.dense_buf.as_ptr();
                cell.min_key = min_i;
                cell.span_or_mask = span;
                cell.mode = 2;
                cell.expected_root_bits = root_val.bits();
                cell.valid_epoch = vm_ref
                    .proto_epoch
                    .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
                return;
            }
        }

        // 3. Check `Mode 3 (HashBits)`: sparse `TAG_OBJ` / `TAG_PRIM` (`bool`/`null`/`undefined`)
        if vals.iter().all(|v| {
            let hi = (v.bits() >> 48) as i32;
            hi == TAG_OBJ_HI || hi == (TAG_PRIM >> 48) as i32
        }) {
            let cap = (num.saturating_mul(2)).next_power_of_two().clamp(8, 512);
            let mask = cap - 1;
            cell.hash_keys.clear();
            cell.hash_keys.resize(cap, u64::MAX);
            cell.hash_vals.clear();
            cell.hash_vals.resize(cap, 0u16);
            for (i, v) in vals.iter().enumerate() {
                let kb = v.bits();
                let k32 = (kb as u32) ^ ((kb >> 32) as u32);
                let mut slot = ((k32.wrapping_mul(0x9E37_79B9)) >> 16) as usize & mask;
                loop {
                    let cur = cell.hash_keys[slot];
                    if cur == u64::MAX {
                        cell.hash_keys[slot] = kb;
                        cell.hash_vals[slot] = (i + 1) as u16;
                        break;
                    }
                    if cur == kb {
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            cell.table_ptr = cell.hash_keys.as_ptr();
            cell.vals_ptr = cell.hash_vals.as_ptr();
            cell.span_or_mask = mask as u32;
            cell.mode = 3;
            cell.expected_root_bits = root_val.bits();
            cell.valid_epoch = vm_ref
                .proto_epoch
                .wrapping_add((vm_ref.heap.total_gc_runs as u64).wrapping_shl(32));
        }
    }

    /// 100%-spec-exact sequential fallback for `LoopPropSwitchCell` when a container has getters,
    /// Proxies, open upvalues, or non-table keys. Returns `0` for `default`, `case_i + 1` on hit,
    /// or `JIT_EXCEPTION_BITS` on thrown exception.
    #[cold]
    extern "C" fn loop_prop_switch_fallback(
        vm: *mut Vm,
        cell_ptr: *const LoopPropSwitchCell,
        disc_bits: u64,
    ) -> u64 {
        let cell = unsafe { &*cell_ptr };
        let site = ((cell.chunk_idx as u64) << 32) | (cell.start_pc as u64);
        let num = cell.num_cases as usize;
        for i in 0..num {
            let root_bits = if cell.root_is_global != 0 {
                let r = jit_helpers::jit_get_global_at(vm, cell.root_atom, site);
                if r == JIT_EXCEPTION_BITS {
                    return JIT_EXCEPTION_BITS;
                }
                r
            } else {
                let vm_ref = unsafe { &*vm };
                let uv_id = unsafe { *vm_ref.jit_closure_uv_ptr.add(cell.root_uv_idx as usize) };
                match vm_ref.heap.upvalues[uv_id as usize] {
                    UpvalueState::Closed(v) => v.bits(),
                    UpvalueState::Open(slot) => vm_ref.regs[slot as usize].bits(),
                }
            };
            let cont_bits = if cell.mid_ic_idx != u16::MAX {
                let m = jit_helpers::jit_get_prop_at(vm, root_bits, cell.mid_ic_idx as u32, site);
                if m == JIT_EXCEPTION_BITS {
                    return JIT_EXCEPTION_BITS;
                }
                m
            } else {
                root_bits
            };
            let arm_bits = jit_helpers::jit_get_prop_at(
                vm,
                cont_bits,
                cell.leaf_ic_indices[i] as u32,
                site,
            );
            if arm_bits == JIT_EXCEPTION_BITS {
                return JIT_EXCEPTION_BITS;
            }
            if jit_helpers::jit_strict_eq(vm, disc_bits, arm_bits) != 0 {
                return (i + 1) as u64;
            }
        }
        0
    }

    struct OrigMapSetMethodPtrs {
        map_get: NativeFnPtr,
        map_has: NativeFnPtr,
        map_set: NativeFnPtr,
        set_has: NativeFnPtr,
        set_add: NativeFnPtr,
        object_keys: NativeFnPtr,
    }

    fn orig_map_set_method_ptrs(vm: &Vm) -> &'static OrigMapSetMethodPtrs {
        static PTRS: std::sync::OnceLock<OrigMapSetMethodPtrs> = std::sync::OnceLock::new();
        PTRS.get_or_init(|| {
            let extract = |v: &Vm| -> Option<OrigMapSetMethodPtrs> {
                let get_fn = |obj_oid: u32, name: &str| -> Option<NativeFnPtr> {
                    let a = v.interner.lookup(name)?;
                    if !v.heap.accessors.is_empty() && v.heap.accessors.contains_key(&(obj_oid, a))
                    {
                        return None;
                    }
                    let oid = v.heap.get_own_prop(obj_oid, a).and_then(Value::as_obj_id)?;
                    let obj = v.heap.objects.get(oid as usize)?;
                    if obj.kind != ObjKind::NativeFn {
                        return None;
                    }
                    Some(v.heap.native_fns.get(obj.extra as usize)?.func)
                };
                let obj_ctor_oid = v
                    .interner
                    .lookup("Object")
                    .and_then(|a| v.get_global(a))
                    .and_then(Value::as_obj_id)?;
                Some(OrigMapSetMethodPtrs {
                    map_get: get_fn(v.heap.map_proto, "get")?,
                    map_has: get_fn(v.heap.map_proto, "has")?,
                    map_set: get_fn(v.heap.map_proto, "set")?,
                    set_has: get_fn(v.heap.set_proto, "has")?,
                    set_add: get_fn(v.heap.set_proto, "add")?,
                    object_keys: get_fn(obj_ctor_oid, "keys")?,
                })
            };
            if vm.proto_epoch == 1 {
                if let Some(p) = extract(vm) {
                    return p;
                }
            }
            let fresh = Vm::new();
            extract(&fresh).expect("fresh Vm has Map/Set/Object.keys built-ins")
        })
    }

    #[inline]
    pub(super) fn check_fused_map_set_mask(vm: &Vm, kind: u8) -> u8 {
        let ptrs = orig_map_set_method_ptrs(vm);
        let check_proto_fn = |proto: u32, root_shape: u32, name: &str, exp: NativeFnPtr| -> bool {
            if proto == INVALID_OBJ || root_shape == u32::MAX || !vm.heap.is_proto(proto) {
                return false;
            }
            let rsh = vm.heap.shapes.get(root_shape);
            if rsh.has_own_accessor || rsh.proto != proto {
                return false;
            }
            let Some(a) = vm.interner.lookup(name) else {
                return false;
            };
            if rsh.lookup(a).is_some() {
                return false;
            }
            if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(proto, a)) {
                return false;
            }
            let Some(oid) = vm.heap.get_own_prop(proto, a).and_then(Value::as_obj_id) else {
                return false;
            };
            let Some(obj) = vm.heap.objects.get(oid as usize) else {
                return false;
            };
            (obj.flags & FLAG_GC_FREE) == 0
                && obj.kind == ObjKind::NativeFn
                && vm
                    .heap
                    .native_fns
                    .get(obj.extra as usize)
                    .is_some_and(|nf| std::ptr::fn_addr_eq(nf.func, exp))
        };
        match kind {
            0 => u8::from(check_proto_fn(
                vm.heap.map_proto,
                vm.heap.map_root_shape,
                "get",
                ptrs.map_get,
            )),
            1 => {
                let m = u8::from(check_proto_fn(
                    vm.heap.map_proto,
                    vm.heap.map_root_shape,
                    "has",
                    ptrs.map_has,
                ));
                let s = u8::from(check_proto_fn(
                    vm.heap.set_proto,
                    vm.heap.set_root_shape,
                    "has",
                    ptrs.set_has,
                ));
                m | (s << 1)
            }
            2 => u8::from(check_proto_fn(
                vm.heap.map_proto,
                vm.heap.map_root_shape,
                "set",
                ptrs.map_set,
            )),
            3 => {
                u8::from(check_proto_fn(
                    vm.heap.set_proto,
                    vm.heap.set_root_shape,
                    "add",
                    ptrs.set_add,
                )) << 1
            }
            _ => 0,
        }
    }

    #[cold]
    extern "C" fn loop_refresh_fused_map_set(
        vm: *const Vm,
        cell_ptr: *mut LoopFusedMapSetCell,
    ) -> u32 {
        let vm_ref = unsafe { &*vm };
        let cell = unsafe { &mut *cell_ptr };
        let mask = check_fused_map_set_mask(vm_ref, cell.kind);
        cell.allow_mask = mask;
        if mask != 0 {
            cell.valid_proto_epoch = vm_ref.proto_epoch;
            1
        } else {
            cell.valid_proto_epoch = u64::MAX;
            0
        }
    }

    #[inline]
    fn check_orig_object_keys_clean(vm: &Vm) -> Option<u32> {
        let ptrs = orig_map_set_method_ptrs(vm);
        let obj_atom = vm.interner.lookup("Object")?;
        let keys_atom = vm.interner.lookup("keys")?;
        let obj_oid = vm.get_global(obj_atom).and_then(Value::as_obj_id)?;
        let obj_hdr = vm.heap.objects.get(obj_oid as usize)?;
        if (obj_hdr.flags & FLAG_GC_FREE) != 0 {
            return None;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(obj_oid, keys_atom)) {
            return None;
        }
        let fn_oid = vm
            .heap
            .get_own_prop(obj_oid, keys_atom)
            .and_then(Value::as_obj_id)?;
        let fn_hdr = vm.heap.objects.get(fn_oid as usize)?;
        if (fn_hdr.flags & FLAG_GC_FREE) != 0 || fn_hdr.kind != ObjKind::NativeFn {
            return None;
        }
        vm.heap
            .native_fns
            .get(fn_hdr.extra as usize)
            .is_some_and(|nf| std::ptr::fn_addr_eq(nf.func, ptrs.object_keys))
            .then_some(fn_oid)
    }

    #[inline]
    fn is_canonical_array_index_str(s: &str) -> bool {
        let bytes = s.as_bytes();
        if bytes.is_empty() || bytes.len() > 10 {
            return false;
        }
        if bytes[0] == b'0' {
            return bytes.len() == 1;
        }
        if !bytes.iter().all(|b| b.is_ascii_digit()) {
            return false;
        }
        s.parse::<u32>().is_ok_and(|idx| idx < u32::MAX)
    }

    /// Populate stack-resident `VirtualKeysSlot` from `vm.heap.shape_own_keys_cache` with ZERO
    /// heap `Array` / `Vec<Value>` allocations for clean `ObjKind::Plain` objects!
    /// Falls back to `jit_object_keys_fast` / `jit_call_at` for Arrays, Proxies, non-enumerable
    /// properties, or primitives, returning the materialized JS Array `Value::bits()`.
    extern "C" fn loop_virtual_object_keys(
        vm: *mut Vm,
        obj_bits: u64,
        slot_ptr: *mut VirtualKeysSlot,
        site: u64,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let slot = unsafe { &mut *slot_ptr };
        if let Some(oid) = Value::from_bits(obj_bits).as_obj_id() {
            let hdr = unsafe { *vm_ref.heap.objects.get_unchecked(oid as usize) };
            if hdr.kind == ObjKind::Plain
                && (hdr.flags & (FLAG_GC_FREE | FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
            {
                let sh_id = hdr.shape;
                let (clean_sh, prop_len) = {
                    let sh = vm_ref.heap.shapes.get(sh_id);
                    (
                        !sh.has_own_accessor && !sh.has_non_enumerable(),
                        sh.prop_order.len(),
                    )
                };
                if clean_sh && (hdr.slot_len as usize) >= prop_len {
                    let ov_ok = prop_len <= INLINE_SLOTS
                        || (hdr.overflow != NO_OVERFLOW
                            && vm_ref
                                .heap
                                .overflow_slots
                                .get(hdr.overflow as usize)
                                .is_some_and(|v| v.len() >= prop_len - INLINE_SLOTS));
                    if ov_ok {
                        if !vm_ref.heap.shape_own_keys_cache.contains_key(&sh_id)
                            && vm_ref.heap.shape_own_keys_cache.len() < 4096
                        {
                            let mut can_cache = true;
                            let atoms_vec: Vec<Atom> = {
                                let sh = vm_ref.heap.shapes.get(sh_id);
                                for &atom in sh.prop_order.iter() {
                                    let s = vm_ref.interner.resolve(atom);
                                    if s.starts_with('\x01') || is_canonical_array_index_str(s) {
                                        can_cache = false;
                                        break;
                                    }
                                }
                                if can_cache {
                                    sh.prop_order.to_vec()
                                } else {
                                    Vec::new()
                                }
                            };
                            if can_cache {
                                let mut sids = Vec::with_capacity(atoms_vec.len());
                                for &atom in &atoms_vec {
                                    let s = vm_ref.interner.resolve(atom);
                                    let sid = vm_ref.heap.alloc_str(s);
                                    sids.push(sid);
                                }
                                vm_ref.strings_ptr = vm_ref.heap.strings.as_ptr();
                                vm_ref
                                    .heap
                                    .shape_own_keys_cache
                                    .insert(sh_id, (atoms_vec, sids));
                            }
                        }
                        if let Some((_, sids)) = vm_ref.heap.shape_own_keys_cache.get(&sh_id) {
                            *slot = VirtualKeysSlot {
                                sids_ptr: sids.as_ptr(),
                                len: sids.len(),
                                origin_oid: oid,
                                origin_shape: sh_id,
                                _pad: 0,
                            };
                            return JIT_VKEYS_SENTINEL;
                        }
                    }
                }
            }
        }
        *slot = VirtualKeysSlot {
            sids_ptr: std::ptr::null(),
            len: 0,
            origin_oid: u32::MAX,
            origin_shape: u32::MAX,
            _pad: 0,
        };
        let fast = jit_object_keys_fast(vm, obj_bits);
        if fast != Value::EMPTY.bits() {
            let vm_mut = unsafe { &mut *vm };
            vm_mut.sync_jit_ptrs();
            return fast;
        }
        let Some(fn_oid) = check_orig_object_keys_clean(unsafe { &*vm }) else {
            return Value::EMPTY.bits();
        };
        let obj_ctor_bits = unsafe { &*vm }
            .interner
            .lookup("Object")
            .and_then(|a| unsafe { &*vm }.get_global(a))
            .unwrap_or(Value::UNDEFINED)
            .bits();
        let arg = obj_bits;
        jit_helpers::jit_call_at(
            vm,
            Value::from_obj_id(fn_oid).bits(),
            obj_ctor_bits,
            &arg as *const u64,
            1,
            site,
        )
    }

    /// Cold-path helper invoked during GC safepoint / call-site unwind to materialize an active
    /// stack-resident `VirtualKeysSlot` into a real JS `Array` of key strings before spilling
    /// `[R13]` to the interpreter.
    #[cold]
    extern "C" fn loop_materialize_virtual_keys(
        vm: *mut Vm,
        slot_ptr: *mut VirtualKeysSlot,
    ) -> u64 {
        let vm_ref = unsafe { &mut *vm };
        let slot = unsafe { &mut *slot_ptr };
        let sids_ptr = slot.sids_ptr;
        let len = slot.len;
        slot.sids_ptr = std::ptr::null();
        slot.len = 0;
        slot.origin_oid = u32::MAX;
        slot.origin_shape = u32::MAX;
        if sids_ptr.is_null() {
            return Value::UNDEFINED.bits();
        }
        let sids = unsafe { std::slice::from_raw_parts(sids_ptr, len) };
        let oid = if len <= 16 {
            let mut buf = [Value::UNDEFINED; 16];
            for (i, &sid) in sids.iter().enumerate() {
                buf[i] = Value::from_str_id(sid);
            }
            vm_ref.heap.alloc_array_from_slice(&buf[..len])
        } else {
            let vals: Vec<Value> = sids.iter().map(|&sid| Value::from_str_id(sid)).collect();
            vm_ref.heap.alloc_array_from_slice(&vals)
        };
        vm_ref.sync_jit_ptrs();
        Value::from_obj_id(oid).bits()
    }

    #[inline]
    fn check_clean_regexp_proto_test(vm_ref: &Vm) -> bool {
        thread_local! {
            static CACHE: std::cell::Cell<(u64, u64, bool)> =
                const { std::cell::Cell::new((0, u64::MAX, false)) };
        }
        let addr = vm_ref.vm_instance_id;
        let epoch = vm_ref.proto_epoch;
        let cached = CACHE.with(|c| c.get());
        if cached.0 == addr && cached.1 == epoch {
            return cached.2;
        }
        let clean = check_clean_regexp_proto(vm_ref)
            && vm_ref.orig_regexp_test_oid != INVALID_OBJ
            && (vm_ref.heap.accessors.is_empty()
                || (!vm_ref
                    .heap
                    .accessors
                    .contains_key(&(vm_ref.heap.regexp_proto, atoms::TEST))
                    && !vm_ref
                        .heap
                        .accessors
                        .contains_key(&(vm_ref.heap.object_proto, atoms::TEST))))
            && vm_ref
                .heap
                .get_own_prop(vm_ref.heap.regexp_proto, atoms::TEST)
                .and_then(Value::as_obj_id)
                == Some(vm_ref.orig_regexp_test_oid);
        CACHE.with(|c| c.set((addr, epoch, clean)));
        clean
    }

    /// Zero-allocation fused `/pattern/.test(str)` for non-`/g,/y` literal `RegExp` constants:
    /// compiles `CompiledRegex` ONCE per call site, zero `JsObject` allocs!
    extern "C" fn loop_fused_const_regexp_test(
        vm: *mut Vm,
        cell_ptr: *mut LoopFusedRegExpCell,
        chunk_idx: u32,
        const_ci: u32,
        str_bits: u64,
    ) -> u64 {
        let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let vm_ref = unsafe { &*vm };
        if vm_ref.heap.max_regexp_steps != 0
            || vm_ref.sandbox.config.timeout_ms.is_some()
            || !check_clean_regexp_proto_test(vm_ref)
        {
            return Value::EMPTY.bits();
        }
        let cell = unsafe { &mut *cell_ptr };
        if cell.compiled.is_none() {
            let Constant::RegExp(ref pat, ref flags) =
                vm_ref.program.chunks[chunk_idx as usize].consts[const_ci as usize]
            else {
                return Value::EMPTY.bits();
            };
            match kodra_vm::regexp::CompiledRegex::compile(pat, flags) {
                Ok(c) => cell.compiled = Some(Box::new(c)),
                Err(_) => return Value::EMPTY.bits(),
            }
        }
        let c = cell.compiled.as_deref().unwrap();
        let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
        let matched = c.test_str(js.as_str(), 0, false).is_some();
        Value::from_bool(matched).bits()
    }

    struct OrigStrIterPtrs {
        str_iter_fn: NativeFnPtr,
        iter_next_fn: NativeFnPtr,
    }

    fn orig_str_iter_ptrs(vm: &mut Vm) -> &'static OrigStrIterPtrs {
        static PTRS: std::sync::OnceLock<OrigStrIterPtrs> = std::sync::OnceLock::new();
        PTRS.get_or_init(|| {
            let extract = |v: &mut Vm| -> Option<OrigStrIterPtrs> {
                let sym_id = v.well_known_symbol_id("iterator")?;
                let sym_atom = v.symbol_key_atom(sym_id);
                let get_fn = |v: &Vm, proto: u32, atom: Atom| -> Option<NativeFnPtr> {
                    let oid = v.heap.get_own_prop(proto, atom).and_then(Value::as_obj_id)?;
                    let obj = v.heap.objects.get(oid as usize)?;
                    if obj.kind != ObjKind::NativeFn {
                        return None;
                    }
                    Some(v.heap.native_fns.get(obj.extra as usize)?.func)
                };
                Some(OrigStrIterPtrs {
                    str_iter_fn: get_fn(v, v.heap.string_proto, sym_atom)?,
                    iter_next_fn: get_fn(v, v.heap.iterator_proto, atoms::NEXT)?,
                })
            };
            if vm.proto_epoch == 1 {
                if let Some(p) = extract(vm) {
                    return p;
                }
            }
            let mut fresh = Vm::new();
            extract(&mut fresh).expect("fresh Vm string iter fn")
        })
    }

    #[inline]
    fn check_clean_str_iter(vm_ref: &mut Vm) -> bool {
        thread_local! {
            static CACHE: std::cell::Cell<(u64, u64, bool)> =
                const { std::cell::Cell::new((0, u64::MAX, false)) };
        }
        let addr = vm_ref.vm_instance_id;
        let epoch = vm_ref.proto_epoch;
        let cached = CACHE.with(|c| c.get());
        if cached.0 == addr && cached.1 == epoch {
            return cached.2;
        }
        let ptrs = orig_str_iter_ptrs(vm_ref);
        let sym_atom = match vm_ref.well_known_symbol_id("iterator") {
            Some(id) => vm_ref.symbol_key_atom(id),
            None => {
                CACHE.with(|c| c.set((addr, epoch, false)));
                return false;
            }
        };
        let sp = vm_ref.heap.string_proto;
        let ip = vm_ref.heap.iterator_proto;
        let op = vm_ref.heap.object_proto;
        let clean = sp != INVALID_OBJ
            && ip != INVALID_OBJ
            && op != INVALID_OBJ
            && vm_ref.heap.is_proto(sp)
            && vm_ref.heap.is_proto(ip)
            && vm_ref.heap.is_proto(op)
            && vm_ref.heap.get_proto(sp) == op
            && vm_ref.heap.get_proto(ip) == op
            && vm_ref.heap.get_proto(op) == INVALID_OBJ
            && check_proto_native_fn(vm_ref, sp, sym_atom, ptrs.str_iter_fn)
            && check_proto_native_fn(vm_ref, ip, atoms::NEXT, ptrs.iter_next_fn);
        CACHE.with(|c| c.set((addr, epoch, clean)));
        clean
    }

    /// Zero-allocation `[...str].length` fast path: returns exact ECMA-262 code point count
    /// (`O(1)` for ASCII, `wtf16::code_point_count` for UTF-8/WTF-16) when
    /// `String.prototype[Symbol.iterator]` is clean; returns `Value::EMPTY` on non-string
    /// or monkey-patched iterator.
    extern "C" fn loop_spread_str_length(vm: *mut Vm, src_bits: u64) -> u64 {
        let Some(sid) = Value::from_bits(src_bits).as_str_id() else {
            return Value::EMPTY.bits();
        };
        let vm_ref = unsafe { &mut *vm };
        if !check_clean_str_iter(vm_ref) {
            return Value::EMPTY.bits();
        }
        let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
        let count = if js.is_ascii_fast() {
            js.len()
        } else {
            kodra_ast::wtf16::code_point_count(js.as_str())
        };
        if count <= i32::MAX as usize {
            Value::from_int(count as i32).bits()
        } else {
            Value::from_f64(count as f64).bits()
        }
    }

    /// Verify that `shape_id` satisfies one `bb_cse` / `known_this_shape` property requirement
    /// `(atom, kind, is_write)` with zero own accessors and exact slot/proto match.
    fn validate_shape_for_member(
        vm: &Vm,
        shape_id: u32,
        m: bb_cse::CseGroupMember,
    ) -> bool {
        let Some(sh) = vm.heap.shapes.shapes.get(shape_id as usize) else {
            return false;
        };
        if sh.has_own_accessor || sh.may_have_own_accessor(m.atom) {
            return false;
        }
        match m.kind {
            KnownSlotKind::OwnInline { byte_off } => {
                if byte_off < 16 || ((byte_off - 16) & 7) != 0 {
                    return false;
                }
                let exp_slot = ((byte_off - 16) / 8) as u16;
                sh.lookup(m.atom) == Some(exp_slot)
                    && (!m.is_write || sh.is_writable(exp_slot))
            }
            KnownSlotKind::OwnOverflow { ov_idx, .. } => {
                let exp_slot = (INLINE_SLOTS as u32 + ov_idx) as u16;
                sh.lookup(m.atom) == Some(exp_slot)
                    && (!m.is_write || sh.is_writable(exp_slot))
            }
            KnownSlotKind::ProtoInline {
                proto_oid,
                byte_off,
            } => {
                if m.is_write || byte_off < 16 || ((byte_off - 16) & 7) != 0 {
                    return false;
                }
                if sh.lookup(m.atom).is_some() || bb_cse::is_special_prop(m.atom) {
                    return false;
                }
                let exp_slot = ((byte_off - 16) / 8) as u16;
                resolve_proto_slot_clean(vm, shape_id, m.atom) == Some((proto_oid, exp_slot))
            }
            KnownSlotKind::ProtoOverflow {
                proto_oid,
                ov_idx,
                ..
            } => {
                if m.is_write || sh.lookup(m.atom).is_some() || bb_cse::is_special_prop(m.atom) {
                    return false;
                }
                let exp_slot = (INLINE_SLOTS as u32 + ov_idx) as u16;
                resolve_proto_slot_clean(vm, shape_id, m.atom) == Some((proto_oid, exp_slot))
            }
        }
    }

    /// Verify that `shape_id` satisfies every requirement of an inlined `ReceiverShapeMethod` or
    /// `CalleeChunkAndRecvShape` branch (method resolution + exact closure/upvalues + every folded
    /// `this.prop` + every zero-guard depth-2 `this.method()`).
    fn validate_shape_for_inline_req(vm: &Vm, shape_id: u32, req: &InlineShapeReq) -> bool {
        let needs_epoch = req.method_atom.is_some()
            || !req.depth2_this_calls.is_empty()
            || req.known_this_props.iter().any(|(_, k)| k.needs_proto_epoch());
        if needs_epoch {
            let epoch_ok = if req.expected_proto_epoch == u64::MAX {
                vm.is_proto_clean_for_checkpoint()
            } else {
                vm.proto_epoch == req.expected_proto_epoch
            };
            if !epoch_ok {
                return false;
            }
        }
        let Some(sh) = vm.heap.shapes.shapes.get(shape_id as usize) else {
            return false;
        };
        if sh.has_own_accessor {
            return false;
        }
        if let Some(method_atom) = req.method_atom {
            if sh.may_have_own_accessor(method_atom) || sh.lookup(method_atom).is_some() {
                return false;
            }
            let fn_oid = if req.is_getter {
                let Some((goid, _)) = resolve_proto_getter_clean(vm, shape_id, method_atom) else {
                    return false;
                };
                goid
            } else {
                let Some((proto_oid, slot)) = resolve_proto_slot_clean(vm, shape_id, method_atom)
                else {
                    return false;
                };
                let fn_val = vm.heap.get_slot(proto_oid, slot);
                let Some(oid) = fn_val.as_obj_id() else {
                    return false;
                };
                oid
            };
            let Some(fn_obj) = vm.heap.objects.get(fn_oid as usize) else {
                return false;
            };
            if (fn_obj.flags & FLAG_GC_FREE) != 0 || fn_obj.kind != ObjKind::Closure {
                return false;
            }
            let Some(cd) = vm.heap.closures.get(fn_obj.extra as usize) else {
                return false;
            };
            if (cd.chunk_idx as usize) != req.callee_chunk_idx {
                return false;
            }
            if req.dynamic_uv {
                let req_uv = vm
                    .program
                    .chunks
                    .get(req.callee_chunk_idx)
                    .map_or(usize::MAX, |c| c.upvalues.len());
                if cd.upvalues.len() < req_uv {
                    return false;
                }
            } else if cd.upvalues.as_slice() != req.closed_uv_ids.as_slice() {
                return false;
            }
        }
        for &(atom, kind) in &req.known_this_props {
            if !validate_shape_for_member(
                vm,
                shape_id,
                bb_cse::CseGroupMember {
                    atom,
                    kind,
                    is_write: false,
                },
            ) {
                return false;
            }
        }
        for sub in &req.depth2_this_calls {
            if !validate_shape_for_inline_req(vm, shape_id, sub) {
                return false;
            }
        }
        true
    }

    /// Cold one-time self-healing helper for `bb_cse` `StartGroup` cells: when an object's runtime
    /// shape (`S_new`, e.g. after lazily adding a field mid-run) still satisfies EVERY member &
    /// `CallRecvCse` requirement of the group, updates `cell.valid_shape = S_new` in-place!
    /// Pure Rust read-only VM check — never runs JS, allocates, or triggers GC.
    #[cold]
    #[inline(never)]
    extern "C" fn loop_try_heal_cse_group(
        vm: *mut Vm,
        obj_bits: u64,
        cell_ptr: *mut LoopCseGroupCell,
    ) -> u32 {
        if cell_ptr.is_null() {
            return 0;
        }
        let cell = unsafe { &mut *cell_ptr };
        if cell.desc_ptr.is_null() {
            return 0;
        }
        let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
            return 0;
        };
        let vm_ref = unsafe { &*vm };
        let Some(hdr) = vm_ref.heap.objects.get(oid as usize) else {
            return 0;
        };
        if (hdr.flags & FLAG_GC_FREE) != 0 || hdr.shape == cell.valid_shape {
            return 0;
        }
        let desc = unsafe { &*cell.desc_ptr };
        if desc.require_plain_kind {
            if hdr.kind != ObjKind::Plain {
                return 0;
            }
        } else if (hdr.kind as u8) >= (ObjKind::Proxy as u8) {
            return 0;
        }
        if desc.has_proto_member {
            let epoch_ok = if desc.expected_proto_epoch == u64::MAX {
                vm_ref.is_proto_clean_for_checkpoint()
            } else {
                vm_ref.proto_epoch == desc.expected_proto_epoch
            };
            if !epoch_ok {
                return 0;
            }
        }
        for &m in &desc.members {
            if !validate_shape_for_member(vm_ref, hdr.shape, m) {
                return 0;
            }
        }
        for rc in &desc.recv_calls {
            if rc.require_plain_kind && hdr.kind != ObjKind::Plain {
                return 0;
            }
            if !validate_shape_for_inline_req(vm_ref, hdr.shape, rc) {
                return 0;
            }
        }
        cell.valid_shape = hdr.shape;
        1
    }

    /// Cold one-time self-healing helper for single-branch inlined `ReceiverShapeMethod` /
    /// `CalleeChunkAndRecvShape` cells: adapts `cell.valid_shape` from `S_old` to a compatible
    /// descendant shape `S_new` so inlined class methods never permanently deopt!
    /// Pure Rust read-only VM check — never runs JS, allocates, or triggers GC.
    #[cold]
    #[inline(never)]
    extern "C" fn loop_try_heal_inline_shape(
        vm: *mut Vm,
        recv_bits: u64,
        cell_ptr: *mut LoopInlineShapeCell,
    ) -> u32 {
        if cell_ptr.is_null() {
            return 0;
        }
        let cell = unsafe { &mut *cell_ptr };
        if cell.req_ptr.is_null() {
            return 0;
        }
        let Some(oid) = Value::from_bits(recv_bits).as_obj_id() else {
            return 0;
        };
        let vm_ref = unsafe { &*vm };
        let Some(hdr) = vm_ref.heap.objects.get(oid as usize) else {
            return 0;
        };
        if (hdr.flags & FLAG_GC_FREE) != 0 || hdr.shape == cell.valid_shape {
            return 0;
        }
        let req = unsafe { &*cell.req_ptr };
        if req.require_plain_kind {
            if hdr.kind != ObjKind::Plain {
                return 0;
            }
        } else if (hdr.kind as u8) >= (ObjKind::Proxy as u8) {
            return 0;
        }
        if !validate_shape_for_inline_req(vm_ref, hdr.shape, req) {
            return 0;
        }
        cell.valid_shape = hdr.shape;
        1
    }

    #[cfg(test)]
    mod w2b_negative_cache_unit_tests {
        use super::*;

        #[test]
        fn v10_w2b_unit_negative_cache_and_bound_fn_resolve_once() {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
            vm.eval(
                r#"
                const frozen = Object.freeze({ x: 1 });
                const obj = { k: 2 };
                function f(a, b) { return this.k * a + b; }
                const b0 = f.bind(obj);
                const b1 = f.bind(obj, 10);
                function hotMixed(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) {
                        if (Object.isFrozen(frozen)) s++;
                        s = (s + Math.sin(0) + b0(i & 7, 1) + b1(i & 3)) | 0;
                    }
                    return s;
                }
                hotMixed(50);
            "#,
            )
            .unwrap();

            let before = LOOP_CALL_IC_RESOLVE_NATIVE_COUNT
                .load(std::sync::atomic::Ordering::Relaxed);
            let res = vm.eval("hotMixed(30000)").unwrap();
            let after = LOOP_CALL_IC_RESOLVE_NATIVE_COUNT
                .load(std::sync::atomic::Ordering::Relaxed);

            assert!(res.as_int().is_some());
            let delta = after.saturating_sub(before);
            assert!(
                delta <= 4,
                "Negative cache (`CALL_IC_FLAG_GENERIC_NATIVE`) + `BoundFn` IC MUST NOT thrash \
                 `loop_call_ic_resolve_native`! 30,000 iterations caused {delta} calls (expected <= 4)"
            );
        }
    }

    // ========================================================================
    // Pass 1: O(N) Eligibility, Loop-Weighted Pinning, Int32 & TAG_U48 Analysis
    // ========================================================================


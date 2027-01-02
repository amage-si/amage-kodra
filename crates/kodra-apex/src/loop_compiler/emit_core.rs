    // ========================================================================
    // Wave-2 Runtime Helpers (3-Kind Stack Iterators, Bulk Sieve Fill, VirtualMatch)
    // ========================================================================

    const STACK_ITER_TAG_SET: u64 = 1u64 << 62;
    const STACK_ITER_TAG_GEN: u64 = 2u64 << 62;
    const STACK_ITER_INDEX_MASK: u64 = (1u64 << 62) - 1;

    struct OrigIterNativePtrs {
        set_iter_fn: NativeFnPtr,
        iter_proto_iter_fn: NativeFnPtr,
        iter_proto_next_fn: NativeFnPtr,
        gen_proto_next_fn: NativeFnPtr,
    }

    fn orig_iter_native_ptrs(vm: &mut Vm) -> &'static OrigIterNativePtrs {
        static PTRS: std::sync::OnceLock<OrigIterNativePtrs> = std::sync::OnceLock::new();
        PTRS.get_or_init(|| {
            let extract = |v: &mut Vm| -> Option<OrigIterNativePtrs> {
                let sym_id = v.well_known_symbol_id("iterator")?;
                let sym_atom = v.symbol_key_atom(sym_id);
                let fn_ptr = |v: &Vm, proto: u32, atom: Atom| -> Option<NativeFnPtr> {
                    let oid = v.heap.get_own_prop(proto, atom).and_then(Value::as_obj_id)?;
                    let obj = v.heap.objects.get(oid as usize)?;
                    if obj.kind != ObjKind::NativeFn {
                        return None;
                    }
                    Some(v.heap.native_fns.get(obj.extra as usize)?.func)
                };
                Some(OrigIterNativePtrs {
                    set_iter_fn: fn_ptr(v, v.heap.set_proto, sym_atom)?,
                    iter_proto_iter_fn: fn_ptr(v, v.heap.iterator_proto, sym_atom)?,
                    iter_proto_next_fn: fn_ptr(v, v.heap.iterator_proto, atoms::NEXT)?,
                    gen_proto_next_fn: fn_ptr(v, v.heap.generator_proto, atoms::NEXT)?,
                })
            };
            if vm.proto_epoch == 1 {
                if let Some(p) = extract(vm) {
                    return p;
                }
            }
            let mut fresh = Vm::new();
            extract(&mut fresh).expect("fresh Vm native iterator methods")
        })
    }

    #[inline]
    fn check_proto_native_fn(vm: &Vm, proto: u32, atom: Atom, expected: NativeFnPtr) -> bool {
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(proto, atom)) {
            return false;
        }
        let Some(oid) = vm.heap.get_own_prop(proto, atom).and_then(Value::as_obj_id) else {
            return false;
        };
        let Some(obj) = vm.heap.objects.get(oid as usize) else {
            return false;
        };
        if (obj.flags & FLAG_GC_FREE) != 0 || obj.kind != ObjKind::NativeFn {
            return false;
        }
        vm.heap
            .native_fns
            .get(obj.extra as usize)
            .is_some_and(|nf| nf.func as usize == expected as usize)
    }

    fn check_set_and_gen_iter_clean(vm: &mut Vm) -> (bool, bool) {
        thread_local! {
            static CACHE: std::cell::Cell<(u64, u64, bool, bool)> =
                const { std::cell::Cell::new((0, u64::MAX, false, false)) };
        }
        let addr = vm.vm_instance_id;
        let epoch = vm.proto_epoch;
        let cached = CACHE.with(|c| c.get());
        if cached.0 == addr && cached.1 == epoch {
            return (cached.2, cached.3);
        }

        let ptrs = orig_iter_native_ptrs(vm);
        let sym_atom = match vm.well_known_symbol_id("iterator") {
            Some(id) => vm.symbol_key_atom(id),
            None => {
                CACHE.with(|c| c.set((addr, epoch, false, false)));
                return (false, false);
            }
        };
        let sp = vm.heap.set_proto;
        let ip = vm.heap.iterator_proto;
        let gp = vm.heap.generator_proto;
        let op = vm.heap.object_proto;
        let ret_atom = vm.interner.lookup("return");

        let ip_op_clean = ip != INVALID_OBJ
            && op != INVALID_OBJ
            && vm.heap.is_proto(ip)
            && vm.heap.is_proto(op)
            && vm.heap.get_proto(ip) == op
            && vm.heap.get_proto(op) == INVALID_OBJ
            && check_proto_native_fn(vm, ip, atoms::NEXT, ptrs.iter_proto_next_fn)
            && check_proto_native_fn(vm, ip, sym_atom, ptrs.iter_proto_iter_fn)
            && ret_atom.is_none_or(|ra| {
                vm.heap.get_own_prop(ip, ra).is_none()
                    && vm.heap.get_own_prop(op, ra).is_none()
                    && (vm.heap.accessors.is_empty()
                        || (!vm.heap.accessors.contains_key(&(ip, ra))
                            && !vm.heap.accessors.contains_key(&(op, ra))))
            });

        let set_clean = ip_op_clean
            && sp != INVALID_OBJ
            && vm.heap.is_proto(sp)
            && vm.heap.get_proto(sp) == op
            && check_proto_native_fn(vm, sp, sym_atom, ptrs.set_iter_fn);

        let gen_clean = ip_op_clean
            && gp != INVALID_OBJ
            && vm.heap.is_proto(gp)
            && vm.heap.get_proto(gp) == ip
            && vm.heap.get_own_prop(gp, sym_atom).is_none()
            && (vm.heap.accessors.is_empty() || !vm.heap.accessors.contains_key(&(gp, sym_atom)))
            && check_proto_native_fn(vm, gp, atoms::NEXT, ptrs.gen_proto_next_fn);

        CACHE.with(|c| c.set((addr, epoch, set_clean, gen_clean)));
        (set_clean, gen_clean)
    }

    extern "C" fn loop_set_iter_init_check(vm: *mut Vm, set_bits: u64) -> u32 {
        let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
            return 0;
        };
        let vm = unsafe { &mut *vm };
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Set
            || obj.shape != vm.heap.set_root_shape
            || (obj.flags & FLAG_HAS_OWN_META) != 0
            || vm.heap.get_proto(oid) != vm.heap.set_proto
        {
            return 0;
        }
        let (set_clean, _) = check_set_and_gen_iter_clean(vm);
        u32::from(set_clean)
    }

    extern "C" fn loop_set_iter_next_fast(
        vm: *mut Vm,
        set_bits: u64,
        word1_ptr: *mut u64,
        done_out: *mut u64,
    ) -> u64 {
        let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let vm = unsafe { &mut *vm };
        let (set_clean, _) = check_set_and_gen_iter_clean(vm);
        if !set_clean {
            return Value::EMPTY.bits();
        }
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Set {
            return Value::EMPTY.bits();
        }
        let sid = obj.extra as usize;
        let s = &vm.heap.sets[sid];
        let base = s.items_base;
        let items = &s.items;
        let raw_idx = (unsafe { *word1_ptr } & STACK_ITER_INDEX_MASK) as usize;
        let mut phys = raw_idx.saturating_sub(base);
        while phys < items.len() {
            let v = items[phys];
            phys += 1;
            if v.bits() != Value::EMPTY.bits() {
                let next_logical = base.saturating_add(phys) as u64;
                if next_logical > STACK_ITER_INDEX_MASK {
                    return Value::EMPTY.bits();
                }
                unsafe {
                    *word1_ptr = STACK_ITER_TAG_SET | next_logical;
                    *done_out = Value::FALSE.bits();
                }
                return v.bits();
            }
        }
        let end_logical = base.saturating_add(phys) as u64;
        if end_logical <= STACK_ITER_INDEX_MASK {
            unsafe {
                *word1_ptr = STACK_ITER_TAG_SET | end_logical;
            }
        }
        unsafe {
            *done_out = Value::TRUE.bits();
        }
        Value::UNDEFINED.bits()
    }

    extern "C" fn loop_materialize_set_iter(vm: *mut Vm, set_bits: u64, word1: u64) -> u64 {
        let Some(oid) = Value::from_bits(set_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let vm = unsafe { &mut *vm };
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Set {
            return Value::EMPTY.bits();
        }
        let iter_oid = vm.heap.alloc_iter(IterKind::Set(obj.extra));
        let iid = unsafe { vm.heap.objects.get_unchecked(iter_oid as usize).extra as usize };
        // `word1` carries the logical index matching `SetData::items_base` / `IterState::index`.
        unsafe {
            vm.heap.iters.get_unchecked_mut(iid).index = (word1 & STACK_ITER_INDEX_MASK) as usize;
        }
        vm.objects_ptr = vm.heap.objects.as_ptr();
        vm.objects_len = vm.heap.objects.len();
        vm.poll_jit_gc_request();
        Value::from_obj_id(iter_oid).bits()
    }

    extern "C" fn loop_gen_iter_init_check(vm: *mut Vm, gen_bits: u64) -> u32 {
        let Some(oid) = Value::from_bits(gen_bits).as_obj_id() else {
            return 0;
        };
        let vm = unsafe { &mut *vm };
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Generator
            || obj.extra == u32::MAX
            || obj.slot_len != 0
            || (obj.flags & FLAG_HAS_OWN_META) != 0
            || vm.heap.generators[obj.extra as usize].is_async
        {
            return 0;
        }
        let gp = vm.heap.generator_proto;
        if gp == INVALID_OBJ {
            return 0;
        }
        let proto = vm.heap.get_proto(oid);
        let chain_ok = proto == gp
            || (proto != INVALID_OBJ
                && vm.heap.objects[proto as usize].slot_len == 0
                && (vm.heap.objects[proto as usize].flags & FLAG_HAS_OWN_META) == 0
                && vm.heap.get_proto(proto) == gp);
        if !chain_ok {
            return 0;
        }
        let (_, gen_clean) = check_set_and_gen_iter_clean(vm);
        u32::from(gen_clean)
    }

    extern "C" fn loop_gen_iter_next_fast(
        vm: *mut Vm,
        gen_bits: u64,
        done_out: *mut u64,
    ) -> u64 {
        let Some(oid) = Value::from_bits(gen_bits).as_obj_id() else {
            return Value::EMPTY.bits();
        };
        let vm = unsafe { &mut *vm };
        let (_, gen_clean) = check_set_and_gen_iter_clean(vm);
        if !gen_clean {
            return Value::EMPTY.bits();
        }
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Generator
            || obj.slot_len != 0
            || (obj.flags & FLAG_HAS_OWN_META) != 0
        {
            return Value::EMPTY.bits();
        }
        match vm.try_step_native_gen_iter(oid) {
            Some(Ok(Some(v))) => {
                vm.sync_jit_ptrs();
                unsafe {
                    *done_out = Value::FALSE.bits();
                }
                v.bits()
            }
            Some(Ok(None)) => {
                vm.sync_jit_ptrs();
                unsafe {
                    *done_out = Value::TRUE.bits();
                }
                Value::UNDEFINED.bits()
            }
            Some(Err(e)) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
            None => Value::EMPTY.bits(),
        }
    }

    extern "C" fn loop_dense_array_grow_fill(
        vm: *mut Vm,
        arr_bits: u64,
        new_len: u32,
        val_bits: u64,
    ) -> u32 {
        let new_len_u = new_len as usize;
        if new_len_u == 0 || new_len_u > 4_194_304 {
            return 0;
        }
        let Some(oid) = Value::from_bits(arr_bits).as_obj_id() else {
            return 0;
        };
        let vm = unsafe { &mut *vm };
        if vm.has_sparse_arrays != 0
            || vm.array_or_obj_proto_has_accessor
            || vm.heap.max_heap_bytes != 0
        {
            return 0;
        }
        let obj = unsafe { *vm.heap.objects.get_unchecked(oid as usize) };
        if obj.kind != ObjKind::Array
            || obj.flags != 0
            || obj.shape != vm.heap.array_root_shape
        {
            return 0;
        }
        let fill_val = Value::from_bits(val_bits);
        let aid = if obj.extra == EMPTY_ARRAY_HEADER_ID {
            vm.heap
                .materialize_empty_array_with_first(oid, fill_val, new_len_u) as usize
        } else {
            let aid_u32 = obj.extra;
            if !vm.heap.array_sparse_lengths.is_empty()
                && vm.heap.array_sparse_lengths.contains_key(&aid_u32)
            {
                return 0;
            }
            aid_u32 as usize
        };
        let arr = &mut vm.heap.arrays[aid];
        if arr.len() < new_len_u {
            arr.resize(new_len_u, fill_val);
        }
        for slot in &mut arr[..new_len_u] {
            *slot = fill_val;
        }
        vm.heap.sync_array_header(aid);
        vm.sync_jit_ptrs();
        1
    }

    extern "C" fn loop_vmatch_slice(vm: *mut Vm, str_bits: u64, start: i32, end: i32) -> u64 {
        if start < 0 || end < start {
            return Value::UNDEFINED.bits();
        }
        let Some(src_sid) = Value::from_bits(str_bits).as_str_id() else {
            return Value::UNDEFINED.bits();
        };
        let vm = unsafe { &mut *vm };
        let sid = vm.heap.alloc_str_slice(src_sid, start as usize, end as usize);
        vm.sync_jit_ptrs();
        Value::from_str_id(sid).bits()
    }

impl<'a> LoopEmitter<'a> {
        #[inline(always)]
        fn is_captured(&self, reg: u16) -> bool {
            self.plan.has_captured_locals
                && self
                    .plan
                    .captured_locals
                    .get(reg as usize)
                    .copied()
                    .unwrap_or(false)
        }

        #[inline(always)]
        fn fast_iter_slot_for(&self, reg: u16) -> i16 {
            self.plan
                .fast_iter_slot
                .get(reg as usize)
                .copied()
                .unwrap_or(-1)
        }

        #[inline(always)]
        fn active_stack_iter_slot(&self, pc: usize) -> Option<u8> {
            if self.inline_stack.is_empty() {
                self.plan.stack_iter_plan.slot_at_pc(pc)
            } else {
                None
            }
        }

        #[inline(always)]
        fn return_lbl(&self) -> Label {
            if self.plan.has_finally {
                self.return_unwind_lbl
            } else {
                self.epilogue_lbl
            }
        }

        #[inline(always)]
        fn active_chunk(&self) -> &'a Chunk {
            self.inline_stack
                .last()
                .map_or(self.chunk, |f| f.callee_chunk)
        }

        #[inline(always)]
        fn active_chunk_idx(&self) -> usize {
            self.inline_stack
                .last()
                .map_or(self.chunk_idx, |f| f.callee_chunk_idx)
        }

        #[inline(always)]
        fn active_reg_base(&self) -> u16 {
            self.inline_stack.last().map_or(0, |f| f.reg_base)
        }

        #[inline(always)]
        fn active_pc_label(&self, target: usize) -> Label {
            if let Some(f) = self.inline_stack.last() {
                return f.pc_labels[target];
            }
            if let Some(ref sal) = self.split_arm_labels {
                if target >= sal.start_pc && target < sal.end_pc {
                    return sal.labels[target - sal.start_pc];
                }
                if target == sal.end_pc {
                    return sal.after_lbl;
                }
            }
            self.pc_labels[target]
        }

        #[inline(always)]
        fn active_return_lbl(&self) -> Label {
            self.inline_stack
                .last()
                .map_or_else(|| self.return_lbl(), |f| f.ret_lbl)
        }

        #[inline(always)]
        fn active_this_off(&self) -> i32 {
            self.inline_stack
                .last()
                .map_or(SAVE_THIS_OFF, |f| f.this_off)
        }

        #[inline(always)]
        fn active_float_known(&self, pc: usize) -> u8 {
            self.inline_stack.last().map_or_else(
                || self.plan.float_known_pc.get(pc).copied().unwrap_or(0),
                |f| f.hints.float_known_pc.get(pc).copied().unwrap_or(0),
            )
        }

        #[inline(always)]
        fn active_rhs_const_i32(&self, pc: usize) -> Option<i32> {
            self.inline_stack.last().map_or_else(
                || self.plan.rhs_const_i32.get(pc).copied().flatten(),
                |f| f.hints.rhs_const_i32.get(pc).copied().flatten(),
            )
        }

        #[inline(always)]
        fn active_strict_eq_interned_str(&self, pc: usize) -> bool {
            self.inline_stack.last().map_or_else(
                || {
                    self.plan
                        .strict_eq_interned_str_pc
                        .get(pc)
                        .copied()
                        .unwrap_or(false)
                },
                |f| {
                    f.hints
                        .strict_eq_interned_str_pc
                        .get(pc)
                        .copied()
                        .unwrap_or(false)
                },
            )
        }

        #[inline(always)]
        fn active_dead_undef(&self, pc: usize) -> bool {
            self.inline_stack.is_empty()
                && self.plan.dead_undef_pc.get(pc).copied().unwrap_or(false)
        }

        #[inline(always)]
        fn active_bitop_only(&self, pc: usize) -> bool {
            self.inline_stack.is_empty()
                && self
                    .plan
                    .get_elem_bitop_only
                    .get(pc)
                    .copied()
                    .unwrap_or(false)
        }

        #[inline(always)]
        fn active_ta_hoist(&self, pc: usize) -> Option<u8> {
            if self.inline_stack.is_empty() {
                self.plan.ta_hoist_pc.get(pc).copied().flatten()
            } else {
                None
            }
        }

        #[inline(always)]
        fn active_cse_op(&self, pc: usize) -> CseSlotOp {
            if self.inline_stack.is_empty() {
                self.plan
                    .cse_plan
                    .ops
                    .get(pc)
                    .copied()
                    .unwrap_or(CseSlotOp::Normal)
            } else {
                CseSlotOp::Normal
            }
        }

        #[inline(always)]
        fn active_slow_clear_mask(&self, pc: usize) -> u8 {
            if self.inline_stack.is_empty() {
                self.plan
                    .cse_plan
                    .slow_clear_mask
                    .get(pc)
                    .copied()
                    .unwrap_or(0)
            } else {
                self.active_caller_cse_mask
            }
        }

        #[inline(always)]
        fn active_call_arg_f64_mask(&self, pc: usize) -> u8 {
            self.inline_stack.last().map_or_else(
                || self.plan.call_arg_f64_mask.get(pc).copied().unwrap_or(0),
                |f| f.hints.call_arg_f64_mask.get(pc).copied().unwrap_or(0),
            )
        }

        /// Zero every stack-cached CSE pointer slot (both `obj_ptr @ +0` and `ov_ptr/way @ +8`)
        /// whose bit is set in `mask`. Emits 0 bytes when `mask == 0`!
        #[inline]
        fn emit_clear_cse_mask(&mut self, mask: u8) {
            if mask == 0 {
                return;
            }
            for s in 0..bb_cse::MAX_CSE_SLOTS {
                if (mask & (1u8 << s)) != 0 {
                    let off = self.cse_off + (s as i32) * 16;
                    self.a.mov_mi64_sext(Reg::Rsp, off, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, off + 8, 0);
                }
            }
        }

        #[inline]
        fn has_any_slow_clear(&self, pc: usize, extra_cse_mask: u8) -> bool {
            if (extra_cse_mask | self.active_slow_clear_mask(pc)) != 0 {
                return true;
            }
            if !self.plan.ta_hoist_slots.is_empty() {
                return true;
            }
            if self
                .inline_stack
                .iter()
                .any(|f| f.known_this_shape.is_some() || f.this_ov_ptr_off.is_some())
            {
                return true;
            }
            if self.active_split_recv.is_some() {
                return true;
            }
            self.self_entry_lbl.is_some()
                && (!self.plan.pure_self_call_pcs.is_empty()
                    || self.plan.hoisted_self_binding.is_some())
        }

        /// Clear active CSE pointer slots, ALL loop-hoisted `Array`/`TypedArray` data pointers
        /// (`ta_hoist_slots`), AND any enclosing inline frames' `this_ptr_off` on a cold C-ABI
        /// slow path that may invoke user JS (`valueOf`, getters, Proxy, `ab.transfer()`,
        /// `arr.length = 0`) or GC. Emits 0 bytes on normal chunks with no live slots!
        #[inline]
        fn emit_clear_cse_and_inline_on_slow(&mut self, pc: usize) {
            let mask = self.active_slow_clear_mask(pc);
            self.emit_clear_cse_mask(mask);
            for s in 0..self.plan.ta_hoist_slots.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (s as i32) * 16, 0);
            }
            for depth in 0..self.inline_stack.len() {
                if self.inline_stack[depth].known_this_shape.is_some() {
                    let ptr_off = self.inline_stack[depth].this_ptr_off;
                    self.a.mov_mi64_sext(Reg::Rsp, ptr_off, 0);
                }
                if let Some((ov_off, _)) = self.inline_stack[depth].this_ov_ptr_off {
                    self.a.mov_mi64_sext(Reg::Rsp, ov_off, 0);
                }
            }
            if let Some(ref mut split) = self.active_split_recv {
                self.a.mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off, 0);
                if split.cached_ov_max_idx.is_some() {
                    self.a
                        .mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off + 8, 0);
                }
                split.maybe_invalidated = true;
            }
            if self.self_entry_lbl.is_some()
                && (!self.plan.pure_self_call_pcs.is_empty()
                    || self.plan.hoisted_self_binding.is_some())
            {
                self.a.mov_mi32(Reg::Rsp, TMP_SLOT4_OFF, 1);
            }
        }

        #[inline(always)]
        fn mark_inline_this_maybe_invalidated(&mut self) {
            for f in &mut self.inline_stack {
                f.this_ptr_maybe_invalidated = true;
            }
        }

        #[inline(always)]
        fn site_val(&self, pc: usize) -> u64 {
            ((self.active_chunk_idx() as u64) << 32) | (pc as u64)
        }

        #[inline(always)]
        fn pin_of(&self, reg: u16) -> Option<(Reg, PinRepr)> {
            self.plan.pin_map.get(reg as usize).copied().flatten()
        }

        #[inline(always)]
        fn is_unboxed_i32(&self, reg: u16) -> Option<Reg> {
            match self.pin_of(reg) {
                Some((hw, PinRepr::UnboxedI32)) => Some(hw),
                _ => None,
            }
        }

        #[inline(always)]
        fn is_pinned_boxed(&self, reg: u16) -> Option<Reg> {
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => Some(hw),
                _ => None,
            }
        }

        #[inline(always)]
        fn may_be_u48(&self, reg: u16) -> bool {
            self.plan
                .may_be_u48
                .get(reg as usize)
                .copied()
                .unwrap_or(false)
        }

        #[inline(always)]
        fn load_objs_ptr_prologue(&mut self) {
            self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        }

        #[inline(always)]
        fn reload_objs_ptr(&mut self) {
            // Unconditionally refresh R12 from `vm.objects_ptr` after any call that could allocate
            // or grow the heap backing buffer (1 L1 load, eliminates stale-R12 SIGSEGV if the heap
            // ever moves off fixed mmap!).
            self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        }

        /// Unbox a NaN-boxed numeric value (`f64`, `TAG_INT`, or optional `TAG_U48`) from `val_reg`
        /// into `dst` without modifying `val_reg`. Jumps to `not_num` on any non-number tag.
        fn emit_unbox_num_to_xmm(
            &mut self,
            dst: Xmm,
            val_reg: Reg,
            tmp: Reg,
            may_u48: bool,
            not_num: Label,
        ) {
            debug_assert!(val_reg != tmp);
            let is_int = self.a.create_label();
            let check_u48 = if may_u48 {
                Some(self.a.create_label())
            } else {
                None
            };
            let done = self.a.create_label();

            self.a.mov_rr(tmp, val_reg);
            self.a.shr_ri(tmp, 48);
            self.a.cmp32_ri(tmp, TAG_INT_HI);
            self.a.jcc(Cc::E, is_int);
            self.a.jcc(Cc::A, check_u48.unwrap_or(not_num));
            self.a.movq_xmm_r64(dst, val_reg);
            self.a.jmp(done);

            self.a.bind_label(is_int);
            self.a.cvtsi2sd_xmm_r32(dst, val_reg);
            if let Some(u48_lbl) = check_u48 {
                self.a.jmp(done);
                self.a.bind_label(u48_lbl);
                self.a.cmp32_ri(tmp, TAG_U48_HI);
                self.a.jcc(Cc::Ne, not_num);
                self.a.mov_rr(tmp, val_reg);
                self.a.shl_ri(tmp, 16);
                self.a.shr_ri(tmp, 16);
                self.a.cvtsi2sd_xmm_r64(dst, tmp);
            }
            self.a.bind_label(done);
        }

        /// Move IEEE-754 `f64` from `src` to `dst`, canonicalizing ANY NaN (including negative or
        /// signaling NaNs) to `Value::NAN` (`0x7FF8_0000_0000_0000`) so it can never collide with
        /// NaN-box tags (`>= 0xFFF9_0000_0000_0000`).
        #[inline]
        fn emit_box_xmm_canon_nan(&mut self, dst: Reg, src: Xmm) {
            let ok = self.a.create_label();
            self.a.movq_r64_xmm(dst, src);
            self.a.ucomisd(src, src);
            self.a.jnp(ok);
            self.a.mov_r_imm64(dst, Value::NAN.bits());
            self.a.bind_label(ok);
        }

        /// Box IEEE-754 `f64` in `src` into `dst`: canonicalizes NaN, and re-boxes exact `i32`
        /// values (excluding `-0.0`!) into `TAG_INT` so downstream integer fast paths stay 100% hot.
        fn emit_box_xmm_maybe_int(&mut self, dst: Reg, src: Xmm, tmp_xmm: Xmm, tmp_gpr: Reg) {
            debug_assert!(dst != tmp_gpr && src != tmp_xmm);
            let is_nan = self.a.create_label();
            let box_int = self.a.create_label();
            let done = self.a.create_label();

            self.a.movq_r64_xmm(dst, src);
            self.a.ucomisd(src, src);
            self.a.jp(is_nan);
            self.a.cvttsd2si_r32_xmm(tmp_gpr, src);
            self.a.cvtsi2sd_xmm_r32(tmp_xmm, tmp_gpr);
            self.a.ucomisd(src, tmp_xmm);
            self.a.jcc(Cc::Ne, done);
            self.a.test32_rr(tmp_gpr, tmp_gpr);
            self.a.jcc(Cc::Ne, box_int);
            self.a.test_rr(dst, dst);
            self.a.jcc(Cc::S, done); // preserve -0.0 as raw f64!
            self.a.bind_label(box_int);
            self.box_int_zext(dst, tmp_gpr);
            self.a.jmp(done);
            self.a.bind_label(is_nan);
            self.a.mov_r_imm64(dst, Value::NAN.bits());
            self.a.bind_label(done);
        }

        /// Convert raw IEEE-754 `f64` bits in `val_reg` to exact ECMA-262 `ToInt32` (zero-extended
        /// in `dst`) for all finite floats in `(-2^63, 2^63)`; jumps to `slow` on NaN / ±Inf / `|f| >= 2^63`.
        #[inline]
        fn emit_f64_to_i32_checked(&mut self, dst: Reg, val_reg: Reg, tmp: Reg, slow: Label) {
            debug_assert!(dst != tmp);
            self.a.movq_xmm_r64(Xmm::Xmm0, val_reg);
            self.a.cvttsd2si_r64_xmm(dst, Xmm::Xmm0);
            self.a.mov_r_imm64(tmp, i64::MIN as u64);
            self.a.cmp_rr(dst, tmp);
            self.a.jcc(Cc::E, slow);
            self.a.mov32_rr(dst, dst);
        }

        #[inline(always)]
        fn check_exc(&mut self, reg: Reg) {
            debug_assert!(reg != Reg::Rcx);
            self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
            self.a.cmp_rr(reg, Reg::Rcx);
            self.a.jcc(Cc::E, self.exc_lbl);
        }

        /// Jump to `exc_lbl` if `reg >= JIT_EXCEPTION_BITS` (both `JIT_EXCEPTION_BITS` and
        /// `JIT_GC_SAFEPOINT_BITS`, distinguished at `exc_lbl` via `vm.gc_bailout_prepared`).
        fn check_exc_or_gc(&mut self, reg: Reg) {
            debug_assert!(reg != Reg::Rcx);
            self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
            self.a.cmp_rr(reg, Reg::Rcx);
            self.a.jcc(Cc::Ae, self.exc_lbl);
        }

        /// Box zero-extended 32-bit int in `src` into `dst` (`dst = TAG_INT | src`).
        #[inline(always)]
        fn box_int_zext(&mut self, dst: Reg, src: Reg) {
            debug_assert!(dst != src);
            self.a.mov_r_imm64(dst, TAG_INT);
            self.a.or_rr(dst, src);
        }

        /// Convert `reg` from internal `TAG_U48` (`>= 0xFFFF_0000_0000_0000`) to exact IEEE-754
        /// `f64` NaN-boxed `Value` in-place via out-of-line cold conversion (when called from hot
        /// code) or inline (when already in cold code).
        fn emit_canon_u48_hot(&mut self, reg: Reg, scratch: Reg) {
            debug_assert!(reg != scratch);
            let fix = self.a.create_label();
            let ok = self.a.create_label();
            self.a.mov_r_imm64(scratch, TAG_U48);
            self.a.cmp_rr(reg, scratch);
            self.a.jcc(Cc::Ae, fix);
            self.a.bind_label(ok);

            self.a.enter_cold();
            self.a.bind_label(fix);
            self.a.shl_ri(reg, 16);
            self.a.shr_ri(reg, 16);
            self.a.cvtsi2sd_xmm0_r64(reg);
            self.a.movq_r64_xmm0(reg);
            self.a.jmp(ok);
            self.a.leave_cold();
        }

        /// Inline `TAG_U48` canonicalization (safe to call inside `enter_cold()`!).
        fn emit_canon_u48_inline(&mut self, reg: Reg, scratch: Reg) {
            debug_assert!(reg != scratch);
            let ok = self.a.create_label();
            self.a.mov_r_imm64(scratch, TAG_U48);
            self.a.cmp_rr(reg, scratch);
            self.a.jcc(Cc::B, ok);
            self.a.shl_ri(reg, 16);
            self.a.shr_ri(reg, 16);
            self.a.cvtsi2sd_xmm0_r64(reg);
            self.a.movq_r64_xmm0(reg);
            self.a.bind_label(ok);
        }

        #[inline(always)]
        fn set_last_rax_if_unpinned(&mut self, vreg: u16) {
            if !self.is_captured(vreg) && self.pin_of(vreg).is_none() {
                self.last_rax_vreg = Some(vreg);
            } else {
                self.last_rax_vreg = None;
            }
        }

        /// Load virtual register `reg` into scratch `dst` (boxed `Value`, possibly `TAG_U48`).
        /// Clobbers `R10`/`R11` ONLY when `self.is_captured(reg)`.
        fn load_reg_raw(&mut self, dst: Reg, reg: u16) {
            let cached = self.last_rax_vreg.take();
            if self.is_captured(reg) {
                debug_assert!(dst != Reg::R10 && dst != Reg::R11);
                let from_stack = self.a.create_label();
                let done = self.a.create_label();
                let cell_disp = self.cells_off + (reg as i32) * 4;
                self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
                self.a.cmp32_ri(Reg::R10, -1);
                self.a.jcc(Cc::E, from_stack);
                self.a.shl_ri(Reg::R10, 4);
                self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_rm64(dst, Reg::R10, 8);
                self.a.jmp(done);
                self.a.bind_label(from_stack);
                self.a.mov_rm64(dst, Reg::R13, (reg as i32) * 8);
                self.a.bind_label(done);
                return;
            }
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(dst, hw),
                Some((hw, PinRepr::UnboxedI32)) => {
                    self.a.mov_r_imm64(dst, TAG_INT);
                    self.a.or_rr(dst, hw);
                }
                None => {
                    if cached == Some(reg) {
                        if dst != Reg::Rax {
                            self.a.mov_rr(dst, Reg::Rax);
                        }
                    } else {
                        self.a.mov_rm64(dst, Reg::R13, (reg as i32) * 8);
                    }
                }
            }
        }

        /// Load virtual register `reg` into `dst`, guaranteed canonical JS `Value` (never `TAG_U48`).
        /// Safe in hot code (uses cold stub for `TAG_U48`).
        fn load_reg_canon(&mut self, dst: Reg, reg: u16, scratch: Reg) {
            self.load_reg_raw(dst, reg);
            if self.may_be_u48(reg) {
                self.emit_canon_u48_hot(dst, scratch);
            }
        }

        /// Cold-stream-safe variant of `load_reg_canon` (never toggles `enter_cold`/`leave_cold`
        /// and never consumes stale hot `last_rax_vreg`).
        fn load_reg_canon_cold(&mut self, dst: Reg, reg: u16, scratch: Reg) {
            self.last_rax_vreg = None;
            self.load_reg_raw(dst, reg);
            if self.may_be_u48(reg) {
                self.emit_canon_u48_inline(dst, scratch);
            }
        }

        /// Store boxed `src` into virtual register `reg` (for non-`UnboxedI32` destinations).
        /// Clobbers `R10`/`R11` ONLY when `self.is_captured(reg)`.
        fn store_reg_raw(&mut self, reg: u16, src: Reg) {
            if self.is_captured(reg) {
                debug_assert!(src != Reg::R10 && src != Reg::R11);
                self.a.mov_mr64(Reg::R13, (reg as i32) * 8, src);
                let done = self.a.create_label();
                let cell_disp = self.cells_off + (reg as i32) * 4;
                self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
                self.a.cmp32_ri(Reg::R10, -1);
                self.a.jcc(Cc::E, done);
                self.a.shl_ri(Reg::R10, 4);
                self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_mr64(Reg::R10, 8, src);
                self.a.bind_label(done);
                return;
            }
            match self.pin_of(reg) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, src),
                Some((hw, PinRepr::UnboxedI32)) => self.a.mov32_rr(hw, src),
                None => self.a.mov_mr64(Reg::R13, (reg as i32) * 8, src),
            }
        }

        /// Sync & canonicalize contiguous virtual register range `[base .. base + count]` into
        /// `[R13 + base*8 ..]` so it can be passed zero-copy as `*const u64` to calls/arrays/objects!
        /// Clobbers `RAX`, `RCX` (and `R10`/`R11` if any reg in range is captured).
        fn prepare_contiguous_range(&mut self, base: u16, count: usize) {
            self.last_rax_vreg = None;
            for i in 0..count {
                let r = base + i as u16;
                if self.is_captured(r) {
                    self.load_reg_raw(Reg::Rax, r);
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    continue;
                }
                match self.pin_of(r) {
                    Some((hw, PinRepr::Boxed)) => {
                        if self.may_be_u48(r) {
                            self.a.mov_rr(Reg::Rax, hw);
                            self.emit_canon_u48_hot(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        } else {
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, hw);
                        }
                    }
                    Some((hw, PinRepr::UnboxedI32)) => {
                        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        self.a.or_rr(Reg::Rax, hw);
                        self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    }
                    None => {
                        if self.may_be_u48(r) {
                            self.a.mov_rm64(Reg::Rax, Reg::R13, (r as i32) * 8);
                            self.emit_canon_u48_hot(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        }
                    }
                }
            }
        }

        /// Cold-stream-safe variant of `prepare_contiguous_range` (never toggles `enter_cold`/`leave_cold`).
        fn prepare_contiguous_range_cold(&mut self, base: u16, count: usize) {
            self.last_rax_vreg = None;
            for i in 0..count {
                let r = base + i as u16;
                if self.is_captured(r) {
                    self.load_reg_raw(Reg::Rax, r);
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    continue;
                }
                match self.pin_of(r) {
                    Some((hw, PinRepr::Boxed)) => {
                        if self.may_be_u48(r) {
                            self.a.mov_rr(Reg::Rax, hw);
                            self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        } else {
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, hw);
                        }
                    }
                    Some((hw, PinRepr::UnboxedI32)) => {
                        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        self.a.or_rr(Reg::Rax, hw);
                        self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                    }
                    None => {
                        if self.may_be_u48(r) {
                            self.a.mov_rm64(Reg::Rax, Reg::R13, (r as i32) * 8);
                            self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                        }
                    }
                }
            }
        }

        /// Flush all pinned registers (`Rbp`, `R14`, `R15`) into their shadow slots in `[R13]`
        /// (boxing `UnboxedI32` with `TAG_INT`). Clobbers `RCX` & `RDX`.
        fn flush_all_pinned_to_stack(&mut self) {
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    let disp = (slot.vreg as i32) * 8;
                    match slot.repr {
                        PinRepr::Boxed => self.a.mov_mr64(Reg::R13, disp, slot.hw),
                        PinRepr::UnboxedI32 => {
                            self.a.mov_r_imm64(Reg::Rdx, TAG_INT);
                            self.a.or_rr(Reg::Rdx, slot.hw);
                            self.a.mov_mr64(Reg::R13, disp, Reg::Rdx);
                        }
                    }
                }
            }
        }

        /// Emit dead-fill-eliminated initialization of non-param local slots (`param_count..frame_regs`).
        /// Clobbers ONLY `RAX` and `R8` (preserving `RSI`, `RDX`, `RCX` for caller argument handling!).
        fn emit_init_nonparam_locals(&mut self, start_param_fill: usize) {
            let n_regs = self.plan.frame_regs;
            let need_list = &self.plan.init_undef_regs;
            let param_slots = start_param_fill;
            let total_stores = param_slots + need_list.len();
            if total_stores == 0 {
                return;
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            if total_stores <= 10 {
                for i in 0..param_slots {
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
                for &r in need_list {
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                }
            } else {
                self.a.xor32_rr(Reg::R8, Reg::R8);
                let fill_lbl = self.a.create_label();
                self.a.bind_label(fill_lbl);
                self.a.mov_mr64_sib(Reg::R13, Reg::R8, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R8, 1);
                self.a.cmp_ri(Reg::R8, n_regs as i32);
                self.a.jcc(Cc::B, fill_lbl);
            }
        }

        fn emit_init_frame_auxiliary(&mut self) {
            if self.has_ic_slab {
                self.a
                    .mov_rm64(Reg::R8, Reg::Rbx, VM_LOOP_IC_BASES_PTR_OFF as i32);
                if let Some(disp) = self
                    .chunk_idx
                    .checked_mul(8)
                    .and_then(|o| i32::try_from(o).ok())
                {
                    self.a.mov_rm64(Reg::R8, Reg::R8, disp);
                } else {
                    self.a.mov_r_imm32(Reg::R9, self.chunk_idx as u32);
                    self.a.mov_rm64_sib(Reg::R8, Reg::R8, Reg::R9, 8, 0);
                }
                self.a.mov_mr64(Reg::Rsp, SAVE_IC_BASE_OFF, Reg::R8);
            }
            if self.plan.has_captured_locals {
                let n = self.plan.frame_regs.max(1);
                self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
                self.a.mov_r_imm32(Reg::R9, n as u32);
                let cell_loop = self.a.create_label();
                self.a.bind_label(cell_loop);
                self.a.mov_mi32(Reg::R8, 0, -1);
                self.a.add_ri(Reg::R8, 4);
                self.a.sub_ri(Reg::R9, 1);
                self.a.jcc(Cc::Ne, cell_loop);
            }
            if self.plan.has_handlers {
                self.a.mov_mi64_sext(Reg::Rsp, HANDLER_SP_OFF, 0);
            }
            if self.plan.has_finally {
                self.a.mov_mi64_sext(Reg::Rsp, FINALLY_SP_OFF, 0);
            }
            for i in 0..self.plan.fast_iter_regs.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.iters_off + (i as i32) * 16, 0);
            }
            for i in 0..self.plan.ta_hoist_slots.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (i as i32) * 16, 0);
            }
            if !self.plan.virtual_matches.is_empty() {
                self.a.mov_mi32(Reg::Rsp, self.vmatch_off + 264, -2);
            }
            for i in 0..self.plan.virtual_obj_keys.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.vkeys_off + (i as i32) * 32, 0);
            }
            for s in 0..self.plan.cse_plan.num_slots {
                let off = self.cse_off + (s as i32) * 16;
                self.a.mov_mi64_sext(Reg::Rsp, off, 0);
                self.a.mov_mi64_sext(Reg::Rsp, off + 8, 0);
            }
            if !self.plan.sroa_slots.is_empty() {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                self.a.mov_r_imm64(Reg::R9, Value::EMPTY.bits());
                for info in &self.plan.sroa_slots {
                    for k in 0..(info.field_count as u16) {
                        self.a.mov_mr64(
                            Reg::R13,
                            ((info.scalar_base + k) as i32) * 8,
                            Reg::R8,
                        );
                    }
                    self.a
                        .mov_mr64(Reg::R13, (info.mat_slot as i32) * 8, Reg::R9);
                }
            }
        }

        // ---- SelfIntKernel: Raw x86-64 Register-to-Register Self-Recursion Kernel ----

        /// Guarded outer trampoline into `SelfIntKernel` (zero `vm` pointer traffic, zero NaN-boxing,
        /// zero `jit_depth` memory traffic inside recursion). On ANY guard failure or inner bailout
        /// (non-i32 arg, monkey-patched binding, active interrupt/fuel, i32 overflow, or depth cap),
        /// cleanly restores entry arguments and falls straight through into the normal boxed body.
        fn emit_self_int_kernel_trampoline(&mut self, entry_mode: SelfEntryMode) {
            let Some(kplan) = self.plan.self_int_kernel.clone() else {
                return;
            };
            let Some(kernel_lbl) = self.self_kernel_lbl else {
                return;
            };
            let bail_lbl = self.a.create_label();

            // Save entry argument registers needed by the normal prologue if we bail!
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rdx); // args_ptr
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rcx); // argc
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi); // arg0
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi); // arg0
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rdx); // arg1
                }
            }

            // 1. Guard argc (FullCall) & all arguments are TAG_INT -> unbox into Rdi, Rsi, Rdx
            let pc_cnt = kplan.param_count as usize;
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.cmp32_ri(Reg::Rcx, pc_cnt as i32);
                    self.a.jcc(Cc::B, bail_lbl);
                    // Read boxed args from [Rdx + i*8] into R8..R10, guard TAG_INT_HI
                    for i in 0..pc_cnt {
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, (i * 8) as i32);
                        self.a.mov_rr(Reg::R8, Reg::Rax);
                        self.a.shr_ri(Reg::R8, 48);
                        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, bail_lbl);
                    }
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
            }

            // 2. Guard interrupt word == 0 (also pins R12 = interrupt_word_ptr for the inner kernel!)
            self.a
                .mov_rm64(Reg::R12, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R12, 0, 0);
            self.a.jcc(Cc::Ne, bail_lbl);

            // 3. Guard self-binding has NOT been monkey-patched!
            match kplan.self_ref {
                SelfCallRef::Global(atom) => {
                    self.a.mov_r_imm32(Reg::R8, atom);
                    self.a.cmp_rm64(Reg::R8, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, bail_lbl);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R8, Reg::R9, Reg::R8, 8, 0);
                    self.a.mov_rm32(Reg::R9, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfCallRef::Upvalue(uv_idx) => {
                    let uv_closed = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, bail_lbl);
                    self.a.mov_rm32(Reg::R8, Reg::R8, (uv_idx as i32) * 4);
                    self.a.shl_ri(Reg::R8, 4);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::R9);
                    self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                    self.a.cmp_m8_i(Reg::R8, 0, 0);
                    self.a.jcc(Cc::Ne, uv_closed);
                    self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R9, Reg::R8, Reg::R9, 8, 0);
                    self.a.bind_label(uv_closed);
                    self.a.mov_rm32(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::R8, Reg::Rax);
                    self.a.cmp_rr(Reg::R9, Reg::R8);
                    self.a.jcc(Cc::Ne, bail_lbl);
                }
                SelfCallRef::SelfClosure => {}
            }

            // 4. Compute safe remaining recursion depth in R10d = min(max_depth - jit_depth, 2048)
            self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.cmp_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ae, bail_lbl);
            self.a.sub_rr(Reg::R9, Reg::R8);
            self.a.mov_r_imm32(Reg::R8, 2048);
            self.a.cmp_rr(Reg::R9, Reg::R8);
            self.a.cmovcc(Cc::A, Reg::R9, Reg::R8);
            self.a.mov32_rr(Reg::R10, Reg::R9);

            // 5. Load raw i32 args into Rdi [, Rsi [, Rdx]] and invoke inner kernel via R15!
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm32(Reg::Rdi, Reg::R8, 0);
                    if pc_cnt >= 2 {
                        self.a.mov_rm32(Reg::Rsi, Reg::R8, 8);
                    }
                    if pc_cnt >= 3 {
                        self.a.mov_rm32(Reg::Rdx, Reg::R8, 16);
                    }
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov32_rr(Reg::Rdi, Reg::Rsi);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov32_rr(Reg::Rdi, Reg::Rsi);
                    self.a.mov32_rr(Reg::Rsi, Reg::Rdx);
                }
            }

            self.a.xor32_rr(Reg::R11, Reg::R11); // bail flag = 0
            self.a.mov_r_imm32(Reg::R14, 4096); // periodic async interrupt poll countdown
            self.a.lea_rip_label(Reg::R15, kernel_lbl);
            self.a.call_r(Reg::R15);
            self.a.test32_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, bail_lbl);

            // Success! Box zero-extended i32 in Rax as TAG_INT and return directly!
            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(self.epilogue_lbl);

            // Bail: restore entry registers and fall through seamlessly into the normal boxed prologue!
            self.a.bind_label(bail_lbl);
            match entry_mode {
                SelfEntryMode::FullCall => {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF);
                }
                SelfEntryMode::Fn1 => {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                }
                SelfEntryMode::Cmp2 => {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
                }
            }
        }

        /// Emit the inner raw x86-64 integer self-recursion kernel once inside `ExecMem`.
        /// ABI: `Edi[, Esi[, Edx]]` = args (`i32`), `R10d` = remaining depth, `R11d` = bail flag (`0`),
        /// `R12` = `vm.interrupt_word_ptr`, `R15` = `&self_kernel_lbl`. Returns `Eax` (`i32`).
        fn emit_self_int_kernel_body(&mut self) {
            let Some(kplan) = self.plan.self_int_kernel.clone() else {
                return;
            };
            let Some(kernel_lbl) = self.self_kernel_lbl else {
                return;
            };

            let code_len = self.chunk.code.len();
            let start_pc = kplan.leaf_base.map_or(0, |lb| lb.rec_pc);

            // Exact linear simulation of which virtual registers ever need a stack spill slot!
            // Eliminates ALL stack stores for `LoadInt` and single-use temporaries (`n-1`, `n-2`, `r1+r2`).
            let mut needs_spill = vec![false; kplan.frame_regs];
            {
                let mut sim_const: Vec<Option<i32>> = vec![None; kplan.frame_regs];
                let mut sim_eax: Option<u16> = None;
                let mut sp0 = true;
                let mut sp1 = kplan.param_count >= 2;
                let mut sp2 = kplan.param_count >= 3;
                let mut mark_read =
                    |v: u16, c: &[Option<i32>], ex: Option<u16>, p0: bool, p1: bool, p2: bool| {
                        let vi = v as usize;
                        let in_reg = c[vi].is_some()
                            || ex == Some(v)
                            || (v == 0 && p0)
                            || (v == 1 && p1)
                            || (v == 2 && p2);
                        if !in_reg {
                            needs_spill[vi] = true;
                        }
                    };
                for pc in start_pc..code_len {
                    if pc > start_pc && self.plan.is_jump_target[pc] {
                        sim_const.fill(None);
                        sim_eax = None;
                        sp0 = false;
                        sp1 = false;
                        sp2 = false;
                    }
                    let ins = self.chunk.code[pc];
                    match ins.op {
                        Op::LoadInt => {
                            let d = ins.dst as usize;
                            sim_const[d] = Some(ins.get_i32());
                            if sim_eax == Some(ins.dst) {
                                sim_eax = None;
                            }
                            if d == 0 {
                                sp0 = false;
                            } else if d == 1 {
                                sp1 = false;
                            } else if d == 2 {
                                sp2 = false;
                            }
                        }
                        Op::LoadUndefined
                        | Op::GetGlobal
                        | Op::GetUpvalue
                        | Op::LoadSuperCtor
                        | Op::Jump
                        | Op::ReturnUndefined => {}
                        Op::Move | Op::AddIntImm | Op::Neg => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = if ins.op == Op::Move {
                                sim_const[ins.a as usize]
                            } else {
                                None
                            };
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::Inc | Op::Dec => {
                            mark_read(ins.dst, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::Add
                        | Op::Sub
                        | Op::Mul
                        | Op::BitAnd
                        | Op::BitOr
                        | Op::BitXor
                        | Op::Shl
                        | Op::Shr => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            mark_read(ins.b, &sim_const, sim_eax, sp0, sp1, sp2);
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            if ins.dst == 0 {
                                sp0 = false;
                            } else if ins.dst == 1 {
                                sp1 = false;
                            } else if ins.dst == 2 {
                                sp2 = false;
                            }
                        }
                        Op::LtJumpFalse
                        | Op::LteJumpFalse
                        | Op::GtJumpFalse
                        | Op::GteJumpFalse
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse => {
                            mark_read(ins.dst, &sim_const, sim_eax, sp0, sp1, sp2);
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                            // If `ins.dst` wasn't in Edi/Esi/Edx/Eax, cmp loads it into Eax
                            if !((ins.dst == 0 && sp0)
                                || (ins.dst == 1 && sp1)
                                || (ins.dst == 2 && sp2)
                                || sim_eax == Some(ins.dst))
                            {
                                sim_eax = Some(ins.dst);
                            }
                        }
                        Op::Call => {
                            for k in 0..kplan.param_count as u16 {
                                mark_read(ins.b + k, &sim_const, sim_eax, sp0, sp1, sp2);
                            }
                            sim_const[ins.dst as usize] = None;
                            sim_eax = Some(ins.dst);
                            sp0 = false;
                            sp1 = false;
                            sp2 = false;
                        }
                        Op::Return => {
                            mark_read(ins.a, &sim_const, sim_eax, sp0, sp1, sp2);
                        }
                        _ => unreachable!(),
                    }
                }
            }

            let mut spill_off: Vec<i32> = vec![-1; kplan.frame_regs];
            let mut n_spilled = 0usize;
            for r in 0..kplan.frame_regs {
                if needs_spill[r] {
                    spill_off[r] = (n_spilled * 4) as i32;
                    n_spilled += 1;
                }
            }
            let kframe = if n_spilled > 0 {
                align_up(n_spilled * 4, 8) as i32
            } else {
                0
            };

            let bail_entry = self.a.create_label();
            let bail_body = self.a.create_label();
            let mut kpc_labels = Vec::with_capacity(code_len);
            for _ in 0..code_len {
                kpc_labels.push(self.a.create_label());
            }

            self.a.bind_label(kernel_lbl);

            // Fast associative tail-loop specialization (`if (n <cc> k) return base; return f(n+s1) + f(n+s2)`):
            // Eliminates ~62% of recursive calls & ALL stack loads/stores in the hot loop while
            // keeping 100% exact i32 overflow, call-depth (`RangeError`), and interrupt soundness!
            if let (Some(lb), Some(tail)) = (kplan.leaf_base, kplan.tail_add) {
                let rec_entry = self.a.create_label();
                let tail_loop = self.a.create_label();
                let got_r1 = self.a.create_label();
                let bail_tail = self.a.create_label();
                let poll_int = self.a.create_label();
                let after_poll = self.a.create_label();

                // 4-instruction leaf base case BEFORE any stack push!
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), rec_entry);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.ret();

                self.a.bind_label(rec_entry);
                self.a.push(Reg::Rbp);
                self.a.push(Reg::R13);
                self.a.push(Reg::R10);
                self.a.mov32_rr(Reg::Rbp, Reg::Rdi); // ebp = n
                self.a.xor32_rr(Reg::R13, Reg::R13); // r13d = acc = 0

                self.a.bind_label(tail_loop);
                self.a.sub32_ri(Reg::R14, 1);
                self.a.jcc(Cc::E, poll_int);
                self.a.bind_label(after_poll);
                self.a.sub32_ri(Reg::R10, 1);
                self.a.jcc(Cc::Be, bail_tail);

                // Compute arg = n + step_call, with 3-insn inline leaf bypass!
                self.a.mov32_rr(Reg::Rdi, Reg::Rbp);
                self.a.add32_ri(Reg::Rdi, tail.step_call);
                self.a.jcc(Cc::O, bail_tail);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(lb.true_cc, got_r1);
                self.a.call_r(Reg::R15);
                self.a.test32_rr(Reg::R11, Reg::R11);
                self.a.jcc(Cc::Ne, bail_tail);
                self.a.bind_label(got_r1);

                self.a.add32_rr(Reg::R13, Reg::Rax);
                self.a.jcc(Cc::O, bail_tail);

                // Tail step: n += step_loop; loop while !(n <true_cc> imm)
                self.a.add32_ri(Reg::Rbp, tail.step_loop);
                self.a.jcc(Cc::O, bail_tail);
                self.a.cmp32_ri(Reg::Rbp, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), tail_loop);

                // Add final base(n) and return acc!
                if lb.ret_param0 {
                    self.a.add32_rr(Reg::R13, Reg::Rbp);
                    self.a.jcc(Cc::O, bail_tail);
                } else if lb.ret_const != 0 {
                    self.a.add32_ri(Reg::R13, lb.ret_const);
                    self.a.jcc(Cc::O, bail_tail);
                }
                self.a.mov32_rr(Reg::Rax, Reg::R13);
                self.a.pop(Reg::R10);
                self.a.pop(Reg::R13);
                self.a.pop(Reg::Rbp);
                self.a.ret();

                self.a.bind_label(bail_tail);
                self.a.mov_r_imm32(Reg::R11, 1);
                self.a.pop(Reg::R10);
                self.a.pop(Reg::R13);
                self.a.pop(Reg::Rbp);
                self.a.ret();

                self.a.bind_label(poll_int);
                self.a.cmp_m32_i(Reg::R12, 0, 0);
                self.a.jcc(Cc::Ne, bail_tail);
                self.a.mov_r_imm32(Reg::R14, 4096);
                self.a.jmp(after_poll);
                return;
            }

            // Peelable leaf base case BEFORE frame setup, depth check, or interrupt load!
            // 50% of calls (`fib(0)`/`fib(1)`) execute in 4 instructions with ZERO stack traffic!
            if let Some(lb) = kplan.leaf_base {
                let rec_entry = self.a.create_label();
                self.a.cmp32_ri(Reg::Rdi, lb.imm);
                self.a.jcc(invert_cc(lb.true_cc), rec_entry);
                if lb.ret_param0 {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                } else if lb.ret_const == 0 {
                    self.a.xor32_rr(Reg::Rax, Reg::Rax);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                }
                self.a.ret();
                self.a.bind_label(rec_entry);
            }

            // Periodic async interrupt/timeout poll (every 4096 calls!) + depth guard
            let poll_int = self.a.create_label();
            let after_poll = self.a.create_label();
            self.a.sub32_ri(Reg::R14, 1);
            self.a.jcc(Cc::E, poll_int);
            self.a.bind_label(after_poll);
            self.a.sub32_ri(Reg::R10, 1);
            self.a.jcc(Cc::Be, bail_entry);

            if kframe > 0 {
                self.a.sub_ri(Reg::Rsp, kframe);
            }
            if spill_off[0] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[0], Reg::Rdi);
            }
            if kplan.param_count >= 2 && spill_off[1] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[1], Reg::Rsi);
            }
            if kplan.param_count >= 3 && spill_off[2] >= 0 {
                self.a.mov_mr32(Reg::Rsp, spill_off[2], Reg::Rdx);
            }

            let mut const_i32: Vec<Option<i32>> = vec![None; kplan.frame_regs];
            let mut eax_vreg: Option<u16> = None;
            let mut param0_in_edi = true;
            let mut param1_in_esi = kplan.param_count >= 2;
            let mut param2_in_edx = kplan.param_count >= 3;

            let load_i32 = |a: &mut Assembler,
                            dst_hw: Reg,
                            vreg: u16,
                            const_i32: &[Option<i32>],
                            spill_off: &[i32],
                            eax_vreg: Option<u16>,
                            p0: bool,
                            p1: bool,
                            p2: bool| {
                if let Some(k) = const_i32[vreg as usize] {
                    if k == 0 {
                        a.xor32_rr(dst_hw, dst_hw);
                    } else {
                        a.mov_r_imm32(dst_hw, k as u32);
                    }
                } else if eax_vreg == Some(vreg) {
                    if dst_hw != Reg::Rax {
                        a.mov32_rr(dst_hw, Reg::Rax);
                    }
                } else if vreg == 0 && p0 {
                    if dst_hw != Reg::Rdi {
                        a.mov32_rr(dst_hw, Reg::Rdi);
                    }
                } else if vreg == 1 && p1 {
                    if dst_hw != Reg::Rsi {
                        a.mov32_rr(dst_hw, Reg::Rsi);
                    }
                } else if vreg == 2 && p2 {
                    if dst_hw != Reg::Rdx {
                        a.mov32_rr(dst_hw, Reg::Rdx);
                    }
                } else {
                    let off = spill_off[vreg as usize];
                    debug_assert!(off >= 0, "unspilled vreg {vreg} read from stack");
                    a.mov_rm32(dst_hw, Reg::Rsp, off);
                }
            };

            let maybe_spill = |a: &mut Assembler, spill_off: &[i32], dst: u16, hw: Reg| {
                let off = spill_off[dst as usize];
                if off >= 0 {
                    a.mov_mr32(Reg::Rsp, off, hw);
                }
            };

            for pc in start_pc..code_len {
                self.a.bind_label(kpc_labels[pc]);
                if pc > start_pc && self.plan.is_jump_target[pc] {
                    const_i32.fill(None);
                    eax_vreg = None;
                    param0_in_edi = false;
                    param1_in_esi = false;
                    param2_in_edx = false;
                }
                let ins = self.chunk.code[pc];
                match ins.op {
                    Op::LoadInt => {
                        let imm = ins.get_i32();
                        let d = ins.dst as usize;
                        if spill_off[d] >= 0 {
                            self.a.mov_mi32(Reg::Rsp, spill_off[d], imm);
                        }
                        const_i32[d] = Some(imm);
                        if eax_vreg == Some(ins.dst) {
                            eax_vreg = None;
                        }
                        if d == 0 {
                            param0_in_edi = false;
                        } else if d == 1 {
                            param1_in_esi = false;
                        } else if d == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::LoadUndefined
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::LoadSuperCtor => {}
                    Op::Move => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = const_i32[ins.a as usize];
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Add => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            // Commutative: keep `b` in Eax, add `a` directly!
                            if let Some(k) = const_i32[ins.a as usize] {
                                self.a.add32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.a,
                                    &const_i32,
                                    &spill_off,
                                    eax_vreg,
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.add32_rr(Reg::Rax, Reg::Rcx);
                            }
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            if let Some(k) = const_i32[ins.b as usize] {
                                self.a.add32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.b,
                                    &const_i32,
                                    &spill_off,
                                    if ins.a == ins.b { Some(ins.a) } else { None },
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.add32_rr(Reg::Rax, Reg::Rcx);
                            }
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Sub => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                None,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            if let Some(k) = const_i32[ins.b as usize] {
                                self.a.sub32_ri(Reg::Rax, k);
                            } else {
                                load_i32(
                                    &mut self.a,
                                    Reg::Rcx,
                                    ins.b,
                                    &const_i32,
                                    &spill_off,
                                    if ins.a == ins.b { Some(ins.a) } else { None },
                                    param0_in_edi,
                                    param1_in_esi,
                                    param2_in_edx,
                                );
                                self.a.sub32_rr(Reg::Rax, Reg::Rcx);
                            }
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Mul => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.b,
                                &const_i32,
                                &spill_off,
                                if ins.a == ins.b { Some(ins.a) } else { None },
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                        self.a.or32_rr(Reg::R8, Reg::Rcx);
                        self.a.imul32_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::O, bail_body);
                        let mul_nz = self.a.create_label();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::Ne, mul_nz);
                        self.a.test32_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::S, bail_body); // preserve -0.0!
                        self.a.bind_label(mul_nz);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::AddIntImm => {
                        let imm = ins.b as i16 as i32;
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.add32_ri(Reg::Rax, imm);
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Inc | Op::Dec => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.dst,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        if ins.op == Op::Inc {
                            self.a.add32_ri(Reg::Rax, 1);
                        } else {
                            self.a.sub32_ri(Reg::Rax, 1);
                        }
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::Neg => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::E, bail_body); // -0 -> -0.0!
                        self.a.neg32(Reg::Rax);
                        self.a.jcc(Cc::O, bail_body);
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                        if eax_vreg == Some(ins.b) && ins.a != ins.b {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                None,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.b,
                                &const_i32,
                                &spill_off,
                                if ins.a == ins.b { Some(ins.a) } else { None },
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        match ins.op {
                            Op::BitAnd => self.a.and32_rr(Reg::Rax, Reg::Rcx),
                            Op::BitOr => self.a.or32_rr(Reg::Rax, Reg::Rcx),
                            Op::BitXor => self.a.xor32_rr(Reg::Rax, Reg::Rcx),
                            Op::Shl => self.a.shl32_cl(Reg::Rax),
                            Op::Shr => self.a.sar32_cl(Reg::Rax),
                            _ => unreachable!(),
                        }
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        if ins.dst == 0 {
                            param0_in_edi = false;
                        } else if ins.dst == 1 {
                            param1_in_esi = false;
                        } else if ins.dst == 2 {
                            param2_in_edx = false;
                        }
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        let false_cc = match ins.op {
                            Op::LtJumpFalse => Cc::Ge,
                            Op::LteJumpFalse => Cc::G,
                            Op::GtJumpFalse => Cc::Le,
                            Op::GteJumpFalse => Cc::L,
                            Op::StrictEqJumpFalse => Cc::Ne,
                            Op::StrictNeqJumpFalse => Cc::E,
                            _ => unreachable!(),
                        };
                        let rhs_in_eax = eax_vreg == Some(ins.a) && ins.dst != ins.a;
                        if rhs_in_eax {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        }
                        let lhs_hw = if ins.dst == 0 && param0_in_edi {
                            Reg::Rdi
                        } else if ins.dst == 1 && param1_in_esi {
                            Reg::Rsi
                        } else if ins.dst == 2 && param2_in_edx {
                            Reg::Rdx
                        } else if eax_vreg == Some(ins.dst) {
                            Reg::Rax
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rax,
                                ins.dst,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            eax_vreg = Some(ins.dst);
                            Reg::Rax
                        };
                        if rhs_in_eax {
                            self.a.cmp32_rr(lhs_hw, Reg::Rcx);
                        } else if let Some(k) = const_i32[ins.a as usize] {
                            self.a.cmp32_ri(lhs_hw, k);
                        } else {
                            load_i32(
                                &mut self.a,
                                Reg::Rcx,
                                ins.a,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                            self.a.cmp32_rr(lhs_hw, Reg::Rcx);
                        }
                        self.a.jcc(false_cc, kpc_labels[ins.b as usize]);
                    }
                    Op::Jump => {
                        self.a.jmp(kpc_labels[ins.get_u32() as usize]);
                    }
                    Op::Call => {
                        if kplan.param_count >= 3 {
                            load_i32(
                                &mut self.a,
                                Reg::Rdx,
                                ins.b + 2,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                param2_in_edx,
                            );
                        }
                        if kplan.param_count >= 2 {
                            load_i32(
                                &mut self.a,
                                Reg::Rsi,
                                ins.b + 1,
                                &const_i32,
                                &spill_off,
                                eax_vreg,
                                param0_in_edi,
                                param1_in_esi,
                                false,
                            );
                        }
                        load_i32(
                            &mut self.a,
                            Reg::Rdi,
                            ins.b,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            false,
                            false,
                        );
                        if let Some(lb) = kplan.leaf_base {
                            // 3-instruction inline leaf bypass (eliminates ALL 24M leaf call/ret pairs!)
                            let after_call = self.a.create_label();
                            if lb.ret_param0 {
                                self.a.mov32_rr(Reg::Rax, Reg::Rdi);
                            } else if lb.ret_const == 0 {
                                self.a.xor32_rr(Reg::Rax, Reg::Rax);
                            } else {
                                self.a.mov_r_imm32(Reg::Rax, lb.ret_const as u32);
                            }
                            self.a.cmp32_ri(Reg::Rdi, lb.imm);
                            self.a.jcc(lb.true_cc, after_call);
                            self.a.call_r(Reg::R15);
                            self.a.test32_rr(Reg::R11, Reg::R11);
                            self.a.jcc(Cc::Ne, bail_body);
                            self.a.bind_label(after_call);
                        } else {
                            self.a.call_r(Reg::R15);
                            self.a.test32_rr(Reg::R11, Reg::R11);
                            self.a.jcc(Cc::Ne, bail_body);
                        }
                        maybe_spill(&mut self.a, &spill_off, ins.dst, Reg::Rax);
                        const_i32[ins.dst as usize] = None;
                        eax_vreg = Some(ins.dst);
                        param0_in_edi = false;
                        param1_in_esi = false;
                        param2_in_edx = false;
                    }
                    Op::Return => {
                        load_i32(
                            &mut self.a,
                            Reg::Rax,
                            ins.a,
                            &const_i32,
                            &spill_off,
                            eax_vreg,
                            param0_in_edi,
                            param1_in_esi,
                            param2_in_edx,
                        );
                        self.a.add32_ri(Reg::R10, 1);
                        if kframe > 0 {
                            self.a.add_ri(Reg::Rsp, kframe);
                        }
                        self.a.ret();
                    }
                    Op::ReturnUndefined => {
                        self.a.jmp(bail_body);
                    }
                    _ => unreachable!("filtered in analyze_self_int_kernel"),
                }
            }

            self.a.bind_label(bail_body);
            self.a.mov_r_imm32(Reg::R11, 1);
            if kframe > 0 {
                self.a.add_ri(Reg::Rsp, kframe);
            }
            self.a.ret();

            self.a.bind_label(bail_entry);
            self.a.mov_r_imm32(Reg::R11, 1);
            self.a.ret();

            self.a.bind_label(poll_int);
            self.a.cmp_m32_i(Reg::R12, 0, 0);
            self.a.jcc(Cc::Ne, bail_entry);
            self.a.mov_r_imm32(Reg::R14, 4096);
            self.a.jmp(after_poll);
        }

        // ---- Prologue & Epilogue ----

        fn emit_prologue(&mut self) {
            if let Some(self_entry_lbl) = self.self_entry_lbl {
                // Ultra-lean split outer `JitFn` wrapper -> falls straight into shared `self_entry_lbl`
                // (which pushes ONLY `R13` + `pinned[..pinned_len]` and falls straight into `pc_labels[0]`!).
                self.a.push(Reg::Rbx);
                self.a.push(Reg::R12);
                self.a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0!
                self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr

                if self.emit_tier3_check {
                    let no_promo = self.a.create_label();
                    let do_promo = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_TIER_COUNTERS_PTR_OFF);
                    self.a.test_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, no_promo);
                    self.a
                        .sub_m32_i(Reg::Rax, (self.chunk_idx * 4) as i32, 1);
                    self.a.jcc(Cc::Le, do_promo);
                    self.a.bind_label(no_promo);

                    self.a.enter_cold();
                    self.a.bind_label(do_promo);
                    self.a.sub_ri(Reg::Rsp, 16); // keep RSP % 16 == 0!
                    self.a.mov_mr64(Reg::Rsp, 0, Reg::Rdx);
                    self.a.mov_mr64(Reg::Rsp, 8, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_promote_chunk as *const () as usize);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, 0);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, 8);
                    self.a.add_ri(Reg::Rsp, 16);
                    self.a.jmp(no_promo);
                    self.a.leave_cold();
                }

                // Unpack `args_ptr (Rdx)` + `argc (Ecx)` into `Rsi, Rdx, Rcx`
                let pc_count = self.chunk.param_count as usize;
                let arg_regs = [Reg::Rsi, Reg::Rdx, Reg::Rcx];
                if pc_count > 0 {
                    self.a.mov_rr(Reg::R9, Reg::Rdx); // args_ptr
                    self.a.mov32_rr(Reg::R8, Reg::Rcx); // argc
                    for (i, &dst_hw) in arg_regs.iter().take(pc_count).enumerate() {
                        let use_undef = self.a.create_label();
                        let arg_ready = self.a.create_label();
                        if i == 0 {
                            self.a.test32_rr(Reg::R8, Reg::R8);
                            self.a.jcc(Cc::E, use_undef);
                        } else {
                            self.a.cmp32_ri(Reg::R8, i as i32);
                            self.a.jcc(Cc::Be, use_undef);
                        }
                        self.a.mov_rm64(dst_hw, Reg::R9, (i * 8) as i32);
                        self.a.jmp(arg_ready);
                        self.a.bind_label(use_undef);
                        self.a.mov_r_imm64(dst_hw, Value::UNDEFINED.bits());
                        self.a.bind_label(arg_ready);
                    }
                }
                self.load_objs_ptr_prologue();
                if let Some(ref hb) = self.plan.hoisted_self_binding {
                    self.emit_check_hoisted_self_binding(hb.bind);
                }
                self.a.lea_rip_label(Reg::R11, self_entry_lbl);
                self.a.call_r(Reg::R11);
                self.a.add_ri(Reg::Rsp, 8);
                self.a.pop(Reg::R12);
                self.a.pop(Reg::Rbx);
                self.a.ret();

                // ---- Shared inner `self_entry_lbl` (falls straight into `pc_labels[0]`!) ----
                // ABI: `Rbx = vm`, `R12 = objects_ptr`, `Rsi/Rdx/Rcx = arg0..pc_count`,
                // `R10d = binding_dirty` (when `hoisted_self_binding`), `RSP % 16 == 8`.
                self.a.bind_label(self_entry_lbl);
                if let Some(leaf) = self.plan.self_prop_leaf {
                    // 17-insn zero-frame leaf base-case peel (ZERO pushes, ZERO frame, ZERO spills!):
                    // Touches ONLY `Rax`, `R8`, `R9` so `Rsi/Rdx/Rcx/R10d` stay intact on fallthrough!
                    let full_entry = self.a.create_label();
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, full_entry);
                    self.a.mov32_rr(Reg::Rax, Reg::Rsi);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.cmp_m8_i(Reg::Rax, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, full_entry);
                    self.a.test_m8_i(Reg::Rax, 5, FLAG_HAS_OWN_META);
                    self.a.jcc(Cc::Ne, full_entry);
                    match self.shape_operand(leaf.leaf_shape, false) {
                        ShapeOperand::Imm(s) => {
                            self.a.cmp_m32_i(Reg::Rax, 0, s as i32);
                        }
                        ShapeOperand::LocalSlot(off) => {
                            self.a
                                .mov_rm64(Reg::R8, Reg::Rbx, VM_LOOP_IC_BASES_PTR_OFF as i32);
                            if let Some(disp) = self
                                .chunk_idx
                                .checked_mul(8)
                                .and_then(|o| i32::try_from(o).ok())
                            {
                                self.a.mov_rm64(Reg::R8, Reg::R8, disp);
                            } else {
                                self.a.mov_r_imm32(Reg::R9, self.chunk_idx as u32);
                                self.a.mov_rm64_sib(Reg::R8, Reg::R8, Reg::R9, 8, 0);
                            }
                            self.a.mov_rm32(Reg::R8, Reg::R8, off as i32);
                            self.a.cmp_rm32(Reg::R8, Reg::Rax, 0);
                        }
                    }
                    self.a.jcc(Cc::Ne, full_entry);
                    self.a.mov_rm64(Reg::R8, Reg::Rax, leaf.tag_byte_off);
                    self.a.mov_r_imm64(Reg::R9, Value::from_int(leaf.tag_val).bits());
                    self.a.cmp_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Ne, full_entry);
                    match leaf.ret {
                        SelfLeafRet::OwnInline(off) => {
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, off);
                        }
                        SelfLeafRet::Param0 => {
                            self.a.mov_rr(Reg::Rax, Reg::Rsi);
                        }
                    }
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.ret();
                    self.a.bind_label(full_entry);
                }
                self.a.push(Reg::R13);
                for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                    if let Some(slot) = *slot_opt {
                        self.a.push(slot.hw);
                    }
                }
                self.a.sub_ri(Reg::Rsp, self.frame_bytes);
                self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
                if self.plan.hoisted_self_binding.is_some() {
                    self.a.mov_mr32(Reg::Rsp, TMP_SLOT4_OFF, Reg::R10);
                    self.a.mov_mi32(Reg::Rsp, TMP_SLOT4_OFF + 4, 0);
                } else if !self.plan.pure_self_call_pcs.is_empty() {
                    self.a.mov_mi32(Reg::Rsp, TMP_SLOT4_OFF, 0);
                }
                self.emit_init_nonparam_locals(0);
                for (i, &arg_hw) in arg_regs.iter().take(pc_count).enumerate() {
                    match self.pin_of(i as u16) {
                        Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, arg_hw),
                        _ => self.a.mov_mr64(Reg::R13, (i * 8) as i32, arg_hw),
                    }
                }
                for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                    if let Some(slot) = *slot_opt {
                        if (slot.vreg as usize) < pc_count {
                            continue;
                        }
                        match slot.repr {
                            PinRepr::Boxed => {
                                self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                            }
                            PinRepr::UnboxedI32 => {
                                self.a.xor32_rr(slot.hw, slot.hw);
                            }
                        }
                    }
                }
                self.emit_init_frame_auxiliary();
                return;
            }

            // SysV AMD64 entry: Rsp % 16 == 8.
            // Push 6 callee-saved regs (48B) -> Rsp % 16 == 8.
            // Subtract `frame_bytes` (frame_bytes % 16 == 8) -> Rsp % 16 == 0!
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
            self.emit_self_int_kernel_trampoline(SelfEntryMode::FullCall);
            if self.chunk.is_derived_ctor {
                // ECMA-262 §10.2.1: derived constructors begin with uninitialized `this` (EMPTY TDZ sentinel).
                self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);
            } else if self.plan.uses_this {
                self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rsi); // this_val
            }
            if self.plan.uses_new_target {
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
                self.a.mov_mr64(Reg::Rsp, self.entry_nt_off, Reg::Rax);
            }
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // local_regs base
            // RDX = args_ptr, ECX = argc stay live until arg copy completes.

            // Dead-fill-eliminated initialization of ONLY required local slots!
            let pc_count = self.chunk.param_count as usize;
            if pc_count <= 3 {
                // Zero-loop unrolled parameter unpacking directly into pinned regs or [R13]!
                // Preserves RDX (args_ptr) and ECX (argc) across `emit_init_nonparam_locals(0)`!
                self.emit_init_nonparam_locals(0);
                for i in 0..pc_count {
                    let use_undef = self.a.create_label();
                    let arg_ready = self.a.create_label();
                    if i == 0 {
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, use_undef);
                    } else {
                        self.a.cmp32_ri(Reg::Rcx, i as i32);
                        self.a.jcc(Cc::Be, use_undef);
                    }
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, (i * 8) as i32);
                    self.a.jmp(arg_ready);
                    self.a.bind_label(use_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.bind_label(arg_ready);
                    match self.pin_of(i as u16) {
                        Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rax),
                        _ => self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax),
                    }
                }
            } else {
                self.emit_init_nonparam_locals(pc_count);

                // Copy arguments 0..min(argc, param_count) into local_regs[0..param_count]
                let args_done = self.a.create_label();
                let copy_loop = self.a.create_label();
                self.a.mov32_rr(Reg::R8, Reg::Rcx); // argc (u64)
                self.a.mov_r_imm32(Reg::R9, pc_count as u32);
                self.a.cmp_rr(Reg::R8, Reg::R9);
                self.a.cmovcc(Cc::A, Reg::R8, Reg::R9);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, args_done);
                self.a.xor32_rr(Reg::R9, Reg::R9);
                self.a.bind_label(copy_loop);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::R9, 8, 0);
                self.a.mov_mr64_sib(Reg::R13, Reg::R9, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R9, 1);
                self.a.cmp_rr(Reg::R9, Reg::R8);
                self.a.jcc(Cc::B, copy_loop);
                self.a.bind_label(args_done);
            }

            // Hydrate pinned registers (`Rbp`, `R14`, `R15`) from their initial values
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    match slot.repr {
                        PinRepr::Boxed => {
                            if (slot.vreg as usize) < pc_count {
                                if pc_count > 3 {
                                    self.a
                                        .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                                }
                            } else {
                                self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                            }
                        }
                        PinRepr::UnboxedI32 => {
                            // Guaranteed defined before use in entry block; zero-init cleanly.
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            self.emit_init_frame_auxiliary();

            // Optional 5-instruction steady-state Tier-2 -> Tier-3 promotion check (ONLY emitted
            // on Tier-3 upgrade candidates; 0 bytes on all other chunks!).
            if self.emit_tier3_check {
                let no_promo = self.a.create_label();
                let do_promo = self.a.create_label();
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_TIER_COUNTERS_PTR_OFF);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, no_promo);
                self.a
                    .sub_m32_i(Reg::Rax, (self.chunk_idx * 4) as i32, 1);
                self.a.jcc(Cc::Le, do_promo);
                self.a.bind_label(no_promo);

                self.a.enter_cold();
                self.a.bind_label(do_promo);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a
                    .call_abs(jit_v06_helpers::jit_promote_chunk as *const () as usize);
                self.a.jmp(no_promo);
                self.a.leave_cold();
            }

            // Load cached vm.objects_ptr into R12
            self.load_objs_ptr_prologue();
        }

        /// Emit compact `JitOsrFn(vm: RDI, regs_in: RSI, entry_pc: EDX) -> u64` entry stub inside
        /// the SAME `ExecMem` allocation, supporting BOTH `entry_pc == 0` (subsequent calls via
        /// `invoke_jit_osr_entry0`) AND every loop header `header_pc` in `plan.osr_headers`!
        fn emit_osr_stub(&mut self) {
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // local_regs base
            self.a.mov32_rr(Reg::R10, Reg::Rdx); // entry_pc (u64)

            // `regs_in[chunk.max_regs]` holds `this_val.bits()`!
            let max_regs = self.chunk.max_regs as usize;
            self.a.mov_rm64(Reg::Rax, Reg::Rsi, (max_regs as i32) * 8);
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Copy `regs_in[0..max_regs]` into `local_regs[0..max_regs]`
            if max_regs <= 8 {
                for i in 0..max_regs {
                    self.a.mov_rm64(Reg::Rax, Reg::Rsi, (i * 8) as i32);
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
            } else {
                self.a.xor32_rr(Reg::R8, Reg::R8);
                let copy_lbl = self.a.create_label();
                self.a.bind_label(copy_lbl);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rsi, Reg::R8, 8, 0);
                self.a.mov_mr64_sib(Reg::R13, Reg::R8, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R8, 1);
                self.a.cmp_ri(Reg::R8, max_regs as i32);
                self.a.jcc(Cc::B, copy_lbl);
            }
            if self.plan.frame_regs > max_regs {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                for i in max_regs..self.plan.frame_regs {
                    self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();

            let mid_entry = self.a.create_label();
            let osr_bail = self.a.create_label();
            let zero_is_hdr = self.plan.osr_headers.contains(&0);

            if !zero_is_hdr {
                // Fast case: `entry_pc == 0` (direct call via `invoke_jit_osr_entry0`)
                self.a.test32_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::Ne, mid_entry);
                for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                    if let Some(slot) = *slot_opt {
                        if (slot.vreg as usize) >= self.plan.frame_regs {
                            self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                            continue;
                        }
                        match slot.repr {
                            PinRepr::Boxed => {
                                self.a
                                    .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                            }
                            PinRepr::UnboxedI32 => {
                                self.a.xor32_rr(slot.hw, slot.hw);
                            }
                        }
                    }
                }
                self.a.jmp(self.pc_labels[0]);
            }

            // Mid-call OSR entry at loop header `entry_pc`
            self.a.bind_label(mid_entry);
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    if (slot.vreg as usize) >= self.plan.frame_regs {
                        self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                        continue;
                    }
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a
                                .mov_rm64(slot.hw, Reg::R13, (slot.vreg as i32) * 8);
                        }
                        PinRepr::UnboxedI32 => {
                            let unbox_ok = self.a.create_label();
                            let set_zero = self.a.create_label();
                            let next_pin = self.a.create_label();
                            self.a
                                .mov_rm64(Reg::Rax, Reg::R13, (slot.vreg as i32) * 8);
                            self.a.mov_rr(Reg::Rcx, Reg::Rax);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::E, unbox_ok);
                            // Proven dead-at-header local may hold UNDEFINED or EMPTY before init!
                            self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, set_zero);
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::Ne, osr_bail);
                            self.a.bind_label(set_zero);
                            self.a.xor32_rr(slot.hw, slot.hw);
                            self.a.jmp(next_pin);
                            self.a.bind_label(unbox_ok);
                            self.a.mov32_rr(slot.hw, Reg::Rax);
                            self.a.bind_label(next_pin);
                        }
                    }
                }
            }
            for &hdr_pc in &self.plan.osr_headers {
                if zero_is_hdr || hdr_pc != 0 {
                    self.a.cmp32_ri(Reg::R10, hdr_pc as i32);
                    self.a.jcc(Cc::E, self.pc_labels[hdr_pc]);
                }
            }

            self.a.bind_label(osr_bail);
            self.a.mov_r_imm64(Reg::Rax, JIT_BAILOUT_BITS);
            self.a.jmp(self.epilogue_lbl);
        }

        /// Emit direct register-passed `JitFn1(vm: RDI, arg0: RSI) -> u64` entry stub
        /// (eligible iff `param_count == 1 && !uses_this`).
        fn emit_fn1_stub(&mut self) {
            if let Some(self_entry_lbl) = self.self_entry_lbl {
                self.a.push(Reg::Rbx);
                self.a.push(Reg::R12);
                self.a.sub_ri(Reg::Rsp, 8);
                self.a.mov_rr(Reg::Rbx, Reg::Rdi);
                self.load_objs_ptr_prologue();
                if let Some(ref hb) = self.plan.hoisted_self_binding {
                    self.emit_check_hoisted_self_binding(hb.bind);
                }
                self.a.lea_rip_label(Reg::R11, self_entry_lbl);
                self.a.call_r(Reg::R11);
                self.a.add_ri(Reg::Rsp, 8);
                self.a.pop(Reg::R12);
                self.a.pop(Reg::Rbx);
                self.a.ret();
                return;
            }
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi);
            self.emit_self_int_kernel_trampoline(SelfEntryMode::Fn1);
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Only initialize required non-param locals (preserves RSI = arg0!)
            self.emit_init_nonparam_locals(0);

            // Store arg0 (RSI) directly into r0 (pinned or stack)
            match self.pin_of(0) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rsi),
                _ => self.a.mov_mr64(Reg::R13, 0, Reg::Rsi),
            }

            // Hydrate remaining pinned registers (`vreg != 0`)
            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    if slot.vreg == 0 {
                        continue;
                    }
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                        }
                        PinRepr::UnboxedI32 => {
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();
            self.a.jmp(self.pc_labels[0]);
        }

        /// Emit direct register-passed `JitCmp2Fn(vm: RDI, arg0: RSI, arg1: RDX) -> u64` entry stub
        /// (eligible iff `param_count == 2 && !uses_this`).
        fn emit_cmp2_stub(&mut self) {
            if let Some(self_entry_lbl) = self.self_entry_lbl {
                self.a.push(Reg::Rbx);
                self.a.push(Reg::R12);
                self.a.sub_ri(Reg::Rsp, 8);
                self.a.mov_rr(Reg::Rbx, Reg::Rdi);
                self.load_objs_ptr_prologue();
                if let Some(ref hb) = self.plan.hoisted_self_binding {
                    self.emit_check_hoisted_self_binding(hb.bind);
                }
                self.a.lea_rip_label(Reg::R11, self_entry_lbl);
                self.a.call_r(Reg::R11);
                self.a.add_ri(Reg::Rsp, 8);
                self.a.pop(Reg::R12);
                self.a.pop(Reg::Rbx);
                self.a.ret();
                return;
            }
            self.a.push(Reg::Rbx);
            self.a.push(Reg::Rbp);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            self.a.sub_ri(Reg::Rsp, self.frame_bytes);

            self.a.mov_rr(Reg::Rbx, Reg::Rdi);
            self.emit_self_int_kernel_trampoline(SelfEntryMode::Cmp2);
            self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::Rsp, SAVE_THIS_OFF, Reg::Rax);

            // Only initialize required non-param locals (preserves RSI = arg0, RDX = arg1!)
            self.emit_init_nonparam_locals(0);

            match self.pin_of(0) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rsi),
                _ => self.a.mov_mr64(Reg::R13, 0, Reg::Rsi),
            }
            match self.pin_of(1) {
                Some((hw, PinRepr::Boxed)) => self.a.mov_rr(hw, Reg::Rdx),
                _ => self.a.mov_mr64(Reg::R13, 8, Reg::Rdx),
            }

            for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len) {
                if let Some(slot) = *slot_opt {
                    if slot.vreg <= 1 {
                        continue;
                    }
                    match slot.repr {
                        PinRepr::Boxed => {
                            self.a.mov_r_imm64(slot.hw, Value::UNDEFINED.bits());
                        }
                        PinRepr::UnboxedI32 => {
                            self.a.xor32_rr(slot.hw, slot.hw);
                        }
                    }
                }
            }

            self.emit_init_frame_auxiliary();
            self.load_objs_ptr_prologue();
            self.a.jmp(self.pc_labels[0]);
        }

        /// Abruptly close any live sync `for..of` iterator regions not enclosing `target_rip`
        /// (`Some(stack_off)` when catching into `catch`/`finally`, or `None` when unwinding
        /// out of the function). Preserves `vm.pending_exception_bits` and reloads `R12`.
        fn emit_abrupt_close_iter_regions(&mut self, target_rip_slot: Option<i32>) {
            if self.chunk.iter_close_regions.is_empty() {
                return;
            }
            let regions: Vec<_> = self
                .chunk
                .iter_close_regions
                .iter()
                .rev()
                .filter(|r| !r.is_async)
                .copied()
                .collect();
            if regions.is_empty() {
                return;
            }
            for reg in regions {
                let skip = self.a.create_label();
                // 1. Only close if `done_reg == Value::FALSE` (active inside loop body).
                self.load_reg_canon(Reg::Rdx, reg.done_reg, Reg::Rcx);
                self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                self.a.jcc(Cc::Ne, skip);

                // 2. If jumping to a local `catch`/`finally` inside `[start_pc, end_pc)`, keep open!
                if let Some(tgt_off) = target_rip_slot {
                    let start_pc = reg.start_pc as usize;
                    let end_pc = reg.end_pc as usize;
                    if start_pc < self.pc_labels.len() && end_pc < self.pc_labels.len() {
                        let do_close = self.a.create_label();
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, tgt_off);
                        self.a.lea_rip_label(Reg::R8, self.pc_labels[start_pc]);
                        self.a.cmp_rr(Reg::Rcx, Reg::R8);
                        self.a.jcc(Cc::B, do_close);
                        self.a.lea_rip_label(Reg::R8, self.pc_labels[end_pc]);
                        self.a.cmp_rr(Reg::Rcx, Reg::R8);
                        self.a.jcc(Cc::B, skip);
                        self.a.bind_label(do_close);
                    }
                }

                // 3. Mark done = TRUE BEFORE calling `.return()` (prevents double-closing).
                self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                self.store_reg_raw(reg.done_reg, Reg::Rcx);

                let slot = self.fast_iter_slot_for(reg.iter_reg);
                if slot >= 0 {
                    let it_off = self.iters_off + (slot as i32) * 16;
                    let gen_close = self.a.create_label();
                    let mat_arr = self.a.create_label();
                    let mat_set = self.a.create_label();
                    let slow_obj_close = self.a.create_label();
                    let call_close = self.a.create_label();

                    self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, slow_obj_close);

                    // Generator (`tag == 2`) ALWAYS invokes `.return()` when closed abruptly!
                    self.a.mov_rm64(Reg::R9, Reg::Rsp, it_off + 8);
                    self.a.shr_ri(Reg::R9, 62);
                    self.a.cmp32_ri(Reg::R9, 2);
                    self.a.jcc(Cc::E, gen_close);

                    // Fast Array/Set iterator with clean epoch: no `.return()` hook possible!
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                    self.a.jcc(Cc::Ne, mat_arr);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.jmp(skip);

                    self.a.bind_label(gen_close);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.jmp(slow_obj_close);

                    self.a.bind_label(mat_arr);
                    self.a.cmp32_ri(Reg::R9, 1);
                    self.a.jcc(Cc::E, mat_set);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a
                        .call_abs(jit_materialize_array_iter as *const () as usize);
                    let after_mat = self.a.create_label();
                    self.a.jmp(after_mat);

                    self.a.bind_label(mat_set);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a
                        .call_abs(loop_materialize_set_iter as *const () as usize);

                    self.a.bind_label(after_mat);
                    self.reload_objs_ptr();
                    self.store_reg_raw(reg.iter_reg, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.jmp(call_close);

                    self.a.bind_label(slow_obj_close);
                    self.load_reg_canon(Reg::Rsi, reg.iter_reg, Reg::Rcx);

                    self.a.bind_label(call_close);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                    self.a
                        .call_abs(loop_iter_close_abrupt_preserving_exc as *const () as usize);
                    self.reload_objs_ptr();
                } else {
                    self.load_reg_canon(Reg::Rsi, reg.iter_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                    self.a
                        .call_abs(loop_iter_close_abrupt_preserving_exc as *const () as usize);
                    self.reload_objs_ptr();
                }
                self.a.bind_label(skip);
            }
        }

        fn emit_tails(&mut self) {
            self.a.bind_label(self.stack_ovf_lbl);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(loop_throw_stack_overflow as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(self.exc_lbl);

            // Exception landing pad (`try/catch/finally` with RSP-relative handler & finally stacks;
            // pinned regs `Rbp`/`R14`/`R15` are callee-saved so they stay live across C-ABI calls,
            // and `err_reg` is guaranteed unpinned!)
            self.a.bind_label(self.exc_lbl);
            if self.has_prepared_gc_unwind {
                let gc_spill = *self
                    .gc_spill_lbl
                    .get_or_insert_with(|| self.a.create_label());
                self.a
                    .cmp_m8_i(Reg::Rbx, VM_GC_BAILOUT_PREPARED_OFF as i32, 0);
                self.a.jcc(Cc::Ne, gc_spill);
            }
            if self.plan.has_handlers {
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::E, self.exc_ret_lbl);

                // NEVER catch uncatchable sandbox terminations!
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_is_sandbox_terminated as *const () as usize);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, self.exc_ret_lbl);

                // Pop top 32-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg,
                // [+20]=catch_pc, [+24]=saved_fsp, [+28]=finally_pc
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.sub_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.shl_ri(Reg::Rcx, 5);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, 0);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, 8);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 16);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rax);
                if self.plan.has_finally {
                    // Pack `[+24]=saved_fsp(u32)` and `[+28]=finally_pc(u32)` into `TMP_SLOT4_OFF` (8B)!
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, 24);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT4_OFF, Reg::Rax);
                }

                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_take_pending_exception as *const () as usize);
                self.reload_objs_ptr();

                // Exception unwind may resume in a `catch`/`finally` block inside a loop after
                // arbitrary JS ran (getters, inlined `Op::Throw` after mutations, GC). Invalidate
                // all cached CSE slots and `ta_hoist_slots` (zero hot-path cost!).
                for s in 0..self.plan.cse_plan.num_slots {
                    let off = self.cse_off + (s as i32) * 16;
                    self.a.mov_mi64_sext(Reg::Rsp, off, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, off + 8, 0);
                }
                for s in 0..self.plan.ta_hoist_slots.len() {
                    let off = self.ta_hoist_off + (s as i32) * 16;
                    self.a.mov_mi64_sext(Reg::Rsp, off, 0);
                }

                let handle_finally_only = self.a.create_label();
                let jump_catch = self.a.create_label();

                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                if self.plan.has_finally {
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, handle_finally_only);
                }

                // Write caught value into unpinned `regs[err_reg]` (and mirror to upvalue cell if captured!)
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF);
                self.a.mov_mr64_sib(Reg::R13, Reg::Rcx, 8, 0, Reg::Rax);
                if self.plan.has_captured_locals {
                    let no_cell = self.a.create_label();
                    self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
                    self.a.mov_rm32_sib(Reg::R9, Reg::R8, Reg::Rcx, 4, 0);
                    self.a.cmp32_ri(Reg::R9, -1);
                    self.a.jcc(Cc::E, no_cell);
                    self.a.shl_ri(Reg::R9, 4);
                    self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::R9, Reg::R8);
                    self.a.mov_mr64(Reg::R9, 8, Reg::Rax);
                    self.a.bind_label(no_cell);
                }

                if self.plan.has_finally {
                    let catch_no_finally = self.a.create_label();
                    self.a.mov_rm32(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT3_OFF);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, catch_no_finally);

                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.shl_ri(Reg::R9, 5);
                    self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                    self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                    self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, TMP_SLOT4_OFF + 4); // finally_pc
                    self.a.mov_mr32(Reg::R10, 16, Reg::Rdx);
                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.add_ri(Reg::R9, 1);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R9);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.shl_ri(Reg::R9, 5);
                    self.a.lea(Reg::R10, Reg::Rsp, self.handlers_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_mi64_sext(Reg::R10, 0, 0);
                    self.a.mov_mr64(Reg::R10, 8, Reg::R8);
                    self.a.mov_mi32(Reg::R10, 16, 0);
                    self.a.mov_mi32(Reg::R10, 20, -1); // catch_pc = u32::MAX
                    self.a.mov_mr32(Reg::R10, 24, Reg::R11); // saved_fsp
                    self.a.mov_mr32(Reg::R10, 28, Reg::Rdx); // finally_pc
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                    self.a.jmp(jump_catch);

                    self.a.bind_label(catch_no_finally);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                }

                self.a.bind_label(jump_catch);
                self.emit_abrupt_close_iter_regions(Some(TMP_SLOT_OFF));
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jmp_r(Reg::Rdx);

                if self.plan.has_finally {
                    self.a.bind_label(handle_finally_only);
                    self.a.mov_rm32(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp
                    self.a.mov_rr(Reg::R9, Reg::R11);
                    self.a.shl_ri(Reg::R9, 5);
                    self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                    self.a.add_rr(Reg::R10, Reg::R9);
                    self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.mov_mr64(Reg::R10, 8, Reg::Rcx);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, TMP_SLOT4_OFF + 4); // finally_pc
                    self.a.mov_mr32(Reg::R10, 16, Reg::Rcx);
                    self.a.add_ri(Reg::R11, 1);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                    self.emit_abrupt_close_iter_regions(Some(TMP_SLOT3_OFF));
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
                    self.a.jmp_r(Reg::Rdx);
                }
            } else {
                self.a.jmp(self.exc_ret_lbl);
            }

            // Return unwind loop for `try / finally`
            self.a.bind_label(self.return_unwind_lbl);
            if self.plan.has_finally && self.plan.has_handlers {
                let ret_loop = self.a.create_label();
                self.a.bind_label(ret_loop);
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.sub_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.shl_ri(Reg::Rcx, 5);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.mov_rm64(Reg::R8, Reg::Rdx, 8);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, ret_loop);
                self.a.mov_rm32(Reg::R11, Reg::Rdx, 24); // saved_fsp
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 5);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 0, Reg::Rcx);
                self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 28); // finally_pc
                self.a.mov_mr32(Reg::R10, 16, Reg::Rcx);
                self.a.add_ri(Reg::R11, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                self.a.jmp_r(Reg::R8);
            } else {
                self.a.jmp(self.epilogue_lbl);
            }

            self.a.bind_label(self.exc_ret_lbl);
            self.emit_abrupt_close_iter_regions(None);
            self.a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
            self.a.jmp(self.epilogue_lbl);

            // Shared cold stub for multi-frame / prepared / backedge GC spill (falls straight into `epilogue_lbl`!)
            if self.gc_call_unwind_lbl.is_some() || self.gc_spill_lbl.is_some() {
                if let Some(gc_call_unwind_lbl) = self.gc_call_unwind_lbl {
                    self.a.bind_label(gc_call_unwind_lbl);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.mov_rr(Reg::Rdx, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.plan.frame_regs as u32);
                    self.a
                        .call_abs(jit_gc_unwind_call_prepare as *const () as usize);
                }
                if let Some(gc_spill_lbl) = self.gc_spill_lbl {
                    self.a.bind_label(gc_spill_lbl);
                }
                self.emit_loop_gc_spill_and_exit();
            }

            self.a.bind_label(self.epilogue_lbl);
            if self.self_entry_lbl.is_some() {
                if !self.plan.pure_self_call_pcs.is_empty()
                    || self.plan.hoisted_self_binding.is_some()
                {
                    // Return 1-bit `dirty` flag in `Edx` so recursive callers know whether
                    // any descendant hit a cold slow path that could have mutated shapes/bindings!
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, TMP_SLOT4_OFF);
                }
                self.a.add_ri(Reg::Rsp, self.frame_bytes);
                for slot_opt in self.plan.pinned.iter().take(self.plan.pinned_len).rev() {
                    if let Some(slot) = *slot_opt {
                        self.a.pop(slot.hw);
                    }
                }
                self.a.pop(Reg::R13);
                self.a.ret();
            } else {
                self.a.add_ri(Reg::Rsp, self.frame_bytes);
                self.a.pop(Reg::R15);
                self.a.pop(Reg::R14);
                self.a.pop(Reg::R13);
                self.a.pop(Reg::R12);
                self.a.pop(Reg::Rbp);
                self.a.pop(Reg::Rbx);
                self.a.ret();
            }

            self.emit_self_int_kernel_body();
        }

        // ---- Backedge Interrupt & GC Safepoint Checks ----

        fn emit_backedge_checks(&mut self, target_pc: usize) {
            // 1. Sandbox interrupt / fuel / timeout poll (cold stub out-of-line!)
            let do_int = self.a.create_label();
            let no_int = self.a.create_label();
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, do_int);
            self.a.bind_label(no_int);

            self.a.enter_cold();
            self.a.bind_label(do_int);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 1);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(no_int);
            self.a.leave_cold();

            // 2. Transient GC safepoint exit (cold stub out-of-line; supports captured locals & nested unwind!)
            if self.plan.no_gc_safepoint_hdrs.contains(&target_pc) {
                return;
            }
            let do_gc = self.a.create_label();
            let do_gc_call = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, do_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_gc);
            // Inline `jit_depth == 1` OR `gc_requested >= 2` (high sandbox heap pressure) BEFORE
            // C-ABI call: preserves 0 wasted C-ABI calls during normal `jit_depth > 1` execution!
            self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
            self.a.jcc(Cc::E, do_gc_call);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 2);
            self.a.jcc(Cc::B, no_gc);
            self.a.bind_label(do_gc_call);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.plan.frame_regs as u32);
            self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
            self.a
                .call_abs(jit_gc_safepoint_prepare as *const () as usize);
            let gc_spill = *self
                .gc_spill_lbl
                .get_or_insert_with(|| self.a.create_label());
            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, gc_spill);
            self.a.jmp(no_gc);
            self.a.leave_cold();
        }

        fn emit_loop_gc_spill_and_exit(&mut self) {
            // Materialize any active zero-alloc 3-kind stack iterators (`Array` / `Set` / `Generator`) BEFORE spilling regs!
            if !self.plan.fast_iter_regs.is_empty() {
                let iter_regs = self.plan.fast_iter_regs.clone();
                for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                    let skip_it = self.a.create_label();
                    let is_set_or_gen = self.a.create_label();
                    let is_gen_only = self.a.create_label();
                    let store_mat = self.a.create_label();
                    let it_off = self.iters_off + (slot_idx as i32) * 16;
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                    self.a.test_rr(Reg::Rsi, Reg::Rsi);
                    self.a.jcc(Cc::E, skip_it);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 62);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ne, is_set_or_gen);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_materialize_array_iter as *const () as usize);
                    self.a.jmp(store_mat);

                    self.a.bind_label(is_set_or_gen);
                    self.a.cmp32_ri(Reg::Rcx, 1);
                    self.a.jcc(Cc::Ne, is_gen_only);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(loop_materialize_set_iter as *const () as usize);

                    self.a.bind_label(store_mat);
                    self.reload_objs_ptr();
                    self.a.mov_mr64(Reg::R13, (iter_reg as i32) * 8, Reg::Rax);
                    // Generator (`tag == 2`) already has `gen_bits` in `[R13 + iter_reg*8]`!
                    self.a.bind_label(is_gen_only);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.bind_label(skip_it);
                }
            }

            // Flush all pinned registers (`Rbp`/`R14`/`R15`) to `[R13]` before materializing/spilling!
            self.flush_all_pinned_to_stack();

            // Materialize any active stack-resident `VirtualKeysSlot` into a real JS `Array` of keys!
            if !self.plan.virtual_obj_keys.is_empty() {
                let vkeys: Vec<(u8, u16)> = self
                    .plan
                    .virtual_obj_keys
                    .iter()
                    .map(|vk| (vk.slot_idx, vk.keys_reg))
                    .collect();
                for (slot_idx, keys_reg) in vkeys {
                    let skip_vk = self.a.create_label();
                    let slot_off = self.vkeys_off + (slot_idx as i32) * 32;
                    self.a.cmp_m64_i(Reg::Rsp, slot_off, 0);
                    self.a.jcc(Cc::E, skip_vk);
                    self.a.mov_rm64(Reg::Rcx, Reg::R13, (keys_reg as i32) * 8);
                    self.a.mov_r_imm64(Reg::Rdx, JIT_VKEYS_SENTINEL);
                    self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                    self.a.jcc(Cc::Ne, skip_vk);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rsi, Reg::Rsp, slot_off);
                    self.a
                        .call_abs(loop_materialize_virtual_keys as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_mr64(Reg::R13, (keys_reg as i32) * 8, Reg::Rax);
                    self.a.bind_label(skip_vk);
                }
            }

            if self.plan.has_captured_locals {
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R13);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                self.a
                    .call_abs(jit_gc_safepoint_flush_cells as *const () as usize);
                self.reload_objs_ptr();
            }

            if self.plan.has_handlers || self.plan.has_finally {
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                if self.plan.has_handlers {
                    self.a.lea(Reg::Rsi, Reg::Rsp, self.handlers_off);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, HANDLER_SP_OFF);
                } else {
                    self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                }
                if self.plan.has_finally {
                    self.a.lea(Reg::Rcx, Reg::Rsp, self.finally_stack_off);
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
                } else {
                    self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.xor32_rr(Reg::R8, Reg::R8);
                }
                self.a
                    .call_abs(jit_gc_safepoint_flush_handlers as *const () as usize);
                self.reload_objs_ptr();
            }

            // Copy `frame_regs` boxed, canonicalized registers from `[R13]` -> `vm.gc_bailout_regs`,
            // clear `vm.gc_bailout_prepared`, and return `JIT_GC_SAFEPOINT_BITS` in `RAX`
            // (falling straight through into `epilogue_lbl`!).
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::R13);
            if self.plan.any_u48 {
                self.a.mov_r_imm32(Reg::Rdx, 1);
            } else {
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            }
            self.a
                .call_abs(jit_gc_finish_spill as *const () as usize);
        }

        fn emit_jump_to(&mut self, cur_pc: usize, target_pc: usize) {
            if target_pc <= cur_pc && self.inline_stack.is_empty() {
                self.emit_backedge_checks(target_pc);
            }
            let lbl = self.active_pc_label(target_pc);
            self.a.jmp(lbl);
        }

        fn emit_jcc_to(&mut self, cc: Cc, cur_pc: usize, target_pc: usize) {
            let lbl = self.active_pc_label(target_pc);
            if target_pc > cur_pc || !self.inline_stack.is_empty() {
                self.a.jcc(cc, lbl);
            } else {
                let not_taken = self.a.create_label();
                self.a.jcc(invert_cc(cc), not_taken);
                self.emit_backedge_checks(target_pc);
                self.a.jmp(lbl);
                self.a.bind_label(not_taken);
            }
        }

        // ---- Shared Branch Helpers ----

        /// Evaluates truthiness of `RAX` (handles `TAG_U48` as truthy!) and jumps to
        /// `truthy_lbl` or `falsy_lbl`.
        fn emit_truthy_branch(&mut self, truthy_lbl: Label, falsy_lbl: Label) {
            let check_nz = self.a.create_label();
            let check_prim = self.a.create_label();
            let slow = self.a.create_label();

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::E, truthy_lbl);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            self.a.jcc(Cc::E, check_nz);
            self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
            self.a.jcc(Cc::E, check_prim);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::E, check_nz);
            self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
            self.a.jcc(Cc::E, truthy_lbl);
            if self.plan.any_u48 {
                // `TAG_U48` is always `> i32::MAX > 0`, so unconditionally truthy!
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::E, truthy_lbl);
            }
            self.a.jmp(slow);

            self.a.bind_label(check_nz);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, truthy_lbl);
            self.a.jmp(falsy_lbl);

            self.a.bind_label(check_prim);
            self.a.cmp32_ri(Reg::Rax, 3);
            self.a.jcc(Cc::E, truthy_lbl);
            self.a.jmp(falsy_lbl);

            self.a.enter_cold();
            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a
                .call_abs(jit_helpers::jit_is_truthy as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, truthy_lbl);
            self.a.jmp(falsy_lbl);
            self.a.leave_cold();
        }

        /// Evaluates `RAX === RDX` (`TAG_U48`-safe + inline SSE2 `f64`!), jumping to `eq_lbl` or `neq_lbl`.
        fn emit_strict_eq_branch(&mut self, eq_lbl: Label, neq_lbl: Label) {
            let not_same_bits = self.a.create_label();
            let diff_tags = self.a.create_label();
            let check_str = self.a.create_label();
            let same_f64 = self.a.create_label();
            let cmp_f64 = self.a.create_label();
            let slow = self.a.create_label();

            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.shr_ri(Reg::R8, 48);
            self.a.mov_rr(Reg::R9, Reg::Rdx);
            self.a.shr_ri(Reg::R9, 48);

            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            self.a.jcc(Cc::Ne, not_same_bits);
            // Same bits: if tag >= TAG_INT_HI (incl. TAG_U48!), never NaN -> strictly equal!
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::Ae, eq_lbl);
            self.a.jmp(same_f64);

            self.a.bind_label(not_same_bits);
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ne, diff_tags);

            // Same tag, different bits
            self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
            self.a.jcc(Cc::E, check_str);
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::B, cmp_f64);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_PRIM_HI);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
            self.a.jcc(Cc::E, neq_lbl);
            self.a.cmp32_ri(Reg::R8, TAG_SYM_HI);
            self.a.jcc(Cc::E, neq_lbl);
            if self.plan.any_u48 {
                // Two distinct TAG_U48 values have distinct integer payloads -> strictly not equal!
                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::E, neq_lbl);
            }
            self.a.jmp(slow);

            // Different tags: f64 / TAG_INT / TAG_U48 can equal each other across tags!
            self.a.bind_label(diff_tags);
            if self.plan.any_u48 {
                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::E, cmp_f64);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::E, cmp_f64);
            }
            self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
            self.a.jcc(Cc::A, neq_lbl);
            self.a.jmp(cmp_f64);

            // Same tag == TAG_STR_HI, different sids: word-2-first short-string `!==` compare!
            // Loading word 2 (+16) FIRST checks BOTH the tag/length byte (offset 23, `<= 0x97` inline)
            // AND bytes 16..23 in 1 load — rejecting length mismatches without touching words 0 & 1!
            self.a.bind_label(check_str);
            let w2_diff = self.a.create_label();
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.mov32_rr(Reg::R10, Reg::Rax);
            self.a.lea_sib(Reg::R10, Reg::R10, Reg::R10, 2, 0);
            self.a.shl_ri(Reg::R10, 3);
            self.a.add_rr(Reg::R10, Reg::Rcx);
            self.a.mov32_rr(Reg::R11, Reg::Rdx);
            self.a.lea_sib(Reg::R11, Reg::R11, Reg::R11, 2, 0);
            self.a.shl_ri(Reg::R11, 3);
            self.a.add_rr(Reg::R11, Reg::Rcx);

            self.a.mov_rm64(Reg::R8, Reg::R10, 16);
            self.a.mov_rm64(Reg::R9, Reg::R11, 16);
            self.a.cmp_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ne, w2_diff);
            // Word 2 equal: verify inline (`tag <= 0x97`); if both heap/arena/slice (`> 0x97`), go `slow`!
            self.a.shr_ri(Reg::R8, 56);
            self.a.cmp32_ri(Reg::R8, 0x97);
            self.a.jcc(Cc::A, slow);
            self.a.mov_rm64(Reg::Rcx, Reg::R10, 0);
            self.a.cmp_rm64(Reg::Rcx, Reg::R11, 0);
            self.a.jcc(Cc::Ne, neq_lbl);
            self.a.mov_rm64(Reg::Rcx, Reg::R10, 8);
            self.a.cmp_rm64(Reg::Rcx, Reg::R11, 8);
            self.a.jcc(Cc::E, eq_lbl);
            self.a.jmp(neq_lbl);

            // Word 2 differed: if EITHER string is inline (`tag <= 0x97`), guaranteed `!==`!
            self.a.bind_label(w2_diff);
            self.a.shr_ri(Reg::R8, 56);
            self.a.cmp32_ri(Reg::R8, 0x97);
            self.a.jcc(Cc::Be, neq_lbl);
            self.a.shr_ri(Reg::R9, 56);
            self.a.cmp32_ri(Reg::R9, 0x97);
            self.a.jcc(Cc::Be, neq_lbl);
            self.a.jmp(slow);

            self.a.enter_cold();
            self.a.bind_label(same_f64);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.jp(neq_lbl);
            self.a.jmp(eq_lbl);

            self.a.bind_label(cmp_f64);
            self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::Rax, Reg::Rcx, self.plan.any_u48, neq_lbl);
            self.emit_unbox_num_to_xmm(Xmm::Xmm1, Reg::Rdx, Reg::Rcx, self.plan.any_u48, neq_lbl);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
            self.a.jp(neq_lbl);
            self.a.jcc(Cc::E, eq_lbl);
            self.a.jmp(neq_lbl);

            self.a.bind_label(slow);
            if self.plan.any_u48 {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a
                .call_abs(jit_helpers::jit_strict_eq as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, eq_lbl);
            self.a.jmp(neq_lbl);
            self.a.leave_cold();
        }

        /// Returns `Some(vreg)` ONLY if `ins` is an `emit_core.rs`-owned instruction whose VERY FIRST
        /// hot-path memory load is guaranteed to be `self.load_reg_raw(..., vreg)` before clobbering `Rax`.
        #[inline]
        fn last_def_first_consumer_vreg(&self, pc: usize, ins: Instr) -> Option<u16> {
            match ins.op {
                Op::Move => {
                    if self.is_unboxed_i32(ins.dst).is_some()
                        && self.is_unboxed_i32(ins.a).is_some()
                    {
                        None
                    } else {
                        Some(ins.a)
                    }
                }
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Mod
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
                | Op::AddIntImm
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::Return => {
                    if self.is_unboxed_i32(ins.a).is_some() {
                        None
                    } else {
                        Some(ins.a)
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish
                | Op::Inc
                | Op::Dec => {
                    if self.pin_of(ins.dst).is_some() {
                        None
                    } else {
                        Some(ins.dst)
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    if self.pin_of(ins.dst).is_some() {
                        None
                    } else if matches!(ins.op, Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse)
                        && self.active_rhs_const_i32(pc).is_some()
                    {
                        Some(ins.dst)
                    } else {
                        Some(ins.dst)
                    }
                }
                _ => None,
            }
        }

        /// Returns `Some(dst)` iff `ins` is an `emit_core.rs`-owned producer guaranteed to leave
        /// `Rax` holding the exact raw bits stored into unpinned, uncaptured `dst` along ALL paths.
        #[inline]
        fn last_def_producer_vreg(&self, ins: Instr) -> Option<u16> {
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::LoadThis
                | Op::GetGlobal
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
                | Op::BitNot
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::Typeof
                | Op::Eq
                | Op::Neq
                | Op::StrictEq
                | Op::StrictNeq
                | Op::Lt
                | Op::Lte
                | Op::Gt
                | Op::Gte => {
                    let d = ins.dst;
                    (!self.is_captured(d) && self.pin_of(d).is_none()).then_some(d)
                }
                _ => None,
            }
        }

        /// If `ins` at `pc` overwrites a reused register that also owns a CFG stack-iterator slot
        /// outside of that `for..of` loop, clear `word0` so a later GC safepoint never mistakes
        /// the overwritten register for a live unmaterialized iterator.
        #[inline]
        fn maybe_clear_reused_stack_iter_on_write(&mut self, pc: usize, ins: Instr) {
            if !self.inline_stack.is_empty()
                || self.plan.fast_iter_regs.is_empty()
                || self.plan.stack_iter_plan.slot_at_pc(pc).is_some()
            {
                return;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                let slot = self.fast_iter_slot_for(w);
                if slot >= 0 {
                    self.a
                        .mov_mi64_sext(Reg::Rsp, self.iters_off + (slot as i32) * 16, 0);
                }
            }
        }

        fn emit_body(&mut self) {
            let code_len = self.chunk.code.len();
            let mut next_inline_idx = 0usize;
            let n_inline_sites = self.plan.inline_plan.sites.len();
            let mut pc = 0usize;
            while pc < code_len {
                if self.plan.skip_pc[pc] {
                    self.last_rax_vreg = None;
                    pc += 1;
                    continue;
                }
                let clear_mask = self.plan.ta_hoist_hdr_mask.get(pc).copied().unwrap_or(0);
                if clear_mask != 0 {
                    for s in 0..self.plan.ta_hoist_slots.len() {
                        if (clear_mask & (1u8 << s)) != 0 {
                            self.a.mov_mi64_sext(
                                Reg::Rsp,
                                self.ta_hoist_off + (s as i32) * 16,
                                0,
                            );
                        }
                    }
                }
                let lbl = self.pc_labels[pc];
                self.a.bind_label(lbl);
                if self.plan.is_jump_target[pc] {
                    self.last_rax_vreg = None;
                }

                // 2..3-way Receiver Shape-Splitting Monomorphic Diamond (`06_shapes`, `marked`, `acorn`!)
                if let Some(region) = self
                    .plan
                    .shape_split_regions
                    .iter()
                    .find(|r| r.start_pc == pc)
                    .copied()
                {
                    self.last_rax_vreg = None;
                    self.emit_shape_split_region(region);
                    self.last_rax_vreg = None;
                    pc = region.end_pc;
                    continue;
                }

                // Local SROA (`{ value, issues }` in `L5_zod`)
                let sroa_act = self
                    .plan
                    .sroa_pc_actions
                    .get(pc)
                    .copied()
                    .unwrap_or(SroaPcAction::None);
                if !matches!(sroa_act, SroaPcAction::None) {
                    self.last_rax_vreg = None;
                    self.emit_sroa_action(sroa_act);
                    pc += 1;
                    continue;
                }

                // Multi-site non-escaping `VirtualMatch` (`re.exec(s)` spans fusion!)
                if let Some(vm_plan) = self
                    .plan
                    .virtual_matches
                    .iter()
                    .find(|v| v.exec_pc == pc || v.skip_pcs[pc] || v.uses_at_pc[pc].is_some())
                    .cloned()
                {
                    if vm_plan.skip_pcs[pc] {
                        self.last_rax_vreg = None;
                        pc += 1;
                        continue;
                    }
                    if vm_plan.exec_pc == pc {
                        self.last_rax_vreg = None;
                        self.emit_vmatch_exec(&vm_plan);
                        pc += 1;
                        continue;
                    }
                    if let Some(use_kind) = vm_plan.uses_at_pc[pc] {
                        self.last_rax_vreg = None;
                        self.emit_vmatch_use(pc, &vm_plan, use_kind);
                        pc += 1;
                        continue;
                    }
                }

                // Zero-alloc `Object.keys(obj)` stack cursor + `obj[k]` direct slot load!
                if let Some(vk_plan) = self
                    .plan
                    .virtual_obj_keys
                    .iter()
                    .find(|v| v.call_pc == pc || v.skip_pcs[pc] || v.uses_at_pc[pc].is_some())
                    .cloned()
                {
                    if vk_plan.skip_pcs[pc] {
                        self.last_rax_vreg = None;
                        pc += 1;
                        continue;
                    }
                    if vk_plan.call_pc == pc {
                        self.last_rax_vreg = None;
                        self.emit_vkeys_call(&vk_plan);
                        pc += 1;
                        continue;
                    }
                    if let Some(use_kind) = vk_plan.uses_at_pc[pc] {
                        self.last_rax_vreg = None;
                        self.emit_vkeys_use(pc, &vk_plan, use_kind);
                        pc += 1;
                        continue;
                    }
                }
                if let Some(vl) = self.plan.vkeys_val_loads.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_vkeys_val_load(pc, vl);
                    pc += 1;
                    continue;
                }

                // Unboxed `Math.floor(x / C)` & `Math.floor(x * C)` Fusion (`20_typescript_real_service`)
                if let Some(fused_mf) = self.plan.fused_math_floor.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_math_floor(fused_mf);
                    pc += 1;
                    continue;
                }

                // O(1) Dense Integer `switch` Jump Table
                if let Some(isw) = self
                    .plan
                    .int_switches
                    .get(pc)
                    .and_then(|o| o.as_ref())
                    .cloned()
                {
                    self.last_rax_vreg = None;
                    self.emit_int_switch(&isw);
                    pc += 1;
                    continue;
                }

                // O(1) Interned-String `switch` Hash Jump Table
                if let Some(ssw) = self
                    .plan
                    .str_switches
                    .iter()
                    .find(|s| s.start_pc == pc)
                    .cloned()
                {
                    self.last_rax_vreg = None;
                    self.emit_str_switch(&ssw);
                    pc += 1;
                    continue;
                }

                // Self-healing O(1) Constant-Property / Enum `switch` Table
                if let Some(psw) = self
                    .plan
                    .prop_switches
                    .iter()
                    .find(|s| s.start_pc == pc)
                    .cloned()
                {
                    self.last_rax_vreg = None;
                    self.emit_prop_switch(&psw);
                    pc += 1;
                    continue;
                }

                // Fused non-`/g,/y` `LoadConst(RegExp)` + `.test(s)` (0 allocs!)
                if let Some(fre) = self.plan.fused_regexp_tests.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_regexp_test(pc, fre);
                    pc += 1;
                    continue;
                }

                // Fused `[...str].length` (0 allocs!)
                if let Some(fsl) = self.plan.fused_spread_str_len.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_spread_str_len(pc, fsl);
                    pc += 1;
                    continue;
                }

                // Fused `str.charCodeAt(i)` (0 `GetProp`, 0 `LoopCallIcCell`, 0 `get_prop_thunk`!)
                if let Some(fca) = self.plan.fused_char_code_at.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_char_code_at(pc, fca);
                    pc += 1;
                    continue;
                }

                // Fused `Map.{get,has,set}` & `Set.{has,add}` (0 `GetProp`, 0 `LoopCallIcCell`, CSE-preserving!)
                if let Some(fms) = self.plan.fused_map_set.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_map_set(pc, fms);
                    pc += 1;
                    continue;
                }

                // Zero-alloc dense-array destructuring fast path (`const [a, b, ...] = arr`):
                // on clean dense Array hit loads `dsts[0..k]` and jumps straight to `after_pc`;
                // on any guard miss falls straight through into unmodified `IterInit .. Throw`!
                if let Some(fad) = self.plan.fast_array_destructs.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fast_array_destruct(fad);
                }

                if self.plan.inline_plan.is_fused_get_prop(pc) {
                    self.last_rax_vreg = None;
                    pc += 1;
                    continue;
                }
                if let Some(fast) = self.plan.fast_i32_add_loops.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fast_i32_add_loop(fast);
                }
                if let Some(fast_arr) = self.plan.fast_int_array_loops.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fast_int_array_loop(fast_arr);
                }
                if let Some(fast_ta) = self
                    .plan
                    .fast_ta_bit_loops
                    .get(pc)
                    .and_then(|o| o.as_ref())
                    .cloned()
                {
                    self.last_rax_vreg = None;
                    self.emit_fast_ta_bit_loop(&fast_ta);
                }
                if let Some(fast_f64) = self
                    .plan
                    .fast_ta_f64_loops
                    .get(pc)
                    .and_then(|o| o.as_ref())
                    .cloned()
                {
                    self.last_rax_vreg = None;
                    self.emit_fast_ta_f64_loop(&fast_f64);
                }
                if let Some(fused) = self.plan.fused_add_bitor.get(pc).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_add_bitor(pc, fused);
                    pc += 1;
                    continue;
                }
                if let Some(ref hb) = self.plan.hoisted_self_binding {
                    if let Some(site) = hb
                        .sites
                        .iter()
                        .find(|s| s.load_pc == pc || s.prop_pc == Some(pc) || s.call_pc == pc)
                        .copied()
                    {
                        let bind = hb.bind;
                        self.last_rax_vreg = None;
                        if site.prop_pc == Some(pc) {
                            pc += 1;
                            continue;
                        } else if site.load_pc == pc {
                            self.emit_hoisted_self_load(pc, bind, site);
                            pc += 1;
                            continue;
                        } else {
                            let ins = self.chunk.code[pc];
                            self.emit_hoisted_self_call(pc, site, ins);
                            pc += 1;
                            continue;
                        }
                    }
                }
                while next_inline_idx < n_inline_sites
                    && self.plan.inline_plan.sites[next_inline_idx].call_pc < pc
                {
                    next_inline_idx += 1;
                }
                if next_inline_idx < n_inline_sites
                    && self.plan.inline_plan.sites[next_inline_idx].call_pc == pc
                {
                    let site = self.plan.inline_plan.sites[next_inline_idx].clone();
                    next_inline_idx += 1;
                    self.last_rax_vreg = None;
                    self.emit_inlined_call(pc, &site);
                    pc += 1;
                    continue;
                }
                let ins = self.chunk.code[pc];
                // Generic DCE for ESM prelude `LoadInt rX, 0; GetUpvalue rX, u` (immediately
                // overwritten before any read!). Runs AFTER `bind_label(pc_labels[pc])`!
                if ins.op == Op::LoadInt
                    && !self.is_captured(ins.dst)
                    && self.chunk.code.get(pc + 1).is_some_and(|n| {
                        n.op == Op::GetUpvalue
                            && n.dst == ins.dst
                            && !self.plan.is_jump_target[pc + 1]
                    })
                {
                    self.last_rax_vreg = None;
                    pc += 1;
                    continue;
                }
                self.emit_top_level_instr_with_last_def(pc, ins);
                pc += 1;
            }
            self.last_rax_vreg = None;
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            let ret_lbl = self.return_lbl();
            self.a.jmp(ret_lbl);
        }

        /// Emit a top-level instruction with strict single-BB `LastDef` register forwarding.
        fn emit_top_level_instr_with_last_def(&mut self, pc: usize, ins: Instr) {
            // Only keep `last_rax_vreg` if `ins` is guaranteed to consume it as its VERY FIRST hot load!
            if let Some(prev_vreg) = self.last_rax_vreg {
                if self.last_def_first_consumer_vreg(pc, ins) != Some(prev_vreg) {
                    self.last_rax_vreg = None;
                }
            }
            self.maybe_clear_reused_stack_iter_on_write(pc, ins);
            self.emit_instr(pc, ins);
            self.last_rax_vreg = self.last_def_producer_vreg(ins);
        }

        /// Emit a 2..3-way monomorphic receiver shape-splitting diamond (`06_shapes`, `marked`, `acorn`).
        fn emit_shape_split_region(&mut self, region: ShapeSplitRegion) {
            let k = region.shape_count as usize;
            let mut arm_lbls = Vec::with_capacity(k);
            for _ in 0..k {
                arm_lbls.push(self.a.create_label());
            }
            let fallback_lbl = self.a.create_label();
            let after_lbl = self.a.create_label();

            // Determine whether any `GetProp` or `ReceiverShapeMethod` inline on `region.recv_reg`
            // (including `Move`-aliased copies like `Move r13, r10; CallThis base=r13`!)
            // reads a special dynamic property (`length`, `name`, `size`, `__proto__`) or needs
            // `vm.proto_epoch == snapshot_proto_epoch` (hoisted ONCE to the split header!).
            let recv_init_mask: u64 = if region.recv_reg < 64 {
                1u64 << region.recv_reg
            } else {
                0
            };
            let is_alias = |mask: u64, r: u16| -> bool {
                r == region.recv_reg || (r < 64 && (mask & (1u64 << r)) != 0)
            };
            let update_aliases = |mask: &mut u64, ins: Instr, is_jt: bool| {
                if is_jt {
                    *mask = recv_init_mask;
                }
                if ins.op == Op::Move {
                    if ins.dst < 64 {
                        *mask &= !(1u64 << ins.dst);
                    }
                    if is_alias(*mask, ins.a) && ins.dst < 64 {
                        *mask |= 1u64 << ins.dst;
                    }
                } else {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    if let Some(w) = w0 {
                        if w < 64 {
                            *mask &= !(1u64 << w);
                        }
                    }
                    if let Some(w) = w1 {
                        if w < 64 {
                            *mask &= !(1u64 << w);
                        }
                    }
                }
            };

            let mut require_plain = false;
            let mut need_proto_epoch = false;
            let mut scan_aliases = recv_init_mask;
            for p in region.start_pc..region.end_pc {
                let ins = self.chunk.code[p];
                if p > region.start_pc && self.plan.is_jump_target[p] {
                    scan_aliases = recv_init_mask;
                }
                if ins.op == Op::GetProp && is_alias(scan_aliases, ins.a) {
                    if let Some(atom) = self.chunk.prop_ic_atom_opt(ins.b as usize) {
                        if bb_cse::is_special_prop(atom) {
                            require_plain = true;
                        }
                        if !need_proto_epoch {
                            for idx in 0..k {
                                if bb_cse::resolve_unconditional_shape_prop(
                                    self.vm,
                                    region.shapes[idx],
                                    atom,
                                )
                                .is_some_and(|kind| kind.needs_proto_epoch())
                                {
                                    need_proto_epoch = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(site) = self.plan.inline_plan.site_at_pc(p) {
                    if site.is_method && is_alias(scan_aliases, site.arg_base) {
                        for br in &site.branches {
                            if let InlineGuard::ReceiverShapeMethod {
                                method_atom,
                                expected_proto_epoch,
                                ..
                            } = br.guard
                            {
                                if bb_cse::is_special_prop(method_atom) {
                                    require_plain = true;
                                }
                                if expected_proto_epoch == self.plan.snapshot_proto_epoch {
                                    need_proto_epoch = true;
                                }
                            }
                        }
                    }
                }
                update_aliases(&mut scan_aliases, ins, false);
            }

            // Single shape + proto_epoch dispatch header at `region.start_pc`!
            if need_proto_epoch {
                self.emit_cmp_proto_epoch(Reg::Rax, Reg::Rcx, self.plan.snapshot_proto_epoch);
                self.a.jcc(Cc::Ne, fallback_lbl);
            }
            self.load_reg_raw(Reg::Rax, region.recv_reg);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, fallback_lbl);

            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12);
            if require_plain {
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 4);
                self.a.test32_ri(Reg::Rcx, GET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
            } else {
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, fallback_lbl);
                self.a.test_m8_i(Reg::Rdx, 5, FLAG_HAS_OWN_META);
                self.a.jcc(Cc::Ne, fallback_lbl);
            }
            self.a.mov_mr64(Reg::Rsp, self.split_recv_ptr_off, Reg::Rdx);
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 0); // obj.shape

            for idx in 0..k {
                self.emit_cmp_shape_reg(Reg::Rcx, region.shapes[idx], Reg::R8);
                self.a.jcc(Cc::E, arm_lbls[idx]);
            }
            self.a.jmp(fallback_lbl);

            let region_len = region.end_pc - region.start_pc;

            fn scan_branch_ov_max(
                vm: &Vm,
                br: &InlineBranch,
                shape_id: u32,
                max_ov: &mut Option<u32>,
            ) {
                let cch = &vm.program.chunks[br.callee_chunk_idx];
                for &ins in &cch.code {
                    if ins.op == Op::GetProp {
                        if let Some(atom) = cch.prop_ic_atom_opt(ins.b as usize) {
                            if let Some(KnownSlotKind::OwnOverflow { ov_idx, .. }) =
                                bb_cse::resolve_unconditional_shape_prop(vm, shape_id, atom)
                            {
                                *max_ov = Some(max_ov.map_or(ov_idx, |m| m.max(ov_idx)));
                            }
                        }
                    }
                }
                for (_, ns) in &br.nested_inlines {
                    for nb in &ns.branches {
                        if nb.known_this_shape == Some(shape_id) {
                            scan_branch_ov_max(vm, nb, shape_id, max_ov);
                        }
                    }
                }
            }

            // Emit specialized monomorphic arms `0..k`!
            for idx in 0..k {
                let shape_id = region.shapes[idx];
                self.a.bind_label(arm_lbls[idx]);
                self.last_rax_vreg = None;

                // Compute max `OwnOverflow` index across direct props + inlined `this.prop`s
                // (incl. `Move`-aliased `CallThis` receivers & depth-2!) so `ov_data_ptr` is
                // fetched & bounds-checked ONCE per arm!
                let mut arm_max_ov_idx: Option<u32> = None;
                let mut ov_aliases = recv_init_mask;
                for p in region.start_pc..region.end_pc {
                    let ins = self.chunk.code[p];
                    if p > region.start_pc && self.plan.is_jump_target[p] {
                        ov_aliases = recv_init_mask;
                    }
                    if ins.op == Op::GetProp && is_alias(ov_aliases, ins.a) {
                        if let Some(atom) = self.chunk.prop_ic_atom_opt(ins.b as usize) {
                            if let Some(KnownSlotKind::OwnOverflow { ov_idx, .. }) =
                                bb_cse::resolve_unconditional_shape_prop(
                                    self.vm, shape_id, atom,
                                )
                            {
                                arm_max_ov_idx =
                                    Some(arm_max_ov_idx.map_or(ov_idx, |m| m.max(ov_idx)));
                            }
                        }
                    }
                    if let Some(site) = self.plan.inline_plan.site_at_pc(p) {
                        if site.is_method && is_alias(ov_aliases, site.arg_base) {
                            if let Some(mono_br) = site.branches.iter().find(|br| {
                                br.known_this_shape == Some(shape_id)
                                    || matches!(
                                        br.guard,
                                        InlineGuard::ReceiverShapeMethod { recv_shape, .. }
                                        | InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. }
                                        if recv_shape == shape_id
                                    )
                            }) {
                                scan_branch_ov_max(self.vm, mono_br, shape_id, &mut arm_max_ov_idx);
                            }
                        }
                    }
                    update_aliases(&mut ov_aliases, ins, false);
                }

                // `Rdx` still holds `&objects[oid]` from header dispatch!
                if let Some(max_ov) = arm_max_ov_idx {
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12); // obj.overflow
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, fallback_lbl);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8); // ov.len
                    self.a.cmp_ri(Reg::Rcx, max_ov as i32);
                    self.a.jcc(Cc::Be, fallback_lbl);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                    self.a
                        .mov_mr64(Reg::Rsp, self.split_recv_ptr_off + 8, Reg::Rax);
                }

                let mut local_lbls = Vec::with_capacity(region_len);
                for _ in 0..region_len {
                    local_lbls.push(self.a.create_label());
                }
                self.split_arm_labels = Some(SplitArmLabels {
                    start_pc: region.start_pc,
                    end_pc: region.end_pc,
                    labels: local_lbls,
                    after_lbl,
                });
                self.active_split_recv = Some(SplitRecvState {
                    recv_reg: region.recv_reg,
                    recv_aliases_mask: recv_init_mask,
                    known_shape: shape_id,
                    cached_ov_max_idx: arm_max_ov_idx,
                    proto_epoch_checked: need_proto_epoch,
                    maybe_invalidated: false,
                });
                self.emit_shape_split_arm_body(region, Some(shape_id));
                self.a.jmp(after_lbl);
            }

            // Emit generic fallback arm (4th shape, non-object, Proxy, accessor, own meta)!
            self.a.bind_label(fallback_lbl);
            self.last_rax_vreg = None;
            let mut fb_lbls = Vec::with_capacity(region_len);
            for _ in 0..region_len {
                fb_lbls.push(self.a.create_label());
            }
            self.split_arm_labels = Some(SplitArmLabels {
                start_pc: region.start_pc,
                end_pc: region.end_pc,
                labels: fb_lbls,
                after_lbl,
            });
            self.active_split_recv = None;
            self.emit_shape_split_arm_body(region, None);

            self.split_arm_labels = None;
            self.active_split_recv = None;
            self.last_rax_vreg = None;
            self.a.bind_label(after_lbl);
        }

        fn emit_shape_split_arm_body(&mut self, region: ShapeSplitRegion, known_shape: Option<u32>) {
            let recv_init_mask: u64 = if region.recv_reg < 64 {
                1u64 << region.recv_reg
            } else {
                0
            };
            let mut recv_aliases_mask = recv_init_mask;
            let mut cached_split_props: [Option<(Atom, u16)>; 4] = [None; 4];
            let is_alias = |mask: u64, r: u16| -> bool {
                r == region.recv_reg || (r < 64 && (mask & (1u64 << r)) != 0)
            };
            let clear_split_prop_reg = |cache: &mut [Option<(Atom, u16)>; 4], r: u16| {
                for e in cache.iter_mut() {
                    if matches!(*e, Some((_, d)) if d == r) {
                        *e = None;
                    }
                }
            };
            let update_aliases = |mask: &mut u64, cache: &mut [Option<(Atom, u16)>; 4], ins: Instr| {
                if ins.op == Op::Move {
                    if ins.dst < 64 {
                        *mask &= !(1u64 << ins.dst);
                    }
                    clear_split_prop_reg(cache, ins.dst);
                    if is_alias(*mask, ins.a) && ins.dst < 64 {
                        *mask |= 1u64 << ins.dst;
                    }
                } else {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    if let Some(w) = w0 {
                        if w < 64 {
                            *mask &= !(1u64 << w);
                        }
                        clear_split_prop_reg(cache, w);
                    }
                    if let Some(w) = w1 {
                        if w < 64 {
                            *mask &= !(1u64 << w);
                        }
                        clear_split_prop_reg(cache, w);
                    }
                }
            };
            for p in region.start_pc..region.end_pc {
                if self.plan.skip_pc[p] {
                    self.last_rax_vreg = None;
                    continue;
                }
                if p > region.start_pc {
                    let lbl = self.active_pc_label(p);
                    self.a.bind_label(lbl);
                    if self.plan.is_jump_target[p] {
                        self.last_rax_vreg = None;
                        recv_aliases_mask = recv_init_mask;
                        cached_split_props = [None; 4];
                    }
                }
                let ins_cur = self.chunk.code[p];
                if self.plan.inline_plan.is_fused_get_prop(p) {
                    self.last_rax_vreg = None;
                    update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins_cur);
                    continue;
                }
                if let Some(fused) = self.plan.fused_add_bitor.get(p).copied().flatten() {
                    self.last_rax_vreg = None;
                    self.emit_fused_add_bitor(p, fused);
                    if fused.dst < 64 {
                        recv_aliases_mask &= !(1u64 << fused.dst);
                    }
                    clear_split_prop_reg(&mut cached_split_props, fused.dst);
                    continue;
                }
                if let Some(site) = self.plan.inline_plan.site_at_pc(p).cloned() {
                    self.last_rax_vreg = None;
                    if let Some(ref mut s) = self.active_split_recv {
                        s.recv_aliases_mask = recv_aliases_mask;
                    }
                    if let Some(sh) = known_shape {
                        if site.is_method && is_alias(recv_aliases_mask, site.arg_base) {
                            if let Some(mono_br) = site.branches.iter().find(|br| {
                                br.known_this_shape == Some(sh)
                                    || matches!(
                                        br.guard,
                                        InlineGuard::ReceiverShapeMethod { recv_shape, .. }
                                        | InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. }
                                        if recv_shape == sh
                                    )
                            }) {
                                let mut mono_site = site.clone();
                                mono_site.branches = vec![mono_br.clone()];
                                let is_pure = is_inline_branch_pure_for_cse(self.vm, mono_br);
                                if !is_pure {
                                    cached_split_props = [None; 4];
                                    self.a.mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off, 0);
                                    if let Some(ref mut s) = self.active_split_recv {
                                        if s.cached_ov_max_idx.is_some() {
                                            self.a.mov_mi64_sext(
                                                Reg::Rsp,
                                                self.split_recv_ptr_off + 8,
                                                0,
                                            );
                                        }
                                        s.maybe_invalidated = true;
                                    }
                                }
                                self.emit_inlined_call(p, &mono_site);
                                update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins_cur);
                                continue;
                            }
                        }
                    }
                    let all_pure = site
                        .branches
                        .iter()
                        .all(|b| is_inline_branch_pure_for_cse(self.vm, b));
                    if !all_pure && self.active_split_recv.is_some() {
                        cached_split_props = [None; 4];
                        self.a.mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off, 0);
                        if let Some(ref mut s) = self.active_split_recv {
                            if s.cached_ov_max_idx.is_some() {
                                self.a
                                    .mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off + 8, 0);
                            }
                            s.maybe_invalidated = true;
                        }
                    }
                    self.emit_inlined_call(p, &site);
                    update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins_cur);
                    continue;
                }

                let ins = ins_cur;
                if let (Some(sh), Some(split_state)) = (known_shape, self.active_split_recv) {
                    if ins.op == Op::GetProp && is_alias(recv_aliases_mask, ins.a) {
                        if let Some(atom) = self.chunk.prop_ic_atom_opt(ins.b as usize) {
                            if let Some(kind) =
                                bb_cse::resolve_unconditional_shape_prop(self.vm, sh, atom)
                            {
                                // Same-BB repeat load of an unchanged own prop on the split receiver
                                // (e.g. `ev.meta.priority + ev.meta.source`): reuse the register copy!
                                let cached_src = if !split_state.maybe_invalidated
                                    && matches!(
                                        kind,
                                        KnownSlotKind::OwnInline { .. }
                                            | KnownSlotKind::OwnOverflow { .. }
                                    )
                                {
                                    cached_split_props.iter().find_map(|e| match *e {
                                        Some((a, r)) if a == atom => Some(r),
                                        _ => None,
                                    })
                                } else {
                                    None
                                };
                                self.last_rax_vreg = None;
                                if let Some(src_r) = cached_src {
                                    if src_r != ins.dst {
                                        self.load_reg_raw(Reg::Rax, src_r);
                                        self.store_reg_raw(ins.dst, Reg::Rax);
                                        self.set_last_rax_if_unpinned(ins.dst);
                                    }
                                    update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins);
                                    continue;
                                }
                                self.emit_split_known_get_prop(
                                    p,
                                    ins.dst,
                                    ins.a,
                                    ins.b,
                                    kind,
                                    split_state,
                                );
                                self.set_last_rax_if_unpinned(ins.dst);
                                update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins);
                                if !split_state.maybe_invalidated
                                    && !self.is_captured(ins.dst)
                                    && matches!(
                                        kind,
                                        KnownSlotKind::OwnInline { .. }
                                            | KnownSlotKind::OwnOverflow { .. }
                                    )
                                {
                                    if let Some(slot) =
                                        cached_split_props.iter_mut().find(|e| e.is_none())
                                    {
                                        *slot = Some((atom, ins.dst));
                                    } else {
                                        cached_split_props[0] = Some((atom, ins.dst));
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    // Conservative invalidation if an interior op could mutate `recv_reg`'s shape!
                    let may_mutate_shape = matches!(
                        ins.op,
                        Op::SetProp
                            | Op::DefineProp
                            | Op::DefineComputedProp
                            | Op::SetElem
                            | Op::Call
                            | Op::CallThis
                            | Op::CallSpread
                            | Op::Construct
                            | Op::SetGlobal
                            | Op::SetUpvalue
                    );
                    if may_mutate_shape {
                        cached_split_props = [None; 4];
                        self.a.mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off, 0);
                        if let Some(ref mut s) = self.active_split_recv {
                            if s.cached_ov_max_idx.is_some() {
                                self.a
                                    .mov_mi64_sext(Reg::Rsp, self.split_recv_ptr_off + 8, 0);
                            }
                            s.maybe_invalidated = true;
                        }
                    }
                }
                self.emit_top_level_instr_with_last_def(p, ins);
                update_aliases(&mut recv_aliases_mask, &mut cached_split_props, ins);
            }
        }

        /// Direct 2-instruction `GetProp` inside a specialized `ShapeSplitRegion` arm:
        /// ZERO tag check, ZERO kind check, ZERO shape check, ZERO overflow-header chase, ZERO IC cell!
        fn emit_split_known_get_prop(
            &mut self,
            pc: usize,
            dst: u16,
            recv_reg: u16,
            ic_idx: u16,
            kind: KnownSlotKind,
            split_state: SplitRecvState,
        ) {
            let maybe_invalidated = split_state.maybe_invalidated;
            let cached_ov_hit = match kind {
                KnownSlotKind::OwnOverflow { ov_idx, .. } => {
                    split_state.cached_ov_max_idx.is_some_and(|m| ov_idx <= m)
                }
                _ => false,
            };
            let epoch_already_ok = split_state.proto_epoch_checked && !maybe_invalidated;
            let needs_fallback = maybe_invalidated
                || matches!(kind, KnownSlotKind::ProtoOverflow { .. })
                || (matches!(kind, KnownSlotKind::OwnOverflow { .. }) && !cached_ov_hit)
                || (kind.needs_proto_epoch() && !epoch_already_ok);
            let fallback = needs_fallback.then(|| self.a.create_label());
            let done = self.a.create_label();

            match kind {
                KnownSlotKind::OwnInline { byte_off } => {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, self.split_recv_ptr_off);
                    if let Some(fb) = fallback {
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                }
                KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                    if cached_ov_hit {
                        // Cached `ov_data_ptr` at `[Rsp + split_recv_ptr_off + 8]` -> 2 insns!
                        self.a
                            .mov_rm64(Reg::Rdx, Reg::Rsp, self.split_recv_ptr_off + 8);
                        if let Some(fb) = fallback {
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            self.a.jcc(Cc::E, fb);
                        }
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                    } else {
                        let fb = fallback.unwrap();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, self.split_recv_ptr_off);
                        if maybe_invalidated {
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            self.a.jcc(Cc::E, fb);
                        }
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, fb);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, fb);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                }
                KnownSlotKind::ProtoInline {
                    proto_oid,
                    byte_off,
                } => {
                    self.check_share_oid(proto_oid);
                    self.check_share_proto_epoch(self.plan.snapshot_proto_epoch);
                    if let Some(fb) = fallback {
                        if maybe_invalidated {
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, self.split_recv_ptr_off);
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            self.a.jcc(Cc::E, fb);
                        }
                        if !epoch_already_ok {
                            self.emit_cmp_proto_epoch(
                                Reg::Rcx,
                                Reg::R8,
                                self.plan.snapshot_proto_epoch,
                            );
                            self.a.jcc(Cc::Ne, fb);
                        }
                    }
                    self.a.mov_r_imm32(Reg::Rax, proto_oid);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                }
                KnownSlotKind::ProtoOverflow {
                    proto_oid,
                    ov_idx,
                    byte_off,
                } => {
                    self.check_share_oid(proto_oid);
                    self.check_share_proto_epoch(self.plan.snapshot_proto_epoch);
                    let fb = fallback.unwrap();
                    if maybe_invalidated {
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, self.split_recv_ptr_off);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    if !epoch_already_ok {
                        self.emit_cmp_proto_epoch(
                            Reg::Rcx,
                            Reg::R8,
                            self.plan.snapshot_proto_epoch,
                        );
                        self.a.jcc(Cc::Ne, fb);
                    }
                    self.a.mov_r_imm32(Reg::Rax, proto_oid);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, fb);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                    self.a.jcc(Cc::Be, fb);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                }
            }

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            if let Some(fb) = fallback {
                self.a.enter_cold();
                self.a.bind_label(fb);
                self.emit_clear_cse_and_inline_on_slow(pc);
                self.load_reg_raw(Reg::Rsi, recv_reg);
                if self.may_be_u48(recv_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                self.a
                    .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
        }

        /// Guarded strip-mined dense integer `Array` loop (`03_sieve_primes.js`!):
        /// - `StoreConst`: 4-instruction inner loop (`mov [r8 + r11*8], r9; add r11d, r10d; cmp r11d, eax; jle`)
        ///   + zero-overhead bulk grow-fill for `flags = []; for (let i = 0; i <= limit; i++) flags[i] = 1;`!
        /// - `SumInt`: strip-mined `acc += flags[i]` with exact non-int / hole / i32-overflow bailout!
        fn emit_fast_int_array_loop(&mut self, fast: FastIntArrayLoop) {
            let fallback_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let outer_lbl = self.a.create_label();
            let inner_lbl = self.a.create_label();
            let int_bail_lbl = self.a.create_label();

            // 1. Entry interrupt / GC / sparse / prototype-accessor check:
            //    `word != 0` catches BOTH `INTERRUPT_TERMINATE_MASK` (cancel/timeout/fuel/OOM)
            //    and `INTERRUPT_BUDGET_WATCH` so active fuel/timeout sandboxes fall back cleanly
            //    to the per-iteration interrupt check instead of strip-mining past budget!
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a
                .cmp_m8_i(Reg::Rbx, VM_ARRAY_OR_OBJ_PROTO_HAS_ACCESSOR_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Guard `arr_reg` is clean dense `ObjKind::Array`
            self.load_reg_raw(Reg::Rax, fast.arr_reg);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax); // save arr_bits

            self.a.mov32_rr(Reg::R8, Reg::Rax);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, fallback_lbl);
            match fast.kind {
                FastIntArrayKind::StoreConst { .. } => {
                    self.a.cmp_m8_i(Reg::R8, 5, 0); // flags == 0 (not frozen/sealed/non-ext/own-meta)
                    self.a.jcc(Cc::Ne, fallback_lbl);
                }
                FastIntArrayKind::SumInt { .. } => {
                    self.a.test_m8_i(Reg::R8, 5, FLAG_HAS_OWN_META);
                    self.a.jcc(Cc::Ne, fallback_lbl);
                }
            }
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 0);
            self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // Load ArrayHeader -> R8 = data ptr, Rsi = array len
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
            self.a.shl_ri(Reg::Rcx, 4);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rdx, 0);
            self.a.mov_rm64(Reg::Rsi, Reg::Rdx, 8);

            // 3. Unbox `idx` -> R11d (`>= 0`) and `bound` -> Eax (`end_limit`, inclusive!)
            if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                self.a.mov32_rr(Reg::R11, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.idx_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R11, Reg::Rax);
            }
            self.a.test32_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::S, fallback_lbl);

            if let Some(rb) = self.is_unboxed_i32(fast.bound_reg) {
                self.a.mov32_rr(Reg::Rax, rb);
            } else {
                self.load_reg_raw(Reg::Rax, fast.bound_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
            }
            if !fast.inclusive {
                self.a.cmp32_ri(Reg::Rax, i32::MIN);
                self.a.jcc(Cc::E, self.pc_labels[fast.exit_pc]);
                self.a.sub32_ri(Reg::Rax, 1);
            }
            // 0-iteration fast exit: if `idx > end_limit`, jump straight to `exit_pc`!
            self.a.cmp32_rr(Reg::R11, Reg::Rax);
            self.a.jcc(Cc::G, self.pc_labels[fast.exit_pc]);

            // 4. Unbox `step` -> R10d (`> 0`), guard `end_limit <= i32::MAX - step`
            match fast.step {
                FastIntArrayStep::Const(k) => {
                    self.a.mov_r_imm32(Reg::R10, k as u32);
                }
                FastIntArrayStep::Reg(sr) => {
                    if let Some(rs) = self.is_unboxed_i32(sr) {
                        self.a.mov32_rr(Reg::R10, rs);
                    } else {
                        self.load_reg_raw(Reg::Rdx, sr);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, fallback_lbl);
                        self.a.mov32_rr(Reg::R10, Reg::Rdx);
                    }
                    self.a.test32_rr(Reg::R10, Reg::R10);
                    self.a.jcc(Cc::Le, fallback_lbl);
                }
            }
            self.a.mov_r_imm32(Reg::Rdx, i32::MAX as u32);
            self.a.sub32_rr(Reg::Rdx, Reg::R10);
            self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
            self.a.jcc(Cc::G, fallback_lbl);

            // `Rdi` = zero-extended `end_limit` (`0 <= R11 <= Rdi <= i32::MAX - R10`)
            self.a.mov32_rr(Reg::Rdi, Reg::Rax);

            match fast.kind {
                FastIntArrayKind::StoreConst { val_int } => {
                    let try_grow = if fast.step == FastIntArrayStep::Const(1) {
                        Some(self.a.create_label())
                    } else {
                        None
                    };
                    // Check `end_limit < arr_len`
                    self.a.cmp_rr(Reg::Rdi, Reg::Rsi);
                    self.a.jcc(Cc::Ae, try_grow.unwrap_or(fallback_lbl));

                    // R8 = arr_ptr, R9 = val_bits, R10 = step, R11 = m, Rdi = end_limit, Rsi = int_ptr
                    self.a.mov_r_imm64(Reg::R9, Value::from_int(val_int).bits());
                    self.a
                        .mov_rm64(Reg::Rsi, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);

                    self.a.bind_label(outer_lbl);
                    // chunk_end = min(end_limit, m + 4096 * step) in Rax (64-bit math avoids overflow!)
                    self.a.mov_rr(Reg::Rcx, Reg::R10);
                    self.a.shl_ri(Reg::Rcx, 12);
                    self.a.add_rr(Reg::Rcx, Reg::R11);
                    self.a.mov_rr(Reg::Rax, Reg::Rdi);
                    self.a.cmp_rr(Reg::Rcx, Reg::Rax);
                    self.a.cmovcc(Cc::B, Reg::Rax, Reg::Rcx);

                    // 4-INSTRUCTION INNER LOOP!
                    self.a.bind_label(inner_lbl);
                    self.a.mov_mr64_sib(Reg::R8, Reg::R11, 8, 0, Reg::R9);
                    self.a.add32_rr(Reg::R11, Reg::R10);
                    self.a.cmp32_rr(Reg::R11, Reg::Rax);
                    self.a.jcc(Cc::Le, inner_lbl);

                    self.a.cmp32_rr(Reg::R11, Reg::Rdi);
                    self.a.jcc(Cc::G, finish_lbl);
                    self.a.cmp_m32_i(Reg::Rsi, 0, 0);
                    self.a.jcc(Cc::Ne, int_bail_lbl);
                    self.a.jmp(outer_lbl);

                    self.a.bind_label(finish_lbl);
                    if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                        self.a.mov32_rr(ri, Reg::R11);
                    } else {
                        self.box_int_zext(Reg::Rax, Reg::R11);
                        self.store_reg_raw(fast.idx_reg, Reg::Rax);
                    }
                    self.a.jmp(self.pc_labels[fast.exit_pc]);

                    self.a.enter_cold();
                    if let Some(grow_lbl) = try_grow {
                        self.a.bind_label(grow_lbl);
                        // Bulk dense grow-fill ONLY when starting cleanly at index `0`!
                        self.a.test32_rr(Reg::R11, Reg::R11);
                        self.a.jcc(Cc::Ne, fallback_lbl);
                        self.a.lea(Reg::Rdx, Reg::Rdi, 1); // new_len = end_limit + 1
                        self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rdx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                        self.a
                            .mov_r_imm64(Reg::Rcx, Value::from_int(val_int).bits());
                        self.a
                            .call_abs(loop_dense_array_grow_fill as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::E, fallback_lbl);
                        self.a.mov_rm32(Reg::R11, Reg::Rsp, TMP_SLOT2_OFF);
                        self.a.jmp(finish_lbl);
                    }
                    self.a.bind_label(int_bail_lbl);
                    if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                        self.a.mov32_rr(ri, Reg::R11);
                    } else {
                        self.box_int_zext(Reg::Rax, Reg::R11);
                        self.store_reg_raw(fast.idx_reg, Reg::Rax);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, 4096);
                    self.a
                        .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ne, self.exc_lbl);
                    self.a.jmp(self.pc_labels[fast.hdr_pc]);
                    self.a.leave_cold();
                }
                FastIntArrayKind::SumInt { acc_reg } => {
                    let bail_sum_ovf = self.a.create_label();
                    let bail_sum = self.a.create_label();

                    // Check `end_limit < arr_len`
                    self.a.cmp_rr(Reg::Rdi, Reg::Rsi);
                    self.a.jcc(Cc::Ae, fallback_lbl);

                    // Guard `acc_reg` is `TAG_INT` -> unbox into `R9d`
                    self.load_reg_raw(Reg::Rax, acc_reg);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, fallback_lbl);
                    self.a.mov32_rr(Reg::R9, Reg::Rax);

                    self.a
                        .mov_rm64(Reg::Rsi, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);

                    self.a.bind_label(outer_lbl);
                    self.a.mov_rr(Reg::Rcx, Reg::R10);
                    self.a.shl_ri(Reg::Rcx, 12);
                    self.a.add_rr(Reg::Rcx, Reg::R11);
                    self.a.mov_rr(Reg::Rdx, Reg::Rdi);
                    self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                    self.a.cmovcc(Cc::B, Reg::Rdx, Reg::Rcx);

                    self.a.bind_label(inner_lbl);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::R11, 8, 0);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, bail_sum);
                    self.a.add32_rr(Reg::R9, Reg::Rax);
                    self.a.jcc(Cc::O, bail_sum_ovf);
                    self.a.add32_rr(Reg::R11, Reg::R10);
                    self.a.cmp32_rr(Reg::R11, Reg::Rdx);
                    self.a.jcc(Cc::Le, inner_lbl);

                    self.a.cmp32_rr(Reg::R11, Reg::Rdi);
                    self.a.jcc(Cc::G, finish_lbl);
                    self.a.cmp_m32_i(Reg::Rsi, 0, 0);
                    self.a.jcc(Cc::Ne, int_bail_lbl);
                    self.a.jmp(outer_lbl);

                    self.a.bind_label(finish_lbl);
                    self.a.mov32_rr(Reg::R9, Reg::R9);
                    self.box_int_zext(Reg::Rax, Reg::R9);
                    self.store_reg_raw(acc_reg, Reg::Rax);
                    if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                        self.a.mov32_rr(ri, Reg::R11);
                    } else {
                        self.box_int_zext(Reg::Rax, Reg::R11);
                        self.store_reg_raw(fast.idx_reg, Reg::Rax);
                    }
                    self.a.jmp(self.pc_labels[fast.exit_pc]);

                    self.a.enter_cold();
                    self.a.bind_label(bail_sum_ovf);
                    self.a.sub32_rr(Reg::R9, Reg::Rax);
                    self.a.bind_label(bail_sum);
                    self.a.mov32_rr(Reg::R9, Reg::R9);
                    self.box_int_zext(Reg::Rax, Reg::R9);
                    self.store_reg_raw(acc_reg, Reg::Rax);
                    if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                        self.a.mov32_rr(ri, Reg::R11);
                    } else {
                        self.box_int_zext(Reg::Rax, Reg::R11);
                        self.store_reg_raw(fast.idx_reg, Reg::Rax);
                    }
                    self.a.jmp(fallback_lbl);

                    self.a.bind_label(int_bail_lbl);
                    self.a.mov32_rr(Reg::R9, Reg::R9);
                    self.box_int_zext(Reg::Rax, Reg::R9);
                    self.store_reg_raw(acc_reg, Reg::Rax);
                    if let Some(ri) = self.is_unboxed_i32(fast.idx_reg) {
                        self.a.mov32_rr(ri, Reg::R11);
                    } else {
                        self.box_int_zext(Reg::Rax, Reg::R11);
                        self.store_reg_raw(fast.idx_reg, Reg::Rax);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, 4096);
                    self.a
                        .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ne, self.exc_lbl);
                    self.a.jmp(self.pc_labels[fast.hdr_pc]);
                    self.a.leave_cold();
                }
            }

            self.a.bind_label(fallback_lbl);
        }

        /// Unboxed `Math.floor(a / b)` & `Math.floor(a * b)` fusion (`20_typescript_real_service`):
        /// skips intermediate `emit_box_xmm_maybe_int`, stack store/reload, and `LoopCallIcCell`!
        fn emit_fused_math_floor(&mut self, fused: FusedMathFloor) {
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // 1. Guard `fn_reg == TAG_OBJ | vm.orig_math_floor_oid`
            self.check_share_oid(self.vm.orig_math_floor_oid);
            self.load_reg_raw(Reg::Rax, fused.fn_reg);
            self.a
                .mov_r_imm64(Reg::Rcx, TAG_OBJ | (self.vm.orig_math_floor_oid as u64));
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::Ne, slow);

            // 2. Unbox `a` -> Xmm0, `b` -> Xmm1
            self.load_reg_raw(Reg::Rsi, fused.a);
            self.load_reg_raw(Reg::Rdx, fused.b);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rsi,
                Reg::Rcx,
                self.may_be_u48(fused.a),
                slow,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(fused.b),
                slow,
            );

            // 3. `divsd`/`mulsd` -> `roundsd(FLOOR)` -> `emit_box_xmm_maybe_int` directly!
            match fused.arith_op {
                Op::Div => self.a.divsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            self.a.roundsd(Xmm::Xmm0, Xmm::Xmm0, ROUNDSD_FLOOR);
            self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(fused.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(fused.dst);

            // Cold exact fallback (monkey-patched `Math.floor`, `valueOf()`, `BigInt`, etc.)
            self.a.enter_cold();
            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(fused.call_pc);
            self.load_reg_raw(Reg::Rsi, fused.a);
            self.load_reg_raw(Reg::Rdx, fused.b);
            if self.may_be_u48(fused.a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(fused.b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let arith_helper = match fused.arith_op {
                Op::Div => jit_helpers::jit_div as *const () as usize,
                Op::Mul => jit_helpers::jit_mul as *const () as usize,
                _ => unreachable!(),
            };
            self.a.call_abs(arith_helper);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.mov_mr64(Reg::R13, (fused.tmp_reg as i32) * 8, Reg::Rax);

            self.load_reg_raw(Reg::Rsi, fused.fn_reg);
            if self.may_be_u48(fused.fn_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            self.load_reg_raw(Reg::Rdx, fused.recv_reg);
            if self.may_be_u48(fused.recv_reg) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::R13, (fused.tmp_reg as i32) * 8);
            self.a.mov_r_imm32(Reg::R8, 1);
            self.a.mov_r_imm64(Reg::R9, self.site_val(fused.call_pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// O(1) dense integer `switch` jump table (`>= 6` cases, `span <= 256`, 5-byte `jmp rel32` slots):
        /// handles `TAG_INT` in 6 hot instructions and exact-integer `f64` (`-0.0`, `10.0`) on cold path!
        fn emit_int_switch(&mut self, isw: &IntSwitchPlan) {
            let default_lbl = self.active_pc_label(isw.default_pc);
            let check_range = self.a.create_label();
            let check_outliers = self.a.create_label();
            let tbl_lbl = self.a.create_label();
            let span = (isw.max_val as i64 - isw.min_val as i64) as u32;
            let oor_lbl = if isw.outliers.is_empty() {
                default_lbl
            } else {
                check_outliers
            };

            if let Some(hw) = self.is_unboxed_i32(isw.disc_reg) {
                self.a.mov32_rr(Reg::Rax, hw);
            } else {
                let not_int = self.a.create_label();
                self.load_reg_raw(Reg::Rax, isw.disc_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, not_int);

                self.a.enter_cold();
                self.a.bind_label(not_int);
                // NaN-boxed tags (`>= TAG_INT_HI`: prim/str/obj/sym/bigint/u48) never match an i32 case.
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ae, default_lbl);
                // IEEE-754 `f64` exact integer check (`-0.0 === 0`, `10.0 === 10`, rejects `NaN`/`Inf`/frac/OOR)
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.a.cvttsd2si_r32_xmm(Reg::Rax, Xmm::Xmm0);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rax);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                self.a.jp(default_lbl);
                self.a.jcc(Cc::Ne, default_lbl);
                self.a.jmp(check_range);
                self.a.leave_cold();
            }

            self.a.bind_label(check_range);
            if isw.min_val != 0 {
                self.a.sub32_ri(Reg::Rax, isw.min_val);
            } else {
                self.a.mov32_rr(Reg::Rax, Reg::Rax); // zero-extend low 32 bits to 64
            }
            self.a.cmp32_ri(Reg::Rax, span as i32);
            self.a.jcc(Cc::A, oor_lbl);

            // 5-byte `jmp rel32` jump table: `rcx = &tbl + idx * 5; jmp rcx`
            self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
            self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0);
            self.a.add_rr(Reg::Rcx, Reg::Rax);
            self.a.jmp_r(Reg::Rcx);

            self.a.bind_label(tbl_lbl);
            for &tgt_pc in &isw.targets {
                let lbl = self.active_pc_label(tgt_pc);
                self.a.jmp(lbl);
            }

            if !isw.outliers.is_empty() {
                self.a.bind_label(check_outliers);
                for &(k, tgt_pc) in &isw.outliers {
                    let shifted_k = k.wrapping_sub(isw.min_val);
                    let lbl = self.active_pc_label(tgt_pc);
                    self.a.cmp32_ri(Reg::Rax, shifted_k);
                    self.a.jcc(Cc::E, lbl);
                }
                self.a.jmp(default_lbl);
            }
        }

        /// O(1) interned-string `switch` open-addressed `str_id` hash jump table (`>= 4` cases,
        /// all `<= STR_INTERN_MAX_LEN = 24B`). Auto-refreshes lazily across GC generations!
        fn emit_str_switch(&mut self, ssw: &StrSwitchPlan) {
            debug_assert!(self.str_switch_arena_idx < self.slab_layout.str_switch_specs.len());
            let cell_elem_off =
                self.str_switch_arena_idx * std::mem::size_of::<LoopStrSwitchCell>();
            self.str_switch_arena_idx += 1;

            let default_lbl = self.active_pc_label(ssw.default_pc);
            let init_lbl = self.a.create_label();
            let probe_ready = self.a.create_label();
            let probe_loop = self.a.create_label();
            let hit_lbl = self.a.create_label();
            let tbl_lbl = self.a.create_label();

            // 1. Guard `TAG_STR` (any non-string goes directly to `default_pc`)
            self.load_reg_raw(Reg::Rax, ssw.disc_reg);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, default_lbl);
            self.a.mov32_rr(Reg::Rsi, Reg::Rax); // esi = str_id

            // 2. Verify `cell.gc_gen == vm.heap.total_gc_runs` (lazy init / post-GC refresh)
            self.emit_load_aux_ic_ptr(Reg::R8, AUX_STR_SWITCH_SLOT, cell_elem_off);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, init_lbl);

            self.a.bind_label(probe_ready);
            self.a.mov_rm64(Reg::R9, Reg::R8, 8); // table_ptr
            self.a.mov_rm32(Reg::R10, Reg::R8, 16); // mask

            // 3. `slot = ((sid * 0x9E37_79B1) >> 16) & mask` + linear probe
            self.a.imul32_rri(Reg::Rdx, Reg::Rsi, 0x9E37_79B1);
            self.a.shr32_ri(Reg::Rdx, 16);
            self.a.and32_rr(Reg::Rdx, Reg::R10);

            self.a.bind_label(probe_loop);
            self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 0);
            self.a.cmp_ri(Reg::Rax, -1); // u64::MAX == empty slot
            self.a.jcc(Cc::E, default_lbl);
            self.a.cmp32_rr(Reg::Rax, Reg::Rsi); // low 32 bits == sid?
            self.a.jcc(Cc::E, hit_lbl);
            self.a.add32_ri(Reg::Rdx, 1);
            self.a.and32_rr(Reg::Rdx, Reg::R10);
            self.a.jmp(probe_loop);

            self.a.bind_label(hit_lbl);
            self.a.shr_ri(Reg::Rax, 32); // case_idx
            self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
            self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0); // case_idx * 5
            self.a.add_rr(Reg::Rcx, Reg::Rax);
            self.a.jmp_r(Reg::Rcx);

            self.a.bind_label(tbl_lbl);
            for &tgt_pc in &ssw.targets {
                let lbl = self.active_pc_label(tgt_pc);
                self.a.jmp(lbl);
            }

            // Cold lazy table initialization / post-GC re-interning
            self.a.enter_cold();
            self.a.bind_label(init_lbl);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.emit_load_aux_ic_ptr(Reg::Rsi, AUX_STR_SWITCH_SLOT, cell_elem_off);
            self.a.call_abs(loop_str_switch_init as *const () as usize);
            self.load_reg_raw(Reg::Rax, ssw.disc_reg);
            self.a.mov32_rr(Reg::Rsi, Reg::Rax);
            self.emit_load_aux_ic_ptr(Reg::R8, AUX_STR_SWITCH_SLOT, cell_elem_off);
            self.a.jmp(probe_ready);
            self.a.leave_cold();
        }

        /// Zero-allocation fused `/pattern/.test(str)` for non-`/g,/y` literal `RegExp` constants:
        /// caches `CompiledRegex` once per site; cold fallback preserves exact TC39 semantics
        /// (monkey-patched `RegExp.prototype.test`, `ToString(arg)`, step limit).
        fn emit_fused_regexp_test(&mut self, pc: usize, fre: FusedRegExpTest) {
            debug_assert!(self.fused_re_arena_idx < self.slab_layout.n_fused_re);
            let cell_elem_off =
                self.fused_re_arena_idx * std::mem::size_of::<LoopFusedRegExpCell>();
            self.fused_re_arena_idx += 1;

            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_raw(Reg::R8, fre.str_reg);
            self.a.mov_rr(Reg::Rcx, Reg::R8);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.emit_load_aux_ic_ptr(Reg::Rsi, AUX_FUSED_RE_SLOT, cell_elem_off);
            self.a.mov_r_imm32(Reg::Rdx, self.chunk_idx as u32);
            self.a.mov_r_imm32(Reg::Rcx, fre.const_ci);
            self.a
                .call_abs(loop_fused_const_regexp_test as *const () as usize);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow);

            self.a.bind_label(done);
            self.store_reg_raw(fre.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(fre.dst);

            // Cold exact fallback (`LoadConst(RegExp) + GetProp("test") + CallThis(1)`)
            self.a.enter_cold();
            self.a.bind_label(slow);
            self.last_rax_vreg = None;
            self.emit_clear_cse_and_inline_on_slow(pc + 2);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
            self.a.mov_r_imm32(Reg::Rdx, fre.const_ci);
            self.a
                .call_abs(jit_helpers::jit_load_const as *const () as usize);
            self.reload_objs_ptr();
            self.store_reg_raw(fre.re_reg, Reg::Rax);

            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rdx, fre.ic_idx as u32);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc + 1));
            self.a
                .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.store_reg_raw(fre.fn_reg, Reg::Rax);

            self.load_reg_raw(Reg::Rax, fre.str_reg);
            if self.may_be_u48(fre.str_reg) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.load_reg_raw(Reg::Rsi, fre.fn_reg);
            self.load_reg_raw(Reg::Rdx, fre.re_reg);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
            self.a.mov_r_imm32(Reg::R8, 1);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc + 2));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-allocation fused `[...str].length`: `O(1)` for ASCII strings, exact Unicode
        /// codepoint count for UTF-8; cold fallback executes `NewArray(0) + ArraySpread + length`.
        fn emit_fused_spread_str_len(&mut self, pc: usize, fsl: FusedSpreadStrLen) {
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_raw(Reg::Rsi, fsl.src_reg);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(loop_spread_str_length as *const () as usize);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow);

            self.a.bind_label(done);
            self.store_reg_raw(fsl.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(fsl.dst);

            // Cold exact fallback (`NewArray(0) + ArraySpread + GetLength/GetProp("length")`)
            self.a.enter_cold();
            self.a.bind_label(slow);
            self.last_rax_vreg = None;
            self.emit_clear_cse_and_inline_on_slow(pc + 2);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.call_abs(jit_new_array_fast as *const () as usize);
            self.reload_objs_ptr();
            self.store_reg_raw(fsl.arr_reg, Reg::Rax);

            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.load_reg_raw(Reg::Rdx, fsl.src_reg);
            if self.may_be_u48(fsl.src_reg) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_v06_helpers::jit_array_spread as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);

            self.load_reg_raw(Reg::Rsi, fsl.arr_reg);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if let Some(ic_idx) = fsl.get_prop_ic {
                self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc + 2));
                self.a
                    .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
            } else {
                self.a
                    .call_abs(jit_helpers::jit_get_length as *const () as usize);
            }
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-`GetProp`, zero-`LoopCallIcCell` fused `str.charCodeAt(i)` fast path!
        /// Guards `vm.proto_epoch == cell.valid_proto_epoch` (immune to GC, self-healing after
        /// unrelated prototype mutations or `RequestCheckpoint` restores!), `TAG_STR`, `TAG_INT >= 0`,
        /// and ASCII bytes inline; falls back to exact `jit_get_prop_at + jit_call_at` on miss.
        fn emit_fused_char_code_at(&mut self, call_pc: usize, fca: FusedCharCodeAt) {
            debug_assert!(self.fused_cca_arena_idx < self.slab_layout.n_fused_cca);
            let cell_off = self.fused_cca_cell_off(self.fused_cca_arena_idx);
            self.fused_cca_arena_idx += 1;

            let epoch_miss = self.a.create_label();
            let epoch_ok = self.a.create_label();
            let slow = self.a.create_label();
            let inline_str = self.a.create_label();
            let load_byte = self.a.create_label();
            let ret_nan = self.a.create_label();
            let done = self.a.create_label();

            // 1. Guard `String.prototype.charCodeAt` unmodified (`proto_epoch == cell.valid_proto_epoch`,
            //    NEVER invalidated by GC cycles and self-heals on unrelated proto mutations!).
            self.emit_load_ic_ptr(Reg::R8, cell_off);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, epoch_miss);
            self.a.bind_label(epoch_ok);

            // 2. Guard `str_reg` is `TAG_STR`
            self.load_reg_raw(Reg::Rsi, fca.str_reg);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);

            // 3. Guard `arg_reg` is `i32 >= 0` (0 tag check when `UnboxedI32`!)
            let arg_unboxed = self.is_unboxed_i32(fca.arg_reg);
            if let Some(pi) = arg_unboxed {
                self.a.mov32_rr(Reg::Rdx, pi);
            } else {
                self.load_reg_raw(Reg::Rdx, fca.arg_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
            }
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::S, ret_nan);

            // 4. Lookup `JsStr` (24B) in `vm.strings_ptr[sid]`
            self.a.mov32_rr(Reg::R9, Reg::Rsi);
            self.a.lea_sib(Reg::R9, Reg::R9, Reg::R9, 2, 0);
            self.a.shl_ri(Reg::R9, 3);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.add_rr(Reg::R9, Reg::R10);

            self.a.movzx_rm8(Reg::Rcx, Reg::R9, 23);
            self.a.cmp32_ri(Reg::Rcx, 0xFD);
            self.a.jcc(Cc::B, inline_str);
            self.a.cmp_m8_i(Reg::R9, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R10, Reg::R9, 8);
            self.a.mov_rm64(Reg::R9, Reg::R9, 0);

            self.a.bind_label(load_byte);
            self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
            self.a.cmp_rr(Reg::Rcx, Reg::R10);
            self.a.jcc(Cc::Ae, ret_nan);
            self.a.movzx_rm8_sib(Reg::Rcx, Reg::R9, Reg::Rcx, 1, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(fca.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(fca.dst);

            self.a.enter_cold();
            // Self-heal cell if `proto_epoch` bumped due to an unrelated class/proto creation!
            self.a.bind_label(epoch_miss);
            self.last_rax_vreg = None;
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::R8);
            self.a
                .call_abs(loop_refresh_fused_char_code_at as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, epoch_ok);
            self.a.jmp(slow);

            self.a.bind_label(inline_str);
            self.last_rax_vreg = None;
            self.a.cmp32_ri(Reg::Rcx, 0x97);
            self.a.jcc(Cc::A, slow);
            self.a.mov_rm64(Reg::R10, Reg::R9, 0);
            self.a.mov_rm64(Reg::R11, Reg::R9, 8);
            self.a.or_rr(Reg::R10, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::R9, 16);
            self.a.shl_ri(Reg::R11, 8);
            self.a.or_rr(Reg::R10, Reg::R11);
            self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
            self.a.test_rr(Reg::R10, Reg::R11);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_r_imm32(Reg::R11, 24);
            self.a.mov32_rr(Reg::R10, Reg::Rcx);
            self.a.and32_ri(Reg::R10, 0x7F);
            self.a.cmp32_ri(Reg::Rcx, 0x80);
            self.a.cmovcc(Cc::B, Reg::R10, Reg::R11);
            self.a.jmp(load_byte);

            self.a.bind_label(ret_nan);
            self.last_rax_vreg = None;
            self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
            self.a.jmp(done);

            // Exact ES2023 fallback: `GetProp(str, "charCodeAt") + CallThis(1)`
            self.a.bind_label(slow);
            self.last_rax_vreg = None;
            self.emit_clear_cse_and_inline_on_slow(call_pc);
            self.load_reg_raw(Reg::Rsi, fca.str_reg);
            if self.may_be_u48(fca.str_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rdx, fca.ic_idx as u32);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(fca.get_pc));
            self.a
                .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.store_reg_raw(fca.fn_reg, Reg::Rax);

            if let Some(pi) = arg_unboxed {
                self.box_int_zext(Reg::Rax, pi);
            } else {
                self.load_reg_raw(Reg::Rax, fca.arg_reg);
                if self.may_be_u48(fca.arg_reg) {
                    self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                }
            }
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.load_reg_raw(Reg::Rsi, fca.fn_reg);
            self.load_reg_raw(Reg::Rdx, fca.str_reg);
            if self.may_be_u48(fca.str_reg) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
            self.a.mov_r_imm32(Reg::R8, 1);
            self.a.mov_r_imm64(Reg::R9, self.site_val(call_pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-alloc dense-array destructuring fast path (`const [a, b, ...] = arr`, 1..=4 bindings):
        /// verifies clean dense `ObjKind::Array` with zero holes in `0..min(k, len)`, copies slots
        /// directly into `dsts[0..k]` (`undefined` past `len`), and jumps straight to `after_pc`.
        /// On any guard miss (non-Array, sparse, dirty `Symbol.iterator`, hole) falls straight
        /// through into the unmodified `IterInit .. Throw` sequence with ZERO registers modified!
        fn emit_fast_array_destruct(&mut self, fad: FastArrayDestruct) {
            let fallback_iter = self.a.create_label();
            let k = fad.count as usize;

            self.load_reg_canon(Reg::Rsi, fad.src_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, fallback_iter);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, fallback_iter);
            self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
            self.a.jcc(Cc::Ne, fallback_iter);
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 0);
            self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
            self.a.jcc(Cc::Ne, fallback_iter);

            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_iter);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
            self.a.jcc(Cc::Ne, fallback_iter);

            // Load `ArrayHeader { ptr: Rdi, len: Rsi }` (using `Rdi`/`Rsi` so `store_reg_raw`
            // on `captured_locals` — which clobbers `R10`/`R11` — never corrupts `ptr`/`len`!)
            self.a.mov_rm32(Reg::R8, Reg::Rdx, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm64(Reg::Rdi, Reg::R8, 0); // ptr
            self.a.mov_rm64(Reg::Rsi, Reg::R8, 8); // len

            // Phase 1: verify NO `Value::EMPTY` holes in `0..min(k, len)` BEFORE writing any `dst`!
            self.a.mov_r_imm64(Reg::R9, Value::EMPTY.bits());
            let hole_check_done = self.a.create_label();
            for j in 0..k {
                self.a.cmp_ri(Reg::Rsi, j as i32);
                self.a.jcc(Cc::Be, hole_check_done);
                self.a.cmp_rm64(Reg::R9, Reg::Rdi, (j * 8) as i32);
                self.a.jcc(Cc::E, fallback_iter);
            }
            self.a.bind_label(hole_check_done);

            // Phase 2: committed! Store `dst_j = (j < len) ? ptr[j] : undefined` for `j in 0..k`.
            for j in 0..k {
                let use_undef = self.a.create_label();
                let store_j = self.a.create_label();
                self.a.cmp_ri(Reg::Rsi, j as i32);
                self.a.jcc(Cc::Be, use_undef);
                self.a.mov_rm64(Reg::Rax, Reg::Rdi, (j * 8) as i32);
                self.a.jmp(store_j);
                self.a.bind_label(use_undef);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.bind_label(store_j);
                self.store_reg_raw(fad.dsts[j], Reg::Rax);
            }
            self.a.jmp(self.pc_labels[fad.after_pc]);

            self.a.bind_label(fallback_iter);
            self.last_rax_vreg = None;
        }

        /// Zero-`GetProp`, zero-`LoopCallIcCell`, CSE-preserving fused `Map.{get,has,set}` &
        /// `Set.{has,add}` fast path!
        fn emit_fused_map_set(&mut self, call_pc: usize, fms: FusedMapSet) {
            debug_assert!(self.fused_ms_arena_idx < self.slab_layout.n_fused_ms);
            let cell_off = self.fused_ms_cell_off(self.fused_ms_arena_idx);
            self.fused_ms_arena_idx += 1;

            let epoch_miss = self.a.create_label();
            let epoch_ok = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.emit_load_ic_ptr(Reg::R8, cell_off);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, epoch_miss);
            self.a.bind_label(epoch_ok);

            self.load_reg_canon(Reg::Rsi, fms.recv_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::R9, Reg::Rsi);
            self.a.shl_ri(Reg::R9, 6);
            self.a.add_rr(Reg::R9, Reg::R12);
            self.a.test_m8_i(Reg::R9, 5, FLAG_HAS_OWN_META);
            self.a.jcc(Cc::Ne, slow);

            match fms.kind {
                FusedMapSetKind::Get => {
                    self.a.test_m8_i(Reg::R8, 8, 1);
                    self.a.jcc(Cc::E, slow);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Map as u8);
                    self.a.jcc(Cc::Ne, slow);
                    self.emit_cmp_shape_mem(Reg::R9, 0, self.vm.heap.map_root_shape, Reg::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.load_reg_canon(Reg::Rdx, fms.arg0_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_map_get_fast as *const () as usize);
                }
                FusedMapSetKind::MapSet => {
                    self.a.test_m8_i(Reg::R8, 8, 1);
                    self.a.jcc(Cc::E, slow);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Map as u8);
                    self.a.jcc(Cc::Ne, slow);
                    self.emit_cmp_shape_mem(Reg::R9, 0, self.vm.heap.map_root_shape, Reg::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.load_reg_canon(Reg::Rdx, fms.arg0_reg, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, fms.arg1_reg, Reg::Rax);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_map_set_fast as *const () as usize);
                    self.reload_objs_ptr();
                }
                FusedMapSetKind::SetAdd => {
                    self.a.test_m8_i(Reg::R8, 8, 2);
                    self.a.jcc(Cc::E, slow);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Set as u8);
                    self.a.jcc(Cc::Ne, slow);
                    self.emit_cmp_shape_mem(Reg::R9, 0, self.vm.heap.set_root_shape, Reg::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.load_reg_canon(Reg::Rdx, fms.arg0_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_set_add_fast as *const () as usize);
                    self.reload_objs_ptr();
                }
                FusedMapSetKind::Has => {
                    let try_set = self.a.create_label();
                    let check_res = self.a.create_label();
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Map as u8);
                    self.a.jcc(Cc::Ne, try_set);
                    self.a.test_m8_i(Reg::R8, 8, 1);
                    self.a.jcc(Cc::E, slow);
                    self.emit_cmp_shape_mem(Reg::R9, 0, self.vm.heap.map_root_shape, Reg::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.load_reg_canon(Reg::Rdx, fms.arg0_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_map_has_fast as *const () as usize);
                    self.a.jmp(check_res);

                    self.a.bind_label(try_set);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Set as u8);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.test_m8_i(Reg::R8, 8, 2);
                    self.a.jcc(Cc::E, slow);
                    self.emit_cmp_shape_mem(Reg::R9, 0, self.vm.heap.set_root_shape, Reg::R10);
                    self.a.jcc(Cc::Ne, slow);
                    self.load_reg_canon(Reg::Rdx, fms.arg0_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_set_has_fast as *const () as usize);

                    self.a.bind_label(check_res);
                }
            }
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow);

            self.a.bind_label(done);
            self.store_reg_raw(fms.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(fms.dst);

            self.a.enter_cold();
            self.last_rax_vreg = None;
            self.a.bind_label(epoch_miss);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::R8);
            self.a
                .call_abs(loop_refresh_fused_map_set as *const () as usize);
            self.emit_load_ic_ptr(Reg::R8, cell_off);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, epoch_ok);
            self.a.jmp(slow);

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(call_pc);
            self.load_reg_canon_cold(Reg::Rsi, fms.recv_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rdx, fms.ic_idx as u32);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(fms.get_pc));
            self.a
                .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.store_reg_raw(fms.fn_reg, Reg::Rax);

            let argc = if fms.kind == FusedMapSetKind::MapSet { 2usize } else { 1usize };
            self.prepare_contiguous_range_cold(fms.arg0_reg, argc);
            self.load_reg_canon_cold(Reg::Rsi, fms.fn_reg, Reg::Rcx);
            self.load_reg_canon_cold(Reg::Rdx, fms.recv_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::R13, (fms.arg0_reg as i32) * 8);
            self.a.mov_r_imm32(Reg::R8, argc as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(call_pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-alloc `Object.keys(obj)` stack-cursor initialization (`VirtualKeysSlot` @ `vkeys_off`).
        fn emit_vkeys_call(&mut self, vk: &VirtualObjKeysPlan) {
            let slot_off = self.vkeys_off + (vk.slot_idx as i32) * 32;
            let slow_call = self.a.create_label();
            let done = self.a.create_label();

            // Guard `fn_reg == TAG_OBJ | expected_fn_oid`
            self.check_share_oid(vk.expected_fn_oid);
            self.load_reg_canon(Reg::Rax, vk.fn_reg, Reg::Rcx);
            self.a
                .mov_r_imm64(Reg::Rcx, TAG_OBJ | (vk.expected_fn_oid as u64));
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::Ne, slow_call);

            self.load_reg_canon(Reg::Rsi, vk.arg_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rdx, Reg::Rsp, slot_off);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(vk.call_pc));
            self.a
                .call_abs(loop_virtual_object_keys as *const () as usize);
            self.reload_objs_ptr();
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow_call);
            self.check_exc(Reg::Rax);

            self.a.bind_label(done);
            self.store_reg_raw(vk.keys_reg, Reg::Rax);
            self.set_last_rax_if_unpinned(vk.keys_reg);

            self.a.enter_cold();
            self.last_rax_vreg = None;
            self.a.bind_label(slow_call);
            self.emit_clear_cse_and_inline_on_slow(vk.call_pc);
            self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
            self.a.mov_mi64_sext(Reg::Rsp, slot_off + 16, -1);
            self.prepare_contiguous_range_cold(vk.arg_reg, 1);
            self.load_reg_canon_cold(Reg::Rsi, vk.fn_reg, Reg::Rcx);
            self.load_reg_canon_cold(Reg::Rdx, vk.base_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::R13, (vk.arg_reg as i32) * 8);
            self.a.mov_r_imm32(Reg::R8, 1);
            self.a.mov_r_imm64(Reg::R9, self.site_val(vk.call_pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-alloc `keys.length` & `keys[i]` reads from `VirtualKeysSlot` (with seamless
        /// fallback to the materialized JS `Array` in `keys_reg` when `sids_ptr == null`).
        fn emit_vkeys_use(
            &mut self,
            pc: usize,
            vk: &VirtualObjKeysPlan,
            use_kind: VKeysUseKind,
        ) {
            let slot_off = self.vkeys_off + (vk.slot_idx as i32) * 32;
            match use_kind {
                VKeysUseKind::Length { dst, ic_idx } => {
                    let fallback = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, slot_off, 0);
                    self.a.jcc(Cc::E, fallback);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, slot_off + 8);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.last_rax_vreg = None;
                    self.a.bind_label(fallback);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon_cold(Reg::Rsi, vk.keys_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if let Some(ic) = ic_idx {
                        self.a.mov_r_imm32(Reg::Rdx, ic as u32);
                        self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                        self.a
                            .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                    } else {
                        self.a
                            .call_abs(jit_helpers::jit_get_length as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                VKeysUseKind::KeyAt { dst, idx_reg } => {
                    let fallback = self.a.create_label();
                    let oor_undef = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, fallback);

                    if let Some(hw) = self.is_unboxed_i32(idx_reg) {
                        self.a.mov32_rr(Reg::Rdx, hw);
                    } else {
                        self.load_reg_raw(Reg::Rdx, idx_reg);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, fallback);
                    }
                    self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::S, oor_undef);
                    self.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.cmp_rm64(Reg::Rdx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, oor_undef);

                    self.a.mov_rm32_sib(Reg::Rax, Reg::R8, Reg::Rdx, 4, 0);
                    self.a.mov_r_imm64(Reg::Rcx, TAG_STR);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.last_rax_vreg = None;
                    self.a.bind_label(oor_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(done);

                    self.a.bind_label(fallback);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon_cold(Reg::Rsi, vk.keys_reg, Reg::Rcx);
                    self.load_reg_canon_cold(Reg::Rdx, idx_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
            }
        }

        /// Direct `O(1)` slot load for `obj[k]` paired with `k = keys[i]` of `VirtualObjKeysPlan`
        /// (0 `StrElemStubEntry` hash lookup, 0 shape table lookup!).
        fn emit_vkeys_val_load(&mut self, pc: usize, vl: VKeysValLoad) {
            let slot_off = self.vkeys_off + (vl.slot_idx as i32) * 32;
            let ov_load = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // 1. Check `sids_ptr != null`
            self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
            self.a.test_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::E, slow);

            // 2. Check `obj_reg == TAG_OBJ | origin_oid` & `obj.shape == origin_shape` & `!FLAG_HAS_OWN_META`
            self.load_reg_canon(Reg::Rsi, vl.obj_reg, Reg::Rcx);
            self.a.mov_rm32(Reg::Rax, Reg::Rsp, slot_off + 16);
            self.a.mov_r_imm64(Reg::Rcx, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.cmp_rr(Reg::Rsi, Reg::Rax);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::R9, Reg::Rsi);
            self.a.shl_ri(Reg::R9, 6);
            self.a.add_rr(Reg::R9, Reg::R12);
            self.a.mov_rm32(Reg::Rax, Reg::R9, 0);
            self.a.cmp_rm32(Reg::Rax, Reg::Rsp, slot_off + 20);
            self.a.jcc(Cc::Ne, slow);
            self.a.test_m8_i(Reg::R9, 5, FLAG_HAS_OWN_META);
            self.a.jcc(Cc::Ne, slow);

            // 3. Verify `0 <= idx < len` and `k_reg == TAG_STR | sids_ptr[idx]`
            if let Some(hw) = self.is_unboxed_i32(vl.idx_reg) {
                self.a.mov32_rr(Reg::Rdx, hw);
            } else {
                self.load_reg_raw(Reg::Rdx, vl.idx_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
            }
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::S, slow);
            self.a.mov32_rr(Reg::Rdx, Reg::Rdx);
            self.a.cmp_rm64(Reg::Rdx, Reg::Rsp, slot_off + 8);
            self.a.jcc(Cc::Ae, slow);

            self.load_reg_raw(Reg::R10, vl.k_reg);
            self.a.mov_rm32_sib(Reg::Rax, Reg::R8, Reg::Rdx, 4, 0);
            self.a.mov_r_imm64(Reg::Rcx, TAG_STR);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.cmp_rr(Reg::R10, Reg::Rax);
            self.a.jcc(Cc::Ne, slow);

            // 4. Direct slot load (`idx < INLINE_SLOTS` inline, else overflow)!
            self.a.cmp32_ri(Reg::Rdx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, ov_load);
            self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 16);
            self.a.bind_label(done);
            self.store_reg_raw(vl.dst, Reg::Rax);
            self.set_last_rax_if_unpinned(vl.dst);

            self.a.enter_cold();
            self.last_rax_vreg = None;
            self.a.bind_label(ov_load);
            self.a.sub32_ri(Reg::Rdx, INLINE_SLOTS as i32);
            self.a.mov_rm32(Reg::Rax, Reg::R9, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::Rcx);
            self.a.cmp_rm64(Reg::Rdx, Reg::Rax, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rdx, 8, 0);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.load_reg_canon_cold(Reg::Rsi, vl.obj_reg, Reg::Rcx);
            self.load_reg_canon_cold(Reg::Rdx, vl.k_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_elem as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Self-healing O(1) Constant-Property / Enum `switch` dispatch (`DenseObj`, `DenseInt`,
        /// `HashBits`, + 100%-spec cold getter/Proxy fallback).
        fn emit_prop_switch(&mut self, psw: &PropSwitchPlan) {
            debug_assert!(self.prop_switch_arena_idx < self.slab_layout.prop_switch_specs.len());
            let cell_elem_off =
                self.prop_switch_arena_idx * std::mem::size_of::<LoopPropSwitchCell>();
            self.prop_switch_arena_idx += 1;

            let default_lbl = self.active_pc_label(psw.default_pc);
            let cold_init = self.a.create_label();
            let dispatch_ready = self.a.create_label();
            let try_mode2 = self.a.create_label();
            let mode2_range = self.a.create_label();
            let mode2_f64 = self.a.create_label();
            let try_mode3 = self.a.create_label();
            let hash_loop = self.a.create_label();
            let jump_arm = self.a.create_label();
            let cold_fallback = self.a.create_label();
            let tbl_lbl = self.a.create_label();

            self.emit_load_aux_ic_ptr(Reg::R8, AUX_PROP_SWITCH_SLOT, cell_elem_off);

            // 1. Validate live root binding (`expected_root_bits` at `[r8 + 8]`)
            if psw.root_is_global {
                self.a
                    .cmp_m64_i(Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF, psw.root_atom as i32);
                self.a.jcc(Cc::Be, cold_init);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                if let Some(disp) = (psw.root_atom as usize)
                    .checked_mul(8)
                    .and_then(|o| i32::try_from(o).ok())
                {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rcx, disp);
                } else {
                    self.a.mov_r_imm32(Reg::Rax, psw.root_atom);
                    self.a.mov_rm64_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 8, 0);
                }
            } else {
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a
                    .mov_rm32(Reg::Rax, Reg::Rax, (psw.root_uv_idx as i32) * 4);
                self.a.shl_ri(Reg::Rax, 4);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.cmp_m8_i(Reg::Rax, 0, 0);
                self.a.jcc(Cc::E, cold_fallback);
                self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
            }
            self.a.cmp_rm64(Reg::Rdx, Reg::R8, 8);
            self.a.jcc(Cc::Ne, cold_init);

            // 2. Validate `combined_epoch == (total_gc_runs << 32) + proto_epoch` (`[r8 + 0]`)
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.shl_ri(Reg::Rcx, 32);
            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.add_rr(Reg::Rcx, Reg::Rax);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, cold_init);

            self.a.bind_label(dispatch_ready);
            // Mode 1 (`DenseObj`, predicted taken on `tokTypes` / object token singletons!)
            self.a.cmp_m8_i(Reg::R8, 40, 1);
            self.a.jcc(Cc::Ne, try_mode2);
            self.load_reg_canon(Reg::Rax, psw.disc_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, default_lbl);
            self.a.mov32_rr(Reg::Rax, Reg::Rax);
            self.a.mov_rm32(Reg::R9, Reg::R8, 32);
            self.a.sub32_rr(Reg::Rax, Reg::R9); // eax -= min_key
            self.a.cmp_rm32(Reg::Rax, Reg::R8, 36); // eax <= span?
            self.a.jcc(Cc::A, default_lbl);
            self.a.mov_rm64(Reg::R9, Reg::R8, 16); // dense_buf.as_ptr()
            self.a.movzx_rm16_sib(Reg::Rax, Reg::R9, Reg::Rax, 2, 0);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, default_lbl);

            // Jump to `tbl_lbl + (eax - 1) * 5`
            self.a.bind_label(jump_arm);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
            self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0);
            self.a.add_rr(Reg::Rcx, Reg::Rax);
            self.a.jmp_r(Reg::Rcx);

            // Mode 2 (`DenseInt`, TypeScript integer enums / numeric token tables)
            self.a.bind_label(try_mode2);
            self.a.cmp_m8_i(Reg::R8, 40, 2);
            self.a.jcc(Cc::Ne, try_mode3);
            if let Some(hw) = self.is_unboxed_i32(psw.disc_reg) {
                self.a.mov32_rr(Reg::Rax, hw);
            } else {
                self.load_reg_canon(Reg::Rax, psw.disc_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, mode2_f64);
            }
            self.a.bind_label(mode2_range);
            self.a.mov32_rr(Reg::Rax, Reg::Rax);
            self.a.mov_rm32(Reg::R9, Reg::R8, 32);
            self.a.sub32_rr(Reg::Rax, Reg::R9);
            self.a.cmp_rm32(Reg::Rax, Reg::R8, 36);
            self.a.jcc(Cc::A, default_lbl);
            self.a.mov_rm64(Reg::R9, Reg::R8, 16);
            self.a.movzx_rm16_sib(Reg::Rax, Reg::R9, Reg::Rax, 2, 0);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, default_lbl);
            self.a.jmp(jump_arm);

            // Mode 3 (`HashBits`, sparse object / primitive enum values)
            self.a.bind_label(try_mode3);
            self.a.cmp_m8_i(Reg::R8, 40, 3);
            self.a.jcc(Cc::Ne, cold_fallback);
            self.load_reg_canon(Reg::Rsi, psw.disc_reg, Reg::Rcx);
            self.a.mov_rm64(Reg::R9, Reg::R8, 16); // hash_keys.as_ptr()
            self.a.mov_rm32(Reg::R10, Reg::R8, 36); // mask
            self.a.mov_rr(Reg::Rax, Reg::Rsi);
            self.a.shr_ri(Reg::Rax, 32);
            self.a.xor32_rr(Reg::Rax, Reg::Rsi);
            self.a.imul32_rri(Reg::Rax, Reg::Rax, 0x9E37_79B9);
            self.a.shr32_ri(Reg::Rax, 16);
            self.a.and32_rr(Reg::Rax, Reg::R10);
            self.a.bind_label(hash_loop);
            self.a.mov_rm64_sib(Reg::Rcx, Reg::R9, Reg::Rax, 8, 0);
            self.a.cmp_ri(Reg::Rcx, -1);
            self.a.jcc(Cc::E, default_lbl);
            self.a.cmp_rr(Reg::Rcx, Reg::Rsi);
            let hash_hit = self.a.create_label();
            self.a.jcc(Cc::E, hash_hit);
            self.a.add32_ri(Reg::Rax, 1);
            self.a.and32_rr(Reg::Rax, Reg::R10);
            self.a.jmp(hash_loop);
            self.a.bind_label(hash_hit);
            self.a.mov_rm64(Reg::R9, Reg::R8, 24); // hash_vals.as_ptr()
            self.a.movzx_rm16_sib(Reg::Rax, Reg::R9, Reg::Rax, 2, 0);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, default_lbl);
            self.a.jmp(jump_arm);

            self.a.bind_label(tbl_lbl);
            for &tgt_pc in &psw.targets {
                let lbl = self.active_pc_label(tgt_pc);
                self.a.jmp(lbl);
            }

            self.a.enter_cold();
            if self.is_unboxed_i32(psw.disc_reg).is_none() {
                self.a.bind_label(mode2_f64);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ae, default_lbl);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.a.cvttsd2si_r32_xmm(Reg::Rax, Xmm::Xmm0);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rax);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                self.a.jp(default_lbl);
                self.a.jcc(Cc::Ne, default_lbl);
                self.a.jmp(mode2_range);
            }

            self.a.bind_label(cold_init);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.emit_load_aux_ic_ptr(Reg::Rsi, AUX_PROP_SWITCH_SLOT, cell_elem_off);
            self.a
                .call_abs(loop_prop_switch_init as *const () as usize);
            self.reload_objs_ptr();
            self.emit_load_aux_ic_ptr(Reg::R8, AUX_PROP_SWITCH_SLOT, cell_elem_off);
            self.a.cmp_m8_i(Reg::R8, 40, 0);
            self.a.jcc(Cc::Ne, dispatch_ready);

            self.a.bind_label(cold_fallback);
            for s in 0..self.plan.cse_plan.num_slots {
                let off = self.cse_off + (s as i32) * 16;
                self.a.mov_mi64_sext(Reg::Rsp, off, 0);
                self.a.mov_mi64_sext(Reg::Rsp, off + 8, 0);
            }
            for s in 0..self.plan.ta_hoist_slots.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (s as i32) * 16, 0);
            }
            self.load_reg_canon_cold(Reg::Rdx, psw.disc_reg, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.emit_load_aux_ic_ptr(Reg::Rsi, AUX_PROP_SWITCH_SLOT, cell_elem_off);
            self.a
                .call_abs(loop_prop_switch_fallback as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, default_lbl);
            self.a.jmp(jump_arm);
            self.a.leave_cold();
        }

        /// Local Scalar Replacement of Aggregates (`{ value, issues }` in `L5_zod`):
        /// 0 heap allocations on valid hot path; lazy materialization only on cold error escape!
        fn emit_sroa_action(&mut self, action: SroaPcAction) {
            match action {
                SroaPcAction::None | SroaPcAction::AliasMove => {}
                SroaPcAction::Alloc {
                    sroa_idx,
                    base_reg,
                    field_count,
                    obj_reg,
                } => {
                    let info = self.plan.sroa_slots[sroa_idx as usize];
                    for k in 0..(field_count as u16) {
                        self.load_reg_canon(Reg::Rax, base_reg + k, Reg::Rcx);
                        self.a.mov_mr64(
                            Reg::R13,
                            ((info.scalar_base + k) as i32) * 8,
                            Reg::Rax,
                        );
                    }
                    self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                    self.a
                        .mov_mr64(Reg::R13, (info.mat_slot as i32) * 8, Reg::Rax);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.store_reg_raw(obj_reg, Reg::Rax);
                }
                SroaPcAction::GetField {
                    sroa_idx,
                    field_slot,
                    dst,
                } => {
                    let info = self.plan.sroa_slots[sroa_idx as usize];
                    self.a.mov_rm64(
                        Reg::Rax,
                        Reg::R13,
                        ((info.scalar_base + field_slot as u16) as i32) * 8,
                    );
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);
                }
                SroaPcAction::SetField {
                    sroa_idx,
                    field_slot,
                    val_reg,
                } => {
                    let info = self.plan.sroa_slots[sroa_idx as usize];
                    self.load_reg_canon(Reg::Rax, val_reg, Reg::Rcx);
                    self.a.mov_mr64(
                        Reg::R13,
                        ((info.scalar_base + field_slot as u16) as i32) * 8,
                        Reg::Rax,
                    );
                }
                SroaPcAction::ColdMaterializeAndExit { sroa_idx, is_throw } => {
                    let info = self.plan.sroa_slots[sroa_idx as usize];
                    let have_obj = self.a.create_label();
                    // Check dedicated hidden `info.mat_slot` (initialized to `Value::EMPTY` at
                    // Alloc and NEVER aliased to user-writable `obj_reg`!).
                    self.a
                        .mov_rm64(Reg::Rax, Reg::R13, (info.mat_slot as i32) * 8);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, have_obj);

                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.active_chunk_idx() as u32);
                    self.a.mov_r_imm32(Reg::Rdx, info.site_idx as u32);
                    self.a
                        .lea(Reg::Rcx, Reg::R13, (info.scalar_base as i32) * 8);
                    self.a.mov_r_imm32(Reg::R8, info.field_count as u32);
                    self.a
                        .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a
                        .mov_mr64(Reg::R13, (info.mat_slot as i32) * 8, Reg::Rax);
                    self.a.bind_label(have_obj);
                    if is_throw {
                        self.a.mov_rr(Reg::Rsi, Reg::Rax);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(jit_v06_helpers::jit_throw as *const () as usize);
                        self.a.jmp(self.exc_lbl);
                    } else {
                        let ret_lbl = self.active_return_lbl();
                        self.a.jmp(ret_lbl);
                    }
                }
            }
        }

        /// Non-escaping `m = re.exec(str)` stack-span fast path (up to 32 captures, permits named
        /// groups when `m.groups` is unread!): writes `[i32; 64]` at `vmatch_off + 0..+256`,
        /// `str_bits @ +256`, `cap_count @ +264`, `re_bits @ +272` (0 heap allocations!).
        fn emit_vmatch_exec(&mut self, vm_plan: &VirtualMatchPlan) {
            let slow_exec = self.a.create_label();
            let no_match = self.a.create_label();
            let done = self.a.create_label();

            // 1. Guard `fn_reg == TAG_OBJ | vm.orig_regexp_exec_oid`
            self.check_share_oid(self.vm.orig_regexp_exec_oid);
            self.load_reg_raw(Reg::Rax, vm_plan.fn_reg);
            self.a
                .mov_r_imm64(Reg::Rcx, TAG_OBJ | (self.vm.orig_regexp_exec_oid as u64));
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::Ne, slow_exec);

            // 2. Load `re_bits` (Rsi) & `str_bits` (Rdx), stash for downstream capture uses
            self.load_reg_canon(Reg::Rsi, vm_plan.re_reg, Reg::Rcx);
            self.load_reg_canon(Reg::Rdx, vm_plan.str_reg, Reg::Rcx);
            self.a.mov_mr64(Reg::Rsp, self.vmatch_off + 272, Reg::Rsi);
            self.a.mov_mr64(Reg::Rsp, self.vmatch_off + 256, Reg::Rdx);

            // 3. Call `loop_regexp_exec_spans_fast(vm, re_bits, str_bits, &mut caps[0], 32)`
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::Rsp, self.vmatch_off);
            self.a.mov_r_imm32(Reg::R8, 32);
            self.a
                .call_abs(loop_regexp_exec_spans_fast as *const () as usize);
            self.reload_objs_ptr();
            self.a.mov_mr32(Reg::Rsp, self.vmatch_off + 264, Reg::Rax);

            self.a.cmp32_ri(Reg::Rax, -2);
            self.a.jcc(Cc::E, slow_exec);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::S, no_match);

            // Virtual match hit: store `Value::TRUE` placeholder (behaves identically to match Array
            // on `!== null`, `=== null`, `if (m)`, `if (!m)`, `??`)!
            self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
            self.a.bind_label(done);
            self.store_reg_raw(vm_plan.m_reg, Reg::Rax);
            self.set_last_rax_if_unpinned(vm_plan.m_reg);

            self.a.enter_cold();
            self.a.bind_label(no_match);
            self.a.mov_r_imm64(Reg::Rax, Value::NULL.bits());
            self.a.jmp(done);

            self.a.bind_label(slow_exec);
            self.emit_clear_cse_and_inline_on_slow(vm_plan.exec_pc);
            self.a.mov_mi32(Reg::Rsp, self.vmatch_off + 264, -2);
            self.load_reg_raw(Reg::Rax, vm_plan.str_reg);
            if self.may_be_u48(vm_plan.str_reg) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.load_reg_raw(Reg::Rsi, vm_plan.fn_reg);
            if self.may_be_u48(vm_plan.fn_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            self.load_reg_raw(Reg::Rdx, vm_plan.re_reg);
            if self.may_be_u48(vm_plan.re_reg) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
            self.a.mov_r_imm32(Reg::R8, 1);
            self.a
                .mov_r_imm64(Reg::R9, self.site_val(vm_plan.exec_pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Zero-allocation consumer of `VirtualMatch` (`Number(m[k])`, `m[k].length`, `m[k]`, `m.index`).
        fn emit_vmatch_use(
            &mut self,
            pc: usize,
            vm_plan: &VirtualMatchPlan,
            use_kind: VMatchUseKind,
        ) {
            match use_kind {
                VMatchUseKind::ParseNumber {
                    cap_idx,
                    num_fn_reg,
                    dst,
                } => {
                    let slow_mat = self.a.create_label();
                    let slow_num = self.a.create_label();
                    let ret_nan = self.a.create_label();
                    let done = self.a.create_label();

                    // 1. Guard `num_fn_reg == TAG_OBJ | number_ctor_oid`
                    self.check_share_oid(vm_plan.number_ctor_oid);
                    self.load_reg_raw(Reg::Rax, num_fn_reg);
                    self.a
                        .mov_r_imm64(Reg::Rcx, TAG_OBJ | (vm_plan.number_ctor_oid as u64));
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, slow_num);

                    // 2. Check `cap_count`: `<= 0` -> materialized/null fallback; `<= cap_idx` -> NaN!
                    self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.vmatch_off + 264);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Le, slow_mat);
                    self.a.cmp32_ri(Reg::Rax, cap_idx as i32);
                    self.a.jcc(Cc::Le, ret_nan);

                    // 3. Call `jit_parse_ascii_span_number(vm, str_bits, caps[2k], caps[2k+1])`!
                    let cap_off = self.vmatch_off + (cap_idx as i32) * 8;
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, self.vmatch_off + 256);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, cap_off);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, cap_off + 4);
                    self.a
                        .call_abs(jit_parse_ascii_span_number as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_num);

                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.a.bind_label(ret_nan);
                    self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    self.a.jmp(done);

                    // Monkey-patched `Number` or non-ASCII span while virtual match is active:
                    self.a.bind_label(slow_num);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.vmatch_off + 264);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Le, slow_mat);
                    let num_have_elem = self.a.create_label();
                    self.a.cmp32_ri(Reg::Rax, cap_idx as i32);
                    let num_undef = self.a.create_label();
                    self.a.jcc(Cc::Le, num_undef);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, self.vmatch_off + 256);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, cap_off);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, cap_off + 4);
                    self.a.call_abs(loop_vmatch_slice as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(num_have_elem);

                    self.a.bind_label(num_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());

                    self.a.bind_label(num_have_elem);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                    self.load_reg_raw(Reg::Rsi, num_fn_reg);
                    if self.may_be_u48(num_fn_reg) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.mov_r_imm32(Reg::R8, 1);
                    self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
                    self.a
                        .call_abs(jit_helpers::jit_call_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);

                    // Materialized fallback (`cap_count == -2` or `-1` null):
                    self.a.bind_label(slow_mat);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_raw(Reg::Rsi, vm_plan.m_reg);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm64(Reg::Rdx, Value::from_int(cap_idx as i32).bits());
                    self.a
                        .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(num_have_elem);
                    self.a.leave_cold();
                }
                VMatchUseKind::CapLength { cap_idx, dst } => {
                    let slow_mat = self.a.create_label();
                    let throw_undef = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.vmatch_off + 264);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Le, slow_mat);
                    self.a.cmp32_ri(Reg::Rax, cap_idx as i32);
                    self.a.jcc(Cc::Le, throw_undef);

                    let cap_off = self.vmatch_off + (cap_idx as i32) * 8;
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, cap_off);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::S, throw_undef);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, cap_off + 4);
                    self.a.sub32_rr(Reg::Rdx, Reg::Rcx);
                    self.box_int_zext(Reg::Rax, Reg::Rdx);

                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.a.bind_label(throw_undef);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
                    self.a
                        .call_abs(jit_helpers::jit_get_length as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);

                    self.a.bind_label(slow_mat);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_raw(Reg::Rsi, vm_plan.m_reg);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm64(Reg::Rdx, Value::from_int(cap_idx as i32).bits());
                    self.a
                        .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_get_length as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                VMatchUseKind::ReadCapStr { cap_idx, dst } => {
                    let slow_mat = self.a.create_label();
                    let ret_undef = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.vmatch_off + 264);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Le, slow_mat);
                    self.a.cmp32_ri(Reg::Rax, cap_idx as i32);
                    self.a.jcc(Cc::Le, ret_undef);

                    let cap_off = self.vmatch_off + (cap_idx as i32) * 8;
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, self.vmatch_off + 256);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, cap_off);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, cap_off + 4);
                    self.a.call_abs(loop_vmatch_slice as *const () as usize);
                    self.reload_objs_ptr();

                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.a.bind_label(ret_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(done);

                    self.a.bind_label(slow_mat);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_raw(Reg::Rsi, vm_plan.m_reg);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm64(Reg::Rdx, Value::from_int(cap_idx as i32).bits());
                    self.a
                        .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                VMatchUseKind::MatchIndex { ic_idx, dst } => {
                    let slow_mat = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.vmatch_off + 264);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Le, slow_mat);

                    // Match start index is `caps[0]` (`i32 >= 0` for ASCII!)
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, self.vmatch_off);
                    self.box_int_zext(Reg::Rax, Reg::Rdx);

                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                    self.set_last_rax_if_unpinned(dst);

                    self.a.enter_cold();
                    self.a.bind_label(slow_mat);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_raw(Reg::Rsi, vm_plan.m_reg);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                    self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                    self.a
                        .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
            }
        }

        /// Guarded 4× unrolled unboxed-i32 super-loop for `for (; i < bound; i++) acc = (acc + i) | 0`.
        /// Falls through seamlessly to the normal bytecode body (`fallback_lbl`) if any sandbox
        /// fuel/interrupt/GC flag is active or if any operand is not `TAG_INT`.
        fn emit_fast_i32_add_loop(&mut self, fast: FastI32AddLoop) {
            let fallback_lbl = self.a.create_label();
            let loop4_lbl = self.a.create_label();
            let tail_check_lbl = self.a.create_label();
            let tail_loop_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. If fuel / timeout / cancel / GC is active on entry, use per-iter bytecode body!
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Guard `i`, `bound`, `acc` are `TAG_INT` -> unbox into R9d (i), R11d (bound), R8d (acc)
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R9, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
            }
            if let Some(rb) = self.is_unboxed_i32(fast.bound_reg) {
                self.a.mov32_rr(Reg::R11, rb);
            } else {
                self.load_reg_raw(Reg::Rax, fast.bound_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R11, Reg::Rax);
            }
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(Reg::R8, ra);
            } else {
                self.load_reg_raw(Reg::Rax, fast.acc_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }

            // 0 iterations? Jump straight to exit!
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // Avoid signed underflow in `bound - 4` if `bound < i32::MIN + 4`
            self.a.cmp32_ri(Reg::R11, i32::MIN + 4);
            self.a.jcc(Cc::L, tail_loop_lbl);
            self.a.mov32_rr(Reg::Rsi, Reg::R11);
            self.a.sub32_ri(Reg::Rsi, 4);
            self.a.cmp32_rr(Reg::R9, Reg::Rsi);
            self.a.jcc(Cc::G, tail_loop_lbl);

            // 4× unrolled core:
            //   (acc + i + (i+1) + (i+2) + (i+3)) mod 2^32 == (acc + 4*i + 6) mod 2^32!
            // Zero overflow possible since `i <= bound - 4 <= i32::MAX - 4`!
            self.a.bind_label(loop4_lbl);
            self.a.lea_sib(Reg::R8, Reg::R8, Reg::R9, 4, 6);
            self.a.add32_ri(Reg::R9, 4);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);
            self.a.cmp32_rr(Reg::R9, Reg::Rsi);
            self.a.jcc(Cc::Le, loop4_lbl);

            self.a.bind_label(tail_check_lbl);
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ge, finish_lbl);

            // 1..3 remaining iterations
            self.a.bind_label(tail_loop_lbl);
            self.a.add32_rr(Reg::R8, Reg::R9);
            self.a.add32_ri(Reg::R9, 1);
            self.a.cmp32_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::L, tail_loop_lbl);

            // Write back `acc` (R8d) and `i` (R9d) and jump directly to `exit_pc`!
            self.a.bind_label(finish_lbl);
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(ra, Reg::R8);
            } else {
                self.a.mov32_rr(Reg::R8, Reg::R8);
                self.box_int_zext(Reg::Rax, Reg::R8);
                self.store_reg_raw(fast.acc_reg, Reg::Rax);
            }
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(ri, Reg::R9);
            } else {
                self.a.mov32_rr(Reg::R9, Reg::R9);
                self.box_int_zext(Reg::Rax, Reg::R9);
                self.store_reg_raw(fast.i_reg, Reg::Rax);
            }
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            // Cold async interrupt/cancel handler: flush state, poll interrupt, resume header!
            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(ra, Reg::R8);
            } else {
                self.a.mov32_rr(Reg::R8, Reg::R8);
                self.box_int_zext(Reg::Rax, Reg::R8);
                self.store_reg_raw(fast.acc_reg, Reg::Rax);
            }
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(ri, Reg::R9);
            } else {
                self.a.mov32_rr(Reg::R9, Reg::R9);
                self.box_int_zext(Reg::Rax, Reg::R9);
                self.store_reg_raw(fast.i_reg, Reg::Rax);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        /// One-time outer binding guard for `HoistedSelfBinding`: sets `R10d = 0` iff the live
        /// global / ESM-upvalue binding matches `TAG_OBJ | vm.jit_closure_obj`, else `R10d = 1`.
        /// Preserves `Rbx`, `R12`, `Rsi`, `Rdx`, `Rcx` (all 0..3 argument regs!).
        /// On `UpvalueProp` shape transitions (e.g. post-warmup top-level `let`/`const` added to
        /// the ESM module env), falls back cleanly to `loop_check_hoisted_uv_prop` ONCE per
        /// top-level entry (0.0002 ms!) instead of degrading recursive calls!
        fn emit_check_hoisted_self_binding(&mut self, bind: SelfBindKind) {
            let done = self.a.create_label();
            self.a.mov_r_imm32(Reg::R10, 1);
            match bind {
                SelfBindKind::Global { atom } => {
                    self.a.mov_r_imm32(Reg::R8, atom);
                    self.a.cmp_rm64(Reg::R8, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, done);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::R8, 8, 0);
                    self.a.mov_rm32(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_r_imm64(Reg::R9, TAG_OBJ);
                    self.a.or_rr(Reg::R8, Reg::R9);
                    self.a.cmp_rr(Reg::Rax, Reg::R8);
                    self.a.jcc(Cc::Ne, done);
                    self.a.xor32_rr(Reg::R10, Reg::R10);
                    self.a.bind_label(done);
                }
                SelfBindKind::UpvalueProp {
                    uv_idx,
                    atom,
                    ns_hint,
                } => {
                    let slow_chk = self.a.create_label();
                    if let Some((ns_shape, kind)) = ns_hint {
                        let uv_closed = self.a.create_label();
                        self.a
                            .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, (uv_idx as i32) * 4);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::R8);
                        self.a.mov_rm64(Reg::R8, Reg::Rax, 8);
                        self.a.cmp_m8_i(Reg::Rax, 0, 0);
                        self.a.jcc(Cc::Ne, uv_closed);
                        self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                        self.a.mov_rm64_sib(Reg::R8, Reg::Rax, Reg::R8, 8, 0);
                        self.a.bind_label(uv_closed);
                        self.a.mov_rr(Reg::R9, Reg::R8);
                        self.a.shr_ri(Reg::R9, 48);
                        self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, done);
                        self.a.mov32_rr(Reg::Rax, Reg::R8);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.cmp_m8_i(Reg::Rax, 4, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::Ae, done);
                        self.a.test_m8_i(Reg::Rax, 5, FLAG_HAS_OWN_META);
                        self.a.jcc(Cc::Ne, slow_chk);
                        self.check_share_pre_ckpt_shape(ns_shape);
                        self.a.cmp_m32_i(Reg::Rax, 0, ns_shape as i32);
                        self.a.jcc(Cc::Ne, slow_chk);
                        match kind {
                            KnownSlotKind::OwnInline { byte_off } => {
                                self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                            }
                            KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                                self.a.mov_rm32(Reg::R8, Reg::Rax, 12);
                                self.a.cmp32_ri(Reg::R8, -1);
                                self.a.jcc(Cc::E, slow_chk);
                                self.a.shl_ri(Reg::R8, 4);
                                self.a
                                    .mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                self.a.add_rr(Reg::R8, Reg::R9);
                                self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                                self.a.cmp_ri(Reg::R9, ov_idx as i32);
                                self.a.jcc(Cc::Be, slow_chk);
                                self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                                self.a.mov_rm64(Reg::Rax, Reg::R8, byte_off);
                            }
                            _ => unreachable!("HoistedSelfBinding only uses OwnInline/OwnOverflow"),
                        }
                        self.a.mov_rm32(Reg::R8, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                        self.a.mov_r_imm64(Reg::R9, TAG_OBJ);
                        self.a.or_rr(Reg::R8, Reg::R9);
                        self.a.cmp_rr(Reg::Rax, Reg::R8);
                        self.a.jcc(Cc::Ne, done);
                        self.a.xor32_rr(Reg::R10, Reg::R10);
                        self.a.bind_label(done);

                        self.a.enter_cold();
                        self.a.bind_label(slow_chk);
                        self.a.sub_ri(Reg::Rsp, 32); // RSP % 16 == 0 preserved!
                        self.a.mov_mr64(Reg::Rsp, 0, Reg::Rsi);
                        self.a.mov_mr64(Reg::Rsp, 8, Reg::Rdx);
                        self.a.mov_mr64(Reg::Rsp, 16, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, uv_idx as u32);
                        self.a.mov_r_imm32(Reg::Rdx, atom);
                        self.a
                            .call_abs(loop_check_hoisted_uv_prop as *const () as usize);
                        self.a.mov32_rr(Reg::R10, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, 0);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, 8);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
                        self.a.add_ri(Reg::Rsp, 32);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    } else {
                        // Shape cold at compile time (`ic.state == 0`): check via helper ONCE!
                        self.a.sub_ri(Reg::Rsp, 32);
                        self.a.mov_mr64(Reg::Rsp, 0, Reg::Rsi);
                        self.a.mov_mr64(Reg::Rsp, 8, Reg::Rdx);
                        self.a.mov_mr64(Reg::Rsp, 16, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, uv_idx as u32);
                        self.a.mov_r_imm32(Reg::Rdx, atom);
                        self.a
                            .call_abs(loop_check_hoisted_uv_prop as *const () as usize);
                        self.a.mov32_rr(Reg::R10, Reg::Rax);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, 0);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, 8);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
                        self.a.add_ri(Reg::Rsp, 32);
                        let _ = slow_chk;
                        self.a.bind_label(done);
                    }
                }
            }
        }

        /// 2-instruction guard replacing `GetGlobal` or `GetUpvalue + GetProp` for a hoisted
        /// self-call: when `TMP_SLOT4_OFF == 0`, skips the load completely; when dirty, materializes
        /// `fn_reg` in exact JS order in cold and sets `TMP_SLOT4_OFF + 4 = 1`.
        fn emit_hoisted_self_load(
            &mut self,
            pc: usize,
            bind: SelfBindKind,
            site: HoistedSelfCallSite,
        ) {
            let cold_mat = self.a.create_label();
            let done = self.a.create_label();
            self.a.cmp_m32_i(Reg::Rsp, TMP_SLOT4_OFF, 0);
            self.a.jcc(Cc::Ne, cold_mat);
            self.a.bind_label(done);

            self.a.enter_cold();
            self.a.bind_label(cold_mat);
            self.emit_clear_cse_and_inline_on_slow(pc);
            match bind {
                SelfBindKind::Global { atom } => {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a.mov_r_imm64(Reg::Rdx, self.site_val(site.load_pc));
                    self.a
                        .call_abs(jit_helpers::jit_get_global_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                SelfBindKind::UpvalueProp { uv_idx, .. } => {
                    let uv_done = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, (uv_idx as i32) * 4);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rax, 8);
                    self.a.cmp_m8_i(Reg::Rax, 0, 0);
                    self.a.jcc(Cc::Ne, uv_done);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rsi, Reg::Rax, Reg::Rsi, 8, 0);
                    self.a.bind_label(uv_done);
                    let _ = site.uv_reg;
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, site.prop_ic_idx as u32);
                    self.a
                        .mov_r_imm64(Reg::Rcx, self.site_val(site.prop_pc.unwrap_or(pc)));
                    self.a
                        .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
            }
            self.store_reg_raw(site.fn_reg, Reg::Rax);
            self.a.mov_mi32(Reg::Rsp, TMP_SLOT4_OFF + 4, 1);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Ultra-lean direct self-call for `HoistedSelfBinding`: ZERO `GetUpvalue`/`GetProp`,
        /// ZERO `fn_reg` compare, ZERO `prepare_contiguous_range` spill on hot path!
        fn emit_hoisted_self_call(
            &mut self,
            pc: usize,
            site: HoistedSelfCallSite,
            ins: Instr,
        ) {
            let self_entry_lbl = self.self_entry_lbl.expect("hoisted_self_binding requires self_entry_lbl");
            let pc_count = self.chunk.param_count as usize;
            let first_arg = ins.b;
            let cold_fallback_mat = self.a.create_label();
            let cold_fallback_call = self.a.create_label();
            let child_dirty = self.a.create_label();
            let after_call = self.a.create_label();

            // 1. If `load_pc` materialized a dirty/monkey-patched `fn_reg`, take cold fallback!
            self.a.cmp_m32_i(Reg::Rsp, TMP_SLOT4_OFF + 4, 0);
            self.a.jcc(Cc::Ne, cold_fallback_call);

            // 2. Interrupt & stack-depth guards
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rcx, 0, 0);
            self.a.jcc(Cc::Ne, cold_fallback_mat);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            // 3. Load 0..3 args straight into `Rsi`/`Rdx`/`Rcx` (no contiguous stack spill!)
            if pc_count >= 1 {
                self.load_reg_canon(Reg::Rsi, first_arg, Reg::R8);
            }
            if pc_count >= 2 {
                self.load_reg_canon(Reg::Rdx, first_arg + 1, Reg::R8);
            }
            if pc_count >= 3 {
                self.load_reg_canon(Reg::Rcx, first_arg + 2, Reg::R8);
            }
            self.a.mov_rm32(Reg::R10, Reg::Rsp, TMP_SLOT4_OFF);
            self.a.lea_rip_label(Reg::R11, self_entry_lbl);
            self.a.call_r(Reg::R11);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ne, child_dirty);

            self.a.bind_label(after_call);
            self.check_exc(Reg::Rax);
            self.store_reg_raw(ins.dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(child_dirty);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.a.jmp(after_call);

            self.a.bind_label(cold_fallback_mat);
            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_r_imm64(Reg::Rcx, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.store_reg_raw(site.fn_reg, Reg::Rax);

            self.a.bind_label(cold_fallback_call);
            self.a.mov_mi32(Reg::Rsp, TMP_SLOT4_OFF + 4, 0);
            self.emit_clear_cse_and_inline_on_slow(pc);
            for k in 0..pc_count {
                let r = first_arg + (k as u16);
                self.load_reg_raw(Reg::Rax, r);
                if self.may_be_u48(r) {
                    self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                }
                self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
            }
            self.load_reg_raw(Reg::Rsi, site.fn_reg);
            if self.may_be_u48(site.fn_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let args_disp = (first_arg as i32) * 8;
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rcx, Reg::R13);
            } else {
                self.a.lea(Reg::Rcx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::R8, pc_count as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
            let can_site_unwind = self.inline_stack.is_empty()
                && !self.chunk.is_derived_ctor
                && !self
                    .plan
                    .virtual_match_or_sroa_live_pcs
                    .get(pc)
                    .copied()
                    .unwrap_or(false);
            if can_site_unwind {
                self.a
                    .call_abs(jit_helpers::jit_call_at_unwindable as *const () as usize);
                self.reload_objs_ptr();
                self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, after_call);
                self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                let gc_lbl = *self
                    .gc_call_unwind_lbl
                    .get_or_insert_with(|| self.a.create_label());
                self.a.jmp(gc_lbl);
            } else {
                self.a
                    .call_abs(jit_helpers::jit_call_at as *const () as usize);
                self.reload_objs_ptr();
                self.a.jmp(after_call);
            }
            self.a.leave_cold();
        }

        /// Fused `(a + b) | 0`, `(a - b) | 0`, `(a ^ b) | 0` -> wrapping 32-bit ALU op with ZERO overflow check & ZERO temp spills!
        fn emit_fused_add_bitor(&mut self, pc: usize, fused: FusedAddBitOr) {
            let pa = self.is_unboxed_i32(fused.a);
            let pb = self.is_unboxed_i32(fused.b);
            let pdst = self.is_unboxed_i32(fused.dst);
            let emit_alu32 = |a: &mut Assembler, op: Op, d: Reg, s: Reg| match op {
                Op::Add => a.add32_rr(d, s),
                Op::Sub => a.sub32_rr(d, s),
                Op::BitXor => a.xor32_rr(d, s),
                _ => unreachable!("fused_add_bitor op"),
            };

            // Super-fast case: BOTH operands are `UnboxedI32` -> 1-2 raw instructions!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                if let Some(pd) = pdst {
                    if pd == ra {
                        emit_alu32(&mut self.a, fused.op, pd, rb);
                    } else if pd == rb && fused.op != Op::Sub {
                        emit_alu32(&mut self.a, fused.op, pd, ra);
                    } else {
                        self.a.mov32_rr(pd, ra);
                        emit_alu32(&mut self.a, fused.op, pd, rb);
                    }
                } else {
                    self.a.mov32_rr(Reg::Rcx, ra);
                    emit_alu32(&mut self.a, fused.op, Reg::Rcx, rb);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.store_reg_raw(fused.dst, Reg::Rax);
                }
                return;
            }

            let slow = self.a.create_label();
            let done = self.a.create_label();

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, fused.a);
                self.a.mov_rr(Reg::R8, Reg::Rax);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                if self.may_be_u48(fused.a) {
                    let a_ok = self.a.create_label();
                    self.a.jcc(Cc::E, a_ok);
                    self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(a_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }

            if let Some(rb) = pb {
                emit_alu32(&mut self.a, fused.op, Reg::Rcx, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, fused.b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                if self.may_be_u48(fused.b) {
                    let b_ok = self.a.create_label();
                    self.a.jcc(Cc::E, b_ok);
                    self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.bind_label(b_ok);
                } else {
                    self.a.jcc(Cc::Ne, slow);
                }
                emit_alu32(&mut self.a, fused.op, Reg::Rcx, Reg::Rdx);
            }

            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::Rcx);
                self.a.bind_label(done);
            } else {
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.bind_label(done);
                self.store_reg_raw(fused.dst, Reg::Rax);
            }

            // Cold slow path: exact JS op followed by `BitOr(res, 0)`!
            self.a.enter_cold();
            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            match fused.op {
                Op::Add | Op::Sub => {
                    self.load_reg_raw(Reg::Rsi, fused.a);
                    self.load_reg_raw(Reg::Rdx, fused.b);
                    if self.may_be_u48(fused.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    if self.may_be_u48(fused.b) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    let helper = if fused.op == Op::Add {
                        loop_add_slow as *const () as usize
                    } else {
                        jit_helpers::jit_sub as *const () as usize
                    };
                    self.a.call_abs(helper);
                }
                Op::BitXor => {
                    self.load_reg_raw(Reg::Rdx, fused.a);
                    self.load_reg_raw(Reg::Rcx, fused.b);
                    if self.may_be_u48(fused.a) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                    }
                    if self.may_be_u48(fused.b) {
                        self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, 2); // BitXor
                    self.a.call_abs(loop_bit_op as *const () as usize);
                }
                _ => unreachable!("fused_add_bitor op"),
            }
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 1); // BitOr
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rcx, Value::from_int(0).bits());
            self.a.call_abs(loop_bit_op as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::Rax);
            }
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_instr(&mut self, pc: usize, ins: Instr) {
            match ins.op {
                Op::Move => {
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if let Some(pa) = self.is_unboxed_i32(ins.a) {
                            self.a.mov32_rr(pdst, pa);
                        } else {
                            self.load_reg_raw(Reg::Rax, ins.a);
                            self.a.mov32_rr(pdst, Reg::Rax);
                        }
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.load_reg_raw(pdst, ins.a);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadUndefined => {
                    if self.active_dead_undef(pc) && self.is_unboxed_i32(ins.dst).is_some() {
                        // Proven immediately overwritten by `LoadInt` before any read/branch!
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::UNDEFINED.bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadNull => {
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::NULL.bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::NULL.bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadBool => {
                    let bits = if ins.flags != 0 {
                        Value::TRUE.bits()
                    } else {
                        Value::FALSE.bits()
                    };
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, bits);
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, bits);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadInt => {
                    let imm = ins.get_i32();
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if imm == 0 {
                            self.a.xor32_rr(pdst, pdst);
                        } else {
                            self.a.mov_r_imm32(pdst, imm as u32);
                        }
                    } else if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_r_imm64(pdst, Value::from_int(imm).bits());
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::from_int(imm).bits());
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let cur_cidx = self.active_chunk_idx() as u32;
                    match &self.active_chunk().consts[ci] {
                        Constant::Float(f) => {
                            self.a.mov_r_imm64(Reg::Rax, Value::from_f64(*f).bits());
                        }
                        Constant::Func(fidx) => {
                            self.a
                                .mov_r_imm64(Reg::Rax, Value::from_int(*fidx as i32).bits());
                        }
                        Constant::Str(s) => {
                            if s.is_empty() {
                                self.a.mov_r_imm64(Reg::Rax, Value::from_str_id(0).bits());
                            } else if s.len() == 1 && s.as_bytes()[0] < 128 {
                                let sid = self.vm.heap.ascii_char_sids[s.as_bytes()[0] as usize];
                                self.check_share_str_id(sid);
                                self.a
                                    .mov_r_imm64(Reg::Rax, Value::from_str_id(sid).bits());
                            } else {
                                debug_assert!(
                                    self.str_const_arena_idx < self.slab_layout.n_str_const
                                );
                                let cell_off =
                                    self.str_const_cell_off(self.str_const_arena_idx);
                                self.str_const_arena_idx += 1;
                                let slow = self.a.create_label();
                                let done = self.a.create_label();
                                self.emit_load_ic_ptr(Reg::Rcx, cell_off);
                                self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                                self.a.cmp_rm64(Reg::Rdx, Reg::Rcx, 8);
                                self.a.jcc(Cc::Ne, slow);
                                self.a.mov_rm64(Reg::Rax, Reg::Rcx, 0);
                                self.a.bind_label(done);

                                self.a.enter_cold();
                                self.a.bind_label(slow);
                                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                                self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                                self.a
                                    .call_abs(loop_load_str_const_cached as *const () as usize);
                                self.a.jmp(done);
                                self.a.leave_cold();
                            }
                        }
                        Constant::BigInt(_) | Constant::RegExp(_, _) => {
                            self.emit_clear_cse_and_inline_on_slow(pc);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                            self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                            self.a
                                .call_abs(jit_helpers::jit_load_const as *const () as usize);
                            self.reload_objs_ptr();
                        }
                    }
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::LoadThis => {
                    let this_off = self.active_this_off();
                    if let Some(pdst) = self.is_pinned_boxed(ins.dst) {
                        self.a.mov_rm64(pdst, Reg::Rsp, this_off);
                    } else {
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, this_off);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::LoadSuperCtor => match ins.flags {
                    0 => {
                        // GetSuperConstructor(): live [[GetPrototypeOf]] of active ctor
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_load_super_ctor as *const () as usize);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    1 => {
                        // LoadNewTarget (`new.target`)
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, self.entry_nt_off);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    2 => {
                        let is_undef = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                        self.a.cmp32_ri(Reg::Rcx, -1);
                        self.a.jcc(Cc::E, is_undef);
                        self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(is_undef);
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    3 => {
                        // CheckThisInit (derived class constructor `this` TDZ check)
                        let uninit_slow = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, uninit_slow);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(uninit_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_this_uninit as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                        self.a.leave_cold();
                    }
                    4 => {
                        // CheckSuperNotCalled (`super()` may only be called once)
                        let twice_slow = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, twice_slow);

                        self.a.enter_cold();
                        self.a.bind_label(twice_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_super_twice as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                        self.a.leave_cold();
                    }
                    5 => {
                        // LoadEmpty: dead TDZ init if dst is proven `UnboxedI32` (never read before LoadInt)
                        if self.is_unboxed_i32(ins.dst).is_none() {
                            self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                            self.store_reg_raw(ins.dst, Reg::Rax);
                        }
                    }
                    6 => {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_const_assign as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                    }
                    7 => {
                        // CheckDerivedReturn (ECMA-262 §10.2.1: obj -> ret, undefined -> initialized this, else TypeError)
                        let bad_type = self.a.create_label();
                        let uninit_slow = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_canon(Reg::Rax, ins.a, Reg::Rcx); // ret_v
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::E, done);
                        self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, bad_type);
                        self.load_reg_canon(Reg::Rax, ins.b, Reg::Rcx); // this_v
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, uninit_slow);
                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(bad_type);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_derived_return_type as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);

                        self.a.bind_label(uninit_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(loop_throw_this_uninit as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                        self.a.leave_cold();
                    }
                    9 => {
                        let tdz_slow = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, tdz_slow);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(tdz_slow);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_throw_tdz as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.jmp(self.exc_lbl);
                        self.a.leave_cold();
                    }
                    13 => {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.setcc_zext(Cc::Ne, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    20 => {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.cmovcc(Cc::E, Reg::Rax, Reg::Rdx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                    _ => unreachable!("filtered in analyze_chunk"),
                },

                // ---- Globals & Upvalues ----
                Op::GetGlobal => {
                    let atom = ins.get_u32();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_r_imm32(Reg::Rcx, atom);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a.mov_r_imm64(Reg::Rdx, self.site_val(pc));
                    self.a
                        .call_abs(jit_helpers::jit_get_global_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::SetGlobal => {
                    let atom = ins.get_u32();
                    self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .mov_r_imm32(Reg::Rcx, u32::from(self.active_chunk().is_strict));
                    self.a.call_abs(loop_set_global as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::DefineGlobal => {
                    let atom = ins.get_u32();
                    if ins.flags == 1 {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, atom);
                        self.a
                            .call_abs(loop_define_global_hoist as *const () as usize);
                        self.reload_objs_ptr();
                    } else if ins.flags >= 2 {
                        if ins.flags == 2 || ins.flags == 3 {
                            self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx);
                        } else {
                            self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, atom);
                        self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                        self.a
                            .call_abs(jit_helpers::jit_define_global_lex as *const () as usize);
                        self.reload_objs_ptr();
                    } else {
                        self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, atom);
                        self.a
                            .call_abs(jit_helpers::jit_set_global as *const () as usize);
                        self.reload_objs_ptr();
                    }
                }
                Op::TypeofGlobal => {
                    let atom = ins.get_u32();
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .call_abs(jit_v06_helpers::jit_typeof_global as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::GetUpvalue => {
                    let uv_idx = ins.a as i32;
                    let done = self.a.create_label();
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                    self.a.cmp_m8_i(Reg::Rax, 0, 0);
                    self.a.jcc(Cc::Ne, done);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::Rdx, Reg::Rax, Reg::Rdx, 8, 0);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rdx);
                }
                Op::SetUpvalue => {
                    let uv_idx = ins.dst as i32;
                    let open_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a
                        .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                    self.a.cmp_m8_i(Reg::Rax, 0, 0);
                    self.a.jcc(Cc::E, open_lbl);
                    self.a.mov_mr64(Reg::Rax, 8, Reg::Rdx);
                    self.a.jmp(done);
                    self.a.bind_label(open_lbl);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                    self.a.bind_label(done);
                }

                // ---- Arithmetic & Bitwise ----
                Op::Add => {
                    let fmask = self.active_float_known(pc);
                    if fmask != 0 && !self.may_be_u48(ins.dst) {
                        self.emit_f64_binop_hot(pc, Op::Add, ins.dst, ins.a, ins.b, fmask);
                    } else {
                        self.emit_add(pc, ins.dst, ins.a, ins.b);
                    }
                }
                Op::Sub | Op::Mul => {
                    let fmask = self.active_float_known(pc);
                    if fmask != 0 {
                        self.emit_f64_binop_hot(pc, ins.op, ins.dst, ins.a, ins.b, fmask);
                    } else {
                        self.emit_sub_mul(pc, ins.op, ins.dst, ins.a, ins.b);
                    }
                }
                Op::Div => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.load_reg_raw(Reg::Rdx, ins.b);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        Reg::Rsi,
                        Reg::Rcx,
                        self.may_be_u48(ins.a),
                        slow,
                    );
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(ins.b),
                        slow,
                    );
                    self.a.divsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    if self.may_be_u48(ins.b) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_div as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Mod => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);
                    let const_div = self.active_rhs_const_i32(pc).filter(|&d| d > 0);

                    if let Some(ra) = pa {
                        self.a.mov32_rr(Reg::Rax, ra);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                    }
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, slow);

                    if let Some(d) = const_div {
                        if d == 1 {
                            self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        } else if (d & (d - 1)) == 0 {
                            // Power-of-2 modulo (`x % 4`, `x % 8`): 1-cycle `and32`!
                            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                            self.a.and32_ri(Reg::Rdx, d - 1);
                            self.box_int_zext(Reg::Rax, Reg::Rdx);
                        } else if d <= 1_048_575 {
                            // Exact pipelined IEEE-754 reciprocal modulo (proven exact for all
                            // `0 <= a <= i32::MAX` and `2 <= d <= 1_048_575` — zero `div32` stall!).
                            let inv_up_bits = (1.0f64 / (d as f64)).to_bits() + 1;
                            self.a.mov32_rr(Reg::R8, Reg::Rax);
                            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::R8);
                            self.a.mov_r_imm64(Reg::Rcx, inv_up_bits);
                            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                            self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
                            self.a.cvttsd2si_r32_xmm(Reg::Rdx, Xmm::Xmm0);
                            self.a.imul32_rri(Reg::Rdx, Reg::Rdx, d as u32);
                            self.a.sub32_rr(Reg::R8, Reg::Rdx);
                            self.box_int_zext(Reg::Rax, Reg::R8);
                        } else {
                            self.a.mov_r_imm32(Reg::R8, d as u32);
                            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                            self.a.div32(Reg::R8);
                            self.box_int_zext(Reg::Rax, Reg::Rdx);
                        }
                    } else {
                        if let Some(rb) = pb {
                            self.a.mov32_rr(Reg::R8, rb);
                        } else {
                            self.load_reg_raw(Reg::R8, ins.b);
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::Ne, slow);
                        }
                        self.a.test32_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::Le, slow);

                        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.div32(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::Rdx);
                    }

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.load_reg_raw(Reg::Rdx, ins.b);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    if self.may_be_u48(ins.b) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_mod as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Pow => {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_pow as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::AddIntImm => self.emit_add_int_imm(pc, ins.dst, ins.a, ins.b as i16 as i32),
                Op::Inc | Op::Dec => self.emit_inc_dec(pc, ins.op == Op::Inc, ins.dst),
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    self.emit_bit_binop(pc, ins.op, ins.dst, ins.a, ins.b);
                }
                Op::BitNot => {
                    if let Some(pdst) = self.is_unboxed_i32(ins.dst) {
                        if let Some(pa) = self.is_unboxed_i32(ins.a) {
                            self.a.mov32_rr(pdst, pa);
                            self.a.not32(pdst);
                        } else {
                            let slow = self.a.create_label();
                            let done = self.a.create_label();
                            self.load_reg_raw(Reg::Rax, ins.a);
                            self.a.mov_rr(Reg::Rcx, Reg::Rax);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::Ne, slow);
                            self.a.mov32_rr(pdst, Reg::Rax);
                            self.a.not32(pdst);
                            self.a.bind_label(done);

                            self.a.enter_cold();
                            self.a.bind_label(slow);
                            let slow_c_abi = self.a.create_label();
                            if self.may_be_u48(ins.a) {
                                let not_u48 = self.a.create_label();
                                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                                self.a.jcc(Cc::Ne, not_u48);
                                self.a.mov32_rr(pdst, Reg::Rax);
                                self.a.not32(pdst);
                                self.a.jmp(done);
                                self.a.bind_label(not_u48);
                            }
                            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                            self.a.jcc(Cc::A, slow_c_abi);
                            self.emit_f64_to_i32_checked(Reg::R8, Reg::Rax, Reg::Rcx, slow_c_abi);
                            self.a.mov32_rr(pdst, Reg::R8);
                            self.a.not32(pdst);
                            self.a.jmp(done);
                            self.a.bind_label(slow_c_abi);
                            self.emit_clear_cse_and_inline_on_slow(pc);
                            if self.may_be_u48(ins.a) {
                                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                            }
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, 6);
                            self.a.mov_rr(Reg::Rdx, Reg::Rax);
                            self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                            self.a.call_abs(loop_bit_op as *const () as usize);
                            self.reload_objs_ptr();
                            self.check_exc(Reg::Rax);
                            self.a.mov32_rr(pdst, Reg::Rax);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        }
                    } else if let Some(pa) = self.is_unboxed_i32(ins.a) {
                        self.a.mov32_rr(Reg::Rcx, pa);
                        self.a.not32(Reg::Rcx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    } else {
                        let slow = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.not32(Reg::Rcx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);

                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        let slow_c_abi = self.a.create_label();
                        if self.may_be_u48(ins.a) {
                            let not_u48 = self.a.create_label();
                            self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                            self.a.jcc(Cc::Ne, not_u48);
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                            self.a.not32(Reg::Rcx);
                            self.box_int_zext(Reg::Rax, Reg::Rcx);
                            self.a.jmp(done);
                            self.a.bind_label(not_u48);
                        }
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::A, slow_c_abi);
                        self.emit_f64_to_i32_checked(Reg::R8, Reg::Rax, Reg::Rcx, slow_c_abi);
                        self.a.not32(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::R8);
                        self.a.jmp(done);
                        self.a.bind_label(slow_c_abi);
                        self.emit_clear_cse_and_inline_on_slow(pc);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, 6);
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                        self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.call_abs(loop_bit_op as *const () as usize);
                        self.reload_objs_ptr();
                        self.check_exc(Reg::Rax);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::Neg => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    if self.active_float_known(pc) != 0 && self.is_unboxed_i32(ins.a).is_none() {
                        // Hot IEEE-754 f64 sign-bit flip (ZERO cold jumps for `-(this.amount * 0.5 + this.fee)`!)
                        let neg_nan = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ae, slow);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                        self.a.jp(neg_nan);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(neg_nan);
                        self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    } else if let Some(pa) = self.is_unboxed_i32(ins.a) {
                        self.a.mov32_rr(Reg::Rcx, pa);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    } else if !self.inline_stack.is_empty() {
                        // Dual-hot `i32` + `f64` inline negation (zero cold jumps for `-(this.amount + this.fee)`!)
                        let hot_f64 = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, hot_f64);
                        self.a.jcc(Cc::A, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.bind_label(hot_f64);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                        self.a.jp(slow);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::E, slow);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, slow);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    }
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.load_reg_raw(Reg::Rsi, ins.a);
                    let neg_int = self.a.create_label();
                    let neg_is_nan = self.a.create_label();
                    let neg_u48 = if self.may_be_u48(ins.a) {
                        Some(self.a.create_label())
                    } else {
                        None
                    };
                    let slow_c_abi = self.a.create_label();
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, neg_int);
                    self.a.jcc(Cc::A, neg_u48.unwrap_or(slow_c_abi));
                    // Raw f64: canonicalize NaN so -(NaN) never flips into a negative NaN tag!
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rsi);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                    self.a.jp(neg_is_nan);
                    self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                    self.a.mov_rr(Reg::Rax, Reg::Rsi);
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(neg_is_nan);
                    self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    self.a.jmp(done);

                    // TAG_INT edge cases: 0 -> -0.0, i32::MIN -> +2147483648.0
                    self.a.bind_label(neg_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rsi);
                    self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                    self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                    self.a.xor_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);

                    if let Some(u48_lbl) = neg_u48 {
                        self.a.bind_label(u48_lbl);
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::Ne, slow_c_abi);
                        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                        self.a.shl_ri(Reg::Rcx, 16);
                        self.a.shr_ri(Reg::Rcx, 16);
                        self.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rcx);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                        self.a.mov_r_imm64(Reg::Rcx, 0x8000_0000_0000_0000u64);
                        self.a.xor_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                    }

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    if self.may_be_u48(ins.a) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_neg_slow as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::ToNumber => {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::B, done);
                    if self.may_be_u48(ins.a) {
                        self.a.mov_r_imm64(Reg::Rcx, TAG_U48);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ae, done);
                    }
                    if ins.flags == 1 {
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                        self.a.jcc(Cc::E, done);
                    }
                    self.a.jmp(slow);
                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.mov_r_imm32(Reg::Rdx, ins.flags as u32);
                    self.a.call_abs(loop_to_number as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Not => {
                    let truthy = self.a.create_label();
                    let falsy = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.emit_truthy_branch(truthy, falsy);

                    self.a.bind_label(truthy);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(done);

                    self.a.bind_label(falsy);
                    self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Typeof => {
                    let is_obj = self.a.create_label();
                    let is_str = self.a.create_label();
                    let is_num = self.a.create_label();
                    let is_prim = self.a.create_label();
                    let is_sym = self.a.create_label();
                    let is_bigint = self.a.create_label();
                    let proxy_slow = self.a.create_label();
                    let load_tbl = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_reg_raw(Reg::Rsi, ins.a);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);

                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::E, is_obj);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::E, is_str);
                    self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
                    self.a.jcc(Cc::B, is_num);
                    self.a.jcc(Cc::E, is_prim);
                    self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                    self.a.jcc(Cc::E, is_sym);
                    self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                    self.a.jcc(Cc::E, is_bigint);
                    if self.plan.any_u48 {
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::E, is_num);
                    }
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_obj);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 4);
                    self.a.cmp32_ri(Reg::Rcx, ObjKind::Proxy as i32);
                    self.a.jcc(Cc::E, proxy_slow);
                    self.a.sub32_ri(Reg::Rcx, ObjKind::Closure as i32);
                    self.a.mov_r_imm32(Reg::Rdx, 1);
                    self.a.mov_r_imm32(Reg::Rax, 7);
                    self.a.cmp32_ri(Reg::Rcx, 2);
                    self.a.cmovcc(Cc::Be, Reg::Rdx, Reg::Rax);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_str);
                    self.a.mov_r_imm32(Reg::Rdx, 4);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_num);
                    self.a.mov_r_imm32(Reg::Rdx, 3);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_prim);
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.mov_r_imm32(Reg::Rax, 1);
                    self.a.cmp32_ri(Reg::Rsi, 1);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.mov_r_imm32(Reg::Rax, 2);
                    self.a.cmp32_ri(Reg::Rsi, 2);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.cmp32_ri(Reg::Rsi, 3);
                    self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_sym);
                    self.a.mov_r_imm32(Reg::Rdx, 5);
                    self.a.jmp(load_tbl);

                    self.a.bind_label(is_bigint);
                    self.a.mov_r_imm32(Reg::Rdx, 6);

                    self.a.bind_label(load_tbl);
                    self.a
                        .mov_rm64_sib(Reg::Rax, Reg::Rbx, Reg::Rdx, 8, VM_TYPEOF_STR_BITS_OFF);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(proxy_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_helpers::jit_typeof as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(done);
                    self.a.leave_cold();
                }

                // ---- Comparisons ----
                Op::Eq | Op::Neq => {
                    let is_neq = ins.op == Op::Neq;
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);

                    let lhs_reg = if let Some(ra) = pa {
                        ra
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rax
                    };
                    let rhs_reg = if let Some(rb) = pb {
                        rb
                    } else {
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rdx
                    };

                    self.a.cmp32_rr(lhs_reg, rhs_reg);
                    self.a
                        .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    if pa.is_none() || pb.is_none() {
                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        self.emit_clear_cse_and_inline_on_slow(pc);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }
                        if self.may_be_u48(ins.b) {
                            self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_eq_checked as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::S, self.exc_lbl);
                        if is_neq {
                            self.a.cmp32_ri(Reg::Rax, 0);
                            self.a.setcc_zext(Cc::E, Reg::Rcx);
                        } else {
                            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        }
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::StrictEq | Op::StrictNeq => {
                    let is_neq = ins.op == Op::StrictNeq;
                    if let (Some(pa), Some(pb)) =
                        (self.is_unboxed_i32(ins.a), self.is_unboxed_i32(ins.b))
                    {
                        self.a.cmp32_rr(pa, pb);
                        self.a
                            .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    } else if self.active_strict_eq_interned_str(pc) {
                        // Proven `<= 24B` interned string constant operand: every JS-visible
                        // string `<= 24B` has ONE canonical `str_id`, so `===` reduces to 1 `cmp`!
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                        self.a
                            .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    } else {
                        let eq_lbl = self.a.create_label();
                        let neq_lbl = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.emit_strict_eq_branch(eq_lbl, neq_lbl);

                        self.a.bind_label(eq_lbl);
                        self.a.mov_r_imm64(
                            Reg::Rax,
                            if is_neq {
                                Value::FALSE.bits()
                            } else {
                                Value::TRUE.bits()
                            },
                        );
                        self.a.jmp(done);

                        self.a.bind_label(neq_lbl);
                        self.a.mov_r_imm64(
                            Reg::Rax,
                            if is_neq {
                                Value::TRUE.bits()
                            } else {
                                Value::FALSE.bits()
                            },
                        );

                        self.a.bind_label(done);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
                    let (cc, helper) = match ins.op {
                        Op::Lt => (Cc::L, loop_lt_checked as *const () as usize),
                        Op::Lte => (Cc::Le, loop_lte_checked as *const () as usize),
                        Op::Gt => (Cc::G, loop_gt_checked as *const () as usize),
                        Op::Gte => (Cc::Ge, loop_gte_checked as *const () as usize),
                        _ => unreachable!(),
                    };
                    let pa = self.is_unboxed_i32(ins.a);
                    let pb = self.is_unboxed_i32(ins.b);
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    let lhs_reg = if let Some(ra) = pa {
                        ra
                    } else {
                        self.load_reg_raw(Reg::Rax, ins.a);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rax
                    };
                    let rhs_reg = if let Some(rb) = pb {
                        rb
                    } else {
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, slow);
                        Reg::Rdx
                    };

                    self.a.cmp32_rr(lhs_reg, rhs_reg);
                    self.a.setcc_zext(cc, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    if pa.is_none() || pb.is_none() {
                        self.a.enter_cold();
                        self.a.bind_label(slow);
                        self.load_reg_raw(Reg::Rsi, ins.a);
                        self.load_reg_raw(Reg::Rdx, ins.b);
                        let slow_c_abi = self.a.create_label();
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm0,
                            Reg::Rsi,
                            Reg::Rcx,
                            self.may_be_u48(ins.a),
                            slow_c_abi,
                        );
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(ins.b),
                            slow_c_abi,
                        );
                        match ins.op {
                            Op::Lt => {
                                self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                                self.a.setcc_zext(Cc::A, Reg::Rcx);
                            }
                            Op::Lte => {
                                self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                                self.a.setcc_zext(Cc::Ae, Reg::Rcx);
                            }
                            Op::Gt => {
                                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                                self.a.setcc_zext(Cc::A, Reg::Rcx);
                            }
                            Op::Gte => {
                                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                                self.a.setcc_zext(Cc::Ae, Reg::Rcx);
                            }
                            _ => unreachable!(),
                        }
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);

                        self.a.bind_label(slow_c_abi);
                        self.emit_clear_cse_and_inline_on_slow(pc);
                        if self.may_be_u48(ins.a) {
                            self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                        }
                        if self.may_be_u48(ins.b) {
                            self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                        }
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(helper);
                        self.reload_objs_ptr();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::S, self.exc_lbl);
                        self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
                Op::In if ins.flags != 0 => {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.call_abs(
                        jit_v06_helpers::jit_for_in_key_alive as *const () as usize,
                    );
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::In => {
                    debug_assert!(self.in_arena_idx < self.slab_layout.n_in);
                    let cell_off = self.in_cell_off(self.in_arena_idx);
                    self.in_arena_idx += 1;

                    let try1 = self.a.create_label();
                    let try2 = self.a.create_label();
                    let try3 = self.a.create_label();
                    let hit_box = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    // RSI = kv, RDX = ov (kept intact for `loop_in_fill_ic` slow path!)
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.emit_load_ic_ptr(Reg::R8, cell_off);

                    // Guard ov == TAG_OBJ && kind == Plain
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);

                    // Guard ic_valid_epoch.wrapping_add((total_gc_runs as u64) << 32) == cell.epoch
                    // (Minor GC skips bumping ic_valid_epoch when only strings are freed, so
                    // total_gc_runs prevents recycled str_id poisoning!)
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                    self.a.shl_ri(Reg::Rcx, 32);
                    self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.add_rr(Reg::Rcx, Reg::R10);
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 56);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm32(Reg::R10, Reg::R9, 0); // obj.shape

                    // Way 0 (MRU hot inline)
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 32);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 48);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);

                    // Way 1 (HOT inline — same 64B cache line, eliminates cross-page cold jumps
                    // on 2-shape/2-key polymorphic `in` checks in Acorn/YAML/SuperJSON!)
                    self.a.bind_label(try1);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, try2);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 36);
                    self.a.jcc(Cc::Ne, try2);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 49);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    // Way 2
                    self.a.bind_label(try2);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 16);
                    self.a.jcc(Cc::Ne, try3);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 40);
                    self.a.jcc(Cc::Ne, try3);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 50);
                    self.a.jmp(hit_box);

                    // Way 3
                    self.a.bind_label(try3);
                    self.a.cmp_rm64(Reg::Rsi, Reg::R8, 24);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 44);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 51);

                    self.a.bind_label(hit_box);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);

                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.call_abs(loop_in_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
                Op::Instanceof => {
                    debug_assert!(self.instanceof_arena_idx < self.slab_layout.n_instanceof);
                    let cell_off = self.instanceof_cell_off(self.instanceof_arena_idx);
                    self.instanceof_arena_idx += 1;

                    let ret_true = self.a.create_label();
                    let ret_false = self.a.create_label();
                    let try_ways = [
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                    ];
                    let hit_box = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    // RDX = lhs, RCX = rhs (kept intact for `loop_instanceof_fill_ic` slow path!)
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8);
                    self.emit_load_ic_ptr(Reg::R8, cell_off);

                    // Guard rhs == TAG_OBJ && rhs_oid == cell.rhs_oid && ic_valid_epoch == cell.epoch
                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov32_rr(Reg::R9, Reg::Rcx);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, slow);

                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, slow);

                    // Non-object lhs -> false (default Function.prototype[Symbol.hasInstance])
                    self.a.mov_rr(Reg::R9, Reg::Rdx);
                    self.a.shr_ri(Reg::R9, 48);
                    self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, ret_false);

                    // Guard lhs != Proxy, read lhs.shape -> R10d
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_rm32(Reg::R10, Reg::R9, 0);

                    // Fast match for well-known built-in root shape (Promise, Array, RegExp, Date, Map, Set)
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 56);
                    self.a.jcc(Cc::E, ret_true);

                    // Way 0 (MRU hot inline)
                    self.a.cmp_rm32(Reg::R10, Reg::R8, 16);
                    self.a.jcc(Cc::Ne, try_ways[0]);
                    self.a.movzx_rm8(Reg::Rax, Reg::R8, 48);
                    self.a.mov_r_imm64(Reg::R9, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::R9);

                    self.a.bind_label(done);
                    self.store_reg_raw(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(ret_true);
                    self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
                    self.a.jmp(done);

                    self.a.bind_label(ret_false);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(done);

                    // Ways 1..7 in cold section
                    for w in 1..8 {
                        self.a.bind_label(try_ways[w - 1]);
                        let next_miss = if w < 7 { try_ways[w] } else { slow };
                        self.a.cmp_rm32(Reg::R10, Reg::R8, (16 + w * 4) as i32);
                        self.a.jcc(Cc::Ne, next_miss);
                        self.a.movzx_rm8(Reg::Rax, Reg::R8, (48 + w) as i32);
                        if w < 7 {
                            self.a.jmp(hit_box);
                        }
                    }

                    self.a.bind_label(hit_box);
                    self.a.mov_r_imm64(Reg::R9, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::R9);
                    self.a.jmp(done);

                    self.a.bind_label(slow);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8);
                    self.a
                        .call_abs(loop_instanceof_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }

                // ---- Control Flow & Fused Compare-and-Jump ----
                Op::Jump => {
                    let target = ins.get_u32() as usize;
                    self.emit_jump_to(pc, target);
                }
                Op::JumpIfFalse => {
                    let target = ins.get_u32() as usize;
                    let taken = self.a.create_label();
                    let fall = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.emit_truthy_branch(fall, taken);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                    self.a.bind_label(fall);
                }
                Op::JumpIfTrue => {
                    let target = ins.get_u32() as usize;
                    let taken = self.a.create_label();
                    let fall = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.emit_truthy_branch(taken, fall);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                    self.a.bind_label(fall);
                }
                Op::JumpIfNullish | Op::JumpIfNotNullish => {
                    let target = ins.get_u32() as usize;
                    self.load_reg_raw(Reg::Rax, ins.dst);
                    self.a.and_ri(Reg::Rax, -2);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    let cc = if ins.op == Op::JumpIfNullish {
                        Cc::E
                    } else {
                        Cc::Ne
                    };
                    self.emit_jcc_to(cc, pc, target);
                }
                Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                    self.emit_cmp_jump_false(pc, ins);
                }
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    let target = ins.b as usize;
                    let is_neq = ins.op == Op::StrictNeqJumpFalse;
                    if let (Some(pa), Some(pb)) =
                        (self.is_unboxed_i32(ins.dst), self.is_unboxed_i32(ins.a))
                    {
                        self.a.cmp32_rr(pa, pb);
                        self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, pc, target);
                    } else if self.active_strict_eq_interned_str(pc) {
                        // 1-insn canonical-`str_id` equality against a `<= 24B` string constant!
                        self.load_reg_raw(Reg::Rax, ins.dst);
                        self.load_reg_raw(Reg::Rdx, ins.a);
                        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                        self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, pc, target);
                    } else if let Some(k) = self.active_rhs_const_i32(pc) {
                        // Ultra-fast constant-i32 strict equality (`f.pago === 1`, `ch === 32`!):
                        // exact bit match against `Value::from_int(k)` with cold `f64` fallback!
                        let check_f64 = self.a.create_label();
                        let taken = self.a.create_label();
                        let fall = self.a.create_label();
                        let eq_lbl = if is_neq { taken } else { fall };
                        let neq_lbl = if is_neq { fall } else { taken };
                        self.load_reg_raw(Reg::Rax, ins.dst);
                        self.a.mov_r_imm64(Reg::Rcx, Value::from_int(k).bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, eq_lbl);
                        self.a.mov_rr(Reg::R8, Reg::Rax);
                        self.a.shr_ri(Reg::R8, 48);
                        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                        self.a.jcc(Cc::B, check_f64);
                        if !is_neq {
                            self.emit_jump_to(pc, target);
                        } else {
                            self.a.jmp(fall);
                        }
                        self.a.bind_label(taken);
                        self.emit_jump_to(pc, target);
                        self.a.bind_label(fall);

                        self.a.enter_cold();
                        self.a.bind_label(check_f64);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.mov_r_imm64(Reg::Rcx, (k as f64).to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jp(neq_lbl);
                        self.a.jcc(Cc::E, eq_lbl);
                        self.a.jmp(neq_lbl);
                        self.a.leave_cold();
                    } else {
                        let taken = self.a.create_label();
                        let fall = self.a.create_label();
                        self.load_reg_raw(Reg::Rax, ins.dst);
                        self.load_reg_raw(Reg::Rdx, ins.a);
                        if is_neq {
                            self.emit_strict_eq_branch(taken, fall);
                        } else {
                            self.emit_strict_eq_branch(fall, taken);
                        }
                        self.a.bind_label(taken);
                        self.emit_jump_to(pc, target);
                        self.a.bind_label(fall);
                    }
                }

                // ---- Objects, Arrays & Inline Caches ----
                Op::NewObject => self.emit_new_object(ins.dst),
                Op::NewObjectLiteral => {
                    self.emit_new_object_literal(ins.dst, ins.a, ins.b, ins.flags);
                }
                Op::NewArray => {
                    let len = ins.b as usize;
                    if len == 0 {
                        self.emit_new_empty_array(ins.dst);
                    } else {
                        self.prepare_contiguous_range(ins.a, len);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                        self.a.mov_r_imm32(Reg::Rdx, len as u32);
                        self.a.call_abs(jit_new_array_fast as *const () as usize);
                        self.reload_objs_ptr();
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::ArrayPush => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_array_push as *const () as usize);
                }
                Op::ArraySpread => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_array_spread as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::ObjectSpread => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_object_spread_fast as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::GetProp => self.emit_get_prop(pc, ins.dst, ins.a, ins.b),
                Op::SetProp => self.emit_set_prop(pc, ins.dst, ins.a, ins.b),
                Op::DefineProp => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, self.active_chunk_idx() as u32);
                    self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                    self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                    self.a.call_abs(loop_define_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::DeleteProp => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, self.active_chunk_idx() as u32);
                    self.a.mov_r_imm32(Reg::Rcx, ins.b as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_delete_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::DefineComputedProp => {
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::R8, ins.flags as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_define_computed_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
                Op::GetElem => self.emit_get_elem(pc, ins.dst, ins.a, ins.b),
                Op::SetElem => self.emit_set_elem(pc, ins.dst, ins.a, ins.b),
                Op::DeleteElem => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .mov_r_imm32(Reg::Rcx, u32::from(self.active_chunk().is_strict));
                    self.a
                        .call_abs(jit_v06_helpers::jit_delete_elem as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::GetLength => self.emit_get_length(pc, ins.dst, ins.a),

                // ---- Closures, Calls, Construct, Return, Throw, Strings ----
                Op::CreateClosure => {
                    let target_idx = self.active_chunk().resolve_closure_chunk(ins.get_u32());
                    self.check_share_chunk(target_idx as usize);
                    let tch = &self.vm.program.chunks[target_idx as usize];
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, target_idx);
                    if tch.upvalues.is_empty() {
                        let no_proto_init = (tch.is_arrow || tch.is_method)
                            && !tch.is_generator
                            && !tch.is_async
                            && tch.fn_length == tch.param_count;
                        if no_proto_init {
                            self.a
                                .call_abs(loop_create_closure_arrow_no_uv as *const () as usize);
                        } else {
                            self.a
                                .call_abs(jit_helpers::jit_create_closure as *const () as usize);
                        }
                    } else if self.plan.has_captured_locals {
                        self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                        self.a.mov_rr(Reg::Rcx, Reg::R13);
                        self.a.mov_r_imm32(Reg::R8, self.plan.frame_regs as u32);
                        self.a
                            .call_abs(loop_create_closure_with_cells as *const () as usize);
                    } else {
                        self.a
                            .call_abs(loop_create_closure_outer_uv as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Call | Op::CallThis => {
                    // Soundness guard for `PureNative` CSE preservation: if `fn_reg` was
                    // monkey-patched (no longer the expected built-in `NativeFn`), clear live CSE
                    // slots right before calling (3 insns on hot path, 0 bytes if no CSE live!).
                    if self.inline_stack.is_empty() {
                        let exp_oid = self
                            .plan
                            .pure_native_expected_oid
                            .get(pc)
                            .copied()
                            .unwrap_or(u32::MAX);
                        let slow_mask = self.active_slow_clear_mask(pc);
                        if exp_oid != u32::MAX
                            && (slow_mask != 0 || !self.plan.pure_self_call_pcs.is_empty())
                        {
                            self.check_share_oid(exp_oid);
                            let ok = self.a.create_label();
                            self.load_reg_raw(Reg::Rax, ins.a);
                            self.a.mov_r_imm64(Reg::Rcx, TAG_OBJ | (exp_oid as u64));
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, ok);
                            self.emit_clear_cse_and_inline_on_slow(pc);
                            self.a.bind_label(ok);
                        }
                    }
                    self.emit_call(pc, ins.op == Op::CallThis, ins.dst, ins.a, ins.b, ins.flags);
                }
                Op::CallSpread => {
                    let is_method = u32::from(ins.flags != 0);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx); // callee
                    if is_method != 0 {
                        self.load_reg_canon(Reg::Rdx, ins.dst, Reg::Rcx); // recv stored in dst
                    } else {
                        self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    }
                    self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8); // args_arr
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::R8, is_method);
                    self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
                    let can_site_unwind = self.inline_stack.is_empty()
                        && !self.chunk.is_derived_ctor
                        && !self
                            .plan
                            .virtual_match_or_sroa_live_pcs
                            .get(pc)
                            .copied()
                            .unwrap_or(false);
                    if can_site_unwind {
                        self.a.call_abs(
                            jit_v06_helpers::jit_call_spread_unwindable as *const () as usize,
                        );
                        self.reload_objs_ptr();
                        let not_gc = self.a.create_label();
                        self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, not_gc);
                        self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                        self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                        let gc_lbl = *self
                            .gc_call_unwind_lbl
                            .get_or_insert_with(|| self.a.create_label());
                        self.a.jmp(gc_lbl);
                        self.a.bind_label(not_gc);
                    } else {
                        self.a
                            .call_abs(jit_v06_helpers::jit_call_spread as *const () as usize);
                        self.reload_objs_ptr();
                    }
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Construct => self.emit_construct(pc, ins.dst, ins.a, ins.b, ins.flags),
                Op::ConstructSpread => {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    if ins.flags == 1 {
                        debug_assert!(self.super_arena_idx < self.slab_layout.n_super);
                        let cell_off = self.super_cell_off(self.super_arena_idx);
                        self.super_arena_idx += 1;
                        self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx); // callee (super ctor)
                        self.load_reg_canon(Reg::Rcx, ins.b, Reg::R8); // args_arr
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.emit_load_ic_ptr(Reg::Rsi, cell_off);
                        self.a.mov_rm64(Reg::R8, Reg::Rsp, self.entry_nt_off);
                        self.a
                            .call_abs(loop_super_call_spread as *const () as usize);
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                        self.a
                            .call_abs(jit_v06_helpers::jit_construct_spread as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::Return => {
                    self.load_reg_canon(Reg::Rax, ins.a, Reg::Rcx);
                    let ret_lbl = self.active_return_lbl();
                    self.a.jmp(ret_lbl);
                }
                Op::ReturnUndefined => {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    let ret_lbl = self.active_return_lbl();
                    self.a.jmp(ret_lbl);
                }
                Op::CloseUpvalues => {
                    if self.plan.has_captured_locals {
                        let from = ins.a as usize;
                        for r in from..self.plan.frame_regs {
                            if !self.is_captured(r as u16) {
                                continue;
                            }
                            let skip = self.a.create_label();
                            let cdisp = self.cells_off + (r as i32) * 4;
                            self.a.mov_rm32(Reg::Rax, Reg::Rsp, cdisp);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, skip);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                            self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rdx);
                            self.a.mov_mi32(Reg::Rsp, cdisp, -1);
                            self.a.bind_label(skip);
                        }
                    }
                }
                Op::PushHandler => {
                    let err_reg = ins.dst as u32;
                    let (catch_opt, finally_opt) = self.chunk.handler_targets(ins);
                    let skip = self.a.create_label();
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                    self.a.cmp_ri(Reg::Rcx, MAX_HANDLERS as i32);
                    self.a.jcc(Cc::Ae, skip);
                    // 32-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32),
                    // [+20]=catch_pc(u32), [+24]=saved_fsp(u32), [+28]=finally_pc(u32)
                    self.a.shl_ri(Reg::Rcx, 5);
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                    self.a.add_rr(Reg::Rdx, Reg::Rcx);
                    if let Some(catch_pc) = catch_opt {
                        let catch_lbl = self.pc_labels[catch_pc as usize];
                        self.a.lea_rip_label(Reg::Rax, catch_lbl);
                        self.a.mov_mr64(Reg::Rdx, 0, Reg::Rax);
                        self.a.mov_mi32(Reg::Rdx, 20, catch_pc as i32);
                    } else {
                        self.a.mov_mi64_sext(Reg::Rdx, 0, 0);
                        self.a.mov_mi32(Reg::Rdx, 20, -1);
                    }
                    if let Some(finally_pc) = finally_opt {
                        let finally_lbl = self.pc_labels[finally_pc as usize];
                        self.a.lea_rip_label(Reg::Rax, finally_lbl);
                        self.a.mov_mr64(Reg::Rdx, 8, Reg::Rax);
                        self.a.mov_mi32(Reg::Rdx, 28, finally_pc as i32);
                    } else {
                        self.a.mov_mi64_sext(Reg::Rdx, 8, 0);
                        self.a.mov_mi32(Reg::Rdx, 28, -1);
                    }
                    self.a.mov_mi32(Reg::Rdx, 16, err_reg as i32);
                    if self.plan.has_finally {
                        self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
                        self.a.mov_mr32(Reg::Rdx, 24, Reg::R8);
                        if let Some(finally_pc) = finally_opt {
                            let skip_f = self.a.create_label();
                            self.a.cmp_ri(Reg::R8, MAX_HANDLERS as i32);
                            self.a.jcc(Cc::Ae, skip_f);
                            self.a.mov_rr(Reg::R9, Reg::R8);
                            self.a.shl_ri(Reg::R9, 5);
                            self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                            self.a.add_rr(Reg::R10, Reg::R9);
                            self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                            self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                            self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                            self.a.mov_mi32(Reg::R10, 16, finally_pc as i32);
                            self.a.add_ri(Reg::R8, 1);
                            self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R8);
                            self.a.bind_label(skip_f);
                        }
                    } else {
                        self.a.mov_mi32(Reg::Rdx, 24, 0);
                    }
                    self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, 1);
                    self.a.bind_label(skip);
                }
                Op::PopHandler => {
                    let skip = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                    self.a.jcc(Cc::Be, skip);
                    self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, -1);
                    self.a.bind_label(skip);
                }
                Op::EndFinally => {
                    if ins.flags != 0 {
                        let skip = self.a.create_label();
                        self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                        self.a.jcc(Cc::Be, skip);
                        self.a.add_m64_i(Reg::Rsp, FINALLY_SP_OFF, -1);
                        self.a.bind_label(skip);
                    } else {
                        let check_ret = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, FINALLY_SP_OFF);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, done);
                        self.a.sub_ri(Reg::Rdx, 1);
                        self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::Rdx);
                        self.a.shl_ri(Reg::Rdx, 5);
                        self.a.lea(Reg::R8, Reg::Rsp, self.finally_stack_off);
                        self.a.add_rr(Reg::R8, Reg::Rdx);

                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_rm64(Reg::Rax, Reg::R8, 0);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, check_ret);
                        self.a.mov_mr64(Reg::Rbx, 16, Reg::Rax);
                        self.a.jmp(self.exc_lbl);

                        self.a.bind_label(check_ret);
                        self.a.mov_rm64(Reg::Rax, Reg::R8, 8);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::E, done);
                        self.a.jmp(self.return_unwind_lbl);

                        self.a.bind_label(done);
                    }
                }
                Op::ForInKeys => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_for_in_keys as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::IterInit => {
                    if ins.flags == 0 {
                        if let Some(slot) = self.active_stack_iter_slot(pc) {
                            let it_off = self.iters_off + (slot as i32) * 16;
                            let try_set_or_gen = self.a.create_label();
                            let try_gen = self.a.create_label();
                            let slow_init = self.a.create_label();
                            let done = self.a.create_label();
                            self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);

                            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, slow_init);

                            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                            self.a.shl_ri(Reg::Rdx, 6);
                            self.a.add_rr(Reg::Rdx, Reg::R12);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
                            self.a.jcc(Cc::Ne, try_set_or_gen);
                            self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
                            self.a.jcc(Cc::Ne, slow_init);
                            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 0);
                            self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
                            self.a.jcc(Cc::Ne, slow_init);

                            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                            self.a.jcc(Cc::Ne, slow_init);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a
                                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                            self.a.jcc(Cc::Ne, slow_init);

                            // Zero-alloc dense array stack iterator!
                            self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off + 8, 0);
                            self.store_reg_raw(ins.dst, Reg::Rsi);

                            self.a.bind_label(done);

                            self.a.enter_cold();
                            // Clean `ObjKind::Set` & 1-deep `ObjKind::Generator` zero-alloc stack iterators!
                            self.a.bind_label(try_set_or_gen);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Set as u8);
                            self.a.jcc(Cc::Ne, try_gen);
                            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a
                                .call_abs(loop_set_iter_init_check as *const () as usize);
                            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                            self.a.test32_rr(Reg::Rax, Reg::Rax);
                            self.a.jcc(Cc::E, slow_init);
                            self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi);
                            self.a.mov_r_imm64(Reg::Rcx, STACK_ITER_TAG_SET);
                            self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rcx);
                            self.store_reg_raw(ins.dst, Reg::Rsi);
                            self.a.jmp(done);

                            self.a.bind_label(try_gen);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Generator as u8);
                            self.a.jcc(Cc::Ne, slow_init);
                            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a
                                .call_abs(loop_gen_iter_init_check as *const () as usize);
                            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                            self.a.test32_rr(Reg::Rax, Reg::Rax);
                            self.a.jcc(Cc::E, slow_init);
                            self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi);
                            self.a.mov_r_imm64(Reg::Rcx, STACK_ITER_TAG_GEN);
                            self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rcx);
                            self.store_reg_raw(ins.dst, Reg::Rsi);
                            self.a.jmp(done);

                            self.a.bind_label(slow_init);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.call_abs(loop_iter_init as *const () as usize);
                            self.reload_objs_ptr();
                            self.check_exc(Reg::Rax);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        } else {
                            self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.call_abs(loop_iter_init as *const () as usize);
                            self.reload_objs_ptr();
                            self.check_exc(Reg::Rax);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                        }
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.call_abs(loop_iter_init as *const () as usize);
                        self.reload_objs_ptr();
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::IterNext => {
                    if ins.flags == 0 {
                        if let Some(slot) = self.active_stack_iter_slot(pc) {
                            let it_off = self.iters_off + (slot as i32) * 16;
                            let exhausted = self.a.create_label();
                            let set_or_gen_next = self.a.create_label();
                            let gen_next = self.a.create_label();
                            let materialize_slow = self.a.create_label();
                            let materialize_set_slow = self.a.create_label();
                            let slow_next = self.a.create_label();
                            let call_slow_next = self.a.create_label();
                            let done = self.a.create_label();

                            self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                            self.a.test_rr(Reg::R8, Reg::R8);
                            self.a.jcc(Cc::E, slow_next);

                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                            self.a.shr_ri(Reg::Rcx, 62);
                            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                            self.a.jcc(Cc::Ne, set_or_gen_next);

                            // Tag 0: Dense Array fast path
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a
                                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                            self.a.jcc(Cc::Ne, materialize_slow);
                            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                            self.a.jcc(Cc::Ne, materialize_slow);

                            self.a.mov32_rr(Reg::Rcx, Reg::R8);
                            self.a.shl_ri(Reg::Rcx, 6);
                            self.a.mov_rm32_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 8);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::R9, Reg::Rcx);
                            self.a.cmp_rm64(Reg::Rdx, Reg::R9, 8);
                            self.a.jcc(Cc::Ae, exhausted);

                            self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                            self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 0);
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, materialize_slow);

                            self.a.add_ri(Reg::Rdx, 1);
                            self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rdx);
                            self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.store_reg_raw(ins.dst, Reg::Rax);

                            self.a.bind_label(done);

                            self.a.enter_cold();
                            // Tag 1 (`Set`) & Tag 2 (`Generator`) zero-alloc stack steppers!
                            self.a.bind_label(set_or_gen_next);
                            self.a.cmp32_ri(Reg::Rcx, 1);
                            self.a.jcc(Cc::Ne, gen_next);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rr(Reg::Rsi, Reg::R8);
                            self.a.lea(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
                            self.a
                                .call_abs(loop_set_iter_next_fast as *const () as usize);
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, materialize_set_slow);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            let set_not_done = self.a.create_label();
                            self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                            self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                            self.a.jcc(Cc::Ne, set_not_done);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.bind_label(set_not_done);
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                            self.a.jmp(done);

                            self.a.bind_label(gen_next);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rr(Reg::Rsi, Reg::R8);
                            self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            self.a
                                .call_abs(loop_gen_iter_next_fast as *const () as usize);
                            self.reload_objs_ptr();
                            let gen_fallback = self.a.create_label();
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::E, gen_fallback);
                            self.check_exc(Reg::Rax);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            let gen_not_done = self.a.create_label();
                            self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                            self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                            self.a.jcc(Cc::Ne, gen_not_done);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.bind_label(gen_not_done);
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                            self.a.jmp(done);

                            self.a.bind_label(gen_fallback);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.jmp(slow_next);

                            self.a.bind_label(exhausted);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                            self.store_reg_raw(ins.dst, Reg::Rax);
                            self.a.jmp(done);

                            self.a.bind_label(materialize_set_slow);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a
                                .call_abs(loop_materialize_set_iter as *const () as usize);
                            self.reload_objs_ptr();
                            self.store_reg_raw(ins.a, Reg::Rax);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_rr(Reg::Rsi, Reg::Rax);
                            self.a.jmp(call_slow_next);

                            self.a.bind_label(materialize_slow);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a
                                .call_abs(jit_materialize_array_iter as *const () as usize);
                            self.reload_objs_ptr();
                            self.store_reg_raw(ins.a, Reg::Rax);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_rr(Reg::Rsi, Reg::Rax);
                            self.a.jmp(call_slow_next);

                            self.a.bind_label(slow_next);
                            self.load_reg_raw(Reg::Rsi, ins.a);
                            if self.may_be_u48(ins.a) {
                                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                            }

                            self.a.bind_label(call_slow_next);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            self.a.call_abs(loop_iter_next as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.check_exc(Reg::Rax);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        } else {
                            self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            self.a.call_abs(loop_iter_next as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.check_exc(Reg::Rax);
                            self.store_reg_raw(ins.dst, Reg::Rax);
                        }
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.a.call_abs(loop_iter_next as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                        self.store_reg_raw(ins.dst, Reg::Rax);
                    }
                }
                Op::IterClose => {
                    if (ins.flags & 2) == 0 {
                        if let Some(slot) = self.active_stack_iter_slot(pc) {
                            let it_off = self.iters_off + (slot as i32) * 16;
                            let already_done = self.a.create_label();
                            let gen_close = self.a.create_label();
                            let materialize_close = self.a.create_label();
                            let materialize_set_close = self.a.create_label();
                            let slow_close = self.a.create_label();
                            let call_slow_close = self.a.create_label();
                            let done = self.a.create_label();

                            self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                            self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                            self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                            self.a.jcc(Cc::E, already_done);

                            self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                            self.a.test_rr(Reg::R8, Reg::R8);
                            self.a.jcc(Cc::E, slow_close);

                            // Generator (`tag == 2`) ALWAYS invokes `.return()` when closed early!
                            self.a.mov_rm64(Reg::R9, Reg::Rsp, it_off + 8);
                            self.a.shr_ri(Reg::R9, 62);
                            self.a.cmp32_ri(Reg::R9, 2);
                            self.a.jcc(Cc::E, gen_close);

                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a
                                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                            self.a.jcc(Cc::Ne, materialize_close);

                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                            self.store_reg_raw(ins.b, Reg::Rdx);

                            self.a.bind_label(done);

                            self.a.enter_cold();
                            self.a.bind_label(gen_close);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.jmp(slow_close);

                            self.a.bind_label(materialize_close);
                            self.a.cmp32_ri(Reg::R9, 1);
                            self.a.jcc(Cc::E, materialize_set_close);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rr(Reg::Rsi, Reg::R8);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a
                                .call_abs(jit_materialize_array_iter as *const () as usize);
                            let after_mat_close = self.a.create_label();
                            self.a.jmp(after_mat_close);

                            self.a.bind_label(materialize_set_close);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_rr(Reg::Rsi, Reg::R8);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                            self.a
                                .call_abs(loop_materialize_set_iter as *const () as usize);

                            self.a.bind_label(after_mat_close);
                            self.reload_objs_ptr();
                            self.store_reg_raw(ins.a, Reg::Rax);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.mov_rr(Reg::Rsi, Reg::Rax);
                            self.load_reg_raw(Reg::Rdx, ins.b);
                            if self.may_be_u48(ins.b) {
                                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                            }
                            self.a.jmp(call_slow_close);

                            self.a.bind_label(slow_close);
                            self.load_reg_raw(Reg::Rsi, ins.a);
                            if self.may_be_u48(ins.a) {
                                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                            }

                            self.a.bind_label(call_slow_close);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                            self.a.call_abs(loop_iter_close as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.check_exc(Reg::Rax);
                            self.a.jmp(done);

                            self.a.bind_label(already_done);
                            self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        } else {
                            self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                            self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                            self.a.call_abs(loop_iter_close as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                            self.store_reg_raw(ins.b, Reg::Rdx);
                            self.check_exc(Reg::Rax);
                        }
                    } else {
                        self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                        self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                        self.a.call_abs(loop_iter_close as *const () as usize);
                        self.reload_objs_ptr();
                        self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                        self.store_reg_raw(ins.b, Reg::Rdx);
                        self.check_exc(Reg::Rax);
                    }
                }
                Op::Throw => {
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(jit_v06_helpers::jit_throw as *const () as usize);
                    self.a.jmp(self.exc_lbl);
                }
                Op::RequireObjectCoercible => {
                    let throw_lbl = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, ins.a);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.and_ri(Reg::Rcx, -2);
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                    self.a.jcc(Cc::E, throw_lbl);

                    self.a.enter_cold();
                    self.a.bind_label(throw_lbl);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.call_abs(
                        jit_v06_helpers::jit_require_object_coercible as *const () as usize,
                    );
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                Op::ConcatStr => {
                    let count = ins.b as usize;
                    if count > 0 {
                        self.prepare_contiguous_range(ins.a, count);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                    self.a.mov_r_imm32(Reg::Rdx, count as u32);
                    self.a.call_abs(loop_concat_str as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }

                Op::CreateClass => {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon(Reg::Rsi, ins.a, Reg::Rcx);
                    let has_super = if ins.b != 0xFFFF {
                        self.load_reg_canon(Reg::Rdx, ins.b, Reg::Rcx);
                        1u32
                    } else {
                        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                        0u32
                    };
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, has_super);
                    self.a
                        .call_abs(jit_v06_helpers::jit_create_class as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(ins.dst, Reg::Rax);
                }
                Op::DefineMethod => {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.load_reg_canon(Reg::Rsi, ins.dst, Reg::Rcx);
                    self.load_reg_canon(Reg::Rdx, ins.a, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                    self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_define_method as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }

                // Rejected in `analyze_chunk`
                Op::Yield
                | Op::YieldStar
                | Op::Await
                | Op::WrapPromise
                | Op::DynamicImport
                | Op::LoadImportMeta
                | Op::LoadSuperProto
                | Op::LoadArguments => {
                    unreachable!("ineligible op {:?} reached loop_compiler emitter", ins.op);
                }
            }
        }

        // ---- Register-Pinned & TAG_U48 Arithmetic Fast Paths ----

        fn emit_add(&mut self, pc: usize, dst: u16, a: u16, b: u16) {
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);
            let a_is_f64 = self.a.create_label();
            let b_is_f64 = self.a.create_label();
            let slow = self.a.create_label();
            let check_pos_ovf = self.a.create_label();
            let done = self.a.create_label();

            // Load/check `a` -> `RAX` (or directly use `pa`), `b` -> `RDX` (or directly use `pb`)
            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }

            if let Some(rb) = pb {
                self.a.add32_rr(Reg::Rcx, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::B, b_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.add32_rr(Reg::Rcx, Reg::Rdx);
            }
            self.a.jcc(Cc::O, if can_u48 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            // For non-unboxed loop accumulators (`totalPago += f.valor`, `gross += ev.amount`) keep
            // BOTH `f64 + f64` AND mixed `f64 + i32` right in the HOT cache line (0 extra cost on int+int!).
            let hot_f64_acc = pa.is_none() && pb.is_none() && (dst == a || !self.inline_stack.is_empty());
            let hot_b_f64 = hot_f64_acc && !self.inline_stack.is_empty();
            let a_f64_b_other = self.a.create_label();
            let after_store = self.a.create_label();
            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);
            if hot_f64_acc {
                let b_int_hot = self.a.create_label();
                let do_hot_addsd = self.a.create_label();
                self.a.jmp(after_store);
                self.a.bind_label(a_is_f64);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::E, b_int_hot);
                self.a.jcc(Cc::A, a_f64_b_other);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_addsd);
                self.a.bind_label(b_int_hot);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                if hot_b_f64 {
                    self.a.jmp(do_hot_addsd);
                    self.a.bind_label(b_is_f64);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                }
                self.a.bind_label(do_hot_addsd);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.store_reg_raw(dst, Reg::Rax);
                self.a.bind_label(after_store);
            }

            // ---- Cold path: direct zero-reload f64 SSE2, TAG_U48, & C-ABI ----
            self.a.enter_cold();

            let slow_c_abi = self.a.create_label();
            if pa.is_none() {
                if hot_f64_acc {
                    // `Xmm0` already has `a: f64`, `Rdx` has `b`, `Rcx` has `b_hi > TAG_INT_HI`!
                    self.a.bind_label(a_f64_b_other);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(b),
                        slow_c_abi,
                    );
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                    self.a.jmp(done);
                } else {
                    // `RAX` is ALREADY proven raw `f64` (zero reload, straight-line f64 + f64!)
                    self.a.bind_label(a_is_f64);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    if let Some(rb) = pb {
                        self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
                    } else {
                        self.load_reg_raw(Reg::Rdx, b);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ae, a_f64_b_other);
                        self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                    }
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                    self.a.jmp(done);
                    if pb.is_none() {
                        self.a.bind_label(a_f64_b_other);
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(b),
                            slow_c_abi,
                        );
                        self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(done);
                    }
                }
            }
            if pb.is_none() && !hot_b_f64 {
                // `RCX` is ALREADY `a: i32` and `RDX` is ALREADY raw `f64`!
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }

            if can_u48 {
                // Positive `i32 + i32` overflow (`a32 >= 0 && b32 >= 0`) -> exact `TAG_U48`!
                self.a.bind_label(check_pos_ovf);
                if let Some(ra) = pa {
                    self.a.mov32_rr(Reg::Rcx, ra);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                if let Some(rb) = pb {
                    self.a.mov32_rr(Reg::R8, rb);
                } else {
                    self.a.mov32_rr(Reg::R8, Reg::Rdx);
                }
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, slow);
                self.a.test32_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::S, slow);
                self.a.add_rr(Reg::Rcx, Reg::R8); // u64 sum in 2^31 .. 2^32 - 2
                self.a.mov_r_imm64(Reg::Rax, TAG_U48);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            // Reload raw `a` -> RAX, `b` -> RDX cleanly (handles any early branch or unboxed reg)
            self.load_reg_raw(Reg::Rax, a);
            self.load_reg_raw(Reg::Rdx, b);

            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
            if can_u48 {
                let try_b_u48 = self.a.create_label();
                let try_both_u48 = self.a.create_label();

                // Fast `TAG_U48 + non-neg TAG_INT` (and `TAG_U48 + TAG_U48`):
                // `RAX = 0xFFFF_0000_0000_0000 + x`, `add rax, y` checks 48-bit overflow via CF!
                self.a.mov_rr(Reg::R8, Reg::Rax);
                self.a.shr_ri(Reg::R8, 48);
                self.a.mov_rr(Reg::R9, Reg::Rdx);
                self.a.shr_ri(Reg::R9, 48);

                self.a.cmp32_ri(Reg::R8, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_b_u48);

                self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_both_u48);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, try_sse2);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload); // CF=1 => exceeded 2^48-1!
                self.a.jmp(done);

                self.a.bind_label(try_both_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shl_ri(Reg::Rcx, 16);
                self.a.shr_ri(Reg::Rcx, 16);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);

                // Symmetric: `non-neg TAG_INT + TAG_U48`
                self.a.bind_label(try_b_u48);
                self.a.cmp32_ri(Reg::R9, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, try_sse2);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.mov_rr(Reg::Rax, Reg::Rdx);
                self.a.jmp(done);

                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, a);
                self.load_reg_raw(Reg::Rdx, b);
            }

            // Inline hardware SSE2 f64 addition (zero C-ABI call for signed i32 overflows & TAG_U48!)
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            // Zero-alloc, CSE-preserving identity fast path for `"" + str` and `str + ""`
            // (`str_id == 0` is the interned empty string; eliminates 42k+ `loop_add_slow` calls
            // and CSE wipes in lexer loops like `word += input.slice(...)`!).
            let slow_real_c_abi = self.a.create_label();
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow_real_c_abi);
            self.a.mov_rr(Reg::Rcx, Reg::Rdx);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow_real_c_abi);
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::E, done); // `str + ""` -> `Rax` already holds `a`!
            let lhs_non_empty = self.a.create_label();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, lhs_non_empty);
            self.a.mov_rr(Reg::Rax, Reg::Rdx); // `"" + str` -> `b`!
            self.a.jmp(done);
            self.a.bind_label(lhs_non_empty);
            self.a.bind_label(slow_real_c_abi);

            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.call_abs(loop_add_slow as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_sub_mul(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16) {
            let a_is_f64 = self.a.create_label();
            let b_is_f64 = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            let rhs_i32 = if let Some(rb) = pb {
                rb
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::B, b_is_f64);
                self.a.jcc(Cc::A, slow);
                Reg::Rdx
            };

            match op {
                Op::Sub => {
                    self.a.sub32_rr(Reg::Rcx, rhs_i32);
                    self.a.jcc(Cc::O, slow);
                }
                Op::Mul => {
                    self.a.imul32_rr(Reg::Rcx, rhs_i32);
                    self.a.jcc(Cc::O, slow);
                    // Preserve -0.0 when 0 * negative or negative * 0!
                    let non_zero = self.a.create_label();
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ne, non_zero);
                    if let Some(ra) = pa {
                        self.a.mov32_rr(Reg::R8, ra);
                    } else {
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                    }
                    self.a.or32_rr(Reg::R8, rhs_i32);
                    self.a.test32_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::S, slow);
                    self.a.bind_label(non_zero);
                }
                _ => unreachable!(),
            }
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            let hot_f64_sub = pa.is_none() && pb.is_none() && !self.inline_stack.is_empty();
            let a_f64_b_other = self.a.create_label();
            let after_store = self.a.create_label();

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);
            if hot_f64_sub {
                let b_int_hot = self.a.create_label();
                let do_hot_submul = self.a.create_label();
                self.a.jmp(after_store);
                self.a.bind_label(a_is_f64);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::E, b_int_hot);
                self.a.jcc(Cc::A, a_f64_b_other);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_submul);
                self.a.bind_label(b_int_hot);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_hot_submul);
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.bind_label(do_hot_submul);
                match op {
                    Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                    Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                    _ => unreachable!(),
                }
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.store_reg_raw(dst, Reg::Rax);
                self.a.bind_label(after_store);
            }

            self.a.enter_cold();
            let slow_c_abi = self.a.create_label();
            let do_sse2_op = self.a.create_label();

            if pa.is_none() {
                if hot_f64_sub {
                    self.a.bind_label(a_f64_b_other);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm1,
                        Reg::Rdx,
                        Reg::Rcx,
                        self.may_be_u48(b),
                        slow_c_abi,
                    );
                    self.a.jmp(do_sse2_op);
                } else {
                    self.a.bind_label(a_is_f64);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    if let Some(rb) = pb {
                        self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
                    } else {
                        self.load_reg_raw(Reg::Rdx, b);
                        self.emit_unbox_num_to_xmm(
                            Xmm::Xmm1,
                            Reg::Rdx,
                            Reg::Rcx,
                            self.may_be_u48(b),
                            slow_c_abi,
                        );
                    }
                    self.a.jmp(do_sse2_op);
                }
            }
            if pb.is_none() && !hot_f64_sub {
                self.a.bind_label(b_is_f64);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                self.a.jmp(do_sse2_op);
            }

            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, a);
            self.load_reg_raw(Reg::Rdx, b);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rsi,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );

            self.a.bind_label(do_sse2_op);
            match op {
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let helper = match op {
                Op::Sub => jit_helpers::jit_sub as *const () as usize,
                Op::Mul => jit_helpers::jit_mul as *const () as usize,
                _ => unreachable!(),
            };
            self.a.call_abs(helper);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Hot inline SSE2 `f64` fast path for `Add`/`Sub`/`Mul` when Pass 1 proved at least one
        /// operand is floating-point (`x * 0.25`, `fsum += v`, `amountCents * 0.5`). Eliminates
        /// wasted `i32` tag-miss cold round-trips while keeping 100% JS soundness (strings,
        /// objects, BigInts, NaN canonicalization, `-0.0`, `TAG_INT`, `TAG_U48`)!
        fn emit_f64_binop_hot(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16, fmask: u8) {
            let slow = self.a.create_label();
            let done = self.a.create_label();
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);

            // Load lhs -> Xmm0
            if let Some(ra) = pa {
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                if (fmask & 1) != 0 {
                    // Expect `f64` straight-line!
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                } else {
                    // Expect `f64` OR `TAG_INT` (e.g. `amountCents * 0.5` or `f64In[i] * 0.25`)
                    let a_is_int = self.a.create_label();
                    let a_ready = self.a.create_label();
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, a_is_int);
                    self.a.jcc(Cc::A, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a.jmp(a_ready);
                    self.a.bind_label(a_is_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rax);
                    self.a.bind_label(a_ready);
                }
            }

            // Load rhs -> Xmm1
            if let Some(rb) = pb {
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, rb);
            } else {
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                if (fmask & 2) != 0 {
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                } else {
                    let b_is_int = self.a.create_label();
                    let b_ready = self.a.create_label();
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::E, b_is_int);
                    self.a.jcc(Cc::A, slow);
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rdx);
                    self.a.jmp(b_ready);
                    self.a.bind_label(b_is_int);
                    self.a.cvtsi2sd_xmm_r32(Xmm::Xmm1, Reg::Rdx);
                    self.a.bind_label(b_ready);
                }
            }

            match op {
                Op::Add => self.a.addsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            // Fast NaN check: `ucomisd xmm0, xmm0; jp slow_nan` (predicted never-taken!)
            let slow_nan = self.a.create_label();
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            self.a.jp(slow_nan);
            self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow_nan);
            self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
            self.a.jmp(done);

            let slow_c_abi = self.a.create_label();
            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rsi, a);
            self.load_reg_raw(Reg::Rdx, b);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rsi,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm1,
                Reg::Rdx,
                Reg::Rcx,
                self.may_be_u48(b),
                slow_c_abi,
            );
            match op {
                Op::Add => self.a.addsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Sub => self.a.subsd(Xmm::Xmm0, Xmm::Xmm1),
                Op::Mul => self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1),
                _ => unreachable!(),
            }
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            let helper = match op {
                Op::Add => loop_add_slow as *const () as usize,
                Op::Sub => jit_helpers::jit_sub as *const () as usize,
                Op::Mul => jit_helpers::jit_mul as *const () as usize,
                _ => unreachable!(),
            };
            self.a.call_abs(helper);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_add_int_imm(&mut self, pc: usize, dst: u16, a: u16, imm: i32) {
            // Fast Case 0: Proven non-overflowing `UnboxedI32` induction var (`i += 2`) -> 1 instruction!
            if let (Some(pdst), Some(pa)) = (self.is_unboxed_i32(dst), self.is_unboxed_i32(a)) {
                if pdst != pa {
                    self.a.mov32_rr(pdst, pa);
                }
                self.a.add32_ri(pdst, imm);
                return;
            }
            let can_u48 = self.may_be_u48(dst);
            let pa = self.is_unboxed_i32(a);
            let a_is_f64 = self.a.create_label();
            let slow = self.a.create_label();
            let check_pos_ovf = self.a.create_label();
            let done = self.a.create_label();

            if let Some(ra) = pa {
                self.a.mov32_rr(Reg::Rcx, ra);
            } else {
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, a_is_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            }
            self.a.add32_ri(Reg::Rcx, imm);
            self.a.jcc(Cc::O, if can_u48 && imm > 0 { check_pos_ovf } else { slow });
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            if pa.is_none() {
                self.a.bind_label(a_is_f64);
                self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                self.a.mov_r_imm64(Reg::Rcx, (imm as f64).to_bits());
                self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }
            if can_u48 && imm > 0 {
                self.a.bind_label(check_pos_ovf);
                if let Some(ra) = pa {
                    self.a.mov32_rr(Reg::Rcx, ra);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, slow);
                self.a.add_ri(Reg::Rcx, imm);
                self.a.mov_r_imm64(Reg::Rax, TAG_U48);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            self.load_reg_raw(Reg::Rax, a);
            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
            let slow_c_abi = self.a.create_label();
            if can_u48 && imm >= 0 {
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.add_ri(Reg::Rax, imm);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);
                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, a);
            }
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(a),
                slow_c_abi,
            );
            self.a.mov_r_imm64(Reg::Rcx, (imm as f64).to_bits());
            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
            self.a.call_abs(loop_add_slow as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_inc_dec(&mut self, pc: usize, is_inc: bool, dst: u16) {
            // Fast Case 1: Proven non-overflowing `UnboxedI32` counter (`i++` / `i--`) -> 1 instruction!
            if let Some(pdst) = self.is_unboxed_i32(dst) {
                if is_inc {
                    self.a.add32_ri(pdst, 1);
                } else {
                    self.a.sub32_ri(pdst, 1);
                }
                return;
            }

            // Fast Case 2: Pinned `Boxed` register -> zero memory traffic, in-place `add preg, 1`!
            let can_u48 = is_inc && self.may_be_u48(dst);
            if let Some(pdst) = self.is_pinned_boxed(dst) {
                if is_inc {
                    let slow_tag = self.a.create_label();
                    let slow_edge = self.a.create_label();
                    let slow_c_abi = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rr(Reg::Rcx, pdst);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow_tag);
                    // Unsigned `< 0x7FFF_FFFF` simultaneously guarantees `0 <= i <= i32::MAX - 1`!
                    self.a.cmp32_ri(pdst, i32::MAX);
                    self.a.jcc(Cc::Ae, slow_edge);
                    self.a.add_ri(pdst, 1); // 1 instruction in-place, ZERO re-boxing!

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    // Handle negative i32 (`add32 + rebox`) AND `i32::MAX -> TAG_U48 / f64(2147483648.0)`!
                    self.a.bind_label(slow_edge);
                    let is_neg_i32 = self.a.create_label();
                    self.a.cmp32_ri(pdst, i32::MAX);
                    self.a.jcc(Cc::Ne, is_neg_i32);
                    if can_u48 {
                        self.a
                            .mov_r_imm64(pdst, TAG_U48 | 0x0000_0000_8000_0000u64);
                    } else {
                        self.a.mov_r_imm64(pdst, 2147483648.0f64.to_bits());
                    }
                    self.a.jmp(done);
                    self.a.bind_label(is_neg_i32);
                    self.a.mov32_rr(Reg::Rcx, pdst);
                    self.a.add32_ri(Reg::Rcx, 1);
                    self.box_int_zext(pdst, Reg::Rcx);
                    self.a.jmp(done);

                    // Non-TAG_INT: check `TAG_U48` and inline SSE2 `f64 + 1.0`!
                    self.a.bind_label(slow_tag);
                    let try_f64_inc = self.a.create_label();
                    if can_u48 {
                        self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                        self.a.jcc(Cc::Ne, try_f64_inc);
                        self.a.mov_rr(Reg::Rax, pdst);
                        self.a.add_ri(Reg::Rax, 1);
                        self.a.jcc(Cc::B, try_f64_inc);
                        self.a.mov_rr(pdst, Reg::Rax);
                        self.a.jmp(done);
                    }
                    self.a.bind_label(try_f64_inc);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        pdst,
                        Reg::Rcx,
                        self.may_be_u48(dst),
                        slow_c_abi,
                    );
                    self.a.mov_r_imm64(Reg::Rax, 1.0f64.to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(pdst, Xmm::Xmm0);
                    self.a.jmp(done);

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rsi, pdst);
                    if self.may_be_u48(dst) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, 1);
                    self.a
                        .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rr(pdst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    return;
                } else {
                    let slow = self.a.create_label();
                    let slow_c_abi = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_rr(Reg::Rcx, pdst);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::Rcx, pdst);
                    self.a.sub32_ri(Reg::Rcx, 1);
                    self.a.jcc(Cc::O, slow);
                    self.box_int_zext(pdst, Reg::Rcx);
                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.emit_unbox_num_to_xmm(
                        Xmm::Xmm0,
                        pdst,
                        Reg::Rcx,
                        self.may_be_u48(dst),
                        slow_c_abi,
                    );
                    self.a.mov_r_imm64(Reg::Rax, (-1.0f64).to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rax);
                    self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
                    self.emit_box_xmm_canon_nan(pdst, Xmm::Xmm0);
                    self.a.jmp(done);

                    self.a.bind_label(slow_c_abi);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    self.a.mov_rr(Reg::Rsi, pdst);
                    if self.may_be_u48(dst) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, (-1i32) as u32);
                    self.a
                        .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rr(pdst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    return;
                }
            }

            // General non-pinned `Inc` / `Dec`
            let delta = if is_inc { 1i32 } else { -1i32 };
            let slow = self.a.create_label();
            let done = self.a.create_label();
            self.load_reg_raw(Reg::Rax, dst);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rcx, Reg::Rax);
            if is_inc {
                self.a.add32_ri(Reg::Rcx, 1);
            } else {
                self.a.sub32_ri(Reg::Rcx, 1);
            }
            self.a.jcc(Cc::O, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(slow);
            let try_sse2 = self.a.create_label();
            let try_sse2_reload = self.a.create_label();
            let slow_c_abi = self.a.create_label();
            if can_u48 {
                let not_max = self.a.create_label();
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, not_max);
                self.a.cmp32_ri(Reg::Rax, i32::MAX);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a
                    .mov_r_imm64(Reg::Rax, TAG_U48 | 0x0000_0000_8000_0000u64);
                self.a.jmp(done);

                self.a.bind_label(not_max);
                self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                self.a.jcc(Cc::Ne, try_sse2);
                self.a.add_ri(Reg::Rax, 1);
                self.a.jcc(Cc::B, try_sse2_reload);
                self.a.jmp(done);

                self.a.bind_label(try_sse2_reload);
                self.load_reg_raw(Reg::Rax, dst);
            }
            self.a.bind_label(try_sse2);
            self.emit_unbox_num_to_xmm(
                Xmm::Xmm0,
                Reg::Rax,
                Reg::Rcx,
                self.may_be_u48(dst),
                slow_c_abi,
            );
            self.a
                .mov_r_imm64(Reg::Rcx, (delta as f64).to_bits());
            self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
            self.a.addsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(slow_c_abi);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if self.may_be_u48(dst) {
                self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_r_imm32(Reg::Rdx, delta as u32);
            self.a
                .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_bit_binop(&mut self, pc: usize, op: Op, dst: u16, a: u16, b: u16) {
            let op_id: u32 = match op {
                Op::BitAnd => 0,
                Op::BitOr => 1,
                Op::BitXor => 2,
                Op::Shl => 3,
                Op::Shr => 4,
                Op::Ushr => 5,
                _ => unreachable!(),
            };
            let pa = self.is_unboxed_i32(a);
            let pb = self.is_unboxed_i32(b);
            let pdst = self.is_unboxed_i32(dst);
            let rhs_k = self.active_rhs_const_i32(pc);

            // Fast Case 1a: `lhs` is `UnboxedI32` AND `rhs` is proven intra-block constant `i32`!
            if let (Some(ra), Some(k)) = (pa, rhs_k) {
                let target = pdst.unwrap_or(Reg::R8);
                if target != ra {
                    self.a.mov32_rr(target, ra);
                }
                match op {
                    Op::BitAnd => self.a.and32_ri(target, k),
                    Op::BitOr => {
                        if k != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, k as u32);
                            self.a.or32_rr(target, Reg::Rcx);
                        }
                    }
                    Op::BitXor => self.a.xor32_ri(target, k),
                    Op::Shl => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.shl32_cl(target);
                        }
                    }
                    Op::Shr => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.sar32_cl(target);
                        }
                    }
                    Op::Ushr => {
                        let sh = (k as u32) & 31;
                        if sh != 0 {
                            self.a.mov_r_imm32(Reg::Rcx, sh);
                            self.a.shr32_cl(target);
                        } else if pdst.is_none() {
                            let as_hi = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.test32_rr(target, target);
                            self.a.jcc(Cc::S, as_hi);
                            self.box_int_zext(Reg::Rax, target);
                            self.a.jmp(done);
                            self.a.bind_label(as_hi);
                            if self.may_be_u48(dst) {
                                self.a.mov32_rr(Reg::Rax, target);
                                self.a.mov_r_imm64(Reg::Rcx, TAG_U48);
                                self.a.or_rr(Reg::Rax, Reg::Rcx);
                            } else {
                                self.a.cvtsi2sd_xmm0_r64(target);
                                self.a.movq_r64_xmm0(Reg::Rax);
                            }
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                            return;
                        }
                    }
                    _ => unreachable!(),
                }
                if pdst.is_none() {
                    self.box_int_zext(Reg::Rax, target);
                    self.store_reg_raw(dst, Reg::Rax);
                }
                return;
            }

            // Fast Case 1b: BOTH operands are `UnboxedI32` -> 1-2 raw instructions, ZERO tag checks!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                let target = pdst.unwrap_or(Reg::R8);
                match op {
                    Op::BitAnd => {
                        if target == ra {
                            self.a.and32_rr(target, rb);
                        } else if target == rb {
                            self.a.and32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.and32_rr(target, rb);
                        }
                    }
                    Op::BitOr => {
                        if target == ra {
                            self.a.or32_rr(target, rb);
                        } else if target == rb {
                            self.a.or32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.or32_rr(target, rb);
                        }
                    }
                    Op::BitXor => {
                        if target == ra {
                            self.a.xor32_rr(target, rb);
                        } else if target == rb {
                            self.a.xor32_rr(target, ra);
                        } else {
                            self.a.mov32_rr(target, ra);
                            self.a.xor32_rr(target, rb);
                        }
                    }
                    Op::Shl => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.shl32_cl(target);
                    }
                    Op::Shr => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.sar32_cl(target);
                    }
                    Op::Ushr => {
                        self.a.mov32_rr(Reg::Rcx, rb);
                        if target != ra {
                            self.a.mov32_rr(target, ra);
                        }
                        self.a.shr32_cl(target);
                        if pdst.is_none() {
                            let as_hi = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.test32_rr(target, target);
                            self.a.jcc(Cc::S, as_hi);
                            self.box_int_zext(Reg::Rax, target);
                            self.a.jmp(done);
                            self.a.bind_label(as_hi);
                            if self.may_be_u48(dst) {
                                self.a.mov32_rr(Reg::Rax, target);
                                self.a.mov_r_imm64(Reg::Rcx, TAG_U48);
                                self.a.or_rr(Reg::Rax, Reg::Rcx);
                            } else {
                                self.a.cvtsi2sd_xmm0_r64(target);
                                self.a.movq_r64_xmm0(Reg::Rax);
                            }
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                            return;
                        }
                    }
                    _ => unreachable!(),
                }
                if pdst.is_none() {
                    self.box_int_zext(Reg::Rax, target);
                    self.store_reg_raw(dst, Reg::Rax);
                }
                return;
            }

            // General Case (supports any mix of UnboxedI32, Pinned Boxed, and stack slots!)
            let slow = self.a.create_label();
            let done = self.a.create_label();

            let mut lhs_f64_pair: Option<(Label, Label)> = None;
            let lhs_reg = if let Some(ra) = pa {
                ra
            } else {
                let lhs_ok = self.a.create_label();
                let lhs_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rax, a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, lhs_f64);
                if self.may_be_u48(a) {
                    self.a.jcc(Cc::E, lhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.jcc(Cc::A, slow);
                }
                self.a.bind_label(lhs_ok);
                lhs_f64_pair = Some((lhs_f64, lhs_ok));
                Reg::Rax
            };
            let mut rhs_f64_pair: Option<(Label, Label)> = None;
            let rhs_reg = if let Some(rb) = pb {
                rb
            } else if let Some(k) = rhs_k {
                self.a.mov_r_imm32(Reg::Rdx, k as u32);
                Reg::Rdx
            } else {
                let rhs_ok = self.a.create_label();
                let rhs_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rdx, b);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, rhs_f64);
                if self.may_be_u48(b) {
                    self.a.jcc(Cc::E, rhs_ok);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.jcc(Cc::A, slow);
                }
                self.a.bind_label(rhs_ok);
                rhs_f64_pair = Some((rhs_f64, rhs_ok));
                Reg::Rdx
            };

            match op {
                Op::BitAnd => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.and32_rr(Reg::R8, rhs_reg);
                }
                Op::BitOr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.or32_rr(Reg::R8, rhs_reg);
                }
                Op::BitXor => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.xor32_rr(Reg::R8, rhs_reg);
                }
                Op::Shl => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.shl32_cl(Reg::R8);
                }
                Op::Shr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.sar32_cl(Reg::R8);
                }
                Op::Ushr => {
                    self.a.mov32_rr(Reg::R8, lhs_reg);
                    self.a.mov32_rr(Reg::Rcx, rhs_reg);
                    self.a.shr32_cl(Reg::R8);
                }
                _ => unreachable!(),
            }

            if let Some(pd) = pdst {
                self.a.mov32_rr(pd, Reg::R8);
                self.a.bind_label(done);
            } else {
                if op == Op::Ushr && !rhs_k.is_some_and(|k| (k & 31) >= 1) {
                    let as_hi = self.a.create_label();
                    self.a.test32_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::S, as_hi);
                    self.box_int_zext(Reg::Rax, Reg::R8);
                    self.a.jmp(done);
                    self.a.bind_label(as_hi);
                    if self.may_be_u48(dst) {
                        self.a.mov32_rr(Reg::Rax, Reg::R8);
                        self.a.mov_r_imm64(Reg::Rcx, TAG_U48);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                    } else {
                        self.a.cvtsi2sd_xmm0_r64(Reg::R8);
                        self.a.movq_r64_xmm0(Reg::Rax);
                    }
                } else {
                    self.box_int_zext(Reg::Rax, Reg::R8);
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            }

            self.a.enter_cold();
            if let Some((f64_lbl, ok_lbl)) = lhs_f64_pair {
                self.a.bind_label(f64_lbl);
                self.emit_f64_to_i32_checked(Reg::Rax, Reg::Rax, Reg::Rcx, slow);
                self.a.jmp(ok_lbl);
            }
            if let Some((f64_lbl, ok_lbl)) = rhs_f64_pair {
                self.a.bind_label(f64_lbl);
                self.emit_f64_to_i32_checked(Reg::Rdx, Reg::Rdx, Reg::Rcx, slow);
                self.a.jmp(ok_lbl);
            }
            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.load_reg_raw(Reg::Rdx, a);
            self.load_reg_raw(Reg::Rcx, b);
            if self.may_be_u48(a) {
                self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
            }
            if self.may_be_u48(b) {
                self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, op_id);
            self.a.call_abs(loop_bit_op as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            if let Some(pd) = pdst {
                // Proven non-BigInt by Pass 1 theorem -> `RAX` is guaranteed `TAG_INT`!
                self.a.mov32_rr(pd, Reg::Rax);
            }
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_cmp_jump_false(&mut self, pc: usize, ins: Instr) {
            let target = ins.b as usize;
            let (false_cc, helper) = match ins.op {
                Op::LtJumpFalse => (Cc::Ge, loop_lt_checked as *const () as usize),
                Op::LteJumpFalse => (Cc::G, loop_lte_checked as *const () as usize),
                Op::GtJumpFalse => (Cc::Le, loop_gt_checked as *const () as usize),
                Op::GteJumpFalse => (Cc::L, loop_gte_checked as *const () as usize),
                _ => unreachable!(),
            };
            let pa = self.is_unboxed_i32(ins.dst);
            let pb = self.is_unboxed_i32(ins.a);

            // Fast Case: BOTH `lhs` and `rhs` are `UnboxedI32` -> 2 instructions!
            if let (Some(ra), Some(rb)) = (pa, pb) {
                self.a.cmp32_rr(ra, rb);
                self.emit_jcc_to(false_cc, pc, target);
                return;
            }

            let slow = self.a.create_label();
            let fall = self.a.create_label();

            // Operate directly on pinned `Boxed` or `UnboxedI32` registers with zero memory ops!
            let lhs_reg = if let Some(ra) = pa {
                ra
            } else if let Some(ra) = self.is_pinned_boxed(ins.dst) {
                self.a.mov_rr(Reg::Rcx, ra);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                ra
            } else {
                self.load_reg_raw(Reg::Rax, ins.dst);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                Reg::Rax
            };

            let rhs_reg = if let Some(rb) = pb {
                rb
            } else if let Some(rb) = self.is_pinned_boxed(ins.a) {
                self.a.mov_rr(Reg::Rcx, rb);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                rb
            } else {
                self.load_reg_raw(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                Reg::Rdx
            };

            let target_lbl = self.active_pc_label(target);
            self.a.cmp32_rr(lhs_reg, rhs_reg);
            if target > pc || !self.inline_stack.is_empty() {
                self.a.jcc(false_cc, target_lbl);
                self.a.bind_label(fall);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                let slow_c_abi = self.a.create_label();
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm0,
                    Reg::Rsi,
                    Reg::Rcx,
                    self.may_be_u48(ins.dst),
                    slow_c_abi,
                );
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm1,
                    Reg::Rdx,
                    Reg::Rcx,
                    self.may_be_u48(ins.a),
                    slow_c_abi,
                );
                match ins.op {
                    Op::LtJumpFalse => {
                        // !(a < b) <=> !(b > a) => Be (CF=1 || ZF=1; NaN sets CF=1 -> jumps!)
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.a.jcc(Cc::Be, target_lbl);
                    }
                    Op::LteJumpFalse => {
                        // !(a <= b) <=> !(b >= a) => B (CF=1; NaN sets CF=1 -> jumps!)
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.a.jcc(Cc::B, target_lbl);
                    }
                    Op::GtJumpFalse => {
                        // !(a > b) => Be
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jcc(Cc::Be, target_lbl);
                    }
                    Op::GteJumpFalse => {
                        // !(a >= b) => B
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jcc(Cc::B, target_lbl);
                    }
                    _ => unreachable!(),
                }
                self.a.jmp(fall);

                self.a.bind_label(slow_c_abi);
                self.emit_clear_cse_and_inline_on_slow(pc);
                if self.may_be_u48(ins.dst) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if self.may_be_u48(ins.a) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                self.a.jcc(Cc::E, target_lbl);
                self.a.jmp(fall);
                self.a.leave_cold();
            } else {
                self.emit_jcc_to(false_cc, pc, target);
                self.a.jmp(fall);

                self.a.bind_label(slow);
                self.load_reg_raw(Reg::Rsi, ins.dst);
                self.load_reg_raw(Reg::Rdx, ins.a);
                let slow_c_abi = self.a.create_label();
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm0,
                    Reg::Rsi,
                    Reg::Rcx,
                    self.may_be_u48(ins.dst),
                    slow_c_abi,
                );
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm1,
                    Reg::Rdx,
                    Reg::Rcx,
                    self.may_be_u48(ins.a),
                    slow_c_abi,
                );
                match ins.op {
                    Op::LtJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.emit_jcc_to(Cc::Be, pc, target);
                    }
                    Op::LteJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm1, Xmm::Xmm0);
                        self.emit_jcc_to(Cc::B, pc, target);
                    }
                    Op::GtJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_jcc_to(Cc::Be, pc, target);
                    }
                    Op::GteJumpFalse => {
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.emit_jcc_to(Cc::B, pc, target);
                    }
                    _ => unreachable!(),
                }
                self.a.jmp(fall);

                self.a.bind_label(slow_c_abi);
                self.emit_clear_cse_and_inline_on_slow(pc);
                if self.may_be_u48(ins.dst) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if self.may_be_u48(ins.a) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                self.emit_jcc_to(Cc::E, pc, target);

                self.a.bind_label(fall);
            }
        }

        // ---- Object / Property / Element / Length Fast Paths ----

    }

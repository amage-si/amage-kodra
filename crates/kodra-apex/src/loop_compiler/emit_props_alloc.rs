    /// Cold Immix bump-pointer nursery refill helper invoked when `vm.nursery_cur >= vm.nursery_end`.
    /// Delegates to `Vm::refill_nursery_span()` (acquires a warm L2 `free_span` or up to 4096-object
    /// zero-write tail span, checks `max_heap_bytes`, and polls GC requests). Returns `0` when sandbox
    /// OOM is already triggered so the caller falls back to single-object slow allocation.
    #[cold]
    #[inline(never)]
    extern "C" fn apex_refill_nursery(vm: *mut Vm) -> u32 {
        let vm_ref = unsafe { &mut *vm };
        if vm_ref.heap.max_heap_bytes != 0 && vm_ref.heap.oom_triggered {
            vm_ref.poll_jit_gc_request();
            return 0;
        }
        vm_ref.refill_nursery_span()
    }

    impl<'a> LoopEmitter<'a> {
        /// Emit branchless L1 8 KiB generational card-table write barrier:
        /// `vm.dirty_cards_ptr[(oid >> 9) & 8191] = 1`.
        #[inline]
        fn emit_write_barrier(&mut self, oid_reg: Reg, ptr_tmp: Reg, idx_tmp: Reg, one_tmp: Reg) {
            emit_l1_write_barrier(&mut self.a, oid_reg, ptr_tmp, idx_tmp, one_tmp);
        }

        /// Generational L1 card-table write barrier:
        /// - 0 instructions when `val_vreg` is statically `UnboxedI32` (never a heap pointer!).
        /// - Otherwise emits the 6-instruction branchless L1 `dirty_cards_ptr[(oid >> 9) & 8191] = 1`
        ///   write barrier (no branch misprediction on mixed object/primitive stores, and honors
        ///   the `w2a_dirty_cards_write_barrier` invariant on dynamic boxed stores).
        #[inline]
        fn emit_write_barrier_for_val(
            &mut self,
            val_vreg: u16,
            oid_reg: Reg,
            _val_bits_reg: Reg,
            ptr_tmp: Reg,
            idx_tmp: Reg,
            one_tmp: Reg,
        ) {
            if self.is_unboxed_i32(val_vreg).is_some() {
                return;
            }
            self.emit_write_barrier(oid_reg, ptr_tmp, idx_tmp, one_tmp);
        }

        fn emit_new_object(&mut self, dst: u16) {
            let retry_alloc = self.a.create_label();
            let refill = self.a.create_label();
            let done = self.a.create_label();

            // 4-instruction Immix bump-pointer nursery fast path (`nursery_cur..nursery_end`)
            self.a.bind_label(retry_alloc);
            self.a
                .mov_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
            self.a
                .cmp_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_END_OFF as i32);
            self.a.jcc(Cc::Ae, refill);
            self.a.lea(Reg::Rax, Reg::Rdx, 1);
            self.a
                .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, Reg::Rax);

            self.a.mov_rr(Reg::R8, Reg::Rdx);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a
                .mov_rm32(Reg::Rax, Reg::Rbx, VM_PLAIN_ROOT_SHAPE_OFF);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R8, 8, -1);
            // Zero dead `UNDEFINED` stores: write ONLY `inline_slots[0]` (preserves
            // `guard_const_obj_shape` slot-0 invariant while cutting 5/6 dead stores = -40 B!).
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::R8, 16, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(apex_refill_nursery as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, retry_alloc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_new_object as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Inline CoW `Op::NewArray(0)` bump-pointer nursery allocation (`extra = EMPTY_ARRAY_HEADER_ID = 0`):
        /// bumps `vm.nursery_cur`, writes `array_shape_id`, `ObjKind::Array`,
        /// `extra = 0`, `overflow = NO_OVERFLOW`, and `inline_slots[0] = UNDEFINED`
        /// with ZERO C-ABI call, ZERO `ArrayHeader` alloc, and ZERO dead slot stores!
        fn emit_new_empty_array(&mut self, dst: u16) {
            let retry_alloc = self.a.create_label();
            let refill = self.a.create_label();
            let done = self.a.create_label();

            // 4-instruction Immix bump-pointer nursery fast path (`nursery_cur..nursery_end`)
            self.a.bind_label(retry_alloc);
            self.a
                .mov_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
            self.a
                .cmp_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_END_OFF as i32);
            self.a.jcc(Cc::Ae, refill);
            self.a.lea(Reg::Rax, Reg::Rdx, 1);
            self.a
                .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, Reg::Rax);

            self.a.mov_rr(Reg::R8, Reg::Rdx);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a
                .mov_rm32(Reg::Rax, Reg::Rbx, VM_ARRAY_SHAPE_ID_OFF as i32);
            self.a
                .mov_r_imm64(Reg::Rcx, (ObjKind::Array as u64) << 32);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
            // extra = EMPTY_ARRAY_HEADER_ID (0), overflow = NO_OVERFLOW (0xFFFF_FFFF)
            self.a
                .mov_r_imm64(Reg::Rax, (NO_OVERFLOW as u64) << 32);
            self.a.mov_mr64(Reg::R8, 8, Reg::Rax);
            // Zero dead `UNDEFINED` stores: write ONLY `inline_slots[0]`!
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::R8, 16, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(apex_refill_nursery as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, retry_alloc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.call_abs(jit_new_array_fast as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_new_object_literal(&mut self, dst: u16, site_raw: u16, base_reg: u16, flags: u8) {
            let count = flags as usize;
            let site_idx = site_raw as usize;
            let cur_ch = self.active_chunk();
            let cur_cidx = self.active_chunk_idx() as u32;
            let site_inline_ok = count <= INLINE_SLOTS
                && cur_ch
                    .obj_site_keys_opt(site_idx)
                    .is_some_and(|keys| keys.len() == count);
            if site_inline_ok {
                let pre_shape = cur_ch
                    .obj_site_keys_opt(site_idx)
                    .and_then(|keys| {
                        let sid = cur_ch.obj_site_cached_shape(site_idx);
                        if sid == u32::MAX {
                            return None;
                        }
                        let sh = self.vm.heap.shapes.get(sid);
                        if sh.has_own_accessor
                            || sh.proto != self.vm.heap.object_proto
                            || sh.prop_order.len() != count
                        {
                            return None;
                        }
                        for (i, &k) in keys.iter().enumerate() {
                            if sh.lookup(k) != Some(i as u16) {
                                return None;
                            }
                        }
                        Some(sid)
                    })
                    .unwrap_or(u32::MAX);
                debug_assert!(self.obj_lit_arena_idx < self.slab_layout.n_obj_lit);
                let obj_lit_idx = self.obj_lit_arena_idx;
                let cell_off = self.obj_lit_cell_off(obj_lit_idx);
                self.obj_lit_arena_idx += 1;
                let pre_shape_ref = self.shape_ref_for_preseed(pre_shape);
                if !matches!(pre_shape_ref, ShapeRef::None) {
                    self.slab_layout.inits.push(SlabCellInit::ObjLit {
                        idx: obj_lit_idx,
                        shape: pre_shape_ref,
                    });
                }

                let resolve_shape = self.a.create_label();
                let have_shape = self.a.create_label();
                let refill = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.emit_load_ic_ptr(Reg::R8, cell_off);
                self.a.mov_rm32(Reg::R9, Reg::R8, 0);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, resolve_shape);

                // 4-instruction Immix bump-pointer nursery fast path (`nursery_cur..nursery_end`)
                self.a.bind_label(have_shape);
                self.a
                    .mov_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
                self.a
                    .cmp_rm32(Reg::Rdx, Reg::Rbx, VM_NURSERY_END_OFF as i32);
                self.a.jcc(Cc::Ae, refill);
                self.a.lea(Reg::Rax, Reg::Rdx, 1);
                self.a
                    .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, Reg::Rax);

                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                if count > 0 {
                    self.a.mov_r_imm64(Reg::Rax, (count as u64) << 48);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                }
                self.a.mov_mr64(Reg::R8, 0, Reg::R9);
                self.a.mov_mi64_sext(Reg::R8, 8, -1);

                // Zero dead `UNDEFINED` stores:
                // - `count >= 1`: write ONLY slots `0..count` (`slot_len == count`, GC & shapes never read `count..6`)!
                // - `count == 0`: write ONLY `inline_slots[0] = UNDEFINED` (`guard_const_obj_shape` invariant)!
                if count > 0 {
                    for i in 0..count {
                        self.load_reg_canon(Reg::Rax, base_reg + i as u16, Reg::Rcx);
                        self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                    }
                } else {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.mov_mr64(Reg::R8, 16, Reg::Rax);
                }
                self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                self.a.or_rr(Reg::Rax, Reg::Rdx);

                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(resolve_shape);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.mov_r_imm32(Reg::Rcx, count as u32);
                // R8 already holds `cell_ptr`!
                self.a
                    .call_abs(loop_resolve_obj_lit_shape as *const () as usize);
                self.a.cmp32_ri(Reg::Rax, -1);
                self.a.jcc(Cc::E, slow);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
                self.a.jmp(have_shape);

                self.a.bind_label(refill);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(apex_refill_nursery as *const () as usize);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow);
                self.a.mov_rm64(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jmp(have_shape);

                self.a.bind_label(slow);
                // Sync pinned & canonicalize inline (safe inside cold!)
                for i in 0..count {
                    let r = base_reg + i as u16;
                    self.load_reg_raw(Reg::Rax, r);
                    if self.may_be_u48(r) {
                        self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                    }
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.lea(Reg::Rcx, Reg::R13, (base_reg as i32) * 8);
                self.a.mov_r_imm32(Reg::R8, count as u32);
                self.a
                    .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                self.reload_objs_ptr();
                self.a.jmp(done);
                self.a.leave_cold();
            } else {
                if count > 0 {
                    self.prepare_contiguous_range(base_reg, count);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, cur_cidx);
                self.a.mov_r_imm32(Reg::Rdx, site_raw as u32);
                self.a.lea(Reg::Rcx, Reg::R13, (base_reg as i32) * 8);
                self.a.mov_r_imm32(Reg::R8, count as u32);
                self.a
                    .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                self.reload_objs_ptr();
                self.store_reg_raw(dst, Reg::Rax);
            }
        }

        fn emit_get_prop(&mut self, pc: usize, dst: u16, obj_reg: u16, ic_idx: u16) {
            debug_assert!(self.prop_arena_idx < self.slab_layout.n_prop);
            let prop_cell_idx = self.prop_arena_idx;
            let cell_off = self.prop_cell_off(prop_cell_idx);
            self.prop_arena_idx += 1;

            let prop_ic = self.active_chunk().prop_ic_or_empty(ic_idx as usize);
            let atom = prop_ic.atom;
            let is_special_prop = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
            let cse_op = self.active_cse_op(pc);

            // Inspect warm `prop_ics[ic_idx]` snapshot for direct monomorphic / 2..3-way polymorphic
            // fast path AND pre-seed `LoopPropIcCell` so the very first run hits with zero C-ABI calls!
            #[derive(Clone, Copy)]
            struct PolyOwnEntry {
                shape: u32,
                is_ov: bool,
                ov_idx: u32,
                byte_off: i32,
            }
            #[derive(Clone, Copy)]
            enum MonoGetFast {
                None,
                OwnInline { shape: u32, byte_off: i32, adaptive: bool },
                OwnOverflow { shape: u32, ov_idx: u32, byte_off: i32 },
                ProtoInline { shape: u32, proto_oid: u32, enc: u32, byte_off: i32 },
                ProtoOverflow { shape: u32, proto_oid: u32, enc: u32, ov_idx: u32, byte_off: i32 },
                Missing,
                PolyOwn { count: u8, entries: [PolyOwnEntry; 3] },
            }
            let mut mono_fast = MonoGetFast::None;
            // Speculative dominant `this` / `upvalue[0]` shape pre-seeding for cold (`state == 0`)
            // branches inside large class methods & ESM functions (zero extra bytes on `mega300`!).
            let hint_shape_opt = if prop_ic.state == 0 && self.inline_stack.is_empty() {
                self.plan
                    .cold_prop_shape_hint
                    .get(pc)
                    .copied()
                    .filter(|&s| s != u32::MAX)
            } else {
                None
            };
            if let Some(hint_sh) = hint_shape_opt {
                if let Some(sh) = self.vm.heap.shapes.shapes.get(hint_sh as usize) {
                    if !sh.may_have_own_accessor(atom) {
                        if let Some(slot) = sh.lookup(atom) {
                            let sref = self.shape_ref_for_preseed(hint_sh);
                            if (slot as usize) < INLINE_SLOTS {
                                let byte_off = 16 + (slot as i32) * 8;
                                let adaptive = sh.prop_order.len() >= INLINE_SLOTS;
                                mono_fast = MonoGetFast::OwnInline {
                                    shape: hint_sh,
                                    byte_off,
                                    adaptive,
                                };
                                self.slab_layout.inits.push(SlabCellInit::PropMonoEnc {
                                    idx: prop_cell_idx,
                                    mono_enc: byte_off as u32,
                                });
                                self.slab_layout.inits.push(SlabCellInit::PropMru {
                                    idx: prop_cell_idx,
                                    shape: sref,
                                    off: byte_off as u32,
                                    proto_oid: u32::MAX,
                                    use_ic_epoch: false,
                                });
                            } else {
                                let ov_idx = (slot as usize - INLINE_SLOTS) as u32;
                                let byte_off = (ov_idx * 8) as i32;
                                let enc = 0x8000_0000 | (ov_idx * 8);
                                mono_fast = MonoGetFast::OwnOverflow {
                                    shape: hint_sh,
                                    ov_idx,
                                    byte_off,
                                };
                                self.slab_layout.inits.push(SlabCellInit::PropMonoEnc {
                                    idx: prop_cell_idx,
                                    mono_enc: enc,
                                });
                                self.slab_layout.inits.push(SlabCellInit::PropMru {
                                    idx: prop_cell_idx,
                                    shape: sref,
                                    off: enc,
                                    proto_oid: u32::MAX,
                                    use_ic_epoch: false,
                                });
                            }
                        } else if !is_special_prop {
                            if let Some((poid, slot)) =
                                resolve_proto_slot_clean(self.vm, hint_sh, atom)
                            {
                                let enc = 0x4000_0000 | (slot as u32);
                                self.check_share_oid(poid);
                                self.check_share_proto_epoch(self.plan.snapshot_proto_epoch);
                                let sref = self.shape_ref_for_preseed(hint_sh);
                                self.slab_layout.inits.push(SlabCellInit::PropMru {
                                    idx: prop_cell_idx,
                                    shape: sref,
                                    off: enc,
                                    proto_oid: poid,
                                    use_ic_epoch: true,
                                });
                                if (slot as usize) < INLINE_SLOTS {
                                    mono_fast = MonoGetFast::ProtoInline {
                                        shape: hint_sh,
                                        proto_oid: poid,
                                        enc,
                                        byte_off: 16 + (slot as i32) * 8,
                                    };
                                } else {
                                    let ov_idx = (slot as usize - INLINE_SLOTS) as u32;
                                    mono_fast = MonoGetFast::ProtoOverflow {
                                        shape: hint_sh,
                                        proto_oid: poid,
                                        enc,
                                        ov_idx,
                                        byte_off: (ov_idx * 8) as i32,
                                    };
                                }
                            }
                        }
                    }
                }
            } else if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.may_have_own_accessor(atom) && sh.lookup(atom) == Some(prop_ic.slot) {
                    let sref = self.shape_ref_for_preseed(prop_ic.shape_id);
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        let adaptive = sh.prop_order.len() >= INLINE_SLOTS;
                        mono_fast = MonoGetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                            adaptive,
                        };
                        self.slab_layout.inits.push(SlabCellInit::PropMonoEnc {
                            idx: prop_cell_idx,
                            mono_enc: byte_off as u32,
                        });
                        self.slab_layout.inits.push(SlabCellInit::PropMru {
                            idx: prop_cell_idx,
                            shape: sref,
                            off: byte_off as u32,
                            proto_oid: u32::MAX,
                            use_ic_epoch: false,
                        });
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_fast = MonoGetFast::OwnOverflow {
                            shape: prop_ic.shape_id,
                            ov_idx,
                            byte_off,
                        };
                        self.slab_layout.inits.push(SlabCellInit::PropMonoEnc {
                            idx: prop_cell_idx,
                            mono_enc: enc,
                        });
                        self.slab_layout.inits.push(SlabCellInit::PropMru {
                            idx: prop_cell_idx,
                            shape: sref,
                            off: enc,
                            proto_oid: u32::MAX,
                            use_ic_epoch: false,
                        });
                    }
                }
            } else if prop_ic.state == 3
                && !is_special_prop
                && prop_ic.shape_id != u32::MAX
                && prop_ic.proto_obj != u32::MAX
            {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.may_have_own_accessor(atom) {
                    if let Some((poid, slot)) =
                        resolve_proto_slot_clean(self.vm, prop_ic.shape_id, atom)
                    {
                        if poid == prop_ic.proto_obj && slot == prop_ic.slot {
                            let enc = 0x4000_0000 | (slot as u32);
                            self.check_share_oid(poid);
                            self.check_share_proto_epoch(self.plan.snapshot_proto_epoch);
                            let sref = self.shape_ref_for_preseed(prop_ic.shape_id);
                            self.slab_layout.inits.push(SlabCellInit::PropMru {
                                idx: prop_cell_idx,
                                shape: sref,
                                off: enc,
                                proto_oid: poid,
                                use_ic_epoch: true,
                            });
                            if (slot as usize) < INLINE_SLOTS {
                                mono_fast = MonoGetFast::ProtoInline {
                                    shape: prop_ic.shape_id,
                                    proto_oid: poid,
                                    enc,
                                    byte_off: 16 + (slot as i32) * 8,
                                };
                            } else {
                                let ov_idx = (slot as usize - INLINE_SLOTS) as u32;
                                mono_fast = MonoGetFast::ProtoOverflow {
                                    shape: prop_ic.shape_id,
                                    proto_oid: poid,
                                    enc,
                                    ov_idx,
                                    byte_off: (ov_idx * 8) as i32,
                                };
                            }
                        }
                    }
                }
            } else if prop_ic.state == 5
                && !is_special_prop
                && prop_ic.shape_id != u32::MAX
                && prop_ic.target_shape_id == (self.vm.proto_epoch as u32)
            {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.may_have_own_accessor(atom) && sh.lookup(atom).is_none() {
                    let sref = self.shape_ref_for_preseed(prop_ic.shape_id);
                    self.slab_layout.inits.push(SlabCellInit::PropMru {
                        idx: prop_cell_idx,
                        shape: sref,
                        off: 0x4000_0000,
                        proto_oid: PROP_STUB_MISSING,
                        use_ic_epoch: true,
                    });
                    mono_fast = MonoGetFast::Missing;
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                let mut poly_entries = [PolyOwnEntry {
                    shape: 0,
                    is_ov: false,
                    ov_idx: 0,
                    byte_off: 0,
                }; 3];
                let mut poly_n = 0usize;
                let mut poly_clean = n >= 2 && n <= 3;
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX {
                        poly_clean = false;
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if e.kind == 1
                        && !sh.may_have_own_accessor(atom)
                        && sh.lookup(atom) == Some(e.slot)
                    {
                        let (enc, is_ov, ov_idx, byte_off) = if (e.slot as usize) < INLINE_SLOTS {
                            let bo = 16 + (e.slot as i32) * 8;
                            (bo as u32, false, 0u32, bo)
                        } else {
                            let oi = ((e.slot as usize) - INLINE_SLOTS) as u32;
                            let bo = (oi * 8) as i32;
                            (0x8000_0000 | (oi * 8), true, oi, bo)
                        };
                        let sref = self.shape_ref_for_preseed(e.shape_id);
                        self.slab_layout.inits.push(SlabCellInit::PropMru {
                            idx: prop_cell_idx,
                            shape: sref,
                            off: enc,
                            proto_oid: u32::MAX,
                            use_ic_epoch: false,
                        });
                        if poly_clean && poly_n < 3 {
                            poly_entries[poly_n] = PolyOwnEntry {
                                shape: e.shape_id,
                                is_ov,
                                ov_idx,
                                byte_off,
                            };
                            poly_n += 1;
                        }
                    } else if e.kind == 3
                        && !sh.may_have_own_accessor(atom)
                        && !is_special_prop
                        && e.proto_obj != u32::MAX
                    {
                        poly_clean = false;
                        if let Some((poid, slot)) =
                            resolve_proto_slot_clean(self.vm, e.shape_id, atom)
                        {
                            if poid == e.proto_obj && slot == e.slot {
                                // Only pre-seed proto entry when `poid` is share-safe (or private).
                                let poid_safe = self
                                    .share_fp
                                    .is_none_or(|fp| poid < fp.objects_len);
                                if poid_safe {
                                    let sref = self.shape_ref_for_preseed(e.shape_id);
                                    self.slab_layout.inits.push(SlabCellInit::PropMru {
                                        idx: prop_cell_idx,
                                        shape: sref,
                                        off: 0x4000_0000 | (slot as u32),
                                        proto_oid: poid,
                                        use_ic_epoch: true,
                                    });
                                }
                            }
                        }
                    } else if e.kind == 2
                        && !sh.may_have_own_accessor(atom)
                        && !is_special_prop
                        && e.target_shape_id == (self.vm.proto_epoch as u32)
                        && sh.lookup(atom).is_none()
                    {
                        poly_clean = false;
                        let sref = self.shape_ref_for_preseed(e.shape_id);
                        self.slab_layout.inits.push(SlabCellInit::PropMru {
                            idx: prop_cell_idx,
                            shape: sref,
                            off: 0x4000_0000,
                            proto_oid: PROP_STUB_MISSING,
                            use_ic_epoch: true,
                        });
                    } else {
                        poly_clean = false;
                    }
                }
                if poly_clean
                    && poly_n == n
                    && !matches!(
                        cse_op,
                        CseSlotOp::StartGroup { .. } | CseSlotOp::UseGroup { .. }
                    )
                {
                    mono_fast = MonoGetFast::PolyOwn {
                        count: poly_n as u8,
                        entries: poly_entries,
                    };
                }
            }

            // Match `CseSlotOp::StartGroup` / `StartPolyGroup` / `UseGroup` / `UsePolyGroup` / `UseCachedProp`!
            let mono_shape = match mono_fast {
                MonoGetFast::OwnInline { shape, .. }
                | MonoGetFast::OwnOverflow { shape, .. }
                | MonoGetFast::ProtoInline { shape, .. }
                | MonoGetFast::ProtoOverflow { shape, .. } => Some(shape),
                _ => None,
            };
            let mut start_group_slot: Option<(i32, bool, Option<u32>)> = None;
            let mut start_poly_info: Option<(i32, u8, [u32; 3], u8, [u8; 3], bool)> = None;
            match cse_op {
                CseSlotOp::StartGroup {
                    slot,
                    shape_id,
                    require_plain_kind,
                    cache_ov_max_idx,
                    ..
                } => {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    if mono_shape == Some(shape_id) {
                        start_group_slot = Some((slot_off, require_plain_kind, cache_ov_max_idx));
                    } else {
                        self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                        if cache_ov_max_idx.is_some() {
                            self.a.mov_mi64_sext(Reg::Rsp, slot_off + 8, 0);
                        }
                    }
                }
                CseSlotOp::StartPolyGroup {
                    slot,
                    count,
                    shapes,
                    is_ov_mask,
                    offs,
                    require_plain_kind,
                } => {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    start_group_slot = Some((slot_off, require_plain_kind, None));
                    start_poly_info =
                        Some((slot_off, count, shapes, is_ov_mask, offs, require_plain_kind));
                }
                _ => {}
            }
            let use_group_info = match cse_op {
                CseSlotOp::UseGroup {
                    slot,
                    kind,
                    needs_proto_epoch,
                    ov_ptr_cached,
                    ..
                } => Some((
                    self.cse_off + (slot as i32) * 16,
                    kind,
                    needs_proto_epoch,
                    ov_ptr_cached,
                )),
                _ => None,
            };
            let use_poly_info = match cse_op {
                CseSlotOp::UsePolyGroup {
                    slot,
                    count,
                    is_ov_mask,
                    offs,
                } => Some((self.cse_off + (slot as i32) * 16, count, is_ov_mask, offs)),
                _ => None,
            };
            let use_cached_info = match cse_op {
                CseSlotOp::UseCachedProp { slot, src_reg } => {
                    Some((self.cse_off + (slot as i32) * 16, src_reg))
                }
                _ => None,
            };

            let is_cse_use = use_group_info.is_some()
                || use_poly_info.is_some()
                || use_cached_info.is_some();
            // General `TAG_STR` prototype method fast path (ONLY when `prop_ic.state == 0` AND
            // `atom` is an actual own `NativeFn` on `String.prototype`, so 0 bytes on non-String
            // properties like `mega300` while eliminating `TAG_STR -> get_prop_thunk` everywhere!).
            let str_proto_fast: Option<bool> = if !is_cse_use
                && matches!(mono_fast, MonoGetFast::None)
                && prop_ic.state == 0
                && start_group_slot.is_none()
                && start_poly_info.is_none()
                && atom != atoms::LENGTH
            {
                resolve_str_proto_native_clean(self.vm, atom).and_then(
                    |(method_bits, is_str_only)| {
                        if let Some(oid) = Value::from_bits(method_bits).as_obj_id() {
                            if self.share_fp.is_some_and(|fp| oid >= fp.objects_len) {
                                return None;
                            }
                        }
                        self.slab_layout.inits.push(SlabCellInit::PropStrMethod {
                            idx: prop_cell_idx,
                            method_bits,
                        });
                        Some(is_str_only)
                    },
                )
            } else {
                None
            };
            // ONLY 2 labels per `Op::GetProp` site (down from 22!) — shared `get_prop_thunk`
            // handles Ways 0..3, 2-way `PropStubCache`, proto, getter, `TAG_STR`, & C fill!
            let cold_miss = self.a.create_label();
            let done = self.a.create_label();
            let mut cse_group_cell_off: Option<usize> = None;

            let use_cached_self_nop = use_cached_info.is_some_and(|(_, src_reg)| src_reg == dst);
            if let Some((slot_off, src_reg)) = use_cached_info {
                // ---- Redundant Same-Object Same-Atom Value-CSE (`ev.meta.priority + ev.meta.source`, `node.op`) ----
                self.a.cmp_m64_i(Reg::Rsp, slot_off, 0);
                self.a.jcc(Cc::E, cold_miss);
                if use_cached_self_nop {
                    // Self-move (`r3 = r3`): ZERO movs on hot path (2 insns total!); store lives in `cold_miss`!
                    self.a.bind_label(done);
                } else {
                    self.load_reg_raw(Reg::Rax, src_reg);
                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                }
            } else if let Some((slot_off, count, is_ov_mask, offs)) = use_poly_info {
                // ---- Direct Speculative `UsePolyGroup` (0 tag/kind/shape checks, mixed inline/overflow!) ----
                let n = count as usize;
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cold_miss);
                let mut uniq: [(bool, u8, Label); 3] = [(false, 0, done); 3];
                let mut uniq_n = 0usize;
                let mut way_tgt = [0usize; 3];
                for i in 0..n {
                    let is_ov = (is_ov_mask & (1u8 << i)) != 0;
                    if let Some(u) = (0..uniq_n).find(|&u| uniq[u].0 == is_ov && uniq[u].1 == offs[i]) {
                        way_tgt[i] = u;
                    } else {
                        let lbl = self.a.create_label();
                        uniq[uniq_n] = (is_ov, offs[i], lbl);
                        way_tgt[i] = uniq_n;
                        uniq_n += 1;
                    }
                }
                let emit_load_off = |this: &mut Self, is_ov: bool, off: u8| {
                    if !is_ov {
                        this.a.mov_rm64(Reg::Rax, Reg::Rdx, off as i32);
                    } else {
                        let ov_idx = off as i32;
                        this.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        this.a.cmp32_ri(Reg::Rax, -1);
                        this.a.jcc(Cc::E, cold_miss);
                        this.a.shl_ri(Reg::Rax, 4);
                        this.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        this.a.add_rr(Reg::Rax, Reg::Rcx);
                        this.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        this.a.cmp_ri(Reg::Rcx, ov_idx);
                        this.a.jcc(Cc::Be, cold_miss);
                        this.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        this.a.mov_rm64(Reg::Rax, Reg::Rax, ov_idx * 8);
                    }
                };
                if uniq_n == 1 {
                    emit_load_off(self, uniq[0].0, uniq[0].1);
                } else {
                    self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8); // way 0, 1, or 2
                    for i in 0..(n - 1) {
                        if way_tgt[i] != way_tgt[n - 1] {
                            self.a.cmp32_ri(Reg::Rcx, i as i32);
                            self.a.jcc(Cc::E, uniq[way_tgt[i]].2);
                        }
                    }
                    let last_u = way_tgt[n - 1];
                    self.a.bind_label(uniq[last_u].2);
                    emit_load_off(self, uniq[last_u].0, uniq[last_u].1);
                    self.a.jmp(done);
                    let mut emitted = 0usize;
                    for u in 0..uniq_n {
                        if u == last_u {
                            continue;
                        }
                        self.a.bind_label(uniq[u].2);
                        emit_load_off(self, uniq[u].0, uniq[u].1);
                        emitted += 1;
                        if emitted + 1 < uniq_n {
                            self.a.jmp(done);
                        }
                    }
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else if let Some((slot_off, kind, needs_proto_epoch, ov_ptr_cached)) = use_group_info {
                // ---- BB-ShapeCSE `UseGroup` 3–4 Instruction Hot Path! ----
                if ov_ptr_cached {
                    if let KnownSlotKind::OwnOverflow { byte_off, .. } = kind {
                        // Ultra-fast overflow-slot pointer-cached load (3 insns, 0 pointer chases!)
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off + 8);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, cold_miss);
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    } else {
                        unreachable!("ov_ptr_cached only set on KnownSlotKind::OwnOverflow");
                    }
                } else {
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cold_miss);
                if needs_proto_epoch {
                    self.emit_cmp_proto_epoch(Reg::Rcx, Reg::R8, self.plan.snapshot_proto_epoch);
                    self.a.jcc(Cc::Ne, cold_miss);
                }
                match kind {
                    KnownSlotKind::OwnInline { byte_off } => {
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                    }
                    KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cold_miss);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cold_miss);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                    KnownSlotKind::ProtoInline {
                        proto_oid,
                        byte_off,
                    } => {
                        self.check_share_oid(proto_oid);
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
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cold_miss);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cold_miss);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
                }
            } else {
                // RSI holds canonical `obj_bits` intact across the entire hot path into `cold_miss`!
                self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                let mut shared_str_fallback: Option<Label> = None;
                if let Some(is_str_only) = str_proto_fast {
                    if is_str_only {
                        let check_obj = self.a.create_label();
                        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                        self.a.jcc(Cc::Ne, check_obj);
                        self.emit_load_ic_ptr(Reg::R8, cell_off);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 64);
                        self.a.jcc(Cc::Ne, cold_miss);
                        self.a.mov_rm64(Reg::Rax, Reg::R8, 56);
                        self.a.jmp(done);
                        self.a.bind_label(check_obj);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, cold_miss);
                    } else {
                        let try_str = self.a.create_label();
                        shared_str_fallback = Some(try_str);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, try_str);
                    }
                } else {
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, cold_miss);
                }

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[oid]
                // Fast path for `m.size` / `s.size` on clean `ObjKind::Map`/`Set` (zero `get_prop_ic_at`!)
                if atom == atoms::SIZE
                    && start_group_slot.is_none()
                    && start_poly_info.is_none()
                {
                    let (map_clean, set_clean) = check_map_set_size_clean(self.vm);
                    if map_clean || set_clean {
                        self.check_share_proto_epoch(self.plan.snapshot_proto_epoch);
                        let not_ms = self.a.create_label();
                        let try_set = self.a.create_label();
                        let do_ms_size = self.a.create_label();
                        if map_clean {
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Map as u8);
                            self.a.jcc(Cc::Ne, if set_clean { try_set } else { not_ms });
                            self.emit_cmp_shape_mem(
                                Reg::Rdx,
                                0,
                                self.vm.heap.map_root_shape,
                                Reg::R8,
                            );
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.test_m8_i(Reg::Rdx, 5, FLAG_HAS_OWN_META);
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.jmp(do_ms_size);
                        }
                        if set_clean {
                            self.a.bind_label(try_set);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Set as u8);
                            self.a.jcc(Cc::Ne, not_ms);
                            self.emit_cmp_shape_mem(
                                Reg::Rdx,
                                0,
                                self.vm.heap.set_root_shape,
                                Reg::R8,
                            );
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.test_m8_i(Reg::Rdx, 5, FLAG_HAS_OWN_META);
                            self.a.jcc(Cc::Ne, cold_miss);
                        }
                        self.a.bind_label(do_ms_size);
                        self.emit_cmp_proto_epoch(
                            Reg::Rcx,
                            Reg::R8,
                            self.plan.snapshot_proto_epoch,
                        );
                        self.a.jcc(Cc::Ne, cold_miss);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov32_rr(Reg::Rsi, Reg::Rsi); // arg2: oid
                        self.a
                            .call_abs(loop_get_map_set_size_unchecked as *const () as usize);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, done);
                        self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
                        self.a.jmp(cold_miss);
                        self.a.bind_label(not_ms);
                    }
                }
                let need_plain = is_special_prop || start_group_slot.is_some_and(|(_, rp, _)| rp);
                if need_plain {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, cold_miss);
                } else {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, cold_miss);
                }

                if let Some((slot_off, count, shapes, is_ov_mask, offs, _)) = start_poly_info {
                    // ---- Speculative Direct-Branch `StartPolyGroup` (mixed inline/overflow) ----
                    let n = count as usize;
                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                    let wlbls = [
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                    ];
                    for i in 0..n {
                        self.emit_cmp_shape_reg(Reg::R9, shapes[i], Reg::R8);
                        self.a.jcc(Cc::E, wlbls[i]);
                    }
                    self.a.jmp(cold_miss);
                    for i in 0..n {
                        self.a.bind_label(wlbls[i]);
                        self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        self.a.mov_mi32(Reg::Rsp, slot_off + 8, i as i32);
                        let is_ov = (is_ov_mask & (1u8 << i)) != 0;
                        if !is_ov {
                            self.a.mov_rm64(Reg::Rax, Reg::Rdx, offs[i] as i32);
                        } else {
                            let ov_idx = offs[i] as i32;
                            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, cold_miss);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a
                                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                            self.a.cmp_ri(Reg::Rcx, ov_idx);
                            self.a.jcc(Cc::Be, cold_miss);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, ov_idx * 8);
                        }
                        if i + 1 < n {
                            self.a.jmp(done);
                        }
                    }
                    self.a.bind_label(done);
                    self.store_reg_raw(dst, Reg::Rax);
                } else {
                    match mono_fast {
                        MonoGetFast::OwnInline {
                            shape,
                            byte_off,
                            adaptive,
                        } => {
                            if let Some((slot_off, _, cache_ov)) = start_group_slot {
                                debug_assert!(
                                    self.cse_group_arena_idx < self.slab_layout.n_cse_group
                                );
                                let gidx = self.cse_group_arena_idx;
                                let goff = self.cse_group_cell_off(gidx);
                                self.cse_group_arena_idx += 1;
                                let sref = self.shape_ref_for_preseed(shape);
                                cse_group_cell_off = Some(goff);
                                self.pending_cse_groups.push((pc, gidx, sref));
                                self.emit_load_ic_ptr(Reg::R8, goff);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                                if let Some(max_ov_idx) = cache_ov {
                                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                    self.a.cmp32_ri(Reg::Rax, -1);
                                    self.a.jcc(Cc::E, cold_miss);
                                    self.a.shl_ri(Reg::Rax, 4);
                                    self.a
                                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                    self.a.cmp_ri(Reg::Rcx, max_ov_idx as i32);
                                    self.a.jcc(Cc::Be, cold_miss);
                                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                    self.a.mov_mr64(Reg::Rsp, slot_off + 8, Reg::Rax);
                                } else {
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                }
                            } else if adaptive {
                                // Large (>= 6 props) object: 1-load self-adaptive `mono_shape` check!
                                self.emit_load_ic_ptr(Reg::R8, cell_off);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 72);
                                self.a.jcc(Cc::Ne, cold_miss);
                            } else {
                                // Compact (< 6 props) object: 3-instruction zero-cell-load hot path!
                                self.emit_cmp_shape_mem(Reg::Rdx, 0, shape, Reg::R8);
                                self.a.jcc(Cc::Ne, cold_miss);
                            }
                            self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::OwnOverflow {
                            shape,
                            ov_idx,
                            byte_off,
                        } => {
                            // Straight-line self-adaptive overflow slot load (+ optional ov_data_ptr CSE cache!)
                            if start_group_slot.is_some() {
                                debug_assert!(
                                    self.cse_group_arena_idx < self.slab_layout.n_cse_group
                                );
                                let gidx = self.cse_group_arena_idx;
                                let goff = self.cse_group_cell_off(gidx);
                                self.cse_group_arena_idx += 1;
                                let sref = self.shape_ref_for_preseed(shape);
                                cse_group_cell_off = Some(goff);
                                self.pending_cse_groups.push((pc, gidx, sref));
                                self.emit_load_ic_ptr(Reg::R8, goff);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                            } else {
                                self.emit_load_ic_ptr(Reg::R8, cell_off);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 72);
                                self.a.jcc(Cc::Ne, cold_miss);
                            }
                            let check_ov_idx = start_group_slot
                                .and_then(|(_, _, c)| c)
                                .map_or(ov_idx, |m| m.max(ov_idx));
                            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, cold_miss);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a
                                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                            self.a.cmp_ri(Reg::Rcx, check_ov_idx as i32);
                            self.a.jcc(Cc::Be, cold_miss);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                            if let Some((slot_off, _, cache_ov)) = start_group_slot {
                                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                if cache_ov.is_some() {
                                    self.a.mov_mr64(Reg::Rsp, slot_off + 8, Reg::Rax);
                                }
                            }
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::ProtoInline {
                            shape,
                            proto_oid,
                            enc,
                            byte_off,
                        } => {
                            // Straight-line self-adaptive prototype inline load
                            self.check_share_oid(proto_oid);
                            if let Some((slot_off, _, cache_ov)) = start_group_slot {
                                debug_assert!(
                                    self.cse_group_arena_idx < self.slab_layout.n_cse_group
                                );
                                let gidx = self.cse_group_arena_idx;
                                let goff = self.cse_group_cell_off(gidx);
                                self.cse_group_arena_idx += 1;
                                let sref = self.shape_ref_for_preseed(shape);
                                cse_group_cell_off = Some(goff);
                                self.pending_cse_groups.push((pc, gidx, sref));
                                self.emit_load_ic_ptr(Reg::R8, goff);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.emit_cmp_proto_epoch(
                                    Reg::Rcx,
                                    Reg::R8,
                                    self.plan.snapshot_proto_epoch,
                                );
                                self.a.jcc(Cc::Ne, cold_miss);
                                if let Some(max_ov_idx) = cache_ov {
                                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                    self.a.cmp32_ri(Reg::Rax, -1);
                                    self.a.jcc(Cc::E, cold_miss);
                                    self.a.shl_ri(Reg::Rax, 4);
                                    self.a
                                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                    self.a.cmp_ri(Reg::Rcx, max_ov_idx as i32);
                                    self.a.jcc(Cc::Be, cold_miss);
                                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                    self.a.mov_mr64(Reg::Rsp, slot_off + 8, Reg::Rax);
                                } else {
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                }
                            } else {
                                self.emit_load_ic_ptr(Reg::R8, cell_off);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                                self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                                self.a.jcc(Cc::Ne, cold_miss);
                            }
                            self.a.mov_r_imm32(Reg::Rax, proto_oid);
                            self.a.shl_ri(Reg::Rax, 6);
                            self.a.add_rr(Reg::Rax, Reg::R12);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::ProtoOverflow {
                            shape,
                            proto_oid,
                            enc,
                            ov_idx,
                            byte_off,
                        } => {
                            // Straight-line self-adaptive prototype overflow load
                            self.check_share_oid(proto_oid);
                            if let Some((slot_off, _, cache_ov)) = start_group_slot {
                                debug_assert!(
                                    self.cse_group_arena_idx < self.slab_layout.n_cse_group
                                );
                                let gidx = self.cse_group_arena_idx;
                                let goff = self.cse_group_cell_off(gidx);
                                self.cse_group_arena_idx += 1;
                                let sref = self.shape_ref_for_preseed(shape);
                                cse_group_cell_off = Some(goff);
                                self.pending_cse_groups.push((pc, gidx, sref));
                                self.emit_load_ic_ptr(Reg::R8, goff);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.emit_cmp_proto_epoch(
                                    Reg::Rcx,
                                    Reg::R8,
                                    self.plan.snapshot_proto_epoch,
                                );
                                self.a.jcc(Cc::Ne, cold_miss);
                                if let Some(max_ov_idx) = cache_ov {
                                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                    self.a.cmp32_ri(Reg::Rax, -1);
                                    self.a.jcc(Cc::E, cold_miss);
                                    self.a.shl_ri(Reg::Rax, 4);
                                    self.a
                                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                    self.a.cmp_ri(Reg::Rcx, max_ov_idx as i32);
                                    self.a.jcc(Cc::Be, cold_miss);
                                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                    self.a.mov_mr64(Reg::Rsp, slot_off + 8, Reg::Rax);
                                } else {
                                    self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                                }
                            } else {
                                self.emit_load_ic_ptr(Reg::R8, cell_off);
                                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                                self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                                self.a.jcc(Cc::Ne, cold_miss);
                            }
                            self.a.mov_r_imm32(Reg::Rax, proto_oid);
                            self.a.shl_ri(Reg::Rax, 6);
                            self.a.add_rr(Reg::Rax, Reg::R12);
                            self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                            self.a.cmp32_ri(Reg::Rax, -1);
                            self.a.jcc(Cc::E, cold_miss);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a
                                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                            self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                            self.a.jcc(Cc::Be, cold_miss);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                            self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::Missing => {
                            // Self-adaptive monomorphic negative lookup (`undefined`, 0 thunk call!)
                            self.emit_load_ic_ptr(Reg::R8, cell_off);
                            self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                            self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.cmp_m32_i(Reg::R8, 32, PROP_STUB_MISSING as i32);
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::PolyOwn { count, entries } => {
                            // Fast speculative direct-branch hot 2..3-way polymorphic own load
                            let n = count as usize;
                            self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                            let mut uniq: [(bool, u32, i32, Label); 3] = [(false, 0, 0, done); 3];
                            let mut uniq_n = 0usize;
                            let mut etgt = [0usize; 3];
                            for i in 0..n {
                                let e = entries[i];
                                if let Some(u) = (0..uniq_n).find(|&u| {
                                    uniq[u].0 == e.is_ov
                                        && uniq[u].1 == e.ov_idx
                                        && uniq[u].2 == e.byte_off
                                }) {
                                    etgt[i] = u;
                                } else {
                                    let lbl = self.a.create_label();
                                    uniq[uniq_n] = (e.is_ov, e.ov_idx, e.byte_off, lbl);
                                    etgt[i] = uniq_n;
                                    uniq_n += 1;
                                }
                            }
                            for i in 0..n {
                                self.emit_cmp_shape_reg(Reg::R9, entries[i].shape, Reg::R8);
                                self.a.jcc(Cc::E, uniq[etgt[i]].3);
                            }
                            self.a.jmp(cold_miss);
                            for u in 0..uniq_n {
                                let (is_ov, ov_idx, byte_off, lbl) = uniq[u];
                                self.a.bind_label(lbl);
                                if !is_ov {
                                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                                } else {
                                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                    self.a.cmp32_ri(Reg::Rax, -1);
                                    self.a.jcc(Cc::E, cold_miss);
                                    self.a.shl_ri(Reg::Rax, 4);
                                    self.a
                                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                                    self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                    self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                                    self.a.jcc(Cc::Be, cold_miss);
                                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                                    self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                                }
                                if u + 1 < uniq_n {
                                    self.a.jmp(done);
                                }
                            }
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);
                        }
                        MonoGetFast::None => {
                            // Standard compact 4-way IC Way 0 inline hot path (0 extra bytes/labels
                            // on cold unprofiled functions like `mega300`/`helper0..7`, + 21-byte
                            // shared `get_way0_ext_thunk` stub on warm polymorphic sites!).
                            let way0_ext = if prop_ic.state != 0
                                && self.cold_thunks.get_way0_ext_thunk != 0
                            {
                                Some(self.a.create_label())
                            } else {
                                None
                            };

                            self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                            self.emit_load_ic_ptr(Reg::R8, cell_off);
                            self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                            self.a.jcc(Cc::Ne, cold_miss);
                            self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                            self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                            self.a.jcc(Cc::Ne, way0_ext.unwrap_or(cold_miss));
                            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                            if let Some(try_str) = shared_str_fallback {
                                self.a.jmp(done);
                                self.a.bind_label(try_str);
                                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.emit_load_ic_ptr(Reg::R8, cell_off);
                                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                                self.a.cmp_rm64(Reg::Rcx, Reg::R8, 64);
                                self.a.jcc(Cc::Ne, cold_miss);
                                self.a.mov_rm64(Reg::Rax, Reg::R8, 56);
                            }
                            self.a.bind_label(done);
                            self.store_reg_raw(dst, Reg::Rax);

                            if let Some(ext_lbl) = way0_ext {
                                self.a.enter_cold();
                                self.a.bind_label(ext_lbl);
                                self.a.mov_r_imm64(
                                    Reg::R11,
                                    self.cold_thunks.get_way0_ext_thunk as u64,
                                );
                                self.a.call_r(Reg::R11);
                                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                                self.a.jcc(Cc::E, done);
                                self.a.jmp(cold_miss);
                                self.a.leave_cold();
                            }
                        }
                    }
                }
            }

            // ---- Compact shared-thunk cold stub (~52 B vs ~750 B previously!) ----
            self.a.enter_cold();
            self.a.bind_label(cold_miss);
            if is_cse_use {
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
            }
            if let Some((slot_off, _, cache_ov)) = start_group_slot {
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                if cache_ov.is_some() {
                    self.a.mov_mi64_sext(Reg::Rsp, slot_off + 8, 0);
                }
            }
            if let Some(goff) = cse_group_cell_off {
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // Rsi already holds canonical `obj_bits` on StartGroup cold_miss!
                self.emit_load_ic_ptr(Reg::Rdx, goff);
                self.a
                    .call_abs(loop_try_heal_cse_group as *const () as usize);
                // Reload canonical `obj_bits` into Rsi (cold-safe!).
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
            }
            let can_site_unwind = self.inline_stack.is_empty()
                && !self.chunk.is_derived_ctor
                && !self
                    .plan
                    .virtual_match_or_sroa_live_pcs
                    .get(pc)
                    .copied()
                    .unwrap_or(false);
            let packed_ic_flags: u32 = (ic_idx as u32)
                | if is_special_prop {
                    GET_PROP_FLAG_SPECIAL
                } else {
                    0
                }
                | if atom == atoms::LENGTH {
                    GET_PROP_FLAG_LENGTH
                } else {
                    0
                }
                | if can_site_unwind {
                    GET_PROP_FLAG_UNWINDABLE
                } else {
                    0
                };
            self.emit_load_ic_ptr(Reg::R8, cell_off);
            self.a.mov_r_imm32(Reg::Rdx, packed_ic_flags);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
            self.a.mov_r_imm32(Reg::R9, atom.0);
            if self.cold_thunks.get_prop_thunk != 0 {
                self.a
                    .mov_r_imm64(Reg::R11, self.cold_thunks.get_prop_thunk as u64);
                self.a.call_r(Reg::R11);
                if can_site_unwind {
                    self.has_prepared_gc_unwind = true;
                }
                if self.has_any_slow_clear(pc, 0) {
                    if use_cached_self_nop {
                        let skip_clear = self.a.create_label();
                        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, skip_clear);
                        self.a.cmp32_ri(Reg::Rdx, 1);
                        self.a.jcc(Cc::E, self.exc_lbl);
                        self.emit_clear_cse_and_inline_on_slow(pc);
                        self.a.bind_label(skip_clear);
                    } else {
                        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, done);
                        self.a.cmp32_ri(Reg::Rdx, 1);
                        self.a.jcc(Cc::E, self.exc_lbl);
                        self.emit_clear_cse_and_inline_on_slow(pc);
                    }
                } else {
                    self.a.cmp32_ri(Reg::Rdx, 1);
                    self.a.jcc(Cc::E, self.exc_lbl);
                }
            } else {
                self.emit_clear_cse_and_inline_on_slow(pc);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                if can_site_unwind {
                    self.has_prepared_gc_unwind = true;
                    self.a
                        .call_abs(loop_get_prop_fill_ic_unwindable as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc_or_gc(Reg::Rax);
                } else {
                    self.a
                        .call_abs(loop_get_prop_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
            }
            if use_cached_self_nop {
                self.store_reg_raw(dst, Reg::Rax);
            }
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_set_prop(&mut self, pc: usize, obj_reg: u16, val_reg: u16, ic_idx: u16) {
            debug_assert!(self.set_arena_idx < self.slab_layout.n_set);
            let set_cell_idx = self.set_arena_idx;
            let cell_off = self.set_cell_off(set_cell_idx);
            self.set_arena_idx += 1;

            let prop_ic = self.active_chunk().prop_ic_or_empty(ic_idx as usize);
            let atom = prop_ic.atom;
            #[derive(Clone, Copy)]
            enum SetCseFast {
                None,
                Overflow { slot_off: i32, byte_off: i32 },
                Inline { slot_off: i32, byte_off: i32 },
            }
            let (set_slow_clear_base, set_cse_fast) = match self.active_cse_op(pc) {
                CseSlotOp::SetPropFastPreserve {
                    clear_mask_on_slow,
                    kind: KnownSlotKind::OwnOverflow { byte_off, .. },
                    cse_slot: Some(slot),
                    ov_ptr_cached: true,
                    ..
                } => (
                    clear_mask_on_slow,
                    SetCseFast::Overflow {
                        slot_off: self.cse_off + (slot as i32) * 16,
                        byte_off,
                    },
                ),
                CseSlotOp::SetPropFastPreserve {
                    clear_mask_on_slow,
                    kind: KnownSlotKind::OwnInline { byte_off },
                    cse_slot: Some(slot),
                    ..
                } => (
                    clear_mask_on_slow,
                    SetCseFast::Inline {
                        slot_off: self.cse_off + (slot as i32) * 16,
                        byte_off,
                    },
                ),
                CseSlotOp::SetPropFastPreserve {
                    clear_mask_on_slow, ..
                } => (clear_mask_on_slow, SetCseFast::None),
                _ => (0, SetCseFast::None),
            };
            let set_slow_clear = set_slow_clear_base | self.active_slow_clear_mask(pc);
            #[derive(Clone, Copy)]
            struct PolySetOwnEntry {
                shape: u32,
                is_ov: bool,
                ov_idx: u32,
                byte_off: i32,
            }
            #[derive(Clone, Copy)]
            enum MonoSetFast {
                None,
                OwnInline {
                    shape: u32,
                    byte_off: i32,
                    adaptive: bool,
                },
                OwnOverflow {
                    ov_idx: u32,
                    byte_off: i32,
                },
                TransitionInline {
                    old_shape: u32,
                    new_shape: u32,
                    slot: u16,
                    byte_off: i32,
                },
                PolyOwn {
                    count: u8,
                    entries: [PolySetOwnEntry; 3],
                },
            }
            let mut mono_set = MonoSetFast::None;
            let set_hint_shape_opt = if prop_ic.state == 0 && self.inline_stack.is_empty() {
                self.plan
                    .cold_prop_shape_hint
                    .get(pc)
                    .copied()
                    .filter(|&s| s != u32::MAX)
            } else {
                None
            };
            if let Some(hint_sh) = set_hint_shape_opt {
                if let Some(sh) = self.vm.heap.shapes.shapes.get(hint_sh as usize) {
                    if !sh.may_have_own_accessor(atom) {
                        if let Some(slot) = sh.lookup(atom) {
                            if sh.is_writable(slot) {
                                let sref = self.shape_ref_for_preseed(hint_sh);
                                if (slot as usize) < INLINE_SLOTS {
                                    let byte_off = 16 + (slot as i32) * 8;
                                    let adaptive = sh.prop_order.len() >= INLINE_SLOTS;
                                    mono_set = MonoSetFast::OwnInline {
                                        shape: hint_sh,
                                        byte_off,
                                        adaptive,
                                    };
                                    self.slab_layout.inits.push(SlabCellInit::SetMonoEnc {
                                        idx: set_cell_idx,
                                        mono_enc: byte_off as u32,
                                    });
                                    self.slab_layout.inits.push(SlabCellInit::SetMru {
                                        idx: set_cell_idx,
                                        shape: sref,
                                        new_shape: sref,
                                        off: byte_off as u32,
                                        use_proto_epoch: false,
                                    });
                                } else {
                                    let ov_idx = (slot as usize - INLINE_SLOTS) as u32;
                                    let byte_off = (ov_idx * 8) as i32;
                                    let enc = 0x8000_0000 | (ov_idx * 8);
                                    mono_set = MonoSetFast::OwnOverflow { ov_idx, byte_off };
                                    self.slab_layout.inits.push(SlabCellInit::SetMonoEnc {
                                        idx: set_cell_idx,
                                        mono_enc: enc,
                                    });
                                    self.slab_layout.inits.push(SlabCellInit::SetMru {
                                        idx: set_cell_idx,
                                        shape: sref,
                                        new_shape: sref,
                                        off: enc,
                                        use_proto_epoch: false,
                                    });
                                }
                            }
                        }
                    }
                }
            } else if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.may_have_own_accessor(atom)
                    && sh.lookup(atom) == Some(prop_ic.slot)
                    && sh.is_writable(prop_ic.slot)
                {
                    let sref = self.shape_ref_for_preseed(prop_ic.shape_id);
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        let adaptive = sh.prop_order.len() >= INLINE_SLOTS;
                        mono_set = MonoSetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                            adaptive,
                        };
                        self.slab_layout.inits.push(SlabCellInit::SetMonoEnc {
                            idx: set_cell_idx,
                            mono_enc: byte_off as u32,
                        });
                        self.slab_layout.inits.push(SlabCellInit::SetMru {
                            idx: set_cell_idx,
                            shape: sref,
                            new_shape: sref,
                            off: byte_off as u32,
                            use_proto_epoch: false,
                        });
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_set = MonoSetFast::OwnOverflow { ov_idx, byte_off };
                        self.slab_layout.inits.push(SlabCellInit::SetMonoEnc {
                            idx: set_cell_idx,
                            mono_enc: enc,
                        });
                        self.slab_layout.inits.push(SlabCellInit::SetMru {
                            idx: set_cell_idx,
                            shape: sref,
                            new_shape: sref,
                            off: enc,
                            use_proto_epoch: false,
                        });
                    }
                }
            } else if prop_ic.state == 2
                && prop_ic.shape_id != u32::MAX
                && prop_ic.target_shape_id != u32::MAX
            {
                let old_sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                let new_sh = self.vm.heap.shapes.get(prop_ic.target_shape_id);
                if !old_sh.may_have_own_accessor(atom)
                    && !new_sh.may_have_own_accessor(atom)
                    && old_sh.proto == new_sh.proto
                    && old_sh.lookup(atom).is_none()
                    && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
                    && new_sh.lookup(atom) == Some(prop_ic.slot)
                    && (prop_ic.slot as usize) == old_sh.prop_order.len()
                    && new_sh.is_writable(prop_ic.slot)
                    && proto_chain_clean_for_transition(self.vm, prop_ic.shape_id, atom)
                {
                    let old_ref = self.shape_ref_for_preseed(prop_ic.shape_id);
                    let new_ref = self.shape_ref_for_preseed(prop_ic.target_shape_id);
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        let enc = 0x4000_0000 | (byte_off as u32);
                        self.slab_layout.inits.push(SlabCellInit::SetMru {
                            idx: set_cell_idx,
                            shape: old_ref,
                            new_shape: new_ref,
                            off: enc,
                            use_proto_epoch: true,
                        });
                        mono_set = MonoSetFast::TransitionInline {
                            old_shape: prop_ic.shape_id,
                            new_shape: prop_ic.target_shape_id,
                            slot: prop_ic.slot,
                            byte_off,
                        };
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let enc = 0xC000_0000 | (ov_idx * 8);
                        self.slab_layout.inits.push(SlabCellInit::SetMru {
                            idx: set_cell_idx,
                            shape: old_ref,
                            new_shape: new_ref,
                            off: enc,
                            use_proto_epoch: true,
                        });
                    }
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                let mut poly_entries = [PolySetOwnEntry {
                    shape: 0,
                    is_ov: false,
                    ov_idx: 0,
                    byte_off: 0,
                }; 3];
                let mut poly_n = 0usize;
                let mut poly_clean = n >= 2 && n <= 3;
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX || e.kind != 1 {
                        poly_clean = false;
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if !sh.may_have_own_accessor(atom)
                        && sh.lookup(atom) == Some(e.slot)
                        && sh.is_writable(e.slot)
                    {
                        let (enc, is_ov, ov_idx, byte_off) = if (e.slot as usize) < INLINE_SLOTS {
                            let bo = 16 + (e.slot as i32) * 8;
                            (bo as u32, false, 0u32, bo)
                        } else {
                            let oi = ((e.slot as usize) - INLINE_SLOTS) as u32;
                            let bo = (oi * 8) as i32;
                            (0x8000_0000 | (oi * 8), true, oi, bo)
                        };
                        let sref = self.shape_ref_for_preseed(e.shape_id);
                        self.slab_layout.inits.push(SlabCellInit::SetMru {
                            idx: set_cell_idx,
                            shape: sref,
                            new_shape: sref,
                            off: enc,
                            use_proto_epoch: false,
                        });
                        if poly_clean && poly_n < 3 {
                            poly_entries[poly_n] = PolySetOwnEntry {
                                shape: e.shape_id,
                                is_ov,
                                ov_idx,
                                byte_off,
                            };
                            poly_n += 1;
                        }
                    } else {
                        poly_clean = false;
                    }
                }
                if poly_clean && poly_n == n {
                    mono_set = MonoSetFast::PolyOwn {
                        count: poly_n as u8,
                        entries: poly_entries,
                    };
                }
            }

            // ONLY 2 labels per `Op::SetProp` site (down from 12!) — shared `set_prop_thunk`
            // handles Ways 0..3, shape transitions, overflow stores, L1 write barrier, & C fill!
            let cold_miss = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            self.load_reg_canon(Reg::Rdx, val_reg, Reg::Rcx);

            match set_cse_fast {
                SetCseFast::Overflow { slot_off, byte_off } => {
                    // Ultra-fast CSE overflow-pointer-cached store (0 tag/shape/overflow-header chases!)
                    self.a.mov_rm64(Reg::Rax, Reg::Rsp, slot_off);
                    self.a.test_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, cold_miss);
                    self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
                    self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, slot_off + 8);
                    self.a.mov_mr64(Reg::Rcx, byte_off, Reg::Rdx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                SetCseFast::Inline { slot_off, byte_off } => {
                    // Ultra-fast CSE inline-slot store (0 tag/oid/shape checks!)
                    self.a.mov_rm64(Reg::Rax, Reg::Rsp, slot_off);
                    self.a.test_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, cold_miss);
                    self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
                    self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                SetCseFast::None => {
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, cold_miss);

            self.a.mov32_rr(Reg::Rax, Reg::Rsi);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            // Fast path for `re.lastIndex = i32 >= 0` on clean `ObjKind::RegExp` (zero `set_prop_ic_at`!)
            if atom == atoms::LAST_INDEX {
                let not_re = self.a.create_label();
                self.a.cmp_m8_i(Reg::Rax, 4, ObjKind::RegExp as u8);
                self.a.jcc(Cc::Ne, not_re);
                self.emit_cmp_shape_mem(Reg::Rax, 0, self.vm.heap.regexp_root_shape, Reg::R8);
                self.a.jcc(Cc::Ne, cold_miss);
                self.a.test_m8_i(Reg::Rax, 5, FLAG_FROZEN | FLAG_HAS_OWN_META);
                self.a.jcc(Cc::Ne, cold_miss);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, cold_miss);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, cold_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov32_rr(Reg::Rsi, Reg::Rsi); // arg2: oid
                // arg3: Rdx already holds val_bits!
                self.a
                    .call_abs(loop_set_regexp_last_index as *const () as usize);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, done);
                self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
                self.load_reg_canon(Reg::Rdx, val_reg, Reg::Rcx);
                self.a.jmp(cold_miss);
                self.a.bind_label(not_re);
            }
            self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
            self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
            self.a.jcc(Cc::Ne, cold_miss);

            match mono_set {
                MonoSetFast::OwnInline {
                    shape,
                    byte_off,
                    adaptive,
                } => {
                    if adaptive {
                        // Large (>= 6 props) object: 1-load self-adaptive `mono_shape` check!
                        self.emit_load_ic_ptr(Reg::R8, cell_off);
                        self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                        self.a.cmp_rm32(Reg::R9, Reg::R8, 56);
                        self.a.jcc(Cc::Ne, cold_miss);
                    } else {
                        // Compact (< 6 props) object: 0-cell-load direct shape compare!
                        self.emit_cmp_shape_mem(Reg::Rax, 0, shape, Reg::R8);
                        self.a.jcc(Cc::Ne, cold_miss);
                    }
                    self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                MonoSetFast::OwnOverflow { ov_idx, byte_off } => {
                    // 1-load self-adaptive `mono_shape` overflow overwrite (`S_old -> S_new`)!
                    self.emit_load_ic_ptr(Reg::R8, cell_off);
                    self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 56);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                    self.a.cmp32_ri(Reg::Rcx, -1);
                    self.a.jcc(Cc::E, cold_miss);
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rcx, Reg::R8);
                    self.a.mov_rm64(Reg::R8, Reg::Rcx, 8);
                    self.a.cmp_ri(Reg::R8, ov_idx as i32);
                    self.a.jcc(Cc::Be, cold_miss);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rcx, 0);
                    self.a.mov_mr64(Reg::Rcx, byte_off, Reg::Rdx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                MonoSetFast::TransitionInline {
                    old_shape,
                    new_shape,
                    slot,
                    byte_off,
                } => {
                    // Ultra-fast straight-line monomorphic inline shape transition on hot page!
                    self.emit_cmp_shape_mem(Reg::Rax, 0, old_shape, Reg::R8);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.emit_cmp_proto_epoch(Reg::Rcx, Reg::R8, self.plan.snapshot_proto_epoch);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                    self.emit_store_shape_mem(Reg::Rax, 0, new_shape, Reg::R8);
                    self.a.mov_r_imm32(Reg::Rcx, (slot as u32) + 1);
                    self.a.mov_mr16(Reg::Rax, 6, Reg::Rcx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                MonoSetFast::PolyOwn { count, entries } => {
                    // Direct-branch hot 2..3-way polymorphic writable own store (skips `set_prop_thunk`!)
                    let n = count as usize;
                    let wb_lbl = self.a.create_label();
                    self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                    let mut uniq: [(bool, u32, i32, Label); 3] = [(false, 0, 0, wb_lbl); 3];
                    let mut uniq_n = 0usize;
                    let mut etgt = [0usize; 3];
                    for i in 0..n {
                        let e = entries[i];
                        if let Some(u) = (0..uniq_n).find(|&u| {
                            uniq[u].0 == e.is_ov
                                && uniq[u].1 == e.ov_idx
                                && uniq[u].2 == e.byte_off
                        }) {
                            etgt[i] = u;
                        } else {
                            let lbl = self.a.create_label();
                            uniq[uniq_n] = (e.is_ov, e.ov_idx, e.byte_off, lbl);
                            etgt[i] = uniq_n;
                            uniq_n += 1;
                        }
                    }
                    for i in 0..n {
                        self.emit_cmp_shape_reg(Reg::R9, entries[i].shape, Reg::R8);
                        self.a.jcc(Cc::E, uniq[etgt[i]].3);
                    }
                    self.a.jmp(cold_miss);
                    for u in 0..uniq_n {
                        let (is_ov, ov_idx, byte_off, lbl) = uniq[u];
                        self.a.bind_label(lbl);
                        if !is_ov {
                            self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                        } else {
                            self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                            self.a.cmp32_ri(Reg::Rcx, -1);
                            self.a.jcc(Cc::E, cold_miss);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rcx, Reg::R8);
                            self.a.mov_rm64(Reg::R8, Reg::Rcx, 8);
                            self.a.cmp_ri(Reg::R8, ov_idx as i32);
                            self.a.jcc(Cc::Be, cold_miss);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rcx, 0);
                            self.a.mov_mr64(Reg::Rcx, byte_off, Reg::Rdx);
                        }
                        if u + 1 < uniq_n {
                            self.a.jmp(wb_lbl);
                        }
                    }
                    self.a.bind_label(wb_lbl);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
                MonoSetFast::None => {
                    // Compact 4-way LoopSetPropIcCell Way 0 inline overwrite (0 extra cold bytes/labels;
                    // `set_prop_thunk` returns `Eax = 0` on Way 0..3 / `SetPropStubEntry` overwrites so
                    // active `BB-ShapeCSE` slots stay 100% preserved!).
                    self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                    self.emit_load_ic_ptr(Reg::R8, cell_off);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 32);
                    self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                    self.a.jcc(Cc::Ne, cold_miss);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                    self.emit_write_barrier_for_val(
                        val_reg,
                        Reg::Rsi,
                        Reg::Rdx,
                        Reg::Rcx,
                        Reg::Rax,
                        Reg::R8,
                    );
                    self.a.bind_label(done);
                }
            }
                }
            }

            // ---- Compact shared-thunk cold stub (~45 B vs ~450 B previously!) ----
            self.a.enter_cold();
            self.a.bind_label(cold_miss);
            // RSI = obj_bits, RDX = val_bits ALREADY intact across hot path!
            let can_site_unwind = self.inline_stack.is_empty()
                && !self.chunk.is_derived_ctor
                && !self
                    .plan
                    .virtual_match_or_sroa_live_pcs
                    .get(pc)
                    .copied()
                    .unwrap_or(false);
            let packed_atom_ic: u64 = ((atom.0 as u64) << 32)
                | (ic_idx as u64)
                | if can_site_unwind {
                    SET_PROP_FLAG_UNWINDABLE as u64
                } else {
                    0
                };
            self.a.mov_r_imm64(Reg::Rcx, packed_atom_ic);
            self.a.mov_r_imm64(Reg::R8, self.site_val(pc));
            self.emit_load_ic_ptr(Reg::R9, cell_off);
            if self.cold_thunks.set_prop_thunk != 0 {
                self.a
                    .mov_r_imm64(Reg::R11, self.cold_thunks.set_prop_thunk as u64);
                self.a.call_r(Reg::R11);
                if can_site_unwind {
                    self.has_prepared_gc_unwind = true;
                }
                if self.has_any_slow_clear(pc, set_slow_clear) {
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, done);
                    self.a.cmp32_ri(Reg::Rax, 1);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.emit_clear_cse_mask(set_slow_clear);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                } else {
                    self.a.cmp32_ri(Reg::Rax, 1);
                    self.a.jcc(Cc::E, self.exc_lbl);
                }
            } else {
                self.emit_clear_cse_mask(set_slow_clear);
                self.emit_clear_cse_and_inline_on_slow(pc);
                self.a.mov_r_imm32(Reg::Rcx, ic_idx as u32);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                if can_site_unwind {
                    self.has_prepared_gc_unwind = true;
                    self.a
                        .call_abs(loop_set_prop_fill_ic_unwindable as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc_or_gc(Reg::Rax);
                } else {
                    self.a
                        .call_abs(loop_set_prop_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                }
            }
            self.a.jmp(done);
            self.a.leave_cold();
        }
    }

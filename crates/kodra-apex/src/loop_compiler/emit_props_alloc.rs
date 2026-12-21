impl<'a> LoopEmitter<'a> {
        fn emit_new_object(&mut self, dst: u16) {
            let refill = self.a.create_label();
            let have_free = self.a.create_label();
            let done = self.a.create_label();

            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);

            self.a.bind_label(have_free);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 4, 0);

            self.a.mov_rr(Reg::R8, Reg::Rdx);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a
                .mov_rm32(Reg::Rax, Reg::Rbx, VM_PLAIN_ROOT_SHAPE_OFF);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R8, 8, -1);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            for slot_i in 0..INLINE_SLOTS {
                self.a
                    .mov_mr64(Reg::R8, (16 + slot_i * 8) as i32, Reg::Rax);
            }
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, have_free);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_new_object as *const () as usize);
            self.reload_objs_ptr();
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Inline CoW `Op::NewArray(0)` slab allocation (`extra = EMPTY_ARRAY_HEADER_ID = 0`):
        /// pops 1 `oid` from `vm.jit_free_buf`, writes `array_shape_id`, `ObjKind::Array`,
        /// `extra = 0`, `overflow = NO_OVERFLOW` with ZERO C-ABI call and ZERO `ArrayHeader` alloc!
        fn emit_new_empty_array(&mut self, dst: u16) {
            let refill = self.a.create_label();
            let have_free = self.a.create_label();
            let done = self.a.create_label();

            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);

            self.a.bind_label(have_free);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 4, 0);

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
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            for slot_i in 0..INLINE_SLOTS {
                self.a
                    .mov_mr64(Reg::R8, (16 + slot_i * 8) as i32, Reg::Rax);
            }
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, have_free);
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
                    .obj_sites
                    .get(site_idx)
                    .is_some_and(|s| s.keys.len() == count);
            if site_inline_ok {
                let pre_shape = cur_ch
                    .obj_sites
                    .get(site_idx)
                    .and_then(|site| {
                        let sid = site.cached_shape_id;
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
                        for (i, &k) in site.keys.iter().enumerate() {
                            if sh.lookup(k) != Some(i as u16) {
                                return None;
                            }
                        }
                        Some(sid)
                    })
                    .unwrap_or(u32::MAX);
                debug_assert!(self.obj_lit_arena_idx < self.obj_lit_arena_len);
                let cell =
                    unsafe { &mut *self.obj_lit_arena_ptr.add(self.obj_lit_arena_idx) };
                self.obj_lit_arena_idx += 1;
                cell.shape = pre_shape;
                let cell_ptr = (cell as *mut LoopObjLitIcCell) as usize;

                let resolve_shape = self.a.create_label();
                let have_shape = self.a.create_label();
                let refill = self.a.create_label();
                let have_free = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm32(Reg::R9, Reg::R8, 0);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, resolve_shape);

                self.a.bind_label(have_shape);
                self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, refill);

                self.a.bind_label(have_free);
                self.a.sub32_ri(Reg::Rax, 1);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
                self.a.mov_rm32_sib(Reg::Rdx, Reg::Rcx, Reg::Rax, 4, 0);

                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                if count > 0 {
                    self.a.mov_r_imm64(Reg::Rax, (count as u64) << 48);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                }
                self.a.mov_mr64(Reg::R8, 0, Reg::R9);
                self.a.mov_mi64_sext(Reg::R8, 8, -1);

                for i in 0..count {
                    self.load_reg_canon(Reg::Rax, base_reg + i as u16, Reg::Rcx);
                    self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                }
                if count < INLINE_SLOTS {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    for i in count..INLINE_SLOTS {
                        self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                    }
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
                    .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow);
                self.a.mov_rm64(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jmp(have_free);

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
            debug_assert!(self.prop_arena_idx < self.prop_arena_len);
            let cell_ref = unsafe { &mut *self.prop_arena_ptr.add(self.prop_arena_idx) };
            let cell_ptr = (cell_ref as *mut LoopPropIcCell) as usize;
            self.prop_arena_idx += 1;

            let prop_ic = self.active_chunk().prop_ics[ic_idx as usize];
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
                OwnInline { shape: u32, byte_off: i32 },
                OwnOverflow { shape: u32, ov_idx: u32, byte_off: i32 },
                ProtoInline { shape: u32, proto_oid: u32, enc: u32, byte_off: i32 },
                ProtoOverflow { shape: u32, proto_oid: u32, enc: u32, ov_idx: u32, byte_off: i32 },
                PolyOwn { count: u8, entries: [PolyOwnEntry; 3] },
            }
            let mut mono_fast = MonoGetFast::None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_fast = MonoGetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                        };
                        cell_ref.insert_mru(prop_ic.shape_id, byte_off as u32, u32::MAX, 0);
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_fast = MonoGetFast::OwnOverflow {
                            shape: prop_ic.shape_id,
                            ov_idx,
                            byte_off,
                        };
                        cell_ref.insert_mru(prop_ic.shape_id, enc, u32::MAX, 0);
                    }
                }
            } else if prop_ic.state == 3
                && !is_special_prop
                && prop_ic.shape_id != u32::MAX
                && prop_ic.proto_obj != u32::MAX
            {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor {
                    if let Some((poid, slot)) =
                        resolve_proto_slot_clean(self.vm, prop_ic.shape_id, atom)
                    {
                        if poid == prop_ic.proto_obj && slot == prop_ic.slot {
                            let enc = 0x4000_0000 | (slot as u32);
                            cell_ref.insert_mru(
                                prop_ic.shape_id,
                                enc,
                                poid,
                                self.vm.ic_valid_epoch,
                            );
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
                    if sh.has_own_accessor {
                        poly_clean = false;
                        continue;
                    }
                    if e.kind == 1 && sh.lookup(atom) == Some(e.slot) {
                        let (enc, is_ov, ov_idx, byte_off) = if (e.slot as usize) < INLINE_SLOTS {
                            let bo = 16 + (e.slot as i32) * 8;
                            (bo as u32, false, 0u32, bo)
                        } else {
                            let oi = ((e.slot as usize) - INLINE_SLOTS) as u32;
                            let bo = (oi * 8) as i32;
                            (0x8000_0000 | (oi * 8), true, oi, bo)
                        };
                        cell_ref.insert_mru(e.shape_id, enc, u32::MAX, 0);
                        if poly_clean && poly_n < 3 {
                            poly_entries[poly_n] = PolyOwnEntry {
                                shape: e.shape_id,
                                is_ov,
                                ov_idx,
                                byte_off,
                            };
                            poly_n += 1;
                        }
                    } else if e.kind == 3 && !is_special_prop && e.proto_obj != u32::MAX {
                        poly_clean = false;
                        if let Some((poid, slot)) =
                            resolve_proto_slot_clean(self.vm, e.shape_id, atom)
                        {
                            if poid == e.proto_obj && slot == e.slot {
                                cell_ref.insert_mru(
                                    e.shape_id,
                                    0x4000_0000 | (slot as u32),
                                    poid,
                                    self.vm.ic_valid_epoch,
                                );
                            }
                        }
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
            let mut start_group_slot: Option<(i32, bool)> = None;
            let mut start_poly_info: Option<(i32, u8, [u32; 3], u8, [u8; 3], bool)> = None;
            match cse_op {
                CseSlotOp::StartGroup {
                    slot,
                    shape_id,
                    require_plain_kind,
                    ..
                } => {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    if mono_shape == Some(shape_id) {
                        start_group_slot = Some((slot_off, require_plain_kind));
                    } else {
                        self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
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
                    start_group_slot = Some((slot_off, require_plain_kind));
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
                    ..
                } => Some((self.cse_off + (slot as i32) * 16, kind, needs_proto_epoch)),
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

            let not_obj = self.a.create_label();
            let cse_fallback = self.a.create_label();
            let try_ic0 = self.a.create_label();
            let try1 = self.a.create_label();
            let try2 = self.a.create_label();
            let try3 = self.a.create_label();
            let stub_probe = self.a.create_label();
            let stub_own = self.a.create_label();
            let stub_ov = self.a.create_label();
            let ov_hit = self.a.create_label();
            let proto_hits = [
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
            ];
            let check_proto_epoch = self.a.create_label();
            let getter_hit = self.a.create_label();
            let proto_ov = self.a.create_label();
            let neg_hit = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            let has_mono_fast = !matches!(mono_fast, MonoGetFast::None) || start_poly_info.is_some();
            let need_try_ic0 = has_mono_fast
                || use_group_info.is_some()
                || use_poly_info.is_some()
                || use_cached_info.is_some();

            if let Some((slot_off, src_reg)) = use_cached_info {
                // ---- Redundant Same-Object Same-Atom Value-CSE (`ev.meta.priority + ev.meta.source`!) ----
                // 3-instruction L1 reuse: ZERO tag/kind/shape check AND ZERO heap/overflow pointer chase!
                self.a.cmp_m64_i(Reg::Rsp, slot_off, 0);
                self.a.jcc(Cc::E, cse_fallback);
                self.load_reg_raw(Reg::Rax, src_reg);
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else if let Some((slot_off, count, is_ov_mask, offs)) = use_poly_info {
                // ---- Direct Speculative `UsePolyGroup` (0 tag/kind/shape checks, mixed inline/overflow!) ----
                let n = count as usize;
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cse_fallback);
                // Deduplicate identical `(is_ov, off)` pairs across the `n` ways!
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
                        this.a.jcc(Cc::E, cse_fallback);
                        this.a.shl_ri(Reg::Rax, 4);
                        this.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        this.a.add_rr(Reg::Rax, Reg::Rcx);
                        this.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        this.a.cmp_ri(Reg::Rcx, ov_idx);
                        this.a.jcc(Cc::Be, cse_fallback);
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
                    // Fallthrough directly into last way's target!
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
            } else if let Some((slot_off, kind, needs_proto_epoch)) = use_group_info {
                // ---- BB-ShapeCSE `UseGroup` 3–4 Instruction Hot Path! ----
                // Reuses the verified `&objects[oid]` pointer stored by `StartGroup` in the same
                // basic block / single-pred forward `else` — ZERO tag/kind/oid/shape/IC work!
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, cse_fallback);
                if needs_proto_epoch {
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a
                        .mov_r_imm64(Reg::R8, self.plan.snapshot_ic_valid_epoch);
                    self.a.cmp_rr(Reg::Rcx, Reg::R8);
                    self.a.jcc(Cc::Ne, cse_fallback);
                }
                match kind {
                    KnownSlotKind::OwnInline { byte_off } => {
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                    }
                    KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cse_fallback);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cse_fallback);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                    KnownSlotKind::ProtoInline {
                        proto_oid,
                        byte_off,
                    } => {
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
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, cse_fallback);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, cse_fallback);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                    }
                }
                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);
            } else {
                // RSI holds `obj` intact all the way to `slow`!
                self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a
                    .jcc(Cc::Ne, if atom != atoms::LENGTH { not_obj } else { slow });

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[oid]
                let need_plain = is_special_prop || start_group_slot.is_some_and(|(_, rp)| rp);
                if need_plain {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                }

                if let Some((slot_off, count, shapes, is_ov_mask, offs, _)) = start_poly_info {
                    // ---- Speculative Direct-Branch `StartPolyGroup` (mixed inline/overflow, 0 `shr32_cl`!) ----
                    let n = count as usize;
                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                    let wlbls = [
                        self.a.create_label(),
                        self.a.create_label(),
                        self.a.create_label(),
                    ];
                    for i in 0..n {
                        self.a.cmp32_ri(Reg::R9, shapes[i] as i32);
                        self.a.jcc(Cc::E, wlbls[i]);
                    }
                    self.a.jmp(try_ic0);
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
                            self.a.jcc(Cc::E, slow);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a
                                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                            self.a.cmp_ri(Reg::Rcx, ov_idx);
                            self.a.jcc(Cc::Be, slow);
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
                    MonoGetFast::OwnInline { shape, byte_off } => {
                        // Ultra-fast 3-instruction monomorphic inline slot hit (ZERO IC cell memory load!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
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
                        // Straight-line hot monomorphic overflow slot load (ZERO cold jumps, ZERO cell loads!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, slow);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, slow);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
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
                        // Straight-line hot monomorphic prototype inline load (ZERO cold jumps!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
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
                        // Straight-line hot monomorphic prototype overflow load (`this.next`/`this.eat`!)
                        self.a.cmp_m32_i(Reg::Rdx, 0, shape as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 48);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 16, enc as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        self.a.cmp_m32_i(Reg::R8, 32, proto_oid as i32);
                        self.a.jcc(Cc::Ne, try_ic0);
                        if let Some((slot_off, _)) = start_group_slot {
                            self.a.mov_mr64(Reg::Rsp, slot_off, Reg::Rdx);
                        }
                        self.a.mov_r_imm32(Reg::Rax, proto_oid);
                        self.a.shl_ri(Reg::Rax, 6);
                        self.a.add_rr(Reg::Rax, Reg::R12);
                        self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, slow);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                        self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                        self.a.jcc(Cc::Be, slow);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, byte_off);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                    MonoGetFast::PolyOwn { count, entries } => {
                        // Fast speculative direct-branch hot 2..3-way polymorphic own load
                        // (zero `cmove`/`shr32_cl` serial latency, deduplicates identical slots!).
                        let n = count as usize;
                        self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                        let mut uniq: [(bool, u32, i32, Label); 3] = [(false, 0, 0, done); 3];
                        let mut uniq_n = 0usize;
                        let mut etgt = [0usize; 3];
                        for i in 0..n {
                            let e = entries[i];
                            if let Some(u) = (0..uniq_n).find(|&u| {
                                uniq[u].0 == e.is_ov && uniq[u].1 == e.ov_idx && uniq[u].2 == e.byte_off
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
                            self.a.cmp32_ri(Reg::R9, entries[i].shape as i32);
                            self.a.jcc(Cc::E, uniq[etgt[i]].3);
                        }
                        self.a.jmp(try_ic0);
                        for u in 0..uniq_n {
                            let (is_ov, ov_idx, byte_off, lbl) = uniq[u];
                            self.a.bind_label(lbl);
                            if !is_ov {
                                self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                            } else {
                                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                                self.a.cmp32_ri(Reg::Rax, -1);
                                self.a.jcc(Cc::E, slow);
                                self.a.shl_ri(Reg::Rax, 4);
                                self.a
                                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                                self.a.add_rr(Reg::Rax, Reg::Rcx);
                                self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                                self.a.cmp_ri(Reg::Rcx, ov_idx as i32);
                                self.a.jcc(Cc::Be, slow);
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
                        // Standard 4-way IC Way 0 hot path (straight-line fallthrough!)
                        self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                        self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                        self.a.jcc(Cc::Ne, try1);
                        self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                        self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                        self.a.jcc(Cc::Ne, proto_hits[0]);
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                        self.a.bind_label(done);
                        self.store_reg_raw(dst, Reg::Rax);
                    }
                }
                }
            }

            // ---- Cold section ----
            self.a.enter_cold();

            if use_group_info.is_some() || use_poly_info.is_some() || use_cached_info.is_some() {
                // `UseGroup` cold fallback: load obj_reg (inline canon!), validate TAG_OBJ + kind,
                // then fall directly into the standard 4-way IC + PropStubCache + slow path!
                self.a.bind_label(cse_fallback);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a
                    .jcc(Cc::Ne, if atom != atoms::LENGTH { not_obj } else { slow });
                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12);
                if is_special_prop {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                }
                self.a.jmp(try_ic0);
            }

            // Inline `TAG_STR` prototype property hit (`str.charCodeAt`, `str.slice`, `str.indexOf`, etc.!)
            if atom != atoms::LENGTH {
                self.a.bind_label(not_obj);
                if let Some((slot_off, _)) = start_group_slot {
                    self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                }
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 64); // cell.str_epoch
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(Reg::Rax, Reg::R8, 56); // cell.str_val
                self.a.jmp(done);
            }

            if need_try_ic0 {
                self.a.bind_label(try_ic0);
                if let Some((slot_off, _)) = start_group_slot {
                    self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
                }
                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[0]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                self.a.jmp(done);
            }

            let next_lbls = [try1, try2, try3, stub_probe];
            for w in 1..4 {
                if w == 1 {
                    self.a.bind_label(try1);
                } else if w == 2 {
                    self.a.bind_label(try2);
                } else {
                    self.a.bind_label(try3);
                }
                self.a.cmp_rm32(Reg::R9, Reg::R8, (w * 4) as i32);
                self.a.jcc(Cc::Ne, next_lbls[w]);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, (16 + w * 4) as i32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[w]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                self.a.jmp(done);
            }

            // Global PropStubCache probe
            self.a.bind_label(stub_probe);
            self.a.imul32_rri(Reg::Rax, Reg::R9, PROP_STUB_HASH_MULT);
            self.a.xor32_ri(Reg::Rax, atom.0 as i32);
            self.a.and32_ri(Reg::Rax, PROP_STUB_CACHE_MASK as i32);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::Rax);
            self.a.mov_r_imm64(Reg::Rcx, (atom.0 as u64) << 32);
            self.a.or_rr(Reg::Rcx, Reg::R9);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, stub_own);

            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, neg_hit);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);

            self.a.bind_label(stub_own);
            self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, stub_ov);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 16);
            self.a.jmp(done);

            self.a.bind_label(stub_ov);
            self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::R8);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
            self.a.jmp(done);

            for (w, &plbl) in proto_hits.iter().enumerate() {
                self.a.bind_label(plbl);
                // Bit 30 == 0 => `0x8000_0000` (own overflow); Bit 30 == 1 => proto slot (`0x4`) or getter (`0xC`)!
                self.a.test32_ri(Reg::Rcx, 0x4000_0000);
                self.a.jcc(Cc::E, ov_hit);
                self.a.mov_rm32(Reg::Rax, Reg::R8, (32 + w * 4) as i32);
                if w != 3 {
                    self.a.jmp(check_proto_epoch);
                }
            }

            self.a.bind_label(check_proto_epoch);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 48);
            self.a.jcc(Cc::Ne, slow);
            // Bit 31 == 1 => `ENC_GETTER` (`0xC000_0000 | getter_chunk_idx`)!
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::S, getter_hit);
            self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, neg_hit);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, proto_ov);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 16);
            self.a.jmp(done);

            // Direct prototype getter invocation (`this.inAsync`, `this.canAwait`, `this.sourceToken`!)
            self.a.bind_label(getter_hit);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::Rcx, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R9, 0, 0);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::R9, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::R9, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            // Resolve `uv_ptr = closure_headers_ptr[objects[getter_oid].extra].uv_ptr`
            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.mov_rm32(Reg::R8, Reg::R8, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R11, Reg::R11, Reg::R8, 1, 8);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::R9);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::R9, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::R9);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            // RSI already holds obj_bits (`this_val` for getter)!
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            self.reload_objs_ptr();
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.check_exc(Reg::Rax);
            self.a.jmp(done);

            self.a.bind_label(neg_hit);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

            self.a.bind_label(proto_ov);
            self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
            self.a.mov_rm32(Reg::Rdx, Reg::Rax, 12);
            self.a.cmp32_ri(Reg::Rdx, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rdx, 4);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::Rax);
            self.a.cmp_rm64(Reg::Rcx, Reg::Rdx, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
            self.a.jmp(done);

            self.a.bind_label(ov_hit);
            self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::Rdx);
            self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
            self.a.shl_ri(Reg::Rdx, 3);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 1, 0);
            self.a.jmp(done);

            self.a.bind_label(slow);
            if let Some((slot_off, _)) = start_group_slot {
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 0);
            }
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
            self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a
                .call_abs(loop_get_prop_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_set_prop(&mut self, pc: usize, obj_reg: u16, val_reg: u16, ic_idx: u16) {
            debug_assert!(self.set_arena_idx < self.set_arena_len);
            let cell_ref = unsafe { &mut *self.set_arena_ptr.add(self.set_arena_idx) };
            let cell_ptr = (cell_ref as *mut LoopSetPropIcCell) as usize;
            self.set_arena_idx += 1;

            let prop_ic = self.active_chunk().prop_ics[ic_idx as usize];
            let atom = prop_ic.atom;
            let set_slow_clear = match self.active_cse_op(pc) {
                CseSlotOp::SetPropFastPreserve {
                    clear_mask_on_slow, ..
                } => clear_mask_on_slow,
                _ => 0,
            } | self.active_slow_clear_mask(pc);
            #[derive(Clone, Copy)]
            enum MonoSetFast {
                None,
                OwnInline { shape: u32, byte_off: i32 },
                OwnOverflow { shape: u32, ov_idx: u32, byte_off: i32 },
            }
            let mut mono_set = MonoSetFast::None;
            if prop_ic.state == 1 && prop_ic.shape_id != u32::MAX {
                let sh = self.vm.heap.shapes.get(prop_ic.shape_id);
                if !sh.has_own_accessor && sh.lookup(atom) == Some(prop_ic.slot) {
                    if (prop_ic.slot as usize) < INLINE_SLOTS {
                        let byte_off = 16 + (prop_ic.slot as i32) * 8;
                        mono_set = MonoSetFast::OwnInline {
                            shape: prop_ic.shape_id,
                            byte_off,
                        };
                        cell_ref.insert_mru(
                            prop_ic.shape_id,
                            prop_ic.shape_id,
                            byte_off as u32,
                            0,
                        );
                    } else {
                        let ov_idx = (prop_ic.slot as usize - INLINE_SLOTS) as u32;
                        let byte_off = (ov_idx * 8) as i32;
                        let enc = 0x8000_0000 | (ov_idx * 8);
                        mono_set = MonoSetFast::OwnOverflow {
                            shape: prop_ic.shape_id,
                            ov_idx,
                            byte_off,
                        };
                        cell_ref.insert_mru(prop_ic.shape_id, prop_ic.shape_id, enc, 0);
                    }
                }
            } else if prop_ic.state == 4 {
                let n = (prop_ic.pic_len as usize).min(4);
                for e in prop_ic.entries[..n].iter().rev() {
                    if e.shape_id == u32::MAX || e.kind != 1 {
                        continue;
                    }
                    let sh = self.vm.heap.shapes.get(e.shape_id);
                    if !sh.has_own_accessor && sh.lookup(atom) == Some(e.slot) {
                        let enc = if (e.slot as usize) < INLINE_SLOTS {
                            16u32 + (e.slot as u32) * 8
                        } else {
                            0x8000_0000 | (((e.slot as usize) - INLINE_SLOTS) as u32 * 8)
                        };
                        cell_ref.insert_mru(e.shape_id, e.shape_id, enc, 0);
                    }
                }
            }

            let try_ic0 = self.a.create_label();
            let try1 = self.a.create_label();
            let try2 = self.a.create_label();
            let try3 = self.a.create_label();
            let ov_store = self.a.create_label();
            let trans = [
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
                self.a.create_label(),
            ];
            let check_trans_epoch = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            self.load_reg_canon(Reg::Rdx, val_reg, Reg::Rcx);

            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rax, Reg::Rsi);
            self.a.shl_ri(Reg::Rax, 6);
            self.a.add_rr(Reg::Rax, Reg::R12);
            self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
            self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
            self.a.jcc(Cc::Ne, slow);

            let has_mono_set = !matches!(mono_set, MonoSetFast::None);
            if !has_mono_set && set_slow_clear != 0 {
                // Defensive: non-mono `SetProp` could transition inline inside the 4-way IC.
                self.emit_clear_cse_mask(set_slow_clear);
            }
            match mono_set {
                MonoSetFast::OwnInline { shape, byte_off } => {
                    self.a.cmp_m32_i(Reg::Rax, 0, shape as i32);
                    self.a.jcc(Cc::Ne, try_ic0);
                    self.a.mov_mr64(Reg::Rax, byte_off, Reg::Rdx);
                    self.a.bind_label(done);
                }
                MonoSetFast::OwnOverflow {
                    shape,
                    ov_idx,
                    byte_off,
                } => {
                    // Straight-line hot monomorphic overflow store (ZERO cold jumps, ZERO cell loads!)
                    self.a.cmp_m32_i(Reg::Rax, 0, shape as i32);
                    self.a.jcc(Cc::Ne, try_ic0);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                    self.a.cmp32_ri(Reg::Rcx, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rcx, Reg::R8);
                    self.a.mov_rm64(Reg::R8, Reg::Rcx, 8);
                    self.a.cmp_ri(Reg::R8, ov_idx as i32);
                    self.a.jcc(Cc::Be, slow);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rcx, 0);
                    self.a.mov_mr64(Reg::Rcx, byte_off, Reg::Rdx);
                    self.a.bind_label(done);
                }
                MonoSetFast::None => {
                    // 4-way LoopSetPropIcCell: shapes@0, new_shapes@16, offs@32, epoch@48
                    self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, try1);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 32);
                    self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                    self.a.jcc(Cc::Ne, trans[0]);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                    self.a.bind_label(done);
                }
            }

            // ---- Cold section ----
            self.a.enter_cold();
            if has_mono_set {
                self.a.bind_label(try_ic0);
                // Any shape miss on a `SetPropFastPreserve` may transition shape in `check_trans_epoch`!
                self.emit_clear_cse_mask(set_slow_clear);
                self.a.mov_rm32(Reg::R9, Reg::Rax, 0);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans[0]);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(done);
            }

            let next_lbls = [try1, try2, try3, slow];
            for w in 1..4 {
                self.a.bind_label(next_lbls[w - 1]);
                self.a.cmp_rm32(Reg::R9, Reg::R8, (w * 4) as i32);
                self.a.jcc(Cc::Ne, next_lbls[w]);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, (32 + w * 4) as i32);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans[w]);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(done);
            }

            for (w, &tlbl) in trans.iter().enumerate() {
                self.a.bind_label(tlbl);
                self.a.jcc(Cc::S, ov_store);
                self.a.mov_rm32(Reg::R10, Reg::R8, (16 + w * 4) as i32);
                if w != 3 {
                    self.a.jmp(check_trans_epoch);
                }
            }

            // Inline shape transition + GC `slot_len` update!
            self.a.bind_label(check_trans_epoch);
            self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R11, Reg::R8, 48);
            self.a.jcc(Cc::Ne, slow);
            self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
            self.a.mov_mr32(Reg::Rax, 0, Reg::R10);
            self.a.sub32_ri(Reg::Rcx, 8);
            self.a.shr_ri(Reg::Rcx, 3);
            self.a.mov_mr16(Reg::Rax, 6, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(ov_store);
            self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
            self.a.mov_rm32(Reg::Rax, Reg::Rax, 12);
            self.a.cmp32_ri(Reg::Rax, -1);
            self.a.jcc(Cc::E, slow);
            self.a.shl_ri(Reg::Rax, 4);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rax, Reg::R8);
            self.a.mov_rm64(Reg::R8, Reg::Rax, 8);
            self.a.shl_ri(Reg::R8, 3);
            self.a.cmp_rr(Reg::Rcx, Reg::R8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.emit_clear_cse_mask(set_slow_clear);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rcx, ic_idx as u32);
            self.a.mov_r_imm64(Reg::R8, self.site_val(pc));
            self.a.mov_r_imm64(Reg::R9, cell_ptr as u64);
            self.a
                .call_abs(loop_set_prop_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

    }

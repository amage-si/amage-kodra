impl<'a> LoopEmitter<'a> {
        /// Guarded strip-mined (4096-iter) unboxed `TypedArray` bitwise super-loop (`crc32`,
        /// byte/word hashes, LUT transforms). Hoists all TA pointers, bounds checks, and `acc`/`i`
        /// into hardware registers (`R8`, `R9`, `Rdx`, `R10`, `R11`, `Rax`, `Rsi`, `Rdi`) with
        /// ZERO tag checks, ZERO bounds checks, and ZERO stack traffic inside the inner loop!
        fn emit_fast_ta_bit_loop(&mut self, fast: &FastTaBitLoop) {
            let fallback_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. Guard interrupt/fuel & GC clean on entry (else per-iter bytecode body).
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R10, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Guard `i_reg` (`R8d >= 0`) and `bound_reg` (`R9d`) are `TAG_INT`.
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R8, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }
            if let Some(rb) = self.is_unboxed_i32(fast.bound_reg) {
                self.a.mov32_rr(Reg::R9, rb);
            } else {
                self.load_reg_raw(Reg::Rax, fast.bound_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R9, Reg::Rax);
            }
            // Negative start index -> fallback (could hit OOB before reaching 0).
            self.a.test32_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::S, fallback_lbl);
            // 0 iterations -> exit immediately BEFORE touching `acc_reg` or TA headers!
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // 3. Unbox `acc_reg` -> `Rdx` (accepts `TAG_INT`, `TAG_U48`, AND `f64` like `0xFFFFFFFF`!).
            if let Some(ra) = self.is_unboxed_i32(fast.acc_reg) {
                self.a.mov32_rr(Reg::Rdx, ra);
            } else {
                let acc_ok = self.a.create_label();
                let acc_f64 = self.a.create_label();
                self.load_reg_raw(Reg::Rax, fast.acc_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::B, acc_f64);
                if self.may_be_u48(fast.acc_reg) {
                    let acc_int = self.a.create_label();
                    self.a.jcc(Cc::E, acc_int);
                    self.a.cmp32_ri(Reg::Rcx, TAG_U48_HI);
                    self.a.jcc(Cc::Ne, fallback_lbl);
                    self.a.bind_label(acc_int);
                } else {
                    self.a.jcc(Cc::Ne, fallback_lbl);
                }
                self.a.mov32_rr(Reg::Rdx, Reg::Rax);
                self.a.jmp(acc_ok);
                self.a.bind_label(acc_f64);
                self.emit_f64_to_i32_checked(Reg::Rdx, Reg::Rax, Reg::Rcx, fallback_lbl);
                self.a.bind_label(acc_ok);
            }

            // 4. Validate & hoist up to 2 TypedArray sources into `R10` (src 0) and `R11` (src 1),
            //    accumulating `u32_mask` in `Rdi` (bit s = 1 for Int32/Uint32, 0 for Uint8/Uint8Clamped).
            self.a.xor32_rr(Reg::Rdi, Reg::Rdi);
            for (sidx, sinfo) in fast.ta_srcs.iter().enumerate() {
                match sinfo.src {
                    TaBitSrc::Reg(r) => self.load_reg_raw(Reg::Rax, r),
                    TaBitSrc::Global(atom) => {
                        self.a.mov_r_imm32(Reg::Rcx, atom);
                        self.a
                            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                        self.a.jcc(Cc::Ae, fallback_lbl);
                        self.a.mov_rm64(Reg::Rsi, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rsi, Reg::Rcx, 8, 0);
                    }
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 8); // extra
                self.a
                    .cmp_rm64(Reg::Rax, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, fallback_lbl);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::Rax, Reg::Rcx); // hdr ptr in Rax
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12); // kind_flags
                self.a
                    .test32_ri(Reg::Rcx, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                if sinfo.need_bound_check {
                    // Since 0 <= i < bound, guarding bound <= hdr.len proves every [i] in-bounds!
                    self.a.cmp_rm32(Reg::R9, Reg::Rax, 8);
                    self.a.jcc(Cc::A, fallback_lbl);
                }
                if let Some(max_m) = sinfo.max_mask {
                    self.a.mov_r_imm32(Reg::Rsi, max_m);
                    self.a.cmp_rm32(Reg::Rsi, Reg::Rax, 8);
                    self.a.jcc(Cc::Ae, fallback_lbl);
                }
                // Classify kind: Uint8/Uint8Clamped (0) vs Int32/Uint32 (1); others -> fallback!
                let is_u8 = self.a.create_label();
                let is_u32 = self.a.create_label();
                let kind_done = self.a.create_label();
                self.a.and32_ri(Reg::Rcx, 0xFF);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Uint8 as i32);
                self.a.jcc(Cc::E, is_u8);
                self.a
                    .cmp32_ri(Reg::Rcx, TypedArrayKind::Uint8Clamped as i32);
                self.a.jcc(Cc::E, is_u8);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Uint32 as i32);
                self.a.jcc(Cc::E, is_u32);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Int32 as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.bind_label(is_u32);
                self.a.add32_ri(Reg::Rdi, 1 << sidx);
                self.a.jmp(kind_done);
                self.a.bind_label(is_u8);
                self.a.bind_label(kind_done);
                let ptr_reg = if sidx == 0 { Reg::R10 } else { Reg::R11 };
                self.a.mov_rm64(ptr_reg, Reg::Rax, 0);
            }

            // Save total `bound` (`R9d`) in `TMP_SLOT_OFF` for 4096-iter strip mining!
            self.a.mov_mr32(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);

            // Dispatch on `u32_mask` (`Rdi`): 2 variants for 1 TA src, 4 variants for 2 TA srcs.
            let n_variants = 1usize << fast.ta_srcs.len();
            let variant_lbls: Vec<Label> = (0..n_variants).map(|_| self.a.create_label()).collect();
            for (v, &vlbl) in variant_lbls.iter().enumerate() {
                if v + 1 < n_variants {
                    self.a.cmp32_ri(Reg::Rdi, v as i32);
                    self.a.jcc(Cc::E, vlbl);
                } else {
                    self.a.jmp(vlbl);
                }
            }

            let hw_reg = |slot: u8| -> Reg {
                match slot {
                    0 => Reg::Rax,
                    1 => Reg::Rsi,
                    2 => Reg::Rdi,
                    3 => Reg::Rdx,
                    4 => Reg::R8,
                    _ => unreachable!(),
                }
            };

            for (v, &vlbl) in variant_lbls.iter().enumerate() {
                let outer_lbl = self.a.create_label();
                let use_total_lbl = self.a.create_label();
                let inner_lbl = self.a.create_label();

                self.a.bind_label(vlbl);
                self.a.bind_label(outer_lbl);
                // Check interrupt & GC ONCE per 4096 iterations!
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(Reg::Rax, 0, 0);
                self.a.jcc(Cc::Ne, int_exit_lbl);
                self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
                self.a.jcc(Cc::Ne, int_exit_lbl);

                // chunk_end (R9d) = min(total_bound, i + 4096)
                self.a.mov_rm32(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                self.a.mov32_rr(Reg::Rcx, Reg::R9);
                self.a.sub32_rr(Reg::Rcx, Reg::R8);
                self.a.cmp32_ri(Reg::Rcx, 4096);
                self.a.jcc(Cc::Be, use_total_lbl);
                self.a.lea(Reg::R9, Reg::R8, 4096);
                self.a.bind_label(use_total_lbl);

                // Helper closure emitting 1 iteration of `fast.ops` at index offset `i_off` (`0..4`)
                // when `i` (`R8`) is only used as a `LoadElem` index!
                let can_unroll4 = fast.ops.len() <= 12
                    && fast.ops.iter().all(|&op| match op {
                        TaBitOp::LoadElem { dst, .. } => dst != 4,
                        TaBitOp::BitXorRR { dst, a, b }
                        | TaBitOp::BitAndRR { dst, a, b }
                        | TaBitOp::BitOrRR { dst, a, b }
                        | TaBitOp::ShlRR { dst, a, b }
                        | TaBitOp::ShrRR { dst, a, b }
                        | TaBitOp::UshrRR { dst, a, b } => dst != 4 && a != 4 && b != 4,
                        TaBitOp::BitXorRI { dst, a, .. }
                        | TaBitOp::BitAndRI { dst, a, .. }
                        | TaBitOp::BitOrRI { dst, a, .. }
                        | TaBitOp::ShlRI { dst, a, .. }
                        | TaBitOp::ShrRI { dst, a, .. }
                        | TaBitOp::UshrRI { dst, a, .. }
                        | TaBitOp::BitNot { dst, a }
                        | TaBitOp::MovRR { dst, a } => dst != 4 && a != 4,
                        TaBitOp::MovRI { dst, .. } => dst != 4,
                    });

                let emit_one_ta_bit_iter = |a: &mut Assembler, i_off: i32| {
                    for &op in &fast.ops {
                        match op {
                            TaBitOp::LoadElem { dst, src_idx, idx } => {
                                let base = if src_idx == 0 { Reg::R10 } else { Reg::R11 };
                                let d = hw_reg(dst);
                                let x = hw_reg(idx);
                                let is_u32 = (v & (1 << src_idx)) != 0;
                                let disp = if idx == 4 {
                                    i_off * if is_u32 { 4 } else { 1 }
                                } else {
                                    0
                                };
                                if !is_u32 {
                                    a.movzx_rm8_sib(d, base, x, 1, disp);
                                } else {
                                    a.mov_rm32_sib(d, base, x, 4, disp);
                                }
                            }
                            TaBitOp::BitXorRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.xor32_rr(d, rb);
                                } else if d == rb {
                                    a.xor32_rr(d, ra);
                                } else {
                                    // Critical-path scheduling: move `rb` (`crc >>> 8`, already ready!)
                                    // into `d` BEFORE `ra` (`CRC_TABLE[...]`, L1 load latency) arrives!
                                    a.mov32_rr(d, rb);
                                    a.xor32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitXorRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.xor32_ri(d, imm);
                            }
                            TaBitOp::BitAndRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.and32_rr(d, rb);
                                } else if d == rb {
                                    a.and32_rr(d, ra);
                                } else {
                                    a.mov32_rr(d, rb);
                                    a.and32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitAndRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.and32_ri(d, imm);
                            }
                            TaBitOp::BitOrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                if d == ra {
                                    a.or32_rr(d, rb);
                                } else if d == rb {
                                    a.or32_rr(d, ra);
                                } else {
                                    a.mov32_rr(d, rb);
                                    a.or32_rr(d, ra);
                                }
                            }
                            TaBitOp::BitOrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                a.mov_r_imm32(Reg::Rcx, imm as u32);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.or32_rr(d, Reg::Rcx);
                            }
                            TaBitOp::ShlRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.shl32_cl(d);
                            }
                            TaBitOp::ShlRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                if imm != 0 {
                                    a.mov_r_imm32(Reg::Rcx, imm as u32);
                                    a.shl32_cl(d);
                                }
                            }
                            TaBitOp::ShrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.sar32_cl(d);
                            }
                            TaBitOp::ShrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                if imm != 0 {
                                    a.mov_r_imm32(Reg::Rcx, imm as u32);
                                    a.sar32_cl(d);
                                }
                            }
                            TaBitOp::UshrRR { dst, a: ra_s, b: rb_s } => {
                                let (d, ra, rb) = (hw_reg(dst), hw_reg(ra_s), hw_reg(rb_s));
                                a.mov32_rr(Reg::Rcx, rb);
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.shr32_cl(d);
                            }
                            TaBitOp::UshrRI { dst, a: ra_s, imm } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                a.mov32_rr(d, ra); // also zero-extends high 32 bits!
                                if imm != 0 {
                                    a.shr_ri(d, imm);
                                }
                            }
                            TaBitOp::BitNot { dst, a: ra_s } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                                a.not32(d);
                            }
                            TaBitOp::MovRR { dst, a: ra_s } => {
                                let (d, ra) = (hw_reg(dst), hw_reg(ra_s));
                                if d != ra {
                                    a.mov32_rr(d, ra);
                                }
                            }
                            TaBitOp::MovRI { dst, imm } => {
                                let d = hw_reg(dst);
                                if imm == 0 {
                                    a.xor32_rr(d, d);
                                } else {
                                    a.mov_r_imm32(d, imm as u32);
                                }
                            }
                        }
                    }
                };

                if can_unroll4 {
                    let unroll4_lbl = self.a.create_label();
                    let tail_check_lbl = self.a.create_label();
                    let chunk_done_lbl = self.a.create_label();

                    self.a.cmp32_ri(Reg::R9, 4);
                    self.a.jcc(Cc::L, tail_check_lbl);
                    self.a.sub32_ri(Reg::R9, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::G, tail_check_lbl);

                    // 4× unrolled core (1 branch per 4 bytes, pure register-to-register compare!)
                    self.a.bind_label(unroll4_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    emit_one_ta_bit_iter(&mut self.a, 1);
                    emit_one_ta_bit_iter(&mut self.a, 2);
                    emit_one_ta_bit_iter(&mut self.a, 3);
                    self.a.add32_ri(Reg::R8, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Le, unroll4_lbl);

                    self.a.bind_label(tail_check_lbl);
                    self.a.add32_ri(Reg::R9, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Ge, chunk_done_lbl);

                    self.a.bind_label(inner_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    self.a.add32_ri(Reg::R8, 1);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::L, inner_lbl);

                    self.a.bind_label(chunk_done_lbl);
                } else {
                    self.a.bind_label(inner_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    self.a.add32_ri(Reg::R8, 1);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::L, inner_lbl);
                }

                self.a.cmp_rm32(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
                self.a.jcc(Cc::L, outer_lbl);
                self.a.jmp(finish_lbl);
            }

            // Write back `acc_reg` (`Rdx`) and `i_reg` (`R8d`) cleanly and jump to `exit_pc`!
            let emit_flush_acc_and_i = |this: &mut Self| {
                if let Some(ra) = this.is_unboxed_i32(fast.acc_reg) {
                    this.a.mov32_rr(ra, Reg::Rdx);
                } else if fast.acc_is_unsigned {
                    let acc_box_done = this.a.create_label();
                    let acc_as_f64 = this.a.create_label();
                    this.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                    this.a.test32_rr(Reg::Rdx, Reg::Rdx);
                    this.a.jcc(Cc::S, acc_as_f64);
                    this.box_int_zext(Reg::Rax, Reg::Rdx);
                    this.a.jmp(acc_box_done);
                    this.a.bind_label(acc_as_f64);
                    this.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rdx);
                    this.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                    this.a.bind_label(acc_box_done);
                    this.store_reg_raw(fast.acc_reg, Reg::Rax);
                } else {
                    this.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                    this.box_int_zext(Reg::Rax, Reg::Rdx);
                    this.store_reg_raw(fast.acc_reg, Reg::Rax);
                }
                if let Some(ri) = this.is_unboxed_i32(fast.i_reg) {
                    this.a.mov32_rr(ri, Reg::R8);
                } else {
                    this.a.mov32_rr(Reg::R8, Reg::R8);
                    this.box_int_zext(Reg::Rax, Reg::R8);
                    this.store_reg_raw(fast.i_reg, Reg::Rax);
                }
            };

            self.a.bind_label(finish_lbl);
            emit_flush_acc_and_i(self);
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            // Cold async interrupt/GC handler: flush `acc` + `i`, poll interrupt, resume header!
            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            emit_flush_acc_and_i(self);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4096);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        /// Guarded strip-mined raw SSE2 `Float64Array` arithmetic/stencil/reduction super-loop!
        /// Eliminates 100% of per-iteration NaN-boxing, tag checks, bounds checks, and stack traffic
        /// for loops like `f64Out[i] = f64In[i-1]*0.25 + f64In[i]*0.5 + f64In[i+1]*0.25; fsum += v;`.
        fn emit_fast_ta_f64_loop(&mut self, fast: &FastTaF64Loop) {
            let fallback_lbl = self.a.create_label();
            let outer_lbl = self.a.create_label();
            let use_total_lbl = self.a.create_label();
            let inner_lbl = self.a.create_label();
            let finish_lbl = self.a.create_label();
            let int_exit_lbl = self.a.create_label();

            // 1. If interrupt or GC is active on entry, fall back to normal bytecode loop!
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, fallback_lbl);

            // 2. Unbox `i` (`TAG_INT` -> `R8`, zero-extended!)
            if let Some(ri) = self.is_unboxed_i32(fast.i_reg) {
                self.a.mov32_rr(Reg::R8, ri);
            } else {
                self.load_reg_raw(Reg::Rax, fast.i_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
            }

            // 3. Unbox optional `acc_reg` (`fsum`) into `Xmm15`
            if let Some(acc_r) = fast.acc_reg {
                self.load_reg_raw(Reg::Rax, acc_r);
                self.emit_unbox_num_to_xmm(
                    Xmm::Xmm15,
                    Reg::Rax,
                    Reg::Rcx,
                    self.may_be_u48(acc_r),
                    fallback_lbl,
                );
            }

            // 4. Verify all `ta_srcs` are non-detached, non-resizable `Float64Array`s (and writable
            //    if `is_written`). Pin data pointers into `R10`, `R11`, `Rsi` and save lengths to stack.
            let ptr_regs = [Reg::R10, Reg::R11, Reg::Rsi];
            let len_offs = [TMP_SLOT2_OFF, TMP_SLOT2_OFF + 4, TMP_SLOT3_OFF];
            for (sidx, src) in fast.ta_srcs.iter().enumerate() {
                self.load_reg_raw(Reg::Rax, src.reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov32_rr(Reg::Rax, Reg::Rax);
                self.a.shl_ri(Reg::Rax, 6);
                self.a.add_rr(Reg::Rax, Reg::R12);
                self.a.cmp_m8_i(Reg::Rax, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rax, 8);
                self.a
                    .cmp_rm64(Reg::Rax, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, fallback_lbl);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 12);
                let forbid = if src.is_written {
                    TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE
                } else {
                    TA_FLAG_DETACHED_OR_RESIZABLE
                };
                self.a.test32_ri(Reg::Rcx, forbid as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                self.a.and32_ri(Reg::Rcx, 0xFF);
                self.a.cmp32_ri(Reg::Rcx, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::Ne, fallback_lbl);
                // Require `len <= i32::MAX` (so `i32` bounds arithmetic never wraps!)
                self.a.mov_rm32(Reg::Rcx, Reg::Rax, 8);
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, fallback_lbl);
                self.a.mov_mr32(Reg::Rsp, len_offs[sidx], Reg::Rcx);
                self.a.mov_rm64(ptr_regs[sidx], Reg::Rax, 0);
            }

            // 5. Compute `total_bound` (`R9d`)
            match fast.bound {
                TaF64Bound::Reg(br) => {
                    if let Some(rb) = self.is_unboxed_i32(br) {
                        self.a.mov32_rr(Reg::R9, rb);
                    } else {
                        self.load_reg_raw(Reg::Rax, br);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, fallback_lbl);
                        self.a.mov32_rr(Reg::R9, Reg::Rax);
                    }
                }
                TaF64Bound::TaLenPlus { src_idx, delta } => {
                    self.a.mov_rm32(Reg::R9, Reg::Rsp, len_offs[src_idx as usize]);
                    if delta > 0 {
                        self.a.cmp32_ri(Reg::R9, i32::MAX - delta);
                        self.a.jcc(Cc::G, fallback_lbl);
                        self.a.add32_ri(Reg::R9, delta);
                    } else if delta < 0 {
                        self.a.sub32_ri(Reg::R9, -delta);
                    }
                }
            }

            // 0 iterations? Jump directly to `exit_pc`!
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::Ge, self.pc_labels[fast.exit_pc]);

            // 6. One-shot mathematical bounds proof for EVERY accessed `Float64Array`!
            //    For `i <= k < total_bound`: `0 <= k + min_off <= k + max_off < len`.
            for (sidx, src) in fast.ta_srcs.iter().enumerate() {
                if !src.accessed {
                    continue;
                }
                let min_start = (-src.min_off).max(0);
                self.a.cmp32_ri(Reg::R8, min_start);
                self.a.jcc(Cc::L, fallback_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rsp, len_offs[sidx]);
                let eff_max = src.max_off.max(0);
                if eff_max > 0 {
                    self.a.sub32_ri(Reg::Rax, eff_max);
                    self.a.jcc(Cc::S, fallback_lbl);
                }
                self.a.cmp32_rr(Reg::R9, Reg::Rax);
                self.a.jcc(Cc::G, fallback_lbl);
            }

            // 7. Hoist all `f64` constants into `Xmm8..Xmm14` ONCE before the loop!
            let xmm_of = |slot: u8| -> Xmm {
                match slot {
                    0 => Xmm::Xmm0,
                    1 => Xmm::Xmm1,
                    2 => Xmm::Xmm2,
                    3 => Xmm::Xmm3,
                    4 => Xmm::Xmm4,
                    5 => Xmm::Xmm5,
                    6 => Xmm::Xmm6,
                    8 => Xmm::Xmm8,
                    9 => Xmm::Xmm9,
                    10 => Xmm::Xmm10,
                    11 => Xmm::Xmm11,
                    12 => Xmm::Xmm12,
                    13 => Xmm::Xmm13,
                    14 => Xmm::Xmm14,
                    15 => Xmm::Xmm15,
                    _ => unreachable!(),
                }
            };
            for (ci, &bits) in fast.consts.iter().enumerate() {
                self.a.mov_r_imm64(Reg::Rax, bits);
                self.a.movq_xmm_r64(xmm_of(8 + ci as u8), Reg::Rax);
            }

            // Save `total_bound` (`R9d`) in `TMP_SLOT_OFF` for 4096-iter strip mining!
            self.a.mov_mr32(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);

            // 8. Strip-mined outer loop (1 interrupt/GC check per 4096 iterations!)
            self.a.bind_label(outer_lbl);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, int_exit_lbl);

            // `R9d` = `min(total_bound, R8d + 4096)`
            self.a.mov_rm32(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            self.a.sub32_rr(Reg::Rcx, Reg::R8);
            self.a.cmp32_ri(Reg::Rcx, 4096);
            self.a.jcc(Cc::Be, use_total_lbl);
            self.a.lea(Reg::R9, Reg::R8, 4096);
            self.a.bind_label(use_total_lbl);

            // 9. Razor-thin pure SSE2 inner loop (ZERO tag checks, ZERO bounds checks, ZERO spills!)
            self.a.bind_label(inner_lbl);
            for &op in &fast.ops {
                match op {
                    TaF64Op::Load { dst, src_idx, off } => {
                        self.a.movsd_xmm_sib(
                            xmm_of(dst),
                            ptr_regs[src_idx as usize],
                            Reg::R8,
                            8,
                            off * 8,
                        );
                    }
                    TaF64Op::Store { src_idx, off, src } => {
                        self.a.movsd_sib_xmm(
                            ptr_regs[src_idx as usize],
                            Reg::R8,
                            8,
                            off * 8,
                            xmm_of(src),
                        );
                    }
                    TaF64Op::Add { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.addsd(xd, xb);
                        } else if dst == b {
                            self.a.addsd(xd, xa);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.addsd(xd, xb);
                        }
                    }
                    TaF64Op::Mul { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.mulsd(xd, xb);
                        } else if dst == b {
                            self.a.mulsd(xd, xa);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.mulsd(xd, xb);
                        }
                    }
                    TaF64Op::Sub { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.subsd(xd, xb);
                        } else if dst == b {
                            self.a.movsd_rr(Xmm::Xmm7, xb);
                            self.a.movsd_rr(xd, xa);
                            self.a.subsd(xd, Xmm::Xmm7);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.subsd(xd, xb);
                        }
                    }
                    TaF64Op::Div { dst, a, b } => {
                        let (xd, xa, xb) = (xmm_of(dst), xmm_of(a), xmm_of(b));
                        if dst == a {
                            self.a.divsd(xd, xb);
                        } else if dst == b {
                            self.a.movsd_rr(Xmm::Xmm7, xb);
                            self.a.movsd_rr(xd, xa);
                            self.a.divsd(xd, Xmm::Xmm7);
                        } else {
                            self.a.movsd_rr(xd, xa);
                            self.a.divsd(xd, xb);
                        }
                    }
                }
            }
            self.a.add32_ri(Reg::R8, 1);
            self.a.cmp32_rr(Reg::R8, Reg::R9);
            self.a.jcc(Cc::L, inner_lbl);

            self.a.cmp_rm32(Reg::R8, Reg::Rsp, TMP_SLOT_OFF);
            self.a.jcc(Cc::L, outer_lbl);

            // 10. Flush `acc_reg` (NaN-canonicalized!) & `i_reg`, jump cleanly to `exit_pc`!
            let emit_flush_f64 = |this: &mut Self| {
                if let Some(acc_r) = fast.acc_reg {
                    this.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm15);
                    this.store_reg_raw(acc_r, Reg::Rax);
                }
                if let Some(ri) = this.is_unboxed_i32(fast.i_reg) {
                    this.a.mov32_rr(ri, Reg::R8);
                } else {
                    this.a.mov32_rr(Reg::R8, Reg::R8);
                    this.box_int_zext(Reg::Rax, Reg::R8);
                    this.store_reg_raw(fast.i_reg, Reg::Rax);
                }
            };

            self.a.bind_label(finish_lbl);
            emit_flush_f64(self);
            self.a.jmp(self.pc_labels[fast.exit_pc]);

            self.a.enter_cold();
            self.a.bind_label(int_exit_lbl);
            emit_flush_f64(self);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 4096);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(self.pc_labels[fast.hdr_pc]);
            self.a.leave_cold();

            self.a.bind_label(fallback_lbl);
        }

        fn emit_get_elem(&mut self, pc: usize, dst: u16, obj_reg: u16, key_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let bitop_only = self.active_bitop_only(pc);
            let hoist_slot = self.active_ta_hoist(pc);
            let (str_cell_ptr, sym_cell_ptr) = if pkey.is_none() {
                debug_assert!(self.str_elem_arena_idx < self.str_elem_arena_len);
                debug_assert!(self.sym_elem_arena_idx < self.sym_elem_arena_len);
                let sp =
                    unsafe { self.str_elem_arena_ptr.add(self.str_elem_arena_idx) } as usize;
                let yp =
                    unsafe { self.sym_elem_arena_ptr.add(self.sym_elem_arena_idx) } as usize;
                self.str_elem_arena_idx += 1;
                self.sym_elem_arena_idx += 1;
                (sp, yp)
            } else {
                (0, 0)
            };

            let check_ta = self.a.create_label();
            let ta_oob = self.a.create_label();
            let str_recv = self.a.create_label();
            let str_recv_heap = self.a.create_label();
            let str_recv_load = self.a.create_label();
            let str_recv_oob = self.a.create_label();
            let str_key = self.a.create_label();
            let str_try1 = self.a.create_label();
            let str_try2 = self.a.create_label();
            let str_hit = self.a.create_label();
            let str_ov_hit = self.a.create_label();
            let str_miss = self.a.create_label();
            let sym_key = self.a.create_label();
            let sym_try1 = self.a.create_label();
            let sym_hit = self.a.create_label();
            let sym_proto = self.a.create_label();
            let sym_missing = self.a.create_label();
            let sym_miss = self.a.create_label();
            let slow_reload = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // ---- Unified Loop-Invariant Array + TypedArray Data-Pointer Hoist Fast Path! ----
            if let Some(hslot) = hoist_slot {
                let slot_off = self.ta_hoist_off + (hslot as i32) * 16;
                let slot_is_written = self.plan.ta_hoist_slots[hslot as usize].is_written;
                let hoist_retry = self.a.create_label();
                let hoist_miss = self.a.create_label();
                let hoist_array_cold = self.a.create_label();
                let hoist_ta_other = self.a.create_label();
                let normal_entry = self.a.create_label();

                // Load key only (obj_reg is NOT loaded on hot hoisted hit!)
                let idx_reg = if let Some(pk) = pkey {
                    pk
                } else {
                    self.load_reg_canon(Reg::Rdx, key_reg, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, normal_entry);
                    Reg::Rdx
                };

                self.a.bind_label(hoist_retry);
                self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::R8, 2);
                self.a.jcc(Cc::B, hoist_miss);

                let ta_idx = if let Some(pk) = pkey {
                    pk
                } else {
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    Reg::R9
                };
                self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
                if bitop_only {
                    // Hot straight-line Uint8 / Uint32 (zero 50/50 f64 branch on CRC_TABLE!)
                    let try_u32 = self.a.create_label();
                    self.a.cmp32_ri(Reg::R10, 0x80);
                    self.a.jcc(Cc::E, hoist_array_cold);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
                    self.a.jcc(Cc::Ne, try_u32);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(try_u32);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
                    self.a.jcc(Cc::Ne, hoist_ta_other);
                    self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                } else {
                    // Hot straight-line dense Array (`faturas[i]`, `items[i]`) AND hot inline
                    // `Float64Array` (`f64In[i]` convolution — ZERO cold page jumps!).
                    let try_hoist_f64 = self.a.create_label();
                    self.a.cmp32_ri(Reg::R10, 0x80);
                    self.a.jcc(Cc::Ne, try_hoist_f64);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, slow_reload);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_reload);
                    self.a.jmp(done);

                    self.a.bind_label(try_hoist_f64);
                    self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                    self.a.jcc(Cc::Ne, hoist_ta_other);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                    self.a.movsd_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 8, 0);
                    self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                }

                self.a.bind_label(done);
                self.store_reg_raw(dst, Reg::Rax);

                // ---- Cold section for hoisted GetElem ----
                self.a.enter_cold();

                if bitop_only {
                    self.a.bind_label(hoist_array_cold);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, slow_reload);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_reload);
                    self.a.jmp(done);
                }

                self.a.bind_label(hoist_ta_other);
                if !bitop_only {
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, ta_oob);
                }
                self.emit_ta_read_dispatch(ta_idx, bitop_only, done, slow_reload);

                self.a.bind_label(ta_oob);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                // Populate hoist cache once per loop entry!
                self.a.bind_label(hoist_miss);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::Ne, normal_entry); // sentinel 1 -> non-hoistable
                let pop_fail = self.a.create_label();
                let pop_try_ta = self.a.create_label();
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, pop_try_ta);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, pop_fail);
                let arr_flag_mask = if slot_is_written {
                    SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR
                } else {
                    FLAG_IS_ITERATOR
                };
                self.a.movzx_rm8(Reg::R8, Reg::Rcx, 5);
                self.a.test32_ri(Reg::R8, arr_flag_mask as i32);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm64(Reg::R9, Reg::R8, 8); // len
                self.a.test_rr(Reg::R9, Reg::R9);
                self.a.jcc(Cc::E, pop_fail);
                self.a.cmp_ri(Reg::R9, i32::MAX);
                self.a.jcc(Cc::A, pop_fail);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // ptr
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R8);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R9);
                self.a.mov_mi32(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_try_ta);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
                self.a
                    .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, pop_fail);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm32(Reg::R10, Reg::R8, 12);
                let ta_flag_mask = if slot_is_written {
                    TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE
                } else {
                    TA_FLAG_DETACHED_OR_RESIZABLE
                };
                self.a.test32_ri(Reg::R10, ta_flag_mask as i32);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // len
                self.a.test32_rr(Reg::R9, Reg::R9);
                self.a.jcc(Cc::Le, pop_fail); // len == 0 or > i32::MAX
                self.a.and32_ri(Reg::R10, 0xFF);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::A, pop_fail);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float16 as i32);
                self.a.jcc(Cc::E, pop_fail);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // ptr
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R8);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R10);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_fail);
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 1);

                // Fallback for non-hoistable objects (String, Plain obj, Symbol key, Proxy, empty/detached TA)
                self.a.bind_label(normal_entry);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, str_recv);
                if pkey.is_none() {
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, str_key);
                }
                self.a.jmp(slow);

                // Inline ASCII `str[i]` in cold
                self.a.bind_label(str_recv);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                if pkey.is_none() {
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.test32_rr(idx_reg, idx_reg);
                self.a.jcc(Cc::S, str_recv_oob);
                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.lea_sib(Reg::R8, Reg::R8, Reg::R8, 2, 0);
                self.a.shl_ri(Reg::R8, 3);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23);
                self.a.cmp32_ri(Reg::Rcx, 0xFD);
                self.a.jcc(Cc::Ae, str_recv_heap);
                self.a.cmp32_ri(Reg::Rcx, 0x97);
                self.a.jcc(Cc::A, slow);
                self.a.mov_rm64(Reg::R9, Reg::R8, 0);
                self.a.mov_rm64(Reg::R10, Reg::R8, 8);
                self.a.or_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R8, 16);
                self.a.mov_r_imm64(Reg::R11, 0x00FF_FFFF_FFFF_FFFF);
                self.a.and_rr(Reg::R10, Reg::R11);
                self.a.or_rr(Reg::R9, Reg::R10);
                self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
                self.a.test_rr(Reg::R9, Reg::R11);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_r_imm32(Reg::R10, 24);
                self.a.mov32_rr(Reg::R9, Reg::Rcx);
                self.a.and32_ri(Reg::R9, 0x7F);
                self.a.cmp32_ri(Reg::Rcx, 0x80);
                self.a.cmovcc(Cc::B, Reg::R9, Reg::R10);
                self.a.jmp(str_recv_load);
                self.a.bind_label(str_recv_heap);
                self.a.cmp_m8_i(Reg::R8, 16, 1);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                self.a.bind_label(str_recv_load);
                self.a.mov32_rr(Reg::Rcx, idx_reg);
                self.a.cmp_rr(Reg::Rcx, Reg::R9);
                self.a.jcc(Cc::Ae, str_recv_oob);
                self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 1, 0);
                self.a
                    .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
                self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0);
                self.a.mov_r_imm64(Reg::Rax, TAG_STR);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.bind_label(str_recv_oob);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                if pkey.is_none() {
                    self.a.bind_label(str_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, sym_key);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12);
                    self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
                    self.a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                    self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, str_miss);
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 32);
                    self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, str_try1);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                    self.a.jmp(str_hit);
                    self.a.bind_label(str_try1);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                    self.a.jcc(Cc::Ne, str_try2);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                    self.a.jmp(str_hit);
                    self.a.bind_label(str_try2);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 40);
                    self.a.jcc(Cc::Ne, str_miss);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 48);
                    self.a.bind_label(str_hit);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, str_ov_hit);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(str_ov_hit);
                    self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                    self.a.mov_rm32(Reg::R8, Reg::Rcx, 12);
                    self.a.cmp32_ri(Reg::R8, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::R8, 4);
                    self.a
                        .mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::R9);
                    self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                    self.a.shl_ri(Reg::R9, 3);
                    self.a.cmp_rr(Reg::Rax, Reg::R9);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(str_miss);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a
                        .call_abs(loop_get_str_elem_fill_ic as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, done);
                    self.a.jmp(slow_reload);

                    self.a.bind_label(sym_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12);
                    self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_r_imm64(Reg::R8, sym_cell_ptr as u64);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, sym_miss);
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 32);
                    self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ne, sym_try1);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                    self.a.mov_rm32(Reg::R10, Reg::R8, 20);
                    self.a.jmp(sym_hit);
                    self.a.bind_label(sym_try1);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                    self.a.jcc(Cc::Ne, sym_miss);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                    self.a.mov_rm32(Reg::R10, Reg::R8, 36);
                    self.a.bind_label(sym_hit);
                    self.a.test32_ri(Reg::Rax, 0x4000_0000);
                    self.a.jcc(Cc::Ne, sym_proto);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(sym_proto);
                    self.a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
                    self.a.jcc(Cc::E, sym_missing);
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.shl_ri(Reg::R10, 6);
                    self.a.add_rr(Reg::R10, Reg::R12);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 1, 0);
                    self.a.jmp(done);
                    self.a.bind_label(sym_missing);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(done);
                    self.a.bind_label(sym_miss);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a
                        .call_abs(loop_get_sym_elem_fill_ic as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, done);
                }

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                    }
                }
                self.a.bind_label(slow);
                self.emit_clear_cse_and_inline_on_slow(pc);
                if let Some(pk) = pkey {
                    self.box_int_zext(Reg::Rdx, pk);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
                return;
            }

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            let idx_reg = if let Some(pk) = pkey {
                pk
            } else {
                self.load_reg_canon(Reg::Rdx, key_reg, Reg::Rcx);
                Reg::Rdx
            };

            // Guard obj == TAG_OBJ (otherwise check inline ASCII `str[i]`)
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, str_recv);

            if pkey.is_none() {
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);
            }

            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, slow);

            self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
            self.a.shl_ri(Reg::Rcx, 6);
            self.a.add_rr(Reg::Rcx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, check_ta);
            self.a.test_m8_i(Reg::Rcx, 5, FLAG_IS_ITERATOR);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            let idx_u64 = if let Some(pk) = pkey {
                // `pk` already has upper 32 bits == 0!
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm64(idx_u64, Reg::R8, 8);
            self.a.jcc(Cc::Ae, slow);

            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.mov_rm64_sib(Reg::Rax, Reg::R8, idx_u64, 8, 0);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow);
            self.a.jmp(done);

            // Fast path 1b: inline ASCII `str[i]`
            self.a.bind_label(str_recv);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);
            if pkey.is_none() {
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
            }
            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, str_recv_oob);

            self.a.mov32_rr(Reg::R8, Reg::Rsi);
            self.a.lea_sib(Reg::R8, Reg::R8, Reg::R8, 2, 0);
            self.a.shl_ri(Reg::R8, 3);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23);
            self.a.cmp32_ri(Reg::Rcx, 0xFD);
            self.a.jcc(Cc::Ae, str_recv_heap);
            self.a.cmp32_ri(Reg::Rcx, 0x97);
            self.a.jcc(Cc::A, slow);

            self.a.mov_rm64(Reg::R9, Reg::R8, 0);
            self.a.mov_rm64(Reg::R10, Reg::R8, 8);
            self.a.or_rr(Reg::R9, Reg::R10);
            self.a.mov_rm64(Reg::R10, Reg::R8, 16);
            self.a.mov_r_imm64(Reg::R11, 0x00FF_FFFF_FFFF_FFFF);
            self.a.and_rr(Reg::R10, Reg::R11);
            self.a.or_rr(Reg::R9, Reg::R10);
            self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
            self.a.test_rr(Reg::R9, Reg::R11);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm32(Reg::R10, 24);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.and32_ri(Reg::R9, 0x7F);
            self.a.cmp32_ri(Reg::Rcx, 0x80);
            self.a.cmovcc(Cc::B, Reg::R9, Reg::R10);
            self.a.jmp(str_recv_load);

            self.a.bind_label(str_recv_heap);
            self.a.cmp_m8_i(Reg::R8, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.mov_rm64(Reg::R8, Reg::R8, 0);

            self.a.bind_label(str_recv_load);
            self.a.mov32_rr(Reg::Rcx, idx_reg);
            self.a.cmp_rr(Reg::Rcx, Reg::R9);
            self.a.jcc(Cc::Ae, str_recv_oob);
            self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 1, 0);
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0);
            self.a.mov_r_imm64(Reg::Rax, TAG_STR);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(str_recv_oob);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

            // Fast path 2: Plain object + TAG_STR -> 3-way GC-sound IC (only if key can be a string!)
            if pkey.is_none() {
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, sym_key);

                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
                self.a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                self.a.jcc(Cc::Ne, str_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ne, str_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                self.a.jcc(Cc::Ne, str_try2);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try2);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 40);
                self.a.jcc(Cc::Ne, str_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 48);

                self.a.bind_label(str_hit);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, str_ov_hit);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
            }

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();

            // Cold TypedArray Read (keeps hot Array/Object I-cache razor-thin!)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R8, Reg::Rcx, 8);
            self.a
                .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm32(Reg::R10, Reg::R8, 12);
            self.a
                .test32_ri(Reg::R10, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
            self.a.jcc(Cc::Ne, slow);
            let ta_idx = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm32(ta_idx, Reg::R8, 8);
            self.a.jcc(Cc::Ae, ta_oob);
            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.and32_ri(Reg::R10, 0xFF);
            self.emit_ta_read_dispatch(ta_idx, bitop_only, done, slow);

            self.a.bind_label(ta_oob);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.jmp(done);

            if pkey.is_none() {
                self.a.bind_label(str_ov_hit);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 12);
                self.a.cmp32_ri(Reg::R8, -1);
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm64(Reg::R9, Reg::R8, 8);
                self.a.shl_ri(Reg::R9, 3);
                self.a.cmp_rr(Reg::Rax, Reg::R9);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a
                    .call_abs(loop_get_str_elem_fill_ic as *const () as usize);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, done);
                self.a.jmp(slow_reload);

                // Fast path 3: `obj[Symbol]` 2-way IC (`e[Symbol.toStringTag]` in `superjson`!)
                self.a.bind_label(sym_key);
                self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, slow);

                self.a.mov_r_imm64(Reg::R8, sym_cell_ptr as u64);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                self.a.jcc(Cc::Ne, sym_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ne, sym_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 16);
                self.a.mov_rm32(Reg::R10, Reg::R8, 20);
                self.a.jmp(sym_hit);

                self.a.bind_label(sym_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
                self.a.jcc(Cc::Ne, sym_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 32);
                self.a.mov_rm32(Reg::R10, Reg::R8, 36);

                self.a.bind_label(sym_hit);
                self.a.test32_ri(Reg::Rax, 0x4000_0000);
                self.a.jcc(Cc::Ne, sym_proto);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(sym_proto);
                self.a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
                self.a.jcc(Cc::E, sym_missing);
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(sym_missing);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                self.a.bind_label(sym_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a
                    .call_abs(loop_get_sym_elem_fill_ic as *const () as usize);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, done);

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                }
                self.load_reg_raw(Reg::Rdx, key_reg);
                if self.may_be_u48(key_reg) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
            }

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if let Some(pk) = pkey {
                self.box_int_zext(Reg::Rdx, pk);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_elem as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        /// Shared inline TypedArray element-read dispatch (`R8` = data ptr, `ta_idx` = in-bounds u64
        /// index, `R10` = `TypedArrayKind as u8`). Jumps to `done` with `Rax` = result, or `slow`.
        fn emit_ta_read_dispatch(
            &mut self,
            ta_idx: Reg,
            bitop_only: bool,
            done: Label,
            slow: Label,
        ) {
            let ta_not_u8 = self.a.create_label();
            let ta_u8_read = self.a.create_label();
            let ta_not_f64 = self.a.create_label();
            let ta_not_u32 = self.a.create_label();
            let ta_not_i32 = self.a.create_label();
            let ta_not_u16 = self.a.create_label();
            let ta_not_i16 = self.a.create_label();
            let ta_not_i8 = self.a.create_label();

            // Float64 (9) first when `!bitop_only`, Uint8 (1) / Uint8Clamped (2)
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
            self.a.jcc(Cc::Ne, ta_not_f64);
            self.a.movsd_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 8, 0);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);

            self.a.bind_label(ta_not_f64);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
            self.a.jcc(Cc::E, ta_u8_read);
            self.a
                .cmp32_ri(Reg::R10, TypedArrayKind::Uint8Clamped as i32);
            self.a.jcc(Cc::Ne, ta_not_u8);
            self.a.bind_label(ta_u8_read);
            self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Uint32 (6)
            self.a.bind_label(ta_not_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
            self.a.jcc(Cc::Ne, ta_not_u32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
            if bitop_only {
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
            } else {
                let ta_u32_f64 = self.a.create_label();
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::S, ta_u32_f64);
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.bind_label(ta_u32_f64);
                self.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rcx);
                self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                self.a.jmp(done);
            }

            // Int32 (5)
            self.a.bind_label(ta_not_u32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int32 as i32);
            self.a.jcc(Cc::Ne, ta_not_i32);
            self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, ta_idx, 4, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Uint16 (4)
            self.a.bind_label(ta_not_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint16 as i32);
            self.a.jcc(Cc::Ne, ta_not_u16);
            self.a.movzx_rm16_sib(Reg::Rcx, Reg::R8, ta_idx, 2, 0);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Int16 (3)
            self.a.bind_label(ta_not_u16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int16 as i32);
            self.a.jcc(Cc::Ne, ta_not_i16);
            self.a.movsx_rm16_sib(Reg::Rcx, Reg::R8, ta_idx, 2, 0);
            self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Int8 (0)
            self.a.bind_label(ta_not_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int8 as i32);
            self.a.jcc(Cc::Ne, ta_not_i8);
            self.a.movsx_rm8_sib(Reg::Rcx, Reg::R8, ta_idx, 1, 0);
            self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Float32 (8)
            self.a.bind_label(ta_not_i8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float32 as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.movss_xmm_sib(Xmm::Xmm0, Reg::R8, ta_idx, 4, 0);
            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
            self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
            self.a.jmp(done);
        }

        /// Shared inline TypedArray element-write dispatch (`R8` = data ptr, `ta_idx` = in-bounds u64
        /// index, `R10` = `TypedArrayKind as u8`, `Rcx` = numeric `val_bits`, `Rax` = `val_hi <= TAG_INT_HI`).
        fn emit_ta_write_dispatch(&mut self, ta_idx: Reg, done: Label, slow: Label) {
            let ta_st_not_f64 = self.a.create_label();
            let ta_st_f64_int = self.a.create_label();
            let ta_st_f64_go = self.a.create_label();
            let ta_st_not_u8 = self.a.create_label();
            let ta_st_u8 = self.a.create_label();
            let ta_st_u8_f64 = self.a.create_label();
            let ta_st_not_i32 = self.a.create_label();
            let ta_st_i32 = self.a.create_label();
            let ta_st_i32_f64 = self.a.create_label();
            let ta_st_not_i16 = self.a.create_label();
            let ta_st_i16 = self.a.create_label();
            let ta_st_i16_f64 = self.a.create_label();
            let ta_st_not_f32 = self.a.create_label();
            let ta_st_f32_int = self.a.create_label();
            let ta_st_f32_go = self.a.create_label();

            // Float64 (9)
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_f64);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::E, ta_st_f64_int);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rcx);
            self.a.jmp(ta_st_f64_go);
            self.a.bind_label(ta_st_f64_int);
            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
            self.a.bind_label(ta_st_f64_go);
            self.a.movsd_sib_xmm(Reg::R8, ta_idx, 8, 0, Xmm::Xmm0);
            self.a.jmp(done);

            // Uint8 (1) | Int8 (0)
            self.a.bind_label(ta_st_not_f64);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
            self.a.jcc(Cc::E, ta_st_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int8 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_u8);
            self.a.bind_label(ta_st_u8);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_u8_f64);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_u8_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::R9);
            self.a.jmp(done);

            // Int32 (5) | Uint32 (6)
            self.a.bind_label(ta_st_not_u8);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint32 as i32);
            self.a.jcc(Cc::E, ta_st_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int32 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_i32);
            self.a.bind_label(ta_st_i32);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_i32_f64);
            self.a.mov_mr32_sib(Reg::R8, ta_idx, 4, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_i32_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr32_sib(Reg::R8, ta_idx, 4, 0, Reg::R9);
            self.a.jmp(done);

            // Uint16 (4) | Int16 (3)
            self.a.bind_label(ta_st_not_i32);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint16 as i32);
            self.a.jcc(Cc::E, ta_st_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Int16 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_i16);
            self.a.bind_label(ta_st_i16);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, ta_st_i16_f64);
            self.a.mov_mr16_sib(Reg::R8, ta_idx, 2, 0, Reg::Rcx);
            self.a.jmp(done);
            self.a.bind_label(ta_st_i16_f64);
            self.emit_f64_to_i32_checked(Reg::R9, Reg::Rcx, Reg::Rax, slow);
            self.a.mov_mr16_sib(Reg::R8, ta_idx, 2, 0, Reg::R9);
            self.a.jmp(done);

            // Float32 (8)
            self.a.bind_label(ta_st_not_i16);
            self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float32 as i32);
            self.a.jcc(Cc::Ne, ta_st_not_f32);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::E, ta_st_f32_int);
            self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rcx);
            self.a.jmp(ta_st_f32_go);
            self.a.bind_label(ta_st_f32_int);
            self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
            self.a.bind_label(ta_st_f32_go);
            self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
            self.a.movss_sib_xmm(Reg::R8, ta_idx, 4, 0, Xmm::Xmm0);
            self.a.jmp(done);

            // Uint8Clamped (2): inline clamp for TAG_INT; f64 -> slow for exact round-half-to-even!
            self.a.bind_label(ta_st_not_f32);
            self.a
                .cmp32_ri(Reg::R10, TypedArrayKind::Uint8Clamped as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.xor32_rr(Reg::Rax, Reg::Rax);
            self.a.test32_rr(Reg::R9, Reg::R9);
            self.a.cmovcc(Cc::L, Reg::R9, Reg::Rax);
            self.a.mov_r_imm32(Reg::Rax, 255);
            self.a.cmp32_ri(Reg::R9, 255);
            self.a.cmovcc(Cc::G, Reg::R9, Reg::Rax);
            self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::R9);
            self.a.jmp(done);
        }

        fn emit_set_elem(&mut self, pc: usize, obj_reg: u16, key_reg: u16, val_reg: u16) {
            let pkey = self.is_unboxed_i32(key_reg);
            let hoist_slot = self.active_ta_hoist(pc);
            let set_str_cell_ptr = if pkey.is_none() {
                debug_assert!(self.set_str_elem_arena_idx < self.set_str_elem_arena_len);
                let p = unsafe {
                    self.set_str_elem_arena_ptr
                        .add(self.set_str_elem_arena_idx)
                } as usize;
                self.set_str_elem_arena_idx += 1;
                p
            } else {
                0
            };

            let check_ta = self.a.create_label();
            let str_key = self.a.create_label();
            let str_try1 = self.a.create_label();
            let str_try2 = self.a.create_label();
            let str_hit = self.a.create_label();
            let str_trans = self.a.create_label();
            let str_ov_store = self.a.create_label();
            let str_miss = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // ---- Unified Loop-Invariant Array + TypedArray Hoisted SetElem Fast Path! ----
            if let Some(hslot) = hoist_slot {
                let slot_off = self.ta_hoist_off + (hslot as i32) * 16;
                let hoist_retry = self.a.create_label();
                let hoist_miss = self.a.create_label();
                let hoist_ta_hot = self.a.create_label();
                let hoist_u8_hot = self.a.create_label();
                let hoist_f64_int_cold = self.a.create_label();
                let hoist_ta_store = self.a.create_label();
                let normal_entry = self.a.create_label();
                let slow_reload = self.a.create_label();

                if pkey.is_none() {
                    self.load_reg_canon(Reg::Rdx, key_reg, Reg::R8);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, normal_entry);
                }
                self.load_reg_canon(Reg::Rcx, val_reg, Reg::R8);

                self.a.bind_label(hoist_retry);
                self.a.mov_rm64(Reg::R8, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::R8, 2);
                self.a.jcc(Cc::B, hoist_miss);

                let ta_idx = if let Some(pk) = pkey {
                    pk
                } else {
                    self.a.mov32_rr(Reg::R11, Reg::Rdx);
                    Reg::R11
                };
                self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                self.a.jcc(Cc::Ae, slow_reload);
                self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
                self.a.cmp32_ri(Reg::R10, 0x80);
                self.a.jcc(Cc::Ne, hoist_ta_hot);
                self.a.mov_mr64_sib(Reg::R8, ta_idx, 8, 0, Reg::Rcx);
                self.a.jmp(done);

                // Hot inline `Float64Array` & `Uint8Array` writes (ZERO cold page jumps & ZERO XMM round-trip!)
                self.a.bind_label(hoist_ta_hot);
                self.a.mov_rr(Reg::Rax, Reg::Rcx);
                self.a.shr_ri(Reg::Rax, 48);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::A, slow_reload);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::Ne, hoist_u8_hot);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::E, hoist_f64_int_cold);
                // Raw NaN-boxed `f64` (`hi < TAG_INT_HI`) IS already exact IEEE-754 `f64` bits!
                self.a.mov_mr64_sib(Reg::R8, ta_idx, 8, 0, Reg::Rcx);
                self.a.jmp(done);

                self.a.bind_label(hoist_u8_hot);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Uint8 as i32);
                self.a.jcc(Cc::Ne, hoist_ta_store);
                self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
                self.a.jcc(Cc::Ne, hoist_ta_store);
                self.a.mov_mr8_sib(Reg::R8, ta_idx, 1, 0, Reg::Rcx);

                self.a.bind_label(done);

                // ---- Cold section for hoisted SetElem ----
                self.a.enter_cold();

                self.a.bind_label(hoist_f64_int_cold);
                self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rcx);
                self.a.movsd_sib_xmm(Reg::R8, ta_idx, 8, 0, Xmm::Xmm0);
                self.a.jmp(done);

                self.a.bind_label(hoist_ta_store);
                self.emit_ta_write_dispatch(ta_idx, done, slow_reload);

                // Populate writable hoist slot once per loop entry!
                self.a.bind_label(hoist_miss);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::Ne, normal_entry);
                let pop_fail = self.a.create_label();
                let pop_try_ta = self.a.create_label();
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                self.a.mov_rr(Reg::R8, Reg::Rsi);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, pop_try_ta);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.movzx_rm8(Reg::R9, Reg::R8, 5);
                self.a.test32_ri(
                    Reg::R9,
                    (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR) as i32,
                );
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R9, 8);
                self.a.test_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::E, pop_fail);
                self.a.cmp_ri(Reg::R10, i32::MAX);
                self.a.jcc(Cc::A, pop_fail);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R10);
                self.a.mov_mi32(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_try_ta);
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::TypedArray as u8);
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8);
                self.a
                    .cmp_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
                self.a.jcc(Cc::Ae, pop_fail);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm32(Reg::R10, Reg::R9, 12);
                self.a.test32_ri(
                    Reg::R10,
                    (TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE) as i32,
                );
                self.a.jcc(Cc::Ne, pop_fail);
                self.a.mov_rm32(Reg::R11, Reg::R9, 8);
                self.a.test32_rr(Reg::R11, Reg::R11);
                self.a.jcc(Cc::Le, pop_fail);
                self.a.and32_ri(Reg::R10, 0xFF);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float64 as i32);
                self.a.jcc(Cc::A, pop_fail);
                self.a.cmp32_ri(Reg::R10, TypedArrayKind::Float16 as i32);
                self.a.jcc(Cc::E, pop_fail);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64(Reg::Rsp, slot_off, Reg::R9);
                self.a.mov_mr32(Reg::Rsp, slot_off + 8, Reg::R11);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R10);
                self.a.jmp(hoist_retry);

                self.a.bind_label(pop_fail);
                self.a.mov_mi64_sext(Reg::Rsp, slot_off, 1);

                self.a.bind_label(normal_entry);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                    }
                }
                self.load_reg_raw(Reg::Rcx, val_reg);
                if self.may_be_u48(val_reg) {
                    self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
                }
                if pkey.is_none() {
                    self.a.mov_rr(Reg::R8, Reg::Rsi);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shr_ri(Reg::R8, 48);
                    self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::R8, Reg::Rsi);
                    self.a.shl_ri(Reg::R8, 6);
                    self.a.add_rr(Reg::R8, Reg::R12);
                    self.a.movzx_rm16(Reg::R9, Reg::R8, 4);
                    self.a.test32_ri(Reg::R9, SET_PROP_KIND_FLAGS_MASK as i32);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                    self.a.jcc(Cc::Ne, str_miss);
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.shl_ri(Reg::R9, 32);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 0);
                    self.a.or_rr(Reg::R9, Reg::Rax);
                    self.a.cmp_rm64(Reg::R9, Reg::R10, 8);
                    self.a.jcc(Cc::Ne, str_try1);
                    self.a.mov_rm32(Reg::Rax, Reg::R10, 16);
                    self.a.mov_rm32(Reg::R11, Reg::R10, 20);
                    self.a.jmp(str_hit);
                    self.a.bind_label(str_try1);
                    self.a.cmp_rm64(Reg::R9, Reg::R10, 24);
                    self.a.jcc(Cc::Ne, str_try2);
                    self.a.mov_rm32(Reg::Rax, Reg::R10, 32);
                    self.a.mov_rm32(Reg::R11, Reg::R10, 36);
                    self.a.jmp(str_hit);
                    self.a.bind_label(str_try2);
                    self.a.cmp_rm64(Reg::R9, Reg::R10, 40);
                    self.a.jcc(Cc::Ne, str_miss);
                    self.a.mov_rm32(Reg::Rax, Reg::R10, 48);
                    self.a.mov_rm32(Reg::R11, Reg::R10, 52);
                    self.a.bind_label(str_hit);
                    self.a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
                    self.a.jcc(Cc::Ne, str_trans);
                    self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(str_trans);
                    self.a.jcc(Cc::S, str_ov_store);
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                    self.a.mov_mr32(Reg::R8, 0, Reg::R11);
                    self.a.sub32_ri(Reg::Rax, 8);
                    self.a.shr_ri(Reg::Rax, 3);
                    self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                    self.a.jmp(done);
                    self.a.bind_label(str_ov_store);
                    self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                    self.a.mov_rm32(Reg::R9, Reg::R8, 12);
                    self.a.cmp32_ri(Reg::R9, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::R9, 4);
                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm64(Reg::R10, Reg::R9, 8);
                    self.a.shl_ri(Reg::R10, 3);
                    self.a.cmp_rr(Reg::Rax, Reg::R10);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                    self.a.mov_mr64_sib(Reg::R9, Reg::Rax, 1, 0, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(str_miss);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::R8, Reg::R10);
                    self.a
                        .call_abs(loop_set_str_elem_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                }

                self.a.bind_label(slow_reload);
                self.load_reg_raw(Reg::Rsi, obj_reg);
                if self.may_be_u48(obj_reg) {
                    self.emit_canon_u48_inline(Reg::Rsi, Reg::R8);
                }
                if pkey.is_none() {
                    self.load_reg_raw(Reg::Rdx, key_reg);
                    if self.may_be_u48(key_reg) {
                        self.emit_canon_u48_inline(Reg::Rdx, Reg::R8);
                    }
                }
                self.load_reg_raw(Reg::Rcx, val_reg);
                if self.may_be_u48(val_reg) {
                    self.emit_canon_u48_inline(Reg::Rcx, Reg::R8);
                }
                self.a.bind_label(slow);
                self.emit_clear_cse_and_inline_on_slow(pc);
                // Invalidate ALL hoist slots on any SetElem slow path (OOB growth / coercion could mutate aliased buffers!)
                for s in 0..self.plan.ta_hoist_slots.len() {
                    self.a
                        .mov_mi64_sext(Reg::Rsp, self.ta_hoist_off + (s as i32) * 16, 0);
                }
                if let Some(pk) = pkey {
                    self.box_int_zext(Reg::Rdx, pk);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_set_elem as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
                return;
            }

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::R8);
            let idx_reg = if let Some(pk) = pkey {
                pk
            } else {
                self.load_reg_canon(Reg::Rdx, key_reg, Reg::R8);
                Reg::Rdx
            };
            self.load_reg_canon(Reg::Rcx, val_reg, Reg::R8);

            self.a.mov_rr(Reg::R8, Reg::Rsi);
            self.a.shr_ri(Reg::R8, 48);
            self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            if pkey.is_none() {
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);
            }

            self.a.test32_rr(idx_reg, idx_reg);
            self.a.jcc(Cc::S, slow);

            self.a.mov32_rr(Reg::R8, Reg::Rsi);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, check_ta);
            self.a.movzx_rm8(Reg::R9, Reg::R8, 5);
            self.a
                .test32_ri(Reg::R9, (SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR) as i32);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::R8, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);

            let idx_u64 = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                Reg::R9
            };
            self.a.cmp_rm64(idx_u64, Reg::R8, 8);
            self.a.jcc(Cc::Ae, slow);

            self.a.mov_rm64(Reg::R8, Reg::R8, 0);
            self.a.mov_mr64_sib(Reg::R8, idx_u64, 8, 0, Reg::Rcx);
            self.a.jmp(done);

            if pkey.is_none() {
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                self.a.movzx_rm16(Reg::R9, Reg::R8, 4);
                self.a.test32_ri(Reg::R9, SET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::Ne, str_miss);

                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm32(Reg::Rax, Reg::R8, 0);
                self.a.or_rr(Reg::R9, Reg::Rax);

                self.a.cmp_rm64(Reg::R9, Reg::R10, 8);
                self.a.jcc(Cc::Ne, str_try1);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 16);
                self.a.mov_rm32(Reg::R11, Reg::R10, 20);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try1);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 24);
                self.a.jcc(Cc::Ne, str_try2);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 32);
                self.a.mov_rm32(Reg::R11, Reg::R10, 36);
                self.a.jmp(str_hit);

                self.a.bind_label(str_try2);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 40);
                self.a.jcc(Cc::Ne, str_miss);
                self.a.mov_rm32(Reg::Rax, Reg::R10, 48);
                self.a.mov_rm32(Reg::R11, Reg::R10, 52);

                self.a.bind_label(str_hit);
                self.a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, str_trans);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
            }

            self.a.bind_label(done);

            // ---- Cold section ----
            self.a.enter_cold();

            // Cold TypedArray Write (keeps hot Array/Object I-cache razor-thin!)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a
                .cmp_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R9, 4);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R9, Reg::R10);
            self.a.mov_rm32(Reg::R10, Reg::R9, 12);
            self.a.test32_ri(
                Reg::R10,
                (TA_FLAG_IMMUTABLE | TA_FLAG_DETACHED_OR_RESIZABLE) as i32,
            );
            self.a.jcc(Cc::Ne, slow);
            let ta_idx = if let Some(pk) = pkey {
                pk
            } else {
                self.a.mov32_rr(Reg::R11, Reg::Rdx);
                Reg::R11
            };
            self.a.cmp_rm32(ta_idx, Reg::R9, 8);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rr(Reg::Rax, Reg::Rcx);
            self.a.shr_ri(Reg::Rax, 48);
            self.a.cmp32_ri(Reg::Rax, TAG_INT_HI);
            self.a.jcc(Cc::A, slow);
            self.a.mov_rm64(Reg::R8, Reg::R9, 0);
            self.a.and32_ri(Reg::R10, 0xFF);
            self.emit_ta_write_dispatch(ta_idx, done, slow);

            if pkey.is_none() {
                self.a.bind_label(str_trans);
                self.a.jcc(Cc::S, str_ov_store);
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.mov_mr32(Reg::R8, 0, Reg::R11);
                self.a.sub32_ri(Reg::Rax, 8);
                self.a.shr_ri(Reg::Rax, 3);
                self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                self.a.jmp(done);

                self.a.bind_label(str_ov_store);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R9, Reg::R8, 12);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R9, 8);
                self.a.shl_ri(Reg::R10, 3);
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0);
                self.a.mov_mr64_sib(Reg::R9, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.jmp(done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::R8, Reg::R10);
                self.a
                    .call_abs(loop_set_str_elem_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
            }

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            if let Some(pk) = pkey {
                self.box_int_zext(Reg::Rdx, pk);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_set_elem as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

        fn emit_get_length(&mut self, pc: usize, dst: u16, obj_reg: u16) {
            let check_ta = self.a.create_label();
            let str_len = self.a.create_label();
            let str_heap = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // Hoisted non-detached, non-resizable TypedArray length fast path (zero cold jump!)
            if let Some(slot) = self.active_ta_hoist(pc) {
                let slot_off = self.ta_hoist_off + (slot as i32) * 16;
                let hoist_miss = self.a.create_label();
                self.a.mov_rm64(Reg::Rax, Reg::Rsp, slot_off);
                self.a.cmp_ri(Reg::Rax, 1);
                self.a.jcc(Cc::Be, hoist_miss);
                // Only use hoisted length for TypedArray (`kind != 0x80`), whose length is
                // immutable inside call-free loops (Arrays could alias another growing slot).
                self.a.cmp_m8_i(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jcc(Cc::E, hoist_miss);
                self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8);
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.bind_label(hoist_miss);
            }

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);

            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, str_len);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.shl_ri(Reg::Rdx, 6);
            self.a.add_rr(Reg::Rdx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, check_ta);
            self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
            self.a.jcc(Cc::Ne, slow);
            self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm32(Reg::R8, Reg::Rdx, 8);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 8);
            self.a.cmp_ri(Reg::Rcx, i32::MAX);
            self.a.jcc(Cc::A, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            // Inline ASCII string length
            self.a.bind_label(str_len);
            self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
            self.a.lea_sib(Reg::Rdx, Reg::Rdx, Reg::Rdx, 2, 0);
            self.a.shl_ri(Reg::Rdx, 3);
            self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_STRINGS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::R8);

            self.a.movzx_rm8(Reg::Rcx, Reg::Rdx, 23);
            self.a.cmp32_ri(Reg::Rcx, 0xFD);
            self.a.jcc(Cc::Ae, str_heap);
            self.a.cmp32_ri(Reg::Rcx, 0x97);
            self.a.jcc(Cc::A, slow);

            self.a.mov_rm64(Reg::R8, Reg::Rdx, 0);
            self.a.mov_rm64(Reg::R9, Reg::Rdx, 8);
            self.a.or_rr(Reg::R8, Reg::R9);
            self.a.mov_rm64(Reg::R9, Reg::Rdx, 16);
            self.a.mov_r_imm64(Reg::R10, 0x00FF_FFFF_FFFF_FFFF);
            self.a.and_rr(Reg::R9, Reg::R10);
            self.a.or_rr(Reg::R8, Reg::R9);
            self.a.mov_r_imm64(Reg::R10, 0x8080_8080_8080_8080);
            self.a.test_rr(Reg::R8, Reg::R10);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm32(Reg::R8, 24);
            self.a.mov32_rr(Reg::R9, Reg::Rcx);
            self.a.and32_ri(Reg::R9, 0x7F);
            self.a.cmp32_ri(Reg::Rcx, 0x80);
            self.a.cmovcc(Cc::B, Reg::R9, Reg::R8);
            self.box_int_zext(Reg::Rax, Reg::R9);
            self.a.jmp(done);

            self.a.bind_label(str_heap);
            self.a.cmp_m8_i(Reg::Rdx, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 8);
            self.a.cmp_ri(Reg::Rcx, i32::MAX);
            self.a.jcc(Cc::A, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            // Cold TypedArray.length (when non-detached and non-resizable)
            self.a.bind_label(check_ta);
            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::TypedArray as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::R8, Reg::Rdx, 8);
            self.a
                .cmp_rm64(Reg::R8, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, slow);
            self.a.shl_ri(Reg::R8, 4);
            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_TYPED_ARRAY_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R8, Reg::R9);
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 12);
            self.a
                .test32_ri(Reg::Rcx, TA_FLAG_DETACHED_OR_RESIZABLE as i32);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::S, slow);
            self.box_int_zext(Reg::Rax, Reg::Rcx);
            self.a.jmp(done);

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_get_length as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }

    }

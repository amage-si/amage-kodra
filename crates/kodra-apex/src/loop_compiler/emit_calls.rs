impl<'a> LoopEmitter<'a> {
        fn detect_inline_math(
            &self,
            pc: usize,
            is_method: bool,
            fn_reg: u16,
            argc: u8,
        ) -> Option<InlineMathKind> {
            let unshifted_fn_reg = fn_reg.wrapping_sub(self.active_reg_base());
            let ch = self.active_chunk();
            if let Some(f) = self.inline_stack.last() {
                detect_inline_math_in_chunk(ch, &f.is_jump_target, pc, is_method, unshifted_fn_reg, argc)
            } else {
                detect_inline_math_in_chunk(ch, &self.plan.is_jump_target, pc, is_method, unshifted_fn_reg, argc)
            }
        }

        // ---- Direct 4-Way CallIcCell Dispatch (JS-to-JS + Native Built-ins + Inline SSE4.1 Math!) ----

        fn emit_call(&mut self, pc: usize, is_method: bool, dst: u16, fn_reg: u16, b: u16, argc: u8) {
            let argc_u = argc as usize;
            let first_arg = if is_method { b + 1 } else { b };
            if argc_u > 0 {
                self.prepare_contiguous_range(first_arg, argc_u);
            }
            let args_disp = (first_arg as i32) * 8;

            if is_method {
                self.load_reg_canon(Reg::Rsi, b, Reg::Rcx);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.load_reg_canon(Reg::Rax, fn_reg, Reg::Rcx);

            debug_assert!(self.call_arena_idx < self.call_arena_len);
            let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
            self.call_arena_idx += 1;

            let inline_math = self.detect_inline_math(pc, is_method, fn_reg, argc);
            let has_native = (is_method && argc <= 3) || (!is_method && (argc == 1 || argc == 2));
            let need_flag_check = is_method || has_native;

            let try_way1 = self.a.create_label();
            let try_way2 = self.a.create_label();
            let try_way3 = self.a.create_label();
            let ic_miss = self.a.create_label();
            let js_dispatch = self.a.create_label();
            let js_dispatch_have_fn = self.a.create_label();
            let slow_call = self.a.create_label();
            let after_call = self.a.create_label();
            let after_inline_math = self.a.create_label();
            let check_special_flag = if need_flag_check {
                Some(self.a.create_label())
            } else {
                None
            };
            let native_dispatch = if has_native {
                Some(self.a.create_label())
            } else {
                None
            };

            // Guard GC gen
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, ic_miss);

            // Way 0 (MRU)
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 8);
            self.a.jcc(Cc::Ne, try_way1);

            if let Some(mk) = inline_math {
                // Zero-C-ABI inline SSE4.1 hot path for `Math.{floor,ceil,trunc,round,abs,sqrt,imul}`!
                let not_inline_math = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a
                    .cmp32_ri(Reg::Rdx, (CALL_IC_FLAG_NATIVE | mk.math_tag()) as i32);
                self.a.jcc(Cc::Ne, not_inline_math);
                match mk {
                    InlineMathKind::Floor | InlineMathKind::Ceil | InlineMathKind::Trunc => {
                        let mode = match mk {
                            InlineMathKind::Floor => ROUNDSD_FLOOR,
                            InlineMathKind::Ceil => ROUNDSD_CEIL,
                            InlineMathKind::Trunc => ROUNDSD_TRUNC,
                            _ => unreachable!(),
                        };
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, after_inline_math);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.roundsd(Xmm::Xmm0, Xmm::Xmm0, mode);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Round => {
                        let no_bump = self.a.create_label();
                        let not_neg_zero = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, after_inline_math);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, ROUNDSD_FLOOR);
                        self.a.movsd_rr(Xmm::Xmm2, Xmm::Xmm0);
                        self.a.subsd(Xmm::Xmm2, Xmm::Xmm1);
                        self.a.mov_r_imm64(Reg::Rcx, 0.5f64.to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm3, Reg::Rcx);
                        self.a.ucomisd(Xmm::Xmm2, Xmm::Xmm3);
                        self.a.jcc(Cc::B, no_bump);
                        self.a.mov_r_imm64(Reg::Rcx, 1.0f64.to_bits());
                        self.a.movq_xmm_r64(Xmm::Xmm3, Reg::Rcx);
                        self.a.addsd(Xmm::Xmm1, Xmm::Xmm3);
                        self.a.bind_label(no_bump);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm1);
                        self.a.test_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::Ne, not_neg_zero);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::Ns, not_neg_zero);
                        self.a.mov_r_imm64(Reg::Rax, (-0.0f64).to_bits());
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(not_neg_zero);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm1, Xmm::Xmm0, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Abs => {
                        let abs_f64 = self.a.create_label();
                        let abs_i32_min = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, abs_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::Ns, after_inline_math);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, abs_i32_min);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(abs_i32_min);
                        self.a.mov_r_imm64(Reg::Rax, 2147483648.0f64.to_bits());
                        self.a.jmp(after_inline_math);
                        self.a.bind_label(abs_f64);
                        self.a.mov_r_imm64(Reg::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Sqrt => {
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::Rax, Reg::Rcx, false, slow_call);
                        self.a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0);
                        self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(after_inline_math);
                    }
                    InlineMathKind::Imul => {
                        let a_f64 = self.a.create_label();
                        let a_ok = self.a.create_label();
                        let b_f64 = self.a.create_label();
                        let b_ok = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, a_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::R9, Reg::Rax);
                        self.a.jmp(a_ok);
                        self.a.bind_label(a_f64);
                        self.emit_f64_to_i32_checked(Reg::R9, Reg::Rax, Reg::Rcx, slow_call);
                        self.a.bind_label(a_ok);
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, b_f64);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.mov32_rr(Reg::R10, Reg::Rdx);
                        self.a.jmp(b_ok);
                        self.a.bind_label(b_f64);
                        self.emit_f64_to_i32_checked(Reg::R10, Reg::Rdx, Reg::Rcx, slow_call);
                        self.a.bind_label(b_ok);
                        self.a.imul32_rr(Reg::R9, Reg::R10);
                        self.box_int_zext(Reg::Rax, Reg::R9);
                        self.a.jmp(after_inline_math);
                    }
                }
                self.a.bind_label(not_inline_math);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                if let Some(spec_lbl) = check_special_flag {
                    self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                    self.a.jcc(Cc::Ne, spec_lbl);
                }
            } else {
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                if let Some(spec_lbl) = check_special_flag {
                    self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                    self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                    self.a.jcc(Cc::Ne, spec_lbl);
                }
            }

            // Direct JS Closure dispatch
            self.a.bind_label(js_dispatch);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            self.a.bind_label(js_dispatch_have_fn);
            // If this call sits inside a pure inlined callee with live caller CSE slots,
            // taking any real JS call path invalidates those CSE slots before invoking JS.
            if !self.inline_stack.is_empty() {
                self.emit_clear_cse_and_inline_on_slow(pc);
            }
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rcx, 0, 0);
            self.a.jcc(Cc::Ne, slow_call);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            // Sound `CALL_IC_FLAG_NO_UPVALUES` optimization:
            // When callee has `uv_len == 0` (`R11 == 0`), we NEVER touch `VM_JIT_CLOSURE_UV_PTR_OFF`
            // (so caller's `uv_ptr` stays untouched AND any nested call to a closure WITH upvalues
            // saves & restores it cleanly — saving 5 memory ops on every no-upvalue JS call!).
            let js_dispatch_with_uv = self.a.create_label();
            self.a.test_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, js_dispatch_with_uv);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            let record_fb = self.a.create_label();
            let do_js_call = self.a.create_label();
            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::B, record_fb);
            self.a.bind_label(do_js_call);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            // RSI already holds this_val!
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rdx, Reg::R13);
            } else {
                self.a.lea(Reg::Rdx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);

            self.a.bind_label(after_call);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.bind_label(after_inline_math);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();

            // Cold JS dispatch when callee HAS upvalues (`R11 != 0`): save/set/restore `UV_PTR`!
            let record_fb_uv = self.a.create_label();
            let do_js_call_uv = self.a.create_label();
            self.a.bind_label(js_dispatch_with_uv);
            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::B, record_fb_uv);
            self.a.bind_label(do_js_call_uv);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rdx, Reg::R13);
            } else {
                self.a.lea(Reg::Rdx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            self.a.jmp(after_call);

            self.a.bind_label(record_fb_uv);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            if is_method {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                self.a.mov_rr(Reg::R8, Reg::Rsi);
            } else {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.active_chunk_idx() as u32);
            self.a.mov_r_imm32(Reg::Rdx, pc as u32);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            self.a
                .call_abs(loop_record_call_feedback as *const () as usize);
            self.a.mov_rm64(Reg::R10, Reg::Rsp, TMP_SLOT3_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.a.jmp(do_js_call_uv);

            self.a.bind_label(record_fb);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            if is_method {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                self.a.mov_rr(Reg::R8, Reg::Rsi);
            } else {
                self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.active_chunk_idx() as u32);
            self.a.mov_r_imm32(Reg::Rdx, pc as u32);
            self.a.mov32_rr(Reg::Rcx, Reg::R9);
            self.a
                .call_abs(loop_record_call_feedback as *const () as usize);
            self.a.mov_rm64(Reg::R10, Reg::Rsp, TMP_SLOT3_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
            }
            self.a.jmp(do_js_call);

            // Way 1
            self.a.bind_label(try_way1);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 32);
            self.a.jcc(Cc::Ne, try_way2);
            self.a.mov_rm32(Reg::R9, Reg::R8, 48);
            self.a.mov_rm64(Reg::R11, Reg::R8, 40);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 52);
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            // Way 2
            self.a.bind_label(try_way2);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 56);
            self.a.jcc(Cc::Ne, try_way3);
            self.a.mov_rm32(Reg::R9, Reg::R8, 72);
            self.a.mov_rm64(Reg::R11, Reg::R8, 64);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 76);
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            // Way 3
            self.a.bind_label(try_way3);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 80);
            self.a.jcc(Cc::Ne, ic_miss);
            self.a.mov_rm32(Reg::R9, Reg::R8, 96);
            self.a.mov_rm64(Reg::R11, Reg::R8, 88);
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 100);
                self.a.test32_ri(Reg::Rdx, CALL_IC_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            }
            self.a.jmp(js_dispatch);

            if let Some(spec_lbl) = check_special_flag {
                self.a.bind_label(spec_lbl);
                let sloppy_lbl = if is_method && has_native {
                    let l = self.a.create_label();
                    self.a.jcc(Cc::Ns, l);
                    Some(l)
                } else {
                    None
                };

                if let Some(nat_lbl) = native_dispatch {
                    self.a.bind_label(nat_lbl);
                    if !self.inline_stack.is_empty() {
                        self.emit_clear_cse_and_inline_on_slow(pc);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if is_method && argc == 0 {
                        self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 1 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 8);
                        self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
                    } else if is_method && argc == 3 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 8);
                        self.a.mov_rm64(Reg::R8, Reg::R13, args_disp + 16);
                    } else if !is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
                    } else {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                    }
                    self.a.call_r(Reg::R11);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, after_call);
                    self.a.jmp(slow_call);
                }

                if is_method {
                    if let Some(sl_lbl) = sloppy_lbl {
                        self.a.bind_label(sl_lbl);
                    }
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::E, js_dispatch);
                    self.a.jmp(slow_call);
                }
            }

            let try_native_miss = if has_native {
                Some(self.a.create_label())
            } else {
                None
            };
            self.a.bind_label(ic_miss);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow_call);

            self.a.mov32_rr(Reg::R10, Reg::Rax);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
            self.a.jcc(Cc::Ne, try_native_miss.unwrap_or(slow_call));

            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.shl_ri(Reg::Rcx, 4);
            self.a.add_rr(Reg::R10, Reg::Rcx);
            self.a.mov_rm32(Reg::R9, Reg::R10, 0);
            self.a.mov_rm64(Reg::R11, Reg::R10, 8);
            // Zero `R11` iff `ClosureHeader.uv_len == 0` so `R11 == 0` signals `CALL_IC_FLAG_NO_UPVALUES`!
            let miss_has_uv = self.a.create_label();
            self.a.cmp_m32_i(Reg::R10, 4, 0);
            self.a.jcc(Cc::Ne, miss_has_uv);
            self.a.xor32_rr(Reg::R11, Reg::R11);
            self.a.bind_label(miss_has_uv);

            self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow_call);

            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
            self.a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
            self.a.test32_ri(
                Reg::Rdx,
                (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
            );
            self.a.jcc(Cc::Ne, slow_call);
            if is_method {
                let miss_recv_ok = self.a.create_label();
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                );
                self.a.setcc_zext(Cc::E, Reg::Rdx);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, miss_recv_ok);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow_call);
                self.a.bind_label(miss_recv_ok);
            } else {
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                );
                self.a.jcc(Cc::E, slow_call);
            }

            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            let reset_cell = self.a.create_label();
            let latch_mega = self.a.create_label();
            let write_way0 = self.a.create_label();
            let skip_late_fb = self.a.create_label();

            self.a.cmp_m8_i(Reg::R8, 105, 0);
            self.a.jcc(Cc::Ne, js_dispatch_have_fn);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, reset_cell);

            self.a.cmp_m32_i(Reg::R8, 108, 12);
            self.a.jcc(Cc::Ae, latch_mega);
            self.a.add_m8_i(Reg::R8, 108, 1);

            self.a.cmp_m32_i(Reg::R8, 108, 5);
            self.a.jcc(Cc::Ae, skip_late_fb);
            self.a.cmp_m8_i(Reg::R8, 104, 4);
            self.a.jcc(Cc::Ne, skip_late_fb);
            self.a.add_m8_i(Reg::R8, 104, 0xFF);
            self.a.bind_label(skip_late_fb);

            // Shift 2 -> 3, 1 -> 2, 0 -> 1
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 56);
            self.a.mov_mr64(Reg::R8, 80, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 64);
            self.a.mov_mr64(Reg::R8, 88, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 72);
            self.a.mov_mr64(Reg::R8, 96, Reg::Rcx);

            self.a.mov_rm64(Reg::Rcx, Reg::R8, 32);
            self.a.mov_mr64(Reg::R8, 56, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 40);
            self.a.mov_mr64(Reg::R8, 64, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 48);
            self.a.mov_mr64(Reg::R8, 72, Reg::Rcx);

            self.a.mov_rm64(Reg::Rcx, Reg::R8, 8);
            self.a.mov_mr64(Reg::R8, 32, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 16);
            self.a.mov_mr64(Reg::R8, 40, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::R8, 24);
            self.a.mov_mr64(Reg::R8, 48, Reg::Rcx);
            self.a.jmp(write_way0);

            self.a.bind_label(latch_mega);
            self.a.mov_mi64_sext(Reg::R8, 0, -1);
            self.a.add_m8_i(Reg::R8, 105, 1);
            self.a.jmp(js_dispatch_have_fn);

            self.a.bind_label(reset_cell);
            self.a.mov_mr64(Reg::R8, 0, Reg::Rcx);
            self.a.mov_mi32(Reg::R8, 108, 1);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.mov_mr64(Reg::R8, 32, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 56, Reg::Rcx);
            self.a.mov_mr64(Reg::R8, 80, Reg::Rcx);

            self.a.bind_label(write_way0);
            self.a.mov_mr64(Reg::R8, 8, Reg::Rax);
            self.a.mov_mr64(Reg::R8, 16, Reg::R11);
            self.a.mov_mr32(Reg::R8, 24, Reg::R9);
            if !is_method {
                self.a.mov_r_imm32(Reg::Rdx, CALL_IC_FLAG_JS_SAFE_THIS);
            }
            let write_way0_has_uv = self.a.create_label();
            self.a.test_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, write_way0_has_uv);
            self.a.add32_ri(Reg::Rdx, CALL_IC_FLAG_NO_UPVALUES as i32);
            self.a.bind_label(write_way0_has_uv);
            self.a.mov_mr32(Reg::R8, 28, Reg::Rdx);
            self.a.jmp(js_dispatch_have_fn);

            if let Some(try_nat_lbl) = try_native_miss {
                self.a.bind_label(try_nat_lbl);
                if is_method {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R8);
                self.a.mov_rr(Reg::Rdx, Reg::Rax);
                let packed_meta = ((u32::from(is_method)) << 8) | (argc as u32);
                self.a.mov_r_imm32(Reg::Rcx, packed_meta);
                self.a
                    .call_abs(loop_call_ic_resolve_native as *const () as usize);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow_call);

                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                if is_method {
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
                }
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.jmp(native_dispatch.unwrap());
            }

            self.a.bind_label(slow_call);
            self.emit_clear_cse_and_inline_on_slow(pc);
            self.load_reg_raw(Reg::Rsi, fn_reg);
            if self.may_be_u48(fn_reg) {
                self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
            }
            if is_method {
                self.load_reg_raw(Reg::Rdx, b);
                if self.may_be_u48(b) {
                    self.emit_canon_u48_inline(Reg::Rdx, Reg::Rcx);
                }
            } else {
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rcx, Reg::R13);
            } else {
                self.a.lea(Reg::Rcx, Reg::R13, args_disp);
            }
            self.a.mov_r_imm32(Reg::R8, argc as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.a.jmp(after_call);

            self.a.leave_cold();
        }

        // ---- 1..3-Way Polymorphic Depth-2 Bytecode-to-x64 Micro-Inlining ----

        /// Emit a `known_this_shape`-folded `GetProp(shifted_dst, this, ic_idx)` inside an active
        /// inlined callee branch:
        /// - When `!this_ptr_maybe_invalidated && !needs_proto_epoch`: **2–3 instructions, ZERO
        ///   tag check, ZERO shape check, ZERO branch, ZERO IC cell!**
        /// - When `this_ptr_maybe_invalidated`: 1 predicted-not-taken `test rdx, rdx; jz fallback`
        ///   protecting against any earlier cold `valueOf`/getter slow path mutating `this`!
        fn emit_known_this_get_prop(
            &mut self,
            callee_pc: usize,
            shifted_dst: u16,
            ic_idx: u16,
            kind: KnownSlotKind,
            this_off: i32,
            this_ptr_off: i32,
            maybe_invalidated: bool,
            proto_epoch_checked: bool,
            expected_proto_epoch: u64,
        ) {
            let needs_fallback = maybe_invalidated
                || matches!(
                    kind,
                    KnownSlotKind::OwnOverflow { .. } | KnownSlotKind::ProtoOverflow { .. }
                )
                || (kind.needs_proto_epoch() && !proto_epoch_checked);

            let fallback = if needs_fallback {
                Some(self.a.create_label())
            } else {
                None
            };
            let done = self.a.create_label();

            match kind {
                KnownSlotKind::OwnInline { byte_off } => {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                    if let Some(fb) = fallback {
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    self.a.mov_rm64(Reg::Rax, Reg::Rdx, byte_off);
                }
                KnownSlotKind::OwnOverflow { ov_idx, byte_off } => {
                    let fb = fallback.unwrap();
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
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
                KnownSlotKind::ProtoInline {
                    proto_oid,
                    byte_off,
                } => {
                    if let Some(fb) = fallback {
                        if maybe_invalidated {
                            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            self.a.jcc(Cc::E, fb);
                        }
                        if maybe_invalidated || !proto_epoch_checked {
                            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a.mov_r_imm64(Reg::R8, expected_proto_epoch);
                            self.a.cmp_rr(Reg::Rcx, Reg::R8);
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
                    let fb = fallback.unwrap();
                    if maybe_invalidated {
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, this_ptr_off);
                        self.a.test_rr(Reg::Rdx, Reg::Rdx);
                        self.a.jcc(Cc::E, fb);
                    }
                    if maybe_invalidated || !proto_epoch_checked {
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a.mov_r_imm64(Reg::R8, expected_proto_epoch);
                        self.a.cmp_rr(Reg::Rcx, Reg::R8);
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
            self.store_reg_raw(shifted_dst, Reg::Rax);

            if let Some(fb) = fallback {
                self.a.enter_cold();
                self.a.bind_label(fb);
                self.emit_clear_cse_and_inline_on_slow(callee_pc);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, this_off);
                self.a.mov_r_imm32(Reg::Rdx, ic_idx as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(callee_pc));
                self.a
                    .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
        }

        /// Emit a 1..3-way polymorphic depth-1 or depth-2 micro-inlined `Op::Call`/`Op::CallThis`
        /// with fused `GetProp` elimination, unconditional `known_this_shape` propagation, and
        /// 100%-sound cold guard-miss fallback (`jit_get_prop_at` + `jit_call_at`)!
        fn emit_inlined_call(&mut self, call_pc: usize, site: &InlineSitePlan) {
            let caller_base = self.active_reg_base();
            let shifted_dst = site.dst.wrapping_add(caller_base);
            let shifted_fn_reg = site.fn_reg.wrapping_add(caller_base);
            let shifted_arg_base = site.arg_base.wrapping_add(caller_base);
            let argc_u = site.argc as usize;
            let shifted_first_arg = if site.is_method {
                shifted_arg_base.wrapping_add(1)
            } else {
                shifted_arg_base
            };
            let arg_f64_mask = self.active_call_arg_f64_mask(call_pc);
            let depth = self.inline_stack.len();
            debug_assert!(depth < MAX_INLINE_DEPTH);

            let after_inline = self.a.create_label();
            let miss_lbl = self.a.create_label();
            let branch_lbls: Vec<Label> = (0..site.branches.len())
                .map(|_| self.a.create_label())
                .collect();

            // Check if this is a zero-guard depth-2 `this.method()` where the enclosing depth-1
            // branch ALREADY proved `this`'s exact shape AND `proto_epoch`!
            let mut has_miss_jump = true;
            let all_recv_shape = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::ReceiverShapeMethod { .. }));
            let all_callee_and_recv = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::CalleeChunkAndRecvShape { .. }));
            let all_callee_exact = site
                .branches
                .iter()
                .all(|b| matches!(b.guard, InlineGuard::CalleeExact { .. }));

            let depth2_known_this_hit = if all_recv_shape && site.branches.len() == 1 && site.is_method {
                if let (
                    Some(parent),
                    InlineGuard::ReceiverShapeMethod {
                        recv_shape,
                        expected_proto_epoch,
                        ..
                    },
                ) = (self.inline_stack.last(), site.branches[0].guard)
                {
                    if parent.known_this_shape == Some(recv_shape)
                        && site.arg_base < 64
                        && (parent.this_regs_mask & (1u64 << site.arg_base)) != 0
                    {
                        Some((
                            parent.this_off,
                            parent.this_ptr_off,
                            parent.this_ptr_maybe_invalidated,
                            parent.proto_epoch_checked
                                && parent.expected_proto_epoch == expected_proto_epoch,
                            expected_proto_epoch,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            // ---- 1. Guard Dispatch ----
            if let Some((p_this_off, p_ptr_off, p_maybe_inv, p_epoch_ok, exp_epoch)) =
                depth2_known_this_hit
            {
                // Depth-2 `this.netAmount()`: `this` shape is ALREADY proven and its slots are reused!
                if p_maybe_inv {
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, p_ptr_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, miss_lbl);
                }
                if p_maybe_inv || !p_epoch_ok {
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a.mov_r_imm64(Reg::Rcx, exp_epoch);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, miss_lbl);
                } else {
                    // 0 guards emitted -> 0 jumps to `miss_lbl` AND 0 redundant loads/stores!
                    let _ = p_this_off;
                    has_miss_jump = false;
                }
                // Falls straight into `branch_lbls[0]` reusing depth-1's `this_off`/`this_ptr_off`!
            } else if all_recv_shape {
                // Fused 1..3-way `ReceiverShapeMethod` dispatch:
                // 1 proto_epoch check + 1 TAG_OBJ/kind check + 1 shape load + 1..3 compares!
                let InlineGuard::ReceiverShapeMethod {
                    expected_proto_epoch,
                    ..
                } = site.branches[0].guard
                else {
                    unreachable!();
                };
                let any_special_atom = site.branches.iter().any(|b| {
                    matches!(
                        b.guard,
                        InlineGuard::ReceiverShapeMethod { method_atom, .. }
                            if bb_cse::is_special_prop(method_atom)
                    )
                });
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.mov_r_imm64(Reg::Rcx, expected_proto_epoch);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, miss_lbl);

                // If `depth == 0` and `ev` ALREADY has a live CSE slot (`StartGroup` / `StartPolyGroup`)
                // matching `site.branches`, dispatch straight off `(ptr, way)` with ZERO tag/kind/oid/shape checks!
                let live_recv_cse = if depth == 0 && !any_special_atom {
                    self.plan.cse_plan.call_recv_cse_at(call_pc).and_then(|crc| {
                        let n = crc.count as usize;
                        let mut way_br = [usize::MAX; 3];
                        for w in 0..n {
                            let sh = crc.shapes[w];
                            way_br[w] = site
                                .branches
                                .iter()
                                .position(|b| {
                                    matches!(
                                        b.guard,
                                        InlineGuard::ReceiverShapeMethod { recv_shape, .. }
                                            if recv_shape == sh
                                    )
                                })
                                .unwrap_or(usize::MAX);
                        }
                        if (0..n).any(|w| way_br[w] != usize::MAX) {
                            Some((crc.slot, n, way_br))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                if let Some((slot, n, way_br)) = live_recv_cse {
                    let slot_off = self.cse_off + (slot as i32) * 16;
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, slot_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, miss_lbl);
                    // `rdx != 0` proves `ev` is a verified `TAG_OBJ` (never `TAG_U48`!): 1 L1 load!
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if n == 1 {
                        let bi = way_br[0];
                        if bi != 0 {
                            self.a.jmp(if bi == usize::MAX {
                                miss_lbl
                            } else {
                                branch_lbls[bi]
                            });
                        }
                    } else {
                        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, slot_off + 8);
                        for w in 0..(n - 1) {
                            let bi = way_br[w];
                            self.a.cmp32_ri(Reg::Rcx, w as i32);
                            self.a.jcc(
                                Cc::E,
                                if bi == usize::MAX {
                                    miss_lbl
                                } else {
                                    branch_lbls[bi]
                                },
                            );
                        }
                        let last_bi = way_br[n - 1];
                        if last_bi != 0 {
                            self.a.jmp(if last_bi == usize::MAX {
                                miss_lbl
                            } else {
                                branch_lbls[last_bi]
                            });
                        }
                    }
                } else {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_lbl);

                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12); // RDX = &objects[recv_oid]
                    if any_special_atom {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                        self.a.jcc(Cc::Ne, miss_lbl);
                    } else {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::Ae, miss_lbl);
                    }

                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 0); // recv.shape
                    if site.branches.len() == 1 {
                        let InlineGuard::ReceiverShapeMethod { recv_shape, .. } =
                            site.branches[0].guard
                        else {
                            unreachable!();
                        };
                        self.a.cmp32_ri(Reg::Rax, recv_shape as i32);
                        self.a.jcc(Cc::Ne, miss_lbl);
                        // Falls straight into `branch_lbls[0]`!
                    } else {
                        for (i, br) in site.branches.iter().enumerate() {
                            let InlineGuard::ReceiverShapeMethod { recv_shape, .. } = br.guard else {
                                unreachable!();
                            };
                            self.a.cmp32_ri(Reg::Rax, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        self.a.jmp(miss_lbl);
                    }
                }
            } else if all_callee_and_recv {
                // Non-fused `CallThis` with known receiver shape (`CalleeChunkAndRecvShape`):
                // 100% GC-IMMUNE & checkpoint-immune — verifies `callee.kind == Closure &&
                // uv_len == 0 && chunk_idx == br.callee_chunk_idx` + `recv.shape == recv_shape`!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov32_rr(Reg::R10, Reg::R8);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::R8, Reg::R10, 0); // R8d = callee chunk_idx!

                self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, miss_lbl);
                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0); // R9d = recv.shape

                for (i, br) in site.branches.iter().enumerate() {
                    let InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. } = br.guard else {
                        unreachable!();
                    };
                    let next_chk = self.a.create_label();
                    self.a.cmp32_ri(Reg::R9, recv_shape as i32);
                    self.a.jcc(Cc::Ne, next_chk);
                    self.a.cmp32_ri(Reg::R8, br.callee_chunk_idx as i32);
                    self.a.jcc(Cc::E, branch_lbls[i]);
                    self.a.bind_label(next_chk);
                }
                self.a.jmp(miss_lbl);
            } else if all_callee_exact {
                // Monomorphic `Op::Call` or receiver-agnostic `Op::CallThis` (`CalleeExact`):
                // 100% GC-IMMUNE & checkpoint-immune via `ClosureHeader.{chunk_idx, uv_len == 0}`!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                if site.is_method && site.branches.iter().any(|b| b.uses_this) {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                }
                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov32_rr(Reg::R10, Reg::R8);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                self.a.jcc(Cc::Ne, miss_lbl);
                self.a.mov_rm32(Reg::R9, Reg::R10, 0); // R9d = callee chunk_idx!

                if site.branches.len() == 1 {
                    self.a
                        .cmp32_ri(Reg::R9, site.branches[0].callee_chunk_idx as i32);
                    self.a.jcc(Cc::Ne, miss_lbl);
                } else {
                    for (i, br) in site.branches.iter().enumerate() {
                        self.a.cmp32_ri(Reg::R9, br.callee_chunk_idx as i32);
                        self.a.jcc(Cc::E, branch_lbls[i]);
                    }
                    self.a.jmp(miss_lbl);
                }
            } else {
                // Mixed branch guards fallback (rare): 100% GC-immune per-branch test!
                self.load_reg_canon(Reg::R8, shifted_fn_reg, Reg::Rcx);
                if site.is_method {
                    self.load_reg_canon(Reg::Rsi, shifted_arg_base, Reg::Rcx);
                }
                for (i, br) in site.branches.iter().enumerate() {
                    let next_chk = self.a.create_label();
                    match br.guard {
                        InlineGuard::CalleeExact { .. } => {
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::R10, Reg::R8);
                            self.a.shl_ri(Reg::R10, 6);
                            self.a.add_rr(Reg::R10, Reg::R12);
                            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::R10, Reg::Rcx);
                            self.a.cmp_m32_i(Reg::R10, 4, 0);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        InlineGuard::CalleeChunkAndRecvShape { recv_shape, .. } => {
                            self.a.mov_rr(Reg::Rcx, Reg::R8);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::R10, Reg::R8);
                            self.a.shl_ri(Reg::R10, 6);
                            self.a.add_rr(Reg::R10, Reg::R12);
                            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                            self.a.shl_ri(Reg::Rcx, 4);
                            self.a
                                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                            self.a.add_rr(Reg::R10, Reg::Rcx);
                            self.a.cmp_m32_i(Reg::R10, 4, 0);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                            self.a.shl_ri(Reg::Rdx, 6);
                            self.a.add_rr(Reg::Rdx, Reg::R12);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                            self.a.jcc(Cc::Ae, next_chk);
                            self.a.cmp_m32_i(Reg::Rdx, 0, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                        InlineGuard::ReceiverShapeMethod {
                            recv_shape,
                            expected_proto_epoch,
                            ..
                        } => {
                            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                            self.a.mov_r_imm64(Reg::Rcx, expected_proto_epoch);
                            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                            self.a.shr_ri(Reg::Rcx, 48);
                            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                            self.a.shl_ri(Reg::Rdx, 6);
                            self.a.add_rr(Reg::Rdx, Reg::R12);
                            self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                            self.a.jcc(Cc::Ae, next_chk);
                            self.a.cmp_m32_i(Reg::Rdx, 0, recv_shape as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
                    }
                    self.a.bind_label(next_chk);
                }
                self.a.jmp(miss_lbl);
            }

            // Track caller CSE mask when entering depth-1 from caller!
            let prev_caller_cse_mask = self.active_caller_cse_mask;
            if depth == 0 {
                self.active_caller_cse_mask = self
                    .plan
                    .cse_plan
                    .slow_clear_mask
                    .get(call_pc)
                    .copied()
                    .unwrap_or(0);
            }

            // ---- 2. Emit Each Inline Branch Body ----
            let (this_off, this_ptr_off, reuse_parent_this) =
                if let Some((p_this_off, p_ptr_off, _, _, _)) = depth2_known_this_hit {
                    // Depth-2 `this.method()` shares the EXACT same `this` & `this_ptr` as depth-1!
                    (p_this_off, p_ptr_off, true)
                } else {
                    let off = self.inline_this_off + (depth as i32) * 16;
                    (off, off + 8, false)
                };

            for (bi, br) in site.branches.iter().enumerate() {
                self.a.bind_label(branch_lbls[bi]);
                let callee_ch = &self.vm.program.chunks[br.callee_chunk_idx];

                // ECMA-262 §10.2.1.2 soundness for sloppy callees reading `this` under `CalleeExact`:
                // - Method call: `this` MUST already be `TAG_OBJ` (primitives/null/undefined box or become globalThis on slow path).
                // - Plain call: `this` MUST become `globalThis` via slow path.
                if br.uses_this
                    && matches!(br.guard, InlineGuard::CalleeExact { .. })
                    && !callee_ch.is_strict
                {
                    has_miss_jump = true;
                    if site.is_method {
                        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, miss_lbl);
                    } else {
                        self.a.jmp(miss_lbl);
                    }
                }

                // Store `this` & verified `this_ptr` BEFORE copying arguments (skipped when reusing depth-1 slots)!
                if !reuse_parent_this && (br.uses_this || br.known_this_shape.is_some()) {
                    if site.is_method {
                        self.a.mov_mr64(Reg::Rsp, this_off, Reg::Rsi);
                        if br.known_this_shape.is_some() {
                            self.a.mov_mr64(Reg::Rsp, this_ptr_off, Reg::Rdx);
                        }
                    } else {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.a.mov_mr64(Reg::Rsp, this_off, Reg::Rax);
                    }
                }

                // Copy caller args `0..min(argc, param_count)` directly into `[R13 + (reg_base + k)*8]`
                let pcount = br.param_count as usize;
                let copy_n = argc_u.min(pcount);
                for k in 0..copy_n {
                    self.load_reg_canon(Reg::Rax, shifted_first_arg.wrapping_add(k as u16), Reg::Rcx);
                    self.a.mov_mr64(
                        Reg::R13,
                        ((br.reg_base as usize + k) * 8) as i32,
                        Reg::Rax,
                    );
                }

                let hints = analyze_callee_local_hints(callee_ch, arg_f64_mask);

                // Fill missing params & any non-param locals that may be read before def with UNDEFINED
                if copy_n < pcount || !hints.init_undef_locals.is_empty() {
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    for k in copy_n..pcount {
                        self.a.mov_mr64(
                            Reg::R13,
                            ((br.reg_base as usize + k) * 8) as i32,
                            Reg::Rax,
                        );
                    }
                    for &lr in &hints.init_undef_locals {
                        self.a.mov_mr64(
                            Reg::R13,
                            ((br.reg_base as usize + lr as usize) * 8) as i32,
                            Reg::Rax,
                        );
                    }
                }

                let (proto_epoch_checked, expected_proto_epoch) = match br.guard {
                    InlineGuard::ReceiverShapeMethod {
                        expected_proto_epoch,
                        ..
                    } => (true, expected_proto_epoch),
                    _ => (false, self.plan.snapshot_proto_epoch),
                };

                let ret_lbl = self.a.create_label();
                let callee_labels: Vec<Label> = (0..callee_ch.code.len())
                    .map(|_| self.a.create_label())
                    .collect();

                self.inline_stack.push(InlineFrameState {
                    callee_chunk_idx: br.callee_chunk_idx,
                    callee_chunk: callee_ch,
                    reg_base: br.reg_base,
                    this_off,
                    this_ptr_off,
                    known_this_shape: br.known_this_shape,
                    this_ptr_maybe_invalidated: false,
                    proto_epoch_checked,
                    expected_proto_epoch,
                    this_regs_mask: 0,
                    pc_labels: callee_labels,
                    ret_lbl,
                    is_jump_target: hints.is_jump_target,
                    float_known_pc: hints.float_known_pc,
                    rhs_const_i32: hints.rhs_const_i32,
                    call_arg_f64_mask: hints.call_arg_f64_mask,
                });

                for cpc in 0..callee_ch.code.len() {
                    let clbl = self.inline_stack.last().unwrap().pc_labels[cpc];
                    self.a.bind_label(clbl);

                    if self.inline_stack.last().unwrap().is_jump_target[cpc] {
                        self.inline_stack.last_mut().unwrap().this_regs_mask = 0;
                    }

                    // 1. Skip fused depth-2 `GetProp`!
                    if br.is_nested_fused_get_prop(cpc) {
                        let ins = callee_ch.code[cpc];
                        if ins.dst < 64 {
                            self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                !(1u64 << ins.dst);
                        }
                        continue;
                    }

                    // 2. Depth-2 nested inlined call!
                    if let Some(nested_site) = br.nested_site_at_pc(cpc) {
                        self.emit_inlined_call(cpc, nested_site);
                        let frame = self.inline_stack.last_mut().unwrap();
                        if nested_site.dst < 64 {
                            frame.this_regs_mask &= !(1u64 << nested_site.dst);
                        }
                        if !nested_site
                            .branches
                            .iter()
                            .all(|nb| is_inline_branch_pure_for_cse(self.vm, nb))
                        {
                            frame.known_this_shape = None;
                        }
                        continue;
                    }

                    let ins = callee_ch.code[cpc];

                    // 2b. Eliminate dead `Op::LoadThis dst` immediately before a folded `this.prop`
                    //     (`emit_known_this_get_prop` uses `this_ptr_off` & `this_off` on both hot
                    //     and cold paths, never reading `[R13 + dst*8]`!).
                    if ins.op == Op::LoadThis && ins.dst < 64 {
                        let skip_dead_load_this = {
                            let frame = self.inline_stack.last().unwrap();
                            frame.known_this_shape.is_some_and(|sh_id| {
                                let nxt = cpc + 1;
                                if nxt >= callee_ch.code.len() || frame.is_jump_target[nxt] {
                                    return false;
                                }
                                let nins = callee_ch.code[nxt];
                                if nins.op != Op::GetProp || nins.a != ins.dst {
                                    return false;
                                }
                                let ok_fold = callee_ch
                                    .prop_ics
                                    .get(nins.b as usize)
                                    .and_then(|ic| {
                                        bb_cse::resolve_unconditional_shape_prop(
                                            self.vm, sh_id, ic.atom,
                                        )
                                    })
                                    .is_some();
                                if !ok_fold {
                                    return false;
                                }
                                // Verify `ins.dst` is never read again after `nxt` before overwrite!
                                let mut dead = true;
                                let mut rc = vec![
                                    0u32;
                                    (callee_ch.max_regs as usize)
                                        .max(callee_ch.param_count as usize)
                                        .max(1)
                                ];
                                if nins.dst == ins.dst {
                                    return true;
                                }
                                for q in (nxt + 1)..callee_ch.code.len() {
                                    let qi = callee_ch.code[q];
                                    if frame.is_jump_target[q] {
                                        // Conservative: check if any instruction >= q reads `ins.dst`
                                        for r_ins in &callee_ch.code[q..] {
                                            rc.fill(0);
                                            count_instr_reads(*r_ins, &mut rc);
                                            if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                                dead = false;
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                    rc.fill(0);
                                    count_instr_reads(qi, &mut rc);
                                    if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                        dead = false;
                                        break;
                                    }
                                    let (w0, w1) = bb_cse::instr_written_regs(qi);
                                    if w0 == Some(ins.dst) || w1 == Some(ins.dst) {
                                        break;
                                    }
                                    if jump_target(qi).is_some()
                                        || matches!(
                                            qi.op,
                                            Op::Return | Op::ReturnUndefined | Op::Throw
                                        )
                                    {
                                        for r_ins in &callee_ch.code[(q + 1)..] {
                                            rc.fill(0);
                                            count_instr_reads(*r_ins, &mut rc);
                                            if rc.get(ins.dst as usize).copied().unwrap_or(0) > 0 {
                                                dead = false;
                                                break;
                                            }
                                        }
                                        break;
                                    }
                                }
                                dead
                            })
                        };
                        if skip_dead_load_this {
                            self.inline_stack.last_mut().unwrap().this_regs_mask |=
                                1u64 << ins.dst;
                            continue;
                        }
                    }

                    // 3. `known_this_shape` direct `this.prop` folding!
                    if ins.op == Op::GetProp {
                        let fold_info = {
                            let frame = self.inline_stack.last().unwrap();
                            frame.known_this_shape.and_then(|sh_id| {
                                if ins.a < 64 && (frame.this_regs_mask & (1u64 << ins.a)) != 0 {
                                    let atom = callee_ch.prop_ics.get(ins.b as usize)?.atom;
                                    let kind = bb_cse::resolve_unconditional_shape_prop(
                                        self.vm, sh_id, atom,
                                    )?;
                                    Some((
                                        kind,
                                        frame.this_off,
                                        frame.this_ptr_off,
                                        frame.this_ptr_maybe_invalidated,
                                        frame.proto_epoch_checked,
                                        frame.expected_proto_epoch,
                                    ))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((
                            kind,
                            f_this_off,
                            f_ptr_off,
                            f_maybe_inv,
                            f_epoch_ok,
                            f_exp_epoch,
                        )) = fold_info
                        {
                            self.emit_known_this_get_prop(
                                cpc,
                                ins.dst.wrapping_add(br.reg_base),
                                ins.b,
                                kind,
                                f_this_off,
                                f_ptr_off,
                                f_maybe_inv,
                                f_epoch_ok,
                                f_exp_epoch,
                            );
                            if ins.dst < 64 {
                                self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                    !(1u64 << ins.dst);
                            }
                            continue;
                        }
                    }

                    // 4. General instruction inside inlined callee (with registers shifted by `br.reg_base`)!
                    let shifted = shift_instr(ins, br.reg_base);
                    self.emit_instr(cpc, shifted);

                    // Update `this_regs_mask` & `known_this_shape` validity!
                    let frame = self.inline_stack.last_mut().unwrap();
                    match ins.op {
                        Op::LoadThis => {
                            if ins.dst < 64 {
                                frame.this_regs_mask |= 1u64 << ins.dst;
                            }
                        }
                        Op::Move => {
                            let src_is_this =
                                ins.a < 64 && (frame.this_regs_mask & (1u64 << ins.a)) != 0;
                            if ins.dst < 64 {
                                if src_is_this {
                                    frame.this_regs_mask |= 1u64 << ins.dst;
                                } else {
                                    frame.this_regs_mask &= !(1u64 << ins.dst);
                                }
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            if let Some(r) = w0 {
                                if r < 64 {
                                    frame.this_regs_mask &= !(1u64 << r);
                                }
                            }
                            if let Some(r) = w1 {
                                if r < 64 {
                                    frame.this_regs_mask &= !(1u64 << r);
                                }
                            }
                        }
                    }

                    // Soundness: if `ins` can mutate shapes/allocate/invoke non-inlined JS on hot path,
                    // drop `known_this_shape`; if it only invokes JS on cold slow path, mark
                    // `this_ptr_maybe_invalidated = true` (its cold slow path zeroes `this_ptr_off`!).
                    match ins.op {
                        Op::SetProp
                        | Op::DefineProp
                        | Op::DeleteProp
                        | Op::SetElem
                        | Op::DeleteElem
                        | Op::DefineComputedProp
                        | Op::ObjectSpread
                        | Op::ArraySpread
                        | Op::ArrayPush
                        | Op::NewObject
                        | Op::NewObjectLiteral
                        | Op::NewArray
                        | Op::ConcatStr
                        | Op::SetGlobal
                        | Op::DefineGlobal
                        | Op::ForInKeys
                        | Op::Construct => {
                            frame.known_this_shape = None;
                            self.mark_inline_this_maybe_invalidated();
                        }
                        Op::Call | Op::CallThis => {
                            let is_math = detect_inline_math_in_chunk(
                                callee_ch,
                                &frame.is_jump_target,
                                cpc,
                                ins.op == Op::CallThis,
                                ins.a,
                                ins.flags,
                            )
                            .is_some();
                            if !is_math {
                                frame.known_this_shape = None;
                            }
                            self.mark_inline_this_maybe_invalidated();
                        }
                        Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadThis
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Not
                        | Op::Jump
                        | Op::JumpIfFalse
                        | Op::JumpIfTrue
                        | Op::JumpIfNullish
                        | Op::JumpIfNotNullish
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse
                        | Op::Return
                        | Op::ReturnUndefined
                        | Op::CloseUpvalues
                        | Op::RequireObjectCoercible => {}
                        Op::LoadConst => {
                            if !matches!(
                                callee_ch.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_) | Constant::Str(_))
                            ) {
                                frame.known_this_shape = None;
                                self.mark_inline_this_maybe_invalidated();
                            }
                        }
                        Op::LoadSuperCtor if matches!(ins.flags, 5 | 6 | 9 | 13 | 20) => {}
                        _ => {
                            self.mark_inline_this_maybe_invalidated();
                        }
                    }
                }

                // Implicit fallthrough -> return undefined
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.bind_label(ret_lbl);
                self.inline_stack.pop();

                if bi + 1 < site.branches.len() {
                    self.a.jmp(after_inline);
                }
            }

            self.active_caller_cse_mask = prev_caller_cse_mask;

            self.a.bind_label(after_inline);
            self.store_reg_raw(shifted_dst, Reg::Rax);

            // ---- 3. Cold Guard-Miss Fallback (materialize fused GetProp + Direct JIT-to-JIT or `jit_call_at`!) ----
            if has_miss_jump {
                self.a.enter_cold();
                self.a.bind_label(miss_lbl);
                self.emit_clear_cse_and_inline_on_slow(call_pc);

                if let (Some(gpc), Some(gic)) = (site.fused_get_prop_pc, site.fused_get_prop_ic_idx)
                {
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, gic as u32);
                    self.a.mov_r_imm64(Reg::Rcx, self.site_val(gpc));
                    self.a
                        .call_abs(jit_helpers::jit_get_prop_at as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(shifted_fn_reg, Reg::Rax);
                }

                // Sync & canonicalize args inline (safe inside cold section!)
                for k in 0..argc_u {
                    let r = shifted_first_arg.wrapping_add(k as u16);
                    self.load_reg_raw(Reg::Rax, r);
                    if self.may_be_u48(r) {
                        self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                    }
                    self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rax);
                }

                let miss_slow_c_abi = self.a.create_label();
                let args_disp = (shifted_first_arg as i32) * 8;

                // Fast direct JIT-to-JIT Closure dispatch on guard miss (zero VM entries on 4th shapes!)
                self.load_reg_raw(Reg::Rax, shifted_fn_reg);
                if self.may_be_u48(shifted_fn_reg) {
                    self.emit_canon_u48_inline(Reg::Rax, Reg::Rcx);
                }
                if site.is_method {
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                } else {
                    self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov32_rr(Reg::R10, Reg::Rax);
                self.a.shl_ri(Reg::R10, 6);
                self.a.add_rr(Reg::R10, Reg::R12);
                self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                self.a.shl_ri(Reg::Rcx, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rcx);
                self.a.mov_rm32(Reg::R9, Reg::R10, 0);
                self.a.mov_rm64(Reg::R11, Reg::R10, 8);
                self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                self.a.jcc(Cc::Ae, miss_slow_c_abi);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
                self.a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
                );
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                if site.is_method {
                    let miss_recv_ok = self.a.create_label();
                    self.a.test32_ri(
                        Reg::Rdx,
                        (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                    );
                    self.a.jcc(Cc::Ne, miss_recv_ok);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_slow_c_abi);
                    self.a.bind_label(miss_recv_ok);
                } else {
                    self.a.test32_ri(
                        Reg::Rdx,
                        (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                    );
                    self.a.jcc(Cc::E, miss_slow_c_abi);
                }
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
                self.a.test_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::E, miss_slow_c_abi);
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(Reg::Rcx, 0, 0);
                self.a.jcc(Cc::Ne, miss_slow_c_abi);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a
                    .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
                self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

                self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
                self.a
                    .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);

                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // Rsi already holds `this_val`!
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rdx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::Rcx, site.argc as u32);
                self.a.call_r(Reg::R10);

                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
                self.a
                    .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(after_inline);

                self.a.bind_label(miss_slow_c_abi);
                self.a.mov_rr(Reg::Rdx, Reg::Rsi); // this_val
                self.a.mov_rr(Reg::Rsi, Reg::Rax); // fn_val
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rcx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rcx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::R8, site.argc as u32);
                self.a.mov_r_imm64(Reg::R9, self.site_val(call_pc));
                self.a
                    .call_abs(jit_helpers::jit_call_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(after_inline);
                self.a.leave_cold();
            }
        }

        // ---- Body & Per-Opcode Direct x86-64 Emission ----

        fn emit_construct(&mut self, pc: usize, dst: u16, fn_reg: u16, arg_base: u16, argc: u8) {
            debug_assert!(self.construct_arena_idx < self.construct_arena_len);
            let cell_ptr =
                unsafe { self.construct_arena_ptr.add(self.construct_arena_idx) } as usize;
            self.construct_arena_idx += 1;

            let argc_u = argc as usize;
            if argc_u > 0 {
                self.prepare_contiguous_range(arg_base, argc_u);
            }
            let cargs_disp = (arg_base as i32) * 8;

            self.load_reg_canon(Reg::Rax, fn_reg, Reg::Rcx);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);

            let refill = self.a.create_label();
            let have_free = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov32_rr(Reg::Rdx, Reg::Rax);
            self.a.cmp_rm32(Reg::Rdx, Reg::R8, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
            self.a.cmp_rm64(Reg::Rcx, Reg::R8, 16);
            self.a.jcc(Cc::Ne, slow);

            self.a.cmp_m32_i(Reg::R8, 12, 0);
            self.a.jcc(Cc::E, slow);

            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
            self.a.jcc(Cc::Ae, slow);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::R11, 0, 0);
            self.a.jcc(Cc::Ne, slow);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);

            self.a.bind_label(have_free);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rsi, Reg::R11, Reg::Rax, 4, 0);

            self.a.mov_rr(Reg::R11, Reg::Rsi);
            self.a.shl_ri(Reg::R11, 6);
            self.a.add_rr(Reg::R11, Reg::R12);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 4);
            self.a.mov_mr64(Reg::R11, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R11, 8, -1);
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            for slot_i in 0..INLINE_SLOTS {
                self.a.mov_mr64(Reg::R11, (16 + slot_i * 8) as i32, Reg::Rax);
            }

            self.a.mov_r_imm64(Reg::R11, TAG_OBJ);
            self.a.or_rr(Reg::Rsi, Reg::R11);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rsi);

            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::R11);
            self.a.mov_mi64_sext(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, 0);

            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_NT_OFF, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::R11);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if cargs_disp == 0 {
                self.a.mov_rr(Reg::Rdx, Reg::R13);
            } else {
                self.a.lea(Reg::Rdx, Reg::R13, cargs_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_NT_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);

            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.cmovcc(Cc::Ne, Reg::Rax, Reg::Rdx);

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            self.a.enter_cold();
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_helpers::jit_refill_obj_slab as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, slow);
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 0);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a.jmp(have_free);

            self.a.bind_label(slow);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64);
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
            if cargs_disp == 0 {
                self.a.mov_rr(Reg::Rcx, Reg::R13);
            } else {
                self.a.lea(Reg::Rcx, Reg::R13, cargs_disp);
            }
            self.a.mov_r_imm32(Reg::R8, argc as u32);
            self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
            self.a
                .call_abs(jit_construct_fill_ic as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }
    }

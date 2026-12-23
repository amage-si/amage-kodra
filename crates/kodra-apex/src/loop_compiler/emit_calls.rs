    #[derive(Clone, Copy, PartialEq, Eq)]
    enum InlineNumPredKind {
        IsInteger,
        IsSafeInteger,
        IsNaN,
        IsFinite,
    }

    impl InlineNumPredKind {
        #[inline(always)]
        const fn tag(self) -> u32 {
            match self {
                Self::IsInteger => NUM_TAG_IS_INTEGER,
                Self::IsSafeInteger => NUM_TAG_IS_SAFE_INTEGER,
                Self::IsNaN => NUM_TAG_IS_NAN,
                Self::IsFinite => NUM_TAG_IS_FINITE,
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum InlineDvKind {
        GetUint16,
        GetUint32,
        GetInt32,
        GetFloat64,
        SetUint16,
        SetUint32,
        SetInt32,
        SetFloat64,
    }

    impl InlineDvKind {
        #[inline(always)]
        const fn tag(self) -> u32 {
            match self {
                Self::GetUint16 => DV_TAG_GET_U16,
                Self::GetUint32 => DV_TAG_GET_U32,
                Self::GetInt32 => DV_TAG_GET_I32,
                Self::GetFloat64 => DV_TAG_GET_F64,
                Self::SetUint16 => DV_TAG_SET_U16,
                Self::SetUint32 => DV_TAG_SET_U32,
                Self::SetInt32 => DV_TAG_SET_I32,
                Self::SetFloat64 => DV_TAG_SET_F64,
            }
        }

        #[inline(always)]
        const fn width(self) -> i32 {
            match self {
                Self::GetUint16 | Self::SetUint16 => 2,
                Self::GetUint32 | Self::GetInt32 | Self::SetUint32 | Self::SetInt32 => 4,
                Self::GetFloat64 | Self::SetFloat64 => 8,
            }
        }

        #[inline(always)]
        const fn is_set(self) -> bool {
            matches!(
                self,
                Self::SetUint16 | Self::SetUint32 | Self::SetInt32 | Self::SetFloat64
            )
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum InlineFastPrim {
        CharCodeAt,
        IsArray,
        ArrAt,
        ArrSome,
        ArrEvery,
        ArrForEach,
        ArrMap,
        FnCall,
    }

    impl InlineFastPrim {
        #[inline(always)]
        const fn expected_flags(self, argc: u8) -> u32 {
            match self {
                Self::CharCodeAt => CALL_IC_FLAG_NATIVE | INLINE_TAG_CHAR_CODE_AT,
                Self::IsArray => CALL_IC_FLAG_NATIVE | INLINE_TAG_IS_ARRAY,
                Self::ArrAt => CALL_IC_FLAG_NATIVE | INLINE_TAG_ARR_AT,
                Self::ArrSome => {
                    if argc == 1 {
                        CALL_IC_FLAG_NATIVE | INLINE_TAG_ARR_SOME
                    } else {
                        CALL_IC_FLAG_GENERIC_NATIVE | INLINE_TAG_ARR_SOME
                    }
                }
                Self::ArrEvery => CALL_IC_FLAG_GENERIC_NATIVE | INLINE_TAG_ARR_EVERY,
                Self::ArrForEach => CALL_IC_FLAG_GENERIC_NATIVE | INLINE_TAG_ARR_FOR_EACH,
                Self::ArrMap => CALL_IC_FLAG_GENERIC_NATIVE | INLINE_TAG_ARR_MAP,
                Self::FnCall => {
                    CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_NATIVE_VARARGS | INLINE_TAG_FN_CALL
                }
            }
        }
    }

impl<'a> LoopEmitter<'a> {
        /// Scan backwards within the current basic block (up to 24 ops) for the `Op::GetProp`
        /// defining `unshifted_fn_reg` and return its property `Atom`.
        fn find_linked_get_prop_atom(&self, pc: usize, fn_reg: u16) -> Option<Atom> {
            let unshifted_fn_reg = fn_reg.wrapping_sub(self.active_reg_base());
            let ch = self.active_chunk();
            let is_jt: &[bool] = match self.inline_stack.last() {
                Some(f) => &f.is_jump_target,
                None => &self.plan.is_jump_target,
            };
            let start = pc.saturating_sub(24);
            for k in (start..pc).rev() {
                let ins = ch.code[k];
                if ins.op == Op::GetProp && ins.dst == unshifted_fn_reg {
                    return ch.prop_ics.get(ins.b as usize).map(|ic| ic.atom);
                }
                if is_jt.get(k).copied().unwrap_or(false) || jump_target(ins).is_some() {
                    break;
                }
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                if w0 == Some(unshifted_fn_reg) || w1 == Some(unshifted_fn_reg) {
                    break;
                }
            }
            None
        }

        /// Returns `true` iff `pc` is a `re.exec(str)` call whose destination register `dst` is
        /// EXCLUSIVELY tested for match/no-match (`if (re.exec(s))` or `if (re.exec(s) !== null)`),
        /// enabling zero-allocation `loop_regexp_exec_spans_bool` dispatch!
        fn is_dead_exec_result_truthy_only(&self, pc: usize, dst: u16) -> bool {
            if self.is_captured(dst) {
                return false;
            }
            let ch = self.active_chunk();
            let is_jt: &[bool] = match self.inline_stack.last() {
                Some(f) => &f.is_jump_target,
                None => &self.plan.is_jump_target,
            };
            let unshifted_dst = dst.wrapping_sub(self.active_reg_base());
            let Some(&n1) = ch.code.get(pc + 1) else {
                return false;
            };
            if is_jt.get(pc + 1).copied().unwrap_or(false) {
                return false;
            }
            let allowed_read_pc = if matches!(
                n1.op,
                Op::JumpIfFalse | Op::JumpIfTrue | Op::JumpIfNullish | Op::JumpIfNotNullish
            ) && n1.dst == unshifted_dst
            {
                pc + 1
            } else if matches!(n1.op, Op::LoadNull | Op::LoadUndefined) && n1.dst != unshifted_dst {
                let Some(&n2) = ch.code.get(pc + 2) else {
                    return false;
                };
                if is_jt.get(pc + 2).copied().unwrap_or(false) {
                    return false;
                }
                if matches!(
                    n2.op,
                    Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse
                ) && ((n2.dst == unshifted_dst && n2.a == n1.dst)
                    || (n2.a == unshifted_dst && n2.dst == n1.dst))
                {
                    pc + 2
                } else {
                    return false;
                }
            } else {
                return false;
            };

            // Verify NO other instruction anywhere in the chunk reads `unshifted_dst` (zero alloc!).
            for (q, &ins) in ch.code.iter().enumerate() {
                if q == allowed_read_pc {
                    continue;
                }
                if bb_cse::instr_reads_reg(ins, unshifted_dst) {
                    return false;
                }
            }
            true
        }

        /// Returns `true` iff `pc` is a statically plausible self-recursive call site so we emit
        /// the 4-instruction `callee == (TAG_OBJ | vm.jit_closure_obj)` fast self-recursion path
        /// ONLY where recursion can occur (zero code-size overhead on non-recursive sites!).
        fn detect_possible_self_call(&self, pc: usize, is_method: bool, fn_reg: u16) -> bool {
            if !self.inline_stack.is_empty()
                || self.plan.self_int_kernel.is_some()
                || self.chunk.is_class_ctor
                || self.chunk.is_async
                || self.chunk.is_generator
                || !(self.chunk.is_strict || self.chunk.is_arrow || !self.plan.uses_this)
            {
                return false;
            }
            // Source 1: runtime call feedback already observed self-recursion at this PC.
            if self.vm.call_feedback.get(self.chunk_idx).is_some_and(|sites| {
                sites.iter().any(|s| {
                    s.pc == pc as u32
                        && s.state != 0
                        && s.entries[..(s.len as usize).min(s.entries.len())]
                            .iter()
                            .any(|e| e.callee_chunk == self.chunk_idx as u32)
                })
            }) {
                return true;
            }
            // Source 2: backwards scan in current basic block for `GetGlobal(self.name)`,
            // `GetUpvalue`, named-fn-expr self-ref (`LoadSuperCtor { flags: 2 }`), or recursive
            // method `GetProp(self.name)`.
            let start = pc.saturating_sub(24);
            for k in (start..pc).rev() {
                let ins = self.chunk.code[k];
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
                    return match ins.op {
                        Op::GetGlobal => self.chunk.name == Some(Atom(ins.get_u32())),
                        Op::GetUpvalue => !self.chunk.upvalues.is_empty(),
                        Op::LoadSuperCtor => ins.flags == 2,
                        Op::GetProp if is_method => {
                            self.chunk.name.is_some()
                                && self.chunk.name
                                    == self
                                        .chunk
                                        .prop_ics
                                        .get(ins.b as usize)
                                        .map(|ic| ic.atom)
                        }
                        _ => false,
                    };
                }
                if self.plan.is_jump_target.get(k).copied().unwrap_or(false)
                    || jump_target(ins).is_some()
                {
                    break;
                }
            }
            false
        }

        /// Emit inline x86-64 `DataView.{get,set}{Uint16,Uint32,Int32,Float64}` directly over the
        /// flat 16-byte `DataViewHeader { ptr, byte_len, flags }` table (`0` C-ABI calls on hit!).
        /// Preserves `Rbx`, `Rsi` (`this_val`), `R12`, `R13`; jumps to `dv_fallback` on any guard
        /// miss BEFORE mutating memory.
        fn emit_inline_dv(
            &mut self,
            dvk: InlineDvKind,
            args_disp: i32,
            argc: u8,
            dv_fallback: Label,
            after_inline_fast: Label,
        ) {
            // 1. Guard `this` (Rsi) is `TAG_OBJ` with `ObjKind::DataView`
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, dv_fallback);

            self.a.mov32_rr(Reg::R10, Reg::Rsi);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::DataView as u8);
            self.a.jcc(Cc::Ne, dv_fallback);

            // 2. Load `DataViewHeader { ptr, byte_len, flags }` from `data_view_headers_ptr[extra]`
            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8); // extra = dv_id (zext u64)
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_DATA_VIEW_HEADERS_LEN_OFF as i32);
            self.a.jcc(Cc::Ae, dv_fallback);
            self.a.shl_ri(Reg::Rcx, 4);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_DATA_VIEW_HEADERS_PTR_OFF as i32);
            self.a.add_rr(Reg::R10, Reg::Rcx);

            let bad_flags = if dvk.is_set() {
                DV_FLAG_DETACHED_OR_RESIZABLE | DV_FLAG_IMMUTABLE
            } else {
                DV_FLAG_DETACHED_OR_RESIZABLE
            };
            self.a.mov_rm32(Reg::Rax, Reg::R10, 12);
            self.a.test32_ri(Reg::Rax, bad_flags as i32);
            self.a.jcc(Cc::Ne, dv_fallback);

            self.a.mov_rm64(Reg::R11, Reg::R10, 0); // ptr
            self.a.mov_rm32(Reg::R9, Reg::R10, 8); // byte_len (zext u64)

            // 3. Guard `byteOffset` (`arg0`) is `TAG_INT >= 0` and `off + WIDTH <= byte_len`
            self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
            self.a.mov_rr(Reg::Rcx, Reg::Rdx);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            self.a.jcc(Cc::Ne, dv_fallback);
            self.a.mov32_rr(Reg::Rdx, Reg::Rdx);
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::S, dv_fallback);
            self.a.lea(Reg::Rcx, Reg::Rdx, dvk.width());
            self.a.cmp_rr(Reg::Rcx, Reg::R9);
            self.a.jcc(Cc::A, dv_fallback);

            let emit_bswap = |a: &mut Assembler, kind: InlineDvKind| match kind {
                InlineDvKind::GetUint16 | InlineDvKind::SetUint16 => a.rol16_ri(Reg::Rax, 8),
                InlineDvKind::GetUint32
                | InlineDvKind::GetInt32
                | InlineDvKind::SetUint32
                | InlineDvKind::SetInt32 => a.bswap32(Reg::Rax),
                InlineDvKind::GetFloat64 | InlineDvKind::SetFloat64 => a.bswap64(Reg::Rax),
            };

            if !dvk.is_set() {
                // ---- Direct x86-64 DataView GET ----
                match dvk {
                    InlineDvKind::GetUint16 => {
                        self.a.movzx_rm16_sib(Reg::Rax, Reg::R11, Reg::Rdx, 1, 0);
                    }
                    InlineDvKind::GetUint32 | InlineDvKind::GetInt32 => {
                        self.a.mov_rm32_sib(Reg::Rax, Reg::R11, Reg::Rdx, 1, 0);
                    }
                    InlineDvKind::GetFloat64 => {
                        self.a.mov_rm64_sib(Reg::Rax, Reg::R11, Reg::Rdx, 1, 0);
                    }
                    _ => unreachable!(),
                }
                if argc == 2 {
                    let do_bswap = self.a.create_label();
                    let endian_done = self.a.create_label();
                    self.a.mov_rm64(Reg::R8, Reg::R13, args_disp + 8);
                    self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::E, endian_done);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::E, do_bswap);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::Ne, dv_fallback);
                    self.a.bind_label(do_bswap);
                    emit_bswap(&mut self.a, dvk);
                    self.a.bind_label(endian_done);
                } else {
                    emit_bswap(&mut self.a, dvk);
                }
                match dvk {
                    InlineDvKind::GetUint16 | InlineDvKind::GetInt32 => {
                        self.a.mov_r_imm64(Reg::Rcx, TAG_INT);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                    }
                    InlineDvKind::GetUint32 => {
                        let u32_f64 = self.a.create_label();
                        self.a.test32_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::S, u32_f64);
                        self.a.mov_r_imm64(Reg::Rcx, TAG_INT);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(u32_f64);
                        self.a.cvtsi2sd_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(after_inline_fast);
                    }
                    InlineDvKind::GetFloat64 => {
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                    }
                    _ => unreachable!(),
                }
            } else {
                // ---- Direct x86-64 DataView SET (validate val & le BEFORE writing buffer!) ----
                match dvk {
                    InlineDvKind::SetUint16 | InlineDvKind::SetUint32 | InlineDvKind::SetInt32 => {
                        let val_f64 = self.a.create_label();
                        let val_ready = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp + 8);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::B, val_f64);
                        self.a.jcc(Cc::A, dv_fallback);
                        self.a.mov32_rr(Reg::Rax, Reg::Rax);
                        self.a.jmp(val_ready);
                        self.a.bind_label(val_f64);
                        self.emit_f64_to_i32_checked(Reg::Rax, Reg::Rax, Reg::Rcx, dv_fallback);
                        self.a.bind_label(val_ready);
                    }
                    InlineDvKind::SetFloat64 => {
                        let val_int = self.a.create_label();
                        let val_ready = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp + 8);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, val_int);
                        self.a.jcc(Cc::A, dv_fallback);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                        self.a.jnp(val_ready);
                        self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                        self.a.jmp(val_ready);
                        self.a.bind_label(val_int);
                        self.a.cvtsi2sd_xmm_r32(Xmm::Xmm0, Reg::Rax);
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                        self.a.bind_label(val_ready);
                    }
                    _ => unreachable!(),
                }
                if argc == 3 {
                    let do_bswap = self.a.create_label();
                    let endian_done = self.a.create_label();
                    self.a.mov_rm64(Reg::R8, Reg::R13, args_disp + 16);
                    self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::E, endian_done);
                    self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::E, do_bswap);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::R8, Reg::Rcx);
                    self.a.jcc(Cc::Ne, dv_fallback);
                    self.a.bind_label(do_bswap);
                    emit_bswap(&mut self.a, dvk);
                    self.a.bind_label(endian_done);
                } else {
                    emit_bswap(&mut self.a, dvk);
                }
                match dvk {
                    InlineDvKind::SetUint16 => {
                        self.a.mov_mr16_sib(Reg::R11, Reg::Rdx, 1, 0, Reg::Rax);
                    }
                    InlineDvKind::SetUint32 | InlineDvKind::SetInt32 => {
                        self.a.mov_mr32_sib(Reg::R11, Reg::Rdx, 1, 0, Reg::Rax);
                    }
                    InlineDvKind::SetFloat64 => {
                        self.a.mov_mr64_sib(Reg::R11, Reg::Rdx, 1, 0, Reg::Rax);
                    }
                    _ => unreachable!(),
                }
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(after_inline_fast);
            }
        }

        /// Emit inline x86-64 `Number.{isInteger,isSafeInteger,isNaN,isFinite}(x)` (zero C-ABI call!).
        fn emit_inline_num_pred(
            &mut self,
            npk: InlineNumPredKind,
            args_disp: i32,
            after_inline_fast: Label,
        ) {
            let ret_true = self.a.create_label();
            let ret_false = self.a.create_label();
            self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
            match npk {
                InlineNumPredKind::IsNaN => {
                    self.a.jcc(Cc::Ae, ret_false);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
                    self.a.jp(ret_true);
                    self.a.jmp(ret_false);
                }
                InlineNumPredKind::IsFinite => {
                    self.a.jcc(Cc::E, ret_true);
                    self.a.jcc(Cc::A, ret_false);
                    self.a.mov_r_imm64(Reg::Rcx, 0x7FF0_0000_0000_0000u64);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, ret_true);
                    self.a.jmp(ret_false);
                }
                InlineNumPredKind::IsInteger => {
                    self.a.jcc(Cc::E, ret_true);
                    self.a.jcc(Cc::A, ret_false);
                    self.a.mov_r_imm64(Reg::Rcx, 0x7FF0_0000_0000_0000u64);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.and_rr(Reg::Rdx, Reg::Rcx);
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, ret_false); // NaN or ±Inf
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, ROUNDSD_TRUNC);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.jcc(Cc::E, ret_true);
                    self.a.jmp(ret_false);
                }
                InlineNumPredKind::IsSafeInteger => {
                    self.a.jcc(Cc::E, ret_true);
                    self.a.jcc(Cc::A, ret_false);
                    self.a.mov_r_imm64(Reg::Rcx, 0x7FF0_0000_0000_0000u64);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.and_rr(Reg::Rdx, Reg::Rcx);
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, ret_false); // NaN or ±Inf
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a.roundsd(Xmm::Xmm1, Xmm::Xmm0, ROUNDSD_TRUNC);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.jcc(Cc::Ne, ret_false);
                    self.a.mov_r_imm64(Reg::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                    self.a.and_rr(Reg::Rax, Reg::Rcx);
                    self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                    self.a
                        .mov_r_imm64(Reg::Rcx, 9_007_199_254_740_991.0f64.to_bits());
                    self.a.movq_xmm_r64(Xmm::Xmm1, Reg::Rcx);
                    self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                    self.a.jcc(Cc::Be, ret_true);
                    self.a.jmp(ret_false);
                }
            }
            self.a.bind_label(ret_true);
            self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
            self.a.jmp(after_inline_fast);
            self.a.bind_label(ret_false);
            self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
            self.a.jmp(after_inline_fast);
        }

        fn emit_inline_fast_prim(
            &mut self,
            pc: usize,
            fpk: InlineFastPrim,
            args_disp: i32,
            argc: u8,
            not_inline_prim: Label,
            slow_call: Label,
            after_call: Label,
            after_inline_fast: Label,
        ) {
            match fpk {
                InlineFastPrim::CharCodeAt => {
                    // 10-insn inline x64 ASCII `str.charCodeAt(i)` (0 C-ABI calls in Acorn/YAML!)
                    let inline_str = self.a.create_label();
                    let load_byte = self.a.create_label();
                    let ret_nan = self.a.create_label();

                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, slow_call);

                    self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::S, ret_nan);

                    self.a.mov32_rr(Reg::R9, Reg::Rsi);
                    self.a.lea_sib(Reg::R9, Reg::R9, Reg::R9, 2, 0);
                    self.a.shl_ri(Reg::R9, 3);
                    self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_STRINGS_PTR_OFF);
                    self.a.add_rr(Reg::R9, Reg::R10);

                    self.a.movzx_rm8(Reg::Rcx, Reg::R9, 23);
                    self.a.cmp32_ri(Reg::Rcx, 0xFD);
                    self.a.jcc(Cc::B, inline_str);
                    self.a.cmp_m8_i(Reg::R9, 16, 1);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.mov_rm32(Reg::R10, Reg::R9, 8);
                    self.a.mov_rm64(Reg::R9, Reg::R9, 0);

                    self.a.bind_label(load_byte);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                    self.a.cmp_rr(Reg::Rcx, Reg::R10);
                    self.a.jcc(Cc::Ae, ret_nan);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R9, Reg::Rcx, 1, 0);
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                    self.a.jmp(after_inline_fast);

                    self.a.enter_cold();
                    self.a.bind_label(inline_str);
                    self.a.cmp32_ri(Reg::Rcx, 0x97);
                    self.a.jcc(Cc::A, slow_call);
                    self.a.mov_rm64(Reg::R10, Reg::R9, 0);
                    self.a.mov_rm64(Reg::R11, Reg::R9, 8);
                    self.a.or_rr(Reg::R10, Reg::R11);
                    self.a.mov_rm64(Reg::R11, Reg::R9, 16);
                    self.a.shl_ri(Reg::R11, 8);
                    self.a.or_rr(Reg::R10, Reg::R11);
                    self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
                    self.a.test_rr(Reg::R10, Reg::R11);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.mov_r_imm32(Reg::R11, 24);
                    self.a.mov32_rr(Reg::R10, Reg::Rcx);
                    self.a.and32_ri(Reg::R10, 0x7F);
                    self.a.cmp32_ri(Reg::Rcx, 0x80);
                    self.a.cmovcc(Cc::B, Reg::R10, Reg::R11);
                    self.a.jmp(load_byte);

                    self.a.bind_label(ret_nan);
                    self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                    self.a.jmp(after_inline_fast);
                    self.a.leave_cold();
                }
                InlineFastPrim::IsArray => {
                    // 6-insn inline `Array.isArray(x)` (checks Proxy via `slow_call`!)
                    let ret_false = self.a.create_label();
                    let ret_true = self.a.create_label();
                    self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp);
                    self.a.mov_rr(Reg::Rdx, Reg::Rcx);
                    self.a.shr_ri(Reg::Rdx, 48);
                    self.a.cmp32_ri(Reg::Rdx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, ret_false);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 4);
                    self.a.cmp32_ri(Reg::Rcx, ObjKind::Array as i32);
                    self.a.jcc(Cc::E, ret_true);
                    self.a.cmp32_ri(Reg::Rcx, ObjKind::Proxy as i32);
                    self.a.jcc(Cc::E, slow_call);
                    self.a.bind_label(ret_false);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.jmp(after_inline_fast);
                    self.a.bind_label(ret_true);
                    self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
                    self.a.jmp(after_inline_fast);
                }
                InlineFastPrim::ArrAt => {
                    // 10-insn inline dense `Array.prototype.at(i)` (handles negative indices!)
                    let neg_idx = self.a.create_label();
                    let do_load = self.a.create_label();
                    let ret_undef = self.a.create_label();

                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                    self.a.jcc(Cc::Ne, slow_call);

                    self.a.mov32_rr(Reg::R9, Reg::Rsi);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Array as u8);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.test_m8_i(Reg::R9, 5, FLAG_IS_ITERATOR);
                    self.a.jcc(Cc::Ne, slow_call);

                    self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, slow_call);

                    self.a.mov_rm32(Reg::R10, Reg::R9, 8);
                    self.a.shl_ri(Reg::R10, 4);
                    self.a
                        .mov_rm64(Reg::R11, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R10, Reg::R11);
                    self.a.mov_rm64(Reg::R11, Reg::R10, 8); // len

                    self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::S, neg_idx);

                    self.a.bind_label(do_load);
                    self.a.cmp_rr(Reg::Rcx, Reg::R11);
                    self.a.jcc(Cc::Ae, ret_undef);
                    self.a.mov_rm64(Reg::R10, Reg::R10, 0);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rcx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_call);
                    self.a.jmp(after_inline_fast);

                    self.a.enter_cold();
                    self.a.bind_label(neg_idx);
                    self.a.neg32(Reg::Rcx); // zero-extends |idx| into u64 (handles i32::MIN!)
                    self.a.cmp_rr(Reg::Rcx, Reg::R11);
                    self.a.jcc(Cc::A, ret_undef);
                    self.a.mov_rr(Reg::Rdx, Reg::R11);
                    self.a.sub_rr(Reg::Rdx, Reg::Rcx);
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.jmp(do_load);

                    self.a.bind_label(ret_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(after_inline_fast);
                    self.a.leave_cold();
                }
                InlineFastPrim::ArrSome
                | InlineFastPrim::ArrEvery
                | InlineFastPrim::ArrForEach
                | InlineFastPrim::ArrMap => {
                    // Inline `arr.length === 0` short-circuit (preserves `R8`/`Rsi`/`Rdx` on miss
                    // so `ArrSome(argc=1)` falls through straight into `jit_array_some_fast`!).
                    let miss_tgt = if fpk == InlineFastPrim::ArrSome && argc == 1 {
                        not_inline_prim
                    } else {
                        slow_call
                    };
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_tgt);
                    self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                    self.a.jcc(Cc::Ne, miss_tgt);

                    self.a.mov32_rr(Reg::R9, Reg::Rsi);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.add_rr(Reg::R9, Reg::R12);
                    self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Array as u8);
                    self.a.jcc(Cc::Ne, miss_tgt);
                    self.a
                        .test_m8_i(Reg::R9, 5, FLAG_IS_ITERATOR | FLAG_HAS_OWN_META);
                    self.a.jcc(Cc::Ne, miss_tgt);

                    if fpk == InlineFastPrim::ArrMap {
                        // Guard clean root shape & snapshot `proto_epoch` (no custom `Symbol.species`
                        // or `Array.prototype.constructor` mutation since compile time!).
                        self.a.mov_rm32(Reg::Rcx, Reg::R9, 0);
                        self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
                        self.a.jcc(Cc::Ne, miss_tgt);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                        self.a
                            .mov_r_imm64(Reg::Rax, self.plan.snapshot_proto_epoch);
                        self.a.cmp_rr(Reg::Rcx, Reg::Rax);
                        self.a.jcc(Cc::Ne, miss_tgt);
                    }

                    // Check `len == 0`
                    self.a.mov_rm32(Reg::R10, Reg::R9, 8);
                    self.a.shl_ri(Reg::R10, 4);
                    self.a
                        .mov_rm64(Reg::R11, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R10, Reg::R11);
                    self.a.cmp_m64_i(Reg::R10, 8, 0);
                    self.a.jcc(Cc::Ne, miss_tgt);

                    // Guard `arg0` (callback) is callable (`Closure`/`NativeFn`/`BoundFn`) so
                    // non-callable callbacks still throw `TypeError` via `slow_call`!
                    self.a.mov_rm64(Reg::R9, Reg::R13, args_disp);
                    self.a.mov_rr(Reg::Rcx, Reg::R9);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow_call);
                    self.a.mov32_rr(Reg::R9, Reg::R9);
                    self.a.shl_ri(Reg::R9, 6);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::R9, 1, 4);
                    self.a.sub32_ri(Reg::Rcx, ObjKind::Closure as i32);
                    self.a.cmp32_ri(Reg::Rcx, 2);
                    self.a.jcc(Cc::A, slow_call);

                    match fpk {
                        InlineFastPrim::ArrSome => {
                            self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                            self.a.jmp(after_inline_fast);
                        }
                        InlineFastPrim::ArrEvery => {
                            self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());
                            self.a.jmp(after_inline_fast);
                        }
                        InlineFastPrim::ArrForEach => {
                            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                            self.a.jmp(after_inline_fast);
                        }
                        InlineFastPrim::ArrMap => {
                            // 4-insn bump-pointer nursery empty Array alloc!
                            let retry_arr = self.a.create_label();
                            let refill_arr = self.a.create_label();
                            self.a.bind_label(retry_arr);
                            self.a
                                .mov_rm32(Reg::R10, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
                            self.a
                                .cmp_rm32(Reg::R10, Reg::Rbx, VM_NURSERY_END_OFF as i32);
                            self.a.jcc(Cc::Ae, refill_arr);
                            self.a.lea(Reg::Rax, Reg::R10, 1);
                            self.a
                                .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, Reg::Rax);
                            self.a.mov_rr(Reg::R9, Reg::R10);
                            self.a.shl_ri(Reg::R9, 6);
                            self.a.add_rr(Reg::R9, Reg::R12);
                            self.a
                                .mov_rm32(Reg::Rax, Reg::Rbx, VM_ARRAY_SHAPE_ID_OFF as i32);
                            self.a
                                .mov_r_imm64(Reg::Rcx, (ObjKind::Array as u64) << 32);
                            self.a.or_rr(Reg::Rax, Reg::Rcx);
                            self.a.mov_mr64(Reg::R9, 0, Reg::Rax);
                            self.a
                                .mov_r_imm64(Reg::Rax, (NO_OVERFLOW as u64) << 32);
                            self.a.mov_mr64(Reg::R9, 8, Reg::Rax);
                            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                            self.a.mov_mr64(Reg::R9, 16, Reg::Rax);
                            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                            self.a.or_rr(Reg::Rax, Reg::R10);
                            self.a.jmp(after_inline_fast);

                            self.a.enter_cold();
                            self.a.bind_label(refill_arr);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a
                                .call_abs(apex_refill_nursery as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.test32_rr(Reg::Rax, Reg::Rax);
                            self.a.jcc(Cc::Ne, retry_arr);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                            self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                            self.a
                                .call_abs(jit_new_array_fast as *const () as usize);
                            self.reload_objs_ptr();
                            self.a.jmp(after_inline_fast);
                            self.a.leave_cold();
                        }
                        _ => unreachable!(),
                    }
                }
                InlineFastPrim::FnCall => {
                    // Direct JIT-to-JIT `fn.call(thisArg, ...args)` — preserves `R8`/`Rsi`/`Rdx`/`Rax`
                    // on EVERY guard miss so `not_inline_prim` falls straight into `jit_fn_call_fast`!
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, not_inline_prim);

                    self.a.mov32_rr(Reg::R10, Reg::Rsi);
                    self.a.shl_ri(Reg::R10, 6);
                    self.a.add_rr(Reg::R10, Reg::R12);
                    self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
                    self.a.jcc(Cc::Ne, not_inline_prim);

                    self.a.mov_rm32(Reg::Rcx, Reg::R10, 8);
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R10, Reg::Rcx);
                    self.a.mov_rm32(Reg::R9, Reg::R10, 0); // target chunk_idx
                    self.a.mov_rm64(Reg::R11, Reg::R10, 8); // target uv_ptr
                    self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                    self.a.jcc(Cc::Ae, not_inline_prim);

                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R10, Reg::R9, 1, 0);
                    self.a.test32_ri(
                        Reg::Rcx,
                        (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
                    );
                    self.a.jcc(Cc::Ne, not_inline_prim);
                    if argc >= 1 {
                        let recv_ok = self.a.create_label();
                        self.a.test32_ri(
                            Reg::Rcx,
                            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL)
                                as i32,
                        );
                        self.a.jcc(Cc::Ne, recv_ok);
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, not_inline_prim);
                        self.a.bind_label(recv_ok);
                    } else {
                        self.a.test32_ri(
                            Reg::Rcx,
                            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL)
                                as i32,
                        );
                        self.a.jcc(Cc::E, not_inline_prim);
                    }

                    self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
                    self.a.test_rr(Reg::R10, Reg::R10);
                    self.a.jcc(Cc::E, not_inline_prim);

                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                    self.a.cmp_m32_i(Reg::Rcx, 0, 0);
                    self.a.jcc(Cc::Ne, not_inline_prim);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                    self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
                    self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
                    self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

                    // Committed! Now save VM call frame state & invoke target JIT entry directly!
                    if !self.inline_stack.is_empty() {
                        self.emit_clear_cse_and_inline_on_slow(pc);
                    }
                    self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
                    self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rsi);
                    self.a
                        .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
                    self.a
                        .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);

                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if argc >= 1 {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                        let fwd_disp = args_disp + 8;
                        self.a.lea(Reg::Rdx, Reg::R13, fwd_disp);
                        self.a.mov_r_imm32(Reg::Rcx, (argc - 1) as u32);
                    } else {
                        self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
                        self.a.mov_rr(Reg::Rdx, Reg::R13);
                        self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                    }
                    self.a.call_r(Reg::R10);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
                    self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
                    self.a
                        .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
                    self.a.jmp(after_call);
                }
            }
        }

        // ---- Direct 4-Way CallIcCell Dispatch (HOT Upvalue/Native/Bound/Self/DV/Math/Number!) ----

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

            // Single O(1) linked-GetProp classification (replaces 5 redundant BB scans per call site!)
            let mut inline_math: Option<InlineMathKind> = None;
            let mut inline_num_pred: Option<InlineNumPredKind> = None;
            let mut inline_dv: Option<InlineDvKind> = None;
            let mut inline_exec_bool = false;
            let mut inline_fast_prim: Option<InlineFastPrim> = None;
            if let Some(atom) = self.find_linked_get_prop_atom(pc, fn_reg) {
                if is_method {
                    match (argc, atom) {
                        (1, atoms::FLOOR) => inline_math = Some(InlineMathKind::Floor),
                        (1, atoms::CEIL) => inline_math = Some(InlineMathKind::Ceil),
                        (1, atoms::TRUNC) => inline_math = Some(InlineMathKind::Trunc),
                        (1, atoms::ROUND) => inline_math = Some(InlineMathKind::Round),
                        (1, atoms::ABS) => inline_math = Some(InlineMathKind::Abs),
                        (1, atoms::SQRT) => inline_math = Some(InlineMathKind::Sqrt),
                        (2, atoms::IMUL) => inline_math = Some(InlineMathKind::Imul),
                        _ => match (argc, self.vm.interner.resolve(atom)) {
                            (2, "min") => inline_math = Some(InlineMathKind::Min),
                            (2, "max") => inline_math = Some(InlineMathKind::Max),
                            (1, "isInteger") => inline_num_pred = Some(InlineNumPredKind::IsInteger),
                            (1, "isSafeInteger") => {
                                inline_num_pred = Some(InlineNumPredKind::IsSafeInteger)
                            }
                            (1, "isNaN") => inline_num_pred = Some(InlineNumPredKind::IsNaN),
                            (1, "isFinite") => inline_num_pred = Some(InlineNumPredKind::IsFinite),
                            (1 | 2, "getUint16") => inline_dv = Some(InlineDvKind::GetUint16),
                            (1 | 2, "getUint32") => inline_dv = Some(InlineDvKind::GetUint32),
                            (1 | 2, "getInt32") => inline_dv = Some(InlineDvKind::GetInt32),
                            (1 | 2, "getFloat64") => inline_dv = Some(InlineDvKind::GetFloat64),
                            (2 | 3, "setUint16") => inline_dv = Some(InlineDvKind::SetUint16),
                            (2 | 3, "setUint32") => inline_dv = Some(InlineDvKind::SetUint32),
                            (2 | 3, "setInt32") => inline_dv = Some(InlineDvKind::SetInt32),
                            (2 | 3, "setFloat64") => inline_dv = Some(InlineDvKind::SetFloat64),
                            (1, "exec") => {
                                inline_exec_bool = self.is_dead_exec_result_truthy_only(pc, dst);
                            }
                            (1, "charCodeAt") => inline_fast_prim = Some(InlineFastPrim::CharCodeAt),
                            (1, "isArray") => inline_fast_prim = Some(InlineFastPrim::IsArray),
                            (1, "at") => inline_fast_prim = Some(InlineFastPrim::ArrAt),
                            (1 | 2, "some") => inline_fast_prim = Some(InlineFastPrim::ArrSome),
                            (1 | 2, "every") => inline_fast_prim = Some(InlineFastPrim::ArrEvery),
                            (1 | 2, "forEach") => {
                                inline_fast_prim = Some(InlineFastPrim::ArrForEach)
                            }
                            (1 | 2, "map") if is_array_species_clean_at_compile(self.vm) => {
                                inline_fast_prim = Some(InlineFastPrim::ArrMap);
                            }
                            (_, "call") => inline_fast_prim = Some(InlineFastPrim::FnCall),
                            _ => {}
                        },
                    }
                } else if argc == 1 && self.vm.interner.resolve(atom) == "isArray" {
                    inline_fast_prim = Some(InlineFastPrim::IsArray);
                }
            }
            let is_self_call_candidate = self.detect_possible_self_call(pc, is_method, fn_reg);
            let has_fixed_native =
                (is_method && argc <= 3) || (!is_method && (argc == 1 || argc == 2));

            let try_way1 = self.a.create_label();
            let try_way2 = self.a.create_label();
            let try_way3 = self.a.create_label();
            let ic_miss = self.a.create_label();
            let js_dispatch = self.a.create_label();
            let js_dispatch_have_fn = self.a.create_label();
            let js_dispatch_with_uv = self.a.create_label();
            let spec_lbl = self.a.create_label();
            let native_dispatch = self.a.create_label();
            let not_native_spec = self.a.create_label();
            let bound_dispatch = self.a.create_label();
            let slow_call = self.a.create_label();
            let after_call = self.a.create_label();
            let after_inline_fast = self.a.create_label();
            let self_call_hit = if is_self_call_candidate {
                Some(self.a.create_label())
            } else {
                None
            };
            let self_call_fallback = if is_self_call_candidate {
                Some(self.a.create_label())
            } else {
                None
            };
            let dv_fallback = if inline_dv.is_some() {
                Some(self.a.create_label())
            } else {
                None
            };

            // Fast Self-Recursion Check (4 instructions, ONLY emitted on self-call candidates!):
            // When `callee == (TAG_OBJ | vm.jit_closure_obj)`, bypasses `LoopCallIcCell`,
            // `jit_closure_obj`/`jit_closure_uv_ptr` save/restore, and `fb_count` completely!
            if let Some(self_lbl) = self_call_hit {
                self.a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_r_imm64(Reg::R10, TAG_OBJ);
                self.a.or_rr(Reg::Rcx, Reg::R10);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::E, self_lbl);
                self.a.bind_label(self_call_fallback.unwrap());
            }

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
                        self.a.jcc(Cc::E, after_inline_fast);
                        self.a.jcc(Cc::A, slow_call);
                        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
                        self.a.roundsd(Xmm::Xmm0, Xmm::Xmm0, mode);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm0, Xmm::Xmm1, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                    }
                    InlineMathKind::Round => {
                        let no_bump = self.a.create_label();
                        let not_neg_zero = self.a.create_label();
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::E, after_inline_fast);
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
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(not_neg_zero);
                        self.emit_box_xmm_maybe_int(Reg::Rax, Xmm::Xmm1, Xmm::Xmm0, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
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
                        self.a.jcc(Cc::Ns, after_inline_fast);
                        self.a.neg32(Reg::Rcx);
                        self.a.jcc(Cc::O, abs_i32_min);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(abs_i32_min);
                        self.a.mov_r_imm64(Reg::Rax, 2147483648.0f64.to_bits());
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(abs_f64);
                        self.a.mov_r_imm64(Reg::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                        self.a.and_rr(Reg::Rax, Reg::Rcx);
                        self.a.jmp(after_inline_fast);
                    }
                    InlineMathKind::Sqrt => {
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::Rax, Reg::Rcx, false, slow_call);
                        self.a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0);
                        self.emit_box_xmm_canon_nan(Reg::Rax, Xmm::Xmm0);
                        self.a.jmp(after_inline_fast);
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
                        self.a.jmp(after_inline_fast);
                    }
                    InlineMathKind::Min | InlineMathKind::Max => {
                        let is_max = mk == InlineMathKind::Max;
                        let try_f64 = self.a.create_label();
                        let ret_nan = self.a.create_label();
                        let a_gt_b = self.a.create_label();
                        let a_lt_b = self.a.create_label();
                        let eq_nonzero = self.a.create_label();
                        let eq_pos_zero = self.a.create_label();

                        // Hot 7-insn `TAG_INT x TAG_INT` fast path!
                        self.a.mov_rm64(Reg::Rax, Reg::R13, args_disp);
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
                        self.a.mov_rr(Reg::Rcx, Reg::Rax);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, try_f64);
                        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr_ri(Reg::Rcx, 48);
                        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, try_f64);
                        self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
                        self.a.cmovcc(
                            if is_max { Cc::L } else { Cc::G },
                            Reg::Rax,
                            Reg::Rdx,
                        );
                        self.a.jmp(after_inline_fast);

                        // Cold inline SSE2 `f64`/mixed path (exact ES2023 `-0.0` & `NaN`, 0 C-ABI!)
                        self.a.enter_cold();
                        self.a.bind_label(try_f64);
                        self.a.mov_rr(Reg::R9, Reg::Rax);
                        self.a.mov_rr(Reg::R10, Reg::Rdx);
                        self.emit_unbox_num_to_xmm(Xmm::Xmm0, Reg::R9, Reg::Rcx, false, slow_call);
                        self.emit_unbox_num_to_xmm(Xmm::Xmm1, Reg::R10, Reg::Rcx, false, slow_call);
                        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                        self.a.jp(ret_nan);
                        self.a.jcc(Cc::A, a_gt_b);
                        self.a.jcc(Cc::B, a_lt_b);
                        // Equal: preserve `-0.0` for `min(+0, -0)` and `+0` for `max(+0, -0)`!
                        self.a.movq_r64_xmm(Reg::Rax, Xmm::Xmm0);
                        self.a.movq_r64_xmm(Reg::Rdx, Xmm::Xmm1);
                        self.a.mov_r_imm64(Reg::Rcx, 0x7FFF_FFFF_FFFF_FFFFu64);
                        self.a.test_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, eq_nonzero);
                        if is_max {
                            self.a.and_rr(Reg::Rax, Reg::Rdx);
                        } else {
                            self.a.or_rr(Reg::Rax, Reg::Rdx);
                        }
                        self.a.test_rr(Reg::Rax, Reg::Rax);
                        self.a.jcc(Cc::E, eq_pos_zero);
                        self.a.jmp(after_inline_fast); // `-0.0` bits!
                        self.a.bind_label(eq_pos_zero);
                        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(eq_nonzero);
                        self.a.mov_rr(Reg::Rax, Reg::R9);
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(a_gt_b);
                        self.a.mov_rr(Reg::Rax, if is_max { Reg::R9 } else { Reg::R10 });
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(a_lt_b);
                        self.a.mov_rr(Reg::Rax, if is_max { Reg::R10 } else { Reg::R9 });
                        self.a.jmp(after_inline_fast);
                        self.a.bind_label(ret_nan);
                        self.a.mov_r_imm64(Reg::Rax, Value::NAN.bits());
                        self.a.jmp(after_inline_fast);
                        self.a.leave_cold();
                    }
                }
                self.a.bind_label(not_inline_math);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            } else if let Some(npk) = inline_num_pred {
                // Zero-C-ABI inline x86-64 `Number.{isInteger,isSafeInteger,isNaN,isFinite}`!
                let not_inline_num = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a
                    .cmp32_ri(Reg::Rdx, (CALL_IC_FLAG_NATIVE | npk.tag()) as i32);
                self.a.jcc(Cc::Ne, not_inline_num);
                self.emit_inline_num_pred(npk, args_disp, after_inline_fast);
                self.a.bind_label(not_inline_num);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            } else if let Some(dvk) = inline_dv {
                // Zero-C-ABI inline x86-64 `DataView.{get,set}{Uint16,Uint32,Int32,Float64}`!
                let not_inline_dv = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a.cmp32_ri(
                    Reg::Rdx,
                    (CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_DV_INLINE) as i32,
                );
                self.a.jcc(Cc::Ne, not_inline_dv);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.cmp32_ri(Reg::R9, dvk.tag() as i32);
                self.a.jcc(Cc::Ne, not_inline_dv);
                self.emit_inline_dv(dvk, args_disp, argc, dv_fallback.unwrap(), after_inline_fast);
                self.a.bind_label(not_inline_dv);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            } else if inline_exec_bool {
                // Zero-allocation `re.exec(str)` spans when dst is ONLY tested for match/null!
                let not_inline_exec = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a
                    .cmp32_ri(Reg::Rdx, (CALL_IC_FLAG_NATIVE | REGEXP_EXEC_TAG) as i32);
                self.a.jcc(Cc::Ne, not_inline_exec);
                if !self.inline_stack.is_empty() {
                    self.emit_clear_cse_and_inline_on_slow(pc);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI already holds `re_bits`!
                self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp);
                self.a
                    .call_abs(loop_regexp_exec_spans_bool as *const () as usize);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, after_call);
                self.a.jmp(slow_call);
                self.a.bind_label(not_inline_exec);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            } else if let Some(fpk) = inline_fast_prim {
                let not_inline_prim = self.a.create_label();
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a.cmp32_ri(Reg::Rdx, fpk.expected_flags(argc) as i32);
                self.a.jcc(Cc::Ne, not_inline_prim);
                self.emit_inline_fast_prim(
                    pc,
                    fpk,
                    args_disp,
                    argc,
                    not_inline_prim,
                    slow_call,
                    after_call,
                    after_inline_fast,
                );
                self.a.bind_label(not_inline_prim);
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            } else {
                self.a.mov_rm32(Reg::R9, Reg::R8, 24);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
                self.a.jcc(Cc::Ne, spec_lbl);
            }

            // ---- HOT Direct JS Closure dispatch ----
            self.a.bind_label(js_dispatch);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call);

            self.a.bind_label(js_dispatch_have_fn);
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

            // Sound `CALL_IC_FLAG_NO_UPVALUES` split: BOTH no-upvalue AND upvalue JS dispatch
            // stay INLINE IN THE HOT BUFFER (zero cross-page cold jumps in `L5_zod`/`acorn`/`11_closures`!).
            self.a.test_rr(Reg::R11, Reg::R11);
            self.a.jcc(Cc::Ne, js_dispatch_with_uv);

            // 1. HOT No-Upvalue JS Dispatch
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
            self.a.jmp(after_call);

            // 2. HOT Inline Upvalue JS Dispatch (`R11 != 0` — ZERO cross-page jump to `cold_buf`!)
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

            // 3. HOT Inline Special & Fast-Native Dispatch (ZERO cross-page jump to `cold_buf`!)
            self.a.bind_label(spec_lbl);
            // Bit 31 (`CALL_IC_FLAG_NATIVE`) is sign bit -> `Ns` jumps to non-native special flags.
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ns, not_native_spec);

            self.a.bind_label(native_dispatch);
            if !self.inline_stack.is_empty() {
                self.emit_clear_cse_and_inline_on_slow(pc);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if has_fixed_native {
                let varargs_lbl = self.a.create_label();
                let do_native_call = self.a.create_label();
                self.a
                    .test32_ri(Reg::Rdx, CALL_IC_FLAG_NATIVE_VARARGS as i32);
                self.a.jcc(Cc::Ne, varargs_lbl);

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
                self.a.jmp(do_native_call);

                self.a.bind_label(varargs_lbl);
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rdx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::Rcx, argc as u32);
                self.a.bind_label(do_native_call);
            } else {
                // Varargs-only arity (`Function.prototype.call`, `Date.UTC`, etc.)
                if args_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, Reg::R13);
                } else {
                    self.a.lea(Reg::Rdx, Reg::R13, args_disp);
                }
                self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            }
            self.a.call_r(Reg::R11);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow_call);

            // 4. HOT Fast Self-Recursion Dispatch (only emitted on self-call candidates!)
            if let Some(self_lbl) = self_call_hit {
                self.a.jmp(after_call);
                self.a.bind_label(self_lbl);

                // Interrupt & stack-depth guards (100% identical to general JS dispatch)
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

                let pc_count = self.chunk.param_count as usize;
                let use_reg_self_stub = !is_method
                    && !self.plan.uses_this
                    && pc_count <= 3
                    && argc_u == pc_count
                    && self.chunk.code.len() <= 256;

                if use_reg_self_stub {
                    let self_entry = self.a.create_label();
                    // ZERO `jit_closure_obj` / `jit_closure_uv_ptr` / `LoopCallIcCell` / `jit_entries_ptr` traffic!
                    self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

                    // Pass args 0..pc_count directly in Rsi, Rdx, Rcx (zero `argc` check in callee!)
                    if pc_count >= 1 {
                        self.a.mov_rm64(Reg::Rsi, Reg::R13, args_disp);
                    }
                    if pc_count >= 2 {
                        self.a.mov_rm64(Reg::Rdx, Reg::R13, args_disp + 8);
                    }
                    if pc_count >= 3 {
                        self.a.mov_rm64(Reg::Rcx, Reg::R13, args_disp + 16);
                    }
                    self.a.lea_rip_label(Reg::R10, self_entry);
                    self.a.call_r(Reg::R10);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                    self.a.jmp(after_call);

                    // Compact HOT register-direct self-entry prologue -> jumps straight to `pc_labels[0]`!
                    self.a.bind_label(self_entry);
                    self.a.push(Reg::Rbx);
                    self.a.push(Reg::Rbp);
                    self.a.push(Reg::R12);
                    self.a.push(Reg::R13);
                    self.a.push(Reg::R14);
                    self.a.push(Reg::R15);
                    self.a.sub_ri(Reg::Rsp, self.frame_bytes);
                    self.a.lea(Reg::R13, Reg::Rsp, self.regs_off);
                    // `emit_init_nonparam_locals(0)` preserves `Rsi`, `Rdx`, `Rcx`, `Rbx`, `R12`!
                    self.emit_init_nonparam_locals(0);
                    let arg_regs = [Reg::Rsi, Reg::Rdx, Reg::Rcx];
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
                    self.load_objs_ptr_prologue();
                    self.a.jmp(self.pc_labels[0]);
                } else {
                    // General self-recursion (methods / `uses_this` / mismatched argc / > 3 params):
                    // still skips `LoopCallIcCell`, `jit_closure_obj` & `jit_closure_uv_ptr` save/restore!
                    self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                    self.a
                        .mov_rm64(Reg::R10, Reg::R10, (self.chunk_idx as i32) * 8);
                    self.a.test_rr(Reg::R10, Reg::R10);
                    self.a.jcc(Cc::E, self_call_fallback.unwrap());

                    self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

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
                }
            }

            self.a.bind_label(after_call);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.bind_label(after_inline_fast);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section (ONLY IC misses, Ways 1..3, feedback, generic/bound/sloppy & slow_call!) ----
            self.a.enter_cold();

            // Non-native special flags (`CALL_IC_FLAG_GENERIC_NATIVE`, `CALL_IC_FLAG_BOUND_FN`, sloppy `this`)
            self.a.bind_label(not_native_spec);
            self.a
                .test32_ri(Reg::Rdx, CALL_IC_FLAG_GENERIC_NATIVE as i32);
            self.a.jcc(Cc::Ne, slow_call);
            self.a.test32_ri(Reg::Rdx, CALL_IC_FLAG_BOUND_FN as i32);
            self.a.jcc(Cc::Ne, bound_dispatch);
            if is_method {
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::E, js_dispatch);
            }
            self.a.jmp(slow_call);

            // Fast `ObjKind::BoundFn` dispatch (`target0 = bound_this`, `chunk0 = target_oid`) -> `js_dispatch`!
            self.a.bind_label(bound_dispatch);
            self.a.mov_rr(Reg::Rsi, Reg::R11); // this_val = bound_this
            self.a.mov32_rr(Reg::Rax, Reg::R9); // target_oid (zext u64)
            self.a.mov_rr(Reg::R10, Reg::Rax);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.mov_rm32(Reg::Rcx, Reg::R10, 8); // closure extra
            self.a.shl_ri(Reg::Rcx, 4);
            self.a
                .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::R10, Reg::Rcx);
            self.a.mov_rm32(Reg::R9, Reg::R10, 0); // target chunk_idx
            self.a.mov_rm64(Reg::R11, Reg::R10, 8); // target uv_ptr
            let bound_has_uv = self.a.create_label();
            self.a.cmp_m32_i(Reg::R10, 4, 0);
            self.a.jcc(Cc::Ne, bound_has_uv);
            self.a.xor32_rr(Reg::R11, Reg::R11);
            self.a.bind_label(bound_has_uv);
            self.a.mov_r_imm64(Reg::Rcx, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::Rcx); // Rax = TAG_OBJ | target_oid
            self.a.jmp(js_dispatch);

            if let Some(dv_fb) = dv_fallback {
                self.a.bind_label(dv_fb);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm64(Reg::R11, Reg::R8, 16);
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
                self.a.jmp(native_dispatch);
            }

            self.a.bind_label(record_fb_uv);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            // Always preserve `Rsi` (holds `this_val`, including `bound_this` from `BoundFn`!)
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
            if is_method {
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
            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            self.a.jmp(do_js_call_uv);

            self.a.bind_label(record_fb);
            self.a.add_m8_i(Reg::R8, 104, 1);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10);
            // Always preserve `Rsi` (holds `this_val`, including `bound_this` from `BoundFn`!)
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
            if is_method {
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
            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            self.a.jmp(do_js_call);

            // Way 1
            self.a.bind_label(try_way1);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 32);
            self.a.jcc(Cc::Ne, try_way2);
            self.a.mov_rm32(Reg::R9, Reg::R8, 48);
            self.a.mov_rm64(Reg::R11, Reg::R8, 40);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 52);
            self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
            self.a.jcc(Cc::Ne, spec_lbl);
            self.a.jmp(js_dispatch);

            // Way 2
            self.a.bind_label(try_way2);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 56);
            self.a.jcc(Cc::Ne, try_way3);
            self.a.mov_rm32(Reg::R9, Reg::R8, 72);
            self.a.mov_rm64(Reg::R11, Reg::R8, 64);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 76);
            self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
            self.a.jcc(Cc::Ne, spec_lbl);
            self.a.jmp(js_dispatch);

            // Way 3
            self.a.bind_label(try_way3);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 80);
            self.a.jcc(Cc::Ne, ic_miss);
            self.a.mov_rm32(Reg::R9, Reg::R8, 96);
            self.a.mov_rm64(Reg::R11, Reg::R8, 88);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 100);
            self.a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
            self.a.jcc(Cc::Ne, spec_lbl);
            self.a.jmp(js_dispatch);

            let try_native_miss = self.a.create_label();
            self.a.bind_label(ic_miss);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow_call);

            self.a.mov32_rr(Reg::R10, Reg::Rax);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
            self.a.jcc(Cc::Ne, try_native_miss);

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

            // Cold native & BoundFn resolver (negative-cached: NEVER runs twice for non-fast natives!)
            let bound_miss_hit = self.a.create_label();
            self.a.bind_label(try_native_miss);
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
            self.a.cmp32_ri(Reg::Rax, 2);
            self.a.jcc(Cc::E, bound_miss_hit);

            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            }
            self.a.mov_rm64(Reg::R11, Reg::R8, 16);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 28);
            self.a.jmp(native_dispatch);

            self.a.bind_label(bound_miss_hit);
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm64(Reg::R11, Reg::R8, 16); // bound_this
            self.a.mov_rm32(Reg::R9, Reg::R8, 24); // target_oid
            self.a.jmp(bound_dispatch);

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

        /// Verify that `ClosureHeader` at `hdr_reg` has the exact closed upvalue ID list
        /// `closed_uv_ids` (`uv_len == len` and `uv_ptr[k] == id[k]`), jumping to `fail_lbl` on miss.
        /// Clobbers `Rcx`.
        fn emit_check_closure_uv_ids(&mut self, hdr_reg: Reg, closed_uv_ids: &[u32], fail_lbl: Label) {
            if closed_uv_ids.is_empty() {
                self.a.cmp_m32_i(hdr_reg, 4, 0);
                self.a.jcc(Cc::Ne, fail_lbl);
            } else {
                self.a.cmp_m32_i(hdr_reg, 4, closed_uv_ids.len() as i32);
                self.a.jcc(Cc::Ne, fail_lbl);
                self.a.mov_rm64(Reg::Rcx, hdr_reg, 8); // ClosureHeader.uv_ptr
                for (k, &uid) in closed_uv_ids.iter().enumerate() {
                    self.a.cmp_m32_i(Reg::Rcx, (k as i32) * 4, uid as i32);
                    self.a.jcc(Cc::Ne, fail_lbl);
                }
            }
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

            // Check if a scalar-replaced caller object is passed as an argument to this single-branch inlined call!
            let sroa_call_info: Option<(u16, SroaSlotInfo)> = if depth == 0 && site.branches.len() == 1 {
                self.plan
                    .sroa_inlined_calls
                    .iter()
                    .find(|&&(cpc, _)| cpc == call_pc)
                    .map(|&(_, sc)| (sc.param_idx, self.plan.sroa_slots[sc.sroa_idx as usize]))
            } else {
                None
            };

            let after_inline = self.a.create_label();
            let miss_lbl = self.a.create_label();
            let branch_lbls: Vec<Label> = (0..site.branches.len())
                .map(|_| self.a.create_label())
                .collect();

            // Check if this is a zero-guard depth-2 `this.method()` where the enclosing depth-1
            // branch ALREADY proved `this`'s exact shape AND `proto_epoch`!
            let mut has_miss_jump = true;
            let mut inline_shape_cell_ptr: Option<*mut LoopInlineShapeCell> = None;
            let mut recv_cse_mono_branch: Option<usize> = None;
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
                    if n == 1 {
                        recv_cse_mono_branch = Some(way_br[0]);
                        if way_br[0] == usize::MAX {
                            self.built_recv_cse_reqs.insert(call_pc, None);
                        }
                    }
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
                        if depth == 0 {
                            debug_assert!(
                                self.inline_shape_arena_idx < self.inline_shape_arena_len
                            );
                            let scell = unsafe {
                                &mut *self
                                    .inline_shape_arena_ptr
                                    .add(self.inline_shape_arena_idx)
                            };
                            self.inline_shape_arena_idx += 1;
                            scell.valid_shape = recv_shape;
                            scell.req_ptr = std::ptr::null();
                            let scell_ptr = scell as *mut LoopInlineShapeCell;
                            inline_shape_cell_ptr = Some(scell_ptr);
                            self.a.mov_r_imm64(Reg::R8, scell_ptr as u64);
                            self.a.cmp_rm32(Reg::Rax, Reg::R8, 0);
                            self.a.jcc(Cc::Ne, miss_lbl);
                        } else {
                            self.a.cmp32_ri(Reg::Rax, recv_shape as i32);
                            self.a.jcc(Cc::Ne, miss_lbl);
                        }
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
                // chunk_idx == br.callee_chunk_idx && exact closed_uv_ids` + `recv.shape == recv_shape`!
                let any_closed_uv = site
                    .branches
                    .iter()
                    .any(|b| b.dynamic_uv || !b.closed_uv_ids.is_empty());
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
                self.a.add_rr(Reg::R10, Reg::Rcx); // R10 = &ClosureHeader
                if !any_closed_uv {
                    self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                    self.a.jcc(Cc::Ne, miss_lbl);
                }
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
                    if depth == 0 && site.branches.len() == 1 {
                        debug_assert!(self.inline_shape_arena_idx < self.inline_shape_arena_len);
                        let scell = unsafe {
                            &mut *self
                                .inline_shape_arena_ptr
                                .add(self.inline_shape_arena_idx)
                        };
                        self.inline_shape_arena_idx += 1;
                        scell.valid_shape = recv_shape;
                        scell.req_ptr = std::ptr::null();
                        let scell_ptr = scell as *mut LoopInlineShapeCell;
                        inline_shape_cell_ptr = Some(scell_ptr);
                        self.a.mov_r_imm64(Reg::R11, scell_ptr as u64);
                        self.a.cmp_rm32(Reg::R9, Reg::R11, 0);
                        self.a.jcc(Cc::Ne, next_chk);
                    } else {
                        self.a.cmp32_ri(Reg::R9, recv_shape as i32);
                        self.a.jcc(Cc::Ne, next_chk);
                    }
                    self.a.cmp32_ri(Reg::R8, br.callee_chunk_idx as i32);
                    self.a.jcc(Cc::Ne, next_chk);
                    if br.dynamic_uv {
                        let req_uv = self.vm.program.chunks[br.callee_chunk_idx].upvalues.len() as i32;
                        self.a.cmp_m32_i(Reg::R10, 4, req_uv);
                        self.a.jcc(Cc::B, next_chk);
                    } else if any_closed_uv {
                        self.emit_check_closure_uv_ids(Reg::R10, &br.closed_uv_ids, next_chk);
                    }
                    self.a.jmp(branch_lbls[i]);
                    self.a.bind_label(next_chk);
                }
                self.a.jmp(miss_lbl);
            } else if all_callee_exact {
                // Monomorphic `Op::Call` or receiver-agnostic `Op::CallThis` (`CalleeExact`):
                // 100% GC-IMMUNE & checkpoint-immune via `ClosureHeader.{chunk_idx, uv_len, uv_ptr}`!
                let any_closed_uv = site
                    .branches
                    .iter()
                    .any(|b| b.dynamic_uv || !b.closed_uv_ids.is_empty());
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
                self.a.add_rr(Reg::R10, Reg::Rcx); // R10 = &ClosureHeader
                if !any_closed_uv {
                    self.a.cmp_m32_i(Reg::R10, 4, 0); // uv_len == 0
                    self.a.jcc(Cc::Ne, miss_lbl);
                }
                self.a.mov_rm32(Reg::R9, Reg::R10, 0); // R9d = callee chunk_idx!

                if site.branches.len() == 1 {
                    let br0 = &site.branches[0];
                    self.a.cmp32_ri(Reg::R9, br0.callee_chunk_idx as i32);
                    self.a.jcc(Cc::Ne, miss_lbl);
                    if br0.dynamic_uv {
                        let req_uv = self.vm.program.chunks[br0.callee_chunk_idx].upvalues.len() as i32;
                        self.a.cmp_m32_i(Reg::R10, 4, req_uv);
                        self.a.jcc(Cc::B, miss_lbl);
                    } else if any_closed_uv {
                        self.emit_check_closure_uv_ids(Reg::R10, &br0.closed_uv_ids, miss_lbl);
                    }
                } else {
                    for (i, br) in site.branches.iter().enumerate() {
                        if br.dynamic_uv {
                            let next_chk = self.a.create_label();
                            self.a.cmp32_ri(Reg::R9, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            let req_uv =
                                self.vm.program.chunks[br.callee_chunk_idx].upvalues.len() as i32;
                            self.a.cmp_m32_i(Reg::R10, 4, req_uv);
                            self.a.jcc(Cc::B, next_chk);
                            self.a.jmp(branch_lbls[i]);
                            self.a.bind_label(next_chk);
                        } else if any_closed_uv {
                            let next_chk = self.a.create_label();
                            self.a.cmp32_ri(Reg::R9, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            self.emit_check_closure_uv_ids(Reg::R10, &br.closed_uv_ids, next_chk);
                            self.a.jmp(branch_lbls[i]);
                            self.a.bind_label(next_chk);
                        } else {
                            self.a.cmp32_ri(Reg::R9, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::E, branch_lbls[i]);
                        }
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
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            if br.dynamic_uv {
                                let req_uv = self.vm.program.chunks[br.callee_chunk_idx]
                                    .upvalues
                                    .len() as i32;
                                self.a.cmp_m32_i(Reg::R10, 4, req_uv);
                                self.a.jcc(Cc::B, next_chk);
                            } else {
                                self.emit_check_closure_uv_ids(
                                    Reg::R10,
                                    &br.closed_uv_ids,
                                    next_chk,
                                );
                            }
                            self.a.jmp(branch_lbls[i]);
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
                            self.a.cmp_m32_i(Reg::R10, 0, br.callee_chunk_idx as i32);
                            self.a.jcc(Cc::Ne, next_chk);
                            if br.dynamic_uv {
                                let req_uv = self.vm.program.chunks[br.callee_chunk_idx]
                                    .upvalues
                                    .len() as i32;
                                self.a.cmp_m32_i(Reg::R10, 4, req_uv);
                                self.a.jcc(Cc::B, next_chk);
                            } else {
                                self.emit_check_closure_uv_ids(
                                    Reg::R10,
                                    &br.closed_uv_ids,
                                    next_chk,
                                );
                            }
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
            let uv_ptr_off = self.inline_this_off + (depth as i32) * 24 + 16;
            let (this_off, this_ptr_off, reuse_parent_this) =
                if let Some((p_this_off, p_ptr_off, _, _, _)) = depth2_known_this_hit {
                    // Depth-2 `this.method()` shares the EXACT same `this` & `this_ptr` as depth-1!
                    (p_this_off, p_ptr_off, true)
                } else {
                    let off = self.inline_this_off + (depth as i32) * 24;
                    (off, off + 8, false)
                };

            for (bi, br) in site.branches.iter().enumerate() {
                self.a.bind_label(branch_lbls[bi]);
                let callee_ch = &self.vm.program.chunks[br.callee_chunk_idx];

                // Capture dynamic `ClosureHeader.uv_ptr` from `R10` BEFORE any instruction clobbers `R10`!
                if br.dynamic_uv {
                    self.a.mov_rm64(Reg::Rcx, Reg::R10, 8);
                    self.a.mov_mr64(Reg::Rsp, uv_ptr_off, Reg::Rcx);
                }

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
                    if sroa_call_info.is_some_and(|(pidx, _)| pidx as usize == k) {
                        continue;
                    }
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
                let callee_labels: Vec<Label> = if let Some(ee) = br.early_exit {
                    has_miss_jump = true;
                    (0..callee_ch.code.len())
                        .map(|cpc| {
                            if cpc < ee.prefix_end_pc
                                || (cpc >= ee.exit_block_pc
                                    && cpc < ee.exit_block_pc + ee.exit_block_len)
                            {
                                self.a.create_label()
                            } else {
                                miss_lbl
                            }
                        })
                        .collect()
                } else {
                    (0..callee_ch.code.len())
                        .map(|_| self.a.create_label())
                        .collect()
                };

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
                    strict_eq_interned_str_pc: hints.strict_eq_interned_str_pc,
                    call_arg_f64_mask: hints.call_arg_f64_mask,
                    folded_this_props: Vec::new(),
                    folded_depth2_calls: Vec::new(),
                });

                let ee_opt = br.early_exit;
                for cpc in 0..callee_ch.code.len() {
                    if let Some(ee) = ee_opt {
                        let in_prefix = cpc < ee.prefix_end_pc;
                        let in_exit = cpc >= ee.exit_block_pc
                            && cpc < ee.exit_block_pc + ee.exit_block_len;
                        if !in_prefix && !in_exit {
                            continue;
                        }
                    }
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

                    // 2a. Direct scalar-replaced access for a caller SROA object passed as `param_idx`!
                    if let Some((sroa_pidx, sroa_info)) = sroa_call_info {
                        if ins.op == Op::GetProp && ins.a == sroa_pidx {
                            if let Some(ic) = callee_ch.prop_ics.get(ins.b as usize) {
                                if let Some(slot) = sroa_info.keys
                                    [..(sroa_info.field_count as usize)]
                                    .iter()
                                    .position(|&k| k == ic.atom)
                                {
                                    self.a.mov_rm64(
                                        Reg::Rax,
                                        Reg::R13,
                                        ((sroa_info.scalar_base + slot as u16) as i32) * 8,
                                    );
                                    self.store_reg_raw(ins.dst.wrapping_add(br.reg_base), Reg::Rax);
                                    if ins.dst < 64 {
                                        self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                            !(1u64 << ins.dst);
                                    }
                                    continue;
                                }
                            }
                        } else if ins.op == Op::SetProp && ins.dst == sroa_pidx {
                            if let Some(ic) = callee_ch.prop_ics.get(ins.b as usize) {
                                if let Some(slot) = sroa_info.keys
                                    [..(sroa_info.field_count as usize)]
                                    .iter()
                                    .position(|&k| k == ic.atom)
                                {
                                    self.load_reg_canon(
                                        Reg::Rax,
                                        ins.a.wrapping_add(br.reg_base),
                                        Reg::Rcx,
                                    );
                                    self.a.mov_mr64(
                                        Reg::R13,
                                        ((sroa_info.scalar_base + slot as u16) as i32) * 8,
                                        Reg::Rax,
                                    );
                                    continue;
                                }
                            }
                        }
                    }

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
                                        atom,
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
                            atom,
                            kind,
                            f_this_off,
                            f_ptr_off,
                            f_maybe_inv,
                            f_epoch_ok,
                            f_exp_epoch,
                        )) = fold_info
                        {
                            {
                                let f = self.inline_stack.last_mut().unwrap();
                                if !f.folded_this_props.contains(&(atom, kind)) {
                                    f.folded_this_props.push((atom, kind));
                                }
                            }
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

                    // 3b. Dynamic-`uv_ptr` (multi-instance factories!) or static closed-upvalue `GetUpvalue`/`SetUpvalue`!
                    //     (`UpvalueState` is `#[repr(C, u8)]` 16B: tag `0` = Open(slot), `1` = Closed(val) at `+8`.)
                    if ins.op == Op::GetUpvalue && br.dynamic_uv {
                        let shifted_dst = ins.dst.wrapping_add(br.reg_base);
                        let uv_done = self.a.create_label();
                        let uv_open = self.a.create_label();
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, uv_ptr_off);
                        self.a.mov_rm32(Reg::Rax, Reg::Rcx, (ins.a as i32) * 4);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        self.a.add_rr(Reg::Rdx, Reg::Rax);
                        self.a.mov_rm64(Reg::Rax, Reg::Rdx, 8);
                        self.a.cmp_m8_i(Reg::Rdx, 0, 0);
                        self.a.jcc(Cc::E, uv_open);
                        self.a.bind_label(uv_done);
                        self.store_reg_raw(shifted_dst, Reg::Rax);
                        self.a.enter_cold();
                        self.a.bind_label(uv_open);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_REGS_PTR_OFF);
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 8, 0);
                        self.a.jmp(uv_done);
                        self.a.leave_cold();
                        if ins.dst < 64 {
                            self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                !(1u64 << ins.dst);
                        }
                        continue;
                    }
                    if ins.op == Op::SetUpvalue && br.dynamic_uv {
                        let shifted_src = ins.a.wrapping_add(br.reg_base);
                        let uv_done = self.a.create_label();
                        let uv_open = self.a.create_label();
                        self.load_reg_canon(Reg::Rax, shifted_src, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, uv_ptr_off);
                        self.a.mov_rm32(Reg::Rdx, Reg::Rcx, (ins.dst as i32) * 4);
                        self.a.shl_ri(Reg::Rdx, 4);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        self.a.add_rr(Reg::Rdx, Reg::Rcx);
                        self.a.cmp_m8_i(Reg::Rdx, 0, 0);
                        self.a.jcc(Cc::E, uv_open);
                        self.a.mov_mr64(Reg::Rdx, 8, Reg::Rax);
                        self.a.bind_label(uv_done);
                        self.a.enter_cold();
                        self.a.bind_label(uv_open);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 8);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_REGS_PTR_OFF);
                        self.a.mov_mr64_sib(Reg::Rcx, Reg::Rdx, 8, 0, Reg::Rax);
                        self.a.jmp(uv_done);
                        self.a.leave_cold();
                        continue;
                    }
                    if ins.op == Op::GetUpvalue && !br.closed_uv_ids.is_empty() {
                        let uv_id = br.closed_uv_ids[ins.a as usize];
                        let shifted_dst = ins.dst.wrapping_add(br.reg_base);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        if let Some(disp) =
                            (uv_id as usize).checked_mul(16).and_then(|o| i32::try_from(o + 8).ok())
                        {
                            self.a.mov_rm64(Reg::Rax, Reg::Rcx, disp);
                        } else {
                            self.a.mov_r_imm32(Reg::Rax, uv_id);
                            self.a.shl_ri(Reg::Rax, 4);
                            self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 8);
                        }
                        self.store_reg_raw(shifted_dst, Reg::Rax);
                        if ins.dst < 64 {
                            self.inline_stack.last_mut().unwrap().this_regs_mask &=
                                !(1u64 << ins.dst);
                        }
                        continue;
                    }
                    if ins.op == Op::SetUpvalue && !br.closed_uv_ids.is_empty() {
                        let uv_id = br.closed_uv_ids[ins.dst as usize];
                        let shifted_src = ins.a.wrapping_add(br.reg_base);
                        self.load_reg_canon(Reg::Rax, shifted_src, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        if let Some(disp) =
                            (uv_id as usize).checked_mul(16).and_then(|o| i32::try_from(o + 8).ok())
                        {
                            self.a.mov_mr64(Reg::Rcx, disp, Reg::Rax);
                        } else {
                            self.a.mov_r_imm32(Reg::Rdx, uv_id);
                            self.a.shl_ri(Reg::Rdx, 4);
                            self.a.mov_mr64_sib(Reg::Rcx, Reg::Rdx, 1, 8, Reg::Rax);
                        }
                        continue;
                    }

                    // 4. General instruction inside inlined callee (with registers shifted by `br.reg_base`)!
                    let shifted = shift_instr(ins, br.reg_base);
                    self.emit_instr(cpc, shifted);

                    // Early-exit guard fallthrough: if the prefix's terminating conditional jump
                    // did NOT branch to the exit block and `exit_block_pc != prefix_end_pc`, jump
                    // straight to `miss_lbl`!
                    if let Some(ee) = ee_opt {
                        if cpc + 1 == ee.prefix_end_pc && ee.exit_block_pc != ee.prefix_end_pc {
                            self.a.jmp(miss_lbl);
                        }
                    }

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
                                self.vm,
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
                let finished_frame = self.inline_stack.pop().unwrap();

                let record_inline_req = (bi == 0 && inline_shape_cell_ptr.is_some())
                    || (depth2_known_this_hit.is_some() && bi == 0)
                    || (recv_cse_mono_branch == Some(bi));
                if record_inline_req {
                    let (method_atom, require_plain_kind, exp_epoch) = match br.guard {
                        InlineGuard::ReceiverShapeMethod {
                            method_atom,
                            expected_proto_epoch,
                            ..
                        } => (
                            Some(method_atom),
                            bb_cse::is_special_prop(method_atom),
                            expected_proto_epoch,
                        ),
                        InlineGuard::CalleeChunkAndRecvShape { .. } => {
                            (None, false, self.plan.snapshot_proto_epoch)
                        }
                        _ => (None, false, self.plan.snapshot_proto_epoch),
                    };
                    let req = InlineShapeReq {
                        method_atom,
                        require_plain_kind,
                        callee_chunk_idx: br.callee_chunk_idx,
                        dynamic_uv: br.dynamic_uv,
                        closed_uv_ids: br.closed_uv_ids.clone(),
                        expected_proto_epoch: exp_epoch,
                        known_this_props: finished_frame.folded_this_props,
                        depth2_this_calls: finished_frame.folded_depth2_calls,
                    };
                    if depth2_known_this_hit.is_some() && bi == 0 {
                        if let Some(parent) = self.inline_stack.last_mut() {
                            parent.folded_depth2_calls.push(req);
                        }
                    } else if recv_cse_mono_branch == Some(bi) {
                        self.built_recv_cse_reqs.insert(call_pc, Some(req));
                    } else if let Some(scell_ptr) = inline_shape_cell_ptr {
                        let boxed = Box::new(req);
                        let req_ptr: *const InlineShapeReq = &*boxed;
                        self.built_inline_reqs.push(boxed);
                        unsafe {
                            (*scell_ptr).req_ptr = req_ptr;
                        }
                    }
                }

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
                if let Some(scell_ptr) = inline_shape_cell_ptr {
                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm64(Reg::Rdx, scell_ptr as u64);
                    self.a
                        .call_abs(loop_try_heal_inline_shape as *const () as usize);
                }

                if let (Some(gpc), Some(gic)) = (site.fused_get_prop_pc, site.fused_get_prop_ic_idx)
                {
                    // Inline 2-way `PropStubCache` IC probe on guard miss (kills raw `jit_get_prop_at`
                    // overhead on 4th+ polymorphic shapes in `R4_superjson`!), falling back to
                    // `loop_get_prop_fill_ic(..., null)` which populates `PropStubCache` for future hits.
                    let atom = self.active_chunk().prop_ics[gic as usize].atom;
                    let is_special = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
                    let stub_hit = self.a.create_label();
                    let stub_own = self.a.create_label();
                    let stub_ov = self.a.create_label();
                    let stub_neg = self.a.create_label();
                    let miss_prop_slow = self.a.create_label();
                    let miss_prop_done = self.a.create_label();

                    self.load_reg_raw(Reg::Rsi, shifted_arg_base);
                    if self.may_be_u48(shifted_arg_base) {
                        self.emit_canon_u48_inline(Reg::Rsi, Reg::Rcx);
                    }
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, miss_prop_slow);
                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi);
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12);
                    if is_special {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                        self.a.jcc(Cc::Ne, miss_prop_slow);
                    } else {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::Ae, miss_prop_slow);
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::TypedArray as u8);
                        self.a.jcc(Cc::E, miss_prop_slow);
                    }
                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0);
                    self.a.imul32_rri(Reg::Rax, Reg::R9, PROP_STUB_HASH_MULT);
                    self.a.xor32_ri(Reg::Rax, atom.0 as i32);
                    self.a.and32_ri(Reg::Rax, 0x7FF);
                    self.a.shl_ri(Reg::Rax, 5);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::Rax);
                    self.a.mov_r_imm64(Reg::Rcx, (atom.0 as u64) << 32);
                    self.a.or_rr(Reg::Rcx, Reg::R9);
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::E, stub_hit);
                    self.a.add_ri(Reg::R8, 16);
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, miss_prop_slow);

                    self.a.bind_label(stub_hit);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 8);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, stub_own);
                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a.jcc(Cc::Ne, miss_prop_slow);
                    self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
                    self.a.jcc(Cc::E, stub_neg);
                    self.a.shl_ri(Reg::Rax, 6);
                    self.a.add_rr(Reg::Rax, Reg::R12);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);

                    self.a.bind_label(stub_own);
                    self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                    self.a.jcc(Cc::Ae, stub_ov);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 16);
                    self.a.jmp(miss_prop_done);

                    self.a.bind_label(stub_ov);
                    self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, miss_prop_slow);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::R8);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.jcc(Cc::Ae, miss_prop_slow);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
                    self.a.jmp(miss_prop_done);

                    self.a.bind_label(stub_neg);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.jmp(miss_prop_done);

                    self.a.bind_label(miss_prop_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    // RSI still holds receiver `shifted_arg_base`!
                    self.a.mov_r_imm32(Reg::Rdx, gic as u32);
                    self.a.mov_r_imm64(Reg::Rcx, self.site_val(gpc));
                    self.a.xor32_rr(Reg::R8, Reg::R8); // null cell_ptr -> fills VM PropStubCache!
                    self.a
                        .call_abs(loop_get_prop_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);

                    self.a.bind_label(miss_prop_done);
                    self.store_reg_raw(shifted_fn_reg, Reg::Rax);
                }

                // If a scalar-replaced caller object was passed to this call, lazily materialize
                // it on the cold guard-miss path BEFORE invoking the non-inlined callee!
                if let Some((sroa_pidx, sroa_info)) = sroa_call_info {
                    let sroa_have_obj = self.a.create_label();
                    self.load_reg_raw(Reg::Rax, sroa_info.obj_reg);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, sroa_have_obj);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rdx, sroa_info.site_idx as u32);
                    self.a
                        .lea(Reg::Rcx, Reg::R13, (sroa_info.scalar_base as i32) * 8);
                    self.a.mov_r_imm32(Reg::R8, sroa_info.field_count as u32);
                    self.a
                        .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_raw(sroa_info.obj_reg, Reg::Rax);
                    self.a.bind_label(sroa_have_obj);
                    self.store_reg_raw(shifted_first_arg.wrapping_add(sroa_pidx), Reg::Rax);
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
                let miss_after_call = self.a.create_label();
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
                self.a.jmp(miss_after_call);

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

                self.a.bind_label(miss_after_call);
                if let Some((_, sroa_info)) = sroa_call_info {
                    // Sync fields mutated by the non-inlined callee back into scalar slots!
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.load_reg_raw(Reg::Rsi, sroa_info.obj_reg);
                    self.a.mov_r_imm32(Reg::Rdx, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rcx, sroa_info.site_idx as u32);
                    self.a
                        .lea(Reg::R8, Reg::R13, (sroa_info.scalar_base as i32) * 8);
                    self.a.mov_r_imm32(Reg::R9, sroa_info.field_count as u32);
                    self.a
                        .call_abs(loop_sroa_sync_back as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT3_OFF);
                }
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

            let retry_alloc = self.a.create_label();
            let try_free = self.a.create_label();
            let refill = self.a.create_label();
            let have_oid = self.a.create_label();
            let derived_direct = self.a.create_label();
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

            // `direct_ok == 2`: compiled derived class constructor (no pre-allocated `this`!)
            self.a.cmp_m32_i(Reg::R8, 12, 2);
            self.a.jcc(Cc::E, derived_direct);

            // 4-instruction bump-pointer nursery fast path (`nursery_cur < nursery_end`)!
            self.a.bind_label(retry_alloc);
            self.a
                .mov_rm32(Reg::Rsi, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
            self.a
                .cmp_rm32(Reg::Rsi, Reg::Rbx, VM_NURSERY_END_OFF as i32);
            self.a.jcc(Cc::Ae, try_free);
            self.a.lea(Reg::Rax, Reg::Rsi, 1);
            self.a
                .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, Reg::Rax);

            self.a.bind_label(have_oid);
            self.a.mov_rr(Reg::R11, Reg::Rsi);
            self.a.shl_ri(Reg::R11, 6);
            self.a.add_rr(Reg::R11, Reg::R12);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 4);
            self.a.mov_mr64(Reg::R11, 0, Reg::Rax);
            self.a.mov_mi64_sext(Reg::R11, 8, -1);
            // Zero dead `UNDEFINED` stores: write ONLY `inline_slots[0]` (`slot_len == 0`,
            // matching `emit_new_object` and preserving `guard_const_obj_shape` slot-0 invariant!).
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
            self.a.mov_mr64(Reg::R11, 16, Reg::Rax);

            self.a.mov_r_imm64(Reg::R11, TAG_OBJ);
            self.a.or_rr(Reg::Rsi, Reg::R11);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rsi);

            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);

            // Load `uv_ptr` dynamically from `vm.closure_headers_ptr[objects[ctor_oid].extra].uv_ptr`
            // (works for BOTH zero-upvalue and upvalue-capturing ESM constructors, GC-safe!).
            self.a.mov_rr(Reg::R9, Reg::Rdx);
            self.a.shl_ri(Reg::R9, 6);
            self.a.add_rr(Reg::R9, Reg::R12);
            self.a.mov_rm32(Reg::R9, Reg::R9, 8);
            self.a.shl_ri(Reg::R9, 4);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::R9, 1, 8);
            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::R11);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rax);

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
            // Cold fast path: direct JIT-to-JIT derived class constructor (`direct_ok == 2`)
            self.a.bind_label(derived_direct);
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rr(Reg::R9, Reg::Rdx);
            self.a.shl_ri(Reg::R9, 6);
            self.a.add_rr(Reg::R9, Reg::R12);
            self.a.mov_rm32(Reg::R9, Reg::R9, 8);
            self.a.shl_ri(Reg::R9, 4);
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::R9, 1, 8);
            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::R11);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rax);
            self.a
                .mov_rm64(Reg::R11, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_NT_OFF, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::R11);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm64(Reg::Rsi, Value::EMPTY.bits());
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
            self.a.jmp(done);

            // Cold fallback 1: pop recycled `oid` from `jit_free_buf`
            self.a.bind_label(try_free);
            self.a.mov_rm32(Reg::Rax, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, refill);
            self.a.sub32_ri(Reg::Rax, 1);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
            self.a.mov_rm32_sib(Reg::Rsi, Reg::R11, Reg::Rax, 4, 0);
            self.a.jmp(have_oid);

            // Cold fallback 2: refill bump-pointer nursery span (zero-write tail or warm L2 free_spans!)
            self.a.bind_label(refill);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(Vm::refill_nursery_span as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, slow);
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 0);
            self.a.mov_rm32(Reg::R9, Reg::R8, 8);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a.jmp(retry_alloc);

            self.a.bind_label(slow);
            self.emit_clear_cse_and_inline_on_slow(pc);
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
                .call_abs(loop_construct_fill_ic_with_uv as *const () as usize);
            self.reload_objs_ptr();
            self.check_exc(Reg::Rax);
            self.a.jmp(done);
            self.a.leave_cold();
        }
    }

    #[cfg(test)]
    mod w2b_closed_uv_inline_tests {
        use super::*;

        /// Compiles `chunk_idx` with `micro_inline::plan_caller_inlines_v10` (closed-upvalue ESM
        /// & factory inlining) directly via `LoopEmitter` and executes the generated x86-64 machine
        /// code on a live `Vm` — verifying 2-instruction `GetUpvalue`/`SetUpvalue` + exact
        /// `emit_check_closure_uv_ids` guard soundness on distinct closure instances!
        fn compile_chunk_with_v10_inline(
            state: &mut LoopCompilerState,
            exec_mem: &mut ExecMem,
            vm: &Vm,
            chunk_idx: usize,
        ) -> (JitFn, usize) {
            let chunk = &vm.program.chunks[chunk_idx];
            let mut plan = analyze_chunk(vm, chunk_idx, chunk).expect("chunk must be eligible");
            let v10_plan = micro_inline::plan_caller_inlines_v10(vm, chunk_idx, plan.frame_regs);
            let closed_branches: usize = v10_plan
                .sites
                .iter()
                .flat_map(|s| s.branches.iter())
                .filter(|b| !b.closed_uv_ids.is_empty())
                .count();
            plan.inline_plan = v10_plan;
            plan.total_frame_regs = plan.frame_regs + plan.inline_plan.extra_frame_regs;

            let mut cursor = FIXED_SPILL_BYTES;
            let cells_off = if plan.has_captured_locals {
                let off = align_up(cursor, 4);
                cursor = off + plan.frame_regs.max(1) * 4;
                off
            } else {
                0
            };
            let handlers_off = if plan.has_handlers {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 24;
                off
            } else {
                0
            };
            let finally_stack_off = if plan.has_finally {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 16;
                off
            } else {
                0
            };
            let iters_off = if !plan.fast_iter_regs.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.fast_iter_regs.len() * 16;
                off
            } else {
                0
            };
            let ta_hoist_off = if !plan.ta_hoist_slots.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.ta_hoist_slots.len() * 16;
                off
            } else {
                0
            };
            let cse_off = if plan.cse_plan.num_slots > 0 {
                let off = align_up(cursor, 8);
                cursor = off + (plan.cse_plan.num_slots as usize) * 16;
                off
            } else {
                0
            };
            let inline_this_off = if !plan.inline_plan.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + MAX_INLINE_DEPTH * 24;
                off
            } else {
                0
            };
            let regs_off = align_up(cursor, 16);
            let frame_bytes = align_frame_8mod16(regs_off + plan.total_frame_regs.max(1) * 8);
            let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

            // Conservative oversized arenas for unit-test compilation.
            let mut prop_arena = vec![LoopPropIcCell::EMPTY; 64].into_boxed_slice();
            let mut set_arena = vec![LoopSetPropIcCell::EMPTY; 64].into_boxed_slice();
            let mut call_arena = vec![LoopCallIcCell::EMPTY; 64].into_boxed_slice();
            let mut str_const_arena = vec![LoopStrConstCell::EMPTY; 64].into_boxed_slice();
            let mut str_elem_arena = vec![LoopStrElemIcCell::EMPTY; 64].into_boxed_slice();
            let mut set_str_elem_arena = vec![LoopSetStrElemIcCell::EMPTY; 64].into_boxed_slice();
            let mut sym_elem_arena = vec![LoopSymElemIcCell::EMPTY; 64].into_boxed_slice();
            let mut obj_lit_arena = vec![LoopObjLitIcCell::EMPTY; 64].into_boxed_slice();
            let mut in_arena = vec![LoopInIcCell::EMPTY; 64].into_boxed_slice();
            let mut instanceof_arena = vec![LoopInstanceofIcCell::EMPTY; 64].into_boxed_slice();
            let mut construct_arena = vec![ConstructIcCell::EMPTY; 64].into_boxed_slice();
            let mut super_arena = vec![LoopSuperIcCell::EMPTY; 64].into_boxed_slice();
            let mut fused_re_arena: Box<[LoopFusedRegExpCell]> = Vec::new().into_boxed_slice();
            let mut cse_group_arena = vec![LoopCseGroupCell::EMPTY; 32].into_boxed_slice();
            let mut inline_shape_arena = vec![LoopInlineShapeCell::EMPTY; 32].into_boxed_slice();
            let mut str_switch_arena: Box<[LoopStrSwitchCell]> = Vec::new().into_boxed_slice();

            let objects_ptr_fixed = vm.heap.objects.is_fixed_mmap()
                && vm.heap.objects.capacity() >= OBJECTS_ARENA_FIXED_CAP;
            let mut a = Assembler::with_capacity(4096);
            let self_kernel_lbl = plan.self_int_kernel.as_ref().map(|_| a.create_label());
            let epilogue_lbl = a.create_label();
            let return_unwind_lbl = a.create_label();
            let exc_lbl = a.create_label();
            let exc_ret_lbl = a.create_label();
            let stack_ovf_lbl = a.create_label();
            let pc_labels: Vec<Label> = (0..chunk.code.len()).map(|_| a.create_label()).collect();
            let cold_thunks = state.cold_thunks.ensure_for_slab(exec_mem);

            let mut emitter = LoopEmitter {
                a,
                chunk_idx,
                chunk,
                plan,
                cells_off: cells_off as i32,
                handlers_off: handlers_off as i32,
                finally_stack_off: finally_stack_off as i32,
                iters_off: iters_off as i32,
                ta_hoist_off: ta_hoist_off as i32,
                cse_off: cse_off as i32,
                inline_this_off: inline_this_off as i32,
                split_recv_ptr_off: 0,
                vmatch_off: 0,
                entry_nt_off: 0,
                regs_off: regs_off as i32,
                frame_bytes: frame_bytes as i32,
                max_direct_depth,
                objects_ptr_fixed,
                emit_tier3_check: false,
                self_kernel_lbl,
                epilogue_lbl,
                return_unwind_lbl,
                exc_lbl,
                exc_ret_lbl,
                stack_ovf_lbl,
                pc_labels,
                inline_stack: Vec::new(),
                active_caller_cse_mask: 0,
                active_split_recv: None,
                split_arm_labels: None,
                last_rax_vreg: None,
                prop_arena_ptr: prop_arena.as_mut_ptr(),
                prop_arena_idx: 0,
                prop_arena_len: 64,
                set_arena_ptr: set_arena.as_mut_ptr(),
                set_arena_idx: 0,
                set_arena_len: 64,
                call_arena_ptr: call_arena.as_mut_ptr(),
                call_arena_idx: 0,
                call_arena_len: 64,
                str_const_arena_ptr: str_const_arena.as_mut_ptr(),
                str_const_arena_idx: 0,
                str_const_arena_len: 64,
                str_elem_arena_ptr: str_elem_arena.as_mut_ptr(),
                str_elem_arena_idx: 0,
                str_elem_arena_len: 64,
                set_str_elem_arena_ptr: set_str_elem_arena.as_mut_ptr(),
                set_str_elem_arena_idx: 0,
                set_str_elem_arena_len: 64,
                sym_elem_arena_ptr: sym_elem_arena.as_mut_ptr(),
                sym_elem_arena_idx: 0,
                sym_elem_arena_len: 64,
                obj_lit_arena_ptr: obj_lit_arena.as_mut_ptr(),
                obj_lit_arena_idx: 0,
                obj_lit_arena_len: 64,
                in_arena_ptr: in_arena.as_mut_ptr(),
                in_arena_idx: 0,
                in_arena_len: 64,
                instanceof_arena_ptr: instanceof_arena.as_mut_ptr(),
                instanceof_arena_idx: 0,
                instanceof_arena_len: 64,
                construct_arena_ptr: construct_arena.as_mut_ptr(),
                construct_arena_idx: 0,
                construct_arena_len: 64,
                super_arena_ptr: super_arena.as_mut_ptr(),
                super_arena_idx: 0,
                super_arena_len: 64,
                fused_re_arena_ptr: fused_re_arena.as_mut_ptr(),
                fused_re_arena_idx: 0,
                fused_re_arena_len: 0,
                fused_cca_arena_ptr: std::ptr::null_mut(),
                fused_cca_arena_idx: 0,
                fused_cca_arena_len: 0,
                cse_group_arena_ptr: cse_group_arena.as_mut_ptr(),
                cse_group_arena_idx: 0,
                cse_group_arena_len: 32,
                inline_shape_arena_ptr: inline_shape_arena.as_mut_ptr(),
                inline_shape_arena_idx: 0,
                inline_shape_arena_len: 32,
                pending_cse_groups: Vec::new(),
                built_cse_descs: Vec::new(),
                built_inline_reqs: Vec::new(),
                built_recv_cse_reqs: FxHashMap::default(),
                str_switch_arena_ptr: str_switch_arena.as_mut_ptr(),
                str_switch_arena_idx: 0,
                str_switch_arena_len: 0,
                cold_thunks,
                vm,
            };

            emitter.emit_prologue();
            emitter.emit_body();
            emitter.emit_tails();

            let code = emitter.a.finish().expect("x64 finish");
            let entry_ptr = exec_mem.emit_code(&code).expect("exec_mem emit");
            state.prop_ics.push(prop_arena);
            state.set_ics.push(set_arena);
            state.call_ics.push(call_arena);
            state.str_const_cells.push(str_const_arena);
            state.str_elem_ics.push(str_elem_arena);
            state.set_str_elem_ics.push(set_str_elem_arena);
            state.sym_elem_ics.push(sym_elem_arena);
            state.obj_lit_ics.push(obj_lit_arena);
            state.in_ics.push(in_arena);
            state.instanceof_ics.push(instanceof_arena);
            state.construct_ics.push(construct_arena);
            state.super_ics.push(super_arena);
            state.cse_group_cells.push(cse_group_arena);
            state.cse_group_descs.extend(emitter.built_cse_descs);
            state.inline_shape_cells.push(inline_shape_arena);
            state.inline_shape_reqs.extend(emitter.built_inline_reqs);

            let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
            (func, closed_branches)
        }

        #[test]
        fn v10_w2b_emit_inlined_closed_upvalues_get_set_and_guard_soundness() {
            let mut vm = Vm::new();
            vm.jit_enabled = false;
            let src = r#"
                function makeTaxPipeline(rate, discountThreshold, discountRate, fee) {
                    const applyDiscount = (amt) => (amt >= discountThreshold ? amt * (1 - discountRate) : amt);
                    const applyTax = (amt) => amt * (1 + rate);
                    const addFee = (amt) => amt + fee;
                    return function calcItem(item) {
                        const base = item.qty * item.unit;
                        return addFee(applyTax(applyDiscount(base)));
                    };
                }
                function makeCounterAdder(seed) {
                    let running = seed;
                    let calls = 0;
                    return (delta) => {
                        calls++;
                        running = (running + delta + (calls & 7)) | 0;
                        return running;
                    };
                }
                var calc = makeTaxPipeline(0.1, 100, 0.2, 5);
                var stepA = makeCounterAdder(10);
                function runCounter(fn, n) {
                    let c = 0;
                    for (let i = 0; i < n; i++) {
                        c = fn(i & 7);
                    }
                    return c;
                }
                // Warm feedback so micro_inline v10 sees `stepA` as the unique live closed-upvalue callee!
                var warm1 = calc({ qty: 4, unit: 30 });
                var warm2 = runCounter(stepA, 5);
            "#;
            vm.eval(src).expect("setup eval");

            // Locate `calcItem` and `runCounter` chunks
            let calc_atom = vm.interner.intern("calc");
            let calc_val = vm.get_global(calc_atom).unwrap();
            let calc_oid = calc_val.as_obj_id().unwrap();
            let calc_chunk = vm.heap.closures[vm.heap.objects[calc_oid as usize].extra as usize]
                .chunk_idx as usize;

            let rc_atom = vm.interner.intern("runCounter");
            let rc_val = vm.get_global(rc_atom).unwrap();
            let rc_oid = rc_val.as_obj_id().unwrap();
            let rc_chunk = vm.heap.closures[vm.heap.objects[rc_oid as usize].extra as usize]
                .chunk_idx as usize;

            // Populate `vm.call_feedback` for `runCounter`'s `fn(i & 7)` site (mirrors `jit_call_at` /
            // `loop_record_call_feedback` on tier-up; `vm.jit_enabled = false` skips interpreter feedback).
            let step_a_atom = vm.interner.intern("stepA");
            let step_a_oid = vm.get_global(step_a_atom).unwrap().as_obj_id().unwrap();
            let step_a_chunk =
                vm.heap.closures[vm.heap.objects[step_a_oid as usize].extra as usize].chunk_idx;
            let rc_call_pc = vm.program.chunks[rc_chunk]
                .code
                .iter()
                .position(|ins| ins.op == Op::Call)
                .expect("runCounter must contain Op::Call");
            vm.record_call_feedback(rc_chunk, rc_call_pc as u32, step_a_chunk, u32::MAX);

            let mut state = LoopCompilerState::new();
            let mut exec_mem = ExecMem::new();

            // 1. Compile `calcItem` with v10 closed-upvalue inlining (3 closed-uv callees: GetUpvalue!)
            let (calc_fn, calc_uv_branches) =
                compile_chunk_with_v10_inline(&mut state, &mut exec_mem, &vm, calc_chunk);
            assert!(
                calc_uv_branches >= 3,
                "expected >= 3 closed-upvalue inlined branches in calcItem, got {calc_uv_branches}"
            );

            // 2. Compile `runCounter` with v10 closed-upvalue inlining (makeCounterAdder: GetUpvalue + SetUpvalue!)
            let (rc_fn, rc_uv_branches) =
                compile_chunk_with_v10_inline(&mut state, &mut exec_mem, &vm, rc_chunk);
            assert!(
                rc_uv_branches >= 1,
                "expected >= 1 closed-upvalue inlined branch in runCounter, got {rc_uv_branches}"
            );

            // Execute compiled `calcItem` directly with `item = { qty: 5, unit: 40 }`
            // base = 200 >= 100 -> 160 -> *1.1 = 176 -> +5 = 181!
            let item_val = vm.eval("({ qty: 5, unit: 40 })").unwrap();
            let args1 = [item_val.bits()];
            vm.sync_jit_ptrs();
            let calc_uv_ptr = vm.heap.closures[vm.heap.objects[calc_oid as usize].extra as usize]
                .upvalues
                .as_ptr();
            vm.jit_closure_obj = calc_oid;
            vm.jit_closure_uv_ptr = calc_uv_ptr;
            vm.jit_depth = 1;
            let got_calc = Value::from_bits(calc_fn(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args1.as_ptr(),
                1,
            ));
            vm.jit_depth = 0;
            assert!(
                (got_calc.as_number().unwrap() - 181.0).abs() < 1e-9,
                "calcItem closed-upvalue inline mismatch: {got_calc:?}"
            );

            // Now create a SECOND distinct closure `stepB` sharing the EXACT same chunk as `stepA`
            // AFTER `runCounter` was compiled with `stepA`'s `closed_uv_ids`!
            vm.eval("var stepB = makeCounterAdder(1000);").unwrap();

            // Execute compiled `runCounter(stepA, 10)` (HOT closed-upvalue GetUpvalue + SetUpvalue!)
            let step_a_atom = vm.interner.intern("stepA");
            let step_b_atom = vm.interner.intern("stepB");
            let step_a_val = vm.get_global(step_a_atom).unwrap();
            let step_b_val = vm.get_global(step_b_atom).unwrap();
            let mut expected_a = {
                // Mirror stepA state after 5 warmup calls (seed=10, calls=0..5, delta=0..4)
                let mut running = 10i32;
                let mut calls = 0i32;
                for i in 0..5 {
                    calls += 1;
                    running = running.wrapping_add(i & 7).wrapping_add(calls & 7);
                }
                for i in 0..10 {
                    calls += 1;
                    running = running.wrapping_add(i & 7).wrapping_add(calls & 7);
                }
                running
            };
            let args_a = [step_a_val.bits(), Value::from_int(10).bits()];
            vm.sync_jit_ptrs();
            vm.jit_closure_obj = rc_oid;
            vm.jit_closure_uv_ptr = std::ptr::null();
            vm.jit_depth = 1;
            let got_a = Value::from_bits(rc_fn(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args_a.as_ptr(),
                2,
            ));
            vm.jit_depth = 0;
            assert_eq!(
                got_a.as_int(),
                Some(expected_a),
                "runCounter(stepA, 10) closed-upvalue Get/SetUpvalue mismatch!"
            );

            // SOUNDNESS CHECK: call the EXACT SAME compiled `runCounter` with `stepB` (SAME chunk,
            // DIFFERENT closed_uv_ids!) -> guard MUST miss to `miss_lbl` and mutate `stepB`, NOT `stepA`!
            let expected_b = {
                let mut running = 1000i32;
                let mut calls = 0i32;
                for i in 0..10 {
                    calls += 1;
                    running = running.wrapping_add(i & 7).wrapping_add(calls & 7);
                }
                running
            };
            let args_b = [step_b_val.bits(), Value::from_int(10).bits()];
            vm.sync_jit_ptrs();
            vm.jit_closure_obj = rc_oid;
            vm.jit_closure_uv_ptr = std::ptr::null();
            vm.jit_depth = 1;
            let got_b = Value::from_bits(rc_fn(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args_b.as_ptr(),
                2,
            ));
            vm.jit_depth = 0;
            assert_eq!(
                got_b.as_int(),
                Some(expected_b),
                "runCounter(stepB, 10) MUST miss stepA's closed_uv_ids guard and run stepB!"
            );

            // Verify `stepA`'s upvalue state was NOT touched by `stepB`!
            expected_a = {
                let mut running = expected_a;
                let calls = 16i32;
                running = running.wrapping_add(3).wrapping_add(calls & 7);
                running
            };
            let after_a = vm.eval("stepA(3)").unwrap();
            assert_eq!(after_a.as_int(), Some(expected_a));

            drop(exec_mem);
            drop(state);
        }
    }

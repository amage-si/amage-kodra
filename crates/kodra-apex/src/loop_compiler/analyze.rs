    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PinRepr {
        /// Holds full 64-bit NaN-boxed `Value` (or `TAG_U48` if `may_be_u48[vreg]`).
        Boxed,
        /// Holds raw 32-bit signed `i32` zero-extended in low 32 bits (`upper 32 bits == 0`).
        /// Proven 100% sound: never overflows `i32`, never undefined/float/BigInt.
        UnboxedI32,
    }

    #[derive(Clone, Copy, Debug)]
    struct PinnedSlot {
        vreg: u16,
        hw: Reg,
        repr: PinRepr,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedAddBitOr {
        dst: u16,
        a: u16,
        b: u16,
        skip_count: u8,
    }

    #[derive(Clone, Copy, Debug)]
    struct FastI32AddLoop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound_reg: u16,
        acc_reg: u16,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TaBitSrc {
        Reg(u16),
        Global(u32),
    }

    #[derive(Clone, Copy, Debug)]
    struct TaBitSrcInfo {
        src: TaBitSrc,
        need_bound_check: bool,
        max_mask: Option<u32>,
    }

    #[derive(Clone, Copy, Debug)]
    enum TaBitOp {
        /// Hardware reg IDs: 0=Rax, 1=Rsi, 2=Rdi, 3=Rdx(acc), 4=R8(i).
        LoadElem { dst: u8, src_idx: u8, idx: u8 },
        BitXorRR { dst: u8, a: u8, b: u8 },
        BitXorRI { dst: u8, a: u8, imm: i32 },
        BitAndRR { dst: u8, a: u8, b: u8 },
        BitAndRI { dst: u8, a: u8, imm: i32 },
        BitOrRR { dst: u8, a: u8, b: u8 },
        BitOrRI { dst: u8, a: u8, imm: i32 },
        ShlRR { dst: u8, a: u8, b: u8 },
        ShlRI { dst: u8, a: u8, imm: u8 },
        ShrRR { dst: u8, a: u8, b: u8 },
        ShrRI { dst: u8, a: u8, imm: u8 },
        UshrRR { dst: u8, a: u8, b: u8 },
        UshrRI { dst: u8, a: u8, imm: u8 },
        BitNot { dst: u8, a: u8 },
        MovRR { dst: u8, a: u8 },
        MovRI { dst: u8, imm: i32 },
    }

    #[derive(Clone, Debug)]
    struct FastTaBitLoop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound_reg: u16,
        acc_reg: u16,
        acc_is_unsigned: bool,
        ta_srcs: Vec<TaBitSrcInfo>,
        ops: Vec<TaBitOp>,
    }

    #[derive(Clone, Copy, Debug)]
    struct TaF64Src {
        reg: u16,
        is_written: bool,
        min_off: i32,
        max_off: i32,
        accessed: bool,
    }

    #[derive(Clone, Copy, Debug)]
    enum TaF64Bound {
        Reg(u16),
        TaLenPlus { src_idx: u8, delta: i32 },
    }

    #[derive(Clone, Copy, Debug)]
    enum TaF64Op {
        /// `xmm[dst] = f64_ptrs[src_idx][i + off]` (`dst` in `0..7`)
        Load { dst: u8, src_idx: u8, off: i32 },
        /// `f64_ptrs[src_idx][i + off] = xmm[src]`
        Store { src_idx: u8, off: i32, src: u8 },
        /// `xmm[dst] = xmm[a] <op> xmm[b]` (`0..7` = temps, `8..15` = consts, `15` = acc)
        Add { dst: u8, a: u8, b: u8 },
        Sub { dst: u8, a: u8, b: u8 },
        Mul { dst: u8, a: u8, b: u8 },
        Div { dst: u8, a: u8, b: u8 },
    }

    #[derive(Clone, Debug)]
    struct FastTaF64Loop {
        hdr_pc: usize,
        exit_pc: usize,
        i_reg: u16,
        bound: TaF64Bound,
        acc_reg: Option<u16>,
        ta_srcs: Vec<TaF64Src>,
        consts: Vec<u64>,
        ops: Vec<TaF64Op>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SelfCallRef {
        Global(u32),
        Upvalue(u16),
        SelfClosure,
    }

    #[derive(Clone, Copy, Debug)]
    struct SelfLeafBase {
        true_cc: Cc,
        imm: i32,
        ret_param0: bool,
        ret_const: i32,
        rec_pc: usize,
    }

    #[derive(Clone, Copy, Debug)]
    struct SelfTailAdd {
        step_call: i32,
        step_loop: i32,
    }

    #[derive(Clone, Debug)]
    struct SelfIntKernelPlan {
        self_ref: SelfCallRef,
        param_count: u8,
        frame_regs: usize,
        leaf_base: Option<SelfLeafBase>,
        tail_add: Option<SelfTailAdd>,
    }

    #[derive(Clone, Copy, Debug)]
    struct TaHoistSlot {
        is_written: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SelfEntryMode {
        FullCall,
        Fn1,
        Cmp2,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum InlineMathKind {
        Floor,
        Ceil,
        Trunc,
        Round,
        Abs,
        Sqrt,
        Imul,
    }

    impl InlineMathKind {
        #[inline(always)]
        const fn math_tag(self) -> u32 {
            match self {
                Self::Floor => MATH_TAG_FLOOR,
                Self::Ceil => MATH_TAG_CEIL,
                Self::Trunc => MATH_TAG_TRUNC,
                Self::Round => MATH_TAG_ROUND,
                Self::Abs => MATH_TAG_ABS,
                Self::Sqrt => MATH_TAG_SQRT,
                Self::Imul => MATH_TAG_IMUL,
            }
        }
    }

    struct LoopPlan {
        frame_regs: usize,
        /// Total virtual register slots including inlined callee windows (`frame_regs + extra`).
        total_frame_regs: usize,
        has_handlers: bool,
        has_finally: bool,
        has_captured_locals: bool,
        captured_locals: Vec<bool>,
        uses_this: bool,
        is_jump_target: Vec<bool>,
        osr_headers: Vec<usize>,
        /// Compact zero-alloc stack-iterator slot (`0..fast_iter_regs.len()`) per register, or `-1`.
        fast_iter_slot: Vec<i16>,
        /// Register index owning each compact stack-iterator slot `0..fast_iter_regs.len()`.
        fast_iter_regs: Vec<u16>,
        pinned: [Option<PinnedSlot>; 3],
        pinned_len: usize,
        /// O(1) lookup `vreg -> Option<(Reg, PinRepr)>`
        pin_map: Vec<Option<(Reg, PinRepr)>>,
        /// Non-pinned stack slots `>= param_count` that must be initialized to `UNDEFINED` in prologue.
        init_undef_regs: Vec<u16>,
        /// Registers that may hold internal `TAG_U48` values (must canonicalize on escape/slow paths).
        may_be_u48: Vec<bool>,
        any_u48: bool,
        /// Per-PC proven intra-block constant `i32` for `ins.b` on bitwise ops (zero tag check!).
        rhs_const_i32: Vec<Option<i32>>,
        /// Peephole-fused `Add tmp, a, b` + (`LoadInt z, 0` +) `BitOr dst, tmp, z` plans.
        fused_add_bitor: Vec<Option<FusedAddBitOr>>,
        /// Instructions consumed by a preceding peephole fusion (skip emission).
        skip_pc: Vec<bool>,
        /// Entry-block `LoadUndefined` instructions proven dead before any read/branch.
        dead_undef_pc: Vec<bool>,
        /// Per-PC bitmask for `Add`/`Sub`/`Mul`: bit 0 = lhs likely `f64`, bit 1 = rhs likely `f64`.
        /// Emits inline hot SSE2 without wasted `i32` tag-miss jumps to the cold section!
        float_known_pc: Vec<u8>,
        /// Per-PC caller argument float-likelihood bitmask at `Call`/`CallThis` (propagated into inlined callees!).
        call_arg_f64_mask: Vec<u8>,
        /// Optional guarded unboxed-i32 fast inner loop at `hdr_pc` (for tight `(s + i) | 0` loops).
        fast_i32_add_loops: Vec<Option<FastI32AddLoop>>,
        /// Optional guarded strip-mined unboxed `TypedArray` bitwise super-loop at `hdr_pc` (`crc32`, hashes, LUTs).
        fast_ta_bit_loops: Vec<Option<FastTaBitLoop>>,
        /// Optional guarded strip-mined unboxed `Float64Array` arithmetic/stencil/reduction super-loop at `hdr_pc`.
        fast_ta_f64_loops: Vec<Option<FastTaF64Loop>>,
        /// Per-PC flag: `Op::GetElem` whose result is a single-use temp consumed ONLY by bitwise ops
        /// (allows `Uint32Array` reads to skip the 50/50 `>= 2^31 -> f64` branch!).
        get_elem_bitop_only: Vec<bool>,
        /// Unified loop-invariant `Array` / `TypedArray` data-pointer hoist slots (`16B` each on stack).
        ta_hoist_slots: Vec<TaHoistSlot>,
        /// Per-PC hoisted slot index for `Op::GetElem` / `Op::SetElem` inside call-free inner loops.
        ta_hoist_pc: Vec<Option<u8>>,
        /// Per-PC bitmask of `ta_hoist_slots` (`0..8`) to invalidate right before `pc_labels[pc]`.
        ta_hoist_hdr_mask: Vec<u8>,
        /// Optional raw x86-64 register-to-register self-recursion integer kernel (`fib`, `ack`, `tak`, ...).
        self_int_kernel: Option<SelfIntKernelPlan>,
        /// 1..3-way polymorphic depth-2 micro-inlining plan (`micro_inline`).
        inline_plan: CallerInlinePlan,
        /// Basic-block + single-pred forward `else` object-pointer CSE plan (`bb_cse`).
        cse_plan: CseSlotPlan,
        /// Snapshot of `vm.proto_epoch` when this chunk was analyzed.
        snapshot_proto_epoch: u64,
        /// Snapshot of `vm.ic_valid_epoch` when this chunk was analyzed (GC + proto-sound CSE!).
        snapshot_ic_valid_epoch: u64,
    }

    #[inline(always)]
    fn jump_target(ins: Instr) -> Option<usize> {
        match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => Some(ins.b as usize),
            _ => None,
        }
    }

    fn count_instr_reads(ins: Instr, read_count: &mut [u32]) {
        let mut add = |r: u16| {
            if let Some(slot) = read_count.get_mut(r as usize) {
                *slot = slot.saturating_add(1);
            }
        };
        match ins.op {
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadConst
            | Op::LoadThis
            | Op::GetGlobal
            | Op::TypeofGlobal
            | Op::GetUpvalue
            | Op::NewObject
            | Op::CreateClosure
            | Op::Jump
            | Op::ReturnUndefined
            | Op::CloseUpvalues
            | Op::PushHandler
            | Op::PopHandler
            | Op::EndFinally => {}
            Op::LoadSuperCtor => {
                if matches!(ins.flags, 9 | 13 | 20) {
                    add(ins.a);
                }
            }
            Op::Move
            | Op::AddIntImm
            | Op::Neg
            | Op::ToNumber
            | Op::Not
            | Op::BitNot
            | Op::Typeof
            | Op::GetProp
            | Op::DeleteProp
            | Op::GetLength
            | Op::SetUpvalue
            | Op::RequireObjectCoercible
            | Op::Return
            | Op::Throw
            | Op::ForInKeys
            | Op::IterInit
            | Op::IterNext => add(ins.a),
            Op::IterClose => {
                add(ins.a);
                add(ins.b);
            }
            Op::SetGlobal
            | Op::DefineGlobal
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish
            | Op::Inc
            | Op::Dec => add(ins.dst),
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Pow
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
            | Op::In
            | Op::Instanceof
            | Op::GetElem
            | Op::DeleteElem => {
                add(ins.a);
                add(ins.b);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
            | Op::SetProp
            | Op::DefineProp
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread => {
                add(ins.dst);
                add(ins.a);
            }
            Op::CallSpread => {
                add(ins.a);
                add(ins.b);
                if ins.flags != 0 {
                    add(ins.dst);
                }
            }
            Op::SetElem | Op::DefineComputedProp => {
                add(ins.dst);
                add(ins.a);
                add(ins.b);
            }
            Op::NewObjectLiteral => {
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(i));
                }
            }
            Op::NewArray | Op::ConcatStr => {
                for i in 0..ins.b {
                    add(ins.a.wrapping_add(i));
                }
            }
            Op::Call | Op::Construct => {
                add(ins.a);
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(i));
                }
            }
            Op::CallThis => {
                add(ins.a);
                add(ins.b);
                for i in 0..ins.flags as u16 {
                    add(ins.b.wrapping_add(1 + i));
                }
            }
            _ => {}
        }
    }

    fn detect_inline_math_in_chunk(
        chunk: &Chunk,
        is_jump_target: &[bool],
        pc: usize,
        is_method: bool,
        fn_reg: u16,
        argc: u8,
    ) -> Option<InlineMathKind> {
        if !is_method || (argc != 1 && argc != 2) {
            return None;
        }
        let start = pc.saturating_sub(24);
        for k in (start..pc).rev() {
            let ins = chunk.code[k];
            if ins.op == Op::GetProp && ins.dst == fn_reg {
                let atom = chunk.prop_ics.get(ins.b as usize)?.atom;
                return match (argc, atom) {
                    (1, atoms::FLOOR) => Some(InlineMathKind::Floor),
                    (1, atoms::CEIL) => Some(InlineMathKind::Ceil),
                    (1, atoms::TRUNC) => Some(InlineMathKind::Trunc),
                    (1, atoms::ROUND) => Some(InlineMathKind::Round),
                    (1, atoms::ABS) => Some(InlineMathKind::Abs),
                    (1, atoms::SQRT) => Some(InlineMathKind::Sqrt),
                    (2, atoms::IMUL) => Some(InlineMathKind::Imul),
                    _ => None,
                };
            }
            if is_jump_target.get(k).copied().unwrap_or(false) || jump_target(ins).is_some() {
                break;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
                break;
            }
        }
        None
    }

    /// Returns `true` iff `br` (and all its depth-2 nested inlines) cannot mutate object shapes,
    /// allocate heap objects, or invoke arbitrary JS on its hot path — allowing caller CSE slots
    /// to stay live straight across the inlined call (while clearing them on any cold slow path!).
    fn is_inline_branch_pure_for_cse(vm: &Vm, br: &InlineBranch) -> bool {
        let Some(ch) = vm.program.chunks.get(br.callee_chunk_idx) else {
            return false;
        };
        let is_jt = bb_cse::compute_jump_targets(ch);
        for (pc, &ins) in ch.code.iter().enumerate() {
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis
                | Op::GetGlobal
                | Op::GetProp
                | Op::GetElem
                | Op::GetLength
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
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::Eq
                | Op::Neq
                | Op::StrictEq
                | Op::StrictNeq
                | Op::Lt
                | Op::Lte
                | Op::Gt
                | Op::Gte
                | Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish
                | Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse
                | Op::Return
                | Op::ReturnUndefined => {}
                Op::LoadConst => {
                    if !matches!(
                        ch.consts.get(ins.get_u32() as usize),
                        Some(Constant::Float(_) | Constant::Str(_))
                    ) {
                        return false;
                    }
                }
                Op::LoadSuperCtor => {
                    if !matches!(ins.flags, 5 | 6 | 9 | 13 | 20) {
                        return false;
                    }
                }
                Op::Call | Op::CallThis => {
                    if let Some(nsite) = br.nested_site_at_pc(pc) {
                        if !nsite
                            .branches
                            .iter()
                            .all(|nb| is_inline_branch_pure_for_cse(vm, nb))
                        {
                            return false;
                        }
                    } else if detect_inline_math_in_chunk(
                        ch,
                        &is_jt,
                        pc,
                        ins.op == Op::CallThis,
                        ins.a,
                        ins.flags,
                    )
                    .is_none()
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn analyze_chunk(vm: &Vm, chunk_idx: usize, chunk: &Chunk) -> Result<LoopPlan, &'static str> {
        if chunk.is_async {
            return Err("async_function");
        }
        if chunk.is_generator {
            return Err("generator");
        }
        if chunk.is_derived_ctor {
            return Err("derived_ctor");
        }
        if chunk.has_rest_param {
            return Err("rest_param");
        }
        if chunk.uses_arguments {
            return Err("uses_arguments");
        }
        if chunk.code.is_empty() {
            return Err("empty_chunk");
        }
        let code_len = chunk.code.len();
        if code_len > MAX_CODE_LEN {
            return Err("chunk_too_large");
        }
        let frame_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
        if frame_regs > MAX_LOOP_REGS {
            return Err("too_many_regs");
        }
        let n_regs = frame_regs.max(1);

        // ---- Scan 1: Eligibility, loop spans, jump targets, handler/iter discovery & read counts ----
        let mut loop_diff = vec![0i32; code_len + 1];
        let mut is_jump_target = vec![false; code_len];
        let mut loop_spans: Vec<(usize, usize)> = Vec::new();
        let mut reg_read_count = vec![0u32; n_regs];
        let mut first_target = code_len;
        let mut first_branch = code_len;
        let mut has_handlers = false;
        let mut has_finally = false;
        let mut has_captured_locals = false;
        let mut captured_locals = vec![false; n_regs];
        let mut push_handler_count: usize = 0;
        let mut is_handler_err_reg = vec![false; n_regs];
        let mut has_sync_iter_init = false;
        let mut uses_this = false;

        for (pc, &ins) in chunk.code.iter().enumerate() {
            count_instr_reads(ins, &mut reg_read_count);
            match ins.op {
                Op::LoadThis => {
                    uses_this = true;
                }
                Op::PushHandler => {
                    if ins.a == 0xFFFF && ins.b == 0xFFFF {
                        return Err("bad_handler");
                    }
                    if ins.a != 0xFFFF {
                        let cpc = ins.a as usize;
                        if cpc >= code_len {
                            return Err("bad_catch_pc");
                        }
                        if (ins.dst as usize) >= frame_regs {
                            return Err("bad_reg");
                        }
                        is_jump_target[cpc] = true;
                        if cpc < first_target {
                            first_target = cpc;
                        }
                        is_handler_err_reg[ins.dst as usize] = true;
                    }
                    if ins.b != 0xFFFF {
                        let fpc = ins.b as usize;
                        if fpc >= code_len {
                            return Err("bad_finally_pc");
                        }
                        is_jump_target[fpc] = true;
                        if fpc < first_target {
                            first_target = fpc;
                        }
                        has_finally = true;
                    }
                    if first_branch == code_len {
                        first_branch = pc;
                    }
                    has_handlers = true;
                    push_handler_count += 1;
                }
                Op::PopHandler => {}
                Op::EndFinally => {
                    has_finally = true;
                    if first_branch == code_len {
                        first_branch = pc;
                    }
                }
                Op::Yield | Op::YieldStar => return Err("generator_op"),
                Op::Await | Op::WrapPromise => return Err("async_op"),
                Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
                Op::LoadSuperProto => return Err("super_proto"),
                Op::LoadSuperCtor => {
                    // Allow pure let/const TDZ & named-fn-expr scalar sub-ops (`2|5|6|9|13|20`);
                    // reject actual `super()` / `with` sub-ops.
                    if !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20) {
                        return Err("super_or_with_op");
                    }
                }
                Op::CreateClass | Op::DefineMethod => return Err("class_op"),
                Op::LoadArguments => return Err("uses_arguments"),
                Op::CloseUpvalues => {
                    // Safe 0-instruction no-op because `captures_local` rejects any chunk
                    // whose inner closures capture local variables!
                }
                Op::IterInit => {
                    if ins.flags != 0 {
                        return Err("async_iter");
                    }
                    has_sync_iter_init = true;
                }
                Op::IterNext => {
                    if ins.flags != 0 {
                        return Err("async_iter");
                    }
                }
                Op::IterClose => {
                    if (ins.flags & 2) != 0 {
                        return Err("async_iter");
                    }
                }
                Op::ConstructSpread => return Err("spread_op"),
                Op::LoadConst => {
                    if (ins.get_u32() as usize) >= chunk.consts.len() {
                        return Err("bad_const_idx");
                    }
                }
                Op::GetUpvalue => {
                    if (ins.a as usize) >= chunk.upvalues.len() {
                        return Err("bad_upvalue_idx");
                    }
                }
                Op::SetUpvalue => {
                    if (ins.dst as usize) >= chunk.upvalues.len() {
                        return Err("bad_upvalue_idx");
                    }
                }
                Op::GetProp | Op::SetProp | Op::DefineProp | Op::DeleteProp => {
                    if (ins.b as usize) >= chunk.prop_ics.len() {
                        return Err("bad_prop_ic");
                    }
                }
                Op::NewObjectLiteral => {
                    if (ins.a as usize) >= chunk.obj_sites.len() {
                        return Err("bad_obj_site");
                    }
                }
                Op::CreateClosure => {
                    let target = ins.get_u32() as usize;
                    let Some(tch) = vm.program.chunks.get(target) else {
                        return Err("bad_closure_chunk");
                    };
                    for u in &tch.upvalues {
                        if u.is_local {
                            let idx = u.index as usize;
                            if idx >= frame_regs {
                                return Err("bad_captured_local");
                            }
                            captured_locals[idx] = true;
                            has_captured_locals = true;
                        } else if (u.index as usize) >= chunk.upvalues.len() {
                            return Err("bad_closure_upvalue");
                        }
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw => {
                    if first_branch == code_len {
                        first_branch = pc;
                    }
                }
                _ => {}
            }

            if let Some(target) = jump_target(ins) {
                if target >= code_len {
                    return Err("bad_jump_target");
                }
                is_jump_target[target] = true;
                if target < first_target {
                    first_target = target;
                }
                if first_branch == code_len {
                    first_branch = pc;
                }
                if target <= pc {
                    loop_diff[target] += 1;
                    loop_diff[pc + 1] -= 1;
                    loop_spans.push((target, pc));
                }
            }
        }

        if push_handler_count > MAX_HANDLERS {
            return Err("deep_try_catch");
        }

        let has_loops = !loop_spans.is_empty();
        let mut osr_headers: Vec<usize> = loop_spans.iter().map(|&(h, _)| h).collect();
        osr_headers.sort_unstable();
        osr_headers.dedup();

        let mut loop_depth = vec![0u32; code_len];
        let mut cur_depth = 0i32;
        for pc in 0..code_len {
            cur_depth += loop_diff[pc];
            loop_depth[pc] = cur_depth.max(0) as u32;
        }

        // ---- Zero-alloc stack array-iterator analysis (mirrors kodra-baseline) ----
        let mut fast_iter_slot = Vec::new();
        let mut fast_iter_regs = Vec::new();
        if has_sync_iter_init {
            let mut is_iter_init = vec![false; frame_regs];
            let mut bad = vec![false; frame_regs];
            let param_end = (chunk.param_count as usize).min(frame_regs);
            for b in &mut bad[..param_end] {
                *b = true;
            }
            for r in 0..frame_regs {
                if is_handler_err_reg[r] {
                    bad[r] = true;
                }
            }
            let mark_bad = |bad: &mut [bool], r: u16| {
                if let Some(slot) = bad.get_mut(r as usize) {
                    *slot = true;
                }
            };
            for ins in &chunk.code {
                match ins.op {
                    Op::IterInit => {
                        mark_bad(&mut bad, ins.a);
                        if ins.flags == 0 && (ins.dst as usize) < frame_regs {
                            is_iter_init[ins.dst as usize] = true;
                        } else {
                            mark_bad(&mut bad, ins.dst);
                        }
                    }
                    Op::IterNext => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.b);
                        if ins.flags != 0 {
                            mark_bad(&mut bad, ins.a);
                        }
                    }
                    Op::IterClose => {
                        mark_bad(&mut bad, ins.b);
                        if (ins.flags & 2) != 0 {
                            mark_bad(&mut bad, ins.a);
                        }
                    }
                    Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::LoadConst
                    | Op::LoadThis
                    | Op::GetGlobal
                    | Op::TypeofGlobal
                    | Op::GetUpvalue
                    | Op::NewObject
                    | Op::CreateClosure
                    | Op::SetGlobal
                    | Op::DefineGlobal
                    | Op::Inc
                    | Op::Dec
                    | Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => mark_bad(&mut bad, ins.dst),
                    Op::LoadSuperCtor => {
                        if ins.flags != 6 {
                            mark_bad(&mut bad, ins.dst);
                        }
                        if matches!(ins.flags, 9 | 13 | 20) {
                            mark_bad(&mut bad, ins.a);
                        }
                    }
                    Op::SetUpvalue | Op::Return | Op::Throw | Op::RequireObjectCoercible => {
                        mark_bad(&mut bad, ins.a);
                    }
                    Op::Move
                    | Op::AddIntImm
                    | Op::Neg
                    | Op::ToNumber
                    | Op::Not
                    | Op::BitNot
                    | Op::Typeof
                    | Op::GetProp
                    | Op::SetProp
                    | Op::DefineProp
                    | Op::DeleteProp
                    | Op::GetLength
                    | Op::ForInKeys
                    | Op::ArrayPush
                    | Op::ArraySpread
                    | Op::ObjectSpread
                    | Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                    }
                    Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Mod
                    | Op::Pow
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
                    | Op::In
                    | Op::Instanceof
                    | Op::GetElem
                    | Op::SetElem
                    | Op::DeleteElem
                    | Op::DefineComputedProp
                    | Op::CallSpread => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        mark_bad(&mut bad, ins.b);
                    }
                    Op::NewObjectLiteral => {
                        mark_bad(&mut bad, ins.dst);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(i));
                        }
                    }
                    Op::NewArray | Op::ConcatStr => {
                        mark_bad(&mut bad, ins.dst);
                        for i in 0..ins.b {
                            mark_bad(&mut bad, ins.a.wrapping_add(i));
                        }
                    }
                    Op::Call | Op::Construct => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(i));
                        }
                    }
                    Op::CallThis => {
                        mark_bad(&mut bad, ins.dst);
                        mark_bad(&mut bad, ins.a);
                        mark_bad(&mut bad, ins.b);
                        for i in 0..ins.flags as u16 {
                            mark_bad(&mut bad, ins.b.wrapping_add(1 + i));
                        }
                    }
                    Op::PushHandler => {
                        if ins.a != 0xFFFF {
                            mark_bad(&mut bad, ins.dst);
                        }
                    }
                    Op::CloseUpvalues
                    | Op::Jump
                    | Op::ReturnUndefined
                    | Op::PopHandler
                    | Op::EndFinally => {}
                    _ => {}
                }
            }
            fast_iter_slot.resize(frame_regs, -1);
            for r in 0..frame_regs {
                if is_iter_init[r]
                    && !bad[r]
                    && !captured_locals[r]
                    && fast_iter_regs.len() < MAX_FAST_ITERS
                {
                    fast_iter_slot[r] = fast_iter_regs.len() as i16;
                    fast_iter_regs.push(r as u16);
                }
            }
        }

        // ---- Peephole Fusion: `Add tmp, a, b` + `LoadInt z, 0` + `BitOr out, tmp, z` ----
        let mut fused_add_bitor: Vec<Option<FusedAddBitOr>> = vec![None; code_len];
        let mut skip_pc = vec![false; code_len];
        {
            let mut pc = 0usize;
            while pc + 2 < code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let i2 = chunk.code[pc + 2];
                if i0.op == Op::Add
                    && !is_jump_target[pc + 1]
                    && !is_jump_target[pc + 2]
                    && i1.op == Op::LoadInt
                    && i1.get_i32() == 0
                    && i2.op == Op::BitOr
                {
                    let tmp = i0.dst;
                    let z = i1.dst;
                    let matches_ops = (i2.a == tmp && i2.b == z) || (i2.a == z && i2.b == tmp);
                    if z != tmp
                        && matches_ops
                        && (tmp as usize) < n_regs
                        && (z as usize) < n_regs
                        && reg_read_count[tmp as usize] == 1
                        && reg_read_count[z as usize] == 1
                    {
                        fused_add_bitor[pc] = Some(FusedAddBitOr {
                            dst: i2.dst,
                            a: i0.a,
                            b: i0.b,
                            skip_count: 2,
                        });
                        skip_pc[pc + 1] = true;
                        skip_pc[pc + 2] = true;
                        pc += 3;
                        continue;
                    }
                }
                pc += 1;
            }
        }

        // ---- Entry-block dead `LoadUndefined` detection (e.g. `LoadUndefined r1; LoadInt r1, 0`) ----
        let entry_end = first_target.min(first_branch.saturating_add(1)).min(code_len);
        let mut dead_undef_pc = vec![false; code_len];
        let mut read_probe = vec![0u32; n_regs];
        for pc in 0..entry_end {
            let ins = chunk.code[pc];
            if ins.op == Op::LoadUndefined {
                let d = ins.dst;
                let di = d as usize;
                let mut dead = false;
                for k in (pc + 1)..entry_end {
                    let next = chunk.code[k];
                    read_probe[di] = 0;
                    count_instr_reads(next, &mut read_probe);
                    if read_probe[di] > 0 {
                        break;
                    }
                    let writes_d = matches!(
                        next.op,
                        Op::LoadInt
                            | Op::LoadConst
                            | Op::LoadNull
                            | Op::LoadBool
                            | Op::LoadUndefined
                            | Op::Move
                    ) && next.dst == d;
                    if writes_d {
                        dead = true;
                        break;
                    }
                }
                if dead {
                    dead_undef_pc[pc] = true;
                }
            }
        }

        // ---- Loop-weighted register access frequency + def/use & write-kind stats ----
        let mut weights = vec![0u32; n_regs];
        let mut write_count = vec![0u32; n_regs];
        let mut single_load_int: Vec<Option<i32>> = vec![None; n_regs];
        let mut load_int_all_nonneg = vec![true; n_regs];
        let mut inc_count = vec![0u32; n_regs];
        let mut inc_pc_slot = vec![0usize; n_regs];
        let mut has_unsafe_write = vec![false; n_regs];
        let mut has_super_tdz_use = vec![false; n_regs];
        for r in 0..n_regs {
            if is_handler_err_reg[r] {
                has_unsafe_write[r] = true;
            }
        }

        let mut entry_def_before_use = vec![false; n_regs];
        let mut entry_read_before_def = vec![false; n_regs];
        let mut def_in_block = vec![false; n_regs];
        let mut may_read_undef = vec![false; n_regs];
        let mut cur_const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut lhs_const_i32: Vec<Option<i32>> = vec![None; code_len];
        let mut rhs_const_i32: Vec<Option<i32>> = vec![None; code_len];

        #[inline(always)]
        fn touch_read(
            r: u16,
            w: u32,
            in_entry: bool,
            weights: &mut [u32],
            entry_def: &[bool],
            entry_read: &mut [bool],
            def_in_block: &[bool],
            may_read_undef: &mut [bool],
        ) {
            let idx = r as usize;
            if idx < weights.len() {
                weights[idx] = weights[idx].saturating_add(w);
                if in_entry && !entry_def[idx] {
                    entry_read[idx] = true;
                }
                if !def_in_block[idx] && !entry_def[idx] {
                    may_read_undef[idx] = true;
                }
            }
        }

        #[inline(always)]
        fn touch_write(
            r: u16,
            w: u32,
            in_entry: bool,
            weights: &mut [u32],
            write_count: &mut [u32],
            entry_def: &mut [bool],
            entry_read: &[bool],
            def_in_block: &mut [bool],
        ) {
            let idx = r as usize;
            if idx < weights.len() {
                weights[idx] = weights[idx].saturating_add(w);
                write_count[idx] = write_count[idx].saturating_add(1);
                if in_entry && !entry_read[idx] {
                    entry_def[idx] = true;
                }
                def_in_block[idx] = true;
            }
        }

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
            if skip_pc[pc] {
                continue;
            }
            let w: u32 = match loop_depth[pc] {
                0 => 1,
                1 => 16,
                _ => 64,
            };
            let in_entry = pc < entry_end;

            if let Some(fused) = fused_add_bitor[pc] {
                touch_read(
                    fused.a,
                    w,
                    in_entry,
                    &mut weights,
                    &entry_def_before_use,
                    &mut entry_read_before_def,
                    &def_in_block,
                    &mut may_read_undef,
                );
                touch_read(
                    fused.b,
                    w,
                    in_entry,
                    &mut weights,
                    &entry_def_before_use,
                    &mut entry_read_before_def,
                    &def_in_block,
                    &mut may_read_undef,
                );
                let di = fused.dst as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                touch_write(
                    fused.dst,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                cur_const_i32[di] = None;
                single_load_int[di] = None;
                continue;
            }

            if matches!(
                ins.op,
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::Mod
            ) {
                if (ins.a as usize) < n_regs {
                    lhs_const_i32[pc] = cur_const_i32[ins.a as usize];
                }
                if (ins.b as usize) < n_regs {
                    rhs_const_i32[pc] = cur_const_i32[ins.b as usize];
                }
            } else if matches!(ins.op, Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse)
                && (ins.a as usize) < n_regs
            {
                rhs_const_i32[pc] = cur_const_i32[ins.a as usize];
            }

            // Check reads FIRST (before writes in same instruction, e.g. `Add r, r, i` or `Inc r`)
            match ins.op {
                Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::LoadThis
                | Op::GetGlobal
                | Op::TypeofGlobal
                | Op::GetUpvalue
                | Op::NewObject
                | Op::CreateClosure
                | Op::Jump
                | Op::ReturnUndefined
                | Op::CloseUpvalues
                | Op::PushHandler
                | Op::PopHandler
                | Op::EndFinally => {}
                Op::LoadSuperCtor => match ins.flags {
                    2 | 5 => {}
                    6 => {}
                    9 | 13 | 20 => {
                        touch_read(
                            ins.a,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                        if (ins.a as usize) < n_regs {
                            has_super_tdz_use[ins.a as usize] = true;
                        }
                    }
                    _ => {}
                },
                Op::Move
                | Op::AddIntImm
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::GetProp
                | Op::DeleteProp
                | Op::GetLength
                | Op::SetUpvalue
                | Op::RequireObjectCoercible
                | Op::Return
                | Op::Throw
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::IterClose => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::SetGlobal
                | Op::DefineGlobal
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish
                | Op::Inc
                | Op::Dec => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Mod
                | Op::Pow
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
                | Op::In
                | Op::Instanceof
                | Op::GetElem
                | Op::DeleteElem => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse
                | Op::SetProp
                | Op::DefineProp
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::CallSpread => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    if ins.flags != 0 {
                        touch_read(
                            ins.dst,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::SetElem | Op::DefineComputedProp => {
                    touch_read(
                        ins.dst,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                }
                Op::NewObjectLiteral => {
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::NewArray | Op::ConcatStr => {
                    for i in 0..ins.b {
                        touch_read(
                            ins.a + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::Call | Op::Construct => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                Op::CallThis => {
                    touch_read(
                        ins.a,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    touch_read(
                        ins.b,
                        w,
                        in_entry,
                        &mut weights,
                        &entry_def_before_use,
                        &mut entry_read_before_def,
                        &def_in_block,
                        &mut may_read_undef,
                    );
                    for i in 0..ins.flags as u16 {
                        touch_read(
                            ins.b + 1 + i,
                            w,
                            in_entry,
                            &mut weights,
                            &entry_def_before_use,
                            &mut entry_read_before_def,
                            &def_in_block,
                            &mut may_read_undef,
                        );
                    }
                }
                _ => {}
            }

            // Secondary write for `IterNext` (`ins.b` = done bool) and `IterClose` (`ins.b` = true)
            if matches!(ins.op, Op::IterNext | Op::IterClose) {
                let bi = ins.b as usize;
                if bi >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                touch_write(
                    ins.b,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                cur_const_i32[bi] = None;
                single_load_int[bi] = None;
                has_unsafe_write[bi] = true;
            }

            // Record primary write & classify `i32` safety
            let written_reg: Option<u16> = match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::LoadThis
                | Op::GetGlobal
                | Op::TypeofGlobal
                | Op::GetUpvalue
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Mod
                | Op::Pow
                | Op::AddIntImm
                | Op::Inc
                | Op::Dec
                | Op::BitAnd
                | Op::BitOr
                | Op::BitXor
                | Op::Shl
                | Op::Shr
                | Op::Ushr
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::Eq
                | Op::Neq
                | Op::StrictEq
                | Op::StrictNeq
                | Op::Lt
                | Op::Lte
                | Op::Gt
                | Op::Gte
                | Op::In
                | Op::Instanceof
                | Op::NewObject
                | Op::NewObjectLiteral
                | Op::NewArray
                | Op::GetProp
                | Op::DeleteProp
                | Op::GetElem
                | Op::DeleteElem
                | Op::GetLength
                | Op::CreateClosure
                | Op::Call
                | Op::CallThis
                | Op::CallSpread
                | Op::Construct
                | Op::ConcatStr
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext => Some(ins.dst),
                Op::LoadSuperCtor if matches!(ins.flags, 2 | 5 | 9 | 13 | 20) => Some(ins.dst),
                _ => None,
            };

            if let Some(d) = written_reg {
                let di = d as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                if dead_undef_pc[pc] {
                    continue;
                }
                if ins.op == Op::LoadSuperCtor && ins.flags == 5 {
                    weights[di] = weights[di].saturating_add(w);
                    cur_const_i32[di] = None;
                    if !in_entry {
                        has_unsafe_write[di] = true;
                    }
                    continue;
                }
                touch_write(
                    d,
                    w,
                    in_entry,
                    &mut weights,
                    &mut write_count,
                    &mut entry_def_before_use,
                    &entry_read_before_def,
                    &mut def_in_block,
                );
                match ins.op {
                    Op::LoadInt => {
                        let imm = ins.get_i32();
                        cur_const_i32[di] = Some(imm);
                        if write_count[di] == 1 {
                            single_load_int[di] = Some(imm);
                        } else {
                            single_load_int[di] = None;
                        }
                        if imm < 0 || imm == i32::MAX {
                            load_int_all_nonneg[di] = false;
                        }
                    }
                    Op::Move
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                    }
                    Op::Inc => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        inc_count[di] += 1;
                        inc_pc_slot[di] = pc;
                    }
                    _ => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        has_unsafe_write[di] = true;
                    }
                }
            }
            if matches!(
                ins.op,
                Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
            ) {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
        }

        // ---- Sound `always_i32` fixed-point inference (<= 4 passes, < 2 µs) ----
        let param_cnt = chunk.param_count as usize;
        let mut const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut always_i32 = vec![false; n_regs];
        for r in param_cnt..n_regs {
            if write_count[r] == 1 {
                if let Some(imm) = single_load_int[r] {
                    const_i32[r] = Some(imm);
                }
            }
            if write_count[r] > 0
                && !has_unsafe_write[r]
                && !has_super_tdz_use[r]
                && !may_read_undef[r]
                && !captured_locals[r]
            {
                always_i32[r] = true;
            }
        }
        let mut is_pure_i32_src = always_i32.clone();
        for r in param_cnt..n_regs {
            if const_i32[r].is_some() && !has_unsafe_write[r] && !has_super_tdz_use[r] {
                is_pure_i32_src[r] = true;
            }
        }

        let mut inc_bound_reg: Vec<Option<u16>> = vec![None; n_regs];
        for r in param_cnt..n_regs {
            if !always_i32[r] || inc_count[r] == 0 {
                continue;
            }
            if inc_count[r] != 1 || !load_int_all_nonneg[r] {
                always_i32[r] = false;
                continue;
            }
            let ipc = inc_pc_slot[r];
            let mut found_bound: Option<u16> = None;
            let mut only_init_and_inc = true;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || dead_undef_pc[pc] {
                    continue;
                }
                if let Some(f) = fused_add_bitor[pc] {
                    if f.dst as usize == r {
                        only_init_and_inc = false;
                    }
                    continue;
                }
                if ins.op == Op::LoadSuperCtor && ins.flags == 5 && ins.dst as usize == r {
                    continue;
                }
                let is_w = match ins.op {
                    Op::LoadInt | Op::Inc => ins.dst as usize == r,
                    Op::Move
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        if ins.dst as usize == r {
                            only_init_and_inc = false;
                        }
                        false
                    }
                    _ => false,
                };
                if is_w && ins.op == Op::Inc && pc != ipc {
                    only_init_and_inc = false;
                }
            }
            if only_init_and_inc {
                for &(hdr, back) in &loop_spans {
                    if hdr <= ipc && ipc <= back {
                        for hpc in hdr..ipc {
                            let hins = chunk.code[hpc];
                            if hins.op == Op::LtJumpFalse
                                && hins.dst as usize == r
                                && (hins.b as usize) > back
                            {
                                found_bound = Some(hins.a);
                                break;
                            }
                            if jump_target(hins).is_some() {
                                break;
                            }
                        }
                    }
                }
            }
            if let Some(breg) = found_bound {
                inc_bound_reg[r] = Some(breg);
            } else {
                always_i32[r] = false;
            }
        }

        for _ in 0..4 {
            let mut changed = false;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || dead_undef_pc[pc] {
                    continue;
                }
                if fused_add_bitor[pc].is_some() {
                    // `(a + b) | 0` always yields `i32` or throws!
                    continue;
                }
                let d = ins.dst as usize;
                if d >= n_regs || !always_i32[d] {
                    continue;
                }
                let ok = match ins.op {
                    Op::LoadInt => true,
                    Op::LoadSuperCtor if ins.flags == 5 => true,
                    Op::Move => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr => {
                        let a_ok = ((ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize])
                            || lhs_const_i32[pc].is_some();
                        let b_ok = ((ins.b as usize) < n_regs && is_pure_i32_src[ins.b as usize])
                            || rhs_const_i32[pc].is_some();
                        a_ok || b_ok
                    }
                    Op::BitNot => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::Ushr => {
                        let a_ok = ((ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize])
                            || lhs_const_i32[pc].is_some();
                        let b_shift_pos = rhs_const_i32[pc].is_some_and(|k| (k & 31) >= 1)
                            || ((ins.b as usize) < n_regs
                                && const_i32[ins.b as usize].is_some_and(|k| (k & 31) >= 1));
                        a_ok && b_shift_pos
                    }
                    Op::Inc => inc_bound_reg[d]
                        .is_some_and(|br| (br as usize) < n_regs && is_pure_i32_src[br as usize]),
                    _ => false,
                };
                if !ok {
                    always_i32[d] = false;
                    is_pure_i32_src[d] = const_i32[d].is_some();
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // ---- Pick top 3 hottest registers to pin into `Rbp`, `R14`, `R15` ----
        // Exclude fast stack-iterator registers, captured locals, & catch error registers!
        let mut ranked: Vec<(u32, u16)> = weights
            .iter()
            .enumerate()
            .filter_map(|(r, &w)| {
                let is_fast_iter = fast_iter_slot.get(r).copied().unwrap_or(-1) >= 0;
                (w > 0
                    && r < frame_regs
                    && !is_fast_iter
                    && !is_handler_err_reg[r]
                    && !captured_locals[r])
                    .then_some((w, r as u16))
            })
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut pinned: [Option<PinnedSlot>; 3] = [None; 3];
        let mut pin_map: Vec<Option<(Reg, PinRepr)>> = vec![None; n_regs];
        let pinned_len = ranked.len().min(3);
        for slot_idx in 0..pinned_len {
            let vreg = ranked[slot_idx].1;
            let hw = PINNED_HW_REGS[slot_idx];
            let repr = if always_i32[vreg as usize] {
                PinRepr::UnboxedI32
            } else {
                PinRepr::Boxed
            };
            pinned[slot_idx] = Some(PinnedSlot { vreg, hw, repr });
            pin_map[vreg as usize] = Some((hw, repr));
        }

        // ---- Prologue Dead-Fill Elimination (GC-safepoint & captured-local safe!) ----
        let mut init_undef_regs = Vec::new();
        for r in param_cnt..frame_regs {
            if pin_map[r].is_some() {
                continue;
            }
            let need_init = if captured_locals[r] {
                true
            } else if has_loops {
                !entry_def_before_use[r]
            } else {
                may_read_undef[r]
            };
            if need_init {
                init_undef_regs.push(r as u16);
            }
        }

        // ---- Sound `may_be_u48` propagation (only enabled when loops exist!) ----
        let mut may_be_u48 = vec![false; n_regs];
        if has_loops {
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                    continue;
                }
                if matches!(ins.op, Op::Add | Op::Inc | Op::AddIntImm) {
                    let d = ins.dst as usize;
                    if d < n_regs
                        && !captured_locals[d]
                        && pin_map[d].is_none_or(|(_, r)| r != PinRepr::UnboxedI32)
                    {
                        may_be_u48[d] = true;
                    }
                }
            }
            for _ in 0..4 {
                let mut changed = false;
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                        continue;
                    }
                    let propagates = matches!(ins.op, Op::Move | Op::ToNumber)
                        || (ins.op == Op::LoadSuperCtor && matches!(ins.flags, 9 | 20));
                    if propagates {
                        let d = ins.dst as usize;
                        let a = ins.a as usize;
                        if d < n_regs
                            && a < n_regs
                            && !captured_locals[d]
                            && may_be_u48[a]
                            && !may_be_u48[d]
                            && pin_map[d].is_none_or(|(_, r)| r != PinRepr::UnboxedI32)
                        {
                            may_be_u48[d] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let any_u48 = may_be_u48.iter().any(|&b| b);

        // ---- Intra-block float-likelihood propagation for hot inline SSE2 `Add`/`Sub`/`Mul` ----
        let mut float_known_pc = vec![0u8; code_len];
        let mut call_arg_f64_mask = vec![0u8; code_len];
        {
            let mut reg_f64 = vec![false; n_regs];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if is_jump_target[pc] {
                    reg_f64.fill(false);
                }
                if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                    continue;
                }
                if matches!(ins.op, Op::Call | Op::CallThis) {
                    let first_arg = if ins.op == Op::CallThis {
                        ins.b.wrapping_add(1)
                    } else {
                        ins.b
                    };
                    let mut mask = 0u8;
                    for k in 0..(ins.flags as usize).min(8) {
                        let r = first_arg.wrapping_add(k as u16) as usize;
                        if r < n_regs && reg_f64[r] {
                            mask |= 1u8 << k;
                        }
                    }
                    call_arg_f64_mask[pc] = mask;
                }
                match ins.op {
                    Op::LoadConst => {
                        let is_flt = matches!(
                            chunk.consts.get(ins.get_u32() as usize),
                            Some(Constant::Float(_))
                        );
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = is_flt;
                        }
                    }
                    Op::Move => {
                        let v = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = v;
                        }
                    }
                    Op::Add | Op::Sub | Op::Mul => {
                        let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                        let mask = (fa as u8) | ((fb as u8) << 1);
                        if mask != 0 {
                            float_known_pc[pc] = mask;
                        }
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = mask != 0;
                        }
                    }
                    Op::Div => {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = true;
                        }
                    }
                    Op::Neg => {
                        let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                        if fa {
                            float_known_pc[pc] = 1;
                        }
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = fa;
                        }
                    }
                    Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::GetProp
                    | Op::GetElem
                    | Op::GetLength
                    | Op::Mod
                    | Op::AddIntImm
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::Not
                    | Op::BitNot
                    | Op::Eq
                    | Op::Neq
                    | Op::StrictEq
                    | Op::StrictNeq
                    | Op::Lt
                    | Op::Lte
                    | Op::Gt
                    | Op::Gte
                    | Op::Call
                    | Op::CallThis
                    | Op::Construct
                    | Op::NewObject
                    | Op::NewArray
                    | Op::NewObjectLiteral => {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = false;
                        }
                    }
                    _ => {}
                }
            }
        }

        // ---- Detect guarded tight unboxed-i32 `(acc + i) | 0` loops (`01_sum_loop`!) ----
        let mut fast_i32_add_loops: Vec<Option<FastI32AddLoop>> = vec![None; code_len];
        for &(hdr, back) in &loop_spans {
            if back == hdr + 5 && !(hdr + 1..=back).any(|k| is_jump_target[k]) {
                let h0 = chunk.code[hdr];
                let h4 = chunk.code[hdr + 4];
                let h5 = chunk.code[hdr + 5];
                if h0.op == Op::LtJumpFalse
                    && (h0.b as usize) > back
                    && h4.op == Op::Inc
                    && h4.dst == h0.dst
                    && h5.op == Op::Jump
                    && (h5.get_u32() as usize) == hdr
                {
                    if let Some(fused) = fused_add_bitor[hdr + 1] {
                        let i_reg = h0.dst;
                        let bound_reg = h0.a;
                        let acc_reg = fused.dst;
                        if fused.skip_count == 2
                            && i_reg != bound_reg
                            && acc_reg != i_reg
                            && acc_reg != bound_reg
                            && !captured_locals[i_reg as usize]
                            && !captured_locals[bound_reg as usize]
                            && !captured_locals[acc_reg as usize]
                            && ((fused.a == acc_reg && fused.b == i_reg)
                                || (fused.a == i_reg && fused.b == acc_reg))
                        {
                            fast_i32_add_loops[hdr] = Some(FastI32AddLoop {
                                hdr_pc: hdr,
                                exit_pc: h0.b as usize,
                                i_reg,
                                bound_reg,
                                acc_reg,
                            });
                        }
                    }
                }
            }
        }

        // ---- Detect guarded strip-mined unboxed `TypedArray` bitwise loops (`crc32`, LUTs, hashes!) ----
        let mut fast_ta_bit_loops: Vec<Option<FastTaBitLoop>> = vec![None; code_len];
        if has_loops && !has_captured_locals && n_regs <= 64 {
            for &(hdr, back) in &loop_spans {
                if fast_i32_add_loops[hdr].is_some() {
                    continue;
                }
                if let Some(plan) = analyze_fast_ta_bit_loop(
                    chunk,
                    hdr,
                    back,
                    n_regs,
                    &is_jump_target,
                    &skip_pc,
                    &captured_locals,
                    &pin_map,
                ) {
                    fast_ta_bit_loops[hdr] = Some(plan);
                }
            }
        }

        // ---- Detect guarded strip-mined unboxed `Float64Array` stencil/reduction loops! ----
        let mut fast_ta_f64_loops: Vec<Option<FastTaF64Loop>> = vec![None; code_len];
        if has_loops && !has_captured_locals && n_regs <= 64 {
            for &(hdr, back) in &loop_spans {
                if fast_i32_add_loops[hdr].is_some() || fast_ta_bit_loops[hdr].is_some() {
                    continue;
                }
                if let Some(plan) = analyze_fast_ta_f64_loop(
                    chunk,
                    hdr,
                    back,
                    n_regs,
                    &is_jump_target,
                    &skip_pc,
                    &captured_locals,
                    &pin_map,
                ) {
                    fast_ta_f64_loops[hdr] = Some(plan);
                }
            }
        }

        // ---- Per-PC `GetElem` bitwise-only consumer analysis (`CRC_TABLE[idx] ^ ...`) ----
        // If EVERY instruction in the chunk that reads `d` is a bitwise op (`ToInt32`/`ToUint32`),
        // `Uint32Array` reads >= 2^31 can be boxed directly as `TAG_INT | raw_u32` (zero 50/50 branch!).
        let mut all_reads_are_bitops = vec![true; n_regs];
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if skip_pc[pc] {
                continue;
            }
            if matches!(
                ins.op,
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::BitNot
            ) {
                continue;
            }
            let mut tmp_rc = vec![0u32; n_regs];
            count_instr_reads(ins, &mut tmp_rc);
            for (r, &cnt) in tmp_rc.iter().enumerate() {
                if cnt > 0 {
                    all_reads_are_bitops[r] = false;
                }
            }
        }
        let mut get_elem_bitop_only = vec![false; code_len];
        for (pc, &ins) in chunk.code.iter().enumerate() {
            if skip_pc[pc] || fused_add_bitor[pc].is_some() || ins.op != Op::GetElem {
                continue;
            }
            let di = ins.dst as usize;
            if di < n_regs && !captured_locals[di] && all_reads_are_bitops[di] {
                get_elem_bitop_only[pc] = true;
            }
        }

        // ---- Unified Loop-Invariant `Array` + `TypedArray` Data-Pointer Hoisting ----
        let mut ta_hoist_slots: Vec<TaHoistSlot> = Vec::new();
        let mut ta_hoist_pc: Vec<Option<u8>> = vec![None; code_len];
        let mut ta_hoist_hdr_mask: Vec<u8> = vec![0u8; code_len];
        if has_loops && !has_captured_locals {
            // Sort spans shortest-first so innermost loops win hoist slots first!
            let mut sorted_spans = loop_spans.clone();
            sorted_spans.sort_unstable_by_key(|&(h, b)| b.saturating_sub(h));
            for (hdr, back) in sorted_spans {
                if ta_hoist_slots.len() >= MAX_TA_HOIST_SLOTS
                    || fast_i32_add_loops[hdr].is_some()
                    || fast_ta_bit_loops[hdr].is_some()
                    || fast_ta_f64_loops[hdr].is_some()
                {
                    continue;
                }
                // 1. Verify NO external jump targets any PC in `hdr..=back` (single-entry loop!)
                let mut single_entry = true;
                for (jpc, &jins) in chunk.code.iter().enumerate() {
                    if let Some(tgt) = jump_target(jins) {
                        if tgt >= hdr && tgt <= back && (jpc < hdr || jpc > back) {
                            single_entry = false;
                            break;
                        }
                    }
                }
                if !single_entry {
                    continue;
                }
                // 2. Verify the loop body is 100% call-free, allocation-free, & mutation-free
                //    (except `SetElem`, which cannot detach/resize or reallocate in-bounds!)
                let mut call_free = true;
                let mut has_elem_op = false;
                let mut written_in_loop = vec![false; n_regs];
                for lpc in hdr..=back {
                    if skip_pc[lpc] {
                        continue;
                    }
                    let lins = chunk.code[lpc];
                    let ok = match lins.op {
                        Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::GetGlobal
                        | Op::GetProp
                        | Op::GetLength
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
                        | Op::Neg
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte
                        | Op::Jump
                        | Op::JumpIfFalse
                        | Op::JumpIfTrue
                        | Op::JumpIfNullish
                        | Op::JumpIfNotNullish
                        | Op::LtJumpFalse
                        | Op::LteJumpFalse
                        | Op::GtJumpFalse
                        | Op::GteJumpFalse
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse => true,
                        Op::LoadConst => matches!(
                            chunk.consts.get(lins.get_u32() as usize),
                            Some(Constant::Float(_))
                        ),
                        Op::GetElem | Op::SetElem => {
                            has_elem_op = true;
                            true
                        }
                        _ => false,
                    };
                    if !ok {
                        call_free = false;
                        break;
                    }
                    let wreg = match lins.op {
                        Op::GetGlobal
                        | Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadConst
                        | Op::GetProp
                        | Op::GetElem
                        | Op::GetLength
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
                        | Op::Neg
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte => Some(lins.dst),
                        _ => None,
                    };
                    if let Some(d) = wreg {
                        let di = d as usize;
                        if di < n_regs {
                            written_in_loop[di] = true;
                        }
                    }
                }
                if !call_free || !has_elem_op {
                    continue;
                }

                // 3. Intra-block reaching-def pass inside `hdr..=back`:
                //    hoists loop-invariant registers, `Move` copies (`Move r12, r5; SetElem r12, ...`),
                //    AND `GetGlobal` loads even when the temp register is later reused (`CRC_TABLE`!)
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum HoistKey {
                    Reg(u16),
                    Global(u32),
                }
                let mut loop_keys: Vec<(HoistKey, u8)> = Vec::new();
                let mut cur_def: Vec<Option<HoistKey>> = (0..n_regs)
                    .map(|r| (!written_in_loop[r]).then_some(HoistKey::Reg(r as u16)))
                    .collect();
                for lpc in hdr..=back {
                    if lpc > hdr && is_jump_target[lpc] {
                        for r in 0..n_regs {
                            cur_def[r] = (!written_in_loop[r]).then_some(HoistKey::Reg(r as u16));
                        }
                    }
                    if skip_pc[lpc] {
                        continue;
                    }
                    let lins = chunk.code[lpc];
                    match lins.op {
                        Op::GetGlobal => {
                            let d = lins.dst as usize;
                            if d < n_regs {
                                cur_def[d] = Some(HoistKey::Global(lins.get_u32()));
                            }
                        }
                        Op::Move => {
                            let d = lins.dst as usize;
                            let a = lins.a as usize;
                            if d < n_regs {
                                cur_def[d] = if a < n_regs { cur_def[a] } else { None };
                            }
                        }
                        Op::GetElem | Op::SetElem => {
                            if ta_hoist_pc[lpc].is_none() {
                                let (obj_r, is_set) = if lins.op == Op::GetElem {
                                    (lins.a, false)
                                } else {
                                    (lins.dst, true)
                                };
                                let oi = obj_r as usize;
                                if oi < n_regs && !captured_locals[oi] {
                                    if let Some(key) = cur_def[oi] {
                                        if let Some(&(_, slot)) =
                                            loop_keys.iter().find(|&&(k, _)| k == key)
                                        {
                                            if is_set {
                                                ta_hoist_slots[slot as usize].is_written = true;
                                            }
                                            ta_hoist_pc[lpc] = Some(slot);
                                        } else if ta_hoist_slots.len() < MAX_TA_HOIST_SLOTS {
                                            let slot = ta_hoist_slots.len() as u8;
                                            ta_hoist_slots.push(TaHoistSlot {
                                                is_written: is_set,
                                            });
                                            ta_hoist_hdr_mask[hdr] |= 1u8 << slot;
                                            loop_keys.push((key, slot));
                                            ta_hoist_pc[lpc] = Some(slot);
                                        }
                                    }
                                }
                            }
                            if lins.op == Op::GetElem && (lins.dst as usize) < n_regs {
                                cur_def[lins.dst as usize] = None;
                            }
                        }
                        Op::GetLength => {
                            if ta_hoist_pc[lpc].is_none() {
                                let oi = lins.a as usize;
                                if oi < n_regs && !captured_locals[oi] {
                                    if let Some(key) = cur_def[oi] {
                                        if let Some(&(_, slot)) =
                                            loop_keys.iter().find(|&&(k, _)| k == key)
                                        {
                                            ta_hoist_pc[lpc] = Some(slot);
                                        } else if ta_hoist_slots.len() < MAX_TA_HOIST_SLOTS {
                                            let slot = ta_hoist_slots.len() as u8;
                                            ta_hoist_slots.push(TaHoistSlot { is_written: false });
                                            ta_hoist_hdr_mask[hdr] |= 1u8 << slot;
                                            loop_keys.push((key, slot));
                                            ta_hoist_pc[lpc] = Some(slot);
                                        }
                                    }
                                }
                            }
                            if (lins.dst as usize) < n_regs {
                                cur_def[lins.dst as usize] = None;
                            }
                        }
                        Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadConst
                        | Op::GetProp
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
                        | Op::Neg
                        | Op::Not
                        | Op::BitNot
                        | Op::Eq
                        | Op::Neq
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Lt
                        | Op::Lte
                        | Op::Gt
                        | Op::Gte => {
                            let d = lins.dst as usize;
                            if d < n_regs {
                                cur_def[d] = None;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // ---- 1..3-Way Polymorphic Depth-2 Micro-Inlining Planner (`micro_inline`) ----
        // Inline in small functions (`<= 96` ops) or loop-bearing functions (`<= 220` ops) to keep
        // compile time & L1 I-cache tight on huge straight-line parser functions (`acorn`), while
        // inlining all hot service/loop methods (`aggregatePolymorphic`, `summarize`, `marked`, etc.).
        let inline_plan = if !chunk.is_class_ctor
            && !has_captured_locals
            && frame_regs < MAX_LOOP_REGS
            && (code_len <= 96 || (has_loops && code_len <= 220))
        {
            micro_inline::plan_caller_inlines(vm, chunk_idx, frame_regs)
        } else {
            CallerInlinePlan::default()
        };
        let total_frame_regs = frame_regs + inline_plan.extra_frame_regs;

        // Propagate float-returning inlined calls (e.g. `weighted += ev.score(1.05)`) into caller
        // `float_known_pc` so downstream `Add`/`Sub`/`Mul`/`Neg` stay 100% hot in SSE2!
        if !inline_plan.is_empty() {
            let mut inlined_ret_f64 = vec![false; code_len];
            for site in &inline_plan.sites {
                if site.call_pc >= code_len {
                    continue;
                }
                let arg_mask = call_arg_f64_mask[site.call_pc];
                let all_f64_ret = !site.branches.is_empty()
                    && site.branches.iter().all(|br| {
                        let cch = &vm.program.chunks[br.callee_chunk_idx];
                        let chints = analyze_callee_local_hints(cch, arg_mask);
                        chints.returns_float
                    });
                if all_f64_ret {
                    inlined_ret_f64[site.call_pc] = true;
                }
            }
            if inlined_ret_f64.iter().any(|&b| b) {
                let mut reg_f64 = vec![false; n_regs];
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if is_jump_target[pc] {
                        reg_f64.fill(false);
                    }
                    if skip_pc[pc] || fused_add_bitor[pc].is_some() {
                        continue;
                    }
                    if inlined_ret_f64[pc] {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = true;
                        }
                        continue;
                    }
                    match ins.op {
                        Op::LoadConst => {
                            let is_flt = matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_))
                            );
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = is_flt;
                            }
                        }
                        Op::Move => {
                            let v = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = v;
                            }
                        }
                        Op::Add | Op::Sub | Op::Mul => {
                            let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                            let mask = (fa as u8) | ((fb as u8) << 1);
                            if mask != 0 {
                                float_known_pc[pc] |= mask;
                            }
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = mask != 0;
                            }
                        }
                        Op::Div => {
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = true;
                            }
                        }
                        Op::Neg => {
                            let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            if fa {
                                float_known_pc[pc] = 1;
                            }
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = fa;
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            for w in [w0, w1].into_iter().flatten() {
                                if (w as usize) < n_regs {
                                    reg_f64[w as usize] = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Basic-Block & Forward Single-Pred `else` Shape-CSE Planner (`bb_cse`) ----
        let cse_plan = if !has_captured_locals {
            let pure_inlined_calls: Option<Vec<bool>> = if inline_plan.is_empty() {
                None
            } else {
                let mut pure = vec![false; code_len];
                for site in &inline_plan.sites {
                    if site.call_pc < code_len
                        && site
                            .branches
                            .iter()
                            .all(|b| is_inline_branch_pure_for_cse(vm, b))
                    {
                        pure[site.call_pc] = true;
                    }
                }
                Some(pure)
            };
            let skip_get_props: Option<Vec<bool>> = if inline_plan.fused_get_prop_pcs.is_empty() {
                None
            } else {
                let mut skip = vec![false; code_len];
                for &gpc in &inline_plan.fused_get_prop_pcs {
                    if gpc < code_len {
                        skip[gpc] = true;
                    }
                }
                Some(skip)
            };
            bb_cse::analyze_chunk_cse_slots_extended(
                vm,
                chunk,
                &is_jump_target,
                pure_inlined_calls.as_deref(),
                skip_get_props.as_deref(),
                true,
            )
        } else {
            CseSlotPlan::default()
        };

        // ---- Detect pure self-recursive `i32` functions (`SelfIntKernel`: `fib`, `ack`, `tak`, ...) ----
        let self_int_kernel = if inline_plan.is_empty() {
            analyze_self_int_kernel(
                chunk,
                frame_regs,
                has_handlers,
                has_captured_locals,
                uses_this,
                has_loops,
                &is_jump_target,
                &dead_undef_pc,
                &may_read_undef,
            )
        } else {
            None
        };

        let snapshot_proto_epoch = vm.proto_epoch;
        let snapshot_ic_valid_epoch = vm.ic_valid_epoch;

        Ok(LoopPlan {
            frame_regs,
            total_frame_regs,
            has_handlers,
            has_finally,
            has_captured_locals,
            captured_locals,
            uses_this,
            is_jump_target,
            osr_headers,
            fast_iter_slot,
            fast_iter_regs,
            pinned,
            pinned_len,
            pin_map,
            init_undef_regs,
            may_be_u48,
            any_u48,
            rhs_const_i32,
            fused_add_bitor,
            skip_pc,
            dead_undef_pc,
            float_known_pc,
            call_arg_f64_mask,
            fast_i32_add_loops,
            fast_ta_bit_loops,
            fast_ta_f64_loops,
            get_elem_bitop_only,
            ta_hoist_slots,
            ta_hoist_pc,
            ta_hoist_hdr_mask,
            self_int_kernel,
            inline_plan,
            cse_plan,
            snapshot_proto_epoch,
            snapshot_ic_valid_epoch,
        })
    }

    /// Analyze a single-block call-free `for (let i = start; i < bound; i++)` loop over `Float64Array`
    /// views (stencils like `f64Out[i] = f64In[i-1]*0.25 + f64In[i]*0.5 + f64In[i+1]*0.25`, SAXPY,
    /// dot products, reductions `fsum += v`), compiling it into a guarded strip-mined raw SSE2 loop
    /// with zero per-iteration NaN-boxing, tag checks, or bounds checks!
    #[allow(clippy::too_many_arguments)]
    fn analyze_fast_ta_f64_loop(
        chunk: &Chunk,
        hdr: usize,
        back: usize,
        n_regs: usize,
        is_jump_target: &[bool],
        skip_pc: &[bool],
        captured_locals: &[bool],
        pin_map: &[Option<(Reg, PinRepr)>],
    ) -> Option<FastTaF64Loop> {
        if back <= hdr + 2 || back - hdr > 40 {
            return None;
        }
        // Single-block loop: no internal jump targets in `(hdr + 1)..=back`, backedge is `Jump(hdr)`
        if (hdr + 1..=back).any(|pc| is_jump_target[pc]) {
            return None;
        }
        let back_ins = chunk.code[back];
        if back_ins.op != Op::Jump || back_ins.get_u32() as usize != hdr {
            return None;
        }

        // Reject if any external jump enters `(hdr + 1)..=back`
        for (jpc, &jins) in chunk.code.iter().enumerate() {
            if jpc < hdr || jpc > back {
                if let Some(tgt) = jump_target(jins) {
                    if tgt > hdr && tgt <= back {
                        return None;
                    }
                }
            }
        }

        // Find the header condition `LtJumpFalse` within `hdr..hdr+6` (allows `f64In.length - 1`!)
        let mut cond_pc = None;
        for pc in hdr..(hdr + 6).min(back - 1) {
            let ins = chunk.code[pc];
            if ins.op == Op::LtJumpFalse {
                cond_pc = Some(pc);
                break;
            }
            if jump_target(ins).is_some() {
                return None;
            }
        }
        let cond_pc = cond_pc?;
        let cond_ins = chunk.code[cond_pc];
        let exit_pc = cond_ins.b as usize;
        if exit_pc <= back || exit_pc >= chunk.code.len() {
            return None;
        }
        let i_reg = cond_ins.dst;
        let bound_cmp_reg = cond_ins.a;
        if (i_reg as usize) >= n_regs || (bound_cmp_reg as usize) >= n_regs {
            return None;
        }
        if captured_locals[i_reg as usize] || captured_locals[bound_cmp_reg as usize] {
            return None;
        }

        // Verify loop step right before `back` is `Inc(i_reg)` or `AddIntImm(i_reg, i_reg, 1)`
        let step_pc = back - 1;
        let step_ins = chunk.code[step_pc];
        let step_ok = (step_ins.op == Op::Inc && step_ins.dst == i_reg)
            || (step_ins.op == Op::AddIntImm
                && step_ins.dst == i_reg
                && step_ins.a == i_reg
                && (step_ins.b as i16) == 1);
        if !step_ok {
            return None;
        }

        // Verify NO internal branches in `(cond_pc + 1)..step_pc` and track written regs in `hdr..=back`
        let mut written_in_loop = vec![false; n_regs];
        for pc in hdr..=back {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            if pc > cond_pc && pc < back && jump_target(ins).is_some() {
                return None;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                if (w as usize) < n_regs {
                    written_in_loop[w as usize] = true;
                }
            }
        }

        // Identify optional single float reduction accumulator `acc_reg` (`fsum += v` or `fsum -= v`):
        // a reg != `i_reg` written in body that is ALSO read before its first write in body!
        let mut tmp_rc = vec![0u32; n_regs];
        let mut body_written_so_far = vec![false; n_regs];
        let mut acc_reg: Option<u16> = None;
        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            tmp_rc.fill(0);
            count_instr_reads(ins, &mut tmp_rc);
            for r in 0..n_regs {
                if tmp_rc[r] > 0 && !body_written_so_far[r] && written_in_loop[r] {
                    let ru = r as u16;
                    if ru == i_reg {
                        continue;
                    }
                    // Must be a pure scalar accumulator (not captured, not pinned as UnboxedI32!)
                    if captured_locals[r]
                        || pin_map[r].is_some_and(|(_, rp)| rp == PinRepr::UnboxedI32)
                    {
                        return None;
                    }
                    match acc_reg {
                        None => acc_reg = Some(ru),
                        Some(prev) if prev == ru => {}
                        Some(_) => return None, // >1 loop-carried accumulator -> fallback
                    }
                }
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                if (w as usize) < n_regs {
                    body_written_so_far[w as usize] = true;
                }
            }
        }

        // Exact 64-bit backward liveness at `exit_pc` to prove NO temp register written inside
        // `hdr..=back` (other than `i_reg` & `acc_reg`) escapes alive past `exit_pc`!
        let mut temp_written_mask = 0u64;
        for r in 0..n_regs {
            if written_in_loop[r] && r != i_reg as usize && Some(r as u16) != acc_reg {
                temp_written_mask |= 1u64 << r;
            }
        }
        if temp_written_mask != 0 {
            let code_len = chunk.code.len();
            let mut live_in = vec![0u64; code_len];
            let mut use_m = vec![0u64; code_len];
            let mut def_m = vec![0u64; code_len];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let mut rc = [0u32; 64];
                count_instr_reads(ins, &mut rc[..n_regs]);
                let mut um = 0u64;
                for (r, &c) in rc[..n_regs].iter().enumerate() {
                    if c > 0 {
                        um |= 1u64 << r;
                    }
                }
                use_m[pc] = um;
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                let mut dm = 0u64;
                if let Some(d) = w0 {
                    if (d as usize) < n_regs {
                        dm |= 1u64 << d;
                    }
                }
                if let Some(d) = w1 {
                    if (d as usize) < n_regs {
                        dm |= 1u64 << d;
                    }
                }
                def_m[pc] = dm;
            }
            for _ in 0..32 {
                let mut changed = false;
                for pc in (0..code_len).rev() {
                    let ins = chunk.code[pc];
                    let mut out_m = 0u64;
                    if let Some(tgt) = jump_target(ins) {
                        if tgt < code_len {
                            out_m |= live_in[tgt];
                        }
                    }
                    let falls_through = !matches!(
                        ins.op,
                        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
                    );
                    if falls_through && pc + 1 < code_len {
                        out_m |= live_in[pc + 1];
                    }
                    let new_in = use_m[pc] | (out_m & !def_m[pc]);
                    if new_in != live_in[pc] {
                        live_in[pc] = new_in;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if (live_in[exit_pc] & temp_written_mask) != 0 {
                return None;
            }
        }

        // Helper to register up to 3 loop-invariant `Float64Array` source registers
        let mut ta_srcs: Vec<TaF64Src> = Vec::new();
        let register_ta = |reg: u16,
                           is_written: bool,
                           ta_srcs: &mut Vec<TaF64Src>|
         -> Option<u8> {
            let ri = reg as usize;
            if ri >= n_regs || written_in_loop[ri] || captured_locals[ri] {
                return None;
            }
            if let Some(pos) = ta_srcs.iter().position(|s| s.reg == reg) {
                if is_written {
                    ta_srcs[pos].is_written = true;
                }
                return Some(pos as u8);
            }
            if ta_srcs.len() >= 3 {
                return None;
            }
            let idx = ta_srcs.len() as u8;
            ta_srcs.push(TaF64Src {
                reg,
                is_written,
                min_off: 0,
                max_off: 0,
                accessed: false,
            });
            Some(idx)
        };

        // Parse header bound (`hdr..cond_pc`) -> either `TaF64Bound::Reg` or `TaF64Bound::TaLenPlus`!
        let bound = if cond_pc == hdr {
            if written_in_loop[bound_cmp_reg as usize] {
                return None;
            }
            TaF64Bound::Reg(bound_cmp_reg)
        } else {
            #[derive(Clone, Copy)]
            enum HdrVal {
                None,
                Const(i32),
                TaLen(u8, i32),
            }
            let mut hvals = vec![HdrVal::None; n_regs];
            for pc in hdr..cond_pc {
                if skip_pc[pc] {
                    continue;
                }
                let ins = chunk.code[pc];
                let d = ins.dst as usize;
                if d >= n_regs {
                    return None;
                }
                match ins.op {
                    Op::GetLength => {
                        let sidx = register_ta(ins.a, false, &mut ta_srcs)?;
                        hvals[d] = HdrVal::TaLen(sidx, 0);
                    }
                    Op::GetProp
                        if chunk
                            .prop_ics
                            .get(ins.b as usize)
                            .is_some_and(|ic| ic.atom == atoms::LENGTH) =>
                    {
                        let sidx = register_ta(ins.a, false, &mut ta_srcs)?;
                        hvals[d] = HdrVal::TaLen(sidx, 0);
                    }
                    Op::LoadInt => hvals[d] = HdrVal::Const(ins.get_i32()),
                    Op::Move => {
                        if (ins.a as usize) >= n_regs {
                            return None;
                        }
                        hvals[d] = hvals[ins.a as usize];
                    }
                    Op::AddIntImm => {
                        let imm = ins.b as i16 as i32;
                        if let HdrVal::TaLen(sidx, cur) = hvals.get(ins.a as usize).copied()? {
                            let nd = cur.checked_add(imm)?;
                            if nd.abs() > 16 {
                                return None;
                            }
                            hvals[d] = HdrVal::TaLen(sidx, nd);
                        } else {
                            return None;
                        }
                    }
                    Op::Add | Op::Sub => {
                        let va = hvals.get(ins.a as usize).copied()?;
                        let vb = hvals.get(ins.b as usize).copied()?;
                        match (ins.op, va, vb) {
                            (Op::Add, HdrVal::TaLen(sidx, cur), HdrVal::Const(k))
                            | (Op::Add, HdrVal::Const(k), HdrVal::TaLen(sidx, cur)) => {
                                let nd = cur.checked_add(k)?;
                                if nd.abs() > 16 {
                                    return None;
                                }
                                hvals[d] = HdrVal::TaLen(sidx, nd);
                            }
                            (Op::Sub, HdrVal::TaLen(sidx, cur), HdrVal::Const(k)) => {
                                let nd = cur.checked_sub(k)?;
                                if nd.abs() > 16 {
                                    return None;
                                }
                                hvals[d] = HdrVal::TaLen(sidx, nd);
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            match hvals[bound_cmp_reg as usize] {
                HdrVal::TaLen(src_idx, delta) => TaF64Bound::TaLenPlus { src_idx, delta },
                _ => return None,
            }
        };

        // Precompute last-read PC inside `(cond_pc + 1)..step_pc` for each vreg so XMM temp slots
        // `0..7` (`Xmm0..Xmm6`) are recycled tightly with zero spills!
        let mut last_body_read = vec![0usize; n_regs];
        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            tmp_rc.fill(0);
            count_instr_reads(chunk.code[pc], &mut tmp_rc);
            for r in 0..n_regs {
                if tmp_rc[r] > 0 {
                    last_body_read[r] = pc;
                }
            }
        }

        #[derive(Clone, Copy)]
        enum Sym {
            None,
            IOff(i32),
            IntConst(i32),
            TaRef(u16),  // alias of a loop-invariant register (`Move r12, r5; SetElem r12, ...`)
            XmmSlot(u8), // 0..7 = temp Xmm0..Xmm6, 8..15 = hoisted const Xmm8..Xmm14, 15 = acc Xmm15
        }
        let mut sym = vec![Sym::None; n_regs];
        for r in 0..n_regs {
            if !written_in_loop[r] && !captured_locals[r] {
                sym[r] = Sym::TaRef(r as u16);
            }
        }
        sym[i_reg as usize] = Sym::IOff(0);
        if let Some(ar) = acc_reg {
            sym[ar as usize] = Sym::XmmSlot(15);
        }

        let mut consts: Vec<u64> = Vec::new();
        let intern_const = |bits: u64, consts: &mut Vec<u64>| -> Option<u8> {
            if let Some(pos) = consts.iter().position(|&b| b == bits) {
                return Some(8 + pos as u8);
            }
            if consts.len() >= 7 {
                return None;
            }
            let idx = consts.len() as u8;
            consts.push(bits);
            Some(8 + idx)
        };

        let alloc_xmm = |dst_vreg: u16, cur_pc: usize, sym: &[Sym]| -> Option<u8> {
            if Some(dst_vreg) == acc_reg {
                return Some(15);
            }
            for s in 0..7u8 {
                let busy = (0..n_regs).any(|r| {
                    matches!(sym[r], Sym::XmmSlot(x) if x == s) && last_body_read[r] > cur_pc
                });
                if !busy {
                    return Some(s);
                }
            }
            None
        };

        let mut ops: Vec<TaF64Op> = Vec::new();
        let mut has_ta_io = false;
        let mut has_arith = false;

        for pc in (cond_pc + 1)..step_pc {
            if skip_pc[pc] {
                continue;
            }
            let ins = chunk.code[pc];
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    sym[d] = Sym::IntConst(ins.get_i32());
                }
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let Constant::Float(f) = *chunk.consts.get(ins.get_u32() as usize)? else {
                        return None;
                    };
                    let slot = intern_const(f.to_bits(), &mut consts)?;
                    sym[d] = Sym::XmmSlot(slot);
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs || a >= n_regs || ins.dst == i_reg {
                        return None;
                    }
                    if Some(ins.dst) == acc_reg {
                        return None;
                    }
                    sym[d] = sym[a];
                }
                Op::AddIntImm => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs || a >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let imm = ins.b as i16 as i32;
                    if let Sym::IOff(o) = sym[a] {
                        let no = o.checked_add(imm)?;
                        if no.abs() > 8 {
                            return None;
                        }
                        sym[d] = Sym::IOff(no);
                    } else {
                        return None;
                    }
                }
                Op::GetElem => {
                    let d = ins.dst as usize;
                    let k = ins.b as usize;
                    if d >= n_regs || k >= n_regs || ins.dst == i_reg || Some(ins.dst) == acc_reg {
                        return None;
                    }
                    let Sym::IOff(off) = sym[k] else {
                        return None;
                    };
                    let ta_r = match sym.get(ins.a as usize).copied() {
                        Some(Sym::TaRef(orig)) => orig,
                        _ => ins.a,
                    };
                    let sidx = register_ta(ta_r, false, &mut ta_srcs)?;
                    let src = &mut ta_srcs[sidx as usize];
                    if !src.accessed {
                        src.min_off = off;
                        src.max_off = off;
                        src.accessed = true;
                    } else {
                        src.min_off = src.min_off.min(off);
                        src.max_off = src.max_off.max(off);
                    }
                    let xdst = alloc_xmm(ins.dst, pc, &sym)?;
                    ops.push(TaF64Op::Load {
                        dst: xdst,
                        src_idx: sidx,
                        off,
                    });
                    sym[d] = Sym::XmmSlot(xdst);
                    has_ta_io = true;
                }
                Op::SetElem => {
                    let k = ins.a as usize;
                    let v = ins.b as usize;
                    if k >= n_regs || v >= n_regs {
                        return None;
                    }
                    let Sym::IOff(off) = sym[k] else {
                        return None;
                    };
                    let vslot = match sym[v] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let ta_r = match sym.get(ins.dst as usize).copied() {
                        Some(Sym::TaRef(orig)) => orig,
                        _ => ins.dst,
                    };
                    let sidx = register_ta(ta_r, true, &mut ta_srcs)?;
                    let src = &mut ta_srcs[sidx as usize];
                    if !src.accessed {
                        src.min_off = off;
                        src.max_off = off;
                        src.accessed = true;
                    } else {
                        src.min_off = src.min_off.min(off);
                        src.max_off = src.max_off.max(off);
                    }
                    ops.push(TaF64Op::Store {
                        src_idx: sidx,
                        off,
                        src: vslot,
                    });
                    has_ta_io = true;
                }
                Op::Add | Op::Sub | Op::Mul | Op::Div => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    let b = ins.b as usize;
                    if d >= n_regs || a >= n_regs || b >= n_regs || ins.dst == i_reg {
                        return None;
                    }
                    // Index offset arithmetic (`i - 1`, `i + 1`)
                    match (ins.op, sym[a], sym[b]) {
                        (Op::Add, Sym::IOff(o), Sym::IntConst(k))
                        | (Op::Add, Sym::IntConst(k), Sym::IOff(o))
                            if Some(ins.dst) != acc_reg =>
                        {
                            let no = o.checked_add(k)?;
                            if no.abs() > 8 {
                                return None;
                            }
                            sym[d] = Sym::IOff(no);
                            continue;
                        }
                        (Op::Sub, Sym::IOff(o), Sym::IntConst(k)) if Some(ins.dst) != acc_reg => {
                            let no = o.checked_sub(k)?;
                            if no.abs() > 8 {
                                return None;
                            }
                            sym[d] = Sym::IOff(no);
                            continue;
                        }
                        _ => {}
                    }
                    let xa = match sym[a] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let xb = match sym[b] {
                        Sym::XmmSlot(s) => s,
                        Sym::IntConst(ci) => intern_const((ci as f64).to_bits(), &mut consts)?,
                        _ => return None,
                    };
                    let xdst = alloc_xmm(ins.dst, pc, &sym)?;
                    let op = match ins.op {
                        Op::Add => TaF64Op::Add {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Sub => TaF64Op::Sub {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Mul => TaF64Op::Mul {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        Op::Div => TaF64Op::Div {
                            dst: xdst,
                            a: xa,
                            b: xb,
                        },
                        _ => unreachable!(),
                    };
                    ops.push(op);
                    sym[d] = Sym::XmmSlot(xdst);
                    has_arith = true;
                }
                _ => return None,
            }
            if ops.len() > 32 {
                return None;
            }
        }

        if !has_ta_io || !has_arith || ta_srcs.is_empty() || ops.is_empty() {
            return None;
        }

        Some(FastTaF64Loop {
            hdr_pc: hdr,
            exit_pc,
            i_reg,
            bound,
            acc_reg,
            ta_srcs,
            consts,
            ops,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_self_int_kernel(
        chunk: &Chunk,
        frame_regs: usize,
        has_handlers: bool,
        has_captured_locals: bool,
        uses_this: bool,
        has_loops: bool,
        is_jump_target: &[bool],
        dead_undef_pc: &[bool],
        may_read_undef: &[bool],
    ) -> Option<SelfIntKernelPlan> {
        if chunk.is_class_ctor
            || has_handlers
            || has_captured_locals
            || uses_this
            || has_loops
            || chunk.param_count == 0
            || chunk.param_count > 3
            || frame_regs == 0
            || frame_regs > 32
            || chunk.code.len() > 128
        {
            return None;
        }
        let param_cnt = chunk.param_count as usize;
        if (param_cnt..frame_regs).any(|r| may_read_undef.get(r).copied().unwrap_or(false)) {
            return None;
        }

        let mut self_ref: Option<SelfCallRef> = None;
        let mut self_call_count = 0usize;
        let mut reg_holds_self = vec![false; frame_regs];

        let check_not_self = |reg_holds_self: &[bool], r: u16| -> bool {
            let i = r as usize;
            i < reg_holds_self.len() && !reg_holds_self[i]
        };

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                reg_holds_self.fill(false);
            }
            if let Some(target) = jump_target(ins) {
                if target <= pc || target >= chunk.code.len() {
                    return None;
                }
            }
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::LoadUndefined => {
                    if !dead_undef_pc[pc] {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::Move | Op::AddIntImm | Op::Neg => {
                    if !check_not_self(&reg_holds_self, ins.a) || (ins.dst as usize) >= frame_regs {
                        return None;
                    }
                    reg_holds_self[ins.dst as usize] = false;
                }
                Op::Inc | Op::Dec => {
                    if !check_not_self(&reg_holds_self, ins.dst) {
                        return None;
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
                    if !check_not_self(&reg_holds_self, ins.a)
                        || !check_not_self(&reg_holds_self, ins.b)
                        || (ins.dst as usize) >= frame_regs
                    {
                        return None;
                    }
                    reg_holds_self[ins.dst as usize] = false;
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    if !check_not_self(&reg_holds_self, ins.dst)
                        || !check_not_self(&reg_holds_self, ins.a)
                    {
                        return None;
                    }
                }
                Op::Jump | Op::ReturnUndefined => {}
                Op::Return => {
                    if !check_not_self(&reg_holds_self, ins.a) {
                        return None;
                    }
                }
                Op::GetGlobal => {
                    let atom = ins.get_u32();
                    let name_atom = chunk.name?.0;
                    if atom != name_atom {
                        return None;
                    }
                    let r = SelfCallRef::Global(atom);
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::GetUpvalue => {
                    let r = SelfCallRef::Upvalue(ins.a);
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::LoadSuperCtor if ins.flags == 2 => {
                    let r = SelfCallRef::SelfClosure;
                    if self_ref.is_some_and(|prev| prev != r) {
                        return None;
                    }
                    self_ref = Some(r);
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = true;
                }
                Op::LoadSuperCtor if ins.flags == 5 => {
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                }
                Op::Call => {
                    if (ins.flags as usize) != param_cnt {
                        return None;
                    }
                    let fn_r = ins.a as usize;
                    if fn_r >= frame_regs || !reg_holds_self[fn_r] {
                        return None;
                    }
                    for k in 0..param_cnt {
                        if !check_not_self(&reg_holds_self, ins.b.wrapping_add(k as u16)) {
                            return None;
                        }
                    }
                    let d = ins.dst as usize;
                    if d >= frame_regs {
                        return None;
                    }
                    reg_holds_self[d] = false;
                    self_call_count += 1;
                }
                _ => return None,
            }
        }

        let self_ref = self_ref?;
        if self_call_count == 0 {
            return None;
        }

        // Detect peelable 1-arg leaf base case (`if (n <= K) return n;` or `if (n <= K) return C;`)
        // so leaf calls run in 3-4 raw instructions with ZERO stack frame, ZERO call/ret, and
        // ZERO interrupt/depth memory traffic!
        let mut leaf_base: Option<SelfLeafBase> = None;
        if chunk.param_count == 1 && chunk.code.len() >= 4 {
            let mut p = 0usize;
            while p < chunk.code.len()
                && !is_jump_target[p]
                && (chunk.code[p].op == Op::LoadUndefined
                    || (chunk.code[p].op == Op::LoadSuperCtor && chunk.code[p].flags == 5))
            {
                p += 1;
            }
            if p + 2 < chunk.code.len()
                && !is_jump_target[p]
                && chunk.code[p].op == Op::LoadInt
                && chunk.code[p].dst != 0
            {
                let rk = chunk.code[p].dst;
                let k = chunk.code[p].get_i32();
                let cmp_pc = p + 1;
                if !is_jump_target[cmp_pc] {
                    let cins = chunk.code[cmp_pc];
                    let true_cc_opt = match cins.op {
                        Op::LtJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::L),
                        Op::LteJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Le),
                        Op::GtJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::G),
                        Op::GteJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Ge),
                        Op::StrictEqJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::E),
                        Op::StrictNeqJumpFalse if cins.dst == 0 && cins.a == rk => Some(Cc::Ne),
                        Op::LtJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::G),
                        Op::LteJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Ge),
                        Op::GtJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::L),
                        Op::GteJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Le),
                        Op::StrictEqJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::E),
                        Op::StrictNeqJumpFalse if cins.a == 0 && cins.dst == rk => Some(Cc::Ne),
                        _ => None,
                    };
                    if let Some(true_cc) = true_cc_opt {
                        let rec_pc = cins.b as usize;
                        // Ensure NO jump other than `cmp_pc` enters `0..=rec_pc`, and `rk` isn't
                        // depended on as a preserved register at `rec_pc`!
                        let mut clean_entry = rec_pc > cmp_pc + 1
                            && rec_pc < chunk.code.len()
                            && !(0..rec_pc).any(|q| is_jump_target[q]);
                        if clean_entry {
                            for (jpc, &jins) in chunk.code.iter().enumerate() {
                                if jpc != cmp_pc {
                                    if let Some(tgt) = jump_target(jins) {
                                        if tgt <= rec_pc {
                                            clean_entry = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if clean_entry {
                            let bstart = cmp_pc + 1;
                            let blen = rec_pc - bstart;
                            if blen == 1 && chunk.code[bstart].op == Op::Return {
                                let ret_r = chunk.code[bstart].a;
                                if ret_r == 0 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: true,
                                        ret_const: 0,
                                        rec_pc,
                                    });
                                } else if ret_r == rk {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: false,
                                        ret_const: k,
                                        rec_pc,
                                    });
                                }
                            } else if blen == 2 && chunk.code[bstart + 1].op == Op::Return {
                                let i0 = chunk.code[bstart];
                                let r1 = chunk.code[bstart + 1].a;
                                if i0.op == Op::LoadInt && i0.dst == r1 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: false,
                                        ret_const: i0.get_i32(),
                                        rec_pc,
                                    });
                                } else if i0.op == Op::Move && i0.a == 0 && i0.dst == r1 {
                                    leaf_base = Some(SelfLeafBase {
                                        true_cc,
                                        imm: k,
                                        ret_param0: true,
                                        ret_const: 0,
                                        rec_pc,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // Detect associative 2-call additive recurrence after `leaf_base`:
        //   if (n <cc> imm) return base;
        //   return self(n + o1) + self(n + o2);
        // Rewrites into an exact overflow/depth/interrupt-checked register tail-loop!
        let mut tail_add: Option<SelfTailAdd> = None;
        if let Some(lb) = leaf_base {
            let rec_end = chunk.code.len();
            if !(lb.rec_pc + 1..rec_end).any(|q| is_jump_target[q]) {
                #[derive(Clone, Copy, PartialEq, Eq)]
                enum SymVal {
                    Unknown,
                    Param0Off(i32),
                    Const(i32),
                    SelfFn,
                    Call1,
                    Call2,
                    SumCalls,
                }
                let mut sym = vec![SymVal::Unknown; frame_regs];
                sym[0] = SymVal::Param0Off(0);
                let mut d1_opt: Option<i32> = None;
                let mut d2_opt: Option<i32> = None;
                for &ins in &chunk.code[lb.rec_pc..rec_end] {
                    match ins.op {
                        Op::LoadInt => sym[ins.dst as usize] = SymVal::Const(ins.get_i32()),
                        Op::LoadUndefined => sym[ins.dst as usize] = SymVal::Unknown,
                        Op::LoadSuperCtor if ins.flags == 5 => {
                            sym[ins.dst as usize] = SymVal::Unknown
                        }
                        Op::GetGlobal | Op::GetUpvalue => sym[ins.dst as usize] = SymVal::SelfFn,
                        Op::LoadSuperCtor if ins.flags == 2 => {
                            sym[ins.dst as usize] = SymVal::SelfFn
                        }
                        Op::Move => sym[ins.dst as usize] = sym[ins.a as usize],
                        Op::AddIntImm => {
                            let imm = ins.b as i16 as i32;
                            sym[ins.dst as usize] = match sym[ins.a as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_add(imm)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Inc => {
                            sym[ins.dst as usize] = match sym[ins.dst as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_add(1)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Dec => {
                            sym[ins.dst as usize] = match sym[ins.dst as usize] {
                                SymVal::Param0Off(o) => o
                                    .checked_sub(1)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => SymVal::Unknown,
                            };
                        }
                        Op::Add => {
                            sym[ins.dst as usize] = match (sym[ins.a as usize], sym[ins.b as usize])
                            {
                                (SymVal::Param0Off(o), SymVal::Const(k))
                                | (SymVal::Const(k), SymVal::Param0Off(o)) => o
                                    .checked_add(k)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                (SymVal::Call1, SymVal::Call2) | (SymVal::Call2, SymVal::Call1) => {
                                    SymVal::SumCalls
                                }
                                _ => break,
                            };
                        }
                        Op::Sub => {
                            sym[ins.dst as usize] = match (sym[ins.a as usize], sym[ins.b as usize])
                            {
                                (SymVal::Param0Off(o), SymVal::Const(k)) => o
                                    .checked_sub(k)
                                    .map_or(SymVal::Unknown, SymVal::Param0Off),
                                _ => break,
                            };
                        }
                        Op::Call => {
                            if sym[ins.a as usize] != SymVal::SelfFn {
                                break;
                            }
                            let SymVal::Param0Off(off) = sym[ins.b as usize] else {
                                break;
                            };
                            if off == 0 {
                                break;
                            }
                            if d1_opt.is_none() {
                                d1_opt = Some(off);
                                sym[ins.dst as usize] = SymVal::Call1;
                            } else if d2_opt.is_none() {
                                d2_opt = Some(off);
                                sym[ins.dst as usize] = SymVal::Call2;
                            } else {
                                break;
                            }
                        }
                        Op::Return => {
                            if sym[ins.a as usize] == SymVal::SumCalls {
                                if let (Some(o1), Some(o2)) = (d1_opt, d2_opt) {
                                    if matches!(lb.true_cc, Cc::L | Cc::Le) && o1 < 0 && o2 < 0 {
                                        // Use larger magnitude step for the recursive call and
                                        // smaller magnitude step for the tail loop (`fib`: call
                                        // n-2, loop n-1 -> cuts recursive calls by 2.62× and
                                        // matches exact max call depth!).
                                        tail_add = Some(SelfTailAdd {
                                            step_call: o1.min(o2),
                                            step_loop: o1.max(o2),
                                        });
                                    } else if matches!(lb.true_cc, Cc::G | Cc::Ge)
                                        && o1 > 0
                                        && o2 > 0
                                    {
                                        tail_add = Some(SelfTailAdd {
                                            step_call: o1.max(o2),
                                            step_loop: o1.min(o2),
                                        });
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }
        }

        Some(SelfIntKernelPlan {
            self_ref,
            param_count: chunk.param_count as u8,
            frame_regs,
            leaf_base,
            tail_add,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_fast_ta_bit_loop(
        chunk: &Chunk,
        hdr: usize,
        back: usize,
        n_regs: usize,
        is_jump_target: &[bool],
        skip_pc: &[bool],
        captured_locals: &[bool],
        pin_map: &[Option<(Reg, PinRepr)>],
    ) -> Option<FastTaBitLoop> {
        let code_len = chunk.code.len();
        if back < hdr + 3 || back >= code_len || n_regs > 64 {
            return None;
        }
        // Single-entry straight-line body: no internal jump targets or external jumps into hdr+1..=back
        if (hdr + 1..=back).any(|k| is_jump_target[k]) {
            return None;
        }
        for (jpc, &jins) in chunk.code.iter().enumerate() {
            if let Some(tgt) = jump_target(jins) {
                if tgt > hdr && tgt <= back {
                    return None;
                }
                if tgt == hdr && (jpc < hdr || jpc > back) {
                    return None;
                }
            }
        }

        let h0 = chunk.code[hdr];
        let h_inc = chunk.code[back - 1];
        let h_jmp = chunk.code[back];
        if h0.op != Op::LtJumpFalse || h_inc.op != Op::Inc || h_jmp.op != Op::Jump {
            return None;
        }
        let exit_pc = h0.b as usize;
        if exit_pc <= back || exit_pc >= code_len || (h_jmp.get_u32() as usize) != hdr {
            return None;
        }
        let i_reg = h0.dst;
        let bound_reg = h0.a;
        if i_reg == bound_reg
            || h_inc.dst != i_reg
            || (i_reg as usize) >= n_regs
            || (bound_reg as usize) >= n_regs
            || captured_locals[i_reg as usize]
            || captured_locals[bound_reg as usize]
        {
            return None;
        }

        let body_start = hdr + 1;
        let body_end = back - 1;
        if body_end <= body_start {
            return None;
        }

        // Pass A: validate ops, identify TA sources, candidate `acc_reg` (read-before-write & written),
        // and verify `i_reg` / `bound_reg` are never overwritten in `body`.
        let mut written_before = vec![false; n_regs];
        let mut read_before_write = vec![false; n_regs];
        let mut written_any = vec![false; n_regs];
        let mut ta_reg_used = vec![false; n_regs];
        let mut global_def: Vec<Option<u32>> = vec![None; n_regs];
        let mut get_elem_cnt = 0usize;

        for pc in body_start..body_end {
            if skip_pc[pc] {
                return None;
            }
            let ins = chunk.code[pc];
            let mark_read = |r: u16,
                             wb: &[bool],
                             rbw: &mut [bool],
                             gdef: &[Option<u32>]|
             -> bool {
                let ri = r as usize;
                if ri >= n_regs || captured_locals[ri] || gdef[ri].is_some() {
                    return false;
                }
                if !wb[ri] {
                    rbw[ri] = true;
                }
                true
            };
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                Op::GetGlobal => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = Some(ins.get_u32());
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs
                        || a >= n_regs
                        || ins.dst == i_reg
                        || ins.dst == bound_reg
                        || captured_locals[d]
                        || captured_locals[a]
                    {
                        return None;
                    }
                    if global_def[a].is_some() {
                        global_def[d] = global_def[a];
                    } else {
                        if !written_before[a] {
                            read_before_write[a] = true;
                        }
                        global_def[d] = None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                }
                Op::GetElem => {
                    let obj_r = ins.a as usize;
                    let idx_r = ins.b as usize;
                    let dst_r = ins.dst as usize;
                    if obj_r >= n_regs
                        || idx_r >= n_regs
                        || dst_r >= n_regs
                        || ins.dst == i_reg
                        || ins.dst == bound_reg
                        || captured_locals[obj_r]
                        || captured_locals[idx_r]
                        || captured_locals[dst_r]
                    {
                        return None;
                    }
                    if global_def[obj_r].is_none() {
                        if written_before[obj_r] {
                            return None;
                        }
                        ta_reg_used[obj_r] = true;
                    }
                    if !mark_read(ins.b, &written_before, &mut read_before_write, &global_def) {
                        return None;
                    }
                    written_before[dst_r] = true;
                    written_any[dst_r] = true;
                    global_def[dst_r] = None;
                    get_elem_cnt += 1;
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    if !mark_read(ins.a, &written_before, &mut read_before_write, &global_def)
                        || !mark_read(ins.b, &written_before, &mut read_before_write, &global_def)
                    {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                Op::BitNot => {
                    if !mark_read(ins.a, &written_before, &mut read_before_write, &global_def) {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == i_reg || ins.dst == bound_reg || captured_locals[d]
                    {
                        return None;
                    }
                    written_before[d] = true;
                    written_any[d] = true;
                    global_def[d] = None;
                }
                _ => return None,
            }
        }
        if get_elem_cnt == 0 {
            return None;
        }

        // Identify the single loop-carried bitwise accumulator `acc_reg`!
        let mut acc_opt: Option<u16> = None;
        for r in 0..n_regs {
            if r == i_reg as usize || r == bound_reg as usize || ta_reg_used[r] {
                if ta_reg_used[r] && (written_any[r] || read_before_write[r]) {
                    return None;
                }
                continue;
            }
            if read_before_write[r] {
                if !written_any[r] || acc_opt.is_some() {
                    return None;
                }
                acc_opt = Some(r as u16);
            }
        }
        let acc_reg = acc_opt?;
        // Note: `bound_reg` must not be read inside body as bitwise operand (only at `hdr`)
        if read_before_write[bound_reg as usize] {
            return None;
        }

        // Pass B: Exact 64-bit backward liveness at `exit_pc` to prove NO temp register written
        // in `body` (other than `acc_reg` & `i_reg`) escapes alive past `exit_pc`!
        let mut temp_written_mask = 0u64;
        for r in 0..n_regs {
            if written_any[r] && r != acc_reg as usize && r != i_reg as usize {
                temp_written_mask |= 1u64 << r;
            }
        }
        if temp_written_mask != 0 {
            let mut live_in = vec![0u64; code_len];
            let mut use_m = vec![0u64; code_len];
            let mut def_m = vec![0u64; code_len];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                let mut rc = [0u32; 64];
                count_instr_reads(ins, &mut rc[..n_regs]);
                let mut um = 0u64;
                for (r, &c) in rc[..n_regs].iter().enumerate() {
                    if c > 0 {
                        um |= 1u64 << r;
                    }
                }
                use_m[pc] = um;
                let def_r = match ins.op {
                    Op::Move
                    | Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::LoadConst
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::GetProp
                    | Op::GetElem
                    | Op::GetLength
                    | Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::Mod
                    | Op::AddIntImm
                    | Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::Neg
                    | Op::Not
                    | Op::BitNot
                    | Op::Eq
                    | Op::Neq
                    | Op::StrictEq
                    | Op::StrictNeq
                    | Op::Lt
                    | Op::Lte
                    | Op::Gt
                    | Op::Gte
                    | Op::Call
                    | Op::NewObject
                    | Op::NewArray
                    | Op::NewObjectLiteral => Some(ins.dst),
                    _ => None,
                };
                if let Some(d) = def_r {
                    if (d as usize) < n_regs {
                        def_m[pc] = 1u64 << d;
                    }
                }
            }
            for _ in 0..32 {
                let mut changed = false;
                for pc in (0..code_len).rev() {
                    let ins = chunk.code[pc];
                    let mut out = 0u64;
                    if let Some(tgt) = jump_target(ins) {
                        if tgt < code_len {
                            out |= live_in[tgt];
                        }
                    }
                    let falls = !matches!(
                        ins.op,
                        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw
                    );
                    if falls && pc + 1 < code_len {
                        out |= live_in[pc + 1];
                    }
                    let new_in = (out & !def_m[pc]) | use_m[pc];
                    if new_in != live_in[pc] {
                        live_in[pc] = new_in;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if (live_in[exit_pc] & temp_written_mask) != 0 {
                return None;
            }
        }

        // Pass C: Compute last-use PC inside `body` for each virtual register, then compile `body`
        // into linear `TaBitOp` using 3 scratch slots `{0: Rax, 1: Rsi, 2: Rdi}`, `3: Rdx(acc)`, `4: R8(i)`.
        // For each write pc, compute the next write pc (or body_end) so we know exact live range of each def.
        let mut last_use_for_def = vec![0usize; body_end];
        for pc in body_start..body_end {
            let ins = chunk.code[pc];
            let def_r = match ins.op {
                Op::LoadInt
                | Op::GetGlobal
                | Op::Move
                | Op::GetElem
                | Op::BitAnd
                | Op::BitOr
                | Op::BitXor
                | Op::Shl
                | Op::Shr
                | Op::Ushr
                | Op::BitNot => ins.dst,
                _ => continue,
            };
            if def_r == acc_reg {
                continue;
            }
            let mut lu = pc;
            for q in (pc + 1)..body_end {
                let qins = chunk.code[q];
                let reads = match qins.op {
                    Op::Move | Op::BitNot => qins.a == def_r,
                    Op::GetElem | Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr
                    | Op::Ushr => qins.a == def_r || qins.b == def_r,
                    _ => false,
                };
                if reads {
                    lu = q;
                }
                let overwrites = matches!(
                    qins.op,
                    Op::LoadInt
                        | Op::GetGlobal
                        | Op::Move
                        | Op::GetElem
                        | Op::BitAnd
                        | Op::BitOr
                        | Op::BitXor
                        | Op::Shl
                        | Op::Shr
                        | Op::Ushr
                        | Op::BitNot
                ) && qins.dst == def_r;
                if overwrites {
                    break;
                }
            }
            last_use_for_def[pc] = lu;
        }

        #[derive(Clone, Copy)]
        enum VLoc {
            None,
            Hw(u8),
            Const(i32),
            TaSrc(TaBitSrc),
        }

        let mut vloc = vec![VLoc::None; n_regs];
        let mut vmask: Vec<Option<u32>> = vec![None; n_regs];
        vloc[acc_reg as usize] = VLoc::Hw(3);
        vloc[i_reg as usize] = VLoc::Hw(4);
        for r in 0..n_regs {
            if ta_reg_used[r] {
                vloc[r] = VLoc::TaSrc(TaBitSrc::Reg(r as u16));
            }
        }

        // Scratch slot occupancy: None = free, Some(dead_at) = busy until `pc > dead_at`
        let mut slot_dead: [Option<usize>; 3] = [None; 3];
        let mut ta_srcs: Vec<TaBitSrcInfo> = Vec::new();
        let mut ops: Vec<TaBitOp> = Vec::with_capacity(body_end - body_start);
        let mut acc_is_unsigned = false;

        let alloc_slot = |dst_r: u16,
                          dst_dead: usize,
                          pc: usize,
                          prefer: Option<u8>,
                          slot_dead: &mut [Option<usize>; 3]|
         -> Option<u8> {
            if dst_r == acc_reg {
                return Some(3);
            }
            if let Some(p) = prefer {
                if p < 3 && slot_dead[p as usize].is_none_or(|d| d <= pc) {
                    slot_dead[p as usize] = Some(dst_dead);
                    return Some(p);
                }
            }
            for s in 0..3u8 {
                if slot_dead[s as usize].is_none_or(|d| d <= pc) {
                    slot_dead[s as usize] = Some(dst_dead);
                    return Some(s);
                }
            }
            None
        };

        let free_dead = |pc: usize, slot_dead: &mut [Option<usize>; 3]| {
            for s in slot_dead.iter_mut() {
                if s.is_some_and(|d| d <= pc) {
                    *s = None;
                }
            }
        };

        for pc in body_start..body_end {
            let ins = chunk.code[pc];
            let dst_r = ins.dst;
            let dst_dead = last_use_for_def[pc];
            match ins.op {
                Op::LoadInt => {
                    let k = ins.get_i32();
                    if dst_r == acc_reg {
                        ops.push(TaBitOp::MovRI { dst: 3, imm: k });
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Const(k);
                        vmask[dst_r as usize] = (k >= 0).then_some(k as u32);
                    }
                }
                Op::GetGlobal => {
                    if dst_r == acc_reg {
                        return None;
                    }
                    vloc[dst_r as usize] = VLoc::TaSrc(TaBitSrc::Global(ins.get_u32()));
                    vmask[dst_r as usize] = None;
                }
                Op::Move => match vloc[ins.a as usize] {
                    VLoc::Const(k) => {
                        if dst_r == acc_reg {
                            ops.push(TaBitOp::MovRI { dst: 3, imm: k });
                            acc_is_unsigned = false;
                        } else {
                            vloc[dst_r as usize] = VLoc::Const(k);
                            vmask[dst_r as usize] = (k >= 0).then_some(k as u32);
                        }
                    }
                    VLoc::TaSrc(src) => {
                        if dst_r == acc_reg {
                            return None;
                        }
                        vloc[dst_r as usize] = VLoc::TaSrc(src);
                        vmask[dst_r as usize] = None;
                    }
                    VLoc::Hw(a_hw) => {
                        let prefer = (a_hw < 3 && slot_dead[a_hw as usize] == Some(pc))
                            .then_some(a_hw);
                        let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                        if d_hw != a_hw {
                            ops.push(TaBitOp::MovRR { dst: d_hw, a: a_hw });
                        }
                        if dst_r == acc_reg {
                            acc_is_unsigned = false;
                        } else {
                            vloc[dst_r as usize] = VLoc::Hw(d_hw);
                            vmask[dst_r as usize] = vmask[ins.a as usize];
                        }
                    }
                    VLoc::None => return None,
                },
                Op::GetElem => {
                    let VLoc::TaSrc(src) = vloc[ins.a as usize] else {
                        return None;
                    };
                    let (idx_hw, need_bound, mask_opt) = if ins.b == i_reg {
                        (4u8, true, None)
                    } else {
                        let VLoc::Hw(ihw) = vloc[ins.b as usize] else {
                            return None;
                        };
                        let m = vmask[ins.b as usize]?;
                        (ihw, false, Some(m))
                    };
                    let src_idx = if let Some(pos) = ta_srcs.iter().position(|t| t.src == src) {
                        if need_bound {
                            ta_srcs[pos].need_bound_check = true;
                        }
                        if let Some(m) = mask_opt {
                            ta_srcs[pos].max_mask =
                                Some(ta_srcs[pos].max_mask.map_or(m, |prev| prev.max(m)));
                        }
                        pos as u8
                    } else if ta_srcs.len() < 2 {
                        let pos = ta_srcs.len() as u8;
                        ta_srcs.push(TaBitSrcInfo {
                            src,
                            need_bound_check: need_bound,
                            max_mask: mask_opt,
                        });
                        pos
                    } else {
                        return None;
                    };
                    let prefer = (idx_hw < 3 && slot_dead[idx_hw as usize] == Some(pc))
                        .then_some(idx_hw);
                    let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                    ops.push(TaBitOp::LoadElem {
                        dst: d_hw,
                        src_idx,
                        idx: idx_hw,
                    });
                    if dst_r == acc_reg {
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = None;
                    }
                }
                Op::BitNot => {
                    let VLoc::Hw(a_hw) = vloc[ins.a as usize] else {
                        return None;
                    };
                    let prefer =
                        (a_hw < 3 && slot_dead[a_hw as usize] == Some(pc)).then_some(a_hw);
                    let d_hw = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                    ops.push(TaBitOp::BitNot { dst: d_hw, a: a_hw });
                    if dst_r == acc_reg {
                        acc_is_unsigned = false;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = None;
                    }
                }
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                    let la = vloc[ins.a as usize];
                    let lb = vloc[ins.b as usize];
                    let (op_emit, res_mask) = match (la, lb) {
                        (VLoc::Hw(ah), VLoc::Hw(bh)) => {
                            let prefer = if ah < 3 && slot_dead[ah as usize] == Some(pc) {
                                Some(ah)
                            } else if bh < 3 && slot_dead[bh as usize] == Some(pc) {
                                Some(bh)
                            } else {
                                None
                            };
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRR { dst: dh, a: ah, b: bh },
                                Op::BitAnd => TaBitOp::BitAndRR { dst: dh, a: ah, b: bh },
                                Op::BitOr => TaBitOp::BitOrRR { dst: dh, a: ah, b: bh },
                                Op::Shl => TaBitOp::ShlRR { dst: dh, a: ah, b: bh },
                                Op::Shr => TaBitOp::ShrRR { dst: dh, a: ah, b: bh },
                                Op::Ushr => TaBitOp::UshrRR { dst: dh, a: ah, b: bh },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd {
                                match (vmask[ins.a as usize], vmask[ins.b as usize]) {
                                    (Some(ma), Some(mb)) => Some(ma.min(mb)),
                                    (Some(m), None) | (None, Some(m)) => Some(m),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            (op, m)
                        }
                        (VLoc::Hw(ah), VLoc::Const(k)) => {
                            let prefer = (ah < 3 && slot_dead[ah as usize] == Some(pc))
                                .then_some(ah);
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let sh = (k & 31) as u8;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRI { dst: dh, a: ah, imm: k },
                                Op::BitAnd => TaBitOp::BitAndRI { dst: dh, a: ah, imm: k },
                                Op::BitOr => TaBitOp::BitOrRI { dst: dh, a: ah, imm: k },
                                Op::Shl => TaBitOp::ShlRI { dst: dh, a: ah, imm: sh },
                                Op::Shr => TaBitOp::ShrRI { dst: dh, a: ah, imm: sh },
                                Op::Ushr => TaBitOp::UshrRI { dst: dh, a: ah, imm: sh },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd && k >= 0 {
                                Some(k as u32)
                            } else if ins.op == Op::Ushr && sh >= 1 {
                                Some(u32::MAX >> sh)
                            } else {
                                None
                            };
                            (op, m)
                        }
                        (VLoc::Const(k), VLoc::Hw(bh))
                            if matches!(ins.op, Op::BitAnd | Op::BitOr | Op::BitXor) =>
                        {
                            let prefer = (bh < 3 && slot_dead[bh as usize] == Some(pc))
                                .then_some(bh);
                            let dh = alloc_slot(dst_r, dst_dead, pc, prefer, &mut slot_dead)?;
                            let op = match ins.op {
                                Op::BitXor => TaBitOp::BitXorRI { dst: dh, a: bh, imm: k },
                                Op::BitAnd => TaBitOp::BitAndRI { dst: dh, a: bh, imm: k },
                                Op::BitOr => TaBitOp::BitOrRI { dst: dh, a: bh, imm: k },
                                _ => unreachable!(),
                            };
                            let m = if ins.op == Op::BitAnd && k >= 0 {
                                Some(k as u32)
                            } else {
                                None
                            };
                            (op, m)
                        }
                        _ => return None,
                    };
                    let d_hw = match op_emit {
                        TaBitOp::BitXorRR { dst, .. }
                        | TaBitOp::BitXorRI { dst, .. }
                        | TaBitOp::BitAndRR { dst, .. }
                        | TaBitOp::BitAndRI { dst, .. }
                        | TaBitOp::BitOrRR { dst, .. }
                        | TaBitOp::BitOrRI { dst, .. }
                        | TaBitOp::ShlRR { dst, .. }
                        | TaBitOp::ShlRI { dst, .. }
                        | TaBitOp::ShrRR { dst, .. }
                        | TaBitOp::ShrRI { dst, .. }
                        | TaBitOp::UshrRR { dst, .. }
                        | TaBitOp::UshrRI { dst, .. } => dst,
                        _ => unreachable!(),
                    };
                    ops.push(op_emit);
                    if dst_r == acc_reg {
                        acc_is_unsigned = ins.op == Op::Ushr;
                    } else {
                        vloc[dst_r as usize] = VLoc::Hw(d_hw);
                        vmask[dst_r as usize] = res_mask;
                    }
                }
                _ => return None,
            }
            free_dead(pc, &mut slot_dead);
        }

        if ta_srcs.is_empty() || ops.is_empty() {
            return None;
        }
        // Don't write unsigned Ushr result into a pinned `UnboxedI32` signed slot
        if acc_is_unsigned
            && matches!(
                pin_map.get(acc_reg as usize).copied().flatten(),
                Some((_, PinRepr::UnboxedI32))
            )
        {
            return None;
        }

        Some(FastTaBitLoop {
            hdr_pc: hdr,
            exit_pc,
            i_reg,
            bound_reg,
            acc_reg,
            acc_is_unsigned,
            ta_srcs,
            ops,
        })
    }

    // ========================================================================
    // Pass 2: Single-Pass Direct x86-64 Machine Code Emitter
    // ========================================================================

    #[inline(always)]
    const fn align_up(v: usize, align: usize) -> usize {
        (v + (align - 1)) & !(align - 1)
    }

    /// Returns the smallest `n >= min_bytes` with `n % 16 == 8` so that after pushing 6
    /// callee-saved registers (`Rsp % 16 == 8`) and subtracting `n`, `Rsp % 16 == 0`!
    #[inline(always)]
    const fn align_frame_8mod16(min_bytes: usize) -> usize {
        let a = (min_bytes + 7) & !15;
        if a + 8 >= min_bytes {
            a + 8
        } else {
            a + 24
        }
    }

    #[inline(always)]
    const fn invert_cc(cc: Cc) -> Cc {
        match cc {
            Cc::O => Cc::No,
            Cc::No => Cc::O,
            Cc::B => Cc::Ae,
            Cc::Ae => Cc::B,
            Cc::E => Cc::Ne,
            Cc::Ne => Cc::E,
            Cc::Be => Cc::A,
            Cc::A => Cc::Be,
            Cc::S => Cc::Ns,
            Cc::Ns => Cc::S,
            Cc::L => Cc::Ge,
            Cc::Ge => Cc::L,
            Cc::Le => Cc::G,
            Cc::G => Cc::Le,
        }
    }

    struct InlineFrameState<'a> {
        callee_chunk_idx: usize,
        callee_chunk: &'a Chunk,
        reg_base: u16,
        this_off: i32,
        this_ptr_off: i32,
        known_this_shape: Option<u32>,
        /// `true` once any instruction in this branch with a cold JS-invoking slow path was emitted.
        this_ptr_maybe_invalidated: bool,
        /// `true` iff this branch's entry guard already validated `vm.proto_epoch == expected_proto_epoch`.
        proto_epoch_checked: bool,
        expected_proto_epoch: u64,
        /// Bitmask of callee-local registers (`0..64`) currently proven to hold `this`.
        this_regs_mask: u64,
        pc_labels: Vec<Label>,
        ret_lbl: Label,
        is_jump_target: Vec<bool>,
        float_known_pc: Vec<u8>,
        rhs_const_i32: Vec<Option<i32>>,
        call_arg_f64_mask: Vec<u8>,
    }

    struct CalleeLocalHints {
        is_jump_target: Vec<bool>,
        float_known_pc: Vec<u8>,
        rhs_const_i32: Vec<Option<i32>>,
        call_arg_f64_mask: Vec<u8>,
        init_undef_locals: Vec<u16>,
        returns_float: bool,
    }

    /// Lightweight `O(N)` (`< 0.5 µs`) per-callee local hints for an inlined `<= 56`-op chunk:
    /// propagates caller's known-float arguments (`arg_f64_mask`), tracks intra-block `i32`
    /// constants, and identifies any non-param locals that could be read before being written!
    fn analyze_callee_local_hints(chunk: &Chunk, arg_f64_mask: u8) -> CalleeLocalHints {
        let code_len = chunk.code.len();
        let n_regs = (chunk.max_regs as usize).max(chunk.param_count as usize).max(1);
        let is_jump_target = bb_cse::compute_jump_targets(chunk);
        let mut float_known_pc = vec![0u8; code_len];
        let mut call_arg_f64_mask = vec![0u8; code_len];
        let mut rhs_const_i32: Vec<Option<i32>> = vec![None; code_len];

        let mut reg_f64 = vec![false; n_regs];
        for k in 0..(chunk.param_count as usize).min(8) {
            if (arg_f64_mask & (1u8 << k)) != 0 && k < n_regs {
                reg_f64[k] = true;
            }
        }
        // Forward-only intersection join for `reg_f64` across acyclic ternary merges
        // (e.g. `this.tier === 2 ? 0.9 : 1.0` keeps `r2 = Float` across merge PC!).
        let mut join_f64: Vec<Option<Vec<bool>>> = vec![None; code_len];
        let mut prev_fell_through = true;
        let mut cur_const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut entry_def = vec![false; n_regs];
        let mut entry_read_before_def = vec![false; n_regs];
        let mut def_in_block = vec![false; n_regs];
        let mut may_read_undef = vec![false; n_regs];
        for r in 0..(chunk.param_count as usize).min(n_regs) {
            entry_def[r] = true;
            def_in_block[r] = true;
        }
        let mut in_entry = true;
        let mut read_probe = vec![0u32; n_regs];

        for (pc, &ins) in chunk.code.iter().enumerate() {
            if is_jump_target[pc] {
                in_entry = false;
                if let Some(jstate) = join_f64[pc].take() {
                    if prev_fell_through {
                        for r in 0..n_regs {
                            reg_f64[r] = reg_f64[r] && jstate[r];
                        }
                    } else {
                        reg_f64 = jstate;
                    }
                } else {
                    reg_f64.fill(false);
                }
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }

            // Track reads for `init_undef_locals`
            read_probe.fill(0);
            count_instr_reads(ins, &mut read_probe);
            for (r, &cnt) in read_probe.iter().enumerate() {
                if cnt > 0 {
                    if in_entry && !entry_def[r] {
                        entry_read_before_def[r] = true;
                    }
                    if !def_in_block[r] && !entry_def[r] {
                        may_read_undef[r] = true;
                    }
                }
            }

            // Record `rhs_const_i32` for bitwise, Mod, & strict-eq-jump-false ops
            match ins.op {
                Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::Mod => {
                    if (ins.b as usize) < n_regs {
                        rhs_const_i32[pc] = cur_const_i32[ins.b as usize];
                    }
                }
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    if (ins.a as usize) < n_regs {
                        rhs_const_i32[pc] = cur_const_i32[ins.a as usize];
                    }
                }
                _ => {}
            }

            // Record call arg float mask
            if matches!(ins.op, Op::Call | Op::CallThis) {
                let first_arg = if ins.op == Op::CallThis {
                    ins.b.wrapping_add(1)
                } else {
                    ins.b
                };
                let mut mask = 0u8;
                for k in 0..(ins.flags as usize).min(8) {
                    let r = first_arg.wrapping_add(k as u16) as usize;
                    if r < n_regs && reg_f64[r] {
                        mask |= 1u8 << k;
                    }
                }
                call_arg_f64_mask[pc] = mask;
            }

            // Propagate `reg_f64` & `cur_const_i32`
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        cur_const_i32[d] = Some(ins.get_i32());
                        reg_f64[d] = false;
                    }
                }
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        cur_const_i32[d] = None;
                        reg_f64[d] = matches!(
                            chunk.consts.get(ins.get_u32() as usize),
                            Some(Constant::Float(_))
                        );
                    }
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d < n_regs {
                        cur_const_i32[d] = if a < n_regs { cur_const_i32[a] } else { None };
                        reg_f64[d] = a < n_regs && reg_f64[a];
                    }
                }
                Op::Add | Op::Sub | Op::Mul => {
                    let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                    let fb = (ins.b as usize) < n_regs && reg_f64[ins.b as usize];
                    let mask = (fa as u8) | ((fb as u8) << 1);
                    if mask != 0 {
                        float_known_pc[pc] = mask;
                    }
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = mask != 0;
                        cur_const_i32[d] = None;
                    }
                }
                Op::Div => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = true;
                        cur_const_i32[d] = None;
                    }
                }
                Op::Neg => {
                    let fa = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                    if fa {
                        float_known_pc[pc] = 1;
                    }
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = fa;
                        cur_const_i32[d] = None;
                    }
                }
                _ => {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    for w in [w0, w1].into_iter().flatten() {
                        let wi = w as usize;
                        if wi < n_regs {
                            reg_f64[wi] = false;
                            cur_const_i32[wi] = None;
                        }
                    }
                }
            }

            // Track writes for `init_undef_locals`
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                let wi = w as usize;
                if wi < n_regs {
                    if in_entry && !entry_read_before_def[wi] {
                        entry_def[wi] = true;
                    }
                    def_in_block[wi] = true;
                }
            }

            if let Some(tgt) = jump_target(ins) {
                in_entry = false;
                if tgt > pc && tgt < code_len {
                    match &mut join_f64[tgt] {
                        None => join_f64[tgt] = Some(reg_f64.clone()),
                        Some(prev) => {
                            for r in 0..n_regs {
                                prev[r] = prev[r] && reg_f64[r];
                            }
                        }
                    }
                }
            } else if matches!(ins.op, Op::Return | Op::ReturnUndefined | Op::Throw) {
                in_entry = false;
            }
            prev_fell_through = !matches!(
                ins.op,
                Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw
            );
            if !prev_fell_through {
                cur_const_i32.fill(None);
                def_in_block.fill(false);
            }
        }

        let returns_float = chunk.code.iter().enumerate().any(|(pc, &ins)| {
            ins.op == Op::Return && (ins.a as usize) < n_regs && {
                // Quick check: did the last write to `ins.a` before `pc` produce a known float?
                let mut f = false;
                for q in (0..pc).rev() {
                    let qi = chunk.code[q];
                    if qi.dst == ins.a {
                        f = match qi.op {
                            Op::Add | Op::Sub | Op::Mul | Op::Neg => float_known_pc[q] != 0,
                            Op::Div => true,
                            Op::LoadConst => matches!(
                                chunk.consts.get(qi.get_u32() as usize),
                                Some(Constant::Float(_))
                            ),
                            _ => false,
                        };
                        break;
                    }
                }
                f
            }
        });

        let param_cnt = chunk.param_count as usize;
        let callee_regs = (chunk.max_regs as usize).max(param_cnt);
        let mut init_undef_locals = Vec::new();
        for r in param_cnt..callee_regs {
            if may_read_undef[r] {
                init_undef_locals.push(r as u16);
            }
        }

        CalleeLocalHints {
            is_jump_target,
            float_known_pc,
            rhs_const_i32,
            call_arg_f64_mask,
            init_undef_locals,
            returns_float,
        }
    }

    /// Shift all virtual register operands of `ins` by `+ base` while leaving immediates,
    /// jump targets, constant indices, `PropIc` indices, `obj_site` indices, and flags untouched!
    #[inline]
    fn shift_instr(mut ins: Instr, base: u16) -> Instr {
        if base == 0 {
            return ins;
        }
        match ins.op {
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadConst
            | Op::LoadThis
            | Op::GetGlobal
            | Op::TypeofGlobal
            | Op::NewObject
            | Op::SetGlobal
            | Op::DefineGlobal
            | Op::Inc
            | Op::Dec
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                ins.dst = ins.dst.wrapping_add(base);
            }
            Op::LoadSuperCtor => match ins.flags {
                5 => {
                    ins.dst = ins.dst.wrapping_add(base);
                }
                6 => {}
                9 | 13 | 20 => {
                    ins.dst = ins.dst.wrapping_add(base);
                    ins.a = ins.a.wrapping_add(base);
                }
                _ => {}
            },
            Op::Move
            | Op::AddIntImm
            | Op::Neg
            | Op::ToNumber
            | Op::Not
            | Op::BitNot
            | Op::Typeof
            | Op::GetProp
            | Op::SetProp
            | Op::DefineProp
            | Op::DeleteProp
            | Op::GetLength
            | Op::ForInKeys
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread
            | Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse
            | Op::NewArray
            | Op::ConcatStr => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.a = ins.a.wrapping_add(base);
            }
            Op::NewObjectLiteral => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.b = ins.b.wrapping_add(base);
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Pow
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
            | Op::In
            | Op::Instanceof
            | Op::GetElem
            | Op::SetElem
            | Op::DeleteElem
            | Op::DefineComputedProp
            | Op::Call
            | Op::CallThis
            | Op::Construct => {
                ins.dst = ins.dst.wrapping_add(base);
                ins.a = ins.a.wrapping_add(base);
                ins.b = ins.b.wrapping_add(base);
            }
            Op::Return | Op::RequireObjectCoercible | Op::CloseUpvalues => {
                ins.a = ins.a.wrapping_add(base);
            }
            Op::Jump | Op::ReturnUndefined => {}
            _ => {}
        }
        ins
    }


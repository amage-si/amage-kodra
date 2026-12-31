    /// Closed-upvalue ESM/closure micro-inlining gate: enabled end-to-end with W2-B's
    /// `emit_inlined_call` upvalue emission.
    const ENABLE_CLOSED_UV_INLINE: bool = true;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FastIntArrayStep {
        Const(i32),
        Reg(u16),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FastIntArrayKind {
        /// `flags[m] = const_int` (optionally growing empty/short dense arrays when `step == Const(1)` and `m == 0`).
        StoreConst { val_int: i32 },
        /// `acc += flags[i]` (32-bit signed integer reduction with overflow/non-int bailout).
        SumInt { acc_reg: u16 },
    }

    #[derive(Clone, Copy, Debug)]
    struct FastIntArrayLoop {
        hdr_pc: usize,
        exit_pc: usize,
        arr_reg: u16,
        idx_reg: u16,
        bound_reg: u16,
        /// `true` for `m <= limit` (`LteJumpFalse`), `false` for `m < limit` (`LtJumpFalse`).
        inclusive: bool,
        step: FastIntArrayStep,
        kind: FastIntArrayKind,
    }

    #[derive(Clone, Copy, Debug)]
    struct SplitRecvState {
        recv_reg: u16,
        /// Bitmask of virtual registers `< 64` proven to hold the exact same value as `recv_reg`
        /// (populated from `Op::Move`, e.g. `Move r13, r10; GetProp r12, r13, 'score'; CallThis`).
        recv_aliases_mask: u64,
        known_shape: u32,
        /// Cached `ov_data_ptr` at `[Rsp + split_recv_ptr_off + 8]` valid for `ov_idx <= max_ov_idx`.
        cached_ov_max_idx: Option<u32>,
        /// `true` iff the split header already validated `vm.proto_epoch == snapshot_proto_epoch`.
        proto_epoch_checked: bool,
        /// `true` once any instruction in this arm could invoke arbitrary JS (e.g. cold slow path).
        maybe_invalidated: bool,
    }

    #[derive(Clone, Copy, Debug)]
    enum SelfBindKind {
        Global {
            atom: u32,
        },
        UpvalueProp {
            uv_idx: u16,
            atom: u32,
            ns_hint: Option<(u32, KnownSlotKind)>,
        },
    }

    #[derive(Clone, Copy, Debug)]
    struct HoistedSelfCallSite {
        load_pc: usize,
        prop_pc: Option<usize>,
        call_pc: usize,
        fn_reg: u16,
        uv_reg: u16,
        prop_ic_idx: u16,
    }

    #[derive(Clone, Debug)]
    struct HoistedSelfBinding {
        bind: SelfBindKind,
        sites: Vec<HoistedSelfCallSite>,
    }

    #[derive(Clone, Copy, Debug)]
    enum SelfLeafRet {
        OwnInline(i32),
        Param0,
    }

    #[derive(Clone, Copy, Debug)]
    struct SelfPropLeaf {
        leaf_shape: u32,
        tag_byte_off: i32,
        tag_val: i32,
        ret: SelfLeafRet,
    }

    #[derive(Clone, Debug)]
    struct SplitArmLabels {
        start_pc: usize,
        end_pc: usize,
        labels: Vec<Label>,
        after_lbl: Label,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedMathFloor {
        arith_op: Op,
        a: u16,
        b: u16,
        call_pc: usize,
        fn_reg: u16,
        recv_reg: u16,
        dst: u16,
        tmp_reg: u16,
    }

    #[derive(Clone, Debug)]
    struct IntSwitchPlan {
        disc_reg: u16,
        min_val: i32,
        max_val: i32,
        default_pc: usize,
        targets: Vec<usize>,
        outliers: Vec<(i32, usize)>,
    }

    #[derive(Clone, Debug)]
    struct StrSwitchPlan {
        start_pc: usize,
        disc_reg: u16,
        default_pc: usize,
        const_indices: Vec<u32>,
        targets: Vec<usize>,
    }

    #[derive(Clone, Debug)]
    struct PropSwitchPlan {
        start_pc: usize,
        disc_reg: u16,
        default_pc: usize,
        root_is_global: bool,
        root_uv_idx: u16,
        root_atom: u32,
        mid_atom: u32,
        mid_ic_idx: u16,
        leaf_atoms: Vec<u32>,
        leaf_ic_indices: Vec<u16>,
        targets: Vec<usize>,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedRegExpTest {
        const_ci: u32,
        re_reg: u16,
        fn_reg: u16,
        str_reg: u16,
        ic_idx: u16,
        dst: u16,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedSpreadStrLen {
        arr_reg: u16,
        src_reg: u16,
        dst: u16,
        get_prop_ic: Option<u16>,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedCharCodeAt {
        get_pc: usize,
        str_reg: u16,
        fn_reg: u16,
        arg_reg: u16,
        ic_idx: u16,
        dst: u16,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum FusedMapSetKind {
        Get = 0,
        Has = 1,
        MapSet = 2,
        SetAdd = 3,
    }

    #[derive(Clone, Copy, Debug)]
    struct FusedMapSet {
        get_pc: usize,
        recv_reg: u16,
        fn_reg: u16,
        arg0_reg: u16,
        arg1_reg: u16,
        ic_idx: u16,
        dst: u16,
        kind: FusedMapSetKind,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum VKeysUseKind {
        Length { dst: u16, ic_idx: Option<u16> },
        KeyAt { dst: u16, idx_reg: u16 },
    }

    #[derive(Clone, Debug)]
    struct VirtualObjKeysPlan {
        slot_idx: u8,
        call_pc: usize,
        keys_reg: u16,
        fn_reg: u16,
        base_reg: u16,
        arg_reg: u16,
        expected_fn_oid: u32,
        skip_pcs: Vec<bool>,
        uses_at_pc: Vec<Option<VKeysUseKind>>,
    }

    #[derive(Clone, Copy, Debug)]
    struct VKeysValLoad {
        slot_idx: u8,
        obj_reg: u16,
        k_reg: u16,
        idx_reg: u16,
        dst: u16,
    }

    #[derive(Clone, Copy, Debug)]
    struct FastArrayDestruct {
        src_reg: u16,
        after_pc: usize,
        count: u8,
        dsts: [u16; 4],
    }

    #[derive(Clone, Copy, Debug)]
    struct SroaSlotInfo {
        #[allow(dead_code)]
        alloc_pc: usize,
        site_idx: u16,
        field_count: u8,
        /// First hidden virtual register in `[frame_regs + inline_extra .. total_frame_regs]`.
        scalar_base: u16,
        /// Dedicated hidden frame register holding the lazily materialized object handle
        /// (`Value::EMPTY` until materialized — never aliased to user-writable `obj_reg`!).
        mat_slot: u16,
        obj_reg: u16,
        /// Property key atoms matching `0..field_count` (for SROA passed to an inlined callee).
        keys: [Atom; 4],
    }

    #[derive(Clone, Copy, Debug)]
    struct SroaInlinedCallPlan {
        sroa_idx: u16,
        param_idx: u16,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SroaPcAction {
        None,
        Alloc {
            sroa_idx: u16,
            base_reg: u16,
            field_count: u8,
            obj_reg: u16,
        },
        AliasMove,
        GetField {
            sroa_idx: u16,
            field_slot: u8,
            dst: u16,
        },
        SetField {
            sroa_idx: u16,
            field_slot: u8,
            val_reg: u16,
        },
        ColdMaterializeAndExit {
            sroa_idx: u16,
            is_throw: bool,
        },
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum VMatchUseKind {
        ParseNumber {
            cap_idx: u8,
            num_fn_reg: u16,
            dst: u16,
        },
        CapLength {
            cap_idx: u8,
            dst: u16,
        },
        ReadCapStr {
            cap_idx: u8,
            dst: u16,
        },
        MatchIndex {
            ic_idx: u16,
            dst: u16,
        },
    }

    #[derive(Clone, Debug)]
    struct VirtualMatchPlan {
        exec_pc: usize,
        m_reg: u16,
        fn_reg: u16,
        re_reg: u16,
        str_reg: u16,
        number_ctor_oid: u32,
        skip_pcs: Vec<bool>,
        uses_at_pc: Vec<Option<VMatchUseKind>>,
    }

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
        op: Op,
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
        Min,
        Max,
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
                Self::Min => MATH_TAG_MIN,
                Self::Max => MATH_TAG_MAX,
            }
        }

        #[inline(always)]
        fn orig_oid(self, vm: &Vm) -> u32 {
            match self {
                Self::Floor => vm.orig_math_floor_oid,
                Self::Ceil => vm.orig_math_ceil_oid,
                Self::Trunc => vm.orig_math_trunc_oid,
                Self::Round => vm.orig_math_round_oid,
                Self::Abs => vm.orig_math_abs_oid,
                Self::Sqrt => vm.orig_math_sqrt_oid,
                Self::Imul => vm.orig_math_imul_oid,
                Self::Min => vm.orig_math_min_oid,
                Self::Max => vm.orig_math_max_oid,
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
        uses_new_target: bool,
        is_jump_target: Vec<bool>,
        osr_headers: Vec<usize>,
        /// Compact zero-alloc stack-iterator slot (`0..fast_iter_regs.len()`) per register, or `-1`.
        fast_iter_slot: Vec<i16>,
        /// Register index owning each compact stack-iterator slot `0..fast_iter_regs.len()`.
        fast_iter_regs: Vec<u16>,
        /// CFG reaching-definitions stack-iterator plan (`Array` + `Set` + 1-deep `Generator`).
        stack_iter_plan: StackIterPlan,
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
        /// Per-PC flag: `StrictEq`/`StrictNeq`/`StrictEqJumpFalse`/`StrictNeqJumpFalse` where at
        /// least one operand is a proven `<= STR_INTERN_MAX_LEN` interned string constant -> 1-insn `cmp`!
        strict_eq_interned_str_pc: Vec<bool>,
        /// Peephole-fused `Add tmp, a, b` + (`LoadInt z, 0` +) `BitOr dst, tmp, z` plans.
        fused_add_bitor: Vec<Option<FusedAddBitOr>>,
        /// Peephole-fused `Div`/`Mul` + `Math.floor(tmp)` unboxed SSE4.1 plans.
        fused_math_floor: Vec<Option<FusedMathFloor>>,
        /// Dense integer `switch` jump tables (`>= 5` cases, `span <= 256` + up to 8 outliers).
        int_switches: Vec<Option<IntSwitchPlan>>,
        /// O(1) interned-string `switch` hash jump tables (`>= 4` cases, all `<= 24B`).
        str_switches: Vec<StrSwitchPlan>,
        /// Self-healing O(1) constant-property / enum `switch` tables (`>= 4` cases).
        prop_switches: Vec<PropSwitchPlan>,
        /// Fused non-`/g,/y` `LoadConst(RegExp) + GetProp("test") + CallThis(1)` plans.
        fused_regexp_tests: Vec<Option<FusedRegExpTest>>,
        /// Fused `NewArray(0) + ArraySpread(arr, str) + GetLength`/`GetProp("length")` plans.
        fused_spread_str_len: Vec<Option<FusedSpreadStrLen>>,
        /// Fused `GetProp(str, "charCodeAt") + CallThis(1)` plans (0 `GetProp`, 0 `LoopCallIcCell`!).
        fused_char_code_at: Vec<Option<FusedCharCodeAt>>,
        /// Fused `GetProp(m, "get"|"has"|"set"|"add") + CallThis(1|2)` plans (CSE-preserving!).
        fused_map_set: Vec<Option<FusedMapSet>>,
        /// Zero-alloc `const keys = Object.keys(obj)` stack-cursor plans (up to 2 sites).
        virtual_obj_keys: Vec<VirtualObjKeysPlan>,
        /// Direct slot loads `obj[k]` paired with `k = keys[i]` of a `VirtualObjKeysPlan`.
        vkeys_val_loads: Vec<Option<VKeysValLoad>>,
        /// Loop header PCs where a `VirtualMatch` virtual register is live
        /// (suppresses optional interpreter-bailout GC safepoint on those backedges!).
        no_gc_safepoint_hdrs: Vec<usize>,
        /// Per-PC mask: `true` iff a `VirtualMatch` or unmaterialized `SROA` virtual register is
        /// live across `pc` (disables call-site / property-site GC unwind at `pc` to preserve
        /// 100% soundness without materializing stack-only virtual registers).
        virtual_match_or_sroa_live_pcs: Vec<bool>,
        /// Zero-alloc dense-array destructuring fast paths (`const [a, b, ...] = arr`).
        fast_array_destructs: Vec<Option<FastArrayDestruct>>,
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
        /// Optional guarded strip-mined dense integer `Array` fill/mark/sum loop at `hdr_pc` (`03_sieve`).
        fast_int_array_loops: Vec<Option<FastIntArrayLoop>>,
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
        /// Shared ultra-lean register-direct `self_entry_lbl` for recursive chunks (pushes ONLY `R13` + `pinned`!).
        has_reg_self_stub: bool,
        /// Non-empty iff this `has_reg_self_stub` chunk is shape-pure on its fast path (enabling CSE across
        /// self-recursive calls with 1-bit `TMP_SLOT4_OFF` dirty propagation on cold slow paths!).
        pure_self_call_pcs: Vec<bool>,
        /// Hoisted outer self-binding check eliminating per-call `GetGlobal` / `GetUpvalue+GetProp`
        /// on binding-pure self-recursive functions (`evalTree`, `transformTree`, `buildExprTree`).
        hoisted_self_binding: Option<HoistedSelfBinding>,
        /// Zero-frame leaf base-case peel at `self_entry_lbl` (`if (node.tag === 0) return node.val`).
        self_prop_leaf: Option<SelfPropLeaf>,
        /// 1..3-way polymorphic depth-2 micro-inlining plan (`micro_inline`).
        inline_plan: CallerInlinePlan,
        /// Basic-block + single-pred forward `else` object-pointer CSE plan (`bb_cse`).
        cse_plan: CseSlotPlan,
        /// Per-PC speculative dominant `shape_id` hint for cold (`state == 0`) `GetProp`/`SetProp`
        /// on `this` or `upvalue[0]` (`u32::MAX` if none).
        cold_prop_shape_hint: Vec<u32>,
        /// Per-PC expected built-in `NativeFn` OID for `PureNative` CSE-preserving calls (`u32::MAX` if none).
        pure_native_expected_oid: Vec<u32>,
        /// 2..3-way monomorphic receiver shape-splitting diamonds (`06_shapes`, `marked`, `acorn`).
        shape_split_regions: Vec<ShapeSplitRegion>,
        /// Local scalar-replaced object-literal metadata (`L5_zod` `{ value, issues }`).
        sroa_slots: Vec<SroaSlotInfo>,
        /// Per-PC SROA rewrite action.
        sroa_pc_actions: Vec<SroaPcAction>,
        /// Single-branch inlined calls receiving a scalar-replaced object parameter `(call_pc, plan)`.
        sroa_inlined_calls: Vec<(usize, SroaInlinedCallPlan)>,
        /// Non-escaping `re.exec(s)` stack-span virtual match plans (up to 8 non-overlapping sites).
        virtual_matches: Vec<VirtualMatchPlan>,
        /// Snapshot of `vm.proto_epoch` when this chunk was analyzed.
        snapshot_proto_epoch: u64,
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
            Op::LoadSuperCtor => match ins.flags {
                3 | 4 | 9 | 13 | 20 => add(ins.a),
                7 => {
                    add(ins.a);
                    add(ins.b);
                }
                _ => {}
            },
            Op::ConstructSpread => {
                add(ins.a);
                add(ins.b);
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
            | Op::DefineMethod
            | Op::ArrayPush
            | Op::ArraySpread
            | Op::ObjectSpread => {
                add(ins.dst);
                add(ins.a);
            }
            Op::CreateClass => {
                add(ins.a);
                if ins.b != 0xFFFF {
                    add(ins.b);
                }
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
        vm: &Vm,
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
                let atom = chunk.prop_ic_atom_opt(ins.b as usize)?;
                return match (argc, atom) {
                    (1, atoms::FLOOR) => Some(InlineMathKind::Floor),
                    (1, atoms::CEIL) => Some(InlineMathKind::Ceil),
                    (1, atoms::TRUNC) => Some(InlineMathKind::Trunc),
                    (1, atoms::ROUND) => Some(InlineMathKind::Round),
                    (1, atoms::ABS) => Some(InlineMathKind::Abs),
                    (1, atoms::SQRT) => Some(InlineMathKind::Sqrt),
                    (2, atoms::IMUL) => Some(InlineMathKind::Imul),
                    (2, _) => match vm.interner.resolve(atom) {
                        "min" => Some(InlineMathKind::Min),
                        "max" => Some(InlineMathKind::Max),
                        _ => None,
                    },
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

    /// Static self-call detector shared by `analyze_chunk` and `emit_call` (covers global, closure
    /// upvalue, named-fn-expr, recursive method `this.m()`, AND ESM module-object `uv.fn()`!).
    fn detect_possible_self_call_static(
        vm: &Vm,
        chunk_idx: usize,
        chunk: &Chunk,
        is_jump_target: &[bool],
        pc: usize,
        is_method: bool,
        fn_reg: u16,
    ) -> bool {
        if vm.call_feedback.get(chunk_idx).is_some_and(|sites| {
            sites.iter().any(|s| {
                s.pc == pc as u32
                    && s.state != 0
                    && s.entries[..(s.len as usize).min(s.entries.len())]
                        .iter()
                        .any(|e| e.callee_chunk == chunk_idx as u32)
            })
        }) {
            return true;
        }
        let start = pc.saturating_sub(24);
        for k in (start..pc).rev() {
            let ins = chunk.code[k];
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
                return match ins.op {
                    Op::GetGlobal => chunk.name == Some(Atom(ins.get_u32())),
                    Op::GetUpvalue => !chunk.upvalues.is_empty(),
                    Op::LoadSuperCtor => ins.flags == 2,
                    Op::GetProp => {
                        let atom_matches = chunk.name.is_some()
                            && chunk.name
                                == chunk.prop_ic_atom_opt(ins.b as usize);
                        if !atom_matches {
                            false
                        } else if is_method {
                            true
                        } else if !chunk.upvalues.is_empty() {
                            // ESM/bundler pattern: `GetUpvalue obj, u; GetProp fn, obj, self.name; Call fn(...)`
                            let obj_reg = ins.a;
                            let s2 = k.saturating_sub(8);
                            let mut from_uv = false;
                            for j in (s2..k).rev() {
                                let ji = chunk.code[j];
                                let (jw0, jw1) = bb_cse::instr_written_regs(ji);
                                if jw0 == Some(obj_reg) || jw1 == Some(obj_reg) {
                                    from_uv = ji.op == Op::GetUpvalue;
                                    break;
                                }
                                if is_jump_target.get(j).copied().unwrap_or(false)
                                    || jump_target(ji).is_some()
                                {
                                    break;
                                }
                            }
                            from_uv
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
            }
            if is_jump_target.get(k).copied().unwrap_or(false) || jump_target(ins).is_some() {
                break;
            }
        }
        false
    }

    /// Returns `true` iff `br` (and all its depth-2 nested inlines) cannot mutate object shapes,
    /// allocate heap objects, or invoke arbitrary JS on its hot path — allowing caller CSE slots
    /// to stay live straight across the inlined call (while clearing them on any cold slow path!).
    fn is_inline_branch_pure_for_cse(vm: &Vm, br: &InlineBranch) -> bool {
        if br.early_exit.is_some() {
            return false;
        }
        let Some(ch) = vm.program.chunks.get(br.callee_chunk_idx) else {
            return false;
        };
        let mut is_jt_opt: Option<Vec<bool>> = None;
        for (pc, &ins) in ch.code.iter().enumerate() {
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis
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
                    } else {
                        let is_jt = is_jt_opt.get_or_insert_with(|| bb_cse::compute_jump_targets(ch));
                        if detect_inline_math_in_chunk(
                            vm,
                            ch,
                            is_jt,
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
                }
                _ => return false,
            }
        }
        true
    }

    fn analyze_chunk(
        vm: &Vm,
        chunk_idx: usize,
        chunk: &Chunk,
        callee_hints_cache: &mut FxHashMap<(usize, u8), std::rc::Rc<CalleeLocalHints>>,
    ) -> Result<LoopPlan, &'static str> {
        if chunk.is_async {
            return Err("async_function");
        }
        if chunk.is_generator {
            return Err("generator");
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
        let mut uses_this = chunk.is_derived_ctor;
        let mut uses_new_target = chunk.is_derived_ctor;
        let mut has_bit_or = false;
        let mut has_bit_op = false;
        let mut has_const_rhs_op = false;
        let mut has_get_elem = false;
        let mut has_set_elem = false;
        let mut has_load_undef = false;
        let mut has_float_const = false;
        let mut has_div = false;
        let mut has_div_or_mul = false;
        let mut has_call = false;
        let mut has_call_this = false;
        let mut has_new_obj_lit = false;
        let mut has_regexp_const = false;
        let mut has_array_spread = false;
        let mut has_strict_eq = false;
        let mut get_prop_count: usize = 0;
        let mut set_prop_count: usize = 0;

        for (pc, &ins) in chunk.code.iter().enumerate() {
            count_instr_reads(ins, &mut reg_read_count);
            match ins.op {
                Op::LoadUndefined => {
                    has_load_undef = true;
                }
                Op::BitOr => {
                    has_bit_or = true;
                    has_bit_op = true;
                    has_const_rhs_op = true;
                }
                Op::BitAnd | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr | Op::BitNot => {
                    has_bit_op = true;
                    has_const_rhs_op = true;
                }
                Op::Mod | Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    has_const_rhs_op = true;
                    if matches!(ins.op, Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse) {
                        has_strict_eq = true;
                    }
                }
                Op::StrictEq | Op::StrictNeq => {
                    has_strict_eq = true;
                }
                Op::ArraySpread => {
                    has_array_spread = true;
                }
                Op::GetElem => {
                    has_get_elem = true;
                }
                Op::SetElem => {
                    has_set_elem = true;
                }
                Op::Div => {
                    has_div = true;
                    has_div_or_mul = true;
                }
                Op::Mul => {
                    has_div_or_mul = true;
                }
                Op::Call => {
                    has_call = true;
                }
                Op::CallThis => {
                    has_call_this = true;
                }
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
                    // Allow let/const TDZ, named-fn-expr, `new.target`, and derived class `super()` sub-ops!
                    if !matches!(ins.flags, 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 13 | 20) {
                        return Err("super_or_with_op");
                    }
                    if ins.flags == 1 {
                        uses_new_target = true;
                    }
                }
                Op::CreateClass | Op::DefineMethod => {}
                Op::LoadArguments => return Err("uses_arguments"),
                Op::CloseUpvalues => {
                    // Safe 0-instruction no-op when `cells_off` is unused; closes captured cells when present.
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
                Op::ConstructSpread => {
                    if ins.flags == 1 {
                        uses_new_target = true;
                    }
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let Some(c) = chunk.consts.get(ci) else {
                        return Err("bad_const_idx");
                    };
                    if matches!(c, Constant::Float(_)) {
                        has_float_const = true;
                    } else if matches!(c, Constant::RegExp(_, _)) {
                        has_regexp_const = true;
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
                    if (ins.b as usize) >= chunk.prop_ic_count() {
                        return Err("bad_prop_ic");
                    }
                    if ins.op == Op::GetProp {
                        get_prop_count += 1;
                    } else if ins.op == Op::SetProp {
                        set_prop_count += 1;
                    }
                }
                Op::NewObjectLiteral => {
                    if (ins.a as usize) >= chunk.obj_site_count() {
                        return Err("bad_obj_site");
                    }
                    has_new_obj_lit = true;
                }
                Op::CreateClosure => {
                    let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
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
                    loop_spans.push((target, pc));
                }
            }
        }

        if push_handler_count > MAX_HANDLERS {
            return Err("deep_try_catch");
        }

        let has_loops = !loop_spans.is_empty();
        let (osr_headers, loop_depth) = if has_loops {
            let mut hdrs: Vec<usize> = loop_spans.iter().map(|&(h, _)| h).collect();
            hdrs.sort_unstable();
            hdrs.dedup();
            let mut loop_diff = vec![0i32; code_len + 1];
            for &(target, back) in &loop_spans {
                loop_diff[target] += 1;
                loop_diff[back + 1] -= 1;
            }
            let mut depth = vec![0u32; code_len];
            let mut cur_depth = 0i32;
            for pc in 0..code_len {
                cur_depth += loop_diff[pc];
                depth[pc] = cur_depth.max(0) as u32;
            }
            (hdrs, depth)
        } else {
            (Vec::new(), Vec::new())
        };

        // ---- Zero-alloc CFG reaching-definitions stack-iterator analysis (`Array` + `Set` + 1-deep `Generator`) ----
        let stack_iter_plan = if has_sync_iter_init {
            let param_end = (chunk.param_count as usize).min(frame_regs);
            let mut blocked = vec![false; frame_regs];
            for r in 0..frame_regs {
                if r < param_end || captured_locals[r] || is_handler_err_reg[r] {
                    blocked[r] = true;
                }
            }
            bb_cse::analyze_stack_iters_cfg_with_captured(&chunk.code, frame_regs, &blocked)
        } else {
            StackIterPlan::default()
        };
        let mut fast_iter_slot = vec![-1i16; frame_regs];
        let mut fast_iter_regs = vec![0u16; stack_iter_plan.slot_count as usize];
        for site in &stack_iter_plan.sites {
            let s = site.slot as usize;
            if s < fast_iter_regs.len() && (site.iter_reg as usize) < frame_regs {
                fast_iter_regs[s] = site.iter_reg;
                fast_iter_slot[site.iter_reg as usize] = site.slot as i16;
            }
        }

        // ---- Peephole Fusion: `(Add|Sub|BitXor) tmp, a, b` + `LoadInt z, 0` + `BitOr out, tmp, z` ----
        let mut fused_add_bitor: Vec<Option<FusedAddBitOr>> = Vec::new();
        let mut skip_pc = vec![false; code_len];
        if has_bit_or && code_len >= 3 {
            let mut pc = 0usize;
            while pc + 2 < code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let i2 = chunk.code[pc + 2];
                if matches!(i0.op, Op::Add | Op::Sub | Op::BitXor)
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
                        if fused_add_bitor.is_empty() {
                            fused_add_bitor.resize(code_len, None);
                        }
                        fused_add_bitor[pc] = Some(FusedAddBitOr {
                            op: i0.op,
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
        let mut dead_undef_pc = Vec::new();
        if has_load_undef && entry_end > 1 {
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
                        if dead_undef_pc.is_empty() {
                            dead_undef_pc.resize(code_len, false);
                        }
                        dead_undef_pc[pc] = true;
                    }
                }
            }
        }

        // ---- Loop-weighted register access frequency + def/use & write-kind stats ----
        let mut weights = vec![0u32; n_regs];
        let mut write_count = vec![0u32; n_regs];
        let mut single_load_int: Vec<Option<i32>> = vec![None; n_regs];
        let mut load_int_all_nonneg = vec![true; n_regs];
        let mut load_int_all_gt_min = vec![true; n_regs];
        let mut inc_count = vec![0u32; n_regs];
        let mut inc_pc_slot = vec![0usize; n_regs];
        let mut dec_count = vec![0u32; n_regs];
        let mut dec_pc_slot = vec![0usize; n_regs];
        let mut add_imm_count = vec![0u32; n_regs];
        let mut add_imm_pc_slot = vec![0usize; n_regs];
        let mut add_imm_step_val = vec![0i32; n_regs];
        let mut has_unsafe_write = vec![false; n_regs];
        let mut has_super_tdz_use = vec![false; n_regs];
        for r in 0..n_regs {
            if is_handler_err_reg[r] {
                has_unsafe_write[r] = true;
            }
        }
        // Boost integer parameter pinning weights when TypeScript `Chunk.type_hints` marks Int32!
        if has_loops {
            if let Some(ref th) = chunk.type_hints {
                for (p, &hint) in th.param_types.iter().enumerate() {
                    if p < n_regs && matches!(hint, TsTypeHint::Int32) {
                        weights[p] = weights[p].saturating_add(16);
                    }
                }
            }
        }

        let mut entry_def_before_use = vec![false; n_regs];
        let mut entry_read_before_def = vec![false; n_regs];
        let mut def_in_block = vec![false; n_regs];
        let mut may_read_undef = vec![false; n_regs];
        let mut cur_const_i32: Vec<Option<i32>> = vec![None; n_regs];
        let mut cur_interned_str: Vec<bool> = vec![false; n_regs];
        let mut strict_eq_interned_str_pc: Vec<bool> = if has_strict_eq {
            vec![false; code_len]
        } else {
            Vec::new()
        };
        let mut lhs_const_i32: Vec<Option<i32>> = if has_const_rhs_op {
            vec![None; code_len]
        } else {
            Vec::new()
        };
        let mut rhs_const_i32: Vec<Option<i32>> = if has_const_rhs_op {
            vec![None; code_len]
        } else {
            Vec::new()
        };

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
                cur_interned_str.fill(false);
                def_in_block.fill(false);
            }
            if skip_pc[pc] {
                continue;
            }
            let w: u32 = if has_loops {
                match loop_depth[pc] {
                    0 => 1,
                    1 => 16,
                    _ => 64,
                }
            } else {
                1
            };
            let in_entry = pc < entry_end;

            if let Some(fused) = fused_add_bitor.get(pc).copied().flatten() {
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

            if has_strict_eq {
                match ins.op {
                    Op::StrictEq | Op::StrictNeq => {
                        let ai = ins.a as usize;
                        let bi = ins.b as usize;
                        if (ai < n_regs && cur_interned_str[ai])
                            || (bi < n_regs && cur_interned_str[bi])
                        {
                            strict_eq_interned_str_pc[pc] = true;
                        }
                    }
                    Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                        let di = ins.dst as usize;
                        let ai = ins.a as usize;
                        if (di < n_regs && cur_interned_str[di])
                            || (ai < n_regs && cur_interned_str[ai])
                        {
                            strict_eq_interned_str_pc[pc] = true;
                        }
                    }
                    _ => {}
                }
            }
            if has_const_rhs_op {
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
                    0 | 1 | 2 | 5 | 6 => {}
                    3 | 4 | 9 | 13 | 20 => {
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
                    7 => {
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
                        if (ins.a as usize) < n_regs {
                            has_super_tdz_use[ins.a as usize] = true;
                        }
                        if (ins.b as usize) < n_regs {
                            has_super_tdz_use[ins.b as usize] = true;
                        }
                    }
                    _ => {}
                },
                Op::ConstructSpread => {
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
                Op::DefineMethod => {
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
                Op::CreateClass => {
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
                    if ins.b != 0xFFFF {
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
                | Op::ConstructSpread
                | Op::ConcatStr
                | Op::ForInKeys
                | Op::IterInit
                | Op::IterNext
                | Op::CreateClass => Some(ins.dst),
                Op::LoadSuperCtor if matches!(ins.flags, 0 | 1 | 2 | 3 | 5 | 7 | 9 | 13 | 20) => {
                    Some(ins.dst)
                }
                _ => None,
            };

            if let Some(d) = written_reg {
                let di = d as usize;
                if di >= n_regs {
                    return Err("reg_out_of_bounds");
                }
                if dead_undef_pc.get(pc).copied().unwrap_or(false) {
                    continue;
                }
                if ins.op == Op::LoadSuperCtor && ins.flags == 5 {
                    weights[di] = weights[di].saturating_add(w);
                    cur_const_i32[di] = None;
                    cur_interned_str[di] = false;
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
                cur_interned_str[di] = match ins.op {
                    Op::LoadConst => matches!(
                        chunk.consts.get(ins.get_u32() as usize),
                        Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN
                    ),
                    Op::Move => (ins.a as usize) < n_regs && cur_interned_str[ins.a as usize],
                    _ => false,
                };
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
                        if imm <= i32::MIN + 1 {
                            load_int_all_gt_min[di] = false;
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
                    Op::Dec => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        dec_count[di] += 1;
                        dec_pc_slot[di] = pc;
                    }
                    Op::AddIntImm if ins.a == ins.dst && (ins.b as i16) > 0 => {
                        cur_const_i32[di] = None;
                        single_load_int[di] = None;
                        add_imm_count[di] += 1;
                        add_imm_pc_slot[di] = pc;
                        add_imm_step_val[di] = ins.b as i16 as i32;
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

        let mut inc_bound_reg: Vec<Option<(u16, i32)>> = vec![None; n_regs];
        let mut dec_bound_reg: Vec<Option<(u16, bool)>> = vec![None; n_regs];
        for r in param_cnt..n_regs {
            if !always_i32[r] {
                continue;
            }
            let n_step_kinds = usize::from(inc_count[r] > 0)
                + usize::from(dec_count[r] > 0)
                + usize::from(add_imm_count[r] > 0);
            if n_step_kinds == 0 {
                continue;
            }
            if n_step_kinds > 1 || !has_loops {
                always_i32[r] = false;
                continue;
            }
            if inc_count[r] > 0 || add_imm_count[r] > 0 {
                let (is_add_imm, ipc, step_k) = if inc_count[r] > 0 {
                    if inc_count[r] != 1 || !load_int_all_nonneg[r] {
                        always_i32[r] = false;
                        continue;
                    }
                    (false, inc_pc_slot[r], 1i32)
                } else {
                    if add_imm_count[r] != 1 || !load_int_all_nonneg[r] {
                        always_i32[r] = false;
                        continue;
                    }
                    (true, add_imm_pc_slot[r], add_imm_step_val[r])
                };
                let mut found_bound: Option<(u16, i32)> = None;
                let mut only_init_and_step = true;
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if skip_pc[pc] || dead_undef_pc.get(pc).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some(f) = fused_add_bitor.get(pc).copied().flatten() {
                        if f.dst as usize == r {
                            only_init_and_step = false;
                        }
                        continue;
                    }
                    if ins.op == Op::LoadSuperCtor && ins.flags == 5 && ins.dst as usize == r {
                        continue;
                    }
                    let is_step_op = if is_add_imm {
                        ins.op == Op::AddIntImm && ins.dst as usize == r
                    } else {
                        ins.op == Op::Inc && ins.dst as usize == r
                    };
                    if is_step_op {
                        if pc != ipc {
                            only_init_and_step = false;
                        }
                    } else if ins.op != Op::LoadInt && ins.dst as usize == r {
                        let (w0, _) = bb_cse::instr_written_regs(ins);
                        if w0 == Some(r as u16) {
                            only_init_and_step = false;
                        }
                    }
                }
                if only_init_and_step {
                    for &(hdr, back) in &loop_spans {
                        if hdr <= ipc && ipc <= back {
                            for hpc in hdr..ipc {
                                let hins = chunk.code[hpc];
                                if hins.op == Op::LtJumpFalse
                                    && hins.dst as usize == r
                                    && (hins.b as usize) > back
                                {
                                    // `i < b` with `step_k == 1` never overflows `i32` for any `b: i32`.
                                    // For `step_k > 1`, require constant `b <= i32::MAX - step_k + 1`.
                                    let req_headroom = if step_k == 1 { 0 } else { step_k - 1 };
                                    found_bound = Some((hins.a, req_headroom));
                                    break;
                                }
                                if hins.op == Op::LteJumpFalse
                                    && hins.dst as usize == r
                                    && (hins.b as usize) > back
                                {
                                    // `i <= b` requires constant `b <= i32::MAX - step_k`!
                                    found_bound = Some((hins.a, step_k));
                                    break;
                                }
                                if jump_target(hins).is_some() {
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some((breg, headroom)) = found_bound {
                    let headroom_ok = if headroom == 0 {
                        true
                    } else {
                        (breg as usize) < n_regs
                            && const_i32[breg as usize]
                                .is_some_and(|bv| bv <= i32::MAX - headroom)
                    };
                    if headroom_ok {
                        inc_bound_reg[r] = Some((breg, headroom));
                    } else {
                        always_i32[r] = false;
                    }
                } else {
                    always_i32[r] = false;
                }
            } else {
                // Countdown `Op::Dec` loop (`i > bound` or `i >= bound`)
                if dec_count[r] != 1 || !load_int_all_gt_min[r] {
                    always_i32[r] = false;
                    continue;
                }
                let dpc = dec_pc_slot[r];
                let mut found_bound: Option<(u16, bool)> = None;
                let mut only_init_and_dec = true;
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if skip_pc[pc] || dead_undef_pc.get(pc).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some(f) = fused_add_bitor.get(pc).copied().flatten() {
                        if f.dst as usize == r {
                            only_init_and_dec = false;
                        }
                        continue;
                    }
                    if ins.op == Op::LoadSuperCtor && ins.flags == 5 && ins.dst as usize == r {
                        continue;
                    }
                    if ins.op == Op::Dec && ins.dst as usize == r {
                        if pc != dpc {
                            only_init_and_dec = false;
                        }
                    } else if ins.op != Op::LoadInt {
                        let (w0, _) = bb_cse::instr_written_regs(ins);
                        if w0 == Some(r as u16) {
                            only_init_and_dec = false;
                        }
                    }
                }
                if only_init_and_dec {
                    for &(hdr, back) in &loop_spans {
                        if hdr <= dpc && dpc <= back {
                            for hpc in hdr..dpc {
                                let hins = chunk.code[hpc];
                                if hins.op == Op::GtJumpFalse
                                    && hins.dst as usize == r
                                    && (hins.b as usize) > back
                                {
                                    found_bound = Some((hins.a, false));
                                    break;
                                }
                                if hins.op == Op::GteJumpFalse
                                    && hins.dst as usize == r
                                    && (hins.b as usize) > back
                                {
                                    found_bound = Some((hins.a, true));
                                    break;
                                }
                                if jump_target(hins).is_some() {
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some((breg, inclusive)) = found_bound {
                    let ok = if !inclusive {
                        true
                    } else {
                        (breg as usize) < n_regs
                            && const_i32[breg as usize].is_some_and(|bv| bv > i32::MIN)
                    };
                    if ok {
                        dec_bound_reg[r] = Some((breg, inclusive));
                    } else {
                        always_i32[r] = false;
                    }
                } else {
                    always_i32[r] = false;
                }
            }
        }

        if always_i32.iter().any(|&b| b) {
        for _ in 0..4 {
            let mut changed = false;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || dead_undef_pc.get(pc).copied().unwrap_or(false) {
                    continue;
                }
                if fused_add_bitor.get(pc).copied().flatten().is_some() {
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
                            || lhs_const_i32.get(pc).copied().flatten().is_some();
                        let b_ok = ((ins.b as usize) < n_regs && is_pure_i32_src[ins.b as usize])
                            || rhs_const_i32.get(pc).copied().flatten().is_some();
                        a_ok || b_ok
                    }
                    Op::BitNot => (ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize],
                    Op::Ushr => {
                        let a_ok = ((ins.a as usize) < n_regs && is_pure_i32_src[ins.a as usize])
                            || lhs_const_i32.get(pc).copied().flatten().is_some();
                        let b_shift_pos = rhs_const_i32
                            .get(pc)
                            .copied()
                            .flatten()
                            .is_some_and(|k| (k & 31) >= 1)
                            || ((ins.b as usize) < n_regs
                                && const_i32[ins.b as usize].is_some_and(|k| (k & 31) >= 1));
                        a_ok && b_shift_pos
                    }
                    Op::Inc | Op::AddIntImm => inc_bound_reg[d]
                        .is_some_and(|(br, _)| (br as usize) < n_regs && is_pure_i32_src[br as usize]),
                    Op::Dec => dec_bound_reg[d]
                        .is_some_and(|(br, _)| (br as usize) < n_regs && is_pure_i32_src[br as usize]),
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
        }

        // ---- Pick top 3 hottest registers to pin into `Rbp`, `R14`, `R15` ----
        // Exclude fast stack-iterator registers, captured locals, & catch error registers!
        // In non-loop functions with calls (e.g. recursive tree walkers), prefer pinning params
        // & call results that stay live across calls over short-lived call-argument temps!
        if !has_loops && (has_call || has_call_this) {
            let mut is_call_arg = vec![false; n_regs];
            let mut is_call_dst = vec![false; n_regs];
            for &ins in &chunk.code {
                if matches!(ins.op, Op::Call | Op::CallThis) {
                    if (ins.dst as usize) < n_regs {
                        is_call_dst[ins.dst as usize] = true;
                    }
                    let first = if ins.op == Op::CallThis {
                        ins.b as usize
                    } else {
                        ins.b as usize
                    };
                    let cnt = (ins.flags as usize) + usize::from(ins.op == Op::CallThis);
                    for k in 0..cnt {
                        if first + k < n_regs {
                            is_call_arg[first + k] = true;
                        }
                    }
                    if (ins.a as usize) < n_regs {
                        is_call_arg[ins.a as usize] = true;
                    }
                }
            }
            for r in 0..frame_regs.min(n_regs) {
                if weights[r] == 0 {
                    continue;
                }
                if is_call_arg[r] && r >= param_cnt && !is_call_dst[r] {
                    weights[r] /= 2;
                } else if r < param_cnt || is_call_dst[r] {
                    weights[r] = weights[r].saturating_add(64);
                }
            }
        }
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
        let mut pinned_len = ranked.len().min(3);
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
        let mut may_be_u48 = Vec::new();
        let any_u48 = if has_loops {
            may_be_u48.resize(n_regs, false);
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
                    continue;
                }
                if matches!(ins.op, Op::Add | Op::Inc | Op::AddIntImm | Op::Ushr) {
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
                    if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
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
            may_be_u48.iter().any(|&b| b)
        } else {
            false
        };

        // ---- Intra-block float-likelihood propagation for hot inline SSE2 `Add`/`Sub`/`Mul` ----
        let mut float_known_pc = Vec::new();
        let mut call_arg_f64_mask = Vec::new();
        if has_float_const || has_div {
            float_known_pc.resize(code_len, 0u8);
            call_arg_f64_mask.resize(code_len, 0u8);
            let mut reg_f64 = vec![false; n_regs];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if is_jump_target[pc] {
                    reg_f64.fill(false);
                }
                if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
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

        // ---- Loop-only specialized kernels (`fast_i32_add`, `fast_ta_bit`, `fast_ta_f64`, `fast_int_array`) ----
        // Skipped immediately with ZERO allocations when `!has_loops` (cuts Tier-2 compile time on
        // OO/recursive-descent chunks like `acorn`, `marked`, `yaml`, `zod`!).
        let mut fast_i32_add_loops: Vec<Option<FastI32AddLoop>> = Vec::new();
        let mut fast_ta_bit_loops: Vec<Option<FastTaBitLoop>> = Vec::new();
        let mut fast_ta_f64_loops: Vec<Option<FastTaF64Loop>> = Vec::new();
        let mut fast_int_array_loops: Vec<Option<FastIntArrayLoop>> = Vec::new();
        if has_loops {
            fast_i32_add_loops.resize(code_len, None);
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
                        if let Some(fused) = fused_add_bitor.get(hdr + 1).copied().flatten() {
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

            if n_regs <= 64 {
                fast_ta_bit_loops.resize(code_len, None);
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

                fast_ta_f64_loops.resize(code_len, None);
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

                fast_int_array_loops.resize(code_len, None);
                for &(hdr, back) in &loop_spans {
                    if fast_i32_add_loops[hdr].is_some()
                        || fast_ta_bit_loops[hdr].is_some()
                        || fast_ta_f64_loops[hdr].is_some()
                    {
                        continue;
                    }
                    if let Some(plan) = analyze_fast_int_array_loop(
                        chunk,
                        hdr,
                        back,
                        n_regs,
                        &is_jump_target,
                        &skip_pc,
                        &captured_locals,
                        &pin_map,
                    ) {
                        fast_int_array_loops[hdr] = Some(plan);
                    }
                }
            }
        }

        // ---- Per-PC `GetElem` bitwise-only consumer analysis (`CRC_TABLE[idx] ^ ...`) ----
        // If EVERY instruction in the chunk that reads `d` is a bitwise op (`ToInt32`/`ToUint32`),
        // `Uint32Array` reads >= 2^31 can be boxed directly as `TAG_INT | raw_u32` (zero 50/50 branch!).
        let mut get_elem_bitop_only = Vec::new();
        if has_get_elem && has_bit_op {
            let mut all_reads_are_bitops = vec![true; n_regs];
            let mut tmp_rc = vec![0u32; n_regs];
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
                tmp_rc.fill(0);
                count_instr_reads(ins, &mut tmp_rc);
                for (r, &cnt) in tmp_rc.iter().enumerate() {
                    if cnt > 0 {
                        all_reads_are_bitops[r] = false;
                    }
                }
            }
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc]
                    || fused_add_bitor.get(pc).copied().flatten().is_some()
                    || ins.op != Op::GetElem
                {
                    continue;
                }
                let di = ins.dst as usize;
                if di < n_regs && !captured_locals[di] && all_reads_are_bitops[di] {
                    if get_elem_bitop_only.is_empty() {
                        get_elem_bitop_only.resize(code_len, false);
                    }
                    get_elem_bitop_only[pc] = true;
                }
            }
        }

        // ---- 1..3-Way Polymorphic Depth-2 Micro-Inlining Planner (`micro_inline` v1.0!) ----
        // Per-register `captured_locals` gating unlocks inlining even in functions that contain
        // cold nested closures (filtering out any fused `GetProp` whose `fn_reg` is captured!).
        let inline_plan = if (has_call
            || has_call_this
            || (!vm.heap.accessors.is_empty() && get_prop_count > 0))
            && !chunk.is_class_ctor
            && !chunk.is_derived_ctor
            && frame_regs < MAX_LOOP_REGS
            && code_len <= micro_inline::MAX_CALLER_OPS_R2
        {
            let cfg = InlinePlanConfig {
                max_caller_ops: micro_inline::MAX_CALLER_OPS_R2,
                max_expanded_ops: if has_loops {
                    micro_inline::MAX_CALLER_INLINE_EXPANDED_OPS_R2
                } else {
                    micro_inline::MAX_CALLER_INLINE_EXPANDED_OPS
                },
                allow_closed_upvalues: ENABLE_CLOSED_UV_INLINE,
                caller_closure_oid: None,
                max_depth2_callee_ops: if has_loops {
                    micro_inline::MAX_INLINE_CALLEE_OPS_V10
                } else {
                    24
                },
            };
            let mut plan_i =
                micro_inline::plan_caller_inlines_with_config(vm, chunk_idx, frame_regs, cfg);
            if has_captured_locals && !plan_i.is_empty() {
                // Soundness: never skip a fused `GetProp` if its `fn_reg` is captured by a closure!
                let mut dropped_any = false;
                plan_i.sites.retain(|s| {
                    let drop = s.fused_get_prop_pc.is_some()
                        && (s.fn_reg as usize) < n_regs
                        && captured_locals[s.fn_reg as usize];
                    if drop {
                        dropped_any = true;
                    }
                    !drop
                });
                if dropped_any {
                    plan_i.fused_get_prop_pcs.clear();
                    for s in &plan_i.sites {
                        if let Some(gpc) = s.fused_get_prop_pc {
                            plan_i.fused_get_prop_pcs.push(gpc);
                        }
                    }
                    plan_i.fused_get_prop_pcs.sort_unstable();
                    plan_i.fused_get_prop_pcs.dedup();
                }
            }
            plan_i
        } else {
            CallerInlinePlan::default()
        };

        // Propagate float-returning inlined calls (incl. depth-2 nested inlines) & loop-carried
        // float accumulators (e.g. `weighted += ev.score(1.05)`) into caller `float_known_pc` so
        // downstream `Add`/`Sub`/`Mul`/`Neg` run straight-line SSE2 (`fmask = 3`)!
        let mut inlined_ret_f64: Vec<bool> = Vec::new();
        if !inline_plan.is_empty() {
            fn branch_returns_float(
                vm: &Vm,
                cache: &mut FxHashMap<(usize, u8), std::rc::Rc<CalleeLocalHints>>,
                br: &InlineBranch,
                arg_mask: u8,
            ) -> bool {
                let cch = &vm.program.chunks[br.callee_chunk_idx];
                let chints = get_callee_local_hints(cache, br.callee_chunk_idx, cch, arg_mask);
                if chints.returns_float {
                    return true;
                }
                if br.nested_inlines.is_empty() {
                    return false;
                }
                // Check if any `Return` returns a value directly derived from a float-returning nested call.
                let mut nret = vec![false; cch.code.len()];
                let mut any_n = false;
                for (_, ns) in &br.nested_inlines {
                    if ns.call_pc < cch.code.len()
                        && !ns.branches.is_empty()
                        && ns.branches.iter().all(|nb| {
                            let nch = &vm.program.chunks[nb.callee_chunk_idx];
                            get_callee_local_hints(
                                cache,
                                nb.callee_chunk_idx,
                                nch,
                                chints.call_arg_f64_mask[ns.call_pc],
                            )
                            .returns_float
                        })
                    {
                        nret[ns.call_pc] = true;
                        any_n = true;
                    }
                }
                if !any_n {
                    return false;
                }
                let cn = (cch.max_regs as usize).max(cch.param_count as usize).max(1);
                let mut rf = vec![false; cn];
                for k in 0..(cch.param_count as usize).min(8) {
                    if (arg_mask & (1u8 << k)) != 0 && k < cn {
                        rf[k] = true;
                    }
                }
                for (cpc, &ins) in cch.code.iter().enumerate() {
                    if chints.is_jump_target[cpc] {
                        rf.fill(false);
                    }
                    if nret[cpc] {
                        if (ins.dst as usize) < cn {
                            rf[ins.dst as usize] = true;
                        }
                        continue;
                    }
                    match ins.op {
                        Op::LoadConst => {
                            if (ins.dst as usize) < cn {
                                rf[ins.dst as usize] = matches!(
                                    cch.consts.get(ins.get_u32() as usize),
                                    Some(Constant::Float(_))
                                );
                            }
                        }
                        Op::Move => {
                            let v = (ins.a as usize) < cn && rf[ins.a as usize];
                            if (ins.dst as usize) < cn {
                                rf[ins.dst as usize] = v;
                            }
                        }
                        Op::Add | Op::Sub | Op::Mul => {
                            let fa = (ins.a as usize) < cn && rf[ins.a as usize];
                            let fb = (ins.b as usize) < cn && rf[ins.b as usize];
                            if (ins.dst as usize) < cn {
                                rf[ins.dst as usize] = fa || fb;
                            }
                        }
                        Op::Div => {
                            if (ins.dst as usize) < cn {
                                rf[ins.dst as usize] = true;
                            }
                        }
                        Op::Neg => {
                            let fa = (ins.a as usize) < cn && rf[ins.a as usize];
                            if (ins.dst as usize) < cn {
                                rf[ins.dst as usize] = fa;
                            }
                        }
                        Op::Return => {
                            if (ins.a as usize) < cn && rf[ins.a as usize] {
                                return true;
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            for w in [w0, w1].into_iter().flatten() {
                                if (w as usize) < cn {
                                    rf[w as usize] = false;
                                }
                            }
                        }
                    }
                }
                false
            }

            inlined_ret_f64.resize(code_len, false);
            for site in &inline_plan.sites {
                if site.call_pc >= code_len {
                    continue;
                }
                let arg_mask = call_arg_f64_mask.get(site.call_pc).copied().unwrap_or(0);
                let all_f64_ret = !site.branches.is_empty()
                    && site
                        .branches
                        .iter()
                        .all(|br| branch_returns_float(vm, callee_hints_cache, br, arg_mask));
                if all_f64_ret {
                    inlined_ret_f64[site.call_pc] = true;
                }
            }
            if inlined_ret_f64.iter().any(|&b| b) {
                if float_known_pc.is_empty() {
                    float_known_pc.resize(code_len, 0u8);
                }
                let mut reg_f64 = vec![false; n_regs];
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if is_jump_target[pc] {
                        reg_f64.fill(false);
                    }
                    if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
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

        // Loop-carried float accumulator propagation (e.g. `let weighted = 0; for (...) weighted += ev.score(1.05)`):
        // preserves `reg_f64[acc] = true` across loop headers so `emit_f64_binop_hot` emits straight-line
        // `fmask = 3` (2-insn tag check + `addsd`, with cold fallback cleanly handling iteration 0's `0`!).
        if has_loops && !float_known_pc.is_empty() {
            let mut float_written = vec![false; n_regs];
            let mut non_num_written = vec![false; n_regs];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
                    continue;
                }
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                for w in [w0, w1].into_iter().flatten() {
                    let wi = w as usize;
                    if wi >= n_regs {
                        continue;
                    }
                    let is_flt_w = (matches!(ins.op, Op::Add | Op::Sub | Op::Mul)
                        && float_known_pc[pc] != 0)
                        || ins.op == Op::Div
                        || inlined_ret_f64.get(pc).copied().unwrap_or(false);
                    if is_flt_w {
                        float_written[wi] = true;
                    } else if !matches!(ins.op, Op::LoadInt | Op::Move | Op::Add | Op::Sub | Op::Mul)
                        && !(ins.op == Op::LoadConst
                            && matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_))
                            ))
                    {
                        non_num_written[wi] = true;
                    }
                }
            }
            let mut float_accum = vec![false; n_regs];
            let mut any_accum = false;
            for r in 0..n_regs {
                if float_written[r]
                    && !non_num_written[r]
                    && !captured_locals[r]
                    && pin_map[r].is_none_or(|(_, rp)| rp != PinRepr::UnboxedI32)
                {
                    float_accum[r] = true;
                    any_accum = true;
                }
            }
            if any_accum {
                let mut reg_f64 = float_accum.clone();
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if is_jump_target[pc] {
                        reg_f64.copy_from_slice(&float_accum);
                    }
                    if skip_pc[pc] || fused_add_bitor.get(pc).copied().flatten().is_some() {
                        continue;
                    }
                    if inlined_ret_f64.get(pc).copied().unwrap_or(false) {
                        if (ins.dst as usize) < n_regs {
                            reg_f64[ins.dst as usize] = true;
                        }
                        continue;
                    }
                    match ins.op {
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
                        Op::Move => {
                            let v = (ins.a as usize) < n_regs && reg_f64[ins.a as usize];
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = v;
                            }
                        }
                        Op::LoadConst => {
                            let is_flt = matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_))
                            );
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = is_flt;
                            }
                        }
                        Op::Div => {
                            if (ins.dst as usize) < n_regs {
                                reg_f64[ins.dst as usize] = true;
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            for w in [w0, w1].into_iter().flatten() {
                                if (w as usize) < n_regs && !float_accum[w as usize] {
                                    reg_f64[w as usize] = false;
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Unified Loop-Invariant `Array` + `TypedArray` Data-Pointer Hoisting ----
        // Runs AFTER `inline_plan` so loops containing ONLY pure inlined calls (e.g.
        // `events[i]` + `ev.score(1.05)` in `06_shapes_polymorphic`) also hoist `events`!
        // Soundness: every cold slow path (incl. inline guard miss & inlined slow paths) calls
        // `emit_clear_cse_and_inline_on_slow`, which unconditionally zeroes ALL `ta_hoist_slots`!
        let mut ta_hoist_slots: Vec<TaHoistSlot> = Vec::new();
        let mut ta_hoist_pc: Vec<Option<u8>> = Vec::new();
        let mut ta_hoist_hdr_mask: Vec<u8> = Vec::new();
        if has_loops && (has_get_elem || has_set_elem) {
            ta_hoist_pc.resize(code_len, None);
            ta_hoist_hdr_mask.resize(code_len, 0u8);
            let mut sorted_spans = loop_spans.clone();
            sorted_spans.sort_unstable_by_key(|&(h, b)| b.saturating_sub(h));
            for (hdr, back) in sorted_spans {
                if ta_hoist_slots.len() >= MAX_TA_HOIST_SLOTS
                    || fast_i32_add_loops.get(hdr).copied().flatten().is_some()
                    || fast_int_array_loops.get(hdr).copied().flatten().is_some()
                    || fast_ta_bit_loops.get(hdr).and_then(|o| o.as_ref()).is_some()
                    || fast_ta_f64_loops.get(hdr).and_then(|o| o.as_ref()).is_some()
                {
                    continue;
                }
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
                        | Op::LoadThis
                        | Op::GetGlobal
                        | Op::GetUpvalue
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
                        | Op::StrictNeqJumpFalse => true,
                        Op::LoadConst => matches!(
                            chunk.consts.get(lins.get_u32() as usize),
                            Some(Constant::Float(_) | Constant::Str(_))
                        ),
                        Op::GetElem | Op::SetElem => {
                            has_elem_op = true;
                            true
                        }
                        Op::Call | Op::CallThis => inline_plan.site_at_pc(lpc).is_some_and(|site| {
                            site.branches
                                .iter()
                                .all(|b| is_inline_branch_pure_for_cse(vm, b))
                        }),
                        _ => false,
                    };
                    if !ok {
                        call_free = false;
                        break;
                    }
                    let (w0, w1) = bb_cse::instr_written_regs(lins);
                    for d in [w0, w1].into_iter().flatten() {
                        let di = d as usize;
                        if di < n_regs {
                            written_in_loop[di] = true;
                        }
                    }
                }
                if !call_free || !has_elem_op {
                    continue;
                }

                #[derive(Clone, Copy, PartialEq, Eq)]
                enum HoistKey {
                    Reg(u16),
                    Global(u32),
                }
                let mut loop_keys: Vec<(HoistKey, u8)> = Vec::new();
                let mut cur_def: Vec<Option<HoistKey>> = (0..n_regs)
                    .map(|r| {
                        (!written_in_loop[r] && !captured_locals[r])
                            .then_some(HoistKey::Reg(r as u16))
                    })
                    .collect();
                for lpc in hdr..=back {
                    if lpc > hdr && is_jump_target[lpc] {
                        for r in 0..n_regs {
                            cur_def[r] = (!written_in_loop[r] && !captured_locals[r])
                                .then_some(HoistKey::Reg(r as u16));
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
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(lins);
                            for d in [w0, w1].into_iter().flatten() {
                                if (d as usize) < n_regs {
                                    cur_def[d as usize] = None;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Helper: collect all fast-loop PC ranges `[hdr..=back]` so downstream passes never overlap them.
        let mut fast_loop_ranges: Vec<(usize, usize)> = Vec::new();
        if has_loops {
            for &(hdr, back) in &loop_spans {
                if fast_i32_add_loops.get(hdr).copied().flatten().is_some()
                    || fast_int_array_loops.get(hdr).copied().flatten().is_some()
                    || fast_ta_bit_loops.get(hdr).and_then(|o| o.as_ref()).is_some()
                    || fast_ta_f64_loops.get(hdr).and_then(|o| o.as_ref()).is_some()
                {
                    fast_loop_ranges.push((hdr, back));
                }
            }
        }
        let in_fast_loop = |pc: usize| -> bool {
            fast_loop_ranges.iter().any(|&(h, b)| pc >= h && pc <= b)
        };

        // ---- 2..3-Way Receiver Shape-Splitting Diamond Planner (`bb_cse`) ----
        let shape_split_regions: Vec<ShapeSplitRegion> = if has_loops
            && !has_handlers
            && !chunk.is_class_ctor
            && !chunk.is_derived_ctor
        {
            let fb_slice = vm
                .call_feedback
                .get(chunk_idx)
                .map_or(&[][..], Vec::as_slice);
            bb_cse::plan_receiver_shape_splits(&chunk.code, &chunk.prop_ics, fb_slice)
                .into_iter()
                .filter(|r| {
                    if r.start_pc >= r.end_pc || r.end_pc > code_len || r.shape_count < 2 {
                        return false;
                    }
                    if (r.recv_reg as usize) >= n_regs || captured_locals[r.recv_reg as usize] {
                        return false;
                    }
                    if skip_pc[r.start_pc] || (r.end_pc < code_len && skip_pc[r.end_pc]) {
                        return false;
                    }
                    if fast_loop_ranges
                        .iter()
                        .any(|&(h, b)| r.start_pc <= b && h < r.end_pc)
                    {
                        return false;
                    }
                    for pc in r.start_pc..r.end_pc {
                        if ta_hoist_hdr_mask.get(pc).copied().unwrap_or(0) != 0
                            || matches!(
                                chunk.code[pc].op,
                                Op::IterInit
                                    | Op::IterNext
                                    | Op::IterClose
                                    | Op::CreateClosure
                                    | Op::CloseUpvalues
                            )
                        {
                            return false;
                        }
                    }
                    // Ensure no fused GetProp/CallThis inline pair straddles `[start_pc, end_pc)`.
                    for site in &inline_plan.sites {
                        if let Some(gpc) = site.fused_get_prop_pc {
                            let c_in = site.call_pc >= r.start_pc && site.call_pc < r.end_pc;
                            let g_in = gpc >= r.start_pc && gpc < r.end_pc;
                            if c_in != g_in {
                                return false;
                            }
                        }
                    }
                    // Ensure all dominant shapes are clean non-accessor shapes.
                    for k in 0..(r.shape_count as usize) {
                        let sh_id = r.shapes[k];
                        let ok = vm
                            .heap
                            .shapes
                            .shapes
                            .get(sh_id as usize)
                            .is_some_and(|sh| !sh.has_own_accessor);
                        if !ok {
                            return false;
                        }
                    }
                    true
                })
                .collect()
        } else {
            Vec::new()
        };
        let in_shape_split = |pc: usize| -> bool {
            shape_split_regions
                .iter()
                .any(|r| pc >= r.start_pc && pc < r.end_pc)
        };

        // ---- Local SROA Planner (`micro_inline::plan_local_sroa_for_chunk`: `{ value, issues }`) ----
        let mut sroa_slots: Vec<SroaSlotInfo> = Vec::new();
        let mut sroa_pc_actions: Vec<SroaPcAction> = Vec::new();
        let mut sroa_inlined_calls: Vec<(usize, SroaInlinedCallPlan)> = Vec::new();
        let mut virtual_match_or_sroa_live_pcs: Vec<bool> = vec![false; code_len];
        let mut sroa_extra_regs: usize = 0;
        let inline_end_reg = frame_regs + inline_plan.extra_frame_regs;
        if has_new_obj_lit && !has_handlers && !chunk.is_class_ctor && !chunk.is_derived_ctor {
            let sroa_plan = micro_inline::plan_local_sroa_for_chunk(vm, chunk, &inline_plan);
            if !sroa_plan.candidates.is_empty() {
                sroa_pc_actions.resize(code_len, SroaPcAction::None);
            }
            for cand in &sroa_plan.candidates {
                let SroaAllocKind::LocalLiteral {
                    site_idx,
                    base_reg,
                    field_count,
                } = cand.kind
                else {
                    continue;
                };
                if field_count == 0 || field_count > 4 {
                    continue;
                }
                if (cand.obj_reg as usize) >= n_regs || captured_locals[cand.obj_reg as usize] {
                    continue;
                }
                if (cand.alloc_pc..cand.end_pc.min(code_len))
                    .any(|p| chunk.code[p].op == Op::CreateClosure)
                {
                    continue;
                }
                let Some(site_keys) = chunk.obj_site_keys_opt(site_idx as usize) else {
                    continue;
                };
                if site_keys.len() != field_count as usize {
                    continue;
                }
                // Reject duplicate keys in the object literal.
                let mut distinct_keys = true;
                for i in 0..site_keys.len() {
                    for j in (i + 1)..site_keys.len() {
                        if site_keys[i] == site_keys[j] {
                            distinct_keys = false;
                            break;
                        }
                    }
                }
                if !distinct_keys {
                    continue;
                }
                if cand.prop_ops.iter().any(|p| p.field_slot.is_none()) {
                    continue;
                }
                // Guarantee SROA object is never live across a GC safepoint backedge!
                if loop_spans
                    .iter()
                    .any(|&(_, b)| b >= cand.alloc_pc && b < cand.end_pc)
                {
                    continue;
                }
                if inline_end_reg + sroa_extra_regs + (field_count as usize) + 1 > MAX_LOOP_REGS {
                    continue;
                }
                // Collect exact unambiguous alias `Op::Move` PCs via mini forward walk.
                let Some(alias_move_pcs) =
                    collect_sroa_alias_move_pcs(&chunk.code, cand.alloc_pc, cand.end_pc, cand.obj_reg)
                else {
                    continue;
                };
                if alias_move_pcs.iter().any(|&mpc| {
                    let d = chunk.code[mpc].dst as usize;
                    d >= n_regs || captured_locals[d]
                }) {
                    continue;
                }
                // Verify zero conflicts with existing fusions, splits, fast loops, or prior SROAs.
                let mut conflict = skip_pc[cand.alloc_pc]
                    || fused_add_bitor.get(cand.alloc_pc).copied().flatten().is_some()
                    || in_fast_loop(cand.alloc_pc)
                    || in_shape_split(cand.alloc_pc)
                    || !matches!(sroa_pc_actions[cand.alloc_pc], SroaPcAction::None);
                for &mpc in &alias_move_pcs {
                    if skip_pc[mpc]
                        || in_fast_loop(mpc)
                        || in_shape_split(mpc)
                        || !matches!(sroa_pc_actions[mpc], SroaPcAction::None)
                    {
                        conflict = true;
                    }
                }
                for p in &cand.prop_ops {
                    if skip_pc[p.pc]
                        || in_fast_loop(p.pc)
                        || in_shape_split(p.pc)
                        || inline_plan.is_fused_get_prop(p.pc)
                        || !matches!(sroa_pc_actions[p.pc], SroaPcAction::None)
                    {
                        conflict = true;
                    }
                }
                for e in &cand.cold_escapes {
                    if skip_pc[e.pc]
                        || in_fast_loop(e.pc)
                        || in_shape_split(e.pc)
                        || !matches!(sroa_pc_actions[e.pc], SroaPcAction::None)
                    {
                        conflict = true;
                    }
                }
                for ic in &cand.inlined_calls {
                    if skip_pc[ic.call_pc]
                        || in_fast_loop(ic.call_pc)
                        || in_shape_split(ic.call_pc)
                        || !matches!(sroa_pc_actions[ic.call_pc], SroaPcAction::None)
                        || sroa_inlined_calls.iter().any(|&(cpc, _)| cpc == ic.call_pc)
                    {
                        conflict = true;
                    }
                }
                if conflict {
                    continue;
                }

                let sroa_idx = sroa_slots.len() as u16;
                let scalar_base = (inline_end_reg + sroa_extra_regs) as u16;
                let mat_slot = scalar_base + (field_count as u16);
                sroa_extra_regs += (field_count as usize) + 1;
                let mut keys = [atoms::LENGTH; 4];
                for (ki, &a) in site_keys.iter().enumerate().take(4) {
                    keys[ki] = a;
                }
                sroa_slots.push(SroaSlotInfo {
                    alloc_pc: cand.alloc_pc,
                    site_idx,
                    field_count,
                    scalar_base,
                    mat_slot,
                    obj_reg: cand.obj_reg,
                    keys,
                });
                sroa_pc_actions[cand.alloc_pc] = SroaPcAction::Alloc {
                    sroa_idx,
                    base_reg,
                    field_count,
                    obj_reg: cand.obj_reg,
                };
                for mpc in alias_move_pcs {
                    sroa_pc_actions[mpc] = SroaPcAction::AliasMove;
                }
                for p in &cand.prop_ops {
                    let slot = p.field_slot.unwrap();
                    sroa_pc_actions[p.pc] = if p.is_set {
                        SroaPcAction::SetField {
                            sroa_idx,
                            field_slot: slot,
                            val_reg: p.val_reg,
                        }
                    } else {
                        SroaPcAction::GetField {
                            sroa_idx,
                            field_slot: slot,
                            dst: p.val_reg,
                        }
                    };
                }
                for e in &cand.cold_escapes {
                    sroa_pc_actions[e.pc] = SroaPcAction::ColdMaterializeAndExit {
                        sroa_idx,
                        is_throw: chunk.code[e.pc].op == Op::Throw,
                    };
                }
                for ic in &cand.inlined_calls {
                    sroa_inlined_calls.push((
                        ic.call_pc,
                        SroaInlinedCallPlan {
                            sroa_idx,
                            param_idx: ic.param_idx,
                        },
                    ));
                }
                for p in cand.alloc_pc..cand.end_pc.min(code_len) {
                    virtual_match_or_sroa_live_pcs[p] = true;
                }
            }
        }

        // ---- Multi-Site Non-Escaping `VirtualMatch` (`re.exec(s)` Spans Fusion — Marked/YAML/Log!) ----
        let mut no_gc_safepoint_hdrs: Vec<usize> = Vec::new();
        let virtual_matches = if !has_handlers && has_call_this {
            analyze_virtual_matches(
                vm,
                chunk,
                n_regs,
                &is_jump_target,
                &loop_spans,
                &skip_pc,
                &fused_add_bitor,
                &reg_read_count,
                &captured_locals,
                &fast_iter_slot,
                &pin_map,
                &inline_plan,
                &sroa_pc_actions,
                &shape_split_regions,
                &fast_loop_ranges,
                &mut no_gc_safepoint_hdrs,
                &mut virtual_match_or_sroa_live_pcs,
            )
        } else {
            Vec::new()
        };

        // ---- Zero-Alloc `Object.keys(obj)` Stack Cursor + `obj[k]` Direct Slot Load (`walkAst`, `analyzeAst`, `immer`, `superjson`) ----
        let mut vkeys_val_loads: Vec<Option<VKeysValLoad>> = Vec::new();
        let virtual_obj_keys = if !has_handlers && has_call_this && get_prop_count > 0 {
            analyze_virtual_obj_keys(
                vm,
                chunk,
                n_regs,
                &is_jump_target,
                &loop_spans,
                &skip_pc,
                &fused_add_bitor,
                &reg_read_count,
                &captured_locals,
                &fast_iter_slot,
                &pin_map,
                &inline_plan,
                &sroa_pc_actions,
                &shape_split_regions,
                &fast_loop_ranges,
                &virtual_matches,
                &mut vkeys_val_loads,
                &mut no_gc_safepoint_hdrs,
            )
        } else {
            Vec::new()
        };

        // ---- Unboxed `Math.floor(x / C)` & `Math.floor(x * C)` Fusion (`20_typescript_real_service`) ----
        let mut fused_math_floor: Vec<Option<FusedMathFloor>> = Vec::new();
        if has_call_this && has_div_or_mul && vm.orig_math_floor_oid != INVALID_OBJ {
            let mut pc = 0usize;
            while pc + 1 < code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let ok_op = matches!(i0.op, Op::Div | Op::Mul)
                    && i1.op == Op::CallThis
                    && i1.flags == 1
                    && !is_jump_target[pc + 1]
                    && i0.dst == i1.b.wrapping_add(1)
                    && !skip_pc[pc]
                    && !skip_pc[pc + 1]
                    && fused_add_bitor.get(pc).copied().flatten().is_none()
                    && !in_fast_loop(pc)
                    && !in_fast_loop(pc + 1)
                    && !in_shape_split(pc)
                    && !in_shape_split(pc + 1)
                    && matches!(
                        sroa_pc_actions.get(pc).copied().unwrap_or(SroaPcAction::None),
                        SroaPcAction::None
                    )
                    && matches!(
                        sroa_pc_actions.get(pc + 1).copied().unwrap_or(SroaPcAction::None),
                        SroaPcAction::None
                    )
                    && inline_plan.site_at_pc(pc + 1).is_none()
                    && virtual_matches.iter().all(|vm_p| {
                        vm_p.exec_pc != pc + 1
                            && !vm_p.skip_pcs[pc]
                            && !vm_p.skip_pcs[pc + 1]
                            && vm_p.uses_at_pc[pc].is_none()
                            && vm_p.uses_at_pc[pc + 1].is_none()
                    });
                if ok_op {
                    let tmp = i0.dst;
                    let tmp_ok = (tmp as usize) < n_regs
                        && !captured_locals[tmp as usize]
                        && (tmp == i1.dst
                            || reg_read_count[tmp as usize] == 1
                            || is_reg_dead_after_pc(&chunk.code, pc + 2, tmp, usize::MAX));
                    if tmp_ok
                        && detect_inline_math_in_chunk(
                            vm,
                            chunk,
                            &is_jump_target,
                            pc + 1,
                            true,
                            i1.a,
                            1,
                        ) == Some(InlineMathKind::Floor)
                    {
                        if fused_math_floor.is_empty() {
                            fused_math_floor.resize(code_len, None);
                        }
                        fused_math_floor[pc] = Some(FusedMathFloor {
                            arith_op: i0.op,
                            a: i0.a,
                            b: i0.b,
                            call_pc: pc + 1,
                            fn_reg: i1.a,
                            recv_reg: i1.b,
                            dst: i1.dst,
                            tmp_reg: tmp,
                        });
                        skip_pc[pc + 1] = true;
                        pc += 2;
                        continue;
                    }
                }
                pc += 1;
            }
        }

        // ---- Wave 3 Peepholes: Switch Jump Tables, Fused `/re/.test(s)`, & Fused `[...str].length` ----
        // Precompute O(1) `blocked_w3` bitmap ONCE (eliminates O(N*K) closure scans on every PC!).
        let need_w3 = (has_strict_eq && code_len >= 8)
            || (has_regexp_const && has_call_this && code_len >= 3)
            || (has_array_spread && code_len >= 3)
            || (has_call_this && get_prop_count > 0 && code_len >= 2)
            || (has_sync_iter_init && has_handlers && code_len >= 12);
        let mut blocked_w3 = if need_w3 {
            let mut b = vec![false; code_len];
            for &(h, end) in &fast_loop_ranges {
                for p in h..=end.min(code_len.saturating_sub(1)) {
                    b[p] = true;
                }
            }
            for r in &shape_split_regions {
                for p in r.start_pc..r.end_pc.min(code_len) {
                    b[p] = true;
                }
            }
            for (p, act) in sroa_pc_actions.iter().enumerate() {
                if !matches!(act, SroaPcAction::None) {
                    b[p] = true;
                }
            }
            for (p, x) in fused_add_bitor.iter().enumerate() {
                if x.is_some() {
                    b[p] = true;
                }
            }
            for (p, x) in fused_math_floor.iter().enumerate() {
                if x.is_some() {
                    b[p] = true;
                }
            }
            for s in &inline_plan.sites {
                if s.call_pc < code_len {
                    b[s.call_pc] = true;
                }
            }
            for &gpc in &inline_plan.fused_get_prop_pcs {
                if gpc < code_len {
                    b[gpc] = true;
                }
            }
            for v in &virtual_matches {
                if v.exec_pc < code_len {
                    b[v.exec_pc] = true;
                }
                for p in 0..code_len {
                    if v.skip_pcs[p] || v.uses_at_pc[p].is_some() {
                        b[p] = true;
                    }
                }
            }
            for vk in &virtual_obj_keys {
                if vk.call_pc < code_len {
                    b[vk.call_pc] = true;
                }
                for p in 0..code_len {
                    if vk.skip_pcs[p] || vk.uses_at_pc[p].is_some() {
                        b[p] = true;
                    }
                }
            }
            for (p, vl) in vkeys_val_loads.iter().enumerate() {
                if vl.is_some() {
                    b[p] = true;
                }
            }
            b
        } else {
            Vec::new()
        };
        let is_free_for_w3 = |p: usize, skip_pc: &[bool], blocked_w3: &[bool]| -> bool {
            !skip_pc[p] && !blocked_w3[p]
        };
        let mut dead_cache = DeadAtCache::new(&chunk.code);

        // 1. Dense / Outlier-Clustered Integer `switch` Jump Tables (`>= 5` cases, `span <= 256`
        //    + up to 8 sparse outliers) & O(1) Interned-String `switch` Hash Jump Tables!
        let mut int_switches: Vec<Option<IntSwitchPlan>> = Vec::new();
        let mut str_switches: Vec<StrSwitchPlan> = Vec::new();
        let mut prop_switches: Vec<PropSwitchPlan> = Vec::new();
        if has_strict_eq && code_len >= 8 {
            let mut pc = 0usize;
            while pc + 6 < code_len {
                if !is_free_for_w3(pc, &skip_pc, &blocked_w3) {
                    pc += 1;
                    continue;
                }
                let first = chunk.code[pc];
                let is_int_kind = first.op == Op::LoadInt;
                let is_str_kind = first.op == Op::LoadConst
                    && matches!(
                        chunk.consts.get(first.get_u32() as usize),
                        Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN
                    );
                if !is_int_kind && !is_str_kind {
                    pc += 1;
                    continue;
                }

                let mut cur = pc;
                let mut disc_reg: Option<u16> = None;
                let mut int_cases: Vec<(i32, usize)> = Vec::new();
                let mut str_cases: Vec<(u32, usize)> = Vec::new();
                let mut scratch_regs: Vec<u16> = Vec::new();
                while cur + 1 < code_len {
                    if cur > pc && is_jump_target[cur] {
                        break;
                    }
                    if !is_free_for_w3(cur, &skip_pc, &blocked_w3) {
                        break;
                    }
                    let ld = chunk.code[cur];
                    let tmp = ld.dst;
                    let key_int: Option<i32> = if is_int_kind && ld.op == Op::LoadInt {
                        Some(ld.get_i32())
                    } else {
                        None
                    };
                    let key_str: Option<u32> = if is_str_kind && ld.op == Op::LoadConst {
                        let ci = ld.get_u32();
                        matches!(
                            chunk.consts.get(ci as usize),
                            Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN
                        )
                        .then_some(ci)
                    } else {
                        None
                    };
                    if key_int.is_none() && key_str.is_none() {
                        break;
                    }
                    if is_jump_target[cur + 1] || !is_free_for_w3(cur + 1, &skip_pc, &blocked_w3) {
                        break;
                    }
                    let i1 = chunk.code[cur + 1];
                    let matched_step: Option<(u16, usize, usize, Option<u16>)> =
                        if i1.op == Op::StrictNeqJumpFalse {
                            let d = if i1.a == tmp && i1.dst != tmp {
                                Some(i1.dst)
                            } else if i1.dst == tmp && i1.a != tmp {
                                Some(i1.a)
                            } else {
                                None
                            };
                            d.map(|dr| (dr, i1.b as usize, 2, None))
                        } else if i1.op == Op::StrictEq
                            && cur + 2 < code_len
                            && !is_jump_target[cur + 2]
                            && is_free_for_w3(cur + 2, &skip_pc, &blocked_w3)
                        {
                            let i2 = chunk.code[cur + 2];
                            let cmp_r = i1.dst;
                            if i2.op == Op::JumpIfTrue && i2.dst == cmp_r {
                                let d = if i1.b == tmp && i1.a != tmp {
                                    Some(i1.a)
                                } else if i1.a == tmp && i1.b != tmp {
                                    Some(i1.b)
                                } else {
                                    None
                                };
                                d.filter(|&dr| cmp_r != dr)
                                    .map(|dr| (dr, i2.get_u32() as usize, 3, Some(cmp_r)))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let Some((dr, tgt, step_len, cmp_r_opt)) = matched_step else {
                        break;
                    };
                    if let Some(prev_dr) = disc_reg {
                        if prev_dr != dr {
                            break;
                        }
                    } else {
                        disc_reg = Some(dr);
                    }
                    if !scratch_regs.contains(&tmp) {
                        scratch_regs.push(tmp);
                    }
                    if let Some(cr) = cmp_r_opt {
                        if !scratch_regs.contains(&cr) {
                            scratch_regs.push(cr);
                        }
                    }
                    if let Some(k) = key_int {
                        int_cases.push((k, tgt));
                    } else if let Some(ci) = key_str {
                        str_cases.push((ci, tgt));
                    }
                    cur += step_len;
                    if int_cases.len() >= 256 || str_cases.len() >= 64 {
                        break;
                    }
                }

                let (default_pc, chain_end_pc) = if cur < code_len
                    && !is_jump_target[cur]
                    && chunk.code[cur].op == Op::Jump
                    && is_free_for_w3(cur, &skip_pc, &blocked_w3)
                {
                    (chunk.code[cur].get_u32() as usize, cur + 1)
                } else {
                    (cur, cur)
                };

                let mut valid_exits = |tgts: &[usize]| -> bool {
                    if default_pc < chain_end_pc && default_pc >= pc {
                        return false;
                    }
                    if default_pc >= code_len {
                        return false;
                    }
                    for &t in tgts {
                        if t >= code_len || (t >= pc && t < chain_end_pc) {
                            return false;
                        }
                    }
                    for &sr in &scratch_regs {
                        if (sr as usize) >= n_regs || captured_locals[sr as usize] {
                            return false;
                        }
                        if !dead_cache.is_dead_at(default_pc, sr) {
                            return false;
                        }
                        for &t in tgts {
                            if !dead_cache.is_dead_at(t, sr) {
                                return false;
                            }
                        }
                    }
                    true
                };

                if is_int_kind && int_cases.len() >= 5 {
                    let dr = disc_reg.unwrap();
                    // Deduplicate keeping first occurrence of each key (JS switch first-match wins).
                    let mut uniq_cases: Vec<(i32, usize)> = Vec::with_capacity(int_cases.len());
                    for &(k, tgt) in &int_cases {
                        if !uniq_cases.iter().any(|&(pk, _)| pk == k) {
                            uniq_cases.push((k, tgt));
                        }
                    }
                    if uniq_cases.len() >= 5 {
                        let mut sorted_keys: Vec<i32> =
                            uniq_cases.iter().map(|&(k, _)| k).collect();
                        sorted_keys.sort_unstable();
                        // Find largest dense cluster `sorted_keys[bi..=bj]` (`len >= 4`,
                        // `span <= 256`, `len * 8 >= span`) with `<= 8` remaining outliers!
                        let nk = sorted_keys.len();
                        let mut best_cluster: Option<(i32, i32, usize)> = None;
                        for i in 0..nk {
                            for j in (i + 3)..nk {
                                let c_min = sorted_keys[i];
                                let c_max = sorted_keys[j];
                                let c_span = (c_max as i64) - (c_min as i64) + 1;
                                if c_span > 256 {
                                    break;
                                }
                                let c_len = j - i + 1;
                                let n_outliers = nk - c_len;
                                if n_outliers <= 8
                                    && c_len * 8 >= (c_span as usize)
                                    && best_cluster.is_none_or(|(_, _, prev_len)| c_len > prev_len)
                                {
                                    best_cluster = Some((c_min, c_max, c_len));
                                }
                            }
                        }
                        if let Some((min_v, max_v, _)) = best_cluster {
                            let tgts_only: Vec<usize> =
                                uniq_cases.iter().map(|&(_, t)| t).collect();
                            if valid_exits(&tgts_only) {
                                let span = ((max_v as i64) - (min_v as i64) + 1) as usize;
                                let mut targets = vec![default_pc; span];
                                let mut outliers: Vec<(i32, usize)> = Vec::new();
                                for &(k, tgt) in &uniq_cases {
                                    if k >= min_v && k <= max_v {
                                        let idx = ((k as i64) - (min_v as i64)) as usize;
                                        targets[idx] = tgt;
                                    } else {
                                        outliers.push((k, tgt));
                                    }
                                }
                                if int_switches.is_empty() {
                                    int_switches.resize(code_len, None);
                                }
                                int_switches[pc] = Some(IntSwitchPlan {
                                    disc_reg: dr,
                                    min_val: min_v,
                                    max_val: max_v,
                                    default_pc,
                                    targets,
                                    outliers,
                                });
                                blocked_w3[pc] = true;
                                for sp in (pc + 1)..chain_end_pc {
                                    skip_pc[sp] = true;
                                }
                                pc = chain_end_pc;
                                continue;
                            }
                        }
                    }
                } else if is_str_kind && str_cases.len() >= 4 {
                    let dr = disc_reg.unwrap();
                    let mut uniq_cis: Vec<u32> = Vec::with_capacity(str_cases.len());
                    let mut uniq_tgts: Vec<usize> = Vec::with_capacity(str_cases.len());
                    for &(ci, tgt) in &str_cases {
                        let s: &str = match &chunk.consts[ci as usize] {
                            Constant::Str(s) => &**s,
                            _ => continue,
                        };
                        let dup = uniq_cis.iter().any(|&prev_ci| {
                            matches!(&chunk.consts[prev_ci as usize], Constant::Str(ps) if &**ps == s)
                        });
                        if !dup {
                            uniq_cis.push(ci);
                            uniq_tgts.push(tgt);
                        }
                    }
                    if uniq_cis.len() >= 4 && valid_exits(&uniq_tgts) {
                        str_switches.push(StrSwitchPlan {
                            start_pc: pc,
                            disc_reg: dr,
                            default_pc,
                            const_indices: uniq_cis,
                            targets: uniq_tgts,
                        });
                        blocked_w3[pc] = true;
                        for sp in (pc + 1)..chain_end_pc {
                            skip_pc[sp] = true;
                        }
                        pc = chain_end_pc;
                        continue;
                    }
                }
                pc += 1;
            }
        }

        // 1b. Self-healing O(1) Constant-Property / Enum `switch` Tables (`>= 4` arms):
        //     Matches `(GetUpvalue(uv) | GetGlobal(g)) -> GetProp(a) [-> GetProp(b)] ->
        //              (StrictNeqJumpFalse | StrictEq + JumpIfTrue)` chains (e.g. Acorn 22-arm
        //     `switch (this.type) { case tt._break: ... }`, TS `SyntaxKind` enum switches!).
        if has_strict_eq && get_prop_count >= 4 && code_len >= 12 {
            let mut pc = 0usize;
            while pc + 11 < code_len {
                if !is_free_for_w3(pc, &skip_pc, &blocked_w3) {
                    pc += 1;
                    continue;
                }
                let first = chunk.code[pc];
                let root_spec: Option<(bool, u16, u32)> = match first.op {
                    Op::GetUpvalue => Some((false, first.a, 0)),
                    Op::GetGlobal => Some((true, 0, first.get_u32())),
                    _ => None,
                };
                let Some((root_is_global, root_uv_idx, root_atom)) = root_spec else {
                    pc += 1;
                    continue;
                };

                let mut cur = pc;
                let mut disc_reg: Option<u16> = None;
                let mut mid_spec: Option<(u32, u16)> = None; // (u32::MAX, u16::MAX) for 1-level
                let mut leaf_atoms: Vec<u32> = Vec::new();
                let mut leaf_ic_indices: Vec<u16> = Vec::new();
                let mut targets: Vec<usize> = Vec::new();
                let mut scratch_regs: Vec<u16> = Vec::new();

                while cur + 2 < code_len {
                    if cur > pc && is_jump_target[cur] {
                        break;
                    }
                    if !is_free_for_w3(cur, &skip_pc, &blocked_w3) {
                        break;
                    }
                    let i0 = chunk.code[cur];
                    let root_ok = if root_is_global {
                        i0.op == Op::GetGlobal && i0.get_u32() == root_atom
                    } else {
                        i0.op == Op::GetUpvalue && i0.a == root_uv_idx
                    };
                    if !root_ok
                        || is_jump_target[cur + 1]
                        || !is_free_for_w3(cur + 1, &skip_pc, &blocked_w3)
                    {
                        break;
                    }
                    let r_root = i0.dst;
                    let i1 = chunk.code[cur + 1];
                    if i1.op != Op::GetProp || i1.a != r_root {
                        break;
                    }
                    let Some(ic1) = chunk.prop_ics.get(i1.b as usize) else {
                        break;
                    };
                    let r1 = i1.dst;
                    if is_jump_target[cur + 2] || !is_free_for_w3(cur + 2, &skip_pc, &blocked_w3) {
                        break;
                    }
                    let i2 = chunk.code[cur + 2];

                    // Helper to match `StrictNeqJumpFalse` or `StrictEq + JumpIfTrue` at `cmp_pc` against `val_reg`
                    let match_cmp = |cmp_pc: usize, val_reg: u16| -> Option<(u16, usize, usize, Option<u16>)> {
                        if cmp_pc >= code_len
                            || is_jump_target[cmp_pc]
                            || !is_free_for_w3(cmp_pc, &skip_pc, &blocked_w3)
                        {
                            return None;
                        }
                        let icmp = chunk.code[cmp_pc];
                        if icmp.op == Op::StrictNeqJumpFalse {
                            let dr = if icmp.a == val_reg && icmp.dst != val_reg {
                                Some(icmp.dst)
                            } else if icmp.dst == val_reg && icmp.a != val_reg {
                                Some(icmp.a)
                            } else {
                                None
                            }?;
                            Some((dr, icmp.b as usize, cmp_pc + 1 - cur, None))
                        } else if icmp.op == Op::StrictEq
                            && cmp_pc + 1 < code_len
                            && !is_jump_target[cmp_pc + 1]
                            && is_free_for_w3(cmp_pc + 1, &skip_pc, &blocked_w3)
                        {
                            let ij = chunk.code[cmp_pc + 1];
                            let cmp_r = icmp.dst;
                            if ij.op != Op::JumpIfTrue || ij.dst != cmp_r {
                                return None;
                            }
                            let dr = if icmp.b == val_reg && icmp.a != val_reg {
                                Some(icmp.a)
                            } else if icmp.a == val_reg && icmp.b != val_reg {
                                Some(icmp.b)
                            } else {
                                None
                            }?;
                            if dr == cmp_r {
                                return None;
                            }
                            Some((dr, ij.get_u32() as usize, cmp_pc + 2 - cur, Some(cmp_r)))
                        } else {
                            None
                        }
                    };

                    // Try 2-level (`i2 == Op::GetProp`) or 1-level (`i2 == StrictNeqJumpFalse / StrictEq`)
                    let arm_parsed: Option<(u32, u16, u32, u16, u16, usize, usize, Option<u16>, Option<u16>)> =
                        if i2.op == Op::GetProp && i2.a == r1 {
                            chunk.prop_ics.get(i2.b as usize).and_then(|ic2| {
                                let r2 = i2.dst;
                                let (dr, tgt, step_len, cmp_r_opt) = match_cmp(cur + 3, r2)?;
                                Some((
                                    ic1.atom.0,
                                    i1.b,
                                    ic2.atom.0,
                                    i2.b,
                                    dr,
                                    tgt,
                                    step_len,
                                    Some(r2),
                                    cmp_r_opt,
                                ))
                            })
                        } else {
                            match_cmp(cur + 2, r1).map(|(dr, tgt, step_len, cmp_r_opt)| {
                                (
                                    u32::MAX,
                                    u16::MAX,
                                    ic1.atom.0,
                                    i1.b,
                                    dr,
                                    tgt,
                                    step_len,
                                    None,
                                    cmp_r_opt,
                                )
                            })
                        };

                    let Some((m_atom, m_ic, l_atom, l_ic, dr, tgt, step_len, r2_opt, cmp_r_opt)) =
                        arm_parsed
                    else {
                        break;
                    };

                    if dr == r_root || dr == r1 || r2_opt == Some(dr) || cmp_r_opt == Some(dr) {
                        break;
                    }
                    if let Some(prev_dr) = disc_reg {
                        if prev_dr != dr {
                            break;
                        }
                    } else {
                        disc_reg = Some(dr);
                    }
                    if let Some((prev_m_atom, _)) = mid_spec {
                        if prev_m_atom != m_atom {
                            break;
                        }
                    } else {
                        mid_spec = Some((m_atom, m_ic));
                    }

                    for sr in [Some(r_root), Some(r1), r2_opt, cmp_r_opt].into_iter().flatten() {
                        if !scratch_regs.contains(&sr) {
                            scratch_regs.push(sr);
                        }
                    }
                    leaf_atoms.push(l_atom);
                    leaf_ic_indices.push(l_ic);
                    targets.push(tgt);
                    cur += step_len;
                    if targets.len() >= 128 {
                        break;
                    }
                }

                if targets.len() >= 4 {
                    let dr = disc_reg.unwrap();
                    if !scratch_regs.contains(&dr) {
                        let (default_pc, chain_end_pc) = if cur < code_len
                            && !is_jump_target[cur]
                            && chunk.code[cur].op == Op::Jump
                            && is_free_for_w3(cur, &skip_pc, &blocked_w3)
                        {
                            (chunk.code[cur].get_u32() as usize, cur + 1)
                        } else {
                            (cur, cur)
                        };
                        let mut exits_ok = !(default_pc < chain_end_pc && default_pc >= pc)
                            && default_pc < code_len
                            && targets
                                .iter()
                                .all(|&t| t < code_len && !(t >= pc && t < chain_end_pc));
                        if exits_ok {
                            for &sr in &scratch_regs {
                                if (sr as usize) >= n_regs
                                    || captured_locals[sr as usize]
                                    || !dead_cache.is_dead_at(default_pc, sr)
                                    || targets.iter().any(|&t| !dead_cache.is_dead_at(t, sr))
                                {
                                    exits_ok = false;
                                    break;
                                }
                            }
                        }
                        if exits_ok {
                            let (mid_atom, mid_ic_idx) = mid_spec.unwrap();
                            prop_switches.push(PropSwitchPlan {
                                start_pc: pc,
                                disc_reg: dr,
                                default_pc,
                                root_is_global,
                                root_uv_idx,
                                root_atom,
                                mid_atom,
                                mid_ic_idx,
                                leaf_atoms,
                                leaf_ic_indices,
                                targets,
                            });
                            blocked_w3[pc] = true;
                            for sp in (pc + 1)..chain_end_pc {
                                skip_pc[sp] = true;
                            }
                            pc = chain_end_pc;
                            continue;
                        }
                    }
                }
                pc += 1;
            }
        }

        // 2. Fused non-`/g,/y` `LoadConst(RegExp)` + `GetProp("test")` + `CallThis(1)` (0 allocs!)
        let mut fused_regexp_tests: Vec<Option<FusedRegExpTest>> = Vec::new();
        if has_regexp_const && has_call_this && code_len >= 3 {
            let mut pc = 0usize;
            while pc + 2 < code_len {
                if !is_free_for_w3(pc, &skip_pc, &blocked_w3) {
                    pc += 1;
                    continue;
                }
                let i0 = chunk.code[pc];
                if i0.op == Op::LoadConst {
                    let ci = i0.get_u32();
                    let non_stateful_re = matches!(
                        chunk.consts.get(ci as usize),
                        Some(Constant::RegExp(_, fl)) if !fl.contains('g') && !fl.contains('y')
                    );
                    let i1 = chunk.code[pc + 1];
                    if non_stateful_re
                        && !is_jump_target[pc + 1]
                        && is_free_for_w3(pc + 1, &skip_pc, &blocked_w3)
                        && i1.op == Op::GetProp
                        && i1.a == i0.dst
                        && i1.dst != i0.dst
                        && chunk
                            .prop_ics
                            .get(i1.b as usize)
                            .is_some_and(|ic| ic.atom == atoms::TEST)
                    {
                        let re_reg = i0.dst;
                        let fn_reg = i1.dst;
                        let ic_idx = i1.b;
                        let max_k = (pc + 6).min(code_len);
                        let mut found_call = None;
                        for k in (pc + 2)..max_k {
                            if is_jump_target[k] || !is_free_for_w3(k, &skip_pc, &blocked_w3) {
                                break;
                            }
                            let ik = chunk.code[k];
                            if ik.op == Op::CallThis
                                && ik.flags == 1
                                && ik.a == fn_reg
                                && ik.b == re_reg
                            {
                                found_call = Some((k, ik.dst));
                                break;
                            }
                            let pure_setup = matches!(
                                ik.op,
                                Op::Move
                                    | Op::LoadUndefined
                                    | Op::LoadNull
                                    | Op::LoadBool
                                    | Op::LoadInt
                                    | Op::LoadThis
                            ) || (ik.op == Op::LoadConst
                                && matches!(
                                    chunk.consts.get(ik.get_u32() as usize),
                                    Some(Constant::Float(_) | Constant::Str(_))
                                ));
                            if !pure_setup
                                || bb_cse::instr_writes_reg(ik, re_reg)
                                || bb_cse::instr_writes_reg(ik, fn_reg)
                                || bb_cse::instr_reads_reg(ik, re_reg)
                                || bb_cse::instr_reads_reg(ik, fn_reg)
                            {
                                break;
                            }
                        }
                        if let Some((call_pc, dst)) = found_call {
                            let str_reg = re_reg.wrapping_add(1);
                            let regs_ok = (re_reg as usize) < n_regs
                                && (fn_reg as usize) < n_regs
                                && (str_reg as usize) < n_regs
                                && !captured_locals[re_reg as usize]
                                && !captured_locals[fn_reg as usize]
                                && (re_reg == dst
                                    || is_reg_dead_after_pc(
                                        &chunk.code,
                                        call_pc + 1,
                                        re_reg,
                                        usize::MAX,
                                    ))
                                && (fn_reg == dst
                                    || is_reg_dead_after_pc(
                                        &chunk.code,
                                        call_pc + 1,
                                        fn_reg,
                                        usize::MAX,
                                    ));
                            if regs_ok {
                                if fused_regexp_tests.is_empty() {
                                    fused_regexp_tests.resize(code_len, None);
                                }
                                fused_regexp_tests[call_pc] = Some(FusedRegExpTest {
                                    const_ci: ci,
                                    re_reg,
                                    fn_reg,
                                    str_reg,
                                    ic_idx,
                                    dst,
                                });
                                blocked_w3[call_pc] = true;
                                skip_pc[pc] = true;
                                skip_pc[pc + 1] = true;
                                pc = call_pc + 1;
                                continue;
                            }
                        }
                    }
                }
                pc += 1;
            }
        }

        // 3. Fused `[...str].length` (`NewArray(0)` + `ArraySpread(arr, src)` + `GetLength`/`GetProp("length")`)
        let mut fused_spread_str_len: Vec<Option<FusedSpreadStrLen>> = Vec::new();
        if has_array_spread && code_len >= 3 {
            let mut pc = 0usize;
            while pc + 2 < code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let i2 = chunk.code[pc + 2];
                if i0.op == Op::NewArray
                    && i0.b == 0
                    && !is_jump_target[pc + 1]
                    && !is_jump_target[pc + 2]
                    && i1.op == Op::ArraySpread
                    && i1.dst == i0.dst
                    && i1.a != i0.dst
                    && is_free_for_w3(pc, &skip_pc, &blocked_w3)
                    && is_free_for_w3(pc + 1, &skip_pc, &blocked_w3)
                    && is_free_for_w3(pc + 2, &skip_pc, &blocked_w3)
                {
                    let len_ic: Option<Option<u16>> = if i2.op == Op::GetLength && i2.a == i0.dst {
                        Some(None)
                    } else if i2.op == Op::GetProp
                        && i2.a == i0.dst
                        && chunk
                            .prop_ics
                            .get(i2.b as usize)
                            .is_some_and(|ic| ic.atom == atoms::LENGTH)
                    {
                        Some(Some(i2.b))
                    } else {
                        None
                    };
                    if let Some(get_prop_ic) = len_ic {
                        let arr_reg = i0.dst;
                        if (arr_reg as usize) < n_regs
                            && !captured_locals[arr_reg as usize]
                            && (i2.dst == arr_reg
                                || is_reg_dead_after_pc(&chunk.code, pc + 3, arr_reg, usize::MAX))
                        {
                            if fused_spread_str_len.is_empty() {
                                fused_spread_str_len.resize(code_len, None);
                            }
                            fused_spread_str_len[pc] = Some(FusedSpreadStrLen {
                                arr_reg,
                                src_reg: i1.a,
                                dst: i2.dst,
                                get_prop_ic,
                            });
                            blocked_w3[pc] = true;
                            skip_pc[pc + 1] = true;
                            skip_pc[pc + 2] = true;
                            pc += 3;
                            continue;
                        }
                    }
                }
                pc += 1;
            }
        }

        // 4. Fused `GetProp(str, "charCodeAt") + CallThis(1)` (eliminates `TAG_STR -> get_prop_thunk`
        //    and `LoopCallIcCell` completely on `fnv1a`, `acorn`, `yaml`, `marked`!)
        let mut fused_char_code_at: Vec<Option<FusedCharCodeAt>> = Vec::new();
        let char_code_at_clean = has_call_this
            && get_prop_count > 0
            && vm.orig_str_char_code_at_oid != INVALID_OBJ
            && vm.interner.lookup("charCodeAt").is_some_and(|cca_atom| {
                resolve_str_proto_native_clean(vm, cca_atom)
                    .is_some_and(|(bits, _)| bits == Value::from_obj_id(vm.orig_str_char_code_at_oid).bits())
            });
        if char_code_at_clean && code_len >= 2 {
            let cca_atom = vm.interner.lookup("charCodeAt").unwrap();
            let mut pc = 0usize;
            while pc + 1 < code_len {
                let i0 = chunk.code[pc];
                if i0.op == Op::GetProp
                    && i0.dst != i0.a
                    && is_free_for_w3(pc, &skip_pc, &blocked_w3)
                    && chunk
                        .prop_ics
                        .get(i0.b as usize)
                        .is_some_and(|ic| ic.atom == cca_atom)
                {
                    let fn_reg = i0.dst;
                    let str_reg = i0.a;
                    let ic_idx = i0.b;
                    let max_k = (pc + 6).min(code_len);
                    let mut found_call = None;
                    for k in (pc + 1)..max_k {
                        if is_jump_target[k] || !is_free_for_w3(k, &skip_pc, &blocked_w3) {
                            break;
                        }
                        let ik = chunk.code[k];
                        if ik.op == Op::CallThis
                            && ik.flags == 1
                            && ik.a == fn_reg
                            && ik.b == str_reg
                        {
                            found_call = Some((k, ik.dst));
                            break;
                        }
                        let pure_setup = matches!(
                            ik.op,
                            Op::Move
                                | Op::LoadUndefined
                                | Op::LoadNull
                                | Op::LoadBool
                                | Op::LoadInt
                                | Op::LoadThis
                        ) || (ik.op == Op::LoadConst
                            && matches!(
                                chunk.consts.get(ik.get_u32() as usize),
                                Some(Constant::Float(_) | Constant::Str(_))
                            ));
                        if !pure_setup
                            || bb_cse::instr_writes_reg(ik, str_reg)
                            || bb_cse::instr_writes_reg(ik, fn_reg)
                            || bb_cse::instr_reads_reg(ik, fn_reg)
                        {
                            break;
                        }
                    }
                    if let Some((call_pc, dst)) = found_call {
                        let arg_reg = str_reg.wrapping_add(1);
                        let regs_ok = (fn_reg as usize) < n_regs
                            && (str_reg as usize) < n_regs
                            && (arg_reg as usize) < n_regs
                            && !captured_locals[fn_reg as usize]
                            && !captured_locals[str_reg as usize]
                            && (fn_reg == dst || dead_cache.is_dead_at(call_pc + 1, fn_reg));
                        if regs_ok {
                            if fused_char_code_at.is_empty() {
                                fused_char_code_at.resize(code_len, None);
                            }
                            fused_char_code_at[call_pc] = Some(FusedCharCodeAt {
                                get_pc: pc,
                                str_reg,
                                fn_reg,
                                arg_reg,
                                ic_idx,
                                dst,
                            });
                            blocked_w3[call_pc] = true;
                            skip_pc[pc] = true;
                            pc = call_pc + 1;
                            continue;
                        }
                    }
                }
                pc += 1;
            }
        }

        // 5. Zero-alloc Dense-Array Destructuring (`const [a, b, ...] = arr`, 1..=4 bindings):
        //    Pattern: `IterInit iter, src; LoadBool done, false; PushHandler err, catch, 0xFFFF;
        //              k * (LoadUndefined tmp; JumpIfTrue done -> +2; IterNext tmp, iter, done; Move dst_j, tmp);
        //              PopHandler; IterClose(0); Jump -> after; IterClose(1); Throw err`
        let mut fast_array_destructs: Vec<Option<FastArrayDestruct>> = Vec::new();
        if has_sync_iter_init && has_handlers && code_len >= 12 {
            let mut ext_in_count = vec![0u32; code_len];
            for &ins in &chunk.code {
                if let Some(t) = jump_target(ins) {
                    if t < code_len {
                        ext_in_count[t] = ext_in_count[t].saturating_add(1);
                    }
                }
                if ins.op == Op::PushHandler {
                    if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                        ext_in_count[ins.a as usize] = ext_in_count[ins.a as usize].saturating_add(1);
                    }
                    if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                        ext_in_count[ins.b as usize] = ext_in_count[ins.b as usize].saturating_add(1);
                    }
                }
            }
            let mut pc = 0usize;
            while pc + 12 <= code_len {
                let i0 = chunk.code[pc];
                let i1 = chunk.code[pc + 1];
                let i2 = chunk.code[pc + 2];
                if i0.op == Op::IterInit
                    && i0.flags == 0
                    && i1.op == Op::LoadBool
                    && i1.flags == 0
                    && i2.op == Op::PushHandler
                    && i2.a != 0xFFFF
                    && i2.b == 0xFFFF
                    && ext_in_count[pc + 1] == 0
                    && ext_in_count[pc + 2] == 0
                {
                    let iter_reg = i0.dst;
                    let src_reg = i0.a;
                    let done_reg = i1.dst;
                    let err_reg = i2.dst;
                    let catch_pc = i2.a as usize;
                    let mut dsts = [0u16; 4];
                    let mut tmps = [0u16; 4];
                    let mut k = 0usize;
                    let mut cur = pc + 3;
                    let valid = iter_reg != done_reg
                        && iter_reg != err_reg
                        && done_reg != err_reg
                        && (src_reg as usize) < n_regs
                        && (iter_reg as usize) < n_regs
                        && (done_reg as usize) < n_regs
                        && (err_reg as usize) < n_regs;
                    while valid && k < 4 && cur + 4 <= code_len {
                        let s0 = chunk.code[cur];
                        let s1 = chunk.code[cur + 1];
                        let s2 = chunk.code[cur + 2];
                        let s3 = chunk.code[cur + 3];
                        if s0.op == Op::LoadUndefined
                            && s1.op == Op::JumpIfTrue
                            && s1.dst == done_reg
                            && s1.get_u32() as usize == cur + 3
                            && s2.op == Op::IterNext
                            && s2.flags == 0
                            && s2.dst == s0.dst
                            && s2.a == iter_reg
                            && s2.b == done_reg
                            && s3.op == Op::Move
                            && s3.a == s0.dst
                            && ext_in_count[cur] == 0
                            && ext_in_count[cur + 1] == 0
                            && ext_in_count[cur + 2] == 0
                            && ext_in_count[cur + 3] == 1
                        {
                            tmps[k] = s0.dst;
                            dsts[k] = s3.dst;
                            k += 1;
                            cur += 4;
                        } else {
                            break;
                        }
                    }
                    if valid && k >= 1 && cur + 5 <= code_len && catch_pc == cur + 3 {
                        let t0 = chunk.code[cur];
                        let t1 = chunk.code[cur + 1];
                        let t2 = chunk.code[cur + 2];
                        let t3 = chunk.code[cur + 3];
                        let t4 = chunk.code[cur + 4];
                        let after_pc = cur + 5;
                        let tail_ok = t0.op == Op::PopHandler
                            && t1.op == Op::IterClose
                            && t1.flags == 0
                            && t1.a == iter_reg
                            && t1.b == done_reg
                            && t2.op == Op::Jump
                            && t2.get_u32() as usize == after_pc
                            && t3.op == Op::IterClose
                            && t3.flags == 1
                            && t3.a == iter_reg
                            && t3.b == done_reg
                            && t4.op == Op::Throw
                            && t4.a == err_reg
                            && ext_in_count[cur] == 0
                            && ext_in_count[cur + 1] == 0
                            && ext_in_count[cur + 2] == 0
                            && ext_in_count[cur + 3] == 1
                            && ext_in_count[cur + 4] == 0
                            && after_pc < code_len;
                        if tail_ok {
                            let mut regs_ok =
                                (pc..after_pc).all(|p| is_free_for_w3(p, &skip_pc, &blocked_w3));
                            for j in 0..k {
                                let d = dsts[j];
                                let di = d as usize;
                                if di >= n_regs
                                    || pin_map[di].is_some_and(|(_, r)| r == PinRepr::UnboxedI32)
                                    || d == iter_reg
                                    || d == done_reg
                                    || d == err_reg
                                {
                                    regs_ok = false;
                                }
                                let tmp = tmps[j];
                                if !dsts[..k].contains(&tmp)
                                    && !dead_cache.is_dead_at(after_pc, tmp)
                                {
                                    regs_ok = false;
                                }
                            }
                            if regs_ok
                                && dead_cache.is_dead_at(after_pc, iter_reg)
                                && dead_cache.is_dead_at(after_pc, done_reg)
                                && dead_cache.is_dead_at(after_pc, err_reg)
                            {
                                if fast_array_destructs.is_empty() {
                                    fast_array_destructs.resize(code_len, None);
                                }
                                fast_array_destructs[pc] = Some(FastArrayDestruct {
                                    src_reg,
                                    after_pc,
                                    count: k as u8,
                                    dsts,
                                });
                                pc = after_pc;
                                continue;
                            }
                        }
                    }
                }
                pc += 1;
            }
        }

        // 6. Fused `GetProp(m, "get"|"has"|"set"|"add") + CallThis(1|2)` (0 `GetProp`, 0 `LoopCallIcCell`,
        //    preserves `BB-ShapeCSE` on `ObjKind::Plain` across `Map.set` & `Set.add`!):
        let mut fused_map_set: Vec<Option<FusedMapSet>> = Vec::new();
        if has_call_this && get_prop_count > 0 && code_len >= 2 {
            let ms_atoms: [(Option<Atom>, FusedMapSetKind, u8); 4] = [
                (vm.interner.lookup("get"), FusedMapSetKind::Get, 1),
                (vm.interner.lookup("has"), FusedMapSetKind::Has, 1),
                (vm.interner.lookup("set"), FusedMapSetKind::MapSet, 2),
                (vm.interner.lookup("add"), FusedMapSetKind::SetAdd, 1),
            ];
            let active_ms: Vec<(Atom, FusedMapSetKind, u8)> = ms_atoms
                .into_iter()
                .filter_map(|(a_opt, kind, argc)| {
                    let a = a_opt?;
                    (check_fused_map_set_mask(vm, kind as u8) != 0).then_some((a, kind, argc))
                })
                .collect();
            if !active_ms.is_empty() {
                let map_sh = vm.heap.map_root_shape;
                let set_sh = vm.heap.set_root_shape;
                let map_glob = vm.interner.lookup("Map");
                let set_glob = vm.interner.lookup("Set");
                // Detect locals defined directly by `new Map(...)` / `new Set(...)` in this chunk
                // so OSR-on-first-call loops fuse even if an inner `if (!seen.has)` branch was cold!
                let mut local_map_set_reg = vec![false; n_regs];
                for wpc in 1..code_len {
                    let wi = chunk.code[wpc];
                    if wi.op == Op::Construct && (wi.dst as usize) < n_regs {
                        let prev = chunk.code[wpc - 1];
                        if prev.op == Op::GetGlobal && prev.dst == wi.a {
                            let ga = Atom(prev.get_u32());
                            if Some(ga) == map_glob || Some(ga) == set_glob {
                                local_map_set_reg[wi.dst as usize] = true;
                            }
                        }
                    } else if wi.op == Op::Move
                        && (wi.dst as usize) < n_regs
                        && (wi.a as usize) < n_regs
                        && local_map_set_reg[wi.a as usize]
                    {
                        local_map_set_reg[wi.dst as usize] = true;
                    }
                }
                let mut pc = 0usize;
                while pc + 1 < code_len {
                    let i0 = chunk.code[pc];
                    if i0.op == Op::GetProp
                        && i0.dst != i0.a
                        && is_free_for_w3(pc, &skip_pc, &blocked_w3)
                    {
                        let recv_is_local_ms =
                            (i0.a as usize) < n_regs && local_map_set_reg[i0.a as usize];
                        let matched_ms = chunk.prop_ics.get(i0.b as usize).and_then(|ic| {
                            // NEVER hijack `.get`/`.has`/`.set`/`.add` on user classes (`IdentityPool`
                            // in `R4_superjson`, `Zod`, `Marked`): require `PropIc` to have observed
                            // `map_root_shape` / `set_root_shape` exclusively (or `state == 0` on a
                            // local `new Map()`/`new Set()` register)!
                            let ic_is_map_or_set = match ic.state {
                                3 => ic.shape_id == map_sh || ic.shape_id == set_sh,
                                4 => {
                                    let n = (ic.pic_len as usize).min(ic.entries.len());
                                    n > 0
                                        && ic.entries[..n]
                                            .iter()
                                            .all(|e| e.shape_id == map_sh || e.shape_id == set_sh)
                                }
                                0 => recv_is_local_ms,
                                _ => false,
                            };
                            if !ic_is_map_or_set {
                                return None;
                            }
                            active_ms
                                .iter()
                                .find(|&&(a, _, _)| a == ic.atom)
                                .map(|&(_, kind, argc)| (kind, argc))
                        });
                        if let Some((kind, req_argc)) = matched_ms {
                            let fn_reg = i0.dst;
                            let recv_reg = i0.a;
                            let ic_idx = i0.b;
                            let max_k = (pc + 8).min(code_len);
                            let mut found_call = None;
                            for k in (pc + 1)..max_k {
                                if is_jump_target[k] || !is_free_for_w3(k, &skip_pc, &blocked_w3) {
                                    break;
                                }
                                let ik = chunk.code[k];
                                if ik.op == Op::CallThis
                                    && ik.flags == req_argc
                                    && ik.a == fn_reg
                                    && ik.b == recv_reg
                                {
                                    found_call = Some((k, ik.dst));
                                    break;
                                }
                                let pure_setup = matches!(
                                    ik.op,
                                    Op::Move
                                        | Op::LoadUndefined
                                        | Op::LoadNull
                                        | Op::LoadBool
                                        | Op::LoadInt
                                        | Op::LoadThis
                                ) || (ik.op == Op::LoadConst
                                    && matches!(
                                        chunk.consts.get(ik.get_u32() as usize),
                                        Some(Constant::Float(_) | Constant::Str(_))
                                    ));
                                if !pure_setup
                                    || bb_cse::instr_writes_reg(ik, recv_reg)
                                    || bb_cse::instr_writes_reg(ik, fn_reg)
                                    || bb_cse::instr_reads_reg(ik, fn_reg)
                                {
                                    break;
                                }
                            }
                            if let Some((call_pc, dst)) = found_call {
                                let arg0_reg = recv_reg.wrapping_add(1);
                                let arg1_reg = recv_reg.wrapping_add(2);
                                let args_in_bounds = (arg0_reg as usize) < n_regs
                                    && (req_argc < 2 || (arg1_reg as usize) < n_regs);
                                let regs_ok = (fn_reg as usize) < n_regs
                                    && (recv_reg as usize) < n_regs
                                    && args_in_bounds
                                    && !captured_locals[fn_reg as usize]
                                    && !captured_locals[recv_reg as usize]
                                    && (fn_reg == dst
                                        || dead_cache.is_dead_at(call_pc + 1, fn_reg));
                                if regs_ok {
                                    if fused_map_set.is_empty() {
                                        fused_map_set.resize(code_len, None);
                                    }
                                    fused_map_set[call_pc] = Some(FusedMapSet {
                                        get_pc: pc,
                                        recv_reg,
                                        fn_reg,
                                        arg0_reg,
                                        arg1_reg,
                                        ic_idx,
                                        dst,
                                        kind,
                                    });
                                    blocked_w3[call_pc] = true;
                                    skip_pc[pc] = true;
                                    pc = call_pc + 1;
                                    continue;
                                }
                            }
                        }
                    }
                    pc += 1;
                }
            }
        }

        // ---- Finalize `total_frame_regs`, extend `pin_map` / `may_be_u48`, & pin unused HW regs to hot inlined temps ----
        let total_frame_regs = frame_regs + inline_plan.extra_frame_regs + sroa_extra_regs;
        pin_map.resize(total_frame_regs.max(1), None);
        if any_u48 {
            may_be_u48.resize(total_frame_regs.max(1), false);
        }
        if pinned_len < 3 && !inline_plan.is_empty() {
            let mut inl_weights = vec![0u32; inline_end_reg];
            let mut inl_forbidden = vec![false; inline_end_reg];
            fn scan_inline_branch_pin(
                vm: &Vm,
                br: &InlineBranch,
                arg_mask: u8,
                hints_cache: &mut FxHashMap<(usize, u8), std::rc::Rc<CalleeLocalHints>>,
                weights: &mut [u32],
                forbidden: &mut [bool],
            ) {
                let cch = &vm.program.chunks[br.callee_chunk_idx];
                let hints = get_callee_local_hints(hints_cache, br.callee_chunk_idx, cch, arg_mask);
                let base = br.reg_base as usize;
                for k in 0..(br.param_count as usize) {
                    if base + k < forbidden.len() {
                        forbidden[base + k] = true;
                    }
                }
                for &u in &hints.init_undef_locals {
                    if base + (u as usize) < forbidden.len() {
                        forbidden[base + (u as usize)] = true;
                    }
                }
                let mut rc = vec![0u32; cch.max_regs.max(cch.param_count) as usize + 1];
                for (cpc, &ins) in cch.code.iter().enumerate() {
                    if br.is_nested_fused_get_prop(cpc) {
                        continue;
                    }
                    if let Some(nsite) = br.nested_site_at_pc(cpc) {
                        for nb in &nsite.branches {
                            scan_inline_branch_pin(
                                vm,
                                nb,
                                hints.call_arg_f64_mask[cpc],
                                hints_cache,
                                weights,
                                forbidden,
                            );
                        }
                        continue;
                    }
                    rc.fill(0);
                    count_instr_reads(ins, &mut rc);
                    for (r, &cnt) in rc.iter().enumerate() {
                        if cnt > 0 && base + r < weights.len() {
                            weights[base + r] = weights[base + r].saturating_add(cnt * 8);
                        }
                    }
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    for w in [w0, w1].into_iter().flatten() {
                        if base + (w as usize) < weights.len() {
                            weights[base + (w as usize)] =
                                weights[base + (w as usize)].saturating_add(8);
                        }
                    }
                }
            }
            for site in &inline_plan.sites {
                let am = call_arg_f64_mask.get(site.call_pc).copied().unwrap_or(0);
                for br in &site.branches {
                    scan_inline_branch_pin(
                        vm,
                        br,
                        am,
                        callee_hints_cache,
                        &mut inl_weights,
                        &mut inl_forbidden,
                    );
                }
            }
            let mut inl_ranked: Vec<(u32, u16)> = (frame_regs..inline_end_reg)
                .filter_map(|r| (inl_weights[r] >= 16 && !inl_forbidden[r]).then_some((inl_weights[r], r as u16)))
                .collect();
            inl_ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, vreg) in inl_ranked {
                if pinned_len >= 3 {
                    break;
                }
                let hw = PINNED_HW_REGS[pinned_len];
                pinned[pinned_len] = Some(PinnedSlot {
                    vreg,
                    hw,
                    repr: PinRepr::Boxed,
                });
                pin_map[vreg as usize] = Some((hw, PinRepr::Boxed));
                pinned_len += 1;
            }
        }

        // ---- Detect pure self-recursive `i32` functions (`SelfIntKernel`: `fib`, `ack`, `tak`, ...) ----
        let self_int_kernel = if !has_loops
            && !chunk.is_derived_ctor
            && has_call
            && inline_plan.is_empty()
            && sroa_slots.is_empty()
        {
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

        // ---- Shared Ultra-Lean Register-Direct Self-Recursion Stub (`has_reg_self_stub`) ----
        // Unlocks 1..4-push frames (`R13` + `pinned` only, ZERO `Rbx`/`R12` push/pop, ZERO `jmp`
        // into `pc_labels[0]`, ZERO duplicate per-callsite prologues!) on recursive AST/tree walkers!
        let has_reg_self_stub = !chunk.is_class_ctor
            && !chunk.is_derived_ctor
            && !chunk.is_async
            && !chunk.is_generator
            && code_len <= 256
            && !uses_this
            && !uses_new_target
            && !has_handlers
            && !has_finally
            && !has_captured_locals
            && self_int_kernel.is_none()
            && chunk.param_count <= 3
            && osr_headers.is_empty()
            && has_call
            && chunk.code.iter().enumerate().any(|(pc, &ins)| {
                ins.op == Op::Call
                    && u16::from(ins.flags) == chunk.param_count
                    && detect_possible_self_call_static(
                        vm,
                        chunk_idx,
                        chunk,
                        &is_jump_target,
                        pc,
                        false,
                        ins.a,
                    )
            });

        // ---- Zero-Frame Leaf Base-Case Peeling (`SelfPropLeaf`) at `self_entry_lbl` ----
        // Matches `[LoadUndefined*]` -> `GetProp tag, r0, ic_tag` -> `LoadInt imm, c` ->
        // `StrictEqJumpFalse tag, imm -> rec` -> (`Return r0` | `GetProp ret, r0, ic_val; Return ret`)
        // when `leaf_shape` is a clean own-inline shape containing both `tag` and `val`!
        let self_prop_leaf: Option<SelfPropLeaf> = if has_reg_self_stub && chunk.param_count >= 1 {
            let mut p = 0usize;
            while p < code_len
                && !is_jump_target[p]
                && chunk.code[p].op == Op::LoadUndefined
                && chunk.code[p].dst != 0
            {
                p += 1;
            }
            (|| -> Option<SelfPropLeaf> {
                if p + 3 >= code_len {
                    return None;
                }
                let i_tag = chunk.code[p];
                let i_imm = chunk.code[p + 1];
                let i_br = chunk.code[p + 2];
                if i_tag.op != Op::GetProp
                    || i_tag.a != 0
                    || i_tag.dst == 0
                    || is_jump_target[p + 1]
                    || i_imm.op != Op::LoadInt
                    || i_imm.dst == 0
                    || i_imm.dst == i_tag.dst
                    || is_jump_target[p + 2]
                    || i_br.op != Op::StrictEqJumpFalse
                    || !((i_br.dst == i_tag.dst && i_br.a == i_imm.dst)
                        || (i_br.a == i_tag.dst && i_br.dst == i_imm.dst))
                {
                    return None;
                }
                let tag_atom = chunk.prop_ic_atom_opt(i_tag.b as usize)?;
                if bb_cse::is_special_prop(tag_atom) {
                    return None;
                }
                let tag_val = i_imm.get_i32();
                let p3 = p + 3;
                if is_jump_target[p3] {
                    return None;
                }
                let i3 = chunk.code[p3];
                if i3.op == Op::Return && i3.dst == 0 {
                    let (leaf_shape, KnownSlotKind::OwnInline { byte_off: tag_byte_off }) =
                        bb_cse::inspect_mono_get_prop_ic(vm, chunk, i_tag.b as usize)?
                    else {
                        return None;
                    };
                    Some(SelfPropLeaf {
                        leaf_shape,
                        tag_byte_off,
                        tag_val,
                        ret: SelfLeafRet::Param0,
                    })
                } else if p3 + 1 < code_len
                    && i3.op == Op::GetProp
                    && i3.a == 0
                    && !is_jump_target[p3 + 1]
                    && chunk.code[p3 + 1].op == Op::Return
                    && chunk.code[p3 + 1].dst == i3.dst
                {
                    let val_atom = chunk.prop_ic_atom_opt(i3.b as usize)?;
                    if bb_cse::is_special_prop(val_atom) {
                        return None;
                    }
                    let (leaf_shape, KnownSlotKind::OwnInline { byte_off: val_byte_off }) =
                        bb_cse::inspect_mono_get_prop_ic(vm, chunk, i3.b as usize)?
                    else {
                        return None;
                    };
                    let KnownSlotKind::OwnInline { byte_off: tag_byte_off } =
                        bb_cse::resolve_unconditional_shape_prop(vm, leaf_shape, tag_atom)?
                    else {
                        return None;
                    };
                    Some(SelfPropLeaf {
                        leaf_shape,
                        tag_byte_off,
                        tag_val,
                        ret: SelfLeafRet::OwnInline(val_byte_off),
                    })
                } else {
                    None
                }
            })()
        } else {
            None
        };

        // ---- Hoisted Self-Binding Guard (`HoistedSelfBinding`) for `has_reg_self_stub` ----
        // Verifies the module/global self-binding ONCE at outer entry and skips per-call
        // `GetGlobal` / `GetUpvalue + GetProp` on binding-pure self-recursive functions!
        let hoisted_self_binding: Option<HoistedSelfBinding> = if has_reg_self_stub
            && inline_plan.is_empty()
            && sroa_slots.is_empty()
            && shape_split_regions.is_empty()
            && int_switches.is_empty()
            && str_switches.is_empty()
            && prop_switches.is_empty()
            && chunk.name.is_some()
        {
            let pure_native_for_hoist =
                bb_cse::detect_pure_native_calls(vm, chunk, &is_jump_target);
            let is_reg_dead_after = |after_pc: usize, reg: u16| -> bool {
                for q in (after_pc + 1)..code_len {
                    if is_jump_target[q] {
                        return false;
                    }
                    let qi = chunk.code[q];
                    if bb_cse::instr_reads_reg(qi, reg) {
                        return false;
                    }
                    if matches!(qi.op, Op::Return | Op::ReturnUndefined | Op::Throw) {
                        return true;
                    }
                    if jump_target(qi).is_some() {
                        return false;
                    }
                    let (w0, w1) = bb_cse::instr_written_regs(qi);
                    if w0 == Some(reg) || w1 == Some(reg) {
                        return true;
                    }
                }
                true
            };
            let mut bind_kind: Option<SelfBindKind> = None;
            let mut sites: Vec<HoistedSelfCallSite> = Vec::new();
            let mut all_ok = true;
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] {
                    continue;
                }
                let ok = match ins.op {
                    Op::Move
                    | Op::LoadUndefined
                    | Op::LoadNull
                    | Op::LoadBool
                    | Op::LoadInt
                    | Op::GetGlobal
                    | Op::GetUpvalue
                    | Op::GetProp
                    | Op::GetLength
                    | Op::NewObjectLiteral
                    | Op::NewArray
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
                    | Op::ReturnUndefined => true,
                    Op::LoadConst => matches!(
                        chunk.consts.get(ins.get_u32() as usize),
                        Some(Constant::Float(_) | Constant::Str(_))
                    ),
                    Op::LoadSuperCtor => matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20),
                    Op::Call => {
                        if pure_native_for_hoist[pc]
                            && resolve_pure_native_expected_oid(vm, chunk, &is_jump_target, pc)
                                .is_some()
                        {
                            true
                        } else if u16::from(ins.flags) == chunk.param_count {
                            let fn_reg = ins.a;
                            let mut matched: Option<(SelfBindKind, HoistedSelfCallSite)> = None;
                            if is_reg_dead_after(pc, fn_reg) {
                                let start = pc.saturating_sub(12);
                                for k in (start..pc).rev() {
                                    if is_jump_target[k + 1] || jump_target(chunk.code[k]).is_some()
                                    {
                                        break;
                                    }
                                    let ki = chunk.code[k];
                                    let (w0, w1) = bb_cse::instr_written_regs(ki);
                                    if w0 == Some(fn_reg) || w1 == Some(fn_reg) {
                                        let read_between = ((k + 1)..pc).any(|q| {
                                            bb_cse::instr_reads_reg(chunk.code[q], fn_reg)
                                        });
                                        if read_between {
                                            break;
                                        }
                                        if ki.op == Op::GetGlobal
                                            && chunk.name == Some(Atom(ki.get_u32()))
                                        {
                                            matched = Some((
                                                SelfBindKind::Global { atom: ki.get_u32() },
                                                HoistedSelfCallSite {
                                                    load_pc: k,
                                                    prop_pc: None,
                                                    call_pc: pc,
                                                    fn_reg,
                                                    uv_reg: 0,
                                                    prop_ic_idx: 0,
                                                },
                                            ));
                                        } else if ki.op == Op::GetProp
                                            && !chunk.upvalues.is_empty()
                                            && chunk
                                                .prop_ics
                                                .get(ki.b as usize)
                                                .is_some_and(|ic| Some(ic.atom) == chunk.name)
                                        {
                                            let atom = chunk.name.unwrap().0;
                                            let ns_hint = bb_cse::inspect_mono_get_prop_ic(
                                                vm,
                                                chunk,
                                                ki.b as usize,
                                            )
                                            .filter(|(_, knd)| {
                                                matches!(
                                                    knd,
                                                    KnownSlotKind::OwnInline { .. }
                                                        | KnownSlotKind::OwnOverflow { .. }
                                                )
                                            });
                                            let uv_reg = ki.a;
                                            if uv_reg != fn_reg && is_reg_dead_after(k, uv_reg) {
                                                let s2 = k.saturating_sub(4);
                                                for j in (s2..k).rev() {
                                                    if is_jump_target[j + 1]
                                                        || jump_target(chunk.code[j]).is_some()
                                                    {
                                                        break;
                                                    }
                                                    let ji = chunk.code[j];
                                                    let (jw0, jw1) =
                                                        bb_cse::instr_written_regs(ji);
                                                    if jw0 == Some(uv_reg) || jw1 == Some(uv_reg) {
                                                        let uv_read_between = ((j + 1)..k).any(
                                                            |q| {
                                                                bb_cse::instr_reads_reg(
                                                                    chunk.code[q],
                                                                    uv_reg,
                                                                )
                                                            },
                                                        );
                                                        if ji.op == Op::GetUpvalue
                                                            && !uv_read_between
                                                        {
                                                            matched = Some((
                                                                SelfBindKind::UpvalueProp {
                                                                    uv_idx: ji.a,
                                                                    atom,
                                                                    ns_hint,
                                                                },
                                                                HoistedSelfCallSite {
                                                                    load_pc: j,
                                                                    prop_pc: Some(k),
                                                                    call_pc: pc,
                                                                    fn_reg,
                                                                    uv_reg,
                                                                    prop_ic_idx: ki.b,
                                                                },
                                                            ));
                                                        }
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        break;
                                    }
                                    if bb_cse::instr_reads_reg(ki, fn_reg) {
                                        break;
                                    }
                                }
                            }
                            if let Some((bk, site)) = matched {
                                let same = match (bind_kind, bk) {
                                    (None, _) => {
                                        bind_kind = Some(bk);
                                        true
                                    }
                                    (
                                        Some(SelfBindKind::Global { atom: a1 }),
                                        SelfBindKind::Global { atom: a2 },
                                    ) => a1 == a2,
                                    (
                                        Some(SelfBindKind::UpvalueProp {
                                            uv_idx: u1,
                                            atom: a1,
                                            ..
                                        }),
                                        SelfBindKind::UpvalueProp {
                                            uv_idx: u2,
                                            atom: a2,
                                            ..
                                        },
                                    ) => u1 == u2 && a1 == a2,
                                    _ => false,
                                };
                                if same {
                                    sites.push(site);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    Op::CallThis => {
                        pure_native_for_hoist[pc]
                            && resolve_pure_native_expected_oid(vm, chunk, &is_jump_target, pc)
                                .is_some()
                    }
                    _ => false,
                };
                if !ok {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && !sites.is_empty() {
                Some(HoistedSelfBinding {
                    bind: bind_kind.unwrap(),
                    sites,
                })
            } else {
                None
            }
        } else {
            None
        };

        // ---- Basic-Block & Forward Single-Pred `else` Shape-CSE Planner with Pure-Native & Pure-Self Preservation ----
        let mut pure_native_expected_oid = Vec::new();
        let mut pure_self_call_pcs = Vec::new();
        let can_have_cse = get_prop_count >= 2
            || (get_prop_count >= 1 && (set_prop_count >= 1 || has_call_this));
        let cse_plan = if can_have_cse {
            let mut skip_get_props: Vec<bool> = Vec::new();
            let mut any_skip_gp = false;
            let mark_skip_gp = |idx: usize, sgp: &mut Vec<bool>, any: &mut bool| {
                if idx < code_len {
                    if sgp.is_empty() {
                        sgp.resize(code_len, false);
                    }
                    sgp[idx] = true;
                    *any = true;
                }
            };
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if skip_pc[pc] && ins.op == Op::GetProp {
                    mark_skip_gp(pc, &mut skip_get_props, &mut any_skip_gp);
                }
            }
            if let Some(ref hb) = hoisted_self_binding {
                for s in &hb.sites {
                    if let Some(ppc) = s.prop_pc {
                        mark_skip_gp(ppc, &mut skip_get_props, &mut any_skip_gp);
                    }
                }
            }
            for &gpc in &inline_plan.fused_get_prop_pcs {
                mark_skip_gp(gpc, &mut skip_get_props, &mut any_skip_gp);
            }
            for site in &inline_plan.sites {
                if site.is_getter {
                    mark_skip_gp(site.call_pc, &mut skip_get_props, &mut any_skip_gp);
                }
            }
            for fca in fused_char_code_at.iter().flatten() {
                mark_skip_gp(fca.get_pc, &mut skip_get_props, &mut any_skip_gp);
            }
            for fms in fused_map_set.iter().flatten() {
                mark_skip_gp(fms.get_pc, &mut skip_get_props, &mut any_skip_gp);
            }
            for vm_p in &virtual_matches {
                for (pc, u) in vm_p.uses_at_pc.iter().enumerate() {
                    if u.is_some() && chunk.code[pc].op == Op::GetProp {
                        mark_skip_gp(pc, &mut skip_get_props, &mut any_skip_gp);
                    }
                }
            }
            for vk in &virtual_obj_keys {
                for (pc, u) in vk.uses_at_pc.iter().enumerate() {
                    if u.is_some() && chunk.code[pc].op == Op::GetProp {
                        mark_skip_gp(pc, &mut skip_get_props, &mut any_skip_gp);
                    }
                }
            }
            for r in &shape_split_regions {
                for pc in r.start_pc..r.end_pc {
                    let ins = chunk.code[pc];
                    if ins.op == Op::GetProp && ins.a == r.recv_reg {
                        mark_skip_gp(pc, &mut skip_get_props, &mut any_skip_gp);
                    }
                }
            }
            if !sroa_pc_actions.is_empty() {
                for pc in 0..code_len {
                    if !matches!(sroa_pc_actions[pc], SroaPcAction::None)
                        && chunk.code[pc].op == Op::GetProp
                    {
                        mark_skip_gp(pc, &mut skip_get_props, &mut any_skip_gp);
                    }
                }
            }
            if has_call || has_call_this || !inline_plan.is_empty() {
                let mut pure_inlined = vec![false; code_len];
                let mut pure_native = vec![false; code_len];
                let mut any_inlined = false;
                let mut any_native = false;
                for site in &inline_plan.sites {
                    if site.call_pc < code_len
                        && site
                            .branches
                            .iter()
                            .all(|b| is_inline_branch_pure_for_cse(vm, b))
                    {
                        pure_inlined[site.call_pc] = true;
                        any_inlined = true;
                    }
                }
                for (cpc, fms_opt) in fused_map_set.iter().enumerate() {
                    if fms_opt.is_some() && !pure_inlined[cpc] {
                        pure_native[cpc] = true;
                        any_native = true;
                    }
                }
                let pure_native_flags =
                    bb_cse::detect_pure_native_calls(vm, chunk, &is_jump_target);
                for pc in 0..code_len {
                    if pure_native_flags[pc] && !pure_inlined[pc] && !pure_native[pc] {
                        if let Some(exp_oid) =
                            resolve_pure_native_expected_oid(vm, chunk, &is_jump_target, pc)
                        {
                            pure_native[pc] = true;
                            any_native = true;
                            if pure_native_expected_oid.is_empty() {
                                pure_native_expected_oid.resize(code_len, u32::MAX);
                            }
                            pure_native_expected_oid[pc] = exp_oid;
                        }
                    }
                }
                // Pure Self-Recursion CSE Preservation (`evalTree(node)`!):
                // When `has_reg_self_stub` is active AND every instruction in `chunk` is shape-pure
                // on its fast path (only read-only ops, pure inlines, verified `PureNative` calls,
                // or matching-arity static self-calls), preserve CSE slots straight across self-calls!
                // Soundness against deep Proxy/getter/monkey-patch mutations is guaranteed 100% by
                // the 1-bit `TMP_SLOT4_OFF` dirty flag propagated on `self_entry_lbl` return (`Edx`).
                if has_reg_self_stub {
                    let mut self_pcs = Vec::new();
                    let mut all_pure = true;
                    for (pc, &ins) in chunk.code.iter().enumerate() {
                        if skip_pc[pc] {
                            continue;
                        }
                        let ok = match ins.op {
                            Op::Move
                            | Op::LoadUndefined
                            | Op::LoadNull
                            | Op::LoadBool
                            | Op::LoadInt
                            | Op::GetGlobal
                            | Op::GetUpvalue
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
                            | Op::ReturnUndefined => true,
                            Op::LoadConst => matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Float(_) | Constant::Str(_))
                            ),
                            Op::LoadSuperCtor => matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20),
                            Op::Call => {
                                if pure_inlined[pc] || pure_native[pc] {
                                    true
                                } else if u16::from(ins.flags) == chunk.param_count
                                    && detect_possible_self_call_static(
                                        vm,
                                        chunk_idx,
                                        chunk,
                                        &is_jump_target,
                                        pc,
                                        false,
                                        ins.a,
                                    )
                                {
                                    self_pcs.push(pc);
                                    true
                                } else {
                                    false
                                }
                            }
                            Op::CallThis => pure_inlined[pc] || pure_native[pc],
                            _ => false,
                        };
                        if !ok {
                            all_pure = false;
                            break;
                        }
                    }
                    if all_pure && !self_pcs.is_empty() {
                        pure_self_call_pcs.resize(code_len, false);
                        for spc in self_pcs {
                            pure_self_call_pcs[spc] = true;
                            pure_inlined[spc] = true;
                            any_inlined = true;
                        }
                    }
                }
                bb_cse::plan_bb_cse_with_purity_and_captured(
                    vm,
                    chunk,
                    &is_jump_target,
                    any_inlined.then_some(pure_inlined.as_slice()),
                    any_native.then_some(pure_native.as_slice()),
                    any_skip_gp.then_some(skip_get_props.as_slice()),
                    has_captured_locals.then_some(captured_locals.as_slice()),
                    true,
                )
            } else {
                bb_cse::plan_bb_cse_with_purity_and_captured(
                    vm,
                    chunk,
                    &is_jump_target,
                    None,
                    None,
                    any_skip_gp.then_some(skip_get_props.as_slice()),
                    has_captured_locals.then_some(captured_locals.as_slice()),
                    true,
                )
            }
        } else {
            CseSlotPlan::default()
        };

        // ---- Speculative dominant `this` / `upvalue[0]` shape hints for cold `state == 0` props ----
        let mut cold_prop_shape_hint: Vec<u32> = Vec::new();
        if (get_prop_count > 0 || set_prop_count > 0)
            && chunk.prop_ic_count() > 0
            && (chunk.prop_ics.is_empty() || chunk.prop_ics.iter().any(|ic| ic.state == 0))
        {
            let (dom_this, dom_uv0) =
                bb_cse::infer_dominant_origin_shapes(vm, chunk, &is_jump_target);
            if dom_this.is_some() || dom_uv0.is_some() {
                // 0 = none, 1 = this, 2 = uv0
                let allow_this = !chunk.is_derived_ctor && dom_this.is_some();
                let allow_uv0 = dom_uv0.is_some()
                    && !chunk
                        .code
                        .iter()
                        .any(|ins| ins.op == Op::SetUpvalue && ins.dst == 0);
                // Preserve single-assignment entry-block `LoadThis` / `GetUpvalue(0)` registers
                // across basic-block jump targets!
                let mut inv_tag = vec![0u8; n_regs];
                let mut inv_after = vec![usize::MAX; n_regs];
                {
                    let mut wcnt = vec![0u32; n_regs];
                    let mut ftag = vec![0u8; n_regs];
                    let mut fpc = vec![usize::MAX; n_regs];
                    let mut in_ent = true;
                    for (pc, &ins) in chunk.code.iter().enumerate() {
                        if pc > 0 && is_jump_target[pc] {
                            in_ent = false;
                        }
                        let (w0, w1) = bb_cse::instr_written_regs(ins);
                        if let Some(r) = w0 {
                            let ri = r as usize;
                            if ri < n_regs {
                                wcnt[ri] += 1;
                                if wcnt[ri] == 1 && in_ent {
                                    if ins.op == Op::LoadThis && allow_this {
                                        ftag[ri] = 1;
                                        fpc[ri] = pc;
                                    } else if ins.op == Op::GetUpvalue && ins.a == 0 && allow_uv0 {
                                        ftag[ri] = 2;
                                        fpc[ri] = pc;
                                    }
                                } else {
                                    ftag[ri] = 0;
                                }
                            }
                        }
                        if let Some(r) = w1 {
                            let ri = r as usize;
                            if ri < n_regs {
                                wcnt[ri] += 1;
                                ftag[ri] = 0;
                            }
                        }
                        if in_ent && jump_target(ins).is_some() {
                            in_ent = false;
                        }
                    }
                    for r in 0..n_regs {
                        if wcnt[r] == 1 && ftag[r] != 0 && !captured_locals[r] {
                            inv_tag[r] = ftag[r];
                            inv_after[r] = fpc[r];
                        }
                    }
                }
                let mut reg_tag = vec![0u8; n_regs];
                for (pc, &ins) in chunk.code.iter().enumerate() {
                    if is_jump_target[pc] {
                        for r in 0..n_regs {
                            reg_tag[r] = if pc > inv_after[r] { inv_tag[r] } else { 0 };
                        }
                    }
                    match ins.op {
                        Op::LoadThis if allow_this => {
                            if (ins.dst as usize) < n_regs {
                                reg_tag[ins.dst as usize] = 1;
                            }
                        }
                        Op::GetUpvalue if allow_uv0 && ins.a == 0 => {
                            if (ins.dst as usize) < n_regs {
                                reg_tag[ins.dst as usize] = 2;
                            }
                        }
                        Op::Move => {
                            let t = reg_tag.get(ins.a as usize).copied().unwrap_or(0);
                            if (ins.dst as usize) < n_regs {
                                reg_tag[ins.dst as usize] = t;
                            }
                        }
                        Op::GetProp => {
                            let t = reg_tag.get(ins.a as usize).copied().unwrap_or(0);
                            if t != 0
                                && chunk
                                    .prop_ics
                                    .get(ins.b as usize)
                                    .is_some_and(|ic| ic.state == 0)
                            {
                                if let Some(sid) = if t == 1 { dom_this } else { dom_uv0 } {
                                    if cold_prop_shape_hint.is_empty() {
                                        cold_prop_shape_hint.resize(code_len, u32::MAX);
                                    }
                                    cold_prop_shape_hint[pc] = sid;
                                }
                            }
                            if (ins.dst as usize) < n_regs {
                                reg_tag[ins.dst as usize] = 0;
                            }
                        }
                        Op::SetProp => {
                            let t = reg_tag.get(ins.dst as usize).copied().unwrap_or(0);
                            if t != 0
                                && chunk
                                    .prop_ics
                                    .get(ins.b as usize)
                                    .is_some_and(|ic| ic.state == 0)
                            {
                                if let Some(sid) = if t == 1 { dom_this } else { dom_uv0 } {
                                    if cold_prop_shape_hint.is_empty() {
                                        cold_prop_shape_hint.resize(code_len, u32::MAX);
                                    }
                                    cold_prop_shape_hint[pc] = sid;
                                }
                            }
                        }
                        _ => {
                            let (w0, w1) = bb_cse::instr_written_regs(ins);
                            if let Some(r) = w0 {
                                if (r as usize) < n_regs {
                                    reg_tag[r as usize] = 0;
                                }
                            }
                            if let Some(r) = w1 {
                                if (r as usize) < n_regs {
                                    reg_tag[r as usize] = 0;
                                }
                            }
                        }
                    }
                }
            }
        }

        let snapshot_proto_epoch = vm.proto_epoch;

        Ok(LoopPlan {
            frame_regs,
            total_frame_regs,
            has_handlers,
            has_finally,
            has_captured_locals,
            captured_locals,
            uses_this,
            uses_new_target,
            is_jump_target,
            osr_headers,
            fast_iter_slot,
            fast_iter_regs,
            stack_iter_plan,
            pinned,
            pinned_len,
            pin_map,
            init_undef_regs,
            may_be_u48,
            any_u48,
            rhs_const_i32,
            strict_eq_interned_str_pc,
            fused_add_bitor,
            fused_math_floor,
            int_switches,
            str_switches,
            prop_switches,
            fused_regexp_tests,
            fused_spread_str_len,
            fused_char_code_at,
            fused_map_set,
            virtual_obj_keys,
            vkeys_val_loads,
            no_gc_safepoint_hdrs,
            virtual_match_or_sroa_live_pcs,
            fast_array_destructs,
            skip_pc,
            dead_undef_pc,
            float_known_pc,
            call_arg_f64_mask,
            fast_i32_add_loops,
            fast_int_array_loops,
            fast_ta_bit_loops,
            fast_ta_f64_loops,
            get_elem_bitop_only,
            ta_hoist_slots,
            ta_hoist_pc,
            ta_hoist_hdr_mask,
            self_int_kernel,
            has_reg_self_stub,
            pure_self_call_pcs,
            hoisted_self_binding,
            self_prop_leaf,
            inline_plan,
            cse_plan,
            cold_prop_shape_hint,
            pure_native_expected_oid,
            shape_split_regions,
            sroa_slots,
            sroa_pc_actions,
            sroa_inlined_calls,
            virtual_matches,
            snapshot_proto_epoch,
        })
    }

    /// Resolve the exact expected built-in `NativeFn` OID for a `PureNative` call at `call_pc`
    /// so `emit_core.rs` can guard `fn_reg == TAG_OBJ | exp_oid` in 3 instructions before `emit_call`
    /// (guaranteeing 100% monkey-patch soundness for `PureNative` CSE preservation!).
    fn resolve_pure_native_expected_oid(
        vm: &Vm,
        chunk: &Chunk,
        is_jump_target: &[bool],
        call_pc: usize,
    ) -> Option<u32> {
        let ins = *chunk.code.get(call_pc)?;
        let find_get_global = |before_pc: usize, target_reg: u16| -> Option<Atom> {
            let start = before_pc.saturating_sub(24);
            let mut pc = before_pc;
            while pc > start {
                if is_jump_target.get(pc).copied().unwrap_or(false) {
                    return None;
                }
                pc -= 1;
                let i = chunk.code[pc];
                if i.op == Op::GetGlobal && i.dst == target_reg {
                    return Some(Atom(i.get_u32()));
                }
                if jump_target(i).is_some() || bb_cse::instr_writes_reg(i, target_reg) {
                    return None;
                }
            }
            None
        };
        let check_native = |oid: u32| -> Option<u32> {
            if oid == INVALID_OBJ {
                return None;
            }
            vm.heap
                .objects
                .get(oid as usize)
                .is_some_and(|o| (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::NativeFn)
                .then_some(oid)
        };
        match ins.op {
            Op::CallThis => {
                let fn_reg = ins.a;
                let recv_reg = ins.b;
                let start = call_pc.saturating_sub(24);
                let mut pc = call_pc;
                let mut found_gp = None;
                while pc > start {
                    if is_jump_target.get(pc).copied().unwrap_or(false) {
                        break;
                    }
                    pc -= 1;
                    let i = chunk.code[pc];
                    if i.op == Op::GetProp && i.dst == fn_reg && i.a == recv_reg {
                        found_gp = Some((pc, i.b as usize));
                        break;
                    }
                    if jump_target(i).is_some()
                        || bb_cse::instr_writes_reg(i, fn_reg)
                        || bb_cse::instr_writes_reg(i, recv_reg)
                    {
                        break;
                    }
                }
                let (get_pc, ic_idx) = found_gp?;
                let ic = chunk.prop_ics.get(ic_idx)?;
                if let Some(g_atom) = find_get_global(get_pc, recv_reg) {
                    if let Some(g_oid) = vm.get_global(g_atom).and_then(Value::as_obj_id) {
                        if let Some(fn_oid) = vm.heap.get_own_prop(g_oid, ic.atom).and_then(Value::as_obj_id) {
                            return check_native(fn_oid);
                        }
                    }
                }
                match vm.interner.resolve(ic.atom) {
                    "get" => check_native(vm.orig_map_get_oid),
                    "has" => {
                        let proto = if ic.state == 3 {
                            ic.proto_obj
                        } else if ic.state == 4 && ic.pic_len > 0 {
                            ic.entries[0].proto_obj
                        } else {
                            INVALID_OBJ
                        };
                        if proto == vm.heap.map_proto {
                            check_native(vm.orig_map_has_oid)
                        } else if proto == vm.heap.set_proto {
                            check_native(vm.orig_set_has_oid)
                        } else {
                            None
                        }
                    }
                    "test" => check_native(vm.orig_regexp_test_oid),
                    "charCodeAt" => check_native(vm.orig_str_char_code_at_oid),
                    _ => None,
                }
            }
            Op::Call => {
                let g_atom = find_get_global(call_pc, ins.a)?;
                let fn_oid = vm.get_global(g_atom)?.as_obj_id()?;
                check_native(fn_oid)
            }
            _ => None,
        }
    }

    /// Analyze a single-block inner dense integer `Array` loop (`03_sieve_primes.js`!):
    /// - `for (let m = start; m <= limit; m += step) flags[m] = const_int;` (`StoreConst`)
    /// - `for (let i = start; i <= limit; i++) acc += flags[i];` (`SumInt`)
    #[allow(clippy::too_many_arguments)]
    fn analyze_fast_int_array_loop(
        chunk: &Chunk,
        hdr: usize,
        back: usize,
        n_regs: usize,
        is_jump_target: &[bool],
        skip_pc: &[bool],
        captured_locals: &[bool],
        pin_map: &[Option<(Reg, PinRepr)>],
    ) -> Option<FastIntArrayLoop> {
        let code_len = chunk.code.len();
        if back < hdr + 3 || back - hdr > 14 || back >= code_len || n_regs > 64 {
            return None;
        }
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
        let h_jmp = chunk.code[back];
        if h_jmp.op != Op::Jump || (h_jmp.get_u32() as usize) != hdr {
            return None;
        }
        let inclusive = match h0.op {
            Op::LteJumpFalse => true,
            Op::LtJumpFalse => false,
            _ => return None,
        };
        let exit_pc = h0.b as usize;
        if exit_pc <= back || exit_pc >= code_len {
            return None;
        }
        let idx_reg = h0.dst;
        let bound_reg = h0.a;
        if idx_reg == bound_reg
            || (idx_reg as usize) >= n_regs
            || (bound_reg as usize) >= n_regs
            || captured_locals[idx_reg as usize]
            || captured_locals[bound_reg as usize]
        {
            return None;
        }

        // Decode loop induction step right before `back` (`Inc`, `AddIntImm`, `Add`, or `Add + Move`).
        let s1 = chunk.code[back - 1];
        let (step, body_end) = if s1.op == Op::Inc && s1.dst == idx_reg {
            (FastIntArrayStep::Const(1), back - 1)
        } else if s1.op == Op::AddIntImm
            && s1.dst == idx_reg
            && s1.a == idx_reg
            && (s1.b as i16) > 0
        {
            (FastIntArrayStep::Const(s1.b as i16 as i32), back - 1)
        } else if s1.op == Op::Add && s1.dst == idx_reg {
            let other = if s1.a == idx_reg && s1.b != idx_reg {
                s1.b
            } else if s1.b == idx_reg && s1.a != idx_reg {
                s1.a
            } else {
                return None;
            };
            (FastIntArrayStep::Reg(other), back - 1)
        } else if back >= hdr + 4
            && s1.op == Op::Move
            && s1.dst == idx_reg
            && chunk.code[back - 2].op == Op::Add
            && chunk.code[back - 2].dst == s1.a
        {
            let s2 = chunk.code[back - 2];
            let other = if s2.a == idx_reg && s2.b != idx_reg {
                s2.b
            } else if s2.b == idx_reg && s2.a != idx_reg {
                s2.a
            } else {
                return None;
            };
            (FastIntArrayStep::Reg(other), back - 2)
        } else {
            return None;
        };
        if body_end <= hdr + 1 {
            return None;
        }

        // Track written regs in `hdr..=back` & reject any branches inside body.
        let mut written_any = vec![false; n_regs];
        for pc in hdr..=back {
            if skip_pc[pc] {
                return None;
            }
            let ins = chunk.code[pc];
            if pc > hdr && pc < back && jump_target(ins).is_some() {
                return None;
            }
            let (w0, w1) = bb_cse::instr_written_regs(ins);
            for w in [w0, w1].into_iter().flatten() {
                if (w as usize) < n_regs {
                    written_any[w as usize] = true;
                }
            }
        }
        if written_any[bound_reg as usize] {
            return None;
        }
        if let FastIntArrayStep::Reg(sr) = step {
            if (sr as usize) >= n_regs
                || captured_locals[sr as usize]
                || written_any[sr as usize]
            {
                return None;
            }
        }

        #[derive(Clone, Copy)]
        enum Sym {
            None,
            Idx,
            Invar(u16),
            ConstInt(i32),
            ElemOf(u16),
            SumOf(u16),
        }
        let mut sym = vec![Sym::None; n_regs];
        for r in 0..n_regs {
            if !written_any[r] && !captured_locals[r] {
                sym[r] = Sym::Invar(r as u16);
            }
        }
        sym[idx_reg as usize] = Sym::Idx;

        let mut store_info: Option<(u16, i32)> = None;
        let mut get_elem_count = 0usize;
        let mut add_acc_info: Option<(u16, u16)> = None; // (arr_reg, acc_reg)
        let mut acc_updated_reg: Option<u16> = None;

        for pc in (hdr + 1)..body_end {
            let ins = chunk.code[pc];
            match ins.op {
                Op::LoadInt => {
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == idx_reg || ins.dst == bound_reg {
                        return None;
                    }
                    sym[d] = Sym::ConstInt(ins.get_i32());
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d >= n_regs || a >= n_regs || ins.dst == idx_reg || ins.dst == bound_reg {
                        return None;
                    }
                    if let Sym::SumOf(acc_r) = sym[a] {
                        if ins.dst == acc_r {
                            acc_updated_reg = Some(acc_r);
                        }
                    }
                    sym[d] = sym[a];
                }
                Op::SetElem => {
                    if store_info.is_some() || get_elem_count > 0 {
                        return None;
                    }
                    let Sym::Invar(arr_r) = sym.get(ins.dst as usize).copied()? else {
                        return None;
                    };
                    let Sym::Idx = sym.get(ins.a as usize).copied()? else {
                        return None;
                    };
                    let Sym::ConstInt(val_int) = sym.get(ins.b as usize).copied()? else {
                        return None;
                    };
                    if arr_r == idx_reg || arr_r == bound_reg || captured_locals[arr_r as usize] {
                        return None;
                    }
                    store_info = Some((arr_r, val_int));
                }
                Op::GetElem => {
                    if store_info.is_some() || get_elem_count > 0 {
                        return None;
                    }
                    let d = ins.dst as usize;
                    if d >= n_regs || ins.dst == idx_reg || ins.dst == bound_reg {
                        return None;
                    }
                    let Sym::Invar(arr_r) = sym.get(ins.a as usize).copied()? else {
                        return None;
                    };
                    let Sym::Idx = sym.get(ins.b as usize).copied()? else {
                        return None;
                    };
                    if arr_r == idx_reg || arr_r == bound_reg || captured_locals[arr_r as usize] {
                        return None;
                    }
                    sym[d] = Sym::ElemOf(arr_r);
                    get_elem_count += 1;
                }
                Op::Add => {
                    if store_info.is_some() || add_acc_info.is_some() {
                        return None;
                    }
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    let b = ins.b as usize;
                    if d >= n_regs || a >= n_regs || b >= n_regs || ins.dst == idx_reg {
                        return None;
                    }
                    let (arr_r, acc_r) = match (sym[a], sym[b]) {
                        (Sym::None, Sym::ElemOf(ar)) if ins.a != idx_reg && ins.a != bound_reg => {
                            (ar, ins.a)
                        }
                        (Sym::ElemOf(ar), Sym::None) if ins.b != idx_reg && ins.b != bound_reg => {
                            (ar, ins.b)
                        }
                        _ => return None,
                    };
                    if acc_r == arr_r
                        || captured_locals[acc_r as usize]
                        || pin_map
                            .get(acc_r as usize)
                            .copied()
                            .flatten()
                            .is_some_and(|(_, rp)| rp == PinRepr::UnboxedI32)
                    {
                        return None;
                    }
                    add_acc_info = Some((arr_r, acc_r));
                    if ins.dst == acc_r {
                        acc_updated_reg = Some(acc_r);
                        sym[d] = Sym::None;
                    } else {
                        sym[d] = Sym::SumOf(acc_r);
                    }
                }
                _ => return None,
            }
        }

        let (arr_reg, kind, live_out_acc) = if let Some((arr_r, val_int)) = store_info {
            (arr_r, FastIntArrayKind::StoreConst { val_int }, None)
        } else if let Some((arr_r, acc_r)) = add_acc_info {
            if acc_updated_reg != Some(acc_r) {
                return None;
            }
            (arr_r, FastIntArrayKind::SumInt { acc_reg: acc_r }, Some(acc_r))
        } else {
            return None;
        };

        // Exact 64-bit backward liveness at `exit_pc`: no temporary written in loop escapes!
        let mut temp_written_mask = 0u64;
        for r in 0..n_regs {
            if written_any[r] && r != idx_reg as usize && Some(r as u16) != live_out_acc {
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
                    let falls = !matches!(
                        ins.op,
                        Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
                    );
                    if falls && pc + 1 < code_len {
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

        Some(FastIntArrayLoop {
            hdr_pc: hdr,
            exit_pc,
            arr_reg,
            idx_reg,
            bound_reg,
            inclusive,
            step,
            kind,
        })
    }

    /// Collect exact unambiguous alias-copy `Op::Move` PCs for a local SROA candidate.
    /// Returns `None` if any `Op::Move` PC is visited both as an alias copy and as a non-alias copy.
    fn collect_sroa_alias_move_pcs(
        code: &[Instr],
        alloc_pc: usize,
        end_pc: usize,
        obj_reg: u16,
    ) -> Option<Vec<usize>> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct AS {
            regs: [u16; 4],
            len: u8,
        }
        impl AS {
            fn single(r: u16) -> Self {
                Self {
                    regs: [r, u16::MAX, u16::MAX, u16::MAX],
                    len: 1,
                }
            }
            fn contains(&self, r: u16) -> bool {
                self.regs[..self.len as usize].contains(&r)
            }
            fn add(&mut self, r: u16) -> bool {
                if self.contains(r) {
                    return true;
                }
                if (self.len as usize) >= 4 {
                    return false;
                }
                self.regs[self.len as usize] = r;
                self.len += 1;
                true
            }
            fn remove(&mut self, r: u16) {
                let n = self.len as usize;
                for i in 0..n {
                    if self.regs[i] == r {
                        for j in i..(n - 1) {
                            self.regs[j] = self.regs[j + 1];
                        }
                        self.regs[n - 1] = u16::MAX;
                        self.len -= 1;
                        return;
                    }
                }
            }
        }
        let code_len = code.len();
        let mut visited: Vec<(usize, AS)> = Vec::new();
        let mut stack: Vec<(usize, AS)> = vec![(alloc_pc + 1, AS::single(obj_reg))];
        let mut move_is_alias: Vec<usize> = Vec::new();
        let mut move_non_alias: Vec<usize> = Vec::new();
        let mut steps = 0usize;
        while let Some((pc, mut al)) = stack.pop() {
            steps += 1;
            if steps > 512 || pc >= end_pc || pc >= code_len {
                continue;
            }
            if al.len == 0 || visited.contains(&(pc, al)) {
                continue;
            }
            visited.push((pc, al));
            let ins = code[pc];
            if ins.op == Op::Move {
                if al.contains(ins.a) {
                    if !move_is_alias.contains(&pc) {
                        move_is_alias.push(pc);
                    }
                    if ins.dst != ins.a {
                        al.remove(ins.dst);
                        if !al.add(ins.dst) {
                            return None;
                        }
                    }
                } else {
                    if !move_non_alias.contains(&pc) {
                        move_non_alias.push(pc);
                    }
                    al.remove(ins.dst);
                }
            } else {
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                for w in [w0, w1].into_iter().flatten() {
                    al.remove(w);
                }
            }
            if al.len == 0 {
                continue;
            }
            match ins.op {
                Op::Jump => {
                    let t = ins.get_u32() as usize;
                    if t > pc && t < end_pc {
                        stack.push((t, al));
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ins.get_u32() as usize;
                    if t > pc && t < end_pc {
                        stack.push((t, al));
                    }
                    if pc + 1 < end_pc {
                        stack.push((pc + 1, al));
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ins.b as usize;
                    if t > pc && t < end_pc {
                        stack.push((t, al));
                    }
                    if pc + 1 < end_pc {
                        stack.push((pc + 1, al));
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => {
                    if pc + 1 < end_pc {
                        stack.push((pc + 1, al));
                    }
                }
            }
        }
        if move_is_alias.iter().any(|pc| move_non_alias.contains(pc)) {
            return None;
        }
        Some(move_is_alias)
    }

    /// Lazy backward-BFS liveness cache: computes exact CFG liveness ONCE per queried `reg` in
    /// `O(code_len)` and answers all subsequent `is_dead_at(pc, reg)` queries in `O(1)`!
    /// Chunks that never query liveness pay 0 allocations and 0 ns.
    struct DeadAtCache<'a> {
        code: &'a [Instr],
        preds_flat: Vec<u32>,
        preds_head: Vec<u32>,
        preds_built: bool,
        reg_live: Vec<(u16, Vec<bool>)>,
    }

    impl<'a> DeadAtCache<'a> {
        #[inline]
        fn new(code: &'a [Instr]) -> Self {
            Self {
                code,
                preds_flat: Vec::new(),
                preds_head: Vec::new(),
                preds_built: false,
                reg_live: Vec::new(),
            }
        }

        fn ensure_preds(&mut self) {
            if self.preds_built {
                return;
            }
            self.preds_built = true;
            let n = self.code.len();
            let mut deg = vec![0u32; n];
            let mut add_deg = |tgt: usize| {
                if tgt < n {
                    deg[tgt] += 1;
                }
            };
            for (pc, &ins) in self.code.iter().enumerate() {
                match ins.op {
                    Op::Jump => add_deg(ins.get_u32() as usize),
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        add_deg(ins.get_u32() as usize);
                        add_deg(pc + 1);
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        add_deg(ins.b as usize);
                        add_deg(pc + 1);
                    }
                    Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                    _ => add_deg(pc + 1),
                }
            }
            let mut head = vec![0u32; n + 1];
            let mut sum = 0u32;
            for i in 0..n {
                head[i] = sum;
                sum += deg[i];
            }
            head[n] = sum;
            let mut cur_pos = head.clone();
            let mut flat = vec![0u32; sum as usize];
            let mut add_edge = |src: usize, tgt: usize| {
                if tgt < n {
                    let pos = cur_pos[tgt] as usize;
                    flat[pos] = src as u32;
                    cur_pos[tgt] += 1;
                }
            };
            for (pc, &ins) in self.code.iter().enumerate() {
                match ins.op {
                    Op::Jump => add_edge(pc, ins.get_u32() as usize),
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        add_edge(pc, ins.get_u32() as usize);
                        add_edge(pc, pc + 1);
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        add_edge(pc, ins.b as usize);
                        add_edge(pc, pc + 1);
                    }
                    Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                    _ => add_edge(pc, pc + 1),
                }
            }
            self.preds_flat = flat;
            self.preds_head = head;
        }

        #[inline]
        fn is_dead_at(&mut self, start_pc: usize, reg: u16) -> bool {
            let n = self.code.len();
            if start_pc >= n {
                return true;
            }
            if let Some((_, live)) = self.reg_live.iter().find(|(r, _)| *r == reg) {
                return !live[start_pc];
            }
            self.ensure_preds();
            let mut live = vec![false; n];
            let mut st = Vec::new();
            for (pc, &ins) in self.code.iter().enumerate() {
                if bb_cse::instr_reads_reg(ins, reg) {
                    live[pc] = true;
                    st.push(pc);
                }
            }
            while let Some(cur) = st.pop() {
                let beg = self.preds_head[cur] as usize;
                let end = self.preds_head[cur + 1] as usize;
                for &p_u32 in &self.preds_flat[beg..end] {
                    let pred = p_u32 as usize;
                    if !live[pred] && !bb_cse::instr_writes_reg(self.code[pred], reg) {
                        live[pred] = true;
                        st.push(pred);
                    }
                }
            }
            let dead = !live[start_pc];
            self.reg_live.push((reg, live));
            dead
        }
    }

    /// Exact forward CFG reachability check: returns `true` iff `reg` is NEVER read along any
    /// path starting at `start_pc` before being overwritten (or before reaching `stop_pc`).
    #[allow(dead_code)]
    fn is_reg_dead_after_pc(code: &[Instr], start_pc: usize, reg: u16, stop_pc: usize) -> bool {
        let code_len = code.len();
        if start_pc >= code_len {
            return true;
        }
        let mut vis = vec![false; code_len];
        let mut st = vec![start_pc];
        vis[start_pc] = true;
        while let Some(pc) = st.pop() {
            if pc == stop_pc {
                continue;
            }
            let ins = code[pc];
            if bb_cse::instr_reads_reg(ins, reg) {
                return false;
            }
            if bb_cse::instr_writes_reg(ins, reg) {
                continue;
            }
            let mut push = |t: usize| {
                if t < code_len && !vis[t] {
                    vis[t] = true;
                    st.push(t);
                }
            };
            match ins.op {
                Op::Jump => push(ins.get_u32() as usize),
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    push(ins.get_u32() as usize);
                    push(pc + 1);
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    push(ins.b as usize);
                    push(pc + 1);
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => push(pc + 1),
            }
        }
        true
    }

    /// Analyze up to 8 non-overlapping non-escaping `const m = re.exec(str)` sites (works in BOTH
    /// looping AND non-looping tokenizer helpers like Marked/YAML!), supporting `Number(m[k])`,
    /// `m[k].length`, `m[k]` (`0 <= k < 32`), and `m.index` over ONE shared 288-byte stack buffer!
    #[allow(clippy::too_many_arguments)]
    fn analyze_virtual_matches(
        vm: &Vm,
        chunk: &Chunk,
        n_regs: usize,
        is_jump_target: &[bool],
        loop_spans: &[(usize, usize)],
        skip_pc: &[bool],
        fused_add_bitor: &[Option<FusedAddBitOr>],
        reg_read_count: &[u32],
        captured_locals: &[bool],
        fast_iter_slot: &[i16],
        pin_map: &[Option<(Reg, PinRepr)>],
        inline_plan: &CallerInlinePlan,
        sroa_pc_actions: &[SroaPcAction],
        shape_split_regions: &[ShapeSplitRegion],
        fast_loop_ranges: &[(usize, usize)],
        no_gc_safepoint_hdrs: &mut Vec<usize>,
        virtual_match_or_sroa_live_pcs: &mut [bool],
    ) -> Vec<VirtualMatchPlan> {
        let mut results: Vec<VirtualMatchPlan> = Vec::new();
        if vm.orig_regexp_exec_oid == INVALID_OBJ {
            return results;
        }
        // Fast O(prop_ics) early exit: skip all CFG/constant/pred allocations on chunks with zero `.exec`!
        let Some(exec_atom) = vm.interner.lookup("exec") else {
            return results;
        };
        if !chunk.shared.prop_ic_atoms.contains(&exec_atom) {
            return results;
        }
        let code_len = chunk.code.len();
        let number_ctor_oid = vm
            .interner
            .lookup("Number")
            .and_then(|a| vm.get_global(a))
            .and_then(Value::as_obj_id)
            .filter(|&oid| {
                vm.heap
                    .objects
                    .get(oid as usize)
                    .is_some_and(|o| (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::NativeFn)
            })
            .unwrap_or(INVALID_OBJ);

        let is_blocked_pc = |pc: usize| -> bool {
            skip_pc[pc]
                || fused_add_bitor.get(pc).copied().flatten().is_some()
                || !matches!(
                    sroa_pc_actions.get(pc).copied().unwrap_or(SroaPcAction::None),
                    SroaPcAction::None
                )
                || inline_plan.site_at_pc(pc).is_some()
                || inline_plan.is_fused_get_prop(pc)
                || shape_split_regions
                    .iter()
                    .any(|r| pc >= r.start_pc && pc < r.end_pc)
                || fast_loop_ranges.iter().any(|&(h, b)| pc >= h && pc <= b)
        };

        // Precompute intra-block constant `LoadInt`, `LoadNull`/`LoadUndefined`, & `GetGlobal` defs.
        let mut const_int_at: Vec<Vec<Option<i32>>> = vec![Vec::new(); code_len];
        let mut is_nullish_at: Vec<Vec<bool>> = vec![Vec::new(); code_len];
        let mut global_at: Vec<Vec<Option<Atom>>> = vec![Vec::new(); code_len];
        {
            let mut ci: Vec<Option<i32>> = vec![None; n_regs];
            let mut nl = vec![false; n_regs];
            let mut gl: Vec<Option<Atom>> = vec![None; n_regs];
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if is_jump_target[pc] {
                    ci.fill(None);
                    nl.fill(false);
                    gl.fill(None);
                }
                if matches!(
                    ins.op,
                    Op::GetElem
                        | Op::Call
                        | Op::StrictEqJumpFalse
                        | Op::StrictNeqJumpFalse
                        | Op::StrictEq
                        | Op::StrictNeq
                        | Op::Eq
                        | Op::Neq
                ) {
                    const_int_at[pc] = ci.clone();
                    is_nullish_at[pc] = nl.clone();
                    global_at[pc] = gl.clone();
                }
                match ins.op {
                    Op::LoadInt if (ins.dst as usize) < n_regs => {
                        ci[ins.dst as usize] = Some(ins.get_i32());
                        nl[ins.dst as usize] = false;
                        gl[ins.dst as usize] = None;
                    }
                    Op::LoadNull | Op::LoadUndefined if (ins.dst as usize) < n_regs => {
                        ci[ins.dst as usize] = None;
                        nl[ins.dst as usize] = true;
                        gl[ins.dst as usize] = None;
                    }
                    Op::GetGlobal if (ins.dst as usize) < n_regs => {
                        ci[ins.dst as usize] = None;
                        nl[ins.dst as usize] = false;
                        gl[ins.dst as usize] = Some(Atom(ins.get_u32()));
                    }
                    Op::Move if (ins.dst as usize) < n_regs && (ins.a as usize) < n_regs => {
                        ci[ins.dst as usize] = ci[ins.a as usize];
                        nl[ins.dst as usize] = nl[ins.a as usize];
                        gl[ins.dst as usize] = gl[ins.a as usize];
                    }
                    _ => {
                        let (w0, w1) = bb_cse::instr_written_regs(ins);
                        for w in [w0, w1].into_iter().flatten() {
                            if (w as usize) < n_regs {
                                ci[w as usize] = None;
                                nl[w as usize] = false;
                                gl[w as usize] = None;
                            }
                        }
                    }
                }
                if matches!(
                    ins.op,
                    Op::Jump | Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally
                ) {
                    ci.fill(None);
                    nl.fill(false);
                    gl.fill(None);
                }
            }
        }

        // Helper: prove `reg` is dead (never read before write/exec_pc) from `start_pc`.
        let is_dead_from = |start_pc: usize, reg: u16, def_pc: usize| -> bool {
            is_reg_dead_after_pc(&chunk.code, start_pc, reg, def_pc)
        };

        // Precompute backward CFG predecessors so we can compute exact live-range PCs for each
        // accepted site (guaranteeing ZERO overlap on the shared 288-byte stack buffer!).
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); code_len];
        for (pc, &ci) in chunk.code.iter().enumerate() {
            match ci.op {
                Op::Jump => {
                    let t = ci.get_u32() as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ci.get_u32() as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ci.b as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => {
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
            }
        }

        let mut claimed_buffer_live = vec![false; code_len];
        let mut claimed_pcs = vec![false; code_len];

        for (exec_pc, &ins) in chunk.code.iter().enumerate() {
            if results.len() >= 8 {
                break;
            }
            if ins.op != Op::CallThis
                || ins.flags != 1
                || is_blocked_pc(exec_pc)
                || claimed_pcs[exec_pc]
                || claimed_buffer_live[exec_pc]
            {
                continue;
            }
            let fn_reg = ins.a;
            let re_reg = ins.b;
            let str_reg = ins.b.wrapping_add(1);
            if (str_reg as usize) >= n_regs {
                continue;
            }

            // Verify preceding `GetProp(fn_reg, re_reg, ic)` with atom `"exec"`.
            let mut is_exec = false;
            let start = exec_pc.saturating_sub(24);
            let mut p = exec_pc;
            while p > start {
                if is_jump_target[p] {
                    break;
                }
                p -= 1;
                let prev = chunk.code[p];
                if prev.op == Op::GetProp && prev.dst == fn_reg && prev.a == re_reg {
                    if let Some(atom) = chunk.prop_ic_atom_opt(prev.b as usize) {
                        if vm.interner.resolve(atom) == "exec" {
                            is_exec = true;
                        }
                    }
                    break;
                }
                if jump_target(prev).is_some()
                    || bb_cse::instr_writes_reg(prev, fn_reg)
                    || bb_cse::instr_writes_reg(prev, re_reg)
                {
                    break;
                }
            }
            if !is_exec {
                continue;
            }

            // Optional immediate `Move m_reg, tmp` fusion (`const m = LINE_RE.exec(line)`).
            let (m_reg, move_pc) = if exec_pc + 1 < code_len
                && !is_jump_target[exec_pc + 1]
                && !is_blocked_pc(exec_pc + 1)
                && !claimed_pcs[exec_pc + 1]
                && chunk.code[exec_pc + 1].op == Op::Move
                && chunk.code[exec_pc + 1].a == ins.dst
                && (ins.dst as usize) < n_regs
                && (reg_read_count[ins.dst as usize] == 1
                    || is_dead_from(exec_pc + 2, ins.dst, usize::MAX))
            {
                (chunk.code[exec_pc + 1].dst, Some(exec_pc + 1))
            } else {
                (ins.dst, None)
            };
            let mi = m_reg as usize;
            if mi >= n_regs
                || m_reg == re_reg
                || m_reg == fn_reg
                || m_reg == str_reg
                || captured_locals[mi]
                || fast_iter_slot.get(mi).copied().unwrap_or(-1) >= 0
                || pin_map
                    .get(mi)
                    .copied()
                    .flatten()
                    .is_some_and(|(_, rp)| rp == PinRepr::UnboxedI32)
            {
                continue;
            }

            let def_pc = move_pc.unwrap_or(exec_pc);
            // Full monotonic reaching-definitions for `m_reg` across ALL CFG edges (including
            // inner-loop backedges — unlocking `L4_marked` `list` / `emStrong` / `#s` & `#r`!):
            let mut from_exec = vec![false; code_len];
            let mut from_other = vec![false; code_len];
            let mut in_work = vec![false; code_len];
            let mut work: Vec<usize> = Vec::with_capacity(code_len.min(64));
            from_other[0] = true;
            in_work[0] = true;
            work.push(0);
            while let Some(pc) = work.pop() {
                in_work[pc] = false;
                let ci = chunk.code[pc];
                let (out_e, out_o) = if pc == def_pc {
                    (true, false)
                } else if pc != exec_pc && bb_cse::instr_writes_reg(ci, m_reg) {
                    (false, true)
                } else {
                    (from_exec[pc], from_other[pc])
                };
                let mut push_e = |tgt: usize| {
                    if tgt >= code_len {
                        return;
                    }
                    let mut ch = false;
                    if out_e && !from_exec[tgt] {
                        from_exec[tgt] = true;
                        ch = true;
                    }
                    if out_o && !from_other[tgt] {
                        from_other[tgt] = true;
                        ch = true;
                    }
                    if ch && !in_work[tgt] {
                        in_work[tgt] = true;
                        work.push(tgt);
                    }
                };
                match ci.op {
                    Op::Jump => push_e(ci.get_u32() as usize),
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        push_e(ci.get_u32() as usize);
                        push_e(pc + 1);
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        push_e(ci.b as usize);
                        push_e(pc + 1);
                    }
                    Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                    _ => push_e(pc + 1),
                }
            }

            // Audit ONLY reads of `m_reg` actually reached by `def_pc`!
            let mut v_skip_pcs = vec![false; code_len];
            let mut uses_at_pc: Vec<Option<VMatchUseKind>> = vec![None; code_len];
            if let Some(mpc) = move_pc {
                v_skip_pcs[mpc] = true;
            }
            let mut valid = true;
            let mut use_count = 0usize;
            let mut use_pcs: Vec<usize> = Vec::new();

            for (pc, &ci) in chunk.code.iter().enumerate() {
                if pc == exec_pc || Some(pc) == move_pc || !from_exec[pc] {
                    continue;
                }
                if !bb_cse::instr_reads_reg(ci, m_reg) {
                    continue;
                }
                if from_other[pc] {
                    valid = false;
                    break;
                }
                match ci.op {
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish
                    | Op::Not => {}
                    Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                        let other = if ci.dst == m_reg { ci.a } else { ci.dst };
                        if !is_nullish_at[pc]
                            .get(other as usize)
                            .copied()
                            .unwrap_or(false)
                        {
                            valid = false;
                            break;
                        }
                    }
                    Op::StrictEq | Op::StrictNeq | Op::Eq | Op::Neq => {
                        let other = if ci.a == m_reg { ci.b } else { ci.a };
                        if !is_nullish_at[pc]
                            .get(other as usize)
                            .copied()
                            .unwrap_or(false)
                        {
                            valid = false;
                            break;
                        }
                    }
                    Op::GetProp if ci.a == m_reg && ci.dst != m_reg => {
                        if is_blocked_pc(pc) || claimed_pcs[pc] {
                            valid = false;
                            break;
                        }
                        let is_index = chunk
                            .prop_ics
                            .get(ci.b as usize)
                            .is_some_and(|ic| vm.interner.resolve(ic.atom) == "index");
                        if !is_index {
                            valid = false;
                            break;
                        }
                        uses_at_pc[pc] = Some(VMatchUseKind::MatchIndex {
                            ic_idx: ci.b,
                            dst: ci.dst,
                        });
                        use_pcs.push(pc);
                        use_count += 1;
                    }
                    Op::GetElem if ci.a == m_reg && ci.b != m_reg && ci.dst != m_reg => {
                        if is_blocked_pc(pc) || claimed_pcs[pc] {
                            valid = false;
                            break;
                        }
                        let Some(k) = const_int_at[pc].get(ci.b as usize).copied().flatten() else {
                            valid = false;
                            break;
                        };
                        if !(0..32).contains(&k) {
                            valid = false;
                            break;
                        }
                        let cap_idx = k as u8;
                        let elem_dst = ci.dst;
                        let mut fused = false;
                        if pc + 1 < code_len
                            && !is_jump_target[pc + 1]
                            && !is_blocked_pc(pc + 1)
                            && !claimed_pcs[pc + 1]
                            && (elem_dst as usize) < n_regs
                            && !captured_locals[elem_dst as usize]
                        {
                            let nxt = chunk.code[pc + 1];
                            let single_use = elem_dst == nxt.dst
                                || reg_read_count[elem_dst as usize] == 1
                                || is_dead_from(pc + 2, elem_dst, usize::MAX);
                            if single_use
                                && nxt.op == Op::Call
                                && nxt.flags == 1
                                && nxt.b == elem_dst
                                && number_ctor_oid != INVALID_OBJ
                            {
                                let is_num_glob = global_at[pc + 1]
                                    .get(nxt.a as usize)
                                    .copied()
                                    .flatten()
                                    .is_some_and(|a| vm.interner.resolve(a) == "Number");
                                if is_num_glob {
                                    v_skip_pcs[pc] = true;
                                    uses_at_pc[pc + 1] = Some(VMatchUseKind::ParseNumber {
                                        cap_idx,
                                        num_fn_reg: nxt.a,
                                        dst: nxt.dst,
                                    });
                                    use_pcs.push(pc + 1);
                                    use_count += 1;
                                    fused = true;
                                }
                            } else if single_use
                                && (nxt.op == Op::GetLength
                                    || (nxt.op == Op::GetProp
                                        && chunk
                                            .prop_ics
                                            .get(nxt.b as usize)
                                            .is_some_and(|ic| ic.atom == atoms::LENGTH)))
                                && nxt.a == elem_dst
                            {
                                v_skip_pcs[pc] = true;
                                uses_at_pc[pc + 1] = Some(VMatchUseKind::CapLength {
                                    cap_idx,
                                    dst: nxt.dst,
                                });
                                use_pcs.push(pc + 1);
                                use_count += 1;
                                fused = true;
                            }
                        }
                        if !fused {
                            uses_at_pc[pc] = Some(VMatchUseKind::ReadCapStr {
                                cap_idx,
                                dst: elem_dst,
                            });
                            use_pcs.push(pc);
                            use_count += 1;
                        }
                    }
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }

            if !valid || use_count == 0 {
                continue;
            }

            // Compute exact stack-buffer live range (backward from `use_pcs` to `exec_pc`)
            // and reject if it overlaps ANY previously accepted site's live range or exec_pc!
            let mut buf_live = vec![false; code_len];
            let mut bstack = use_pcs;
            for &u in &bstack {
                buf_live[u] = true;
            }
            while let Some(cur) = bstack.pop() {
                if cur == exec_pc {
                    continue;
                }
                for &pr in &preds[cur] {
                    if (pr == exec_pc || from_exec[pr]) && !buf_live[pr] {
                        buf_live[pr] = true;
                        bstack.push(pr);
                    }
                }
            }
            let overlaps = (0..code_len).any(|pc| {
                (buf_live[pc] && claimed_buffer_live[pc])
                    || ((pc == exec_pc || v_skip_pcs[pc] || uses_at_pc[pc].is_some())
                        && claimed_pcs[pc])
            });
            if overlaps {
                continue;
            }
            for &(hdr, _) in loop_spans {
                if hdr < code_len && buf_live[hdr] && !no_gc_safepoint_hdrs.contains(&hdr) {
                    no_gc_safepoint_hdrs.push(hdr);
                }
            }
            for pc in 0..code_len {
                if buf_live[pc] {
                    claimed_buffer_live[pc] = true;
                    virtual_match_or_sroa_live_pcs[pc] = true;
                }
                if pc == exec_pc || v_skip_pcs[pc] || uses_at_pc[pc].is_some() {
                    claimed_pcs[pc] = true;
                }
            }
            results.push(VirtualMatchPlan {
                exec_pc,
                m_reg,
                fn_reg,
                re_reg,
                str_reg,
                number_ctor_oid,
                skip_pcs: v_skip_pcs,
                uses_at_pc,
            });
        }
        results
    }

    /// Analyze up to 2 non-escaping `const keys = Object.keys(obj)` sites, virtualizing `keys`
    /// onto a 32-byte `VirtualKeysSlot` stack cursor (`shape_own_keys_cache`, 0 heap allocations!)
    /// and fusing downstream `obj[k]` (`k = keys[i]`) into direct slot loads!
    #[allow(clippy::too_many_arguments)]
    fn analyze_virtual_obj_keys(
        vm: &Vm,
        chunk: &Chunk,
        n_regs: usize,
        is_jump_target: &[bool],
        loop_spans: &[(usize, usize)],
        skip_pc: &[bool],
        fused_add_bitor: &[Option<FusedAddBitOr>],
        reg_read_count: &[u32],
        captured_locals: &[bool],
        fast_iter_slot: &[i16],
        pin_map: &[Option<(Reg, PinRepr)>],
        inline_plan: &CallerInlinePlan,
        sroa_pc_actions: &[SroaPcAction],
        shape_split_regions: &[ShapeSplitRegion],
        fast_loop_ranges: &[(usize, usize)],
        virtual_matches: &[VirtualMatchPlan],
        vkeys_val_loads: &mut Vec<Option<VKeysValLoad>>,
        no_gc_safepoint_hdrs: &mut Vec<usize>,
    ) -> Vec<VirtualObjKeysPlan> {
        let mut results: Vec<VirtualObjKeysPlan> = Vec::new();
        let Some(expected_fn_oid) = check_orig_object_keys_clean(vm) else {
            return results;
        };
        let Some(keys_atom) = vm.interner.lookup("keys") else {
            return results;
        };
        let Some(object_atom) = vm.interner.lookup("Object") else {
            return results;
        };
        if !chunk.shared.prop_ic_atoms.contains(&keys_atom) {
            return results;
        }
        let code_len = chunk.code.len();
        let is_blocked_pc = |pc: usize| -> bool {
            skip_pc[pc]
                || fused_add_bitor.get(pc).copied().flatten().is_some()
                || !matches!(
                    sroa_pc_actions.get(pc).copied().unwrap_or(SroaPcAction::None),
                    SroaPcAction::None
                )
                || inline_plan.site_at_pc(pc).is_some()
                || inline_plan.is_fused_get_prop(pc)
                || shape_split_regions
                    .iter()
                    .any(|r| pc >= r.start_pc && pc < r.end_pc)
                || fast_loop_ranges.iter().any(|&(h, b)| pc >= h && pc <= b)
                || virtual_matches
                    .iter()
                    .any(|v| v.exec_pc == pc || v.skip_pcs[pc] || v.uses_at_pc[pc].is_some())
        };

        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); code_len];
        for (pc, &ci) in chunk.code.iter().enumerate() {
            match ci.op {
                Op::Jump => {
                    let t = ci.get_u32() as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ci.get_u32() as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ci.b as usize;
                    if t < code_len {
                        preds[t].push(pc);
                    }
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
                Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                _ => {
                    if pc + 1 < code_len {
                        preds[pc + 1].push(pc);
                    }
                }
            }
        }

        let mut claimed_pcs = vec![false; code_len];
        for (call_pc, &ins) in chunk.code.iter().enumerate() {
            if results.len() >= 2 {
                break;
            }
            if ins.op != Op::CallThis
                || ins.flags != 1
                || is_blocked_pc(call_pc)
                || claimed_pcs[call_pc]
            {
                continue;
            }
            let fn_reg = ins.a;
            let base_reg = ins.b;
            let arg_reg = base_reg.wrapping_add(1);
            if (arg_reg as usize) >= n_regs {
                continue;
            }

            // Verify preceding `GetGlobal(base_reg, "Object") -> GetProp(fn_reg, base_reg, "keys")`
            let mut gp_pc_opt = None;
            let start = call_pc.saturating_sub(12);
            let mut p = call_pc;
            while p > start {
                if is_jump_target[p] {
                    break;
                }
                p -= 1;
                let prev = chunk.code[p];
                if prev.op == Op::GetProp && prev.dst == fn_reg && prev.a == base_reg {
                    if chunk
                        .prop_ics
                        .get(prev.b as usize)
                        .is_some_and(|ic| ic.atom == keys_atom)
                    {
                        gp_pc_opt = Some(p);
                    }
                    break;
                }
                if jump_target(prev).is_some()
                    || bb_cse::instr_writes_reg(prev, fn_reg)
                    || bb_cse::instr_writes_reg(prev, base_reg)
                {
                    break;
                }
            }
            let Some(gp_pc) = gp_pc_opt else {
                continue;
            };
            let mut has_obj_glob = false;
            let start2 = gp_pc.saturating_sub(8);
            let mut p2 = gp_pc;
            while p2 > start2 {
                if is_jump_target[p2] {
                    break;
                }
                p2 -= 1;
                let prev2 = chunk.code[p2];
                if prev2.op == Op::GetGlobal && prev2.dst == base_reg {
                    has_obj_glob = Atom(prev2.get_u32()) == object_atom;
                    break;
                }
                if jump_target(prev2).is_some() || bb_cse::instr_writes_reg(prev2, base_reg) {
                    break;
                }
            }
            if !has_obj_glob {
                continue;
            }

            let (keys_reg, move_pc) = if call_pc + 1 < code_len
                && !is_jump_target[call_pc + 1]
                && !is_blocked_pc(call_pc + 1)
                && !claimed_pcs[call_pc + 1]
                && chunk.code[call_pc + 1].op == Op::Move
                && chunk.code[call_pc + 1].a == ins.dst
                && (ins.dst as usize) < n_regs
                && (reg_read_count[ins.dst as usize] == 1
                    || is_reg_dead_after_pc(&chunk.code, call_pc + 2, ins.dst, usize::MAX))
            {
                (chunk.code[call_pc + 1].dst, Some(call_pc + 1))
            } else {
                (ins.dst, None)
            };
            let ki = keys_reg as usize;
            if ki >= n_regs
                || keys_reg == fn_reg
                || keys_reg == base_reg
                || keys_reg == arg_reg
                || captured_locals[ki]
                || fast_iter_slot.get(ki).copied().unwrap_or(-1) >= 0
                || pin_map
                    .get(ki)
                    .copied()
                    .flatten()
                    .is_some_and(|(_, rp)| rp == PinRepr::UnboxedI32)
            {
                continue;
            }

            let def_pc = move_pc.unwrap_or(call_pc);
            let mut from_keys = vec![false; code_len];
            let mut from_other = vec![false; code_len];
            let mut in_work = vec![false; code_len];
            let mut work: Vec<usize> = Vec::with_capacity(code_len.min(64));
            from_other[0] = true;
            in_work[0] = true;
            work.push(0);
            while let Some(pc) = work.pop() {
                in_work[pc] = false;
                let ci = chunk.code[pc];
                let (out_k, out_o) = if pc == def_pc {
                    (true, false)
                } else if pc != call_pc && bb_cse::instr_writes_reg(ci, keys_reg) {
                    (false, true)
                } else {
                    (from_keys[pc], from_other[pc])
                };
                let mut push_k = |tgt: usize| {
                    if tgt >= code_len {
                        return;
                    }
                    let mut ch = false;
                    if out_k && !from_keys[tgt] {
                        from_keys[tgt] = true;
                        ch = true;
                    }
                    if out_o && !from_other[tgt] {
                        from_other[tgt] = true;
                        ch = true;
                    }
                    if ch && !in_work[tgt] {
                        in_work[tgt] = true;
                        work.push(tgt);
                    }
                };
                match ci.op {
                    Op::Jump => push_k(ci.get_u32() as usize),
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        push_k(ci.get_u32() as usize);
                        push_k(pc + 1);
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        push_k(ci.b as usize);
                        push_k(pc + 1);
                    }
                    Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                    _ => push_k(pc + 1),
                }
            }

            let mut vk_skip_pcs = vec![false; code_len];
            let mut uses_at_pc: Vec<Option<VKeysUseKind>> = vec![None; code_len];
            if let Some(mpc) = move_pc {
                vk_skip_pcs[mpc] = true;
            }
            let mut valid = true;
            let mut use_pcs: Vec<usize> = Vec::new();
            let mut key_at_sites: Vec<(usize, u16, u16)> = Vec::new();

            for (pc, &ci) in chunk.code.iter().enumerate() {
                if pc == call_pc || Some(pc) == move_pc || !from_keys[pc] {
                    continue;
                }
                if !bb_cse::instr_reads_reg(ci, keys_reg) {
                    continue;
                }
                if from_other[pc] || is_blocked_pc(pc) || claimed_pcs[pc] {
                    valid = false;
                    break;
                }
                match ci.op {
                    Op::GetLength if ci.a == keys_reg && ci.dst != keys_reg => {
                        uses_at_pc[pc] = Some(VKeysUseKind::Length {
                            dst: ci.dst,
                            ic_idx: None,
                        });
                        use_pcs.push(pc);
                    }
                    Op::GetProp
                        if ci.a == keys_reg
                            && ci.dst != keys_reg
                            && chunk
                                .prop_ics
                                .get(ci.b as usize)
                                .is_some_and(|ic| ic.atom == atoms::LENGTH) =>
                    {
                        uses_at_pc[pc] = Some(VKeysUseKind::Length {
                            dst: ci.dst,
                            ic_idx: Some(ci.b),
                        });
                        use_pcs.push(pc);
                    }
                    Op::GetElem
                        if ci.a == keys_reg && ci.b != keys_reg && ci.dst != keys_reg =>
                    {
                        uses_at_pc[pc] = Some(VKeysUseKind::KeyAt {
                            dst: ci.dst,
                            idx_reg: ci.b,
                        });
                        use_pcs.push(pc);
                        if ci.dst != ci.b {
                            key_at_sites.push((pc, ci.dst, ci.b));
                        }
                    }
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid || use_pcs.is_empty() {
                continue;
            }

            // Intra-iteration forward dataflow for `k_reg = keys[idx_reg]` -> fuse `obj[k_reg]`!
            let slot_idx = results.len() as u8;
            // State: 0 = unvisited, 1 = Some((k_reg, idx_reg)), 2 = conflict/None
            let mut kstate: Vec<(u8, u16, u16)> = vec![(0, 0, 0); code_len];
            for &(kpc, kdst, idx_r) in &key_at_sites {
                if kpc + 1 < code_len {
                    kstate[kpc + 1] = (1, kdst, idx_r);
                }
            }
            for pc in 0..code_len {
                if kstate[pc].0 != 1 || !from_keys[pc] {
                    continue;
                }
                let (_, mut kr, idx_r) = kstate[pc];
                let ci = chunk.code[pc];
                let mut alive = true;
                if uses_at_pc[pc].is_some() {
                    if let Some(VKeysUseKind::KeyAt { dst, idx_reg }) = uses_at_pc[pc] {
                        if dst != idx_reg {
                            kr = dst;
                            if idx_reg != idx_r {
                                alive = false;
                            }
                        } else {
                            alive = false;
                        }
                    } else if bb_cse::instr_writes_reg(ci, kr)
                        || bb_cse::instr_writes_reg(ci, idx_r)
                    {
                        alive = false;
                    }
                } else if ci.op == Op::Move && ci.a == kr && ci.dst != idx_r {
                    // Track `const k = tmp` move!
                    if bb_cse::instr_writes_reg(ci, idx_r) {
                        alive = false;
                    } else {
                        kr = ci.dst;
                    }
                } else if bb_cse::instr_writes_reg(ci, kr) || bb_cse::instr_writes_reg(ci, idx_r) {
                    // Still allow `GetElem kr, obj, kr` (`k = obj[k]`) to match AT `pc` before killing `kr`!
                    if ci.op == Op::GetElem
                        && ci.b == kr
                        && ci.a != keys_reg
                        && !is_blocked_pc(pc)
                        && !claimed_pcs[pc]
                    {
                        if vkeys_val_loads.is_empty() {
                            vkeys_val_loads.resize(code_len, None);
                        }
                        if vkeys_val_loads[pc].is_none() {
                            vkeys_val_loads[pc] = Some(VKeysValLoad {
                                slot_idx,
                                obj_reg: ci.a,
                                k_reg: kr,
                                idx_reg: idx_r,
                                dst: ci.dst,
                            });
                            use_pcs.push(pc);
                        }
                    }
                    alive = false;
                } else if ci.op == Op::GetElem
                    && ci.b == kr
                    && ci.a != keys_reg
                    && !is_blocked_pc(pc)
                    && !claimed_pcs[pc]
                {
                    if vkeys_val_loads.is_empty() {
                        vkeys_val_loads.resize(code_len, None);
                    }
                    if vkeys_val_loads[pc].is_none() {
                        vkeys_val_loads[pc] = Some(VKeysValLoad {
                            slot_idx,
                            obj_reg: ci.a,
                            k_reg: kr,
                            idx_reg: idx_r,
                            dst: ci.dst,
                        });
                        use_pcs.push(pc);
                    }
                }
                let prop_fwd = |tgt: usize, alive: bool, kr: u16, idx_r: u16, ks: &mut [(u8, u16, u16)]| {
                    if tgt <= pc || tgt >= code_len {
                        return;
                    }
                    if !alive {
                        ks[tgt].0 = 2;
                        return;
                    }
                    match ks[tgt].0 {
                        0 => ks[tgt] = (1, kr, idx_r),
                        1 => {
                            if ks[tgt].1 != kr || ks[tgt].2 != idx_r {
                                ks[tgt].0 = 2;
                            }
                        }
                        _ => {}
                    }
                };
                match ci.op {
                    Op::Jump => prop_fwd(ci.get_u32() as usize, alive, kr, idx_r, &mut kstate),
                    Op::JumpIfFalse
                    | Op::JumpIfTrue
                    | Op::JumpIfNullish
                    | Op::JumpIfNotNullish => {
                        prop_fwd(ci.get_u32() as usize, alive, kr, idx_r, &mut kstate);
                        prop_fwd(pc + 1, alive, kr, idx_r, &mut kstate);
                    }
                    Op::LtJumpFalse
                    | Op::LteJumpFalse
                    | Op::GtJumpFalse
                    | Op::GteJumpFalse
                    | Op::StrictEqJumpFalse
                    | Op::StrictNeqJumpFalse => {
                        prop_fwd(ci.b as usize, alive, kr, idx_r, &mut kstate);
                        prop_fwd(pc + 1, alive, kr, idx_r, &mut kstate);
                    }
                    Op::Return | Op::ReturnUndefined | Op::Throw | Op::EndFinally => {}
                    _ => prop_fwd(pc + 1, alive, kr, idx_r, &mut kstate),
                }
            }

            let mut buf_live = vec![false; code_len];
            let mut bstack = use_pcs;
            for &u in &bstack {
                buf_live[u] = true;
            }
            while let Some(cur) = bstack.pop() {
                if cur == call_pc {
                    continue;
                }
                for &pr in &preds[cur] {
                    if (pr == call_pc || from_keys[pr]) && !buf_live[pr] {
                        buf_live[pr] = true;
                        bstack.push(pr);
                    }
                }
            }
            let _ = (loop_spans, &*no_gc_safepoint_hdrs);
            for pc in 0..code_len {
                if pc == call_pc || vk_skip_pcs[pc] || uses_at_pc[pc].is_some() {
                    claimed_pcs[pc] = true;
                }
            }
            if !vkeys_val_loads.is_empty() {
                for (pc, vl) in vkeys_val_loads.iter().enumerate() {
                    if vl.is_some_and(|v| v.slot_idx == slot_idx) {
                        claimed_pcs[pc] = true;
                    }
                }
            }
            results.push(VirtualObjKeysPlan {
                slot_idx,
                call_pc,
                keys_reg,
                fn_reg,
                base_reg,
                arg_reg,
                expected_fn_oid,
                skip_pcs: vk_skip_pcs,
                uses_at_pc,
            });
        }
        results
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
                    if !dead_undef_pc.get(pc).copied().unwrap_or(false) {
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
        /// Optional cached `(rsp_off, max_ov_idx)` for direct 2-insn `this.prop` overflow loads!
        this_ov_ptr_off: Option<(i32, u32)>,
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
        hints: std::rc::Rc<CalleeLocalHints>,
        /// Exact `(atom, kind)` pairs folded via `emit_known_this_get_prop` inside this branch.
        folded_this_props: Vec<(Atom, KnownSlotKind)>,
        /// Exact depth-2 zero-guard `this.method()` calls folded inside this branch.
        folded_depth2_calls: Vec<InlineShapeReq>,
    }

    pub(super) struct CalleeLocalHints {
        is_jump_target: Vec<bool>,
        float_known_pc: Vec<u8>,
        rhs_const_i32: Vec<Option<i32>>,
        strict_eq_interned_str_pc: Vec<bool>,
        call_arg_f64_mask: Vec<u8>,
        init_undef_locals: Vec<u16>,
        returns_float: bool,
    }

    #[inline]
    fn get_callee_local_hints(
        cache: &mut FxHashMap<(usize, u8), std::rc::Rc<CalleeLocalHints>>,
        callee_chunk_idx: usize,
        chunk: &Chunk,
        arg_f64_mask: u8,
    ) -> std::rc::Rc<CalleeLocalHints> {
        if let Some(existing) = cache.get(&(callee_chunk_idx, arg_f64_mask)) {
            return std::rc::Rc::clone(existing);
        }
        let built = std::rc::Rc::new(analyze_callee_local_hints(chunk, arg_f64_mask));
        cache.insert((callee_chunk_idx, arg_f64_mask), std::rc::Rc::clone(&built));
        built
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
        let mut strict_eq_interned_str_pc = vec![false; code_len];
        let mut cur_interned_str = vec![false; n_regs];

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
                cur_interned_str.fill(false);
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

            // Record `rhs_const_i32` and `strict_eq_interned_str_pc`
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
                    if ((ins.dst as usize) < n_regs && cur_interned_str[ins.dst as usize])
                        || ((ins.a as usize) < n_regs && cur_interned_str[ins.a as usize])
                    {
                        strict_eq_interned_str_pc[pc] = true;
                    }
                }
                Op::StrictEq | Op::StrictNeq => {
                    if ((ins.a as usize) < n_regs && cur_interned_str[ins.a as usize])
                        || ((ins.b as usize) < n_regs && cur_interned_str[ins.b as usize])
                    {
                        strict_eq_interned_str_pc[pc] = true;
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
                        cur_interned_str[d] = false;
                        reg_f64[d] = false;
                    }
                }
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        cur_const_i32[d] = None;
                        let c = chunk.consts.get(ins.get_u32() as usize);
                        reg_f64[d] = matches!(c, Some(Constant::Float(_)));
                        cur_interned_str[d] =
                            matches!(c, Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN);
                    }
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d < n_regs {
                        cur_const_i32[d] = if a < n_regs { cur_const_i32[a] } else { None };
                        cur_interned_str[d] = a < n_regs && cur_interned_str[a];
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
                        cur_interned_str[d] = false;
                    }
                }
                Op::Div => {
                    let d = ins.dst as usize;
                    if d < n_regs {
                        reg_f64[d] = true;
                        cur_const_i32[d] = None;
                        cur_interned_str[d] = false;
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
                        cur_interned_str[d] = false;
                    }
                }
                _ => {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    for w in [w0, w1].into_iter().flatten() {
                        let wi = w as usize;
                        if wi < n_regs {
                            reg_f64[wi] = false;
                            cur_const_i32[wi] = None;
                            cur_interned_str[wi] = false;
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
                cur_interned_str.fill(false);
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
            strict_eq_interned_str_pc,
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
            | Op::GetUpvalue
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
            Op::Return
            | Op::Throw
            | Op::SetUpvalue
            | Op::RequireObjectCoercible
            | Op::CloseUpvalues => {
                ins.a = ins.a.wrapping_add(base);
            }
            Op::Jump | Op::ReturnUndefined => {}
            _ => {}
        }
        ins
    }


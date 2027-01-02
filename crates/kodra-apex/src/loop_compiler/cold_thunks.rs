    /// Compile-time detection of `kodra_vm::prop_stub_index` 2-way shifted layout:
    /// `(((shape * MULT ^ atom) & 0x7FF) << 1)` -> Way 0 at even `idx`, Way 1 at `idx | 1` (`+16B`).
    const PROP_STUB_SHIFTED_2WAY: bool = kodra_vm::prop_stub_index(0, 1) == 2;

    const _: () = assert!(VM_NURSERY_CUR_OFF == std::mem::offset_of!(Vm, nursery_cur));
    const _: () = assert!(VM_NURSERY_END_OFF == std::mem::offset_of!(Vm, nursery_end));
    const _: () = assert!(VM_DIRTY_CARDS_PTR_OFF == std::mem::offset_of!(Vm, dirty_cards_ptr));
    const _: () = assert!(VM_LOOP_IC_BASES_PTR_OFF == std::mem::offset_of!(Vm, loop_ic_bases_ptr));
    const _: () = assert!(VM_SET_PROP_STUB_PTR_OFF == std::mem::offset_of!(Vm, set_prop_stub_ptr));
    const _: () = assert!(VM_STR_ELEM_STUB_PTR_OFF == std::mem::offset_of!(Vm, str_elem_stub_ptr));
    const _: () =
        assert!(VM_SET_STR_ELEM_STUB_PTR_OFF == std::mem::offset_of!(Vm, set_str_elem_stub_ptr));

    /// Bit 16 of packed `ic_idx_and_flags` passed to `get_prop_thunk`:
    /// `atom` is one of `LENGTH | NAME | SIZE` (only `ObjKind::Plain` may hit IC/stub cache).
    const GET_PROP_FLAG_SPECIAL: u32 = 1 << 16;
    /// Bit 17 of packed `ic_idx_and_flags` passed to `get_prop_thunk`:
    /// `atom == atoms::LENGTH` (`TAG_STR` must bypass `cell.str_val` and go to slow path).
    const GET_PROP_FLAG_LENGTH: u32 = 1 << 17;
    /// Bit 18 of packed `ic_idx_and_flags` passed to `get_prop_thunk`:
    /// call site supports multi-frame GC unwind on `JIT_GC_SAFEPOINT_BITS` (`Edx = 3`).
    const GET_PROP_FLAG_UNWINDABLE: u32 = 1 << 18;
    /// Bit 16 of packed `atom_ic` passed to `set_prop_thunk`:
    /// call site supports multi-frame GC unwind on `JIT_GC_SAFEPOINT_BITS` (`Eax = 3`).
    const SET_PROP_FLAG_UNWINDABLE: u32 = 1 << 16;
    /// Conservative direct JIT getter call-depth cap inside shared `get_prop_thunk`
    /// (safe even for max-size 384-reg frames: `128 * 4.5 KiB < 768 KiB` stack budget;
    /// deeper legitimate getter recursion seamlessly delegates to `loop_get_prop_fill_ic`).
    const GET_PROP_THUNK_MAX_GETTER_DEPTH: i32 = 128;

    /// Writable-only direct-mapped 16-byte entry for megamorphic `SetProp` overwrites
    /// (populated ONLY after verifying `shape.is_writable(slot) && !shape.may_have_own_accessor(atom)`
    /// — 100% sound even when `FLAG_HAS_OWN_META` is omitted for shape-embedded non-writable props!).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct SetPropStubEntry {
        pub shape_id: u32,
        pub atom_id: u32,
        /// Byte offset: `16 + slot*8` (inline) or `0x8000_0000 | ((slot - 6) * 8)` (overflow).
        pub enc: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<SetPropStubEntry>() == 16);
    const SET_PROP_STUB_CAP: usize = 2048;
    const SET_PROP_STUB_MASK: u32 = (SET_PROP_STUB_CAP as u32) - 1;

    impl SetPropStubEntry {
        pub(super) const EMPTY: Self = Self {
            shape_id: u32::MAX,
            atom_id: u32::MAX,
            enc: 0,
            _pad: 0,
        };
    }

    /// Direct-mapped 16-byte entry for megamorphic `obj[str_key]` reads (`walkAst`, `superjson`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct StrElemStubEntry {
        pub shape_id: u32,
        pub str_id: u32,
        /// Byte offset: `16 + slot*8` (inline) or `0x8000_0000 | ov_byte_off` (overflow).
        pub enc: u32,
        /// Low 32 bits of `vm.heap.total_gc_runs` at insert time (scrubbed in `evict_above_watermarks`).
        pub gc_gen: u32,
    }

    const _: () = assert!(std::mem::size_of::<StrElemStubEntry>() == 16);
    const STR_ELEM_STUB_CAP: usize = 1024;
    const STR_ELEM_STUB_MASK: u32 = (STR_ELEM_STUB_CAP as u32) - 1;

    impl StrElemStubEntry {
        pub(super) const EMPTY: Self = Self {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            enc: 0,
            gc_gen: u32::MAX,
        };
    }

    /// Writable-only direct-mapped 32-byte entry for megamorphic `obj[str_key] = val` stores &
    /// inline shape transitions (`superjson`, `Object.fromEntries`, object builders).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct SetStrElemStubEntry {
        pub shape_id: u32,
        pub str_id: u32,
        /// `16+slot*8` (inline overwrite), `0x4000_0000 | (16+slot*8)` (inline transition),
        /// or `0x8000_0000 | ov_byte_off` (overflow overwrite).
        pub enc: u32,
        pub new_shape: u32,
        /// Combined `proto_epoch.wrapping_add((total_gc_runs as u64) << 32)`.
        pub valid_epoch: u64,
        pub _pad: u64,
    }

    const _: () = assert!(std::mem::size_of::<SetStrElemStubEntry>() == 32);
    const SET_STR_ELEM_STUB_CAP: usize = 1024;
    const SET_STR_ELEM_STUB_MASK: u32 = (SET_STR_ELEM_STUB_CAP as u32) - 1;

    impl SetStrElemStubEntry {
        pub(super) const EMPTY: Self = Self {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            enc: 0,
            new_shape: u32::MAX,
            valid_epoch: u64::MAX,
            _pad: 0,
        };
    }

    /// Process-wide shared x86-64 cold IC thunks (emitted ONCE per process, ~3.8 KiB total).
    /// All per-VM stub cache pointers are loaded dynamically via `vm.set_prop_stub_ptr`,
    /// `vm.str_elem_stub_ptr`, and `vm.set_str_elem_stub_ptr` (`Rbx = vm`).
    #[derive(Clone, Copy, Default)]
    #[allow(dead_code)]
    pub(super) struct ColdThunkTable {
        pub(super) get_prop_thunk: usize,
        pub(super) get_way0_ext_thunk: usize,
        pub(super) set_prop_thunk: usize,
        pub(super) get_str_elem_thunk: usize,
        pub(super) set_str_elem_thunk: usize,
        pub(super) call_way1_thunk: usize,
        pub(super) call_miss_thunk: usize,
        pub(super) call_spec_thunk: usize,
        pub(super) inline_miss_prop_thunk: usize,
        pub(super) inline_miss_call_thunk: usize,
    }

    struct GlobalLoopThunks {
        _mem: ExecMem,
        table: ColdThunkTable,
    }

    // SAFETY: `_mem` holds immutable executable x86-64 thunks for the process lifetime;
    // `table` holds immutable function entry addresses inside `_mem`.
    unsafe impl Send for GlobalLoopThunks {}
    unsafe impl Sync for GlobalLoopThunks {}

    #[inline]
    pub(super) fn global_loop_thunks() -> ColdThunkTable {
        static GLOBAL: std::sync::OnceLock<GlobalLoopThunks> = std::sync::OnceLock::new();
        GLOBAL
            .get_or_init(|| {
                let mut mem = ExecMem::with_max_bytes(64 * 1024);
                let mut a = Assembler::with_capacity(8192);
                let get_off = a.pos();
                emit_get_prop_thunk(&mut a);
                let get_way0_ext_off = a.pos();
                emit_get_way0_ext_thunk(&mut a);
                let set_off = a.pos();
                emit_set_prop_thunk(&mut a);
                let get_str_elem_off = a.pos();
                emit_get_str_elem_thunk(&mut a);
                let set_str_elem_off = a.pos();
                emit_set_str_elem_thunk(&mut a);
                let (call_way1_off, call_miss_off, call_spec_off) = emit_call_cold_thunks(&mut a);
                let inline_miss_prop_off = a.pos();
                emit_inline_miss_prop_thunk(&mut a);
                let inline_miss_call_off = a.pos();
                emit_inline_miss_call_thunk(&mut a);

                let table = match a.finish().and_then(|code| mem.emit_code(&code)) {
                    Ok(base_ptr) => ColdThunkTable {
                        get_prop_thunk: (base_ptr as usize) + get_off,
                        get_way0_ext_thunk: (base_ptr as usize) + get_way0_ext_off,
                        set_prop_thunk: (base_ptr as usize) + set_off,
                        get_str_elem_thunk: (base_ptr as usize) + get_str_elem_off,
                        set_str_elem_thunk: (base_ptr as usize) + set_str_elem_off,
                        call_way1_thunk: (base_ptr as usize) + call_way1_off,
                        call_miss_thunk: (base_ptr as usize) + call_miss_off,
                        call_spec_thunk: (base_ptr as usize) + call_spec_off,
                        inline_miss_prop_thunk: (base_ptr as usize) + inline_miss_prop_off,
                        inline_miss_call_thunk: (base_ptr as usize) + inline_miss_call_off,
                    },
                    Err(_) => ColdThunkTable::default(),
                };
                GlobalLoopThunks { _mem: mem, table }
            })
            .table
    }

    #[derive(Default)]
    pub(super) struct ColdThunkCache {
        /// Owned pinned 2048-entry writable-only `SetProp` stub cache (dropped after `ExecMem`).
        pub(super) set_stub_cache: Option<Box<[SetPropStubEntry]>>,
        /// Owned pinned 1024-entry megamorphic `obj[str_key]` read stub cache.
        pub(super) str_elem_stub_cache: Option<Box<[StrElemStubEntry]>>,
        /// Owned pinned 1024-entry megamorphic `obj[str_key] = val` write/transition stub cache.
        pub(super) set_str_elem_stub_cache: Option<Box<[SetStrElemStubEntry]>>,
    }

    impl ColdThunkCache {
        #[inline]
        pub(super) fn ensure_stub_caches(&mut self) -> ColdThunkTable {
            self.set_stub_cache.get_or_insert_with(|| {
                vec![SetPropStubEntry::EMPTY; SET_PROP_STUB_CAP].into_boxed_slice()
            });
            self.str_elem_stub_cache.get_or_insert_with(|| {
                vec![StrElemStubEntry::EMPTY; STR_ELEM_STUB_CAP].into_boxed_slice()
            });
            self.set_str_elem_stub_cache.get_or_insert_with(|| {
                vec![SetStrElemStubEntry::EMPTY; SET_STR_ELEM_STUB_CAP].into_boxed_slice()
            });
            global_loop_thunks()
        }

        #[inline]
        pub(super) fn stub_ptrs(&self) -> (*mut u8, *mut u8, *mut u8) {
            let p1 = self
                .set_stub_cache
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_ptr() as *mut u8);
            let p2 = self
                .str_elem_stub_cache
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_ptr() as *mut u8);
            let p3 = self
                .set_str_elem_stub_cache
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_ptr() as *mut u8);
            (p1, p2, p3)
        }
    }

    /// Emit branchless L1 8 KiB generational card-table write barrier into `a`:
    /// `vm.dirty_cards_ptr[(oid >> 9) & 8191] = 1`.
    /// `oid_reg` holds `oid` in its low 32 bits (preserved unless aliased with a tmp).
    #[inline]
    fn emit_l1_write_barrier(
        a: &mut Assembler,
        oid_reg: Reg,
        ptr_tmp: Reg,
        idx_tmp: Reg,
        one_tmp: Reg,
    ) {
        debug_assert!(ptr_tmp != idx_tmp && ptr_tmp != one_tmp && idx_tmp != one_tmp);
        debug_assert!(idx_tmp != Reg::Rsp);
        a.mov32_rr(idx_tmp, oid_reg);
        a.shr_ri(idx_tmp, 9);
        a.and32_ri(idx_tmp, 8191);
        a.mov_rm64(ptr_tmp, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF as i32);
        a.mov_r_imm32(one_tmp, 1);
        a.mov_mr8_sib(ptr_tmp, idx_tmp, 1, 0, one_tmp);
    }

    /// Emit the shared `GetProp` cold IC thunk:
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:**
    ///   - `Rbx` = `vm: *mut Vm` (preserved)
    ///   - `R12` = `vm.objects_ptr` (preserved & reloaded after any C/getter call)
    ///   - `Rsi` = `obj_bits: u64` (canonical JS `Value`, never `TAG_U48`)
    ///   - `R8`  = `cell_ptr: *mut LoopPropIcCell`
    ///   - `Rdx` = `packed_ic_flags: u32` (`ic_idx | GET_PROP_FLAG_SPECIAL | GET_PROP_FLAG_LENGTH`)
    ///   - `Rcx` = `site_val: u64` (`(chunk_idx << 32) | pc`)
    ///   - `R9`  = `atom_u32: u64` (`atom.0 as u64`)
    /// - **Preserved:** `Rbx`, `Rbp`, `R12` (refreshed), `R13`, `R14`, `R15`, `Rsp`.
    /// - **Outputs:**
    ///   - `Rax` = property value `Value::bits()` (or `JIT_EXCEPTION_BITS` on exception)
    ///   - `Edx` = `0` on normal return, `1` iff `Rax == JIT_EXCEPTION_BITS`
    ///
    /// Zero stack traffic on ALL cache hits (Ways 0..3, 2-way `PropStubCache`, `TAG_STR`, neg)!
    fn emit_get_prop_thunk(a: &mut Assembler) {
        let not_obj = a.create_label();
        let check_plain_kind = a.create_label();
        let kind_ok = a.create_label();
        let try1 = a.create_label();
        let try2 = a.create_label();
        let try3 = a.create_label();
        let stub_probe = a.create_label();
        let stub_hit = a.create_label();
        let stub_own = a.create_label();
        let stub_ov = a.create_label();
        let proto_hits = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        let check_proto_epoch = a.create_label();
        let getter_hit = a.create_label();
        let getter_stack_ovf = a.create_label();
        let proto_ov = a.create_label();
        let ov_hit = a.create_label();
        let neg_hit = a.create_label();
        let slow = a.create_label();

        // 1. Tag check (`Rsi` = obj_bits)
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, not_obj);

        // 2. Compute `Rdi = &objects[oid]` & validate `ObjKind`
        a.mov32_rr(Reg::Rdi, Reg::Rsi);
        a.shl_ri(Reg::Rdi, 6);
        a.add_rr(Reg::Rdi, Reg::R12);
        a.test32_ri(Reg::Rdx, GET_PROP_FLAG_SPECIAL as i32);
        a.jcc(Cc::Ne, check_plain_kind);
        a.cmp_m8_i(Reg::Rdi, 4, ObjKind::Proxy as u8);
        a.jcc(Cc::Ae, slow);
        a.jmp(kind_ok);

        a.bind_label(check_plain_kind);
        a.cmp_m8_i(Reg::Rdi, 4, ObjKind::Plain as u8);
        a.jcc(Cc::Ne, slow);

        // 3. 4-way `LoopPropIcCell` search (`R8` = cell_ptr, `R10` = obj.shape)
        a.bind_label(kind_ok);
        a.mov_rm32(Reg::R10, Reg::Rdi, 0);
        let next_ways = [try1, try2, try3, stub_probe];
        for w in 0..4 {
            if w > 0 {
                a.bind_label(next_ways[w - 1]);
            }
            a.cmp_rm32(Reg::R10, Reg::R8, (w * 4) as i32);
            a.jcc(Cc::Ne, next_ways[w]);
            a.mov_rm32(Reg::Rax, Reg::R8, (16 + w * 4) as i32);
            a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
            a.jcc(Cc::Ne, proto_hits[w]);
            a.mov_rm64_sib(Reg::Rax, Reg::Rdi, Reg::Rax, 1, 0);
            a.xor32_rr(Reg::Rdx, Reg::Rdx);
            a.ret();
        }

        // 4. Global 4096-entry 2-way set-associative `PropStubCache` probe
        //    (`Rdi` = obj_addr, `R10` = shape_id, `R9` = atom_u32; `Rsi, Rdx, Rcx, R8` preserved for `slow`!)
        //    ONLY probe `PropStubCache` when all 4 inline IC ways are full (`shapes[3] != u32::MAX`)
        //    so cold sites fill Way 0 first and graduate to the 3-insn hot path!
        a.bind_label(stub_probe);
        a.cmp_m32_i(Reg::R8, 12, -1);
        a.jcc(Cc::E, slow);
        a.imul32_rri(Reg::R11, Reg::R10, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::R11, Reg::R9);
        a.shl_ri(Reg::R9, 32);
        a.or_rr(Reg::R9, Reg::R10); // R9 = (atom_u32 << 32) | shape_id (`R10` now free!)
        if PROP_STUB_SHIFTED_2WAY {
            a.and32_ri(Reg::R11, (PROP_STUB_CACHE_MASK >> 1) as i32); // h & 0x7FF
            a.shl_ri(Reg::R11, 5); // (((h & 0x7FF) << 1) * 16) = Way 0 byte offset
            a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.add_rr(Reg::R11, Reg::Rax); // R11 = &cache[way0]
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::E, stub_hit);
            a.add_ri(Reg::R11, 16); // R11 = &cache[way1]
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::Ne, slow);
        } else {
            a.and32_ri(Reg::R11, PROP_STUB_CACHE_MASK as i32);
            a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.mov_rr(Reg::Rax, Reg::R11);
            a.shl_ri(Reg::R11, 4);
            a.add_rr(Reg::R11, Reg::R10); // R11 = &cache[idx]
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::E, stub_hit);
            a.xor32_ri(Reg::Rax, 1); // idx ^ 1 (Way 1 partner)
            a.shl_ri(Reg::Rax, 4);
            a.lea_sib(Reg::R11, Reg::R10, Reg::Rax, 1, 0);
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::Ne, slow);
        }

        a.bind_label(stub_hit);
        a.mov_rm32(Reg::Rax, Reg::R11, 8); // EAX = slot index
        a.mov_rm32(Reg::R10, Reg::R11, 12); // R10 = proto_oid / INVALID_OBJ(-1) / PROP_STUB_MISSING
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, stub_own);

        // Prototype or negative stub hit: guard `vm.prop_stub_epoch == vm.proto_epoch`
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.jcc(Cc::Ne, slow);
        a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, neg_hit);
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12);
        a.mov_rr(Reg::Rdi, Reg::R10); // RDI = &objects[proto_oid]

        a.bind_label(stub_own);
        a.cmp32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, stub_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::Rdi, Reg::Rax, 8, 16);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(stub_ov);
        a.sub32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::R10, Reg::Rdi, 12); // target.overflow
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R10, 4);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::R11);
        a.cmp_rm64(Reg::Rax, Reg::R10, 8); // ov_idx < ov.len?
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::R10, 0); // ov.ptr
        a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 8, 0);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // 5. `LoopPropIcCell` special encodings: own overflow (`0x8`), proto (`0x4`), getter (`0xC`)
        for (w, &plbl) in proto_hits.iter().enumerate() {
            a.bind_label(plbl);
            // Bit 30 == 0 => `0x8000_0000` (own overflow); Bit 30 == 1 => proto (`0x4`) or getter (`0xC`)
            a.test32_ri(Reg::Rax, 0x4000_0000);
            a.jcc(Cc::E, ov_hit);
            a.mov_rm32(Reg::R11, Reg::R8, (32 + w * 4) as i32); // proto_oids[w]
            if w != 3 {
                a.jmp(check_proto_epoch);
            }
        }

        a.bind_label(check_proto_epoch);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        a.cmp_rm64(Reg::R10, Reg::R8, 48); // cell.epoch
        a.jcc(Cc::Ne, slow);
        // Bit 31 == 1 => `ENC_GETTER` (`0xC000_0000 | getter_chunk_idx`)!
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, getter_hit);
        a.cmp32_ri(Reg::R11, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, neg_hit);
        a.shl_ri(Reg::R11, 6);
        a.add_rr(Reg::R11, Reg::R12);
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
        a.cmp32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, proto_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::R11, Reg::Rax, 8, 16);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(neg_hit);
        a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(proto_ov);
        a.sub32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::R10, Reg::R11, 12);
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R10, 4);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::R11);
        a.cmp_rm64(Reg::Rax, Reg::R10, 8);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::R10, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 8, 0);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(ov_hit);
        a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
        a.mov_rm32(Reg::R11, Reg::Rdi, 12);
        a.cmp32_ri(Reg::R11, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R11, 4);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R11, Reg::R10);
        a.mov_rm64(Reg::R10, Reg::R11, 8);
        a.shl_ri(Reg::R10, 3);
        a.cmp_rr(Reg::Rax, Reg::R10);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R11, Reg::R11, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::R11, Reg::Rax, 1, 0);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // 6. Non-`TAG_OBJ`: inline `TAG_STR` prototype method cache (bypassed for `.length`)
        a.bind_label(not_obj);
        a.test32_ri(Reg::Rdx, GET_PROP_FLAG_LENGTH as i32);
        a.jcc(Cc::Ne, slow);
        a.cmp32_ri(Reg::Rax, TAG_STR_HI);
        a.jcc(Cc::Ne, slow);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        a.cmp_rm64(Reg::R10, Reg::R8, 64); // cell.str_epoch
        a.jcc(Cc::Ne, slow);
        a.mov_rm64(Reg::Rax, Reg::R8, 56); // cell.str_val
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        // 7. Direct JIT prototype getter invocation (`Eax = 0xC000_0000 | chunk`, `R11d = getter_oid`)
        a.bind_label(getter_hit);
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
        a.cmp_rm64(Reg::Rax, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::Rax, 8, 0);
        a.test_rr(Reg::R10, Reg::R10);
        a.jcc(Cc::E, slow);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        a.cmp_m32_i(Reg::R9, 0, 0);
        a.jcc(Cc::Ne, slow);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_JIT_DEPTH_OFF);
        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
        a.jcc(Cc::Ae, getter_stack_ovf);
        a.cmp_ri(Reg::R9, GET_PROP_THUNK_MAX_GETTER_DEPTH);
        a.jcc(Cc::Ae, getter_stack_ovf);

        // Committed to direct JIT getter call: resolve `uv_ptr`, align stack (`8 - 40 => 0 mod 16`)
        a.mov_rr(Reg::R8, Reg::R11);
        a.shl_ri(Reg::R8, 6);
        a.add_rr(Reg::R8, Reg::R12);
        a.mov_rm32(Reg::R8, Reg::R8, 8);
        a.shl_ri(Reg::R8, 4);
        a.mov_rm64(Reg::Rdi, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.mov_rm64_sib(Reg::Rdi, Reg::Rdi, Reg::R8, 1, 8);

        a.sub_ri(Reg::Rsp, 40); // RSP % 16 == 0 before `call r10`!
        a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
        a.mov_mr32(Reg::Rsp, 0, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
        a.mov_mr64(Reg::Rsp, 8, Reg::Rcx);
        a.mov_mr64(Reg::Rsp, 16, Reg::R9);

        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::R11);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdi);
        a.add_ri(Reg::R9, 1);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::R9);

        a.mov_rr(Reg::Rdi, Reg::Rbx);
        // RSI ALREADY holds `obj_bits` (`this_val` for getter)!
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.call_r(Reg::R10);

        a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
        a.mov_rm32(Reg::Rdx, Reg::Rsp, 0);
        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 8);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 40);
        let getter_ret_done = a.create_label();
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.mov_r_imm32(Reg::Rdx, 1);
        a.jcc(Cc::E, getter_ret_done);
        a.mov_r_imm32(Reg::Rdx, 2);
        a.bind_label(getter_ret_done);
        a.ret();

        a.bind_label(getter_stack_ovf);
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0 before C call!
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.call_abs(loop_throw_stack_overflow as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.mov_r_imm32(Reg::Rdx, 1);
        a.ret();

        // 8. C-ABI `loop_get_prop_fill_ic[_unwindable](vm: Rdi, obj: Rsi, ic_idx: Rdx, site: Rcx, cell: R8)`
        a.bind_label(slow);
        let slow_unwind = a.create_label();
        let slow_after = a.create_label();
        let slow_ret_done = a.create_label();
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0 before C call!
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.test32_ri(Reg::Rdx, GET_PROP_FLAG_UNWINDABLE as i32);
        a.jcc(Cc::Ne, slow_unwind);
        a.and32_ri(Reg::Rdx, 0xFFFF); // strip flag bits 16..18
        a.call_abs(loop_get_prop_fill_ic as *const () as usize);
        a.jmp(slow_after);

        a.bind_label(slow_unwind);
        a.and32_ri(Reg::Rdx, 0xFFFF); // strip flag bits 16..18
        a.call_abs(loop_get_prop_fill_ic_unwindable as *const () as usize);

        a.bind_label(slow_after);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.mov_r_imm32(Reg::Rdx, 1);
        a.jcc(Cc::Ae, slow_ret_done);
        a.mov_r_imm32(Reg::Rdx, 2);
        a.bind_label(slow_ret_done);
        a.ret();
    }

    /// Shared Way-0 `OwnOverflow` / `ProtoInline` / `ProtoOverflow` / `Missing` thunk for warm
    /// `MonoGetFast::None` sites (`Rdx = &objects[oid]`, `R8 = cell_ptr`, `Rcx = cell.encs[0]`,
    /// preserves `Rsi = obj_bits`). Returns `Ecx = 0, Rax = val` on pure data hit, `Ecx = 1` on miss.
    fn emit_get_way0_ext_thunk(a: &mut Assembler) {
        let proto = a.create_label();
        let proto_ov = a.create_label();
        let missing = a.create_label();
        let miss = a.create_label();

        a.test32_ri(Reg::Rcx, 0x4000_0000);
        a.jcc(Cc::Ne, proto);
        a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
        a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, miss);
        a.shl_ri(Reg::Rax, 4);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::Rax, Reg::R9);
        a.mov_rm64(Reg::R9, Reg::Rax, 8);
        a.shl_ri(Reg::R9, 3);
        a.cmp_rr(Reg::Rcx, Reg::R9);
        a.jcc(Cc::Ae, miss);
        a.mov_rm64(Reg::Rax, Reg::Rax, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 1, 0);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.ret();

        a.bind_label(proto);
        a.test32_rr(Reg::Rcx, Reg::Rcx);
        a.jcc(Cc::S, miss);
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        a.cmp_rm64(Reg::Rax, Reg::R8, 48);
        a.jcc(Cc::Ne, miss);
        a.mov_rm32(Reg::R9, Reg::R8, 32);
        a.cmp32_ri(Reg::R9, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, missing);
        a.shl_ri(Reg::R9, 6);
        a.add_rr(Reg::R9, Reg::R12);
        a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
        a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, proto_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rcx, 8, 16);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.ret();

        a.bind_label(missing);
        a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.ret();

        a.bind_label(proto_ov);
        a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::Rax, Reg::R9, 12);
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, miss);
        a.shl_ri(Reg::Rax, 4);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::Rax, Reg::R9);
        a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
        a.jcc(Cc::Ae, miss);
        a.mov_rm64(Reg::Rax, Reg::Rax, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.ret();

        a.bind_label(miss);
        a.mov_r_imm32(Reg::Rcx, 1);
        a.ret();
    }

    /// Emit the shared `SetProp` cold IC thunk (with branchless L1 `dirty_cards_ptr` write barrier):
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:**
    ///   - `Rbx` = `vm: *mut Vm` (preserved)
    ///   - `R12` = `vm.objects_ptr` (preserved & reloaded after C call)
    ///   - `Rsi` = `obj_bits: u64` (canonical JS `Value`, never `TAG_U48`)
    ///   - `Rdx` = `val_bits: u64` (canonical JS `Value`, never `TAG_U48`)
    ///   - `Rcx` = `packed_atom_ic: u64` (`((atom_id as u64) << 32) | (ic_idx as u64)`)
    ///   - `R8`  = `site_val: u64` (`(chunk_idx << 32) | pc`)
    ///   - `R9`  = `cell_ptr: *mut LoopSetPropIcCell`
    /// - **Preserved:** `Rbx`, `Rbp`, `R12` (refreshed), `R13`, `R14`, `R15`, `Rsp`.
    /// - **Outputs:**
    ///   - `Eax` = `0` on normal return, `1` iff exception was thrown (`vm.pending_exception_bits` set)
    ///
    /// Zero stack traffic on ALL cache hits (Ways 0..3 inline, shape transition, overflow, writable stub)!
    fn emit_set_prop_thunk(a: &mut Assembler) {
        let try1 = a.create_label();
        let try2 = a.create_label();
        let try3 = a.create_label();
        let stub_probe = a.create_label();
        let trans = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        let check_trans_epoch = a.create_label();
        let ov_trans = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        let do_ov_trans = a.create_label();
        let ov_store = a.create_label();
        let wb_ret = a.create_label();
        let slow = a.create_label();
        let slow_ok = a.create_label();
        let slow_exc = a.create_label();

        // 1. Tag check (`Rsi` = obj_bits)
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        // 2. Compute `Rdi = &objects[oid]` & check Plain + no forbidden flags
        a.mov32_rr(Reg::Rdi, Reg::Rsi);
        a.shl_ri(Reg::Rdi, 6);
        a.add_rr(Reg::Rdi, Reg::R12);
        a.movzx_rm16(Reg::Rax, Reg::Rdi, 4);
        a.test32_ri(Reg::Rax, SET_PROP_KIND_FLAGS_MASK as i32);
        a.jcc(Cc::Ne, slow);

        // 3. 4-way `LoopSetPropIcCell` search (`R9` = cell_ptr, `R10` = obj.shape)
        a.mov_rm32(Reg::R10, Reg::Rdi, 0);
        let next_ways = [try1, try2, try3, stub_probe];
        for w in 0..4 {
            if w > 0 {
                a.bind_label(next_ways[w - 1]);
            }
            a.cmp_rm32(Reg::R10, Reg::R9, (w * 4) as i32);
            a.jcc(Cc::Ne, next_ways[w]);
            a.mov_rm32(Reg::Rax, Reg::R9, (32 + w * 4) as i32);
            a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
            a.jcc(Cc::Ne, trans[w]);
            a.mov_mr64_sib(Reg::Rdi, Reg::Rax, 1, 0, Reg::Rdx);
            a.xor32_rr(Reg::Rax, Reg::Rax);
            a.jmp(wb_ret);
        }

        // 3b. Writable-only `SetPropStubEntry` cache probe ONLY when all 4 ways are full (`shapes[3] != -1`)!
        //     `R10` = shape_id, `Rcx >> 32` = atom_id (preserves `Rsi, Rdx, Rcx, R8, R9` for `slow`!).
        a.bind_label(stub_probe);
        a.cmp_m32_i(Reg::R9, 12, -1);
        a.jcc(Cc::E, slow);
        a.mov_rr(Reg::Rax, Reg::Rcx);
        a.shr_ri(Reg::Rax, 32); // EAX = atom_id
        a.imul32_rri(Reg::R11, Reg::R10, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::R11, Reg::Rax);
        a.and32_ri(Reg::R11, SET_PROP_STUB_MASK as i32);
        a.shl_ri(Reg::R11, 4);
        a.shl_ri(Reg::Rax, 32);
        a.or_rr(Reg::Rax, Reg::R10); // RAX = (atom_id << 32) | shape_id
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_SET_PROP_STUB_PTR_OFF as i32);
        a.add_rr(Reg::R11, Reg::R10);
        a.cmp_rm64(Reg::Rax, Reg::R11, 0);
        a.jcc(Cc::Ne, slow);
        a.mov_rm32(Reg::Rax, Reg::R11, 8); // enc (`16+slot*8` inline, or `0x8000_0000 | ov_byte_off`)
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, ov_store);
        a.mov_mr64_sib(Reg::Rdi, Reg::Rax, 1, 0, Reg::Rdx);
        a.xor32_rr(Reg::Rax, Reg::Rax);
        a.jmp(wb_ret);

        // 4. Transition (`0x4000_0000 | byte_off`), Overflow (`0x8000_0000 | ov_byte_off`),
        //    or Overflow Transition (`0xC000_0000 | ov_byte_off`)!
        for (w, &tlbl) in trans.iter().enumerate() {
            a.bind_label(tlbl);
            a.jcc(Cc::S, ov_trans[w]); // SF == 1 => bit 31 set (`0x8` ov overwrite or `0xC` ov transition)
            a.mov_rm32(Reg::R10, Reg::R9, (16 + w * 4) as i32); // new_shapes[w]
            if w != 3 {
                a.jmp(check_trans_epoch);
            }
        }

        // Inline shape transition + GC `slot_len` update + L1 card write barrier
        a.bind_label(check_trans_epoch);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.cmp_rm64(Reg::R11, Reg::R9, 48); // cell.epoch
        a.jcc(Cc::Ne, slow);
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
        a.mov_mr64_sib(Reg::Rdi, Reg::Rax, 1, 0, Reg::Rdx);
        a.mov_mr32(Reg::Rdi, 0, Reg::R10); // obj.shape = new_shape
        a.sub32_ri(Reg::Rax, 8);
        a.shr_ri(Reg::Rax, 3);
        a.mov_mr16(Reg::Rdi, 6, Reg::Rax); // obj.slot_len = slot + 1
        a.mov_r_imm32(Reg::Rax, 2);
        a.jmp(wb_ret);

        // Split `0x8000_0000` (overflow overwrite) vs `0xC000_0000` (overflow shape transition)
        for (w, &olbl) in ov_trans.iter().enumerate() {
            a.bind_label(olbl);
            a.test32_ri(Reg::Rax, 0x4000_0000);
            a.jcc(Cc::E, ov_store);
            a.mov_rm32(Reg::R10, Reg::R9, (16 + w * 4) as i32); // new_shapes[w]
            if w != 3 {
                a.jmp(do_ov_trans);
            }
        }

        // Fast overflow shape transition via thin leaf helper (0 `get_prop`/proto-walk/accessor lookup!)
        a.bind_label(do_ov_trans);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.cmp_rm64(Reg::R11, Reg::R9, 48); // cell.epoch
        a.jcc(Cc::Ne, slow);
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF); // ov_byte_off
        a.shr_ri(Reg::Rax, 3); // ov_idx
        a.sub_ri(Reg::Rsp, 40); // RSP % 16 == 0; save caller args in case of fallback
        a.mov_mr64(Reg::Rsp, 0, Reg::Rsi);
        a.mov_mr64(Reg::Rsp, 8, Reg::Rdx);
        a.mov_mr64(Reg::Rsp, 16, Reg::Rcx);
        a.mov_mr64(Reg::Rsp, 24, Reg::R8);
        a.mov_mr64(Reg::Rsp, 32, Reg::R9);
        a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        a.mov32_rr(Reg::Rsi, Reg::Rsi); // arg2: oid
        // arg3: Rdx already holds val_bits!
        a.mov32_rr(Reg::Rcx, Reg::R10); // arg4: new_shape
        a.mov32_rr(Reg::R8, Reg::Rax); // arg5: ov_idx
        a.call_abs(loop_set_prop_overflow_transition as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        let ov_trans_slow = a.create_label();
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ne, ov_trans_slow);
        a.add_ri(Reg::Rsp, 40);
        a.mov_r_imm32(Reg::Rax, 2);
        a.ret();

        a.bind_label(ov_trans_slow);
        a.mov_rm64(Reg::Rsi, Reg::Rsp, 0);
        a.mov_rm64(Reg::Rdx, Reg::Rsp, 8);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
        a.mov_rm64(Reg::R8, Reg::Rsp, 24);
        a.mov_rm64(Reg::R9, Reg::Rsp, 32);
        a.add_ri(Reg::Rsp, 40);
        a.jmp(slow);

        // Overflow slot overwrite + L1 card write barrier
        a.bind_label(ov_store);
        a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
        a.mov_rm32(Reg::R10, Reg::Rdi, 12); // obj.overflow
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R10, 4);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::R11);
        a.mov_rm64(Reg::R11, Reg::R10, 8); // ov.len
        a.shl_ri(Reg::R11, 3); // ov.len * 8
        a.cmp_rr(Reg::Rax, Reg::R11);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::R10, 0); // ov.ptr
        a.mov_mr64_sib(Reg::R10, Reg::Rax, 1, 0, Reg::Rdx);
        a.xor32_rr(Reg::Rax, Reg::Rax);

        // Shared branchless L1 `dirty_cards_ptr[(oid >> 9) & 8191] = 1`;
        // preserves `Eax` (`0` = shape-preserving overwrite, `2` = inline shape transition)!
        a.bind_label(wb_ret);
        emit_l1_write_barrier(a, Reg::Rsi, Reg::R11, Reg::R10, Reg::Rcx);
        a.ret();

        // 5. C-ABI `loop_set_prop_fill_ic_with_stub[_unwindable](vm: Rdi, obj: Rsi, val: Rdx, ic_idx: Rcx, site: R8, cell: R9, stub: [rsp+0])`
        a.bind_label(slow);
        let slow_unwind = a.create_label();
        let slow_after = a.create_label();
        a.sub_ri(Reg::Rsp, 24); // RSP % 16 == 0 before C call; [rsp+0]=arg7(set_stub_ptr), [rsp+8]=saved obj_bits!
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_SET_PROP_STUB_PTR_OFF as i32);
        a.mov_mr64(Reg::Rsp, 0, Reg::Rax);
        a.mov_mr64(Reg::Rsp, 8, Reg::Rsi);
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.test32_ri(Reg::Rcx, SET_PROP_FLAG_UNWINDABLE as i32);
        a.jcc(Cc::Ne, slow_unwind);
        a.and32_ri(Reg::Rcx, 0xFFFF); // strip packed atom_id & flag bits!
        a.call_abs(loop_set_prop_fill_ic_with_stub as *const () as usize);
        a.jmp(slow_after);

        a.bind_label(slow_unwind);
        a.and32_ri(Reg::Rcx, 0xFFFF); // strip packed atom_id & flag bits!
        a.call_abs(loop_set_prop_fill_ic_with_stub_unwindable as *const () as usize);

        a.bind_label(slow_after);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.jcc(Cc::Ae, slow_exc);
        // Mirror L1 `dirty_cards_ptr` mark for object receivers even on initial IC fill!
        a.mov_rm64(Reg::Rsi, Reg::Rsp, 8);
        a.mov_rr(Reg::Rcx, Reg::Rsi);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow_ok);
        emit_l1_write_barrier(a, Reg::Rsi, Reg::R11, Reg::R10, Reg::Rax);
        a.bind_label(slow_ok);
        a.mov_r_imm32(Reg::Rax, 2);
        a.add_ri(Reg::Rsp, 24);
        a.ret();

        a.bind_label(slow_exc);
        a.mov_r_imm32(Reg::Rax, 1);
        a.add_ri(Reg::Rsp, 24);
        a.ret();
    }

    /// Emit the shared megamorphic `obj[str_key]` cold IC thunk (probes 1024-entry `StrElemStubEntry`
    /// cache ONLY when all 4 inline ways of `LoopStrElemIcCell` are full, eliminating C-ABI calls in
    /// megamorphic AST walkers and JSON/SuperJSON traversals!).
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:** `Rbx` = `vm`, `R12` = `objects_ptr`, `Rsi` = `obj_bits` (`TAG_OBJ`),
    ///   `Rdx` = `key_bits` (`TAG_STR`), `R8` = `cell_ptr: *mut LoopStrElemIcCell`.
    /// - **Outputs:** `Rax` = loaded `Value::bits()`, or `Value::EMPTY.bits()` to fall back to `jit_get_elem`.
    fn emit_get_str_elem_thunk(a: &mut Assembler) {
        let slow = a.create_label();
        let ov_hit = a.create_label();

        // Probe shared stub cache ONLY when site is already megamorphic (`entries[3].shape_id != -1`)
        // so monomorphic/small-poly sites populate their 4-way inline IC first!
        a.cmp_m32_i(Reg::R8, 56, -1);
        a.jcc(Cc::E, slow);

        a.mov32_rr(Reg::Rcx, Reg::Rsi);
        a.shl_ri(Reg::Rcx, 6);
        a.add_rr(Reg::Rcx, Reg::R12);
        a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
        a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::R10, Reg::Rcx, 0); // shape_id
        a.mov32_rr(Reg::R9, Reg::Rdx); // str_id
        a.imul32_rri(Reg::R11, Reg::R10, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::R11, Reg::R9);
        a.and32_ri(Reg::R11, STR_ELEM_STUB_MASK as i32);
        a.shl_ri(Reg::R11, 4);
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_STR_ELEM_STUB_PTR_OFF as i32);
        a.add_rr(Reg::R11, Reg::Rax);

        a.shl_ri(Reg::R9, 32);
        a.or_rr(Reg::R9, Reg::R10); // (str_id << 32) | shape_id
        a.cmp_rm64(Reg::R9, Reg::R11, 0);
        a.jcc(Cc::Ne, slow);
        a.mov_rm32(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        a.cmp_rm32(Reg::Rax, Reg::R11, 12); // entry.gc_gen
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::Rax, Reg::R11, 8); // entry.enc
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, ov_hit);
        a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
        a.ret();

        a.bind_label(ov_hit);
        a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
        a.mov_rm32(Reg::R10, Reg::Rcx, 12);
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R10, 4);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::R11);
        a.mov_rm64(Reg::R11, Reg::R10, 8);
        a.shl_ri(Reg::R11, 3);
        a.cmp_rr(Reg::Rax, Reg::R11);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::R10, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 1, 0);
        a.ret();

        a.bind_label(slow);
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0 before C call!
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        // Rsi = obj_bits, Rdx = key_bits ALREADY intact!
        a.mov_rr(Reg::Rcx, Reg::R8); // arg4: cell_ptr
        a.mov_rm64(Reg::R8, Reg::Rbx, VM_STR_ELEM_STUB_PTR_OFF as i32); // arg5: str_elem_stub_ptr
        a.call_abs(loop_get_str_elem_fill_ic_with_stub as *const () as usize);
        a.add_ri(Reg::Rsp, 8);
        a.ret();
    }

    /// Emit the shared megamorphic `obj[str_key] = val` cold IC thunk (probes 1024-entry
    /// `SetStrElemStubEntry` cache ONLY when all 4 inline ways of `LoopSetStrElemIcCell` are full,
    /// handling inline overwrites, inline shape transitions, AND overflow overwrites with ZERO C-ABI!).
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:** `Rbx` = `vm`, `R12` = `objects_ptr`, `Rsi` = `obj_bits` (`TAG_OBJ`),
    ///   `Rdx` = `key_bits` (`TAG_STR`), `Rcx` = `val_bits`, `R10` = `cell_ptr: *mut LoopSetStrElemIcCell`.
    /// - **Outputs:** `Rax` = `0` on success, `JIT_EXCEPTION_BITS` on exception (`R12` refreshed).
    fn emit_set_str_elem_thunk(a: &mut Assembler) {
        let slow = a.create_label();
        let trans_or_ov = a.create_label();
        let ov_store = a.create_label();
        let wb_ret = a.create_label();

        a.cmp_m32_i(Reg::R10, 56, -1);
        a.jcc(Cc::E, slow);

        a.mov32_rr(Reg::Rdi, Reg::Rsi);
        a.shl_ri(Reg::Rdi, 6);
        a.add_rr(Reg::Rdi, Reg::R12);
        a.movzx_rm16(Reg::Rax, Reg::Rdi, 4);
        a.test32_ri(Reg::Rax, SET_PROP_KIND_FLAGS_MASK as i32);
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::R8, Reg::Rdi, 0); // shape_id
        a.mov32_rr(Reg::R9, Reg::Rdx); // str_id
        a.imul32_rri(Reg::R11, Reg::R8, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::R11, Reg::R9);
        a.and32_ri(Reg::R11, SET_STR_ELEM_STUB_MASK as i32);
        a.shl_ri(Reg::R11, 5); // * 32 bytes
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_SET_STR_ELEM_STUB_PTR_OFF as i32);
        a.add_rr(Reg::R11, Reg::Rax);

        a.shl_ri(Reg::R9, 32);
        a.or_rr(Reg::R9, Reg::R8); // (str_id << 32) | shape_id
        a.cmp_rm64(Reg::R9, Reg::R11, 0);
        a.jcc(Cc::Ne, slow);

        // Validate combined `valid_epoch == proto_epoch + (total_gc_runs << 32)`
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        a.shl_ri(Reg::R9, 32);
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.add_rr(Reg::R9, Reg::Rax);
        a.cmp_rm64(Reg::R9, Reg::R11, 16); // entry.valid_epoch
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::Rax, Reg::R11, 8); // entry.enc
        a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
        a.jcc(Cc::Ne, trans_or_ov);
        a.mov_mr64_sib(Reg::Rdi, Reg::Rax, 1, 0, Reg::Rcx);
        a.jmp(wb_ret);

        a.bind_label(trans_or_ov);
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::S, ov_store);
        // Inline shape transition (`0x4000_0000 | byte_off`)
        a.mov_rm32(Reg::R8, Reg::R11, 12); // entry.new_shape
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
        a.mov_mr64_sib(Reg::Rdi, Reg::Rax, 1, 0, Reg::Rcx);
        a.mov_mr32(Reg::Rdi, 0, Reg::R8);
        a.sub32_ri(Reg::Rax, 8);
        a.shr_ri(Reg::Rax, 3);
        a.mov_mr16(Reg::Rdi, 6, Reg::Rax);
        a.jmp(wb_ret);

        a.bind_label(ov_store);
        // Overflow overwrite (`0x8000_0000 | ov_byte_off`) OR overflow transition (`0xC000_0000 | ov_byte_off`)
        let ov_trans = a.create_label();
        let ov_trans_fail = a.create_label();
        a.test32_ri(Reg::Rax, 0x4000_0000);
        a.jcc(Cc::Ne, ov_trans);
        a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
        a.mov_rm32(Reg::R8, Reg::Rdi, 12);
        a.cmp32_ri(Reg::R8, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R8, 4);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R8, Reg::R9);
        a.mov_rm64(Reg::R9, Reg::R8, 8);
        a.shl_ri(Reg::R9, 3);
        a.cmp_rr(Reg::Rax, Reg::R9);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R8, Reg::R8, 0);
        a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);

        a.bind_label(wb_ret);
        let skip_sse_wb = a.create_label();
        a.mov_rr(Reg::R11, Reg::Rcx);
        a.shr_ri(Reg::R11, 48);
        a.cmp32_ri(Reg::R11, TAG_STR_HI);
        a.jcc(Cc::B, skip_sse_wb);
        emit_l1_write_barrier(a, Reg::Rsi, Reg::R11, Reg::R8, Reg::Rax);
        a.bind_label(skip_sse_wb);
        a.xor32_rr(Reg::Rax, Reg::Rax);
        a.ret();

        a.bind_label(ov_trans);
        a.mov_rm32(Reg::R9, Reg::R11, 12); // entry.new_shape
        a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
        a.shr_ri(Reg::Rax, 3); // ov_idx
        a.sub_ri(Reg::Rsp, 40); // RSP % 16 == 0 before C call!
        a.mov_mr64(Reg::Rsp, 0, Reg::Rsi);
        a.mov_mr64(Reg::Rsp, 8, Reg::Rdx);
        a.mov_mr64(Reg::Rsp, 16, Reg::Rcx);
        a.mov_mr64(Reg::Rsp, 24, Reg::R10);
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.mov32_rr(Reg::Rsi, Reg::Rsi); // arg2: oid
        a.mov_rr(Reg::Rdx, Reg::Rcx); // arg3: val_bits
        a.mov32_rr(Reg::Rcx, Reg::R9); // arg4: new_shape
        a.mov32_rr(Reg::R8, Reg::Rax); // arg5: ov_idx
        a.call_abs(loop_set_prop_overflow_transition as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ne, ov_trans_fail);
        a.add_ri(Reg::Rsp, 40);
        a.xor32_rr(Reg::Rax, Reg::Rax);
        a.ret();

        a.bind_label(ov_trans_fail);
        a.mov_rm64(Reg::Rsi, Reg::Rsp, 0);
        a.mov_rm64(Reg::Rdx, Reg::Rsp, 8);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
        a.mov_rm64(Reg::R10, Reg::Rsp, 24);
        a.add_ri(Reg::Rsp, 40);
        a.jmp(slow);

        a.bind_label(slow);
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0 before C call!
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        // Rsi = obj_bits, Rdx = key_bits, Rcx = val_bits ALREADY intact!
        a.mov_rr(Reg::R8, Reg::R10); // arg5: cell_ptr
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_SET_STR_ELEM_STUB_PTR_OFF as i32); // arg6: set_str_elem_stub_ptr
        a.call_abs(loop_set_str_elem_fill_ic_with_stub as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.ret();
    }

    /// Emit shared per-slab `Call`/`CallThis` cold IC resolution thunks (Ways 1..3, JS closure
    /// IC miss & MRU update, `BoundFn` unwrap, sloppy-`this` check, and `NativeFn` resolver).
    ///
    /// Eliminates ~700 B and ~18 labels from EVERY `Op::Call`/`Op::CallThis` site in the slab!
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r10`)
    /// - **Inputs:**
    ///   - `Rbx` = `vm: *mut Vm` (preserved)
    ///   - `R12` = `vm.objects_ptr` (preserved & refreshed after C call)
    ///   - `Rax` = `callee_bits: u64` (canonical; updated to `TAG_OBJ | target_oid` on `BoundFn`)
    ///   - `Rsi` = `this_val: u64` (canonical; updated to `bound_this` on `BoundFn`)
    ///   - `R8`  = `cell_ptr: *mut LoopCallIcCell` (preserved)
    ///   - `Ecx` = `packed_meta: u32` (`(u32::from(is_method) << 8) | (argc as u32)`)
    ///   - For `call_spec_thunk` only: `Rdx` = `flags`, `R9` = `chunk_or_target`, `R11` = `uv_or_bound_this`
    /// - **Preserved:** `Rbx`, `Rbp`, `R12`, `R13`, `R14`, `R15`, `Rsp`, `R8`.
    /// - **Outputs:**
    ///   - `Ecx == 0`: Direct JS closure ready (`R10 = jit_entry`, `R9 = chunk`, `R11 = uv_ptr|0`, `Rax`, `Rsi`, `R8`)
    ///   - `Ecx == 1`: Fast native ready (`R11 = native_fn`, `Rdx = flags`, `Rsi`, `R8`)
    ///   - `Ecx == 2`: Fallback to `slow_call` (`jit_call_at`)
    fn emit_call_cold_thunks(a: &mut Assembler) -> (usize, usize, usize) {
        let try_way2 = a.create_label();
        let try_way3 = a.create_label();
        let way_hit = a.create_label();
        let ic_miss_body = a.create_label();
        let spec_body = a.create_label();
        let bound_dispatch = a.create_label();
        let resolve_js_entry = a.create_label();
        let try_native_miss = a.create_label();
        let ret_slow = a.create_label();

        // ---- Entry 1: `call_way1_thunk` (Ways 1..3 -> hit or fallthrough into `ic_miss_body`) ----
        let way1_off = a.pos();
        a.mov32_rr(Reg::Rdi, Reg::Rcx); // preserve packed_meta in Edi!

        // Way 1
        a.cmp_rm64(Reg::Rax, Reg::R8, 32);
        a.jcc(Cc::Ne, try_way2);
        a.mov_rm32(Reg::R9, Reg::R8, 48);
        a.mov_rm64(Reg::R11, Reg::R8, 40);
        a.mov_rm32(Reg::Rdx, Reg::R8, 52);
        a.jmp(way_hit);

        // Way 2
        a.bind_label(try_way2);
        a.cmp_rm64(Reg::Rax, Reg::R8, 56);
        a.jcc(Cc::Ne, try_way3);
        a.mov_rm32(Reg::R9, Reg::R8, 72);
        a.mov_rm64(Reg::R11, Reg::R8, 64);
        a.mov_rm32(Reg::Rdx, Reg::R8, 76);
        a.jmp(way_hit);

        // Way 3
        a.bind_label(try_way3);
        a.cmp_rm64(Reg::Rax, Reg::R8, 80);
        a.jcc(Cc::Ne, ic_miss_body);
        a.mov_rm32(Reg::R9, Reg::R8, 96);
        a.mov_rm64(Reg::R11, Reg::R8, 88);
        a.mov_rm32(Reg::Rdx, Reg::R8, 100);

        a.bind_label(way_hit);
        a.test32_ri(Reg::Rdx, CALL_IC_V10_SPECIAL_MASK as i32);
        a.jcc(Cc::E, resolve_js_entry);
        a.test32_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::Ns, spec_body);
        a.mov_r_imm32(Reg::Rcx, 1); // Fast native hit!
        a.ret();

        // ---- Entry 2: `call_miss_thunk` (GC gen mismatch or Way 1..3 miss) ----
        let miss_off = a.pos();
        a.mov32_rr(Reg::Rdi, Reg::Rcx); // preserve packed_meta in Edi!

        a.bind_label(ic_miss_body);
        a.mov_rr(Reg::Rcx, Reg::Rax);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, ret_slow);

        a.mov32_rr(Reg::R10, Reg::Rax);
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12);
        a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
        a.jcc(Cc::Ne, try_native_miss);

        a.mov_rm32(Reg::Rcx, Reg::R10, 8);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.shl_ri(Reg::Rcx, 4);
        a.add_rr(Reg::R10, Reg::Rcx);
        a.mov_rm32(Reg::R9, Reg::R10, 0);
        a.mov_rm64(Reg::R11, Reg::R10, 8);
        let miss_has_uv = a.create_label();
        a.cmp_m32_i(Reg::R10, 4, 0);
        a.jcc(Cc::Ne, miss_has_uv);
        a.xor32_rr(Reg::R11, Reg::R11);
        a.bind_label(miss_has_uv);

        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        a.jcc(Cc::Ae, ret_slow);

        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
        a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
        a.test32_ri(
            Reg::Rdx,
            (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
        );
        a.jcc(Cc::Ne, ret_slow);

        let miss_not_method = a.create_label();
        let miss_recv_ok = a.create_label();
        a.test32_ri(Reg::Rdi, 0x100); // is_method?
        a.jcc(Cc::E, miss_not_method);
        a.test32_ri(
            Reg::Rdx,
            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
        );
        a.setcc_zext(Cc::E, Reg::Rdx);
        a.test32_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, miss_recv_ok);
        a.mov_rr(Reg::Rcx, Reg::Rsi);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, ret_slow);
        a.jmp(miss_recv_ok);

        a.bind_label(miss_not_method);
        a.test32_ri(
            Reg::Rdx,
            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
        );
        a.jcc(Cc::E, ret_slow);
        a.xor32_rr(Reg::Rdx, Reg::Rdx); // CALL_IC_FLAG_JS_SAFE_THIS

        a.bind_label(miss_recv_ok);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
        a.test_rr(Reg::R10, Reg::R10);
        a.jcc(Cc::E, ret_slow);

        let ret_js_ok = a.create_label();
        let reset_cell = a.create_label();
        let latch_mega = a.create_label();
        let write_way0 = a.create_label();
        let skip_late_fb = a.create_label();

        a.cmp_m8_i(Reg::R8, 105, 0);
        a.jcc(Cc::Ne, ret_js_ok);

        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
        a.jcc(Cc::Ne, reset_cell);

        a.cmp_m32_i(Reg::R8, 108, 12);
        a.jcc(Cc::Ae, latch_mega);
        a.add_m8_i(Reg::R8, 108, 1);

        a.cmp_m32_i(Reg::R8, 108, 5);
        a.jcc(Cc::Ae, skip_late_fb);
        a.cmp_m8_i(Reg::R8, 104, 4);
        a.jcc(Cc::Ne, skip_late_fb);
        a.add_m8_i(Reg::R8, 104, 0xFF);
        a.bind_label(skip_late_fb);

        // Shift 2 -> 3, 1 -> 2, 0 -> 1
        a.mov_rm64(Reg::Rcx, Reg::R8, 56);
        a.mov_mr64(Reg::R8, 80, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 64);
        a.mov_mr64(Reg::R8, 88, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 72);
        a.mov_mr64(Reg::R8, 96, Reg::Rcx);

        a.mov_rm64(Reg::Rcx, Reg::R8, 32);
        a.mov_mr64(Reg::R8, 56, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 40);
        a.mov_mr64(Reg::R8, 64, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 48);
        a.mov_mr64(Reg::R8, 72, Reg::Rcx);

        a.mov_rm64(Reg::Rcx, Reg::R8, 8);
        a.mov_mr64(Reg::R8, 32, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 16);
        a.mov_mr64(Reg::R8, 40, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 24);
        a.mov_mr64(Reg::R8, 48, Reg::Rcx);
        a.jmp(write_way0);

        a.bind_label(latch_mega);
        a.mov_mi64_sext(Reg::R8, 0, -1);
        a.add_m8_i(Reg::R8, 105, 1);
        a.jmp(ret_js_ok);

        a.bind_label(reset_cell);
        a.mov_mr64(Reg::R8, 0, Reg::Rcx);
        a.mov_mi32(Reg::R8, 108, 1);
        a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
        a.mov_mr64(Reg::R8, 32, Reg::Rcx);
        a.mov_mr64(Reg::R8, 56, Reg::Rcx);
        a.mov_mr64(Reg::R8, 80, Reg::Rcx);

        a.bind_label(write_way0);
        a.mov_mr64(Reg::R8, 8, Reg::Rax);
        a.mov_mr64(Reg::R8, 16, Reg::R11);
        a.mov_mr32(Reg::R8, 24, Reg::R9);
        let write_way0_has_uv = a.create_label();
        a.test_rr(Reg::R11, Reg::R11);
        a.jcc(Cc::Ne, write_way0_has_uv);
        a.add32_ri(Reg::Rdx, CALL_IC_FLAG_NO_UPVALUES as i32);
        a.bind_label(write_way0_has_uv);
        a.mov_mr32(Reg::R8, 28, Reg::Rdx);

        a.bind_label(ret_js_ok);
        a.xor32_rr(Reg::Rcx, Reg::Rcx); // Ecx = 0 => JS ready!
        a.ret();

        // ---- Entry 3: `call_spec_thunk` (non-native special flags: GenericNative / BoundFn / sloppy this) ----
        let spec_off = a.pos();
        a.mov32_rr(Reg::Rdi, Reg::Rcx);

        a.bind_label(spec_body);
        a.test32_ri(Reg::Rdx, CALL_IC_FLAG_GENERIC_NATIVE as i32);
        a.jcc(Cc::Ne, ret_slow);
        a.test32_ri(Reg::Rdx, CALL_IC_FLAG_BOUND_FN as i32);
        a.jcc(Cc::Ne, bound_dispatch);
        a.test32_ri(Reg::Rdi, 0x100); // is_method?
        a.jcc(Cc::E, ret_slow);
        a.mov_rr(Reg::Rcx, Reg::Rsi);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, ret_slow);
        a.jmp(resolve_js_entry);

        // Fast `ObjKind::BoundFn` unpack (`R11 = bound_this`, `R9d = target_oid`)
        a.bind_label(bound_dispatch);
        a.mov_rr(Reg::Rsi, Reg::R11);
        a.mov32_rr(Reg::Rax, Reg::R9);
        a.mov_rr(Reg::R10, Reg::Rax);
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12);
        a.mov_rm32(Reg::Rcx, Reg::R10, 8);
        a.shl_ri(Reg::Rcx, 4);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::Rcx);
        a.mov_rm32(Reg::R9, Reg::R10, 0);
        a.mov_rm64(Reg::R11, Reg::R10, 8);
        let bound_has_uv = a.create_label();
        a.cmp_m32_i(Reg::R10, 4, 0);
        a.jcc(Cc::Ne, bound_has_uv);
        a.xor32_rr(Reg::R11, Reg::R11);
        a.bind_label(bound_has_uv);
        a.mov_r_imm64(Reg::Rcx, TAG_OBJ);
        a.or_rr(Reg::Rax, Reg::Rcx);

        a.bind_label(resolve_js_entry);
        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        a.jcc(Cc::Ae, ret_slow);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
        a.test_rr(Reg::R10, Reg::R10);
        a.jcc(Cc::E, ret_slow);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.ret();

        // Cold native & BoundFn resolver (`loop_call_ic_resolve_native`)
        let bound_miss_hit = a.create_label();
        a.bind_label(try_native_miss);
        a.sub_ri(Reg::Rsp, 40); // RSP % 16 == 0!
        a.mov_mr64(Reg::Rsp, 0, Reg::Rsi);
        a.mov_mr64(Reg::Rsp, 8, Reg::R8);
        a.mov_mr64(Reg::Rsp, 16, Reg::Rdi);
        a.mov32_rr(Reg::Rcx, Reg::Rdi); // arg4: packed_meta
        a.mov_rr(Reg::Rdx, Reg::Rax); // arg3: callee_bits
        a.mov_rr(Reg::Rsi, Reg::R8); // arg2: cell_ptr
        a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        a.call_abs(loop_call_ic_resolve_native as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.mov_rm64(Reg::Rsi, Reg::Rsp, 0);
        a.mov_rm64(Reg::R8, Reg::Rsp, 8);
        a.mov_rm64(Reg::Rdi, Reg::Rsp, 16);
        a.add_ri(Reg::Rsp, 40);
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::E, ret_slow);
        a.cmp32_ri(Reg::Rax, 2);
        a.jcc(Cc::E, bound_miss_hit);
        a.mov_rm64(Reg::R11, Reg::R8, 16);
        a.mov_rm32(Reg::Rdx, Reg::R8, 28);
        a.mov_r_imm32(Reg::Rcx, 1);
        a.ret();

        a.bind_label(bound_miss_hit);
        a.mov_rm64(Reg::R11, Reg::R8, 16); // bound_this
        a.mov_rm32(Reg::R9, Reg::R8, 24); // target_oid
        a.jmp(bound_dispatch);

        a.bind_label(ret_slow);
        a.mov_r_imm32(Reg::Rcx, 2);
        a.ret();

        (way1_off, miss_off, spec_off)
    }

    /// Shared per-slab cold thunk for fused `GetProp` materialization on an inlined-call guard miss:
    /// probes the VM-wide 2-way `PropStubCache` inline (zero stack traffic on hit!), falling back
    /// to `loop_get_prop_fill_ic(..., null)` which populates `PropStubCache` for future hits!
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:** `Rbx` = `vm`, `R12` = `objects_ptr`, `Rsi` = `recv_bits` (canonical),
    ///   `Edx` = `ic_idx | (is_special << 16)`, `Rcx` = `site_val`, `R9d` = `atom.0`.
    /// - **Preserved:** `Rbx`, `Rbp`, `R12` (refreshed), `R13`, `R14`, `R15`, `Rsp`.
    /// - **Outputs:** `Rax` = `prop_val`, `Edx` = `0` on normal return, `1` iff exception!
    fn emit_inline_miss_prop_thunk(a: &mut Assembler) {
        let check_plain = a.create_label();
        let kind_ok = a.create_label();
        let stub_hit = a.create_label();
        let stub_own = a.create_label();
        let stub_ov = a.create_label();
        let stub_neg = a.create_label();
        let slow = a.create_label();

        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        a.mov32_rr(Reg::Rdi, Reg::Rsi);
        a.shl_ri(Reg::Rdi, 6);
        a.add_rr(Reg::Rdi, Reg::R12);
        a.test32_ri(Reg::Rdx, GET_PROP_FLAG_SPECIAL as i32);
        a.jcc(Cc::Ne, check_plain);
        a.cmp_m8_i(Reg::Rdi, 4, ObjKind::Proxy as u8);
        a.jcc(Cc::Ae, slow);
        a.cmp_m8_i(Reg::Rdi, 4, ObjKind::TypedArray as u8);
        a.jcc(Cc::E, slow);
        a.jmp(kind_ok);

        a.bind_label(check_plain);
        a.cmp_m8_i(Reg::Rdi, 4, ObjKind::Plain as u8);
        a.jcc(Cc::Ne, slow);

        a.bind_label(kind_ok);
        a.mov_rm32(Reg::R10, Reg::Rdi, 0); // shape_id
        a.imul32_rri(Reg::R11, Reg::R10, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::R11, Reg::R9);
        a.shl_ri(Reg::R9, 32);
        a.or_rr(Reg::R9, Reg::R10); // (atom << 32) | shape_id
        if PROP_STUB_SHIFTED_2WAY {
            a.and32_ri(Reg::R11, (PROP_STUB_CACHE_MASK >> 1) as i32);
            a.shl_ri(Reg::R11, 5);
            a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.add_rr(Reg::R11, Reg::Rax);
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::E, stub_hit);
            a.add_ri(Reg::R11, 16);
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::Ne, slow);
        } else {
            a.and32_ri(Reg::R11, PROP_STUB_CACHE_MASK as i32);
            a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.mov_rr(Reg::Rax, Reg::R11);
            a.shl_ri(Reg::R11, 4);
            a.add_rr(Reg::R11, Reg::R10);
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::E, stub_hit);
            a.xor32_ri(Reg::Rax, 1);
            a.shl_ri(Reg::Rax, 4);
            a.lea_sib(Reg::R11, Reg::R10, Reg::Rax, 1, 0);
            a.cmp_rm64(Reg::R9, Reg::R11, 0);
            a.jcc(Cc::Ne, slow);
        }

        a.bind_label(stub_hit);
        a.mov_rm32(Reg::Rax, Reg::R11, 8); // slot
        a.mov_rm32(Reg::R10, Reg::R11, 12); // proto_oid / -1 / PROP_STUB_MISSING
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, stub_own);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.jcc(Cc::Ne, slow);
        a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, stub_neg);
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12);
        a.mov_rr(Reg::Rdi, Reg::R10);

        a.bind_label(stub_own);
        a.cmp32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, stub_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::Rdi, Reg::Rax, 8, 16);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(stub_ov);
        a.sub32_ri(Reg::Rax, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::R10, Reg::Rdi, 12);
        a.cmp32_ri(Reg::R10, -1);
        a.jcc(Cc::E, slow);
        a.shl_ri(Reg::R10, 4);
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::R11);
        a.cmp_rm64(Reg::Rax, Reg::R10, 8);
        a.jcc(Cc::Ae, slow);
        a.mov_rm64(Reg::R10, Reg::R10, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 8, 0);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(stub_neg);
        a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        a.bind_label(slow);
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0!
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.and32_ri(Reg::Rdx, 0xFFFF);
        a.xor32_rr(Reg::R8, Reg::R8); // null cell_ptr -> fills PropStubCache!
        a.call_abs(loop_get_prop_fill_ic as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.setcc_zext(Cc::E, Reg::Rdx);
        a.ret();
    }

    /// Shared per-slab cold thunk for inlined-call guard-miss dispatch: performs direct JIT-to-JIT
    /// Closure dispatch (zero VM entry on 4th+ polymorphic shapes!) and falls back to `jit_call_at`.
    ///
    /// ### Register ABI (entry `RSP % 16 == 8` after caller's `call r11`)
    /// - **Inputs:** `Rbx` = `vm`, `R12` = `objects_ptr`, `Rax` = `fn_val` (canonical),
    ///   `Rsi` = `this_val` (canonical), `Rdx` = `args_ptr`, `Ecx` = `(is_method << 8) | argc`,
    ///   `R8` = `site_val`, `R9d` = `max_direct_depth`.
    /// - **Preserved:** `Rbx`, `Rbp`, `R12` (refreshed), `R13`, `R14`, `R15`, `Rsp`.
    /// - **Outputs:** `Rax` = `ret_val`, `Edx` = `0` on normal return, `1` iff exception!
    fn emit_inline_miss_call_thunk(a: &mut Assembler) {
        let has_uv = a.create_label();
        let recv_ok = a.create_label();
        let stack_ovf = a.create_label();
        let slow = a.create_label();

        a.mov_rr(Reg::Rdi, Reg::Rax);
        a.shr_ri(Reg::Rdi, 48);
        a.cmp32_ri(Reg::Rdi, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        a.mov32_rr(Reg::R10, Reg::Rax);
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12);
        a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::Rdi, Reg::R10, 8);
        a.shl_ri(Reg::Rdi, 4);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.add_rr(Reg::R10, Reg::Rdi);
        a.mov_rm32(Reg::Rdi, Reg::R10, 0); // chunk_idx
        a.mov_rm64(Reg::R11, Reg::R10, 8); // uv_ptr
        a.cmp_m32_i(Reg::R10, 4, 0);
        a.jcc(Cc::Ne, has_uv);
        a.xor32_rr(Reg::R11, Reg::R11);
        a.bind_label(has_uv);

        a.cmp_rm64(Reg::Rdi, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        a.jcc(Cc::Ae, slow);

        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
        a.movzx_rm8_sib(Reg::R10, Reg::R10, Reg::Rdi, 1, 0);
        a.test32_ri(
            Reg::R10,
            (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
        );
        a.jcc(Cc::Ne, slow);
        a.test32_ri(
            Reg::R10,
            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
        );
        a.jcc(Cc::Ne, recv_ok);
        a.test32_ri(Reg::Rcx, 0x100); // is_method?
        a.jcc(Cc::E, slow);
        a.mov_rr(Reg::R10, Reg::Rsi);
        a.shr_ri(Reg::R10, 48);
        a.cmp32_ri(Reg::R10, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        a.bind_label(recv_ok);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::Rdi, 8, 0);
        a.test_rr(Reg::R10, Reg::R10);
        a.jcc(Cc::E, slow);

        a.mov_rm64(Reg::Rdi, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        a.cmp_m32_i(Reg::Rdi, 0, 0);
        a.jcc(Cc::Ne, slow);

        a.mov_rm64(Reg::Rdi, Reg::Rbx, VM_JIT_DEPTH_OFF);
        a.cmp_rm64(Reg::Rdi, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
        a.jcc(Cc::Ae, stack_ovf);
        a.cmp_rr(Reg::Rdi, Reg::R9);
        a.jcc(Cc::Ae, stack_ovf);

        // Committed direct JIT-to-JIT Closure call!
        a.sub_ri(Reg::Rsp, 40); // RSP % 16 == 0!
        a.mov_mr64(Reg::Rsp, 0, Reg::Rdi); // saved depth
        a.add_ri(Reg::Rdi, 1);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rdi);
        a.mov_rm32(Reg::Rdi, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
        a.mov_mr32(Reg::Rsp, 8, Reg::Rdi);
        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
        a.mov_rm64(Reg::Rdi, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
        a.mov_mr64(Reg::Rsp, 16, Reg::Rdi);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);

        a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        // Rsi = this_val (arg2), Rdx = args_ptr (arg3)!
        a.and32_ri(Reg::Rcx, 0xFF); // arg4: argc
        a.call_r(Reg::R10);

        a.mov_rm64(Reg::Rcx, Reg::Rsp, 0);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
        a.mov_rm32(Reg::Rdx, Reg::Rsp, 8);
        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 40);
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.setcc_zext(Cc::E, Reg::Rdx);
        a.ret();

        a.bind_label(stack_ovf);
        a.sub_ri(Reg::Rsp, 8);
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.call_abs(loop_throw_stack_overflow as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.mov_r_imm32(Reg::Rdx, 1);
        a.ret();

        a.bind_label(slow);
        a.sub_ri(Reg::Rsp, 8); // RSP % 16 == 0!
        a.mov_rr(Reg::R9, Reg::R8); // arg6: site_val
        a.mov32_rr(Reg::R8, Reg::Rcx);
        a.and32_ri(Reg::R8, 0xFF); // arg5: argc
        a.mov_rr(Reg::Rcx, Reg::Rdx); // arg4: args_ptr
        a.mov_rr(Reg::Rdx, Reg::Rsi); // arg3: this_val
        a.mov_rr(Reg::Rsi, Reg::Rax); // arg2: fn_val
        a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        a.call_abs(jit_helpers::jit_call_at as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 8);
        a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        a.cmp_rr(Reg::Rax, Reg::Rcx);
        a.setcc_zext(Cc::E, Reg::Rdx);
        a.ret();
    }

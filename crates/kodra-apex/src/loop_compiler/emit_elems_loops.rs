/// Compile-time detection of `kodra_vm::prop_stub_index` 2-way layout (matches `kodra-baseline`).
const PROP_STUB_SHIFTED_2WAY_ELEM: bool = kodra_vm::prop_stub_index(0, 1) == 2;

/// Compile-time snapshot of built-in `Symbol.toStringTag` resolution for zero-C-ABI polymorphic
/// `e[Symbol.toStringTag]` lookups across `Plain`, `Array`, `Date`, `RegExp`, `Map`, `Set`,
/// plus VM-wide 2-way `PropStubCache` fallback for arbitrary plain object shapes.
#[derive(Clone, Copy)]
struct ToStringTagFastInfo {
    sym_id: u32,
    proto_epoch: u64,
    plain_root_shape: Option<u32>,
    array_root_shape: Option<u32>,
    date_root_shape: Option<u32>,
    regexp_root_shape: Option<u32>,
    /// `(shape_id, proto_oid, inline_byte_off)` for `Map.prototype[Symbol.toStringTag]`.
    map_root: Option<(u32, u32, i32)>,
    /// `(shape_id, proto_oid, inline_byte_off)` for `Set.prototype[Symbol.toStringTag]`.
    set_root: Option<(u32, u32, i32)>,
}

#[inline]
fn shape_chain_clean_missing_for_sym(vm: &Vm, shape_id: u32, atom: Atom) -> bool {
    let sh = vm.heap.shapes.get(shape_id);
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
        return false;
    }
    let mut cur = sh.proto;
    let mut depth = 0u32;
    while cur != INVALID_OBJ && depth < 64 {
        let Some(pobj) = vm.heap.objects.get(cur as usize) else {
            return false;
        };
        if matches!(pobj.kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
            return false;
        }
        if (pobj.flags & FLAG_IS_PROTO) == 0 {
            return false;
        }
        if !vm.heap.accessors.is_empty() && vm.heap.accessors.contains_key(&(cur, atom)) {
            return false;
        }
        let psh = vm.heap.shapes.get(pobj.shape);
        if psh.lookup(atom).is_some() {
            return false;
        }
        cur = psh.proto;
        depth += 1;
    }
    cur == INVALID_OBJ
}

#[inline]
fn shape_proto_inline_for_sym(
    vm: &Vm,
    shape_id: u32,
    expected_proto: u32,
    atom: Atom,
) -> Option<(u32, u32, i32)> {
    let sh = vm.heap.shapes.get(shape_id);
    if sh.has_own_accessor || sh.lookup(atom).is_some() {
        return None;
    }
    let (proto_oid, slot) = resolve_proto_slot_clean(vm, shape_id, atom)?;
    if proto_oid == expected_proto && (slot as usize) < INLINE_SLOTS {
        Some((shape_id, proto_oid, 16 + (slot as i32) * 8))
    } else {
        None
    }
}

#[inline]
fn resolve_to_string_tag_fast_info(vm: &Vm) -> Option<ToStringTagFastInfo> {
    let sym_id = vm.well_known_symbol_id("toStringTag")?;
    let key_str = format!("\x01sym:{sym_id}");
    let sym_atom = vm.interner.lookup(&key_str)?;
    Some(ToStringTagFastInfo {
        sym_id,
        proto_epoch: vm.proto_epoch,
        plain_root_shape: shape_chain_clean_missing_for_sym(
            vm,
            vm.heap.plain_root_shape,
            sym_atom,
        )
        .then_some(vm.heap.plain_root_shape),
        array_root_shape: shape_chain_clean_missing_for_sym(
            vm,
            vm.heap.array_root_shape,
            sym_atom,
        )
        .then_some(vm.heap.array_root_shape),
        date_root_shape: shape_chain_clean_missing_for_sym(
            vm,
            vm.heap.date_root_shape,
            sym_atom,
        )
        .then_some(vm.heap.date_root_shape),
        regexp_root_shape: shape_chain_clean_missing_for_sym(
            vm,
            vm.heap.regexp_root_shape,
            sym_atom,
        )
        .then_some(vm.heap.regexp_root_shape),
        map_root: shape_proto_inline_for_sym(
            vm,
            vm.heap.map_root_shape,
            vm.heap.map_proto,
            sym_atom,
        ),
        set_root: shape_proto_inline_for_sym(
            vm,
            vm.heap.set_root_shape,
            vm.heap.set_proto,
            sym_atom,
        ),
    })
}

/// Wrapper over `loop_get_sym_elem_fill_ic` that ALSO mirrors the resolved symbol lookup
/// (own inline, clean prototype inline, or clean missing) into the VM-wide 4096-entry 2-way
/// `PropStubCache` so polymorphic `e[Symbol.toStringTag]` across dozens of plain object shapes
/// hits inline in x86-64 with ZERO C-ABI calls!
extern "C" fn loop_get_sym_elem_fill_ic_with_stub(
    vm: *mut Vm,
    obj_bits: u64,
    key_bits: u64,
    cell_ptr: *mut LoopSymElemIcCell,
) -> u64 {
    let res = loop_get_sym_elem_fill_ic(vm, obj_bits, key_bits, cell_ptr);
    if res == Value::EMPTY.bits() {
        return res;
    }
    let vm_ref = unsafe { &mut *vm };
    if let (Some(oid), Some(sym_id)) = (
        Value::from_bits(obj_bits).as_obj_id(),
        Value::from_bits(key_bits).as_sym_id(),
    ) {
        let hdr = vm_ref.heap.objects[oid as usize];
        let entry = unsafe { (*cell_ptr).entries[0] };
        if entry.shape_id == hdr.shape && entry.sym_id == sym_id {
            let atom = vm_ref.symbol_key_atom(sym_id);
            if (entry.enc & 0x4000_0000) == 0 {
                let slot = ((entry.enc - 16) / 8) as u16;
                vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, oid, oid);
            } else if entry.proto_oid == PROP_STUB_MISSING {
                vm_ref.record_prop_stub_missing(hdr.kind, hdr.shape, atom);
            } else {
                let slot = (((entry.enc & 0x3FFF_FFFF) - 16) / 8) as u16;
                vm_ref.record_prop_stub(hdr.kind, hdr.shape, atom, slot, entry.proto_oid, oid);
            }
        }
    }
    res
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ElemKeyHint {
    IntFirst,
    StrFirst,
    StrRecv,
}

impl<'a> LoopEmitter<'a> {
        /// Branchless L1 generational GC write barrier:
        /// `dirty_cards_ptr[(oid >> 9) & 8191] = 1` (0 branches, 1 L1d cache line!).
        #[inline]
        fn emit_dirty_card_barrier(
            &mut self,
            oid_reg: Reg,
            ptr_tmp: Reg,
            idx_tmp: Reg,
            one_tmp: Reg,
        ) {
            debug_assert!(ptr_tmp != idx_tmp && ptr_tmp != one_tmp && idx_tmp != one_tmp);
            debug_assert!(idx_tmp != Reg::Rsp);
            self.a.mov32_rr(idx_tmp, oid_reg);
            self.a.shr_ri(idx_tmp, 9);
            self.a.and32_ri(idx_tmp, 8191);
            self.a
                .mov_rm64(ptr_tmp, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF as i32);
            self.a.mov_r_imm32(one_tmp, 1);
            self.a.mov_mr8_sib(ptr_tmp, idx_tmp, 1, 0, one_tmp);
        }

        /// Returns `true` iff `reg` at `pc` is mathematically proven to hold a primitive non-heap
        /// value (`UnboxedI32`, `LoadInt`, `LoadBool`, `LoadNull`, `LoadUndefined`, `LoadConst(Float)`)
        /// that can NEVER reference a GC heap object/string/symbol/bigint.
        #[inline]
        fn is_statically_non_gc_ref(&self, pc: usize, reg: u16) -> bool {
            if self.is_unboxed_i32(reg).is_some() {
                return true;
            }
            if !self.inline_stack.is_empty() || pc == 0 || self.plan.is_jump_target[pc] {
                return false;
            }
            let prev = self.chunk.code[pc - 1];
            if prev.dst != reg {
                return false;
            }
            match prev.op {
                Op::LoadInt | Op::LoadBool | Op::LoadNull | Op::LoadUndefined => true,
                Op::LoadConst => matches!(
                    self.chunk.consts.get(prev.get_u32() as usize),
                    Some(Constant::Float(_))
                ),
                _ => false,
            }
        }

        /// Speculative compile-time key-type hint for non-hoisted `GetElem`/`SetElem`:
        /// - `StrFirst`: plain-object dictionary lookups (`out[cfg.plan]`, `dict[k]`)
        /// - `StrRecv`: string character indexing (`str[i]`, `this.input[pos]`, `src[idx]`) — keeps
        ///   ASCII `str[i]` straight-line on the HOT page!
        /// - `IntFirst`: integer-indexed dense `Array` / `TypedArray` (`arr[i]`).
        fn infer_elem_key_hint(&self, pc: usize, obj_reg: u16, key_reg: u16, is_get: bool) -> ElemKeyHint {
            let ch = self.active_chunk();
            let reg_base = self.active_reg_base();
            let local_obj = obj_reg.wrapping_sub(reg_base);
            let local_key = key_reg.wrapping_sub(reg_base);

            // Check if `obj_reg` is statically produced as a String for `GetElem` (`str[i]` hot!).
            let is_jt = if self.inline_stack.is_empty() {
                Some(self.plan.is_jump_target.as_slice())
            } else {
                None
            };
            if is_get {
                let start = pc.saturating_sub(12);
                for k in (start..pc).rev() {
                    let ins = ch.code[k];
                    if k + 1 < pc && is_jt.is_some_and(|jt| jt[k + 1]) {
                        break;
                    }
                    if jump_target(ins).is_some() {
                        break;
                    }
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    if w0 == Some(local_obj) || w1 == Some(local_obj) {
                        let is_str_producer = match ins.op {
                            Op::LoadConst => matches!(
                                ch.consts.get(ins.get_u32() as usize),
                                Some(Constant::Str(_))
                            ),
                            Op::ConcatStr | Op::Typeof | Op::TypeofGlobal => true,
                            Op::GetProp => ch.prop_ics.get(ins.b as usize).is_some_and(|ic| {
                                matches!(
                                    self.vm.interner.resolve(ic.atom),
                                    "input" | "source" | "text" | "str" | "src" | "raw" | "line"
                                )
                            }),
                            _ => false,
                        };
                        if is_str_producer {
                            return ElemKeyHint::StrRecv;
                        }
                        break;
                    }
                }
            }

            if self.is_unboxed_i32(key_reg).is_some() {
                return ElemKeyHint::IntFirst;
            }

            // 1. If `obj_reg` is a non-param, non-captured local whose ONLY writer in the chunk is
            //    `NewObject` or `NewObjectLiteral` (e.g. `const out = { free, pro, enterprise }`!),
            //    it is guaranteed to be a Plain Object (never a dense Array or TypedArray).
            if (local_obj as usize) >= (ch.param_count as usize) && !self.is_captured(obj_reg) {
                let mut saw_obj_lit = false;
                let mut only_plain_obj = true;
                for &ins in &ch.code {
                    let (w0, w1) = bb_cse::instr_written_regs(ins);
                    if w0 == Some(local_obj) || w1 == Some(local_obj) {
                        if matches!(ins.op, Op::NewObject | Op::NewObjectLiteral) {
                            saw_obj_lit = true;
                        } else {
                            only_plain_obj = false;
                            break;
                        }
                    }
                }
                if saw_obj_lit && only_plain_obj {
                    return ElemKeyHint::StrFirst;
                }
            }

            // 2. Intra-block backward scan for the immediate producer of `local_key` (max 12 ops).
            let mut key_prop_atom: Option<Atom> = None;
            let mut obj_is_seq_like = false;
            let start = pc.saturating_sub(12);
            for k in (start..pc).rev() {
                let ins = ch.code[k];
                if k + 1 < pc && is_jt.is_some_and(|jt| jt[k + 1]) {
                    break;
                }
                if jump_target(ins).is_some() {
                    break;
                }
                let (w0, w1) = bb_cse::instr_written_regs(ins);
                if (w0 == Some(local_obj) || w1 == Some(local_obj)) && !obj_is_seq_like {
                    if ins.op == Op::NewArray {
                        obj_is_seq_like = true;
                    } else if ins.op == Op::GetProp {
                        if let Some(ic) = ch.prop_ics.get(ins.b as usize) {
                            let name = self.vm.interner.resolve(ic.atom);
                            if matches!(
                                name,
                                "input"
                                    | "source"
                                    | "text"
                                    | "str"
                                    | "src"
                                    | "bytes"
                                    | "buf"
                                    | "buffer"
                                    | "data"
                                    | "items"
                                    | "entries"
                                    | "tokens"
                                    | "nodes"
                                    | "lines"
                                    | "chars"
                                    | "list"
                                    | "arr"
                                    | "array"
                                    | "flags"
                            ) {
                                obj_is_seq_like = true;
                            }
                        }
                    }
                }
                if w0 == Some(local_key) || w1 == Some(local_key) {
                    match ins.op {
                        Op::LoadConst => {
                            if matches!(
                                ch.consts.get(ins.get_u32() as usize),
                                Some(Constant::Str(_))
                            ) {
                                return ElemKeyHint::StrFirst;
                            }
                            return ElemKeyHint::IntFirst;
                        }
                        Op::ConcatStr | Op::Typeof | Op::TypeofGlobal => {
                            return ElemKeyHint::StrFirst;
                        }
                        Op::GetProp => {
                            key_prop_atom = ch.prop_ics.get(ins.b as usize).map(|ic| ic.atom);
                            break;
                        }
                        _ => return ElemKeyHint::IntFirst,
                    }
                }
            }
            if let Some(atom) = key_prop_atom {
                if !obj_is_seq_like
                    && !matches!(atom, atoms::LENGTH | atoms::SIZE)
                    && !matches!(
                        self.vm.interner.resolve(atom),
                        "pos"
                            | "index"
                            | "idx"
                            | "start"
                            | "end"
                            | "offset"
                            | "len"
                            | "count"
                            | "i"
                            | "j"
                            | "k"
                            | "n"
                            | "line"
                            | "col"
                            | "column"
                            | "cursor"
                            | "ptr"
                            | "head"
                            | "tail"
                            | "id"
                    )
                {
                    return ElemKeyHint::StrFirst;
                }
            }
            ElemKeyHint::IntFirst
        }

        /// Branchless 4-way `LoopStrElemIcCell` inline lookup (`cmove` across all 4 entries ->
        /// ZERO unpredictable branches across 4 hot string keys!).
        /// Expects `Rsi = obj_bits` (`TAG_OBJ`), `Rdx = key_bits` (`TAG_STR`).
        /// Leaves `Rcx = &objects[oid]`, `R8 = str_cell_ptr`, `Rax = loaded Value` (inline hit).
        /// Preserves `Rsi` & `Rdx` on all miss/slow exits.
        fn emit_str_elem_3way_branchless(
            &mut self,
            str_cell_ptr: usize,
            str_ov_hit: Label,
            str_miss: Label,
            slow: Label,
        ) {
            self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
            self.a.shl_ri(Reg::Rcx, 6);
            self.a.add_rr(Reg::Rcx, Reg::R12);
            self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
            // Allow `ObjKind::Array` to flow into `str_miss` for 1–2 digit ASCII `"0".."99"` fast path!
            self.a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
            let not_plain = self.a.create_label();
            self.a.jcc(Cc::Ne, not_plain);

            self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
            self.a.jcc(Cc::Ne, str_miss);

            self.a.mov32_rr(Reg::R9, Reg::Rdx);
            self.a.shl_ri(Reg::R9, 32);
            self.a.mov_rm32(Reg::Rax, Reg::Rcx, 0);
            self.a.or_rr(Reg::R9, Reg::Rax);

            // Valid `byte_off` is `16..=56` (inline) or `0x8000_0000 | ov_off` (overflow), NEVER 0!
            self.a.mov_rm32(Reg::R10, Reg::R8, 16);
            self.a.mov_rm32(Reg::R11, Reg::R8, 32);
            self.a.xor32_rr(Reg::Rax, Reg::Rax);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R10);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 24);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);
            self.a.mov_rm32(Reg::R10, Reg::R8, 48);
            self.a.mov_rm32(Reg::R11, Reg::R8, 64);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 40);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R10);
            self.a.cmp_rm64(Reg::R9, Reg::R8, 56);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);

            // Single `test32_rr` sets BOTH ZF (miss == 0) AND SF (overflow bit 31)!
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, str_miss);
            self.a.jcc(Cc::S, str_ov_hit);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);
            let done_inline = self.a.create_label();
            self.a.jmp(done_inline);

            self.a.bind_label(not_plain);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
            self.a.jmp(str_miss);
            self.a.bind_label(done_inline);
        }

        /// Branchless 4-way `LoopSetStrElemIcCell` inline store (`cmove` on packed 64-bit
        /// `(new_shape << 32) | byte_off` across all 4 ways!).
        /// Expects `Rsi = obj_bits` (`TAG_OBJ`), `Rdx = key_bits` (`TAG_STR`), `Rcx = val_bits`.
        /// Leaves `R8 = &objects[oid]`, `R10 = set_str_cell_ptr`; on inline hit writes slot and
        /// falls through; on transition/overflow jumps to `str_trans` with `Rax = packed` and
        /// `SF = bit 31` (`1` = overflow / overflow transition, `0` = inline transition).
        /// Preserves `Rsi`, `Rdx`, `Rcx`.
        fn emit_set_str_elem_3way_branchless(
            &mut self,
            set_str_cell_ptr: usize,
            str_trans: Label,
            str_miss: Label,
            slow: Label,
        ) {
            self.a.mov32_rr(Reg::R8, Reg::Rsi);
            self.a.shl_ri(Reg::R8, 6);
            self.a.add_rr(Reg::R8, Reg::R12);
            self.a.movzx_rm16(Reg::R9, Reg::R8, 4);
            self.a.test32_ri(Reg::R9, SET_PROP_KIND_FLAGS_MASK as i32);
            let not_plain = self.a.create_label();
            self.a.jcc(Cc::Ne, not_plain);

            self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
            self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
            self.a.shl_ri(Reg::R9, 32);
            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.add_rr(Reg::R9, Reg::Rax);
            self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
            self.a.jcc(Cc::Ne, str_miss);

            self.a.mov32_rr(Reg::R9, Reg::Rdx);
            self.a.shl_ri(Reg::R9, 32);
            self.a.mov_rm32(Reg::Rax, Reg::R8, 0);
            self.a.or_rr(Reg::R9, Reg::Rax);

            self.a.xor32_rr(Reg::Rax, Reg::Rax);
            self.a.mov_rm64(Reg::R11, Reg::R10, 16);
            self.a.cmp_rm64(Reg::R9, Reg::R10, 8);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::R10, 32);
            self.a.cmp_rm64(Reg::R9, Reg::R10, 24);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::R10, 48);
            self.a.cmp_rm64(Reg::R9, Reg::R10, 40);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);
            self.a.mov_rm64(Reg::R11, Reg::R10, 64);
            self.a.cmp_rm64(Reg::R9, Reg::R10, 56);
            self.a.cmovcc(Cc::E, Reg::Rax, Reg::R11);

            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, str_miss);
            self.a.test32_ri(Reg::Rax, 0xC000_0000u32 as i32);
            self.a.jcc(Cc::Ne, str_trans);
            // Clear upper 32 bits (`new_shape`) before 64-bit `[R8 + Rax]` inline store!
            self.a.mov32_rr(Reg::Rax, Reg::Rax);
            self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
            let done_inline = self.a.create_label();
            self.a.jmp(done_inline);

            self.a.bind_label(not_plain);
            self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
            self.a.jmp(str_miss);
            self.a.bind_label(done_inline);
        }

        /// Emits the complete `TAG_SYM` `GetElem` path (`e[Symbol.toStringTag]`, `e[Symbol.for(...)]`):
        /// 1. 4-way `LoopSymElemIcCell` (fast MRU for hot plain/custom shapes & custom symbols)
        /// 2. Built-in `Symbol.toStringTag` root-shape fast path (`Plain {}`, `Array`, `Date`,
        ///    `RegExp` -> `undefined`; `Map` -> `Map.prototype`; `Set` -> `Set.prototype`),
        ///    guarded by `vm.proto_epoch == snapshot_proto_epoch`!
        /// 3. Universal VM-wide 2-way `PropStubCache` probe (`(shape_id, cached_atom_id)`) covering
        ///    ANY symbol (`Symbol.for("yaml.node.type")`, `Symbol.toStringTag`, custom symbols!) across
        ///    4,096 distinct shapes with ZERO C-ABI calls!
        /// 4. Cold `loop_get_sym_elem_fill_ic_with_stub` populating BOTH `LoopSymElemIcCell` AND
        ///    `PropStubCache`.
        /// Expects `Rsi = obj_bits` (`TAG_OBJ`), `Rdx = key_bits`, `Rcx = key_bits >> 48`.
        fn emit_sym_elem_fast_cold(
            &mut self,
            sym_cell_ptr: usize,
            sym_key: Label,
            done: Label,
            slow: Label,
            slow_reload: Label,
        ) {
            let sym_try1 = self.a.create_label();
            let sym_try2 = self.a.create_label();
            let sym_try3 = self.a.create_label();
            let sym_hit = self.a.create_label();
            let sym_proto = self.a.create_label();
            let sym_missing = self.a.create_label();
            let sym_fallback = self.a.create_label();
            let sym_universal_stub = self.a.create_label();
            let sym_stub_hit = self.a.create_label();
            let sym_stub_own = self.a.create_label();
            let sym_miss = self.a.create_label();

            self.a.bind_label(sym_key);
            self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov32_rr(Reg::Rcx, Reg::Rsi);
            self.a.shl_ri(Reg::Rcx, 6);
            self.a.add_rr(Reg::Rcx, Reg::R12);
            self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Proxy as u8);
            self.a.jcc(Cc::Ae, slow);

            // Keep `R11` = `obj.shape` (zero-extended) & `R8` = `sym_cell_ptr` intact through fallback!
            self.a.mov_rm32(Reg::R11, Reg::Rcx, 0);
            self.a.mov_r_imm64(Reg::R8, sym_cell_ptr as u64);
            self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
            self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
            self.a.jcc(Cc::Ne, sym_fallback);

            self.a.mov32_rr(Reg::R9, Reg::Rdx);
            self.a.shl_ri(Reg::R9, 32);
            self.a.or_rr(Reg::R9, Reg::R11);

            let way_lbls = [sym_try1, sym_try2, sym_try3, sym_fallback];
            for w in 0..4 {
                if w > 0 {
                    self.a.bind_label(way_lbls[w - 1]);
                }
                let base = 16 + (w as i32) * 16;
                self.a.cmp_rm64(Reg::R9, Reg::R8, base);
                self.a.jcc(Cc::Ne, way_lbls[w]);
                self.a.mov_rm32(Reg::Rax, Reg::R8, base + 8);
                self.a.mov_rm32(Reg::R10, Reg::R8, base + 12);
                if w < 3 {
                    self.a.jmp(sym_hit);
                }
            }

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

            self.a.bind_label(sym_fallback);
            if let Some(tag_info) = resolve_to_string_tag_fast_info(self.vm) {
                // Path F1: zero-memory-lookup built-in `Symbol.toStringTag` root shapes!
                let has_any_root = tag_info.plain_root_shape.is_some()
                    || tag_info.array_root_shape.is_some()
                    || tag_info.date_root_shape.is_some()
                    || tag_info.regexp_root_shape.is_some()
                    || tag_info.map_root.is_some()
                    || tag_info.set_root.is_some();
                if has_any_root {
                    self.a.mov32_rr(Reg::Rax, Reg::Rdx);
                    self.a.cmp32_ri(Reg::Rax, tag_info.sym_id as i32);
                    self.a.jcc(Cc::Ne, sym_universal_stub);
                    self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a.mov_r_imm64(Reg::R10, tag_info.proto_epoch);
                    self.a.cmp_rr(Reg::Rax, Reg::R10);
                    self.a.jcc(Cc::Ne, sym_universal_stub);

                    for sh_opt in [
                        tag_info.plain_root_shape,
                        tag_info.array_root_shape,
                        tag_info.date_root_shape,
                        tag_info.regexp_root_shape,
                    ] {
                        if let Some(sh) = sh_opt {
                            self.a.cmp32_ri(Reg::R11, sh as i32);
                            self.a.jcc(Cc::E, sym_missing);
                        }
                    }
                    if let Some((msh, mproto, moff)) = tag_info.map_root {
                        let not_map = self.a.create_label();
                        self.a.cmp32_ri(Reg::R11, msh as i32);
                        self.a.jcc(Cc::Ne, not_map);
                        self.a.mov_r_imm32(Reg::R10, mproto);
                        self.a.shl_ri(Reg::R10, 6);
                        self.a.add_rr(Reg::R10, Reg::R12);
                        self.a.mov_rm64(Reg::Rax, Reg::R10, moff);
                        self.a.jmp(done);
                        self.a.bind_label(not_map);
                    }
                    if let Some((ssh, sproto, soff)) = tag_info.set_root {
                        let not_set = self.a.create_label();
                        self.a.cmp32_ri(Reg::R11, ssh as i32);
                        self.a.jcc(Cc::Ne, not_set);
                        self.a.mov_r_imm32(Reg::R10, sproto);
                        self.a.shl_ri(Reg::R10, 6);
                        self.a.add_rr(Reg::R10, Reg::R12);
                        self.a.mov_rm64(Reg::Rax, Reg::R10, soff);
                        self.a.jmp(done);
                        self.a.bind_label(not_set);
                    }
                }
            }

            // Path F2: Universal 2-way VM-wide `PropStubCache` probe for ANY symbol cached on
            // `cell.cached_sym_id` -> `cell.cached_atom_id` (only when Ways 0..3 are full so
            // cold sites fill Ways 0..3 first!).
            self.a.bind_label(sym_universal_stub);
            self.a.cmp_m32_i(Reg::R8, 64, -1); // entries[3].shape_id == u32::MAX?
            self.a.jcc(Cc::E, sym_miss);
            self.a.mov32_rr(Reg::Rax, Reg::Rdx);
            self.a.cmp_rm32(Reg::Rax, Reg::R8, 8); // sym_id == cell.cached_sym_id?
            self.a.jcc(Cc::Ne, sym_miss);
            self.a.mov_rm32(Reg::R9, Reg::R8, 12); // R9d = cached_atom_id
            self.a.cmp32_ri(Reg::R9, -1);
            self.a.jcc(Cc::E, sym_miss);

            self.a.imul32_rri(Reg::Rax, Reg::R11, PROP_STUB_HASH_MULT);
            self.a.xor32_rr(Reg::Rax, Reg::R9);
            self.a.shl_ri(Reg::R9, 32);
            self.a.or_rr(Reg::R9, Reg::R11); // R9 = (atom_id << 32) | shape_id
            if PROP_STUB_SHIFTED_2WAY_ELEM {
                self.a
                    .and32_ri(Reg::Rax, (PROP_STUB_CACHE_MASK >> 1) as i32);
                self.a.shl_ri(Reg::Rax, 5);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
                self.a.add_rr(Reg::R10, Reg::Rax);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::E, sym_stub_hit);
                self.a.add_ri(Reg::R10, 16);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::Ne, sym_miss);
            } else {
                self.a.and32_ri(Reg::Rax, PROP_STUB_CACHE_MASK as i32);
                self.a
                    .mov_rm64(Reg::R11, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
                self.a.mov_rr(Reg::R10, Reg::Rax);
                self.a.shl_ri(Reg::R10, 4);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::E, sym_stub_hit);
                self.a.xor32_ri(Reg::Rax, 1);
                self.a.shl_ri(Reg::Rax, 4);
                self.a.lea_sib(Reg::R10, Reg::R11, Reg::Rax, 1, 0);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0);
                self.a.jcc(Cc::Ne, sym_miss);
            }

            self.a.bind_label(sym_stub_hit);
            self.a.mov_rm32(Reg::Rax, Reg::R10, 8); // slot index
            self.a.mov_rm32(Reg::R10, Reg::R10, 12); // proto_oid
            self.a.cmp32_ri(Reg::R10, -1); // own inline slot
            self.a.jcc(Cc::E, sym_stub_own);

            self.a
                .mov_rm64(Reg::R9, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
            self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            self.a.jcc(Cc::Ne, sym_miss);
            self.a.cmp32_ri(Reg::R10, PROP_STUB_MISSING as i32);
            self.a.jcc(Cc::E, sym_missing);
            self.a.cmp32_ri(Reg::Rax, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, sym_miss);
            self.a.shl_ri(Reg::R10, 6);
            self.a.add_rr(Reg::R10, Reg::R12);
            self.a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::Rax, 8, 16);
            self.a.jmp(done);

            self.a.bind_label(sym_stub_own);
            self.a.cmp32_ri(Reg::Rax, INLINE_SLOTS as i32);
            self.a.jcc(Cc::Ae, sym_miss);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 8, 16);
            self.a.jmp(done);

            self.a.bind_label(sym_miss);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rcx, Reg::R8);
            self.a
                .call_abs(loop_get_sym_elem_fill_ic_with_stub as *const () as usize);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::Ne, done);
            self.a.jmp(slow_reload);
        }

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
                    let tail_restore_lbl = self.a.create_label();
                    let tail_check_lbl = self.a.create_label();
                    let chunk_done_lbl = self.a.create_label();

                    self.a.cmp32_ri(Reg::R9, 4);
                    self.a.jcc(Cc::L, tail_check_lbl);
                    self.a.sub32_ri(Reg::R9, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::G, tail_restore_lbl);

                    // 4× unrolled core (1 branch per 4 bytes, pure register-to-register compare!)
                    self.a.bind_label(unroll4_lbl);
                    emit_one_ta_bit_iter(&mut self.a, 0);
                    emit_one_ta_bit_iter(&mut self.a, 1);
                    emit_one_ta_bit_iter(&mut self.a, 2);
                    emit_one_ta_bit_iter(&mut self.a, 3);
                    self.a.add32_ri(Reg::R8, 4);
                    self.a.cmp32_rr(Reg::R8, Reg::R9);
                    self.a.jcc(Cc::Le, unroll4_lbl);

                    self.a.bind_label(tail_restore_lbl);
                    self.a.add32_ri(Reg::R9, 4);
                    self.a.bind_label(tail_check_lbl);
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

            // 9. Razor-thin pure SSE2 inner loop (ZERO tag checks, ZERO bounds checks, ZERO spills!),
            //    4× unrolled when compact (exact program order preserved for aliasing & IEEE-754 fsum!).
            let emit_one_f64_iter = |a: &mut Assembler, i_off: i32| {
                for &op in &fast.ops {
                    match op {
                        TaF64Op::Load { dst, src_idx, off } => {
                            a.movsd_xmm_sib(
                                xmm_of(dst),
                                ptr_regs[src_idx as usize],
                                Reg::R8,
                                8,
                                (off + i_off) * 8,
                            );
                        }
                        TaF64Op::Store { src_idx, off, src } => {
                            a.movsd_sib_xmm(
                                ptr_regs[src_idx as usize],
                                Reg::R8,
                                8,
                                (off + i_off) * 8,
                                xmm_of(src),
                            );
                        }
                        TaF64Op::Add { dst, a: ra, b: rb } => {
                            let (xd, xa, xb) = (xmm_of(dst), xmm_of(ra), xmm_of(rb));
                            if dst == ra {
                                a.addsd(xd, xb);
                            } else if dst == rb {
                                a.addsd(xd, xa);
                            } else {
                                a.movsd_rr(xd, xa);
                                a.addsd(xd, xb);
                            }
                        }
                        TaF64Op::Mul { dst, a: ra, b: rb } => {
                            let (xd, xa, xb) = (xmm_of(dst), xmm_of(ra), xmm_of(rb));
                            if dst == ra {
                                a.mulsd(xd, xb);
                            } else if dst == rb {
                                a.mulsd(xd, xa);
                            } else {
                                a.movsd_rr(xd, xa);
                                a.mulsd(xd, xb);
                            }
                        }
                        TaF64Op::Sub { dst, a: ra, b: rb } => {
                            let (xd, xa, xb) = (xmm_of(dst), xmm_of(ra), xmm_of(rb));
                            if dst == ra {
                                a.subsd(xd, xb);
                            } else if dst == rb {
                                a.movsd_rr(Xmm::Xmm7, xb);
                                a.movsd_rr(xd, xa);
                                a.subsd(xd, Xmm::Xmm7);
                            } else {
                                a.movsd_rr(xd, xa);
                                a.subsd(xd, xb);
                            }
                        }
                        TaF64Op::Div { dst, a: ra, b: rb } => {
                            let (xd, xa, xb) = (xmm_of(dst), xmm_of(ra), xmm_of(rb));
                            if dst == ra {
                                a.divsd(xd, xb);
                            } else if dst == rb {
                                a.movsd_rr(Xmm::Xmm7, xb);
                                a.movsd_rr(xd, xa);
                                a.divsd(xd, Xmm::Xmm7);
                            } else {
                                a.movsd_rr(xd, xa);
                                a.divsd(xd, xb);
                            }
                        }
                    }
                }
            };

            if fast.ops.len() <= 16 {
                let unroll4_lbl = self.a.create_label();
                let tail_restore_lbl = self.a.create_label();
                let tail_check_lbl = self.a.create_label();
                let chunk_done_lbl = self.a.create_label();

                self.a.cmp32_ri(Reg::R9, 4);
                self.a.jcc(Cc::L, tail_check_lbl);
                self.a.sub32_ri(Reg::R9, 4);
                self.a.cmp32_rr(Reg::R8, Reg::R9);
                self.a.jcc(Cc::G, tail_restore_lbl);

                self.a.bind_label(unroll4_lbl);
                emit_one_f64_iter(&mut self.a, 0);
                emit_one_f64_iter(&mut self.a, 1);
                emit_one_f64_iter(&mut self.a, 2);
                emit_one_f64_iter(&mut self.a, 3);
                self.a.add32_ri(Reg::R8, 4);
                self.a.cmp32_rr(Reg::R8, Reg::R9);
                self.a.jcc(Cc::Le, unroll4_lbl);

                self.a.bind_label(tail_restore_lbl);
                self.a.add32_ri(Reg::R9, 4);
                self.a.bind_label(tail_check_lbl);
                self.a.cmp32_rr(Reg::R8, Reg::R9);
                self.a.jcc(Cc::Ge, chunk_done_lbl);

                self.a.bind_label(inner_lbl);
                emit_one_f64_iter(&mut self.a, 0);
                self.a.add32_ri(Reg::R8, 1);
                self.a.cmp32_rr(Reg::R8, Reg::R9);
                self.a.jcc(Cc::L, inner_lbl);

                self.a.bind_label(chunk_done_lbl);
            } else {
                self.a.bind_label(inner_lbl);
                emit_one_f64_iter(&mut self.a, 0);
                self.a.add32_ri(Reg::R8, 1);
                self.a.cmp32_rr(Reg::R8, Reg::R9);
                self.a.jcc(Cc::L, inner_lbl);
            }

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
            let raw_hint = self.infer_elem_key_hint(pc, obj_reg, key_reg, true);
            let key_hint = if pkey.is_some() && raw_hint == ElemKeyHint::StrFirst {
                ElemKeyHint::IntFirst
            } else {
                raw_hint
            };
            let bitop_only = self.active_bitop_only(pc);
            // Skip Array/TypedArray pointer hoisting on `StrFirst` dictionary lookups (`out[k]`)
            // and `StrRecv` string indexing (`src[i]`): neither can hoist as a dense array/TA.
            let hoist_slot = if matches!(key_hint, ElemKeyHint::StrFirst | ElemKeyHint::StrRecv) {
                None
            } else {
                self.active_ta_hoist(pc)
            };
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
            let str_ov_hit = self.a.create_label();
            let str_miss = self.a.create_label();
            let sym_key = self.a.create_label();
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
                if bitop_only {
                    // Hot straight-line Uint8 / Uint32 (zero 50/50 f64 branch on CRC_TABLE!)
                    let try_u32 = self.a.create_label();
                    self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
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
                    // Hot straight-line dense Array (`faturas[i]`, `items[i]`, `flags[p]`) AND hot
                    // inline `Float64Array` (`f64In[i]` convolution — ZERO cold page jumps!).
                    let try_hoist_f64 = self.a.create_label();
                    self.a.cmp_m8_i(Reg::Rsp, slot_off + 12, 0x80);
                    self.a.jcc(Cc::Ne, try_hoist_f64);
                    self.a.cmp_rm32(ta_idx, Reg::Rsp, slot_off + 8);
                    self.a.jcc(Cc::Ae, slow_reload);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow_reload);
                    self.a.jmp(done);

                    self.a.bind_label(try_hoist_f64);
                    self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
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
                    FLAG_HAS_OWN_META | FLAG_IS_ITERATOR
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
                // Pack `(card_idx << 16) | 0x80` at `slot_off + 12` so hoisted `SetElem` can mark
                // `dirty_cards_ptr[card_idx] = 1` with zero `obj_reg` reload!
                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shr_ri(Reg::R8, 9);
                self.a.and32_ri(Reg::R8, 8191);
                self.a.shl_ri(Reg::R8, 16);
                self.a.add32_ri(Reg::R8, 0x80);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R8);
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
                self.a.shl_ri(Reg::R10, 8);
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
                    self.emit_str_elem_3way_branchless(str_cell_ptr, str_ov_hit, str_miss, slow);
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
                    if self.cold_thunks.get_str_elem_thunk != 0 {
                        self.a.mov_r_imm64(
                            Reg::R11,
                            self.cold_thunks.get_str_elem_thunk as u64,
                        );
                        self.a.call_r(Reg::R11);
                    } else {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rr(Reg::Rcx, Reg::R8);
                        self.a
                            .call_abs(loop_get_str_elem_fill_ic as *const () as usize);
                    }
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, done);
                    self.a.jmp(slow_reload);

                    self.emit_sym_elem_fast_cold(sym_cell_ptr, sym_key, done, slow, slow_reload);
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

            let int_or_sym_key = self.a.create_label();
            let obj_recv_cold = self.a.create_label();
            let str_recv_inline = self.a.create_label();

            self.load_reg_canon(Reg::Rsi, obj_reg, Reg::Rcx);
            let idx_reg = if let Some(pk) = pkey {
                pk
            } else {
                self.load_reg_canon(Reg::Rdx, key_reg, Reg::Rcx);
                Reg::Rdx
            };

            if key_hint == ElemKeyHint::StrRecv {
                // ---- String-Receiver Hot Path (`src[i]`, `input[pos]` in parsers/lexers!) ----
                // Keeps heap ASCII `str[i]` straight-line on the hot page with ZERO cold jumps!
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, obj_recv_cold);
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
                self.a.jcc(Cc::B, str_recv_inline);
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
            } else {
                // Guard obj == TAG_OBJ (otherwise check inline ASCII `str[i]` in cold!)
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, str_recv);

                if key_hint == ElemKeyHint::StrFirst {
                    // ---- String-Key-First Speculative Hot Path (`out[cfg.plan]`, `dict[k]`!) ----
                    // ZERO taken branches on all 4 hot string keys!
                    self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, int_or_sym_key);
                    self.emit_str_elem_3way_branchless(str_cell_ptr, str_ov_hit, str_miss, slow);
                } else {
                    // ---- Integer-Key-First Dense Array Hot Path (`arr[i]`) ----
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
                }
            }

            self.a.bind_label(done);
            self.store_reg_raw(dst, Reg::Rax);

            // ---- Cold section ----
            self.a.enter_cold();

            if key_hint == ElemKeyHint::StrRecv {
                // Cold inline short string (<= 24 bytes) for `StrRecv`
                self.a.bind_label(str_recv_inline);
                self.a.cmp32_ri(Reg::Rcx, 0x97);
                self.a.jcc(Cc::A, slow);
                self.a.mov_rm64(Reg::R9, Reg::R8, 0);
                self.a.mov_rm64(Reg::R10, Reg::R8, 8);
                self.a.or_rr(Reg::R9, Reg::R10);
                self.a.mov_rm64(Reg::R10, Reg::R8, 16);
                self.a.shl_ri(Reg::R10, 8);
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

                self.a.bind_label(str_recv_oob);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                // Cold `TAG_OBJ` receiver when a `StrRecv` site unexpectedly receives an Object/Array
                self.a.bind_label(obj_recv_cold);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);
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
            } else {
                if key_hint == ElemKeyHint::StrFirst {
                    // Cold Dense Array path when a `StrFirst` site unexpectedly receives an integer key!
                    self.a.bind_label(int_or_sym_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                    self.a.jcc(Cc::Ne, sym_key);
                    self.a.test32_rr(Reg::Rdx, Reg::Rdx);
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
                    self.a.mov32_rr(Reg::R9, Reg::Rdx);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::R9, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, slow);
                    self.a.jmp(done);
                }

                // Cold inline ASCII `str[i]` (keeps hot Array/Object I-cache razor-thin!)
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
                self.a.shl_ri(Reg::R10, 8);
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
            }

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
                if key_hint != ElemKeyHint::StrFirst {
                    self.a.bind_label(str_key);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, sym_key);
                    self.emit_str_elem_3way_branchless(str_cell_ptr, str_ov_hit, str_miss, slow);
                    self.a.jmp(done);
                }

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
                if self.cold_thunks.get_str_elem_thunk != 0 {
                    self.a
                        .mov_r_imm64(Reg::R11, self.cold_thunks.get_str_elem_thunk as u64);
                    self.a.call_r(Reg::R11);
                } else {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a
                        .call_abs(loop_get_str_elem_fill_ic as *const () as usize);
                }
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, done);
                self.a.jmp(slow_reload);

                // Fast path 3: `obj[Symbol]` 2-way IC + built-in `Symbol.toStringTag` root shapes +
                // VM-wide 2-way `PropStubCache` probe (`e[Symbol.toStringTag]` in `superjson`!)
                self.emit_sym_elem_fast_cold(sym_cell_ptr, sym_key, done, slow, slow_reload);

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
            let key_hint = if pkey.is_none() {
                self.infer_elem_key_hint(pc, obj_reg, key_reg, false)
            } else {
                ElemKeyHint::IntFirst
            };
            let hoist_slot = if key_hint == ElemKeyHint::StrFirst {
                None
            } else {
                self.active_ta_hoist(pc)
            };
            let skip_arr_wb = self.is_statically_non_gc_ref(pc, val_reg);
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
            let str_trans = self.a.create_label();
            let str_ov_store = self.a.create_label();
            let str_miss = self.a.create_label();
            let wb_done = self.a.create_label();
            let slow = self.a.create_label();
            let done = self.a.create_label();

            // ---- Unified Loop-Invariant Array + TypedArray Hoisted SetElem Fast Path! ----
            if let Some(hslot) = hoist_slot {
                let slot_off = self.ta_hoist_off + (hslot as i32) * 16;
                let hoist_retry = self.a.create_label();
                let hoist_miss = self.a.create_label();
                let hoist_proto_acc_check = self.a.create_label();
                let hoist_arr_do_store = self.a.create_label();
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
                self.a.cmp_m8_i(Reg::Rsp, slot_off + 12, 0x80);
                self.a.jcc(Cc::Ne, hoist_ta_hot);
                // If Array.prototype/Object.prototype has an accessor, check for a hole (`Value::EMPTY`)
                // in the cold section so inherited numeric index setters are respected!
                self.a
                    .cmp_m8_i(Reg::Rbx, VM_ARRAY_OR_OBJ_PROTO_HAS_ACCESSOR_OFF, 0);
                self.a.jcc(Cc::Ne, hoist_proto_acc_check);
                self.a.bind_label(hoist_arr_do_store);
                self.a.mov_mr64_sib(Reg::R8, ta_idx, 8, 0, Reg::Rcx);
                if !skip_arr_wb {
                    // Branchless L1 dirty_cards write barrier using precomputed `card_idx` at `slot_off + 14`!
                    self.a.movzx_rm16(Reg::Rax, Reg::Rsp, slot_off + 14);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF as i32);
                    self.a.mov_r_imm32(Reg::R9, 1);
                    self.a.mov_mr8_sib(Reg::R8, Reg::Rax, 1, 0, Reg::R9);
                }
                self.a.jmp(done);

                // Hot inline `Float64Array` & `Uint8Array` writes (ZERO cold page jumps & ZERO XMM round-trip!)
                self.a.bind_label(hoist_ta_hot);
                self.a.movzx_rm8(Reg::R10, Reg::Rsp, slot_off + 12);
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

                self.a.bind_label(hoist_proto_acc_check);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, ta_idx, 8, 0);
                self.a.mov_r_imm64(Reg::R9, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::R9);
                self.a.jcc(Cc::E, slow_reload);
                self.a.jmp(hoist_arr_do_store);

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
                self.a.test_m8_i(
                    Reg::R8,
                    5,
                    SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR,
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
                // Pack `(card_idx << 16) | 0x80` into `slot_off + 12` for L1 dirty_cards barrier!
                self.a.mov32_rr(Reg::R9, Reg::Rsi);
                self.a.shr_ri(Reg::R9, 9);
                self.a.and32_ri(Reg::R9, 8191);
                self.a.shl_ri(Reg::R9, 16);
                self.a.add32_ri(Reg::R9, 0x80);
                self.a.mov_mr32(Reg::Rsp, slot_off + 12, Reg::R9);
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
                    self.emit_set_str_elem_3way_branchless(
                        set_str_cell_ptr,
                        str_trans,
                        str_miss,
                        slow,
                    );
                    self.a.jmp(wb_done);

                    self.a.bind_label(str_trans);
                    self.a.jcc(Cc::S, str_ov_store);
                    self.a.mov_rr(Reg::R11, Reg::Rax);
                    self.a.shr_ri(Reg::R11, 32);
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                    self.a.mov_mr32(Reg::R8, 0, Reg::R11);
                    self.a.sub32_ri(Reg::Rax, 8);
                    self.a.shr_ri(Reg::Rax, 3);
                    self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                    self.a.jmp(wb_done);

                    self.a.bind_label(str_ov_store);
                    // Overflow transition (`0xC000_0000`) -> fast leaf helper; overflow overwrite (`0x8000_0000`) inline!
                    let str_ov_trans = self.a.create_label();
                    self.a.test32_ri(Reg::Rax, 0x4000_0000);
                    self.a.jcc(Cc::Ne, str_ov_trans);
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
                    self.a.jmp(wb_done);

                    self.a.bind_label(str_ov_trans);
                    self.a.mov_rr(Reg::R11, Reg::Rax);
                    self.a.shr_ri(Reg::R11, 32); // new_shape
                    self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                    self.a.shr_ri(Reg::Rax, 3); // ov_idx
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rdx);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rcx);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov32_rr(Reg::Rsi, Reg::Rsi); // oid
                    self.a.mov_rr(Reg::Rdx, Reg::Rcx); // val_bits
                    self.a.mov32_rr(Reg::Rcx, Reg::R11); // new_shape
                    self.a.mov32_rr(Reg::R8, Reg::Rax); // ov_idx
                    self.a
                        .call_abs(loop_set_prop_overflow_transition as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, wb_done);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT3_OFF);
                    self.a.jmp(slow);

                    self.a.bind_label(wb_done);
                    self.emit_dirty_card_barrier(Reg::Rsi, Reg::R8, Reg::Rax, Reg::R9);
                    self.a.jmp(done);

                    self.a.bind_label(str_miss);
                    self.emit_clear_cse_and_inline_on_slow(pc);
                    if self.cold_thunks.set_str_elem_thunk != 0 {
                        self.a.mov_r_imm64(
                            Reg::R11,
                            self.cold_thunks.set_str_elem_thunk as u64,
                        );
                        self.a.call_r(Reg::R11);
                    } else {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rr(Reg::R8, Reg::R10);
                        self.a
                            .call_abs(loop_set_str_elem_fill_ic as *const () as usize);
                        self.reload_objs_ptr();
                    }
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
                if let Some(pk) = pkey {
                    self.box_int_zext(Reg::Rdx, pk);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(loop_set_elem_slow as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
                return;
            }

            let int_key_cold = self.a.create_label();
            let proto_acc_check = self.a.create_label();
            let arr_do_store = self.a.create_label();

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

            if key_hint == ElemKeyHint::StrFirst {
                // ---- String-Key-First Speculative Hot Path (`obj[k] = val`) ----
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                self.a.jcc(Cc::Ne, int_key_cold);
                self.emit_set_str_elem_3way_branchless(
                    set_str_cell_ptr,
                    str_trans,
                    str_miss,
                    slow,
                );
                // Fall straight into shared L1 `dirty_cards_ptr` write barrier!
                self.a.bind_label(wb_done);
                self.emit_dirty_card_barrier(Reg::Rsi, Reg::R8, Reg::Rax, Reg::R9);
                self.a.bind_label(done);
            } else {
                // ---- Integer-Key-First Dense Array Hot Path (`flags[m] = val`) ----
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
                self.a.test_m8_i(
                    Reg::R8,
                    5,
                    SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR,
                );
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
                self.a
                    .cmp_m8_i(Reg::Rbx, VM_ARRAY_OR_OBJ_PROTO_HAS_ACCESSOR_OFF, 0);
                self.a.jcc(Cc::Ne, proto_acc_check);
                self.a.bind_label(arr_do_store);
                self.a.mov_mr64_sib(Reg::R8, idx_u64, 8, 0, Reg::Rcx);
                if skip_arr_wb {
                    if pkey.is_none() {
                        self.a.jmp(done);
                        self.a.bind_label(wb_done);
                        self.emit_dirty_card_barrier(Reg::Rsi, Reg::R8, Reg::Rax, Reg::R9);
                    }
                } else {
                    self.a.bind_label(wb_done);
                    self.emit_dirty_card_barrier(Reg::Rsi, Reg::R8, Reg::Rax, Reg::R9);
                }
                self.a.bind_label(done);
            }

            // ---- Cold section ----
            self.a.enter_cold();

            if key_hint == ElemKeyHint::IntFirst {
                let idx_u64_cold = pkey.unwrap_or(Reg::R9);
                self.a.bind_label(proto_acc_check);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, idx_u64_cold, 8, 0);
                self.a.mov_r_imm64(Reg::R10, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                self.a.jcc(Cc::E, slow);
                self.a.jmp(arr_do_store);
            }

            if key_hint == ElemKeyHint::StrFirst {
                self.a.bind_label(int_key_cold);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, slow);
                self.a.mov32_rr(Reg::R8, Reg::Rsi);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, check_ta);
                self.a.test_m8_i(
                    Reg::R8,
                    5,
                    SET_ELEM_FORBIDDEN_FLAGS | FLAG_IS_ITERATOR,
                );
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R8, Reg::R8, 8);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov32_rr(Reg::R9, Reg::Rdx);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0);
                self.a
                    .cmp_m8_i(Reg::Rbx, VM_ARRAY_OR_OBJ_PROTO_HAS_ACCESSOR_OFF, 0);
                self.a.jcc(Cc::E, arr_do_store);
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::R9, 8, 0);
                self.a.mov_r_imm64(Reg::R10, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                self.a.jcc(Cc::E, slow);
                self.a.bind_label(arr_do_store);
                self.a.mov_mr64_sib(Reg::R8, Reg::R9, 8, 0, Reg::Rcx);
                self.a.jmp(if skip_arr_wb { done } else { wb_done });
            }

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
                if key_hint == ElemKeyHint::IntFirst {
                    self.a.bind_label(str_key);
                    self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.emit_set_str_elem_3way_branchless(
                        set_str_cell_ptr,
                        str_trans,
                        str_miss,
                        slow,
                    );
                    self.a.jmp(wb_done);
                }

                self.a.bind_label(str_trans);
                self.a.jcc(Cc::S, str_ov_store);
                self.a.mov_rr(Reg::R11, Reg::Rax);
                self.a.shr_ri(Reg::R11, 32);
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.mov_mr32(Reg::R8, 0, Reg::R11);
                self.a.sub32_ri(Reg::Rax, 8);
                self.a.shr_ri(Reg::Rax, 3);
                self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                self.a.jmp(wb_done);

                self.a.bind_label(str_ov_store);
                let str_ov_trans2 = self.a.create_label();
                self.a.test32_ri(Reg::Rax, 0x4000_0000);
                self.a.jcc(Cc::Ne, str_ov_trans2);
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
                self.a.jmp(wb_done);

                self.a.bind_label(str_ov_trans2);
                self.a.mov_rr(Reg::R11, Reg::Rax);
                self.a.shr_ri(Reg::R11, 32); // new_shape
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.shr_ri(Reg::Rax, 3); // ov_idx
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rsi);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rdx);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rcx);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov32_rr(Reg::Rsi, Reg::Rsi); // oid
                self.a.mov_rr(Reg::Rdx, Reg::Rcx); // val_bits
                self.a.mov32_rr(Reg::Rcx, Reg::R11); // new_shape
                self.a.mov32_rr(Reg::R8, Reg::Rax); // ov_idx
                self.a
                    .call_abs(loop_set_prop_overflow_transition as *const () as usize);
                self.reload_objs_ptr();
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, wb_done);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT3_OFF);
                self.a.jmp(slow);

                self.a.bind_label(str_miss);
                self.emit_clear_cse_and_inline_on_slow(pc);
                if self.cold_thunks.set_str_elem_thunk != 0 {
                    self.a
                        .mov_r_imm64(Reg::R11, self.cold_thunks.set_str_elem_thunk as u64);
                    self.a.call_r(Reg::R11);
                } else {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::R8, Reg::R10);
                    self.a
                        .call_abs(loop_set_str_elem_fill_ic as *const () as usize);
                    self.reload_objs_ptr();
                }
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
                .call_abs(loop_set_elem_slow as *const () as usize);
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
            self.a.shl_ri(Reg::R9, 8);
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

            // Handles `0xFD` (StringBumpArena), `0xFE` (JsStrSliceRepr), & `0xFF` (JsStrHeapRepr):
            // all 3 share exact layout (`len: u32 @ +8`, `ascii_flag: u8 @ +16`, `tag @ +23`).
            self.a.bind_label(str_heap);
            self.a.cmp_m8_i(Reg::Rdx, 16, 1);
            self.a.jcc(Cc::Ne, slow);
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 8);
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::S, slow);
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

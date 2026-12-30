//! Direct x86-64 Machine Code Emitter over `kodra_baseline::x64::Assembler` (`kodra-apex`).
//!
//! Compiles flat linear SSA [`ApexTrace`]s directly into native System V AMD64 machine code
//! (zero Cranelift, zero Phi nodes, zero Dominator Trees, O(N) slot compaction + `RAX` forwarding)
//! and emits ultra-fast polymorphic `JitFn` / `JitFn1` dispatch trampolines backed by
//! [`ShapeDispatchTable`].

use crate::helpers::{
    apex_dispatch_1, apex_dispatch_2, apex_dispatch_n, apex_map_dense_array_self_n,
    apex_materialize_array, apex_materialize_obj, apex_num_binop_f64, apex_num_cmp_f64,
    apex_str_len, ApexTraceFn, DispatchEntry, ShapeDispatchTable, KEY_ARGC_N_BASE,
    KEY_ARRAY_SENTINEL, PINNED_THIS_OID_LIMIT, TBL_FLAG_PRIM_TRAMP_STALE,
};
use crate::ir::{
    ApexTrace, IrId, IrOp, NumCmpOp, PrologueGuard, ValueType, APEX_DEOPT_BITS, PRIM_ID_JSON,
    PRIM_ID_NONE, PRIM_ID_SAFE_JSON,
};
use kodra_baseline::exec_mem::ExecMem;
use kodra_baseline::x64::{Assembler, Cc, Label, Reg};
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, JsObject, JsStr, ObjKind, UpvalueState, FLAG_ARGUMENTS,
    FLAG_FROZEN, FLAG_GC_FREE, FLAG_HAS_OWN_META, FLAG_IS_PROTO, INLINE_SLOTS,
};
use kodra_vm::value::{TAG_INT, TAG_OBJ, TAG_PRIM};
use kodra_vm::{
    JitFn, JitFn1, Value, Vm, INTERRUPT_TERMINATE_MASK, JIT_EXCEPTION_BITS,
};

// ============================================================================
// Compile-time ABI layout verification (never hardcode unverified offsets!)
// ============================================================================

const VM_OBJECTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, objects_ptr) as i32;
const VM_OBJECTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, objects_len) as i32;
const VM_GLOBAL_SLOTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, global_slots_ptr) as i32;
const VM_ARRAY_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, array_headers_ptr) as i32;
const VM_GLOBAL_SLOTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, global_slots_len) as i32;
const VM_OVERFLOW_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, overflow_headers_ptr) as i32;
const VM_PROTO_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;
const VM_JIT_CLOSURE_UV_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
const VM_UPVALUES_PTR_OFF: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
const VM_CLOSURE_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const VM_NURSERY_CUR_OFF: i32 = std::mem::offset_of!(Vm, nursery_cur) as i32;
const VM_NURSERY_END_OFF: i32 = std::mem::offset_of!(Vm, nursery_end) as i32;
const VM_INTERRUPT_WORD_PTR_OFF: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
const VM_GC_REQUESTED_OFF: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
const VM_JIT_DEPTH_OFF: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
const VM_STRINGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
const VM_HAS_SPARSE_ARRAYS_OFF: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
const VM_DIRTY_CARDS_PTR_OFF: i32 = std::mem::offset_of!(Vm, dirty_cards_ptr) as i32;
const VM_MAX_HEAP_BYTES_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, max_heap_bytes)) as i32;

const TBL_LEN_OFF: i32 = std::mem::offset_of!(ShapeDispatchTable, len) as i32;
const TBL_FLAGS_OFF: i32 = std::mem::offset_of!(ShapeDispatchTable, flags) as i32;
const TBL_FALLBACK_JIT_OFF: i32 = std::mem::offset_of!(ShapeDispatchTable, fallback_jit) as i32;
const TBL_ENTRIES_OFF: i32 = std::mem::offset_of!(ShapeDispatchTable, entries) as i32;

const _: () = assert!(VM_OBJECTS_PTR_OFF == 0);
const _: () = assert!(VM_OBJECTS_LEN_OFF == 8);
const _: () = assert!(VM_GLOBAL_SLOTS_PTR_OFF == 24);
const _: () = assert!(VM_ARRAY_HEADERS_PTR_OFF == 32);
const _: () = assert!(VM_GLOBAL_SLOTS_LEN_OFF == 40);
const _: () = assert!(VM_OVERFLOW_HEADERS_PTR_OFF == 48);
const _: () = assert!(VM_PROTO_EPOCH_OFF == 56);

const _: () = assert!(std::mem::size_of::<JsObject>() == 64);
const _: () = assert!(std::mem::offset_of!(JsObject, shape) == 0);
const _: () = assert!(std::mem::offset_of!(JsObject, kind) == 4);
const _: () = assert!(std::mem::offset_of!(JsObject, flags) == 5);
const _: () = assert!(std::mem::offset_of!(JsObject, slot_len) == 6);
const _: () = assert!(std::mem::offset_of!(JsObject, extra) == 8);
const _: () = assert!(std::mem::offset_of!(JsObject, overflow) == 12);
const _: () = assert!(std::mem::offset_of!(JsObject, inline_slots) == 16);
const _: () = assert!(INLINE_SLOTS == 6);
const _: () = assert!(ObjKind::Plain as u8 == 0);
const _: () = assert!(ObjKind::Array as u8 == 1);
const _: () = assert!(ObjKind::Closure as u8 == 2);

const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);
const _: () = assert!(std::mem::offset_of!(ArrayHeader, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(ArrayHeader, len) == 8);

const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);
const _: () = assert!(std::mem::offset_of!(ClosureHeader, chunk_idx) == 0);

const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);
const _: () = assert!(std::mem::size_of::<JsStr>() == 24);

const _: () = assert!(std::mem::size_of::<DispatchEntry>() == 16);
const _: () = assert!(std::mem::offset_of!(DispatchEntry, key_lo) == 0);
const _: () = assert!(std::mem::offset_of!(DispatchEntry, key_hi) == 4);
const _: () = assert!(std::mem::offset_of!(DispatchEntry, func) == 8);
const _: () = assert!(std::mem::size_of::<Option<ApexTraceFn>>() == 8);
const _: () = assert!(std::mem::size_of::<Option<JitFn>>() == 8);
const _: () = assert!(INTERRUPT_TERMINATE_MASK == 0x0F);

const TAG_INT_HI: i32 = 0xfff9;
const TAG_STR_HI: i32 = 0xfffb;
const TAG_OBJ_HI: i32 = 0xfffc;

/// Disallowed `JsObject.flags` for clean `Plain` / dense `Array` fast paths
/// (note `FLAG_ARGUMENTS == 1 << 6` is also `FLAG_IS_ITERATOR` on `ObjKind::Array`!).
const BAD_OBJ_FLAGS: u8 = FLAG_HAS_OWN_META | FLAG_ARGUMENTS | FLAG_GC_FREE;

/// 64-bit mask covering `JsObject.shape` (0..4), `kind` (4), and disallowed `flags` bits (5).
const PLAIN_SHAPE_MASK: u64 =
    0x0000_0000_FFFF_FFFFu64 | (0xFFu64 << 32) | ((BAD_OBJ_FLAGS as u64) << 40);

/// 16-bit mask covering `JsObject.kind` (low byte) + disallowed `flags` bits (high byte).
const KIND_BAD_FLAGS_MASK16: i32 = 0x00FF | ((BAD_OBJ_FLAGS as i32) << 8);

#[inline(always)]
const fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

#[inline(always)]
const fn inv_signed_cc(op: NumCmpOp) -> Cc {
    match op {
        NumCmpOp::Lt => Cc::Ge,
        NumCmpOp::Lte => Cc::G,
        NumCmpOp::Gt => Cc::Le,
        NumCmpOp::Gte => Cc::L,
        NumCmpOp::Eq => Cc::Ne,
        NumCmpOp::Neq => Cc::E,
    }
}

#[inline(always)]
const fn num_cmp_code(op: NumCmpOp) -> u32 {
    match op {
        NumCmpOp::Lt => 0,
        NumCmpOp::Lte => 1,
        NumCmpOp::Gt => 2,
        NumCmpOp::Gte => 3,
        NumCmpOp::Eq => 4,
        NumCmpOp::Neq => 5,
    }
}

#[inline(always)]
fn is_remat_op(op: &IrOp) -> bool {
    matches!(op, IrOp::LoadArg(_) | IrOp::LoadThis | IrOp::Const(_))
}

#[inline(always)]
fn is_value_op(op: &IrOp) -> bool {
    !matches!(
        op,
        IrOp::GuardPlainShape { .. }
            | IrOp::GuardDenseArray { .. }
            | IrOp::GuardType { .. }
            | IrOp::GuardEqBits { .. }
            | IrOp::GuardNumCmp { .. }
            | IrOp::GuardStrLenCmp { .. }
            | IrOp::GuardFiniteNumber { .. }
            | IrOp::GuardSafeNumber { .. }
            | IrOp::GuardRegExpTest { .. }
            | IrOp::StoreSlot { .. }
            | IrOp::Return(_)
    )
}

/// Compile a linear SSA [`ApexTrace`] directly into executable x86-64 machine code.
/// Returns `(entry_fn, code_size_bytes)`.
pub fn compile_trace(
    exec_mem: &mut ExecMem,
    _vm: &Vm,
    trace: &ApexTrace,
    resolve_table: &mut dyn FnMut(u32) -> *mut ShapeDispatchTable,
) -> Result<(ApexTraceFn, usize), String> {
    let n = trace.ops.len();

    // 1. Validate SSA references & compute required argc + scratch staging capacity.
    let mut required_argc: usize = trace.expected_argc as usize;
    for g in &trace.guards {
        match *g {
            PrologueGuard::ArgExactBits { arg_idx, .. }
            | PrologueGuard::ArgPlainShape { arg_idx, .. }
            | PrologueGuard::ArgDenseArray { arg_idx } => {
                required_argc = required_argc.max(arg_idx as usize + 1);
            }
            _ => {}
        }
    }

    let mut max_mat_slots: usize = 0;
    for (idx, op) in trace.ops.iter().enumerate() {
        let mut bad_ref: Option<u32> = None;
        ApexTrace::for_each_use(op, |u| {
            if (u.0 as usize) >= idx {
                bad_ref = Some(u.0);
            }
        });
        if let Some(u) = bad_ref {
            return Err(format!(
                "invalid SSA reference IrId({u}) used at instruction {idx}"
            ));
        }
        match op {
            IrOp::LoadArg(a) => {
                required_argc = required_argc.max(*a as usize + 1);
            }
            IrOp::MaterializeObj { slots, .. } => {
                max_mat_slots = max_mat_slots.max(slots.len());
            }
            IrOp::MaterializeArray { elems } => {
                max_mat_slots = max_mat_slots.max(elems.len());
            }
            IrOp::SelfCallOrSafeJsonPrim { extra_args, .. } => {
                max_mat_slots = max_mat_slots.max(1 + extra_args.len());
            }
            IrOp::DispatchN { args, .. } => {
                max_mat_slots = max_mat_slots.max(args.len());
            }
            IrOp::MapDenseArraySelf { extra_args, .. } => {
                max_mat_slots = max_mat_slots.max(extra_args.len());
            }
            _ => {}
        }
    }

    // 2. O(N) linear-scan stack slot compaction via `compute_last_uses()`.
    let last_uses = trace.compute_last_uses();
    let mut slot_of: Vec<Option<u32>> = vec![None; n];
    let mut expire_at: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut free_slots: Vec<u32> = Vec::new();
    let mut num_slots: u32 = 0;

    for i in 0..n {
        if !is_remat_op(&trace.ops[i]) && is_value_op(&trace.ops[i]) && last_uses[i] > i {
            let s = free_slots.pop().unwrap_or_else(|| {
                let id = num_slots;
                num_slots += 1;
                id
            });
            slot_of[i] = Some(s);
            expire_at[last_uses[i]].push(s);
        }
        for s in std::mem::take(&mut expire_at[i]) {
            free_slots.push(s);
        }
    }

    let scratch_bytes = (max_mat_slots.max(1) * 8) as i32;
    let vals_base = scratch_bytes;
    let raw_frame = (vals_base as usize) + (num_slots as usize) * 8;
    let frame_bytes = align_up(raw_frame, 16) as i32;

    // 3. Emit native x86-64 machine code in a single linear pass.
    let est_cap = (n * 48 + trace.guards.len() * 32 + 256).max(256);
    let mut tc = TraceCompiler {
        a: Assembler::with_capacity(est_cap),
        trace,
        slot_of,
        vals_base,
        frame_bytes,
        required_argc: required_argc as u32,
        ret_lbl: Label_placeholder(),
        deopt_lbl: Label_placeholder(),
        exc_lbl: Label_placeholder(),
        rax_holds: None,
    };
    tc.ret_lbl = tc.a.create_label();
    tc.deopt_lbl = tc.a.create_label();
    tc.exc_lbl = tc.a.create_label();

    tc.emit_prologue();
    tc.emit_body(resolve_table);
    tc.emit_epilogue();

    let code = tc.a.finish()?;
    let code_len = code.len();
    let entry_ptr = exec_mem.emit_code(&code)?;
    let func: ApexTraceFn = unsafe { std::mem::transmute::<*const u8, ApexTraceFn>(entry_ptr) };
    Ok((func, code_len))
}

#[allow(non_snake_case)]
fn Label_placeholder() -> Label {
    // Only used before immediately replacing with `a.create_label()`.
    let mut dummy = Assembler::with_capacity(0);
    dummy.create_label()
}

struct TraceCompiler<'a> {
    a: Assembler,
    trace: &'a ApexTrace,
    slot_of: Vec<Option<u32>>,
    vals_base: i32,
    frame_bytes: i32,
    required_argc: u32,
    ret_lbl: Label,
    deopt_lbl: Label,
    exc_lbl: Label,
    /// Tracks which SSA value is currently cached live in `RAX` across straight-line ops.
    rax_holds: Option<IrId>,
}

impl<'a> TraceCompiler<'a> {
    #[inline(always)]
    fn invalidate_rax(&mut self) {
        self.rax_holds = None;
    }

    #[inline(always)]
    fn reload_objects_ptr(&mut self) {
        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    }

    /// Load SSA value `id` into `dst`. Only writes `dst` (never clobbers any other register!).
    fn load_val(&mut self, dst: Reg, id: IrId) {
        let idx = id.0 as usize;
        match self.trace.ops[idx] {
            IrOp::LoadThis => {
                self.a.mov_rr(dst, Reg::R15);
            }
            IrOp::LoadArg(k) => {
                self.a.mov_rm64(dst, Reg::R14, (k as i32) * 8);
            }
            IrOp::Const(bits) => {
                self.a.mov_r_imm64(dst, bits);
            }
            _ => {
                if self.rax_holds == Some(id) {
                    if dst != Reg::Rax {
                        self.a.mov_rr(dst, Reg::Rax);
                    }
                    return;
                }
                let slot = self.slot_of[idx].expect("live SSA value must have a stack slot");
                self.a
                    .mov_rm64(dst, Reg::Rsp, self.vals_base + (slot as i32) * 8);
            }
        }
        if dst == Reg::Rax {
            self.rax_holds = Some(id);
        }
    }

    /// Load two SSA values `(a, b)` into `(r_a, r_b)` without clobbering `RAX` before reading it.
    fn load_pair(&mut self, r_a: Reg, a: IrId, r_b: Reg, b: IrId) {
        if r_a == Reg::Rax && self.rax_holds == Some(b) && a != b {
            self.load_val(r_b, b);
            self.load_val(r_a, a);
        } else {
            self.load_val(r_a, a);
            self.load_val(r_b, b);
        }
    }

    /// Persist `RAX` into `id`'s stack slot (if live beyond `id`) and cache `rax_holds = Some(id)`.
    fn store_result(&mut self, id: IrId) {
        if let Some(slot) = self.slot_of[id.0 as usize] {
            self.a
                .mov_mr64(Reg::Rsp, self.vals_base + (slot as i32) * 8, Reg::Rax);
        }
        self.rax_holds = Some(id);
    }

    /// Emit `val_reg` guard verifying clean `ObjKind::Plain` with exact `shape_id`.
    /// Clobbers `Rax, Rcx, Rdx` (and invalidates `rax_holds`).
    fn emit_guard_plain_shape(&mut self, val_reg: Reg, shape_id: u32) {
        self.invalidate_rax();
        self.a.mov_rr(Reg::Rcx, val_reg);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::Ne, self.deopt_lbl);

        self.a.mov32_rr(Reg::Rcx, val_reg); // oid (zero-extended 32->64)
        self.a.shl_ri(Reg::Rcx, 6); // oid * 64
        self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[oid]

        // Single 64-bit masked check of shape (0..4) | kind (4) | disallowed flags (5).
        self.a.mov_rm64(Reg::Rax, Reg::Rcx, 0);
        self.a.mov_r_imm64(Reg::Rdx, PLAIN_SHAPE_MASK);
        self.a.and_rr(Reg::Rax, Reg::Rdx);
        let expected = (shape_id as u64) | ((ObjKind::Plain as u64) << 32);
        self.a.mov_r_imm64(Reg::Rdx, expected);
        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
        self.a.jcc(Cc::Ne, self.deopt_lbl);
    }

    /// Emit `val_reg` guard verifying clean dense `ObjKind::Array` (`has_sparse_arrays == 0`).
    /// Clobbers `Rax, Rcx` (and invalidates `rax_holds`).
    fn emit_guard_dense_array(&mut self, val_reg: Reg) {
        self.invalidate_rax();
        self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
        self.a.jcc(Cc::Ne, self.deopt_lbl);

        self.a.mov_rr(Reg::Rcx, val_reg);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::Ne, self.deopt_lbl);

        self.a.mov32_rr(Reg::Rcx, val_reg); // oid
        self.a.shl_ri(Reg::Rcx, 6);
        self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[oid]

        self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4); // kind | (flags << 8)
        self.a.and32_ri(Reg::Rax, KIND_BAD_FLAGS_MASK16);
        self.a.cmp32_ri(Reg::Rax, ObjKind::Array as i32);
        self.a.jcc(Cc::Ne, self.deopt_lbl);
    }

    /// Load own slot `slot` from `&objects[oid]` already in `obj_ptr_reg` (`!= Rax`) into `Rax`.
    /// Clobbers `Rax, Rdx, R8` (and invalidates `rax_holds`).
    fn emit_load_slot_from_obj_ptr(&mut self, obj_ptr_reg: Reg, slot: u16) {
        self.invalidate_rax();
        if (slot as usize) < INLINE_SLOTS {
            self.a
                .mov_rm64(Reg::Rax, obj_ptr_reg, (16 + (slot as usize) * 8) as i32);
        } else {
            let ov_idx = (slot as usize) - INLINE_SLOTS;
            self.a.mov_rm32(Reg::Rdx, obj_ptr_reg, 12); // obj.overflow
            self.a.cmp32_ri(Reg::Rdx, -1); // NO_OVERFLOW
            self.a.jcc(Cc::E, self.deopt_lbl);
            self.a.shl_ri(Reg::Rdx, 4); // * 16 (ArrayHeader)
            self.a
                .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
            self.a.add_rr(Reg::Rdx, Reg::R8); // &overflow_headers[ov_id]
            self.a.mov_r_imm32(Reg::R8, ov_idx as u32);
            self.a.cmp_rm64(Reg::R8, Reg::Rdx, 8); // ov_idx < hdr.len
            self.a.jcc(Cc::Ae, self.deopt_lbl);
            self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0); // hdr.ptr
            self.a.mov_rm64(Reg::Rax, Reg::Rdx, (ov_idx * 8) as i32);
        }
    }

    /// Compute UTF-16 length of `TAG_STR` already in `Reg::Rsi` into `Reg::Rax` (zero-extended
    /// non-negative `i32`). Uses fast inline ASCII path + cold `apex_str_len` fallback.
    /// Must be invoked in the HOT section (`!in_cold`).
    fn emit_str_len_from_rsi_into_rax(&mut self) {
        let str_heap = self.a.create_label();
        let slow_len = self.a.create_label();
        let have_len = self.a.create_label();

        self.invalidate_rax();
        self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // sid (zero-ext u64)
        self.a.lea_sib(Reg::Rdx, Reg::Rdx, Reg::Rdx, 2, 0); // sid * 3
        self.a.shl_ri(Reg::Rdx, 3); // sid * 24
        self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_STRINGS_PTR_OFF);
        self.a.add_rr(Reg::Rdx, Reg::R8); // &strings[sid]

        self.a.movzx_rm8(Reg::Rcx, Reg::Rdx, 23); // tag
        self.a.cmp32_ri(Reg::Rcx, 0xFD); // 0xFD arena, 0xFE slice, or 0xFF heap
        self.a.jcc(Cc::Ae, str_heap);
        self.a.cmp32_ri(Reg::Rcx, 0x97);
        self.a.jcc(Cc::A, slow_len);

        // Inline 0..=24B SWAR pure-ASCII check (byte 23 masked out).
        self.a.mov_rm64(Reg::R8, Reg::Rdx, 0);
        self.a.mov_rm64(Reg::R9, Reg::Rdx, 8);
        self.a.or_rr(Reg::R8, Reg::R9);
        self.a.mov_rm64(Reg::R9, Reg::Rdx, 16);
        self.a.mov_r_imm64(Reg::R10, 0x00FF_FFFF_FFFF_FFFF);
        self.a.and_rr(Reg::R9, Reg::R10);
        self.a.or_rr(Reg::R8, Reg::R9);
        self.a.mov_r_imm64(Reg::R10, 0x8080_8080_8080_8080);
        self.a.test_rr(Reg::R8, Reg::R10);
        self.a.jcc(Cc::Ne, slow_len);

        // Pure ASCII inline: tag < 0x80 => 24, else tag & 0x7F.
        self.a.mov_r_imm32(Reg::R8, 24);
        self.a.mov32_rr(Reg::Rax, Reg::Rcx);
        self.a.and32_ri(Reg::Rax, 0x7F);
        self.a.cmp32_ri(Reg::Rcx, 0x80);
        self.a.cmovcc(Cc::B, Reg::Rax, Reg::R8);
        self.a.jmp(have_len);

        self.a.bind_label(str_heap);
        self.a.cmp_m8_i(Reg::Rdx, 16, 1); // ascii_flag == 1
        self.a.jcc(Cc::Ne, slow_len);
        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 8); // byte_len == UTF-16 len
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::S, slow_len);

        self.a.bind_label(have_len);

        self.a.enter_cold();
        self.invalidate_rax();
        self.a.bind_label(slow_len);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        // RSI already holds str_bits!
        self.a.call_abs(apex_str_len as *const () as usize);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::S, self.deopt_lbl);
        self.a.mov32_rr(Reg::Rax, Reg::Rax); // zero-extend i32 -> u64
        self.a.jmp(have_len);
        self.a.leave_cold();
        self.invalidate_rax();
    }

    fn emit_prologue(&mut self) {
        // Save 5 callee-saved regs: entry Rsp % 16 == 8 -> after 5 pushes (40B), Rsp % 16 == 0!
        self.a.push(Reg::Rbx);
        self.a.push(Reg::R12);
        self.a.push(Reg::R13);
        self.a.push(Reg::R14);
        self.a.push(Reg::R15);
        self.a.sub_ri(Reg::Rsp, self.frame_bytes);

        // Pin arguments into callee-saved regs BEFORE prologue guards:
        // rdi=vm, rsi=table_ptr, rdx=this_bits, rcx=args_ptr, r8d=argc.
        if self.required_argc > 0 {
            self.a.cmp32_ri(Reg::R8, self.required_argc as i32);
            self.a.jcc(Cc::B, self.deopt_lbl);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::E, self.deopt_lbl);
        }

        self.a.mov_rr(Reg::Rbx, Reg::Rdi); // Rbx = vm_ptr
        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF); // R12 = vm.objects_ptr
        self.a.mov_rr(Reg::R13, Reg::Rsi); // R13 = table_ptr
        self.a.mov_rr(Reg::R14, Reg::Rcx); // R14 = args_ptr
        self.a.mov_rr(Reg::R15, Reg::Rdx); // R15 = this_bits

        // Check vm.gc_requested == 0.
        self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
        self.a.jcc(Cc::Ne, self.deopt_lbl);

        // Sandbox interrupt / timeout / fuel check (Convex C15 critical!):
        // Unrestricted hot path: 1 load + 1 cmp + 1 predicted-not-taken branch (zero overhead).
        // When `INTERRUPT_TERMINATE_MASK` is already set -> `deopt_lbl` (`APEX_DEOPT_BITS`).
        // When only `INTERRUPT_BUDGET_WATCH` is active, poll `jit_check_interrupt(vm, 1)`
        // out-of-line so Convex stays in native Apex traces with zero spurious deopts while
        // recursive traces still terminate on timeout/fuel in < 10 ms!
        let cold_int = self.a.create_label();
        let int_ok = self.a.create_label();
        self.a
            .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        self.a.cmp_m32_i(Reg::Rax, 0, 0);
        self.a.jcc(Cc::Ne, cold_int);
        self.a.bind_label(int_ok);

        self.a.enter_cold();
        self.a.bind_label(cold_int);
        self.a.mov_rm32(Reg::Rax, Reg::Rax, 0);
        self.a.test32_ri(Reg::Rax, INTERRUPT_TERMINATE_MASK as i32);
        self.a.jcc(Cc::Ne, self.deopt_lbl);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, 1);
        self.a
            .call_abs(kodra_vm::jit_helpers::jit_check_interrupt as *const () as usize);
        self.reload_objects_ptr();
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, self.exc_lbl);
        self.a.jmp(int_ok);
        self.a.leave_cold();

        // Emit all PrologueGuards.
        for guard in &self.trace.guards {
            self.emit_prologue_guard(guard);
        }
        self.invalidate_rax();
    }

    fn emit_prologue_guard(&mut self, guard: &PrologueGuard) {
        self.invalidate_rax();
        match *guard {
            PrologueGuard::ProtoEpoch(expected) => {
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                if expected <= i32::MAX as u64 {
                    self.a.cmp_ri(Reg::Rax, expected as i32);
                } else {
                    self.a.mov_r_imm64(Reg::Rcx, expected);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                }
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            PrologueGuard::GlobalEq {
                atom_id,
                expected_bits,
            } => {
                self.a.mov_r_imm32(Reg::Rcx, atom_id);
                self.a
                    .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                self.a.jcc(Cc::Ae, self.deopt_lbl);
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
                self.a.mov_r_imm64(Reg::Rcx, expected_bits);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            PrologueGuard::UpvalueEq {
                uv_idx,
                expected_bits,
            } => {
                self.a
                    .mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, self.deopt_lbl);
                self.a.mov_rm32(Reg::Rax, Reg::Rcx, (uv_idx as i32) * 4);
                self.a.shl_ri(Reg::Rax, 4); // * 16 (size_of::<UpvalueState>())
                self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::Rdx);
                // UpvalueState is `#[repr(C, u8)]`: byte 0 == 1 iff `Closed(Value)`, payload @ +8.
                self.a.cmp_m8_i(Reg::Rax, 0, 1);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
                self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                self.a.mov_r_imm64(Reg::Rdx, expected_bits);
                self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            PrologueGuard::ThisExactBits(expected_bits) => {
                self.a.mov_r_imm64(Reg::Rcx, expected_bits);
                self.a.cmp_rr(Reg::R15, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            PrologueGuard::ArgExactBits {
                arg_idx,
                expected_bits,
            } => {
                self.a.mov_rm64(Reg::Rax, Reg::R14, (arg_idx as i32) * 8);
                self.a.mov_r_imm64(Reg::Rcx, expected_bits);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            PrologueGuard::ArgPlainShape { arg_idx, shape_id } => {
                self.a.mov_rm64(Reg::R8, Reg::R14, (arg_idx as i32) * 8);
                self.emit_guard_plain_shape(Reg::R8, shape_id);
            }
            PrologueGuard::ArgDenseArray { arg_idx } => {
                self.a.mov_rm64(Reg::R8, Reg::R14, (arg_idx as i32) * 8);
                self.emit_guard_dense_array(Reg::R8);
            }
            PrologueGuard::ObjSlotEq {
                obj_oid,
                shape_id,
                slot,
                expected_bits,
            } => {
                self.a.mov_r_imm32(Reg::Rcx, obj_oid);
                self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_OBJECTS_LEN_OFF);
                self.a.jcc(Cc::Ae, self.deopt_lbl);
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[obj_oid]

                // Verify live object with exact `shape_id` (allows Plain, NativeFn like `Object`,
                // and `FLAG_HAS_OWN_META` non-enumerable built-in properties like `Object.entries`;
                // specializer already verified `!shapes.get(shape_id).has_own_accessor`).
                self.a.cmp_m32_i(Reg::Rcx, 0, shape_id as i32);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
                self.a.test_m8_i(Reg::Rcx, 5, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, self.deopt_lbl);

                // Load inline or overflow slot into RAX and compare expected_bits.
                self.emit_load_slot_from_obj_ptr(Reg::Rcx, slot);
                self.a.mov_r_imm64(Reg::Rcx, expected_bits);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
        }
    }

    fn emit_body(&mut self, resolve_table: &mut dyn FnMut(u32) -> *mut ShapeDispatchTable) {
        let total_ops = self.trace.ops.len();
        let mut terminated = false;

        for (idx, op) in self.trace.ops.iter().enumerate() {
            let id = IrId(idx as u32);
            match op {
                IrOp::LoadArg(_) | IrOp::LoadThis | IrOp::Const(_) => {
                    // Zero-cost rematerialized on use.
                }
                IrOp::GuardPlainShape { val, shape_id } => {
                    self.load_val(Reg::R8, *val);
                    self.emit_guard_plain_shape(Reg::R8, *shape_id);
                }
                IrOp::GuardDenseArray { val } => {
                    self.load_val(Reg::R8, *val);
                    self.emit_guard_dense_array(Reg::R8);
                }
                IrOp::GuardType { val, ty } => {
                    self.emit_guard_type(*val, *ty);
                }
                IrOp::GuardEqBits {
                    val,
                    expected_bits,
                    negate,
                } => {
                    self.load_val(Reg::Rax, *val);
                    self.a.mov_r_imm64(Reg::Rcx, *expected_bits);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a
                        .jcc(if *negate { Cc::E } else { Cc::Ne }, self.deopt_lbl);
                }
                IrOp::GuardNumCmp { lhs, rhs, op } => {
                    self.emit_guard_num_cmp(*lhs, *rhs, *op);
                }
                IrOp::GuardStrLenCmp { val, op, bound } => {
                    self.load_val(Reg::Rsi, *val);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, self.deopt_lbl);

                    self.emit_str_len_from_rsi_into_rax();
                    self.a.cmp32_ri(Reg::Rax, *bound);
                    self.a.jcc(inv_signed_cc(*op), self.deopt_lbl);
                }
                IrOp::GuardFiniteNumber { val } => {
                    let pass = self.a.create_label();
                    self.load_val(Reg::Rax, *val);
                    // Non-number (>= TAG_PRIM) -> deopt.
                    self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ae, self.deopt_lbl);
                    // Inline i32 (>= TAG_INT) -> always finite!
                    self.a.mov_r_imm64(Reg::Rcx, TAG_INT);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ae, pass);
                    // IEEE-754 f64: NaN / ±Inf iff exponent bits (0x7ff0_...) are all 1.
                    self.a.mov_r_imm64(Reg::Rcx, 0x7ff0_0000_0000_0000);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.and_rr(Reg::Rdx, Reg::Rcx);
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.bind_label(pass);
                }
                IrOp::GuardSafeNumber { val } => {
                    let pass = self.a.create_label();
                    self.load_val(Reg::Rax, *val);
                    // Non-number (>= TAG_PRIM) -> deopt.
                    self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ae, self.deopt_lbl);
                    // Inline i32 (>= TAG_INT) -> always finite and never -0.0!
                    self.a.mov_r_imm64(Reg::Rcx, TAG_INT);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ae, pass);
                    // Reject -0.0 and NaN / ±Inf.
                    self.a.mov_r_imm64(Reg::Rcx, (-0.0f64).to_bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, 0x7ff0_0000_0000_0000);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.and_rr(Reg::Rdx, Reg::Rcx);
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.bind_label(pass);
                }
                IrOp::GuardRegExpTest {
                    re_oid,
                    val,
                    expect_match,
                } => {
                    self.load_val(Reg::Rdx, *val); // arg3 = str_bits
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1 = vm
                    self.a
                        .mov_r_imm64(Reg::Rsi, Value::from_obj_id(*re_oid).bits()); // arg2 = re_bits
                    self.a.call_abs(
                        kodra_vm::jit_fastpaths::jit_regexp_test_fast as *const () as usize,
                    );
                    let expected = if *expect_match {
                        Value::TRUE.bits()
                    } else {
                        Value::FALSE.bits()
                    };
                    self.a.mov_r_imm64(Reg::Rcx, expected);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, self.deopt_lbl);
                }
                IrOp::LoadSlot { obj, slot } => {
                    self.load_val(Reg::Rcx, *obj);
                    self.a.mov32_rr(Reg::Rcx, Reg::Rcx); // oid (zero-ext u64)
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[oid]
                    self.emit_load_slot_from_obj_ptr(Reg::Rcx, *slot);
                    self.store_result(id);
                }
                IrOp::LoadDenseElem { arr, idx: elem_idx } => {
                    self.load_val(Reg::Rcx, *arr);
                    self.invalidate_rax();
                    self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                    self.a.jcc(Cc::Ne, self.deopt_lbl);

                    self.a.mov32_rr(Reg::Rcx, Reg::Rcx); // oid
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[oid]
                    self.a.mov_rm32(Reg::Rdx, Reg::Rcx, 8); // obj.extra = arr_id
                    self.a.shl_ri(Reg::Rdx, 4); // * 16 (ArrayHeader)
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rdx, Reg::R8); // &array_headers[arr_id]

                    self.a.mov_r_imm32(Reg::R8, *elem_idx);
                    self.a.cmp_rm64(Reg::R8, Reg::Rdx, 8); // idx < hdr.len
                    self.a.jcc(Cc::Ae, self.deopt_lbl);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0); // hdr.ptr
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::R8, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.store_result(id);
                }
                IrOp::GetLength { val } => {
                    self.emit_get_length(id, *val);
                }
                IrOp::AddNum { lhs, rhs } => {
                    self.emit_num_binop(id, *lhs, *rhs, 0);
                }
                IrOp::SubNum { lhs, rhs } => {
                    self.emit_num_binop(id, *lhs, *rhs, 1);
                }
                IrOp::MulNum { lhs, rhs } => {
                    self.emit_num_binop(id, *lhs, *rhs, 2);
                }
                IrOp::SelfCallOrPrimIdentity { val } => {
                    let slow_call = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_val(Reg::Rax, *val);
                    // Inline JsonPrim bypass (null | bool | int | f64 | string -> return unchanged!).
                    self.a.mov_r_imm64(Reg::Rdx, TAG_OBJ);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::Ae, slow_call);
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);
                    self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);

                    self.a.bind_label(done);
                    self.store_result(id);

                    self.a.enter_cold();
                    self.invalidate_rax();
                    self.a.bind_label(slow_call);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R13);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.call_abs(apex_dispatch_1 as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    // At `done`, RAX holds `id` on both hot & cold paths; `store_result(id)` sets it.
                    self.rax_holds = Some(id);
                }
                IrOp::SelfCallOrSafeJsonPrim { val, extra_args } => {
                    let slow_call = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_val(Reg::Rax, *val);
                    // 1. val < TAG_OBJ && val != UNDEFINED && val != EMPTY
                    self.a.mov_r_imm64(Reg::Rdx, TAG_OBJ);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::Ae, slow_call);
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);
                    self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);
                    // 2. val >= TAG_INT (inline i32, null, bool, string) -> safe!
                    self.a.mov_r_imm64(Reg::Rdx, TAG_INT);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::Ae, done);
                    // 3. Raw IEEE-754 f64: reject -0.0 and NaN / ±Inf.
                    self.a.mov_r_imm64(Reg::Rdx, (-0.0f64).to_bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);
                    self.a.mov_r_imm64(Reg::Rdx, 0x7ff0_0000_0000_0000);
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.and_rr(Reg::Rcx, Reg::Rdx);
                    self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                    self.a.jcc(Cc::E, slow_call);

                    self.a.bind_label(done);
                    self.store_result(id);

                    self.a.enter_cold();
                    self.invalidate_rax();
                    self.a.bind_label(slow_call);
                    // Stage [val, extra_args...] into scratch stack [Rsp + 0..].
                    self.a.mov_mr64(Reg::Rsp, 0, Reg::Rax);
                    for (i, &ea) in extra_args.iter().enumerate() {
                        self.load_val(Reg::Rax, ea);
                        self.a.mov_mr64(Reg::Rsp, ((i + 1) * 8) as i32, Reg::Rax);
                    }
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R13);
                    self.a.mov_rr(Reg::Rdx, Reg::R15);
                    self.a.mov_rr(Reg::Rcx, Reg::Rsp);
                    self.a.mov_r_imm32(Reg::R8, (1 + extra_args.len()) as u32);
                    self.a.call_abs(apex_dispatch_n as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    self.rax_holds = Some(id);
                }
                IrOp::Dispatch1 { target_chunk, arg0 } => {
                    self.load_val(Reg::Rdx, *arg0);
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if *target_chunk == self.trace.chunk_idx {
                        self.a.mov_rr(Reg::Rsi, Reg::R13);
                    } else {
                        let tbl_ptr = resolve_table(*target_chunk);
                        self.a.mov_r_imm64(Reg::Rsi, tbl_ptr as u64);
                    }
                    self.a.call_abs(apex_dispatch_1 as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.store_result(id);
                }
                IrOp::Dispatch2 {
                    target_chunk,
                    arg0,
                    arg1,
                } => {
                    self.load_pair(Reg::Rdx, *arg0, Reg::Rcx, *arg1);
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if *target_chunk == self.trace.chunk_idx {
                        self.a.mov_rr(Reg::Rsi, Reg::R13);
                    } else {
                        let tbl_ptr = resolve_table(*target_chunk);
                        self.a.mov_r_imm64(Reg::Rsi, tbl_ptr as u64);
                    }
                    self.a.call_abs(apex_dispatch_2 as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.store_result(id);
                }
                IrOp::DispatchN {
                    target_chunk,
                    this_val,
                    args,
                } => {
                    for (i, &a) in args.iter().enumerate() {
                        self.load_val(Reg::Rax, a);
                        self.a.mov_mr64(Reg::Rsp, (i * 8) as i32, Reg::Rax);
                    }
                    self.load_val(Reg::Rdx, *this_val);
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if *target_chunk == self.trace.chunk_idx {
                        self.a.mov_rr(Reg::Rsi, Reg::R13);
                    } else {
                        let tbl_ptr = resolve_table(*target_chunk);
                        self.a.mov_r_imm64(Reg::Rsi, tbl_ptr as u64);
                    }
                    self.a.mov_rr(Reg::Rcx, Reg::Rsp);
                    self.a.mov_r_imm32(Reg::R8, args.len() as u32);
                    self.a.call_abs(apex_dispatch_n as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.store_result(id);
                }
                IrOp::MapDenseArraySelf {
                    arr,
                    prim_mode,
                    extra_args,
                } => {
                    for (i, &ea) in extra_args.iter().enumerate() {
                        self.load_val(Reg::Rax, ea);
                        self.a.mov_mr64(Reg::Rsp, (i * 8) as i32, Reg::Rax);
                    }
                    self.load_val(Reg::Rcx, *arr);
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R13);
                    self.a.mov_rr(Reg::Rdx, Reg::R15);
                    self.a.mov_rr(Reg::R8, Reg::Rsp);
                    let packed = (*prim_mode as u32) | ((extra_args.len() as u32) << 8);
                    self.a.mov_r_imm32(Reg::R9, packed);
                    self.a
                        .call_abs(apex_map_dense_array_self_n as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.exc_lbl);
                    self.store_result(id);
                }
                IrOp::MaterializeObj { shape_id, slots } => {
                    self.emit_materialize_obj(id, *shape_id, slots);
                }
                IrOp::MaterializeArray { elems } => {
                    for (i, &e) in elems.iter().enumerate() {
                        self.load_val(Reg::Rax, e);
                        self.a.mov_mr64(Reg::Rsp, (i * 8) as i32, Reg::Rax);
                    }
                    self.invalidate_rax();
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rsp);
                    self.a.mov_r_imm32(Reg::Rdx, elems.len() as u32);
                    self.a
                        .call_abs(apex_materialize_array as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.store_result(id);
                }
                IrOp::AllocEmptyArray => {
                    let slow_arr = self.a.create_label();
                    let done = self.a.create_label();

                    self.invalidate_rax();
                    self.a.cmp_m64_i(Reg::Rbx, VM_MAX_HEAP_BYTES_OFF, 0);
                    self.a.jcc(Cc::Ne, slow_arr);

                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, 0);
                    self.a.mov_r_imm32(Reg::Rdx, 0);
                    self.a.call_abs(
                        kodra_vm::jit_fastpaths::jit_new_array_fast as *const () as usize,
                    );
                    self.reload_objects_ptr();

                    self.a.bind_label(done);
                    self.store_result(id);

                    self.a.enter_cold();
                    self.invalidate_rax();
                    self.a.bind_label(slow_arr);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, 0);
                    self.a.mov_r_imm32(Reg::Rdx, 0);
                    self.a
                        .call_abs(apex_materialize_array as *const () as usize);
                    self.reload_objects_ptr();
                    self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, self.deopt_lbl);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    self.rax_holds = Some(id);
                }
                IrOp::StoreSlot {
                    obj_reg,
                    slot_idx,
                    val_reg,
                    is_overflow,
                } => {
                    // Load obj bits into Rcx and value bits into R9 safely without clobbering RAX.
                    self.load_pair(Reg::Rcx, *obj_reg, Reg::R9, *val_reg);
                    self.invalidate_rax();
                    self.a.mov32_rr(Reg::R8, Reg::Rcx); // R8 = oid (zero-extended 32->64)
                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.add_rr(Reg::Rcx, Reg::R12); // Rcx = &objects[oid]

                    // Soundness: `Object.freeze` sets `FLAG_FROZEN` without transitioning shape, and
                    // prototype mutations (`FLAG_IS_PROTO`) MUST bump `vm.proto_epoch` so child ICs
                    // invalidate; deopt BEFORE writing on either flag!
                    self.a.test_m8_i(Reg::Rcx, 5, FLAG_FROZEN | FLAG_IS_PROTO);
                    self.a.jcc(Cc::Ne, self.deopt_lbl);

                    if !*is_overflow && (*slot_idx as usize) < INLINE_SLOTS {
                        self.a.mov_mr64(
                            Reg::Rcx,
                            (16 + (*slot_idx as usize) * 8) as i32,
                            Reg::R9,
                        );
                    } else {
                        let ov_idx = (*slot_idx as usize)
                            .checked_sub(INLINE_SLOTS)
                            .expect("overflow StoreSlot requires slot_idx >= INLINE_SLOTS");
                        self.a.mov_rm32(Reg::Rdx, Reg::Rcx, 12); // obj.overflow
                        self.a.cmp32_ri(Reg::Rdx, -1); // NO_OVERFLOW
                        self.a.jcc(Cc::E, self.deopt_lbl);
                        self.a.shl_ri(Reg::Rdx, 4); // * 16 (ArrayHeader)
                        self.a
                            .mov_rm64(Reg::Rax, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rdx, Reg::Rax); // &overflow_headers[ov_id]
                        self.a.mov_r_imm32(Reg::Rax, ov_idx as u32);
                        self.a.cmp_rm64(Reg::Rax, Reg::Rdx, 8); // ov_idx < hdr.len
                        self.a.jcc(Cc::Ae, self.deopt_lbl);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0); // hdr.ptr
                        self.a.mov_mr64(Reg::Rdx, (ov_idx * 8) as i32, Reg::R9);
                    }

                    // Branchless L1 generational GC write barrier:
                    // `dirty_cards_ptr[(oid >> 9) & 8191] = 1`
                    self.a.shr_ri(Reg::R8, 9);
                    self.a.and32_ri(Reg::R8, 8191);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF);
                    self.a.mov_r_imm32(Reg::Rax, 1);
                    self.a.mov_mr8_sib(Reg::Rdx, Reg::R8, 1, 0, Reg::Rax);
                }
                IrOp::Return(val) => {
                    self.load_val(Reg::Rax, *val);
                    if idx + 1 < total_ops {
                        self.a.jmp(self.ret_lbl);
                    }
                    terminated = true;
                }
            }
        }

        if !terminated {
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        }
    }

    fn emit_guard_type(&mut self, val: IrId, ty: ValueType) {
        match ty {
            ValueType::Unknown => {}
            ValueType::Null => {
                self.load_val(Reg::Rax, val);
                self.a.mov_r_imm64(Reg::Rcx, Value::NULL.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::Undefined => {
                self.load_val(Reg::Rax, val);
                self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::Bool => {
                self.load_val(Reg::Rcx, val);
                self.a.and_ri(Reg::Rcx, -2); // val & !1u64
                self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::Int => {
                self.load_val(Reg::Rcx, val);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::Number => {
                self.load_val(Reg::Rax, val);
                self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ae, self.deopt_lbl);
            }
            ValueType::Str => {
                self.load_val(Reg::Rcx, val);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::JsonPrim => {
                self.load_val(Reg::Rax, val);
                self.a.mov_r_imm64(Reg::Rcx, TAG_OBJ);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ae, self.deopt_lbl);
                self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::E, self.deopt_lbl);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::E, self.deopt_lbl);
            }
            ValueType::PlainObj(shape_id) => {
                self.load_val(Reg::R8, val);
                self.emit_guard_plain_shape(Reg::R8, shape_id);
            }
            ValueType::Array => {
                self.load_val(Reg::R8, val);
                self.emit_guard_dense_array(Reg::R8);
            }
            ValueType::AnyObj => {
                self.load_val(Reg::Rcx, val);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
            ValueType::Closure(chunk) => {
                self.load_val(Reg::Rcx, val);
                self.invalidate_rax();
                self.a.mov_rr(Reg::Rdx, Reg::Rcx);
                self.a.shr_ri(Reg::Rdx, 48);
                self.a.cmp32_ri(Reg::Rdx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, self.deopt_lbl);

                self.a.mov32_rr(Reg::Rcx, Reg::Rcx); // oid
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[oid]
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, self.deopt_lbl);

                self.a.mov_rm32(Reg::Rdx, Reg::Rcx, 8); // obj.extra = closure_id
                self.a.shl_ri(Reg::Rdx, 4); // * 16 (ClosureHeader)
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::Rdx, Reg::Rax);
                self.a.cmp_m32_i(Reg::Rdx, 0, chunk as i32);
                self.a.jcc(Cc::Ne, self.deopt_lbl);
            }
        }
    }

    fn emit_guard_num_cmp(&mut self, lhs: IrId, rhs: IrId, op: NumCmpOp) {
        let slow = self.a.create_label();
        let done = self.a.create_label();

        self.load_pair(Reg::Rax, lhs, Reg::Rdx, rhs);
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ne, slow);

        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ne, slow);

        self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
        self.a.jcc(inv_signed_cc(op), self.deopt_lbl);
        self.a.bind_label(done);
        // `done` is a join with cold `slow` (where RAX was clobbered by helper return).
        self.invalidate_rax();

        self.a.enter_cold();
        self.a.bind_label(slow);
        self.a.mov_rr(Reg::Rdi, Reg::Rax);
        self.a.mov_rr(Reg::Rsi, Reg::Rdx);
        self.a.mov_r_imm32(Reg::Rdx, num_cmp_code(op));
        self.a.call_abs(apex_num_cmp_f64 as *const () as usize);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, self.deopt_lbl);
        self.a.jmp(done);
        self.a.leave_cold();
    }

    fn emit_get_length(&mut self, dst_id: IrId, val: IrId) {
        let try_str = self.a.create_label();
        let done = self.a.create_label();

        self.load_val(Reg::Rsi, val);
        self.invalidate_rax();
        self.a.mov_rr(Reg::Rcx, Reg::Rsi);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::Ne, try_str);

        // Dense JS Array length fast path.
        self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
        self.a.jcc(Cc::Ne, self.deopt_lbl);
        self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
        self.a.shl_ri(Reg::Rdx, 6);
        self.a.add_rr(Reg::Rdx, Reg::R12);
        self.a.movzx_rm16(Reg::Rax, Reg::Rdx, 4);
        self.a.and32_ri(Reg::Rax, KIND_BAD_FLAGS_MASK16);
        self.a.cmp32_ri(Reg::Rax, ObjKind::Array as i32);
        self.a.jcc(Cc::Ne, self.deopt_lbl);

        self.a.mov_rm32(Reg::R8, Reg::Rdx, 8); // arr_id
        self.a.shl_ri(Reg::R8, 4);
        self.a
            .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
        self.a.add_rr(Reg::R8, Reg::R9);
        self.a.mov_rm64(Reg::Rcx, Reg::R8, 8); // hdr.len
        self.a.cmp_ri(Reg::Rcx, i32::MAX);
        self.a.jcc(Cc::A, self.deopt_lbl);
        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
        self.a.or_rr(Reg::Rax, Reg::Rcx);
        self.a.jmp(done);

        // String length fast path (inline ASCII + cold UTF-16 helper).
        self.a.bind_label(try_str);
        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
        self.a.jcc(Cc::Ne, self.deopt_lbl);
        self.emit_str_len_from_rsi_into_rax();
        self.a.mov_r_imm64(Reg::Rcx, TAG_INT);
        self.a.or_rr(Reg::Rax, Reg::Rcx);

        self.a.bind_label(done);
        self.store_result(dst_id);
    }

    fn emit_num_binop(&mut self, dst_id: IrId, lhs: IrId, rhs: IrId, op_code: u32) {
        let slow = self.a.create_label();
        let done = self.a.create_label();

        self.load_pair(Reg::Rax, lhs, Reg::Rdx, rhs);
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ne, slow);

        self.a.mov_rr(Reg::Rcx, Reg::Rdx);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ne, slow);

        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        match op_code {
            0 => {
                self.a.add32_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::O, slow);
            }
            1 => {
                self.a.sub32_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::O, slow);
            }
            2 => {
                self.a.imul32_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::O, slow);
                // Preserve -0.0 when 0 * negative or negative * 0!
                let non_zero = self.a.create_label();
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, non_zero);
                self.a.mov32_rr(Reg::R8, Reg::Rax);
                self.a.or32_rr(Reg::R8, Reg::Rdx);
                self.a.test32_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::S, slow);
                self.a.bind_label(non_zero);
            }
            _ => unreachable!(),
        }
        // 32-bit ALU op already zero-extended `rcx`; OR directly with `TAG_INT`.
        self.a.mov_r_imm64(Reg::Rax, TAG_INT);
        self.a.or_rr(Reg::Rax, Reg::Rcx);

        self.a.bind_label(done);
        self.store_result(dst_id);

        self.a.enter_cold();
        self.invalidate_rax();
        self.a.bind_label(slow);
        self.a.mov_rr(Reg::Rdi, Reg::Rax);
        self.a.mov_rr(Reg::Rsi, Reg::Rdx);
        self.a.mov_r_imm32(Reg::Rdx, op_code);
        self.a.call_abs(apex_num_binop_f64 as *const () as usize);
        self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
        self.a.jcc(Cc::E, self.deopt_lbl);
        self.a.jmp(done);
        self.a.leave_cold();
        self.rax_holds = Some(dst_id);
    }

    fn emit_materialize_obj(&mut self, dst_id: IrId, shape_id: u32, slots: &[IrId]) {
        let n = slots.len();
        if n <= INLINE_SLOTS {
            // ULTRA-FAST ZERO-FFI 4-INSTRUCTION BUMP-POINTER NURSERY ALLOCATION (<= 6 slots)!
            let retry_alloc = self.a.create_label();
            let refill_slab = self.a.create_label();
            let slow_mat = self.a.create_label();
            let done = self.a.create_label();

            // Guard: max_heap_bytes == 0 (unrestricted fast nursery)
            self.a.cmp_m64_i(Reg::Rbx, VM_MAX_HEAP_BYTES_OFF, 0);
            self.a.jcc(Cc::Ne, slow_mat);

            self.invalidate_rax();
            self.a.bind_label(retry_alloc);
            self.a.mov_rm32(Reg::R8, Reg::Rbx, VM_NURSERY_CUR_OFF);
            self.a.cmp_rm32(Reg::R8, Reg::Rbx, VM_NURSERY_END_OFF);
            self.a.jcc(Cc::Ae, refill_slab);
            self.a.lea(Reg::Rdx, Reg::R8, 1);
            self.a.mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF, Reg::Rdx);

            // R9 = objects_ptr + oid * 64
            self.a.mov_rr(Reg::R9, Reg::R8);
            self.a.shl_ri(Reg::R9, 6);
            self.a.add_rr(Reg::R9, Reg::R12);

            // Header 0..8: shape | kind=Plain(0) | flags=0 | slot_len=n
            let hdr0 = (shape_id as u64) | ((n as u64) << 48);
            self.a.mov_r_imm64(Reg::Rdx, hdr0);
            self.a.mov_mr64(Reg::R9, 0, Reg::Rdx);
            // Header 8..16: extra = NO_EXTRA (-1), overflow = NO_OVERFLOW (-1)
            self.a.mov_mi64_sext(Reg::R9, 8, -1);

            // Write ONLY live inline slots 0..n (or slot 0 = UNDEFINED if n == 0; zero dead stores!)
            if n > 0 {
                for (i, &s) in slots.iter().enumerate() {
                    self.load_val(Reg::Rax, s);
                    self.a.mov_mr64(Reg::R9, (16 + i * 8) as i32, Reg::Rax);
                }
            } else {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.mov_mr64(Reg::R9, 16, Reg::Rax);
            }

            // Box TAG_OBJ | oid into RAX.
            self.invalidate_rax();
            self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
            self.a.or_rr(Reg::Rax, Reg::R8);

            self.a.bind_label(done);
            self.store_result(dst_id);

            // Cold refill + bulk fallback.
            self.a.enter_cold();
            self.invalidate_rax();

            self.a.bind_label(refill_slab);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(Vm::refill_nursery_span as *const () as usize);
            self.reload_objects_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, retry_alloc);

            self.a.bind_label(slow_mat);
            self.invalidate_rax();
            for (i, &s) in slots.iter().enumerate() {
                self.load_val(Reg::Rax, s);
                self.a.mov_mr64(Reg::Rsp, (i * 8) as i32, Reg::Rax);
            }
            self.invalidate_rax();
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, shape_id);
            self.a.mov_rr(Reg::Rdx, Reg::Rsp);
            self.a.mov_r_imm32(Reg::Rcx, n as u32);
            self.a.call_abs(apex_materialize_obj as *const () as usize);
            self.reload_objects_ptr();
            self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, self.deopt_lbl);
            self.a.jmp(done);

            self.a.leave_cold();
            self.rax_holds = Some(dst_id);
        } else {
            // Bulk C-ABI path for overflow objects (> 6 slots).
            for (i, &s) in slots.iter().enumerate() {
                self.load_val(Reg::Rax, s);
                self.a.mov_mr64(Reg::Rsp, (i * 8) as i32, Reg::Rax);
            }
            self.invalidate_rax();
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, shape_id);
            self.a.mov_rr(Reg::Rdx, Reg::Rsp);
            self.a.mov_r_imm32(Reg::Rcx, n as u32);
            self.a.call_abs(apex_materialize_obj as *const () as usize);
            self.reload_objects_ptr();
            self.a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, self.deopt_lbl);
            self.store_result(dst_id);
        }
    }

    fn emit_epilogue(&mut self) {
        self.a.bind_label(self.ret_lbl);
        self.a.add_ri(Reg::Rsp, self.frame_bytes);
        self.a.pop(Reg::R15);
        self.a.pop(Reg::R14);
        self.a.pop(Reg::R13);
        self.a.pop(Reg::R12);
        self.a.pop(Reg::Rbx);
        self.a.ret();

        // Cold exits out-of-line in cold section.
        self.a.enter_cold();
        self.a.bind_label(self.deopt_lbl);
        self.a.mov_r_imm64(Reg::Rax, APEX_DEOPT_BITS);
        self.a.jmp(self.ret_lbl);

        self.a.bind_label(self.exc_lbl);
        self.a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
        self.a.jmp(self.ret_lbl);
        self.a.leave_cold();
    }
}

/// Emit a fast native `JitFn` (+ optional 1-arg `JitFn1`) dispatch trampoline for `table_ptr`.
pub fn emit_dispatch_trampoline(
    exec_mem: &mut ExecMem,
    table_ptr: *mut ShapeDispatchTable,
    param_count: u8,
    is_prim_identity: bool,
) -> Result<(JitFn, Option<JitFn1>), String> {
    emit_dispatch_trampoline_v2(
        exec_mem,
        table_ptr,
        param_count,
        if is_prim_identity {
            PRIM_ID_JSON
        } else {
            PRIM_ID_NONE
        },
        false,
        &[],
    )
}

/// Emit a fast native `JitFn` (+ optional 1-arg `JitFn1`) dispatch trampoline for `table_ptr`,
/// supporting `argc: 1..=4`, `PRIM_ID_JSON` / `PRIM_ID_SAFE_JSON` (with inline `prim_guards`),
/// and pinned-`this` pure class methods (`uses_this == true`).
pub fn emit_dispatch_trampoline_v2(
    exec_mem: &mut ExecMem,
    table_ptr: *mut ShapeDispatchTable,
    param_count: u8,
    prim_mode: u8,
    uses_this: bool,
    prim_guards: &[PrologueGuard],
) -> Result<(JitFn, Option<JitFn1>), String> {
    let mut a = Assembler::with_capacity(768);

    let do_lookup = a.create_label();
    let scan_more = a.create_label();
    let hit = a.create_label();
    let neg_fallback = a.create_label();
    let deopt_fallback = a.create_label();
    let ret_deopt = a.create_label();
    let slow = a.create_label();

    // Entry (SysV AMD64 JitFn): rdi=vm, rsi=this, rdx=args, ecx=argc; Rsp % 16 == 8.
    // Never touch callee-saved regs (rbx/rbp/r12..r15); keep rdi/rsi/rdx/rcx intact until `hit` or `slow`.

    if uses_this {
        // ---- Pinned-`this` method path (`argc: 1..=4`, `this` = obj, `arg0` = clean Plain) ----
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::B, slow);
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::A, slow);
        a.test_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, slow);

        // Verify `this` (`rsi`) is TAG_OBJ with `this_oid < PINNED_THIS_OID_LIMIT`.
        a.mov_rr(Reg::R8, Reg::Rsi);
        a.shr_ri(Reg::R8, 48);
        a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);
        a.mov32_rr(Reg::R8, Reg::Rsi); // R8 = this_oid (zero-ext u64)
        a.cmp32_ri(Reg::R8, PINNED_THIS_OID_LIMIT as i32);
        a.jcc(Cc::Ae, slow);

        // Verify `arg0` is TAG_OBJ & clean Plain -> extract `arg0.shape`.
        a.mov_rm64(Reg::R9, Reg::Rdx, 0);
        a.mov_rr(Reg::Rax, Reg::R9);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        a.mov32_rr(Reg::R9, Reg::R9); // arg0_oid
        a.mov_rm64(Reg::R10, Reg::Rdi, VM_OBJECTS_PTR_OFF);
        a.shl_ri(Reg::R9, 6);
        a.add_rr(Reg::R9, Reg::R10); // &objects[arg0_oid]
        a.movzx_rm16(Reg::Rax, Reg::R9, 4);
        a.and32_ri(Reg::Rax, KIND_BAD_FLAGS_MASK16);
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ne, slow);
        a.mov_rm32(Reg::R9, Reg::R9, 0); // key_lo = arg0.shape

        // key_hi = this_oid | (argc << 28); packed = (key_hi << 32) | key_lo
        a.mov32_rr(Reg::Rax, Reg::Rcx);
        a.shl_ri(Reg::Rax, 28);
        a.or_rr(Reg::R8, Reg::Rax);
        a.shl_ri(Reg::R8, 32);
        a.or_rr(Reg::R8, Reg::R9);
        a.jmp(do_lookup);
    } else {
        let check_2arg = a.create_label();
        let check_narg = a.create_label();
        let check_narg_obj0 = a.create_label();
        let check_arr_1arg = a.create_label();
        let check_arr_narg = a.create_label();
        let lookup_1arg = a.create_label();
        let lookup_narg = a.create_label();
        let safe_prim_ret = a.create_label();

        // Helper closure emitting inline JsonPrim or SafeJsonPrim check on `R8` (`arg0`).
        let emit_prim_bypass = |a: &mut Assembler| {
            if prim_mode == PRIM_ID_JSON {
                let not_prim = a.create_label();
                a.mov_r_imm64(Reg::R9, TAG_OBJ);
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::Ae, not_prim);
                a.mov_r_imm64(Reg::R9, Value::UNDEFINED.bits());
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::E, slow);
                a.mov_r_imm64(Reg::R9, Value::EMPTY.bits());
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::E, slow);
                a.mov_rr(Reg::Rax, Reg::R8);
                a.ret();
                a.bind_label(not_prim);
            } else if prim_mode == PRIM_ID_SAFE_JSON {
                let not_prim = a.create_label();
                a.mov_r_imm64(Reg::R9, TAG_OBJ);
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::Ae, not_prim);
                a.mov_r_imm64(Reg::R9, Value::UNDEFINED.bits());
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::E, slow);
                a.mov_r_imm64(Reg::R9, Value::EMPTY.bits());
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::E, slow);
                a.mov_r_imm64(Reg::R9, TAG_INT);
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::Ae, safe_prim_ret);
                // Raw f64: reject -0.0 and NaN / ±Inf.
                a.mov_r_imm64(Reg::R9, (-0.0f64).to_bits());
                a.cmp_rr(Reg::R8, Reg::R9);
                a.jcc(Cc::E, slow);
                a.mov_r_imm64(Reg::R9, 0x7ff0_0000_0000_0000);
                a.mov_rr(Reg::R10, Reg::R8);
                a.and_rr(Reg::R10, Reg::R9);
                a.cmp_rr(Reg::R10, Reg::R9);
                a.jcc(Cc::E, slow);
                a.jmp(safe_prim_ret);
                a.bind_label(not_prim);
            }
        };

        // ---- Ultra-fast 1-arg path (argc == 1) ----
        a.cmp32_ri(Reg::Rcx, 1);
        a.jcc(Cc::Ne, check_2arg);
        a.test_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, slow);
        a.mov_rm64(Reg::R8, Reg::Rdx, 0); // r8 = arg0
        emit_prim_bypass(&mut a);

        // Check arg0 is TAG_OBJ.
        a.mov_rr(Reg::R9, Reg::R8);
        a.shr_ri(Reg::R9, 48);
        a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        // obj_ptr = vm.objects_ptr + oid * 64.
        a.mov32_rr(Reg::R9, Reg::R8); // oid (zero-ext u64)
        a.mov_rm64(Reg::R10, Reg::Rdi, VM_OBJECTS_PTR_OFF);
        a.shl_ri(Reg::R9, 6);
        a.add_rr(Reg::R9, Reg::R10); // &objects[oid]

        // Check clean flags & kind (Plain falls through straight-line!).
        a.test_m8_i(Reg::R9, 5, BAD_OBJ_FLAGS);
        a.jcc(Cc::Ne, slow);
        a.cmp_m8_i(Reg::R9, 4, ObjKind::Plain as u8);
        a.jcc(Cc::Ne, check_arr_1arg);
        a.mov_rm32(Reg::R9, Reg::R9, 0); // key_lo = obj.shape (zero-ext u64)

        a.bind_label(lookup_1arg);
        a.mov_r_imm64(Reg::R8, 0xFFFF_FFFF_0000_0000u64); // key_hi = u32::MAX
        a.or_rr(Reg::R8, Reg::R9); // r8 = packed_key = (key_hi << 32) | key_lo
        a.jmp(do_lookup);

        // ---- 2-arg path (argc == 2): (arg0_oid, arg1.shape) OR fallback to N-arg ----
        a.bind_label(check_2arg);
        a.cmp32_ri(Reg::Rcx, 2);
        a.jcc(Cc::Ne, check_narg);
        a.test_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, slow);

        a.mov_rm64(Reg::R8, Reg::Rdx, 0); // arg0
        a.mov_rm64(Reg::R9, Reg::Rdx, 8); // arg1

        a.mov_rr(Reg::Rax, Reg::R8);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        // If arg1 is NOT TAG_OBJ (e.g. `fn(obj, flag)`), dispatch via Arg0PlainShapeN/Arg0ArrayN!
        a.mov_rr(Reg::Rax, Reg::R9);
        a.shr_ri(Reg::Rax, 48);
        a.cmp32_ri(Reg::Rax, TAG_OBJ_HI);
        a.jcc(Cc::Ne, check_narg_obj0);

        a.mov_rm64(Reg::R10, Reg::Rdi, VM_OBJECTS_PTR_OFF);

        // Check arg0 is clean Plain with oid < PINNED_THIS_OID_LIMIT; keep arg0_oid in R8.
        a.mov32_rr(Reg::R8, Reg::R8); // arg0_oid (zero-ext)
        a.cmp32_ri(Reg::R8, PINNED_THIS_OID_LIMIT as i32);
        a.jcc(Cc::Ae, slow);
        a.mov_rr(Reg::Rax, Reg::R8);
        a.shl_ri(Reg::Rax, 6);
        a.add_rr(Reg::Rax, Reg::R10); // &objects[arg0_oid]
        a.movzx_rm16(Reg::Rax, Reg::Rax, 4);
        a.and32_ri(Reg::Rax, KIND_BAD_FLAGS_MASK16);
        a.test32_rr(Reg::Rax, Reg::Rax); // Plain == 0 && bad_flags == 0
        a.jcc(Cc::Ne, slow);

        // Check arg1 is clean Plain & extract arg1.shape.
        a.mov32_rr(Reg::R9, Reg::R9); // arg1_oid
        a.shl_ri(Reg::R9, 6);
        a.add_rr(Reg::R9, Reg::R10); // &objects[arg1_oid]
        a.movzx_rm16(Reg::Rax, Reg::R9, 4);
        a.and32_ri(Reg::Rax, KIND_BAD_FLAGS_MASK16);
        a.test32_rr(Reg::Rax, Reg::Rax);
        a.jcc(Cc::Ne, slow);

        a.mov_rm32(Reg::R9, Reg::R9, 0); // key_lo = arg1.shape (zero-ext)
        a.shl_ri(Reg::R8, 32); // key_hi = arg0_oid << 32
        a.or_rr(Reg::R8, Reg::R9); // packed_key = (arg0_oid << 32) | arg1.shape
        a.jmp(do_lookup);

        // ---- Fast 3-arg / 4-arg path (argc == 3 || argc == 4, e.g. convexToJsonInternal!) ----
        a.bind_label(check_narg);
        a.cmp32_ri(Reg::Rcx, 3);
        a.jcc(Cc::B, slow);
        a.cmp32_ri(Reg::Rcx, 4);
        a.jcc(Cc::A, slow);
        a.test_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, slow);
        a.mov_rm64(Reg::R8, Reg::Rdx, 0); // r8 = arg0
        emit_prim_bypass(&mut a);

        a.bind_label(check_narg_obj0);
        // Check arg0 (R8) is TAG_OBJ.
        a.mov_rr(Reg::R9, Reg::R8);
        a.shr_ri(Reg::R9, 48);
        a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
        a.jcc(Cc::Ne, slow);

        a.mov32_rr(Reg::R9, Reg::R8); // oid
        a.mov_rm64(Reg::R10, Reg::Rdi, VM_OBJECTS_PTR_OFF);
        a.shl_ri(Reg::R9, 6);
        a.add_rr(Reg::R9, Reg::R10); // &objects[oid]

        a.test_m8_i(Reg::R9, 5, BAD_OBJ_FLAGS);
        a.jcc(Cc::Ne, slow);
        a.cmp_m8_i(Reg::R9, 4, ObjKind::Plain as u8);
        a.jcc(Cc::Ne, check_arr_narg);
        a.mov_rm32(Reg::R9, Reg::R9, 0); // key_lo = obj.shape

        a.bind_label(lookup_narg);
        // key_hi = KEY_ARGC_N_BASE - argc
        a.mov_r_imm32(Reg::R8, KEY_ARGC_N_BASE);
        a.sub32_rr(Reg::R8, Reg::Rcx);
        a.shl_ri(Reg::R8, 32);
        a.or_rr(Reg::R8, Reg::R9);
        // Fall through straight into `do_lookup`!

        // Emit cold array handlers + SafeJsonPrim guard verifier.
        a.enter_cold();

        a.bind_label(check_arr_1arg);
        a.cmp_m8_i(Reg::R9, 4, ObjKind::Array as u8);
        a.jcc(Cc::Ne, slow);
        a.cmp_m8_i(Reg::Rdi, VM_HAS_SPARSE_ARRAYS_OFF, 0);
        a.jcc(Cc::Ne, slow);
        a.mov_r_imm32(Reg::R9, KEY_ARRAY_SENTINEL);
        a.jmp(lookup_1arg);

        a.bind_label(check_arr_narg);
        a.cmp_m8_i(Reg::R9, 4, ObjKind::Array as u8);
        a.jcc(Cc::Ne, slow);
        a.cmp_m8_i(Reg::Rdi, VM_HAS_SPARSE_ARRAYS_OFF, 0);
        a.jcc(Cc::Ne, slow);
        a.mov_r_imm32(Reg::R9, KEY_ARRAY_SENTINEL);
        a.jmp(lookup_narg);

        if prim_mode == PRIM_ID_SAFE_JSON {
            a.bind_label(safe_prim_ret);
            a.mov_r_imm64(Reg::R11, table_ptr as u64);
            a.test_m8_i(Reg::R11, TBL_FLAGS_OFF, TBL_FLAG_PRIM_TRAMP_STALE);
            a.jcc(Cc::Ne, slow);
            // Verify all `prim_guards` using ONLY Rax/R9/R10/R11 (keeping Rdi/Rsi/Rdx/Rcx/R8 intact!).
            for g in prim_guards {
                match *g {
                    PrologueGuard::ProtoEpoch(expected) => {
                        a.mov_rm64(Reg::Rax, Reg::Rdi, VM_PROTO_EPOCH_OFF);
                        a.mov_r_imm64(Reg::R9, expected);
                        a.cmp_rr(Reg::Rax, Reg::R9);
                        a.jcc(Cc::Ne, slow);
                    }
                    PrologueGuard::GlobalEq {
                        atom_id,
                        expected_bits,
                    } => {
                        a.mov_r_imm32(Reg::R9, atom_id);
                        a.cmp_rm64(Reg::R9, Reg::Rdi, VM_GLOBAL_SLOTS_LEN_OFF);
                        a.jcc(Cc::Ae, slow);
                        a.mov_rm64(Reg::R10, Reg::Rdi, VM_GLOBAL_SLOTS_PTR_OFF);
                        a.mov_rm64_sib(Reg::Rax, Reg::R10, Reg::R9, 8, 0);
                        a.mov_r_imm64(Reg::R10, expected_bits);
                        a.cmp_rr(Reg::Rax, Reg::R10);
                        a.jcc(Cc::Ne, slow);
                    }
                    PrologueGuard::UpvalueEq {
                        uv_idx,
                        expected_bits,
                    } => {
                        a.mov_rm64(Reg::R9, Reg::Rdi, VM_JIT_CLOSURE_UV_PTR_OFF);
                        a.test_rr(Reg::R9, Reg::R9);
                        a.jcc(Cc::E, slow);
                        a.mov_rm32(Reg::Rax, Reg::R9, (uv_idx as i32) * 4);
                        a.shl_ri(Reg::Rax, 4);
                        a.mov_rm64(Reg::R10, Reg::Rdi, VM_UPVALUES_PTR_OFF);
                        a.add_rr(Reg::Rax, Reg::R10);
                        a.cmp_m8_i(Reg::Rax, 0, 1);
                        a.jcc(Cc::Ne, slow);
                        a.mov_rm64(Reg::R9, Reg::Rax, 8);
                        a.mov_r_imm64(Reg::R10, expected_bits);
                        a.cmp_rr(Reg::R9, Reg::R10);
                        a.jcc(Cc::Ne, slow);
                    }
                    PrologueGuard::ObjSlotEq {
                        obj_oid,
                        shape_id,
                        slot,
                        expected_bits,
                    } => {
                        a.mov_r_imm32(Reg::R9, obj_oid);
                        a.cmp_rm64(Reg::R9, Reg::Rdi, VM_OBJECTS_LEN_OFF);
                        a.jcc(Cc::Ae, slow);
                        a.shl_ri(Reg::R9, 6);
                        a.mov_rm64(Reg::R10, Reg::Rdi, VM_OBJECTS_PTR_OFF);
                        a.add_rr(Reg::R9, Reg::R10);
                        a.cmp_m32_i(Reg::R9, 0, shape_id as i32);
                        a.jcc(Cc::Ne, slow);
                        a.test_m8_i(Reg::R9, 5, FLAG_GC_FREE);
                        a.jcc(Cc::Ne, slow);
                        if (slot as usize) < INLINE_SLOTS {
                            a.mov_rm64(Reg::Rax, Reg::R9, (16 + (slot as usize) * 8) as i32);
                        } else {
                            let ov_idx = (slot as usize) - INLINE_SLOTS;
                            a.mov_rm32(Reg::R10, Reg::R9, 12);
                            a.cmp32_ri(Reg::R10, -1);
                            a.jcc(Cc::E, slow);
                            a.shl_ri(Reg::R10, 4);
                            a.mov_rm64(Reg::R11, Reg::Rdi, VM_OVERFLOW_HEADERS_PTR_OFF);
                            a.add_rr(Reg::R10, Reg::R11);
                            a.mov_r_imm32(Reg::R11, ov_idx as u32);
                            a.cmp_rm64(Reg::R11, Reg::R10, 8);
                            a.jcc(Cc::Ae, slow);
                            a.mov_rm64(Reg::R10, Reg::R10, 0);
                            a.mov_rm64(Reg::Rax, Reg::R10, (ov_idx * 8) as i32);
                        }
                        a.mov_r_imm64(Reg::R10, expected_bits);
                        a.cmp_rr(Reg::Rax, Reg::R10);
                        a.jcc(Cc::Ne, slow);
                    }
                    _ => {
                        a.jmp(slow);
                    }
                }
            }
            a.mov_rr(Reg::Rax, Reg::R8);
            a.ret();
        }

        a.leave_cold();
    }

    // ---- Shared polymorphic table lookup (r8 = packed_key) ----
    a.bind_label(do_lookup);
    a.mov_r_imm64(Reg::R11, table_ptr as u64);
    a.mov_rm32(Reg::Rax, Reg::R11, TBL_LEN_OFF);
    a.test32_rr(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, slow);

    // Straight-line monomorphic probe of entries[0] first!
    a.lea(Reg::R10, Reg::R11, TBL_ENTRIES_OFF);
    a.cmp_rm64(Reg::R8, Reg::R10, 0);
    a.jcc(Cc::Ne, scan_more);

    a.bind_label(hit);
    // Guard deep/cyclic recursion (`jit_depth >= 64` -> go straight to fallback without ping-pong).
    a.cmp_m32_i(Reg::Rdi, VM_JIT_DEPTH_OFF, 64);
    a.jcc(Cc::Ae, slow);
    a.mov_rm64(Reg::Rax, Reg::R10, 8); // entry.func
    a.test_rr(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, neg_fallback);

    // Save (rdi, rsi, rdx, rcx) with 16-byte stack alignment (entry Rsp % 16 == 8 -> -40 => % 16 == 0).
    a.sub_ri(Reg::Rsp, 40);
    a.mov_mr64(Reg::Rsp, 0, Reg::Rdi);
    a.mov_mr64(Reg::Rsp, 8, Reg::Rsi);
    a.mov_mr64(Reg::Rsp, 16, Reg::Rdx);
    a.mov_mr64(Reg::Rsp, 24, Reg::Rcx);

    // Invoke entry.func(vm /* rdi */, table_ptr /* rsi */, this /* rdx */, args /* rcx */, argc /* r8d */).
    a.mov32_rr(Reg::R8, Reg::Rcx); // argc
    a.mov_rr(Reg::Rcx, Reg::Rdx); // args
    a.mov_rr(Reg::Rdx, Reg::Rsi); // this
    a.mov_rr(Reg::Rsi, Reg::R11); // table_ptr
    // rdi already == vm!
    a.call_r(Reg::Rax);

    a.mov_r_imm64(Reg::Rcx, APEX_DEOPT_BITS);
    a.cmp_rr(Reg::Rax, Reg::Rcx);
    a.jcc(Cc::E, deopt_fallback);
    a.add_ri(Reg::Rsp, 40);
    a.ret();

    // ---- Shared cold paths: polymorphic scan entries[1..len], deopt fallback, slow ----
    a.enter_cold();

    a.bind_label(scan_more);
    a.sub32_ri(Reg::Rax, 1);
    a.jcc(Cc::E, slow);
    a.add_ri(Reg::R10, 16);
    a.cmp_rm64(Reg::R8, Reg::R10, 0);
    a.jcc(Cc::E, hit);
    a.jmp(scan_more);

    a.bind_label(neg_fallback);
    // Negatively cached cold/rejected shape: Rsp % 16 == 8, rdi/rsi/rdx/rcx intact, R11 == table_ptr!
    // Tail-call table.fallback_jit directly (0 C-ABI trampoline_slow overhead!).
    a.mov_rm64(Reg::Rax, Reg::R11, TBL_FALLBACK_JIT_OFF);
    a.test_rr(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, ret_deopt);
    a.jmp_r(Reg::Rax);

    a.bind_label(deopt_fallback);
    a.mov_rm64(Reg::Rdi, Reg::Rsp, 0);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, 8);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, 16);
    a.mov_rm64(Reg::Rcx, Reg::Rsp, 24);
    a.add_ri(Reg::Rsp, 40); // Rsp % 16 == 8 for exact tail-call ABI!
    a.mov_r_imm64(Reg::R11, table_ptr as u64);
    a.mov_rm64(Reg::Rax, Reg::R11, TBL_FALLBACK_JIT_OFF);
    a.test_rr(Reg::Rax, Reg::Rax);
    a.jcc(Cc::E, ret_deopt);
    a.jmp_r(Reg::Rax);

    a.bind_label(ret_deopt);
    a.mov_r_imm64(Reg::Rax, APEX_DEOPT_BITS);
    a.ret();

    // Slow path (Rsp % 16 == 8, original rdi/rsi/rdx/rcx intact): tail-call apex_trampoline_slow.
    a.bind_label(slow);
    a.mov32_rr(Reg::R8, Reg::Rcx); // arg5 = argc
    a.mov_rr(Reg::Rcx, Reg::Rdx); // arg4 = args
    a.mov_rr(Reg::Rdx, Reg::Rsi); // arg3 = this
    a.mov_r_imm64(Reg::Rsi, table_ptr as u64); // arg2 = table_ptr
    // arg1 (rdi) already == vm!
    a.mov_r_imm64(Reg::Rax, crate::apex_trampoline_slow as *const () as u64);
    a.jmp_r(Reg::Rax);

    a.leave_cold();

    let code = a.finish()?;
    let jit_ptr = exec_mem.emit_code(&code)?;
    let jit_fn: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(jit_ptr) };

    // Emit dedicated register-passed 1-arg `JitFn1` wrapper when `param_count == 1 && !uses_this`.
    let jit_fn1 = if param_count == 1 && !uses_this {
        let mut a1 = Assembler::with_capacity(96);
        // Entry: rdi = vm, rsi = arg0; Rsp % 16 == 8.
        if prim_mode == PRIM_ID_JSON {
            let call_main = a1.create_label();
            a1.mov_r_imm64(Reg::Rcx, TAG_OBJ);
            a1.cmp_rr(Reg::Rsi, Reg::Rcx);
            a1.jcc(Cc::Ae, call_main);
            a1.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
            a1.cmp_rr(Reg::Rsi, Reg::Rcx);
            a1.jcc(Cc::E, call_main);
            a1.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            a1.cmp_rr(Reg::Rsi, Reg::Rcx);
            a1.jcc(Cc::E, call_main);
            a1.mov_rr(Reg::Rax, Reg::Rsi);
            a1.ret();
            a1.bind_label(call_main);
        }
        // Align stack: entry Rsp % 16 == 8 -> sub 24 => Rsp % 16 == 0!
        a1.sub_ri(Reg::Rsp, 24);
        a1.mov_mr64(Reg::Rsp, 0, Reg::Rsi); // args[0] = arg0
        a1.mov_rr(Reg::Rdx, Reg::Rsp); // args_ptr = &args[0]
        a1.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits()); // this = undefined
        a1.mov_r_imm32(Reg::Rcx, 1); // argc = 1
        a1.call_abs(jit_ptr as usize);
        a1.add_ri(Reg::Rsp, 24);
        a1.ret();

        let code1 = a1.finish()?;
        let ptr1 = exec_mem.emit_code(&code1)?;
        Some(unsafe { std::mem::transmute::<*const u8, JitFn1>(ptr1) })
    } else {
        None
    };

    Ok((jit_fn, jit_fn1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::EntryKey;
    use kodra_vm::heap::NO_OVERFLOW;
    use kodra_vm::sandbox::{INTERRUPT_BUDGET_WATCH, INTERRUPT_CANCELLED};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_shape(vm: &mut Vm, keys: &[&str]) -> u32 {
        let mut sh = vm.heap.plain_root_shape;
        for &k in keys {
            let atom = vm.interner.intern(k);
            sh = vm.heap.shapes.transition_add(sh, atom).0;
        }
        sh
    }

    fn read_obj_slot(vm: &Vm, oid: u32, slot: usize) -> Value {
        let obj = &vm.heap.objects[oid as usize];
        if slot < INLINE_SLOTS {
            obj.inline_slots[slot]
        } else {
            assert_ne!(obj.overflow, NO_OVERFLOW);
            vm.heap.overflow_slots[obj.overflow as usize][slot - INLINE_SLOTS]
        }
    }

    fn dummy_compile_miss(
        _: *mut std::ffi::c_void,
        _: &mut Vm,
        _: u32,
        _: EntryKey,
        _: u64,
        _: &[u64],
    ) -> crate::helpers::CompileMissOutcome {
        crate::helpers::CompileMissOutcome::TransientReject
    }

    #[test]
    fn verify_upvalue_state_layout() {
        let closed_val = Value::from_int(0x1357_2468);
        let closed = UpvalueState::Closed(closed_val);
        let bytes = unsafe {
            std::slice::from_raw_parts((&closed as *const UpvalueState) as *const u8, 16)
        };
        assert_eq!(bytes[0], 1, "UpvalueState::Closed tag byte must be 1");
        let payload = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        assert_eq!(payload, closed_val.bits());

        let open = UpvalueState::Open(77);
        let obytes =
            unsafe { std::slice::from_raw_parts((&open as *const UpvalueState) as *const u8, 16) };
        assert_eq!(obytes[0], 0, "UpvalueState::Open tag byte must be 0");
    }

    #[test]
    fn codegen_shape_guard_slot_load_and_materialize_inline_and_overflow() {
        let mut vm = Vm::new();
        let mut exec_mem = ExecMem::new();
        let mut dummy_tbl = Box::new(ShapeDispatchTable::new(
            0,
            std::ptr::null_mut(),
            dummy_compile_miss,
        ));
        let tbl_ptr = (&mut *dummy_tbl) as *mut ShapeDispatchTable;

        // ---- Part A: 3-slot inline Plain object (exercises zero-FFI slab fast path!) ----
        let shape3 = make_shape(&mut vm, &["a", "b", "c"]);
        let shape_other = make_shape(&mut vm, &["x", "y"]);
        let s_hi = Value::from_str_id(vm.heap.alloc_str("hello"));
        let vals3 = [Value::from_int(42), Value::from_f64(3.25), s_hi];
        let src3_oid = vm.heap.alloc_literal_obj(shape3, &vals3);
        let other_oid = vm
            .heap
            .alloc_literal_obj(shape_other, &[Value::from_int(1), Value::from_int(2)]);
        vm.sync_jit_ptrs();

        let mut tr3 = ApexTrace::new(0, EntryKey::Arg0PlainShape(shape3), 1);
        tr3.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
        tr3.add_guard(PrologueGuard::ArgPlainShape {
            arg_idx: 0,
            shape_id: shape3,
        });
        let a0 = tr3.push(IrOp::LoadArg(0), ValueType::PlainObj(shape3));
        let f0 = tr3.push(IrOp::LoadSlot { obj: a0, slot: 0 }, ValueType::Unknown);
        let f1 = tr3.push(IrOp::LoadSlot { obj: a0, slot: 1 }, ValueType::Unknown);
        let f2 = tr3.push(IrOp::LoadSlot { obj: a0, slot: 2 }, ValueType::Unknown);
        let mat3 = tr3.push(
            IrOp::MaterializeObj {
                shape_id: shape3,
                slots: vec![f0, f1, f2],
            },
            ValueType::PlainObj(shape3),
        );
        tr3.push(IrOp::Return(mat3), ValueType::PlainObj(shape3));

        let mut resolve_unused = |_: u32| -> *mut ShapeDispatchTable { tbl_ptr };
        let (fn3, bytes3) =
            compile_trace(&mut exec_mem, &vm, &tr3, &mut resolve_unused).expect("compile 3-slot");
        assert!(bytes3 > 0);

        // Call 1: nursery starts empty -> cold `refill_nursery_span` -> bumps `nursery_cur` by 1.
        let args3 = [Value::from_obj_id(src3_oid).bits()];
        let out3_bits = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        let out3_oid = Value::from_bits(out3_bits)
            .as_obj_id()
            .expect("cloned 3-slot object");
        assert_ne!(out3_oid, src3_oid);
        assert_eq!(vm.heap.objects[out3_oid as usize].shape, shape3);
        assert_eq!(vm.heap.objects[out3_oid as usize].kind, ObjKind::Plain);
        assert_eq!(vm.heap.objects[out3_oid as usize].slot_len, 3);
        for (i, &exp) in vals3.iter().enumerate() {
            assert_eq!(read_obj_slot(&vm, out3_oid, i), exp);
        }
        assert!(vm.nursery_cur < vm.nursery_end);
        let cur_after_1 = vm.nursery_cur;

        // Call 2: pure zero-FFI 4-instruction bump-pointer nursery allocation (`nursery_cur` +1).
        let out3b_bits = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        let out3b_oid = Value::from_bits(out3b_bits).as_obj_id().unwrap();
        assert_ne!(out3b_oid, out3_oid);
        assert_eq!(out3b_oid, cur_after_1);
        assert_eq!(vm.nursery_cur, cur_after_1 + 1);
        for (i, &exp) in vals3.iter().enumerate() {
            assert_eq!(read_obj_slot(&vm, out3b_oid, i), exp);
        }

        // Sandbox max_heap_bytes != 0 forces slow_mat -> apex_materialize_obj (does NOT bump nursery!).
        vm.heap.max_heap_bytes = 64 * 1024 * 1024;
        let nursery_before = vm.nursery_cur;
        let out3c_bits = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        assert_eq!(vm.nursery_cur, nursery_before);
        let out3c_oid = Value::from_bits(out3c_bits).as_obj_id().unwrap();
        for (i, &exp) in vals3.iter().enumerate() {
            assert_eq!(read_obj_slot(&vm, out3c_oid, i), exp);
        }
        vm.heap.max_heap_bytes = 0;

        // Wrong shape -> APEX_DEOPT_BITS.
        let wrong_args = [Value::from_obj_id(other_oid).bits()];
        let wrong_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                wrong_args.as_ptr(),
                1,
            )
        };
        assert_eq!(wrong_res, APEX_DEOPT_BITS);

        // Wrong argc (< expected_argc) -> APEX_DEOPT_BITS.
        let argc_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                0,
            )
        };
        assert_eq!(argc_res, APEX_DEOPT_BITS);

        // Convex C15 critical check: INTERRUPT_BUDGET_WATCH (1<<8) MUST NOT deopt!
        let interrupt = vm.sandbox.interrupt.clone();
        interrupt.set_budget_watch(true);
        assert_eq!(interrupt.load(), INTERRUPT_BUDGET_WATCH);
        let watch_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        assert_ne!(
            watch_res, APEX_DEOPT_BITS,
            "INTERRUPT_BUDGET_WATCH must NOT trigger deopt!"
        );
        let watch_oid = Value::from_bits(watch_res).as_obj_id().unwrap();
        assert_eq!(read_obj_slot(&vm, watch_oid, 0), Value::from_int(42));

        // INTERRUPT_CANCELLED (1<<0) MUST deopt!
        interrupt.interrupt();
        assert_ne!(interrupt.load() & INTERRUPT_CANCELLED, 0);
        let cancel_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        assert_eq!(cancel_res, APEX_DEOPT_BITS);
        interrupt.clear_termination(false);

        // gc_requested != 0 -> APEX_DEOPT_BITS.
        vm.gc_requested = 1;
        let gc_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        assert_eq!(gc_res, APEX_DEOPT_BITS);
        vm.gc_requested = 0;

        // ProtoEpoch mismatch -> APEX_DEOPT_BITS.
        vm.proto_epoch += 1;
        let epoch_res = unsafe {
            fn3(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args3.as_ptr(),
                1,
            )
        };
        assert_eq!(epoch_res, APEX_DEOPT_BITS);

        // ---- Part B: 12-slot overflow Plain object (exercises bulk C-ABI + overflow LoadSlot) ----
        let keys12 = [
            "k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "k11",
        ];
        let shape12 = make_shape(&mut vm, &keys12);
        let vals12: Vec<Value> = (0..12)
            .map(|i| {
                if i % 3 == 0 {
                    Value::from_int(i * 100 + 7)
                } else if i % 3 == 1 {
                    Value::from_f64((i as f64) + 0.5)
                } else {
                    Value::from_bool(i % 2 == 0)
                }
            })
            .collect();
        let src12_oid = vm.heap.alloc_literal_obj(shape12, &vals12);
        vm.sync_jit_ptrs();

        let mut tr12 = ApexTrace::new(1, EntryKey::Arg0PlainShape(shape12), 1);
        tr12.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
        tr12.add_guard(PrologueGuard::ArgPlainShape {
            arg_idx: 0,
            shape_id: shape12,
        });
        let a0 = tr12.push(IrOp::LoadArg(0), ValueType::PlainObj(shape12));
        let mut slot_ids = Vec::with_capacity(12);
        for s in 0..12u16 {
            slot_ids.push(tr12.push(IrOp::LoadSlot { obj: a0, slot: s }, ValueType::Unknown));
        }
        let mat12 = tr12.push(
            IrOp::MaterializeObj {
                shape_id: shape12,
                slots: slot_ids,
            },
            ValueType::PlainObj(shape12),
        );
        tr12.push(IrOp::Return(mat12), ValueType::PlainObj(shape12));

        let (fn12, _) =
            compile_trace(&mut exec_mem, &vm, &tr12, &mut resolve_unused).expect("compile 12-slot");
        let args12 = [Value::from_obj_id(src12_oid).bits()];
        let out12_bits = unsafe {
            fn12(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                args12.as_ptr(),
                1,
            )
        };
        let out12_oid = Value::from_bits(out12_bits)
            .as_obj_id()
            .expect("cloned 12-slot object");
        assert_ne!(out12_oid, src12_oid);
        assert_eq!(vm.heap.objects[out12_oid as usize].shape, shape12);
        assert_eq!(vm.heap.objects[out12_oid as usize].slot_len, 12);
        for (i, &exp) in vals12.iter().enumerate() {
            assert_eq!(read_obj_slot(&vm, out12_oid, i), exp, "mismatch at slot {i}");
        }
    }

    #[test]
    fn codegen_self_call_prim_identity_and_map_dense_array() {
        let mut vm = Vm::new();
        let mut exec_mem = ExecMem::new();
        let mut tbl = Box::new(ShapeDispatchTable::new(
            0,
            std::ptr::null_mut(),
            dummy_compile_miss,
        ));
        tbl.is_prim_identity = 1;
        let tbl_ptr = (&mut *tbl) as *mut ShapeDispatchTable;

        let node_shape = make_shape(&mut vm, &["val", "child"]);
        vm.sync_jit_ptrs();

        // Trace 1: Plain `{ val, child }` -> `{ val: self(val), child: self(child) }` using SelfCallOrPrimIdentity.
        let mut tr_obj = ApexTrace::new(0, EntryKey::Arg0PlainShape(node_shape), 1);
        tr_obj.is_prim_identity = true;
        tr_obj.add_guard(PrologueGuard::ArgPlainShape {
            arg_idx: 0,
            shape_id: node_shape,
        });
        let a0 = tr_obj.push(IrOp::LoadArg(0), ValueType::PlainObj(node_shape));
        let s0 = tr_obj.push(IrOp::LoadSlot { obj: a0, slot: 0 }, ValueType::Unknown);
        let c0 = tr_obj.push(
            IrOp::SelfCallOrPrimIdentity { val: s0 },
            ValueType::Unknown,
        );
        let s1 = tr_obj.push(IrOp::LoadSlot { obj: a0, slot: 1 }, ValueType::Unknown);
        let c1 = tr_obj.push(
            IrOp::SelfCallOrPrimIdentity { val: s1 },
            ValueType::Unknown,
        );
        let out = tr_obj.push(
            IrOp::MaterializeObj {
                shape_id: node_shape,
                slots: vec![c0, c1],
            },
            ValueType::PlainObj(node_shape),
        );
        tr_obj.push(IrOp::Return(out), ValueType::PlainObj(node_shape));

        // Trace 2: Dense Array -> `arr.map(v => self(v))` with prim_identity = true.
        let mut tr_arr = ApexTrace::new(0, EntryKey::Arg0Array, 1);
        tr_arr.is_prim_identity = true;
        tr_arr.add_guard(PrologueGuard::ArgDenseArray { arg_idx: 0 });
        let aa = tr_arr.push(IrOp::LoadArg(0), ValueType::Array);
        let mapped = tr_arr.push(
            IrOp::MapDenseArraySelf {
                arr: aa,
                prim_mode: PRIM_ID_JSON,
                extra_args: Vec::new(),
            },
            ValueType::Array,
        );
        tr_arr.push(IrOp::Return(mapped), ValueType::Array);

        let mut resolve_unused = |_: u32| -> *mut ShapeDispatchTable { tbl_ptr };
        let (fn_obj, _) =
            compile_trace(&mut exec_mem, &vm, &tr_obj, &mut resolve_unused).unwrap();
        let (fn_arr, _) =
            compile_trace(&mut exec_mem, &vm, &tr_arr, &mut resolve_unused).unwrap();
        tbl.insert(node_shape, u32::MAX, fn_obj);
        tbl.insert(KEY_ARRAY_SENTINEL, u32::MAX, fn_arr);

        // Build nested tree: root = { val: "root", child: [10, { val: 99, child: null }, true, 2.5] }.
        let s_root = Value::from_str_id(vm.heap.alloc_str("root"));
        let leaf_oid = vm
            .heap
            .alloc_literal_obj(node_shape, &[Value::from_int(99), Value::NULL]);
        let arr_oid = vm.heap.alloc_array_from_slice(&[
            Value::from_int(10),
            Value::from_obj_id(leaf_oid),
            Value::TRUE,
            Value::from_f64(2.5),
        ]);
        let root_oid = vm
            .heap
            .alloc_literal_obj(node_shape, &[s_root, Value::from_obj_id(arr_oid)]);
        vm.sync_jit_ptrs();

        // Execute recursively via apex_dispatch_1!
        let cloned_bits = unsafe {
            apex_dispatch_1(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::from_obj_id(root_oid).bits(),
            )
        };
        let cloned_root = Value::from_bits(cloned_bits).as_obj_id().unwrap();
        assert_ne!(cloned_root, root_oid);
        assert_eq!(read_obj_slot(&vm, cloned_root, 0), s_root);

        let cloned_arr_oid = read_obj_slot(&vm, cloned_root, 1).as_obj_id().unwrap();
        assert_ne!(cloned_arr_oid, arr_oid);
        let aid = vm.heap.objects[cloned_arr_oid as usize].extra as usize;
        let elems = &vm.heap.arrays[aid];
        assert_eq!(elems.len(), 4);
        assert_eq!(elems[0], Value::from_int(10));
        assert_eq!(elems[2], Value::TRUE);
        assert_eq!(elems[3], Value::from_f64(2.5));

        let cloned_leaf = elems[1].as_obj_id().unwrap();
        assert_ne!(cloned_leaf, leaf_oid);
        assert_eq!(read_obj_slot(&vm, cloned_leaf, 0), Value::from_int(99));
        assert_eq!(read_obj_slot(&vm, cloned_leaf, 1), Value::NULL);

        // Primitive identity directly through apex_dispatch_1.
        for prim in [
            Value::NULL,
            Value::FALSE,
            Value::TRUE,
            Value::from_int(-7),
            Value::from_f64(1.25),
            s_root,
        ] {
            let r = unsafe { apex_dispatch_1(&mut vm as *mut Vm, tbl_ptr, prim.bits()) };
            assert_eq!(r, prim.bits());
        }

        // Holey array -> APEX_DEOPT_BITS!
        let holey_oid = vm
            .heap
            .alloc_array_from_slice(&[Value::from_int(1), Value::EMPTY, Value::from_int(3)]);
        vm.sync_jit_ptrs();
        let holey_args = [Value::from_obj_id(holey_oid).bits()];
        let holey_res = unsafe {
            fn_arr(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                holey_args.as_ptr(),
                1,
            )
        };
        assert_eq!(holey_res, APEX_DEOPT_BITS);

        // Sparse array -> APEX_DEOPT_BITS!
        vm.has_sparse_arrays = 1;
        let sparse_args = [Value::from_obj_id(arr_oid).bits()];
        let sparse_res = unsafe {
            fn_arr(
                &mut vm as *mut Vm,
                tbl_ptr,
                Value::UNDEFINED.bits(),
                sparse_args.as_ptr(),
                1,
            )
        };
        assert_eq!(sparse_res, APEX_DEOPT_BITS);
        vm.has_sparse_arrays = 0;
    }

    static FALLBACK_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MISS_COMPILE_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn test_fallback_jit(
        _vm: *mut Vm,
        _this: u64,
        _args: *const u64,
        argc: u32,
    ) -> u64 {
        FALLBACK_CALLS.fetch_add(1, Ordering::SeqCst);
        Value::from_int(9000 + argc as i32).bits()
    }

    struct MissCtx {
        exec_mem: ExecMem,
        shape_b: u32,
        shape_row: u32,
        schema_oid: u32,
    }

    fn test_compile_miss(
        engine_ptr: *mut std::ffi::c_void,
        vm: &mut Vm,
        chunk_idx: u32,
        key: EntryKey,
        _this: u64,
        _args: &[u64],
    ) -> crate::helpers::CompileMissOutcome {
        MISS_COMPILE_CALLS.fetch_add(1, Ordering::SeqCst);
        let ctx = unsafe { &mut *(engine_ptr as *mut MissCtx) };
        let mut dummy = |_: u32| -> *mut ShapeDispatchTable { std::ptr::null_mut() };
        match key {
            EntryKey::Arg0PlainShape(s) if s == ctx.shape_b => {
                // Returns slot[0] + 100.
                let mut tr = ApexTrace::new(chunk_idx, key, 1);
                tr.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
                tr.add_guard(PrologueGuard::ArgPlainShape {
                    arg_idx: 0,
                    shape_id: s,
                });
                let a0 = tr.push(IrOp::LoadArg(0), ValueType::PlainObj(s));
                let v0 = tr.push(IrOp::LoadSlot { obj: a0, slot: 0 }, ValueType::Int);
                let c100 = tr.push(IrOp::Const(Value::from_int(100).bits()), ValueType::Int);
                let sum = tr.push(IrOp::AddNum { lhs: v0, rhs: c100 }, ValueType::Number);
                tr.push(IrOp::Return(sum), ValueType::Number);
                match compile_trace(&mut ctx.exec_mem, vm, &tr, &mut dummy) {
                    Ok((f, _)) => crate::helpers::CompileMissOutcome::Compiled(f),
                    Err(_) => crate::helpers::CompileMissOutcome::TransientReject,
                }
            }
            EntryKey::Arg0ExactObjArg1PlainShape {
                arg0_oid,
                arg1_shape,
            } if arg0_oid == ctx.schema_oid && arg1_shape == ctx.shape_row => {
                // Returns schema.slot[0] * row.slot[0].
                let mut tr = ApexTrace::new(chunk_idx, key, 2);
                tr.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
                tr.add_guard(PrologueGuard::ArgExactBits {
                    arg_idx: 0,
                    expected_bits: Value::from_obj_id(arg0_oid).bits(),
                });
                tr.add_guard(PrologueGuard::ArgPlainShape {
                    arg_idx: 1,
                    shape_id: arg1_shape,
                });
                let s0 = tr.push(IrOp::LoadArg(0), ValueType::PlainObj(0));
                let r0 = tr.push(IrOp::LoadArg(1), ValueType::PlainObj(arg1_shape));
                let factor = tr.push(IrOp::LoadSlot { obj: s0, slot: 0 }, ValueType::Int);
                let val = tr.push(IrOp::LoadSlot { obj: r0, slot: 0 }, ValueType::Int);
                let prod = tr.push(
                    IrOp::MulNum {
                        lhs: factor,
                        rhs: val,
                    },
                    ValueType::Number,
                );
                tr.push(IrOp::Return(prod), ValueType::Number);
                match compile_trace(&mut ctx.exec_mem, vm, &tr, &mut dummy) {
                    Ok((f, _)) => crate::helpers::CompileMissOutcome::Compiled(f),
                    Err(_) => crate::helpers::CompileMissOutcome::TransientReject,
                }
            }
            _ => crate::helpers::CompileMissOutcome::TransientReject,
        }
    }

    #[test]
    fn codegen_dispatch_trampoline_1arg_and_2arg_with_fallback() {
        FALLBACK_CALLS.store(0, Ordering::SeqCst);
        MISS_COMPILE_CALLS.store(0, Ordering::SeqCst);

        let mut vm = Vm::new();
        let shape_a = make_shape(&mut vm, &["x"]);
        let shape_b = make_shape(&mut vm, &["y"]);
        let shape_schema = make_shape(&mut vm, &["mult"]);
        let shape_row = make_shape(&mut vm, &["v"]);

        let obj_a = vm
            .heap
            .alloc_literal_obj(shape_a, &[Value::from_int(7)]);
        let obj_b = vm
            .heap
            .alloc_literal_obj(shape_b, &[Value::from_int(23)]);
        let schema_oid = vm
            .heap
            .alloc_literal_obj(shape_schema, &[Value::from_int(6)]);
        let row_oid = vm
            .heap
            .alloc_literal_obj(shape_row, &[Value::from_int(9)]);
        let arr_oid = vm
            .heap
            .alloc_array_from_slice(&[Value::from_int(1), Value::from_int(2)]);
        vm.sync_jit_ptrs();

        let mut ctx = Box::new(MissCtx {
            exec_mem: ExecMem::new(),
            shape_b,
            shape_row,
            schema_oid,
        });
        let ctx_ptr = (&mut *ctx as *mut MissCtx) as *mut std::ffi::c_void;

        // ---- 1-arg trampoline with is_prim_identity = true ----
        let mut tbl1 = Box::new(ShapeDispatchTable::new(10, ctx_ptr, test_compile_miss));
        tbl1.is_prim_identity = 1;
        tbl1.fallback_jit = Some(test_fallback_jit);
        let tbl1_ptr = (&mut *tbl1) as *mut ShapeDispatchTable;

        // Pre-install shape_a -> returns slot[0] + 10, guarded by proto_epoch.
        let mut tr_a = ApexTrace::new(10, EntryKey::Arg0PlainShape(shape_a), 1);
        tr_a.add_guard(PrologueGuard::ProtoEpoch(vm.proto_epoch));
        tr_a.add_guard(PrologueGuard::ArgPlainShape {
            arg_idx: 0,
            shape_id: shape_a,
        });
        let a0 = tr_a.push(IrOp::LoadArg(0), ValueType::PlainObj(shape_a));
        let v0 = tr_a.push(IrOp::LoadSlot { obj: a0, slot: 0 }, ValueType::Int);
        let c10 = tr_a.push(IrOp::Const(Value::from_int(10).bits()), ValueType::Int);
        let sum = tr_a.push(IrOp::AddNum { lhs: v0, rhs: c10 }, ValueType::Number);
        tr_a.push(IrOp::Return(sum), ValueType::Number);
        let mut dummy = |_: u32| -> *mut ShapeDispatchTable { tbl1_ptr };
        let (fn_a, _) = compile_trace(&mut ctx.exec_mem, &vm, &tr_a, &mut dummy).unwrap();
        tbl1.insert(shape_a, u32::MAX, fn_a);

        // Pre-install dense Array -> returns arr.length.
        let mut tr_arr = ApexTrace::new(10, EntryKey::Arg0Array, 1);
        tr_arr.add_guard(PrologueGuard::ArgDenseArray { arg_idx: 0 });
        let aa = tr_arr.push(IrOp::LoadArg(0), ValueType::Array);
        let len = tr_arr.push(IrOp::GetLength { val: aa }, ValueType::Int);
        tr_arr.push(IrOp::Return(len), ValueType::Int);
        let (fn_arr, _) = compile_trace(&mut ctx.exec_mem, &vm, &tr_arr, &mut dummy).unwrap();
        tbl1.insert(KEY_ARRAY_SENTINEL, u32::MAX, fn_arr);

        let (jit1, jit1_fast_opt) =
            emit_dispatch_trampoline(&mut ctx.exec_mem, tbl1_ptr, 1, true).unwrap();
        let jit1_fast = jit1_fast_opt.expect("param_count == 1 must emit JitFn1");

        // 1a. Inline primitive bypass on both JitFn and JitFn1 (0 miss compiles, 0 fallback calls!).
        let s_tok = Value::from_str_id(vm.heap.alloc_str("abc"));
        vm.sync_jit_ptrs();
        for prim in [
            Value::NULL,
            Value::TRUE,
            Value::FALSE,
            Value::from_int(55),
            Value::from_f64(9.5),
            s_tok,
        ] {
            let arg = [prim.bits()];
            assert_eq!(
                jit1(&mut vm as *mut Vm, Value::UNDEFINED.bits(), arg.as_ptr(), 1),
                prim.bits()
            );
            assert_eq!(jit1_fast(&mut vm as *mut Vm, prim.bits()), prim.bits());
        }
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(FALLBACK_CALLS.load(Ordering::SeqCst), 0);

        // 1b. undefined must NOT bypass prim_identity -> goes to fallback_jit!
        let undef_res = jit1_fast(&mut vm as *mut Vm, Value::UNDEFINED.bits());
        assert_eq!(undef_res, Value::from_int(9001).bits());
        assert_eq!(FALLBACK_CALLS.load(Ordering::SeqCst), 1);

        // 1c. Fast-path hit on entries[0] (shape_a) and entries[1] (Arg0Array).
        let arg_a = [Value::from_obj_id(obj_a).bits()];
        assert_eq!(
            jit1(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                arg_a.as_ptr(),
                1
            ),
            Value::from_int(17).bits()
        );
        assert_eq!(
            jit1_fast(&mut vm as *mut Vm, Value::from_obj_id(obj_a).bits()),
            Value::from_int(17).bits()
        );
        assert_eq!(
            jit1_fast(&mut vm as *mut Vm, Value::from_obj_id(arr_oid).bits()),
            Value::from_int(2).bits()
        );
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), 0);

        // 1d. Miss on shape_b -> calls compile_miss once, caches into entries[2], next call hits inline!
        let arg_b = [Value::from_obj_id(obj_b).bits()];
        assert_eq!(
            jit1(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                arg_b.as_ptr(),
                1
            ),
            Value::from_int(123).bits()
        );
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(tbl1.len, 3);
        // Second call hits inline entries[2] with ZERO additional miss compiles!
        assert_eq!(
            jit1_fast(&mut vm as *mut Vm, Value::from_obj_id(obj_b).bits()),
            Value::from_int(123).bits()
        );
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), 1);

        // 1e. Deopt on proto_epoch bump -> trampoline hits fn_a, gets APEX_DEOPT_BITS, invokes fallback_jit!
        vm.proto_epoch += 1;
        let fb_before = FALLBACK_CALLS.load(Ordering::SeqCst);
        let deopt_res = jit1(
            &mut vm as *mut Vm,
            Value::UNDEFINED.bits(),
            arg_a.as_ptr(),
            1,
        );
        assert_eq!(deopt_res, Value::from_int(9001).bits());
        assert_eq!(FALLBACK_CALLS.load(Ordering::SeqCst), fb_before + 1);

        // ---- 2-arg trampoline (param_count == 2, is_prim_identity = false) ----
        let mut tbl2 = Box::new(ShapeDispatchTable::new(20, ctx_ptr, test_compile_miss));
        tbl2.fallback_jit = Some(test_fallback_jit);
        let tbl2_ptr = (&mut *tbl2) as *mut ShapeDispatchTable;

        let (jit2, jit2_fast) =
            emit_dispatch_trampoline(&mut ctx.exec_mem, tbl2_ptr, 2, false).unwrap();
        assert!(jit2_fast.is_none(), "param_count == 2 must not emit JitFn1");

        // 2a. First call misses -> compile_miss compiles (schema_oid, shape_row) -> 6 * 9 = 54.
        let miss_before = MISS_COMPILE_CALLS.load(Ordering::SeqCst);
        let args2 = [
            Value::from_obj_id(schema_oid).bits(),
            Value::from_obj_id(row_oid).bits(),
        ];
        assert_eq!(
            jit2(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args2.as_ptr(),
                2
            ),
            Value::from_int(54).bits()
        );
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), miss_before + 1);
        assert_eq!(tbl2.len, 1);

        // 2b. Second call hits inline 2-arg fast path (0 extra miss compiles)!
        assert_eq!(
            jit2(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args2.as_ptr(),
                2
            ),
            Value::from_int(54).bits()
        );
        assert_eq!(MISS_COMPILE_CALLS.load(Ordering::SeqCst), miss_before + 1);

        // 2c. Deopt on proto_epoch bump -> cleanly jumps to fallback_jit (returns 9002)!
        vm.proto_epoch += 1;
        let fb_before2 = FALLBACK_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            jit2(
                &mut vm as *mut Vm,
                Value::UNDEFINED.bits(),
                args2.as_ptr(),
                2
            ),
            Value::from_int(9002).bits()
        );
        assert_eq!(FALLBACK_CALLS.load(Ordering::SeqCst), fb_before2 + 1);

        // ---- 1-arg trampoline with is_prim_identity = false (primitives must NOT bypass!) ----
        let mut tbl1_noprim = Box::new(ShapeDispatchTable::new(30, ctx_ptr, dummy_compile_miss));
        tbl1_noprim.fallback_jit = Some(test_fallback_jit);
        let tbl1_noprim_ptr = (&mut *tbl1_noprim) as *mut ShapeDispatchTable;
        let (_jit1_np, jit1_np_fast_opt) =
            emit_dispatch_trampoline(&mut ctx.exec_mem, tbl1_noprim_ptr, 1, false).unwrap();
        let jit1_np_fast = jit1_np_fast_opt.expect("param_count == 1 must emit JitFn1");
        let fb_before3 = FALLBACK_CALLS.load(Ordering::SeqCst);
        assert_eq!(
            jit1_np_fast(&mut vm as *mut Vm, Value::from_int(42).bits()),
            Value::from_int(9001).bits()
        );
        assert_eq!(FALLBACK_CALLS.load(Ordering::SeqCst), fb_before3 + 1);
    }

    #[test]
    fn codegen_guards_arithmetic_strings_upvalues_and_dispatch() {
        let mut vm = Vm::new();
        let mut exec_mem = ExecMem::new();
        let mut tbl_main = Box::new(ShapeDispatchTable::new(
            0,
            std::ptr::null_mut(),
            dummy_compile_miss,
        ));
        let mut tbl_helper = Box::new(ShapeDispatchTable::new(
            1,
            std::ptr::null_mut(),
            dummy_compile_miss,
        ));
        let tbl_main_ptr = (&mut *tbl_main) as *mut ShapeDispatchTable;
        let tbl_helper_ptr = (&mut *tbl_helper) as *mut ShapeDispatchTable;

        // Setup global, closed upvalue, pinned schema object (with overflow slot!), strings & closure.
        let g_atom = vm.interner.intern("__apex_test_g");
        if vm.global_slots.len() <= g_atom.0 as usize {
            vm.global_slots.resize(g_atom.0 as usize + 1, Value::EMPTY);
        }
        vm.global_slots[g_atom.0 as usize] = Value::from_int(777);

        let uv_id = vm.heap.alloc_upvalue(UpvalueState::Closed(Value::from_int(888)));
        let uv_arr = [uv_id];
        vm.jit_closure_uv_ptr = uv_arr.as_ptr();

        let schema_shape = make_shape(&mut vm, &["a", "b", "c", "d", "e", "f", "g"]);
        let schema_oid = vm.heap.alloc_literal_obj(
            schema_shape,
            &[
                Value::from_int(0),
                Value::from_int(1),
                Value::from_int(2),
                Value::from_int(3),
                Value::from_int(4),
                Value::from_int(5),
                Value::from_int(666),
            ],
        );

        let clos_oid = vm.heap.alloc_closure(7, vec![]);
        let s_short = Value::from_str_id(vm.heap.alloc_str("hello")); // 5B inline ASCII
        let s_24 = Value::from_str_id(vm.heap.alloc_str("2026-01-15T10:30:00.000Z")); // 24B inline ASCII
        let s_heap = Value::from_str_id(vm.heap.alloc_str("abcdefghijklmnopqrstuvwxyz012345")); // 32B heap ASCII
        let s_utf16 = Value::from_str_id(vm.heap.alloc_str("😀a")); // 3 UTF-16 code units!
        let s_24_nonascii = Value::from_str_id(vm.heap.alloc_str("éaaaaaaaaaaaaaaaaaaaaaa")); // 24B UTF-8 ending in ASCII, 23 UTF-16 units!
        let dense_arr = vm
            .heap
            .alloc_array_from_slice(&[Value::from_int(11), Value::from_int(22)]);
        vm.sync_jit_ptrs();

        // Test 1: Prologue guards (GlobalEq, UpvalueEq, ObjSlotEq overflow) + GuardType + GuardStrLenCmp +
        // GuardFiniteNumber + GuardNumCmp + LoadDenseElem + AddNum/SubNum/MulNum + MaterializeArray.
        let mut tr = ApexTrace::new(0, EntryKey::Arg0Array, 4);
        tr.add_guard(PrologueGuard::GlobalEq {
            atom_id: g_atom.0,
            expected_bits: Value::from_int(777).bits(),
        });
        tr.add_guard(PrologueGuard::UpvalueEq {
            uv_idx: 0,
            expected_bits: Value::from_int(888).bits(),
        });
        tr.add_guard(PrologueGuard::ObjSlotEq {
            obj_oid: schema_oid,
            shape_id: schema_shape,
            slot: 6,
            expected_bits: Value::from_int(666).bits(),
        });
        let a_arr = tr.push(IrOp::LoadArg(0), ValueType::Array);
        let a_str = tr.push(IrOp::LoadArg(1), ValueType::Str);
        let a_num = tr.push(IrOp::LoadArg(2), ValueType::Number);
        let a_cls = tr.push(IrOp::LoadArg(3), ValueType::Closure(7));
        let v_this = tr.push(IrOp::LoadThis, ValueType::Bool);

        tr.push(
            IrOp::GuardType {
                val: v_this,
                ty: ValueType::Bool,
            },
            ValueType::Unknown,
        );
        tr.push(
            IrOp::GuardType {
                val: a_cls,
                ty: ValueType::Closure(7),
            },
            ValueType::Unknown,
        );
        tr.push(IrOp::GuardFiniteNumber { val: a_num }, ValueType::Unknown);
        tr.push(
            IrOp::GuardStrLenCmp {
                val: a_str,
                op: NumCmpOp::Gte,
                bound: 3,
            },
            ValueType::Unknown,
        );
        let e0 = tr.push(IrOp::LoadDenseElem { arr: a_arr, idx: 0 }, ValueType::Int);
        let e1 = tr.push(IrOp::LoadDenseElem { arr: a_arr, idx: 1 }, ValueType::Int);
        tr.push(
            IrOp::GuardNumCmp {
                lhs: e0,
                rhs: e1,
                op: NumCmpOp::Lt,
            },
            ValueType::Unknown,
        );
        let str_len = tr.push(IrOp::GetLength { val: a_str }, ValueType::Int);
        let sum = tr.push(
            IrOp::AddNum {
                lhs: a_num,
                rhs: str_len,
            },
            ValueType::Number,
        );
        let diff = tr.push(IrOp::SubNum { lhs: e1, rhs: e0 }, ValueType::Number);
        let prod = tr.push(
            IrOp::MulNum {
                lhs: sum,
                rhs: diff,
            },
            ValueType::Number,
        );
        let out_arr = tr.push(
            IrOp::MaterializeArray {
                elems: vec![str_len, prod, v_this],
            },
            ValueType::Array,
        );
        tr.push(IrOp::Return(out_arr), ValueType::Array);

        let mut resolve = |c: u32| -> *mut ShapeDispatchTable {
            if c == 1 {
                tbl_helper_ptr
            } else {
                tbl_main_ptr
            }
        };
        let (f, _) = compile_trace(&mut exec_mem, &vm, &tr, &mut resolve).unwrap();

        // Check all 5 string layouts: 5B inline, 24B inline ASCII, 24B inline non-ASCII, 32B heap ASCII, 3-UTF16 surrogate!
        for (s_val, exp_len, num_in, exp_prod) in [
            (s_short, 5i32, Value::from_int(10), Value::from_int(165)), // (10+5)*(22-11)=165
            (s_24, 24, Value::from_f64(0.5), Value::from_f64(269.5)),   // (0.5+24)*11=269.5
            (s_24_nonascii, 23, Value::from_int(0), Value::from_int(253)), // (0+23)*11=253
            (s_heap, 32, Value::from_int(1), Value::from_int(363)),     // (1+32)*11=363
            (s_utf16, 3, Value::from_int(2), Value::from_int(55)),      // (2+3)*11=55
        ] {
            let args = [
                Value::from_obj_id(dense_arr).bits(),
                s_val.bits(),
                num_in.bits(),
                Value::from_obj_id(clos_oid).bits(),
            ];
            let res = unsafe {
                f(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::TRUE.bits(),
                    args.as_ptr(),
                    4,
                )
            };
            let out_oid = Value::from_bits(res).as_obj_id().expect("expected array");
            let aid = vm.heap.objects[out_oid as usize].extra as usize;
            let elems = &vm.heap.arrays[aid];
            assert_eq!(elems[0], Value::from_int(exp_len));
            assert_eq!(elems[1], exp_prod);
            assert_eq!(elems[2], Value::TRUE);
        }

        // GuardFiniteNumber must deopt on NaN and ±Infinity!
        for bad_num in [
            Value::NAN,
            Value::from_f64(f64::INFINITY),
            Value::from_f64(f64::NEG_INFINITY),
        ] {
            let args = [
                Value::from_obj_id(dense_arr).bits(),
                s_short.bits(),
                bad_num.bits(),
                Value::from_obj_id(clos_oid).bits(),
            ];
            let res = unsafe {
                f(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::TRUE.bits(),
                    args.as_ptr(),
                    4,
                )
            };
            assert_eq!(res, APEX_DEOPT_BITS);
        }

        // Upvalue switched to Open -> UpvalueEq must deopt!
        vm.heap.upvalues[uv_id as usize] = UpvalueState::Open(0);
        let ok_args = [
            Value::from_obj_id(dense_arr).bits(),
            s_short.bits(),
            Value::from_int(1).bits(),
            Value::from_obj_id(clos_oid).bits(),
        ];
        assert_eq!(
            unsafe {
                f(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::TRUE.bits(),
                    ok_args.as_ptr(),
                    4,
                )
            },
            APEX_DEOPT_BITS
        );
        vm.heap.upvalues[uv_id as usize] = UpvalueState::Closed(Value::from_int(888));

        // MulNum -0.0 preservation & i32 overflow to f64.
        let mut tr_mul = ApexTrace::new(0, EntryKey::Arg0Array, 2);
        let m0 = tr_mul.push(IrOp::LoadArg(0), ValueType::Number);
        let m1 = tr_mul.push(IrOp::LoadArg(1), ValueType::Number);
        let mres = tr_mul.push(IrOp::MulNum { lhs: m0, rhs: m1 }, ValueType::Number);
        tr_mul.push(IrOp::Return(mres), ValueType::Number);
        let (f_mul, _) = compile_trace(&mut exec_mem, &vm, &tr_mul, &mut resolve).unwrap();

        let neg_zero_args = [Value::from_int(0).bits(), Value::from_int(-5).bits()];
        let nz = unsafe {
            f_mul(
                &mut vm as *mut Vm,
                tbl_main_ptr,
                Value::UNDEFINED.bits(),
                neg_zero_args.as_ptr(),
                2,
            )
        };
        assert_eq!(nz, (-0.0f64).to_bits(), "0 * -5 must preserve -0.0");

        let ovf_args = [Value::from_int(100_000).bits(), Value::from_int(100_000).bits()];
        let ovf = unsafe {
            f_mul(
                &mut vm as *mut Vm,
                tbl_main_ptr,
                Value::UNDEFINED.bits(),
                ovf_args.as_ptr(),
                2,
            )
        };
        assert_eq!(ovf, Value::from_f64(1e10).bits());

        // Cross-chunk Dispatch1 via resolve_table!
        let sh1 = make_shape(&mut vm, &["n"]);
        let o1 = vm.heap.alloc_literal_obj(sh1, &[Value::from_int(33)]);
        vm.sync_jit_ptrs();

        let mut tr_callee = ApexTrace::new(1, EntryKey::Arg0PlainShape(sh1), 1);
        tr_callee.add_guard(PrologueGuard::ArgPlainShape {
            arg_idx: 0,
            shape_id: sh1,
        });
        let ca0 = tr_callee.push(IrOp::LoadArg(0), ValueType::PlainObj(sh1));
        let cv = tr_callee.push(IrOp::LoadSlot { obj: ca0, slot: 0 }, ValueType::Int);
        tr_callee.push(IrOp::Return(cv), ValueType::Int);
        let (f_callee, _) = compile_trace(&mut exec_mem, &vm, &tr_callee, &mut resolve).unwrap();
        tbl_helper.insert(sh1, u32::MAX, f_callee);

        let mut tr_caller = ApexTrace::new(0, EntryKey::Arg0PlainShape(sh1), 1);
        let pa0 = tr_caller.push(IrOp::LoadArg(0), ValueType::PlainObj(sh1));
        let called = tr_caller.push(
            IrOp::Dispatch1 {
                target_chunk: 1,
                arg0: pa0,
            },
            ValueType::Unknown,
        );
        tr_caller.push(IrOp::Return(called), ValueType::Unknown);
        let (f_caller, _) = compile_trace(&mut exec_mem, &vm, &tr_caller, &mut resolve).unwrap();
        let d_args = [Value::from_obj_id(o1).bits()];
        let d_res = unsafe {
            f_caller(
                &mut vm as *mut Vm,
                tbl_main_ptr,
                Value::UNDEFINED.bits(),
                d_args.as_ptr(),
                1,
            )
        };
        assert_eq!(d_res, Value::from_int(33).bits());

        // GuardEqBits (negate=false & negate=true), f64 GuardNumCmp, LoadDenseElem OOB/hole, and Dispatch2!
        let mut tr_eq = ApexTrace::new(0, EntryKey::Arg0Array, 3);
        let q0 = tr_eq.push(IrOp::LoadArg(0), ValueType::Unknown);
        let q1 = tr_eq.push(IrOp::LoadArg(1), ValueType::Number);
        let q2 = tr_eq.push(IrOp::LoadArg(2), ValueType::Array);
        tr_eq.push(
            IrOp::GuardEqBits {
                val: q0,
                expected_bits: Value::NULL.bits(),
                negate: false,
            },
            ValueType::Unknown,
        );
        tr_eq.push(
            IrOp::GuardEqBits {
                val: q1,
                expected_bits: Value::from_f64(0.0).bits(),
                negate: true,
            },
            ValueType::Unknown,
        );
        let c_two = tr_eq.push(IrOp::Const(Value::from_f64(2.5).bits()), ValueType::Number);
        tr_eq.push(
            IrOp::GuardNumCmp {
                lhs: q1,
                rhs: c_two,
                op: NumCmpOp::Gt,
            },
            ValueType::Unknown,
        );
        let elem = tr_eq.push(IrOp::LoadDenseElem { arr: q2, idx: 1 }, ValueType::Unknown);
        tr_eq.push(IrOp::Return(elem), ValueType::Unknown);
        let (f_eq, _) = compile_trace(&mut exec_mem, &vm, &tr_eq, &mut resolve).unwrap();

        let eq_ok = [
            Value::NULL.bits(),
            Value::from_f64(3.25).bits(),
            Value::from_obj_id(dense_arr).bits(),
        ];
        assert_eq!(
            unsafe {
                f_eq(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::UNDEFINED.bits(),
                    eq_ok.as_ptr(),
                    3,
                )
            },
            Value::from_int(22).bits()
        );
        // f64 GuardNumCmp false -> deopt!
        let eq_bad_cmp = [
            Value::NULL.bits(),
            Value::from_f64(1.5).bits(),
            Value::from_obj_id(dense_arr).bits(),
        ];
        assert_eq!(
            unsafe {
                f_eq(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::UNDEFINED.bits(),
                    eq_bad_cmp.as_ptr(),
                    3,
                )
            },
            APEX_DEOPT_BITS
        );
        // LoadDenseElem OOB -> deopt!
        let short_arr = vm.heap.alloc_array_from_slice(&[Value::from_int(1)]);
        let hole_arr = vm
            .heap
            .alloc_array_from_slice(&[Value::from_int(1), Value::EMPTY]);
        vm.sync_jit_ptrs();
        for bad_arr in [short_arr, hole_arr] {
            let eq_bad_arr = [
                Value::NULL.bits(),
                Value::from_f64(3.25).bits(),
                Value::from_obj_id(bad_arr).bits(),
            ];
            assert_eq!(
                unsafe {
                    f_eq(
                        &mut vm as *mut Vm,
                        tbl_main_ptr,
                        Value::UNDEFINED.bits(),
                        eq_bad_arr.as_ptr(),
                        3,
                    )
                },
                APEX_DEOPT_BITS
            );
        }

        // Cross-chunk Dispatch2 via resolve_table!
        let mut tbl_d2 = Box::new(ShapeDispatchTable::new(
            2,
            std::ptr::null_mut(),
            dummy_compile_miss,
        ));
        let tbl_d2_ptr = (&mut *tbl_d2) as *mut ShapeDispatchTable;
        let o2 = vm.heap.alloc_literal_obj(sh1, &[Value::from_int(100)]);
        vm.sync_jit_ptrs();

        let mut tr_d2_callee = ApexTrace::new(
            2,
            EntryKey::Arg0ExactObjArg1PlainShape {
                arg0_oid: o1,
                arg1_shape: sh1,
            },
            2,
        );
        let d2a = tr_d2_callee.push(IrOp::LoadArg(0), ValueType::PlainObj(sh1));
        let d2b = tr_d2_callee.push(IrOp::LoadArg(1), ValueType::PlainObj(sh1));
        let d2va = tr_d2_callee.push(IrOp::LoadSlot { obj: d2a, slot: 0 }, ValueType::Int);
        let d2vb = tr_d2_callee.push(IrOp::LoadSlot { obj: d2b, slot: 0 }, ValueType::Int);
        let d2sum = tr_d2_callee.push(
            IrOp::AddNum {
                lhs: d2va,
                rhs: d2vb,
            },
            ValueType::Number,
        );
        tr_d2_callee.push(IrOp::Return(d2sum), ValueType::Number);
        let mut resolve2 = |c: u32| -> *mut ShapeDispatchTable {
            if c == 2 {
                tbl_d2_ptr
            } else {
                tbl_main_ptr
            }
        };
        let (f_d2_callee, _) =
            compile_trace(&mut exec_mem, &vm, &tr_d2_callee, &mut resolve2).unwrap();
        tbl_d2.insert(sh1, o1, f_d2_callee);

        let mut tr_d2_caller = ApexTrace::new(0, EntryKey::Arg0PlainShape(sh1), 2);
        let c0 = tr_d2_caller.push(IrOp::LoadArg(0), ValueType::PlainObj(sh1));
        let c1 = tr_d2_caller.push(IrOp::LoadArg(1), ValueType::PlainObj(sh1));
        let d2res = tr_d2_caller.push(
            IrOp::Dispatch2 {
                target_chunk: 2,
                arg0: c0,
                arg1: c1,
            },
            ValueType::Unknown,
        );
        tr_d2_caller.push(IrOp::Return(d2res), ValueType::Unknown);
        let (f_d2_caller, _) =
            compile_trace(&mut exec_mem, &vm, &tr_d2_caller, &mut resolve2).unwrap();
        let d2_args = [Value::from_obj_id(o1).bits(), Value::from_obj_id(o2).bits()];
        assert_eq!(
            unsafe {
                f_d2_caller(
                    &mut vm as *mut Vm,
                    tbl_main_ptr,
                    Value::UNDEFINED.bits(),
                    d2_args.as_ptr(),
                    2,
                )
            },
            Value::from_int(133).bits()
        );
    }
}

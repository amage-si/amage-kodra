//! Deegen-style Direct x86-64 Template Baseline JIT compiler (`kodra-baseline`).
//!
//! Compiles Kodra register bytecode in a single linear pass (~2–15 µs/chunk) directly to
//! System V AMD64 machine code with:
//! - Complete bytecode opcode coverage (try/catch, rest params, closures with captured locals,
//!   spreads, classes, iterators, bitwise/BigInt, delete/in/instanceof/pow).
//! - Inline `TAG_INT` fast paths for arithmetic, bitwise, comparisons, and fused `*JumpFalse`.
//! - 2-way runtime Inline Caches for `GetProp` (inline + overflow + prototype) & `SetProp`.
//! - Fast inline dense-array `GetElem`, `SetElem`, and `GetLength`.
//! - Direct native `Call` & `CallThis` dispatch via `vm.jit_entries_ptr` & `vm.jit_entry_flags_ptr`.
//! - Prologue & backedge Tier-2 Cranelift promotion via `vm.jit_tier_counters_ptr`.
//! - Onda 4 sandbox interrupt polling and transient GC-safepoint exits on loop backedges.

use crate::exec_mem::ExecMem;
use crate::gen_compiler::{
    BaselineGenCode, BaselineGenFn, GenChunkPlan, GEN_STATUS_AWAIT, GEN_STATUS_BAILOUT,
    GEN_STATUS_EXCEPTION, GEN_STATUS_RETURN, GEN_STATUS_TAIL_YIELD, GEN_STATUS_YIELD,
};
use crate::helpers::{
    baseline_add_slow, baseline_async_await, baseline_bit_op, baseline_call_ic_resolve_native,
    baseline_concat_str, baseline_construct_fill_ic, baseline_create_closure_arrow_no_uv,
    baseline_create_closure_with_cells, baseline_define_global_hoist, baseline_define_prop,
    baseline_eq_checked, baseline_gen_call_yield_star_fill_ic, baseline_gen_flush_cells,
    baseline_gen_fused_inline_bailout, baseline_gen_fused_inline_tail_attach,
    baseline_gen_fused_inline_yield, baseline_gen_load_cells, baseline_gen_yield_star,
    baseline_get_prop_fill_ic, baseline_get_prop_fill_ic_unwindable, baseline_get_str_elem_fill_ic,
    baseline_get_super_prop, baseline_gt_checked, baseline_gte_checked, baseline_iter_close,
    baseline_iter_close_abrupt_preserving_exc,
    baseline_iter_init, baseline_iter_init_warm, baseline_iter_next, baseline_load_str_const_cached,
    baseline_load_super_ctor, baseline_load_super_proto, baseline_lt_checked, baseline_lte_checked,
    baseline_materialize_fast_iter, baseline_record_call_feedback, baseline_resolve_obj_lit_shape,
    baseline_set_global, baseline_set_prop_fill_ic, baseline_set_prop_fill_ic_unwindable,
    baseline_set_str_elem_fill_ic,
    baseline_str_char_at_method, baseline_str_switch_init, baseline_super_call_direct,
    baseline_super_call_spread,
    baseline_throw_const_assign, baseline_throw_derived_return_type, baseline_throw_stack_overflow,
    baseline_throw_super_twice, baseline_throw_tdz, baseline_throw_this_uninit, baseline_to_number,
    baseline_wrap_promise, register_gen_entry, CallIcCell, FusedYsIcCell, GenRegToken,
    ObjLitIcCell, PropIcCell, SetPropIcCell, SetStrElemIcCell, StrConstCell, StrElemIcCell,
    StrIterCleanCell, StrSwitchCell, AWAIT_STATUS_SUSPEND, CALL_IC_FLAG_JS_SAFE_THIS,
    CALL_IC_FLAG_JS_SLOPPY_OBJ_THIS, CALL_IC_FLAG_NATIVE, FUSED_YS_BAILOUT_AT_YS,
    FUSED_YS_FALLBACK, FUSED_YS_FLAG_HAS_MASKS, FUSED_YS_FLAG_STRICT_OR_ARROW, FUSED_YS_YIELD,
    GET_PROP_KIND_FLAGS_MASK, INLINE_YS_MAX_REGS, SET_PROP_KIND_FLAGS_MASK,
    STRING_PROTO_SENTINEL_SHAPE, YS_STATUS_BAILOUT, YS_STATUS_YIELD,
};
use crate::x64::{Assembler, Cc, Label, Reg, Xmm};
use kodra_ast::atoms;
use kodra_bytecode::{Chunk, Constant, Op};
use kodra_diag::JitTier;
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, JsObject, JsStr, ObjKind, UpvalueState, STR_INTERN_MAX_LEN,
};
use kodra_vm::jit_fastpaths::{
    jit_gc_safepoint_flush_cells, jit_gc_safepoint_flush_handlers, jit_gc_safepoint_prepare,
    jit_gc_unwind_call_prepare, jit_gen_should_bail_nested_gc, jit_instanceof_fill_ic,
    jit_new_array_fast, jit_object_spread_fast, jit_str_char_code_at_method_fast,
    JIT_GC_SAFEPOINT_BITS,
};
use kodra_vm::jit_v06_helpers;
use kodra_vm::{
    jit_helpers, ConstructIcCell, InstanceofIcCell, JitCompileOutcome, JitFn, PropStubEntry, Value,
    Vm, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT,
    PROP_STUB_MISSING, TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR, VM_ARRAY_ITER_CLEAN_EPOCH_OFF,
    VM_ASCII_CHAR_SIDS_PTR_OFF, VM_DIRTY_CARDS_PTR_OFF, VM_GC_UNWIND_GEN_CALL_DST_OFF,
    VM_NURSERY_CUR_OFF, VM_NURSERY_END_OFF,
};

/// Compile-time detection of `kodra_vm::prop_stub_index` layout:
/// - `false` (1-way `h & 0xFFF` or 2-way `h & 0xFFE`): probing `idx` then `idx ^ 1` hits BOTH
///   ways cleanly across 1-way and 2-way even/odd sets with zero mismatch!
/// - `true` (2-way shifted `(h & 0x7FF) << 1`): probing `way0 = (h & 0x7FF) << 1` then `way0 | 1`
///   hits BOTH ways cleanly!
const PROP_STUB_SHIFTED_2WAY: bool = kodra_vm::prop_stub_index(0, 1) == 2;

// ============================================================================
// Compile-time ABI layout verification (never hardcode unverified offsets!)
// ============================================================================

const VM_OBJECTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, objects_ptr) as i32;
const VM_GLOBAL_SLOTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, global_slots_ptr) as i32;
const VM_ARRAY_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, array_headers_ptr) as i32;
const VM_GLOBAL_SLOTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, global_slots_len) as i32;
const VM_OVERFLOW_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, overflow_headers_ptr) as i32;
const VM_PROTO_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;
const VM_JIT_ENTRIES_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_ptr) as i32;
const VM_JIT_ENTRIES_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_len) as i32;
const VM_JIT_CLOSURE_OBJ_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_obj) as i32;
const VM_JIT_CLOSURE_UV_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
const VM_JIT_ACTIVE_GEN_GID_OFF: i32 = std::mem::offset_of!(Vm, jit_active_gen_gid) as i32;
const VM_PENDING_EXCEPTION_BITS_OFF: i32 = std::mem::offset_of!(Vm, pending_exception_bits) as i32;
const VM_UPVALUES_PTR_OFF: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
const VM_CLOSURE_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const VM_REGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;
const VM_JIT_DEPTH_OFF: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
const VM_EFFECTIVE_MAX_CALL_DEPTH_OFF: i32 =
    std::mem::offset_of!(Vm, effective_max_call_depth) as i32;
const VM_INTERRUPT_WORD_PTR_OFF: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
const VM_GC_REQUESTED_OFF: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
const VM_JIT_ENTRY_FLAGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entry_flags_ptr) as i32;
const VM_JIT_TIER_COUNTERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_tier_counters_ptr) as i32;
const VM_TOTAL_GC_RUNS_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, total_gc_runs)) as i32;
const VM_JIT_FREE_BUF_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_ptr) as i32;
const VM_JIT_FREE_BUF_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_len) as i32;
const VM_CURRENT_NEW_TARGET_OFF: i32 = std::mem::offset_of!(Vm, current_new_target) as i32;
const VM_TYPEOF_STR_BITS_OFF: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
const VM_STRINGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
const VM_HAS_SPARSE_ARRAYS_OFF: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
const VM_IC_VALID_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, ic_valid_epoch) as i32;
const VM_INSTANCE_ID_OFF: i32 = std::mem::offset_of!(Vm, vm_instance_id) as i32;
const VM_CKPT_DELTA_OFF: i32 = std::mem::offset_of!(Vm, ckpt_delta_restores) as i32;
const VM_CKPT_FULL_OFF: i32 = std::mem::offset_of!(Vm, ckpt_full_restores) as i32;
const VM_PROP_STUB_CACHE_PTR_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_cache_ptr) as i32;
const VM_PROP_STUB_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_epoch) as i32;
const VM_PLAIN_ROOT_SHAPE_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, plain_root_shape)) as i32;
const VM_ARRAY_ROOT_SHAPE_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, array_root_shape)) as i32;

const _: () = assert!(VM_OBJECTS_PTR_OFF == 0);
const _: () = assert!(std::mem::offset_of!(Vm, objects_len) == 8);
const _: () = assert!(std::mem::offset_of!(Vm, pending_exception_bits) == 16);
const _: () = assert!(VM_GLOBAL_SLOTS_PTR_OFF == 24);
const _: () = assert!(VM_ARRAY_HEADERS_PTR_OFF == 32);
const _: () = assert!(VM_GLOBAL_SLOTS_LEN_OFF == 40);
const _: () = assert!(VM_OVERFLOW_HEADERS_PTR_OFF == 48);
const _: () = assert!(VM_PROTO_EPOCH_OFF == 56);
const _: () = assert!(VM_JIT_ENTRIES_PTR_OFF == 64);
const _: () = assert!(VM_JIT_ENTRIES_LEN_OFF == 72);
const _: () = assert!(VM_NURSERY_CUR_OFF == std::mem::offset_of!(Vm, nursery_cur));
const _: () = assert!(VM_NURSERY_END_OFF == std::mem::offset_of!(Vm, nursery_end));
const _: () = assert!(VM_DIRTY_CARDS_PTR_OFF == std::mem::offset_of!(Vm, dirty_cards_ptr));

const _: () = assert!(std::mem::size_of::<JsObject>() == 64);
const _: () = assert!(std::mem::offset_of!(JsObject, shape) == 0);
const _: () = assert!(std::mem::offset_of!(JsObject, kind) == 4);
const _: () = assert!(std::mem::offset_of!(JsObject, flags) == 5);
const _: () = assert!(std::mem::offset_of!(JsObject, slot_len) == 6);
const _: () = assert!(std::mem::offset_of!(JsObject, extra) == 8);
const _: () = assert!(std::mem::offset_of!(JsObject, overflow) == 12);
const _: () = assert!(std::mem::offset_of!(JsObject, inline_slots) == 16);
const _: () = assert!(ObjKind::Plain as u8 == 0);
const _: () = assert!(ObjKind::Array as u8 == 1);
const _: () = assert!(ObjKind::Closure as u8 == 2);
const _: () = assert!(ObjKind::NativeFn as u8 == 3);
const _: () = assert!(ObjKind::BoundFn as u8 == 4);
const _: () = assert!(ObjKind::Proxy as u8 == 16);
const _: () = assert!(ObjKind::ModuleNamespace as u8 == 20);

const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);
const _: () = assert!(std::mem::offset_of!(ClosureHeader, chunk_idx) == 0);
const _: () = assert!(std::mem::offset_of!(ClosureHeader, uv_ptr) == 8);

const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);
const _: () = assert!(std::mem::offset_of!(ArrayHeader, ptr) == 0);
const _: () = assert!(std::mem::offset_of!(ArrayHeader, len) == 8);

const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);
const _: () = assert!(std::mem::size_of::<JsStr>() == 24);

const _: () = assert!(std::mem::size_of::<PropStubEntry>() == 16);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, shape_id) == 0);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, atom_id) == 4);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, enc) == 8);
const _: () = assert!(std::mem::offset_of!(PropStubEntry, proto_oid) == 12);

const _: () = assert!(std::mem::size_of::<InstanceofIcCell>() == 24);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, lhs_shape) == 0);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, rhs_oid) == 4);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, target_proto) == 8);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, result) == 12);
const _: () = assert!(std::mem::offset_of!(InstanceofIcCell, epoch) == 16);

const _: () = assert!(std::mem::size_of::<ConstructIcCell>() == 24);
const _: () = assert!(CALL_IC_FLAG_JS_SAFE_THIS == 0);
const _: () = assert!(CALL_IC_FLAG_JS_SLOPPY_OBJ_THIS == 1);
const _: () = assert!(CALL_IC_FLAG_NATIVE == 0x8000_0000);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, ctor_oid) == 0);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, instance_shape) == 4);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, ctor_chunk_idx) == 8);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, direct_ok) == 12);
const _: () = assert!(std::mem::offset_of!(ConstructIcCell, epoch) == 16);

/// Bit 6 of `JsObject.flags` (`kodra_vm::builtins::FLAG_IS_ITERATOR`): distinguishes iterator objects
/// that share `ObjKind::Array` backing from real JS Arrays.
const FLAG_IS_ITERATOR: u8 = 1 << 6;

const TAG_INT_HI: i32 = 0xfff9;
const TAG_PRIM_HI: i32 = 0xfffa;
const TAG_STR_HI: i32 = 0xfffb;
const TAG_OBJ_HI: i32 = 0xfffc;
const TAG_SYM_HI: i32 = 0xfffd;
const TAG_BIGINT_HI: i32 = 0xfffe;

const SET_ELEM_FORBIDDEN_FLAGS: u8 =
    FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META;

// Stack frame fixed header offsets (relative to RSP, which is 16-byte aligned throughout body):
const SAVE_COBJ_OFF: i32 = 0; // saved prev vm.jit_closure_obj (u32)
const SAVE_UVP_OFF: i32 = 8; // saved prev vm.jit_closure_uv_ptr (u64)
const SAVE_DEPTH_OFF: i32 = 16; // saved prev vm.jit_depth (u64)
const TMP_SLOT_OFF: i32 = 24; // scratch u64 (callee / done_out / catch_addr)
const TMP_SLOT2_OFF: i32 = 32; // scratch u64 (recv / err_reg)
const HANDLER_SP_OFF: i32 = 40; // handler stack depth (u64, used iff has_handlers)
const SAVE_NT_OFF: i32 = 48; // saved prev vm.current_new_target (u64)
const TMP_SLOT3_OFF: i32 = 56; // scratch u64 (inst_val in Construct / fn_ptr in Call feedback / finally_rip in exc)
const FINALLY_SP_OFF: i32 = 64; // per-frame pending-finally stack depth (u64, used iff has_finally)
const TMP_SLOT4_OFF: i32 = 72; // scratch u64 (saved_fsp across jit_take_pending_exception in exc_lbl)
const BB_CSE_OFF: i32 = 80; // 4 x u32 basic-block property CSE validity flags (used iff n_bb_cse > 0)
const FIXED_SPILL_BYTES: usize = 96;
// Dedicated spill slots for `CompileMode::Generator` output pointers (zero aliasing with Normal mode!)
const GEN_OUT_PC_OFF: i32 = 96;
const GEN_OUT_DST_OFF: i32 = 104;
const GEN_OUT_STATUS_OFF: i32 = 112;
const GEN_HAS_CELLS_OFF: i32 = 120;
const GEN_FIXED_SPILL_BYTES: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompileMode {
    Normal,
    Generator,
}

/// Process/instance-shared cold out-of-line x86-64 thunks emitted ONCE per `BaselineJit` into
/// `ExecMem`. Dramatically slashes per-chunk Baseline compile time and JIT I-cache footprint by
/// hoisting ~90 cold instructions per `GetProp` site and ~90 cold instructions per `Call`/`CallThis`
/// site into 2 shared routines.
#[derive(Default, Clone, Copy)]
pub(crate) struct BaselineSharedThunks {
    pub get_prop_cold: usize,
    pub call_ic_miss: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BbPropCse {
    None,
    Producer(u8),
    Consumer { src_reg: u16, slot: u8 },
}

/// Reusable scratch buffers kept on `BaselineJit` across chunk compilations (zero per-chunk
/// temporary `Vec` churn across 200+ Baseline compiles).
#[derive(Default)]
pub(crate) struct CompileScratch {
    pub is_jump_target: Vec<bool>,
    pub jt_refs: Vec<u16>,
    pub strict_eq_interned_str_pc: Vec<bool>,
    pub cur_interned_str: Vec<bool>,
    pub dead_visited: Vec<u32>,
    pub dead_stamp: u32,
    pub dead_stack: Vec<usize>,
    pub skip_pc: Vec<bool>,
    pub blocked_pc: Vec<bool>,
    pub pc_labels: Vec<Label>,
    pub fused_call_ys: Vec<bool>,
    pub bb_cse: Vec<BbPropCse>,
}

/// Pinned runtime inline-cache cell pools owned by `BaselineJit`.
/// Every IC family is allocated as 1 contiguous `Box<[Cell]>` arena per chunk to eliminate
/// per-site heap allocations and pack a function's ICs densely into contiguous L1d cache lines.
pub(crate) struct CompileIcStores<'a> {
    pub thunks: &'a mut BaselineSharedThunks,
    pub scratch: &'a mut CompileScratch,
    pub str_iter_clean_cell: *mut StrIterCleanCell,
    pub prop_ics: &'a mut Vec<Box<[PropIcCell]>>,
    pub set_ics: &'a mut Vec<Box<[SetPropIcCell]>>,
    pub str_const_cells: &'a mut Vec<Box<[StrConstCell]>>,
    pub str_elem_ics: &'a mut Vec<Box<[StrElemIcCell]>>,
    pub set_str_elem_ics: &'a mut Vec<Box<[SetStrElemIcCell]>>,
    pub obj_lit_ics: &'a mut Vec<Box<[ObjLitIcCell]>>,
    pub instanceof_ics: &'a mut Vec<Box<[InstanceofIcCell]>>,
    pub construct_ics: &'a mut Vec<Box<[ConstructIcCell]>>,
    pub call_ics: &'a mut Vec<Box<[CallIcCell]>>,
    pub fused_ys_ics: &'a mut Vec<Box<[FusedYsIcCell]>>,
    pub str_switch_cells: &'a mut Vec<Box<[StrSwitchCell]>>,
    pub gen_reg_tokens: &'a mut Vec<GenRegToken>,
}

/// Read a static prototype property slot at compile time strictly as a pure code-layout hint
/// (all runtime shape/epoch/overflow checks remain 100% enforced by the emitted machine code).
#[inline]
fn peek_proto_prop_val(vm: &Vm, proto_oid: u32, slot: u16) -> Option<Value> {
    let pobj = vm.heap.objects.get(proto_oid as usize)?;
    let s = slot as usize;
    if s < INLINE_SLOTS {
        Some(pobj.inline_slots[s])
    } else if pobj.overflow != kodra_vm::heap::NO_OVERFLOW {
        vm.heap
            .overflow_slots
            .get(pobj.overflow as usize)
            .and_then(|ov| ov.get(s - INLINE_SLOTS))
            .copied()
    } else {
        None
    }
}

/// Pure code-layout hint: returns `true` when `atom` resolves to an own `ObjKind::NativeFn` on
/// `vm.heap.string_proto` (e.g. `substr`, `slice`, `substring`, `indexOf`, `charCodeAt`, `split`).
#[inline]
fn is_string_proto_native_method(vm: &Vm, atom: kodra_ast::Atom) -> bool {
    let sp = vm.heap.string_proto;
    if sp == u32::MAX {
        return false;
    }
    let Some(sp_obj) = vm.heap.objects.get(sp as usize) else {
        return false;
    };
    let Some(slot) = vm.heap.shapes.get(sp_obj.shape).lookup(atom) else {
        return false;
    };
    peek_proto_prop_val(vm, sp, slot)
        .and_then(Value::as_obj_id)
        .and_then(|foid| vm.heap.objects.get(foid as usize))
        .is_some_and(|o| o.kind == ObjKind::NativeFn)
}

/// Returns the immortal permanently-GC-rooted `Value::from_str_id(sid).bits()` for `""` (`sid 0`)
/// and single-byte ASCII (`0x00..=0x7F`, `sid 1..=128`), which NEVER move or free across GC or
/// `RequestCheckpoint::restore`.
#[inline(always)]
fn pinned_ascii_str_bits(vm: &Vm, s: &str) -> Option<u64> {
    if s.is_empty() {
        if vm.heap.strings.first().is_some_and(|js| js.is_empty()) {
            return Some(Value::from_str_id(0).bits());
        }
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() == 1 && bytes[0] < 128 {
        let b = bytes[0];
        let sid = vm.heap.ascii_char_sids[b as usize];
        if sid == (b as u32) + 1 {
            return Some(Value::from_str_id(sid).bits());
        }
    }
    None
}

/// Lazily emit the 2 shared cold x86-64 thunks ONCE into `exec_mem`.
fn ensure_shared_thunks(
    exec_mem: &mut ExecMem,
    thunks: &mut BaselineSharedThunks,
) -> Result<BaselineSharedThunks, String> {
    if thunks.call_ic_miss != 0 {
        return Ok(*thunks);
    }

    // ---- Thunk 1: `shared_get_prop_cold_thunk` ----
    // Handles ALL cold `Op::GetProp` paths in one shared routine emitted ONCE per `BaselineJit`:
    // Ways 0..3 (own inline, own overflow, cached proto callable `0x6000_0000`, proto data
    // inline/overflow, negative lookup, direct JIT-to-JIT prototype getter `0xC000_0000`) +
    // megamorphic `PropStubCache` 2-way probe!
    //
    // Entry (`RSP % 16 == 8` via `call r11`):
    //   RBX=vm, R12=objects_ptr, RSI=recv (preserved on miss!), RDX=obj_addr (valid iff R9 !=
    //   STRING_PROTO_SENTINEL_SHAPE), R8=cell_ptr, R9=shape_id (u64 zero-ext), EDI=atom.0 (u64).
    // Returns:
    //   RAX = prop value (or UNDEFINED on negative hit),
    //   RAX = Value::EMPTY.bits() on miss (RSI & R12 preserved -> caller runs `baseline_get_prop_fill_ic`),
    //   RAX = JIT_EXCEPTION_BITS on getter exception / stack overflow (R12 reloaded).
    let get_prop_cold = {
        let mut a = Assembler::with_capacity(768);
        let way_lbls = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        let proto_hits = [
            a.create_label(),
            a.create_label(),
            a.create_label(),
            a.create_label(),
        ];
        let stub_probe = a.create_label();
        let ov_hit = a.create_label();
        let check_proto_epoch = a.create_label();
        let check_proto_data_or_getter = a.create_label();
        let getter_hit = a.create_label();
        let proto_ov = a.create_label();
        let neg_hit = a.create_label();
        let stub_hit = a.create_label();
        let stub_own = a.create_label();
        let stub_ov = a.create_label();
        let ret_miss = a.create_label();
        let do_ovf = a.create_label();

        // Ways 0..3 check
        for w in 0..4 {
            a.bind_label(way_lbls[w]);
            let next = if w < 3 { way_lbls[w + 1] } else { stub_probe };
            a.cmp_rm32(Reg::R9, Reg::R8, (w * 4) as i32);
            a.jcc(Cc::Ne, next);
            a.mov_rm32(Reg::Rcx, Reg::R8, (16 + w * 4) as i32);
            a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
            a.jcc(Cc::Ne, proto_hits[w]);
            a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
            a.ret();
        }

        // Megamorphic PropStubCache 2-way probe (when cell.shapes[3] != u32::MAX)
        a.bind_label(stub_probe);
        a.cmp32_ri(Reg::R9, STRING_PROTO_SENTINEL_SHAPE as i32);
        a.jcc(Cc::E, ret_miss);
        a.cmp_m32_i(Reg::R8, 12, -1); // cell.shapes[3] == u32::MAX?
        a.jcc(Cc::E, ret_miss);
        a.imul32_rri(Reg::Rax, Reg::R9, PROP_STUB_HASH_MULT);
        a.xor32_rr(Reg::Rax, Reg::Rdi);
        // Key in R11 = (atom.0 << 32) | shape_id
        a.mov_rr(Reg::R11, Reg::Rdi);
        a.shl_ri(Reg::R11, 32);
        a.or_rr(Reg::R11, Reg::R9);
        if PROP_STUB_SHIFTED_2WAY {
            a.and32_ri(Reg::Rax, (PROP_STUB_CACHE_MASK >> 1) as i32);
            a.shl_ri(Reg::Rax, 5);
            a.mov_rm64(Reg::R8, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.add_rr(Reg::R8, Reg::Rax);
            a.cmp_rm64(Reg::R11, Reg::R8, 0);
            a.jcc(Cc::E, stub_hit);
            a.add_ri(Reg::R8, 16);
            a.cmp_rm64(Reg::R11, Reg::R8, 0);
            a.jcc(Cc::Ne, ret_miss);
        } else {
            a.and32_ri(Reg::Rax, PROP_STUB_CACHE_MASK as i32);
            a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
            a.mov_rr(Reg::R8, Reg::Rax);
            a.shl_ri(Reg::R8, 4);
            a.add_rr(Reg::R8, Reg::R10);
            a.cmp_rm64(Reg::R11, Reg::R8, 0);
            a.jcc(Cc::E, stub_hit);
            a.xor32_ri(Reg::Rax, 1);
            a.shl_ri(Reg::Rax, 4);
            a.lea_sib(Reg::R8, Reg::R10, Reg::Rax, 1, 0);
            a.cmp_rm64(Reg::R11, Reg::R8, 0);
            a.jcc(Cc::Ne, ret_miss);
        }

        a.bind_label(stub_hit);
        a.mov_rm32(Reg::Rcx, Reg::R8, 8); // enc
        a.mov_rm32(Reg::Rax, Reg::R8, 12); // proto_oid
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, stub_own);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
        a.cmp_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.jcc(Cc::Ne, ret_miss);
        a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, neg_hit);
        a.shl_ri(Reg::Rax, 6);
        a.add_rr(Reg::Rax, Reg::R12);
        a.mov_rr(Reg::Rdx, Reg::Rax);

        a.bind_label(stub_own);
        a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, stub_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 16);
        a.ret();

        a.bind_label(stub_ov);
        a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, ret_miss);
        a.shl_ri(Reg::Rax, 4);
        a.mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::Rax, Reg::R8);
        a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
        a.jcc(Cc::Ae, ret_miss);
        a.mov_rm64(Reg::Rax, Reg::Rax, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
        a.ret();

        // Way 0..3 non-inline dispatch: own overflow vs proto/negative/callable/getter
        for w in 0..4 {
            a.bind_label(proto_hits[w]);
            a.test32_ri(Reg::Rcx, 0x4000_0000);
            a.jcc(Cc::E, ov_hit);
            a.mov_rm32(Reg::Rax, Reg::R8, (32 + w * 4) as i32); // proto_oids[w]
            if w < 3 {
                a.jmp(check_proto_epoch);
            }
        }

        // Shared prototype / negative / cached-callable / direct-getter handler
        a.bind_label(check_proto_epoch);
        a.test32_ri(Reg::Rcx, 0x2000_0000);
        a.jcc(Cc::E, check_proto_data_or_getter);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        a.cmp_rm64(Reg::R9, Reg::R8, 56); // cell.getter_epoch
        a.jcc(Cc::Ne, ret_miss);
        a.mov_r_imm64(Reg::R9, TAG_OBJ);
        a.or_rr(Reg::Rax, Reg::R9);
        a.ret();

        a.bind_label(check_proto_data_or_getter);
        a.test32_rr(Reg::Rcx, Reg::Rcx);
        a.jcc(Cc::S, getter_hit);
        a.mov_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        a.cmp_rm64(Reg::R9, Reg::R8, 48); // cell.epoch
        a.jcc(Cc::Ne, ret_miss);
        a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
        a.jcc(Cc::E, neg_hit);
        a.shl_ri(Reg::Rax, 6);
        a.add_rr(Reg::Rax, Reg::R12); // proto_addr
        a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
        a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.jcc(Cc::Ae, proto_ov);
        a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 16);
        a.ret();

        a.bind_label(proto_ov);
        a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
        a.mov_rm32(Reg::Rdx, Reg::Rax, 12);
        a.cmp32_ri(Reg::Rdx, -1);
        a.jcc(Cc::E, ret_miss);
        a.shl_ri(Reg::Rdx, 4);
        a.mov_rm64(Reg::Rax, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::Rdx, Reg::Rax);
        a.cmp_rm64(Reg::Rcx, Reg::Rdx, 8);
        a.jcc(Cc::Ae, ret_miss);
        a.mov_rm64(Reg::Rdx, Reg::Rdx, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
        a.ret();

        // Own overflow slot load (`RDX` = obj_addr, `ECX` = 0x8000_0000 | ov_idx)
        a.bind_label(ov_hit);
        a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
        a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
        a.cmp32_ri(Reg::Rax, -1);
        a.jcc(Cc::E, ret_miss);
        a.shl_ri(Reg::Rax, 4);
        a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
        a.add_rr(Reg::Rax, Reg::Rdx);
        a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
        a.jcc(Cc::Ae, ret_miss);
        a.mov_rm64(Reg::Rax, Reg::Rax, 0);
        a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
        a.ret();

        a.bind_label(neg_hit);
        a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        a.ret();

        // Direct JIT-to-JIT prototype getter call (`EAX`=getter_oid, `ECX`=0xC000_0000|chunk, `R8`=cell_ptr)
        a.bind_label(getter_hit);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        a.cmp_rm64(Reg::R10, Reg::R8, 56); // cell.getter_epoch
        a.jcc(Cc::Ne, ret_miss);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        a.cmp_m32_i(Reg::R10, 0, 0);
        a.jcc(Cc::Ne, ret_miss);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_DEPTH_OFF);
        a.cmp_rm64(Reg::R10, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
        a.jcc(Cc::Ae, do_ovf);
        a.cmp_ri(Reg::R10, 128);
        a.jcc(Cc::Ae, ret_miss); // conservative direct stack guard -> safe fallback

        a.and32_ri(Reg::Rcx, 0x1FFF_FFFF); // getter_chunk
        a.mov_rm64(Reg::R11, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R11, Reg::R11, Reg::Rcx, 8, 0);
        a.test_rr(Reg::R11, Reg::R11);
        a.jcc(Cc::E, ret_miss);

        a.mov32_rr(Reg::Rdx, Reg::Rax);
        a.shl_ri(Reg::Rdx, 6);
        a.add_rr(Reg::Rdx, Reg::R12);
        a.mov_rm32(Reg::Rdx, Reg::Rdx, 8); // cid
        a.shl_ri(Reg::Rdx, 4);
        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.mov_rm64_sib(Reg::Rdx, Reg::Rcx, Reg::Rdx, 1, 8); // uv_ptr

        // 40-byte aligned mini-frame (`RSP % 16 == 0`)
        a.sub_ri(Reg::Rsp, 40);
        a.mov_mr64(Reg::Rsp, 16, Reg::R10); // saved jit_depth
        a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
        a.mov_mr32(Reg::Rsp, 0, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
        a.mov_mr64(Reg::Rsp, 8, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
        a.mov_mr64(Reg::Rsp, 24, Reg::Rcx);

        a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
        a.mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);
        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdx);
        a.add_ri(Reg::R10, 1);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::R10);

        // SysV direct call: fn_ptr(vm: rdi, this: rsi, args: 0, argc: 0)
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.xor32_rr(Reg::Rcx, Reg::Rcx);
        a.call_r(Reg::R11);

        a.mov_rm64(Reg::Rcx, Reg::Rsp, 16);
        a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
        a.mov_rm32(Reg::Rdx, Reg::Rsp, 0);
        a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 8);
        a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::Rsp, 24);
        a.mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.add_ri(Reg::Rsp, 40);
        a.ret();

        a.bind_label(ret_miss);
        a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
        a.ret();

        a.bind_label(do_ovf);
        a.sub_ri(Reg::Rsp, 40);
        a.mov_rr(Reg::Rdi, Reg::Rbx);
        a.call_abs(baseline_throw_stack_overflow as *const () as usize);
        a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
        a.add_ri(Reg::Rsp, 40);
        a.ret();

        let bytes = a.finish()?;
        exec_mem.emit_code(&bytes)? as usize
    };

    // ---- Thunk 3: `shared_call_ic_miss_thunk` (pure leaf) ----
    // Entry: RBX=vm, R12=objects_ptr, RAX=callee_bits, RSI=this_bits, R8=cell_ptr, EDI=is_method (0/1).
    // Preserves RAX, RSI, R8, RBX, R12 on ALL return paths!
    // Returns:
    //   R10 != 0 => JS closure hit/fill: R10=fn_ptr, R9=c_chunk, R11=uv_ptr.
    //   R10 == 0, EDX == 1 => ObjKind::NativeFn candidate.
    //   R10 == 0, EDX == 0 => slow_call.
    let call_ic_miss = {
        let mut a = Assembler::with_capacity(384);
        let check_native = a.create_label();
        let ret_slow = a.create_label();
        let recv_ok = a.create_label();
        let reset_cell = a.create_label();
        let latch_mega = a.create_label();
        let write_way0 = a.create_label();
        let skip_late_fb = a.create_label();
        let ret_hit = a.create_label();

        a.mov_rr(Reg::Rcx, Reg::Rax);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, ret_slow);

        a.mov32_rr(Reg::R10, Reg::Rax); // oid
        a.shl_ri(Reg::R10, 6);
        a.add_rr(Reg::R10, Reg::R12); // &objects[oid]
        a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
        a.jcc(Cc::Ne, check_native);

        a.mov_rm32(Reg::Rcx, Reg::R10, 8); // cid
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        a.shl_ri(Reg::Rcx, 4);
        a.add_rr(Reg::R10, Reg::Rcx);
        a.mov_rm32(Reg::R9, Reg::R10, 0); // c_chunk
        a.mov_rm64(Reg::R11, Reg::R10, 8); // uv_ptr

        a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        a.jcc(Cc::Ae, ret_slow);

        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
        a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
        a.test32_ri(
            Reg::Rdx,
            (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
        );
        a.jcc(Cc::Ne, ret_slow);
        a.test32_ri(
            Reg::Rdx,
            (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
        );
        a.setcc_zext(Cc::E, Reg::Rdx); // 0 = safe_this, 1 = sloppy_obj_this
        a.test32_rr(Reg::Rdx, Reg::Rdx);
        a.jcc(Cc::E, recv_ok);
        a.test32_rr(Reg::Rdi, Reg::Rdi); // is_method == 0 -> sloppy non-method must go slow!
        a.jcc(Cc::E, ret_slow);
        a.mov_rr(Reg::Rcx, Reg::Rsi);
        a.shr_ri(Reg::Rcx, 48);
        a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        a.jcc(Cc::Ne, ret_slow);

        a.bind_label(recv_ok);
        a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
        a.test_rr(Reg::R10, Reg::R10);
        a.jcc(Cc::E, ret_slow);

        a.cmp_m8_i(Reg::R8, 57, 0); // cell.mega
        a.jcc(Cc::Ne, ret_hit);

        a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        a.cmp_rm64(Reg::Rcx, Reg::R8, 0); // cell.gc_gen
        a.jcc(Cc::Ne, reset_cell);

        a.cmp_m32_i(Reg::R8, 60, 6);
        a.jcc(Cc::Ae, latch_mega);
        a.add_m8_i(Reg::R8, 60, 1);

        a.cmp_m32_i(Reg::R8, 60, 5);
        a.jcc(Cc::Ae, skip_late_fb);
        a.cmp_m8_i(Reg::R8, 56, 4);
        a.jcc(Cc::Ne, skip_late_fb);
        a.add_m8_i(Reg::R8, 56, 0xFF);
        a.bind_label(skip_late_fb);

        a.mov_rm64(Reg::Rcx, Reg::R8, 8);
        a.mov_mr64(Reg::R8, 32, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 16);
        a.mov_mr64(Reg::R8, 40, Reg::Rcx);
        a.mov_rm64(Reg::Rcx, Reg::R8, 24);
        a.mov_mr64(Reg::R8, 48, Reg::Rcx);
        a.jmp(write_way0);

        a.bind_label(latch_mega);
        a.mov_mi64_sext(Reg::R8, 0, -1);
        a.add_m8_i(Reg::R8, 57, 1);
        a.ret();

        a.bind_label(reset_cell);
        a.mov_mr64(Reg::R8, 0, Reg::Rcx);
        a.mov_mi32(Reg::R8, 60, 1);
        a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
        a.mov_mr64(Reg::R8, 32, Reg::Rcx);

        a.bind_label(write_way0);
        a.mov_mr64(Reg::R8, 8, Reg::Rax);
        a.mov_mr64(Reg::R8, 16, Reg::R11);
        a.mov_mr32(Reg::R8, 24, Reg::R9);
        a.mov_mr32(Reg::R8, 28, Reg::Rdx);
        a.bind_label(ret_hit);
        a.ret();

        a.bind_label(check_native);
        a.cmp_m8_i(Reg::R10, 4, ObjKind::NativeFn as u8);
        a.jcc(Cc::Ne, ret_slow);
        a.xor32_rr(Reg::R10, Reg::R10);
        a.mov_r_imm32(Reg::Rdx, 1);
        a.ret();

        a.bind_label(ret_slow);
        a.xor32_rr(Reg::R10, Reg::R10);
        a.xor32_rr(Reg::Rdx, Reg::Rdx);
        a.ret();

        let bytes = a.finish()?;
        exec_mem.emit_code(&bytes)? as usize
    };

    *thunks = BaselineSharedThunks {
        get_prop_cold,
        call_ic_miss,
    };
    Ok(*thunks)
}

#[derive(Clone, Debug)]
struct IntSwitchPlan {
    disc_reg: u16,
    min_val: i32,
    max_val: i32,
    default_pc: usize,
    targets: Vec<usize>,
}

/// O(1) zero-memory-load jump table for switches whose case labels are ALL immortal pinned ASCII
/// strings (`""` -> sid `0`, 1-byte ASCII `0x00..=0x7F` -> sid `1..=128`).
#[derive(Clone, Debug)]
struct AsciiCharSwitchPlan {
    disc_reg: u16,
    min_sid: u32,
    default_pc: usize,
    targets: Vec<usize>,
}

#[derive(Clone, Debug)]
struct StrSwitchPlan {
    disc_reg: u16,
    default_pc: usize,
    const_indices: Vec<u32>,
    targets: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
enum FusedConstCmp {
    StrStrictEqJump {
        const_idx: u32,
        other_reg: u16,
        tmp_reg: u16,
        cmp_reg: u16,
        target: usize,
        is_neq: bool,
        span: u8,
    },
    StrStrictEqVal {
        const_idx: u32,
        other_reg: u16,
        tmp_reg: u16,
        dst: u16,
        is_neq: bool,
    },
    IntCmpJump {
        imm: i32,
        other_reg: u16,
        tmp_reg: u16,
        target: usize,
        op: Op,
        imm_on_lhs: bool,
    },
    IntStrictEqJump {
        imm: i32,
        other_reg: u16,
        tmp_reg: u16,
        cmp_reg: u16,
        target: usize,
        is_neq: bool,
        span: u8,
    },
}

struct BaselineFastPlan {
    is_jump_target: Vec<bool>,
    strict_eq_interned_str_pc: Vec<bool>,
    int_switches: Vec<Option<IntSwitchPlan>>,
    ascii_switches: Vec<Option<AsciiCharSwitchPlan>>,
    str_switches: Vec<Option<StrSwitchPlan>>,
    fused_const_cmp: Vec<Option<FusedConstCmp>>,
    skip_pc: Vec<bool>,
    n_str_switches: usize,
    bb_cse: Vec<BbPropCse>,
    n_bb_cse: usize,
}

/// Fast single-pass bytecode analyzer for `kodra-baseline` (`Normal` & `Generator`):
/// 1. Computes `is_jump_target` for basic-block boundaries (reusing `CompileScratch`).
/// 2. Tracks per-BB `<= STR_INTERN_MAX_LEN` interned `Constant::Str` registers so `StrictEq`/`StrictNeq`/
///    `StrictEqJumpFalse`/`StrictNeqJumpFalse` emit a 1-instruction `cmp rax, rdx`!
/// 3. Detects O(1) pinned-ASCII-char `switch` direct jump tables (`>= 3` cases, ZERO memory loads!),
///    O(1) interned-string `switch` chains (`>= 4` cases), and dense integer `switch` chains (`>= 6`
///    cases, span `<= 256`) with strictly forward exits and dead scratch registers!
fn analyze_baseline_fast_paths(
    vm: &Vm,
    chunk: &Chunk,
    frame_regs: usize,
    has_captured_locals: bool,
    captured_locals: &[bool],
    blocked_pc: &[bool],
    scratch: &mut CompileScratch,
) -> BaselineFastPlan {
    let code = &chunk.code;
    let code_len = code.len();
    let mut is_jump_target = std::mem::take(&mut scratch.is_jump_target);
    is_jump_target.clear();
    is_jump_target.resize(code_len, false);
    let mut jt_refs = std::mem::take(&mut scratch.jt_refs);
    jt_refs.clear();
    jt_refs.resize(code_len, 0);
    let mut strict_eq_count = 0usize;
    for ins in code {
        match ins.op {
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                let t = ins.get_u32() as usize;
                if t < code_len {
                    is_jump_target[t] = true;
                    jt_refs[t] = jt_refs[t].saturating_add(1);
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse => {
                let t = ins.b as usize;
                if t < code_len {
                    is_jump_target[t] = true;
                    jt_refs[t] = jt_refs[t].saturating_add(1);
                }
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                strict_eq_count += 1;
                let t = ins.b as usize;
                if t < code_len {
                    is_jump_target[t] = true;
                    jt_refs[t] = jt_refs[t].saturating_add(1);
                }
            }
            Op::StrictEq | Op::StrictNeq => {
                strict_eq_count += 1;
            }
            Op::PushHandler => {
                if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                    is_jump_target[ins.a as usize] = true;
                    jt_refs[ins.a as usize] = jt_refs[ins.a as usize].saturating_add(1);
                }
                if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                    is_jump_target[ins.b as usize] = true;
                    jt_refs[ins.b as usize] = jt_refs[ins.b as usize].saturating_add(1);
                }
            }
            _ => {}
        }
    }
    let has_strict_eq = strict_eq_count > 0;

    let is_cap = |r: u16| -> bool {
        has_captured_locals && captured_locals.get(r as usize).copied().unwrap_or(false)
    };
    let is_blocked = |p: usize| -> bool { blocked_pc.get(p).copied().unwrap_or(false) };

    // 1. Per-BB interned-string tracking for 1-instruction `StrictEq`/`StrictNeq`/`JumpFalse`
    let mut strict_eq_interned_str_pc = std::mem::take(&mut scratch.strict_eq_interned_str_pc);
    strict_eq_interned_str_pc.clear();
    if has_strict_eq && frame_regs > 0 {
        strict_eq_interned_str_pc.resize(code_len, false);
        scratch.cur_interned_str.clear();
        scratch.cur_interned_str.resize(frame_regs, false);
        let cur_interned_str = &mut scratch.cur_interned_str;
        for (pc, &ins) in code.iter().enumerate() {
            if is_jump_target[pc] {
                cur_interned_str.fill(false);
            }
            match ins.op {
                Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                    let a_ok = (ins.dst as usize) < frame_regs
                        && !is_cap(ins.dst)
                        && cur_interned_str[ins.dst as usize];
                    let b_ok = (ins.a as usize) < frame_regs
                        && !is_cap(ins.a)
                        && cur_interned_str[ins.a as usize];
                    if a_ok || b_ok {
                        strict_eq_interned_str_pc[pc] = true;
                    }
                }
                Op::StrictEq | Op::StrictNeq => {
                    let a_ok = (ins.a as usize) < frame_regs
                        && !is_cap(ins.a)
                        && cur_interned_str[ins.a as usize];
                    let b_ok = (ins.b as usize) < frame_regs
                        && !is_cap(ins.b)
                        && cur_interned_str[ins.b as usize];
                    if a_ok || b_ok {
                        strict_eq_interned_str_pc[pc] = true;
                    }
                }
                _ => {}
            }
            match ins.op {
                Op::LoadConst => {
                    let d = ins.dst as usize;
                    if d < frame_regs {
                        cur_interned_str[d] = !is_cap(ins.dst)
                            && matches!(
                                chunk.consts.get(ins.get_u32() as usize),
                                Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN
                            );
                    }
                }
                Op::Move => {
                    let d = ins.dst as usize;
                    let a = ins.a as usize;
                    if d < frame_regs {
                        cur_interned_str[d] =
                            !is_cap(ins.dst) && a < frame_regs && !is_cap(ins.a) && cur_interned_str[a];
                    }
                }
                Op::Yield | Op::YieldStar | Op::Await => {
                    cur_interned_str.fill(false);
                }
                Op::Jump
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
                | Op::ReturnUndefined
                | Op::Throw
                | Op::SetGlobal
                | Op::DefineGlobal
                | Op::SetUpvalue
                | Op::SetProp
                | Op::DefineProp
                | Op::SetElem
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread
                | Op::IterClose
                | Op::PushHandler
                | Op::PopHandler
                | Op::EndFinally
                | Op::CloseUpvalues
                | Op::RequireObjectCoercible => {}
                Op::IterNext => {
                    if (ins.dst as usize) < frame_regs {
                        cur_interned_str[ins.dst as usize] = false;
                    }
                    if (ins.b as usize) < frame_regs {
                        cur_interned_str[ins.b as usize] = false;
                    }
                }
                _ => {
                    if (ins.dst as usize) < frame_regs {
                        cur_interned_str[ins.dst as usize] = false;
                    }
                }
            }
        }
    }

    // Reusable zero-alloc DFS scratch for dead-register checks across the whole chunk!
    let dead_visited = &mut scratch.dead_visited;
    let dead_stamp = &mut scratch.dead_stamp;
    let dead_stack = &mut scratch.dead_stack;

    // 2. O(1) Pinned-ASCII, Interned-String & Dense Integer `switch` jump-table detection
    let mut int_switches: Vec<Option<IntSwitchPlan>> = Vec::new();
    let mut ascii_switches: Vec<Option<AsciiCharSwitchPlan>> = Vec::new();
    let mut str_switches: Vec<Option<StrSwitchPlan>> = Vec::new();
    let mut skip_pc = std::mem::take(&mut scratch.skip_pc);
    skip_pc.clear();
    let mut n_str_switches = 0usize;

    if strict_eq_count >= 3 && code_len >= 6 {
        let mut pc = 0usize;
        while pc + 5 < code_len {
            if is_blocked(pc) {
                pc += 1;
                continue;
            }
            let first = code[pc];
            let (is_int_kind, is_str_kind) = match first.op {
                Op::LoadInt => (true, false),
                Op::LoadConst => match chunk.consts.get(first.get_u32() as usize) {
                    Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN => (false, true),
                    _ => (false, false),
                },
                _ => (false, false),
            };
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
                if (cur > pc && is_jump_target[cur]) || is_blocked(cur) || is_blocked(cur + 1) {
                    break;
                }
                let i0 = code[cur];
                let (tmp, key_int, key_str) = if is_int_kind && i0.op == Op::LoadInt {
                    (i0.dst, Some(i0.get_i32()), None)
                } else if is_str_kind && i0.op == Op::LoadConst {
                    let ci = i0.get_u32();
                    match chunk.consts.get(ci as usize) {
                        Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN => {
                            (i0.dst, None, Some(ci))
                        }
                        _ => break,
                    }
                } else {
                    break;
                };
                if is_jump_target[cur + 1] {
                    break;
                }
                let i1 = code[cur + 1];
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
                        && !is_blocked(cur + 2)
                    {
                        let i2 = code[cur + 2];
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
                && !is_blocked(cur)
                && code[cur].op == Op::Jump
            {
                (code[cur].get_u32() as usize, cur + 1)
            } else {
                (cur, cur)
            };

            let mut valid_exits = |tgts: &[usize]| -> bool {
                // Strictly forward exits guarantee zero bypassed backedge checks!
                if default_pc < chain_end_pc || default_pc >= code_len {
                    return false;
                }
                for &t in tgts {
                    if t < chain_end_pc || t >= code_len {
                        return false;
                    }
                }
                for &sr in &scratch_regs {
                    if (sr as usize) >= frame_regs || is_cap(sr) {
                        return false;
                    }
                    if !is_reg_dead_from_gen_buf(
                        chunk,
                        default_pc,
                        sr,
                        dead_visited,
                        dead_stamp,
                        dead_stack,
                        128,
                    ) {
                        return false;
                    }
                    for &t in tgts {
                        if !is_reg_dead_from_gen_buf(
                            chunk,
                            t,
                            sr,
                            dead_visited,
                            dead_stamp,
                            dead_stack,
                            128,
                        ) {
                            return false;
                        }
                    }
                }
                true
            };

            if is_int_kind && int_cases.len() >= 6 {
                let dr = disc_reg.unwrap();
                let min_v = int_cases.iter().map(|&(k, _)| k).min().unwrap();
                let max_v = int_cases.iter().map(|&(k, _)| k).max().unwrap();
                let span_i64 = (max_v as i64) - (min_v as i64) + 1;
                let tgts_only: Vec<usize> = int_cases.iter().map(|&(_, t)| t).collect();
                if (6..=256).contains(&span_i64)
                    && (int_cases.len() * 4) >= (span_i64 as usize)
                    && valid_exits(&tgts_only)
                {
                    let span = span_i64 as usize;
                    let mut targets = vec![default_pc; span];
                    let mut seen = vec![false; span];
                    for &(k, tgt) in &int_cases {
                        let idx = ((k as i64) - (min_v as i64)) as usize;
                        if !seen[idx] {
                            seen[idx] = true;
                            targets[idx] = tgt;
                        }
                    }
                    if int_switches.is_empty() {
                        int_switches.resize(code_len, None);
                    }
                    if skip_pc.is_empty() {
                        skip_pc.resize(code_len, false);
                    }
                    int_switches[pc] = Some(IntSwitchPlan {
                        disc_reg: dr,
                        min_val: min_v,
                        max_val: max_v,
                        default_pc,
                        targets,
                    });
                    for sp in (pc + 1)..chain_end_pc {
                        skip_pc[sp] = true;
                    }
                    pc = chain_end_pc;
                    continue;
                }
            } else if is_str_kind && str_cases.len() >= 3 {
                let dr = disc_reg.unwrap();
                let mut uniq_cis: Vec<u32> = Vec::with_capacity(str_cases.len());
                let mut uniq_tgts: Vec<usize> = Vec::with_capacity(str_cases.len());
                let mut all_pinned_ascii = true;
                let mut pinned_sids: Vec<u32> = Vec::with_capacity(str_cases.len());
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
                        if all_pinned_ascii {
                            if let Some(bits) = pinned_ascii_str_bits(vm, s) {
                                pinned_sids.push(bits as u32);
                            } else {
                                all_pinned_ascii = false;
                            }
                        }
                    }
                }
                let ascii_ok = all_pinned_ascii && uniq_cis.len() >= 3 && {
                    let min_s = *pinned_sids.iter().min().unwrap();
                    let max_s = *pinned_sids.iter().max().unwrap();
                    let span = (max_s - min_s + 1) as usize;
                    (uniq_cis.len() >= 4 && span <= 129) || (uniq_cis.len() == 3 && span <= 48)
                };
                if ascii_ok && valid_exits(&uniq_tgts) {
                    let min_s = *pinned_sids.iter().min().unwrap();
                    let max_s = *pinned_sids.iter().max().unwrap();
                    let span = (max_s - min_s + 1) as usize;
                    let mut targets = vec![default_pc; span];
                    for (&sid, &tgt) in pinned_sids.iter().zip(uniq_tgts.iter()) {
                        targets[(sid - min_s) as usize] = tgt;
                    }
                    if ascii_switches.is_empty() {
                        ascii_switches.resize(code_len, None);
                    }
                    if skip_pc.is_empty() {
                        skip_pc.resize(code_len, false);
                    }
                    ascii_switches[pc] = Some(AsciiCharSwitchPlan {
                        disc_reg: dr,
                        min_sid: min_s,
                        default_pc,
                        targets,
                    });
                    for sp in (pc + 1)..chain_end_pc {
                        skip_pc[sp] = true;
                    }
                    pc = chain_end_pc;
                    continue;
                } else if uniq_cis.len() >= 4 && valid_exits(&uniq_tgts) {
                    if str_switches.is_empty() {
                        str_switches.resize(code_len, None);
                    }
                    if skip_pc.is_empty() {
                        skip_pc.resize(code_len, false);
                    }
                    str_switches[pc] = Some(StrSwitchPlan {
                        disc_reg: dr,
                        default_pc,
                        const_indices: uniq_cis,
                        targets: uniq_tgts,
                    });
                    n_str_switches += 1;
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

    // 3. Fused `LoadConst(<= 24B Str) + StrictEq* (+ JumpIfTrue/False)` & `LoadInt(imm) + CmpJump` peephole fusion
    let mut fused_const_cmp: Vec<Option<FusedConstCmp>> = Vec::new();
    let thread_bool_target = |raw_tgt: usize, cmp_dst: u16, jump_on_true: bool| -> usize {
        let mut eff_tgt = raw_tgt;
        for _ in 0..4 {
            if eff_tgt >= code_len {
                break;
            }
            let ti = code[eff_tgt];
            if jump_on_true {
                if ti.op == Op::JumpIfFalse && ti.dst == cmp_dst && eff_tgt + 1 < code_len {
                    eff_tgt += 1;
                    continue;
                }
                if ti.op == Op::JumpIfTrue && ti.dst == cmp_dst {
                    let nt = ti.get_u32() as usize;
                    if nt > eff_tgt && nt < code_len {
                        eff_tgt = nt;
                        continue;
                    }
                }
            } else {
                if ti.op == Op::JumpIfTrue && ti.dst == cmp_dst && eff_tgt + 1 < code_len {
                    eff_tgt += 1;
                    continue;
                }
                if ti.op == Op::JumpIfFalse && ti.dst == cmp_dst {
                    let nt = ti.get_u32() as usize;
                    if nt > eff_tgt && nt < code_len {
                        eff_tgt = nt;
                        continue;
                    }
                }
            }
            break;
        }
        eff_tgt
    };
    if code_len >= 2 {
        let mut pc = 0usize;
        while pc + 1 < code_len {
            if is_blocked(pc)
                || is_blocked(pc + 1)
                || jt_refs[pc + 1] != 0
                || skip_pc.get(pc).copied().unwrap_or(false)
                || skip_pc.get(pc + 1).copied().unwrap_or(false)
                || int_switches.get(pc).and_then(|o| o.as_ref()).is_some()
                || ascii_switches.get(pc).and_then(|o| o.as_ref()).is_some()
                || str_switches.get(pc).and_then(|o| o.as_ref()).is_some()
            {
                pc += 1;
                continue;
            }
            let i0 = code[pc];
            let i1 = code[pc + 1];
            let mut fused_span = 2usize;
            let fused = match i0.op {
                Op::LoadConst => {
                    let ci = i0.get_u32();
                    let is_short_str = matches!(
                        chunk.consts.get(ci as usize),
                        Some(Constant::Str(s)) if s.len() <= STR_INTERN_MAX_LEN
                    );
                    let tmp = i0.dst;
                    if is_short_str && (tmp as usize) < frame_regs && !is_cap(tmp) {
                        match i1.op {
                            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                                let other = if i1.a == tmp && i1.dst != tmp {
                                    Some(i1.dst)
                                } else if i1.dst == tmp && i1.a != tmp {
                                    Some(i1.a)
                                } else {
                                    None
                                };
                                let tgt = i1.b as usize;
                                other.and_then(|or| {
                                    (tgt < code_len
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            pc + 2,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        )
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            tgt,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ))
                                    .then_some(FusedConstCmp::StrStrictEqJump {
                                        const_idx: ci,
                                        other_reg: or,
                                        tmp_reg: tmp,
                                        cmp_reg: u16::MAX,
                                        target: tgt,
                                        is_neq: i1.op == Op::StrictNeqJumpFalse,
                                        span: 2,
                                    })
                                })
                            }
                            Op::StrictEq | Op::StrictNeq => {
                                let other = if i1.b == tmp && i1.a != tmp {
                                    Some(i1.a)
                                } else if i1.a == tmp && i1.b != tmp {
                                    Some(i1.b)
                                } else {
                                    None
                                };
                                let cmp_dst = i1.dst;
                                // Try 3-op fusion first: `LoadConst(Str) + StrictEq/Neq + JumpIfTrue/False`
                                // with forward short-circuit target threading (`a === " " || a === "\t"` -> 4 insns each!).
                                let fused3 = other.and_then(|or| {
                                    if pc + 2 >= code_len
                                        || is_blocked(pc + 2)
                                        || jt_refs[pc + 2] != 0
                                        || skip_pc.get(pc + 2).copied().unwrap_or(false)
                                        || (cmp_dst as usize) >= frame_regs
                                        || is_cap(cmp_dst)
                                    {
                                        return None;
                                    }
                                    let i2 = code[pc + 2];
                                    if !matches!(i2.op, Op::JumpIfTrue | Op::JumpIfFalse)
                                        || i2.dst != cmp_dst
                                    {
                                        return None;
                                    }
                                    let jump_on_true = i2.op == Op::JumpIfTrue;
                                    let raw_tgt = i2.get_u32() as usize;
                                    let eff_tgt = thread_bool_target(raw_tgt, cmp_dst, jump_on_true);
                                    if eff_tgt >= code_len {
                                        return None;
                                    }
                                    let cmp_dead = is_reg_dead_from_gen_buf(
                                        chunk,
                                        pc + 3,
                                        cmp_dst,
                                        dead_visited,
                                        dead_stamp,
                                        dead_stack,
                                        32,
                                    ) && is_reg_dead_from_gen_buf(
                                        chunk,
                                        eff_tgt,
                                        cmp_dst,
                                        dead_visited,
                                        dead_stamp,
                                        dead_stack,
                                        32,
                                    );
                                    let tmp_dead = tmp == cmp_dst
                                        || (is_reg_dead_from_gen_buf(
                                            chunk,
                                            pc + 3,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ) && is_reg_dead_from_gen_buf(
                                            chunk,
                                            eff_tgt,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ));
                                    if cmp_dead && tmp_dead {
                                        if eff_tgt != raw_tgt && raw_tgt < code_len {
                                            jt_refs[raw_tgt] = jt_refs[raw_tgt].saturating_sub(1);
                                            jt_refs[eff_tgt] = jt_refs[eff_tgt].saturating_add(1);
                                            is_jump_target[eff_tgt] = true;
                                        }
                                        fused_span = 3;
                                        Some(FusedConstCmp::StrStrictEqJump {
                                            const_idx: ci,
                                            other_reg: or,
                                            tmp_reg: tmp,
                                            cmp_reg: cmp_dst,
                                            target: eff_tgt,
                                            is_neq: (i1.op == Op::StrictNeq) ^ jump_on_true,
                                            span: 3,
                                        })
                                    } else {
                                        None
                                    }
                                });
                                fused3.or_else(|| {
                                    other.and_then(|or| {
                                        (cmp_dst == tmp
                                            || is_reg_dead_from_gen_buf(
                                                chunk,
                                                pc + 2,
                                                tmp,
                                                dead_visited,
                                                dead_stamp,
                                                dead_stack,
                                                32,
                                            ))
                                        .then_some(FusedConstCmp::StrStrictEqVal {
                                            const_idx: ci,
                                            other_reg: or,
                                            tmp_reg: tmp,
                                            dst: cmp_dst,
                                            is_neq: i1.op == Op::StrictNeq,
                                        })
                                    })
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                Op::LoadInt => {
                    let imm = i0.get_i32();
                    let tmp = i0.dst;
                    if (tmp as usize) < frame_regs && !is_cap(tmp) {
                        match i1.op {
                            Op::LtJumpFalse
                            | Op::LteJumpFalse
                            | Op::GtJumpFalse
                            | Op::GteJumpFalse => {
                                let tgt = i1.b as usize;
                                let other_and_side = if i1.a == tmp && i1.dst != tmp {
                                    Some((i1.dst, false))
                                } else if i1.dst == tmp && i1.a != tmp {
                                    Some((i1.a, true))
                                } else {
                                    None
                                };
                                other_and_side.and_then(|(or, imm_on_lhs)| {
                                    (tgt < code_len
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            pc + 2,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        )
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            tgt,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ))
                                    .then_some(FusedConstCmp::IntCmpJump {
                                        imm,
                                        other_reg: or,
                                        tmp_reg: tmp,
                                        target: tgt,
                                        op: i1.op,
                                        imm_on_lhs,
                                    })
                                })
                            }
                            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                                let tgt = i1.b as usize;
                                let other = if i1.a == tmp && i1.dst != tmp {
                                    Some(i1.dst)
                                } else if i1.dst == tmp && i1.a != tmp {
                                    Some(i1.a)
                                } else {
                                    None
                                };
                                other.and_then(|or| {
                                    (tgt < code_len
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            pc + 2,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        )
                                        && is_reg_dead_from_gen_buf(
                                            chunk,
                                            tgt,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ))
                                    .then_some(FusedConstCmp::IntStrictEqJump {
                                        imm,
                                        other_reg: or,
                                        tmp_reg: tmp,
                                        cmp_reg: u16::MAX,
                                        target: tgt,
                                        is_neq: i1.op == Op::StrictNeqJumpFalse,
                                        span: 2,
                                    })
                                })
                            }
                            Op::StrictEq | Op::StrictNeq => {
                                let other = if i1.b == tmp && i1.a != tmp {
                                    Some(i1.a)
                                } else if i1.a == tmp && i1.b != tmp {
                                    Some(i1.b)
                                } else {
                                    None
                                };
                                let cmp_dst = i1.dst;
                                other.and_then(|or| {
                                    if pc + 2 >= code_len
                                        || is_blocked(pc + 2)
                                        || jt_refs[pc + 2] != 0
                                        || skip_pc.get(pc + 2).copied().unwrap_or(false)
                                        || (cmp_dst as usize) >= frame_regs
                                        || is_cap(cmp_dst)
                                    {
                                        return None;
                                    }
                                    let i2 = code[pc + 2];
                                    if !matches!(i2.op, Op::JumpIfTrue | Op::JumpIfFalse)
                                        || i2.dst != cmp_dst
                                    {
                                        return None;
                                    }
                                    let jump_on_true = i2.op == Op::JumpIfTrue;
                                    let raw_tgt = i2.get_u32() as usize;
                                    let eff_tgt = thread_bool_target(raw_tgt, cmp_dst, jump_on_true);
                                    if eff_tgt >= code_len {
                                        return None;
                                    }
                                    let cmp_dead = is_reg_dead_from_gen_buf(
                                        chunk,
                                        pc + 3,
                                        cmp_dst,
                                        dead_visited,
                                        dead_stamp,
                                        dead_stack,
                                        32,
                                    ) && is_reg_dead_from_gen_buf(
                                        chunk,
                                        eff_tgt,
                                        cmp_dst,
                                        dead_visited,
                                        dead_stamp,
                                        dead_stack,
                                        32,
                                    );
                                    let tmp_dead = tmp == cmp_dst
                                        || (is_reg_dead_from_gen_buf(
                                            chunk,
                                            pc + 3,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ) && is_reg_dead_from_gen_buf(
                                            chunk,
                                            eff_tgt,
                                            tmp,
                                            dead_visited,
                                            dead_stamp,
                                            dead_stack,
                                            32,
                                        ));
                                    if cmp_dead && tmp_dead {
                                        if eff_tgt != raw_tgt && raw_tgt < code_len {
                                            jt_refs[raw_tgt] = jt_refs[raw_tgt].saturating_sub(1);
                                            jt_refs[eff_tgt] = jt_refs[eff_tgt].saturating_add(1);
                                            is_jump_target[eff_tgt] = true;
                                        }
                                        fused_span = 3;
                                        Some(FusedConstCmp::IntStrictEqJump {
                                            imm,
                                            other_reg: or,
                                            tmp_reg: tmp,
                                            cmp_reg: cmp_dst,
                                            target: eff_tgt,
                                            is_neq: (i1.op == Op::StrictNeq) ^ jump_on_true,
                                            span: 3,
                                        })
                                    } else {
                                        None
                                    }
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(fc) = fused {
                if fused_const_cmp.is_empty() {
                    fused_const_cmp.resize(code_len, None);
                }
                if skip_pc.is_empty() {
                    skip_pc.resize(code_len, false);
                }
                fused_const_cmp[pc] = Some(fc);
                skip_pc[pc + 1] = true;
                if fused_span == 3 {
                    skip_pc[pc + 2] = true;
                }
                pc += fused_span;
                continue;
            }
            pc += 1;
        }
    }

    // Basic-block property CSE (`this.buffer`, `this.pos`, `this.type`, `ev.cents`, etc.):
    // 100% sound (runtime-guarded on own-data-slot Way 0 hits; cleared on any slow/cold path or
    // potentially mutating op; zero cost on basic blocks with no repeated `GetProp`).
    let mut bb_cse = std::mem::take(&mut scratch.bb_cse);
    bb_cse.clear();
    let mut n_bb_cse = 0usize;
    if chunk.prop_ic_count() > 0 && code_len >= 2 {
        const BB_OBJ_THIS: u16 = 0xFFFE;
        #[derive(Clone, Copy)]
        struct BbEntry {
            obj_key: u16,
            atom_id: u32,
            prod_pc: usize,
            val_reg: u16,
            slot: u8,
            used: bool,
        }
        let is_cap_reg = |r: u16| -> bool {
            has_captured_locals && captured_locals.get(r as usize).copied().unwrap_or(false)
        };
        let mut entries: [BbEntry; 4] = [BbEntry {
            obj_key: u16::MAX,
            atom_id: 0,
            prod_pc: 0,
            val_reg: 0,
            slot: 0,
            used: false,
        }; 4];
        let mut next_slot = 0u8;
        let mut bb_this_regs: u64 = 0;

        let clear_entries = |entries: &mut [BbEntry; 4], next_slot: &mut u8| {
            for e in entries.iter_mut() {
                e.obj_key = u16::MAX;
            }
            *next_slot = 0;
        };
        let kill_reg = |entries: &mut [BbEntry; 4], reg: u16| {
            for e in entries.iter_mut() {
                if e.obj_key != u16::MAX && (e.val_reg == reg || e.obj_key == reg) {
                    e.obj_key = u16::MAX;
                }
            }
        };

        for pc in 0..code_len {
            let is_skipped = !skip_pc.is_empty() && skip_pc[pc];
            let is_blocked = !blocked_pc.is_empty() && blocked_pc[pc];
            let is_special_pc = is_jump_target[pc]
                || is_skipped
                || is_blocked
                || (!int_switches.is_empty() && int_switches[pc].is_some())
                || (!ascii_switches.is_empty() && ascii_switches[pc].is_some())
                || (!str_switches.is_empty() && str_switches[pc].is_some())
                || (!fused_const_cmp.is_empty() && fused_const_cmp[pc].is_some());
            if is_special_pc {
                clear_entries(&mut entries, &mut next_slot);
                bb_this_regs = 0;
                continue;
            }
            let ins = code[pc];
            match ins.op {
                Op::LoadThis => {
                    kill_reg(&mut entries, ins.dst);
                    if ins.dst < 64 && !is_cap_reg(ins.dst) && !chunk.is_derived_ctor {
                        bb_this_regs |= 1u64 << ins.dst;
                    }
                }
                Op::Move => {
                    kill_reg(&mut entries, ins.dst);
                    if ins.dst < 64 {
                        if !is_cap_reg(ins.dst)
                            && ins.a < 64
                            && (bb_this_regs & (1u64 << ins.a)) != 0
                        {
                            bb_this_regs |= 1u64 << ins.dst;
                        } else {
                            bb_this_regs &= !(1u64 << ins.dst);
                        }
                    }
                }
                Op::GetProp => {
                    let atom = chunk.prop_ic_atom(ins.b as usize);
                    let is_special_prop =
                        matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
                    let obj_key = if ins.a < 64 && (bb_this_regs & (1u64 << ins.a)) != 0 {
                        Some(BB_OBJ_THIS)
                    } else if !is_cap_reg(ins.a) {
                        Some(ins.a)
                    } else {
                        None
                    };
                    let mut matched = None;
                    if !is_special_prop && !is_cap_reg(ins.dst) {
                        if let Some(ok) = obj_key {
                            for e in entries.iter_mut() {
                                if e.obj_key == ok && e.atom_id == atom.0 {
                                    e.used = true;
                                    matched = Some((e.prod_pc, e.val_reg, e.slot));
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((prod_pc, val_reg, slot)) = matched {
                        if bb_cse.is_empty() {
                            bb_cse.resize(code_len, BbPropCse::None);
                        }
                        bb_cse[prod_pc] = BbPropCse::Producer(slot);
                        bb_cse[pc] = BbPropCse::Consumer {
                            src_reg: val_reg,
                            slot,
                        };
                        n_bb_cse += 1;
                    }
                    kill_reg(&mut entries, ins.dst);
                    if ins.dst < 64 {
                        bb_this_regs &= !(1u64 << ins.dst);
                    }
                    if matched.is_none() && !is_special_prop && !is_cap_reg(ins.dst) {
                        if let Some(ok) = obj_key {
                            if ok == BB_OBJ_THIS || ok != ins.dst {
                                let slot = if next_slot < 4 {
                                    let s = next_slot;
                                    next_slot += 1;
                                    s
                                } else {
                                    let mut avail = None;
                                    for (idx, e) in entries.iter().enumerate() {
                                        if e.obj_key == u16::MAX || !e.used {
                                            avail = Some(idx as u8);
                                            break;
                                        }
                                    }
                                    avail.unwrap_or(255)
                                };
                                if slot < 4 {
                                    entries[slot as usize] = BbEntry {
                                        obj_key: ok,
                                        atom_id: atom.0,
                                        prod_pc: pc,
                                        val_reg: ins.dst,
                                        slot,
                                        used: false,
                                    };
                                }
                            }
                        }
                    }
                }
                Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::TypeofGlobal
                | Op::GetUpvalue
                | Op::Typeof
                | Op::Not
                | Op::StrictEq
                | Op::StrictNeq
                | Op::GetLength
                | Op::GetElem
                | Op::NewObject
                | Op::NewArray
                | Op::NewObjectLiteral => {
                    kill_reg(&mut entries, ins.dst);
                    if ins.dst < 64 {
                        bb_this_regs &= !(1u64 << ins.dst);
                    }
                }
                Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {}
                _ => {
                    clear_entries(&mut entries, &mut next_slot);
                    match ins.op {
                        Op::Yield | Op::YieldStar | Op::Await => {
                            bb_this_regs = 0;
                        }
                        Op::IterNext => {
                            if ins.dst < 64 {
                                bb_this_regs &= !(1u64 << ins.dst);
                            }
                            if ins.b < 64 {
                                bb_this_regs &= !(1u64 << ins.b);
                            }
                        }
                        Op::Jump
                        | Op::LtJumpFalse
                        | Op::LteJumpFalse
                        | Op::GtJumpFalse
                        | Op::GteJumpFalse
                        | Op::Return
                        | Op::ReturnUndefined
                        | Op::Throw
                        | Op::SetGlobal
                        | Op::DefineGlobal
                        | Op::SetUpvalue
                        | Op::SetProp
                        | Op::DefineProp
                        | Op::SetElem
                        | Op::ArrayPush
                        | Op::ArraySpread
                        | Op::ObjectSpread
                        | Op::IterClose
                        | Op::PushHandler
                        | Op::PopHandler
                        | Op::EndFinally
                        | Op::CloseUpvalues
                        | Op::RequireObjectCoercible => {}
                        _ => {
                            if ins.dst < 64 {
                                bb_this_regs &= !(1u64 << ins.dst);
                            }
                        }
                    }
                }
            }
        }
    }

    scratch.jt_refs = jt_refs;
    BaselineFastPlan {
        is_jump_target,
        strict_eq_interned_str_pc,
        int_switches,
        ascii_switches,
        str_switches,
        fused_const_cmp,
        skip_pc,
        n_str_switches,
        bb_cse,
        n_bb_cse,
    }
}

const MAX_HANDLERS: usize = 24;
const MAX_FAST_ITERS: usize = 16;
const JIT_STACK_BUDGET_BYTES: usize = 768 * 1024;
const MAX_BASELINE_REGS: u16 = 512;

/// Zero-alloc fused `super(...)` sequence detected in a derived class constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FusedSuperKind {
    /// `LoadSuperCtor(0)` + `NewArray(0)` + `ArraySpread(args_reg)` + `ConstructSpread(flags=1)`
    /// where `args_reg` is the single unescaped `Op::LoadArguments` local (`super(...arguments)`).
    Arguments,
    /// `LoadSuperCtor(0)` + `NewArray(0)` + `ArraySpread(rest_reg)` + `ConstructSpread(flags=1)`
    /// where `rest_reg` is the unescaped `...rest` parameter (`class Child extends Parent {}`).
    RestParam,
    /// `LoadSuperCtor(0)` + `NewArray(0)` + `ConstructSpread(flags=1)` (zero-arg `super()`).
    EmptyArgs,
}

/// Exhaustive check returning `true` iff instruction `ins` reads OR writes register `reg`.
fn instr_touches_reg(ins: kodra_bytecode::Instr, reg: u16) -> bool {
    match ins.op {
        Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::LoadArguments
        | Op::LoadSuperProto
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
        | Op::JumpIfNotNullish
        | Op::LoadImportMeta => ins.dst == reg,
        Op::LoadSuperCtor => match ins.flags {
            0 | 1 | 2 | 5 | 12 | 14 | 17 | 18 | 24 => ins.dst == reg,
            3 | 9 | 13 | 20 | 21 | 22 => ins.dst == reg || ins.a == reg,
            4 | 8 | 10 => ins.a == reg,
            6 | 11 | 19 => false,
            7 | 15 | 16 | 23 | 25 | 26 | 28 => {
                ins.dst == reg || ins.a == reg || ins.b == reg
            }
            27 => {
                ins.a == reg
                    || reg == ins.dst
                    || reg == ins.dst.wrapping_add(1)
                    || reg == ins.dst.wrapping_add(2)
            }
            _ => true,
        },
        Op::SetUpvalue | Op::Return | Op::Throw | Op::RequireObjectCoercible => ins.a == reg,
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
        | Op::IterInit
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::DefineMethod
        | Op::LtJumpFalse
        | Op::LteJumpFalse
        | Op::GtJumpFalse
        | Op::GteJumpFalse
        | Op::StrictEqJumpFalse
        | Op::StrictNeqJumpFalse
        | Op::Await
        | Op::WrapPromise
        | Op::Yield
        | Op::YieldStar
        | Op::DynamicImport => ins.dst == reg || ins.a == reg,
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
        | Op::CallSpread
        | Op::ConstructSpread
        | Op::IterNext
        | Op::IterClose => ins.dst == reg || ins.a == reg || ins.b == reg,
        Op::CreateClass => ins.dst == reg || ins.a == reg || (ins.b != 0xFFFF && ins.b == reg),
        Op::NewObjectLiteral => {
            if ins.dst == reg {
                return true;
            }
            let cnt = ins.flags as u16;
            reg >= ins.b && reg < ins.b.wrapping_add(cnt)
        }
        Op::NewArray | Op::ConcatStr => {
            if ins.dst == reg {
                return true;
            }
            reg >= ins.a && reg < ins.a.wrapping_add(ins.b)
        }
        Op::Call | Op::Construct => {
            if ins.dst == reg || ins.a == reg {
                return true;
            }
            let argc = ins.flags as u16;
            reg >= ins.b && reg < ins.b.wrapping_add(argc)
        }
        Op::CallThis => {
            if ins.dst == reg || ins.a == reg || ins.b == reg {
                return true;
            }
            let argc = ins.flags as u16;
            reg > ins.b && reg <= ins.b.wrapping_add(argc)
        }
        Op::PushHandler => ins.a != 0xFFFF && ins.dst == reg,
        Op::CloseUpvalues => reg >= ins.a,
        Op::Jump | Op::ReturnUndefined | Op::PopHandler | Op::EndFinally => false,
    }
}

/// Static analysis & eligibility check for a chunk.
struct ChunkPlan {
    frame_regs: usize,
    max_scratch: usize,
    has_handlers: bool,
    has_finally: bool,
    has_captured_locals: bool,
    captured_locals: Vec<bool>,
    /// Compact zero-alloc stack-iterator slot (`0..fast_iter_regs.len()`) per register, or `-1`.
    fast_iter_slot: Vec<i16>,
    /// Register index owning each compact stack-iterator slot `0..fast_iter_regs.len()`.
    fast_iter_regs: Vec<u16>,
    /// `true` iff the frame needs an immutable copy of incoming `vm.current_new_target` on stack.
    needs_entry_nt: bool,
    /// `true` iff the frame needs incoming `(args_ptr, argc)` saved on stack for zero-alloc `super(...)`.
    needs_entry_args: bool,
    /// Single `Op::LoadArguments` register bypassed by zero-alloc `super(...arguments)` fusion.
    fused_arguments_reg: Option<u16>,
    /// `true` iff `...rest` parameter only feeds fused `super(...rest)` (skips `jit_pack_rest_args`!).
    skip_pack_rest_param: bool,
    /// Per-PC fused `super(...)` sequence marker (empty iff no fusions exist in this chunk).
    fused_super_at: Vec<Option<FusedSuperKind>>,
}

fn analyze_eligibility(vm: &Vm, chunk: &Chunk) -> Result<ChunkPlan, &'static str> {
    if chunk.is_async {
        return Err("async_function");
    }
    if chunk.is_generator {
        return Err("generator");
    }
    if chunk.code.is_empty() {
        return Err("empty_chunk");
    }
    if chunk.max_regs > MAX_BASELINE_REGS {
        return Err("too_many_regs");
    }

    let frame_regs = (chunk.max_regs as usize)
        .max(chunk.param_count as usize + usize::from(chunk.has_rest_param));
    if frame_regs > MAX_BASELINE_REGS as usize {
        return Err("too_many_regs");
    }

    let code_len = chunk.code.len();
    let mut max_scratch: usize = 4;
    let mut has_handlers = false;
    let mut has_finally = false;
    let mut has_captured_locals = false;
    let mut captured_locals: Vec<bool> = Vec::new();
    let mut push_handler_count: usize = 0;
    let mut has_sync_iter_init = false;
    let mut needs_entry_nt = chunk.is_derived_ctor;
    let mut load_args_count: usize = 0;
    let mut load_args_pc: usize = 0;
    let mut load_args_reg: u16 = 0;

    for (pc, ins) in chunk.code.iter().enumerate() {
        match ins.op {
            Op::LoadArguments => {
                if !chunk.is_derived_ctor || (ins.dst as usize) >= frame_regs {
                    return Err("uses_arguments");
                }
                load_args_count += 1;
                load_args_pc = pc;
                load_args_reg = ins.dst;
            }
            Op::LoadSuperProto => {
                if (ins.dst as usize) >= frame_regs {
                    return Err("bad_reg");
                }
            }
            Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
            Op::Await | Op::WrapPromise => return Err("async_op"),
            Op::Yield | Op::YieldStar => return Err("generator_op"),
            Op::EndFinally => {
                has_finally = true;
            }
            Op::LoadSuperCtor => {
                // Eligible sub-ops:
                // 0=GetSuperConstructor, 1=LoadNewTarget, 2=LoadCallee, 3=CheckThisInit,
                // 4=CheckSuperNotCalled, 5=LoadEmpty, 6=ThrowConstAssign, 7=CheckDerivedReturn,
                // 9=CheckTdz, 13=IsNotEmpty, 20=CoalesceEmptyToUndef, 22=GetSuperProp.
                match ins.flags {
                    0 | 1 | 2 | 5 => {
                        if (ins.dst as usize) >= frame_regs {
                            return Err("bad_reg");
                        }
                        if ins.flags == 1 {
                            needs_entry_nt = true;
                        }
                    }
                    3 | 9 | 13 | 20 => {
                        if (ins.dst as usize) >= frame_regs || (ins.a as usize) >= frame_regs {
                            return Err("bad_reg");
                        }
                    }
                    4 => {
                        if (ins.a as usize) >= frame_regs {
                            return Err("bad_reg");
                        }
                    }
                    6 => {}
                    7 => {
                        if (ins.dst as usize) >= frame_regs
                            || (ins.a as usize) >= frame_regs
                            || (ins.b as usize) >= frame_regs
                        {
                            return Err("bad_reg");
                        }
                    }
                    22 => {
                        if (ins.dst as usize) >= frame_regs
                            || (ins.a as usize) >= frame_regs
                            || (ins.b as usize) >= chunk.prop_ic_count()
                        {
                            return Err("bad_reg");
                        }
                    }
                    _ => return Err("super_or_with_op"),
                }
            }
            Op::ConstructSpread => {
                if ins.flags == 1 {
                    needs_entry_nt = true;
                }
            }
            Op::PushHandler => {
                if ins.a == 0xFFFF && ins.b == 0xFFFF {
                    return Err("bad_handler");
                }
                if ins.a != 0xFFFF {
                    if (ins.a as usize) >= code_len {
                        return Err("bad_catch_pc");
                    }
                    if (ins.dst as usize) >= frame_regs {
                        return Err("bad_reg");
                    }
                }
                if ins.b != 0xFFFF {
                    if (ins.b as usize) >= code_len {
                        return Err("bad_finally_pc");
                    }
                    has_finally = true;
                }
                has_handlers = true;
                push_handler_count += 1;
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
            Op::CreateClosure => {
                let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
                let Some(tch) = vm.program.chunks.get(target) else {
                    return Err("bad_closure_chunk");
                };
                for u in &tch.upvalues {
                    if u.is_local {
                        if (u.index as usize) >= frame_regs {
                            return Err("bad_closure_local");
                        }
                        if captured_locals.is_empty() {
                            captured_locals.resize(frame_regs, false);
                        }
                        captured_locals[u.index as usize] = true;
                        has_captured_locals = true;
                    } else if (u.index as usize) >= chunk.upvalues.len() {
                        return Err("bad_closure_upvalue");
                    }
                }
            }
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                if (ins.get_u32() as usize) >= code_len {
                    return Err("bad_jump_target");
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                if (ins.b as usize) >= code_len {
                    return Err("bad_jump_target");
                }
            }
            Op::Call | Op::CallThis | Op::Construct | Op::NewObjectLiteral => {
                max_scratch = max_scratch.max(ins.flags as usize);
            }
            Op::NewArray | Op::ConcatStr => {
                max_scratch = max_scratch.max(ins.b as usize);
            }
            _ => {}
        }
    }

    if push_handler_count > MAX_HANDLERS {
        // Sound upper bound: a single `try` can emit multiple `PopHandler`s (e.g. on early
        // returns/breaks) and nested `finally`-inside-`finally` can stack `finally_sp` up to
        // `push_handler_count`, so reject any chunk with > MAX_HANDLERS `PushHandler` ops.
        return Err("deep_try_catch");
    }

    // Zero-alloc `super(...)` fusion analysis for derived class constructors:
    // 1. `super(...arguments)` -> bypasses `LoadArguments`, `NewArray`, `ArraySpread`!
    // 2. `super(...rest)` / default derived ctor -> bypasses `jit_pack_rest_args`, `NewArray`, `ArraySpread`!
    // 3. `super()` (0 args) -> bypasses `NewArray(0)`!
    let mut fused_arguments_reg: Option<u16> = None;
    let mut skip_pack_rest_param = false;
    let mut fused_super_at: Vec<Option<FusedSuperKind>> = Vec::new();
    let mut needs_entry_args = false;

    if chunk.is_derived_ctor {
        let mut is_jump_target = vec![false; code_len];
        for ins in &chunk.code {
            match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    is_jump_target[ins.get_u32() as usize] = true;
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    is_jump_target[ins.b as usize] = true;
                }
                Op::PushHandler => {
                    if ins.a != 0xFFFF {
                        is_jump_target[ins.a as usize] = true;
                    }
                    if ins.b != 0xFFFF {
                        is_jump_target[ins.b as usize] = true;
                    }
                }
                _ => {}
            }
        }
        let is_cap = |r: u16| -> bool {
            has_captured_locals && captured_locals.get(r as usize).copied().unwrap_or(false)
        };
        let rest_reg_opt = chunk.has_rest_param.then_some(chunk.param_count);
        let args_reg_opt = (load_args_count == 1
            && (load_args_reg as usize)
                >= (chunk.param_count as usize + usize::from(chunk.has_rest_param)))
        .then_some(load_args_reg);

        let mut arg_sites: Vec<usize> = Vec::new();
        let mut rest_sites: Vec<usize> = Vec::new();
        let mut empty_sites: Vec<usize> = Vec::new();

        let mut pc = 0usize;
        while pc < code_len {
            let i0 = chunk.code[pc];
            if i0.op == Op::LoadSuperCtor && i0.flags == 0 {
                let sc_reg = i0.dst;
                // 4-op spread candidate: LoadSuperCtor(0) + NewArray(0) + ArraySpread(src) + ConstructSpread(1)
                if pc + 3 < code_len
                    && !is_jump_target[pc + 1]
                    && !is_jump_target[pc + 2]
                    && !is_jump_target[pc + 3]
                {
                    let i1 = chunk.code[pc + 1];
                    let i2 = chunk.code[pc + 2];
                    let i3 = chunk.code[pc + 3];
                    if i1.op == Op::NewArray
                        && i1.b == 0
                        && i2.op == Op::ArraySpread
                        && i2.dst == i1.dst
                        && i3.op == Op::ConstructSpread
                        && i3.flags == 1
                        && i3.a == sc_reg
                        && i3.b == i1.dst
                    {
                        let arr_reg = i1.dst;
                        let src_reg = i2.a;
                        let res_reg = i3.dst;
                        if sc_reg != arr_reg
                            && sc_reg != src_reg
                            && arr_reg != src_reg
                            && !is_cap(sc_reg)
                            && !is_cap(arr_reg)
                            && (sc_reg == res_reg || is_reg_dead_from_gen(chunk, pc + 4, sc_reg))
                            && (arr_reg == res_reg || is_reg_dead_from_gen(chunk, pc + 4, arr_reg))
                        {
                            if args_reg_opt == Some(src_reg) {
                                arg_sites.push(pc);
                                pc += 4;
                                continue;
                            } else if rest_reg_opt == Some(src_reg) {
                                rest_sites.push(pc);
                                pc += 4;
                                continue;
                            }
                        }
                    }
                }
                // 3-op zero-arg `super()` candidate: LoadSuperCtor(0) + NewArray(0) + ConstructSpread(1)
                if pc + 2 < code_len && !is_jump_target[pc + 1] && !is_jump_target[pc + 2] {
                    let i1 = chunk.code[pc + 1];
                    let i2 = chunk.code[pc + 2];
                    if i1.op == Op::NewArray
                        && i1.b == 0
                        && i2.op == Op::ConstructSpread
                        && i2.flags == 1
                        && i2.a == sc_reg
                        && i2.b == i1.dst
                    {
                        let arr_reg = i1.dst;
                        let res_reg = i2.dst;
                        if sc_reg != arr_reg
                            && !is_cap(sc_reg)
                            && !is_cap(arr_reg)
                            && (sc_reg == res_reg || is_reg_dead_from_gen(chunk, pc + 3, sc_reg))
                            && (arr_reg == res_reg || is_reg_dead_from_gen(chunk, pc + 3, arr_reg))
                        {
                            empty_sites.push(pc);
                            pc += 3;
                            continue;
                        }
                    }
                }
            }
            pc += 1;
        }

        // Verify `args_reg` NEVER escapes or mutates anywhere else in the chunk!
        if let Some(areg) = args_reg_opt {
            if !arg_sites.is_empty() && !is_cap(areg) {
                let unescaped = chunk.code.iter().enumerate().all(|(p, &ins)| {
                    if p == load_args_pc {
                        return true;
                    }
                    if arg_sites.iter().any(|&s| p == s + 2) {
                        return true;
                    }
                    !instr_touches_reg(ins, areg)
                });
                if unescaped {
                    fused_arguments_reg = Some(areg);
                    needs_entry_args = true;
                    if fused_super_at.is_empty() {
                        fused_super_at.resize(code_len, None);
                    }
                    for &s in &arg_sites {
                        fused_super_at[s] = Some(FusedSuperKind::Arguments);
                    }
                }
            }
        }

        // Verify `rest_reg` NEVER escapes or mutates anywhere else in the chunk!
        if let Some(rreg) = rest_reg_opt {
            if !rest_sites.is_empty() && !is_cap(rreg) {
                let unescaped = chunk.code.iter().enumerate().all(|(p, &ins)| {
                    if rest_sites.iter().any(|&s| p == s + 2) {
                        return true;
                    }
                    !instr_touches_reg(ins, rreg)
                });
                if unescaped {
                    skip_pack_rest_param = true;
                    needs_entry_args = true;
                    if fused_super_at.is_empty() {
                        fused_super_at.resize(code_len, None);
                    }
                    for &s in &rest_sites {
                        fused_super_at[s] = Some(FusedSuperKind::RestParam);
                    }
                }
            }
        }

        if !empty_sites.is_empty() {
            if fused_super_at.is_empty() {
                fused_super_at.resize(code_len, None);
            }
            for &s in &empty_sites {
                fused_super_at[s] = Some(FusedSuperKind::EmptyArgs);
            }
        }
    }

    // If `uses_arguments` or any `Op::LoadArguments` was present, it MUST have been proven 100% fusible!
    if (chunk.uses_arguments || load_args_count > 0) && fused_arguments_reg.is_none() {
        return Err("uses_arguments");
    }

    // Identify registers eligible for zero-alloc stack array iteration (`for (let x of arr)`):
    // written ONLY by sync `Op::IterInit(flags==0)` and read ONLY as `ins.a` of sync
    // `Op::IterNext(flags==0)` / `Op::IterClose(flags & 2 == 0)`, never captured, never params.
    let mut fast_iter_slot = Vec::new();
    let mut fast_iter_regs = Vec::new();
    if has_sync_iter_init {
        let mut is_iter_init = vec![false; frame_regs];
        let mut bad = vec![false; frame_regs];
        let param_end = (chunk.param_count as usize + usize::from(chunk.has_rest_param))
            .min(frame_regs);
        for b in &mut bad[..param_end] {
            *b = true;
        }
        if has_captured_locals {
            for (r, &cap) in captured_locals.iter().enumerate() {
                if cap {
                    bad[r] = true;
                }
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
                | Op::JumpIfNotNullish => {
                    mark_bad(&mut bad, ins.dst);
                }
                Op::LoadSuperCtor => {
                    if !matches!(ins.flags, 4 | 6) {
                        mark_bad(&mut bad, ins.dst);
                    }
                    if matches!(ins.flags, 3 | 4 | 7 | 9 | 13 | 20 | 22) {
                        mark_bad(&mut bad, ins.a);
                    }
                    if ins.flags == 7 {
                        mark_bad(&mut bad, ins.b);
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
                | Op::DefineMethod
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
                | Op::CallSpread
                | Op::ConstructSpread => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    mark_bad(&mut bad, ins.b);
                }
                Op::CreateClass => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    if ins.b != 0xFFFF {
                        mark_bad(&mut bad, ins.b);
                    }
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
                Op::LoadArguments | Op::LoadSuperProto => {
                    mark_bad(&mut bad, ins.dst);
                }
                Op::Await
                | Op::WrapPromise
                | Op::Yield
                | Op::YieldStar
                | Op::DynamicImport
                | Op::LoadImportMeta => {
                    unreachable!("rejected in first eligibility pass");
                }
            }
        }
        fast_iter_slot.resize(frame_regs, -1);
        for r in 0..frame_regs {
            if is_iter_init[r] && !bad[r] && fast_iter_regs.len() < MAX_FAST_ITERS {
                fast_iter_slot[r] = fast_iter_regs.len() as i16;
                fast_iter_regs.push(r as u16);
            }
        }
    }

    Ok(ChunkPlan {
        frame_regs,
        max_scratch,
        has_handlers,
        has_finally,
        has_captured_locals,
        captured_locals,
        fast_iter_slot,
        fast_iter_regs,
        needs_entry_nt,
        needs_entry_args,
        fused_arguments_reg,
        skip_pack_rest_param,
        fused_super_at,
    })
}

#[inline(always)]
const fn align_up(v: usize, align: usize) -> usize {
    (v + (align - 1)) & !(align - 1)
}

/// Compile `chunk_idx` directly into x86-64 machine code using Deegen-style inline templates.
pub(crate) fn compile_chunk(
    exec_mem: &mut ExecMem,
    ics: &mut CompileIcStores<'_>,
    vm: &Vm,
    chunk_idx: usize,
) -> JitCompileOutcome {
    let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
        return JitCompileOutcome::Ineligible("bad_chunk_idx");
    };
    let plan = match analyze_eligibility(vm, chunk) {
        Ok(p) => p,
        Err(reason) => return JitCompileOutcome::Ineligible(reason),
    };

    // Compute 16-byte aligned stack frame layout.
    let mut off = FIXED_SPILL_BYTES;
    let entry_nt_off = off;
    if plan.needs_entry_nt {
        off += 8;
    }
    let entry_args_off = off;
    if plan.needs_entry_args {
        off += 16;
    }
    let handlers_off = align_up(off, 8);
    if plan.has_handlers {
        off = handlers_off + MAX_HANDLERS * 32;
    }
    let finally_stack_off = align_up(off, 16);
    if plan.has_finally {
        off = finally_stack_off + MAX_HANDLERS * 32;
    }
    let iters_off = align_up(off, 16);
    if !plan.fast_iter_regs.is_empty() {
        off = iters_off + plan.fast_iter_regs.len() * 16;
    }
    let regs_off = align_up(off, 16);
    off = regs_off + plan.frame_regs.max(1) * 8;
    let args_off = align_up(off, 16);
    off = args_off + plan.max_scratch.max(4) * 8;
    let cells_off = align_up(off, 8);
    if plan.has_captured_locals {
        off = cells_off + align_up(plan.frame_regs.max(1) * 4, 8);
    }
    let frame_bytes = align_up(off, 16);
    let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

    let thunks = match ensure_shared_thunks(exec_mem, ics.thunks) {
        Ok(t) => t,
        Err(msg) => return JitCompileOutcome::Failed(msg),
    };

    let mut blocked_pc = std::mem::take(&mut ics.scratch.blocked_pc);
    blocked_pc.clear();
    if !plan.fused_super_at.is_empty() {
        blocked_pc.resize(chunk.code.len(), false);
        for (p, kind_opt) in plan.fused_super_at.iter().enumerate() {
            if let Some(kind) = kind_opt {
                let span = match kind {
                    FusedSuperKind::EmptyArgs => 3,
                    FusedSuperKind::Arguments | FusedSuperKind::RestParam => 4,
                };
                for k in 0..span {
                    if p + k < blocked_pc.len() {
                        blocked_pc[p + k] = true;
                    }
                }
            }
        }
    }
    let fast_plan = analyze_baseline_fast_paths(
        vm,
        chunk,
        plan.frame_regs,
        plan.has_captured_locals,
        &plan.captured_locals,
        &blocked_pc,
        ics.scratch,
    );
    ics.scratch.blocked_pc = blocked_pc;

    let mut n_prop = 0usize;
    let mut n_set = 0usize;
    let mut n_call = 0usize;
    let mut n_str_const = 0usize;
    let mut n_str_elem = 0usize;
    let mut n_set_str_elem = 0usize;
    let mut n_obj_lit = 0usize;
    let mut n_instanceof = 0usize;
    let mut n_construct = 0usize;
    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => n_prop += 1,
            Op::SetProp => n_set += 1,
            Op::Call | Op::CallThis => n_call += 1,
            Op::ConstructSpread if ins.flags == 1 => n_call += 1,
            Op::LoadConst => {
                if let Some(Constant::Str(s)) = chunk.consts.get(ins.get_u32() as usize) {
                    if pinned_ascii_str_bits(vm, s).is_none() {
                        n_str_const += 1;
                    }
                }
            }
            Op::GetElem => n_str_elem += 1,
            Op::SetElem => n_set_str_elem += 1,
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                if count <= INLINE_SLOTS
                    && chunk
                        .obj_site_keys_opt(ins.a as usize)
                        .is_some_and(|keys| keys.len() == count)
                {
                    n_obj_lit += 1;
                }
            }
            Op::Instanceof => n_instanceof += 1,
            Op::Construct => n_construct += 1,
            _ => {}
        }
    }
    let mut prop_arena = vec![PropIcCell::EMPTY; n_prop].into_boxed_slice();
    let mut set_arena = vec![SetPropIcCell::EMPTY; n_set].into_boxed_slice();
    let mut call_arena = vec![CallIcCell::EMPTY; n_call].into_boxed_slice();
    let mut str_const_arena = vec![StrConstCell::EMPTY; n_str_const].into_boxed_slice();
    let mut str_elem_arena = vec![StrElemIcCell::EMPTY; n_str_elem].into_boxed_slice();
    let mut set_str_elem_arena = vec![SetStrElemIcCell::EMPTY; n_set_str_elem].into_boxed_slice();
    let mut obj_lit_arena = vec![ObjLitIcCell::EMPTY; n_obj_lit].into_boxed_slice();
    let mut instanceof_arena = vec![InstanceofIcCell::EMPTY; n_instanceof].into_boxed_slice();
    let mut construct_arena = vec![ConstructIcCell::EMPTY; n_construct].into_boxed_slice();
    let mut str_switch_arena: Box<[StrSwitchCell]> = if fast_plan.n_str_switches > 0 {
        fast_plan
            .str_switches
            .iter()
            .flatten()
            .map(|sw| StrSwitchCell::new(chunk_idx as u32, &sw.const_indices))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    } else {
        Vec::new().into_boxed_slice()
    };

    let ascii_sids_identity = vm
        .heap
        .ascii_char_sids
        .iter()
        .enumerate()
        .all(|(b, &sid)| sid == (b as u32) + 1);
    let chunk_has_prop_feedback = chunk.prop_ics.iter().any(|ic| ic.state != 0);
    let mut pc_labels = std::mem::take(&mut ics.scratch.pc_labels);
    pc_labels.clear();
    let est_code_cap = 256 + chunk.code.len() * 64;
    let mut c = Emitter {
        a: Assembler::with_capacity(est_code_cap),
        thunks,
        str_iter_clean_cell_ptr: ics.str_iter_clean_cell as usize,
        ascii_sids_identity,
        chunk_has_prop_feedback,
        mode: CompileMode::Normal,
        gen_has_yield_star: false,
        fused_call_ys: Vec::new(),
        fast_plan,
        bb_this_regs: 0,
        chunk_idx,
        chunk,
        plan,
        entry_nt_off: entry_nt_off as i32,
        entry_args_off: entry_args_off as i32,
        handlers_off: handlers_off as i32,
        finally_stack_off: finally_stack_off as i32,
        iters_off: iters_off as i32,
        regs_off: regs_off as i32,
        args_off: args_off as i32,
        cells_off: cells_off as i32,
        ys_out_off: 0,
        ys_regs_off: 0,
        frame_bytes: frame_bytes as i32,
        max_direct_depth,
        epilogue_lbl: Label_placeholder(),
        return_unwind_lbl: Label_placeholder(),
        exc_lbl: Label_placeholder(),
        exc_ret_lbl: Label_placeholder(),
        stack_ovf_lbl: Label_placeholder(),
        gc_call_unwind_lbl: Label_placeholder(),
        gen_return_lbl: Label_placeholder(),
        gen_yield_lbl: Label_placeholder(),
        gen_await_lbl: Label_placeholder(),
        gen_bailout_lbl: Label_placeholder(),
        gen_jmptbl_lbl: Label_placeholder(),
        pc_labels,
        prop_arena_ptr: prop_arena.as_mut_ptr(),
        prop_arena_idx: 0,
        prop_arena_len: n_prop,
        set_arena_ptr: set_arena.as_mut_ptr(),
        set_arena_idx: 0,
        set_arena_len: n_set,
        call_arena_ptr: call_arena.as_mut_ptr(),
        call_arena_idx: 0,
        call_arena_len: n_call,
        fused_ys_arena_ptr: std::ptr::null_mut(),
        fused_ys_arena_idx: 0,
        fused_ys_arena_len: 0,
        str_switch_arena_ptr: str_switch_arena.as_mut_ptr(),
        str_switch_arena_idx: 0,
        str_switch_arena_len: str_switch_arena.len(),
        str_const_arena_ptr: str_const_arena.as_mut_ptr(),
        str_const_arena_idx: 0,
        str_const_arena_len: n_str_const,
        str_elem_arena_ptr: str_elem_arena.as_mut_ptr(),
        str_elem_arena_idx: 0,
        str_elem_arena_len: n_str_elem,
        set_str_elem_arena_ptr: set_str_elem_arena.as_mut_ptr(),
        set_str_elem_arena_idx: 0,
        set_str_elem_arena_len: n_set_str_elem,
        obj_lit_arena_ptr: obj_lit_arena.as_mut_ptr(),
        obj_lit_arena_idx: 0,
        obj_lit_arena_len: n_obj_lit,
        instanceof_arena_ptr: instanceof_arena.as_mut_ptr(),
        instanceof_arena_idx: 0,
        instanceof_arena_len: n_instanceof,
        construct_arena_ptr: construct_arena.as_mut_ptr(),
        construct_arena_idx: 0,
        construct_arena_len: n_construct,
        vm,
    };
    c.epilogue_lbl = c.a.create_label();
    c.return_unwind_lbl = c.a.create_label();
    c.exc_lbl = c.a.create_label();
    c.exc_ret_lbl = c.a.create_label();
    c.stack_ovf_lbl = c.a.create_label();
    c.gc_call_unwind_lbl = c.a.create_label();
    c.pc_labels.reserve(chunk.code.len());
    for _ in 0..chunk.code.len() {
        let l = c.a.create_label();
        c.pc_labels.push(l);
    }

    c.emit_prologue();
    c.emit_body();
    c.emit_tails();

    // Return reusable scratch allocations before finishing!
    ics.scratch.is_jump_target = c.fast_plan.is_jump_target;
    ics.scratch.strict_eq_interned_str_pc = c.fast_plan.strict_eq_interned_str_pc;
    ics.scratch.skip_pc = c.fast_plan.skip_pc;
    ics.scratch.bb_cse = c.fast_plan.bb_cse;
    ics.scratch.pc_labels = c.pc_labels;

    let code = match c.a.finish() {
        Ok(bytes) => bytes,
        Err(msg) => return JitCompileOutcome::Failed(msg),
    };
    let entry_ptr = match exec_mem.emit_code(&code) {
        Ok(p) => p,
        Err(msg) => return JitCompileOutcome::Failed(msg),
    };
    if !prop_arena.is_empty() {
        ics.prop_ics.push(prop_arena);
    }
    if !set_arena.is_empty() {
        ics.set_ics.push(set_arena);
    }
    if !call_arena.is_empty() {
        ics.call_ics.push(call_arena);
    }
    if !str_const_arena.is_empty() {
        ics.str_const_cells.push(str_const_arena);
    }
    if !str_elem_arena.is_empty() {
        ics.str_elem_ics.push(str_elem_arena);
    }
    if !set_str_elem_arena.is_empty() {
        ics.set_str_elem_ics.push(set_str_elem_arena);
    }
    if !obj_lit_arena.is_empty() {
        ics.obj_lit_ics.push(obj_lit_arena);
    }
    if !instanceof_arena.is_empty() {
        ics.instanceof_ics.push(instanceof_arena);
    }
    if !construct_arena.is_empty() {
        ics.construct_ics.push(construct_arena);
    }
    if !str_switch_arena.is_empty() {
        ics.str_switch_cells.push(str_switch_arena);
    }
    let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
    JitCompileOutcome::Compiled {
        func,
        tier: JitTier::Baseline,
    }
}

/// Conservative sound forward liveness check: returns `true` ONLY if `reg` is guaranteed
/// never to be read along ANY reachable path starting from `start_pc` before overwrite/return.
fn is_reg_dead_from_gen(chunk: &Chunk, start_pc: usize, reg: u16) -> bool {
    let mut visited = Vec::new();
    let mut stamp = 0u32;
    let mut stack = Vec::new();
    is_reg_dead_from_gen_buf(chunk, start_pc, reg, &mut visited, &mut stamp, &mut stack, 128)
}

/// Zero-allocation reusable-buffer version of `is_reg_dead_from_gen` (eliminates per-query
/// `Vec` allocations during Baseline compilation!).
fn is_reg_dead_from_gen_buf(
    chunk: &Chunk,
    start_pc: usize,
    reg: u16,
    visited: &mut Vec<u32>,
    stamp_ctr: &mut u32,
    stack: &mut Vec<usize>,
    max_steps: usize,
) -> bool {
    let code = &chunk.code;
    let n = code.len();
    if start_pc >= n {
        return true;
    }
    // O(1) 1-instruction fast kill/use check (resolves ~90% of scratch registers with zero DFS!).
    let first = code[start_pc];
    match first.op {
        Op::ReturnUndefined => return true,
        Op::Return | Op::Throw => return first.a != reg,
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
            if first.dst == reg =>
        {
            return true;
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
        | Op::ForInKeys
        | Op::IterInit
        | Op::Yield
        | Op::YieldStar => {
            if first.a == reg {
                return false;
            }
            if first.dst == reg {
                return true;
            }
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
            if first.a == reg || first.b == reg {
                return false;
            }
            if first.dst == reg {
                return true;
            }
        }
        _ => {}
    }

    if visited.len() < n {
        visited.resize(n, 0);
    }
    *stamp_ctr = stamp_ctr.wrapping_add(1);
    if *stamp_ctr == 0 {
        visited.fill(0);
        *stamp_ctr = 1;
    }
    let stamp = *stamp_ctr;
    stack.clear();
    stack.push(start_pc);
    let mut steps = 0usize;
    while let Some(p) = stack.pop() {
        if p >= n {
            continue;
        }
        if visited[p] == stamp {
            continue;
        }
        visited[p] = stamp;
        steps += 1;
        if steps > max_steps {
            return false;
        }
        let ins = code[p];
        match ins.op {
            Op::ReturnUndefined => continue,
            Op::Return | Op::Throw => {
                if ins.a == reg {
                    return false;
                }
                continue;
            }
            Op::Jump => {
                let t = ins.get_u32() as usize;
                stack.push(t);
            }
            Op::JumpIfFalse | Op::JumpIfTrue | Op::JumpIfNullish | Op::JumpIfNotNullish => {
                if ins.dst == reg {
                    return false;
                }
                stack.push(p + 1);
                stack.push(ins.get_u32() as usize);
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                if ins.dst == reg || ins.a == reg {
                    return false;
                }
                stack.push(p + 1);
                stack.push(ins.b as usize);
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
            | Op::CreateClosure => {
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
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
            | Op::ForInKeys
            | Op::IterInit
            | Op::Yield
            | Op::YieldStar => {
                if ins.a == reg {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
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
                if ins.a == reg || ins.b == reg {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::SetProp | Op::DefineProp | Op::ArrayPush | Op::ArraySpread | Op::ObjectSpread => {
                if ins.dst == reg || ins.a == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::SetElem | Op::DefineComputedProp => {
                if ins.dst == reg || ins.a == reg || ins.b == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::SetGlobal | Op::DefineGlobal => {
                if ins.dst == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::SetUpvalue | Op::RequireObjectCoercible => {
                if ins.a == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::Inc | Op::Dec => {
                if ins.dst == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::Call | Op::Construct => {
                let argc = ins.flags as u16;
                if ins.a == reg || (reg >= ins.b && reg < ins.b.wrapping_add(argc)) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::CallThis => {
                let argc = ins.flags as u16;
                if ins.a == reg || ins.b == reg || (reg > ins.b && reg <= ins.b.wrapping_add(argc)) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::NewObjectLiteral => {
                let cnt = ins.flags as u16;
                if reg >= ins.b && reg < ins.b.wrapping_add(cnt) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::NewArray | Op::ConcatStr => {
                if reg >= ins.a && reg < ins.a.wrapping_add(ins.b) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::IterNext => {
                if ins.a == reg {
                    return false;
                }
                if ins.dst == reg || ins.b == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::IterClose => {
                if ins.a == reg || ins.b == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::PopHandler | Op::CloseUpvalues => {
                stack.push(p + 1);
            }
            Op::PushHandler => {
                stack.push(p + 1);
                if ins.a != 0xFFFF {
                    stack.push(ins.a as usize);
                }
                if ins.b != 0xFFFF {
                    stack.push(ins.b as usize);
                }
            }
            Op::LoadSuperCtor => match ins.flags {
                0 | 1 | 2 | 5 => {
                    if ins.dst == reg {
                        continue;
                    }
                    stack.push(p + 1);
                }
                3 | 9 | 13 | 20 => {
                    if ins.a == reg {
                        return false;
                    }
                    if ins.dst == reg {
                        continue;
                    }
                    stack.push(p + 1);
                }
                4 => {
                    if ins.a == reg {
                        return false;
                    }
                    stack.push(p + 1);
                }
                6 => continue,
                7 => {
                    if ins.a == reg || ins.b == reg {
                        return false;
                    }
                    if ins.dst == reg {
                        continue;
                    }
                    stack.push(p + 1);
                }
                22 => {
                    if ins.dst == reg || ins.a == reg {
                        return false;
                    }
                    stack.push(p + 1);
                }
                _ => return false,
            },
            Op::ConstructSpread => {
                if ins.a == reg || ins.b == reg {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::CallSpread => {
                if ins.a == reg || ins.b == reg || (ins.flags != 0 && ins.dst == reg) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::DefineMethod => {
                if ins.dst == reg || ins.a == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::CreateClass => {
                if ins.a == reg || (ins.b != 0xFFFF && ins.b == reg) {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            _ => return false,
        }
    }
    true
}

/// Compile synchronous generator `chunk_idx` directly into native x86-64 machine code (`BaselineGenFn`).
pub(crate) fn compile_generator_chunk_inner(
    exec_mem: &mut ExecMem,
    ics: &mut CompileIcStores<'_>,
    vm: &Vm,
    chunk_idx: usize,
    gplan: GenChunkPlan,
) -> Result<BaselineGenCode, &'static str> {
    let thunks = ensure_shared_thunks(exec_mem, ics.thunks).map_err(|_| "thunk_emit_failed")?;
    let chunk = &vm.program.chunks[chunk_idx];
    // Generator frames operate directly in-place on `GeneratorData.saved_regs` (`R13 = regs_ptr`),
    // so the native stack frame holds fixed spill slots, optional destructuring handlers,
    // scratch args buffer, and (iff captured locals exist) `cells_off`!
    let mut off = GEN_FIXED_SPILL_BYTES;
    let handlers_off = align_up(off, 16);
    if gplan.native_handlers {
        off = handlers_off + MAX_HANDLERS * 32;
    }
    let iters_off = align_up(off, 16);
    if !gplan.fast_iter_regs.is_empty() {
        off = iters_off + gplan.fast_iter_regs.len() * 16;
    }
    let args_off = align_up(off, 16);
    off = args_off + gplan.max_scratch.max(4) * 8;
    let cells_off = align_up(off, 8);
    if gplan.has_captured_locals {
        off = cells_off + align_up(gplan.frame_regs.max(1) * 4, 8);
    }

    // Detect fusible `Call`/`CallThis` + `Op::YieldStar` pairs (`yield* this.sub(...)`).
    let code_len = chunk.code.len();
    let mut fused_call_ys = std::mem::take(&mut ics.scratch.fused_call_ys);
    fused_call_ys.clear();
    let mut n_fused_ys = 0usize;
    let mut blocked_pc = std::mem::take(&mut ics.scratch.blocked_pc);
    blocked_pc.clear();
    if gplan.has_yield_star && code_len >= 3 {
        let mut is_jt = std::mem::take(&mut ics.scratch.is_jump_target);
        is_jt.clear();
        is_jt.resize(code_len, false);
        for ins in &chunk.code {
            match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ins.get_u32() as usize;
                    if t < code_len {
                        is_jt[t] = true;
                    }
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let t = ins.b as usize;
                    if t < code_len {
                        is_jt[t] = true;
                    }
                }
                Op::PushHandler => {
                    if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                        is_jt[ins.a as usize] = true;
                    }
                    if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                        is_jt[ins.b as usize] = true;
                    }
                }
                _ => {}
            }
        }
        fused_call_ys.resize(code_len, false);
        blocked_pc.resize(code_len, false);
        for pc in 0..(code_len - 2) {
            let ins = chunk.code[pc];
            if !matches!(ins.op, Op::Call | Op::CallThis) || is_jt[pc + 1] {
                continue;
            }
            let nxt = chunk.code[pc + 1];
            if nxt.op != Op::YieldStar || nxt.a != ins.dst {
                continue;
            }
            let is_cap = gplan.has_captured_locals
                && gplan
                    .captured_locals
                    .get(ins.dst as usize)
                    .copied()
                    .unwrap_or(false);
            if is_cap {
                continue;
            }
            if ins.dst == nxt.dst
                || is_reg_dead_from_gen_buf(
                    chunk,
                    pc + 2,
                    ins.dst,
                    &mut ics.scratch.dead_visited,
                    &mut ics.scratch.dead_stamp,
                    &mut ics.scratch.dead_stack,
                    64,
                )
            {
                fused_call_ys[pc] = true;
                blocked_pc[pc] = true;
                blocked_pc[pc + 1] = true;
                n_fused_ys += 1;
            }
        }
        ics.scratch.is_jump_target = is_jt;
    }

    let ys_out_off = align_up(off, 16);
    if n_fused_ys > 0 {
        off = ys_out_off + 32;
    }
    let ys_regs_off = align_up(off, 16);
    if n_fused_ys > 0 {
        // +4 extra padding slots allow branchless 4-wide unrolled `UNDEFINED` zero-fill!
        off = ys_regs_off + (INLINE_YS_MAX_REGS + 4) * 8;
    }
    let frame_bytes = align_up(off, 16);
    let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

    let fast_plan = analyze_baseline_fast_paths(
        vm,
        chunk,
        gplan.frame_regs,
        gplan.has_captured_locals,
        &gplan.captured_locals,
        &blocked_pc,
        ics.scratch,
    );
    ics.scratch.blocked_pc = blocked_pc;

    let is_async_fn = gplan.is_async_fn;
    let plan = ChunkPlan {
        frame_regs: gplan.frame_regs,
        max_scratch: gplan.max_scratch,
        has_handlers: gplan.native_handlers,
        has_finally: false,
        has_captured_locals: gplan.has_captured_locals,
        captured_locals: gplan.captured_locals,
        fast_iter_slot: gplan.fast_iter_slot,
        fast_iter_regs: gplan.fast_iter_regs,
        needs_entry_nt: false,
        needs_entry_args: false,
        fused_arguments_reg: None,
        skip_pack_rest_param: false,
        fused_super_at: Vec::new(),
    };

    let mut n_prop = 0usize;
    let mut n_set = 0usize;
    let mut n_call = 0usize;
    let mut n_str_const = 0usize;
    let mut n_str_elem = 0usize;
    let mut n_set_str_elem = 0usize;
    let mut n_obj_lit = 0usize;
    let mut n_instanceof = 0usize;
    let mut n_construct = 0usize;
    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => n_prop += 1,
            Op::SetProp => n_set += 1,
            Op::Call | Op::CallThis => n_call += 1,
            Op::LoadConst => {
                if let Some(Constant::Str(s)) = chunk.consts.get(ins.get_u32() as usize) {
                    if pinned_ascii_str_bits(vm, s).is_none() {
                        n_str_const += 1;
                    }
                }
            }
            Op::GetElem => n_str_elem += 1,
            Op::SetElem => n_set_str_elem += 1,
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                if count <= INLINE_SLOTS
                    && chunk
                        .obj_site_keys_opt(ins.a as usize)
                        .is_some_and(|keys| keys.len() == count)
                {
                    n_obj_lit += 1;
                }
            }
            Op::Instanceof => n_instanceof += 1,
            Op::Construct => n_construct += 1,
            _ => {}
        }
    }
    let mut prop_arena = vec![PropIcCell::EMPTY; n_prop].into_boxed_slice();
    let mut set_arena = vec![SetPropIcCell::EMPTY; n_set].into_boxed_slice();
    let mut call_arena = vec![CallIcCell::EMPTY; n_call].into_boxed_slice();
    let mut fused_ys_arena = vec![FusedYsIcCell::EMPTY; n_fused_ys].into_boxed_slice();
    let mut str_const_arena = vec![StrConstCell::EMPTY; n_str_const].into_boxed_slice();
    let mut str_elem_arena = vec![StrElemIcCell::EMPTY; n_str_elem].into_boxed_slice();
    let mut set_str_elem_arena = vec![SetStrElemIcCell::EMPTY; n_set_str_elem].into_boxed_slice();
    let mut obj_lit_arena = vec![ObjLitIcCell::EMPTY; n_obj_lit].into_boxed_slice();
    let mut instanceof_arena = vec![InstanceofIcCell::EMPTY; n_instanceof].into_boxed_slice();
    let mut construct_arena = vec![ConstructIcCell::EMPTY; n_construct].into_boxed_slice();
    let mut str_switch_arena: Box<[StrSwitchCell]> = if fast_plan.n_str_switches > 0 {
        fast_plan
            .str_switches
            .iter()
            .flatten()
            .map(|sw| StrSwitchCell::new(chunk_idx as u32, &sw.const_indices))
            .collect::<Vec<_>>()
            .into_boxed_slice()
    } else {
        Vec::new().into_boxed_slice()
    };

    let ascii_sids_identity = vm
        .heap
        .ascii_char_sids
        .iter()
        .enumerate()
        .all(|(b, &sid)| sid == (b as u32) + 1);
    let chunk_has_prop_feedback = chunk.prop_ics.iter().any(|ic| ic.state != 0);
    let mut pc_labels = std::mem::take(&mut ics.scratch.pc_labels);
    pc_labels.clear();
    let est_code_cap = 256 + chunk.code.len() * 64;
    let mut c = Emitter {
        a: Assembler::with_capacity(est_code_cap),
        thunks,
        str_iter_clean_cell_ptr: ics.str_iter_clean_cell as usize,
        ascii_sids_identity,
        chunk_has_prop_feedback,
        mode: CompileMode::Generator,
        gen_has_yield_star: gplan.has_yield_star,
        fused_call_ys,
        fast_plan,
        bb_this_regs: 0,
        chunk_idx,
        chunk,
        plan,
        entry_nt_off: 0,
        entry_args_off: 0,
        handlers_off: handlers_off as i32,
        finally_stack_off: 0,
        iters_off: iters_off as i32,
        regs_off: 0,
        args_off: args_off as i32,
        cells_off: cells_off as i32,
        ys_out_off: ys_out_off as i32,
        ys_regs_off: ys_regs_off as i32,
        frame_bytes: frame_bytes as i32,
        max_direct_depth,
        epilogue_lbl: Label_placeholder(),
        return_unwind_lbl: Label_placeholder(),
        exc_lbl: Label_placeholder(),
        exc_ret_lbl: Label_placeholder(),
        stack_ovf_lbl: Label_placeholder(),
        gc_call_unwind_lbl: Label_placeholder(),
        gen_return_lbl: Label_placeholder(),
        gen_yield_lbl: Label_placeholder(),
        gen_await_lbl: Label_placeholder(),
        gen_bailout_lbl: Label_placeholder(),
        gen_jmptbl_lbl: Label_placeholder(),
        pc_labels,
        prop_arena_ptr: prop_arena.as_mut_ptr(),
        prop_arena_idx: 0,
        prop_arena_len: n_prop,
        set_arena_ptr: set_arena.as_mut_ptr(),
        set_arena_idx: 0,
        set_arena_len: n_set,
        call_arena_ptr: call_arena.as_mut_ptr(),
        call_arena_idx: 0,
        call_arena_len: n_call,
        fused_ys_arena_ptr: fused_ys_arena.as_mut_ptr(),
        fused_ys_arena_idx: 0,
        fused_ys_arena_len: n_fused_ys,
        str_switch_arena_ptr: str_switch_arena.as_mut_ptr(),
        str_switch_arena_idx: 0,
        str_switch_arena_len: str_switch_arena.len(),
        str_const_arena_ptr: str_const_arena.as_mut_ptr(),
        str_const_arena_idx: 0,
        str_const_arena_len: n_str_const,
        str_elem_arena_ptr: str_elem_arena.as_mut_ptr(),
        str_elem_arena_idx: 0,
        str_elem_arena_len: n_str_elem,
        set_str_elem_arena_ptr: set_str_elem_arena.as_mut_ptr(),
        set_str_elem_arena_idx: 0,
        set_str_elem_arena_len: n_set_str_elem,
        obj_lit_arena_ptr: obj_lit_arena.as_mut_ptr(),
        obj_lit_arena_idx: 0,
        obj_lit_arena_len: n_obj_lit,
        instanceof_arena_ptr: instanceof_arena.as_mut_ptr(),
        instanceof_arena_idx: 0,
        instanceof_arena_len: n_instanceof,
        construct_arena_ptr: construct_arena.as_mut_ptr(),
        construct_arena_idx: 0,
        construct_arena_len: n_construct,
        vm,
    };
    c.epilogue_lbl = c.a.create_label();
    c.return_unwind_lbl = c.a.create_label();
    c.exc_lbl = c.a.create_label();
    c.exc_ret_lbl = c.a.create_label();
    c.stack_ovf_lbl = c.a.create_label();
    c.gc_call_unwind_lbl = c.a.create_label();
    c.gen_return_lbl = c.a.create_label();
    c.gen_yield_lbl = c.a.create_label();
    c.gen_await_lbl = c.a.create_label();
    c.gen_bailout_lbl = c.a.create_label();
    c.gen_jmptbl_lbl = c.a.create_label();
    c.pc_labels.reserve(chunk.code.len());
    for _ in 0..chunk.code.len() {
        let l = c.a.create_label();
        c.pc_labels.push(l);
    }

    c.emit_gen_prologue();
    c.emit_body();
    c.emit_tails();

    // Return reusable scratch allocations before finishing!
    ics.scratch.is_jump_target = c.fast_plan.is_jump_target;
    ics.scratch.strict_eq_interned_str_pc = c.fast_plan.strict_eq_interned_str_pc;
    ics.scratch.skip_pc = c.fast_plan.skip_pc;
    ics.scratch.bb_cse = c.fast_plan.bb_cse;
    ics.scratch.pc_labels = c.pc_labels;
    ics.scratch.fused_call_ys = c.fused_call_ys;

    let code = c.a.finish().map_err(|_| "gen_assembler_error")?;
    let entry_ptr = exec_mem
        .emit_code(&code)
        .map_err(|_| "gen_exec_mem_failed")?;
    if !prop_arena.is_empty() {
        ics.prop_ics.push(prop_arena);
    }
    if !set_arena.is_empty() {
        ics.set_ics.push(set_arena);
    }
    if !call_arena.is_empty() {
        ics.call_ics.push(call_arena);
    }
    if !fused_ys_arena.is_empty() {
        ics.fused_ys_ics.push(fused_ys_arena);
    }
    if !str_const_arena.is_empty() {
        ics.str_const_cells.push(str_const_arena);
    }
    if !str_elem_arena.is_empty() {
        ics.str_elem_ics.push(str_elem_arena);
    }
    if !set_str_elem_arena.is_empty() {
        ics.set_str_elem_ics.push(set_str_elem_arena);
    }
    if !obj_lit_arena.is_empty() {
        ics.obj_lit_ics.push(obj_lit_arena);
    }
    if !instanceof_arena.is_empty() {
        ics.instanceof_ics.push(instanceof_arena);
    }
    if !construct_arena.is_empty() {
        ics.construct_ics.push(construct_arena);
    }
    if !str_switch_arena.is_empty() {
        ics.str_switch_cells.push(str_switch_arena);
    }
    let func: BaselineGenFn = unsafe { std::mem::transmute::<*const u8, BaselineGenFn>(entry_ptr) };
    let num_regs = gplan.frame_regs as u16;
    if !is_async_fn {
        ics.gen_reg_tokens.push(register_gen_entry(
            vm,
            chunk_idx,
            func,
            num_regs,
            gplan.has_yield_star,
        ));
    }
    Ok(BaselineGenCode {
        func,
        num_regs,
        code_len: chunk.code.len() as u32,
        has_bailouts: gplan.has_bailouts,
    })
}

#[allow(non_snake_case)]
fn Label_placeholder() -> Label {
    // Overwritten immediately before use in `compile_chunk` / `compile_generator_chunk_inner`.
    Assembler::with_capacity(0).create_label()
}

struct Emitter<'a> {
    a: Assembler,
    thunks: BaselineSharedThunks,
    str_iter_clean_cell_ptr: usize,
    ascii_sids_identity: bool,
    chunk_has_prop_feedback: bool,
    mode: CompileMode,
    gen_has_yield_star: bool,
    fused_call_ys: Vec<bool>,
    fast_plan: BaselineFastPlan,
    bb_this_regs: u64,
    chunk_idx: usize,
    chunk: &'a Chunk,
    plan: ChunkPlan,
    entry_nt_off: i32,
    entry_args_off: i32,
    handlers_off: i32,
    finally_stack_off: i32,
    iters_off: i32,
    regs_off: i32,
    args_off: i32,
    cells_off: i32,
    ys_out_off: i32,
    ys_regs_off: i32,
    frame_bytes: i32,
    max_direct_depth: usize,
    epilogue_lbl: Label,
    return_unwind_lbl: Label,
    exc_lbl: Label,
    exc_ret_lbl: Label,
    stack_ovf_lbl: Label,
    gc_call_unwind_lbl: Label,
    gen_return_lbl: Label,
    gen_yield_lbl: Label,
    gen_await_lbl: Label,
    gen_bailout_lbl: Label,
    gen_jmptbl_lbl: Label,
    pc_labels: Vec<Label>,
    prop_arena_ptr: *mut PropIcCell,
    prop_arena_idx: usize,
    prop_arena_len: usize,
    set_arena_ptr: *mut SetPropIcCell,
    set_arena_idx: usize,
    set_arena_len: usize,
    call_arena_ptr: *mut CallIcCell,
    call_arena_idx: usize,
    call_arena_len: usize,
    fused_ys_arena_ptr: *mut FusedYsIcCell,
    fused_ys_arena_idx: usize,
    fused_ys_arena_len: usize,
    str_switch_arena_ptr: *mut StrSwitchCell,
    str_switch_arena_idx: usize,
    str_switch_arena_len: usize,
    str_const_arena_ptr: *mut StrConstCell,
    str_const_arena_idx: usize,
    str_const_arena_len: usize,
    str_elem_arena_ptr: *mut StrElemIcCell,
    str_elem_arena_idx: usize,
    str_elem_arena_len: usize,
    set_str_elem_arena_ptr: *mut SetStrElemIcCell,
    set_str_elem_arena_idx: usize,
    set_str_elem_arena_len: usize,
    obj_lit_arena_ptr: *mut ObjLitIcCell,
    obj_lit_arena_idx: usize,
    obj_lit_arena_len: usize,
    instanceof_arena_ptr: *mut InstanceofIcCell,
    instanceof_arena_idx: usize,
    instanceof_arena_len: usize,
    construct_arena_ptr: *mut ConstructIcCell,
    construct_arena_idx: usize,
    construct_arena_len: usize,
    vm: &'a Vm,
}

impl<'a> Emitter<'a> {
    #[inline(always)]
    fn return_lbl(&self) -> Label {
        match self.mode {
            CompileMode::Normal => self.epilogue_lbl,
            CompileMode::Generator => self.gen_return_lbl,
        }
    }

    #[inline(always)]
    fn any_captured_range(&self, start: u16, count: usize) -> bool {
        if !self.plan.has_captured_locals {
            return false;
        }
        for i in 0..count {
            if self.is_captured(start + i as u16) {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn emit_gen_bailout_at(&mut self, bail_pc: usize) {
        self.a.mov_r_imm32(Reg::Rcx, bail_pc as u32);
        self.a.jmp(self.gen_bailout_lbl);
    }

    #[inline(always)]
    fn fast_iter_slot_for(&self, reg: u16) -> i16 {
        self.plan
            .fast_iter_slot
            .get(reg as usize)
            .copied()
            .unwrap_or(-1)
    }
    #[inline(always)]
    fn site_val(&self, pc: usize) -> u64 {
        ((self.chunk_idx as u64) << 32) | (pc as u64)
    }

    #[inline(always)]
    fn is_captured(&self, reg: u16) -> bool {
        self.plan.has_captured_locals
            && self
                .plan
                .captured_locals
                .get(reg as usize)
                .copied()
                .unwrap_or(false)
    }

    /// Loads `reg` into `dst`, using `R10` and `R11` ONLY when captured.
    fn load_reg_val(&mut self, dst: Reg, reg: u16) {
        debug_assert!(dst != Reg::R10 && dst != Reg::R11);
        let disp = (reg as i32) * 8;
        if !self.is_captured(reg) {
            self.a.mov_rm64(dst, Reg::R13, disp);
            return;
        }
        let from_stack = self.a.create_label();
        let done = self.a.create_label();
        let cell_disp = self.cells_off + (reg as i32) * 4;
        self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
        self.a.cmp32_ri(Reg::R10, -1);
        self.a.jcc(Cc::E, from_stack);
        self.a.shl_ri(Reg::R10, 4);
        self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
        self.a.add_rr(Reg::R10, Reg::R11);
        self.a.mov_rm64(dst, Reg::R10, 8);
        self.a.jmp(done);
        self.a.bind_label(from_stack);
        self.a.mov_rm64(dst, Reg::R13, disp);
        self.a.bind_label(done);
    }

    /// Store `src` into JS register `reg`, mirroring to its `UpvalueState::Closed` cell if captured.
    /// Clobbers `R10` and `R11` ONLY when `reg` is captured.
    fn store_reg_val(&mut self, reg: u16, src: Reg) {
        debug_assert!(src != Reg::R10 && src != Reg::R11);
        let disp = (reg as i32) * 8;
        self.a.mov_mr64(Reg::R13, disp, src);
        if !self.is_captured(reg) {
            return;
        }
        let done = self.a.create_label();
        let cell_disp = self.cells_off + (reg as i32) * 4;
        self.a.mov_rm32(Reg::R10, Reg::Rsp, cell_disp);
        self.a.cmp32_ri(Reg::R10, -1);
        self.a.jcc(Cc::E, done);
        self.a.shl_ri(Reg::R10, 4);
        self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_UPVALUES_PTR_OFF);
        self.a.add_rr(Reg::R10, Reg::R11);
        self.a.mov_mr64(Reg::R10, 8, src);
        self.a.bind_label(done);
    }

    /// Guard that `String.prototype[Symbol.iterator]` and `%IteratorPrototype%` / `Object.prototype`
    /// `{next, return}` are verified unmodified for `(vm_id, ckpt_epoch, proto_epoch)`.
    /// Clobbers ONLY `R10`, `R11`, `Rcx` (preserves `Rsi`, `Rdx`, `R8`, `R9`, `Rax`).
    #[inline]
    fn emit_guard_str_iter_clean(&mut self, miss_lbl: Label) {
        self.a
            .mov_r_imm64(Reg::R10, self.str_iter_clean_cell_ptr as u64);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R10, 16); // cell.proto_epoch
        self.a.jcc(Cc::Ne, miss_lbl);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_INSTANCE_ID_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R10, 0); // cell.vm_id
        self.a.jcc(Cc::Ne, miss_lbl);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_CKPT_DELTA_OFF);
        self.a.mov_rm64(Reg::R11, Reg::Rbx, VM_CKPT_FULL_OFF);
        self.a.add_rr(Reg::Rcx, Reg::R11);
        self.a.cmp_rm64(Reg::Rcx, Reg::R10, 8); // cell.ckpt_epoch
        self.a.jcc(Cc::Ne, miss_lbl);
    }

    /// Reload cached `objs_ptr` (`r12`) from `vm.objects_ptr`.
    #[inline(always)]
    fn reload_objs_ptr(&mut self) {
        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    }

    /// Jump to `exc_lbl` if `reg == JIT_EXCEPTION_BITS` (clobbers `RCX`).
    #[inline(always)]
    fn check_exc(&mut self, reg: Reg) {
        debug_assert!(reg != Reg::Rcx);
        self.a.mov_r_imm64(Reg::Rcx, JIT_EXCEPTION_BITS);
        self.a.cmp_rr(reg, Reg::Rcx);
        self.a.jcc(Cc::E, self.exc_lbl);
    }

    /// Box signed 32-bit value in `src32` (zero-extended in `src`) with `TAG_INT` into `dst`.
    /// Note: caller must ensure upper 32 bits of `src` are zero (e.g. from any 32-bit ALU op).
    #[inline(always)]
    fn box_int_zext(&mut self, dst: Reg, src: Reg) {
        debug_assert!(dst != src);
        self.a.mov_r_imm64(dst, TAG_INT);
        self.a.or_rr(dst, src);
    }

    /// Emit branchless L1 8 KiB generational card-table write barrier:
    /// `vm.dirty_cards_ptr[(oid >> 9) & 8191] = 1`.
    ///
    /// `oid_reg` holds `oid` in its low 32 bits (preserved unless aliased with a scratch reg).
    /// `ptr_tmp`, `idx_tmp`, `one_tmp` must be three distinct scratch registers (`idx_tmp != Rsp`).
    #[inline]
    fn emit_write_barrier(&mut self, oid_reg: Reg, ptr_tmp: Reg, idx_tmp: Reg, one_tmp: Reg) {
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

    /// Emit 4-instruction bump-pointer nursery fast path (`vm.nursery_cur < vm.nursery_end`):
    /// yields the allocated `oid` (zero-extended `u32`) in `dst_oid` and falls straight through
    /// into `have_oid`. When `nursery_cur >= nursery_end` (e.g. nursery exhausted or not yet
    /// active), branches to `try_free` (emitted via `emit_alloc_obj_free_fallback` in cold code).
    ///
    /// Returns `(retry_lbl, try_free_lbl, have_oid_lbl)`.
    #[inline]
    fn emit_alloc_obj_fast(&mut self, dst_oid: Reg, tmp1: Reg) -> (Label, Label, Label) {
        debug_assert!(dst_oid != tmp1);
        let retry_lbl = self.a.create_label();
        let try_free_lbl = self.a.create_label();
        let have_oid_lbl = self.a.create_label();

        self.a.bind_label(retry_lbl);
        self.a
            .mov_rm32(dst_oid, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
        self.a
            .cmp_rm32(dst_oid, Reg::Rbx, VM_NURSERY_END_OFF as i32);
        self.a.jcc(Cc::Ae, try_free_lbl);
        self.a.lea(tmp1, dst_oid, 1);
        self.a
            .mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, tmp1);

        self.a.bind_label(have_oid_lbl);
        (retry_lbl, try_free_lbl, have_oid_lbl)
    }

    /// Cold fallback for `emit_alloc_obj_fast`: pops an `oid` from `vm.jit_free_buf` into
    /// `dst_oid` if non-empty (jumping to `have_oid_lbl`), or jumps to `refill_lbl` when empty.
    #[inline]
    fn emit_alloc_obj_free_fallback(
        &mut self,
        try_free_lbl: Label,
        have_oid_lbl: Label,
        refill_lbl: Label,
        dst_oid: Reg,
        tmp1: Reg,
        tmp2: Reg,
    ) {
        debug_assert!(dst_oid != tmp1 && dst_oid != tmp2 && tmp1 != tmp2);
        self.a.bind_label(try_free_lbl);
        self.a.mov_rm32(tmp1, Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF);
        self.a.test32_rr(tmp1, tmp1);
        self.a.jcc(Cc::E, refill_lbl);
        self.a.sub32_ri(tmp1, 1);
        self.a.mov_mr32(Reg::Rbx, VM_JIT_FREE_BUF_LEN_OFF, tmp1);
        self.a.mov_rm64(tmp2, Reg::Rbx, VM_JIT_FREE_BUF_PTR_OFF);
        self.a.mov_rm32_sib(dst_oid, tmp2, tmp1, 4, 0);
        self.a.jmp(have_oid_lbl);
    }

    /// Emit `emit_prologue`: save callee-saved regs, align stack, init locals/args/rest/cells/handlers,
    /// load `objs_ptr`, and decrement Tier-2 promotion counter.
    fn emit_prologue(&mut self) {
        // Entry: rsp % 16 == 8. Push 5 callee-saved regs (40B) => rsp % 16 == 0!
        self.a.push(Reg::Rbx);
        self.a.push(Reg::R12);
        self.a.push(Reg::R13);
        self.a.push(Reg::R14);
        self.a.push(Reg::R15);
        self.a.sub_ri(Reg::Rsp, self.frame_bytes);

        // Pin callee-saved registers
        self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
        if self.chunk.is_derived_ctor {
            // ECMA-262 §10.2.1: derived constructors always begin with uninitialized `this` (TDZ sentinel).
            self.a.mov_r_imm64(Reg::R14, Value::EMPTY.bits());
        } else {
            self.a.mov_rr(Reg::R14, Reg::Rsi); // this_val
        }
        self.a.lea(Reg::R13, Reg::Rsp, self.regs_off); // regs_base
        self.a.lea(Reg::R15, Reg::Rsp, self.args_off); // scratch_args
        // Note: RDX = args_ptr, ECX = argc stay live through steps below.

        // Save incoming `(args_ptr, argc)` for zero-alloc fused `super(...arguments)` / `super(...rest)`
        if self.plan.needs_entry_args {
            self.a.mov_mr64(Reg::Rsp, self.entry_args_off, Reg::Rdx);
            self.a.mov32_rr(Reg::R8, Reg::Rcx); // zero-extend argc to u64
            self.a.mov_mr64(Reg::Rsp, self.entry_args_off + 8, Reg::R8);
        }
        // Save immutable incoming `vm.current_new_target` for `new.target` and `super(...)`
        if self.plan.needs_entry_nt {
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
            self.a.mov_mr64(Reg::Rsp, self.entry_nt_off, Reg::Rax);
        }

        // Initialize regs[0..frame_regs] = Value::UNDEFINED
        let n_regs = self.plan.frame_regs;
        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        if n_regs <= 8 {
            for i in 0..n_regs {
                self.a.mov_mr64(Reg::R13, (i * 8) as i32, Reg::Rax);
            }
        } else {
            self.a.xor32_rr(Reg::R8, Reg::R8);
            let fill_lbl = self.a.create_label();
            self.a.bind_label(fill_lbl);
            self.a.mov_mr64_sib(Reg::R13, Reg::R8, 8, 0, Reg::Rax);
            self.a.add_ri(Reg::R8, 1);
            self.a.cmp_ri(Reg::R8, n_regs as i32);
            self.a.jcc(Cc::B, fill_lbl);
        }

        // Copy arguments 0..min(argc, param_count) into regs[0..param_count]
        let pc_count = self.chunk.param_count as usize;
        if pc_count > 0 {
            let args_done = self.a.create_label();
            let copy_loop = self.a.create_label();
            self.a.mov32_rr(Reg::R8, Reg::Rcx); // r8 = argc (u64)
            self.a.mov_r_imm32(Reg::R9, pc_count as u32);
            self.a.cmp_rr(Reg::R8, Reg::R9);
            self.a.cmovcc(Cc::A, Reg::R8, Reg::R9); // r8 = min(argc, param_count)
            self.a.test_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::E, args_done);
            self.a.xor32_rr(Reg::R9, Reg::R9);
            self.a.bind_label(copy_loop);
            self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::R9, 8, 0);
            self.a.mov_mr64_sib(Reg::R13, Reg::R9, 8, 0, Reg::Rax);
            self.a.add_ri(Reg::R9, 1);
            self.a.cmp_rr(Reg::R9, Reg::R8);
            self.a.jcc(Cc::B, copy_loop);
            self.a.bind_label(args_done);
        }

        // Pack `...rest` parameter into regs[param_count] if present (skipped when 100% fused into `super(...rest)`!)
        if self.chunk.has_rest_param && !self.plan.skip_pack_rest_param {
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::Rdx); // args_ptr
            self.a.mov32_rr(Reg::Rdx, Reg::Rcx); // argc
            self.a.mov_r_imm32(Reg::Rcx, pc_count as u32); // fixed_params
            self.a
                .call_abs(jit_v06_helpers::jit_pack_rest_args as *const () as usize);
            self.a.mov_mr64(Reg::R13, (pc_count * 8) as i32, Reg::Rax);
        }

        // Initialize captured-local cell_ids to u32::MAX (-1) if needed
        if self.plan.has_captured_locals {
            self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
            self.a.mov_r_imm32(Reg::R9, n_regs.max(1) as u32);
            let cell_loop = self.a.create_label();
            self.a.bind_label(cell_loop);
            self.a.mov_mi32(Reg::R8, 0, -1);
            self.a.add_ri(Reg::R8, 4);
            self.a.sub_ri(Reg::R9, 1);
            self.a.jcc(Cc::Ne, cell_loop);
        }

        // Initialize try/catch/finally handler stack & per-frame pending-finally stack if needed
        if self.plan.has_handlers {
            self.a.mov_mi64_sext(Reg::Rsp, HANDLER_SP_OFF, 0);
        }
        if self.plan.has_finally {
            self.a.mov_mi64_sext(Reg::Rsp, FINALLY_SP_OFF, 0);
        }
        if self.fast_plan.n_bb_cse > 0 {
            self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
            self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
        }

        // Zero all zero-alloc stack-iterator `fast_arr_bits` slots if present
        if !self.plan.fast_iter_regs.is_empty() {
            for i in 0..self.plan.fast_iter_regs.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.iters_off + (i as i32) * 16, 0);
            }
        }

        // Load objs_ptr into pinned R12
        self.reload_objs_ptr();

        // Tier-2 promotion countdown on function entry
        self.emit_tier_promote_check();
    }

    /// Emit `BaselineGenFn` prologue: save callee-saved regs, pin `vm` (RBX), in-place `regs_ptr`
    /// (R13), `this_bits` (R14), scratch args (R15), save `(out_pc, out_dst_reg, out_status)`,
    /// load `objs_ptr` (R12), and jump O(1) via embedded 5-byte `resume_pc` jump table!
    fn emit_gen_prologue(&mut self) {
        // SysV AMD64 entry (RSP % 16 == 8):
        // RDI=vm, RSI=regs_ptr, RDX=this_bits, ECX=resume_pc, R8=out_pc, R9=out_dst_reg, [RSP+8]=out_status.
        // Push 5 callee-saved regs (40B) => RSP % 16 == 0, [RSP+48] = arg7 (out_status)!
        self.a.push(Reg::Rbx);
        self.a.push(Reg::R12);
        self.a.push(Reg::R13);
        self.a.push(Reg::R14);
        self.a.push(Reg::R15);
        self.a.mov_rm64(Reg::R10, Reg::Rsp, 48); // out_status: *mut u32
        self.a.sub_ri(Reg::Rsp, self.frame_bytes);

        self.a.mov_rr(Reg::Rbx, Reg::Rdi); // vm_ptr
        self.a.mov_rr(Reg::R13, Reg::Rsi); // regs_ptr (in-place GeneratorData.saved_regs!)
        self.a.mov_rr(Reg::R14, Reg::Rdx); // this_bits
        self.a.lea(Reg::R15, Reg::Rsp, self.args_off); // scratch_args

        self.a.mov_mr64(Reg::Rsp, GEN_OUT_PC_OFF, Reg::R8);
        self.a.mov_mr64(Reg::Rsp, GEN_OUT_DST_OFF, Reg::R9);
        self.a.mov_mr64(Reg::Rsp, GEN_OUT_STATUS_OFF, Reg::R10);

        // Initialize captured-local cell_ids to u32::MAX (-1) & clear live-cells flag (preserves ECX=resume_pc!).
        if self.plan.has_captured_locals {
            self.a.mov_mi64_sext(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
            self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
            self.a
                .mov_r_imm32(Reg::R9, self.plan.frame_regs.max(1) as u32);
            let cell_loop = self.a.create_label();
            self.a.bind_label(cell_loop);
            self.a.mov_mi32(Reg::R8, 0, -1);
            self.a.add_ri(Reg::R8, 4);
            self.a.sub_ri(Reg::R9, 1);
            self.a.jcc(Cc::Ne, cell_loop);

            // On resume (`resume_pc != 0`), hydrate `cells_off` from `GeneratorData.saved_upvalues`
            // so pre-await closures share live `UpvalueState::Closed` cells natively!
            let skip_load_cells = self.a.create_label();
            self.a.test32_rr(Reg::Rcx, Reg::Rcx);
            self.a.jcc(Cc::E, skip_load_cells);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::R13);
            self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
            self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
            self.a
                .call_abs(baseline_gen_load_cells as *const () as usize);
            self.a.mov_mr64(Reg::Rsp, GEN_HAS_CELLS_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
            self.a.bind_label(skip_load_cells);
        }
        if !self.plan.fast_iter_regs.is_empty() {
            for slot_idx in 0..self.plan.fast_iter_regs.len() {
                self.a
                    .mov_mi64_sext(Reg::Rsp, self.iters_off + (slot_idx as i32) * 16, 0);
            }
        }
        if self.plan.has_handlers {
            self.a.mov_mi64_sext(Reg::Rsp, HANDLER_SP_OFF, 0);
        }
        if self.fast_plan.n_bb_cse > 0 {
            self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
            self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
        }

        self.reload_objs_ptr();

        // Zero-extend resume_pc (u32 in ECX) and dispatch:
        // Direct predicted branch for `init_pc` (100% of fresh `yield*` starts!) and up to 3
        // `Op::Yield` resume PCs (covers small leaf generators with ZERO indirect jump!), falling
        // back to the O(1) embedded jump table for all other resume PCs.
        self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
        let mut fast_pcs: [usize; 4] = [usize::MAX; 4];
        let mut n_fast = 0usize;
        if !self.chunk.is_async {
            for (i, ins) in self.chunk.code.iter().take(64).enumerate() {
                if ins.op == Op::Yield && ins.flags == 1 && i + 1 < self.chunk.code.len() {
                    fast_pcs[0] = i + 1;
                    n_fast = 1;
                    break;
                }
            }
            for (i, ins) in self.chunk.code.iter().enumerate() {
                if n_fast >= 4 {
                    break;
                }
                if ins.op == Op::Yield && ins.flags == 0 && i + 1 < self.chunk.code.len() {
                    let rpc = i + 1;
                    if !fast_pcs[..n_fast].contains(&rpc) {
                        fast_pcs[n_fast] = rpc;
                        n_fast += 1;
                    }
                }
            }
        }
        for &rpc in &fast_pcs[..n_fast] {
            self.a.cmp32_ri(Reg::Rcx, rpc as i32);
            self.a.jcc(Cc::E, self.pc_labels[rpc]);
        }
        self.a.cmp_ri(Reg::Rcx, self.chunk.code.len() as i32);
        self.a.jcc(Cc::Ae, self.gen_bailout_lbl);
        self.a.lea_sib(Reg::Rdx, Reg::Rcx, Reg::Rcx, 4, 0); // resume_pc * 5
        self.a.lea_rip_label(Reg::Rax, self.gen_jmptbl_lbl);
        self.a.add_rr(Reg::Rax, Reg::Rdx);
        self.a.jmp_r(Reg::Rax);
    }

    /// Decrement `vm.jit_tier_counters_ptr[chunk_idx]` and call `jit_promote_chunk` when `<= 0`.
    fn emit_tier_promote_check(&mut self) {
        let no_promo = self.a.create_label();
        let do_promo = self.a.create_label();
        self.a
            .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_TIER_COUNTERS_PTR_OFF);
        self.a.test_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, no_promo);
        self.a
            .sub_m32_i(Reg::Rax, (self.chunk_idx * 4) as i32, 1);
        self.a.jcc(Cc::Le, do_promo);
        self.a.bind_label(no_promo);

        self.a.enter_cold();
        self.a.bind_label(do_promo);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
        self.a
            .call_abs(jit_v06_helpers::jit_promote_chunk as *const () as usize);
        self.a.jmp(no_promo);
        self.a.leave_cold();
    }

    /// Decrement `vm.jit_tier_counters_ptr[chunk_idx]` at loop backedge `target_pc` and, when
    /// `<= 0`, promote to Tier-2 AND immediately transfer mid-loop into Tier-2 OSR (`JitOsrFn`)!
    /// Unlocks Call-#1 Tier-2 optimization on single-call hot loops (e.g. `08_regexp` `5.58→1.49ms`).
    fn emit_tier_promote_check_osr(&mut self, target_pc: usize) {
        let no_promo = self.a.create_label();
        let do_promo = self.a.create_label();
        self.a
            .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_TIER_COUNTERS_PTR_OFF);
        self.a.test_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, no_promo);
        self.a
            .sub_m32_i(Reg::Rax, (self.chunk_idx * 4) as i32, 1);
        self.a.jcc(Cc::Le, do_promo);
        self.a.bind_label(no_promo);

        self.a.enter_cold();
        self.a.bind_label(do_promo);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
        self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
        self.a.mov_rr(Reg::Rcx, Reg::R14); // this_val
        self.a.mov_rr(Reg::R8, Reg::R13); // regs_ptr
        self.a.mov_r_imm32(Reg::R9, self.chunk.max_regs as u32);
        self.a
            .call_abs(jit_v06_helpers::jit_promote_chunk_osr as *const () as usize);
        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
        self.a.jcc(Cc::Ne, self.epilogue_lbl);
        self.reload_objs_ptr();
        self.a.jmp(no_promo);
        self.a.leave_cold();
    }

    /// Emit loop-backedge checks before jumping to `target_pc <= pc`:
    /// - In `Normal` mode: interrupt poll, Tier-2 counter decrement, transient GC safepoint spill.
    /// - In `Generator` mode: bail out cleanly (`GEN_STATUS_BAILOUT` at `target_pc`) on interrupt
    ///   or `vm.gc_requested != 0` — zero register copy since `R13` is already `saved_regs`!
    fn emit_backedge_checks(&mut self, target_pc: usize) {
        if self.mode == CompileMode::Generator {
            // Handle sandbox interrupts/fuel/timeout inline via `jit_check_interrupt(vm, 1)` so
            // active `INTERRUPT_BUDGET_WATCH` sandboxes (Convex `timeout_ms`/`max_heap_bytes`/fuel)
            // NEVER bail out to the interpreter on every loop backedge!
            let do_int = self.a.create_label();
            let no_int = self.a.create_label();
            self.a
                .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rax, 0, 0);
            self.a.jcc(Cc::Ne, do_int);
            self.a.bind_label(no_int);

            let bail_gc = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, bail_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_int);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, 1);
            self.a
                .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_lbl);
            self.a.jmp(no_int);

            self.a.bind_label(bail_gc);
            // Bail out for GC when `vm.jit_depth <= 1` (so unwinding reaches `jit_depth == 0`
            // where `maybe_collect_garbage_safe()` can collect!). Under high sandbox memory
            // pressure (`gc_requested >= 2`), also check `jit_gen_should_bail_nested_gc` so
            // nested generators participate cleanly in multi-frame unwind down to `jit_depth == 0`.
            let do_gen_bail = self.a.create_label();
            self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
            self.a.jcc(Cc::Be, do_gen_bail);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 2);
            self.a.jcc(Cc::B, no_gc);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_gen_should_bail_nested_gc as *const () as usize);
            self.reload_objs_ptr();
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, no_gc);
            self.a.bind_label(do_gen_bail);
            if self.plan.has_captured_locals && !self.chunk.is_async {
                self.a.cmp_m64_i(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
            }
            self.emit_gen_bailout_at(target_pc);
            self.a.leave_cold();
            return;
        }
        // 1. Sandbox interrupt poll (cold stub out-of-line!)
        let do_int = self.a.create_label();
        let no_int = self.a.create_label();
        self.a
            .mov_rm64(Reg::Rax, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        self.a.cmp_m32_i(Reg::Rax, 0, 0);
        self.a.jcc(Cc::Ne, do_int);
        self.a.bind_label(no_int);

        self.a.enter_cold();
        self.a.bind_label(do_int);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, 1);
        self.a
            .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
        self.reload_objs_ptr();
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, self.exc_lbl);
        self.a.jmp(no_int);
        self.a.leave_cold();

        // 2. Tier-2 promotion counter decrement (with instant mid-loop OSR transfer when clean!)
        if !self.plan.has_captured_locals
            && !self.plan.has_handlers
            && !self.plan.has_finally
            && !self.chunk.has_rest_param
            && !self.chunk.is_derived_ctor
            && !self.plan.needs_entry_args
            && self.plan.fast_iter_regs.is_empty()
        {
            self.emit_tier_promote_check_osr(target_pc);
        } else {
            self.emit_tier_promote_check();
        }

        // 3. Transient GC safepoint exit (cold stub out-of-line; supports captured locals, handlers & nested unwind!)
        if !self.chunk.is_derived_ctor && !self.plan.needs_entry_args {
            let do_gc = self.a.create_label();
            let do_gc_call = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, do_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_gc);
            self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
            self.a.jcc(Cc::E, do_gc_call);
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 2);
            self.a.jcc(Cc::B, no_gc);
            self.a.bind_label(do_gc_call);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.chunk.max_regs as u32);
            self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
            self.a
                .call_abs(jit_gc_safepoint_prepare as *const () as usize);
            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, no_gc);
            self.emit_gc_spill_and_exit();
            self.a.leave_cold();
        }
    }

    /// Cold helper body: given non-null spill pointer in `RAX`, materialize any active fast
    /// iterators, flush any captured-local cells & active `try/catch/finally` handlers, copy
    /// `max_regs` from `[R13]` -> `[RAX]`, and exit via `epilogue_lbl` with `JIT_GC_SAFEPOINT_BITS`.
    fn emit_gc_spill_and_exit(&mut self) {
        if !self.plan.fast_iter_regs.is_empty() {
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            let iter_regs = self.plan.fast_iter_regs.clone();
            for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                let skip_it = self.a.create_label();
                let it_off = self.iters_off + (slot_idx as i32) * 16;
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                self.a.test_rr(Reg::Rsi, Reg::Rsi);
                self.a.jcc(Cc::E, skip_it);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                self.a
                    .call_abs(baseline_materialize_fast_iter as *const () as usize);
                self.reload_objs_ptr();
                self.store_reg_val(iter_reg, Reg::Rax);
                self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                self.a.bind_label(skip_it);
            }
            self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
        }
        if self.plan.has_captured_locals {
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_rr(Reg::Rsi, Reg::R13);
            self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
            self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
            self.a
                .call_abs(jit_gc_safepoint_flush_cells as *const () as usize);
            self.reload_objs_ptr();
            self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
        }
        if self.plan.has_handlers || self.plan.has_finally {
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if self.plan.has_handlers {
                self.a.lea(Reg::Rsi, Reg::Rsp, self.handlers_off);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, HANDLER_SP_OFF);
            } else {
                self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
            }
            if self.plan.has_finally {
                self.a.lea(Reg::Rcx, Reg::Rsp, self.finally_stack_off);
                self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
            } else {
                self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                self.a.xor32_rr(Reg::R8, Reg::R8);
            }
            self.a
                .call_abs(jit_gc_safepoint_flush_handlers as *const () as usize);
            self.reload_objs_ptr();
            self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
        }
        // Copy `max_regs` live registers from [r13] -> [rax]
        let n = self.chunk.max_regs as usize;
        if n > 0 {
            self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
            let spill_loop = self.a.create_label();
            self.a.bind_label(spill_loop);
            self.a.mov_rm64_sib(Reg::Rdx, Reg::R13, Reg::Rcx, 8, 0);
            self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.cmp_ri(Reg::Rcx, n as i32);
            self.a.jcc(Cc::B, spill_loop);
        }
        self.a.mov_r_imm64(Reg::Rax, JIT_GC_SAFEPOINT_BITS);
        self.a.jmp(self.epilogue_lbl);
    }

    /// Emit a branch to `target_pc`, inserting backedge checks when `target_pc <= cur_pc`.
    fn emit_jump_to(&mut self, cur_pc: usize, target_pc: usize) {
        if target_pc <= cur_pc {
            self.emit_backedge_checks(target_pc);
        }
        self.a.jmp(self.pc_labels[target_pc]);
    }

    /// Emit conditional jump on `cc`: if taken and `target_pc <= cur_pc`, runs backedge checks first.
    fn emit_jcc_to(&mut self, cc: Cc, cur_pc: usize, target_pc: usize) {
        if target_pc > cur_pc {
            self.a.jcc(cc, self.pc_labels[target_pc]);
        } else {
            let not_taken = self.a.create_label();
            self.a.jcc(invert_cc(cc), not_taken);
            self.emit_backedge_checks(target_pc);
            self.a.jmp(self.pc_labels[target_pc]);
            self.a.bind_label(not_taken);
        }
    }

    /// Inline fast truthiness dispatch: evaluates `RAX` and jumps to `truthy_lbl` or `falsy_lbl`.
    /// Clobbers `RCX` (and `RAX/RDX/RSI/RDI/R8-R11` on slow f64/BigInt fallback).
    fn emit_truthy_branch(&mut self, truthy_lbl: Label, falsy_lbl: Label) {
        let check_nz = self.a.create_label();
        let check_prim = self.a.create_label();
        let slow = self.a.create_label();

        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
        self.a.jcc(Cc::E, check_prim); // Prim (bool/null/undef): truthy iff Value::TRUE (payload == 3)
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::E, truthy_lbl); // Objects are always truthy
        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
        self.a.jcc(Cc::E, check_nz); // Str: sid 0 is canonical "", all others non-empty
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::E, check_nz); // Int: truthy iff != 0
        self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
        self.a.jcc(Cc::E, truthy_lbl); // Symbols are always truthy
        self.a.jmp(slow);

        self.a.bind_label(check_nz);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, truthy_lbl);
        self.a.jmp(falsy_lbl);

        self.a.bind_label(check_prim);
        self.a.cmp32_ri(Reg::Rax, 3);
        self.a.jcc(Cc::E, truthy_lbl);
        self.a.jmp(falsy_lbl);

        self.a.enter_cold();
        self.a.bind_label(slow);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_rr(Reg::Rsi, Reg::Rax);
        self.a
            .call_abs(jit_helpers::jit_is_truthy as *const () as usize);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, truthy_lbl);
        self.a.jmp(falsy_lbl);
        self.a.leave_cold();
    }

    /// Emit inline `StrictEq` test on `RAX` (lhs) and `RDX` (rhs), jumping to `eq_lbl` or `neq_lbl`.
    fn emit_strict_eq_branch(&mut self, eq_lbl: Label, neq_lbl: Label) {
        let not_same_bits = self.a.create_label();
        let diff_tags = self.a.create_label();
        let check_str = self.a.create_label();
        let slow = self.a.create_label();

        // Extract tags: r8 = lhs >> 48, r9 = rhs >> 48
        self.a.mov_rr(Reg::R8, Reg::Rax);
        self.a.shr_ri(Reg::R8, 48);
        self.a.mov_rr(Reg::R9, Reg::Rdx);
        self.a.shr_ri(Reg::R9, 48);

        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
        self.a.jcc(Cc::Ne, not_same_bits);
        // Same bits: if not f64 (tag >= TAG_INT_HI), never NaN => strictly equal!
        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
        self.a.jcc(Cc::Ae, eq_lbl);
        self.a.jmp(slow);

        self.a.bind_label(not_same_bits);
        self.a.cmp32_rr(Reg::R8, Reg::R9);
        self.a.jcc(Cc::Ne, diff_tags);

        // Same tag, different bits:
        // Int / Prim / Obj / Sym => strictly not equal!
        self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
        self.a.jcc(Cc::E, check_str);
        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
        self.a.jcc(Cc::E, neq_lbl);
        self.a.cmp32_ri(Reg::R8, TAG_PRIM_HI);
        self.a.jcc(Cc::E, neq_lbl);
        self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
        self.a.jcc(Cc::E, neq_lbl);
        self.a.cmp32_ri(Reg::R8, TAG_SYM_HI);
        self.a.jcc(Cc::E, neq_lbl);
        self.a.jmp(slow);

        // Different tags: ONLY f64 (< TAG_INT_HI) and Int (== TAG_INT_HI) can ever be `===`!
        // Any operand with tag > TAG_INT_HI (Prim / Str / Obj / Sym / BigInt) is guaranteed `!==`.
        self.a.bind_label(diff_tags);
        self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
        self.a.jcc(Cc::A, neq_lbl);
        self.a.cmp32_ri(Reg::R9, TAG_INT_HI);
        self.a.jcc(Cc::A, neq_lbl);
        self.a.jmp(slow);

        // Same tag == TAG_STR_HI, different sids: inline 3-word comparison for short inline JsStrs!
        // `JsStr` invariant: inline iff `bytes[23] <= 0x97` (0..=23B zero-padded or 24B ASCII-ending);
        // non-inline (`0xFE` slice / `0xFF` heap) NEVER equals any inline string!
        self.a.bind_label(check_str);
        let a_non_inline = self.a.create_label();
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_STRINGS_PTR_OFF);
        self.a.mov32_rr(Reg::R10, Reg::Rax); // sid_a
        self.a.lea_sib(Reg::R10, Reg::R10, Reg::R10, 2, 0); // sid_a * 3
        self.a.shl_ri(Reg::R10, 3); // sid_a * 24
        self.a.add_rr(Reg::R10, Reg::Rcx); // &strings[sid_a]
        self.a.mov32_rr(Reg::R11, Reg::Rdx); // sid_b
        self.a.lea_sib(Reg::R11, Reg::R11, Reg::R11, 2, 0); // sid_b * 3
        self.a.shl_ri(Reg::R11, 3); // sid_b * 24
        self.a.add_rr(Reg::R11, Reg::Rcx); // &strings[sid_b]

        self.a.movzx_rm8(Reg::R8, Reg::R10, 23); // b23_a
        self.a.movzx_rm8(Reg::R9, Reg::R11, 23); // b23_b
        self.a.cmp32_ri(Reg::R8, 0x97);
        self.a.jcc(Cc::A, a_non_inline);
        self.a.cmp32_ri(Reg::R9, 0x97);
        self.a.jcc(Cc::A, neq_lbl); // inline vs heap/slice => guaranteed not equal!

        // Both inline: branchless 3-word equality `(a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) == 0`
        self.a.mov_rm64(Reg::Rcx, Reg::R10, 0);
        self.a.mov_rm64(Reg::R8, Reg::R11, 0);
        self.a.xor_rr(Reg::Rcx, Reg::R8);
        self.a.mov_rm64(Reg::Rax, Reg::R10, 8);
        self.a.mov_rm64(Reg::R8, Reg::R11, 8);
        self.a.xor_rr(Reg::Rax, Reg::R8);
        self.a.or_rr(Reg::Rcx, Reg::Rax);
        self.a.mov_rm64(Reg::Rdx, Reg::R10, 16);
        self.a.mov_rm64(Reg::R8, Reg::R11, 16);
        self.a.xor_rr(Reg::Rdx, Reg::R8);
        self.a.or_rr(Reg::Rcx, Reg::Rdx);
        self.a.jcc(Cc::E, eq_lbl);
        self.a.jmp(neq_lbl);

        self.a.enter_cold();
        self.a.bind_label(a_non_inline);
        self.a.cmp32_ri(Reg::R9, 0x97);
        self.a.jcc(Cc::Be, neq_lbl); // heap/slice vs inline => guaranteed not equal!

        self.a.bind_label(slow);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_rr(Reg::Rsi, Reg::Rax);
        // RDX already holds rhs!
        self.a
            .call_abs(jit_helpers::jit_strict_eq as *const () as usize);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::Ne, eq_lbl);
        self.a.jmp(neq_lbl);
        self.a.leave_cold();
    }

    /// Emit inline 2-way `CallIcCell` dispatch for `Op::Call` / `Op::CallThis` (JS closures +
    /// 13 direct native built-ins, live `jit_entries_ptr[chunk]` reload for automatic Tier-2 pickup,
    /// zero-copy arg passing when uncaptured, and `jit_call_at` fallback).
    fn emit_call(&mut self, pc: usize, is_method: bool, dst: u16, fn_reg: u16, b: u16, argc: u8) {
        let argc_u = argc as usize;
        let first_arg = if is_method { b + 1 } else { b };
        let use_direct_regs_args = argc_u > 0 && !self.any_captured_range(first_arg, argc_u);
        if !use_direct_regs_args {
            for i in 0..argc_u {
                self.load_reg_val(Reg::Rax, first_arg + i as u16);
                self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
            }
        }
        let (args_base, args_disp) = if use_direct_regs_args {
            (Reg::R13, (first_arg as i32) * 8)
        } else {
            (Reg::R15, 0)
        };

        let spill_hot_temps = self.is_captured(fn_reg) || (is_method && self.is_captured(b));
        if is_method {
            if b < 64 && (self.bb_this_regs & (1u64 << b)) != 0 {
                self.a.mov_rr(Reg::Rsi, Reg::R14);
            } else {
                self.load_reg_val(Reg::Rsi, b);
            }
            if spill_hot_temps {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
            }
        } else {
            self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
        }
        self.load_reg_val(Reg::Rax, fn_reg);
        if spill_hot_temps {
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
        }

        debug_assert!(self.call_arena_idx < self.call_arena_len);
        let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
        self.call_arena_idx += 1;

        let has_native = (is_method && argc <= 2) || (!is_method && argc == 1);
        let need_flag_check = is_method || has_native;
        // Pure code-layout hint from the interpreter's warmed `PropIc`: if the preceding `Op::GetProp`
        // loading `fn_reg` observed a `NativeFn` on a prototype (e.g. `arr.push`, `re.test`,
        // `set.has`, `map.get`, `arr.some`), place `native_dispatch` straight-line in the HOT stream
        // with ZERO taken jumps while keeping full runtime guards & JS fallback 100% intact.
        let (prefer_native_hot, inline_str_method) = if has_native && is_method {
            let mut found = false;
            let mut str_kind = 0u8; // 1 = charCodeAt, 2 = charAt
            let lo = pc.saturating_sub(8);
            let mut p = pc;
            while p > lo {
                if self.fast_plan.is_jump_target[p] {
                    break;
                }
                p -= 1;
                let prev = self.chunk.code[p];
                if prev.op == Op::GetProp && prev.dst == fn_reg {
                    let pic = self.chunk.prop_ic_or_empty(prev.b as usize);
                    if pic.state == 3 && pic.proto_obj != u32::MAX {
                        found = peek_proto_prop_val(self.vm, pic.proto_obj, pic.slot)
                            .and_then(Value::as_obj_id)
                            .and_then(|foid| self.vm.heap.objects.get(foid as usize))
                            .is_some_and(|o| o.kind == ObjKind::NativeFn);
                    } else if self.chunk_has_prop_feedback && pic.state == 0 {
                        found = is_string_proto_native_method(self.vm, pic.atom);
                    }
                    if found && argc == 1 {
                        let name = self.vm.interner.resolve(pic.atom);
                        if name == "charCodeAt" {
                            str_kind = 1;
                        } else if name == "charAt" && self.ascii_sids_identity {
                            str_kind = 2;
                        }
                    }
                    break;
                }
                if prev.dst == fn_reg
                    && !matches!(
                        prev.op,
                        Op::Jump
                            | Op::JumpIfFalse
                            | Op::JumpIfTrue
                            | Op::JumpIfNullish
                            | Op::JumpIfNotNullish
                            | Op::SetProp
                            | Op::SetElem
                            | Op::SetGlobal
                            | Op::DefineGlobal
                            | Op::DefineProp
                            | Op::DefineMethod
                            | Op::DefineComputedProp
                            | Op::ArrayPush
                            | Op::ArraySpread
                            | Op::ObjectSpread
                            | Op::Return
                            | Op::ReturnUndefined
                            | Op::Throw
                            | Op::PushHandler
                            | Op::PopHandler
                            | Op::EndFinally
                            | Op::CloseUpvalues
                            | Op::LtJumpFalse
                            | Op::LteJumpFalse
                            | Op::GtJumpFalse
                            | Op::GteJumpFalse
                            | Op::StrictEqJumpFalse
                            | Op::StrictNeqJumpFalse
                    )
                {
                    break;
                }
            }
            (found, str_kind)
        } else {
            (false, 0u8)
        };

        let try_way1 = self.a.create_label();
        let ic_miss = self.a.create_label();
        let js_dispatch = self.a.create_label();
        let js_dispatch_have_fn = self.a.create_label();
        let slow_call_live = self.a.create_label();
        let slow_call_reload = self.a.create_label();
        let slow_call_do = self.a.create_label();
        let after_call = self.a.create_label();
        let after_call_fast = if inline_str_method != 0 {
            Some(self.a.create_label())
        } else {
            None
        };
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
        let way0_not_native = if prefer_native_hot {
            Some(self.a.create_label())
        } else {
            None
        };
        let clear_nt = !self.chunk.is_arrow
            && !self.chunk.is_method
            && !self.chunk.is_generator
            && !self.chunk.is_async;
        let record_fb = self.a.create_label();
        let do_js_call = self.a.create_label();

        // Guard: vm.heap.total_gc_runs == cell.gc_gen (prevents stale OID / uv_ptr across GC!)
        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
        self.a.jcc(Cc::Ne, ic_miss);

        // Way 0 (MRU): straight-line fallthrough into the expected fast path with ZERO taken jumps!
        self.a.cmp_rm64(Reg::Rax, Reg::R8, 8); // cell.callee0
        self.a.jcc(Cc::Ne, try_way1);

        if prefer_native_hot {
            let nat_lbl = native_dispatch.unwrap();
            self.a.mov_rm64(Reg::R11, Reg::R8, 16); // cell.target0 (native fn ptr)
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 28); // cell.flags0
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ns, way0_not_native.unwrap());

            self.a.bind_label(nat_lbl);
            if inline_str_method != 0 {
                // Zero-C-ABI inline ASCII x86-64 fast path for `str.charCodeAt(i)` / `str.charAt(i)`!
                // Falls seamlessly into `call r11` for non-ASCII, inline-small, OOB, or non-int args.
                let nat_call_fallback = self.a.create_label();
                let expected_fn = if inline_str_method == 1 {
                    jit_str_char_code_at_method_fast as *const () as usize
                } else {
                    baseline_str_char_at_method as *const () as usize
                };
                self.a.mov_r_imm64(Reg::Rcx, expected_fn as u64);
                self.a.cmp_rr(Reg::R11, Reg::Rcx);
                self.a.jcc(Cc::Ne, nat_call_fallback);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, nat_call_fallback);
                self.a.mov_rm64(Reg::Rdx, args_base, args_disp);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, nat_call_fallback);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, nat_call_fallback);

                self.a.mov32_rr(Reg::R9, Reg::Rsi); // sid
                self.a.lea_sib(Reg::R9, Reg::R9, Reg::R9, 2, 0);
                self.a.shl_ri(Reg::R9, 3); // sid * 24
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10);
                self.a.movzx_rm8(Reg::Rcx, Reg::R9, 23); // tag
                self.a.cmp32_ri(Reg::Rcx, 0xFD);
                self.a.jcc(Cc::B, nat_call_fallback);
                self.a.cmp_m8_i(Reg::R9, 16, 1); // ascii_flag == 1
                self.a.jcc(Cc::Ne, nat_call_fallback);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx); // idx
                self.a.cmp_rm32(Reg::Rcx, Reg::R9, 8); // idx < byte_len?
                self.a.jcc(Cc::Ae, nat_call_fallback);
                self.a.mov_rm64(Reg::R10, Reg::R9, 0); // data_ptr
                self.a.movzx_rm8_sib(Reg::Rcx, Reg::R10, Reg::Rcx, 1, 0);
                if inline_str_method == 1 {
                    self.box_int_zext(Reg::Rax, Reg::Rcx);
                } else {
                    self.a.mov_r_imm64(Reg::Rax, TAG_STR + 1);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                }
                self.a.jmp(after_call_fast.unwrap());

                self.a.bind_label(nat_call_fallback);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if argc == 0 {
                self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            } else if argc == 1 {
                self.a.mov_rm64(Reg::Rdx, args_base, args_disp);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            } else {
                self.a.mov_rm64(Reg::Rdx, args_base, args_disp);
                self.a.mov_rm64(Reg::Rcx, args_base, args_disp + 8);
            }
            self.a.call_r(Reg::R11);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::E, slow_call_reload);
        } else {
            self.a.mov_rm32(Reg::R9, Reg::R8, 24); // cell.chunk0
            self.a.mov_rm64(Reg::R11, Reg::R8, 16); // cell.target0 (uv_ptr or native fn ptr)
            if let Some(spec_lbl) = check_special_flag {
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 28); // cell.flags0
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::Ne, spec_lbl);
            }

            // Direct JS Closure dispatch (`RAX`=callee_bits, `RSI`=this, `R8`=cell_ptr, `R9`=chunk, `R11`=uv_ptr)
            self.a.bind_label(js_dispatch);
            // ALWAYS reload live `vm.jit_entries_ptr[chunk]` so Baseline -> Tier-2 upgrades take effect immediately!
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call_live);

            // Entry point when `ic_miss` already loaded & verified non-null `R10 = fn_ptr`!
            self.a.bind_label(js_dispatch_have_fn);

            // Sandbox interrupt word == 0 (if armed, route via slow_call -> poll_budget_tick_cold)
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rcx, 0, 0);
            self.a.jcc(Cc::Ne, slow_call_live);

            // Depth < min(max_direct_depth, effective_max_call_depth)
            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            if clear_nt {
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
                self.a.mov_mr64(Reg::Rsp, SAVE_NT_OFF, Reg::Rdx);
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                self.a
                    .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rdx);
            }
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax); // low 32 bits of callee_bits = oid
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            // Lightweight CallSiteFeedback sampling (cold stub out-of-line!)
            self.a.cmp_m8_i(Reg::R8, 56, 4);
            self.a.jcc(Cc::B, record_fb);
            self.a.bind_label(do_js_call);

            // SysV call: (vm: rdi, this: rsi, args_ptr: rdx, argc: ecx)
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            // RSI already holds this_val!
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rdx, args_base);
            } else {
                self.a.lea(Reg::Rdx, args_base, args_disp);
            }
            self.a.mov_r_imm32(Reg::Rcx, argc as u32);
            self.a.call_r(Reg::R10);

            // Restore VM state (preserving RAX return bits) & fall straight through into `after_call`!
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
            if clear_nt {
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_NT_OFF);
                self.a
                    .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);
            }
        }

        self.a.bind_label(after_call);
        self.reload_objs_ptr();
        self.check_exc(Reg::Rax);
        if let Some(fast_lbl) = after_call_fast {
            self.a.bind_label(fast_lbl);
        }
        self.store_reg_val(dst, Reg::Rax);

        // ---- Cold section: feedback, Way 1, native/JS alt path, inline IC miss, slow_call ----
        self.a.enter_cold();

        self.a.bind_label(record_fb);
        self.a.add_m8_i(Reg::R8, 56, 1);
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10); // preserve fn_ptr
        if is_method {
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi); // preserve this_val
            self.a.mov_rr(Reg::R8, Reg::Rsi);
        } else {
            self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
        }
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
        self.a.mov_r_imm32(Reg::Rdx, pc as u32);
        self.a.mov32_rr(Reg::Rcx, Reg::R9); // callee_chunk
        self.a
            .call_abs(baseline_record_call_feedback as *const () as usize);
        self.a.mov_rm64(Reg::R10, Reg::Rsp, TMP_SLOT3_OFF);
        if is_method {
            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
        } else {
            self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
        }
        self.a.jmp(do_js_call);

        // Way 1 (bimorphic slot)
        self.a.bind_label(try_way1);
        self.a.cmp_rm64(Reg::Rax, Reg::R8, 32); // cell.callee1
        self.a.jcc(Cc::Ne, ic_miss);
        self.a.mov_rm32(Reg::R9, Reg::R8, 48); // cell.chunk1
        self.a.mov_rm64(Reg::R11, Reg::R8, 40); // cell.target1
        if let Some(spec_lbl) = check_special_flag {
            self.a.mov_rm32(Reg::Rdx, Reg::R8, 52); // cell.flags1
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ne, spec_lbl);
        }
        self.a.jmp(js_dispatch);

        // Special flag dispatch (`SF == 1` => branchless native built-in, `SF == 0` => sloppy `this`!)
        let mut sloppy_lbl_opt = None;
        if let Some(spec_lbl) = check_special_flag {
            self.a.bind_label(spec_lbl);
            let sloppy_lbl = if is_method && has_native {
                let l = self.a.create_label();
                self.a.jcc(Cc::Ns, l); // SF preserved from `test edx, edx`!
                Some(l)
            } else {
                None
            };
            sloppy_lbl_opt = sloppy_lbl;

            if let Some(nat_lbl) = native_dispatch {
                if prefer_native_hot {
                    self.a.jmp(nat_lbl);
                } else {
                    self.a.bind_label(nat_lbl);
                    // Uniform branchless SysV call (`R11` = cached fast-path fn ptr, `RSI` = `this` if `is_method`)
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if is_method && argc == 0 {
                        self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    } else if is_method && argc == 1 {
                        self.a.mov_rm64(Reg::Rdx, args_base, args_disp);
                        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    } else if is_method && argc == 2 {
                        self.a.mov_rm64(Reg::Rdx, args_base, args_disp);
                        self.a.mov_rm64(Reg::Rcx, args_base, args_disp + 8);
                    } else {
                        self.a.mov_rm64(Reg::Rsi, args_base, args_disp);
                    }
                    self.a.call_r(Reg::R11);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, after_call);
                    self.a.jmp(slow_call_reload);
                }
            }

            if is_method {
                if let Some(sl_lbl) = sloppy_lbl {
                    self.a.bind_label(sl_lbl);
                }
                // Sloppy JS method: direct call is valid iff `this` is TAG_OBJ!
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::E, js_dispatch);
                self.a.jmp(slow_call_live);
            }
        }

        if let Some(w0_not_nat) = way0_not_native {
            self.a.bind_label(w0_not_nat);
            self.a.mov_rm32(Reg::R9, Reg::R8, 24); // cell.chunk0
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ne, sloppy_lbl_opt.unwrap());

            self.a.bind_label(js_dispatch);
            self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
            self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
            self.a.test_rr(Reg::R10, Reg::R10);
            self.a.jcc(Cc::E, slow_call_live);

            self.a.bind_label(js_dispatch_have_fn);
            self.a
                .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
            self.a.cmp_m32_i(Reg::Rcx, 0, 0);
            self.a.jcc(Cc::Ne, slow_call_live);

            self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
            self.a
                .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
            self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
            self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

            self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
            self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
            self.a
                .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
            self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
            if clear_nt {
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF);
                self.a.mov_mr64(Reg::Rsp, SAVE_NT_OFF, Reg::Rdx);
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                self.a
                    .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rdx);
            }
            self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);

            self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rax);
            self.a
                .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
            self.a.add_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

            self.a.cmp_m8_i(Reg::R8, 56, 4);
            self.a.jcc(Cc::B, record_fb);
            self.a.bind_label(do_js_call);

            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            if args_disp == 0 {
                self.a.mov_rr(Reg::Rdx, args_base);
            } else {
                self.a.lea(Reg::Rdx, args_base, args_disp);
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
            if clear_nt {
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_NT_OFF);
                self.a
                    .mov_mr64(Reg::Rbx, VM_CURRENT_NEW_TARGET_OFF, Reg::Rcx);
            }
            self.a.jmp(after_call);
        }

        // Shared leaf x86-64 IC miss & fill thunk (saves ~80 cold instructions per call site!)
        let try_native_miss = if has_native {
            Some(self.a.create_label())
        } else {
            None
        };
        self.a.bind_label(ic_miss);
        if is_method {
            self.a.mov_r_imm32(Reg::Rdi, 1);
        } else {
            self.a.xor32_rr(Reg::Rdi, Reg::Rdi);
        }
        self.a
            .mov_r_imm64(Reg::R11, self.thunks.call_ic_miss as u64);
        self.a.call_r(Reg::R11);
        self.a.test_rr(Reg::R10, Reg::R10);
        self.a.jcc(Cc::Ne, js_dispatch_have_fn);
        if let Some(try_nat_lbl) = try_native_miss {
            self.a.test32_rr(Reg::Rdx, Reg::Rdx);
            self.a.jcc(Cc::Ne, try_nat_lbl);
        }
        self.a.jmp(slow_call_live);

        // Cold one-shot resolver for direct native built-ins (populated into Way 0 -> branchless hit!)
        if let Some(try_nat_lbl) = try_native_miss {
            self.a.bind_label(try_nat_lbl);
            if is_method {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1 = vm
            self.a.mov_rr(Reg::Rsi, Reg::R8); // arg2 = cell_ptr
            self.a.mov_rr(Reg::Rdx, Reg::Rax); // arg3 = callee_bits
            let packed_meta = ((u32::from(is_method)) << 8) | (argc as u32);
            self.a.mov_r_imm32(Reg::Rcx, packed_meta); // arg4 = packed_meta
            self.a
                .call_abs(baseline_call_ic_resolve_native as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, slow_call_reload);

            // Way 0 populated with uniform native fastpath! Load `R11`=helper_fn, `RSI`=this
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            }
            self.a.mov_rm64(Reg::R11, Reg::R8, 16);
            self.a.jmp(native_dispatch.unwrap());
        }

        // Slow fallback: jit_call_at (records CallSiteFeedback & compiles cold callees!)
        self.a.bind_label(slow_call_live);
        self.a.mov_rr(Reg::Rdx, Reg::Rsi); // arg3 = this
        self.a.mov_rr(Reg::Rsi, Reg::Rax); // arg2 = callee
        self.a.jmp(slow_call_do);

        self.a.bind_label(slow_call_reload);
        if spill_hot_temps {
            self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
            if is_method {
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
            } else {
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            }
        } else {
            self.load_reg_val(Reg::Rsi, fn_reg);
            if is_method {
                if b < 64 && (self.bb_this_regs & (1u64 << b)) != 0 {
                    self.a.mov_rr(Reg::Rdx, Reg::R14);
                } else {
                    self.load_reg_val(Reg::Rdx, b);
                }
            } else {
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
            }
        }

        self.a.bind_label(slow_call_do);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        if args_disp == 0 {
            self.a.mov_rr(Reg::Rcx, args_base);
        } else {
            self.a.lea(Reg::Rcx, args_base, args_disp);
        }
        self.a.mov_r_imm32(Reg::R8, argc as u32);
        self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
        let can_site_unwind = if self.mode == CompileMode::Generator {
            self.chunk.is_async || !self.plan.has_captured_locals
        } else {
            !self.chunk.is_derived_ctor && !self.plan.needs_entry_args
        };
        if can_site_unwind {
            let need_handler_guard = self.mode == CompileMode::Generator
                && (self.plan.has_handlers || self.plan.has_finally);
            let call_plain = self.a.create_label();
            if need_handler_guard {
                if self.plan.has_handlers {
                    self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                    self.a.jcc(Cc::Ne, call_plain);
                }
                if self.plan.has_finally {
                    self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                    self.a.jcc(Cc::Ne, call_plain);
                }
            }
            self.a
                .call_abs(jit_helpers::jit_call_at_unwindable as *const () as usize);
            self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            self.a.jcc(Cc::Ne, after_call);
            if self.mode == CompileMode::Generator {
                self.a.mov_r_imm32(Reg::Rax, dst as u32);
                self.a
                    .mov_mr16(Reg::Rbx, VM_GC_UNWIND_GEN_CALL_DST_OFF as i32, Reg::Rax);
                self.emit_gen_bailout_at(pc + 1);
            } else {
                self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                self.a.mov_r_imm32(Reg::Rdx, dst as u32);
                self.a.jmp(self.gc_call_unwind_lbl);
            }
            if need_handler_guard {
                self.a.bind_label(call_plain);
                self.a
                    .call_abs(jit_helpers::jit_call_at as *const () as usize);
                self.a.jmp(after_call);
            }
        } else {
            self.a
                .call_abs(jit_helpers::jit_call_at as *const () as usize);
            self.a.jmp(after_call);
        }

        self.a.leave_cold();
    }

    /// Emit O(1) dense integer `switch` jump table (exact `-0.0` / `f64` integer fallback).
    fn emit_int_switch(&mut self, isw: &IntSwitchPlan) {
        let default_lbl = self.pc_labels[isw.default_pc];
        let check_f64 = self.a.create_label();
        let check_range = self.a.create_label();
        let tbl_lbl = self.a.create_label();

        self.load_reg_val(Reg::Rax, isw.disc_reg);
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ne, check_f64);
        self.a.movsxd_rr(Reg::Rax, Reg::Rax); // sign-extend i32 -> i64

        self.a.bind_label(check_range);
        if isw.min_val != 0 {
            self.a.mov_r_imm64(Reg::Rdx, isw.min_val as i64 as u64);
            self.a.sub_rr(Reg::Rax, Reg::Rdx);
        }
        let span_m1 = (isw.max_val as i64 - isw.min_val as i64) as i32;
        self.a.cmp_ri(Reg::Rax, span_m1);
        self.a.jcc(Cc::A, default_lbl);

        self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
        self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0); // idx * 5
        self.a.add_rr(Reg::Rcx, Reg::Rax);
        self.a.jmp_r(Reg::Rcx);

        self.a.bind_label(tbl_lbl);
        for &tgt_pc in &isw.targets {
            let lbl = self.pc_labels[tgt_pc];
            self.a.jmp(lbl);
        }

        self.a.enter_cold();
        self.a.bind_label(check_f64);
        // Only f64 (`tag < TAG_INT_HI`) can be `===` an integer constant (e.g. `-0.0`, `3.0`).
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::Ae, default_lbl);
        self.a.movq_xmm_r64(Xmm::Xmm0, Reg::Rax);
        self.a.cvttsd2si_r64_xmm(Reg::Rax, Xmm::Xmm0);
        self.a.cvtsi2sd_xmm_r64(Xmm::Xmm1, Reg::Rax);
        self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
        self.a.jcc(Cc::B, default_lbl); // CF=1 catches NaN and `<`
        self.a.jcc(Cc::Ne, default_lbl); // ZF=0 catches `>`
        self.a.jmp(check_range);
        self.a.leave_cold();
    }

    /// Emit O(1) zero-memory-load direct jump table for switches on immortal pinned ASCII strings
    /// (`""` -> sid `0`, 1-byte ASCII `0x00..=0x7F` -> sid `1..=128`): ZERO `StrSwitchCell`, ZERO
    /// GC-gen check, ZERO hash probing!
    fn emit_ascii_char_switch(&mut self, asw: &AsciiCharSwitchPlan) {
        let default_lbl = self.pc_labels[asw.default_pc];
        let tbl_lbl = self.a.create_label();

        self.load_reg_val(Reg::Rax, asw.disc_reg);
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
        self.a.jcc(Cc::Ne, default_lbl);

        self.a.mov32_rr(Reg::Rax, Reg::Rax); // zero-extend str_id -> u64
        if asw.min_sid != 0 {
            self.a.sub32_ri(Reg::Rax, asw.min_sid as i32); // underflow wraps to >= 0xFFFF_FF80
        }
        let span_m1 = (asw.targets.len() - 1) as i32;
        self.a.cmp32_ri(Reg::Rax, span_m1);
        self.a.jcc(Cc::A, default_lbl);

        self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
        self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0); // idx * 5
        self.a.add_rr(Reg::Rcx, Reg::Rax);
        self.a.jmp_r(Reg::Rcx);

        self.a.bind_label(tbl_lbl);
        for &tgt_pc in &asw.targets {
            let lbl = self.pc_labels[tgt_pc];
            self.a.jmp(lbl);
        }
    }

    /// Emit O(1) open-addressed `str_id` hash jump table for interned-string `switch` chains.
    fn emit_str_switch(&mut self, ssw: &StrSwitchPlan) {
        debug_assert!(self.str_switch_arena_idx < self.str_switch_arena_len);
        let cell_ptr =
            unsafe { self.str_switch_arena_ptr.add(self.str_switch_arena_idx) } as usize;
        self.str_switch_arena_idx += 1;

        let default_lbl = self.pc_labels[ssw.default_pc];
        let init_lbl = self.a.create_label();
        let probe_ready = self.a.create_label();
        let probe_loop = self.a.create_label();
        let hit_lbl = self.a.create_label();
        let tbl_lbl = self.a.create_label();

        // 1. Guard TAG_STR (any non-string goes directly to default_pc)
        self.load_reg_val(Reg::Rax, ssw.disc_reg);
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
        self.a.jcc(Cc::Ne, default_lbl);
        self.a.mov32_rr(Reg::Rsi, Reg::Rax); // esi = str_id

        // 2. Verify `cell.gc_gen == vm.heap.total_gc_runs` (lazy init / post-GC / checkpoint refresh)
        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
        self.a.jcc(Cc::Ne, init_lbl);

        self.a.bind_label(probe_ready);
        self.a.mov_rm64(Reg::R9, Reg::R8, 8); // table_ptr
        self.a.mov_rm32(Reg::R10, Reg::R8, 16); // mask

        // 3. `slot = ((sid * 0x9E37_79B1) >> 16) & mask` + linear probe
        self.a.imul32_rri(Reg::Rdx, Reg::Rsi, 0x9E37_79B1);
        self.a.shr32_ri(Reg::Rdx, 16);
        self.a.and32_rr(Reg::Rdx, Reg::R10);

        self.a.bind_label(probe_loop);
        self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 0);
        self.a.cmp_ri(Reg::Rax, -1); // u64::MAX == empty slot
        self.a.jcc(Cc::E, default_lbl);
        self.a.cmp32_rr(Reg::Rax, Reg::Rsi); // low 32 bits == sid?
        self.a.jcc(Cc::E, hit_lbl);
        self.a.add32_ri(Reg::Rdx, 1);
        self.a.and32_rr(Reg::Rdx, Reg::R10);
        self.a.jmp(probe_loop);

        self.a.bind_label(hit_lbl);
        self.a.shr_ri(Reg::Rax, 32); // case_idx
        self.a.lea_rip_label(Reg::Rcx, tbl_lbl);
        self.a.lea_sib(Reg::Rax, Reg::Rax, Reg::Rax, 4, 0); // case_idx * 5
        self.a.add_rr(Reg::Rcx, Reg::Rax);
        self.a.jmp_r(Reg::Rcx);

        self.a.bind_label(tbl_lbl);
        for &tgt_pc in &ssw.targets {
            let lbl = self.pc_labels[tgt_pc];
            self.a.jmp(lbl);
        }

        // Cold lazy table initialization / post-GC re-interning
        self.a.enter_cold();
        self.a.bind_label(init_lbl);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64);
        self.a
            .call_abs(baseline_str_switch_init as *const () as usize);
        self.load_reg_val(Reg::Rax, ssw.disc_reg);
        self.a.mov32_rr(Reg::Rsi, Reg::Rax);
        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
        self.a.jmp(probe_ready);
        self.a.leave_cold();
    }

    /// Emit peephole-fused `LoadConst(<= 24B Str) + StrictEq*` or `LoadInt(imm) + CmpJump`.
    /// Eliminates dead register store + store-to-load reload + redundant constant tag checks!
    fn emit_fused_const_cmp(&mut self, pc: usize, fc: FusedConstCmp) {
        match fc {
            FusedConstCmp::StrStrictEqJump {
                const_idx,
                other_reg,
                target,
                is_neq,
                span,
                ..
            } => {
                let end_pc = pc + (span as usize) - 1;
                if let Some(Constant::Str(s)) = self.chunk.consts.get(const_idx as usize) {
                    if let Some(bits) = pinned_ascii_str_bits(self.vm, s) {
                        self.load_reg_val(Reg::Rax, other_reg);
                        self.a.mov_r_imm64(Reg::Rdx, bits);
                        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                        self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, end_pc, target);
                        return;
                    }
                }
                debug_assert!(self.str_const_arena_idx < self.str_const_arena_len);
                let cell_ptr =
                    unsafe { self.str_const_arena_ptr.add(self.str_const_arena_idx) } as usize;
                self.str_const_arena_idx += 1;
                let slow = self.a.create_label();
                let have_const = self.a.create_label();

                self.a.mov_r_imm64(Reg::Rcx, cell_ptr as u64);
                self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(Reg::Rdx, Reg::Rcx, 8);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(Reg::Rdx, Reg::Rcx, 0);

                self.a.bind_label(have_const);
                self.load_reg_val(Reg::Rax, other_reg);
                self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, end_pc, target);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rdx, const_idx);
                // RCX already holds cell_ptr!
                self.a
                    .call_abs(baseline_load_str_const_cached as *const () as usize);
                self.a.mov_rr(Reg::Rdx, Reg::Rax);
                self.a.jmp(have_const);
                self.a.leave_cold();
            }
            FusedConstCmp::StrStrictEqVal {
                const_idx,
                other_reg,
                dst,
                is_neq,
                ..
            } => {
                if let Some(Constant::Str(s)) = self.chunk.consts.get(const_idx as usize) {
                    if let Some(bits) = pinned_ascii_str_bits(self.vm, s) {
                        self.load_reg_val(Reg::Rax, other_reg);
                        self.a.mov_r_imm64(Reg::Rdx, bits);
                        self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                        self.a
                            .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                        self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                        self.store_reg_val(dst, Reg::Rax);
                        return;
                    }
                }
                debug_assert!(self.str_const_arena_idx < self.str_const_arena_len);
                let cell_ptr =
                    unsafe { self.str_const_arena_ptr.add(self.str_const_arena_idx) } as usize;
                self.str_const_arena_idx += 1;
                let slow = self.a.create_label();
                let have_const = self.a.create_label();

                self.a.mov_r_imm64(Reg::Rcx, cell_ptr as u64);
                self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(Reg::Rdx, Reg::Rcx, 8);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(Reg::Rdx, Reg::Rcx, 0);

                self.a.bind_label(have_const);
                self.load_reg_val(Reg::Rax, other_reg);
                self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                self.a
                    .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.store_reg_val(dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rdx, const_idx);
                self.a
                    .call_abs(baseline_load_str_const_cached as *const () as usize);
                self.a.mov_rr(Reg::Rdx, Reg::Rax);
                self.a.jmp(have_const);
                self.a.leave_cold();
            }
            FusedConstCmp::IntCmpJump {
                imm,
                other_reg,
                target,
                op,
                imm_on_lhs,
                ..
            } => {
                let (false_cc, helper) = match (op, imm_on_lhs) {
                    (Op::LtJumpFalse, false) => (Cc::Ge, baseline_lt_checked as *const () as usize),
                    (Op::LteJumpFalse, false) => (Cc::G, baseline_lte_checked as *const () as usize),
                    (Op::GtJumpFalse, false) => (Cc::Le, baseline_gt_checked as *const () as usize),
                    (Op::GteJumpFalse, false) => (Cc::L, baseline_gte_checked as *const () as usize),
                    (Op::LtJumpFalse, true) => (Cc::Le, baseline_lt_checked as *const () as usize),
                    (Op::LteJumpFalse, true) => (Cc::L, baseline_lte_checked as *const () as usize),
                    (Op::GtJumpFalse, true) => (Cc::Ge, baseline_gt_checked as *const () as usize),
                    (Op::GteJumpFalse, true) => (Cc::G, baseline_gte_checked as *const () as usize),
                    _ => unreachable!(),
                };
                let slow = self.a.create_label();
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, other_reg);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.cmp32_ri(Reg::Rax, imm);
                if target > pc + 1 {
                    self.a.jcc(false_cc, self.pc_labels[target]);
                    self.a.bind_label(fall);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if imm_on_lhs {
                        self.a
                            .mov_r_imm64(Reg::Rsi, Value::from_int(imm).bits());
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    } else {
                        self.a.mov_rr(Reg::Rsi, Reg::Rax);
                        self.a
                            .mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
                    }
                    self.a.call_abs(helper);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, self.exc_lbl);
                    self.a.jcc(Cc::E, self.pc_labels[target]);
                    self.a.jmp(fall);
                    self.a.leave_cold();
                } else {
                    self.emit_jcc_to(false_cc, pc + 1, target);
                    self.a.jmp(fall);

                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if imm_on_lhs {
                        self.a
                            .mov_r_imm64(Reg::Rsi, Value::from_int(imm).bits());
                        self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    } else {
                        self.a.mov_rr(Reg::Rsi, Reg::Rax);
                        self.a
                            .mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
                    }
                    self.a.call_abs(helper);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, self.exc_lbl);
                    self.emit_jcc_to(Cc::E, pc + 1, target);

                    self.a.bind_label(fall);
                }
            }
            FusedConstCmp::IntStrictEqJump {
                imm,
                other_reg,
                target,
                is_neq,
                span,
                ..
            } => {
                let end_pc = pc + (span as usize) - 1;
                let slow = self.a.create_label();
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, other_reg);
                self.a.mov_r_imm64(Reg::Rcx, Value::from_int(imm).bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                if target > end_pc {
                    let eq_target = if is_neq { self.pc_labels[target] } else { fall };
                    let neq_target = if is_neq { fall } else { self.pc_labels[target] };
                    self.a.jcc(Cc::E, eq_target);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.shr_ri(Reg::Rdx, 48);
                    self.a.cmp32_ri(Reg::Rdx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, neq_target);
                    self.a.jmp(slow);

                    self.a.bind_label(fall);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a
                        .mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
                    self.a
                        .call_abs(jit_helpers::jit_strict_eq as *const () as usize);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ne, eq_target);
                    self.a.jmp(neq_target);
                    self.a.leave_cold();
                } else {
                    let taken = self.a.create_label();
                    let (eq_lbl, neq_lbl) = if is_neq {
                        (taken, fall)
                    } else {
                        (fall, taken)
                    };
                    self.a.jcc(Cc::E, eq_lbl);
                    self.a.mov_rr(Reg::Rdx, Reg::Rax);
                    self.a.shr_ri(Reg::Rdx, 48);
                    self.a.cmp32_ri(Reg::Rdx, TAG_INT_HI);
                    self.a.jcc(Cc::Ae, neq_lbl);
                    self.a.jmp(slow);

                    self.a.bind_label(taken);
                    self.emit_jump_to(end_pc, target);
                    self.a.bind_label(fall);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a
                        .mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
                    self.a
                        .call_abs(jit_helpers::jit_strict_eq as *const () as usize);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::Ne, eq_lbl);
                    self.a.jmp(neq_lbl);
                    self.a.leave_cold();
                }
            }
        }
    }

    /// Emit a compact low32/high32 bitmask-fill loop into `[r9 + r*8]` for `FusedYsIcCell` prologue masks.
    /// `mask_off` is offset inside `FusedYsIcCell` (`R8`), `fill_val_reg` holds the 64-bit `Value` to store.
    /// Clobbers `Rax`, `Rcx`, `Rdx`, `R10`.
    fn emit_ys_apply_mask(&mut self, mask_off: i32, fill_val_reg: Reg) {
        let check_hi = self.a.create_label();
        let lo_loop = self.a.create_label();
        let hi_loop = self.a.create_label();
        let mask_done = self.a.create_label();

        self.a.mov_rm64(Reg::Rax, Reg::R8, mask_off);
        self.a.test_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, mask_done);

        // Low 32 bits (regs 0..31)
        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        self.a.jcc(Cc::E, check_hi);
        self.a.bind_label(lo_loop);
        self.a.bsf_r32_r32(Reg::Rdx, Reg::Rcx);
        self.a
            .mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 0, fill_val_reg);
        self.a.mov32_rr(Reg::R10, Reg::Rcx);
        self.a.sub32_ri(Reg::R10, 1);
        self.a.and32_rr(Reg::Rcx, Reg::R10);
        self.a.jcc(Cc::Ne, lo_loop);

        // High 32 bits (regs 32..63)
        self.a.bind_label(check_hi);
        self.a.shr_ri(Reg::Rax, 32);
        self.a.test32_rr(Reg::Rax, Reg::Rax);
        self.a.jcc(Cc::E, mask_done);
        self.a.bind_label(hi_loop);
        self.a.bsf_r32_r32(Reg::Rdx, Reg::Rax);
        self.a.add32_ri(Reg::Rdx, 32);
        self.a
            .mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 0, fill_val_reg);
        self.a.mov32_rr(Reg::R10, Reg::Rax);
        self.a.sub32_ri(Reg::R10, 1);
        self.a.and32_rr(Reg::Rax, Reg::R10);
        self.a.jcc(Cc::Ne, hi_loop);

        self.a.bind_label(mask_done);
    }

    /// Emit fused `Call`/`CallThis` + `Op::YieldStar` prefix in `CompileMode::Generator` with an
    /// inline x86-64 `FusedYsIcCell` direct call fast path (ZERO C-ABI, ZERO TLS, ZERO allocation on
    /// non-yielding `yield*` returns!) and cold materialization / IC-fill fallbacks.
    fn emit_fused_call_yield_star_prefix(
        &mut self,
        pc: usize,
        call_ins: kodra_bytecode::Instr,
        ys_ins: kodra_bytecode::Instr,
    ) {
        debug_assert!(self.fused_ys_arena_idx < self.fused_ys_arena_len);
        let cell_ptr =
            unsafe { self.fused_ys_arena_ptr.add(self.fused_ys_arena_idx) } as usize;
        self.fused_ys_arena_idx += 1;

        let is_method = call_ins.op == Op::CallThis;
        let argc = call_ins.flags as usize;
        let first_arg = if is_method {
            call_ins.b + 1
        } else {
            call_ins.b
        };
        let direct_args = argc > 0 && !self.any_captured_range(first_arg, argc);
        let skip_ys_lbl = self.pc_labels[pc + 2];
        // Proper tail `return yield* callee(...)` elimination: when a handler-free, capture-free,
        // fast-iter-free sync generator returns the exact `Op::YieldStar` result immediately at
        // `pc + 2`, unmaterialized stack-buffered invocations (`vm.jit_active_gen_gid == u32::MAX`)
        // propagate `GEN_STATUS_TAIL_YIELD` straight up without materializing intermediate frames!
        let tail_return_ys = !self.chunk.is_async
            && !self.plan.has_handlers
            && !self.plan.has_captured_locals
            && self.plan.fast_iter_regs.is_empty()
            && pc + 2 < self.chunk.code.len()
            && !self.fast_plan.is_jump_target[pc + 2]
            && self.chunk.code[pc + 2].op == Op::Return
            && self.chunk.code[pc + 2].a == ys_ins.dst;

        let proto_ok = self.a.create_label();
        let this_ok = self.a.create_label();
        let check_gc_depth = self.a.create_label();
        let gc_ok = self.a.create_label();
        let fill_loop = self.a.create_label();
        let fill_done = self.a.create_label();
        let apply_masks = self.a.create_label();
        let masks_done = self.a.create_label();
        let inline_not_return = self.a.create_label();
        let inline_check_tail_yield = self.a.create_label();
        let inline_check_bail = self.a.create_label();
        let slow_fill = self.a.create_label();
        let slow_not_done = self.a.create_label();
        let fallback_call = self.a.create_label();

        // Load callee -> RAX, this -> RSI (using R14 when `this` is known in BB!)
        self.load_reg_val(Reg::Rax, call_ins.a);
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
        if is_method {
            if call_ins.b < 64 && (self.bb_this_regs & (1u64 << call_ins.b)) != 0 {
                self.a.mov_rr(Reg::Rsi, Reg::R14);
            } else {
                self.load_reg_val(Reg::Rsi, call_ins.b);
            }
        } else {
            self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
        }
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);

        // Guard 1 & 2: monomorphic `callee_bits` + `vm.ic_valid_epoch`
        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
        self.a.cmp_rm64(Reg::Rax, Reg::R8, 8); // cell.callee_bits
        self.a.jcc(Cc::Ne, slow_fill);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0); // cell.ic_valid_epoch
        self.a.jcc(Cc::Ne, slow_fill);

        // Guard 3: `callee.shape == cell.callee_shape` & optional inline `.prototype` value check
        self.a.mov32_rr(Reg::Rcx, Reg::Rax); // callee_oid
        self.a.shl_ri(Reg::Rcx, 6);
        self.a.add_rr(Reg::Rcx, Reg::R12); // &objects[callee_oid]
        self.a.mov_rm32(Reg::Rdx, Reg::Rcx, 0); // callee.shape
        self.a.cmp_rm32(Reg::Rdx, Reg::R8, 44); // cell.callee_shape
        self.a.jcc(Cc::Ne, slow_fill);
        self.a.mov_rm32(Reg::Rdx, Reg::R8, 60); // cell.proto_byte_off
        self.a.test32_rr(Reg::Rdx, Reg::Rdx);
        self.a.jcc(Cc::E, proto_ok);
        self.a.mov_rm64_sib(Reg::Rdx, Reg::Rcx, Reg::Rdx, 1, 0);
        self.a.cmp_rm64(Reg::Rdx, Reg::R8, 16); // cell.expected_proto_val_bits
        self.a.jcc(Cc::Ne, slow_fill);
        self.a.bind_label(proto_ok);

        // Guard 4: `this` check for sloppy methods/calls
        self.a.mov_rm32(Reg::Rdx, Reg::R8, 52); // cell.flags
        if is_method {
            self.a
                .test32_ri(Reg::Rdx, FUSED_YS_FLAG_STRICT_OR_ARROW as i32);
            self.a.jcc(Cc::Ne, this_ok);
            self.a.mov_rr(Reg::Rcx, Reg::Rsi);
            self.a.shr_ri(Reg::Rcx, 48);
            self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
            self.a.jcc(Cc::Ne, slow_fill);
            self.a.bind_label(this_ok);
        } else {
            self.a
                .test32_ri(Reg::Rdx, FUSED_YS_FLAG_STRICT_OR_ARROW as i32);
            self.a.jcc(Cc::E, slow_fill);
        }

        // Guard 5: interrupt, GC-at-depth<=1, call depth
        self.a
            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        self.a.cmp_m32_i(Reg::Rcx, 0, 0);
        self.a.jcc(Cc::Ne, slow_fill);
        self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
        self.a.jcc(Cc::Ne, check_gc_depth);
        self.a.bind_label(gc_ok);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
        self.a
            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
        self.a.jcc(Cc::Ae, slow_fill);
        self.a.cmp_ri(Reg::Rcx, 256);
        self.a.jcc(Cc::Ae, slow_fill);

        // Initialize child register file at `R9 = [rsp + ys_regs_off]`
        self.a.lea(Reg::R9, Reg::Rsp, self.ys_regs_off);
        self.a.movzx_rm16(Reg::R10, Reg::R8, 56); // req_regs
        if argc == 0 {
            self.a.xor32_rr(Reg::Rdx, Reg::Rdx); // copy_n = 0
        } else {
            self.a.movzx_rm16(Reg::R11, Reg::R8, 58); // param_count
            self.a.mov_r_imm32(Reg::Rdx, argc as u32);
            self.a.cmp_rr(Reg::Rdx, Reg::R11);
            self.a.cmovcc(Cc::A, Reg::Rdx, Reg::R11);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            self.a.cmovcc(Cc::A, Reg::Rdx, Reg::R10); // rdx = min(argc, param_count, req_regs)
            if direct_args && argc == 1 {
                let skip_a0 = self.a.create_label();
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, skip_a0);
                self.a
                    .mov_rm64(Reg::Rax, Reg::R13, (first_arg as i32) * 8);
                self.a.mov_mr64(Reg::R9, 0, Reg::Rax);
                self.a.bind_label(skip_a0);
            } else {
                // Copy args into `R9[0..rdx]` (via `R15` if captured, or directly from `R13`!)
                if !direct_args {
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rdx);
                    for i in 0..argc {
                        self.load_reg_val(Reg::Rax, first_arg + i as u16);
                        self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                    }
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.lea(Reg::R9, Reg::Rsp, self.ys_regs_off);
                    self.a.movzx_rm16(Reg::R10, Reg::R8, 56);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
                }
                let copy_done = self.a.create_label();
                let copy_loop = self.a.create_label();
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, copy_done);
                self.a.xor32_rr(Reg::R11, Reg::R11);
                if direct_args {
                    self.a.lea(Reg::Rcx, Reg::R13, (first_arg as i32) * 8);
                } else {
                    self.a.mov_rr(Reg::Rcx, Reg::R15);
                }
                self.a.bind_label(copy_loop);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::R11, 8, 0);
                self.a.mov_mr64_sib(Reg::R9, Reg::R11, 8, 0, Reg::Rax);
                self.a.add_ri(Reg::R11, 1);
                self.a.cmp_rr(Reg::R11, Reg::Rdx);
                self.a.jcc(Cc::B, copy_loop);
                self.a.bind_label(copy_done);
            }
        }

        // 4-wide unrolled `Value::UNDEFINED` fill of `child_regs[rdx..r10]` (`ys_regs_off` has +4 pad!)
        self.a.cmp_rr(Reg::Rdx, Reg::R10);
        self.a.jcc(Cc::Ae, fill_done);
        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        self.a.bind_label(fill_loop);
        self.a.mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 0, Reg::Rax);
        self.a.mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 8, Reg::Rax);
        self.a.mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 16, Reg::Rax);
        self.a.mov_mr64_sib(Reg::R9, Reg::Rdx, 8, 24, Reg::Rax);
        self.a.add_ri(Reg::Rdx, 4);
        self.a.cmp_rr(Reg::Rdx, Reg::R10);
        self.a.jcc(Cc::B, fill_loop);
        self.a.bind_label(fill_done);

        // Apply optional prologue masks (`empty`/`this`/`undef_param`) out-of-line only if present
        self.a.mov_rm32(Reg::Rdx, Reg::R8, 52); // cell.flags
        self.a.test32_ri(Reg::Rdx, FUSED_YS_FLAG_HAS_MASKS as i32);
        self.a.jcc(Cc::Ne, apply_masks);
        self.a.bind_label(masks_done);

        // Save VM state, set child closure & depth, and call `cell.fn_addr` DIRECTLY!
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
        self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
        self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
        self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::Rdx);
        self.a
            .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
        self.a.mov_mr64(Reg::Rsp, SAVE_UVP_OFF, Reg::Rdx);
        self.a
            .mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_ACTIVE_GEN_GID_OFF);
        self.a.mov_mr32(Reg::Rsp, self.ys_out_off + 8, Reg::Rdx);

        self.a.mov_rm32(Reg::Rdx, Reg::R8, 40); // cell.callee_oid
        self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
        self.a.mov_rm64(Reg::Rdx, Reg::R8, 32); // cell.uv_ptr
        self.a
            .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdx);
        self.a.mov_mi32(Reg::Rbx, VM_JIT_ACTIVE_GEN_GID_OFF, -1); // u32::MAX (stack-buffered!)
        self.a.add_ri(Reg::Rcx, 1);
        self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
        self.a.mov_mi64_sext(Reg::Rbx, VM_PENDING_EXCEPTION_BITS_OFF, 0);

        self.a.mov_rm32(Reg::Rcx, Reg::R8, 48); // cell.init_pc
        self.a.mov_mr32(Reg::Rsp, self.ys_out_off, Reg::Rcx); // out_pc = init_pc
        self.a.mov_r_imm32(Reg::Rax, u16::MAX as u32);
        self.a.mov_mr16(Reg::Rsp, self.ys_out_off + 4, Reg::Rax); // out_dst = u16::MAX
        self.a
            .mov_mi32(Reg::Rsp, self.ys_out_off + 12, GEN_STATUS_BAILOUT as i32);

        self.a.mov_rm64(Reg::R10, Reg::R8, 24); // cell.fn_addr
        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        self.a.mov_rr(Reg::Rsi, Reg::R9); // arg2: child_regs_ptr
        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF); // arg3: this_bits
        // arg4 (ECX) already holds init_pc!
        self.a.lea(Reg::R8, Reg::Rsp, self.ys_out_off); // arg5: &out_pc
        self.a.lea(Reg::R9, Reg::Rsp, self.ys_out_off + 4); // arg6: &out_dst
        self.a.sub_ri(Reg::Rsp, 16);
        self.a.lea(Reg::Rax, Reg::Rsp, 16 + self.ys_out_off + 12);
        self.a.mov_mr64(Reg::Rsp, 0, Reg::Rax); // arg7: &out_status
        self.a.call_r(Reg::R10);
        self.a.add_ri(Reg::Rsp, 16);

        // Restore VM state (preserving RAX return bits) & reload R12
        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_DEPTH_OFF);
        self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
        self.a.mov_rm32(Reg::Rdx, Reg::Rsp, self.ys_out_off + 8);
        self.a
            .mov_mr32(Reg::Rbx, VM_JIT_ACTIVE_GEN_GID_OFF, Reg::Rdx);
        self.a.mov_rm32(Reg::Rdx, Reg::Rsp, SAVE_COBJ_OFF);
        self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_UVP_OFF);
        self.a
            .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rcx);
        self.reload_objs_ptr();

        // Fast path fallthrough: `out_status == GEN_STATUS_RETURN (0)`!
        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, self.ys_out_off + 12);
        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        self.a.jcc(Cc::Ne, inline_not_return);
        if tail_return_ys {
            // Tail `return yield*`: `RAX` already holds the exact return value!
            self.a.jmp(self.gen_return_lbl);
        } else {
            self.store_reg_val(ys_ins.dst, Reg::Rax);
            self.a.jmp(skip_ys_lbl);
        }

        // ---- Cold section: GC-depth check, masks, inline yield/tail-yield/bailout, IC-fill fallback ----
        self.a.enter_cold();

        self.a.bind_label(check_gc_depth);
        self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
        self.a.jcc(Cc::Be, slow_fill);
        self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 2);
        self.a.jcc(Cc::Ae, slow_fill);
        self.a.jmp(gc_ok);

        self.a.bind_label(apply_masks);
        self.a.mov_r_imm64(Reg::R11, Value::EMPTY.bits());
        self.emit_ys_apply_mask(80, Reg::R11); // empty_reg_mask
        self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT2_OFF);
        self.emit_ys_apply_mask(88, Reg::R11); // this_reg_mask
        self.a.mov_r_imm64(Reg::R11, Value::UNDEFINED.bits());
        self.emit_ys_apply_mask(96, Reg::R11); // undef_param_mask
        self.a.jmp(masks_done);

        // Inline child returned non-RETURN (`GEN_STATUS_YIELD` / `GEN_STATUS_TAIL_YIELD` / `BAILOUT` / `EXCEPTION`)
        self.a.bind_label(inline_not_return);
        self.a.cmp32_ri(Reg::Rcx, GEN_STATUS_YIELD as i32);
        self.a.jcc(Cc::Ne, inline_check_tail_yield);
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax); // preserve yielded value!
        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // vm
        self.a.mov_rr(Reg::Rsi, Reg::R13); // parent_regs_ptr
        self.a.mov_r_imm64(Reg::Rdx, cell_ptr as u64); // cell_ptr
        self.a.lea(Reg::Rcx, Reg::Rsp, self.ys_regs_off); // child_regs_ptr
        self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT2_OFF); // this_bits
        self.a.movzx_rm16(Reg::R9, Reg::Rsp, self.ys_out_off + 4); // out_dst
        self.a.shl_ri(Reg::R9, 32);
        self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.ys_out_off); // out_pc
        self.a.or_rr(Reg::R9, Reg::Rax); // packed_pc_dst
        self.a
            .call_abs(baseline_gen_fused_inline_yield as *const () as usize);
        self.reload_objs_ptr();
        self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT3_OFF); // yielded value
        if tail_return_ys {
            let not_stack_tail = self.a.create_label();
            self.a.cmp_m32_i(Reg::Rbx, VM_JIT_ACTIVE_GEN_GID_OFF, -1);
            self.a.jcc(Cc::Ne, not_stack_tail);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a
                .mov_mi32(Reg::R8, 0, GEN_STATUS_TAIL_YIELD as i32);
            self.a.jmp(self.epilogue_lbl);
            self.a.bind_label(not_stack_tail);
        }
        self.a.mov_r_imm32(Reg::Rcx, (pc + 2) as u32);
        self.a.mov_r_imm32(Reg::Rdx, ys_ins.dst as u32);
        self.a.jmp(self.gen_yield_lbl);

        // Child returned `GEN_STATUS_TAIL_YIELD`: real suspended leaf child is already in `GEN_HOT_TLS.pending_ys_bits`!
        self.a.bind_label(inline_check_tail_yield);
        self.a.cmp32_ri(Reg::Rcx, GEN_STATUS_TAIL_YIELD as i32);
        self.a.jcc(Cc::Ne, inline_check_bail);
        if tail_return_ys {
            let tail_attach_non_stack = self.a.create_label();
            self.a.cmp_m32_i(Reg::Rbx, VM_JIT_ACTIVE_GEN_GID_OFF, -1);
            self.a.jcc(Cc::Ne, tail_attach_non_stack);
            // ZERO C-ABI calls: propagate `GEN_STATUS_TAIL_YIELD` straight up to caller!
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a
                .mov_mi32(Reg::R8, 0, GEN_STATUS_TAIL_YIELD as i32);
            self.a.jmp(self.epilogue_lbl);
            self.a.bind_label(tail_attach_non_stack);
        }
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax); // preserve yielded value!
        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // vm
        self.a.mov_rr(Reg::Rsi, Reg::R13); // parent_regs_ptr
        self.a
            .call_abs(baseline_gen_fused_inline_tail_attach as *const () as usize);
        self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT3_OFF); // yielded value
        self.a.mov_r_imm32(Reg::Rcx, (pc + 2) as u32);
        self.a.mov_r_imm32(Reg::Rdx, ys_ins.dst as u32);
        self.a.jmp(self.gen_yield_lbl);

        self.a.bind_label(inline_check_bail);
        self.a.cmp32_ri(Reg::Rcx, GEN_STATUS_BAILOUT as i32);
        self.a.jcc(Cc::Ne, self.exc_lbl);
        if self.plan.has_captured_locals {
            self.a.mov_rm32(Reg::Rax, Reg::Rsp, GEN_HAS_CELLS_OFF);
            self.a.shl_ri(Reg::Rax, 32);
            self.a.mov_rm32(Reg::Rcx, Reg::Rsp, self.ys_out_off);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.mov_mr64(Reg::Rsp, self.ys_out_off + 16, Reg::Rax);
        } else {
            self.a.mov_rm32(Reg::Rax, Reg::Rsp, self.ys_out_off);
            self.a.mov_mr64(Reg::Rsp, self.ys_out_off + 16, Reg::Rax);
        }
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_rr(Reg::Rsi, Reg::R13);
        self.a.mov_r_imm64(Reg::Rdx, cell_ptr as u64);
        self.a.lea(Reg::Rcx, Reg::Rsp, self.ys_regs_off);
        self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT2_OFF);
        self.a.lea(Reg::R9, Reg::Rsp, self.ys_out_off + 16);
        self.a
            .call_abs(baseline_gen_fused_inline_bailout as *const () as usize);
        self.reload_objs_ptr();
        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, self.ys_out_off + 16);
        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        self.a.jcc(Cc::Ne, slow_not_done);
        self.store_reg_val(ys_ins.dst, Reg::Rax);
        self.a.jmp(skip_ys_lbl);

        // Cold IC miss / fallback: call `baseline_gen_call_yield_star_fill_ic`
        self.a.bind_label(slow_fill);
        if !direct_args {
            for i in 0..argc {
                self.load_reg_val(Reg::Rax, first_arg + i as u16);
                self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
            }
        }
        if self.plan.has_captured_locals {
            self.a.mov_rm32(Reg::Rax, Reg::Rsp, GEN_HAS_CELLS_OFF);
            self.a.shl_ri(Reg::Rax, 32);
            if argc != 0 {
                self.a.mov_r_imm32(Reg::Rcx, argc as u32);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
            }
            self.a.mov_mr64(Reg::Rsp, self.ys_out_off + 16, Reg::Rax);
        } else {
            self.a
                .mov_mi64_sext(Reg::Rsp, self.ys_out_off + 16, argc as i32);
        }
        self.a.mov_r_imm64(Reg::Rax, cell_ptr as u64);
        self.a.mov_mr64(Reg::Rsp, self.ys_out_off + 24, Reg::Rax);

        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // vm
        self.a.mov_rr(Reg::Rsi, Reg::R13); // parent_regs_ptr
        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF); // callee_bits
        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF); // this_bits
        if direct_args {
            self.a.lea(Reg::R8, Reg::R13, (first_arg as i32) * 8);
        } else {
            self.a.mov_rr(Reg::R8, Reg::R15);
        }
        self.a.lea(Reg::R9, Reg::Rsp, self.ys_out_off + 16); // &FusedYsCallOut
        self.a
            .call_abs(baseline_gen_call_yield_star_fill_ic as *const () as usize);
        self.reload_objs_ptr();

        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, self.ys_out_off + 16);
        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        self.a.jcc(Cc::Ne, slow_not_done);
        self.store_reg_val(ys_ins.dst, Reg::Rax);
        self.a.jmp(skip_ys_lbl);

        self.a.bind_label(slow_not_done);
        let check_bail = self.a.create_label();
        let check_fb = self.a.create_label();

        self.a.cmp32_ri(Reg::Rcx, FUSED_YS_YIELD as i32);
        self.a.jcc(Cc::Ne, check_bail);
        self.a.mov_r_imm32(Reg::Rcx, (pc + 2) as u32);
        self.a.mov_r_imm32(Reg::Rdx, ys_ins.dst as u32);
        self.a.jmp(self.gen_yield_lbl);

        self.a.bind_label(check_bail);
        self.a.cmp32_ri(Reg::Rcx, FUSED_YS_BAILOUT_AT_YS as i32);
        self.a.jcc(Cc::Ne, check_fb);
        self.store_reg_val(call_ins.dst, Reg::Rax);
        self.emit_gen_bailout_at(pc + 1);

        self.a.bind_label(check_fb);
        self.a.cmp32_ri(Reg::Rcx, FUSED_YS_FALLBACK as i32);
        self.a.jcc(Cc::E, fallback_call);
        self.a.jmp(self.exc_lbl);
        self.a.leave_cold();

        self.a.bind_label(fallback_call);
    }

    /// Emit zero-alloc fused `super(...)` call (`super(...arguments)` / `super(...rest)` / `super()`).
    /// Bypasses `Arguments`/`rest` heap array, `NewArray(0)`, and `ArraySpread`, forwarding the
    /// raw prologue `(args_ptr, argc)` directly to `baseline_super_call_direct`.
    fn emit_fused_super_call(&mut self, pc: usize, kind: FusedSuperKind) -> usize {
        let (span, dst, mode) = match kind {
            FusedSuperKind::Arguments => (4usize, self.chunk.code[pc + 3].dst, 1u32),
            FusedSuperKind::RestParam => (4usize, self.chunk.code[pc + 3].dst, 2u32),
            FusedSuperKind::EmptyArgs => (3usize, self.chunk.code[pc + 2].dst, 0u32),
        };
        debug_assert!(self.call_arena_idx < self.call_arena_len);
        let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
        self.call_arena_idx += 1;

        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
        self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64); // arg2: cell_ptr
        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, self.entry_nt_off); // arg3: entry new.target

        match kind {
            FusedSuperKind::EmptyArgs => {
                self.a.xor32_rr(Reg::Rcx, Reg::Rcx); // arg4: args_ptr = null
                self.a.xor32_rr(Reg::R8, Reg::R8); // arg5: argc = 0
            }
            FusedSuperKind::Arguments => {
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, self.entry_args_off); // arg4: args_ptr
                self.a.mov_rm64(Reg::R8, Reg::Rsp, self.entry_args_off + 8); // arg5: argc
            }
            FusedSuperKind::RestParam => {
                let p = self.chunk.param_count as i32;
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, self.entry_args_off); // args_ptr
                self.a.mov_rm64(Reg::R8, Reg::Rsp, self.entry_args_off + 8); // argc
                if p > 0 {
                    let empty_rest = self.a.create_label();
                    let ready = self.a.create_label();
                    self.a.cmp_ri(Reg::R8, p);
                    self.a.jcc(Cc::Be, empty_rest);
                    self.a.sub_ri(Reg::R8, p);
                    self.a.add_ri(Reg::Rcx, p * 8);
                    self.a.jmp(ready);
                    self.a.bind_label(empty_rest);
                    self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.xor32_rr(Reg::R8, Reg::R8);
                    self.a.bind_label(ready);
                }
            }
        }
        self.a.mov_r_imm32(Reg::R9, mode); // arg6: mode
        self.a
            .call_abs(baseline_super_call_direct as *const () as usize);
        self.reload_objs_ptr();
        self.check_exc(Reg::Rax);
        self.store_reg_val(dst, Reg::Rax);
        span
    }

    /// Emit all bytecode instructions in `chunk.code`.
    fn emit_body(&mut self) {
        let code_len = self.chunk.code.len();
        let mut pc = 0usize;
        self.bb_this_regs = 0;
        while pc < code_len {
            if self.fast_plan.skip_pc.get(pc).copied().unwrap_or(false) {
                pc += 1;
                continue;
            }
            if self.fast_plan.is_jump_target[pc] {
                self.bb_this_regs = 0;
            }
            let lbl = self.pc_labels[pc];
            self.a.bind_label(lbl);
            if let Some(isw) = self
                .fast_plan
                .int_switches
                .get(pc)
                .and_then(|o| o.as_ref())
                .cloned()
            {
                self.emit_int_switch(&isw);
                self.bb_this_regs = 0;
                pc += 1;
                continue;
            }
            if let Some(asw) = self
                .fast_plan
                .ascii_switches
                .get(pc)
                .and_then(|o| o.as_ref())
                .cloned()
            {
                self.emit_ascii_char_switch(&asw);
                self.bb_this_regs = 0;
                pc += 1;
                continue;
            }
            if let Some(ssw) = self
                .fast_plan
                .str_switches
                .get(pc)
                .and_then(|o| o.as_ref())
                .cloned()
            {
                self.emit_str_switch(&ssw);
                self.bb_this_regs = 0;
                pc += 1;
                continue;
            }
            if let Some(fc) = self
                .fast_plan
                .fused_const_cmp
                .get(pc)
                .and_then(|o| *o)
            {
                self.emit_fused_const_cmp(pc, fc);
                let step = match fc {
                    FusedConstCmp::StrStrictEqVal { dst, tmp_reg, .. } => {
                        if dst < 64 {
                            self.bb_this_regs &= !(1u64 << dst);
                        }
                        if tmp_reg < 64 {
                            self.bb_this_regs &= !(1u64 << tmp_reg);
                        }
                        2usize
                    }
                    FusedConstCmp::IntCmpJump { tmp_reg, .. } => {
                        if tmp_reg < 64 {
                            self.bb_this_regs &= !(1u64 << tmp_reg);
                        }
                        2usize
                    }
                    FusedConstCmp::StrStrictEqJump {
                        tmp_reg,
                        cmp_reg,
                        span,
                        ..
                    }
                    | FusedConstCmp::IntStrictEqJump {
                        tmp_reg,
                        cmp_reg,
                        span,
                        ..
                    } => {
                        if tmp_reg < 64 {
                            self.bb_this_regs &= !(1u64 << tmp_reg);
                        }
                        if cmp_reg < 64 {
                            self.bb_this_regs &= !(1u64 << cmp_reg);
                        }
                        span as usize
                    }
                };
                pc += step;
                continue;
            }
            if self.mode == CompileMode::Normal {
                if let Some(Some(kind)) = self.plan.fused_super_at.get(pc).copied() {
                    let span = self.emit_fused_super_call(pc, kind);
                    for k in 1..span {
                        let slbl = self.pc_labels[pc + k];
                        self.a.bind_label(slbl);
                    }
                    self.bb_this_regs = 0;
                    pc += span;
                    continue;
                }
            }
            let ins = self.chunk.code[pc];
            if self.mode == CompileMode::Generator
                && self.fused_call_ys.get(pc).copied().unwrap_or(false)
            {
                let ys_ins = self.chunk.code[pc + 1];
                self.emit_fused_call_yield_star_prefix(pc, ins, ys_ins);
            }
            self.emit_instr(pc, ins);
            // Update basic-block `this`-register tracking (`R14` holds immutable `this_bits`!)
            match ins.op {
                Op::LoadThis => {
                    if ins.dst < 64 && !self.is_captured(ins.dst) && !self.chunk.is_derived_ctor {
                        self.bb_this_regs |= 1u64 << ins.dst;
                    }
                }
                Op::Move => {
                    if ins.dst < 64 {
                        if !self.is_captured(ins.dst)
                            && ins.a < 64
                            && (self.bb_this_regs & (1u64 << ins.a)) != 0
                        {
                            self.bb_this_regs |= 1u64 << ins.dst;
                        } else {
                            self.bb_this_regs &= !(1u64 << ins.dst);
                        }
                    }
                }
                Op::Yield | Op::YieldStar | Op::Await => {
                    self.bb_this_regs = 0;
                }
                Op::Jump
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
                | Op::ReturnUndefined
                | Op::Throw
                | Op::SetGlobal
                | Op::DefineGlobal
                | Op::SetUpvalue
                | Op::SetProp
                | Op::DefineProp
                | Op::SetElem
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread
                | Op::IterClose
                | Op::PushHandler
                | Op::PopHandler
                | Op::EndFinally
                | Op::CloseUpvalues
                | Op::RequireObjectCoercible => {}
                Op::IterNext => {
                    if ins.dst < 64 {
                        self.bb_this_regs &= !(1u64 << ins.dst);
                    }
                    if ins.b < 64 {
                        self.bb_this_regs &= !(1u64 << ins.b);
                    }
                }
                _ => {
                    if ins.dst < 64 {
                        self.bb_this_regs &= !(1u64 << ins.dst);
                    }
                }
            }
            pc += 1;
        }
        // Implicit fallthrough return undefined
        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        let ret_lbl = self.return_lbl();
        self.a.jmp(ret_lbl);
    }

    fn emit_instr(&mut self, pc: usize, ins: kodra_bytecode::Instr) {
        match ins.op {
            Op::Move => {
                self.load_reg_val(Reg::Rax, ins.a);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadUndefined => {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadNull => {
                self.a.mov_r_imm64(Reg::Rax, Value::NULL.bits());
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadBool => {
                let bits = if ins.flags != 0 {
                    Value::TRUE.bits()
                } else {
                    Value::FALSE.bits()
                };
                self.a.mov_r_imm64(Reg::Rax, bits);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadInt => {
                self.a
                    .mov_r_imm64(Reg::Rax, Value::from_int(ins.get_i32()).bits());
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadConst => {
                let ci = ins.get_u32() as usize;
                match &self.chunk.consts[ci] {
                    Constant::Float(f) => {
                        self.a.mov_r_imm64(Reg::Rax, Value::from_f64(*f).bits());
                    }
                    Constant::Func(fidx) => {
                        self.a
                            .mov_r_imm64(Reg::Rax, Value::from_int(*fidx as i32).bits());
                    }
                    Constant::Str(s) => {
                        if let Some(bits) = pinned_ascii_str_bits(self.vm, s) {
                            self.a.mov_r_imm64(Reg::Rax, bits);
                        } else {
                            debug_assert!(self.str_const_arena_idx < self.str_const_arena_len);
                            let cell_ptr = unsafe {
                                self.str_const_arena_ptr.add(self.str_const_arena_idx)
                            } as usize;
                            self.str_const_arena_idx += 1;
                            let slow = self.a.create_label();
                            let done = self.a.create_label();
                            self.a.mov_r_imm64(Reg::Rcx, cell_ptr as u64);
                            self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                            self.a.cmp_rm64(Reg::Rdx, Reg::Rcx, 8);
                            self.a.jcc(Cc::Ne, slow);
                            self.a.mov_rm64(Reg::Rax, Reg::Rcx, 0);
                            self.a.bind_label(done);

                            self.a.enter_cold();
                            self.a.bind_label(slow);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                            self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                            // RCX already holds cell_ptr!
                            self.a
                                .call_abs(baseline_load_str_const_cached as *const () as usize);
                            self.a.jmp(done);
                            self.a.leave_cold();
                        }
                    }
                    Constant::BigInt(_) | Constant::RegExp(_, _) => {
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                        self.a.mov_r_imm32(Reg::Rdx, ci as u32);
                        self.a
                            .call_abs(jit_helpers::jit_load_const as *const () as usize);
                        self.reload_objs_ptr();
                    }
                }
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::LoadThis => {
                self.store_reg_val(ins.dst, Reg::R14);
            }
            Op::LoadSuperCtor => match ins.flags {
                0 => {
                    // ECMA-262 §13.3.7.2 GetSuperConstructor(): live [[GetPrototypeOf]] of active ctor
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_load_super_ctor as *const () as usize);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                1 => {
                    // LoadNewTarget (`new.target`)
                    if self.mode == CompileMode::Generator {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    } else {
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, self.entry_nt_off);
                    }
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                2 => {
                    // LoadCallee (Named Function Expression)
                    let is_undef = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_rm32(Reg::Rcx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.cmp32_ri(Reg::Rcx, -1);
                    self.a.jcc(Cc::E, is_undef);
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.a.jmp(done);
                    self.a.bind_label(is_undef);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.bind_label(done);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                3 => {
                    // CheckThisInit (derived class constructor `this` TDZ check)
                    let uninit_slow = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, uninit_slow);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(uninit_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_throw_this_uninit as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                4 => {
                    // CheckSuperNotCalled (`super()` may only be called once)
                    let twice_slow = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, twice_slow);

                    self.a.enter_cold();
                    self.a.bind_label(twice_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_throw_super_twice as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                5 => {
                    // LoadEmpty
                    self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                6 => {
                    // ThrowConstAssign
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_throw_const_assign as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                }
                7 => {
                    // CheckDerivedReturn (ECMA-262 §10.2.1: obj -> ret, undefined -> initialized this, else TypeError)
                    let bad_type = self.a.create_label();
                    let uninit_slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.a); // ret_v
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::E, done);
                    self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, bad_type);
                    self.load_reg_val(Reg::Rax, ins.b); // this_v
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, uninit_slow);
                    self.a.bind_label(done);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(bad_type);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_throw_derived_return_type as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);

                    self.a.bind_label(uninit_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(baseline_throw_this_uninit as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                9 => {
                    // CheckTdz
                    let tdz_slow = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, tdz_slow);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(tdz_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.call_abs(baseline_throw_tdz as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(self.exc_lbl);
                    self.a.leave_cold();
                }
                13 => {
                    // IsNotEmpty
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.setcc_zext(Cc::Ne, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                20 => {
                    // CoalesceEmptyToUndef
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.cmovcc(Cc::E, Reg::Rax, Reg::Rdx);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                22 => {
                    // GetSuperProp (`super.prop` / `super.method()`)
                    self.load_reg_val(Reg::Rsi, ins.dst); // arg2: super_proto
                    self.load_reg_val(Reg::Rdx, ins.a); // arg3: receiver (`this`)
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
                    self.a.mov_r_imm32(Reg::Rcx, self.chunk_idx as u32); // arg4: chunk_idx
                    self.a.mov_r_imm32(Reg::R8, ins.b as u32); // arg5: ic_idx
                    self.a
                        .call_abs(baseline_get_super_prop as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
                _ => unreachable!("filtered in analyze_eligibility"),
            },
            Op::LoadSuperProto => {
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R14); // this_bits
                self.a
                    .call_abs(baseline_load_super_proto as *const () as usize);
                self.store_reg_val(ins.dst, Reg::Rax);
            }

            // ---- Globals & Upvalues ----
            Op::GetGlobal => {
                let atom = ins.get_u32();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.a.mov_r_imm32(Reg::Rcx, atom);
                self.a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
                self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                self.a.jcc(Cc::E, slow);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, atom);
                self.a.mov_r_imm64(Reg::Rdx, self.site_val(pc));
                self.a
                    .call_abs(jit_helpers::jit_get_global_at as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::SetGlobal => {
                let atom = ins.get_u32();
                self.load_reg_val(Reg::Rdx, ins.dst);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, atom);
                self.a.mov_r_imm32(Reg::Rcx, u32::from(self.chunk.is_strict));
                self.a.call_abs(baseline_set_global as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }
            Op::DefineGlobal => {
                let atom = ins.get_u32();
                if ins.flags == 1 {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .call_abs(baseline_define_global_hoist as *const () as usize);
                    self.reload_objs_ptr();
                } else if ins.flags >= 2 {
                    if ins.flags == 2 || ins.flags == 3 {
                        self.load_reg_val(Reg::Rdx, ins.dst);
                    } else {
                        self.a.mov_r_imm64(Reg::Rdx, Value::EMPTY.bits());
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                    self.a
                        .call_abs(jit_helpers::jit_define_global_lex as *const () as usize);
                    self.reload_objs_ptr();
                } else {
                    self.load_reg_val(Reg::Rdx, ins.dst);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, atom);
                    self.a
                        .call_abs(jit_helpers::jit_set_global as *const () as usize);
                    self.reload_objs_ptr();
                }
            }
            Op::TypeofGlobal => {
                let atom = ins.get_u32();
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, atom);
                self.a
                    .call_abs(jit_v06_helpers::jit_typeof_global as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::GetUpvalue => {
                let uv_idx = ins.a as i32;
                let done = self.a.create_label();
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                self.a.shl_ri(Reg::Rax, 4);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                self.a.cmp_m8_i(Reg::Rax, 0, 0);
                self.a.jcc(Cc::Ne, done); // Closed(val) -> rdx already holds val
                // Open(slot): load vm.regs_ptr[slot]
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                self.a.mov_rm64_sib(Reg::Rdx, Reg::Rax, Reg::Rdx, 8, 0);
                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rdx);
            }
            Op::SetUpvalue => {
                let uv_idx = ins.dst as i32;
                let open_lbl = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.mov_rm32(Reg::Rax, Reg::Rax, uv_idx * 4);
                self.a.shl_ri(Reg::Rax, 4);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::Rcx);
                self.a.cmp_m8_i(Reg::Rax, 0, 0);
                self.a.jcc(Cc::E, open_lbl);
                self.a.mov_mr64(Reg::Rax, 8, Reg::Rdx);
                self.a.jmp(done);
                self.a.bind_label(open_lbl);
                self.a.mov_rm64(Reg::Rcx, Reg::Rax, 8);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_REGS_PTR_OFF);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                self.a.bind_label(done);
            }
            Op::CloseUpvalues => {
                if self.plan.has_captured_locals {
                    let from = ins.a as usize;
                    for r in from..self.plan.frame_regs {
                        if !self.is_captured(r as u16) {
                            continue;
                        }
                        let skip = self.a.create_label();
                        let cdisp = self.cells_off + (r as i32) * 4;
                        self.a.mov_rm32(Reg::Rax, Reg::Rsp, cdisp);
                        self.a.cmp32_ri(Reg::Rax, -1);
                        self.a.jcc(Cc::E, skip);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8);
                        self.a.mov_mr64(Reg::R13, (r as i32) * 8, Reg::Rdx);
                        self.a.mov_mi32(Reg::Rsp, cdisp, -1);
                        self.a.bind_label(skip);
                    }
                }
            }

            // ---- Arithmetic & Bitwise ----
            Op::Add | Op::Sub | Op::Mul => {
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                match ins.op {
                    Op::Add => {
                        self.a.add32_rr(Reg::Rcx, Reg::Rdx);
                        self.a.jcc(Cc::O, slow);
                    }
                    Op::Sub => {
                        self.a.sub32_rr(Reg::Rcx, Reg::Rdx);
                        self.a.jcc(Cc::O, slow);
                    }
                    Op::Mul => {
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
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                // RDX already holds b
                let helper = match ins.op {
                    Op::Add => baseline_add_slow as *const () as usize,
                    Op::Sub => jit_helpers::jit_sub as *const () as usize,
                    Op::Mul => jit_helpers::jit_mul as *const () as usize,
                    _ => unreachable!(),
                };
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::Div => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_div as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Mod => {
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.load_reg_val(Reg::R8, ins.b);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                // Fast path: a >= 0 && b > 0 (zero -0.0 or i32::MIN/-1 hazard)
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, slow);
                self.a.test32_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::Le, slow);

                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                self.a.div32(Reg::R8); // eax = quot, edx = rem (zero-extended)
                self.box_int_zext(Reg::Rax, Reg::Rdx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.mov_rr(Reg::Rdx, Reg::R8);
                self.a
                    .call_abs(jit_helpers::jit_mod as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::Pow => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_pow as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::AddIntImm => {
                let imm = ins.b as i16 as i32;
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.add32_ri(Reg::Rcx, imm);
                self.a.jcc(Cc::O, slow);
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a
                    .mov_r_imm64(Reg::Rdx, Value::from_int(imm).bits());
                self.a.call_abs(baseline_add_slow as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::Inc | Op::Dec => {
                let delta = if ins.op == Op::Inc { 1 } else { -1 };
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                if delta > 0 {
                    self.a.add32_ri(Reg::Rcx, 1);
                } else {
                    self.a.sub32_ri(Reg::Rcx, 1);
                }
                self.a.jcc(Cc::O, slow);
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.mov_r_imm32(Reg::Rdx, delta as u32);
                self.a
                    .call_abs(jit_helpers::jit_inc_dec as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
                let op_id: u32 = match ins.op {
                    Op::BitAnd => 0,
                    Op::BitOr => 1,
                    Op::BitXor => 2,
                    Op::Shl => 3,
                    Op::Shr => 4,
                    Op::Ushr => 5,
                    _ => unreachable!(),
                };
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                match ins.op {
                    Op::BitAnd => {
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.and32_rr(Reg::Rcx, Reg::Rdx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    }
                    Op::BitOr => {
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.or32_rr(Reg::Rcx, Reg::Rdx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    }
                    Op::BitXor => {
                        self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                        self.a.xor32_rr(Reg::Rcx, Reg::Rdx);
                        self.box_int_zext(Reg::Rax, Reg::Rcx);
                    }
                    Op::Shl => {
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shl32_cl(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::R8);
                    }
                    Op::Shr => {
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                        self.a.sar32_cl(Reg::R8);
                        self.box_int_zext(Reg::Rax, Reg::R8);
                    }
                    Op::Ushr => {
                        let as_f64 = self.a.create_label();
                        self.a.mov32_rr(Reg::R8, Reg::Rax);
                        self.a.mov32_rr(Reg::Rcx, Reg::Rdx);
                        self.a.shr32_cl(Reg::R8);
                        self.a.test32_rr(Reg::R8, Reg::R8);
                        self.a.jcc(Cc::S, as_f64);
                        self.box_int_zext(Reg::Rax, Reg::R8);
                        self.a.jmp(done);
                        self.a.bind_label(as_f64);
                        // R8 holds zero-extended u32 in 0x8000_0000..=0xFFFF_FFFF
                        self.a.cvtsi2sd_xmm0_r64(Reg::R8);
                        self.a.movq_r64_xmm0(Reg::Rax);
                    }
                    _ => unreachable!(),
                }

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, op_id);
                self.a.mov_rr(Reg::Rcx, Reg::Rdx); // arg4 = b
                self.a.mov_rr(Reg::Rdx, Reg::Rax); // arg3 = a
                self.a.call_abs(baseline_bit_op as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::BitNot => {
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.not32(Reg::Rcx);
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, 6);
                self.a.mov_rr(Reg::Rdx, Reg::Rax);
                self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                self.a.call_abs(baseline_bit_op as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::Neg => {
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::E, slow); // -0 must become f64(-0.0)
                self.a.neg32(Reg::Rcx);
                self.a.jcc(Cc::O, slow); // -i32::MIN must become f64
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a
                    .call_abs(jit_helpers::jit_neg_slow as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::ToNumber => {
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.a.mov_r_imm64(Reg::Rcx, TAG_PRIM);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::B, done); // Already f64 or TAG_INT!
                if ins.flags == 1 {
                    self.a.mov_rr(Reg::Rcx, Reg::Rax);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                    self.a.jcc(Cc::E, done);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.mov_r_imm32(Reg::Rdx, ins.flags as u32);
                self.a.call_abs(baseline_to_number as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Not => {
                let truthy = self.a.create_label();
                let falsy = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.emit_truthy_branch(truthy, falsy);

                self.a.bind_label(truthy);
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.jmp(done);

                self.a.bind_label(falsy);
                self.a.mov_r_imm64(Reg::Rax, Value::TRUE.bits());

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Typeof => {
                // Pure inline lookup into GC-rooted `vm.typeof_str_bits[0..8]` (zero C calls for all non-Proxy values!)
                // [0]=undefined, [1]=object, [2]=boolean, [3]=number, [4]=string, [5]=symbol, [6]=bigint, [7]=function
                let is_obj = self.a.create_label();
                let is_str = self.a.create_label();
                let is_num = self.a.create_label();
                let is_prim = self.a.create_label();
                let is_sym = self.a.create_label();
                let is_bigint = self.a.create_label();
                let proxy_slow = self.a.create_label();
                let load_tbl = self.a.create_label();
                let done = self.a.create_label();

                self.load_reg_val(Reg::Rsi, ins.a); // RSI kept intact for Proxy fallback
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);

                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::E, is_obj);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::E, is_str);
                self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
                self.a.jcc(Cc::B, is_num); // f64 (< TAG_INT) or TAG_INT -> "number"
                self.a.jcc(Cc::E, is_prim);
                self.a.cmp32_ri(Reg::Rcx, TAG_SYM_HI);
                self.a.jcc(Cc::E, is_sym);
                self.a.cmp32_ri(Reg::Rcx, TAG_BIGINT_HI);
                self.a.jcc(Cc::E, is_bigint);
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx); // sentinel -> "undefined"
                self.a.jmp(load_tbl);

                self.a.bind_label(is_obj);
                self.a.mov32_rr(Reg::Rcx, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.movzx_rm8_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 4); // obj.kind
                self.a.cmp32_ri(Reg::Rcx, ObjKind::Proxy as i32);
                self.a.jcc(Cc::E, proxy_slow);
                // Closure=2, NativeFn=3, BoundFn=4 => (kind.wrapping_sub(2)) <= 2 -> "function" (7), else "object" (1)
                self.a.sub32_ri(Reg::Rcx, ObjKind::Closure as i32);
                self.a.mov_r_imm32(Reg::Rdx, 1);
                self.a.mov_r_imm32(Reg::Rax, 7);
                self.a.cmp32_ri(Reg::Rcx, 2);
                self.a.cmovcc(Cc::Be, Reg::Rdx, Reg::Rax);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_str);
                self.a.mov_r_imm32(Reg::Rdx, 4);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_num);
                self.a.mov_r_imm32(Reg::Rdx, 3);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_prim);
                // payload: 0=undefined(0), 1=null(1), 2=false(2), 3=true(2), else(0)
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx); // default 0 ("undefined")
                self.a.mov_r_imm32(Reg::Rax, 1);
                self.a.cmp32_ri(Reg::Rsi, 1);
                self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                self.a.mov_r_imm32(Reg::Rax, 2);
                self.a.cmp32_ri(Reg::Rsi, 2);
                self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                self.a.cmp32_ri(Reg::Rsi, 3);
                self.a.cmovcc(Cc::E, Reg::Rdx, Reg::Rax);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_sym);
                self.a.mov_r_imm32(Reg::Rdx, 5);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_bigint);
                self.a.mov_r_imm32(Reg::Rdx, 6);

                self.a.bind_label(load_tbl);
                self.a
                    .mov_rm64_sib(Reg::Rax, Reg::Rbx, Reg::Rdx, 8, VM_TYPEOF_STR_BITS_OFF);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(proxy_slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI already holds val!
                self.a
                    .call_abs(jit_helpers::jit_typeof as *const () as usize);
                self.reload_objs_ptr();
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Comparisons ----
            Op::Eq | Op::Neq => {
                let is_neq = ins.op == Op::Neq;
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
                self.a
                    .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                // RDX already holds b
                self.a.call_abs(baseline_eq_checked as *const () as usize);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                if is_neq {
                    self.a.cmp32_ri(Reg::Rax, 0);
                    self.a.setcc_zext(Cc::E, Reg::Rcx);
                } else {
                    self.a.mov32_rr(Reg::Rcx, Reg::Rax);
                }
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::StrictEq | Op::StrictNeq => {
                let is_neq = ins.op == Op::StrictNeq;
                if self
                    .fast_plan
                    .strict_eq_interned_str_pc
                    .get(pc)
                    .copied()
                    .unwrap_or(false)
                {
                    // 1-instruction canonical-`str_id` equality against a `<= 24B` interned string!
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.load_reg_val(Reg::Rdx, ins.b);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.a
                        .setcc_zext(if is_neq { Cc::Ne } else { Cc::E }, Reg::Rcx);
                    self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                    self.store_reg_val(ins.dst, Reg::Rax);
                } else {
                    let eq_lbl = self.a.create_label();
                    let neq_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.load_reg_val(Reg::Rdx, ins.b);
                    self.emit_strict_eq_branch(eq_lbl, neq_lbl);

                    self.a.bind_label(eq_lbl);
                    self.a.mov_r_imm64(
                        Reg::Rax,
                        if is_neq {
                            Value::FALSE.bits()
                        } else {
                            Value::TRUE.bits()
                        },
                    );
                    self.a.jmp(done);

                    self.a.bind_label(neq_lbl);
                    self.a.mov_r_imm64(
                        Reg::Rax,
                        if is_neq {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        },
                    );

                    self.a.bind_label(done);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
            }
            Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
                let (cc, helper) = match ins.op {
                    Op::Lt => (Cc::L, baseline_lt_checked as *const () as usize),
                    Op::Lte => (Cc::Le, baseline_lte_checked as *const () as usize),
                    Op::Gt => (Cc::G, baseline_gt_checked as *const () as usize),
                    Op::Gte => (Cc::Ge, baseline_gte_checked as *const () as usize),
                    _ => unreachable!(),
                };
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
                self.a.setcc_zext(cc, Reg::Rcx);
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::S, self.exc_lbl);
                self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::In => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                let helper = if ins.flags != 0 {
                    jit_v06_helpers::jit_for_in_key_alive as *const () as usize
                } else {
                    jit_v06_helpers::jit_in as *const () as usize
                };
                self.a.call_abs(helper);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Instanceof => {
                debug_assert!(self.instanceof_arena_idx < self.instanceof_arena_len);
                let cell_ptr =
                    unsafe { self.instanceof_arena_ptr.add(self.instanceof_arena_idx) } as usize;
                self.instanceof_arena_idx += 1;

                let ret_false = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_reg_val(Reg::Rdx, ins.a); // lhs (kept intact for slow)
                self.load_reg_val(Reg::Rcx, ins.b); // rhs (kept intact for slow)
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                // Verify rhs is TAG_OBJ, matches cell.rhs_oid, and vm.ic_valid_epoch == cell.epoch
                self.a.mov_rr(Reg::R9, Reg::Rcx);
                self.a.shr_ri(Reg::R9, 48);
                self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::R9, Reg::Rcx); // rhs_oid
                self.a.cmp_rm32(Reg::R9, Reg::R8, 4); // cell.rhs_oid
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 16); // cell.epoch
                self.a.jcc(Cc::Ne, slow);

                // Primitive lhs with default [Symbol.hasInstance] is always false!
                self.a.mov_rr(Reg::R9, Reg::Rdx);
                self.a.shr_ri(Reg::R9, 48);
                self.a.cmp32_ri(Reg::R9, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, ret_false);

                // Object lhs: reject Proxy, match cell.lhs_shape
                self.a.mov32_rr(Reg::R9, Reg::Rdx); // lhs_oid
                self.a.shl_ri(Reg::R9, 6);
                self.a.add_rr(Reg::R9, Reg::R12); // lhs_obj_addr
                self.a.cmp_m8_i(Reg::R9, 4, ObjKind::Proxy as u8);
                self.a.jcc(Cc::E, slow);

                self.a.mov_rm32(Reg::R10, Reg::R9, 0); // lhs_obj.shape
                self.a.cmp_rm32(Reg::R10, Reg::R8, 0); // cell.lhs_shape
                self.a.jcc(Cc::Ne, slow);

                // IC hit: return Value::from_bool(cell.result != 0)
                self.a.mov_rm32(Reg::R9, Reg::R8, 12); // cell.result (0 or 1)
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.or_rr(Reg::Rax, Reg::R9);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(ret_false);
                self.a.mov_r_imm64(Reg::Rax, Value::FALSE.bits());
                self.a.jmp(done);

                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R8); // cell_ptr
                // RDX = lhs, RCX = rhs already!
                self.a
                    .call_abs(jit_instanceof_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Control Flow & Fused Compare-and-Jump ----
            Op::Jump => {
                let target = ins.get_u32() as usize;
                self.emit_jump_to(pc, target);
            }
            Op::JumpIfFalse => {
                let target = ins.get_u32() as usize;
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                if target > pc {
                    self.emit_truthy_branch(fall, self.pc_labels[target]);
                } else {
                    let taken = self.a.create_label();
                    self.emit_truthy_branch(fall, taken);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                }
                self.a.bind_label(fall);
            }
            Op::JumpIfTrue => {
                let target = ins.get_u32() as usize;
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                if target > pc {
                    self.emit_truthy_branch(self.pc_labels[target], fall);
                } else {
                    let taken = self.a.create_label();
                    self.emit_truthy_branch(taken, fall);
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                }
                self.a.bind_label(fall);
            }
            Op::JumpIfNullish | Op::JumpIfNotNullish => {
                let target = ins.get_u32() as usize;
                self.load_reg_val(Reg::Rax, ins.dst);
                self.a.and_ri(Reg::Rax, -2);
                self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                let cc = if ins.op == Op::JumpIfNullish {
                    Cc::E
                } else {
                    Cc::Ne
                };
                self.emit_jcc_to(cc, pc, target);
            }
            Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse => {
                let target = ins.b as usize;
                let (false_cc, helper) = match ins.op {
                    Op::LtJumpFalse => (Cc::Ge, baseline_lt_checked as *const () as usize),
                    Op::LteJumpFalse => (Cc::G, baseline_lte_checked as *const () as usize),
                    Op::GtJumpFalse => (Cc::Le, baseline_gt_checked as *const () as usize),
                    Op::GteJumpFalse => (Cc::L, baseline_gte_checked as *const () as usize),
                    _ => unreachable!(),
                };
                let slow = self.a.create_label();
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);

                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.cmp32_rr(Reg::Rax, Reg::Rdx);
                if target > pc {
                    self.a.jcc(false_cc, self.pc_labels[target]);
                    self.a.bind_label(fall);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.call_abs(helper);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, self.exc_lbl);
                    self.a.jcc(Cc::E, self.pc_labels[target]);
                    self.a.jmp(fall);
                    self.a.leave_cold();
                } else {
                    self.emit_jcc_to(false_cc, pc, target);
                    self.a.jmp(fall);

                    self.a.bind_label(slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.call_abs(helper);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::S, self.exc_lbl);
                    self.emit_jcc_to(Cc::E, pc, target);

                    self.a.bind_label(fall);
                }
            }
            Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => {
                let target = ins.b as usize;
                let is_neq = ins.op == Op::StrictNeqJumpFalse;
                if self
                    .fast_plan
                    .strict_eq_interned_str_pc
                    .get(pc)
                    .copied()
                    .unwrap_or(false)
                {
                    // 1-instruction canonical-`str_id` compare-and-jump against a `<= 24B` string!
                    self.load_reg_val(Reg::Rax, ins.dst);
                    self.load_reg_val(Reg::Rdx, ins.a);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    self.emit_jcc_to(if is_neq { Cc::E } else { Cc::Ne }, pc, target);
                } else {
                    let taken = self.a.create_label();
                    let fall = self.a.create_label();
                    self.load_reg_val(Reg::Rax, ins.dst);
                    self.load_reg_val(Reg::Rdx, ins.a);
                    if is_neq {
                        // StrictNeqJumpFalse: jump when lhs === rhs!
                        self.emit_strict_eq_branch(taken, fall);
                    } else {
                        // StrictEqJumpFalse: jump when lhs !== rhs!
                        self.emit_strict_eq_branch(fall, taken);
                    }
                    self.a.bind_label(taken);
                    self.emit_jump_to(pc, target);
                    self.a.bind_label(fall);
                }
            }

            // ---- Objects, Arrays & Runtime Inline Caches ----
            Op::NewObject => {
                let refill = self.a.create_label();
                let done = self.a.create_label();

                // 4-instruction bump-pointer nursery fast path -> `jit_free_buf` -> `jit_refill_obj_slab`
                let (retry_alloc, try_free, have_oid) =
                    self.emit_alloc_obj_fast(Reg::Rdx, Reg::Rax);

                // R8 = objects_ptr + oid * 64
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12);
                // Offset 0..8: shape = plain_root_shape, kind = Plain(0), flags = 0, slot_len = 0
                self.a
                    .mov_rm32(Reg::Rax, Reg::Rbx, VM_PLAIN_ROOT_SHAPE_OFF);
                self.a.mov_mr64(Reg::R8, 0, Reg::Rax);
                // Offset 8..16: extra = NO_EXTRA (-1), overflow = NO_OVERFLOW (-1)
                self.a.mov_mi64_sext(Reg::R8, 8, -1);
                // Initialize only inline_slots[0] = UNDEFINED (pins empty-obj slot0 guard; slots 1..6
                // are beyond slot_len == 0 and never read by GC/ICs/builtins — saves 5 dead stores!).
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.mov_mr64(Reg::R8, 16, Reg::Rax);
                self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                self.a.or_rr(Reg::Rax, Reg::Rdx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.emit_alloc_obj_free_fallback(
                    try_free, have_oid, refill, Reg::Rdx, Reg::Rax, Reg::Rcx,
                );
                self.a.bind_label(refill);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(kodra_vm::Vm::refill_nursery_span as *const () as usize);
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
            Op::NewObjectLiteral => {
                let count = ins.flags as usize;
                let site_idx = ins.a as usize;
                let site_inline_ok = count <= INLINE_SLOTS
                    && self
                        .chunk
                        .obj_site_keys_opt(site_idx)
                        .is_some_and(|keys| keys.len() == count);
                if site_inline_ok {
                    // Pre-populate cell if the shape is already resolved & verified at compile time
                    let pre_shape = self
                        .chunk
                        .obj_site_keys_opt(site_idx)
                        .and_then(|keys| {
                            let sid = self.chunk.obj_site_cached_shape(site_idx);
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
                    debug_assert!(self.obj_lit_arena_idx < self.obj_lit_arena_len);
                    let cell_mut =
                        unsafe { &mut *self.obj_lit_arena_ptr.add(self.obj_lit_arena_idx) };
                    cell_mut.shape = pre_shape;
                    let cell_ptr = (cell_mut as *mut ObjLitIcCell) as usize;
                    self.obj_lit_arena_idx += 1;

                    let resolve_shape = self.a.create_label();
                    let have_shape = self.a.create_label();
                    let refill = self.a.create_label();
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    // Step 1: Load verified shape into R9 (straight-line when cached!)
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.mov_rm32(Reg::R9, Reg::R8, 0);
                    self.a.cmp32_ri(Reg::R9, -1);
                    self.a.jcc(Cc::E, resolve_shape);

                    // Step 2: 4-instruction bump-pointer nursery fast path -> `jit_free_buf` -> refill
                    self.a.bind_label(have_shape);
                    let (retry_alloc, try_free, have_oid) =
                        self.emit_alloc_obj_fast(Reg::Rdx, Reg::Rax);

                    // R8 = objects_ptr + oid * 64
                    self.a.mov_rr(Reg::R8, Reg::Rdx);
                    self.a.shl_ri(Reg::R8, 6);
                    self.a.add_rr(Reg::R8, Reg::R12);
                    // Offset 0..8: shape = R9, kind = Plain(0), flags = 0, slot_len = count as u16
                    if count > 0 {
                        self.a.mov_r_imm64(Reg::Rax, (count as u64) << 48);
                        self.a.or_rr(Reg::R9, Reg::Rax);
                    }
                    self.a.mov_mr64(Reg::R8, 0, Reg::R9);
                    // Offset 8..16: extra = NO_EXTRA (-1), overflow = NO_OVERFLOW (-1)
                    self.a.mov_mi64_sext(Reg::R8, 8, -1);

                    // Populate inline slots 0..count from registers (load_reg_val preserves R8 & RDX!).
                    // Dead UNDEFINED stores into inline_slots[count..6] are eliminated (slot_len == count;
                    // for count == 0 only inline_slots[0] is initialized for empty-object shape guards).
                    for i in 0..count {
                        self.load_reg_val(Reg::Rax, ins.b + i as u16);
                        self.a.mov_mr64(Reg::R8, (16 + i * 8) as i32, Reg::Rax);
                    }
                    if count == 0 {
                        self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                        self.a.mov_mr64(Reg::R8, 16, Reg::Rax);
                    }
                    self.a.mov_r_imm64(Reg::Rax, TAG_OBJ);
                    self.a.or_rr(Reg::Rax, Reg::Rdx);

                    self.a.bind_label(done);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.emit_alloc_obj_free_fallback(
                        try_free, have_oid, refill, Reg::Rdx, Reg::Rax, Reg::Rcx,
                    );
                    self.a.bind_label(resolve_shape);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rdx, ins.a as u32);
                    self.a.mov_r_imm32(Reg::Rcx, count as u32);
                    // R8 already holds cell_ptr!
                    self.a
                        .call_abs(baseline_resolve_obj_lit_shape as *const () as usize);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov32_rr(Reg::R9, Reg::Rax);
                    self.a.jmp(have_shape);

                    self.a.bind_label(refill);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::R9);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(kodra_vm::Vm::refill_nursery_span as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_rm64(Reg::R9, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.jmp(retry_alloc);

                    self.a.bind_label(slow);
                    for i in 0..count {
                        self.load_reg_val(Reg::Rax, ins.b + i as u16);
                        self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rdx, ins.a as u32);
                    self.a.mov_rr(Reg::Rcx, Reg::R15);
                    self.a.mov_r_imm32(Reg::R8, count as u32);
                    self.a
                        .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.jmp(done);
                    self.a.leave_cold();
                } else {
                    for i in 0..count {
                        self.load_reg_val(Reg::Rax, ins.b + i as u16);
                        self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
                    self.a.mov_r_imm32(Reg::Rdx, ins.a as u32);
                    self.a.mov_rr(Reg::Rcx, Reg::R15);
                    self.a.mov_r_imm32(Reg::R8, count as u32);
                    self.a
                        .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
            }
            Op::NewArray => {
                let len = ins.b as usize;
                if len == 0 {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.call_abs(jit_new_array_fast as *const () as usize);
                } else {
                    let direct = self.mode == CompileMode::Normal
                        && !self.any_captured_range(ins.a, len);
                    if !direct {
                        for i in 0..len {
                            self.load_reg_val(Reg::Rax, ins.a + i as u16);
                            self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                        }
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    if direct {
                        self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                    } else {
                        self.a.mov_rr(Reg::Rsi, Reg::R15);
                    }
                    self.a.mov_r_imm32(Reg::Rdx, len as u32);
                    self.a.call_abs(jit_new_array_fast as *const () as usize);
                }
                self.reload_objs_ptr();
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::ArrayPush => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_array_push as *const () as usize);
            }
            Op::ArraySpread => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_array_spread as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }
            Op::ObjectSpread => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_object_spread_fast as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }
            Op::GetProp => {
                debug_assert!(self.prop_arena_idx < self.prop_arena_len);
                let cell_ptr = unsafe { self.prop_arena_ptr.add(self.prop_arena_idx) } as usize;
                self.prop_arena_idx += 1;

                let cse_action = if !self.fast_plan.bb_cse.is_empty() {
                    self.fast_plan.bb_cse[pc]
                } else {
                    BbPropCse::None
                };

                // Fast basic-block property CSE consumer (`this.buffer`, `this.pos`, `this.type`, etc.):
                // 4 hot instructions (0 `PropIcCell` / `objects_ptr` / shape / overflow loads!).
                if let BbPropCse::Consumer { src_reg, slot } = cse_action {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.a
                        .cmp_m32_i(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 0);
                    self.a.jcc(Cc::E, slow);
                    self.load_reg_val(Reg::Rax, src_reg);
                    self.a.bind_label(done);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
                    if ins.a < 64 && (self.bb_this_regs & (1u64 << ins.a)) != 0 {
                        self.a.mov_rr(Reg::Rsi, Reg::R14);
                    } else {
                        self.load_reg_val(Reg::Rsi, ins.a);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rdx, ins.b as u32);
                    self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    let can_site_unwind = self.mode == CompileMode::Normal
                        && !self.chunk.is_derived_ctor
                        && !self.plan.needs_entry_args;
                    if can_site_unwind {
                        let not_gc = self.a.create_label();
                        self.a
                            .call_abs(baseline_get_prop_fill_ic_unwindable as *const () as usize);
                        self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                        self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                        self.a.jcc(Cc::Ne, not_gc);
                        self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                        self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                        self.a.jmp(self.gc_call_unwind_lbl);
                        self.a.bind_label(not_gc);
                    } else {
                        self.a
                            .call_abs(baseline_get_prop_fill_ic as *const () as usize);
                    }
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                    return;
                }

                let pic = self.chunk.prop_ic_or_empty(ins.b as usize);
                let atom = pic.atom;
                let is_special_prop = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);
                let has_bb_cse = self.fast_plan.n_bb_cse > 0;
                // Pure code-layout hints from the interpreter's warmed `PropIc` (every runtime
                // shape/epoch/overflow/null guard stays 100% intact; only hot vs cold placement changes):
                let hot_overflow_own =
                    !is_special_prop && pic.state == 1 && (pic.slot as usize) >= INLINE_SLOTS;
                let hot_proto_callable = !is_special_prop
                    && !hot_overflow_own
                    && pic.state == 3
                    && pic.proto_obj != u32::MAX
                    && peek_proto_prop_val(self.vm, pic.proto_obj, pic.slot)
                        .and_then(Value::as_obj_id)
                        .and_then(|foid| self.vm.heap.objects.get(foid as usize))
                        .is_some_and(|o| matches!(o.kind, ObjKind::Closure | ObjKind::NativeFn));
                let hot_str_prim = !is_special_prop
                    && !hot_overflow_own
                    && !hot_proto_callable
                    && self.chunk_has_prop_feedback
                    && pic.state == 0
                    && is_string_proto_native_method(self.vm, atom);

                let cold_probe = self.a.create_label();
                let inline_ov_cold = if !is_special_prop
                    && !hot_overflow_own
                    && !hot_proto_callable
                    && !hot_str_prim
                    && (self.mode == CompileMode::Generator
                        || matches!(cse_action, BbPropCse::Producer(_)))
                {
                    Some(self.a.create_label())
                } else {
                    None
                };
                let check_str_prim = self.a.create_label();
                let obj_recv_cold = if hot_str_prim {
                    Some(self.a.create_label())
                } else {
                    None
                };
                let slow = self.a.create_label();
                let done = self.a.create_label();

                // Load receiver (`RSI` stays intact for slow path & direct prototype getter call!)
                if ins.a < 64 && (self.bb_this_regs & (1u64 << ins.a)) != 0 {
                    self.a.mov_rr(Reg::Rsi, Reg::R14);
                } else {
                    self.load_reg_val(Reg::Rsi, ins.a);
                }
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                if hot_str_prim {
                    // Straight-line HOT `TAG_STR` method lookup (`str.substr`, `str.slice`, `str.indexOf`, etc.)
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, obj_recv_cold.unwrap());
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.mov_r_imm32(Reg::R9, STRING_PROTO_SENTINEL_SHAPE);
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, cold_probe);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                    self.a.cmp32_ri(Reg::Rcx, 0x6000_0000);
                    self.a.jcc(Cc::Ne, cold_probe);
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                    self.a.cmp_rm64(Reg::R9, Reg::R8, 56); // cell.getter_epoch
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_rm32(Reg::Rax, Reg::R8, 32); // proto_oids[0]
                    self.a.mov_r_imm64(Reg::R9, TAG_OBJ);
                    self.a.or_rr(Reg::Rax, Reg::R9);
                    if let BbPropCse::Producer(slot) = cse_action {
                        self.a
                            .mov_mi32(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 0);
                    }
                } else {
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    if is_special_prop {
                        self.a.jcc(Cc::Ne, slow);
                    } else {
                        self.a.jcc(Cc::Ne, check_str_prim);
                    }

                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12); // obj_addr
                    if is_special_prop {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                        self.a.jcc(Cc::Ne, slow);
                    } else {
                        self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::Ae, slow);
                    }

                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0); // obj.shape (zero-extended u64)
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                    // Hot Way 0 (MRU): straight-line fallthrough into `done` with ZERO taken jumps!
                    self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, cold_probe);
                    self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                    if hot_overflow_own {
                        self.a.test32_ri(Reg::Rcx, 0x4000_0000);
                        self.a.jcc(Cc::Ne, cold_probe);
                        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.jcc(Cc::Ns, cold_probe);
                        self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF); // ov_idx
                        self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12); // obj.overflow
                        self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                        self.a.jcc(Cc::E, slow);
                        self.a.shl_ri(Reg::Rax, 4);
                        self.a
                            .mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                        self.a.add_rr(Reg::Rax, Reg::Rdx);
                        self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8); // ov_idx < ov.len?
                        self.a.jcc(Cc::Ae, slow);
                        self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
                        if let BbPropCse::Producer(slot) = cse_action {
                            self.a
                                .mov_mi32(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 1);
                        }
                    } else if hot_proto_callable {
                        self.a.cmp32_ri(Reg::Rcx, 0x6000_0000);
                        self.a.jcc(Cc::Ne, cold_probe);
                        self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                        self.a.cmp_rm64(Reg::R9, Reg::R8, 56); // cell.getter_epoch
                        self.a.jcc(Cc::Ne, slow);
                        self.a.mov_rm32(Reg::Rax, Reg::R8, 32); // proto_oids[0]
                        self.a.mov_r_imm64(Reg::R9, TAG_OBJ);
                        self.a.or_rr(Reg::Rax, Reg::R9);
                        if let BbPropCse::Producer(slot) = cse_action {
                            self.a
                                .mov_mi32(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 0);
                        }
                    } else {
                        self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                        self.a.jcc(Cc::Ne, inline_ov_cold.unwrap_or(cold_probe));
                        self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);
                        if let BbPropCse::Producer(slot) = cse_action {
                            self.a
                                .mov_mi32(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 1);
                        }
                    }
                }

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                // ---- Compact cold section (~14 insns!): delegates Ways 0(alt)..3 + overflow + proto + getter + PropStubCache to shared `get_prop_cold` thunk! ----
                self.a.enter_cold();
                if let Some(ov_lbl) = inline_ov_cold {
                    // Direct Way 0 own-overflow load for generators & CSE producers (0 thunk call, preserves BbPropCse!)
                    self.a.bind_label(ov_lbl);
                    self.a.test32_ri(Reg::Rcx, 0x4000_0000);
                    self.a.jcc(Cc::Ne, cold_probe);
                    self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12);
                    self.a.cmp32_ri(Reg::Rax, -1);
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::Rdx);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0);
                    self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
                    if let BbPropCse::Producer(slot) = cse_action {
                        self.a
                            .mov_mi32(Reg::Rsp, BB_CSE_OFF + (slot as i32) * 4, 1);
                    }
                    self.a.jmp(done);
                }
                if let Some(obj_lbl) = obj_recv_cold {
                    self.a.bind_label(obj_lbl);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12); // obj_addr
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm32(Reg::R9, Reg::Rdx, 0); // obj.shape
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.jmp(cold_probe);
                }
                if !is_special_prop && !hot_str_prim {
                    self.a.bind_label(check_str_prim);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                    self.a.mov_r_imm32(Reg::R9, STRING_PROTO_SENTINEL_SHAPE);
                }

                self.a.bind_label(cold_probe);
                if has_bb_cse {
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
                }
                self.a.mov_r_imm32(Reg::Rdi, atom.0);
                self.a
                    .mov_r_imm64(Reg::R11, self.thunks.get_prop_cold as u64);
                self.a.call_r(Reg::R11);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::E, slow);
                self.check_exc(Reg::Rax);
                self.a.jmp(done);

                // Slow miss: fill 4-way runtime IC
                self.a.bind_label(slow);
                if has_bb_cse {
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI already holds obj!
                self.a.mov_r_imm32(Reg::Rdx, ins.b as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                let can_site_unwind = self.mode == CompileMode::Normal
                    && !self.chunk.is_derived_ctor
                    && !self.plan.needs_entry_args;
                if can_site_unwind {
                    let not_gc = self.a.create_label();
                    self.a
                        .call_abs(baseline_get_prop_fill_ic_unwindable as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, not_gc);
                    self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                    self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                    self.a.jmp(self.gc_call_unwind_lbl);
                    self.a.bind_label(not_gc);
                } else {
                    self.a
                        .call_abs(baseline_get_prop_fill_ic as *const () as usize);
                }
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);

                self.a.leave_cold();
            }
            Op::SetProp => {
                debug_assert!(self.set_arena_idx < self.set_arena_len);
                let cell_ptr = unsafe { self.set_arena_ptr.add(self.set_arena_idx) } as usize;
                self.set_arena_idx += 1;

                let pic = self.chunk.prop_ic_or_empty(ins.b as usize);
                let hot_overflow_set = pic.state == 1 && (pic.slot as usize) >= INLINE_SLOTS;

                let try1 = self.a.create_label();
                let ov_store = self.a.create_label();
                let trans0 = self.a.create_label();
                let do_trans_0 = self.a.create_label();
                let trans1 = self.a.create_label();
                let do_trans = self.a.create_label();
                let dirty_and_done = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                if ins.dst < 64 && (self.bb_this_regs & (1u64 << ins.dst)) != 0 {
                    self.a.mov_rr(Reg::Rsi, Reg::R14);
                } else {
                    self.load_reg_val(Reg::Rsi, ins.dst); // obj (kept intact for slow & write barrier)
                }
                self.load_reg_val(Reg::Rdx, ins.a); // val (kept intact for slow & barrier filter)

                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rax, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rax, 6);
                self.a.add_rr(Reg::Rax, Reg::R12); // obj_addr
                self.a.movzx_rm16(Reg::Rcx, Reg::Rax, 4);
                self.a.test32_ri(Reg::Rcx, SET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm32(Reg::R9, Reg::Rax, 0); // obj.shape
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                // Hot Way 0 (straight-line fallthrough into `dirty_and_done` -> `done`, ZERO taken jumps!)
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 8); // off0
                if hot_overflow_set {
                    self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                    self.a.jcc(Cc::Ns, trans0); // bit 31 clear => inline or transition (cold!)
                    // Overflow own slot store (`RAX` = obj_addr, `ECX` = 0x8000_0000 | ov_idx, `RDX` = val)
                    self.a.bind_label(ov_store);
                    self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF); // ov_idx
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, 12); // obj.overflow
                    self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::R8);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8); // ov_idx < ov.len?
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                } else {
                    self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                    self.a.jcc(Cc::Ne, trans0);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                }

                self.a.bind_label(dirty_and_done);
                // Skip generational dirty-card store when storing primitives (`f64`, `TAG_INT`, `TAG_PRIM`)!
                self.a.mov_r_imm64(Reg::R8, TAG_STR);
                self.a.cmp_rr(Reg::Rdx, Reg::R8);
                self.a.jcc(Cc::B, done);
                self.emit_write_barrier(Reg::Rsi, Reg::R8, Reg::Rcx, Reg::Rax);
                self.a.bind_label(done);

                // ---- Cold section: Way 0 alt/overflow, Way 1, transitions, slow ----
                self.a.enter_cold();
                self.a.bind_label(trans0);
                if hot_overflow_set {
                    self.a.test32_ri(Reg::Rcx, 0x4000_0000);
                    self.a.jcc(Cc::Ne, do_trans_0);
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                    self.a.jmp(dirty_and_done);
                } else {
                    self.a.jcc(Cc::Ns, do_trans_0); // SF preserved from `test ecx, 0xC000_0000`!

                    // Overflow own slot store (`RAX` = obj_addr, `ECX` = 0x8000_0000 | ov_idx, `RDX` = val)
                    self.a.bind_label(ov_store);
                    self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF); // ov_idx
                    self.a.mov_rm32(Reg::Rax, Reg::Rax, 12); // obj.overflow
                    self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                    self.a.jcc(Cc::E, slow);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::Rax, Reg::R8);
                    self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8); // ov_idx < ov.len?
                    self.a.jcc(Cc::Ae, slow);
                    self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                    self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 8, 0, Reg::Rdx);
                    self.a.jmp(dirty_and_done);
                }

                self.a.bind_label(do_trans_0);
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R10, Reg::R8, 24);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R10, Reg::R8, 4); // new_shape0
                self.a.jmp(do_trans);

                // Way 1
                self.a.bind_label(try1);
                self.a.cmp_rm32(Reg::R9, Reg::R8, 12);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 20); // off1
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans1);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(dirty_and_done);

                self.a.bind_label(trans1);
                self.a.jcc(Cc::S, ov_store); // SF preserved from `test ecx, 0xC000_0000`!
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R10, Reg::R8, 32);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R10, Reg::R8, 16); // new_shape1

                // Shared inline shape transition (`RAX` = obj_addr, `ECX` = 0x4000_0000|off, `R10D` = new_shape)
                self.a.bind_label(do_trans);
                self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.mov_mr32(Reg::Rax, 0, Reg::R10); // obj.shape = new_shape
                // CRITICAL FOR GC: update `obj.slot_len` (offset 6, u16) = slot + 1 = (byte_off - 8) >> 3
                // so GC mark traces the newly written inline slot!
                self.a.sub32_ri(Reg::Rcx, 8);
                self.a.shr_ri(Reg::Rcx, 3);
                self.a.mov_mr16(Reg::Rax, 6, Reg::Rcx);
                self.a.jmp(dirty_and_done);

                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = val already!
                self.a.mov_r_imm32(Reg::Rcx, ins.b as u32);
                self.a.mov_r_imm64(Reg::R8, self.site_val(pc));
                self.a.mov_r_imm64(Reg::R9, cell_ptr as u64);
                let can_site_unwind = self.mode == CompileMode::Normal
                    && !self.chunk.is_derived_ctor
                    && !self.plan.needs_entry_args;
                if can_site_unwind {
                    let not_gc = self.a.create_label();
                    self.a
                        .call_abs(baseline_set_prop_fill_ic_unwindable as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, not_gc);
                    self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                    self.a.mov_r_imm32(Reg::Rdx, u16::MAX as u32);
                    self.a.jmp(self.gc_call_unwind_lbl);
                    self.a.bind_label(not_gc);
                } else {
                    self.a
                        .call_abs(baseline_set_prop_fill_ic as *const () as usize);
                }
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);

                self.a.leave_cold();
            }
            Op::DefineProp => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rcx, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                self.a.call_abs(baseline_define_prop as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }
            Op::DeleteProp => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rdx, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::Rcx, ins.b as u32);
                self.a
                    .call_abs(jit_v06_helpers::jit_delete_prop as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::GetElem => {
                debug_assert!(self.str_elem_arena_idx < self.str_elem_arena_len);
                let str_cell_ptr =
                    unsafe { self.str_elem_arena_ptr.add(self.str_elem_arena_idx) } as usize;
                self.str_elem_arena_idx += 1;

                let str_recv = self.a.create_label();
                let str_recv_inline = self.a.create_label();
                let str_recv_load = self.a.create_label();
                let str_recv_oob = self.a.create_label();
                let str_key = self.a.create_label();
                let str_try1 = self.a.create_label();
                let str_try2 = self.a.create_label();
                let str_hit = self.a.create_label();
                let str_ov_hit = self.a.create_label();
                let str_miss = self.a.create_label();
                let slow_reload = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rsi, ins.a); // obj
                self.load_reg_val(Reg::Rdx, ins.b); // key

                // Guard obj == TAG_OBJ (otherwise check inline ASCII `str[i]`)
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, str_recv);

                // Dispatch on key tag: TAG_INT (dense array) vs TAG_STR (3-way plain obj IC)
                self.a.mov_rr(Reg::Rcx, Reg::Rdx);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);

                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12); // obj_addr
                self.a.cmp_m8_i(Reg::Rcx, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm32(Reg::R8, Reg::Rcx, 8); // arr_id
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9); // &array_headers[arr_id]

                self.a.mov32_rr(Reg::R9, Reg::Rdx); // idx (u64)
                self.a.cmp_rm64(Reg::R9, Reg::R8, 8); // idx < hdr.len
                self.a.jcc(Cc::Ae, slow);

                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // hdr.ptr
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::R9, 8, 0);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::E, slow);
                self.a.jmp(done);

                // Fast path 1b (HOT): O(1) inline ASCII `str[i]` (`TAG_STR` + `TAG_INT >= 0`) via `ascii_char_sids_ptr`
                self.a.bind_label(str_recv);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, str_recv_oob);

                self.a.mov32_rr(Reg::R8, Reg::Rsi); // sid
                self.a.lea_sib(Reg::R8, Reg::R8, Reg::R8, 2, 0); // sid * 3
                self.a.shl_ri(Reg::R8, 3); // sid * 24
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9); // R8 = &strings[sid]

                // Heap (0xFF) / Slice (0xFE) / Arena (0xFD): straight-line fallthrough for `buffer[s]`!
                self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23); // tag byte
                self.a.cmp32_ri(Reg::Rcx, 0xFD);
                self.a.jcc(Cc::B, str_recv_inline);
                self.a.cmp_m8_i(Reg::R8, 16, 1); // ascii_flag == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // byte_len
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // data_ptr

                self.a.bind_label(str_recv_load);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx); // idx (non-negative u64)
                self.a.cmp_rr(Reg::Rcx, Reg::R9); // idx < byte_len?
                self.a.jcc(Cc::Ae, str_recv_oob);
                self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 1, 0); // ascii byte 0..=127
                if self.ascii_sids_identity {
                    // Pinned ASCII invariant: `ascii_char_sids[b] == b + 1` -> ZERO table loads!
                    self.a.mov_r_imm64(Reg::Rax, TAG_STR + 1);
                    self.a.add_rr(Reg::Rax, Reg::Rcx);
                } else {
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
                    self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0); // ascii_char_sids[b]
                    self.a.mov_r_imm64(Reg::Rax, TAG_STR);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                }
                self.a.jmp(done);

                self.a.bind_label(str_recv_oob);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                // Fast path 2 (HOT): TAG_OBJ (Plain, no own meta) + TAG_STR -> 3-way GC-sound IC
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rcx, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rcx, 6);
                self.a.add_rr(Reg::Rcx, Reg::R12); // obj_addr
                self.a.movzx_rm16(Reg::Rax, Reg::Rcx, 4);
                self.a.test32_ri(Reg::Rax, GET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R8, str_cell_ptr as u64);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(Reg::Rax, Reg::R8, 0);
                self.a.jcc(Cc::Ne, str_miss);

                // Pack R9 = (str_id << 32) | shape_id (little-endian layout of StrElemIcEntry)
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
                self.a.jcc(Cc::S, str_ov_hit); // bit 31 set => overflow own slot!
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rcx, Reg::Rax, 1, 0);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                // ---- Cold section: inline 0..=24B string, overflow own slot, str_miss, slow ----
                self.a.enter_cold();
                self.a.bind_label(str_recv_inline);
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

                // Overflow own slot load (`RCX` = obj_addr, `EAX` = 0x8000_0000 | byte_off; RSI/RDX preserved!)
                self.a.bind_label(str_ov_hit);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R8, Reg::Rcx, 12); // obj.overflow
                self.a.cmp32_ri(Reg::R8, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9); // &overflow_headers[obj.overflow]
                self.a.mov_rm64(Reg::R9, Reg::R8, 8); // ov.len (elements)
                self.a.shl_ri(Reg::R9, 3); // ov.len * 8 (bytes)
                self.a.cmp_rr(Reg::Rax, Reg::R9); // byte_off < len_bytes?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // ov.ptr
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::Rax, 1, 0);
                self.a.jmp(done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = key intact!
                self.a.mov_rr(Reg::Rcx, Reg::R8); // cell_ptr
                self.a
                    .call_abs(baseline_get_str_elem_fill_ic as *const () as usize);
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                self.a.jcc(Cc::Ne, done);

                self.a.bind_label(slow_reload);
                self.load_reg_val(Reg::Rsi, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);

                self.a.bind_label(slow);
                if self.fast_plan.n_bb_cse > 0 {
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = key intact!
                self.a
                    .call_abs(jit_helpers::jit_get_elem as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::SetElem => {
                debug_assert!(self.set_str_elem_arena_idx < self.set_str_elem_arena_len);
                let set_str_cell_ptr = unsafe {
                    self.set_str_elem_arena_ptr.add(self.set_str_elem_arena_idx)
                } as usize;
                self.set_str_elem_arena_idx += 1;

                let str_key = self.a.create_label();
                let str_try1 = self.a.create_label();
                let str_try2 = self.a.create_label();
                let str_hit = self.a.create_label();
                let str_trans = self.a.create_label();
                let str_ov_store = self.a.create_label();
                let str_miss = self.a.create_label();
                let dirty_and_done = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rsi, ins.dst); // obj
                self.load_reg_val(Reg::Rdx, ins.a); // key
                self.load_reg_val(Reg::Rcx, ins.b); // val

                self.a.mov_rr(Reg::R8, Reg::Rsi);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rr(Reg::R8, Reg::Rdx);
                self.a.shr_ri(Reg::R8, 48);
                self.a.cmp32_ri(Reg::R8, TAG_INT_HI);
                self.a.jcc(Cc::Ne, str_key);

                self.a.test32_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::S, slow);

                self.a.mov32_rr(Reg::R8, Reg::Rsi); // oid
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12); // obj_addr
                self.a.cmp_m8_i(Reg::R8, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, slow);
                self.a.movzx_rm8(Reg::R9, Reg::R8, 5);
                self.a.test32_ri(Reg::R9, SET_ELEM_FORBIDDEN_FLAGS as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm32(Reg::R8, Reg::R8, 8); // arr_id
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9); // &array_headers[arr_id]

                self.a.mov32_rr(Reg::R9, Reg::Rdx); // idx
                self.a.cmp_rm64(Reg::R9, Reg::R8, 8);
                self.a.jcc(Cc::Ae, slow);

                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // hdr.ptr
                // Check for array hole (`Value::EMPTY`) so inherited Array.prototype
                // numeric setters or non-writable properties are never bypassed!
                self.a.mov_rm64_sib(Reg::Rax, Reg::R8, Reg::R9, 8, 0);
                self.a.mov_r_imm64(Reg::R10, Value::EMPTY.bits());
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                self.a.jcc(Cc::E, slow);
                self.a.mov_mr64_sib(Reg::R8, Reg::R9, 8, 0, Reg::Rcx);
                self.a.jmp(dirty_and_done);

                // Fast path 2 (HOT): TAG_OBJ (Plain, no SET_PROP_FORBIDDEN_FLAGS) + TAG_STR -> 3-way IC
                self.a.bind_label(str_key);
                self.a.cmp32_ri(Reg::R8, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::R8, Reg::Rsi); // oid
                self.a.shl_ri(Reg::R8, 6);
                self.a.add_rr(Reg::R8, Reg::R12); // obj_addr
                self.a.movzx_rm16(Reg::R9, Reg::R8, 4);
                self.a.test32_ri(Reg::R9, SET_PROP_KIND_FLAGS_MASK as i32);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_r_imm64(Reg::R10, set_str_cell_ptr as u64);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.shl_ri(Reg::R9, 32);
                self.a.mov_rm64(Reg::Rax, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.add_rr(Reg::R9, Reg::Rax);
                self.a.cmp_rm64(Reg::R9, Reg::R10, 0); // cell.valid_epoch
                self.a.jcc(Cc::Ne, str_miss);

                // Pack R9 = (str_id << 32) | shape_id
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

                self.a.bind_label(dirty_and_done);
                self.a.mov_r_imm64(Reg::R8, TAG_STR);
                self.a.cmp_rr(Reg::Rcx, Reg::R8);
                self.a.jcc(Cc::B, done);
                self.emit_write_barrier(Reg::Rsi, Reg::R8, Reg::R9, Reg::Rax);
                self.a.bind_label(done);

                // ---- Cold section: transitions, overflow, str_miss, slow ----
                self.a.enter_cold();
                self.a.bind_label(str_trans);
                self.a.jcc(Cc::S, str_ov_store); // bit 31 => overflow own overwrite!
                self.a.and32_ri(Reg::Rax, 0x3FFF_FFFF);
                self.a.mov_mr64_sib(Reg::R8, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.mov_mr32(Reg::R8, 0, Reg::R11); // obj.shape = new_shape
                // CRITICAL FOR GC: update `obj.slot_len` (offset 6, u16) = (byte_off - 8) >> 3
                self.a.sub32_ri(Reg::Rax, 8);
                self.a.shr_ri(Reg::Rax, 3);
                self.a.mov_mr16(Reg::R8, 6, Reg::Rax);
                self.a.jmp(dirty_and_done);

                // Overflow own slot store (`R8` = obj_addr, `EAX` = 0x8000_0000 | byte_off, `RCX` = val; RSI/RDX intact!)
                self.a.bind_label(str_ov_store);
                self.a.and32_ri(Reg::Rax, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::R9, Reg::R8, 12); // obj.overflow
                self.a.cmp32_ri(Reg::R9, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::R9, 4);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R10); // &overflow_headers[obj.overflow]
                self.a.mov_rm64(Reg::R10, Reg::R9, 8); // ov.len (elements)
                self.a.shl_ri(Reg::R10, 3); // ov.len * 8 (bytes)
                self.a.cmp_rr(Reg::Rax, Reg::R10); // byte_off < len_bytes?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R9, Reg::R9, 0); // ov.ptr
                self.a.mov_mr64_sib(Reg::R9, Reg::Rax, 1, 0, Reg::Rcx);
                self.a.jmp(dirty_and_done);

                self.a.bind_label(str_miss);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = key, RCX = val intact!
                self.a.mov_rr(Reg::R8, Reg::R10); // cell_ptr
                self.a
                    .call_abs(baseline_set_str_elem_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);

                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = key, RCX = val all intact!
                self.a
                    .call_abs(jit_helpers::jit_set_elem as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::DeleteElem => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.load_reg_val(Reg::Rdx, ins.b);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .mov_r_imm32(Reg::Rcx, u32::from(self.chunk.is_strict));
                self.a
                    .call_abs(jit_v06_helpers::jit_delete_elem as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::GetLength => {
                let str_len = self.a.create_label();
                let str_heap = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.load_reg_val(Reg::Rsi, ins.a);

                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, str_len);

                // Dense JS Array (including length == 0!) when no sparse arrays exist in the VM
                self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12);
                self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, slow);
                self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
                self.a.jcc(Cc::Ne, slow);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm32(Reg::R8, Reg::Rdx, 8); // arr_id
                self.a.shl_ri(Reg::R8, 4);
                self.a
                    .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::R8, Reg::R9);
                self.a.mov_rm64(Reg::Rcx, Reg::R8, 8); // hdr.len (0..=i32::MAX)
                self.a.cmp_ri(Reg::Rcx, i32::MAX);
                self.a.jcc(Cc::A, slow);
                self.box_int_zext(Reg::Rax, Reg::Rcx);
                self.a.jmp(done);

                // Inline ASCII string length (HOT: inline 0..=23B, inline 24B, 0xFE slice & 0xFF heap with ascii_flag == 1)
                self.a.bind_label(str_len);
                self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // sid (u64)
                self.a.lea_sib(Reg::Rdx, Reg::Rdx, Reg::Rdx, 2, 0); // sid * 3
                self.a.shl_ri(Reg::Rdx, 3); // sid * 24
                self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(Reg::Rdx, Reg::R8); // str_ptr

                self.a.movzx_rm8(Reg::Rcx, Reg::Rdx, 23); // tag byte
                self.a.cmp32_ri(Reg::Rcx, 0xFD); // 0xFE slice or 0xFF heap (shared len @ +8, ascii_flag @ +16!)
                self.a.jcc(Cc::Ae, str_heap);
                self.a.cmp32_ri(Reg::Rcx, 0x97);
                self.a.jcc(Cc::A, slow);

                // Inline 0..=24B: check pure ASCII across all content bytes (byte 23 masked out:
                // for tag < 0x80 its high bit is already 0; for 0x80..=0x97 bytes len..23 are zero-padded).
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

                // Pure ASCII inline: tag < 0x80 => 24, else tag & 0x7F
                self.a.mov_r_imm32(Reg::R8, 24);
                self.a.mov32_rr(Reg::R9, Reg::Rcx);
                self.a.and32_ri(Reg::R9, 0x7F);
                self.a.cmp32_ri(Reg::Rcx, 0x80);
                self.a.cmovcc(Cc::B, Reg::R9, Reg::R8);
                self.box_int_zext(Reg::Rax, Reg::R9);
                self.a.jmp(done);

                self.a.bind_label(str_heap);
                self.a.cmp_m8_i(Reg::Rdx, 16, 1); // JsStrHeapRepr/SliceRepr.ascii_flag == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 8); // JsStrHeapRepr/SliceRepr.len
                self.a.cmp_ri(Reg::Rcx, i32::MAX);
                self.a.jcc(Cc::A, slow);
                self.box_int_zext(Reg::Rax, Reg::Rcx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                self.a.bind_label(slow);
                if self.fast_plan.n_bb_cse > 0 {
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF, 0);
                    self.a.mov_mi64_sext(Reg::Rsp, BB_CSE_OFF + 8, 0);
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj intact
                self.a
                    .call_abs(jit_helpers::jit_get_length as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Closures, Calls, Construct, Return ----
            Op::CreateClosure => {
                let target_idx = self.chunk.resolve_closure_chunk(ins.get_u32());
                let tch = &self.vm.program.chunks[target_idx as usize];
                if tch.upvalues.is_empty() {
                    let no_proto_init = (tch.is_arrow || tch.is_method)
                        && !tch.is_generator
                        && !tch.is_async
                        && tch.fn_length == tch.param_count;
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, target_idx);
                    if no_proto_init {
                        self.a.call_abs(
                            baseline_create_closure_arrow_no_uv as *const () as usize,
                        );
                    } else {
                        self.a
                            .call_abs(jit_helpers::jit_create_closure as *const () as usize);
                    }
                } else {
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, target_idx);
                    if self.plan.has_captured_locals {
                        self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                        self.a.mov_rr(Reg::Rcx, Reg::R13);
                        self.a.mov_r_imm32(Reg::R8, self.plan.frame_regs as u32);
                    } else {
                        self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                        self.a.xor32_rr(Reg::Rcx, Reg::Rcx);
                        self.a.xor32_rr(Reg::R8, Reg::R8);
                    }
                    self.a
                        .call_abs(baseline_create_closure_with_cells as *const () as usize);
                    if self.mode == CompileMode::Generator
                        && tch.upvalues.iter().any(|u| u.is_local)
                    {
                        self.a.mov_mi64_sext(Reg::Rsp, GEN_HAS_CELLS_OFF, 1);
                    }
                }
                self.reload_objs_ptr();
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Call => {
                self.emit_call(pc, false, ins.dst, ins.a, ins.b, ins.flags);
            }
            Op::CallThis => {
                self.emit_call(pc, true, ins.dst, ins.a, ins.b, ins.flags);
            }
            Op::CallSpread => {
                let is_method = u32::from(ins.flags != 0);
                self.load_reg_val(Reg::Rsi, ins.a); // callee
                if is_method != 0 {
                    self.load_reg_val(Reg::Rdx, ins.dst); // recv stored in dst before CallSpread
                } else {
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                }
                self.load_reg_val(Reg::Rcx, ins.b); // args_arr
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::R8, is_method);
                self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
                let can_site_unwind = self.mode == CompileMode::Normal
                    && !self.chunk.is_derived_ctor
                    && !self.plan.needs_entry_args;
                if can_site_unwind {
                    let not_gc = self.a.create_label();
                    self.a
                        .call_abs(jit_v06_helpers::jit_call_spread_unwindable as *const () as usize);
                    self.a.mov_r_imm64(Reg::Rcx, JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::Ne, not_gc);
                    self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                    self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                    self.a.jmp(self.gc_call_unwind_lbl);
                    self.a.bind_label(not_gc);
                } else {
                    self.a
                        .call_abs(jit_v06_helpers::jit_call_spread as *const () as usize);
                }
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Construct => {
                debug_assert!(self.construct_arena_idx < self.construct_arena_len);
                let cell_ptr =
                    unsafe { self.construct_arena_ptr.add(self.construct_arena_idx) } as usize;
                self.construct_arena_idx += 1;

                let argc = ins.flags as usize;
                let direct_args = self.mode == CompileMode::Normal
                    && argc > 0
                    && !self.any_captured_range(ins.b, argc);
                if !direct_args {
                    for i in 0..argc {
                        self.load_reg_val(Reg::Rax, ins.b + i as u16);
                        self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                    }
                }
                let (cargs_base, cargs_disp) = if direct_args {
                    (Reg::R13, (ins.b as i32) * 8)
                } else {
                    (Reg::R15, 0)
                };
                self.load_reg_val(Reg::Rax, ins.a); // callee_bits
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);

                let refill = self.a.create_label();
                let direct_derived = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                // Guard 1: callee is TAG_OBJ
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);

                // Guard 2: ctor_oid == cell.ctor_oid, vm.ic_valid_epoch == cell.epoch, cell.direct_ok != 0
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov32_rr(Reg::Rdx, Reg::Rax); // ctor_oid
                self.a.cmp_rm32(Reg::Rdx, Reg::R8, 0); // cell.ctor_oid
                self.a.jcc(Cc::Ne, slow);

                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.cmp_rm64(Reg::Rcx, Reg::R8, 16); // cell.epoch
                self.a.jcc(Cc::Ne, slow);

                self.a.cmp_m32_i(Reg::R8, 12, 0); // cell.direct_ok != 0
                self.a.jcc(Cc::E, slow);

                // Guard 3: ctor_chunk_idx < vm.jit_entries_len && jit_entries_ptr[cidx] != null
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // ctor_chunk_idx
                self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0); // fn_ptr
                self.a.test_rr(Reg::R10, Reg::R10);
                self.a.jcc(Cc::E, slow);

                // Guard 4: sandbox interrupt word == 0
                self.a
                    .mov_rm64(Reg::R11, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(Reg::R11, 0, 0);
                self.a.jcc(Cc::Ne, slow);

                // Guard 5: depth < min(max_direct_depth, effective_max_call_depth)
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a
                    .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
                self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
                self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

                // Direct derived class constructor (`cell.direct_ok == 2`): skip slab alloc, pass `Value::EMPTY`!
                self.a.cmp_m32_i(Reg::R8, 12, 2);
                self.a.jcc(Cc::E, direct_derived);

                // Step 6: 4-instruction bump-pointer nursery fast path -> `jit_free_buf` -> refill
                let (retry_alloc, try_free, have_oid) =
                    self.emit_alloc_obj_fast(Reg::Rsi, Reg::Rax);

                // Initialize the 64-byte JsObject at R11 = objects_ptr + inst_oid * 64
                self.a.mov_rr(Reg::R11, Reg::Rsi);
                self.a.shl_ri(Reg::R11, 6);
                self.a.add_rr(Reg::R11, Reg::R12);
                // Offset 0..8: shape = cell.instance_shape, kind = Plain(0), flags = 0, slot_len = 0
                self.a.mov_rm32(Reg::Rax, Reg::R8, 4);
                self.a.mov_mr64(Reg::R11, 0, Reg::Rax);
                // Offset 8..16: extra = NO_EXTRA (-1), overflow = NO_OVERFLOW (-1)
                self.a.mov_mi64_sext(Reg::R11, 8, -1);
                // Initialize only inline_slots[0] = UNDEFINED (pins empty-obj shape guard; saves 5 dead stores!)
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.mov_mr64(Reg::R11, 16, Reg::Rax);

                // Box inst_val = TAG_OBJ | inst_oid into RSI (this_val) and save in TMP_SLOT3_OFF
                self.a.mov_r_imm64(Reg::R11, TAG_OBJ);
                self.a.or_rr(Reg::Rsi, Reg::R11);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rsi);

                // Save & update VM state: jit_depth, jit_closure_obj, jit_closure_uv_ptr, current_new_target
                self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

                self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx); // ctor_oid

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

                // Direct native constructor call: fn_ptr(vm, inst_val, args_ptr, argc)
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI already holds inst_val!
                if cargs_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, cargs_base);
                } else {
                    self.a.lea(Reg::Rdx, cargs_base, cargs_disp);
                }
                self.a.mov_r_imm32(Reg::Rcx, argc as u32);
                self.a.call_r(Reg::R10);

                // Restore VM state unconditionally before exception check!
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

                // ECMA-262: return ret iff ret is TAG_OBJ, else inst_val
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.cmovcc(Cc::Ne, Reg::Rax, Reg::Rdx);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                self.a.enter_cold();
                // Direct derived class constructor call (`cell.direct_ok == 2`, zero upvalues):
                // skips slab allocation, passes `Value::EMPTY`, returns derived ctor's validated `RAX` directly!
                self.a.bind_label(direct_derived);
                self.a.mov_mr64(Reg::Rsp, SAVE_DEPTH_OFF, Reg::Rcx);
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

                self.a.mov_rm32(Reg::R11, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_mr32(Reg::Rsp, SAVE_COBJ_OFF, Reg::R11);
                self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx); // ctor_oid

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
                self.a.mov_r_imm64(Reg::Rsi, Value::EMPTY.bits());
                if cargs_disp == 0 {
                    self.a.mov_rr(Reg::Rdx, cargs_base);
                } else {
                    self.a.lea(Reg::Rdx, cargs_base, cargs_disp);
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

                self.emit_alloc_obj_free_fallback(
                    try_free, have_oid, refill, Reg::Rsi, Reg::Rax, Reg::R11,
                );

                self.a.bind_label(refill);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(kodra_vm::Vm::refill_nursery_span as *const () as usize);
                self.reload_objs_ptr();
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, slow);
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a.mov_rm32(Reg::Rdx, Reg::R8, 0); // ctor_oid
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // ctor_chunk_idx
                self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a.jmp(retry_alloc);

                // Slow path: baseline_construct_fill_ic(vm, cell_ptr, callee, args_ptr, argc, site)
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                if cargs_disp == 0 {
                    self.a.mov_rr(Reg::Rcx, cargs_base);
                } else {
                    self.a.lea(Reg::Rcx, cargs_base, cargs_disp);
                }
                self.a.mov_r_imm32(Reg::R8, argc as u32);
                self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
                self.a
                    .call_abs(baseline_construct_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::ConstructSpread => {
                if self.mode == CompileMode::Normal && ins.flags == 1 {
                    debug_assert!(self.call_arena_idx < self.call_arena_len);
                    let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
                    self.call_arena_idx += 1;
                    self.load_reg_val(Reg::Rdx, ins.a); // arg3: callee (super ctor)
                    self.load_reg_val(Reg::Rcx, ins.b); // arg4: args_arr
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
                    self.a.mov_r_imm64(Reg::Rsi, cell_ptr as u64); // arg2: cell_ptr
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, self.entry_nt_off); // arg5: entry new.target
                    self.a
                        .call_abs(baseline_super_call_spread as *const () as usize);
                } else {
                    self.load_reg_val(Reg::Rsi, ins.a);
                    self.load_reg_val(Reg::Rdx, ins.b);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                    self.a
                        .call_abs(jit_v06_helpers::jit_construct_spread as *const () as usize);
                }
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Return => {
                self.load_reg_val(Reg::Rax, ins.a);
                let ret_lbl = self.return_lbl();
                self.a.jmp(ret_lbl);
            }
            Op::ReturnUndefined => {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                let ret_lbl = self.return_lbl();
                self.a.jmp(ret_lbl);
            }

            // ---- Exceptions (`try / catch / finally`) ----
            Op::PushHandler => {
                if self.mode == CompileMode::Generator && !self.plan.has_handlers {
                    self.emit_gen_bailout_at(pc);
                    return;
                }
                let err_reg = ins.dst as u32;
                let skip = self.a.create_label();
                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.cmp_ri(Reg::Rcx, MAX_HANDLERS as i32);
                self.a.jcc(Cc::Ae, skip);
                // 32-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32),
                // [+20]=catch_pc(u32), [+24]=saved_fsp(u32), [+28]=finally_pc(u32)
                self.a.shl_ri(Reg::Rcx, 5); // idx * 32
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                if ins.a != 0xFFFF {
                    let catch_lbl = self.pc_labels[ins.a as usize];
                    self.a.lea_rip_label(Reg::Rax, catch_lbl);
                    self.a.mov_mr64(Reg::Rdx, 0, Reg::Rax);
                    self.a.mov_mi32(Reg::Rdx, 20, ins.a as i32);
                } else {
                    self.a.mov_mi64_sext(Reg::Rdx, 0, 0);
                    self.a.mov_mi32(Reg::Rdx, 20, -1);
                }
                if ins.b != 0xFFFF {
                    let finally_lbl = self.pc_labels[ins.b as usize];
                    self.a.lea_rip_label(Reg::Rax, finally_lbl);
                    self.a.mov_mr64(Reg::Rdx, 8, Reg::Rax);
                    self.a.mov_mi32(Reg::Rdx, 28, ins.b as i32);
                } else {
                    self.a.mov_mi64_sext(Reg::Rdx, 8, 0);
                    self.a.mov_mi32(Reg::Rdx, 28, -1);
                }
                self.a.mov_mi32(Reg::Rdx, 16, err_reg as i32);
                if self.plan.has_finally {
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
                    self.a.mov_mr32(Reg::Rdx, 24, Reg::R8);
                    if ins.b != 0xFFFF {
                        let skip_f = self.a.create_label();
                        self.a.cmp_ri(Reg::R8, MAX_HANDLERS as i32);
                        self.a.jcc(Cc::Ae, skip_f);
                        self.a.mov_rr(Reg::R9, Reg::R8);
                        self.a.shl_ri(Reg::R9, 5); // fsp * 32
                        self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                        self.a.add_rr(Reg::R10, Reg::R9);
                        self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                        self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                        self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                        self.a.mov_mi32(Reg::R10, 16, ins.b as i32);
                        self.a.add_ri(Reg::R8, 1);
                        self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R8);
                        self.a.bind_label(skip_f);
                    }
                } else {
                    self.a.mov_mi32(Reg::Rdx, 24, 0);
                }
                self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, 1);
                self.a.bind_label(skip);
            }
            Op::PopHandler => {
                if self.mode == CompileMode::Generator && !self.plan.has_handlers {
                    self.emit_gen_bailout_at(pc);
                    return;
                }
                let skip = self.a.create_label();
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::Be, skip);
                self.a.add_m64_i(Reg::Rsp, HANDLER_SP_OFF, -1);
                self.a.bind_label(skip);
            }
            Op::Throw => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_throw as *const () as usize);
                self.a.jmp(self.exc_lbl);
            }
            Op::EndFinally => {
                if self.mode == CompileMode::Generator {
                    self.emit_gen_bailout_at(pc);
                    return;
                }
                if ins.flags != 0 {
                    // Explicit pop on abrupt break/continue/return crossing out of a finally block
                    // (preserves any enclosing outer finally slots below the top!).
                    let skip = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                    self.a.jcc(Cc::Be, skip);
                    self.a.add_m64_i(Reg::Rsp, FINALLY_SP_OFF, -1);
                    self.a.bind_label(skip);
                } else {
                    let check_ret = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, FINALLY_SP_OFF);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jcc(Cc::E, done);
                    self.a.sub_ri(Reg::Rdx, 1);
                    self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::Rdx);
                    self.a.shl_ri(Reg::Rdx, 5); // idx * 32
                    self.a.lea(Reg::R8, Reg::Rsp, self.finally_stack_off);
                    self.a.add_rr(Reg::R8, Reg::Rdx); // &finally_stack[idx]

                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.mov_rm64(Reg::Rax, Reg::R8, 0); // pending_err
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, check_ret);
                    // Re-throw pending_err (store into vm.pending_exception_bits @ +16)
                    self.a.mov_mr64(Reg::Rbx, 16, Reg::Rax);
                    self.a.jmp(self.exc_lbl);

                    self.a.bind_label(check_ret);
                    self.a.mov_rm64(Reg::Rax, Reg::R8, 8); // pending_ret
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, done);
                    self.a.jmp(self.return_unwind_lbl);

                    self.a.bind_label(done);
                }
            }

            // ---- Iteration, Strings & Classes ----
            Op::ForInKeys => {
                self.load_reg_val(Reg::Rsi, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_for_in_keys as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::IterInit => {
                let slot = self.fast_iter_slot_for(ins.dst);
                if ins.flags == 0 && slot >= 0 {
                    let it_off = self.iters_off + (slot as i32) * 16;
                    let try_str_init = self.a.create_label();
                    let slow_init = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_val(Reg::Rsi, ins.a); // iterable (intact for slow_init!)

                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, try_str_init);

                    self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
                    self.a.shl_ri(Reg::Rdx, 6);
                    self.a.add_rr(Reg::Rdx, Reg::R12); // obj_addr
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Array as u8);
                    self.a.jcc(Cc::Ne, slow_init);
                    self.a.test_m8_i(Reg::Rdx, 5, FLAG_IS_ITERATOR);
                    self.a.jcc(Cc::Ne, slow_init);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 0); // obj.shape
                    self.a.cmp_rm32(Reg::Rcx, Reg::Rbx, VM_ARRAY_ROOT_SHAPE_OFF);
                    self.a.jcc(Cc::Ne, slow_init);

                    self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                    self.a.jcc(Cc::Ne, slow_init);
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                    self.a.jcc(Cc::Ne, slow_init);

                    // Zero-alloc fast stack array iterator!
                    self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi); // fast_arr_bits
                    self.a.mov_mi64_sext(Reg::Rsp, it_off + 8, 0); // fast_idx = 0
                    self.store_reg_val(ins.dst, Reg::Rsi);
                    self.a.jmp(done);

                    // Zero-alloc fast stack ASCII string iterator (`let [a, b] = str` / `for (const c of str)`)!
                    self.a.bind_label(try_str_init);
                    self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
                    self.a.jcc(Cc::Ne, slow_init);
                    self.emit_guard_str_iter_clean(slow_init);
                    self.a.mov_mr64(Reg::Rsp, it_off, Reg::Rsi); // fast_str_bits (TAG_STR)
                    self.a.mov_mi64_sext(Reg::Rsp, it_off + 8, 0); // fast_idx = 0
                    self.store_reg_val(ins.dst, Reg::Rsi);

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(slow_init);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    // RSI already holds iterable_bits!
                    self.a
                        .mov_r_imm64(Reg::Rdx, self.str_iter_clean_cell_ptr as u64);
                    self.a
                        .call_abs(baseline_iter_init_warm as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_val(ins.dst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                } else {
                    self.load_reg_val(Reg::Rsi, ins.a);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.call_abs(baseline_iter_init as *const () as usize);
                    self.reload_objs_ptr();
                    self.check_exc(Reg::Rax);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
            }
            Op::IterNext => {
                let slot = self.fast_iter_slot_for(ins.a);
                if ins.flags == 0 && slot >= 0 {
                    let it_off = self.iters_off + (slot as i32) * 16;
                    let str_next = self.a.create_label();
                    let str_next_heap = self.a.create_label();
                    let str_next_load = self.a.create_label();
                    let exhausted = self.a.create_label();
                    let materialize_slow = self.a.create_label();
                    let slow_next = self.a.create_label();
                    let call_slow_next = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off); // fast_iter_bits (0, TAG_OBJ, or TAG_STR)
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, slow_next);

                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, str_next);

                    // Guard vm.proto_epoch == vm.array_iter_clean_epoch && vm.has_sparse_arrays == 0
                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                    self.a.jcc(Cc::Ne, materialize_slow);
                    self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                    self.a.jcc(Cc::Ne, materialize_slow);

                    // Load arr_id = objects[arr_oid].extra, hdr = &array_headers[arr_id], idx = fast_idx
                    self.a.mov32_rr(Reg::Rcx, Reg::R8); // arr_oid
                    self.a.shl_ri(Reg::Rcx, 6);
                    self.a.mov_rm32_sib(Reg::Rcx, Reg::R12, Reg::Rcx, 1, 8); // arr_id
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a
                        .mov_rm64(Reg::R9, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                    self.a.add_rr(Reg::R9, Reg::Rcx); // &array_headers[arr_id]
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a.cmp_rm64(Reg::Rdx, Reg::R9, 8); // idx >= hdr.len?
                    self.a.jcc(Cc::Ae, exhausted);

                    // Load elem = hdr.ptr[idx]; bail to materialize_slow on hole (Value::EMPTY)
                    self.a.mov_rm64(Reg::R9, Reg::R9, 0); // hdr.ptr
                    self.a.mov_rm64_sib(Reg::Rax, Reg::R9, Reg::Rdx, 8, 0);
                    self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                    self.a.jcc(Cc::E, materialize_slow);

                    // Advance fast_idx, set done=false, store val
                    self.a.add_ri(Reg::Rdx, 1);
                    self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rdx);
                    self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.store_reg_val(ins.dst, Reg::Rax);
                    self.a.jmp(done);

                    // Zero-alloc inline ASCII string iterator step (`R8 = fast_str_bits`)
                    self.a.bind_label(str_next);
                    self.emit_guard_str_iter_clean(materialize_slow);
                    self.a.mov32_rr(Reg::R8, Reg::R8); // sid (u64)
                    self.a.lea_sib(Reg::R8, Reg::R8, Reg::R8, 2, 0); // sid * 3
                    self.a.shl_ri(Reg::R8, 3); // sid * 24
                    self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_STRINGS_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::R9); // &strings[sid]

                    self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23); // tag byte
                    self.a.cmp32_ri(Reg::Rcx, 0x97);
                    self.a.jcc(Cc::A, str_next_heap);
                    // Inline 0..=24B string: verify pure ASCII
                    self.a.mov_rm64(Reg::R9, Reg::R8, 0);
                    self.a.mov_rm64(Reg::R10, Reg::R8, 8);
                    self.a.or_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm64(Reg::R10, Reg::R8, 16);
                    self.a.mov_r_imm64(Reg::R11, 0x00FF_FFFF_FFFF_FFFF);
                    self.a.and_rr(Reg::R10, Reg::R11);
                    self.a.or_rr(Reg::R9, Reg::R10);
                    self.a.mov_r_imm64(Reg::R11, 0x8080_8080_8080_8080);
                    self.a.test_rr(Reg::R9, Reg::R11);
                    self.a.jcc(Cc::Ne, materialize_slow);
                    self.a.mov_r_imm32(Reg::R10, 24);
                    self.a.mov32_rr(Reg::R9, Reg::Rcx);
                    self.a.and32_ri(Reg::R9, 0x7F);
                    self.a.cmp32_ri(Reg::Rcx, 0x80);
                    self.a.cmovcc(Cc::B, Reg::R9, Reg::R10); // R9 = byte_len, R8 = data_ptr

                    self.a.bind_label(str_next_load);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a.cmp_rr(Reg::Rdx, Reg::R9); // idx >= byte_len?
                    self.a.jcc(Cc::Ae, exhausted);
                    self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rdx, 1, 0);
                    if self.ascii_sids_identity {
                        self.a.mov_r_imm64(Reg::Rax, TAG_STR + 1);
                        self.a.add_rr(Reg::Rax, Reg::Rcx);
                    } else {
                        self.a
                            .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
                        self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0);
                        self.a.mov_r_imm64(Reg::Rax, TAG_STR);
                        self.a.or_rr(Reg::Rax, Reg::Rcx);
                    }
                    self.a.add_ri(Reg::Rdx, 1);
                    self.a.mov_mr64(Reg::Rsp, it_off + 8, Reg::Rdx);
                    self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.store_reg_val(ins.dst, Reg::Rax);

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(str_next_heap);
                    self.a.cmp32_ri(Reg::Rcx, 0xFD);
                    self.a.jcc(Cc::B, materialize_slow);
                    self.a.cmp_m8_i(Reg::R8, 16, 1); // ascii_flag == 1
                    self.a.jcc(Cc::Ne, materialize_slow);
                    self.a.mov_rm32(Reg::R9, Reg::R8, 8); // byte_len
                    self.a.mov_rm64(Reg::R8, Reg::R8, 0); // data_ptr
                    self.a.jmp(str_next_load);

                    self.a.bind_label(exhausted);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.store_reg_val(ins.dst, Reg::Rax);
                    self.a.jmp(done);

                    self.a.bind_label(materialize_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off); // fast_iter_bits
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a
                        .call_abs(baseline_materialize_fast_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(ins.a, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.a.jmp(call_slow_next);

                    self.a.bind_label(slow_next);
                    self.load_reg_val(Reg::Rsi, ins.a);

                    self.a.bind_label(call_slow_next);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.call_abs(baseline_iter_next as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.check_exc(Reg::Rax);
                    self.store_reg_val(ins.dst, Reg::Rax);
                    self.a.jmp(done);
                    self.a.leave_cold();
                } else {
                    self.load_reg_val(Reg::Rsi, ins.a);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.call_abs(baseline_iter_next as *const () as usize);
                    self.reload_objs_ptr();
                    // Always write `done` (true on throw) BEFORE checking exception!
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.check_exc(Reg::Rax);
                    self.store_reg_val(ins.dst, Reg::Rax);
                }
            }
            Op::IterClose => {
                let slot = self.fast_iter_slot_for(ins.a);
                if (ins.flags & 2) == 0 && slot >= 0 {
                    let it_off = self.iters_off + (slot as i32) * 16;
                    let str_close_guard = self.a.create_label();
                    let close_clean = self.a.create_label();
                    let already_done = self.a.create_label();
                    let materialize_close = self.a.create_label();
                    let slow_close = self.a.create_label();
                    let call_slow_close = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_reg_val(Reg::Rdx, ins.b); // done_bits
                    self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, already_done);

                    self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off); // fast_iter_bits
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, slow_close);

                    self.a.mov_rr(Reg::Rcx, Reg::R8);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, str_close_guard);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                    self.a.jcc(Cc::Ne, materialize_close);
                    self.a.jmp(close_clean);

                    self.a.bind_label(str_close_guard);
                    self.emit_guard_str_iter_clean(materialize_close);

                    // Built-in %ArrayIteratorPrototype% / %IteratorPrototype% has no `.return` method!
                    self.a.bind_label(close_clean);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(materialize_close);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8); // fast_iter_bits
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a
                        .call_abs(baseline_materialize_fast_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(ins.a, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rr(Reg::Rsi, Reg::Rax);
                    self.load_reg_val(Reg::Rdx, ins.b);
                    self.a.jmp(call_slow_close);

                    self.a.bind_label(slow_close);
                    self.load_reg_val(Reg::Rsi, ins.a);
                    // RDX already holds done_bits (ins.a is guaranteed uncaptured)!

                    self.a.bind_label(call_slow_close);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                    self.a.call_abs(baseline_iter_close as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.check_exc(Reg::Rax);
                    self.a.jmp(done);

                    self.a.bind_label(already_done);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.jmp(done);
                    self.a.leave_cold();
                } else {
                    self.load_reg_val(Reg::Rsi, ins.a);
                    self.load_reg_val(Reg::Rdx, ins.b);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rcx, ins.flags as u32);
                    self.a.call_abs(baseline_iter_close as *const () as usize);
                    self.reload_objs_ptr();
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.check_exc(Reg::Rax);
                }
            }
            Op::RequireObjectCoercible => {
                let throw_lbl = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.a);
                self.a.mov_rr(Reg::Rcx, Reg::Rax);
                self.a.and_ri(Reg::Rcx, -2);
                self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
                self.a.jcc(Cc::E, throw_lbl);

                self.a.enter_cold();
                self.a.bind_label(throw_lbl);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a
                    .call_abs(jit_v06_helpers::jit_require_object_coercible as *const () as usize);
                self.reload_objs_ptr();
                self.a.jmp(self.exc_lbl);
                self.a.leave_cold();
            }
            Op::ConcatStr => {
                let count = ins.b as usize;
                let direct = self.mode == CompileMode::Normal
                    && count > 0
                    && !self.any_captured_range(ins.a, count);
                if !direct {
                    for i in 0..count {
                        self.load_reg_val(Reg::Rax, ins.a + i as u16);
                        self.a.mov_mr64(Reg::R15, (i * 8) as i32, Reg::Rax);
                    }
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                if direct {
                    self.a.lea(Reg::Rsi, Reg::R13, (ins.a as i32) * 8);
                } else {
                    self.a.mov_rr(Reg::Rsi, Reg::R15);
                }
                self.a.mov_r_imm32(Reg::Rdx, count as u32);
                self.a.call_abs(baseline_concat_str as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::CreateClass => {
                let has_super = u32::from(ins.b != 0xFFFF);
                self.load_reg_val(Reg::Rsi, ins.a);
                if has_super != 0 {
                    self.load_reg_val(Reg::Rdx, ins.b);
                } else {
                    self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
                }
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rcx, has_super);
                self.a
                    .call_abs(jit_v06_helpers::jit_create_class as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::DefineMethod => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rcx, self.chunk_idx as u32);
                self.a.mov_r_imm32(Reg::R8, ins.b as u32);
                self.a.mov_r_imm32(Reg::R9, ins.flags as u32);
                self.a
                    .call_abs(jit_v06_helpers::jit_define_method as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }
            Op::DefineComputedProp => {
                self.load_reg_val(Reg::Rsi, ins.dst);
                self.load_reg_val(Reg::Rdx, ins.a);
                self.load_reg_val(Reg::Rcx, ins.b);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::R8, ins.flags as u32);
                self.a
                    .call_abs(jit_v06_helpers::jit_define_computed_prop as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
            }

            // ---- Sync Generator ops (`CompileMode::Generator`) ----
            Op::Yield => {
                debug_assert!(self.mode == CompileMode::Generator);
                if ins.flags == 1 {
                    // Implicit initial yield at generator startup
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.a.mov_r_imm32(Reg::Rdx, u16::MAX as u32);
                } else {
                    self.load_reg_val(Reg::Rax, ins.a);
                    self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                }
                self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                self.a.jmp(self.gen_yield_lbl);
            }
            Op::YieldStar => {
                debug_assert!(self.mode == CompileMode::Generator);
                // Native `yield*` delegation via `baseline_gen_yield_star`:
                // - Compiled sync child generator returning `Done(val)` -> straight-line fallthrough!
                // - Compiled sync child generator / clean array yielding -> jumps to `gen_yield_lbl`!
                // - Custom iterator / uncompiled child -> clean zero-side-effect bailout at `pc`!
                self.load_reg_val(Reg::Rdx, ins.a); // arg3: iterable_bits (before RDI/RSI!)
                self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
                self.a.mov_rr(Reg::Rsi, Reg::R13); // arg2: parent_regs_ptr
                self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF); // arg4: status_out
                if self.plan.has_captured_locals {
                    self.a.mov_rm32(Reg::R8, Reg::Rsp, GEN_HAS_CELLS_OFF); // arg5: has_live_cells
                } else {
                    self.a.xor32_rr(Reg::R8, Reg::R8);
                }
                self.a
                    .call_abs(baseline_gen_yield_star as *const () as usize);
                self.reload_objs_ptr();

                let not_done = self.a.create_label();
                let done = self.a.create_label();
                self.a.mov_rm32(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, not_done);
                self.store_reg_val(ins.dst, Reg::Rax);
                self.a.bind_label(done);

                self.a.enter_cold();
                self.a.bind_label(not_done);
                let check_bail = self.a.create_label();
                self.a.cmp32_ri(Reg::Rcx, YS_STATUS_YIELD as i32);
                self.a.jcc(Cc::Ne, check_bail);
                self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                self.a.jmp(self.gen_yield_lbl);

                self.a.bind_label(check_bail);
                self.a.cmp32_ri(Reg::Rcx, YS_STATUS_BAILOUT as i32);
                self.a.jcc(Cc::Ne, self.exc_lbl);
                self.emit_gen_bailout_at(pc);
                self.a.leave_cold();
            }

            // ---- Async function ops (`CompileMode::Generator` with `chunk.is_async`) ----
            Op::WrapPromise => {
                debug_assert!(self.mode == CompileMode::Generator && self.chunk.is_async);
                self.load_reg_val(Reg::Rsi, ins.a);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(baseline_wrap_promise as *const () as usize);
                self.reload_objs_ptr();
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Await => {
                debug_assert!(self.mode == CompileMode::Generator && self.chunk.is_async);
                self.load_reg_val(Reg::Rsi, ins.a); // arg2: val_bits (before RDI!)
                self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1: vm
                self.a.mov_r_imm32(Reg::Rdx, pc as u32); // arg3: pc
                self.a.lea(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF); // arg4: status_out
                self.a
                    .call_abs(baseline_async_await as *const () as usize);
                self.reload_objs_ptr();

                let not_ready = self.a.create_label();
                let done = self.a.create_label();
                self.a.mov_rm32(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
                self.a.test32_rr(Reg::Rcx, Reg::Rcx);
                self.a.jcc(Cc::Ne, not_ready);
                self.store_reg_val(ins.dst, Reg::Rax);
                self.a.bind_label(done);

                self.a.enter_cold();
                self.a.bind_label(not_ready);
                self.a.cmp32_ri(Reg::Rcx, AWAIT_STATUS_SUSPEND as i32);
                self.a.jcc(Cc::Ne, self.exc_lbl);
                self.a.mov_r_imm32(Reg::Rcx, (pc + 1) as u32);
                self.a.mov_r_imm32(Reg::Rdx, ins.dst as u32);
                self.a.jmp(self.gen_await_lbl);
                self.a.leave_cold();
            }

            // Bypassed `Op::LoadArguments` when 100% fused into zero-alloc `super(...arguments)`!
            Op::LoadArguments => {
                debug_assert_eq!(self.plan.fused_arguments_reg, Some(ins.dst));
            }

            // Ineligible ops rejected by `analyze_eligibility` / `analyze_gen_eligibility`
            Op::DynamicImport | Op::LoadImportMeta => {
                unreachable!("ineligible op {:?} reached baseline emitter", ins.op);
            }
        }
    }

    /// Abruptly close any live sync `for..of` iterator regions not enclosing `target_rip`
    /// (`Some(stack_off)` when catching into `catch`/`finally`, or `None` when unwinding
    /// out of the function). Preserves `vm.pending_exception`.
    fn emit_abrupt_close_iter_regions(&mut self, target_rip_slot: Option<i32>) {
        if self.chunk.iter_close_regions.is_empty() {
            return;
        }
        let regions: Vec<_> = self
            .chunk
            .iter_close_regions
            .iter()
            .rev()
            .filter(|r| !r.is_async)
            .copied()
            .collect();
        if regions.is_empty() {
            return;
        }
        for reg in regions {
            let skip = self.a.create_label();
            // 1. Only close if `done_reg == Value::FALSE` (active inside loop body).
            self.load_reg_val(Reg::Rdx, reg.done_reg);
            self.a.mov_r_imm64(Reg::Rcx, Value::FALSE.bits());
            self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
            self.a.jcc(Cc::Ne, skip);

            // 2. If jumping to a local `catch`/`finally` inside `[start_pc, end_pc)`, keep open!
            if let Some(tgt_off) = target_rip_slot {
                let start_pc = reg.start_pc as usize;
                let end_pc = reg.end_pc as usize;
                if start_pc < self.pc_labels.len() && end_pc < self.pc_labels.len() {
                    let do_close = self.a.create_label();
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, tgt_off);
                    self.a.lea_rip_label(Reg::R8, self.pc_labels[start_pc]);
                    self.a.cmp_rr(Reg::Rcx, Reg::R8);
                    self.a.jcc(Cc::B, do_close);
                    self.a.lea_rip_label(Reg::R8, self.pc_labels[end_pc]);
                    self.a.cmp_rr(Reg::Rcx, Reg::R8);
                    self.a.jcc(Cc::B, skip);
                    self.a.bind_label(do_close);
                }
            }

            // 3. Mark done = TRUE BEFORE calling `.return()` (prevents double-closing).
            self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
            self.store_reg_val(reg.done_reg, Reg::Rcx);

            let slot = self.fast_iter_slot_for(reg.iter_reg);
            if slot >= 0 {
                let it_off = self.iters_off + (slot as i32) * 16;
                let str_guard = self.a.create_label();
                let clean_fast = self.a.create_label();
                let mat_and_close = self.a.create_label();
                let slow_obj_close = self.a.create_label();
                let call_close = self.a.create_label();

                self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off);
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, slow_obj_close);

                self.a.mov_rr(Reg::Rcx, Reg::R8);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, str_guard);

                self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a
                    .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                self.a.jcc(Cc::Ne, mat_and_close);
                self.a.jmp(clean_fast);

                self.a.bind_label(str_guard);
                self.emit_guard_str_iter_clean(mat_and_close);

                self.a.bind_label(clean_fast);
                self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                self.a.jmp(skip);

                self.a.bind_label(mat_and_close);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R8);
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                self.a
                    .call_abs(baseline_materialize_fast_iter as *const () as usize);
                self.reload_objs_ptr();
                self.store_reg_val(reg.iter_reg, Reg::Rax);
                self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.jmp(call_close);

                self.a.bind_label(slow_obj_close);
                self.load_reg_val(Reg::Rsi, reg.iter_reg);

                self.a.bind_label(call_close);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                self.a
                    .call_abs(baseline_iter_close_abrupt_preserving_exc as *const () as usize);
                self.reload_objs_ptr();
            } else {
                self.load_reg_val(Reg::Rsi, reg.iter_reg);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm64(Reg::Rdx, Value::FALSE.bits());
                self.a
                    .call_abs(baseline_iter_close_abrupt_preserving_exc as *const () as usize);
                self.reload_objs_ptr();
            }
            self.a.bind_label(skip);
        }
    }

    /// Emit shared cold stubs: stack overflow, exception dispatcher (`try/catch/finally`),
    /// return-unwind (`finally`), and epilogue.
    fn emit_tails(&mut self) {
        // Shared stack-overflow stub for direct native calls
        self.a.bind_label(self.stack_ovf_lbl);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a
            .call_abs(baseline_throw_stack_overflow as *const () as usize);
        self.reload_objs_ptr();
        self.a.jmp(self.exc_lbl);

        // Exception landing pad (`vm.rs::unwind_local` parity + per-frame pending-finally stack)
        self.a.bind_label(self.exc_lbl);
        if self.plan.has_handlers {
            self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
            self.a.jcc(Cc::E, self.exc_ret_lbl);

            // NEVER catch uncatchable sandbox terminations (timeout / fuel / OOM / cancelled)!
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_v06_helpers::jit_is_sandbox_terminated as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::Ne, self.exc_ret_lbl);

            // Pop top 32-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32),
            // [+20]=catch_pc(u32), [+24]=saved_fsp(u32), [+28]=finally_pc(u32)
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
            self.a.sub_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
            self.a.shl_ri(Reg::Rcx, 5); // idx * 32
            self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
            self.a.add_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm64(Reg::Rax, Reg::Rdx, 0); // catch_rip
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rax, Reg::Rdx, 8); // finally_rip
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 16); // err_reg
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rax);
            if self.plan.has_finally {
                // Pack `saved_fsp` (low 32) + `finally_pc` (high 32) in one 8-byte aligned load!
                self.a.mov_rm64(Reg::Rax, Reg::Rdx, 24);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT4_OFF, Reg::Rax);
            }

            // Take pending exception value and clear VM exception slot
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a
                .call_abs(jit_v06_helpers::jit_take_pending_exception as *const () as usize);
            self.reload_objs_ptr();

            let handle_finally_only = self.a.create_label();
            let jump_catch = self.a.create_label();

            // Dispatch on catch_rip != 0 vs finally-only
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
            if self.plan.has_finally {
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                self.a.jcc(Cc::E, handle_finally_only);
            }

            // Write caught value into regs[err_reg] (and mirror to upvalue cell if captured!)
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, TMP_SLOT2_OFF);
            self.a.mov_mr64_sib(Reg::R13, Reg::Rcx, 8, 0, Reg::Rax);
            if self.plan.has_captured_locals {
                let no_cell = self.a.create_label();
                self.a.lea(Reg::R8, Reg::Rsp, self.cells_off);
                self.a.mov_rm32_sib(Reg::R9, Reg::R8, Reg::Rcx, 4, 0);
                self.a.cmp32_ri(Reg::R9, -1);
                self.a.jcc(Cc::E, no_cell);
                self.a.shl_ri(Reg::R9, 4);
                self.a.mov_rm64(Reg::R8, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(Reg::R9, Reg::R8);
                self.a.mov_mr64(Reg::R9, 8, Reg::Rax);
                self.a.bind_label(no_cell);
            }

            // Restore `finally_sp` to discard any inner finally slots unwound by this `catch`,
            // while preserving ALL outer finally slots below `saved_fsp`!
            if self.plan.has_finally {
                let catch_no_finally = self.a.create_label();
                self.a.mov_rm32(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp (zero-ext u64)
                self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT3_OFF); // finally_rip
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, catch_no_finally);

                // `try/catch/finally`: reset this handler's own slot at `saved_fsp` to (EMPTY, EMPTY),
                // set `finally_sp = saved_fsp + 1`, and re-push a finally-only handler!
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 5);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                self.a.mov_rm32(Reg::Rdx, Reg::Rsp, TMP_SLOT4_OFF + 4); // finally_pc
                self.a.mov_mr32(Reg::R10, 16, Reg::Rdx);
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.add_ri(Reg::R9, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R9);

                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.mov_rr(Reg::R9, Reg::Rcx);
                self.a.shl_ri(Reg::R9, 5);
                self.a.lea(Reg::R10, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_mi64_sext(Reg::R10, 0, 0); // catch_rip = 0 (finally-only)
                self.a.mov_mr64(Reg::R10, 8, Reg::R8); // finally_rip
                self.a.mov_mi32(Reg::R10, 16, 0); // err_reg = 0
                self.a.mov_mi32(Reg::R10, 20, -1); // catch_pc = u32::MAX
                self.a.mov_mr32(Reg::R10, 24, Reg::R11); // saved_fsp
                self.a.mov_mr32(Reg::R10, 28, Reg::Rdx); // finally_pc
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.jmp(jump_catch);

                self.a.bind_label(catch_no_finally);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
            }

            self.a.bind_label(jump_catch);
            self.emit_abrupt_close_iter_regions(Some(TMP_SLOT_OFF));
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT_OFF);
            self.a.jmp_r(Reg::Rdx);

            if self.plan.has_finally {
                // Finally-only handler: stash `(exc_val, EMPTY, finally_pc)` at `finally_stack[saved_fsp]`
                // and set `finally_sp = saved_fsp + 1` (never clobbers outer finally slots `< saved_fsp`!)
                self.a.bind_label(handle_finally_only);
                self.a.mov_rm32(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 5);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_mr64(Reg::R10, 0, Reg::Rax); // pending_err = exc_val
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 8, Reg::Rcx); // pending_ret = EMPTY
                self.a.mov_rm32(Reg::Rcx, Reg::Rsp, TMP_SLOT4_OFF + 4); // finally_pc
                self.a.mov_mr32(Reg::R10, 16, Reg::Rcx);
                self.a.add_ri(Reg::R11, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
                self.emit_abrupt_close_iter_regions(Some(TMP_SLOT3_OFF));
                self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT3_OFF);
                self.a.jmp_r(Reg::Rdx);
            }
        } else {
            self.a.jmp(self.exc_ret_lbl);
        }

        // Return unwind loop (`vm.rs::unwind_return` parity for `EndFinally`)
        self.a.bind_label(self.return_unwind_lbl);
        if self.plan.has_finally && self.plan.has_handlers {
            let ret_loop = self.a.create_label();
            self.a.bind_label(ret_loop);
            self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
            self.a.jcc(Cc::E, self.epilogue_lbl);
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
            self.a.sub_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
            self.a.shl_ri(Reg::Rcx, 5);
            self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
            self.a.add_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rdx, 8); // finally_rip
            self.a.test_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::E, ret_loop);
            self.a.mov_rm32(Reg::R11, Reg::Rdx, 24); // saved_fsp
            self.a.mov_rr(Reg::R9, Reg::R11);
            self.a.shl_ri(Reg::R9, 5);
            self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
            self.a.add_rr(Reg::R10, Reg::R9);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.mov_mr64(Reg::R10, 0, Reg::Rcx); // pending_err = EMPTY
            self.a.mov_mr64(Reg::R10, 8, Reg::Rax); // pending_ret = ret_val
            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, 28); // finally_pc
            self.a.mov_mr32(Reg::R10, 16, Reg::Rcx);
            self.a.add_ri(Reg::R11, 1);
            self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
            self.a.jmp_r(Reg::R8);
        } else {
            self.a.jmp(self.epilogue_lbl);
        }

        // Uncaught exception return
        self.a.bind_label(self.exc_ret_lbl);
        self.emit_abrupt_close_iter_regions(None);
        if self.mode == CompileMode::Generator {
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a.mov_mi32(Reg::R8, 0, GEN_STATUS_EXCEPTION as i32);
        }
        self.a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
        if self.mode == CompileMode::Generator {
            self.a.jmp(self.epilogue_lbl);

            // Generator normal return (`RAX` = return value bits)
            self.a.bind_label(self.gen_return_lbl);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a.mov_mi32(Reg::R8, 0, GEN_STATUS_RETURN as i32);
            self.a.jmp(self.epilogue_lbl);

            // Generator yield (`RAX` = yielded value bits, `ECX` = next_pc, `DX` = dst_reg)
            self.a.bind_label(self.gen_yield_lbl);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_PC_OFF);
            self.a.mov_mr32(Reg::R8, 0, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_DST_OFF);
            self.a.mov_mr16(Reg::R8, 0, Reg::Rdx);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a.mov_mi32(Reg::R8, 0, GEN_STATUS_YIELD as i32);
            if !self.plan.fast_iter_regs.is_empty() {
                let iter_regs = self.plan.fast_iter_regs.clone();
                for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                    let skip_it = self.a.create_label();
                    let it_off = self.iters_off + (slot_idx as i32) * 16;
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                    self.a.test_rr(Reg::Rsi, Reg::Rsi);
                    self.a.jcc(Cc::E, skip_it);
                    self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a
                        .call_abs(baseline_materialize_fast_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(iter_reg, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
                    self.a.bind_label(skip_it);
                }
            }
            if self.plan.has_captured_locals {
                let do_flush = self.a.create_label();
                if !self.gen_has_yield_star {
                    self.a.cmp_m64_i(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
                    self.a.jcc(Cc::E, self.epilogue_lbl);
                }
                self.a.bind_label(do_flush);
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R13);
                if self.gen_has_yield_star {
                    let pass_cells = self.a.create_label();
                    let call_flush = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
                    self.a.jcc(Cc::Ne, pass_cells);
                    self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                    self.a.jmp(call_flush);
                    self.a.bind_label(pass_cells);
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                    self.a.bind_label(call_flush);
                    self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                    // bit 0 = force_not_simple, bit 1 = sync_gen (routes jit_active_gen_gid == u32::MAX to LAZY_PENDING_UPVALUES!)
                    let flush_flags = 1u32 | if self.chunk.is_async { 0 } else { 2 };
                    self.a.mov_r_imm32(Reg::R8, flush_flags);
                } else {
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                    self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                    let flush_flags = if self.chunk.is_async { 0 } else { 2 };
                    if flush_flags == 0 {
                        self.a.xor32_rr(Reg::R8, Reg::R8);
                    } else {
                        self.a.mov_r_imm32(Reg::R8, flush_flags);
                    }
                }
                self.a
                    .call_abs(baseline_gen_flush_cells as *const () as usize);
                self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT_OFF);
            }
            self.a.jmp(self.epilogue_lbl);

            // Async function `Op::Await` suspension (`RAX` = awaited Promise bits, `ECX` = next_pc, `DX` = dst_reg)
            self.a.bind_label(self.gen_await_lbl);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_PC_OFF);
            self.a.mov_mr32(Reg::R8, 0, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_DST_OFF);
            self.a.mov_mr16(Reg::R8, 0, Reg::Rdx);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a.mov_mi32(Reg::R8, 0, GEN_STATUS_AWAIT as i32);
            if !self.plan.fast_iter_regs.is_empty() || self.plan.has_captured_locals {
                self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rax);
                if !self.plan.fast_iter_regs.is_empty() {
                    let iter_regs = self.plan.fast_iter_regs.clone();
                    for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                        let skip_it = self.a.create_label();
                        let it_off = self.iters_off + (slot_idx as i32) * 16;
                        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                        self.a.test_rr(Reg::Rsi, Reg::Rsi);
                        self.a.jcc(Cc::E, skip_it);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                        self.a
                            .call_abs(baseline_materialize_fast_iter as *const () as usize);
                        self.reload_objs_ptr();
                        self.store_reg_val(iter_reg, Reg::Rax);
                        self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                        self.a.bind_label(skip_it);
                    }
                }
                if self.plan.has_captured_locals {
                    let skip_await_flush = self.a.create_label();
                    self.a.cmp_m64_i(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
                    self.a.jcc(Cc::E, skip_await_flush);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R13);
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                    self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                    self.a.xor32_rr(Reg::R8, Reg::R8);
                    self.a
                        .call_abs(baseline_gen_flush_cells as *const () as usize);
                    self.a.bind_label(skip_await_flush);
                }
                self.a.mov_rm64(Reg::Rax, Reg::Rsp, TMP_SLOT2_OFF);
            }
            self.a.jmp(self.epilogue_lbl);

            // Generator / Async bailout to interpreter (`ECX` = bail_pc)
            self.a.bind_label(self.gen_bailout_lbl);
            // Bind any PCs absorbed into `IntSwitch`/`StrSwitch` jump tables here (`ECX == resume_pc`)
            // so `gen_jmptbl_lbl` stays 100% populated with zero extra code bytes.
            for (sp, &skipped) in self.fast_plan.skip_pc.iter().enumerate() {
                if skipped {
                    let lbl = self.pc_labels[sp];
                    self.a.bind_label(lbl);
                }
            }
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_PC_OFF);
            self.a.mov_mr32(Reg::R8, 0, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_DST_OFF);
            self.a.mov_r_imm32(Reg::Rax, u16::MAX as u32);
            self.a.mov_mr16(Reg::R8, 0, Reg::Rax);
            self.a.mov_rm64(Reg::R8, Reg::Rsp, GEN_OUT_STATUS_OFF);
            self.a.mov_mi32(Reg::R8, 0, GEN_STATUS_BAILOUT as i32);
            if !self.plan.fast_iter_regs.is_empty() {
                let iter_regs = self.plan.fast_iter_regs.clone();
                for (slot_idx, iter_reg) in iter_regs.into_iter().enumerate() {
                    let skip_it = self.a.create_label();
                    let it_off = self.iters_off + (slot_idx as i32) * 16;
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off);
                    self.a.test_rr(Reg::Rsi, Reg::Rsi);
                    self.a.jcc(Cc::E, skip_it);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8);
                    self.a
                        .call_abs(baseline_materialize_fast_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(iter_reg, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.bind_label(skip_it);
                }
            }
            if self.plan.has_captured_locals {
                let skip_bail_flush = self.a.create_label();
                self.a.cmp_m64_i(Reg::Rsp, GEN_HAS_CELLS_OFF, 0);
                self.a.jcc(Cc::E, skip_bail_flush);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_rr(Reg::Rsi, Reg::R13);
                self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                if self.chunk.is_async {
                    self.a.xor32_rr(Reg::R8, Reg::R8);
                } else {
                    self.a.mov_r_imm32(Reg::R8, 2);
                }
                self.a
                    .call_abs(baseline_gen_flush_cells as *const () as usize);
                self.a.bind_label(skip_bail_flush);
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
        } else {
            self.a.jmp(self.epilogue_lbl);
            // Shared cold stub for call-site multi-frame GC unwind (`ECX = next_pc`, `EDX = call_dst`)
            self.a.bind_label(self.gc_call_unwind_lbl);
            self.a.mov_rr(Reg::R8, Reg::Rdx);
            self.a.mov_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rr(Reg::Rcx, Reg::R8);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.chunk.max_regs as u32);
            self.a
                .call_abs(jit_gc_unwind_call_prepare as *const () as usize);
            self.emit_gc_spill_and_exit();
        }

        // Shared epilogue
        self.a.bind_label(self.epilogue_lbl);
        self.a.add_ri(Reg::Rsp, self.frame_bytes);
        self.a.pop(Reg::R15);
        self.a.pop(Reg::R14);
        self.a.pop(Reg::R13);
        self.a.pop(Reg::R12);
        self.a.pop(Reg::Rbx);
        self.a.ret();

        // Embedded O(1) `resume_pc` jump table (`code.len()` × exact 5-byte `0xE9 rel32` entries)
        if self.mode == CompileMode::Generator {
            self.a.bind_label(self.gen_jmptbl_lbl);
            for i in 0..self.pc_labels.len() {
                let lbl = self.pc_labels[i];
                self.a.jmp(lbl);
            }
        }
    }
}

#[inline(always)]
fn invert_cc(cc: Cc) -> Cc {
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

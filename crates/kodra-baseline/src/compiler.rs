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
    GEN_STATUS_EXCEPTION, GEN_STATUS_RETURN, GEN_STATUS_YIELD,
};
use crate::helpers::{
    baseline_add_slow, baseline_async_await, baseline_bit_op, baseline_call_ic_resolve_native,
    baseline_concat_str, baseline_construct_fill_ic, baseline_create_closure_arrow_no_uv,
    baseline_create_closure_with_cells, baseline_define_global_hoist, baseline_define_prop,
    baseline_eq_checked, baseline_gen_call_yield_star, baseline_gen_flush_cells,
    baseline_gen_load_cells, baseline_gen_yield_star, baseline_get_prop_fill_ic,
    baseline_get_str_elem_fill_ic, baseline_get_super_prop, baseline_gt_checked,
    baseline_gte_checked, baseline_iter_close, baseline_iter_init, baseline_iter_next,
    baseline_load_str_const_cached, baseline_load_super_ctor, baseline_load_super_proto,
    baseline_lt_checked, baseline_lte_checked,
    baseline_record_call_feedback, baseline_resolve_obj_lit_shape, baseline_set_global,
    baseline_set_prop_fill_ic, baseline_set_str_elem_fill_ic, baseline_super_call_direct,
    baseline_super_call_spread, baseline_throw_const_assign, baseline_throw_derived_return_type,
    baseline_throw_stack_overflow, baseline_throw_super_twice, baseline_throw_tdz,
    baseline_throw_this_uninit, baseline_to_number, baseline_wrap_promise, register_gen_entry,
    CallIcCell, ObjLitIcCell, PropIcCell, SetPropIcCell, SetStrElemIcCell, StrConstCell,
    StrElemIcCell, AWAIT_STATUS_SUSPEND, CALL_IC_FLAG_JS_SAFE_THIS,
    CALL_IC_FLAG_JS_SLOPPY_OBJ_THIS, CALL_IC_FLAG_NATIVE, FUSED_YS_BAILOUT_AT_YS,
    FUSED_YS_FALLBACK, FUSED_YS_YIELD, GET_PROP_KIND_FLAGS_MASK, SET_PROP_KIND_FLAGS_MASK,
    YS_STATUS_BAILOUT, YS_STATUS_YIELD,
};
use crate::x64::{Assembler, Cc, Label, Reg};
use kodra_ast::atoms;
use kodra_bytecode::{Chunk, Constant, Op};
use kodra_diag::JitTier;
use kodra_vm::heap::{ArrayHeader, ClosureHeader, Heap, JsObject, JsStr, ObjKind, UpvalueState};
use kodra_vm::jit_fastpaths::{
    jit_gc_safepoint_prepare, jit_instanceof_fill_ic, jit_materialize_array_iter,
    jit_new_array_fast, jit_object_spread_fast, JIT_GC_SAFEPOINT_BITS,
};
use kodra_vm::jit_v06_helpers;
use kodra_vm::{
    jit_helpers, ConstructIcCell, InstanceofIcCell, JitCompileOutcome, JitFn, PropStubEntry, Value,
    Vm, FLAG_FROZEN, FLAG_HAS_OWN_META, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT,
    PROP_STUB_MISSING, TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR, VM_ARRAY_ITER_CLEAN_EPOCH_OFF,
    VM_ASCII_CHAR_SIDS_PTR_OFF, VM_DIRTY_CARDS_PTR_OFF, VM_NURSERY_CUR_OFF, VM_NURSERY_END_OFF,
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
const FIXED_SPILL_BYTES: usize = 80;
// Dedicated spill slots for `CompileMode::Generator` output pointers (zero aliasing with Normal mode!)
const GEN_OUT_PC_OFF: i32 = 80;
const GEN_OUT_DST_OFF: i32 = 88;
const GEN_OUT_STATUS_OFF: i32 = 96;
const GEN_HAS_CELLS_OFF: i32 = 104;
const GEN_FIXED_SPILL_BYTES: usize = 112;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompileMode {
    Normal,
    Generator,
}

/// Pinned runtime inline-cache cell pools owned by `BaselineJit`.
/// Hot IC families (`PropIcCell`, `SetPropIcCell`, `CallIcCell`) are allocated as 1 contiguous
/// `Box<[Cell]>` arena per chunk to eliminate per-site heap allocations and pack a function's ICs
/// densely into contiguous L1d cache lines.
pub(crate) struct CompileIcStores<'a> {
    pub prop_ics: &'a mut Vec<Box<[PropIcCell]>>,
    pub set_ics: &'a mut Vec<Box<[SetPropIcCell]>>,
    pub str_const_cells: &'a mut Vec<Box<StrConstCell>>,
    pub str_elem_ics: &'a mut Vec<Box<StrElemIcCell>>,
    pub set_str_elem_ics: &'a mut Vec<Box<SetStrElemIcCell>>,
    pub obj_lit_ics: &'a mut Vec<Box<ObjLitIcCell>>,
    pub instanceof_ics: &'a mut Vec<Box<InstanceofIcCell>>,
    pub construct_ics: &'a mut Vec<Box<ConstructIcCell>>,
    pub call_ics: &'a mut Vec<Box<[CallIcCell]>>,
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
                            || (ins.b as usize) >= chunk.prop_ics.len()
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
                let target = ins.get_u32() as usize;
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
        off = handlers_off + MAX_HANDLERS * 24;
    }
    let finally_stack_off = align_up(off, 16);
    if plan.has_finally {
        off = finally_stack_off + MAX_HANDLERS * 16;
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

    let mut n_prop = 0usize;
    let mut n_set = 0usize;
    let mut n_call = 0usize;
    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => n_prop += 1,
            Op::SetProp => n_set += 1,
            Op::Call | Op::CallThis => n_call += 1,
            Op::ConstructSpread if ins.flags == 1 => n_call += 1,
            _ => {}
        }
    }
    let mut prop_arena = vec![PropIcCell::EMPTY; n_prop].into_boxed_slice();
    let mut set_arena = vec![SetPropIcCell::EMPTY; n_set].into_boxed_slice();
    let mut call_arena = vec![CallIcCell::EMPTY; n_call].into_boxed_slice();

    let est_code_cap = 256 + chunk.code.len() * 48;
    let mut c = Emitter {
        a: Assembler::with_capacity(est_code_cap),
        mode: CompileMode::Normal,
        gen_has_yield_star: false,
        fused_call_ys: Vec::new(),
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
        frame_bytes: frame_bytes as i32,
        max_direct_depth,
        epilogue_lbl: Label_placeholder(),
        return_unwind_lbl: Label_placeholder(),
        exc_lbl: Label_placeholder(),
        exc_ret_lbl: Label_placeholder(),
        stack_ovf_lbl: Label_placeholder(),
        gen_return_lbl: Label_placeholder(),
        gen_yield_lbl: Label_placeholder(),
        gen_await_lbl: Label_placeholder(),
        gen_bailout_lbl: Label_placeholder(),
        gen_jmptbl_lbl: Label_placeholder(),
        pc_labels: Vec::with_capacity(chunk.code.len()),
        prop_arena_ptr: prop_arena.as_mut_ptr(),
        prop_arena_idx: 0,
        prop_arena_len: n_prop,
        set_arena_ptr: set_arena.as_mut_ptr(),
        set_arena_idx: 0,
        set_arena_len: n_set,
        call_arena_ptr: call_arena.as_mut_ptr(),
        call_arena_idx: 0,
        call_arena_len: n_call,
        str_const_cells: ics.str_const_cells,
        str_elem_ics: ics.str_elem_ics,
        set_str_elem_ics: ics.set_str_elem_ics,
        obj_lit_ics: ics.obj_lit_ics,
        instanceof_ics: ics.instanceof_ics,
        construct_ics: ics.construct_ics,
        vm,
    };
    c.epilogue_lbl = c.a.create_label();
    c.return_unwind_lbl = c.a.create_label();
    c.exc_lbl = c.a.create_label();
    c.exc_ret_lbl = c.a.create_label();
    c.stack_ovf_lbl = c.a.create_label();
    for _ in 0..chunk.code.len() {
        let l = c.a.create_label();
        c.pc_labels.push(l);
    }

    c.emit_prologue();
    c.emit_body();
    c.emit_tails();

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
    let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
    JitCompileOutcome::Compiled {
        func,
        tier: JitTier::Baseline,
    }
}

/// Conservative sound forward liveness check: returns `true` ONLY if `reg` is guaranteed
/// never to be read along ANY reachable path starting from `start_pc` before overwrite/return.
fn is_reg_dead_from_gen(chunk: &Chunk, start_pc: usize, reg: u16) -> bool {
    let code = &chunk.code;
    let n = code.len();
    if start_pc >= n {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(16);
    stack.push(start_pc);
    let mut steps = 0usize;
    while let Some(p) = stack.pop() {
        if p >= n {
            continue;
        }
        if visited[p] {
            continue;
        }
        visited[p] = true;
        steps += 1;
        if steps > 128 {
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
    let chunk = &vm.program.chunks[chunk_idx];
    // Generator frames operate directly in-place on `GeneratorData.saved_regs` (`R13 = regs_ptr`),
    // so the native stack frame holds fixed spill slots, optional destructuring handlers,
    // scratch args buffer, and (iff captured locals exist) `cells_off`!
    let mut off = GEN_FIXED_SPILL_BYTES;
    let handlers_off = align_up(off, 16);
    if gplan.native_handlers {
        off = handlers_off + MAX_HANDLERS * 24;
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
    let frame_bytes = align_up(off, 16);
    let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

    // Detect fusible `Call`/`CallThis` + `Op::YieldStar` pairs (`yield* this.sub(...)`).
    let code_len = chunk.code.len();
    let mut fused_call_ys = Vec::new();
    if gplan.has_yield_star && code_len >= 3 {
        let mut is_jump_target = vec![false; code_len];
        for ins in &chunk.code {
            match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    let t = ins.get_u32() as usize;
                    if t < code_len {
                        is_jump_target[t] = true;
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
                        is_jump_target[t] = true;
                    }
                }
                Op::PushHandler => {
                    if ins.a != 0xFFFF && (ins.a as usize) < code_len {
                        is_jump_target[ins.a as usize] = true;
                    }
                    if ins.b != 0xFFFF && (ins.b as usize) < code_len {
                        is_jump_target[ins.b as usize] = true;
                    }
                }
                _ => {}
            }
        }
        fused_call_ys.resize(code_len, false);
        for pc in 0..(code_len - 2) {
            let ins = chunk.code[pc];
            if !matches!(ins.op, Op::Call | Op::CallThis) || is_jump_target[pc + 1] {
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
            if ins.dst == nxt.dst || is_reg_dead_from_gen(chunk, pc + 2, ins.dst) {
                fused_call_ys[pc] = true;
            }
        }
    }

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
    for ins in &chunk.code {
        match ins.op {
            Op::GetProp => n_prop += 1,
            Op::SetProp => n_set += 1,
            Op::Call | Op::CallThis => n_call += 1,
            _ => {}
        }
    }
    let mut prop_arena = vec![PropIcCell::EMPTY; n_prop].into_boxed_slice();
    let mut set_arena = vec![SetPropIcCell::EMPTY; n_set].into_boxed_slice();
    let mut call_arena = vec![CallIcCell::EMPTY; n_call].into_boxed_slice();

    let est_code_cap = 256 + chunk.code.len() * 54;
    let mut c = Emitter {
        a: Assembler::with_capacity(est_code_cap),
        mode: CompileMode::Generator,
        gen_has_yield_star: gplan.has_yield_star,
        fused_call_ys,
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
        frame_bytes: frame_bytes as i32,
        max_direct_depth,
        epilogue_lbl: Label_placeholder(),
        return_unwind_lbl: Label_placeholder(),
        exc_lbl: Label_placeholder(),
        exc_ret_lbl: Label_placeholder(),
        stack_ovf_lbl: Label_placeholder(),
        gen_return_lbl: Label_placeholder(),
        gen_yield_lbl: Label_placeholder(),
        gen_await_lbl: Label_placeholder(),
        gen_bailout_lbl: Label_placeholder(),
        gen_jmptbl_lbl: Label_placeholder(),
        pc_labels: Vec::with_capacity(chunk.code.len()),
        prop_arena_ptr: prop_arena.as_mut_ptr(),
        prop_arena_idx: 0,
        prop_arena_len: n_prop,
        set_arena_ptr: set_arena.as_mut_ptr(),
        set_arena_idx: 0,
        set_arena_len: n_set,
        call_arena_ptr: call_arena.as_mut_ptr(),
        call_arena_idx: 0,
        call_arena_len: n_call,
        str_const_cells: ics.str_const_cells,
        str_elem_ics: ics.str_elem_ics,
        set_str_elem_ics: ics.set_str_elem_ics,
        obj_lit_ics: ics.obj_lit_ics,
        instanceof_ics: ics.instanceof_ics,
        construct_ics: ics.construct_ics,
        vm,
    };
    c.epilogue_lbl = c.a.create_label();
    c.return_unwind_lbl = c.a.create_label();
    c.exc_lbl = c.a.create_label();
    c.exc_ret_lbl = c.a.create_label();
    c.stack_ovf_lbl = c.a.create_label();
    c.gen_return_lbl = c.a.create_label();
    c.gen_yield_lbl = c.a.create_label();
    c.gen_await_lbl = c.a.create_label();
    c.gen_bailout_lbl = c.a.create_label();
    c.gen_jmptbl_lbl = c.a.create_label();
    for _ in 0..chunk.code.len() {
        let l = c.a.create_label();
        c.pc_labels.push(l);
    }

    c.emit_gen_prologue();
    c.emit_body();
    c.emit_tails();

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
    let func: BaselineGenFn = unsafe { std::mem::transmute::<*const u8, BaselineGenFn>(entry_ptr) };
    let num_regs = gplan.frame_regs as u16;
    if !is_async_fn {
        ics.obj_lit_ics
            .push(register_gen_entry(vm, chunk_idx, func, num_regs));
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
    mode: CompileMode,
    gen_has_yield_star: bool,
    fused_call_ys: Vec<bool>,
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
    frame_bytes: i32,
    max_direct_depth: usize,
    epilogue_lbl: Label,
    return_unwind_lbl: Label,
    exc_lbl: Label,
    exc_ret_lbl: Label,
    stack_ovf_lbl: Label,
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
    str_const_cells: &'a mut Vec<Box<StrConstCell>>,
    str_elem_ics: &'a mut Vec<Box<StrElemIcCell>>,
    set_str_elem_ics: &'a mut Vec<Box<SetStrElemIcCell>>,
    obj_lit_ics: &'a mut Vec<Box<ObjLitIcCell>>,
    instanceof_ics: &'a mut Vec<Box<InstanceofIcCell>>,
    construct_ics: &'a mut Vec<Box<ConstructIcCell>>,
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

        self.reload_objs_ptr();

        // Zero-extend resume_pc (u32 in ECX), bounds check, and O(1) jump-table dispatch!
        self.a.mov32_rr(Reg::Rcx, Reg::Rcx);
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
            // Only bail out for GC when `vm.jit_depth <= 1` (so unwinding reaches `jit_depth == 0`
            // where `maybe_collect_garbage_safe()` can actually collect!). When `jit_depth > 1`, an
            // outer JIT caller blocks GC anyway, so bailing out only traps the generator in `Interp`.
            self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
            self.a.jcc(Cc::A, no_gc);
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

        // 3. Transient GC safepoint exit (cold stub out-of-line!)
        if !self.plan.has_captured_locals
            && !self.chunk.has_rest_param
            && !self.chunk.is_derived_ctor
            && !self.plan.needs_entry_args
        {
            let do_gc = self.a.create_label();
            let no_gc = self.a.create_label();
            self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
            self.a.jcc(Cc::Ne, do_gc);
            self.a.bind_label(no_gc);

            self.a.enter_cold();
            self.a.bind_label(do_gc);
            if self.plan.has_handlers {
                self.a.cmp_m64_i(Reg::Rsp, HANDLER_SP_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
            }
            if self.plan.has_finally {
                self.a.cmp_m64_i(Reg::Rsp, FINALLY_SP_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
            }
            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
            self.a.mov_r_imm32(Reg::Rsi, self.chunk.max_regs as u32);
            self.a.mov_r_imm32(Reg::Rdx, target_pc as u32);
            self.a
                .call_abs(jit_gc_safepoint_prepare as *const () as usize);
            self.a.test_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, no_gc);
            // Materialize any active zero-alloc stack iterators BEFORE spilling regs to interpreter!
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
                        .call_abs(jit_materialize_array_iter as *const () as usize);
                    self.reload_objs_ptr();
                    self.store_reg_val(iter_reg, Reg::Rax);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.bind_label(skip_it);
                }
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
            self.a.leave_cold();
        }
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
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::E, truthy_lbl); // Objects are always truthy
        self.a.cmp32_ri(Reg::Rcx, TAG_INT_HI);
        self.a.jcc(Cc::E, check_nz); // Int: truthy iff != 0
        self.a.cmp32_ri(Reg::Rcx, TAG_PRIM_HI);
        self.a.jcc(Cc::E, check_prim); // Prim: truthy iff Value::TRUE (payload == 3)
        self.a.cmp32_ri(Reg::Rcx, TAG_STR_HI);
        self.a.jcc(Cc::E, check_nz); // Str: sid 0 is canonical "", all others non-empty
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
        let use_direct_regs_args = self.mode == CompileMode::Normal
            && argc_u > 0
            && !self.any_captured_range(first_arg, argc_u);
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

        if is_method {
            self.load_reg_val(Reg::Rsi, b);
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rsi);
        } else {
            self.a.mov_r_imm64(Reg::Rsi, Value::UNDEFINED.bits());
        }
        self.load_reg_val(Reg::Rax, fn_reg);
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);

        debug_assert!(self.call_arena_idx < self.call_arena_len);
        let cell_ptr = unsafe { self.call_arena_ptr.add(self.call_arena_idx) } as usize;
        self.call_arena_idx += 1;

        let has_native = (is_method && argc <= 2) || (!is_method && argc == 1);
        let need_flag_check = is_method || has_native;

        let try_way1 = self.a.create_label();
        let ic_miss = self.a.create_label();
        let js_dispatch = self.a.create_label();
        let js_dispatch_have_fn = self.a.create_label();
        let slow_call = self.a.create_label();
        let after_call = self.a.create_label();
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

        // Guard: vm.heap.total_gc_runs == cell.gc_gen (prevents stale OID / uv_ptr across GC!)
        self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
        self.a.jcc(Cc::Ne, ic_miss);

        // Way 0 (MRU): straight-line fallthrough into `js_dispatch` with ZERO taken jumps!
        self.a.cmp_rm64(Reg::Rax, Reg::R8, 8); // cell.callee0
        self.a.jcc(Cc::Ne, try_way1);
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
        self.a.jcc(Cc::E, slow_call);

        // Entry point when `ic_miss` already loaded & verified non-null `R10 = fn_ptr`!
        self.a.bind_label(js_dispatch_have_fn);

        // Sandbox interrupt word == 0 (if armed, route via slow_call -> poll_budget_tick_cold)
        self.a
            .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
        self.a.cmp_m32_i(Reg::Rcx, 0, 0);
        self.a.jcc(Cc::Ne, slow_call);

        // Depth < min(max_direct_depth, effective_max_call_depth)
        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
        self.a
            .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
        self.a.jcc(Cc::Ae, self.stack_ovf_lbl);
        self.a.cmp_ri(Reg::Rcx, self.max_direct_depth as i32);
        self.a.jcc(Cc::Ae, self.stack_ovf_lbl);

        // Save & update jit_closure_obj, jit_closure_uv_ptr (always preserved for outer callers!),
        // jit_depth, and current_new_target (clear to UNDEFINED when caller could have been `new`-ed!).
        let clear_nt = !self.chunk.is_arrow
            && !self.chunk.is_method
            && !self.chunk.is_generator
            && !self.chunk.is_async;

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
        let record_fb = self.a.create_label();
        let do_js_call = self.a.create_label();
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

        self.a.bind_label(after_call);
        self.reload_objs_ptr();
        self.check_exc(Reg::Rax);
        self.store_reg_val(dst, Reg::Rax);

        // ---- Cold section: feedback, Way 1, native built-ins, inline IC miss, slow_call ----
        self.a.enter_cold();

        self.a.bind_label(record_fb);
        self.a.add_m8_i(Reg::R8, 56, 1);
        self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::R10); // preserve fn_ptr
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm32(Reg::Rsi, self.chunk_idx as u32);
        self.a.mov_r_imm32(Reg::Rdx, pc as u32);
        self.a.mov32_rr(Reg::Rcx, Reg::R9); // callee_chunk
        if is_method {
            self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT2_OFF);
        } else {
            self.a.mov_r_imm64(Reg::R8, Value::UNDEFINED.bits());
        }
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
        if let Some(spec_lbl) = check_special_flag {
            self.a.bind_label(spec_lbl);
            let sloppy_lbl = if is_method && has_native {
                let l = self.a.create_label();
                self.a.jcc(Cc::Ns, l); // SF preserved from `test edx, edx`!
                Some(l)
            } else {
                None
            };

            if let Some(nat_lbl) = native_dispatch {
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
                self.a.jmp(slow_call);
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
                self.a.jmp(slow_call);
            }
        }

        // 100% INLINE x86-64 IC miss & fill for JS closures (ZERO C-ABI call on megamorphic sites!)
        let try_native_miss = if has_native {
            Some(self.a.create_label())
        } else {
            None
        };
        self.a.bind_label(ic_miss);
        // Guard 1: callee has TAG_OBJ (`RAX`=callee_bits, `RSI`=this_bits, `R8`=cell_ptr)
        self.a.mov_rr(Reg::Rcx, Reg::Rax);
        self.a.shr_ri(Reg::Rcx, 48);
        self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
        self.a.jcc(Cc::Ne, slow_call);

        // Guard 2: objects[oid].kind == ObjKind::Closure (else check direct native built-ins!)
        self.a.mov32_rr(Reg::R10, Reg::Rax); // oid (u64)
        self.a.shl_ri(Reg::R10, 6);
        self.a.add_rr(Reg::R10, Reg::R12); // &objects[oid]
        self.a.cmp_m8_i(Reg::R10, 4, ObjKind::Closure as u8);
        self.a.jcc(Cc::Ne, try_native_miss.unwrap_or(slow_call));

        // Load ClosureHeader: c_chunk (R9) & uv_ptr (R11)
        self.a.mov_rm32(Reg::Rcx, Reg::R10, 8); // cid = obj.extra
        self.a
            .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
        self.a.shl_ri(Reg::Rcx, 4);
        self.a.add_rr(Reg::R10, Reg::Rcx); // &closure_headers[cid]
        self.a.mov_rm32(Reg::R9, Reg::R10, 0); // c_chunk
        self.a.mov_rm64(Reg::R11, Reg::R10, 8); // uv_ptr

        // Guard 3: c_chunk < vm.jit_entries_len
        self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
        self.a.jcc(Cc::Ae, slow_call);

        // Guard 4: dispatch flags (not class ctor / async / gen; strict/arrow, safe-sloppy, or obj recv)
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
            self.a.setcc_zext(Cc::E, Reg::Rdx); // 0 = safe_this, 1 = sloppy_obj_this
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

        // Guard 5: fn_ptr = vm.jit_entries_ptr[c_chunk] != null (kept in R10 for `js_dispatch_have_fn`!)
        self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
        self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
        self.a.test_rr(Reg::R10, Reg::R10);
        self.a.jcc(Cc::E, slow_call);

        // Inline 2-way MRU fill into `CallIcCell` (`R8`=cell_ptr, `RAX`=callee, `R9`=chunk, `R11`=uv_ptr, `RDX`=flag)
        // Fast megamorphic bypass: once latched (`cell.mega != 0`, `cell.gc_gen == u64::MAX`),
        // calls bypass Way 0/Way 1 via 1 predicted branch and skip ALL GC-gen & cell writes!
        let reset_cell = self.a.create_label();
        let latch_mega = self.a.create_label();
        let write_way0 = self.a.create_label();
        let skip_late_fb = self.a.create_label();

        self.a.cmp_m8_i(Reg::R8, 57, 0); // cell.mega
        self.a.jcc(Cc::Ne, js_dispatch_have_fn);

        self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
        self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0); // cell.gc_gen
        self.a.jcc(Cc::Ne, reset_cell);

        // Same gc_gen: latch megamorphic permanently after 6 misses (mono=1, bi=2, poly feedback<5)!
        self.a.cmp_m32_i(Reg::R8, 60, 6);
        self.a.jcc(Cc::Ae, latch_mega);
        self.a.add_m8_i(Reg::R8, 60, 1);

        // Late polymorphic callee feedback: if a brand-new callee arrives after `fb_count == 4`
        // (and `miss_count < 5`), nudge `fb_count` 4 -> 3 so `js_dispatch_have_fn` samples it!
        self.a.cmp_m32_i(Reg::R8, 60, 5);
        self.a.jcc(Cc::Ae, skip_late_fb);
        self.a.cmp_m8_i(Reg::R8, 56, 4);
        self.a.jcc(Cc::Ne, skip_late_fb);
        self.a.add_m8_i(Reg::R8, 56, 0xFF); // 4u8.wrapping_add(255) == 3u8
        self.a.bind_label(skip_late_fb);

        // Shift Way 0 -> Way 1 (64-bit packed chunk+flags move!)
        self.a.mov_rm64(Reg::Rcx, Reg::R8, 8);
        self.a.mov_mr64(Reg::R8, 32, Reg::Rcx);
        self.a.mov_rm64(Reg::Rcx, Reg::R8, 16);
        self.a.mov_mr64(Reg::R8, 40, Reg::Rcx);
        self.a.mov_rm64(Reg::Rcx, Reg::R8, 24);
        self.a.mov_mr64(Reg::R8, 48, Reg::Rcx);
        self.a.jmp(write_way0);

        self.a.bind_label(latch_mega);
        self.a.mov_mi64_sext(Reg::R8, 0, -1); // cell.gc_gen = u64::MAX -> bypass Way 0 & Way 1!
        self.a.add_m8_i(Reg::R8, 57, 1); // cell.mega: 0 -> 1
        self.a.jmp(js_dispatch_have_fn);

        self.a.bind_label(reset_cell);
        self.a.mov_mr64(Reg::R8, 0, Reg::Rcx); // cell.gc_gen = cur_gc
        self.a.mov_mi32(Reg::R8, 60, 1); // cell.miss_count = 1
        self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
        self.a.mov_mr64(Reg::R8, 32, Reg::Rcx); // cell.callee1 = EMPTY

        self.a.bind_label(write_way0);
        self.a.mov_mr64(Reg::R8, 8, Reg::Rax); // cell.callee0 = callee_bits
        self.a.mov_mr64(Reg::R8, 16, Reg::R11); // cell.target0 = uv_ptr
        self.a.mov_mr32(Reg::R8, 24, Reg::R9); // cell.chunk0 = c_chunk
        if is_method {
            self.a.mov_mr32(Reg::R8, 28, Reg::Rdx); // cell.flags0 = 0 or 1
        } else {
            self.a
                .mov_mi32(Reg::R8, 28, CALL_IC_FLAG_JS_SAFE_THIS as i32);
        }
        self.a.jmp(js_dispatch_have_fn);

        // Cold one-shot resolver for direct native built-ins (populated into Way 0 -> branchless hit!)
        if let Some(try_nat_lbl) = try_native_miss {
            self.a.bind_label(try_nat_lbl);
            self.a.mov_rr(Reg::Rdi, Reg::Rbx); // arg1 = vm
            self.a.mov_rr(Reg::Rsi, Reg::R8); // arg2 = cell_ptr
            self.a.mov_rr(Reg::Rdx, Reg::Rax); // arg3 = callee_bits
            let packed_meta = ((u32::from(is_method)) << 8) | (argc as u32);
            self.a.mov_r_imm32(Reg::Rcx, packed_meta); // arg4 = packed_meta
            self.a
                .call_abs(baseline_call_ic_resolve_native as *const () as usize);
            self.a.test32_rr(Reg::Rax, Reg::Rax);
            self.a.jcc(Cc::E, slow_call);

            // Way 0 populated with uniform native fastpath! Load `R11`=helper_fn, `RSI`=this
            self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
            if is_method {
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT2_OFF);
            }
            self.a.mov_rm64(Reg::R11, Reg::R8, 16);
            self.a.jmp(native_dispatch.unwrap());
        }

        // Slow fallback: jit_call_at (records CallSiteFeedback & compiles cold callees!)
        self.a.bind_label(slow_call);
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_rm64(Reg::Rsi, Reg::Rsp, TMP_SLOT_OFF);
        if is_method {
            self.a.mov_rm64(Reg::Rdx, Reg::Rsp, TMP_SLOT2_OFF);
        } else {
            self.a.mov_r_imm64(Reg::Rdx, Value::UNDEFINED.bits());
        }
        if args_disp == 0 {
            self.a.mov_rr(Reg::Rcx, args_base);
        } else {
            self.a.lea(Reg::Rcx, args_base, args_disp);
        }
        self.a.mov_r_imm32(Reg::R8, argc as u32);
        self.a.mov_r_imm64(Reg::R9, self.site_val(pc));
        self.a
            .call_abs(jit_helpers::jit_call_at as *const () as usize);
        self.a.jmp(after_call);

        self.a.leave_cold();
    }

    /// Emit fused `Call`/`CallThis` + `Op::YieldStar` prefix in `CompileMode::Generator`.
    /// On `FUSED_YS_DONE`, stores result in `ys_ins.dst` and jumps directly to `pc_labels[pc + 2]`
    /// (zero heap `GeneratorData` / `JsObject` / `saved_regs` allocation!). On `FUSED_YS_FALLBACK`,
    /// falls through cleanly into the regular `emit_call(pc)` + `Op::YieldStar(pc + 1)`.
    fn emit_fused_call_yield_star_prefix(
        &mut self,
        pc: usize,
        call_ins: kodra_bytecode::Instr,
        ys_ins: kodra_bytecode::Instr,
    ) {
        let is_method = call_ins.op == Op::CallThis;
        let argc = call_ins.flags as usize;
        let first_arg = if is_method {
            call_ins.b + 1
        } else {
            call_ins.b
        };
        let direct_args = argc > 0 && !self.any_captured_range(first_arg, argc);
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
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
        } else {
            self.a.mov_mi64_sext(Reg::Rsp, TMP_SLOT_OFF, argc as i32);
        }

        // Load callee -> RDX, this -> RCX BEFORE setting RDI/RSI (in case captured load uses R10/R11)
        self.load_reg_val(Reg::Rdx, call_ins.a);
        if is_method {
            self.load_reg_val(Reg::Rcx, call_ins.b);
        } else {
            self.a.mov_r_imm64(Reg::Rcx, Value::UNDEFINED.bits());
        }
        self.a.mov_rr(Reg::Rdi, Reg::Rbx); // vm
        self.a.mov_rr(Reg::Rsi, Reg::R13); // parent_regs_ptr
        if direct_args {
            self.a.lea(Reg::R8, Reg::R13, (first_arg as i32) * 8); // zero-copy args_ptr!
        } else {
            self.a.mov_rr(Reg::R8, Reg::R15); // scratch args_ptr
        }
        self.a.lea(Reg::R9, Reg::Rsp, TMP_SLOT_OFF); // status_and_argc
        self.a
            .call_abs(baseline_gen_call_yield_star as *const () as usize);
        self.reload_objs_ptr();

        let not_done = self.a.create_label();
        let fallback_call = self.a.create_label();

        // Fast path fallthrough: status == FUSED_YS_DONE (0)
        self.a.mov_rm32(Reg::Rcx, Reg::Rsp, TMP_SLOT_OFF);
        self.a.test32_rr(Reg::Rcx, Reg::Rcx);
        self.a.jcc(Cc::Ne, not_done);
        self.store_reg_val(ys_ins.dst, Reg::Rax);
        let skip_ys_lbl = self.pc_labels[pc + 2];
        self.a.jmp(skip_ys_lbl);

        self.a.enter_cold();
        self.a.bind_label(not_done);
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
        while pc < code_len {
            let lbl = self.pc_labels[pc];
            self.a.bind_label(lbl);
            if self.mode == CompileMode::Normal {
                if let Some(Some(kind)) = self.plan.fused_super_at.get(pc).copied() {
                    let span = self.emit_fused_super_call(pc, kind);
                    for k in 1..span {
                        let slbl = self.pc_labels[pc + k];
                        self.a.bind_label(slbl);
                    }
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
                    Constant::Str(_) => {
                        let mut cell = Box::new(StrConstCell::EMPTY);
                        let cell_ptr = (&mut *cell as *mut StrConstCell) as usize;
                        self.str_const_cells.push(cell);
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
                self.a
                    .call_abs(jit_v06_helpers::jit_in as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Instanceof => {
                let mut cell = Box::new(InstanceofIcCell::EMPTY);
                let cell_ptr = (&mut *cell as *mut InstanceofIcCell) as usize;
                self.instanceof_ics.push(cell);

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
                let taken = self.a.create_label();
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                self.emit_truthy_branch(fall, taken);
                self.a.bind_label(taken);
                self.emit_jump_to(pc, target);
                self.a.bind_label(fall);
            }
            Op::JumpIfTrue => {
                let target = ins.get_u32() as usize;
                let taken = self.a.create_label();
                let fall = self.a.create_label();
                self.load_reg_val(Reg::Rax, ins.dst);
                self.emit_truthy_branch(taken, fall);
                self.a.bind_label(taken);
                self.emit_jump_to(pc, target);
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
                        .obj_sites
                        .get(site_idx)
                        .is_some_and(|s| s.keys.len() == count);
                if site_inline_ok {
                    // Pre-populate cell if the shape is already resolved & verified at compile time
                    let pre_shape = self
                        .chunk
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
                    let mut cell = Box::new(ObjLitIcCell::new(pre_shape));
                    let cell_ptr = (&mut *cell as *mut ObjLitIcCell) as usize;
                    self.obj_lit_ics.push(cell);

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

                let atom = self.chunk.prop_ics[ins.b as usize].atom;
                let is_special_prop = matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE);

                let try1 = self.a.create_label();
                let try2 = self.a.create_label();
                let try3 = self.a.create_label();
                let stub_probe = self.a.create_label();
                let stub_hit = self.a.create_label();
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
                let proto_ov = self.a.create_label();
                let neg_hit = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_reg_val(Reg::Rsi, ins.a); // RSI stays intact for slow path!
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);

                self.a.mov32_rr(Reg::Rdx, Reg::Rsi); // oid
                self.a.shl_ri(Reg::Rdx, 6);
                self.a.add_rr(Reg::Rdx, Reg::R12); // obj_addr
                if is_special_prop {
                    // Keep Array.length, TypedArray.length, Closure.{length,name}, Map/Set.size on dynamic handler!
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Plain as u8);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    // Allow Plain..=DataView (0..=15) including FLAG_HAS_OWN_META; reject Proxy (16) & ModuleNamespace (20).
                    self.a.cmp_m8_i(Reg::Rdx, 4, ObjKind::Proxy as u8);
                    self.a.jcc(Cc::Ae, slow);
                }

                self.a.mov_rm32(Reg::R9, Reg::Rdx, 0); // obj.shape (zero-extended u64)
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);

                // Hot Way 0 (MRU): straight-line fallthrough into `done` with ZERO taken jumps!
                self.a.cmp_rm32(Reg::R9, Reg::R8, 0);
                self.a.jcc(Cc::Ne, try1);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 16);
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, proto_hits[0]);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 1, 0);

                self.a.bind_label(done);
                self.store_reg_val(ins.dst, Reg::Rax);

                // ---- Cold section: Ways 1..3, PropStubCache, proto/negative, overflow, slow ----
                self.a.enter_cold();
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

                // Global 4096-entry 2-way-compatible megamorphic PropStubCache probe (`RDX` = obj_addr, `R9` = shape_id)
                // Gate on `cell.shapes[3] != u32::MAX` so cold/mono/poly sites ALWAYS call `slow` first
                // to warm BOTH `PropIcCell` (Way 0..3) AND `chunk.prop_ics[ic_idx]` for Tier-2/Tier-3!
                self.a.bind_label(stub_probe);
                self.a.cmp_m32_i(Reg::R8, 12, -1);
                self.a.jcc(Cc::E, slow);
                self.a.imul32_rri(Reg::Rax, Reg::R9, PROP_STUB_HASH_MULT);
                self.a.xor32_ri(Reg::Rax, atom.0 as i32);
                if PROP_STUB_SHIFTED_2WAY {
                    self.a
                        .and32_ri(Reg::Rax, (PROP_STUB_CACHE_MASK >> 1) as i32);
                    self.a.shl_ri(Reg::Rax, 5); // ((h & 0x7FF) << 1) * 16
                    self.a
                        .mov_rm64(Reg::R8, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
                    self.a.add_rr(Reg::R8, Reg::Rax); // &cache[way0]
                    self.a.mov_r_imm64(Reg::Rcx, (atom.0 as u64) << 32);
                    self.a.or_rr(Reg::Rcx, Reg::R9); // (atom.0 << 32) | shape_id
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::E, stub_hit);
                    self.a.add_ri(Reg::R8, 16); // &cache[way1]
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, slow);
                } else {
                    self.a.and32_ri(Reg::Rax, PROP_STUB_CACHE_MASK as i32);
                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
                    self.a.mov_rr(Reg::R8, Reg::Rax);
                    self.a.shl_ri(Reg::R8, 4); // idx * 16
                    self.a.add_rr(Reg::R8, Reg::R10); // &cache[idx] (Way 0)
                    self.a.mov_r_imm64(Reg::Rcx, (atom.0 as u64) << 32);
                    self.a.or_rr(Reg::Rcx, Reg::R9); // (atom.0 << 32) | shape_id
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::E, stub_hit);
                    // Probe partner way `idx ^ 1` (hits Way 1 on 2-way caches, 100% sound on 1-way!)
                    self.a.xor32_ri(Reg::Rax, 1);
                    self.a.shl_ri(Reg::Rax, 4);
                    self.a.lea_sib(Reg::R8, Reg::R10, Reg::Rax, 1, 0);
                    self.a.cmp_rm64(Reg::Rcx, Reg::R8, 0);
                    self.a.jcc(Cc::Ne, slow);
                }

                self.a.bind_label(stub_hit);
                self.a.mov_rm32(Reg::Rcx, Reg::R8, 8); // enc (slot index)
                self.a.mov_rm32(Reg::Rax, Reg::R8, 12); // proto_oid
                self.a.cmp32_ri(Reg::Rax, -1); // u32::MAX => own property
                self.a.jcc(Cc::E, stub_own);

                // Prototype or negative stub hit: guard vm.prop_stub_epoch == vm.proto_epoch
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R10, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
                self.a.jcc(Cc::E, neg_hit);
                self.a.shl_ri(Reg::Rax, 6);
                self.a.add_rr(Reg::Rax, Reg::R12);
                self.a.mov_rr(Reg::Rdx, Reg::Rax); // target_obj_ptr = proto_addr

                self.a.bind_label(stub_own);
                self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                self.a.jcc(Cc::Ae, stub_ov);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 16);
                self.a.jmp(done);

                self.a.bind_label(stub_ov);
                self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12); // target_obj.overflow
                self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::R8);
                self.a.cmp_rm64(Reg::Rcx, Reg::Rax, 8); // ov_idx < ov.len?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 0);
                self.a.jmp(done);

                for (w, &plbl) in proto_hits.iter().enumerate() {
                    self.a.bind_label(plbl);
                    self.a.jcc(Cc::S, ov_hit); // SF preserved from fused `test ecx, 0xC000_0000`!
                    self.a.mov_rm32(Reg::Rax, Reg::R8, (32 + w * 4) as i32); // proto_oids[w]
                    if w != 3 {
                        self.a.jmp(check_proto_epoch);
                    }
                }

                // Shared prototype / negative-lookup epoch check (`RAX` = proto_oid, `ECX` = 0x4000_0000 | slot)
                self.a.bind_label(check_proto_epoch);
                self.a.mov_rm64(Reg::R9, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                self.a.cmp_rm64(Reg::R9, Reg::R8, 48); // cell.epoch
                self.a.jcc(Cc::Ne, slow);
                self.a.cmp32_ri(Reg::Rax, PROP_STUB_MISSING as i32);
                self.a.jcc(Cc::E, neg_hit);
                self.a.shl_ri(Reg::Rax, 6);
                self.a.add_rr(Reg::Rax, Reg::R12); // proto_addr
                self.a.and32_ri(Reg::Rcx, 0x3FFF_FFFF);
                self.a.cmp32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                self.a.jcc(Cc::Ae, proto_ov);
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 8, 16);
                self.a.jmp(done);

                // Shared verified negative-lookup hit ("property absent -> undefined")
                self.a.bind_label(neg_hit);
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(done);

                self.a.bind_label(proto_ov);
                self.a.sub32_ri(Reg::Rcx, INLINE_SLOTS as i32);
                self.a.mov_rm32(Reg::Rdx, Reg::Rax, 12); // proto.overflow
                self.a.cmp32_ri(Reg::Rdx, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::Rdx, 4);
                self.a
                    .mov_rm64(Reg::Rax, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::Rdx, Reg::Rax);
                self.a.cmp_rm64(Reg::Rcx, Reg::Rdx, 8); // ov_idx < ov.len?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::Rdx, Reg::Rdx, 0); // ov.ptr
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rdx, Reg::Rcx, 8, 0);
                self.a.jmp(done);

                // Shared own overflow slot load (`RDX` = obj_addr, `ECX` = 0x8000_0000 | byte_off)
                self.a.bind_label(ov_hit);
                self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 12); // obj.overflow
                self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::Rdx, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::Rdx);
                self.a.mov_rm64(Reg::Rdx, Reg::Rax, 8); // ov.len (elements)
                self.a.shl_ri(Reg::Rdx, 3); // ov.len * 8 (bytes)
                self.a.cmp_rr(Reg::Rcx, Reg::Rdx); // byte_off < len_bytes?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                self.a.mov_rm64_sib(Reg::Rax, Reg::Rax, Reg::Rcx, 1, 0);
                self.a.jmp(done);

                // Slow miss: fill 4-way runtime IC
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI already holds obj!
                self.a.mov_r_imm32(Reg::Rdx, ins.b as u32);
                self.a.mov_r_imm64(Reg::Rcx, self.site_val(pc));
                self.a.mov_r_imm64(Reg::R8, cell_ptr as u64);
                self.a
                    .call_abs(baseline_get_prop_fill_ic as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.a.jmp(done);

                self.a.leave_cold();
            }
            Op::SetProp => {
                debug_assert!(self.set_arena_idx < self.set_arena_len);
                let cell_ptr = unsafe { self.set_arena_ptr.add(self.set_arena_idx) } as usize;
                self.set_arena_idx += 1;

                let try1 = self.a.create_label();
                let ov_store = self.a.create_label();
                let trans0 = self.a.create_label();
                let trans1 = self.a.create_label();
                let do_trans = self.a.create_label();
                let dirty_and_done = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_reg_val(Reg::Rsi, ins.dst); // obj (kept intact for slow & write barrier)
                self.load_reg_val(Reg::Rdx, ins.a); // val (kept intact for slow)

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
                self.a.test32_ri(Reg::Rcx, 0xC000_0000u32 as i32);
                self.a.jcc(Cc::Ne, trans0);
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);

                self.a.bind_label(dirty_and_done);
                self.emit_write_barrier(Reg::Rsi, Reg::R8, Reg::Rcx, Reg::Rax);
                self.a.bind_label(done);

                // ---- Cold section: Way 1, transitions, overflow, slow ----
                self.a.enter_cold();
                self.a.bind_label(trans0);
                self.a.jcc(Cc::S, ov_store); // SF preserved from `test ecx, 0xC000_0000`!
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

                self.a.bind_label(ov_store);
                self.a.and32_ri(Reg::Rcx, 0x7FFF_FFFF);
                self.a.mov_rm32(Reg::Rax, Reg::Rax, 12); // obj.overflow
                self.a.cmp32_ri(Reg::Rax, -1); // NO_OVERFLOW guard
                self.a.jcc(Cc::E, slow);
                self.a.shl_ri(Reg::Rax, 4);
                self.a
                    .mov_rm64(Reg::R8, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(Reg::Rax, Reg::R8);
                self.a.mov_rm64(Reg::R8, Reg::Rax, 8); // ov.len (elements)
                self.a.shl_ri(Reg::R8, 3); // ov.len * 8 (bytes)
                self.a.cmp_rr(Reg::Rcx, Reg::R8); // byte_off < len_bytes?
                self.a.jcc(Cc::Ae, slow);
                self.a.mov_rm64(Reg::Rax, Reg::Rax, 0); // ov.ptr
                self.a.mov_mr64_sib(Reg::Rax, Reg::Rcx, 1, 0, Reg::Rdx);
                self.a.jmp(dirty_and_done);

                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                // RSI = obj, RDX = val already!
                self.a.mov_r_imm32(Reg::Rcx, ins.b as u32);
                self.a.mov_r_imm64(Reg::R8, self.site_val(pc));
                self.a.mov_r_imm64(Reg::R9, cell_ptr as u64);
                self.a
                    .call_abs(baseline_set_prop_fill_ic as *const () as usize);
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
                let mut str_cell = Box::new(StrElemIcCell::EMPTY);
                let str_cell_ptr = (&mut *str_cell as *mut StrElemIcCell) as usize;
                self.str_elem_ics.push(str_cell);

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

                self.a.movzx_rm8(Reg::Rcx, Reg::R8, 23); // tag byte
                self.a.cmp32_ri(Reg::Rcx, 0xFD); // 0xFE slice or 0xFF heap
                self.a.jcc(Cc::Ae, str_recv_heap);
                self.a.cmp32_ri(Reg::Rcx, 0x97);
                self.a.jcc(Cc::A, slow);

                // Inline 0..=24B: check pure ASCII across all content bytes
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

                // Inline ASCII len: tag < 0x80 => 24, else tag & 0x7F; data_ptr = R8
                self.a.mov_r_imm32(Reg::R10, 24);
                self.a.mov32_rr(Reg::R9, Reg::Rcx);
                self.a.and32_ri(Reg::R9, 0x7F);
                self.a.cmp32_ri(Reg::Rcx, 0x80);
                self.a.cmovcc(Cc::B, Reg::R9, Reg::R10);
                self.a.jmp(str_recv_load);

                // Heap (0xFF) or Slice (0xFE): shared layout (ptr @ 0, len @ 8, ascii_flag @ 16)
                self.a.bind_label(str_recv_heap);
                self.a.cmp_m8_i(Reg::R8, 16, 1); // ascii_flag == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(Reg::R9, Reg::R8, 8); // byte_len
                self.a.mov_rm64(Reg::R8, Reg::R8, 0); // data_ptr

                self.a.bind_label(str_recv_load);
                self.a.mov32_rr(Reg::Rcx, Reg::Rdx); // idx (non-negative u64)
                self.a.cmp_rr(Reg::Rcx, Reg::R9); // idx < byte_len?
                self.a.jcc(Cc::Ae, str_recv_oob);
                self.a.movzx_rm8_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 1, 0); // ascii byte 0..=127
                self.a
                    .mov_rm64(Reg::R8, Reg::Rbx, VM_ASCII_CHAR_SIDS_PTR_OFF as i32);
                self.a.mov_rm32_sib(Reg::Rcx, Reg::R8, Reg::Rcx, 4, 0); // ascii_char_sids[b]
                self.a.mov_r_imm64(Reg::Rax, TAG_STR);
                self.a.or_rr(Reg::Rax, Reg::Rcx);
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

                // ---- Cold section: overflow own slot, str_miss, slow C-ABI fallback ----
                self.a.enter_cold();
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
                let mut set_str_cell = Box::new(SetStrElemIcCell::EMPTY);
                let set_str_cell_ptr = (&mut *set_str_cell as *mut SetStrElemIcCell) as usize;
                self.set_str_elem_ics.push(set_str_cell);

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
                let target_idx = ins.get_u32();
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
                self.a
                    .call_abs(jit_v06_helpers::jit_call_spread as *const () as usize);
                self.reload_objs_ptr();
                self.check_exc(Reg::Rax);
                self.store_reg_val(ins.dst, Reg::Rax);
            }
            Op::Construct => {
                let mut cell = Box::new(ConstructIcCell::EMPTY);
                let cell_ptr = (&mut *cell as *mut ConstructIcCell) as usize;
                self.construct_ics.push(cell);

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
                // 24-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32), [+20]=saved_fsp(u32)
                self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0); // idx * 3
                self.a.shl_ri(Reg::Rcx, 3); // idx * 24
                self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::Rdx, Reg::Rcx);
                if ins.a != 0xFFFF {
                    let catch_lbl = self.pc_labels[ins.a as usize];
                    self.a.lea_rip_label(Reg::Rax, catch_lbl);
                    self.a.mov_mr64(Reg::Rdx, 0, Reg::Rax);
                } else {
                    self.a.mov_mi64_sext(Reg::Rdx, 0, 0);
                }
                if ins.b != 0xFFFF {
                    let finally_lbl = self.pc_labels[ins.b as usize];
                    self.a.lea_rip_label(Reg::Rax, finally_lbl);
                    self.a.mov_mr64(Reg::Rdx, 8, Reg::Rax);
                } else {
                    self.a.mov_mi64_sext(Reg::Rdx, 8, 0);
                }
                self.a.mov_mi32(Reg::Rdx, 16, err_reg as i32);
                if self.plan.has_finally {
                    self.a.mov_rm64(Reg::R8, Reg::Rsp, FINALLY_SP_OFF);
                    self.a.mov_mr32(Reg::Rdx, 20, Reg::R8);
                    if ins.b != 0xFFFF {
                        let skip_f = self.a.create_label();
                        self.a.cmp_ri(Reg::R8, MAX_HANDLERS as i32);
                        self.a.jcc(Cc::Ae, skip_f);
                        self.a.mov_rr(Reg::R9, Reg::R8);
                        self.a.shl_ri(Reg::R9, 4); // fsp * 16
                        self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                        self.a.add_rr(Reg::R10, Reg::R9);
                        self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                        self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                        self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                        self.a.add_ri(Reg::R8, 1);
                        self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R8);
                        self.a.bind_label(skip_f);
                    }
                } else {
                    self.a.mov_mi32(Reg::Rdx, 20, 0);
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
                    self.a.shl_ri(Reg::Rdx, 4); // idx * 16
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
                    let slow_init = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_reg_val(Reg::Rsi, ins.a); // iterable (intact for slow_init!)

                    self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                    self.a.shr_ri(Reg::Rcx, 48);
                    self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                    self.a.jcc(Cc::Ne, slow_init);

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

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(slow_init);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    // RSI already holds iterable_bits!
                    self.a.call_abs(baseline_iter_init as *const () as usize);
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
                    let exhausted = self.a.create_label();
                    let materialize_slow = self.a.create_label();
                    let slow_next = self.a.create_label();
                    let call_slow_next = self.a.create_label();
                    let done = self.a.create_label();

                    self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off); // fast_arr_bits
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, slow_next);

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

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(exhausted);
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);
                    self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                    self.store_reg_val(ins.dst, Reg::Rax);
                    self.a.jmp(done);

                    self.a.bind_label(materialize_slow);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rm64(Reg::Rsi, Reg::Rsp, it_off); // fast_arr_bits
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a
                        .call_abs(jit_materialize_array_iter as *const () as usize);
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
                    let already_done = self.a.create_label();
                    let materialize_close = self.a.create_label();
                    let slow_close = self.a.create_label();
                    let call_slow_close = self.a.create_label();
                    let done = self.a.create_label();

                    self.load_reg_val(Reg::Rdx, ins.b); // done_bits
                    self.a.mov_r_imm64(Reg::Rcx, Value::TRUE.bits());
                    self.a.cmp_rr(Reg::Rdx, Reg::Rcx);
                    self.a.jcc(Cc::E, already_done);

                    self.a.mov_rm64(Reg::R8, Reg::Rsp, it_off); // fast_arr_bits
                    self.a.test_rr(Reg::R8, Reg::R8);
                    self.a.jcc(Cc::E, slow_close);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_ARRAY_ITER_CLEAN_EPOCH_OFF as i32);
                    self.a.jcc(Cc::Ne, materialize_close);

                    // Built-in %ArrayIteratorPrototype% has no `.return` method!
                    self.a.mov_mi64_sext(Reg::Rsp, it_off, 0);
                    self.a.mov_r_imm64(Reg::Rdx, Value::TRUE.bits());
                    self.store_reg_val(ins.b, Reg::Rdx);

                    self.a.bind_label(done);

                    self.a.enter_cold();
                    self.a.bind_label(materialize_close);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_rr(Reg::Rsi, Reg::R8); // fast_arr_bits
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, it_off + 8); // fast_idx
                    self.a
                        .call_abs(jit_materialize_array_iter as *const () as usize);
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

            // Pop top 24-byte handler entry: [+0]=catch_rip, [+8]=finally_rip, [+16]=err_reg(u32), [+20]=saved_fsp(u32)
            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
            self.a.sub_ri(Reg::Rcx, 1);
            self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
            self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0); // idx * 3
            self.a.shl_ri(Reg::Rcx, 3); // idx * 24
            self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
            self.a.add_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm64(Reg::Rax, Reg::Rdx, 0); // catch_rip
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT_OFF, Reg::Rax);
            self.a.mov_rm64(Reg::Rax, Reg::Rdx, 8); // finally_rip
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT3_OFF, Reg::Rax);
            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 16); // err_reg
            self.a.mov_mr64(Reg::Rsp, TMP_SLOT2_OFF, Reg::Rax);
            if self.plan.has_finally {
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, 20); // saved_fsp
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
                self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp
                self.a.mov_rm64(Reg::R8, Reg::Rsp, TMP_SLOT3_OFF); // finally_rip
                self.a.test_rr(Reg::R8, Reg::R8);
                self.a.jcc(Cc::E, catch_no_finally);

                // `try/catch/finally`: reset this handler's own slot at `saved_fsp` to (EMPTY, EMPTY),
                // set `finally_sp = saved_fsp + 1`, and re-push a finally-only handler!
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 4);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_r_imm64(Reg::Rax, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 0, Reg::Rax);
                self.a.mov_mr64(Reg::R10, 8, Reg::Rax);
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.add_ri(Reg::R9, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R9);

                self.a.mov_rm64(Reg::Rcx, Reg::Rsp, HANDLER_SP_OFF);
                self.a.lea_sib(Reg::R9, Reg::Rcx, Reg::Rcx, 2, 0);
                self.a.shl_ri(Reg::R9, 3);
                self.a.lea(Reg::R10, Reg::Rsp, self.handlers_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_mi64_sext(Reg::R10, 0, 0); // catch_rip = 0 (finally-only)
                self.a.mov_mr64(Reg::R10, 8, Reg::R8); // finally_rip
                self.a.mov_mi32(Reg::R10, 16, 0); // err_reg = 0
                self.a.mov_mr32(Reg::R10, 20, Reg::R11); // saved_fsp
                self.a.add_ri(Reg::Rcx, 1);
                self.a.mov_mr64(Reg::Rsp, HANDLER_SP_OFF, Reg::Rcx);
                self.a.jmp(jump_catch);

                self.a.bind_label(catch_no_finally);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
            }

            self.a.bind_label(jump_catch);
            self.a.jmp_r(Reg::Rdx);

            if self.plan.has_finally {
                // Finally-only handler: stash `(exc_val, EMPTY)` at `finally_stack[saved_fsp]`
                // and set `finally_sp = saved_fsp + 1` (never clobbers outer finally slots `< saved_fsp`!)
                self.a.bind_label(handle_finally_only);
                self.a.mov_rm64(Reg::R11, Reg::Rsp, TMP_SLOT4_OFF); // saved_fsp
                self.a.mov_rr(Reg::R9, Reg::R11);
                self.a.shl_ri(Reg::R9, 4);
                self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
                self.a.add_rr(Reg::R10, Reg::R9);
                self.a.mov_mr64(Reg::R10, 0, Reg::Rax); // pending_err = exc_val
                self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                self.a.mov_mr64(Reg::R10, 8, Reg::Rcx); // pending_ret = EMPTY
                self.a.add_ri(Reg::R11, 1);
                self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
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
            self.a.lea_sib(Reg::Rcx, Reg::Rcx, Reg::Rcx, 2, 0);
            self.a.shl_ri(Reg::Rcx, 3);
            self.a.lea(Reg::Rdx, Reg::Rsp, self.handlers_off);
            self.a.add_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm64(Reg::R8, Reg::Rdx, 8); // finally_rip
            self.a.test_rr(Reg::R8, Reg::R8);
            self.a.jcc(Cc::E, ret_loop);
            self.a.mov_rm32(Reg::R11, Reg::Rdx, 20); // saved_fsp
            self.a.mov_rr(Reg::R9, Reg::R11);
            self.a.shl_ri(Reg::R9, 4);
            self.a.lea(Reg::R10, Reg::Rsp, self.finally_stack_off);
            self.a.add_rr(Reg::R10, Reg::R9);
            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
            self.a.mov_mr64(Reg::R10, 0, Reg::Rcx); // pending_err = EMPTY
            self.a.mov_mr64(Reg::R10, 8, Reg::Rax); // pending_ret = ret_val
            self.a.add_ri(Reg::R11, 1);
            self.a.mov_mr64(Reg::Rsp, FINALLY_SP_OFF, Reg::R11);
            self.a.jmp_r(Reg::R8);
        } else {
            self.a.jmp(self.epilogue_lbl);
        }

        // Uncaught exception return
        self.a.bind_label(self.exc_ret_lbl);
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
                    self.a.mov_r_imm32(Reg::R8, 1); // force_not_simple so future bailouts go via resume_generator_core
                } else {
                    self.a.lea(Reg::Rdx, Reg::Rsp, self.cells_off);
                    self.a.mov_r_imm32(Reg::Rcx, self.plan.frame_regs as u32);
                    self.a.xor32_rr(Reg::R8, Reg::R8);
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
                            .call_abs(jit_materialize_array_iter as *const () as usize);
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
                        .call_abs(jit_materialize_array_iter as *const () as usize);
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
                self.a.xor32_rr(Reg::R8, Reg::R8);
                self.a
                    .call_abs(baseline_gen_flush_cells as *const () as usize);
                self.a.bind_label(skip_bail_flush);
            }
            self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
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

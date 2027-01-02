//! Direct x86-64 Machine Code Emitter for `kodra-turbo` (100% Zero-Cranelift over `kodra-x64`).
//!
//! Emits System V AMD64 `JitFn` (`(vm: *mut Vm, this_bits: u64, args_ptr: *const u64, argc: u32) -> u64`)
//! directly from an optimized [`TurboFunc`] + [`RegAllocResult`], with:
//! - Full hot/cold code section splitting (`Assembler::enter_cold` / `leave_cold`).
//! - 11 GPRs + 14 XMMs live in hardware across hot loops (zero stack spills in inner loops!).
//! - 1-instruction direct slot loads (`mov dst, [obj_ptr + off]`) and SSE2 math (`addsd`/`mulsd`).
//! - Deduplicated cold speculative deopt stubs calling `jit_v06_helpers::jit_deopt_resume`.

use crate::effects::is_known_coercible_prim;
use crate::ir::{
    BlockId, DeoptId, DeoptMatVal, FloatCc, InstId, IntCc, Op, Repr, TurboFunc, TypeofTag, ValueId,
    ValueRange, VirtualDeoptKind,
};
use crate::regalloc::{
    resolve_parallel_moves, LiveRegMask, Loc, RegAllocResult, SeqMove, SCRATCH_GPR0, SCRATCH_GPR1,
    SCRATCH_XMM0, SCRATCH_XMM1,
};
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, JsObject, ObjKind, EMPTY_ARRAY_HEADER_ID,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, NO_OVERFLOW, STR_INTERN_MAX_LEN,
};
use kodra_vm::{
    jit_fastpaths, jit_helpers, jit_v06_helpers, CanonicalShapeRecipe, InstanceofIcCell, JitFn,
    TerminationReason, Value, Vm, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE, FLAG_HAS_OWN_META,
    FLAG_IS_PROTO, INLINE_SLOTS, JIT_BAILOUT_BITS, JIT_ENTRY_FLAG_ASYNC_OR_GEN,
    JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL, JIT_ENTRY_FLAG_STRICT_OR_ARROW,
    JIT_EXCEPTION_BITS, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT, PROP_STUB_MISSING, TAG_BIGINT,
    TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR, TAG_SYM, VM_ARRAY_SHAPE_ID_OFF, VM_DIRTY_CARDS_PTR_OFF,
    VM_NURSERY_CUR_OFF, VM_NURSERY_END_OFF, VM_TURBO_IC_BASES_PTR_OFF,
};
use kodra_x64::exec_mem::ExecMem;
use kodra_x64::x64::{Assembler, Cc, Label, Reg, Xmm, ROUNDSD_CEIL, ROUNDSD_FLOOR, ROUNDSD_TRUNC};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::{Arc, OnceLock};

// Compile-time verified VM & Heap struct offsets (zero hardcoded guesses!).
const VM_OBJECTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, objects_ptr) as i32;
const VM_GLOBAL_SLOTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, global_slots_ptr) as i32;
const VM_GLOBAL_SLOTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, global_slots_len) as i32;
const VM_ARRAY_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, array_headers_ptr) as i32;
const VM_OVERFLOW_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, overflow_headers_ptr) as i32;
const VM_PROTO_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;
const VM_CKPT_BASE_PROTO_EPOCH_OFF: i32 =
    std::mem::offset_of!(Vm, ckpt_base_proto_epoch) as i32;
const VM_IC_VALID_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, ic_valid_epoch) as i32;
const VM_PROP_STUB_CACHE_PTR_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_cache_ptr) as i32;
const VM_OBJECTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, objects_len) as i32;
const VM_PROP_STUB_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_epoch) as i32;
const VM_TYPEOF_STR_BITS_OFF: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
const VM_JIT_ENTRIES_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_ptr) as i32;
const VM_JIT_ENTRIES_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_len) as i32;
const VM_JIT_ENTRY_FLAGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entry_flags_ptr) as i32;
const _: () = assert!(ObjKind::Closure as u8 == 2);
const _: () = assert!(ObjKind::NativeFn as u8 == 3);
const _: () = assert!(ObjKind::BoundFn as u8 == 4);
const VM_TOTAL_GC_RUNS_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, total_gc_runs)) as i32;
const VM_JIT_CLOSURE_OBJ_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_obj) as i32;
const VM_CLOSURE_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
const VM_JIT_CLOSURE_UV_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
const VM_STRINGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
const _: () = assert!(std::mem::size_of::<kodra_vm::heap::JsStr>() == 24);
const _: () = assert!(Value::UNDEFINED.bits() == TAG_PRIM && Value::NULL.bits() == (TAG_PRIM | 1));
const VM_UPVALUES_PTR_OFF: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
const VM_JIT_DEPTH_OFF: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
const VM_EFFECTIVE_MAX_CALL_DEPTH_OFF: i32 =
    std::mem::offset_of!(Vm, effective_max_call_depth) as i32;
const VM_INTERRUPT_WORD_PTR_OFF: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
const VM_GC_REQUESTED_OFF: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
const VM_GC_BAILOUT_CALL_DST_OFF: i32 = kodra_vm::VM_GC_BAILOUT_CALL_DST_OFF as i32;
const VM_NATIVE_DEPTH_OFF: i32 = kodra_vm::VM_NATIVE_DEPTH_OFF as i32;
const VM_MAX_HEAP_BYTES_OFF: i32 = kodra_vm::VM_MAX_HEAP_BYTES_OFF as i32;
const CALL_UNWINDABLE_FLAG: u32 = 1u32 << 30;
const CALL_ARGC_MASK: i32 = 0x3fff_ffff;
const VM_HAS_SPARSE_ARRAYS_OFF: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
const VM_PLAIN_ROOT_SHAPE_OFF: i32 =
    (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, plain_root_shape)) as i32;

const OBJ_SHAPE_OFF: i32 = std::mem::offset_of!(JsObject, shape) as i32;
const OBJ_KIND_OFF: i32 = std::mem::offset_of!(JsObject, kind) as i32;
const OBJ_FLAGS_OFF: i32 = std::mem::offset_of!(JsObject, flags) as i32;
const OBJ_SLOT_LEN_OFF: i32 = std::mem::offset_of!(JsObject, slot_len) as i32;
const OBJ_EXTRA_OFF: i32 = std::mem::offset_of!(JsObject, extra) as i32;
const OBJ_OVERFLOW_OFF: i32 = std::mem::offset_of!(JsObject, overflow) as i32;

const ARR_HDR_PTR_OFF: i32 = std::mem::offset_of!(ArrayHeader, ptr) as i32;
const ARR_HDR_LEN_OFF: i32 = std::mem::offset_of!(ArrayHeader, len) as i32;

const CHDR_CHUNK_IDX_OFF: i32 = std::mem::offset_of!(ClosureHeader, chunk_idx) as i32;
const CHDR_UV_LEN_OFF: i32 = std::mem::offset_of!(ClosureHeader, uv_len) as i32;
const CHDR_UV_PTR_OFF: i32 = std::mem::offset_of!(ClosureHeader, uv_ptr) as i32;

const TAG_INT_HI: i32 = (TAG_INT >> 48) as i32;
const TAG_PRIM_HI: i32 = (TAG_PRIM >> 48) as i32;
const TAG_OBJ_HI: i32 = (TAG_OBJ >> 48) as i32;
const TAG_STR_HI: i32 = (TAG_STR >> 48) as i32;
const TAG_SYM_HI: i32 = (TAG_SYM >> 48) as i32;
const TAG_BIGINT_HI: i32 = (TAG_BIGINT >> 48) as i32;

// Stack frame layout (all relative to Rsp after `sub rsp, frame_bytes`, 16-byte aligned!):
const OFF_THIS: i32 = 0;
const OFF_ARGS_PTR: i32 = 8;
const OFF_ARGC: i32 = 16;
const OFF_TMP0: i32 = 24;
const OFF_TMP1: i32 = 32;
const OFF_SAVE_COBJ: i32 = 40;
const OFF_SAVE_UV: i32 = 48;
const OFF_SAVE_DEPTH: i32 = 56;
const OFF_IC_BASE: i32 = 64; // Per-VM TurboIcSlab base pointer loaded once in prologue
const OFF_CALL_ARGS: i32 = 72; // 32 × 8B = 256 B (args staging for calls / NewArray / ConcatStr)
const MAX_STAGED_ARGS: usize = 32;
const OFF_CALLER_SAVE: i32 = OFF_CALL_ARGS + (MAX_STAGED_ARGS as i32) * 8; // 328
// 7 caller-saved GPRs + 14 allocatable XMMs = 21 × 8B = 168 B
const CALLER_SAVE_GPRS: [Reg; 7] = [
    Reg::Rax,
    Reg::Rcx,
    Reg::Rdx,
    Reg::Rsi,
    Reg::Rdi,
    Reg::R8,
    Reg::R9,
];
const OFF_CALLER_SAVE_XMM: i32 = OFF_CALLER_SAVE + 7 * 8; // 384
const OFF_SPILLS: i32 = OFF_CALLER_SAVE_XMM + 14 * 8; // 496

/// Flag on `TurboPropIc.s0.flags`: property name is virtual on non-Plain kinds
/// (`"length" | "name" | "size" | "lastIndex"`), so `PropStubCache` only accepts `ObjKind::Plain`.
const PROP_IC_FLAG_SPECIAL: u8 = 1 << 0;
/// Flag on `TurboPropIc.s0.flags`: this IC cell belongs to a `SetPropGeneric` site
/// (so `kind == 3` encodes an `InlineTransition` with `proto_oid = post_sh`, scrubbed on restore!).
pub(crate) const PROP_IC_FLAG_IS_SET: u8 = 1 << 1;

/// Single slot inside a 2-way self-warming [`TurboPropIc`] cache line (24 B).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboPropIcSlot {
    /// `(shape_id as u64) | ((obj_kind as u64) << 32)`; `u64::MAX` marks an empty slot.
    pub shape_and_kind: u64,
    /// Byte offset (`16..=56`) for `OwnInline`/`ProtoInline`, or overflow index for `OwnOverflow`/`ProtoOverflow`.
    pub offset_or_idx: u32,
    /// Prototype object ID for `ProtoInline`/`ProtoOverflow`.
    pub proto_oid: u32,
    /// `0=empty`, `1=OwnInline`, `2=OwnOverflow`, `3=ProtoInline`, `4=ProtoOverflow`, `5=Absent`.
    pub kind: u8,
    /// Site flags (stored on `s0`: `PROP_IC_FLAG_SPECIAL`).
    pub flags: u8,
    /// Site `ic_idx` (stored on `s0`).
    pub ic_idx: u16,
    /// Site `chunk_idx` (stored on `s0`).
    pub chunk_idx: u32,
}

impl TurboPropIcSlot {
    pub const EMPTY: Self = Self {
        shape_and_kind: u64::MAX,
        offset_or_idx: 0,
        proto_oid: 0,
        kind: 0,
        flags: 0,
        ic_idx: 0,
        chunk_idx: 0,
    };
}

/// Cache-line-sized (64 B) 2-way self-warming polymorphic inline cache for `Op::GetPropGeneric`
/// and `Op::SetPropGeneric` (zero C-ABI calls & zero caller-save spills on hit, with global
/// `vm.prop_stub_cache` probe on 2-way miss!).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboPropIc {
    pub s0: TurboPropIcSlot,
    pub s1: TurboPropIcSlot,
    /// Shared `vm.ic_valid_epoch` snapshot for all prototype & absent slots (`kind >= 3`).
    pub ic_epoch: u64,
    /// Property `Atom` ID (`atom.0`) for direct 4096-entry `vm.prop_stub_cache` probing!
    pub atom_id: u32,
    pub _pad: u32,
}

impl TurboPropIc {
    pub const EMPTY: Self = Self {
        s0: TurboPropIcSlot::EMPTY,
        s1: TurboPropIcSlot::EMPTY,
        ic_epoch: 0,
        atom_id: u32::MAX,
        _pad: 0,
    };
}

const _: () = assert!(std::mem::size_of::<TurboPropIcSlot>() == 24);
const _: () = assert!(std::mem::size_of::<TurboPropIc>() == 64);

const IC_SLOT_SHAPE_KIND_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, shape_and_kind) as i32;
const IC_SLOT_OFF_IDX_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, offset_or_idx) as i32;
const IC_SLOT_PROTO_OID_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, proto_oid) as i32;
const IC_SLOT_KIND_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, kind) as i32;
const IC_SLOT_SIZE: i32 = std::mem::size_of::<TurboPropIcSlot>() as i32;
const IC_FLAGS_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, flags) as i32;
const IC_IC_IDX_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, ic_idx) as i32;
const IC_CHUNK_IDX_OFF: i32 = std::mem::offset_of!(TurboPropIcSlot, chunk_idx) as i32;
const IC_EPOCH_OFF: i32 = std::mem::offset_of!(TurboPropIc, ic_epoch) as i32;
const IC_ATOM_ID_OFF: i32 = std::mem::offset_of!(TurboPropIc, atom_id) as i32;

const CALL_IC_WAYS: usize = 4;
const CALL_SLOT_FLAG_BOUND: u32 = 1 << 0;
const CALL_SLOT_FLAG_REQ_OBJ_THIS: u32 = 1 << 1;
const CALL_SLOT_FLAG_NATIVE: u32 = 1 << 2;
/// Negative-cached non-fast `NativeFn`: bypasses `turbo_call_js_ic_fill` and calls `jit_call` directly.
const CALL_SLOT_FLAG_NEG: u32 = 1 << 3;

/// Single slot inside a 4-way self-warming [`TurboCallIc`] (40 B).
/// Supports `ObjKind::Closure`, zero-bound-arg `ObjKind::BoundFn`, AND direct fast `ObjKind::NativeFn`
/// targets (reusing `uv_ptr` for `fn_addr` and `chunk_idx` for `fast_kind` when `CALL_SLOT_FLAG_NATIVE`
/// is set!), eliminating millions of C-ABI `jit_call` traps!
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboCallIcSlot {
    /// Expected NaN-boxed `callee` (`TAG_OBJ | oid`, Closure, BoundFn, or NativeFn); `Value::EMPTY` = empty.
    pub callee_bits: u64,
    /// Stable `ClosureHeader.uv_ptr` (for Closure/BoundFn) OR `fn_addr` (for NativeFn).
    pub uv_ptr: u64,
    /// Bound `this` value bits when `(flags & CALL_SLOT_FLAG_BOUND) != 0`.
    pub bound_this: u64,
    /// Target closure's bytecode `chunk_idx` (indexes `vm.jit_entries_ptr[chunk_idx]` LIVE!) OR `fast_kind` (for NativeFn).
    pub chunk_idx: u32,
    /// Target `ObjKind::Closure` OID (`vm.jit_closure_obj`).
    pub closure_oid: u32,
    /// Bit 0 = `is_bound`, Bit 1 = `require_obj_this`, Bit 2 = `is_native`.
    pub flags: u32,
    pub _pad: u32,
}

impl TurboCallIcSlot {
    pub const EMPTY: Self = Self {
        callee_bits: Value::EMPTY.bits(),
        uv_ptr: 0,
        bound_this: 0,
        chunk_idx: 0,
        closure_oid: 0,
        flags: 0,
        _pad: 0,
    };
}

/// 4-way self-warming direct JIT->JIT & fast-native call inline cache (168 B, validated against
/// `vm.heap.total_gc_runs` so Minor & Major GCs never alias stale object IDs).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboCallIc {
    pub gc_runs: u64,
    pub slots: [TurboCallIcSlot; CALL_IC_WAYS],
}

impl TurboCallIc {
    pub const EMPTY: Self = Self {
        gc_runs: u64::MAX,
        slots: [TurboCallIcSlot::EMPTY; CALL_IC_WAYS],
    };
}

const _: () = assert!(std::mem::size_of::<TurboCallIcSlot>() == 40);
const _: () = assert!(std::mem::size_of::<TurboCallIc>() == 168);

const CALL_IC_GC_RUNS_OFF: i32 = std::mem::offset_of!(TurboCallIc, gc_runs) as i32;
const CALL_IC_S0_OFF: i32 = std::mem::offset_of!(TurboCallIc, slots) as i32;
const CALL_IC_SLOT_SIZE: i32 = std::mem::size_of::<TurboCallIcSlot>() as i32;
const CALL_SLOT_CALLEE_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, callee_bits) as i32;
const CALL_SLOT_UV_PTR_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, uv_ptr) as i32;
const CALL_SLOT_BOUND_THIS_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, bound_this) as i32;
const CALL_SLOT_CHUNK_IDX_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, chunk_idx) as i32;
const CALL_SLOT_CLOSURE_OID_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, closure_oid) as i32;
const CALL_SLOT_FLAGS_OFF: i32 = std::mem::offset_of!(TurboCallIcSlot, flags) as i32;

const INSTOF_IC_LHS_SHAPE_OFF: i32 = std::mem::offset_of!(InstanceofIcCell, lhs_shape) as i32;
const INSTOF_IC_RHS_OID_OFF: i32 = std::mem::offset_of!(InstanceofIcCell, rhs_oid) as i32;
const INSTOF_IC_RESULT_OFF: i32 = std::mem::offset_of!(InstanceofIcCell, result) as i32;
const INSTOF_IC_EPOCH_OFF: i32 = std::mem::offset_of!(InstanceofIcCell, epoch) as i32;

/// 4-way self-warming string/symbol-key element IC (`obj[str_or_sym_key]`) for
/// `Op::GetElemGeneric` (e.g. `out[cfg.plan]`, `shape[k]`, `ctx["~memo"]`, `node[k]`!).
/// Supports OwnInline (`< 64`), OwnOverflow (`64 + ov_idx`), AND epoch-guarded Absent (`u32::MAX`)!
/// Validated against `vm.heap.total_gc_runs` (Minor & Major GC safe) and `vm.ic_valid_epoch`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboStrElemIc {
    pub gc_runs: u64,
    /// `vm.ic_valid_epoch` snapshot validating cached `Absent` (`u32::MAX`) entries.
    pub ic_epoch: u64,
    /// `(shape_id as u64) | ((str_or_sym_id as u64) << 32) | (is_sym << 63)`; `u64::MAX` = empty.
    pub tags: [u64; 4],
    /// `< 64` => inline byte offset (`16..=56`), `64..u32::MAX` => `64 + overflow_idx`, `u32::MAX` => Absent (`undefined`).
    pub encs: [u32; 4],
    pub next_slot: u32,
    pub _pad: u32,
}

impl TurboStrElemIc {
    pub const EMPTY: Self = Self {
        gc_runs: u64::MAX,
        ic_epoch: 0,
        tags: [u64::MAX; 4],
        encs: [0; 4],
        next_slot: 0,
        _pad: 0,
    };
}

const _: () = assert!(std::mem::size_of::<TurboStrElemIc>() == 72);

const STR_ELEM_IC_GC_RUNS_OFF: i32 = std::mem::offset_of!(TurboStrElemIc, gc_runs) as i32;
const STR_ELEM_IC_EPOCH_OFF: i32 = std::mem::offset_of!(TurboStrElemIc, ic_epoch) as i32;
const STR_ELEM_IC_TAGS_OFF: i32 = std::mem::offset_of!(TurboStrElemIc, tags) as i32;
const STR_ELEM_IC_ENCS_OFF: i32 = std::mem::offset_of!(TurboStrElemIc, encs) as i32;

/// Compiled cold-stub lazy deopt materialization descriptor owned by `TurboEngine` (0 hot-path bytes!).
#[derive(Clone, Copy, Debug)]
enum CompiledMatVal {
    ScalarSlot(u32),
    VirtualObj(u16),
}

#[derive(Clone, Debug)]
enum CompiledMatKind {
    PlainObject,
    ObjectLiteral {
        chunk_idx: u32,
        site_idx: u32,
        fields: Vec<CompiledMatVal>,
    },
    DenseArray {
        elems: Vec<CompiledMatVal>,
    },
    LazyEmptyArray {
        src: CompiledMatVal,
    },
}

#[derive(Clone, Debug)]
struct CompiledMatObj {
    kind: CompiledMatKind,
    target_vregs: Vec<u16>,
    is_this: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledDeoptMatPlan {
    objs: Vec<CompiledMatObj>,
    total_scalars: usize,
}

/// Source register / stack slot descriptor inside a cold [`CompiledDeoptTable`].
#[derive(Clone, Copy, Debug)]
enum DeoptSrcLoc {
    Gpr(u8),
    Xmm(u8),
    Spill(u16),
    Undef,
}

#[derive(Clone, Copy, Debug)]
struct CompiledDeoptVal {
    vreg: u16,
    repr: Repr,
    loc: DeoptSrcLoc,
    as_u32: bool,
}

#[derive(Clone, Debug)]
struct CompiledDeoptEntry {
    resume_pc: u32,
    this_repr: Repr,
    this_loc: DeoptSrcLoc,
    has_explicit_this: bool,
    vregs: Vec<CompiledDeoptVal>,
    mat_plan: Option<CompiledDeoptMatPlan>,
    mat_scalars: Vec<(Repr, DeoptSrcLoc)>,
}

/// Compact per-function cold deopt metadata table (V8/FTL side-table design): shrinks EVERY cold
/// deopt stub from ~450 B to 11 B (`mov r10d, entry_idx; jmp deopt_common`), cutting total
/// machine code & compile time by ~65-75% with ZERO hot-path overhead!
/// Strictly immutable (`Send + Sync`), so shared Turbo chunks bake `Arc::as_ptr` directly.
#[derive(Clone, Debug)]
pub struct CompiledDeoptTable {
    chunk_idx: u32,
    frame_regs: u16,
    entries: Vec<CompiledDeoptEntry>,
}

/// Shared register-preserving x86-64 IC slow-path stubs emitted ONCE per process (~1.2 KB total!).
/// Contains zero per-VM pointers (all state flows via `Rbx=vm`, `R12=objects_ptr`, `R10/R8=ic_ptr`).
#[derive(Clone, Copy, Debug)]
pub struct TurboSharedStubs {
    pub get_prop_stub: usize,
    pub set_prop_stub: usize,
    pub get_elem_stub: usize,
    pub strict_eq_stub: usize,
    pub call_js_stub: usize,
}

struct GlobalTurboStubs {
    _exec_mem: ExecMem,
    stubs: TurboSharedStubs,
}

// SAFETY: `_exec_mem` is initialized once inside `OnceLock` and never mutated or unmapped for
// the lifetime of the process; `stubs` holds immutable code entry addresses.
unsafe impl Sync for GlobalTurboStubs {}

/// Return the process-wide shared Tier-3 IC stubs (emitted once per process into a 64 KiB cap slab).
pub fn global_shared_ic_stubs() -> Result<TurboSharedStubs, String> {
    static GLOBAL: OnceLock<Result<GlobalTurboStubs, String>> = OnceLock::new();
    match GLOBAL.get_or_init(|| {
        let mut exec_mem = ExecMem::with_max_bytes(64 * 1024);
        let stubs = emit_shared_ic_stubs(&mut exec_mem)?;
        Ok(GlobalTurboStubs {
            _exec_mem: exec_mem,
            stubs,
        })
    }) {
        Ok(g) => Ok(g.stubs),
        Err(e) => Err(e.clone()),
    }
}

/// Emit the engine-wide shared register-preserving `TurboPropIc`, `TurboStrElemIc`, `strict_eq`
/// (with inline 24B `JsStr` comparison!), and `Op::CallJs` stubs into `exec_mem`.
pub fn emit_shared_ic_stubs(exec_mem: &mut ExecMem) -> Result<TurboSharedStubs, String> {
    let get_code = build_get_prop_shared_stub()?;
    let get_ptr = exec_mem
        .emit_code(&get_code)
        .map_err(|e| format!("ExecMem get_prop stub failed: {e}"))?;
    let set_code = build_set_prop_shared_stub()?;
    let set_ptr = exec_mem
        .emit_code(&set_code)
        .map_err(|e| format!("ExecMem set_prop stub failed: {e}"))?;
    let elem_code = build_get_elem_shared_stub()?;
    let elem_ptr = exec_mem
        .emit_code(&elem_code)
        .map_err(|e| format!("ExecMem get_elem stub failed: {e}"))?;
    let seq_code = build_strict_eq_shared_stub()?;
    let seq_ptr = exec_mem
        .emit_code(&seq_code)
        .map_err(|e| format!("ExecMem strict_eq stub failed: {e}"))?;
    let call_code = build_call_js_shared_stub()?;
    let call_ptr = exec_mem
        .emit_code(&call_code)
        .map_err(|e| format!("ExecMem call_js stub failed: {e}"))?;
    Ok(TurboSharedStubs {
        get_prop_stub: get_ptr as usize,
        set_prop_stub: set_ptr as usize,
        get_elem_stub: elem_ptr as usize,
        strict_eq_stub: seq_ptr as usize,
        call_js_stub: call_ptr as usize,
    })
}

/// Shared engine-wide `Op::CallJs` dispatch stub (4-way `TurboCallIc` + direct JIT->JIT +
/// fast `NativeFn` + megamorphic `ObjKind::Closure` + negative-cached `jit_call` + `ic_fill`!).
/// Shrinks every `Op::CallJs` site from ~450 B to ~50 B!
///
/// Calling convention (caller has already saved live caller-saved GPRs/XMMs & staged args):
/// - Inputs: `Rbx = vm`, `R12 = objects_ptr`, `Rax = callee`, `Rsi = this_val`,
///   `Rdx = args_ptr`, `R8 = call_ic_addr`, `R9d = argc | (is_method << 31)`.
/// - Output: `Rax = result_bits` (or `JIT_EXCEPTION_BITS`), `R12` reloaded; callee-saved regs intact.
fn build_call_js_shared_stub() -> Result<Vec<u8>, String> {
    let mut a = Assembler::with_capacity(1024);
    let ic_hit = a.create_label();
    let ic_miss = a.create_label();
    let native_hit = a.create_label();
    let not_bound = a.create_label();
    let this_ready = a.create_label();
    let direct_dispatch = a.create_label();
    let cold_int_watch = a.create_label();
    let int_ok = a.create_label();
    let ret_exc = a.create_label();
    let check_sentinel = a.create_label();
    let slow = a.create_label();
    let jit_call_only = a.create_label();

    // Entry: `Rsp % 16 == 8` -> `sub rsp, 72` restores 16B alignment (`Rsp % 16 == 0`).
    const LOCAL_BYTES: i32 = 72;
    const S_CALLEE: i32 = 0;
    const S_THIS: i32 = 8;
    const S_IC_PTR: i32 = 16;
    const S_ARGS_PTR: i32 = 24;
    const S_PACKED_ARGC: i32 = 32;
    const S_SAVE_COBJ: i32 = 36;
    const S_SAVE_UV: i32 = 40;
    const S_SAVE_DEPTH: i32 = 48;
    const S_TMP0: i32 = 56;
    const S_TMP1: i32 = 64;

    a.sub_ri(Reg::Rsp, LOCAL_BYTES);
    a.mov_mr64(Reg::Rsp, S_CALLEE, Reg::Rax);
    a.mov_mr64(Reg::Rsp, S_THIS, Reg::Rsi);
    a.mov_mr64(Reg::Rsp, S_IC_PTR, Reg::R8);
    a.mov_mr64(Reg::Rsp, S_ARGS_PTR, Reg::Rdx);
    a.mov_mr32(Reg::Rsp, S_PACKED_ARGC, Reg::R9);

    // ---- Fast 4-Way `TurboCallIc` (Closure + BoundFn + Fast NativeFn + Negative Cache!) ----
    a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
    a.cmp_rm64(Reg::Rcx, Reg::R8, CALL_IC_GC_RUNS_OFF);
    a.jcc(Cc::Ne, ic_miss);
    a.add_ri(Reg::R8, CALL_IC_S0_OFF);
    for w in 0..CALL_IC_WAYS {
        if w > 0 {
            a.add_ri(Reg::R8, CALL_IC_SLOT_SIZE);
        }
        a.cmp_rm64(Reg::Rax, Reg::R8, CALL_SLOT_CALLEE_OFF);
        if w + 1 < CALL_IC_WAYS {
            a.jcc(Cc::E, ic_hit);
        } else {
            a.jcc(Cc::Ne, ic_miss);
        }
    }

    a.bind_label(ic_hit);
    a.mov_rm32(Reg::Rdx, Reg::R8, CALL_SLOT_FLAGS_OFF);
    a.test32_ri(Reg::Rdx, CALL_SLOT_FLAG_NEG as i32);
    a.jcc(Cc::Ne, jit_call_only);
    a.test32_ri(Reg::Rdx, CALL_SLOT_FLAG_NATIVE as i32);
    a.jcc(Cc::Ne, native_hit);
    a.mov_rm32(Reg::R9, Reg::R8, CALL_SLOT_CHUNK_IDX_OFF);
    a.test32_ri(Reg::Rdx, CALL_SLOT_FLAG_BOUND as i32);
    a.jcc(Cc::E, not_bound);
    a.mov_rm64(Reg::Rsi, Reg::R8, CALL_SLOT_BOUND_THIS_OFF);
    a.jmp(this_ready);

    a.bind_label(not_bound);
    a.test32_ri(Reg::Rdx, CALL_SLOT_FLAG_REQ_OBJ_THIS as i32);
    a.jcc(Cc::E, this_ready);
    a.mov_rr(Reg::Rcx, Reg::Rsi);
    a.shr_ri(Reg::Rcx, 48);
    a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
    a.jcc(Cc::Ne, slow);

    a.bind_label(this_ready);
    a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
    a.jcc(Cc::Ae, slow);
    a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
    a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
    a.test_rr(Reg::R10, Reg::R10);
    a.jcc(Cc::E, slow);
    a.mov_rm64(Reg::R11, Reg::R8, CALL_SLOT_UV_PTR_OFF);
    a.mov_rm32(Reg::R8, Reg::R8, CALL_SLOT_CLOSURE_OID_OFF);

    // ---- Shared Direct JIT->JIT Dispatch (`R10=jit_fn`, `R8d=closure_oid`, `R11=uv_ptr`, `Rsi=this`) ----
    a.bind_label(direct_dispatch);
    a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
    a.cmp_m32_i(Reg::Rcx, 0, 0);
    a.jcc(Cc::Ne, cold_int_watch);
    a.bind_label(int_ok);

    a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
    a.cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
    a.jcc(Cc::Ae, slow);
    a.cmp_ri(Reg::Rcx, 64);
    a.jcc(Cc::Ae, slow);

    a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
    a.mov_mr32(Reg::Rsp, S_SAVE_COBJ, Reg::Rdx);
    a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
    a.mov_mr64(Reg::Rsp, S_SAVE_UV, Reg::Rdx);
    a.mov_mr64(Reg::Rsp, S_SAVE_DEPTH, Reg::Rcx);

    a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::R8);
    a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
    a.add_ri(Reg::Rcx, 1);
    a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, S_ARGS_PTR);
    a.mov_rm32(Reg::Rcx, Reg::Rsp, S_PACKED_ARGC);
    a.and32_ri(Reg::Rcx, CALL_ARGC_MASK);
    a.call_r(Reg::R10);

    a.mov_rm64(Reg::Rcx, Reg::Rsp, S_SAVE_DEPTH);
    a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
    a.mov_rm32(Reg::Rdx, Reg::Rsp, S_SAVE_COBJ);
    a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, S_SAVE_UV);
    a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdx);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);

    a.mov_r_imm64(SCRATCH_GPR1, 0xFFFF_0000_0000_0000);
    a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
    a.jcc(Cc::Ae, check_sentinel);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // ---- Cold paths inside shared stub ----
    a.bind_label(cold_int_watch);
    // When a sandbox heap cap is active AND the caller supports call-site GC unwind, route
    // through `slow` (`jit_call_at_unwindable`) so `jit_depth == gc_unwind_vm_jit_entries`!
    let do_int_check = a.create_label();
    a.cmp_m64_i(Reg::Rbx, VM_MAX_HEAP_BYTES_OFF, 0);
    a.jcc(Cc::E, do_int_check);
    a.mov_rm32(Reg::Rcx, Reg::Rsp, S_PACKED_ARGC);
    a.test32_ri(Reg::Rcx, CALL_UNWINDABLE_FLAG as i32);
    a.jcc(Cc::Ne, slow);
    a.bind_label(do_int_check);
    a.mov_mr64(Reg::Rsp, S_TMP0, Reg::R10);
    a.mov_mr64(Reg::Rsp, S_TMP1, Reg::R11);
    a.mov_mr32(Reg::Rsp, S_SAVE_COBJ, Reg::R8);
    a.mov_mr64(Reg::Rsp, S_SAVE_UV, Reg::Rsi);
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_r_imm32(Reg::Rsi, 1);
    a.call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.test32_rr(Reg::Rax, Reg::Rax);
    a.jcc(Cc::Ne, ret_exc);
    a.mov_rm64(Reg::R10, Reg::Rsp, S_TMP0);
    a.mov_rm64(Reg::R11, Reg::Rsp, S_TMP1);
    a.mov_rm32(Reg::R8, Reg::Rsp, S_SAVE_COBJ);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, S_SAVE_UV);
    a.jmp(int_ok);

    a.bind_label(ret_exc);
    a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Cached direct fast `ObjKind::NativeFn` target (`R8 = &TurboCallIcSlot`, `Rsi = this`)
    a.bind_label(native_hit);
    a.mov_rm64(Reg::R10, Reg::R8, CALL_SLOT_UV_PTR_OFF); // fn_addr
    a.mov_rm32(Reg::Rdx, Reg::R8, CALL_SLOT_CHUNK_IDX_OFF); // fast_kind
    a.mov_rm64(Reg::R11, Reg::Rsp, S_ARGS_PTR);
    let nat_call = a.create_label();
    let nat_k1 = a.create_label();
    let nat_k2 = a.create_label();
    let nat_k3 = a.create_label();
    let nat_k4 = a.create_label();
    let nat_k5 = a.create_label();
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.cmp32_ri(Reg::Rdx, 1);
    a.jcc(Cc::E, nat_k1);
    a.cmp32_ri(Reg::Rdx, 2);
    a.jcc(Cc::E, nat_k2);
    a.cmp32_ri(Reg::Rdx, 3);
    a.jcc(Cc::E, nat_k3);
    a.cmp32_ri(Reg::Rdx, 4);
    a.jcc(Cc::E, nat_k4);
    a.cmp32_ri(Reg::Rdx, 5);
    a.jcc(Cc::E, nat_k5);
    // fast_kind == 0: (vm, this)
    a.jmp(nat_call);

    a.bind_label(nat_k1); // (vm, this, arg0)
    a.mov_rm64(Reg::Rdx, Reg::R11, 0);
    a.jmp(nat_call);

    a.bind_label(nat_k2); // (vm, this, arg0, arg1)
    a.mov_rm64(Reg::Rdx, Reg::R11, 0);
    a.mov_rm64(Reg::Rcx, Reg::R11, 8);
    a.jmp(nat_call);

    a.bind_label(nat_k3); // (vm, arg0)
    a.mov_rm64(Reg::Rsi, Reg::R11, 0);
    a.jmp(nat_call);

    a.bind_label(nat_k4); // (vm, this, arg0, EMPTY)
    a.mov_rm64(Reg::Rdx, Reg::R11, 0);
    a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
    a.jmp(nat_call);

    a.bind_label(nat_k5); // (vm, this, args_ptr, argc)
    a.mov_rr(Reg::Rdx, Reg::R11);
    a.mov_rm32(Reg::Rcx, Reg::Rsp, S_PACKED_ARGC);
    a.and32_ri(Reg::Rcx, CALL_ARGC_MASK);

    a.bind_label(nat_call);
    a.call_r(Reg::R10);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
    a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
    a.jcc(Cc::E, slow);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Inline Megamorphic `ObjKind::Closure` -> `ClosureHeader` -> `vm.jit_entries_ptr[chunk_idx]`
    a.bind_label(ic_miss);
    a.mov_rr(Reg::Rcx, Reg::Rax);
    a.shr_ri(Reg::Rcx, 48);
    a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
    a.jcc(Cc::Ne, slow);
    a.mov32_rr(Reg::R8, Reg::Rax); // R8d = closure_oid (zero-ext u64)
    a.mov_rr(Reg::R10, Reg::R8);
    a.shl_ri(Reg::R10, 6);
    a.add_rr(Reg::R10, Reg::R12);
    a.test_m8_i(Reg::R10, OBJ_FLAGS_OFF, FLAG_GC_FREE);
    a.jcc(Cc::Ne, slow);
    a.cmp_m8_i(Reg::R10, OBJ_KIND_OFF, ObjKind::Closure as u8);
    a.jcc(Cc::Ne, slow);

    a.mov_rm32(Reg::Rcx, Reg::R10, OBJ_EXTRA_OFF);
    a.mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
    a.shl_ri(Reg::Rcx, 4);
    a.add_rr(Reg::R10, Reg::Rcx);
    a.mov_rm32(Reg::R9, Reg::R10, CHDR_CHUNK_IDX_OFF);
    a.mov_rm64(Reg::R11, Reg::R10, CHDR_UV_PTR_OFF);
    let mega_has_uv = a.create_label();
    a.cmp_m32_i(Reg::R10, CHDR_UV_LEN_OFF, 0);
    a.jcc(Cc::Ne, mega_has_uv);
    a.xor32_rr(Reg::R11, Reg::R11);
    a.bind_label(mega_has_uv);

    a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
    a.jcc(Cc::Ae, slow);
    a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
    a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
    a.test32_ri(
        Reg::Rdx,
        (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
    );
    a.jcc(Cc::Ne, slow);
    let mega_this_ok = a.create_label();
    a.test32_ri(
        Reg::Rdx,
        (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
    );
    a.jcc(Cc::Ne, mega_this_ok);
    a.cmp_m32_i(Reg::Rsp, S_PACKED_ARGC, 0);
    a.jcc(Cc::Ns, slow);
    a.mov_rr(Reg::Rcx, Reg::Rsi);
    a.shr_ri(Reg::Rcx, 48);
    a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
    a.jcc(Cc::Ne, slow);
    a.bind_label(mega_this_ok);

    a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
    a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
    a.test_rr(Reg::R10, Reg::R10);
    a.jcc(Cc::E, slow);
    a.jmp(direct_dispatch);

    a.bind_label(check_sentinel);
    a.mov_r_imm64(SCRATCH_GPR1, JIT_BAILOUT_BITS);
    a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
    a.jcc(Cc::E, slow);
    // JIT_EXCEPTION_BITS: return directly to caller!
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Negative-cached non-fast NativeFn: bypass `turbo_call_js_ic_fill` and invoke `jit_call[_at_unwindable]` directly!
    a.bind_label(jit_call_only);
    let jco_unwind = a.create_label();
    let jco_done = a.create_label();
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, S_CALLEE);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, S_THIS);
    a.mov_rm64(Reg::Rcx, Reg::Rsp, S_ARGS_PTR);
    a.mov_rm32(Reg::R8, Reg::Rsp, S_PACKED_ARGC);
    a.test32_ri(Reg::R8, CALL_UNWINDABLE_FLAG as i32);
    a.jcc(Cc::Ne, jco_unwind);
    a.and32_ri(Reg::R8, CALL_ARGC_MASK);
    a.call_abs(jit_helpers::jit_call as *const () as usize);
    a.jmp(jco_done);
    a.bind_label(jco_unwind);
    a.and32_ri(Reg::R8, CALL_ARGC_MASK);
    a.mov_r_imm64(Reg::R9, u64::MAX);
    a.call_abs(jit_helpers::jit_call_at_unwindable as *const () as usize);
    a.bind_label(jco_done);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Slow path: invoke `turbo_call_js_ic_fill` to call & populate `TurboCallIc`!
    a.bind_label(slow);
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, S_CALLEE);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, S_THIS);
    a.mov_rm64(Reg::Rcx, Reg::Rsp, S_ARGS_PTR);
    a.mov_rm32(Reg::R8, Reg::Rsp, S_PACKED_ARGC);
    a.mov_rm64(Reg::R9, Reg::Rsp, S_IC_PTR);
    a.call_abs(turbo_call_js_ic_fill as *const () as usize);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    a.finish()
}

/// Shared register-preserving `GetProp` IC stub (2-way `TurboPropIc` + global 4096-entry
/// `vm.prop_stub_cache` probe before C-ABI fallback!):
/// - Inputs: `Rbx = vm`, `R12 = objects_ptr`, `R10 = ic_ptr`, `[caller_rsp + OFF_TMP0] = obj_bits`.
/// - Output: `R10 = result_bits` (or `JIT_EXCEPTION_BITS` on throw), `R12` updated.
/// - Preserves ALL 12 other GPRs and ALL 14 allocatable XMMs!
fn build_get_prop_shared_stub() -> Result<Vec<u8>, String> {
    let mut a = Assembler::with_capacity(768);
    let hit_slot = a.create_label();
    let try_str = a.create_label();
    let try_ov = a.create_label();
    let try_proto = a.create_label();
    let try_proto_ov = a.create_label();
    let try_absent = a.create_label();
    let try_getter = a.create_label();
    let stub_probe = a.create_label();
    let check_plain_kind = a.create_label();
    let kind_ok = a.create_label();
    let stub_hit = a.create_label();
    let stub_own = a.create_label();
    let stub_ov = a.create_label();
    let stub_missing = a.create_label();
    let c_slow = a.create_label();

    // Entry: Rsp = F - 8 (caller pushed return addr). `sub rsp, 40` -> Rsp = F - 48 (16B aligned!).
    // [rsp + 0] = ic_ptr, [rsp + 8] = obj_ptr, [rsp + 16] = ov_idx / key64, [rsp + 24] = entry_ptr.
    const LOCAL_BYTES: i32 = 40;
    const OBJ_BITS_OFF: i32 = LOCAL_BYTES + 8 + OFF_TMP0;
    a.sub_ri(Reg::Rsp, LOCAL_BYTES);
    a.mov_mr64(Reg::Rsp, 0, SCRATCH_GPR0); // save ic_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OBJ_BITS_OFF);
    a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_OBJ_HI);
    a.jcc(Cc::Ne, try_str);
    a.mov32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12); // R11 = obj_ptr
    a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
    a.jcc(Cc::Ne, c_slow);
    a.mov_mr64(Reg::Rsp, 8, SCRATCH_GPR1); // save obj_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
    a.shl_ri(SCRATCH_GPR1, 24);
    a.shr_ri(SCRATCH_GPR1, 24);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // R10 = &ic.s0
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::E, hit_slot);
    a.add_ri(SCRATCH_GPR0, IC_SLOT_SIZE); // R10 = &ic.s1
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::Ne, stub_probe);
    a.jmp(hit_slot);

    // Zero-C-ABI `String.prototype` method/property cache for primitive `TAG_STR` receivers!
    // Uses synthetic `shape_and_kind = (TAG_STR_HI << 32)` (disjoint from `ObjKind` u8 values),
    // always kind 3/4/5 (epoch-guarded, never dereferences `[rsp + 8]`).
    a.bind_label(try_str);
    a.cmp32_ri(SCRATCH_GPR0, TAG_STR_HI);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // R10 = &ic.s0
    a.test_m8_i(SCRATCH_GPR0, IC_FLAGS_OFF, PROP_IC_FLAG_SPECIAL);
    a.jcc(Cc::Ne, c_slow);
    a.mov_r_imm64(SCRATCH_GPR1, (TAG_STR_HI as u64) << 32);
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::E, try_proto);
    a.add_ri(SCRATCH_GPR0, IC_SLOT_SIZE); // R10 = &ic.s1
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::E, try_proto);
    a.jmp(c_slow);

    // Matched slot in R10, obj_ptr in [rsp + 8]: handle all 5 kinds with ZERO register saves!
    a.bind_label(hit_slot);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 1); // OwnInline (for s1!)
    a.jcc(Cc::Ne, try_ov);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR0, SCRATCH_GPR1, 1, 0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 2: OwnOverflow
    a.bind_label(try_ov);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 2);
    a.jcc(Cc::Ne, try_proto);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_OVERFLOW_OFF);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, c_slow);
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR0);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, 16);
    a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 3: ProtoInline (epoch-guarded via shared ic.ic_epoch)
    a.bind_label(try_proto);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 3);
    a.jcc(Cc::Ne, try_proto_ov);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_PROTO_OID_OFF);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 1, 0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 4: ProtoOverflow (epoch-guarded via shared ic.ic_epoch)
    a.bind_label(try_proto_ov);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 4);
    a.jcc(Cc::Ne, try_absent);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_PROTO_OID_OFF);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_OVERFLOW_OFF);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, c_slow);
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR0);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, 16);
    a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 5: Absent -> undefined (epoch-guarded via shared ic.ic_epoch)
    a.bind_label(try_absent);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 5);
    a.jcc(Cc::Ne, try_getter);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 6: ProtoGetter -> direct JIT->JIT invocation of compiled getter closure!
    // Eliminates VM `get_prop_ic` + `invoke_jit` reentry (`entries`) on hot class/prototype getters!
    a.bind_label(try_getter);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 6);
    a.jcc(Cc::Ne, c_slow);
    a.mov_mr64(Reg::Rsp, 24, SCRATCH_GPR0); // save slot_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    // Verify `objects[getter_oid]` is live `ObjKind::Closure` matching `slot.offset_or_idx` chunk!
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_PROTO_OID_OFF); // getter_oid
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR1); // save getter_oid
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_OBJECTS_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12); // &objects[getter_oid]
    a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
    a.jcc(Cc::Ne, c_slow);
    a.cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Closure as u8);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF); // closure_id
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0); // &closure_headers[cid]
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, CHDR_CHUNK_IDX_OFF); // actual chunk_idx
    a.mov_mr64(Reg::Rsp, 32, SCRATCH_GPR1); // save &closure_headers[cid]
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 24); // slot_ptr
    a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, IC_SLOT_OFF_IDX_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR1, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0); // jit_fn
    a.test_rr(SCRATCH_GPR1, SCRATCH_GPR1);
    a.jcc(Cc::E, c_slow);
    a.mov_mr64(Reg::Rsp, 24, SCRATCH_GPR1); // save jit_fn at [rsp + 24]
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
    a.cmp_m32_i(SCRATCH_GPR0, 0, 0);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_JIT_DEPTH_OFF);
    a.cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.cmp_ri(SCRATCH_GPR0, 64);
    a.jcc(Cc::Ae, c_slow);
    // Save caller-saved GPRs + XMMs + VM closure/depth frame (`GETTER_SAVE_BYTES = 208`, 16B aligned).
    const GETTER_SAVE_BYTES: i32 = 208;
    a.sub_ri(Reg::Rsp, GETTER_SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
    a.mov_mr64(Reg::Rsp, 168, Reg::Rcx);
    a.mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
    a.mov_mr64(Reg::Rsp, 176, Reg::Rdx);
    a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
    a.mov_mr32(Reg::Rsp, 184, Reg::Rdx);
    // Load live `uv_ptr` from `&closure_headers[cid]` (0 if `uv_len == 0`).
    a.mov_rm64(Reg::R8, Reg::Rsp, GETTER_SAVE_BYTES + 32); // &closure_headers[cid]
    a.mov_rm64(Reg::R9, Reg::R8, CHDR_UV_PTR_OFF);
    let g_has_uv = a.create_label();
    a.cmp_m32_i(Reg::R8, CHDR_UV_LEN_OFF, 0);
    a.jcc(Cc::Ne, g_has_uv);
    a.xor32_rr(Reg::R9, Reg::R9);
    a.bind_label(g_has_uv);
    a.mov_rm32(Reg::R8, Reg::Rsp, GETTER_SAVE_BYTES + 16); // getter_oid
    a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::R8);
    a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R9);
    a.add_ri(Reg::Rcx, 1);
    a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
    // Direct JitFn(vm, this = obj_bits, args_ptr = &dummy, argc = 0)!
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, GETTER_SAVE_BYTES + OBJ_BITS_OFF);
    a.lea(Reg::Rdx, Reg::Rsp, 192);
    a.xor32_rr(Reg::Rcx, Reg::Rcx);
    a.mov_rm64(Reg::R10, Reg::Rsp, GETTER_SAVE_BYTES + 24); // jit_fn
    a.call_r(Reg::R10);
    // Restore VM frame + R12 + caller-saved GPRs/XMMs!
    a.mov_rm64(Reg::Rcx, Reg::Rsp, 168);
    a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, 176);
    a.mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdx);
    a.mov_rm32(Reg::Rdx, Reg::Rsp, 184);
    a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov_rr(SCRATCH_GPR0, Reg::Rax);
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_xmm_m64(xr, Reg::Rsp, 56 + (i as i32) * 8);
    }
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_rm64(reg, Reg::Rsp, (i as i32) * 8);
    }
    a.add_ri(Reg::Rsp, GETTER_SAVE_BYTES);
    a.mov_r_imm64(SCRATCH_GPR1, JIT_BAILOUT_BITS);
    a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.jcc(Cc::E, c_slow);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Global 4096-entry 2-way `vm.prop_stub_cache` probe (megamorphic hit with ZERO C-ABI!)
    a.bind_label(stub_probe);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8); // obj_ptr
    a.test_m8_i(SCRATCH_GPR0, IC_FLAGS_OFF, PROP_IC_FLAG_SPECIAL);
    a.jcc(Cc::Ne, check_plain_kind);
    a.cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Proxy as u8);
    a.jcc(Cc::Ae, c_slow);
    a.jmp(kind_ok);

    a.bind_label(check_plain_kind);
    a.cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Plain as u8);
    a.jcc(Cc::Ne, c_slow);

    a.bind_label(kind_ok);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, OBJ_SHAPE_OFF); // R10 = shape_id
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR0);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, IC_ATOM_ID_OFF); // R11 = atom_id
    a.mov_mr32(Reg::Rsp, 20, SCRATCH_GPR1); // [rsp + 16] = (atom_id << 32) | shape_id
    a.imul32_rri(SCRATCH_GPR0, SCRATCH_GPR0, PROP_STUB_HASH_MULT);
    a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.and32_ri(SCRATCH_GPR0, (PROP_STUB_CACHE_MASK >> 1) as i32);
    a.shl_ri(SCRATCH_GPR0, 5); // Way 0 byte offset
    a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_PROP_STUB_CACHE_PTR_OFF);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1); // R10 = &cache[way0]
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 16); // key64
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, 0);
    a.jcc(Cc::E, stub_hit);
    a.add_ri(SCRATCH_GPR0, 16); // R10 = &cache[way1]
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, 0);
    a.jcc(Cc::Ne, c_slow);

    a.bind_label(stub_hit);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, 12); // proto_oid / INVALID_OBJ / PROP_STUB_MISSING
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, stub_own);
    a.mov_mr64(Reg::Rsp, 24, SCRATCH_GPR0); // save &PropStubEntry
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_PROP_STUB_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_PROTO_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.cmp32_ri(SCRATCH_GPR1, PROP_STUB_MISSING as i32);
    a.jcc(Cc::E, stub_missing);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12); // &objects[proto_oid]
    a.mov_mr64(Reg::Rsp, 8, SCRATCH_GPR1);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 24);

    a.bind_label(stub_own);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, 8); // slot index (zero-ext u64)
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8); // target obj_ptr
    a.cmp32_ri(SCRATCH_GPR0, INLINE_SLOTS as i32);
    a.jcc(Cc::Ae, stub_ov);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 16);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    a.bind_label(stub_ov);
    a.sub32_ri(SCRATCH_GPR0, INLINE_SLOTS as i32);
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_OVERFLOW_OFF);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, c_slow);
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, 16);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    a.bind_label(stub_missing);
    a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // Cold C-ABI miss: save 7 caller-saved GPRs + 14 XMMs (168 B -> sub 176 keeps 16B alignment!).
    a.bind_label(c_slow);
    const SAVE_BYTES: i32 = 176;
    a.sub_ri(Reg::Rsp, SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, SAVE_BYTES + OBJ_BITS_OFF);
    a.mov_rm64(Reg::R8, Reg::Rsp, SAVE_BYTES); // ic_ptr
    a.mov_rm32(Reg::Rdx, Reg::R8, IC_CHUNK_IDX_OFF);
    a.movzx_rm16(Reg::Rcx, Reg::R8, IC_IC_IDX_OFF);
    a.call_abs(turbo_get_prop_ic_fill as *const () as usize);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov_rr(SCRATCH_GPR0, Reg::Rax);
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_xmm_m64(xr, Reg::Rsp, 56 + (i as i32) * 8);
    }
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_rm64(reg, Reg::Rsp, (i as i32) * 8);
    }
    a.add_ri(Reg::Rsp, SAVE_BYTES + LOCAL_BYTES);
    a.ret();

    a.finish()
}

/// Shared register-preserving `SetProp` IC stub:
/// - Inputs: `Rbx = vm`, `R12 = objects_ptr`, `R10 = ic_ptr`,
///   `[caller_rsp + OFF_TMP0] = obj_bits`, `[caller_rsp + OFF_TMP1] = val_bits`.
/// - Output: `R10 = 0` on Ok, `JIT_EXCEPTION_BITS` on throw; `R12` updated.
/// - Preserves ALL 12 other GPRs and ALL 14 allocatable XMMs!
fn build_set_prop_shared_stub() -> Result<Vec<u8>, String> {
    let mut a = Assembler::with_capacity(640);
    let hit_slot = a.create_label();
    let try_ov = a.create_label();
    let try_trans = a.create_label();
    let try_ov_trans = a.create_label();
    let write_barrier_ret = a.create_label();
    let c_slow = a.create_label();
    let c_restore_ret = a.create_label();

    // Entry: Rsp = F - 8 -> `sub rsp, 40` keeps 16B alignment!
    // [rsp + 0] = ic_ptr, [rsp + 8] = obj_ptr, [rsp + 16] = slot_ptr / ov_idx, [rsp + 24] = old_idx
    const LOCAL_BYTES: i32 = 40;
    const OBJ_BITS_OFF: i32 = LOCAL_BYTES + 8 + OFF_TMP0;
    const VAL_BITS_OFF: i32 = LOCAL_BYTES + 8 + OFF_TMP1;
    a.sub_ri(Reg::Rsp, LOCAL_BYTES);
    a.mov_mr64(Reg::Rsp, 0, SCRATCH_GPR0); // save ic_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OBJ_BITS_OFF);
    a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_OBJ_HI);
    a.jcc(Cc::Ne, c_slow);
    a.mov32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12); // R11 = obj_ptr
    a.test_m8_i(
        SCRATCH_GPR1,
        OBJ_FLAGS_OFF,
        FLAG_GC_FREE | FLAG_FROZEN | FLAG_HAS_OWN_META | FLAG_IS_PROTO,
    );
    a.jcc(Cc::Ne, c_slow);
    a.mov_mr64(Reg::Rsp, 8, SCRATCH_GPR1); // save obj_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
    a.shl_ri(SCRATCH_GPR1, 24);
    a.shr_ri(SCRATCH_GPR1, 24);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // R10 = &ic.s0
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::E, hit_slot);
    a.add_ri(SCRATCH_GPR0, IC_SLOT_SIZE); // R10 = &ic.s1
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
    a.jcc(Cc::Ne, c_slow);

    a.bind_label(hit_slot);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 1); // OwnInline (for s1!)
    a.jcc(Cc::Ne, try_ov);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, VAL_BITS_OFF);
    a.mov_mr64(SCRATCH_GPR0, 0, SCRATCH_GPR1);
    a.jmp(write_barrier_ret);

    // kind == 2: OwnOverflow
    a.bind_label(try_ov);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 2);
    a.jcc(Cc::Ne, try_trans);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_OVERFLOW_OFF);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, c_slow);
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR0);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, 16);
    a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.lea_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, VAL_BITS_OFF);
    a.mov_mr64(SCRATCH_GPR0, 0, SCRATCH_GPR1);
    a.jmp(write_barrier_ret);

    // kind == 3: InlineTransition (`ObjKind::Plain`, `pre_sh -> post_sh`, inline slot `0..6`!)
    // Zero C-ABI calls for `const r = {}; r["k"] = v`!
    a.bind_label(try_trans);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 3);
    a.jcc(Cc::Ne, try_ov_trans);
    a.mov_mr64(Reg::Rsp, 16, SCRATCH_GPR0); // save slot_ptr
    // Verify `ic.ic_epoch == vm.ic_valid_epoch` (protects against prototype setters/non-writable props).
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    // Verify extensible & unsealed (frozen/has_own_meta/is_proto/gc_free already checked above).
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8); // obj_ptr
    a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_NON_EXTENSIBLE | FLAG_SEALED);
    a.jcc(Cc::Ne, c_slow);
    // Verify `obj.slot_len == old_idx` where `old_idx = (byte_off - 16) >> 3`.
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF); // byte_off (16..=56)
    a.sub32_ri(SCRATCH_GPR0, 16);
    a.shr_ri(SCRATCH_GPR0, 3); // old_idx (0..=5)
    a.mov_mr32(Reg::Rsp, 24, SCRATCH_GPR0); // save old_idx
    a.movzx_rm16(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_SLOT_LEN_OFF);
    a.cmp32_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.jcc(Cc::Ne, c_slow);
    // Store `val_bits` at `[obj_ptr + byte_off]`.
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 16); // slot_ptr
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF); // byte_off
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8); // obj_ptr
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, VAL_BITS_OFF);
    a.mov_mr64(SCRATCH_GPR0, 0, SCRATCH_GPR1);
    // Update `obj.shape = post_sh` (`slot.proto_oid`) and `obj.slot_len = old_idx + 1`.
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 16); // slot_ptr
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_PROTO_OID_OFF); // post_sh
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8); // obj_ptr
    a.mov_mr32(SCRATCH_GPR0, OBJ_SHAPE_OFF, SCRATCH_GPR1);
    a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, 24); // old_idx
    a.add32_ri(SCRATCH_GPR1, 1);
    a.mov_mr16(SCRATCH_GPR0, OBJ_SLOT_LEN_OFF, SCRATCH_GPR1);

    // Branchless L1 dirty-card write barrier for `[rsp + 8]` (obj_ptr), then return `R10 = 0`!
    a.bind_label(write_barrier_ret);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8);
    a.sub_rr(SCRATCH_GPR1, Reg::R12);
    a.shr_ri(SCRATCH_GPR1, 15);
    a.and32_ri(SCRATCH_GPR1, 8191);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF as i32);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.mov_r_imm32(SCRATCH_GPR1, 1);
    a.mov_mr8(SCRATCH_GPR0, 0, SCRATCH_GPR1);
    a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
    a.add_ri(Reg::Rsp, LOCAL_BYTES);
    a.ret();

    // kind == 4: OverflowTransition (`ObjKind::Plain`, `pre_sh -> post_sh`, slot `old_len >= INLINE_SLOTS`)
    // Skips shape-table lookup, proto walk, `find_accessor_slow`, and `get_prop_attrs` completely!
    const SAVE_BYTES: i32 = 176;
    a.bind_label(try_ov_trans);
    a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 4);
    a.jcc(Cc::Ne, c_slow);
    a.mov_mr64(Reg::Rsp, 16, SCRATCH_GPR0); // save slot_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8); // obj_ptr
    a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_NON_EXTENSIBLE | FLAG_SEALED);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF); // old_len
    a.movzx_rm16(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_SLOT_LEN_OFF);
    a.cmp32_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.jcc(Cc::Ne, c_slow);
    a.sub_ri(Reg::Rsp, SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm32(Reg::Rsi, Reg::Rsp, SAVE_BYTES + OBJ_BITS_OFF); // zero-extends oid
    a.mov_rm64(Reg::Rdx, Reg::Rsp, SAVE_BYTES + VAL_BITS_OFF);
    a.mov_rm64(Reg::R9, Reg::Rsp, SAVE_BYTES + 16); // slot_ptr
    a.mov_rm32(Reg::Rcx, Reg::R9, IC_SLOT_OFF_IDX_OFF); // old_len
    a.mov_rm32(Reg::R8, Reg::R9, IC_SLOT_PROTO_OID_OFF); // post_sh
    a.call_abs(turbo_set_prop_ov_trans_fast as *const () as usize);
    a.jmp(c_restore_ret);

    // Cold C-ABI miss
    a.bind_label(c_slow);
    a.sub_ri(Reg::Rsp, SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, SAVE_BYTES + OBJ_BITS_OFF);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, SAVE_BYTES + VAL_BITS_OFF);
    a.mov_rm64(Reg::R9, Reg::Rsp, SAVE_BYTES); // ic_ptr
    a.mov_rm32(Reg::Rcx, Reg::R9, IC_CHUNK_IDX_OFF);
    a.movzx_rm16(Reg::R8, Reg::R9, IC_IC_IDX_OFF);
    a.call_abs(turbo_set_prop_ic_fill as *const () as usize);

    a.bind_label(c_restore_ret);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov_rr(SCRATCH_GPR0, Reg::Rax);
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_xmm_m64(xr, Reg::Rsp, 56 + (i as i32) * 8);
    }
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_rm64(reg, Reg::Rsp, (i as i32) * 8);
    }
    a.add_ri(Reg::Rsp, SAVE_BYTES + LOCAL_BYTES);
    a.ret();

    a.finish()
}

/// Shared register-preserving `GetElemGeneric` IC stub:
/// - Fast path 1: inline `TAG_INT` dense `ObjKind::Array` element load (ZERO register spills, ZERO C-ABI!).
/// - Fast path 2: 4-way self-warming string-key IC (`obj[str_key]`, ZERO register spills, ZERO C-ABI!).
/// - Inputs: `Rbx = vm`, `R12 = objects_ptr`, `R10 = ic_ptr`,
///   `[caller_rsp + OFF_TMP0] = obj_bits`, `[caller_rsp + OFF_TMP1] = key_bits`.
/// - Output: `R10 = result_bits` (or `JIT_EXCEPTION_BITS` on throw), `R12` updated.
/// - Preserves ALL 12 other GPRs and ALL 14 allocatable XMMs!
fn build_get_elem_shared_stub() -> Result<Vec<u8>, String> {
    let mut a = Assembler::with_capacity(768);
    let try_int_arr = a.create_label();
    let is_sym_key = a.create_label();
    let probe_str_sym = a.create_label();
    let hit0 = a.create_label();
    let hit1 = a.create_label();
    let hit2 = a.create_label();
    let hit3 = a.create_label();
    let dispatch_enc = a.create_label();
    let do_absent = a.create_label();
    let do_ov = a.create_label();
    let c_slow = a.create_label();

    const OBJ_BITS_OFF: i32 = 32 + OFF_TMP0;
    const KEY_BITS_OFF: i32 = 32 + OFF_TMP1;
    // Entry: Rsp = F - 8 -> `sub rsp, 24` keeps 16B alignment.
    // [rsp + 0] = ic_ptr, [rsp + 8] = obj_ptr, [rsp + 16] = tmp_ov_idx / sym_flag
    a.sub_ri(Reg::Rsp, 24);
    a.mov_mr64(Reg::Rsp, 0, SCRATCH_GPR0); // save ic_ptr

    // Check `obj` is `TAG_OBJ` and dispatch `TAG_INT` (dense array) vs `TAG_STR`/`TAG_SYM` (4-way IC).
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OBJ_BITS_OFF);
    a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_OBJ_HI);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, KEY_BITS_OFF);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_INT_HI);
    a.jcc(Cc::E, try_int_arr);
    a.cmp32_ri(SCRATCH_GPR0, TAG_SYM_HI);
    a.jcc(Cc::E, is_sym_key);
    a.cmp32_ri(SCRATCH_GPR0, TAG_STR_HI);
    a.jcc(Cc::Ne, c_slow);
    a.mov_mi32(Reg::Rsp, 16, 0); // is_sym = 0
    a.jmp(probe_str_sym);

    a.bind_label(is_sym_key);
    a.mov_mi32(Reg::Rsp, 16, 1); // is_sym = 1

    a.bind_label(probe_str_sym);
    // Validate `ic.gc_runs == vm.heap.total_gc_runs` (Minor & Major GC safe!).
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
    a.cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, STR_ELEM_IC_GC_RUNS_OFF);
    a.jcc(Cc::Ne, c_slow);

    // Compute `obj_ptr = r12 + (oid << 6)`, verify clean non-Proxy object.
    a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, OBJ_BITS_OFF); // zero-extended oid
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12);
    a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
    a.jcc(Cc::Ne, c_slow);
    a.cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Proxy as u8);
    a.jcc(Cc::Ae, c_slow);
    a.mov_mr64(Reg::Rsp, 8, SCRATCH_GPR1); // save obj_ptr

    // Pack `tag = (shape_id as u64) | ((str_or_sym_id as u64) << 32) | (is_sym << 63)` into R10.
    a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, OBJ_SHAPE_OFF);
    a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, KEY_BITS_OFF); // zero-extended str_id / sym_id
    a.cmp32_ri(SCRATCH_GPR1, 0);
    a.jcc(Cc::S, c_slow); // reject >= 0x8000_0000 so bit 63 stays cleanly reserved for is_sym
    a.shl_ri(SCRATCH_GPR1, 32);
    a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.cmp_m32_i(Reg::Rsp, 16, 0);
    let no_sym_bit = a.create_label();
    a.jcc(Cc::E, no_sym_bit);
    a.mov_r_imm64(SCRATCH_GPR1, 1u64 << 63);
    a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.bind_label(no_sym_bit);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // R11 = ic_ptr

    // 4-way unrolled probe!
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, STR_ELEM_IC_TAGS_OFF);
    a.jcc(Cc::E, hit0);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, STR_ELEM_IC_TAGS_OFF + 8);
    a.jcc(Cc::E, hit1);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, STR_ELEM_IC_TAGS_OFF + 16);
    a.jcc(Cc::E, hit2);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, STR_ELEM_IC_TAGS_OFF + 24);
    a.jcc(Cc::E, hit3);
    a.jmp(c_slow);

    a.bind_label(hit0);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, STR_ELEM_IC_ENCS_OFF);
    a.jmp(dispatch_enc);
    a.bind_label(hit1);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, STR_ELEM_IC_ENCS_OFF + 4);
    a.jmp(dispatch_enc);
    a.bind_label(hit2);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, STR_ELEM_IC_ENCS_OFF + 8);
    a.jmp(dispatch_enc);
    a.bind_label(hit3);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, STR_ELEM_IC_ENCS_OFF + 12);

    // R11 = enc (`< 64` => inline byte_off, `u32::MAX` => Absent, else `64 + ov_idx`).
    a.bind_label(dispatch_enc);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, do_absent);
    a.cmp32_ri(SCRATCH_GPR1, 64);
    a.jcc(Cc::Ae, do_ov);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8); // obj_ptr
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR0, SCRATCH_GPR1, 1, 0);
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    // Cached Absent (`enc == u32::MAX`, validated against `ObjKind::Plain` & `vm.ic_valid_epoch`) -> `undefined`!
    a.bind_label(do_absent);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8); // obj_ptr
    a.cmp_m8_i(SCRATCH_GPR0, OBJ_KIND_OFF, ObjKind::Plain as u8);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 0); // ic_ptr
    a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, STR_ELEM_IC_EPOCH_OFF);
    a.cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
    a.jcc(Cc::Ne, c_slow);
    a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    // Overflow own slot: `ov_idx = enc - 64`.
    a.bind_label(do_ov);
    a.sub32_ri(SCRATCH_GPR1, 64);
    a.mov_mr32(Reg::Rsp, 16, SCRATCH_GPR1); // save ov_idx
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 8); // obj_ptr
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_OVERFLOW_OFF);
    a.cmp32_ri(SCRATCH_GPR1, -1);
    a.jcc(Cc::E, c_slow);
    a.shl_ri(SCRATCH_GPR1, 4);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, 16); // ov_idx
    a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    // Inline `TAG_INT` dense `ObjKind::Array` element fast path (ZERO spills, ZERO C-ABI!)
    a.bind_label(try_int_arr);
    a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, OBJ_BITS_OFF); // zero-extended oid
    a.shl_ri(SCRATCH_GPR1, 6);
    a.add_rr(SCRATCH_GPR1, Reg::R12); // obj_ptr
    a.cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Array as u8);
    a.jcc(Cc::Ne, c_slow);
    a.test_m8_i(
        SCRATCH_GPR1,
        OBJ_FLAGS_OFF,
        FLAG_GC_FREE | FLAG_HAS_OWN_META | FLAG_ARGUMENTS,
    );
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF); // arr_id
    a.shl_ri(SCRATCH_GPR1, 4); // * 16 (ArrayHeader)
    a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
    a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0); // &array_headers[arr_id]
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, KEY_BITS_OFF); // zero-ext idx32 (negatives >= 0x8000_0000!)
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
    a.jcc(Cc::Ae, c_slow);
    a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
    a.mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
    a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
    a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.jcc(Cc::E, c_slow);
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    // Cold C-ABI miss: save 7 caller-saved GPRs + 14 XMMs (176 B -> 16B aligned).
    a.bind_label(c_slow);
    const SAVE_BYTES: i32 = 176;
    a.sub_ri(Reg::Rsp, SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, SAVE_BYTES + OBJ_BITS_OFF);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, SAVE_BYTES + KEY_BITS_OFF);
    a.mov_rm64(Reg::Rcx, Reg::Rsp, SAVE_BYTES); // ic_ptr
    a.call_abs(turbo_get_elem_ic_fill as *const () as usize);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov_rr(SCRATCH_GPR0, Reg::Rax);
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_xmm_m64(xr, Reg::Rsp, 56 + (i as i32) * 8);
    }
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_rm64(reg, Reg::Rsp, (i as i32) * 8);
    }
    a.add_ri(Reg::Rsp, SAVE_BYTES + 24);
    a.ret();

    a.finish()
}

/// Shared register-preserving `StrictEq` slow-path stub with **10-cycle inline 24B `JsStr` compare**:
/// - Inputs: `Rbx = vm`, `[caller_rsp + OFF_TMP0] = a_bits`, `[caller_rsp + OFF_TMP1] = b_bits`.
/// - Output: `R10 = 0` (false) or `1` (true); preserves ALL 11 allocatable GPRs & ALL 14 XMMs!
/// - Fast path: when both operands are `TAG_STR` and both `JsStr`s are inline (`tag < 0x98`, i.e.
///   `0..=24B` with zeroed tail bytes — 99.9% of identifiers/enums/keywords/type tags!), compares
///   all three 64-bit words in-register with ZERO C-ABI calls and ZERO register saves!
fn build_strict_eq_shared_stub() -> Result<Vec<u8>, String> {
    let mut a = Assembler::with_capacity(512);
    let ret_false = a.create_label();
    let c_slow = a.create_label();

    const A_OFF: i32 = 32 + OFF_TMP0;
    const B_OFF: i32 = 32 + OFF_TMP1;
    // Entry: Rsp = F - 8 -> `sub rsp, 24` keeps 16B alignment.
    // [rsp + 0] = pA, [rsp + 8] = pB, [rsp + 16] = strings_ptr
    a.sub_ri(Reg::Rsp, 24);

    // Check both operands are `TAG_STR`.
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, A_OFF);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_STR_HI);
    a.jcc(Cc::Ne, c_slow);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, B_OFF);
    a.shr_ri(SCRATCH_GPR0, 48);
    a.cmp32_ri(SCRATCH_GPR0, TAG_STR_HI);
    a.jcc(Cc::Ne, c_slow);

    // Load `strings_ptr = [rbx + VM_STRINGS_PTR_OFF]` (guard non-null).
    a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_STRINGS_PTR_OFF);
    a.test_rr(SCRATCH_GPR1, SCRATCH_GPR1);
    a.jcc(Cc::E, c_slow);
    a.mov_mr64(Reg::Rsp, 16, SCRATCH_GPR1);

    // `pA = strings_ptr + sid_a * 24`; verify inline `tag < 0x98`.
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, A_OFF);
    a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.shl_ri(SCRATCH_GPR1, 1);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.shl_ri(SCRATCH_GPR0, 3);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 16);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.cmp_m8_i(SCRATCH_GPR0, 23, 0x98);
    a.jcc(Cc::Ae, c_slow);
    a.mov_mr64(Reg::Rsp, 0, SCRATCH_GPR0); // save pA

    // `pB = strings_ptr + sid_b * 24`; verify inline `tag < 0x98`.
    a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, B_OFF);
    a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
    a.shl_ri(SCRATCH_GPR1, 1);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.shl_ri(SCRATCH_GPR0, 3);
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 16);
    a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
    a.cmp_m8_i(SCRATCH_GPR0, 23, 0x98);
    a.jcc(Cc::Ae, c_slow);
    a.mov_mr64(Reg::Rsp, 8, SCRATCH_GPR0); // save pB

    // Compare all 3 qwords of the 24-byte canonical inline `JsStr`s!
    a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, 0); // R11 = pA, R10 = pB
    a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 0);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 0);
    a.jcc(Cc::Ne, ret_false);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8);
    a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 8);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 8);
    a.jcc(Cc::Ne, ret_false);
    a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, 8);
    a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 16);
    a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
    a.jcc(Cc::Ne, ret_false);

    a.mov_r_imm32(SCRATCH_GPR0, 1);
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    a.bind_label(ret_false);
    a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
    a.add_ri(Reg::Rsp, 24);
    a.ret();

    // Cold C-ABI fallback for heap/slice/arena strings (>= 25B), f64/i32 (-0.0 === 0), or BigInt.
    a.bind_label(c_slow);
    const SAVE_BYTES: i32 = 176;
    a.sub_ri(Reg::Rsp, SAVE_BYTES);
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_mr64(Reg::Rsp, (i as i32) * 8, reg);
    }
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_m64_xmm(Reg::Rsp, 56 + (i as i32) * 8, xr);
    }
    a.mov_rr(Reg::Rdi, Reg::Rbx);
    a.mov_rm64(Reg::Rsi, Reg::Rsp, SAVE_BYTES + A_OFF);
    a.mov_rm64(Reg::Rdx, Reg::Rsp, SAVE_BYTES + B_OFF);
    a.call_abs(jit_helpers::jit_strict_eq as *const () as usize);
    a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
    a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
    for i in 0..14u8 {
        let xr: Xmm = unsafe { std::mem::transmute(i) };
        a.movsd_xmm_m64(xr, Reg::Rsp, 56 + (i as i32) * 8);
    }
    for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
        a.mov_rm64(reg, Reg::Rsp, (i as i32) * 8);
    }
    a.add_ri(Reg::Rsp, SAVE_BYTES + 24);
    a.ret();

    a.finish()
}

/// GC-epoch-guarded inline cache cell (16 B) for `Op::LoadConstStr` (strings & BigInts).
/// Zero C-ABI calls & zero caller-save clobbers on hit; cold `jit_load_const` miss only on
/// first execution or after a GC cycle increments `vm.heap.total_gc_runs`. Scrubbed on
/// `RequestCheckpoint::restore` so cross-request `StrId`s never leak!
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboConstStrIc {
    pub gc_runs: u64,
    pub val_bits: u64,
}

impl TurboConstStrIc {
    pub const EMPTY: Self = Self {
        gc_runs: u64::MAX,
        val_bits: 0,
    };
}

const _: () = assert!(std::mem::size_of::<TurboConstStrIc>() == 16);

/// Per-chunk pinned IC arenas and lazy deopt plans owned by `TurboEngine` and freed immediately
/// when that chunk is evicted across a `RequestCheckpoint` restore or `proto_epoch` bump!
/// Immutable layout + initialization template for a per-VM contiguous Tier-3 `TurboIcSlab`.
/// All sub-arrays are 8-byte aligned inside a single `Box<[u64]>` addressed via `[Rsp + OFF_IC_BASE]`.
#[derive(Clone, Debug)]
pub struct TurboIcSlabLayout {
    pub total_u64s: usize,
    pub shape_slots: u32,
    pub prop_ic_byte_off: usize,
    pub prop_ic_count: usize,
    pub call_ic_byte_off: usize,
    pub call_ic_count: usize,
    pub str_elem_ic_byte_off: usize,
    pub str_elem_ic_count: usize,
    pub instanceof_ic_byte_off: usize,
    pub instanceof_ic_count: usize,
    pub const_str_ic_byte_off: usize,
    pub const_str_ic_count: usize,
    pub template: Arc<[u64]>,
    pub shape_recipes: Arc<[CanonicalShapeRecipe]>,
}

impl TurboIcSlabLayout {
    #[inline]
    pub fn has_slab(&self) -> bool {
        self.total_u64s > 0
    }
}

/// Per-VM owned contiguous IC + dynamic-shape slab for one compiled Tier-3 chunk.
pub struct TurboIcSlab {
    pub data: Box<[u64]>,
    pub layout: Arc<TurboIcSlabLayout>,
}

impl TurboIcSlab {
    pub fn from_layout(layout: &Arc<TurboIcSlabLayout>) -> Self {
        let data = layout.template.to_vec().into_boxed_slice();
        Self {
            data,
            layout: Arc::clone(layout),
        }
    }

    #[inline]
    pub fn base_ptr(&mut self) -> *mut u8 {
        if self.data.is_empty() {
            std::ptr::null_mut()
        } else {
            self.data.as_mut_ptr() as *mut u8
        }
    }

    #[inline]
    pub fn local_shapes_mut(&mut self) -> &mut [u32] {
        let n = self.layout.shape_slots as usize;
        if n == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr() as *mut u32, n) }
        }
    }

    /// Scrub mutable IC slots inside this slab (preserving monotonic own-property `TurboPropIc`
    /// slots when `scrub_all == false`, or resetting every IC slot on eviction).
    pub fn scrub(&mut self, obj_wm: usize, prefix_intact: bool, scrub_all: bool) {
        if self.data.is_empty() {
            return;
        }
        let base = self.data.as_mut_ptr() as *mut u8;
        let clear_proto = |is_set_ic: bool, slot: &mut TurboPropIcSlot| {
            if scrub_all
                || (is_set_ic && matches!(slot.kind, 3 | 4))
                || (!is_set_ic && matches!(slot.kind, 5 | 6))
                || (matches!(slot.kind, 3 | 4)
                    && (!prefix_intact || (slot.proto_oid as usize) >= obj_wm))
            {
                slot.shape_and_kind = u64::MAX;
                slot.kind = 0;
            }
        };
        if self.layout.prop_ic_count > 0 {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(self.layout.prop_ic_byte_off) as *mut TurboPropIc,
                    self.layout.prop_ic_count,
                )
            };
            for cell in slice.iter_mut() {
                let is_set = (cell.s0.flags & PROP_IC_FLAG_IS_SET) != 0;
                clear_proto(is_set, &mut cell.s0);
                clear_proto(is_set, &mut cell.s1);
            }
        }
        if self.layout.call_ic_count > 0 {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(self.layout.call_ic_byte_off) as *mut TurboCallIc,
                    self.layout.call_ic_count,
                )
            };
            for cell in slice.iter_mut() {
                *cell = TurboCallIc::EMPTY;
            }
        }
        if self.layout.str_elem_ic_count > 0 {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(self.layout.str_elem_ic_byte_off) as *mut TurboStrElemIc,
                    self.layout.str_elem_ic_count,
                )
            };
            for cell in slice.iter_mut() {
                *cell = TurboStrElemIc::EMPTY;
            }
        }
        if self.layout.instanceof_ic_count > 0 {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(self.layout.instanceof_ic_byte_off) as *mut InstanceofIcCell,
                    self.layout.instanceof_ic_count,
                )
            };
            for cell in slice.iter_mut() {
                *cell = InstanceofIcCell::EMPTY;
            }
        }
        if self.layout.const_str_ic_count > 0 {
            let slice = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(self.layout.const_str_ic_byte_off) as *mut TurboConstStrIc,
                    self.layout.const_str_ic_count,
                )
            };
            for cell in slice.iter_mut() {
                *cell = TurboConstStrIc::EMPTY;
            }
        }
    }
}

/// Assembled VM-independent Tier-3 machine code + slab layout + immutable deopt side-table.
pub struct AssembledTurbo {
    pub code: Vec<u8>,
    pub slab_layout: Arc<TurboIcSlabLayout>,
    pub deopt_table: Option<Arc<CompiledDeoptTable>>,
}

/// Compiled Tier-3 function handle + telemetry + per-VM slab & deopt table.
pub struct CompiledTurbo {
    pub func: JitFn,
    pub code_bytes: usize,
    pub slab: TurboIcSlab,
    pub deopt_table: Option<Arc<CompiledDeoptTable>>,
}

/// Assemble an optimized [`TurboFunc`] + [`RegAllocResult`] into VM-independent x86-64 bytes
/// addressing all per-chunk ICs and post-checkpoint shapes through `[Rsp + OFF_IC_BASE]`.
pub fn assemble_to_x64(
    stubs: TurboSharedStubs,
    vm: &Vm,
    func: &TurboFunc,
    ra: &RegAllocResult,
    shape_slot_map: &FxHashMap<u32, u32>,
    shape_recipes: Vec<CanonicalShapeRecipe>,
    use_ckpt_proto_epoch: bool,
) -> Result<AssembledTurbo, String> {
    let mut ic_meta: Vec<(u32, u16, u32, u8)> = Vec::new();
    let mut n_call_ics = 0usize;
    let mut n_str_elem_ics = 0usize;
    let mut n_instanceof_ics = 0usize;
    let mut n_const_str_ics = 0usize;
    for &bb in &ra.block_order {
        for &iid in &func.blocks[bb.idx()].insts {
            match func.insts[iid.idx()].op {
                Op::GetPropGeneric {
                    atom,
                    chunk_idx,
                    ic_idx,
                    ..
                } => {
                    let is_special = matches!(
                        vm.interner.resolve(atom),
                        "length" | "name" | "size" | "lastIndex"
                    );
                    ic_meta.push((
                        chunk_idx,
                        ic_idx,
                        atom.0,
                        if is_special { PROP_IC_FLAG_SPECIAL } else { 0 },
                    ));
                }
                Op::SetPropGeneric {
                    atom,
                    chunk_idx,
                    ic_idx,
                    ..
                } => {
                    let is_special = matches!(
                        vm.interner.resolve(atom),
                        "length" | "name" | "size" | "lastIndex"
                    );
                    ic_meta.push((
                        chunk_idx,
                        ic_idx,
                        atom.0,
                        PROP_IC_FLAG_IS_SET | if is_special { PROP_IC_FLAG_SPECIAL } else { 0 },
                    ));
                }
                Op::CallJs { .. } => n_call_ics += 1,
                Op::GetElemGeneric { .. } => n_str_elem_ics += 1,
                Op::GenericInstanceof { .. } => n_instanceof_ics += 1,
                Op::LoadConstStr { .. } => n_const_str_ics += 1,
                _ => {}
            }
        }
    }

    let shape_slots = shape_recipes.len() as u32;
    let mut off = ((shape_slots as usize) * 4 + 7) & !7;
    let prop_ic_byte_off = off;
    off += ic_meta.len() * std::mem::size_of::<TurboPropIc>();
    let call_ic_byte_off = off;
    off += n_call_ics * std::mem::size_of::<TurboCallIc>();
    let str_elem_ic_byte_off = off;
    off += n_str_elem_ics * std::mem::size_of::<TurboStrElemIc>();
    let instanceof_ic_byte_off = off;
    off += n_instanceof_ics * std::mem::size_of::<InstanceofIcCell>();
    let const_str_ic_byte_off = off;
    off += n_const_str_ics * std::mem::size_of::<TurboConstStrIc>();
    debug_assert_eq!(off % 8, 0);
    let total_u64s = off / 8;

    let mut template_vec = vec![0u64; total_u64s];
    if total_u64s > 0 {
        let base = template_vec.as_mut_ptr() as *mut u8;
        if shape_slots > 0 {
            let shapes =
                unsafe { std::slice::from_raw_parts_mut(base as *mut u32, shape_slots as usize) };
            shapes.fill(u32::MAX);
        }
        if !ic_meta.is_empty() {
            let cells = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(prop_ic_byte_off) as *mut TurboPropIc,
                    ic_meta.len(),
                )
            };
            for (cell, &(cidx, iidx, atom_id, flags)) in cells.iter_mut().zip(&ic_meta) {
                *cell = TurboPropIc::EMPTY;
                cell.s0.chunk_idx = cidx;
                cell.s0.ic_idx = iidx;
                cell.s0.flags = flags;
                cell.atom_id = atom_id;
            }
        }
        if n_call_ics > 0 {
            let cells = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(call_ic_byte_off) as *mut TurboCallIc,
                    n_call_ics,
                )
            };
            cells.fill(TurboCallIc::EMPTY);
        }
        if n_str_elem_ics > 0 {
            let cells = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(str_elem_ic_byte_off) as *mut TurboStrElemIc,
                    n_str_elem_ics,
                )
            };
            cells.fill(TurboStrElemIc::EMPTY);
        }
        if n_instanceof_ics > 0 {
            let cells = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(instanceof_ic_byte_off) as *mut InstanceofIcCell,
                    n_instanceof_ics,
                )
            };
            cells.fill(InstanceofIcCell::EMPTY);
        }
        if n_const_str_ics > 0 {
            let cells = unsafe {
                std::slice::from_raw_parts_mut(
                    base.add(const_str_ic_byte_off) as *mut TurboConstStrIc,
                    n_const_str_ics,
                )
            };
            cells.fill(TurboConstStrIc::EMPTY);
        }
    }

    let slab_layout = Arc::new(TurboIcSlabLayout {
        total_u64s,
        shape_slots,
        prop_ic_byte_off,
        prop_ic_count: ic_meta.len(),
        call_ic_byte_off,
        call_ic_count: n_call_ics,
        str_elem_ic_byte_off,
        str_elem_ic_count: n_str_elem_ics,
        instanceof_ic_byte_off,
        instanceof_ic_count: n_instanceof_ics,
        const_str_ic_byte_off,
        const_str_ic_count: n_const_str_ics,
        template: Arc::from(template_vec),
        shape_recipes: Arc::from(shape_recipes),
    });

    let mut deopt_table_out: Option<Arc<CompiledDeoptTable>> = None;
    let emitter = Emitter::new(
        vm,
        func,
        ra,
        stubs,
        slab_layout.has_slab(),
        use_ckpt_proto_epoch,
        prop_ic_byte_off,
        call_ic_byte_off,
        str_elem_ic_byte_off,
        instanceof_ic_byte_off,
        const_str_ic_byte_off,
        shape_slot_map,
        &mut deopt_table_out,
    );
    let code = emitter.emit()?;
    Ok(AssembledTurbo {
        code,
        slab_layout,
        deopt_table: deopt_table_out,
    })
}

/// Compile an optimized [`TurboFunc`] + [`RegAllocResult`] into executable x86-64 machine code.
pub fn compile_to_x64(
    exec_mem: &mut ExecMem,
    stubs: TurboSharedStubs,
    vm: &Vm,
    func: &TurboFunc,
    ra: &RegAllocResult,
) -> Result<CompiledTurbo, String> {
    let empty_shapes = FxHashMap::default();
    let assembled = assemble_to_x64(stubs, vm, func, ra, &empty_shapes, Vec::new(), false)?;
    let code_bytes = assembled.code.len();
    let ptr = exec_mem
        .emit_code(&assembled.code)
        .map_err(|e| format!("ExecMem emit failed: {e}"))?;
    let slab = TurboIcSlab::from_layout(&assembled.slab_layout);
    let jit_fn: JitFn = unsafe { std::mem::transmute(ptr) };
    Ok(CompiledTurbo {
        func: jit_fn,
        code_bytes,
        slab,
        deopt_table: assembled.deopt_table,
    })
}

struct Emitter<'a> {
    vm: &'a Vm,
    func: &'a TurboFunc,
    ra: &'a RegAllocResult,
    a: Assembler,
    frame_bytes: i32,
    bb_labels: Vec<Label>,
    deopt_labels: Vec<Option<Label>>,
    deopt_canon: Vec<usize>,
    epilogue_lbl: Label,
    epilogue_exc_lbl: Label,
    stubs: TurboSharedStubs,
    has_ic_slab: bool,
    use_ckpt_proto_epoch: bool,
    prop_ic_byte_off: usize,
    ic_cursor: usize,
    call_ic_byte_off: usize,
    call_ic_cursor: usize,
    str_elem_ic_byte_off: usize,
    str_elem_ic_cursor: usize,
    instanceof_ic_byte_off: usize,
    instanceof_ic_cursor: usize,
    const_str_ic_byte_off: usize,
    const_str_ic_cursor: usize,
    shape_slot_map: &'a FxHashMap<u32, u32>,
    deopt_table_out: &'a mut Option<Arc<CompiledDeoptTable>>,
    written_obj_ptrs: FxHashSet<ValueId>,
}

/// Collect all `ObjPtr` SSA values that may be written via `StoreOwnInline`/`StoreOwnOverflow`
/// (propagated backwards across `BlockParam` edges) so read-only `GuardShape`/`ShapeSwitch`
/// sites (e.g. `Math`, `Object`, `Array`, `JSON`, frozen records, prototypes) NEVER reject
/// `FLAG_HAS_OWN_META | FLAG_FROZEN | FLAG_IS_PROTO`!
fn compute_written_obj_ptrs(func: &TurboFunc) -> FxHashSet<ValueId> {
    let mut written: FxHashSet<ValueId> = FxHashSet::default();
    for inst in &func.insts {
        match inst.op {
            Op::StoreOwnInline { obj_ptr, .. } | Op::StoreOwnOverflow { obj_ptr, .. } => {
                written.insert(obj_ptr);
            }
            _ => {}
        }
    }
    if !written.is_empty() {
        let mut changed = true;
        while changed {
            changed = false;
            for bb in &func.blocks {
                let Some(&last_iid) = bb.insts.last() else {
                    continue;
                };
                let mut mark_edge = |target: BlockId, args: ValueRange| {
                    let params = &func.blocks[target.idx()].params;
                    let vals = func.value_list(args);
                    for (&p, &a) in params.iter().zip(vals.iter()) {
                        if written.contains(&p) && written.insert(a) {
                            changed = true;
                        }
                    }
                };
                match func.insts[last_iid.idx()].op {
                    Op::Jump { target, args } => mark_edge(target, args),
                    Op::Branch {
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                        ..
                    } => {
                        mark_edge(then_bb, then_args);
                        mark_edge(else_bb, else_args);
                    }
                    Op::ShapeSwitch {
                        cases,
                        default_bb,
                        default_args,
                        ..
                    } => {
                        for c in func.shape_case_slice(cases) {
                            mark_edge(c.target, c.args);
                        }
                        mark_edge(default_bb, default_args);
                    }
                    _ => {}
                }
            }
        }
    }
    written
}

impl<'a> Emitter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vm: &'a Vm,
        func: &'a TurboFunc,
        ra: &'a RegAllocResult,
        stubs: TurboSharedStubs,
        has_ic_slab: bool,
        use_ckpt_proto_epoch: bool,
        prop_ic_byte_off: usize,
        call_ic_byte_off: usize,
        str_elem_ic_byte_off: usize,
        instanceof_ic_byte_off: usize,
        const_str_ic_byte_off: usize,
        shape_slot_map: &'a FxHashMap<u32, u32>,
        deopt_table_out: &'a mut Option<Arc<CompiledDeoptTable>>,
    ) -> Self {
        let raw_bytes = OFF_SPILLS + (ra.num_spill_slots as i32) * 8;
        // 6 callee-saved pushes = 48 B -> Rsp % 16 == 8.
        // We need `frame_bytes % 16 == 8` so Rsp is 16-byte aligned after `sub rsp, frame_bytes`!
        let mut frame_bytes = (raw_bytes + 7) & !7;
        if frame_bytes % 16 == 0 {
            frame_bytes += 8;
        }
        let est_cap = (func.insts.len() * 24).max(512);
        let mut a = Assembler::with_capacity(est_cap);
        let bb_labels = (0..func.blocks.len()).map(|_| a.create_label()).collect();
        let deopt_labels = vec![None; func.deopts.len()];
        // Canonicalize identical `DeoptState`s (without lazy materialization plans) so multiple
        // guards sharing the exact same `(resume_pc, this_val, vregs)` share ONE cold stub!
        let mut deopt_canon: Vec<usize> = (0..func.deopts.len()).collect();
        let mut seen_deopts: rustc_hash::FxHashMap<(u32, ValueId, Vec<(u16, ValueId)>), usize> =
            rustc_hash::FxHashMap::default();
        for did in 0..func.deopts.len() {
            if func.deopt_mat_plan(DeoptId(did as u32)).is_empty()
                && func.deopt_u32_vregs(DeoptId(did as u32)).is_empty()
            {
                let ds = &func.deopts[did];
                let key = (ds.resume_pc, ds.this_val, ds.vregs.clone());
                let canon = *seen_deopts.entry(key).or_insert(did);
                deopt_canon[did] = canon;
            }
        }
        let epilogue_lbl = a.create_label();
        let epilogue_exc_lbl = a.create_label();
        let written_obj_ptrs = compute_written_obj_ptrs(func);
        Self {
            vm,
            func,
            ra,
            a,
            frame_bytes,
            bb_labels,
            deopt_labels,
            deopt_canon,
            epilogue_lbl,
            epilogue_exc_lbl,
            stubs,
            has_ic_slab,
            use_ckpt_proto_epoch,
            prop_ic_byte_off,
            ic_cursor: 0,
            call_ic_byte_off,
            call_ic_cursor: 0,
            str_elem_ic_byte_off,
            str_elem_ic_cursor: 0,
            instanceof_ic_byte_off,
            instanceof_ic_cursor: 0,
            const_str_ic_byte_off,
            const_str_ic_cursor: 0,
            shape_slot_map,
            deopt_table_out,
            written_obj_ptrs,
        }
    }

    #[inline]
    fn emit_load_ic_ptr(&mut self, dst: Reg, byte_off: usize) {
        self.a.mov_rm64(dst, Reg::Rsp, OFF_IC_BASE);
        if byte_off != 0 {
            self.a.lea(dst, dst, byte_off as i32);
        }
    }

    #[inline]
    fn next_const_str_ic_off(&mut self) -> usize {
        let off = self.const_str_ic_byte_off
            + self.const_str_ic_cursor * std::mem::size_of::<TurboConstStrIc>();
        self.const_str_ic_cursor += 1;
        off
    }

    #[inline]
    fn next_instanceof_ic_off(&mut self) -> usize {
        let off = self.instanceof_ic_byte_off
            + self.instanceof_ic_cursor * std::mem::size_of::<InstanceofIcCell>();
        self.instanceof_ic_cursor += 1;
        off
    }

    #[inline]
    fn next_prop_ic_off(&mut self) -> usize {
        let off = self.prop_ic_byte_off + self.ic_cursor * std::mem::size_of::<TurboPropIc>();
        self.ic_cursor += 1;
        off
    }

    #[inline]
    fn next_call_ic_off(&mut self) -> usize {
        let off = self.call_ic_byte_off + self.call_ic_cursor * std::mem::size_of::<TurboCallIc>();
        self.call_ic_cursor += 1;
        off
    }

    #[inline]
    fn next_str_elem_ic_off(&mut self) -> usize {
        let off = self.str_elem_ic_byte_off
            + self.str_elem_ic_cursor * std::mem::size_of::<TurboStrElemIc>();
        self.str_elem_ic_cursor += 1;
        off
    }

    #[inline]
    fn spill_off(&self, slot: u16) -> i32 {
        OFF_SPILLS + (slot as i32) * 8
    }

    #[inline]
    fn loc_of(&self, v: ValueId) -> Loc {
        if v.is_valid() {
            self.ra.locs[v.idx()]
        } else {
            Loc::None
        }
    }

    #[inline]
    fn deopt_label(&mut self, did: DeoptId) -> Label {
        let canon = self.deopt_canon[did.idx()];
        if let Some(lbl) = self.deopt_labels[canon] {
            lbl
        } else {
            let lbl = self.a.create_label();
            self.deopt_labels[canon] = Some(lbl);
            lbl
        }
    }

    /// Read a GPR-backed value (`Tagged`/`Int32`/`Bool`/`ObjPtr`) into `target`.
    fn load_gpr(&mut self, target: Reg, v: ValueId) {
        match self.loc_of(v) {
            Loc::Gpr(r) => {
                if r != target {
                    self.a.mov_rr(target, r);
                }
            }
            Loc::Spill(slot) => {
                self.a.mov_rm64(target, Reg::Rsp, self.spill_off(slot));
            }
            _ => {
                self.a.xor32_rr(target, target);
            }
        }
    }

    /// Return the GPR holding `v` directly if already in a GPR, else load into `scratch` and return `scratch`.
    fn ensure_gpr(&mut self, v: ValueId, scratch: Reg) -> Reg {
        match self.loc_of(v) {
            Loc::Gpr(r) => r,
            Loc::Spill(slot) => {
                self.a.mov_rm64(scratch, Reg::Rsp, self.spill_off(slot));
                scratch
            }
            _ => {
                self.a.xor32_rr(scratch, scratch);
                scratch
            }
        }
    }

    /// Write `src` GPR into `v`'s assigned location (`Gpr` or `Spill`).
    fn store_gpr(&mut self, v: ValueId, src: Reg) {
        match self.loc_of(v) {
            Loc::Gpr(r) => {
                if r != src {
                    self.a.mov_rr(r, src);
                }
            }
            Loc::Spill(slot) => {
                self.a.mov_mr64(Reg::Rsp, self.spill_off(slot), src);
            }
            Loc::None | Loc::Xmm(_) => {}
        }
    }

    /// Write 32-bit zero-extended `src` GPR into `v`'s location.
    fn store_gpr32(&mut self, v: ValueId, src: Reg) {
        match self.loc_of(v) {
            Loc::Gpr(r) => {
                if r != src {
                    self.a.mov32_rr(r, src);
                }
            }
            Loc::Spill(slot) => {
                // Zero-extend to 64-bit before storing so upper 32 bits of spill slot stay 0!
                self.a.mov32_rr(src, src);
                self.a.mov_mr64(Reg::Rsp, self.spill_off(slot), src);
            }
            Loc::None | Loc::Xmm(_) => {}
        }
    }

    /// Read an XMM-backed `Float64` value into `target`.
    fn load_xmm(&mut self, target: Xmm, v: ValueId) {
        match self.loc_of(v) {
            Loc::Xmm(x) => {
                if x != target {
                    self.a.movsd_rr(target, x);
                }
            }
            Loc::Spill(slot) => {
                self.a
                    .movsd_xmm_m64(target, Reg::Rsp, self.spill_off(slot));
            }
            _ => {
                self.a.xorpd(target, target);
            }
        }
    }

    /// Return the XMM holding `v` directly if in an XMM, else load into `scratch`.
    fn ensure_xmm(&mut self, v: ValueId, scratch: Xmm) -> Xmm {
        match self.loc_of(v) {
            Loc::Xmm(x) => x,
            Loc::Spill(slot) => {
                self.a
                    .movsd_xmm_m64(scratch, Reg::Rsp, self.spill_off(slot));
                scratch
            }
            _ => {
                self.a.xorpd(scratch, scratch);
                scratch
            }
        }
    }

    /// Store `src` XMM into `v`'s assigned location (`Xmm` or `Spill`).
    fn store_xmm(&mut self, v: ValueId, src: Xmm) {
        match self.loc_of(v) {
            Loc::Xmm(x) => {
                if x != src {
                    self.a.movsd_rr(x, src);
                }
            }
            Loc::Spill(slot) => {
                self.a.movsd_m64_xmm(Reg::Rsp, self.spill_off(slot), src);
            }
            Loc::None | Loc::Gpr(_) => {}
        }
    }

    /// Save ALL 7 caller-saved GPRs (so setting up multi-arg C-ABI calls in Rsi/Rdx/Rcx/R8/R9
    /// can NEVER clobber a dying operand still residing in another caller-saved GPR!) plus all
    /// live XMM registers in `mask.xmm_mask`.
    fn save_caller_saved(&mut self, mask: LiveRegMask) {
        for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
            self.a
                .mov_mr64(Reg::Rsp, OFF_CALLER_SAVE + (i as i32) * 8, reg);
        }
        let x = mask.xmm_mask;
        if x != 0 {
            for i in 0..14u8 {
                if (x & (1u16 << i)) != 0 {
                    let xr: Xmm = unsafe { std::mem::transmute(i) };
                    self.a
                        .movsd_m64_xmm(Reg::Rsp, OFF_CALLER_SAVE_XMM + (i as i32) * 8, xr);
                }
            }
        }
    }

    /// Restore all live caller-saved GPRs and XMMs after a C-ABI call (preserving `Rax` unless restored!).
    /// Note: callers that consume `Rax` move `Rax -> SCRATCH_GPR1` BEFORE calling `restore_caller_saved`!
    fn restore_caller_saved(&mut self, mask: LiveRegMask) {
        let g = mask.caller_saved_gprs();
        if g != 0 {
            for (i, &reg) in CALLER_SAVE_GPRS.iter().enumerate() {
                if (g & (1u16 << (reg as u8))) != 0 {
                    self.a
                        .mov_rm64(reg, Reg::Rsp, OFF_CALLER_SAVE + (i as i32) * 8);
                }
            }
        }
        let x = mask.xmm_mask;
        if x != 0 {
            for i in 0..14u8 {
                if (x & (1u16 << i)) != 0 {
                    let xr: Xmm = unsafe { std::mem::transmute(i) };
                    self.a
                        .movsd_xmm_m64(xr, Reg::Rsp, OFF_CALLER_SAVE_XMM + (i as i32) * 8);
                }
            }
        }
    }

    /// Read `v` into `dst` cleanly after `save_caller_saved` (all 7 caller-saved GPRs are
    /// unconditionally saved at `OFF_CALLER_SAVE`, so multi-arg setup can NEVER clobber an operand!).
    fn load_arg_from_saved(&mut self, dst: Reg, v: ValueId, _saved_mask: LiveRegMask) {
        match self.loc_of(v) {
            Loc::Gpr(r) => {
                if let Some(ci) = CALLER_SAVE_GPRS.iter().position(|&cr| cr == r) {
                    self.a
                        .mov_rm64(dst, Reg::Rsp, OFF_CALLER_SAVE + (ci as i32) * 8);
                    return;
                }
                if r != dst {
                    self.a.mov_rr(dst, r);
                }
            }
            Loc::Spill(slot) => {
                self.a.mov_rm64(dst, Reg::Rsp, self.spill_off(slot));
            }
            _ => {
                self.a.xor32_rr(dst, dst);
            }
        }
    }

    /// Emit parallel edge moves transferring `args` into `target`'s `params`.
    fn emit_edge_moves(&mut self, target: BlockId, args: ValueRange) {
        let params = &self.func.blocks[target.idx()].params;
        let arg_vals = self.func.value_list(args);
        if params.is_empty() || arg_vals.is_empty() {
            return;
        }
        let mut moves = Vec::with_capacity(params.len());
        for (&p, &a) in params.iter().zip(arg_vals.iter()) {
            let src = self.loc_of(a);
            let dst = self.loc_of(p);
            let is_xmm = self.func.values[p.idx()].repr.is_xmm();
            moves.push((src, dst, is_xmm));
        }
        let seq = resolve_parallel_moves(&moves);
        for m in seq {
            match m {
                SeqMove::Copy { src, dst, is_xmm } => self.emit_loc_copy(src, dst, is_xmm),
                SeqMove::SaveScratch { src, is_xmm } => {
                    if is_xmm {
                        match src {
                            Loc::Xmm(x) => self.a.movsd_rr(SCRATCH_XMM1, x),
                            Loc::Spill(s) => {
                                self.a
                                    .movsd_xmm_m64(SCRATCH_XMM1, Reg::Rsp, self.spill_off(s));
                            }
                            _ => {}
                        }
                    } else {
                        match src {
                            Loc::Gpr(r) => self.a.mov_rr(SCRATCH_GPR1, r),
                            Loc::Spill(s) => {
                                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, self.spill_off(s));
                            }
                            _ => {}
                        }
                    }
                }
                SeqMove::FromScratch { dst, is_xmm } => {
                    if is_xmm {
                        match dst {
                            Loc::Xmm(x) => self.a.movsd_rr(x, SCRATCH_XMM1),
                            Loc::Spill(s) => {
                                self.a
                                    .movsd_m64_xmm(Reg::Rsp, self.spill_off(s), SCRATCH_XMM1);
                            }
                            _ => {}
                        }
                    } else {
                        match dst {
                            Loc::Gpr(r) => self.a.mov_rr(r, SCRATCH_GPR1),
                            Loc::Spill(s) => {
                                self.a.mov_mr64(Reg::Rsp, self.spill_off(s), SCRATCH_GPR1);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn emit_loc_copy(&mut self, src: Loc, dst: Loc, is_xmm: bool) {
        if src == dst {
            return;
        }
        if is_xmm {
            match (src, dst) {
                (Loc::Xmm(s), Loc::Xmm(d)) => self.a.movsd_rr(d, s),
                (Loc::Spill(ss), Loc::Xmm(d)) => {
                    self.a.movsd_xmm_m64(d, Reg::Rsp, self.spill_off(ss));
                }
                (Loc::Xmm(s), Loc::Spill(ds)) => {
                    self.a.movsd_m64_xmm(Reg::Rsp, self.spill_off(ds), s);
                }
                (Loc::Spill(ss), Loc::Spill(ds)) => {
                    self.a
                        .movsd_xmm_m64(SCRATCH_XMM0, Reg::Rsp, self.spill_off(ss));
                    self.a
                        .movsd_m64_xmm(Reg::Rsp, self.spill_off(ds), SCRATCH_XMM0);
                }
                _ => unreachable!(
                    "emit_loc_copy: invalid XMM bank move {:?} -> {:?}",
                    src, dst
                ),
            }
        } else {
            match (src, dst) {
                (Loc::Gpr(s), Loc::Gpr(d)) => self.a.mov_rr(d, s),
                (Loc::Spill(ss), Loc::Gpr(d)) => {
                    self.a.mov_rm64(d, Reg::Rsp, self.spill_off(ss));
                }
                (Loc::Gpr(s), Loc::Spill(ds)) => {
                    self.a.mov_mr64(Reg::Rsp, self.spill_off(ds), s);
                }
                (Loc::Spill(ss), Loc::Spill(ds)) => {
                    self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, self.spill_off(ss));
                    self.a.mov_mr64(Reg::Rsp, self.spill_off(ds), SCRATCH_GPR0);
                }
                _ => unreachable!(
                    "emit_loc_copy: invalid GPR bank move {:?} -> {:?}",
                    src, dst
                ),
            }
        }
    }

    fn emit(mut self) -> Result<Vec<u8>, String> {
        // ---- Prologue ----
        self.a.push(Reg::Rbx);
        self.a.push(Reg::Rbp);
        self.a.push(Reg::R12);
        self.a.push(Reg::R13);
        self.a.push(Reg::R14);
        self.a.push(Reg::R15);
        self.a.sub_ri(Reg::Rsp, self.frame_bytes);

        // Pin VM pointer & fixed objects_ptr, save entry arguments on stack.
        self.a.mov_rr(Reg::Rbx, Reg::Rdi);
        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        self.a.mov_mr64(Reg::Rsp, OFF_THIS, Reg::Rsi);
        self.a.mov_mr64(Reg::Rsp, OFF_ARGS_PTR, Reg::Rdx);
        self.a.mov32_rr(Reg::Rcx, Reg::Rcx); // zero-extend argc
        self.a.mov_mr64(Reg::Rsp, OFF_ARGC, Reg::Rcx);
        if self.has_ic_slab {
            self.a
                .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_TURBO_IC_BASES_PTR_OFF as i32);
            self.a.mov_rm64(
                SCRATCH_GPR0,
                SCRATCH_GPR0,
                (self.func.chunk_idx as i32) * 8,
            );
            self.a.mov_mr64(Reg::Rsp, OFF_IC_BASE, SCRATCH_GPR0);
        }

        // ---- Emit all blocks in hot-first order ----
        let order = self.ra.block_order.clone();
        for (idx, &bb) in order.iter().enumerate() {
            let next_bb = order.get(idx + 1).copied();
            self.a.bind_label(self.bb_labels[bb.idx()]);
            let insts = self.func.blocks[bb.idx()].insts.clone();
            for iid in insts {
                self.emit_inst(iid, next_bb)?;
            }
        }

        // ---- Shared Epilogue ----
        self.a.bind_label(self.epilogue_lbl);
        self.a.add_ri(Reg::Rsp, self.frame_bytes);
        self.a.pop(Reg::R15);
        self.a.pop(Reg::R14);
        self.a.pop(Reg::R13);
        self.a.pop(Reg::R12);
        self.a.pop(Reg::Rbp);
        self.a.pop(Reg::Rbx);
        self.a.ret();

        // ---- Shared Exception Trampoline (cold) ----
        self.a.enter_cold();
        self.a.bind_label(self.epilogue_exc_lbl);
        self.a.mov_r_imm64(Reg::Rax, JIT_EXCEPTION_BITS);
        self.a.jmp(self.epilogue_lbl);
        self.a.leave_cold();

        // ---- Deduplicated Cold Deopt Stubs ----
        self.emit_cold_deopt_stubs();

        self.a.finish()
    }

    fn deopt_src_of(&self, val_id: ValueId) -> (Repr, DeoptSrcLoc) {
        if !val_id.is_valid() {
            return (Repr::Tagged, DeoptSrcLoc::Undef);
        }
        let repr = self.func.values[val_id.idx()].repr;
        let loc = match self.loc_of(val_id) {
            Loc::Gpr(r) => DeoptSrcLoc::Gpr(r as u8),
            Loc::Xmm(x) => DeoptSrcLoc::Xmm(x as u8),
            Loc::Spill(s) => DeoptSrcLoc::Spill(s),
            Loc::None => DeoptSrcLoc::Undef,
        };
        (repr, loc)
    }

    fn emit_cold_deopt_stubs(&mut self) {
        let has_any = self.deopt_labels.iter().any(|l| l.is_some());
        if !has_any {
            return;
        }
        let frame_regs = self.func.frame_regs as usize;
        let chunk_idx = self.func.chunk_idx as u32;

        self.a.enter_cold();
        let deopt_common = self.a.create_label();
        let mut entries: Vec<CompiledDeoptEntry> = Vec::new();
        let mut any_xmm_used = false;

        for did in 0..self.deopt_labels.len() {
            let Some(lbl) = self.deopt_labels[did] else {
                continue;
            };
            let entry_idx = entries.len() as u32;
            // Ultra-compact 11-byte per-site cold trampoline (`mov r10d, idx; jmp deopt_common`)!
            self.a.bind_label(lbl);
            self.a.mov_r_imm32(SCRATCH_GPR0, entry_idx);
            self.a.jmp(deopt_common);

            let dstate = &self.func.deopts[did];
            let u32_vregs = self.func.deopt_u32_vregs(DeoptId(did as u32));
            let mut vregs = Vec::with_capacity(dstate.vregs.len());
            for &(vreg, val_id) in &dstate.vregs {
                if (vreg as usize) < frame_regs && val_id.is_valid() {
                    let (repr, loc) = self.deopt_src_of(val_id);
                    if matches!(loc, DeoptSrcLoc::Xmm(_)) {
                        any_xmm_used = true;
                    }
                    vregs.push(CompiledDeoptVal {
                        vreg,
                        repr,
                        loc,
                        as_u32: u32_vregs.contains(&vreg),
                    });
                }
            }
            let has_explicit_this = dstate.this_val.is_valid();
            let (this_repr, this_loc) = if has_explicit_this {
                let pair = self.deopt_src_of(dstate.this_val);
                if matches!(pair.1, DeoptSrcLoc::Xmm(_)) {
                    any_xmm_used = true;
                }
                pair
            } else {
                (Repr::Tagged, DeoptSrcLoc::Undef)
            };

            let mat_plan_ir = self.func.deopt_mat_plan(DeoptId(did as u32));
            let (mat_plan, mat_scalars) = if mat_plan_ir.is_empty() {
                (None, Vec::new())
            } else {
                let mut scalar_vals: Vec<ValueId> = Vec::new();
                let mut compiled_objs: Vec<CompiledMatObj> = Vec::with_capacity(mat_plan_ir.len());
                let mut flatten = |mv: DeoptMatVal| -> CompiledMatVal {
                    match mv {
                        DeoptMatVal::Ssa(v) => {
                            let idx = scalar_vals.len() as u32;
                            scalar_vals.push(v);
                            CompiledMatVal::ScalarSlot(idx)
                        }
                        DeoptMatVal::VirtualObj(j) => CompiledMatVal::VirtualObj(j),
                    }
                };
                for obj in mat_plan_ir {
                    let kind = match &obj.kind {
                        VirtualDeoptKind::PlainObject => CompiledMatKind::PlainObject,
                        VirtualDeoptKind::ObjectLiteral {
                            chunk_idx,
                            site_idx,
                            fields,
                            ..
                        } => CompiledMatKind::ObjectLiteral {
                            chunk_idx: *chunk_idx,
                            site_idx: *site_idx,
                            fields: fields.iter().copied().map(&mut flatten).collect(),
                        },
                        VirtualDeoptKind::DenseArray { elems } => CompiledMatKind::DenseArray {
                            elems: elems.iter().copied().map(&mut flatten).collect(),
                        },
                        VirtualDeoptKind::LazyEmptyArray { src } => {
                            CompiledMatKind::LazyEmptyArray {
                                src: flatten(*src),
                            }
                        }
                    };
                    compiled_objs.push(CompiledMatObj {
                        kind,
                        target_vregs: obj.target_vregs.clone(),
                        is_this: obj.is_this,
                    });
                }
                let mut scalars = Vec::with_capacity(scalar_vals.len());
                for &vid in &scalar_vals {
                    let pair = self.deopt_src_of(vid);
                    if matches!(pair.1, DeoptSrcLoc::Xmm(_)) {
                        any_xmm_used = true;
                    }
                    scalars.push(pair);
                }
                let plan = CompiledDeoptMatPlan {
                    objs: compiled_objs,
                    total_scalars: scalars.len(),
                };
                (Some(plan), scalars)
            };

            entries.push(CompiledDeoptEntry {
                resume_pc: dstate.resume_pc,
                this_repr,
                this_loc,
                has_explicit_this,
                vregs,
                mat_plan,
                mat_scalars,
            });
        }

        let table_arc = Arc::new(CompiledDeoptTable {
            chunk_idx,
            frame_regs: self.func.frame_regs,
            entries,
        });
        let table_ptr = Arc::as_ptr(&table_arc) as usize;
        *self.deopt_table_out = Some(table_arc);

        // Shared per-function deopt snapshot & unpacker (~80-150 B total regardless of deopt count!):
        // Layout at `[Rsp + 0..240]`: `gpr_snap[16]` (128 B) + `xmm_snap[14]` (112 B) = 240 B (16B aligned).
        const SNAP_BYTES: i32 = 240;
        const SNAP_GPRS: [Reg; 11] = [
            Reg::Rax,
            Reg::Rcx,
            Reg::Rdx,
            Reg::Rbp,
            Reg::Rsi,
            Reg::Rdi,
            Reg::R8,
            Reg::R9,
            Reg::R13,
            Reg::R14,
            Reg::R15,
        ];
        self.a.bind_label(deopt_common);
        self.a.sub_ri(Reg::Rsp, SNAP_BYTES);
        for &r in &SNAP_GPRS {
            self.a.mov_mr64(Reg::Rsp, (r as i32) * 8, r);
        }
        if any_xmm_used {
            for i in 0..14u8 {
                let xr: Xmm = unsafe { std::mem::transmute(i) };
                self.a.movsd_m64_xmm(Reg::Rsp, 128 + (i as i32) * 8, xr);
            }
        }
        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
        self.a.mov_r_imm64(Reg::Rsi, table_ptr as u64);
        self.a.mov32_rr(Reg::Rdx, SCRATCH_GPR0);
        self.a.mov_rr(Reg::Rcx, Reg::Rsp);
        self.a.lea(Reg::R8, Reg::Rsp, SNAP_BYTES);
        self.a
            .call_abs(turbo_deopt_from_table as *const () as usize);
        self.a.add_ri(Reg::Rsp, SNAP_BYTES);
        self.a.jmp(self.epilogue_lbl);
        self.a.leave_cold();
    }

    /// Emit a C-ABI helper call returning `u64` (checking `JIT_EXCEPTION_BITS` if `can_throw`).
    /// Preserves all live caller-saved GPRs and XMMs from `self.ra.live_across_inst[iid]`.
    fn emit_c_call_raw(
        &mut self,
        iid: InstId,
        res: ValueId,
        fn_addr: usize,
        can_throw: bool,
        setup_args: impl FnOnce(&mut Self, LiveRegMask),
    ) {
        let mask = self
            .ra
            .live_across_inst
            .get(&iid)
            .copied()
            .unwrap_or_default();
        self.save_caller_saved(mask);
        setup_args(self, mask);
        self.a.call_abs(fn_addr);
        // Reload objects_ptr in case helper grew heap beyond fixed mmap cap.
        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
        if can_throw {
            self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
            self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
            self.a.jcc(Cc::E, self.epilogue_lbl);
        }
        // Save return value in SCRATCH_GPR1 before restoring caller-saved regs (which may overwrite Rax!).
        if res.is_valid() {
            self.a.mov_rr(SCRATCH_GPR1, Reg::Rax);
        }
        self.restore_caller_saved(mask);
        if res.is_valid() {
            self.store_gpr(res, SCRATCH_GPR1);
        }
    }

    /// Jump to `dlbl` unless `val` is a primitive that coerces without user code
    /// (`val < TAG_OBJ`). Emits nothing when that is already proven. Clobbers `SCRATCH_GPR1`.
    fn emit_coercible_prim_check(&mut self, val: ValueId, dlbl: Label) {
        if is_known_coercible_prim(self.func, val, &FxHashSet::default()) {
            return;
        }
        self.load_gpr(SCRATCH_GPR1, val);
        self.a.shr_ri(SCRATCH_GPR1, 48);
        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
        self.a.jcc(Cc::Ae, dlbl);
    }

    /// Emit one SSA instruction.
    fn emit_inst(&mut self, iid: InstId, next_bb: Option<BlockId>) -> Result<(), String> {
        let inst = self.func.insts[iid.idx()];
        let res = inst.result;

        match inst.op {
            Op::ConstTagged(bits) => {
                if let Loc::Gpr(r) = self.loc_of(res) {
                    self.a.mov_r_imm64(r, bits);
                } else {
                    self.a.mov_r_imm64(SCRATCH_GPR0, bits);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::ConstI32(i) => {
                if let Loc::Gpr(r) = self.loc_of(res) {
                    if i == 0 {
                        self.a.xor32_rr(r, r);
                    } else {
                        self.a.mov_r_imm32(r, i as u32);
                    }
                } else {
                    self.a.mov_r_imm32(SCRATCH_GPR0, i as u32);
                    self.store_gpr32(res, SCRATCH_GPR0);
                }
            }
            Op::ConstF64(bits) => {
                if bits == 0 {
                    if let Loc::Xmm(x) = self.loc_of(res) {
                        self.a.xorpd(x, x);
                    } else {
                        self.a.xorpd(SCRATCH_XMM0, SCRATCH_XMM0);
                        self.store_xmm(res, SCRATCH_XMM0);
                    }
                } else {
                    self.a.mov_r_imm64(SCRATCH_GPR0, bits);
                    if let Loc::Xmm(x) = self.loc_of(res) {
                        self.a.movq_xmm_r64(x, SCRATCH_GPR0);
                    } else {
                        self.a.movq_xmm_r64(SCRATCH_XMM0, SCRATCH_GPR0);
                        self.store_xmm(res, SCRATCH_XMM0);
                    }
                }
            }
            Op::ConstBool(b) => {
                let imm = u32::from(b);
                if let Loc::Gpr(r) = self.loc_of(res) {
                    if imm == 0 {
                        self.a.xor32_rr(r, r);
                    } else {
                        self.a.mov_r_imm32(r, 1);
                    }
                } else {
                    self.a.mov_r_imm32(SCRATCH_GPR0, imm);
                    self.store_gpr32(res, SCRATCH_GPR0);
                }
            }
            Op::LoadThis => {
                if let Loc::Gpr(r) = self.loc_of(res) {
                    self.a.mov_rm64(r, Reg::Rsp, OFF_THIS);
                } else {
                    self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_THIS);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::LoadConstStr {
                chunk_idx,
                const_idx,
            } => {
                // GC-epoch-cached constant load (inline, 0 C-ABI calls, 0 reg clobbers!).
                let ic_off = self.next_const_str_ic_off();
                let cold_fill = self.a.create_label();
                let done = self.a.create_label();
                self.emit_load_ic_ptr(SCRATCH_GPR1, ic_off);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 0);
                self.a.jcc(Cc::Ne, cold_fill);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 8);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(cold_fill);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, chunk_idx);
                self.a.mov_r_imm32(Reg::Rdx, const_idx);
                self.a
                    .call_abs(jit_helpers::jit_load_const as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.emit_load_ic_ptr(SCRATCH_GPR1, ic_off);
                self.a.mov_mr64(SCRATCH_GPR1, 8, Reg::Rax);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_TOTAL_GC_RUNS_OFF);
                self.a.mov_mr64(SCRATCH_GPR1, 0, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::NewRegExp {
                chunk_idx,
                const_idx,
            } => {
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_load_const as *const () as usize,
                    false,
                    |e, _| {
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.mov_r_imm32(Reg::Rsi, chunk_idx);
                        e.a.mov_r_imm32(Reg::Rdx, const_idx);
                    },
                );
            }
            Op::LoadArg { index } => {
                let oob = self.a.create_label();
                let done = self.a.create_label();
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, OFF_ARGC);
                self.a.cmp32_ri(SCRATCH_GPR0, index as i32);
                self.a.jcc(Cc::Be, oob);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_ARGS_PTR);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, (index as i32) * 8);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(oob);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::LoadGlobal { atom, deopt } => {
                if deopt.is_some() {
                    // 6-instruction inline `vm.global_slots_ptr[atom]` fast path (0 C-ABI calls,
                    // 0 caller-saved clobbers; deopts cleanly if deleted or turned into accessor!).
                    let deopt_lbl = self.deopt_label(deopt);
                    self.a.mov_r_imm32(SCRATCH_GPR0, atom.0);
                    self.a
                        .cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_GLOBAL_SLOTS_LEN_OFF);
                    self.a.jcc(Cc::Ae, deopt_lbl);
                    self.a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_GLOBAL_SLOTS_PTR_OFF);
                    self.a
                        .mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
                    self.a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, deopt_lbl);
                    self.store_gpr(res, SCRATCH_GPR0);
                } else {
                    self.emit_c_call_raw(
                        iid,
                        res,
                        jit_helpers::jit_get_global as *const () as usize,
                        true,
                        |e, _| {
                            e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            e.a.mov_r_imm32(Reg::Rsi, atom.0);
                        },
                    );
                }
            }
            Op::StoreGlobal { atom, val, mode } => {
                match mode {
                    0 => {
                        self.emit_c_call_raw(
                            iid,
                            ValueId::INVALID,
                            jit_helpers::jit_set_global as *const () as usize,
                            false,
                            |e, mask| {
                                e.load_arg_from_saved(Reg::Rdx, val, mask);
                                e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                                e.a.mov_r_imm32(Reg::Rsi, atom.0);
                            },
                        );
                    }
                    1 => {
                        self.emit_c_call_raw(
                            iid,
                            ValueId::INVALID,
                            jit_helpers::jit_define_global_hoist as *const () as usize,
                            false,
                            |e, _| {
                                e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                                e.a.mov_r_imm32(Reg::Rsi, atom.0);
                            },
                        );
                    }
                    _ => {
                        let strict_flag = u32::from(mode == 3);
                        self.emit_c_call_raw(
                            iid,
                            ValueId::INVALID,
                            jit_helpers::jit_set_global_checked as *const () as usize,
                            true,
                            |e, mask| {
                                e.load_arg_from_saved(Reg::Rdx, val, mask);
                                e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                                e.a.mov_r_imm32(Reg::Rsi, atom.0);
                                e.a.mov_r_imm32(Reg::Rcx, strict_flag);
                            },
                        );
                    }
                }
            }
            Op::LoadUpvalue { index } => {
                // Inline 7-instruction hot path for `UpvalueState::Closed` (99.9% of ESM/Zod/Acorn upvalues!),
                // with cold fallback for `UpvalueState::Open(slot)`.
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, (index as i32) * 4);
                self.a.shl_ri(SCRATCH_GPR0, 4); // * 16 (sizeof UpvalueState)
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.cmp_m8_i(SCRATCH_GPR0, 0, 1); // UpvalueState::Closed == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 8);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, index as u32);
                self.a.call_abs(turbo_get_upvalue as *const () as usize);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::StoreUpvalue { index, val } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    turbo_set_upvalue as *const () as usize,
                    false,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rdx, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.mov_r_imm32(Reg::Rsi, index as u32);
                    },
                );
            }
            Op::LoadClosedUpvalue { uv_id } => {
                // Inline 6-instruction hot path for pinned inlined-callee upvalues (`UpvalueState::Closed`)!
                let slow = self.a.create_label();
                let done = self.a.create_label();
                self.a.mov_r_imm64(SCRATCH_GPR0, (uv_id as u64) << 4);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.cmp_m8_i(SCRATCH_GPR0, 0, 1); // UpvalueState::Closed == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 8);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, uv_id);
                self.a
                    .call_abs(turbo_get_closed_upvalue as *const () as usize);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::LoadCalleeUpvalue { closure_ptr, index } => {
                // Inline hot path for dynamic inlined-callee closures (`UpvalueState::Closed == 1`)!
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let pr = self.ensure_gpr(closure_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4); // * 16 (sizeof ClosureHeader)
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a
                    .mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, CHDR_UV_PTR_OFF);
                self.a
                    .mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, (index as i32) * 4);
                self.a.shl_ri(SCRATCH_GPR0, 4); // * 16 (sizeof UpvalueState)
                self.a
                    .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.cmp_m8_i(SCRATCH_GPR0, 0, 1); // UpvalueState::Closed == 1
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, 8);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, closure_ptr, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rdx, index as u32);
                self.a
                    .call_abs(turbo_get_callee_upvalue as *const () as usize);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::StoreCalleeUpvalue {
                closure_ptr,
                index,
                val,
            } => {
                // Inline hot path for `UpvalueState::Closed == 1` (old_marked_upvalues scanned by Minor GC!).
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let pr = self.ensure_gpr(closure_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a
                    .mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, CHDR_UV_PTR_OFF);
                self.a
                    .mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, (index as i32) * 4);
                self.a.shl_ri(SCRATCH_GPR0, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_UPVALUES_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.cmp_m8_i(SCRATCH_GPR0, 0, 1);
                self.a.jcc(Cc::Ne, slow);
                let vr = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_mr64(SCRATCH_GPR0, 8, vr);
                self.a.bind_label(done);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, closure_ptr, mask);
                self.load_arg_from_saved(Reg::Rcx, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rdx, index as u32);
                self.a
                    .call_abs(turbo_set_callee_upvalue as *const () as usize);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GuardI32 { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let check_f64 = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::B, check_f64);
                self.a.jcc(Cc::A, dlbl);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov32_rr(d, vr);
                } else {
                    self.a.mov32_rr(SCRATCH_GPR0, vr);
                    self.store_gpr32(res, SCRATCH_GPR0);
                }
                self.a.bind_label(done);

                // Cold exact-integer IEEE-754 f64 fallback (`3.0` -> `3`, rejects `-0.0`,
                // fractions, `NaN`, `Inf`, and out-of-`i32`-range doubles without deopt storms!).
                self.a.enter_cold();
                self.a.bind_label(check_f64);
                let ok_f64 = self.a.create_label();
                self.a.movq_xmm_r64(SCRATCH_XMM0, vr);
                self.a.cvttsd2si_r32_xmm(SCRATCH_GPR1, SCRATCH_XMM0);
                self.a.cvtsi2sd_xmm_r32(SCRATCH_XMM1, SCRATCH_GPR1);
                self.a.ucomisd(SCRATCH_XMM0, SCRATCH_XMM1);
                self.a.jp(dlbl);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, ok_f64);
                // Reject `-0.0` (sign bit 63 set):
                self.a.test_rr(vr, vr);
                self.a.jcc(Cc::S, dlbl);
                self.a.bind_label(ok_f64);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov32_rr(d, SCRATCH_GPR1);
                } else {
                    self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.store_gpr32(res, SCRATCH_GPR0);
                }
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GuardNumberAsF64 { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let is_f64 = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst_xmm = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::B, is_f64);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::Ae, dlbl);
                self.a.cvtsi2sd_xmm_r32(dst_xmm, vr);
                self.a.jmp(done);
                self.a.bind_label(is_f64);
                self.a.movq_xmm_r64(dst_xmm, vr);
                self.a.bind_label(done);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst_xmm);
                }
            }
            Op::GuardObjPtr { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, dlbl);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov32_rr(dst, vr);
                self.a.shl_ri(dst, 6);
                self.a.add_rr(dst, Reg::R12);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }
            Op::GuardStr { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardRegExpLastIndexZero { obj_val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, obj_val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(turbo_regexp_last_index_is_zero as *const () as usize);
                self.a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::E, dlbl);
            }
            Op::GuardShape {
                obj_ptr,
                shape_id,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                if let Some(&slot) = self.shape_slot_map.get(&shape_id) {
                    self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_IC_BASE);
                    self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, (slot * 4) as i32);
                    self.a.cmp_rm32(SCRATCH_GPR1, pr, OBJ_SHAPE_OFF);
                } else {
                    self.a.cmp_m32_i(pr, OBJ_SHAPE_OFF, shape_id as i32);
                }
                self.a.jcc(Cc::Ne, dlbl);
                // Reject Proxy / exotic objects (>= ObjKind::Proxy) and freed objects.
                // Only reject frozen/own-meta/proto flags when `obj_ptr` is actually written
                // via `StoreOwnInline`/`StoreOwnOverflow` — read-only objects (`Math`, `Object`,
                // `Array`, `JSON`, frozen records, prototypes) have `FLAG_HAS_OWN_META`/`FLAG_FROZEN`
                // and MUST pass read guards without deopting!
                self.a.cmp_m8_i(pr, OBJ_KIND_OFF, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, dlbl);
                let bad_flags = if self.written_obj_ptrs.contains(&obj_ptr) {
                    FLAG_GC_FREE | FLAG_FROZEN | FLAG_HAS_OWN_META | FLAG_IS_PROTO
                } else {
                    FLAG_GC_FREE
                };
                self.a.test_m8_i(pr, OBJ_FLAGS_OFF, bad_flags);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardKind {
                obj_ptr,
                kind,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.cmp_m8_i(pr, OBJ_KIND_OFF, kind);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.test_m8_i(pr, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardDenseArray { obj_ptr, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.cmp_m8_i(pr, OBJ_KIND_OFF, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.test_m8_i(pr, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardArrayLen {
                obj_ptr,
                expected_len,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a
                    .cmp_m32_i(SCRATCH_GPR1, ARR_HDR_LEN_OFF, expected_len as i32);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardProtoEpoch { expected, deopt } => {
                let dlbl = self.deopt_label(deopt);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_PROTO_EPOCH_OFF);
                if self.use_ckpt_proto_epoch {
                    self.a
                        .cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_CKPT_BASE_PROTO_EPOCH_OFF);
                } else {
                    self.a.mov_r_imm64(SCRATCH_GPR1, expected);
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                }
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardExactBits {
                val,
                expected,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_r_imm64(SCRATCH_GPR1, expected);
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardClosureChunk {
                obj_ptr,
                chunk_idx,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.cmp_m8_i(pr, OBJ_KIND_OFF, ObjKind::Closure as u8);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.test_m8_i(pr, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4); // * 16 (sizeof ClosureHeader)
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a
                    .cmp_m32_i(SCRATCH_GPR1, CHDR_CHUNK_IDX_OFF, chunk_idx as i32);
                self.a.jcc(Cc::Ne, dlbl);
            }
            Op::GuardCoerciblePrim { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                self.emit_coercible_prim_check(val, dlbl);
            }
            Op::ToBool { val } => {
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let is_true = self.a.create_label();
                let is_false = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                // Fast check: TAG_PRIM (undefined/null/false -> 0, true -> 1)
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, (TAG_PRIM >> 48) as i32);
                let not_prim = self.a.create_label();
                self.a.jcc(Cc::Ne, not_prim);
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::TRUE.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                self.a.jmp(done);

                self.a.bind_label(not_prim);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                let not_int = self.a.create_label();
                self.a.jcc(Cc::Ne, not_int);
                self.a.test32_rr(vr, vr);
                self.a.setcc_zext(Cc::Ne, SCRATCH_GPR0);
                self.a.jmp(done);

                self.a.bind_label(not_int);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::E, is_true);
                self.a.jmp(slow);

                self.a.bind_label(is_true);
                self.a.mov_r_imm32(SCRATCH_GPR0, 1);
                self.a.jmp(done);

                let _ = is_false;
                self.a.bind_label(done);
                self.store_gpr32(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_is_truthy as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::I32ToF64 { val } => {
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                self.a.cvtsi2sd_xmm_r32(dst, vr);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::U32ToF64 { val } => {
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                self.a.mov32_rr(SCRATCH_GPR0, vr);
                self.a.cvtsi2sd_xmm_r64(dst, SCRATCH_GPR0);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::F64ToI32 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.cvttsd2si_r32_xmm(dst, vx);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::TruncToI32 { val, deopt } => {
                // Exact JS `ToInt32(val)`:
                // 1. TAG_INT -> 2 instructions (`mov32`)
                // 2. Finite in-range `f64` (`< TAG_INT`, cvttsd2si != 0x8000_0000) -> 4 SSE2 insns
                // 3. Out-of-range `f64` (>= 2^31) / NaN / other primitive -> cold `jit_to_i32`!
                // 4. Object, symbol, BigInt -> deopt (checked only on the cold path).
                let try_f64 = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::B, try_f64);
                self.a.jcc(Cc::A, slow);
                self.a.mov32_rr(dst, vr);
                self.a.jmp(done);

                self.a.bind_label(try_f64);
                // 64-bit `cvttsd2si` handles ALL finite floats in `(-2^63, 2^63)` inline in SSE2
                // (including 100% of `>>> 0` results in `[2^31, 2^32 - 1]`!), zero C-ABI bailouts!
                self.a.movq_xmm_r64(SCRATCH_XMM0, vr);
                self.a.cvttsd2si_r64_xmm(SCRATCH_GPR1, SCRATCH_XMM0);
                self.a.mov_r_imm64(SCRATCH_GPR0, i64::MIN as u64);
                self.a.cmp_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.jcc(Cc::E, slow);
                self.a.mov32_rr(dst, SCRATCH_GPR1);

                self.a.bind_label(done);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }

                self.a.enter_cold();
                self.a.bind_label(slow);
                if deopt.is_some() {
                    let dlbl = self.deopt_label(deopt);
                    self.emit_coercible_prim_check(val, dlbl);
                }
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_to_i32 as *const () as usize);
                self.a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                if dst != SCRATCH_GPR0 {
                    self.a.mov32_rr(dst, SCRATCH_GPR0);
                }
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::BoxI32 { val } => {
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov32_rr(dst, vr);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(dst, SCRATCH_GPR1);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }
            Op::BoxF64 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                // Raw SSE2 f64 bits are ALWAYS `< TAG_INT`, zero canonicalization needed!
                self.a.movq_r64_xmm(dst, vx);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }
            Op::BoxBool { val } => {
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov32_rr(dst, vr);
                self.a.add32_ri(dst, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(dst, SCRATCH_GPR1);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }
            Op::BoxObjPtr { obj_ptr } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                if dst != pr {
                    self.a.mov_rr(dst, pr);
                }
                self.a.sub_rr(dst, Reg::R12);
                self.a.shr_ri(dst, 6);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_OBJ);
                self.a.or_rr(dst, SCRATCH_GPR1);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }

            // ---- Unboxed Int32 ALU ----
            Op::AddI32Checked { a, b, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.add32_rr(dst, rhs);
                self.a.jcc(Cc::O, dlbl);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::SubI32Checked { a, b, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let dst = self.prepare_binop_gpr32(res, a, b, false);
                let rhs = self.rhs_binop_gpr32(dst, a, b, false);
                self.a.sub32_rr(dst, rhs);
                self.a.jcc(Cc::O, dlbl);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::MulI32Checked { a, b, deopt } => {
                let dlbl = self.deopt_label(deopt);
                // Compute product into SCRATCH_GPR0 so `a` and `b` stay untouched for BOTH
                // the JS `-0` check (`result == 0 && (a | b) < 0`) AND deopt snapshots!
                self.load_gpr(SCRATCH_GPR0, a);
                let rb = self.ensure_gpr(b, SCRATCH_GPR1);
                self.a.imul32_rr(SCRATCH_GPR0, rb);
                self.a.jcc(Cc::O, dlbl);
                let not_zero = self.a.create_label();
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::Ne, not_zero);
                // Check `(a | b) < 0` using untouched `a`/`b` (product is known 0 here!).
                let ra = self.ensure_gpr(a, SCRATCH_GPR1);
                self.a.mov32_rr(SCRATCH_GPR1, ra);
                let rb2 = self.ensure_gpr(b, SCRATCH_GPR0);
                self.a.or32_rr(SCRATCH_GPR1, rb2);
                self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.jcc(Cc::S, dlbl);
                self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.bind_label(not_zero);
                self.store_gpr32(res, SCRATCH_GPR0);
            }
            Op::ModI32Checked { a, b, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let const_d = if b.is_valid() {
                    let di = self.func.values[b.idx()].def_inst;
                    if di != InstId::INVALID {
                        match self.func.insts[di.idx()].op {
                            Op::ConstI32(d) if d >= 2 => Some(d),
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(d) = const_d {
                    if (d & (d - 1)) == 0 {
                        // Power-of-2 constant divisor: 3 insns on non-negative fast path,
                        // exact `-0` & `i32::MIN` deopt on negative path, ZERO `idiv` / `Rax`/`Rdx`!
                        let mask_imm = d - 1;
                        let is_neg = self.a.create_label();
                        let done = self.a.create_label();
                        self.load_gpr(SCRATCH_GPR0, a);
                        self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.jcc(Cc::S, is_neg);
                        self.a.and32_ri(SCRATCH_GPR0, mask_imm);
                        self.a.jmp(done);
                        self.a.bind_label(is_neg);
                        self.a.neg32(SCRATCH_GPR0);
                        self.a.and32_ri(SCRATCH_GPR0, mask_imm);
                        self.a.jcc(Cc::E, dlbl); // rem == 0 && a < 0 -> -0 deopt!
                        self.a.neg32(SCRATCH_GPR0);
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    } else {
                        // Exact `+2 ULP` IEEE-754 double reciprocal multiply (`d >= 3`):
                        // `1/d + 1.5 ULP <= r_up <= 1/d + 2.5 ULP` guarantees `trunc(a * r_up) == a / d`
                        // for ALL `a in [i32::MIN, i32::MAX]` and ALL `d in [3, i32::MAX]`, with
                        // ZERO `idiv` and ZERO `Rax`/`Rdx` fixed-register clobbers!
                        let recip_bits = (1.0_f64 / (d as f64)).to_bits() + 2;
                        let ok_rem = self.a.create_label();
                        self.load_gpr(SCRATCH_GPR0, a);
                        self.a.cvtsi2sd_xmm_r32(SCRATCH_XMM0, SCRATCH_GPR0);
                        self.a.mov_r_imm64(SCRATCH_GPR1, recip_bits);
                        self.a.movq_xmm_r64(SCRATCH_XMM1, SCRATCH_GPR1);
                        self.a.mulsd(SCRATCH_XMM0, SCRATCH_XMM1);
                        self.a.cvttsd2si_r32_xmm(SCRATCH_GPR1, SCRATCH_XMM0); // q = trunc(a / d)
                        self.a.imul32_rri(SCRATCH_GPR1, SCRATCH_GPR1, d as u32); // q * d
                        self.a.sub32_rr(SCRATCH_GPR0, SCRATCH_GPR1); // rem = a - q * d
                        self.a.jcc(Cc::Ne, ok_rem);
                        // When `rem == 0`, `q * d == a`, so `SCRATCH_GPR1 < 0` iff `a < 0` (`-0` deopt!).
                        self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                        self.a.jcc(Cc::S, dlbl);
                        self.a.bind_label(ok_rem);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    }
                } else {
                    let mask = self
                        .ra
                        .live_across_inst
                        .get(&iid)
                        .copied()
                        .unwrap_or_default();
                    let save_rax = (mask.gpr_mask & (1 << (Reg::Rax as u8))) != 0;
                    let save_rdx = (mask.gpr_mask & (1 << (Reg::Rdx as u8))) != 0;

                    // Load operands into SCRATCH_GPR0 (a) and SCRATCH_GPR1 (b) BEFORE saving Rax/Rdx!
                    self.load_gpr(SCRATCH_GPR0, a);
                    self.load_gpr(SCRATCH_GPR1, b);
                    // Guard b != 0 and !(a == i32::MIN && b == -1)
                    self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, dlbl);
                    let div_ok = self.a.create_label();
                    self.a.cmp32_ri(SCRATCH_GPR1, -1);
                    self.a.jcc(Cc::Ne, div_ok);
                    self.a.cmp32_ri(SCRATCH_GPR0, i32::MIN);
                    self.a.jcc(Cc::E, dlbl);
                    self.a.bind_label(div_ok);

                    if save_rax {
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP0, Reg::Rax);
                    }
                    if save_rdx {
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP1, Reg::Rdx);
                    }
                    self.a.mov32_rr(Reg::Rax, SCRATCH_GPR0);
                    self.a.cdq();
                    self.a.idiv32(SCRATCH_GPR1);
                    // Check `-0`: if rem == 0 && a < 0 -> restore & deopt!
                    self.a.mov32_rr(SCRATCH_GPR1, Reg::Rdx); // rem in SCRATCH_GPR1
                    if save_rax {
                        self.a.mov_rm64(Reg::Rax, Reg::Rsp, OFF_TMP0);
                    }
                    if save_rdx {
                        self.a.mov_rm64(Reg::Rdx, Reg::Rsp, OFF_TMP1);
                    }
                    let ok_rem = self.a.create_label();
                    self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, ok_rem);
                    self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                    self.a.jcc(Cc::S, dlbl);
                    self.a.bind_label(ok_rem);
                    self.store_gpr32(res, SCRATCH_GPR1);
                }
            }
            Op::NegI32Checked { val, deopt } => {
                let dlbl = self.deopt_label(deopt);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.test32_rr(vr, vr);
                self.a.jcc(Cc::E, dlbl); // -0 -> deopt
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov32_rr(dst, vr);
                self.a.neg32(dst);
                self.a.jcc(Cc::O, dlbl);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::AddI32Wrap { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.add32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::SubI32Wrap { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, false);
                let rhs = self.rhs_binop_gpr32(dst, a, b, false);
                self.a.sub32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::MulI32Wrap { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.imul32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::BitAndI32 { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.and32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::BitOrI32 { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.or32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::BitXorI32 { a, b } => {
                let dst = self.prepare_binop_gpr32(res, a, b, true);
                let rhs = self.rhs_binop_gpr32(dst, a, b, true);
                self.a.xor32_rr(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::ShlI32 { a, b } | Op::ShrI32 { a, b } | Op::UshrI32Checked { a, b, .. } => {
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                let save_rcx = (mask.gpr_mask & (1 << (Reg::Rcx as u8))) != 0;
                self.load_gpr(SCRATCH_GPR0, a);
                self.load_gpr(SCRATCH_GPR1, b);
                if save_rcx {
                    self.a.mov_mr64(Reg::Rsp, OFF_TMP0, Reg::Rcx);
                }
                self.a.mov32_rr(Reg::Rcx, SCRATCH_GPR1);
                match inst.op {
                    Op::ShlI32 { .. } => self.a.shl32_cl(SCRATCH_GPR0),
                    Op::ShrI32 { .. } => self.a.sar32_cl(SCRATCH_GPR0),
                    Op::UshrI32Checked { deopt, .. } => {
                        self.a.shr32_cl(SCRATCH_GPR0);
                        if save_rcx {
                            self.a.mov_rm64(Reg::Rcx, Reg::Rsp, OFF_TMP0);
                        }
                        let dlbl = self.deopt_label(deopt);
                        self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.jcc(Cc::S, dlbl);
                        self.store_gpr32(res, SCRATCH_GPR0);
                        return Ok(());
                    }
                    _ => unreachable!(),
                }
                if save_rcx {
                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, OFF_TMP0);
                }
                self.store_gpr32(res, SCRATCH_GPR0);
            }
            Op::UshrI32ToVal { a, b } => {
                // Zero-deopt total `(a as u32) >> (b & 31)` -> `TAG_INT` (`< 2^31`) or `f64` (`>= 2^31`)!
                let is_zero_shift = b.is_valid()
                    && self.func.values[b.idx()].def_inst != InstId::INVALID
                    && matches!(
                        self.func.insts[self.func.values[b.idx()].def_inst.idx()].op,
                        Op::ConstI32(0)
                    );
                self.load_gpr(SCRATCH_GPR0, a);
                if !is_zero_shift {
                    let mask = self
                        .ra
                        .live_across_inst
                        .get(&iid)
                        .copied()
                        .unwrap_or_default();
                    let save_rcx = (mask.gpr_mask & (1 << (Reg::Rcx as u8))) != 0;
                    self.load_gpr(SCRATCH_GPR1, b);
                    if save_rcx {
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP0, Reg::Rcx);
                    }
                    self.a.mov32_rr(Reg::Rcx, SCRATCH_GPR1);
                    self.a.shr32_cl(SCRATCH_GPR0);
                    if save_rcx {
                        self.a.mov_rm64(Reg::Rcx, Reg::Rsp, OFF_TMP0);
                    }
                }
                let as_f64 = self.a.create_label();
                let done = self.a.create_label();
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::S, as_f64);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);
                self.a.bind_label(as_f64);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0); // zero-extend u32 -> positive i64
                self.a.cvtsi2sd_xmm_r64(SCRATCH_XMM0, SCRATCH_GPR0);
                self.a.movq_r64_xmm(SCRATCH_GPR0, SCRATCH_XMM0);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);
            }
            Op::BitNotI32 { val } => {
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.mov32_rr(dst, vr);
                self.a.not32(dst);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::CmpI32 { cc, a, b } => {
                let ra = self.ensure_gpr(a, SCRATCH_GPR0);
                let rb = self.ensure_gpr(b, SCRATCH_GPR1);
                self.a.cmp32_rr(ra, rb);
                let xcc = match cc {
                    IntCc::Eq => Cc::E,
                    IntCc::Ne => Cc::Ne,
                    IntCc::Lt => Cc::L,
                    IntCc::Le => Cc::Le,
                    IntCc::Gt => Cc::G,
                    IntCc::Ge => Cc::Ge,
                    IntCc::Ult => Cc::B,
                    IntCc::Ule => Cc::Be,
                    IntCc::Ugt => Cc::A,
                    IntCc::Uge => Cc::Ae,
                };
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a.setcc_zext(xcc, dst);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }

            // ---- Unboxed Float64 ALU (XMM, 1-2 SSE2 instructions!) ----
            Op::AddF64 { a, b } => {
                let (dst, rhs) = self.prepare_binop_xmm(res, a, b, true);
                self.a.addsd(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::SubF64 { a, b } => {
                let (dst, rhs) = self.prepare_binop_xmm(res, a, b, false);
                self.a.subsd(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::MulF64 { a, b } => {
                let (dst, rhs) = self.prepare_binop_xmm(res, a, b, true);
                self.a.mulsd(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::DivF64 { a, b } => {
                let (dst, rhs) = self.prepare_binop_xmm(res, a, b, false);
                self.a.divsd(dst, rhs);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::NegF64 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                if dst != vx {
                    self.a.movsd_rr(dst, vx);
                }
                self.a.mov_r_imm64(SCRATCH_GPR0, 0x8000_0000_0000_0000);
                self.a.movq_xmm_r64(SCRATCH_XMM1, SCRATCH_GPR0);
                self.a.xorpd(dst, SCRATCH_XMM1);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::SqrtF64 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                self.a.sqrtsd(dst, vx);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::FloorF64 { val } | Op::CeilF64 { val } | Op::TruncF64 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                let mode = match inst.op {
                    Op::FloorF64 { .. } => ROUNDSD_FLOOR,
                    Op::CeilF64 { .. } => ROUNDSD_CEIL,
                    _ => ROUNDSD_TRUNC,
                };
                self.a.roundsd(dst, vx, mode);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::AbsF64 { val } => {
                let vx = self.ensure_xmm(val, SCRATCH_XMM0);
                let dst = match self.loc_of(res) {
                    Loc::Xmm(x) => x,
                    _ => SCRATCH_XMM0,
                };
                if dst != vx {
                    self.a.movsd_rr(dst, vx);
                }
                self.a.mov_r_imm64(SCRATCH_GPR0, 0x7FFF_FFFF_FFFF_FFFF);
                self.a.movq_xmm_r64(SCRATCH_XMM1, SCRATCH_GPR0);
                self.a.andpd(dst, SCRATCH_XMM1);
                if !matches!(self.loc_of(res), Loc::Xmm(_)) {
                    self.store_xmm(res, dst);
                }
            }
            Op::CmpF64 { cc, a, b } => {
                let xa = self.ensure_xmm(a, SCRATCH_XMM0);
                let xb = self.ensure_xmm(b, SCRATCH_XMM1);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                match cc {
                    FloatCc::Gt => {
                        self.a.ucomisd(xa, xb);
                        self.a.setcc_zext(Cc::A, dst);
                    }
                    FloatCc::Ge => {
                        self.a.ucomisd(xa, xb);
                        self.a.setcc_zext(Cc::Ae, dst);
                    }
                    FloatCc::Lt => {
                        // Swap operands: a < b iff b > a (automatically false on NaN!)
                        self.a.ucomisd(xb, xa);
                        self.a.setcc_zext(Cc::A, dst);
                    }
                    FloatCc::Le => {
                        self.a.ucomisd(xb, xa);
                        self.a.setcc_zext(Cc::Ae, dst);
                    }
                    FloatCc::Eq => {
                        self.a.ucomisd(xa, xb);
                        self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                        self.a.setnp_zext(SCRATCH_GPR1);
                        self.a.and32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        if dst != SCRATCH_GPR0 {
                            self.a.mov32_rr(dst, SCRATCH_GPR0);
                        }
                    }
                    FloatCc::Ne => {
                        self.a.ucomisd(xa, xb);
                        self.a.setcc_zext(Cc::Ne, SCRATCH_GPR0);
                        self.a.setp_zext(SCRATCH_GPR1);
                        self.a.or32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        if dst != SCRATCH_GPR0 {
                            self.a.mov32_rr(dst, SCRATCH_GPR0);
                        }
                    }
                }
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }
            }
            Op::StrictEqConstI32 { val, imm, invert } => {
                // Zero-deopt, zero-C-ABI exact JS `val === imm` (or `!==` when `invert`)!
                // Hot path: 1 `cmp` for int hit, 1 `cmp` for any non-f64 miss (int/prim/str/obj)!
                // Cold path: inline SSE2 `ucomisd` for f64 (handles `-0.0 === 0` & `1.0 === 1`!).
                let is_eq = self.a.create_label();
                let cold_f64 = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                let target_bits = TAG_INT | ((imm as u32) as u64);
                self.a.mov_r_imm64(SCRATCH_GPR1, target_bits);
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::E, is_eq);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::B, cold_f64);
                if invert {
                    self.a.mov_r_imm32(dst, 1);
                } else {
                    self.a.xor32_rr(dst, dst);
                }
                self.a.jmp(done);

                self.a.bind_label(is_eq);
                if invert {
                    self.a.xor32_rr(dst, dst);
                } else {
                    self.a.mov_r_imm32(dst, 1);
                }
                self.a.bind_label(done);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr32(res, dst);
                }

                self.a.enter_cold();
                self.a.bind_label(cold_f64);
                // `vr` is a raw IEEE-754 `f64` (`< TAG_INT`)! Note: `vr` is untouched!
                self.a.movq_xmm_r64(SCRATCH_XMM0, vr);
                self.a.mov_r_imm64(SCRATCH_GPR1, (imm as f64).to_bits());
                self.a.movq_xmm_r64(SCRATCH_XMM1, SCRATCH_GPR1);
                self.a.ucomisd(SCRATCH_XMM0, SCRATCH_XMM1);
                if invert {
                    self.a.setcc_zext(Cc::Ne, SCRATCH_GPR0);
                    self.a.setp_zext(SCRATCH_GPR1);
                    self.a.or32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                } else {
                    self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                    self.a.setnp_zext(SCRATCH_GPR1);
                    self.a.and32_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                }
                if dst != SCRATCH_GPR0 {
                    self.a.mov32_rr(dst, SCRATCH_GPR0);
                }
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Generic Tagged JS Ops (Inline Fast Path + Cold Helper) ----
            Op::GenericAdd {
                a,
                b,
                deopt,
                prims_only,
            } => {
                // Fast inline path for i32+i32 -> i32 (no overflow); cold C-ABI `jit_add` otherwise!
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let ra = self.ensure_gpr(a, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, ra);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                let rb = self.ensure_gpr(b, SCRATCH_GPR1);
                let ra2 = self.ensure_gpr(a, SCRATCH_GPR0);
                // Save ra in SCRATCH_GPR0 if rb took SCRATCH_GPR1
                if ra2 != SCRATCH_GPR0 {
                    self.a.mov_rr(SCRATCH_GPR0, ra2);
                }
                self.a.mov_rr(SCRATCH_GPR1, rb);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::Ne, slow);
                let rb2 = self.ensure_gpr(b, SCRATCH_GPR1);
                self.a.add32_rr(SCRATCH_GPR0, rb2);
                self.a.jcc(Cc::O, slow);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                if prims_only {
                    let dlbl = self.deopt_label(deopt);
                    self.emit_coercible_prim_check(a, dlbl);
                    self.emit_coercible_prim_check(b, dlbl);
                }
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, a, mask);
                self.load_arg_from_saved(Reg::Rdx, b, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.call_abs(jit_helpers::jit_add as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GenericSub { a, b }
            | Op::GenericMul { a, b }
            | Op::GenericDiv { a, b }
            | Op::GenericMod { a, b } => {
                let addr = match inst.op {
                    Op::GenericSub { .. } => jit_helpers::jit_sub as *const () as usize,
                    Op::GenericMul { .. } => jit_helpers::jit_mul as *const () as usize,
                    Op::GenericDiv { .. } => jit_helpers::jit_div as *const () as usize,
                    _ => jit_helpers::jit_mod as *const () as usize,
                };
                self.emit_c_call_raw(iid, res, addr, true, |e, mask| {
                    e.load_arg_from_saved(Reg::Rsi, a, mask);
                    e.load_arg_from_saved(Reg::Rdx, b, mask);
                    e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                });
            }
            Op::GenericNeg { val } => {
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_neg_slow as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::GenericNot { val } => {
                // Zero-C-ABI inline JS `!val` for TAG_PRIM, TAG_INT, TAG_OBJ, and inline TAG_STR;
                // cold `jit_is_truthy` fallback ONLY for f64 / heap string / BigInt / Symbol!
                let not_prim = self.a.create_label();
                let not_int = self.a.create_label();
                let not_obj = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);

                self.a.cmp32_ri(SCRATCH_GPR1, TAG_PRIM_HI);
                self.a.jcc(Cc::Ne, not_prim);
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::TRUE.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.setcc_zext(Cc::Ne, SCRATCH_GPR0);
                self.a.add32_ri(SCRATCH_GPR0, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                self.a.bind_label(not_prim);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::Ne, not_int);
                self.a.test32_rr(vr, vr);
                self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                self.a.add32_ri(SCRATCH_GPR0, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                self.a.bind_label(not_int);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, not_obj);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                self.a.jmp(done);

                self.a.bind_label(not_obj);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                // Inline `JsStr` tag check: `0x80` = empty string (`true`), `< 0x98 && != 0x80` = non-empty (`false`).
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.shl_ri(SCRATCH_GPR0, 1);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shl_ri(SCRATCH_GPR1, 3);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::E, slow);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.movzx_rm8(SCRATCH_GPR1, SCRATCH_GPR1, 23);
                self.a.cmp32_ri(SCRATCH_GPR1, 0x98);
                self.a.jcc(Cc::Ae, slow);
                self.a.cmp32_ri(SCRATCH_GPR1, 0x80);
                self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                self.a.add32_ri(SCRATCH_GPR0, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);

                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_is_truthy as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
                self.a.xor32_ri(SCRATCH_GPR0, 1);
                self.a.add32_ri(SCRATCH_GPR0, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GenericTypeof { val } => {
                // Zero-C-ABI inline x86-64 `typeof val` via `vm.typeof_str_bits[0..8]`!
                // Cold `jit_typeof` fallback ONLY for `ObjKind::Proxy`!
                let is_obj = self.a.create_label();
                let is_str = self.a.create_label();
                let is_num = self.a.create_label();
                let is_prim = self.a.create_label();
                let is_sym = self.a.create_label();
                let is_bigint = self.a.create_label();
                let proxy_slow = self.a.create_label();
                let load_tbl = self.a.create_label();
                let done = self.a.create_label();

                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);

                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::E, is_obj);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                self.a.jcc(Cc::E, is_str);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_PRIM_HI);
                self.a.jcc(Cc::B, is_num);
                self.a.jcc(Cc::E, is_prim);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_SYM_HI);
                self.a.jcc(Cc::E, is_sym);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_BIGINT_HI);
                self.a.jcc(Cc::E, is_bigint);
                self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_obj);
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a
                    .movzx_rm8_sib(SCRATCH_GPR1, Reg::R12, SCRATCH_GPR1, 1, OBJ_KIND_OFF);
                self.a.cmp32_ri(SCRATCH_GPR1, ObjKind::Proxy as i32);
                self.a.jcc(Cc::E, proxy_slow);
                self.a.sub32_ri(SCRATCH_GPR1, ObjKind::Closure as i32);
                self.a.cmp32_ri(SCRATCH_GPR1, 2);
                self.a.mov_r_imm32(SCRATCH_GPR0, 1); // "object"
                self.a.mov_r_imm32(SCRATCH_GPR1, 7); // "function"
                self.a.cmovcc(Cc::Be, SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_str);
                self.a.mov_r_imm32(SCRATCH_GPR0, 4);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_num);
                self.a.mov_r_imm32(SCRATCH_GPR0, 3);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_prim);
                // 0 -> 0 ("undefined"), 1 -> 1 ("object"), 2/3 -> 2 ("boolean")!
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.cmp32_ri(SCRATCH_GPR1, 2);
                self.a.mov_r_imm32(SCRATCH_GPR0, 2);
                self.a.cmovcc(Cc::B, SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_sym);
                self.a.mov_r_imm32(SCRATCH_GPR0, 5);
                self.a.jmp(load_tbl);

                self.a.bind_label(is_bigint);
                self.a.mov_r_imm32(SCRATCH_GPR0, 6);

                self.a.bind_label(load_tbl);
                self.a.mov_rm64_sib(
                    SCRATCH_GPR0,
                    Reg::Rbx,
                    SCRATCH_GPR0,
                    8,
                    VM_TYPEOF_STR_BITS_OFF,
                );

                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(proxy_slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_typeof as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::IsNumberPred { val, pred } => {
                // Pure inline `Number.isInteger`/`isSafeInteger`/`isNaN`/`isFinite` -> `Repr::Bool` (0 or 1)!
                // 5-8 insns, ZERO C-ABI calls, ZERO caller-save register clobbers!
                let ret_false = self.a.create_label();
                let ret_true = self.a.create_label();
                let done = self.a.create_label();
                self.load_gpr(SCRATCH_GPR0, val);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                match pred {
                    crate::ir::NumPred::IsNaN => {
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::Ae, ret_false);
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x7FFF_FFFF_FFFF_FFFF);
                        self.a.and_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x7FF0_0000_0000_0000);
                        self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.setcc_zext(Cc::A, SCRATCH_GPR0);
                        self.a.jmp(done);
                        self.a.bind_label(ret_false);
                        self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    }
                    crate::ir::NumPred::IsFinite => {
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::E, ret_true);
                        self.a.jcc(Cc::A, ret_false);
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x7FF0_0000_0000_0000);
                        self.a.and_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.setcc_zext(Cc::Ne, SCRATCH_GPR0);
                        self.a.jmp(done);
                        self.a.bind_label(ret_true);
                        self.a.mov_r_imm32(SCRATCH_GPR0, 1);
                        self.a.jmp(done);
                        self.a.bind_label(ret_false);
                        self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    }
                    crate::ir::NumPred::IsInteger => {
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::E, ret_true);
                        self.a.jcc(Cc::A, ret_false);
                        self.a.movq_xmm_r64(SCRATCH_XMM0, SCRATCH_GPR0);
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x7FF0_0000_0000_0000);
                        self.a.and_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jcc(Cc::E, ret_false); // Inf or NaN
                        self.a.roundsd(SCRATCH_XMM1, SCRATCH_XMM0, 3); // trunc toward 0
                        self.a.ucomisd(SCRATCH_XMM0, SCRATCH_XMM1);
                        self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                        self.a.jmp(done);
                        self.a.bind_label(ret_true);
                        self.a.mov_r_imm32(SCRATCH_GPR0, 1);
                        self.a.jmp(done);
                        self.a.bind_label(ret_false);
                        self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    }
                    crate::ir::NumPred::IsSafeInteger => {
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::E, ret_true);
                        self.a.jcc(Cc::A, ret_false);
                        self.a.movq_xmm_r64(SCRATCH_XMM0, SCRATCH_GPR0);
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x7FFF_FFFF_FFFF_FFFF);
                        self.a.and_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        // 9007199254740991.0_f64.to_bits() == 0x433F_FFFF_FFFF_FFFF (rejects >2^53-1, Inf, NaN!)
                        self.a.mov_r_imm64(SCRATCH_GPR1, 0x433F_FFFF_FFFF_FFFF);
                        self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jcc(Cc::A, ret_false);
                        self.a.roundsd(SCRATCH_XMM1, SCRATCH_XMM0, 3);
                        self.a.ucomisd(SCRATCH_XMM0, SCRATCH_XMM1);
                        self.a.setcc_zext(Cc::E, SCRATCH_GPR0);
                        self.a.jmp(done);
                        self.a.bind_label(ret_true);
                        self.a.mov_r_imm32(SCRATCH_GPR0, 1);
                        self.a.jmp(done);
                        self.a.bind_label(ret_false);
                        self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);
                    }
                }
            }
            Op::IsTypeof { val, tag, negate } => {
                // Fused `typeof val === "<tag>"` / `!== "<tag>"` -> raw `Repr::Bool` (0 or 1)!
                // 3-4 branchless x86 insns for all 6 primitive tags; inline `ObjKind` check +
                // cold `Proxy` fallback for `Object`/`Function` (zero caller-save clobber!).
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                let direct_dst = match self.loc_of(res) {
                    Loc::Gpr(d) if d != vr => Some(d),
                    _ => None,
                };
                match tag {
                    TypeofTag::Number => {
                        self.a.mov_rr(SCRATCH_GPR1, vr);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_PRIM_HI);
                        let dst = direct_dst.unwrap_or(SCRATCH_GPR0);
                        self.a.setcc_zext(if negate { Cc::Ae } else { Cc::B }, dst);
                        if direct_dst.is_none() {
                            self.store_gpr32(res, dst);
                        }
                    }
                    TypeofTag::String | TypeofTag::Symbol | TypeofTag::BigInt => {
                        let hi = match tag {
                            TypeofTag::String => TAG_STR_HI,
                            TypeofTag::Symbol => TAG_SYM_HI,
                            _ => TAG_BIGINT_HI,
                        };
                        self.a.mov_rr(SCRATCH_GPR1, vr);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, hi);
                        let dst = direct_dst.unwrap_or(SCRATCH_GPR0);
                        self.a.setcc_zext(if negate { Cc::Ne } else { Cc::E }, dst);
                        if direct_dst.is_none() {
                            self.store_gpr32(res, dst);
                        }
                    }
                    TypeofTag::Undefined => {
                        self.a.mov_r_imm64(SCRATCH_GPR1, Value::UNDEFINED.bits());
                        self.a.cmp_rr(vr, SCRATCH_GPR1);
                        let dst = direct_dst.unwrap_or(SCRATCH_GPR0);
                        self.a.setcc_zext(if negate { Cc::Ne } else { Cc::E }, dst);
                        if direct_dst.is_none() {
                            self.store_gpr32(res, dst);
                        }
                    }
                    TypeofTag::Boolean => {
                        self.a.mov_rr(SCRATCH_GPR1, vr);
                        self.a.and_ri(SCRATCH_GPR1, -2);
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                        self.a.cmp_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        let dst = direct_dst.unwrap_or(SCRATCH_GPR0);
                        self.a.setcc_zext(if negate { Cc::Ne } else { Cc::E }, dst);
                        if direct_dst.is_none() {
                            self.store_gpr32(res, dst);
                        }
                    }
                    TypeofTag::Function => {
                        let not_obj = self.a.create_label();
                        let proxy_slow = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rr(SCRATCH_GPR1, vr);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, not_obj);
                        self.a.mov32_rr(SCRATCH_GPR1, vr);
                        self.a.shl_ri(SCRATCH_GPR1, 6);
                        self.a
                            .movzx_rm8_sib(SCRATCH_GPR1, Reg::R12, SCRATCH_GPR1, 1, OBJ_KIND_OFF);
                        self.a.cmp32_ri(SCRATCH_GPR1, ObjKind::Proxy as i32);
                        self.a.jcc(Cc::E, proxy_slow);
                        self.a.sub32_ri(SCRATCH_GPR1, ObjKind::Closure as i32);
                        self.a.cmp32_ri(SCRATCH_GPR1, 2);
                        self.a
                            .setcc_zext(if negate { Cc::A } else { Cc::Be }, SCRATCH_GPR0);
                        self.a.jmp(done);

                        self.a.bind_label(not_obj);
                        self.a.mov_r_imm32(SCRATCH_GPR0, u32::from(negate));
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);

                        self.a.enter_cold();
                        self.a.bind_label(proxy_slow);
                        let mask = self
                            .ra
                            .live_across_inst
                            .get(&iid)
                            .copied()
                            .unwrap_or_default();
                        self.save_caller_saved(mask);
                        self.load_arg_from_saved(Reg::Rsi, val, mask);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(jit_helpers::jit_typeof as *const () as usize);
                        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                        // Index 7 in `vm.typeof_str_bits` is `"function"`.
                        self.a
                            .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_TYPEOF_STR_BITS_OFF + 7 * 8);
                        self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                        self.a
                            .setcc_zext(if negate { Cc::Ne } else { Cc::E }, SCRATCH_GPR0);
                        self.restore_caller_saved(mask);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                    TypeofTag::Object => {
                        let not_obj = self.a.create_label();
                        let is_null = self.a.create_label();
                        let proxy_slow = self.a.create_label();
                        let done = self.a.create_label();
                        self.a.mov_rr(SCRATCH_GPR1, vr);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, not_obj);
                        self.a.mov32_rr(SCRATCH_GPR1, vr);
                        self.a.shl_ri(SCRATCH_GPR1, 6);
                        self.a
                            .movzx_rm8_sib(SCRATCH_GPR1, Reg::R12, SCRATCH_GPR1, 1, OBJ_KIND_OFF);
                        self.a.cmp32_ri(SCRATCH_GPR1, ObjKind::Proxy as i32);
                        self.a.jcc(Cc::E, proxy_slow);
                        self.a.sub32_ri(SCRATCH_GPR1, ObjKind::Closure as i32);
                        self.a.cmp32_ri(SCRATCH_GPR1, 2);
                        self.a
                            .setcc_zext(if negate { Cc::Be } else { Cc::A }, SCRATCH_GPR0);
                        self.a.jmp(done);

                        self.a.bind_label(not_obj);
                        self.a.mov_r_imm64(SCRATCH_GPR1, Value::NULL.bits());
                        self.a.cmp_rr(vr, SCRATCH_GPR1);
                        self.a.jcc(Cc::E, is_null);
                        self.a.mov_r_imm32(SCRATCH_GPR0, u32::from(negate));
                        self.a.jmp(done);

                        self.a.bind_label(is_null);
                        self.a.mov_r_imm32(SCRATCH_GPR0, u32::from(!negate));
                        self.a.bind_label(done);
                        self.store_gpr32(res, SCRATCH_GPR0);

                        self.a.enter_cold();
                        self.a.bind_label(proxy_slow);
                        let mask = self
                            .ra
                            .live_across_inst
                            .get(&iid)
                            .copied()
                            .unwrap_or_default();
                        self.save_caller_saved(mask);
                        self.load_arg_from_saved(Reg::Rsi, val, mask);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        self.a
                            .call_abs(jit_helpers::jit_typeof as *const () as usize);
                        self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                        // Index 1 in `vm.typeof_str_bits` is `"object"`.
                        self.a
                            .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_TYPEOF_STR_BITS_OFF + 8);
                        self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                        self.a
                            .setcc_zext(if negate { Cc::Ne } else { Cc::E }, SCRATCH_GPR0);
                        self.restore_caller_saved(mask);
                        self.a.jmp(done);
                        self.a.leave_cold();
                    }
                }
            }
            Op::GenericBitAnd { a, b }
            | Op::GenericBitOr { a, b }
            | Op::GenericBitXor { a, b }
            | Op::GenericShl { a, b }
            | Op::GenericShr { a, b }
            | Op::GenericUshr { a, b } => {
                let kind: u32 = match inst.op {
                    Op::GenericBitAnd { .. } => 0,
                    Op::GenericBitOr { .. } => 1,
                    Op::GenericBitXor { .. } => 2,
                    Op::GenericShl { .. } => 3,
                    Op::GenericShr { .. } => 4,
                    _ => 5,
                };
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_bit_op as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, a, mask);
                        e.load_arg_from_saved(Reg::Rdx, b, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.mov_r_imm32(Reg::Rcx, kind);
                    },
                );
            }
            Op::GenericBitNot { val } => {
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_bit_not as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::GenericIncDec { val, delta } => {
                let addr = if delta == 0 {
                    jit_helpers::jit_to_numeric as *const () as usize
                } else {
                    jit_helpers::jit_inc_dec as *const () as usize
                };
                self.emit_c_call_raw(iid, res, addr, true, |e, mask| {
                    e.load_arg_from_saved(Reg::Rsi, val, mask);
                    e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    e.a.mov_r_imm32(Reg::Rdx, delta as u32);
                });
            }
            Op::GenericStrictEq { a, b, .. } | Op::GenericStrictNeq { a, b, .. } => {
                let is_neq = matches!(inst.op, Op::GenericStrictNeq { .. });
                // Fast-path 1: comparison against singleton `TAG_PRIM` constant (`undefined`/`null`/
                // `true`/`false`) is exact 64-bit equality — 0 branches to slow, 0 calls!
                let singleton_prim = |v: ValueId| -> Option<u64> {
                    let di = self.func.values[v.idx()].def_inst;
                    if di == InstId::INVALID {
                        return None;
                    }
                    if let Op::ConstTagged(bits) = self.func.insts[di.idx()].op {
                        if bits == Value::UNDEFINED.bits()
                            || bits == Value::NULL.bits()
                            || bits == Value::TRUE.bits()
                            || bits == Value::FALSE.bits()
                        {
                            return Some(bits);
                        }
                    }
                    None
                };
                // Fast-path 1b: comparison against any globally interned `<= STR_INTERN_MAX_LEN` (24B)
                // string constant (`LoadConstStr` or `ConstTagged`) is ALSO exact 64-bit equality
                // (every JS-visible string `<= 24B` has a unique canonical `StrId` — zero stub calls!).
                let is_interned_str_const = |v: ValueId| -> bool {
                    let di = self.func.values[v.idx()].def_inst;
                    if di == InstId::INVALID {
                        return false;
                    }
                    match self.func.insts[di.idx()].op {
                        Op::LoadConstStr {
                            chunk_idx,
                            const_idx,
                        } => self
                            .vm
                            .program
                            .chunks
                            .get(chunk_idx as usize)
                            .and_then(|c| c.consts.get(const_idx as usize))
                            .is_some_and(|k| match k {
                                kodra_bytecode::Constant::Str(s) => s.len() <= STR_INTERN_MAX_LEN,
                                _ => false,
                            }),
                        Op::ConstTagged(bits) => Value::from_bits(bits).as_str_id().is_some_and(|sid| {
                            self.vm
                                .heap
                                .strings
                                .get(sid as usize)
                                .is_some_and(|s| s.len() <= STR_INTERN_MAX_LEN)
                        }),
                        _ => false,
                    }
                };
                if let Some((other, prim_bits)) = singleton_prim(b)
                    .map(|p| (a, p))
                    .or_else(|| singleton_prim(a).map(|p| (b, p)))
                {
                    let eq_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    let vr = self.ensure_gpr(other, SCRATCH_GPR0);
                    self.a.mov_r_imm64(SCRATCH_GPR1, prim_bits);
                    self.a.cmp_rr(vr, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, eq_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        },
                    );
                    self.a.jmp(done);
                    self.a.bind_label(eq_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::FALSE.bits()
                        } else {
                            Value::TRUE.bits()
                        },
                    );
                    self.a.bind_label(done);
                    self.store_gpr(res, SCRATCH_GPR0);
                } else if is_interned_str_const(b) || is_interned_str_const(a) {
                    let eq_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    let ra = self.ensure_gpr(a, SCRATCH_GPR0);
                    let rb = self.ensure_gpr(b, SCRATCH_GPR1);
                    self.a.cmp_rr(ra, rb);
                    self.a.jcc(Cc::E, eq_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        },
                    );
                    self.a.jmp(done);
                    self.a.bind_label(eq_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::FALSE.bits()
                        } else {
                            Value::TRUE.bits()
                        },
                    );
                    self.a.bind_label(done);
                    self.store_gpr(res, SCRATCH_GPR0);
                } else {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_gpr(SCRATCH_GPR0, a);
                    self.load_gpr(SCRATCH_GPR1, b);
                    let not_eq = self.a.create_label();
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, not_eq);
                    // Bits equal: only NaN (`< TAG_INT`) is `!==` itself!
                    self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::B, slow);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::FALSE.bits()
                        } else {
                            Value::TRUE.bits()
                        },
                    );
                    self.a.jmp(done);

                    self.a.bind_label(not_eq);
                    // Bits unequal: if both `>= TAG_INT` and NEITHER is `TAG_STR` (or `TAG_BIGINT`), strictly unequal!
                    self.a.shr_ri(SCRATCH_GPR0, 48);
                    self.a.cmp32_ri(SCRATCH_GPR0, TAG_INT_HI);
                    self.a.jcc(Cc::B, slow);
                    self.a.cmp32_ri(SCRATCH_GPR0, TAG_STR_HI);
                    self.a.jcc(Cc::E, slow);
                    self.a.cmp32_ri(SCRATCH_GPR0, (kodra_vm::TAG_BIGINT >> 48) as i32);
                    self.a.jcc(Cc::E, slow);
                    self.a.shr_ri(SCRATCH_GPR1, 48);
                    self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                    self.a.jcc(Cc::B, slow);
                    self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                    self.a.jcc(Cc::E, slow);
                    self.a.cmp32_ri(SCRATCH_GPR1, (kodra_vm::TAG_BIGINT >> 48) as i32);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        },
                    );
                    self.a.bind_label(done);
                    self.store_gpr(res, SCRATCH_GPR0);

                    // Ultra-compact cold thunk calling shared register-preserving `strict_eq_stub`
                    // (10-cycle inline 24B `JsStr` compare, 0 per-site caller-save spills!).
                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    self.load_gpr(SCRATCH_GPR0, a);
                    self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR0);
                    self.load_gpr(SCRATCH_GPR0, b);
                    self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR0);
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, self.stubs.strict_eq_stub as u64);
                    self.a.call_r(SCRATCH_GPR1);
                    if is_neq {
                        self.a.xor32_ri(SCRATCH_GPR0, 1);
                    }
                    self.a.add32_ri(SCRATCH_GPR0, 2);
                    self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                    self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
            }
            Op::GenericEq { a, b } | Op::GenericNeq { a, b } => {
                let is_neq = matches!(inst.op, Op::GenericNeq { .. });
                // ECMA-262 §7.2.14: `x == null` / `x == undefined` is true iff `x` is `NULL` or
                // `UNDEFINED`, i.e. `(x ^ TAG_PRIM) <= 1` — 0 C-ABI calls, 0 caller-save spills!
                let is_nullish_const = |v: ValueId| -> bool {
                    let di = self.func.values[v.idx()].def_inst;
                    di != InstId::INVALID
                        && matches!(
                            self.func.insts[di.idx()].op,
                            Op::ConstTagged(bits)
                                if bits == Value::UNDEFINED.bits() || bits == Value::NULL.bits()
                        )
                };
                if is_nullish_const(b) || is_nullish_const(a) {
                    let other = if is_nullish_const(b) { a } else { b };
                    let nullish_lbl = self.a.create_label();
                    let done = self.a.create_label();
                    self.load_gpr(SCRATCH_GPR0, other);
                    self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                    self.a.xor_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.cmp_ri(SCRATCH_GPR0, 1);
                    self.a.jcc(Cc::Be, nullish_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        },
                    );
                    self.a.jmp(done);
                    self.a.bind_label(nullish_lbl);
                    self.a.mov_r_imm64(
                        SCRATCH_GPR0,
                        if is_neq {
                            Value::FALSE.bits()
                        } else {
                            Value::TRUE.bits()
                        },
                    );
                    self.a.bind_label(done);
                    self.store_gpr(res, SCRATCH_GPR0);
                } else {
                    self.emit_c_call_raw(
                        iid,
                        res,
                        turbo_eq as *const () as usize,
                        true,
                        |e, mask| {
                            e.load_arg_from_saved(Reg::Rsi, a, mask);
                            e.load_arg_from_saved(Reg::Rdx, b, mask);
                            e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            e.a.mov_r_imm32(Reg::Rcx, u32::from(is_neq));
                        },
                    );
                }
            }
            Op::GenericLt {
                a,
                b,
                deopt,
                prims_only,
            }
            | Op::GenericLte {
                a,
                b,
                deopt,
                prims_only,
            }
            | Op::GenericGt {
                a,
                b,
                deopt,
                prims_only,
            }
            | Op::GenericGte {
                a,
                b,
                deopt,
                prims_only,
            } => {
                // Zero-C-ABI inline fast paths for `TAG_INT` (6 insns) AND `f64`/`TAG_INT` mixed
                // numbers (`ucomisd(rhs, lhs)` with `Cc::A`/`Cc::Ae` handles `NaN` & `-0.0` in 1 op!).
                // Cold `turbo_lt`/`turbo_lte` fallback ONLY for strings/BigInts/booleans/objects!
                let (swap, is_lte) = match inst.op {
                    Op::GenericLt { .. } => (false, false),
                    Op::GenericLte { .. } => (false, true),
                    Op::GenericGt { .. } => (true, false),
                    _ => (true, true),
                };
                let (lhs, rhs) = if swap { (b, a) } else { (a, b) };
                let try_f64 = self.a.create_label();
                let lhs_is_i32 = self.a.create_label();
                let lhs_ready = self.a.create_label();
                let rhs_is_i32 = self.a.create_label();
                let rhs_ready = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                // Fast Path 1: Both `TAG_INT` (zero XMM, zero spills, zero C-ABI!).
                let ra = self.ensure_gpr(lhs, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, ra);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_f64);
                self.load_gpr(SCRATCH_GPR1, rhs);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::Ne, try_f64);
                let rb = self.ensure_gpr(rhs, SCRATCH_GPR1);
                let ra2 = if ra == SCRATCH_GPR0 {
                    self.load_gpr(SCRATCH_GPR0, lhs);
                    SCRATCH_GPR0
                } else {
                    ra
                };
                self.a.cmp32_rr(ra2, rb);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::TRUE.bits());
                self.a
                    .cmovcc(if is_lte { Cc::Le } else { Cc::L }, SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                // Fast Path 2: Both Numeric (`f64` or `TAG_INT`, `(bits >> 48) <= TAG_INT_HI`).
                self.a.bind_label(try_f64);
                self.load_gpr(SCRATCH_GPR0, lhs);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::A, slow);
                self.a.jcc(Cc::E, lhs_is_i32);
                self.a.movq_xmm_r64(SCRATCH_XMM0, SCRATCH_GPR0);
                self.a.jmp(lhs_ready);
                self.a.bind_label(lhs_is_i32);
                self.a.cvtsi2sd_xmm_r32(SCRATCH_XMM0, SCRATCH_GPR0);
                self.a.bind_label(lhs_ready);

                self.load_gpr(SCRATCH_GPR0, rhs);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                self.a.jcc(Cc::A, slow);
                self.a.jcc(Cc::E, rhs_is_i32);
                self.a.movq_xmm_r64(SCRATCH_XMM1, SCRATCH_GPR0);
                self.a.jmp(rhs_ready);
                self.a.bind_label(rhs_is_i32);
                self.a.cvtsi2sd_xmm_r32(SCRATCH_XMM1, SCRATCH_GPR0);
                self.a.bind_label(rhs_ready);

                // `ucomisd(rhs, lhs)`: `Cc::A` iff `rhs > lhs && !NaN`; `Cc::Ae` iff `rhs >= lhs && !NaN`!
                self.a.ucomisd(SCRATCH_XMM1, SCRATCH_XMM0);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::TRUE.bits());
                self.a
                    .cmovcc(if is_lte { Cc::Ae } else { Cc::A }, SCRATCH_GPR0, SCRATCH_GPR1);

                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                // Cold fallback for non-numeric operands (strings, BigInts, booleans, null, objects).
                self.a.enter_cold();
                self.a.bind_label(slow);
                if prims_only {
                    let dlbl = self.deopt_label(deopt);
                    self.emit_coercible_prim_check(a, dlbl);
                    self.emit_coercible_prim_check(b, dlbl);
                }
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, lhs, mask);
                self.load_arg_from_saved(Reg::Rdx, rhs, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                let addr = if is_lte {
                    turbo_lte as *const () as usize
                } else {
                    turbo_lt as *const () as usize
                };
                self.a.call_abs(addr);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GenericIn { key, obj } => {
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_v06_helpers::jit_in as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, key, mask);
                        e.load_arg_from_saved(Reg::Rdx, obj, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::GenericInstanceof { lhs, rhs } => {
                // Inline `InstanceofIcCell` fast path (ZERO caller-save spills, ZERO C-ABI on hit
                // for both primitive `lhs` -> `false` and monomorphic object `lhs`!).
                let ic_off = self.next_instanceof_ic_off();
                let ret_false = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_gpr(SCRATCH_GPR0, rhs);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0); // rhs_oid
                self.emit_load_ic_ptr(SCRATCH_GPR1, ic_off);
                self.a
                    .cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, INSTOF_IC_RHS_OID_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a
                    .cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, INSTOF_IC_EPOCH_OFF);
                self.a.jcc(Cc::Ne, slow);

                self.load_gpr(SCRATCH_GPR0, lhs);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, ret_false);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0); // lhs_oid
                self.a.shl_ri(SCRATCH_GPR0, 6);
                self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                self.a.test_m8_i(SCRATCH_GPR0, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, slow);
                self.a
                    .cmp_m8_i(SCRATCH_GPR0, OBJ_KIND_OFF, ObjKind::Proxy as u8);
                self.a.jcc(Cc::E, slow);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, OBJ_SHAPE_OFF);
                self.emit_load_ic_ptr(SCRATCH_GPR1, ic_off);
                self.a
                    .cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, INSTOF_IC_LHS_SHAPE_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a
                    .mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, INSTOF_IC_RESULT_OFF);
                self.a.add32_ri(SCRATCH_GPR0, 2);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_PRIM);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                self.a.bind_label(ret_false);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rdx, lhs, mask);
                self.load_arg_from_saved(Reg::Rcx, rhs, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.emit_load_ic_ptr(Reg::Rsi, ic_off);
                self.a
                    .call_abs(jit_fastpaths::jit_instanceof_fill_ic as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Direct Object & Array Memory Access (ZERO C-ABI!) ----
            Op::LoadOwnInline { obj_ptr, byte_off } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov_rm64(d, pr, byte_off);
                } else {
                    self.a.mov_rm64(SCRATCH_GPR0, pr, byte_off);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::StoreOwnInline {
                obj_ptr,
                byte_off,
                val,
                need_barrier,
            } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                let vr = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_mr64(pr, byte_off, vr);
                if need_barrier {
                    self.emit_write_barrier_for_ptr(pr);
                }
            }
            Op::LoadOwnOverflow { obj_ptr, ov_idx } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_OVERFLOW_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4); // * 16
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0); // Vec ptr
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov_rm64(d, SCRATCH_GPR1, (ov_idx as i32) * 8);
                } else {
                    self.a
                        .mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, (ov_idx as i32) * 8);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::StoreOwnOverflow {
                obj_ptr,
                ov_idx,
                val,
                need_barrier,
            } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_OVERFLOW_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_mr64(SCRATCH_GPR1, (ov_idx as i32) * 8, vr);
                if need_barrier {
                    let pr2 = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                    self.emit_write_barrier_for_ptr(pr2);
                }
            }
            Op::LoadProtoInline {
                proto_oid,
                byte_off,
            } => {
                self.a.mov_r_imm64(SCRATCH_GPR0, (proto_oid as u64) << 6);
                self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov_rm64(d, SCRATCH_GPR0, byte_off);
                } else {
                    self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR0, byte_off);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::LoadProtoOverflow { proto_oid, ov_idx } => {
                self.a.mov_r_imm64(SCRATCH_GPR0, (proto_oid as u64) << 6);
                self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, OBJ_OVERFLOW_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_OVERFLOW_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov_rm64(d, SCRATCH_GPR1, (ov_idx as i32) * 8);
                } else {
                    self.a
                        .mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, (ov_idx as i32) * 8);
                    self.store_gpr(res, SCRATCH_GPR0);
                }
            }
            Op::LoadArrayLen { obj_ptr } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4); // * 16 (sizeof ArrayHeader)
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                if let Loc::Gpr(d) = self.loc_of(res) {
                    self.a.mov_rm32(d, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                } else {
                    self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                    self.store_gpr32(res, SCRATCH_GPR0);
                }
            }
            Op::LoadLazyArrayLen { val, deopt } => {
                // Happy path (`val == Value::EMPTY`): 4 instructions -> `0` (0 memory loads!).
                // Materialized path (`val == TAG_OBJ | oid`): deopt if sparse arrays exist or
                // `len > i32::MAX`, else direct `ArrayHeader.len` load!
                let dlbl = self.deopt_label(deopt);
                let non_empty = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::EMPTY.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR0);
                self.a.jcc(Cc::Ne, non_empty);
                self.a.xor32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jmp(done);
                self.a.bind_label(non_empty);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::S, dlbl);
                self.a.bind_label(done);
                self.store_gpr32(res, SCRATCH_GPR0);
            }
            Op::LoadLazyArrayLenVal { val } => {
                // Happy path (`val == Value::EMPTY`): `TAG_INT | 0` (0 memory loads!).
                // Warm dense path: `TAG_INT | ArrayHeader.len`.
                // Cold sparse / `> i32::MAX` path: `jit_get_length(vm, val)` -> exact Value!
                let non_empty = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::EMPTY.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR0);
                self.a.jcc(Cc::Ne, non_empty);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::from_int(0).bits());
                self.a.jmp(done);
                self.a.bind_label(non_empty);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::S, slow);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.a.bind_label(slow);
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_get_length as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::LoadArrayElem {
                obj_ptr,
                idx,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                let ir = self.ensure_gpr(idx, SCRATCH_GPR0);
                // Unsigned compare `ir32 >= hdr.len` catches BOTH negative indices AND OOB!
                self.a.cmp_rm32(ir, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.jcc(Cc::Ae, dlbl);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
                // Zero-extend index to 64-bit for SIB scaling!
                self.a.mov32_rr(SCRATCH_GPR0, ir);
                let dst = match self.loc_of(res) {
                    Loc::Gpr(d) => d,
                    _ => SCRATCH_GPR0,
                };
                self.a
                    .mov_rm64_sib(dst, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
                // Hole check (`Value::EMPTY`)!
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
                self.a.cmp_rr(dst, SCRATCH_GPR1);
                self.a.jcc(Cc::E, dlbl);
                if !matches!(self.loc_of(res), Loc::Gpr(_)) {
                    self.store_gpr(res, dst);
                }
            }
            Op::StoreArrayElem {
                obj_ptr,
                idx,
                val,
                deopt,
            } => {
                let dlbl = self.deopt_label(deopt);
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                // Frozen arrays or arrays with own element metadata (`writable: false` / accessors)
                // MUST deopt to `SetElemGeneric`; sealed/non-extensible writable arrays stay fast!
                self.a
                    .test_m8_i(pr, OBJ_FLAGS_OFF, FLAG_FROZEN | FLAG_HAS_OWN_META);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov_rm32(SCRATCH_GPR1, pr, OBJ_EXTRA_OFF);
                // CoW empty array (`extra == 0`) -> deopt to grow cleanly!
                self.a.test32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.jcc(Cc::E, dlbl);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                let ir = self.ensure_gpr(idx, SCRATCH_GPR0);
                self.a.cmp_rm32(ir, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.jcc(Cc::Ae, dlbl);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, ARR_HDR_PTR_OFF);
                self.a.mov32_rr(SCRATCH_GPR0, ir);
                self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR1, SCRATCH_GPR0, 8, 0);
                // Hole check (`Value::EMPTY`) so inherited Array.prototype numeric setters
                // and non-writable properties are respected via deopt to `SetElemGeneric`!
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::EMPTY.bits());
                self.a.cmp_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 0);
                self.a.jcc(Cc::E, dlbl);
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_mr64(SCRATCH_GPR1, 0, vr);
                let pr2 = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                self.emit_write_barrier_for_ptr(pr2);
            }
            Op::GetPropGeneric { obj, .. } => {
                // Compact 2-way Self-Warming Inline PIC (`TurboPropIc`, 64 B cache line):
                // Hot path handles `s0` `OwnInline` directly in ~60 B; cold thunk (~45 B, ZERO
                // caller-save spills!) calls the engine-wide `get_prop_stub` handling `s1` +
                // `OwnOverflow`/`ProtoInline`/`ProtoOverflow`/`Absent` + self-warming fill!
                let ic_off = self.next_prop_ic_off();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_gpr(SCRATCH_GPR1, obj);
                self.a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.shr_ri(SCRATCH_GPR0, 48);
                self.a.cmp32_ri(SCRATCH_GPR0, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12); // R11 = obj_ptr
                self.a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a.shl_ri(SCRATCH_GPR1, 24);
                self.a.shr_ri(SCRATCH_GPR1, 24);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 1); // OwnInline
                self.a.jcc(Cc::Ne, slow);
                self.a
                    .mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0);
                self.a
                    .mov_rm64_sib(SCRATCH_GPR0, SCRATCH_GPR0, SCRATCH_GPR1, 1, 0);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                // Ultra-compact cold thunk (~45 B, ZERO caller-save/restore code per site!)
                self.a.enter_cold();
                self.a.bind_label(slow);
                self.load_gpr(SCRATCH_GPR0, obj);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR0);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, self.stubs.get_prop_stub as u64);
                self.a.call_r(SCRATCH_GPR1);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_exc_lbl);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::SetPropGeneric { obj, val, .. } => {
                // Compact 2-way Self-Warming Inline PIC (`TurboPropIc`) handling BOTH `kind == 1`
                // (`OwnInline` overwrite) AND `kind == 3` (`InlineTransition` on fresh `{}`) directly
                // inline, with `s1`/`OwnOverflow`/`OverflowTransition`/miss in `set_prop_stub`!
                let ic_off = self.next_prop_ic_off();
                let try_trans = self.a.create_label();
                let wb = self.a.create_label();
                let slow = self.a.create_label();
                let done = self.a.create_label();

                self.load_gpr(SCRATCH_GPR1, obj);
                self.a.mov_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.shr_ri(SCRATCH_GPR0, 48);
                self.a.cmp32_ri(SCRATCH_GPR0, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12); // R11 = obj_ptr
                self.a.test_m8_i(
                    SCRATCH_GPR1,
                    OBJ_FLAGS_OFF,
                    FLAG_GC_FREE | FLAG_FROZEN | FLAG_HAS_OWN_META | FLAG_IS_PROTO,
                );
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a.shl_ri(SCRATCH_GPR1, 24);
                self.a.shr_ri(SCRATCH_GPR1, 24);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .cmp_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_SHAPE_KIND_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 1); // OwnInline
                self.a.jcc(Cc::Ne, try_trans);
                self.a
                    .mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0);
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                let vr = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_mr64(SCRATCH_GPR0, 0, vr);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0);
                self.a.jmp(wb);

                // Inline `kind == 3`: `InlineTransition` (`pre_sh -> post_sh`, slot `0..6`)!
                self.a.bind_label(try_trans);
                self.a.cmp_m8_i(SCRATCH_GPR0, IC_SLOT_KIND_OFF, 3);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR0, IC_EPOCH_OFF);
                self.a
                    .cmp_rm64(SCRATCH_GPR1, Reg::Rbx, VM_IC_VALID_EPOCH_OFF);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0); // obj_ptr
                self.a.test_m8_i(
                    SCRATCH_GPR1,
                    OBJ_FLAGS_OFF,
                    FLAG_NON_EXTENSIBLE | FLAG_SEALED,
                );
                self.a.jcc(Cc::Ne, slow);
                self.a
                    .mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, IC_SLOT_OFF_IDX_OFF); // byte_off
                self.a.sub32_ri(SCRATCH_GPR0, 16);
                self.a.shr_ri(SCRATCH_GPR0, 3); // old_idx
                self.a
                    .movzx_rm16(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_SLOT_LEN_OFF);
                self.a.cmp32_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.jcc(Cc::Ne, slow);
                self.a.add32_ri(SCRATCH_GPR1, 1);
                self.a.mov_mr32(Reg::Rsp, OFF_TMP1, SCRATCH_GPR1); // new_slot_len
                self.a.shl_ri(SCRATCH_GPR0, 3);
                self.a.add32_ri(SCRATCH_GPR0, 16); // byte_off
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0); // obj_ptr
                self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1); // obj_ptr + byte_off
                let vr2 = self.ensure_gpr(val, SCRATCH_GPR1);
                self.a.mov_mr64(SCRATCH_GPR0, 0, vr2);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .mov_rm32(SCRATCH_GPR1, SCRATCH_GPR0, IC_SLOT_PROTO_OID_OFF); // post_sh
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0); // obj_ptr
                self.a.mov_mr32(SCRATCH_GPR0, OBJ_SHAPE_OFF, SCRATCH_GPR1);
                self.a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, OFF_TMP1); // new_slot_len
                self.a
                    .mov_mr16(SCRATCH_GPR0, OBJ_SLOT_LEN_OFF, SCRATCH_GPR1);

                self.a.bind_label(wb);
                self.emit_write_barrier_for_ptr(SCRATCH_GPR0);
                self.a.bind_label(done);

                // Ultra-compact cold thunk (~45 B, ZERO caller-save/restore code per site!)
                self.a.enter_cold();
                self.a.bind_label(slow);
                self.load_gpr(SCRATCH_GPR0, obj);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR0);
                self.load_gpr(SCRATCH_GPR0, val);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR0);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, self.stubs.set_prop_stub as u64);
                self.a.call_r(SCRATCH_GPR1);
                self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::Ne, self.epilogue_exc_lbl);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::GetElemGeneric { obj, key, .. } => {
                // Ultra-compact (~35 B) 4-way self-warming string-key IC via shared register-preserving
                // stub (`out[cfg.plan]`, `shape[k]`, `node[k]`): 0 C-ABI calls & 0 caller-save spills!
                let ic_off = self.next_str_elem_ic_off();
                self.load_gpr(SCRATCH_GPR0, obj);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR0);
                self.load_gpr(SCRATCH_GPR0, key);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR0);
                self.emit_load_ic_ptr(SCRATCH_GPR0, ic_off);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, self.stubs.get_elem_stub as u64);
                self.a.call_r(SCRATCH_GPR1);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_exc_lbl);
                self.store_gpr(res, SCRATCH_GPR0);
            }
            Op::SetElemGeneric { obj, key, val } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    jit_helpers::jit_set_elem as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, obj, mask);
                        e.load_arg_from_saved(Reg::Rdx, key, mask);
                        e.load_arg_from_saved(Reg::Rcx, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::GetLengthGeneric { obj } => {
                // Fast inline path for dense Arrays AND ASCII Strings (ZERO C-ABI, ZERO spills!),
                // cold `jit_str_length_fast` for non-ASCII strings, cold `jit_get_length` otherwise.
                let try_str = self.a.create_label();
                let str_inline = self.a.create_label();
                let str_len24 = self.a.create_label();
                let str_slow = self.a.create_label();
                let slow = self.a.create_label();
                let tag_int_done = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(obj, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, try_str);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a
                    .cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, slow);
                self.a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4);
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::S, slow);
                self.a.jmp(tag_int_done);

                self.a.bind_label(try_str);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov32_rr(SCRATCH_GPR0, vr);
                self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR0, SCRATCH_GPR0, 2, 0);
                self.a.shl_ri(SCRATCH_GPR1, 3);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.cmp_m8_i(SCRATCH_GPR1, 23, 0xFD);
                self.a.jcc(Cc::B, str_inline);
                self.a.cmp_m8_i(SCRATCH_GPR1, 16, 1);
                self.a.jcc(Cc::Ne, str_slow);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, 8);
                self.a.jmp(tag_int_done);

                self.a.bind_label(str_inline);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
                self.a.shl_ri(SCRATCH_GPR0, 8);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 8);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, 0x8080_8080_8080_8080u64);
                self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, str_slow);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                self.a.movzx_rm8(SCRATCH_GPR0, SCRATCH_GPR1, 23);
                self.a.test32_ri(SCRATCH_GPR0, 0x80);
                self.a.jcc(Cc::E, str_len24);
                self.a.and32_ri(SCRATCH_GPR0, 0x7F);
                self.a.jmp(tag_int_done);
                self.a.bind_label(str_len24);
                self.a.mov_r_imm32(SCRATCH_GPR0, 24);

                self.a.bind_label(tag_int_done);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.a.bind_label(str_slow);
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, obj, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_fastpaths::jit_str_length_fast as *const () as usize);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);

                self.a.bind_label(slow);
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, obj, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_get_length as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }

            Op::LoadLength { obj, deopt } => {
                // Fast inline path for dense Arrays AND ASCII Strings (ZERO C-ABI, ZERO spills!);
                // cold `jit_str_length_fast` ONLY for non-ASCII UTF-8 strings!
                let dlbl = self.deopt_label(deopt);
                let not_obj = self.a.create_label();
                let str_inline = self.a.create_label();
                let str_len24 = self.a.create_label();
                let str_slow = self.a.create_label();
                let done = self.a.create_label();
                let vr = self.ensure_gpr(obj, SCRATCH_GPR0);
                self.a.mov_rr(SCRATCH_GPR1, vr);
                self.a.shr_ri(SCRATCH_GPR1, 48);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, not_obj);
                self.a.cmp_m8_i(Reg::Rbx, VM_HAS_SPARSE_ARRAYS_OFF, 0);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov32_rr(SCRATCH_GPR1, vr);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a
                    .cmp_m8_i(SCRATCH_GPR1, OBJ_KIND_OFF, ObjKind::Array as u8);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.test_m8_i(SCRATCH_GPR1, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov_rm32(SCRATCH_GPR1, SCRATCH_GPR1, OBJ_EXTRA_OFF);
                self.a.shl_ri(SCRATCH_GPR1, 4); // * 16 (sizeof ArrayHeader)
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, ARR_HDR_LEN_OFF);
                self.a.test32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.jcc(Cc::S, dlbl);
                self.a.jmp(done);

                self.a.bind_label(not_obj);
                self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                self.a.jcc(Cc::Ne, dlbl);
                self.a.mov32_rr(SCRATCH_GPR0, vr);
                self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR0, SCRATCH_GPR0, 2, 0);
                self.a.shl_ri(SCRATCH_GPR1, 3);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.cmp_m8_i(SCRATCH_GPR1, 23, 0xFD);
                self.a.jcc(Cc::B, str_inline);
                self.a.cmp_m8_i(SCRATCH_GPR1, 16, 1);
                self.a.jcc(Cc::Ne, str_slow);
                self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR1, 8);
                self.a.jmp(done);

                self.a.bind_label(str_inline);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
                self.a.shl_ri(SCRATCH_GPR0, 8);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 8);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, 0x8080_8080_8080_8080u64);
                self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, str_slow);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                self.a.movzx_rm8(SCRATCH_GPR0, SCRATCH_GPR1, 23);
                self.a.test32_ri(SCRATCH_GPR0, 0x80);
                self.a.jcc(Cc::E, str_len24);
                self.a.and32_ri(SCRATCH_GPR0, 0x7F);
                self.a.jmp(done);
                self.a.bind_label(str_len24);
                self.a.mov_r_imm32(SCRATCH_GPR0, 24);

                self.a.bind_label(done);
                self.store_gpr32(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(str_slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, obj, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_fastpaths::jit_str_length_fast as *const () as usize);
                self.a.mov32_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::StrCharCodeAt { str_val, idx } => {
                // Pure inline ASCII `str.charCodeAt(idx)` on proven `TAG_STR` + raw `Int32` idx!
                // Zero caller-save spills, zero C-ABI calls on ASCII; cold C-ABI for non-ASCII.
                let inline_str = self.a.create_label();
                let len_24 = self.a.create_label();
                let have_len = self.a.create_label();
                let ret_nan = self.a.create_label();
                let cold_non_ascii = self.a.create_label();
                let done = self.a.create_label();

                // Save zero-extended idx32 in [rsp + OFF_TMP0].
                self.load_gpr(SCRATCH_GPR0, idx);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR0);

                // R11 = &vm.strings_ptr[sid] (`sizeof(JsStr) == 24`).
                self.load_gpr(SCRATCH_GPR0, str_val);
                self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR0, SCRATCH_GPR0, 2, 0);
                self.a.shl_ri(SCRATCH_GPR1, 3);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);

                // `tag < 0xFD` => inline `0..=24B`, else heap/slice/arena (`ptr@0, len@8, ascii_flag@16`).
                self.a.cmp_m8_i(SCRATCH_GPR1, 23, 0xFD);
                self.a.jcc(Cc::B, inline_str);

                self.a.cmp_m8_i(SCRATCH_GPR1, 16, 1);
                self.a.jcc(Cc::Ne, cold_non_ascii);
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0);
                self.a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, 8);
                self.a.jcc(Cc::Ae, ret_nan);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a
                    .movzx_rm8_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 1, 0);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                self.a.bind_label(inline_str);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR1); // &JsStr
                self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
                self.a.shl_ri(SCRATCH_GPR0, 8);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP1);
                self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 8);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a
                    .mov_r_imm64(SCRATCH_GPR1, 0x8080_8080_8080_8080u64);
                self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, cold_non_ascii);

                self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP1);
                self.a.movzx_rm8(SCRATCH_GPR0, SCRATCH_GPR1, 23);
                self.a.test32_ri(SCRATCH_GPR0, 0x80);
                self.a.jcc(Cc::E, len_24);
                self.a.and32_ri(SCRATCH_GPR0, 0x7F);
                self.a.jmp(have_len);
                self.a.bind_label(len_24);
                self.a.mov_r_imm32(SCRATCH_GPR0, 24);
                self.a.bind_label(have_len);

                self.a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                self.a.cmp32_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.jcc(Cc::Ae, ret_nan);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP1);
                self.a
                    .movzx_rm8_sib(SCRATCH_GPR0, SCRATCH_GPR0, SCRATCH_GPR1, 1, 0);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jmp(done);

                self.a.bind_label(ret_nan);
                self.a.mov_r_imm64(SCRATCH_GPR0, f64::NAN.to_bits());
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                // Cold UTF-16 fallback for non-ASCII strings (preserves all live registers!).
                self.a.enter_cold();
                self.a.bind_label(cold_non_ascii);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, str_val, mask);
                self.load_arg_from_saved(Reg::Rdx, idx, mask);
                self.a.mov32_rr(Reg::Rdx, Reg::Rdx);
                self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                self.a.or_rr(Reg::Rdx, SCRATCH_GPR1);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_fastpaths::jit_str_char_code_at_method_fast as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }

            // ---- Allocations (Immix Bump-Pointer Nursery Fast Paths + Refill!) ----
            Op::NewObject => {
                let retry_alloc = self.a.create_label();
                let slow = self.a.create_label();
                let fallback_alloc = self.a.create_label();
                let done = self.a.create_label();
                self.a.bind_label(retry_alloc);
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
                self.a.cmp_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_END_OFF as i32);
                self.a.jcc(Cc::Ae, slow);
                self.a.lea(SCRATCH_GPR1, SCRATCH_GPR0, 1);
                self.a.mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, SCRATCH_GPR1);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rbx, VM_PLAIN_ROOT_SHAPE_OFF);
                self.a.mov_mr64(SCRATCH_GPR1, 0, SCRATCH_GPR0);
                self.a.mov_mi64_sext(SCRATCH_GPR1, 8, -1);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
                self.a.mov_mr64(SCRATCH_GPR1, 16, SCRATCH_GPR0);
                // Reconstruct TAG_OBJ | oid from (SCRATCH_GPR1 - R12) >> 6
                self.a.sub_rr(SCRATCH_GPR1, Reg::R12);
                self.a.shr_ri(SCRATCH_GPR1, 6);
                self.a.mov_r_imm64(SCRATCH_GPR0, TAG_OBJ);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(Vm::refill_nursery_span as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, fallback_alloc);
                self.restore_caller_saved(mask);
                self.a.jmp(retry_alloc);
                self.a.bind_label(fallback_alloc);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_helpers::jit_new_object as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::NewObjectLiteral {
                shape_id,
                chunk_idx,
                site_idx,
                fields,
            } => {
                let fvals = self.func.value_list(fields).to_vec();
                let count = fvals.len();
                if shape_id != u32::MAX && count <= INLINE_SLOTS {
                    let retry_alloc = self.a.create_label();
                    let slow = self.a.create_label();
                    let fallback_alloc = self.a.create_label();
                    let done = self.a.create_label();
                    self.a.bind_label(retry_alloc);
                    self.a.mov_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
                    self.a.cmp_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_END_OFF as i32);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.lea(SCRATCH_GPR1, SCRATCH_GPR0, 1);
                    self.a.mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, SCRATCH_GPR1);
                    self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                    self.a.shl_ri(SCRATCH_GPR1, 6);
                    self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                    // Header qword 0: shape_id | (kind=Plain=0 << 32) | (flags=0 << 40) | (count << 48)
                    if let Some(&slot) = self.shape_slot_map.get(&shape_id) {
                        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_IC_BASE);
                        self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, (slot * 4) as i32);
                        self.a.mov_mr32(SCRATCH_GPR1, 0, SCRATCH_GPR0);
                        self.a.mov_mi32(SCRATCH_GPR1, 4, (count as i32) << 16);
                    } else {
                        let hdr0 = (shape_id as u64) | ((count as u64) << 48);
                        self.a.mov_r_imm64(SCRATCH_GPR0, hdr0);
                        self.a.mov_mr64(SCRATCH_GPR1, 0, SCRATCH_GPR0);
                    }
                    self.a.mov_mi64_sext(SCRATCH_GPR1, 8, -1);
                    if count > 0 {
                        for (i, &fv) in fvals.iter().enumerate() {
                            let vr = self.ensure_gpr(fv, SCRATCH_GPR0);
                            self.a.mov_mr64(SCRATCH_GPR1, 16 + (i as i32) * 8, vr);
                        }
                    } else {
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
                        self.a.mov_mr64(SCRATCH_GPR1, 16, SCRATCH_GPR0);
                    }
                    self.a.sub_rr(SCRATCH_GPR1, Reg::R12);
                    self.a.shr_ri(SCRATCH_GPR1, 6);
                    self.a.mov_r_imm64(SCRATCH_GPR0, TAG_OBJ);
                    self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.bind_label(done);
                    self.store_gpr(res, SCRATCH_GPR0);

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    let mask = self
                        .ra
                        .live_across_inst
                        .get(&iid)
                        .copied()
                        .unwrap_or_default();
                    // `fvals` may die at this instruction and live in caller-saved GPRs/XMMs
                    // outside `live_across_inst`, so save/restore all caller-saved regs around
                    // the 1-per-4096-allocs `refill_nursery_span` retry!
                    let full_mask = LiveRegMask {
                        gpr_mask: 0xFFFF,
                        xmm_mask: 0x3FFF,
                    };
                    self.save_caller_saved(full_mask);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a
                        .call_abs(Vm::refill_nursery_span as *const () as usize);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.test32_rr(Reg::Rax, Reg::Rax);
                    self.a.jcc(Cc::E, fallback_alloc);
                    self.restore_caller_saved(full_mask);
                    self.a.jmp(retry_alloc);
                    self.a.bind_label(fallback_alloc);
                    for (i, &fv) in fvals.iter().enumerate() {
                        self.load_arg_from_saved(SCRATCH_GPR0, fv, full_mask);
                        self.a.mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                    }
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.mov_r_imm32(Reg::Rsi, chunk_idx);
                    self.a.mov_r_imm32(Reg::Rdx, site_idx as u32);
                    self.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                    self.a.mov_r_imm32(Reg::R8, count as u32);
                    self.a
                        .call_abs(jit_helpers::jit_new_object_literal as *const () as usize);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                    self.restore_caller_saved(mask);
                    self.a.jmp(done);
                    self.a.leave_cold();
                } else {
                    if count > MAX_STAGED_ARGS {
                        return Err("object literal exceeds MAX_STAGED_ARGS".to_string());
                    }
                    self.emit_c_call_raw(
                        iid,
                        res,
                        jit_helpers::jit_new_object_literal as *const () as usize,
                        false,
                        |e, mask| {
                            for (i, &fv) in fvals.iter().enumerate() {
                                e.load_arg_from_saved(SCRATCH_GPR0, fv, mask);
                                e.a.mov_mr64(
                                    Reg::Rsp,
                                    OFF_CALL_ARGS + (i as i32) * 8,
                                    SCRATCH_GPR0,
                                );
                            }
                            e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                            e.a.mov_r_imm32(Reg::Rsi, chunk_idx);
                            e.a.mov_r_imm32(Reg::Rdx, site_idx as u32);
                            e.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                            e.a.mov_r_imm32(Reg::R8, count as u32);
                        },
                    );
                }
            }
            Op::NewEmptyArray => {
                let retry_alloc = self.a.create_label();
                let slow = self.a.create_label();
                let fallback_alloc = self.a.create_label();
                let done = self.a.create_label();
                self.a.bind_label(retry_alloc);
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_CUR_OFF as i32);
                self.a.cmp_rm32(SCRATCH_GPR0, Reg::Rbx, VM_NURSERY_END_OFF as i32);
                self.a.jcc(Cc::Ae, slow);
                self.a.lea(SCRATCH_GPR1, SCRATCH_GPR0, 1);
                self.a.mov_mr32(Reg::Rbx, VM_NURSERY_CUR_OFF as i32, SCRATCH_GPR1);
                self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.shl_ri(SCRATCH_GPR1, 6);
                self.a.add_rr(SCRATCH_GPR1, Reg::R12);
                self.a.mov_rm32(SCRATCH_GPR0, Reg::Rbx, VM_ARRAY_SHAPE_ID_OFF as i32);
                self.a.mov_mr32(SCRATCH_GPR1, OBJ_SHAPE_OFF, SCRATCH_GPR0);
                self.a.mov_r_imm32(SCRATCH_GPR0, ObjKind::Array as u32);
                self.a.mov_mr32(SCRATCH_GPR1, OBJ_KIND_OFF, SCRATCH_GPR0);
                self.a.mov_r_imm64(
                    SCRATCH_GPR0,
                    (EMPTY_ARRAY_HEADER_ID as u64) | ((NO_OVERFLOW as u64) << 32),
                );
                self.a.mov_mr64(SCRATCH_GPR1, 8, SCRATCH_GPR0);
                self.a.mov_r_imm64(SCRATCH_GPR0, Value::UNDEFINED.bits());
                self.a.mov_mr64(SCRATCH_GPR1, 16, SCRATCH_GPR0);
                self.a.sub_rr(SCRATCH_GPR1, Reg::R12);
                self.a.shr_ri(SCRATCH_GPR1, 6);
                self.a.mov_r_imm64(SCRATCH_GPR0, TAG_OBJ);
                self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(slow);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(Vm::refill_nursery_span as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::E, fallback_alloc);
                self.restore_caller_saved(mask);
                self.a.jmp(retry_alloc);
                self.a.bind_label(fallback_alloc);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                self.a
                    .call_abs(jit_fastpaths::jit_new_array_fast as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::EnsureArrayMaterialized { val } => {
                // Inline fast path: if `val != Value::EMPTY` return `val` in 2 insns; else allocate `[]`!
                let alloc_cold = self.a.create_label();
                let done = self.a.create_label();
                self.load_gpr(SCRATCH_GPR0, val);
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
                self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                self.a.jcc(Cc::E, alloc_cold);
                self.a.bind_label(done);
                self.store_gpr(res, SCRATCH_GPR0);

                self.a.enter_cold();
                self.a.bind_label(alloc_cold);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.xor32_rr(Reg::Rsi, Reg::Rsi);
                self.a.xor32_rr(Reg::Rdx, Reg::Rdx);
                self.a
                    .call_abs(jit_fastpaths::jit_new_array_fast as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                self.restore_caller_saved(mask);
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::NewArray { elems } => {
                let evals = self.func.value_list(elems).to_vec();
                if evals.len() > MAX_STAGED_ARGS {
                    return Err("NewArray exceeds MAX_STAGED_ARGS".to_string());
                }
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_fastpaths::jit_new_array_fast as *const () as usize,
                    false,
                    |e, mask| {
                        for (i, &ev) in evals.iter().enumerate() {
                            e.load_arg_from_saved(SCRATCH_GPR0, ev, mask);
                            e.a.mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                        }
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.lea(Reg::Rsi, Reg::Rsp, OFF_CALL_ARGS);
                        e.a.mov_r_imm32(Reg::Rdx, evals.len() as u32);
                    },
                );
            }
            Op::ArrayPush { arr, val } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    jit_v06_helpers::jit_array_push as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, arr, mask);
                        e.load_arg_from_saved(Reg::Rdx, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::ArraySpread { arr, src } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    jit_v06_helpers::jit_array_spread as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, arr, mask);
                        e.load_arg_from_saved(Reg::Rdx, src, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::ObjectSpread { dst, src } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    turbo_object_spread_fast as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, dst, mask);
                        e.load_arg_from_saved(Reg::Rdx, src, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    },
                );
            }
            Op::DefinePropGeneric { obj, val, atom } => {
                self.emit_c_call_raw(
                    iid,
                    ValueId::INVALID,
                    turbo_define_prop as *const () as usize,
                    true,
                    |e, mask| {
                        e.load_arg_from_saved(Reg::Rsi, obj, mask);
                        e.load_arg_from_saved(Reg::Rdx, val, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.mov_r_imm32(Reg::Rcx, atom.0);
                    },
                );
            }
            Op::RequireObjectCoercible { val } => {
                // 4 instructions inline: pass if `val != UNDEFINED && val != NULL`, else cold TypeError!
                let fail = self.a.create_label();
                let ok = self.a.create_label();
                let vr = self.ensure_gpr(val, SCRATCH_GPR0);
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::UNDEFINED.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::E, fail);
                self.a.mov_r_imm64(SCRATCH_GPR1, Value::NULL.bits());
                self.a.cmp_rr(vr, SCRATCH_GPR1);
                self.a.jcc(Cc::E, fail);
                self.a.bind_label(ok);

                self.a.enter_cold();
                self.a.bind_label(fail);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.load_arg_from_saved(Reg::Rsi, val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_require_object_coercible as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                self.restore_caller_saved(mask);
                self.a.jmp(ok);
                self.a.leave_cold();
            }
            Op::ConcatStr { parts } => {
                let pvals = self.func.value_list(parts).to_vec();
                if pvals.len() > MAX_STAGED_ARGS {
                    return Err("ConcatStr exceeds MAX_STAGED_ARGS".to_string());
                }
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_concat_str as *const () as usize,
                    true,
                    |e, mask| {
                        for (i, &pv) in pvals.iter().enumerate() {
                            e.load_arg_from_saved(SCRATCH_GPR0, pv, mask);
                            e.a.mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                        }
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.lea(Reg::Rsi, Reg::Rsp, OFF_CALL_ARGS);
                        e.a.mov_r_imm32(Reg::Rdx, pvals.len() as u32);
                    },
                );
            }
            Op::CreateClosure { target_chunk } => {
                self.emit_c_call_raw(
                    iid,
                    res,
                    turbo_create_closure_parent_uvs as *const () as usize,
                    false,
                    |e, _| {
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.mov_r_imm32(Reg::Rsi, target_chunk);
                    },
                );
            }

            // ---- Calls & Safepoints (Outlined Shared Call Stub: ~50 B/site vs ~450 B/site!) ----
            Op::CallJs {
                callee,
                this_val,
                args,
                is_method,
                deopt,
                call_dst,
            } => {
                let avals = self.func.value_list(args).to_vec();
                if avals.len() > MAX_STAGED_ARGS {
                    return Err("CallJs exceeds MAX_STAGED_ARGS".to_string());
                }
                let argc = avals.len() as u32;
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                let call_ic_off = self.next_call_ic_off();

                // Save caller-saved regs once, stage args, and call engine-wide `call_js_stub`!
                self.save_caller_saved(mask);
                for (i, &av) in avals.iter().enumerate() {
                    self.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                    self.a
                        .mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                }
                self.load_arg_from_saved(Reg::Rax, callee, mask);
                self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                self.a.lea(Reg::Rdx, Reg::Rsp, OFF_CALL_ARGS);
                self.emit_load_ic_ptr(Reg::R8, call_ic_off);
                self.a.mov_r_imm32(
                    Reg::R9,
                    argc
                        | if is_method { 1u32 << 31 } else { 0 }
                        | if deopt.is_some() {
                            CALL_UNWINDABLE_FLAG
                        } else {
                            0
                        },
                );
                self.a
                    .mov_r_imm64(SCRATCH_GPR0, self.stubs.call_js_stub as u64);
                self.a.call_r(SCRATCH_GPR0);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                let cold_gc_unwind = if deopt.is_some() {
                    let lbl = self.a.create_label();
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, jit_fastpaths::JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, lbl);
                    Some(lbl)
                } else {
                    None
                };
                if res.is_valid() {
                    self.a.mov_rr(SCRATCH_GPR1, Reg::Rax);
                }
                self.restore_caller_saved(mask);
                if res.is_valid() {
                    self.store_gpr(res, SCRATCH_GPR1);
                }
                if let Some(gc_lbl) = cold_gc_unwind {
                    let dlbl = self.deopt_label(deopt);
                    self.a.enter_cold();
                    self.a.bind_label(gc_lbl);
                    self.restore_caller_saved(mask);
                    self.a.mov_r_imm32(SCRATCH_GPR0, call_dst as u32);
                    self.a
                        .mov_mr16(Reg::Rbx, VM_GC_BAILOUT_CALL_DST_OFF, SCRATCH_GPR0);
                    self.a.jmp(dlbl);
                    self.a.leave_cold();
                }
            }
            Op::CallSelf {
                callee,
                this_val,
                args,
                deopt,
                call_dst,
            } => {
                // Direct self-recursion fast path: verifies `callee == TAG_OBJ | vm.jit_closure_obj`
                // (exact same closure -> zero `jit_closure_*` save/restore, zero `TurboCallIc`, zero
                // `call_js_stub` frame!) and invokes `vm.jit_entries_ptr[self.func.chunk_idx]` directly!
                let avals = self.func.value_list(args).to_vec();
                if avals.len() > MAX_STAGED_ARGS {
                    return Err("CallSelf exceeds MAX_STAGED_ARGS".to_string());
                }
                let argc = avals.len() as u32;
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                let slow = self.a.create_label();
                let check_sentinel = self.a.create_label();
                let done = self.a.create_label();

                self.save_caller_saved(mask);
                for (i, &av) in avals.iter().enumerate() {
                    self.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                    self.a
                        .mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                }
                self.load_arg_from_saved(Reg::Rax, callee, mask);
                // Verify `callee == TAG_OBJ | vm.jit_closure_obj` (3 insns, zero embedded OIDs!).
                self.a.mov_rm32(SCRATCH_GPR1, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR0, TAG_OBJ);
                self.a.or_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, slow);
                // Interrupt + stack-depth check (`exact max_call_depth` & timeout semantics!).
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(SCRATCH_GPR0, 0, 0);
                self.a.jcc(Cc::Ne, slow);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a
                    .cmp_rm64(SCRATCH_GPR0, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                let stack_overflow = self.a.create_label();
                self.a.jcc(Cc::Ae, stack_overflow);
                self.a.cmp_ri(SCRATCH_GPR0, 64);
                self.a.jcc(Cc::Ae, slow);
                // Load live `vm.jit_entries_ptr[self.func.chunk_idx]`.
                self.a.mov_r_imm32(Reg::R9, self.func.chunk_idx as u32);
                self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                self.a.jcc(Cc::Ae, slow);
                self.a
                    .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                self.a
                    .mov_rm64_sib(SCRATCH_GPR1, SCRATCH_GPR1, Reg::R9, 8, 0);
                self.a.test_rr(SCRATCH_GPR1, SCRATCH_GPR1);
                self.a.jcc(Cc::E, slow);
                // Increment `jit_depth` and invoke self directly!
                self.a.add_ri(SCRATCH_GPR0, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, SCRATCH_GPR0);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                self.a.lea(Reg::Rdx, Reg::Rsp, OFF_CALL_ARGS);
                self.a.mov_r_imm32(Reg::Rcx, argc);
                self.a.call_r(SCRATCH_GPR1);
                self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_JIT_DEPTH_OFF);
                self.a.sub_ri(SCRATCH_GPR0, 1);
                self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, SCRATCH_GPR0);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, 0xFFFF_0000_0000_0000);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::Ae, check_sentinel);

                self.a.bind_label(done);
                if res.is_valid() {
                    self.a.mov_rr(SCRATCH_GPR1, Reg::Rax);
                }
                self.restore_caller_saved(mask);
                if res.is_valid() {
                    self.store_gpr(res, SCRATCH_GPR1);
                }

                self.a.enter_cold();
                self.a.bind_label(stack_overflow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(turbo_throw_stack_overflow as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.jmp(self.epilogue_lbl);
                self.a.bind_label(check_sentinel);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_BAILOUT_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, self.epilogue_lbl);
                self.a.bind_label(slow);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.load_arg_from_saved(Reg::Rsi, callee, mask);
                self.load_arg_from_saved(Reg::Rdx, this_val, mask);
                self.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                self.a.mov_r_imm32(Reg::R8, argc);
                if deopt.is_some() {
                    self.a.mov_r_imm64(Reg::R9, u64::MAX);
                    self.a
                        .call_abs(jit_helpers::jit_call_at_unwindable as *const () as usize);
                } else {
                    self.a.call_abs(jit_helpers::jit_call as *const () as usize);
                }
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                if deopt.is_some() {
                    let not_gc = self.a.create_label();
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, jit_fastpaths::JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, not_gc);
                    let dlbl = self.deopt_label(deopt);
                    self.restore_caller_saved(mask);
                    self.a.mov_r_imm32(SCRATCH_GPR0, call_dst as u32);
                    self.a
                        .mov_mr16(Reg::Rbx, VM_GC_BAILOUT_CALL_DST_OFF, SCRATCH_GPR0);
                    self.a.jmp(dlbl);
                    self.a.bind_label(not_gc);
                }
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::CallDirectChunk {
                chunk_idx,
                callee_bits,
                this_val,
                args,
                deopt,
                call_dst,
            } => {
                let avals = self.func.value_list(args).to_vec();
                if avals.len() > MAX_STAGED_ARGS {
                    return Err("CallDirectChunk exceeds MAX_STAGED_ARGS".to_string());
                }
                let argc = avals.len() as u32;
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                let slow = self.a.create_label();
                let done = self.a.create_label();
                let check_sentinel = self.a.create_label();
                let cold_int_watch = self.a.create_label();
                let int_ok = self.a.create_label();

                self.save_caller_saved(mask);
                for (i, &av) in avals.iter().enumerate() {
                    self.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                    self.a
                        .mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                }
                self.load_arg_from_saved(Reg::Rsi, this_val, mask);

                // Direct dispatch via `vm.jit_entries_ptr[chunk_idx]` (zero C-ABI `jit_call`!).
                self.a.mov_r_imm32(Reg::R9, chunk_idx);
                self.a.cmp_rm64(Reg::R9, Reg::Rbx, VM_JIT_ENTRIES_LEN_OFF);
                self.a.jcc(Cc::Ae, slow);
                self.a
                    .mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRY_FLAGS_PTR_OFF);
                self.a.movzx_rm8_sib(Reg::Rdx, Reg::R10, Reg::R9, 1, 0);
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN) as i32,
                );
                self.a.jcc(Cc::Ne, slow);
                let direct_this_ok = self.a.create_label();
                self.a.test32_ri(
                    Reg::Rdx,
                    (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL) as i32,
                );
                self.a.jcc(Cc::Ne, direct_this_ok);
                self.a.mov_rr(Reg::Rcx, Reg::Rsi);
                self.a.shr_ri(Reg::Rcx, 48);
                self.a.cmp32_ri(Reg::Rcx, TAG_OBJ_HI);
                self.a.jcc(Cc::Ne, slow);
                self.a.bind_label(direct_this_ok);

                // Validate pinned closure header & read its live `uv_ptr`.
                if (callee_bits >> 48) as i32 != TAG_OBJ_HI {
                    self.a.jmp(slow);
                } else {
                    let closure_oid = callee_bits as u32;
                    self.a.mov_r_imm32(Reg::R8, closure_oid);
                    self.a.mov_rr(Reg::R10, Reg::R8);
                    self.a.shl_ri(Reg::R10, 6);
                    self.a.add_rr(Reg::R10, Reg::R12);
                    self.a.test_m8_i(Reg::R10, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                    self.a.jcc(Cc::Ne, slow);
                    self.a
                        .cmp_m8_i(Reg::R10, OBJ_KIND_OFF, ObjKind::Closure as u8);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_rm32(Reg::Rcx, Reg::R10, OBJ_EXTRA_OFF);
                    self.a
                        .mov_rm64(Reg::R10, Reg::Rbx, VM_CLOSURE_HEADERS_PTR_OFF);
                    self.a.shl_ri(Reg::Rcx, 4);
                    self.a.add_rr(Reg::R10, Reg::Rcx);
                    self.a
                        .cmp_m32_i(Reg::R10, CHDR_CHUNK_IDX_OFF, chunk_idx as i32);
                    self.a.jcc(Cc::Ne, slow);
                    self.a.mov_rm64(Reg::R11, Reg::R10, CHDR_UV_PTR_OFF);
                    let direct_has_uv = self.a.create_label();
                    self.a.cmp_m32_i(Reg::R10, CHDR_UV_LEN_OFF, 0);
                    self.a.jcc(Cc::Ne, direct_has_uv);
                    self.a.xor32_rr(Reg::R11, Reg::R11);
                    self.a.bind_label(direct_has_uv);

                    self.a.mov_rm64(Reg::R10, Reg::Rbx, VM_JIT_ENTRIES_PTR_OFF);
                    self.a.mov_rm64_sib(Reg::R10, Reg::R10, Reg::R9, 8, 0);
                    self.a.test_rr(Reg::R10, Reg::R10);
                    self.a.jcc(Cc::E, slow);

                    self.a
                        .mov_rm64(Reg::Rcx, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                    self.a.cmp_m32_i(Reg::Rcx, 0, 0);
                    self.a.jcc(Cc::Ne, cold_int_watch);
                    self.a.bind_label(int_ok);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rbx, VM_JIT_DEPTH_OFF);
                    self.a
                        .cmp_rm64(Reg::Rcx, Reg::Rbx, VM_EFFECTIVE_MAX_CALL_DEPTH_OFF);
                    self.a.jcc(Cc::Ae, slow);
                    self.a.cmp_ri(Reg::Rcx, 64);
                    self.a.jcc(Cc::Ae, slow);

                    self.a.mov_rm32(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF);
                    self.a.mov_mr32(Reg::Rsp, OFF_SAVE_COBJ, Reg::Rdx);
                    self.a
                        .mov_rm64(Reg::Rdx, Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF);
                    self.a.mov_mr64(Reg::Rsp, OFF_SAVE_UV, Reg::Rdx);
                    self.a.mov_mr64(Reg::Rsp, OFF_SAVE_DEPTH, Reg::Rcx);

                    self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::R8);
                    self.a
                        .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::R11);
                    self.a.add_ri(Reg::Rcx, 1);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);

                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rdx, Reg::Rsp, OFF_CALL_ARGS);
                    self.a.mov_r_imm32(Reg::Rcx, argc);
                    self.a.call_r(Reg::R10);

                    self.a.mov_rm64(Reg::Rcx, Reg::Rsp, OFF_SAVE_DEPTH);
                    self.a.mov_mr64(Reg::Rbx, VM_JIT_DEPTH_OFF, Reg::Rcx);
                    self.a.mov_rm32(Reg::Rdx, Reg::Rsp, OFF_SAVE_COBJ);
                    self.a.mov_mr32(Reg::Rbx, VM_JIT_CLOSURE_OBJ_OFF, Reg::Rdx);
                    self.a.mov_rm64(Reg::Rdx, Reg::Rsp, OFF_SAVE_UV);
                    self.a
                        .mov_mr64(Reg::Rbx, VM_JIT_CLOSURE_UV_PTR_OFF, Reg::Rdx);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);

                    self.a.mov_r_imm64(SCRATCH_GPR1, 0xFFFF_0000_0000_0000);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ae, check_sentinel);
                }

                self.a.bind_label(done);
                if res.is_valid() {
                    self.a.mov_rr(SCRATCH_GPR1, Reg::Rax);
                }
                self.restore_caller_saved(mask);
                if res.is_valid() {
                    self.store_gpr(res, SCRATCH_GPR1);
                }

                self.a.enter_cold();
                self.a.bind_label(cold_int_watch);
                if deopt.is_some() {
                    self.a.cmp_m64_i(Reg::Rbx, VM_MAX_HEAP_BYTES_OFF, 0);
                    self.a.jcc(Cc::Ne, slow);
                }
                self.a.mov_mr64(Reg::Rsp, OFF_TMP0, Reg::R10);
                self.a.mov_mr64(Reg::Rsp, OFF_TMP1, Reg::R11);
                self.a.mov_mr32(Reg::Rsp, OFF_SAVE_COBJ, Reg::R8);
                self.a.mov_mr64(Reg::Rsp, OFF_SAVE_UV, Reg::Rsi);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, 1);
                self.a
                    .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, self.epilogue_exc_lbl);
                self.a.mov_rm64(Reg::R10, Reg::Rsp, OFF_TMP0);
                self.a.mov_rm64(Reg::R11, Reg::Rsp, OFF_TMP1);
                self.a.mov_rm32(Reg::R8, Reg::Rsp, OFF_SAVE_COBJ);
                self.a.mov_rm64(Reg::Rsi, Reg::Rsp, OFF_SAVE_UV);
                self.a.jmp(int_ok);

                self.a.bind_label(check_sentinel);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_BAILOUT_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::Ne, self.epilogue_lbl);
                self.a.bind_label(slow);
                self.load_arg_from_saved(Reg::Rdx, this_val, mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm64(Reg::Rsi, callee_bits);
                self.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                self.a.mov_r_imm32(Reg::R8, argc);
                if deopt.is_some() {
                    self.a.mov_r_imm64(Reg::R9, u64::MAX);
                    self.a
                        .call_abs(jit_helpers::jit_call_at_unwindable as *const () as usize);
                } else {
                    self.a.call_abs(jit_helpers::jit_call as *const () as usize);
                }
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                self.a.jcc(Cc::E, self.epilogue_lbl);
                if deopt.is_some() {
                    let not_gc = self.a.create_label();
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, jit_fastpaths::JIT_GC_SAFEPOINT_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, not_gc);
                    let dlbl = self.deopt_label(deopt);
                    self.restore_caller_saved(mask);
                    self.a.mov_r_imm32(SCRATCH_GPR0, call_dst as u32);
                    self.a
                        .mov_mr16(Reg::Rbx, VM_GC_BAILOUT_CALL_DST_OFF, SCRATCH_GPR0);
                    self.a.jmp(dlbl);
                    self.a.bind_label(not_gc);
                }
                self.a.jmp(done);
                self.a.leave_cold();
            }
            Op::CallFastNative {
                callee,
                expected_oid,
                this_val,
                args,
                fast_kind,
                fn_addr,
            } => {
                let avals = self.func.value_list(args).to_vec();
                let argc = avals.len() as u32;
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();

                // Detect non-ASCII-only `RegExp.prototype.test(str)` (e.g. `/[\uD800-\uDFFF]/.test(s)`):
                // if `this_val` is proven by a `GuardExactBits` to a clean non-`g`/non-`y`/non-`i`
                // RegExp whose pattern requires code points >= 0x80, ASCII strings return `false`
                // inline in ~10 instructions with ZERO C-ABI calls and ZERO register spills!
                let non_ascii_re_oid: Option<u32> = if expected_oid == self.vm.orig_regexp_test_oid
                    && fast_kind == 1
                    && avals.len() == 1
                {
                    self.func
                        .insts
                        .iter()
                        .find_map(|inst| match inst.op {
                            Op::GuardExactBits { val, expected, .. } if val == this_val => {
                                Value::from_bits(expected).as_obj_id()
                            }
                            _ => None,
                        })
                        .filter(|&re_oid| {
                            self.vm.heap.objects.get(re_oid as usize).is_some_and(|ro| {
                                (ro.flags & FLAG_GC_FREE) == 0
                                    && ro.kind == ObjKind::RegExp
                                    && self
                                        .vm
                                        .heap
                                        .regexps
                                        .get(ro.extra as usize)
                                        .is_some_and(|re| {
                                            regex_pattern_requires_non_ascii(&re.pattern, &re.flags)
                                        })
                            })
                        })
                } else {
                    None
                };

                // Zero-C-ABI, zero-register-save inline fast paths for top hot JS builtins!
                let inline_kind = if expected_oid == self.vm.orig_array_is_array_oid
                    && fast_kind == 3
                    && avals.len() == 1
                {
                    1u8 // Array.isArray(x)
                } else if expected_oid == self.vm.orig_str_char_code_at_oid
                    && fast_kind == 1
                    && avals.len() == 1
                {
                    2u8 // str.charCodeAt(idx)
                } else if expected_oid == self.vm.orig_arr_some_oid
                    && fast_kind == 1
                    && avals.len() == 1
                {
                    3u8 // [].some(cb) empty-array short-circuit
                } else if (expected_oid == self.vm.orig_num_is_integer_oid
                    || expected_oid == self.vm.orig_num_is_safe_integer_oid
                    || expected_oid == self.vm.orig_num_is_finite_oid)
                    && fast_kind == 3
                    && avals.len() == 1
                {
                    4u8 // Number.isInteger/isSafeInteger/isFinite: TAG_INT => TRUE (0 calls!)
                } else if expected_oid == self.vm.orig_num_is_nan_oid
                    && fast_kind == 3
                    && avals.len() == 1
                {
                    5u8 // Number.isNaN: TAG_INT => FALSE (0 calls!)
                } else if non_ascii_re_oid.is_some() {
                    6u8 // Non-ASCII-only RegExp.prototype.test(asciiStr) => FALSE (0 calls!)
                } else {
                    0u8
                };

                if inline_kind != 0 {
                    let cold_fast_c = self.a.create_label();
                    let done_inline = self.a.create_label();
                    let slow = self.a.create_label();
                    let done_c = self.a.create_label();

                    // Verify `callee == TAG_OBJ | expected_oid` using ONLY SCRATCH_GPR0/1!
                    self.load_gpr(SCRATCH_GPR0, callee);
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, TAG_OBJ | (expected_oid as u64));
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, cold_fast_c);

                    if inline_kind == 1 {
                        // Inline `Array.isArray(x)`: 0 spills, 0 calls (Proxies fall back to C-ABI!).
                        let ret_false = self.a.create_label();
                        let ret_true = self.a.create_label();
                        self.load_gpr(SCRATCH_GPR0, avals[0]);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, ret_false);
                        self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.shl_ri(SCRATCH_GPR0, 6);
                        self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                        self.a.test_m8_i(SCRATCH_GPR0, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                        self.a.jcc(Cc::Ne, ret_false);
                        self.a
                            .cmp_m8_i(SCRATCH_GPR0, OBJ_KIND_OFF, ObjKind::Array as u8);
                        self.a.jcc(Cc::E, ret_true);
                        self.a
                            .cmp_m8_i(SCRATCH_GPR0, OBJ_KIND_OFF, ObjKind::Proxy as u8);
                        self.a.jcc(Cc::E, cold_fast_c);
                        self.a.bind_label(ret_false);
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                        self.a.jmp(done_inline);
                        self.a.bind_label(ret_true);
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::TRUE.bits());
                    } else if inline_kind == 2 {
                        // Inline ASCII `str.charCodeAt(idx)` (0 spills, 0 calls; handles inline 0..=24B
                        // via 3-qword SWAR, heap/slice/arena via `ascii_flag == 1`, and OOB -> `NaN`!).
                        let inline_str = self.a.create_label();
                        let len_24 = self.a.create_label();
                        let have_len = self.a.create_label();
                        let ret_nan = self.a.create_label();

                        self.load_gpr(SCRATCH_GPR0, this_val);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR0); // sid

                        self.load_gpr(SCRATCH_GPR1, avals[0]);
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1); // idx_bits
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        // R11 = &vm.strings_ptr[sid] (`sizeof(JsStr) == 24`)
                        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP1);
                        self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR0, SCRATCH_GPR0, 2, 0);
                        self.a.shl_ri(SCRATCH_GPR1, 3);
                        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                        self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);

                        // `tag < 0xFD` => inline `0..=24B`, else heap/slice/arena (`ptr@0, len@8, ascii_flag@16`).
                        self.a.cmp_m8_i(SCRATCH_GPR1, 23, 0xFD);
                        self.a.jcc(Cc::B, inline_str);

                        self.a.cmp_m8_i(SCRATCH_GPR1, 16, 1);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.mov_rm32(SCRATCH_GPR0, Reg::Rsp, OFF_TMP0);
                        self.a.cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, 8);
                        self.a.jcc(Cc::Ae, ret_nan);
                        self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                        self.a
                            .movzx_rm8_sib(SCRATCH_GPR0, SCRATCH_GPR1, SCRATCH_GPR0, 1, 0);
                        self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jmp(done_inline);

                        self.a.bind_label(inline_str);
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP1, SCRATCH_GPR1); // &JsStr
                        self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
                        self.a.shl_ri(SCRATCH_GPR0, 8); // drop tag byte 23; keeps bits 7 of bytes 16..22 aligned
                        self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP1);
                        self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 8);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a
                            .mov_r_imm64(SCRATCH_GPR1, 0x8080_8080_8080_8080u64);
                        self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP1);
                        self.a.movzx_rm8(SCRATCH_GPR0, SCRATCH_GPR1, 23);
                        self.a.test32_ri(SCRATCH_GPR0, 0x80);
                        self.a.jcc(Cc::E, len_24);
                        self.a.and32_ri(SCRATCH_GPR0, 0x7F);
                        self.a.jmp(have_len);
                        self.a.bind_label(len_24);
                        self.a.mov_r_imm32(SCRATCH_GPR0, 24);
                        self.a.bind_label(have_len);

                        self.a.mov_rm32(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                        self.a.cmp32_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.jcc(Cc::Ae, ret_nan);
                        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rsp, OFF_TMP1);
                        self.a
                            .movzx_rm8_sib(SCRATCH_GPR0, SCRATCH_GPR0, SCRATCH_GPR1, 1, 0);
                        self.a.mov_r_imm64(SCRATCH_GPR1, TAG_INT);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jmp(done_inline);

                        self.a.bind_label(ret_nan);
                        self.a.mov_r_imm64(SCRATCH_GPR0, f64::NAN.to_bits());
                    } else if inline_kind == 4 || inline_kind == 5 {
                        // Every 32-bit `TAG_INT` is ALWAYS an integer, safe integer, finite, and non-NaN!
                        // Non-`TAG_INT` (f64, NaN, Infinity, string, obj) falls back to cold fastpath!
                        self.load_gpr(SCRATCH_GPR0, avals[0]);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_INT_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        let ans = if inline_kind == 4 {
                            Value::TRUE.bits()
                        } else {
                            Value::FALSE.bits()
                        };
                        self.a.mov_r_imm64(SCRATCH_GPR0, ans);
                    } else if inline_kind == 6 {
                        // Inline ASCII fast-reject for non-ASCII-only `RegExp.prototype.test(str)`:
                        // Verifies `this_val == TAG_OBJ | re_oid`, `arg0` is `TAG_STR`, and all bytes
                        // of `JsStr` are ASCII (`< 0x80`) -> returns `Value::FALSE` with ZERO C-ABI calls!
                        let re_oid = non_ascii_re_oid.unwrap();
                        let inline_str = self.a.create_label();
                        let ret_false = self.a.create_label();

                        self.load_gpr(SCRATCH_GPR0, this_val);
                        self.a
                            .mov_r_imm64(SCRATCH_GPR1, TAG_OBJ | (re_oid as u64));
                        self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        self.load_gpr(SCRATCH_GPR0, avals[0]);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_STR_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        // R11 = &vm.strings_ptr[sid] (`sizeof(JsStr) == 24`)
                        self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.lea_sib(SCRATCH_GPR1, SCRATCH_GPR0, SCRATCH_GPR0, 2, 0);
                        self.a.shl_ri(SCRATCH_GPR1, 3);
                        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_STRINGS_PTR_OFF);
                        self.a.add_rr(SCRATCH_GPR1, SCRATCH_GPR0);

                        // `tag < 0xFD` => inline `0..=24B` (3-qword SWAR ASCII test),
                        // else heap/slice/arena (`ascii_flag@16 == 1`).
                        self.a.cmp_m8_i(SCRATCH_GPR1, 23, 0xFD);
                        self.a.jcc(Cc::B, inline_str);
                        self.a.cmp_m8_i(SCRATCH_GPR1, 16, 1);
                        self.a.jcc(Cc::E, ret_false);
                        self.a.jmp(cold_fast_c);

                        self.a.bind_label(inline_str);
                        self.a.mov_rm64(SCRATCH_GPR0, SCRATCH_GPR1, 16);
                        self.a.shl_ri(SCRATCH_GPR0, 8);
                        self.a.mov_mr64(Reg::Rsp, OFF_TMP0, SCRATCH_GPR1);
                        self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 0);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_TMP0);
                        self.a.mov_rm64(SCRATCH_GPR1, SCRATCH_GPR1, 8);
                        self.a.or_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a
                            .mov_r_imm64(SCRATCH_GPR1, 0x8080_8080_8080_8080u64);
                        self.a.test_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        self.a.bind_label(ret_false);
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                    } else {
                        // Inline empty-array short-circuit for `arr.some(cb)`:
                        // Verifies `arr` is live `ObjKind::Array` with `len == 0` AND `cb` is callable!
                        self.load_gpr(SCRATCH_GPR0, this_val);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.shl_ri(SCRATCH_GPR0, 6);
                        self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                        self.a.test_m8_i(SCRATCH_GPR0, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a
                            .cmp_m8_i(SCRATCH_GPR0, OBJ_KIND_OFF, ObjKind::Array as u8);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.mov_rm32(SCRATCH_GPR0, SCRATCH_GPR0, OBJ_EXTRA_OFF);
                        self.a.shl_ri(SCRATCH_GPR0, 4);
                        self.a
                            .mov_rm64(SCRATCH_GPR1, Reg::Rbx, VM_ARRAY_HEADERS_PTR_OFF);
                        self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                        self.a.cmp_m32_i(SCRATCH_GPR0, ARR_HDR_LEN_OFF, 0);
                        self.a.jcc(Cc::Ne, cold_fast_c);

                        // Spec: `[].some(notCallable)` MUST throw `TypeError` -> verify `cb` is Closure/NativeFn/BoundFn!
                        self.load_gpr(SCRATCH_GPR0, avals[0]);
                        self.a.mov_rr(SCRATCH_GPR1, SCRATCH_GPR0);
                        self.a.shr_ri(SCRATCH_GPR1, 48);
                        self.a.cmp32_ri(SCRATCH_GPR1, TAG_OBJ_HI);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.mov32_rr(SCRATCH_GPR0, SCRATCH_GPR0);
                        self.a.shl_ri(SCRATCH_GPR0, 6);
                        self.a.add_rr(SCRATCH_GPR0, Reg::R12);
                        self.a.test_m8_i(SCRATCH_GPR0, OBJ_FLAGS_OFF, FLAG_GC_FREE);
                        self.a.jcc(Cc::Ne, cold_fast_c);
                        self.a.movzx_rm8(SCRATCH_GPR0, SCRATCH_GPR0, OBJ_KIND_OFF);
                        self.a.sub32_ri(SCRATCH_GPR0, ObjKind::Closure as i32);
                        self.a.cmp32_ri(SCRATCH_GPR0, 2);
                        self.a.jcc(Cc::A, cold_fast_c);
                        self.a.mov_r_imm64(SCRATCH_GPR0, Value::FALSE.bits());
                    }

                    self.a.bind_label(done_inline);
                    if res.is_valid() {
                        self.store_gpr(res, SCRATCH_GPR0);
                    }

                    // Cold C-ABI fallback (runs `fn_addr` or `jit_call` with full caller-save!)
                    self.a.enter_cold();
                    self.a.bind_label(cold_fast_c);
                    self.save_caller_saved(mask);
                    self.load_arg_from_saved(SCRATCH_GPR0, callee, mask);
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, TAG_OBJ | (expected_oid as u64));
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, slow);
                    if fast_kind == 3 {
                        self.load_arg_from_saved(Reg::Rsi, avals[0], mask);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    } else {
                        self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                        self.load_arg_from_saved(Reg::Rdx, avals[0], mask);
                        self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    }
                    self.a.call_abs(fn_addr);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, self.epilogue_lbl);

                    self.a.bind_label(done_c);
                    if res.is_valid() {
                        self.a.mov_rr(SCRATCH_GPR0, Reg::Rax);
                    }
                    self.restore_caller_saved(mask);
                    self.a.jmp(done_inline);

                    self.a.bind_label(slow);
                    for (i, &av) in avals.iter().enumerate() {
                        self.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                        self.a
                            .mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                    }
                    self.load_arg_from_saved(Reg::Rsi, callee, mask);
                    self.load_arg_from_saved(Reg::Rdx, this_val, mask);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                    self.a.mov_r_imm32(Reg::R8, argc);
                    self.a.call_abs(jit_helpers::jit_call as *const () as usize);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, self.epilogue_lbl);
                    self.a.jmp(done_c);
                    self.a.leave_cold();
                } else {
                    let slow = self.a.create_label();
                    let done = self.a.create_label();

                    self.save_caller_saved(mask);
                    self.load_arg_from_saved(SCRATCH_GPR0, callee, mask);
                    self.a
                        .mov_r_imm64(SCRATCH_GPR1, TAG_OBJ | (expected_oid as u64));
                    self.a.cmp_rr(SCRATCH_GPR0, SCRATCH_GPR1);
                    self.a.jcc(Cc::Ne, slow);

                    match fast_kind {
                        0 => {
                            // (vm, this)
                            self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        }
                        1 => {
                            // (vm, this, arg0)
                            self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                            self.load_arg_from_saved(Reg::Rdx, avals[0], mask);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        }
                        2 => {
                            // (vm, this, arg0, arg1)
                            self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                            self.load_arg_from_saved(Reg::Rdx, avals[0], mask);
                            self.load_arg_from_saved(Reg::Rcx, avals[1], mask);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        }
                        3 => {
                            // Static 1-arg: (vm, arg0)
                            self.load_arg_from_saved(Reg::Rsi, avals[0], mask);
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        }
                        4 => {
                            // (vm, this, arg0, Value::EMPTY)
                            self.load_arg_from_saved(Reg::Rsi, this_val, mask);
                            self.load_arg_from_saved(Reg::Rdx, avals[0], mask);
                            self.a.mov_r_imm64(Reg::Rcx, Value::EMPTY.bits());
                            self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        }
                        _ => unreachable!(),
                    }
                    self.a.call_abs(fn_addr);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.mov_r_imm64(SCRATCH_GPR1, Value::EMPTY.bits());
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, slow);
                    self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, self.epilogue_lbl);

                    self.a.bind_label(done);
                    if res.is_valid() {
                        self.a.mov_rr(SCRATCH_GPR1, Reg::Rax);
                    }
                    self.restore_caller_saved(mask);
                    if res.is_valid() {
                        self.store_gpr(res, SCRATCH_GPR1);
                    }

                    self.a.enter_cold();
                    self.a.bind_label(slow);
                    for (i, &av) in avals.iter().enumerate() {
                        self.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                        self.a
                            .mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                    }
                    self.load_arg_from_saved(Reg::Rsi, callee, mask);
                    self.load_arg_from_saved(Reg::Rdx, this_val, mask);
                    self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                    self.a.lea(Reg::Rcx, Reg::Rsp, OFF_CALL_ARGS);
                    self.a.mov_r_imm32(Reg::R8, argc);
                    self.a.call_abs(jit_helpers::jit_call as *const () as usize);
                    self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                    self.a.mov_r_imm64(SCRATCH_GPR1, JIT_EXCEPTION_BITS);
                    self.a.cmp_rr(Reg::Rax, SCRATCH_GPR1);
                    self.a.jcc(Cc::E, self.epilogue_lbl);
                    self.a.jmp(done);
                    self.a.leave_cold();
                }
            }
            Op::ConstructJs { callee, args } => {
                let avals = self.func.value_list(args).to_vec();
                if avals.len() > MAX_STAGED_ARGS {
                    return Err("ConstructJs exceeds MAX_STAGED_ARGS".to_string());
                }
                self.emit_c_call_raw(
                    iid,
                    res,
                    jit_helpers::jit_construct as *const () as usize,
                    true,
                    |e, mask| {
                        for (i, &av) in avals.iter().enumerate() {
                            e.load_arg_from_saved(SCRATCH_GPR0, av, mask);
                            e.a.mov_mr64(Reg::Rsp, OFF_CALL_ARGS + (i as i32) * 8, SCRATCH_GPR0);
                        }
                        e.load_arg_from_saved(Reg::Rsi, callee, mask);
                        e.a.mov_rr(Reg::Rdi, Reg::Rbx);
                        e.a.lea(Reg::Rdx, Reg::Rsp, OFF_CALL_ARGS);
                        e.a.mov_r_imm32(Reg::Rcx, avals.len() as u32);
                    },
                );
            }
            Op::GcSafepoint { deopt } => {
                let dlbl = self.deopt_label(deopt);
                let cold_int = self.a.create_label();
                let int_ok = self.a.create_label();
                let cold_gc = self.a.create_label();
                let no_gc = self.a.create_label();

                // Hot path (unrestricted): 2 loads + 2 cmps + 2 predicted-not-taken branches.
                self.a
                    .mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_INTERRUPT_WORD_PTR_OFF);
                self.a.cmp_m32_i(SCRATCH_GPR0, 0, 0);
                self.a.jcc(Cc::Ne, cold_int);
                self.a.bind_label(int_ok);
                self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 0);
                self.a.jcc(Cc::Ne, cold_gc);
                self.a.bind_label(no_gc);

                self.a.enter_cold();
                // Unwind for GC when outermost (`jit_depth == 1`) OR under high sandbox heap
                // pressure (`gc_requested >= 2`, where `resume_from_jit_deopt` unwinds nested frames).
                // Never unwind while `native_depth > 0` (e.g. `Array.prototype.map` `JitHofEntry`).
                self.a.bind_label(cold_gc);
                self.a.cmp_m64_i(Reg::Rbx, VM_NATIVE_DEPTH_OFF, 0);
                self.a.jcc(Cc::Ne, no_gc);
                self.a.cmp_m64_i(Reg::Rbx, VM_JIT_DEPTH_OFF, 1);
                self.a.jcc(Cc::E, dlbl);
                self.a.cmp_m8_i(Reg::Rbx, VM_GC_REQUESTED_OFF, 2);
                self.a.jcc(Cc::Ae, dlbl);
                self.a.jmp(no_gc);

                // Sandbox interrupt / timeout / fuel poll WITHOUT deopting or incrementing
                // `jit_deopt_counts`! Keeps Turbo alive indefinitely under `convex_default()`
                // (`INTERRUPT_BUDGET_WATCH` set) while enforcing termination in < 10 ms!
                self.a.bind_label(cold_int);
                let mask = self
                    .ra
                    .live_across_inst
                    .get(&iid)
                    .copied()
                    .unwrap_or_default();
                self.save_caller_saved(mask);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a.mov_r_imm32(Reg::Rsi, 1);
                self.a
                    .call_abs(jit_helpers::jit_check_interrupt as *const () as usize);
                self.a.mov_rm64(Reg::R12, Reg::Rbx, VM_OBJECTS_PTR_OFF);
                self.a.test32_rr(Reg::Rax, Reg::Rax);
                self.a.jcc(Cc::Ne, self.epilogue_exc_lbl);
                self.restore_caller_saved(mask);
                self.a.jmp(int_ok);
                self.a.leave_cold();
            }

            // ---- Terminators ----
            Op::Jump { target, args } => {
                self.emit_edge_moves(target, args);
                if next_bb != Some(target) {
                    self.a.jmp(self.bb_labels[target.idx()]);
                }
            }
            Op::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                let cr = self.ensure_gpr(cond, SCRATCH_GPR0);
                self.a.test32_rr(cr, cr);
                if then_args.is_empty() && else_args.is_empty() {
                    if next_bb == Some(then_bb) {
                        self.a.jcc(Cc::E, self.bb_labels[else_bb.idx()]);
                    } else if next_bb == Some(else_bb) {
                        self.a.jcc(Cc::Ne, self.bb_labels[then_bb.idx()]);
                    } else {
                        self.a.jcc(Cc::Ne, self.bb_labels[then_bb.idx()]);
                        self.a.jmp(self.bb_labels[else_bb.idx()]);
                    }
                } else {
                    let else_tramp = self.a.create_label();
                    self.a.jcc(Cc::E, else_tramp);
                    self.emit_edge_moves(then_bb, then_args);
                    // Must ALWAYS jump over `else_tramp` (cannot fall through to `then_bb`!).
                    self.a.jmp(self.bb_labels[then_bb.idx()]);
                    self.a.bind_label(else_tramp);
                    self.emit_edge_moves(else_bb, else_args);
                    if next_bb != Some(else_bb) {
                        self.a.jmp(self.bb_labels[else_bb.idx()]);
                    }
                }
            }
            Op::ShapeSwitch {
                obj_ptr,
                cases,
                default_bb,
                default_args,
            } => {
                let pr = self.ensure_gpr(obj_ptr, SCRATCH_GPR0);
                let case_list = self.func.shape_case_slice(cases).to_vec();
                let def_tramp = self.a.create_label();
                self.a.cmp_m8_i(pr, OBJ_KIND_OFF, ObjKind::Proxy as u8);
                self.a.jcc(Cc::Ae, def_tramp);
                let bad_flags = if self.written_obj_ptrs.contains(&obj_ptr) {
                    FLAG_GC_FREE | FLAG_FROZEN | FLAG_HAS_OWN_META | FLAG_IS_PROTO
                } else {
                    FLAG_GC_FREE
                };
                self.a.test_m8_i(pr, OBJ_FLAGS_OFF, bad_flags);
                self.a.jcc(Cc::Ne, def_tramp);
                self.a.mov_rm32(SCRATCH_GPR0, pr, OBJ_SHAPE_OFF);

                let any_dyn_shape = case_list
                    .iter()
                    .any(|c| self.shape_slot_map.contains_key(&c.shape_id));
                if any_dyn_shape {
                    self.a.mov_rm64(SCRATCH_GPR1, Reg::Rsp, OFF_IC_BASE);
                }
                let mut case_tramps = Vec::with_capacity(case_list.len());
                for c in &case_list {
                    if let Some(&slot) = self.shape_slot_map.get(&c.shape_id) {
                        self.a
                            .cmp_rm32(SCRATCH_GPR0, SCRATCH_GPR1, (slot * 4) as i32);
                    } else {
                        self.a.cmp32_ri(SCRATCH_GPR0, c.shape_id as i32);
                    }
                    if c.args.is_empty() {
                        self.a.jcc(Cc::E, self.bb_labels[c.target.idx()]);
                        case_tramps.push(None);
                    } else {
                        let t = self.a.create_label();
                        self.a.jcc(Cc::E, t);
                        case_tramps.push(Some(t));
                    }
                }
                self.a.bind_label(def_tramp);
                self.emit_edge_moves(default_bb, default_args);
                self.a.jmp(self.bb_labels[default_bb.idx()]);

                for (c, tramp_opt) in case_list.into_iter().zip(case_tramps) {
                    if let Some(t) = tramp_opt {
                        self.a.bind_label(t);
                        self.emit_edge_moves(c.target, c.args);
                        self.a.jmp(self.bb_labels[c.target.idx()]);
                    }
                }
            }
            Op::Return { val } => {
                self.load_gpr(Reg::Rax, val);
                self.a.jmp(self.epilogue_lbl);
            }
            Op::ReturnUndefined => {
                self.a.mov_r_imm64(Reg::Rax, Value::UNDEFINED.bits());
                self.a.jmp(self.epilogue_lbl);
            }
            Op::ThrowJs { val } => {
                self.load_gpr(Reg::Rsi, val);
                self.a.mov_rr(Reg::Rdi, Reg::Rbx);
                self.a
                    .call_abs(jit_v06_helpers::jit_throw as *const () as usize);
                self.a.jmp(self.epilogue_lbl);
            }
            Op::Deopt { deopt } => {
                let dlbl = self.deopt_label(deopt);
                self.a.jmp(dlbl);
            }
        }
        Ok(())
    }

    /// Emit branchless L1 dirty-card write barrier from an `ObjPtr` register (preserving `obj_ptr`!).
    fn emit_write_barrier_for_ptr(&mut self, obj_ptr: Reg) {
        self.a.mov_rr(SCRATCH_GPR1, obj_ptr);
        self.a.sub_rr(SCRATCH_GPR1, Reg::R12);
        // oid = (ptr - R12) >> 6; card = (oid >> 9) & 8191 = ((ptr - R12) >> 15) & 8191!
        self.a.shr_ri(SCRATCH_GPR1, 15);
        self.a.and32_ri(SCRATCH_GPR1, 8191);
        self.a.mov_rm64(SCRATCH_GPR0, Reg::Rbx, VM_DIRTY_CARDS_PTR_OFF as i32);
        self.a.add_rr(SCRATCH_GPR0, SCRATCH_GPR1);
        self.a.mov_r_imm32(SCRATCH_GPR1, 1);
        self.a.mov_mr8(SCRATCH_GPR0, 0, SCRATCH_GPR1);
    }

    /// Helper for 2-address x86-64 32-bit GPR binary ops avoiding operand clobbering!
    fn prepare_binop_gpr32(&mut self, res: ValueId, a: ValueId, b: ValueId, comm: bool) -> Reg {
        let dst_loc = self.loc_of(res);
        let a_loc = self.loc_of(a);
        let b_loc = self.loc_of(b);
        match dst_loc {
            Loc::Gpr(d) => {
                if a_loc == Loc::Gpr(d) {
                    d
                } else if comm && b_loc == Loc::Gpr(d) {
                    d
                } else if b_loc == Loc::Gpr(d) {
                    // Non-commutative and dst == b: compute into SCRATCH_GPR0 first, then copy!
                    // Wait: easier to save b into SCRATCH_GPR1 first!
                    self.a.mov32_rr(SCRATCH_GPR1, d);
                    self.load_gpr(d, a);
                    d
                } else {
                    self.load_gpr(d, a);
                    d
                }
            }
            _ => {
                self.load_gpr(SCRATCH_GPR0, a);
                SCRATCH_GPR0
            }
        }
    }

    fn rhs_binop_gpr32(&mut self, dst: Reg, a: ValueId, b: ValueId, comm: bool) -> Reg {
        let a_loc = self.loc_of(a);
        let b_loc = self.loc_of(b);
        if comm && b_loc == Loc::Gpr(dst) && a_loc != Loc::Gpr(dst) {
            return self.ensure_gpr(a, SCRATCH_GPR1);
        }
        if !comm && b_loc == Loc::Gpr(dst) && a_loc != Loc::Gpr(dst) {
            // `prepare_binop_gpr32` saved `b` into SCRATCH_GPR1!
            return SCRATCH_GPR1;
        }
        self.ensure_gpr(b, SCRATCH_GPR1)
    }

    /// Helper for 2-address SSE2 `f64` binary ops (`dst, rhs`) without clobbering `b`!
    fn prepare_binop_xmm(&mut self, res: ValueId, a: ValueId, b: ValueId, comm: bool) -> (Xmm, Xmm) {
        let dst_loc = self.loc_of(res);
        let a_loc = self.loc_of(a);
        let b_loc = self.loc_of(b);
        match dst_loc {
            Loc::Xmm(d) => {
                if a_loc == Loc::Xmm(d) {
                    let rhs = self.ensure_xmm(b, SCRATCH_XMM1);
                    (d, rhs)
                } else if comm && b_loc == Loc::Xmm(d) {
                    let rhs = self.ensure_xmm(a, SCRATCH_XMM1);
                    (d, rhs)
                } else if b_loc == Loc::Xmm(d) {
                    self.a.movsd_rr(SCRATCH_XMM1, d);
                    self.load_xmm(d, a);
                    (d, SCRATCH_XMM1)
                } else {
                    self.load_xmm(d, a);
                    let rhs = self.ensure_xmm(b, SCRATCH_XMM1);
                    (d, rhs)
                }
            }
            _ => {
                self.load_xmm(SCRATCH_XMM0, a);
                let rhs = self.ensure_xmm(b, SCRATCH_XMM1);
                (SCRATCH_XMM0, rhs)
            }
        }
    }
}

// ============================================================================
// Lightweight C-ABI Fallback Helpers for Generic Tagged Operations
// ============================================================================

extern "C" fn turbo_get_upvalue(vm: *mut Vm, index: u32) -> u64 {
    let vm = unsafe { &*vm };
    let uv_id = unsafe { *vm.jit_closure_uv_ptr.add(index as usize) } as usize;
    match vm.heap.upvalues.get(uv_id).copied() {
        Some(kodra_vm::heap::UpvalueState::Closed(v)) => v.bits(),
        Some(kodra_vm::heap::UpvalueState::Open(slot)) => vm
            .regs
            .get(slot)
            .copied()
            .unwrap_or(Value::UNDEFINED)
            .bits(),
        None => Value::UNDEFINED.bits(),
    }
}

extern "C" fn turbo_set_upvalue(vm: *mut Vm, index: u32, val_bits: u64) {
    let vm = unsafe { &mut *vm };
    let uv_id = unsafe { *vm.jit_closure_uv_ptr.add(index as usize) } as usize;
    let val = Value::from_bits(val_bits);
    match vm.heap.upvalues.get_mut(uv_id) {
        Some(kodra_vm::heap::UpvalueState::Closed(v)) => *v = val,
        Some(kodra_vm::heap::UpvalueState::Open(slot)) => {
            let s = *slot;
            if s < vm.regs.len() {
                vm.regs[s] = val;
            }
        }
        None => {}
    }
}

extern "C" fn turbo_get_closed_upvalue(vm: *mut Vm, uv_id: u32) -> u64 {
    let vm = unsafe { &*vm };
    match vm.heap.upvalues.get(uv_id as usize).copied() {
        Some(kodra_vm::heap::UpvalueState::Closed(v)) => v.bits(),
        Some(kodra_vm::heap::UpvalueState::Open(slot)) => vm
            .regs
            .get(slot)
            .copied()
            .unwrap_or(Value::UNDEFINED)
            .bits(),
        None => Value::UNDEFINED.bits(),
    }
}

extern "C" fn turbo_get_callee_upvalue(
    vm: *mut Vm,
    closure_ptr: *const JsObject,
    index: u32,
) -> u64 {
    let vm = unsafe { &*vm };
    let cid = unsafe { (*closure_ptr).extra } as usize;
    let Some(&uv_id) = vm
        .heap
        .closures
        .get(cid)
        .and_then(|c| c.upvalues.get(index as usize))
    else {
        return Value::UNDEFINED.bits();
    };
    match vm.heap.upvalues.get(uv_id as usize).copied() {
        Some(kodra_vm::heap::UpvalueState::Closed(v)) => v.bits(),
        Some(kodra_vm::heap::UpvalueState::Open(slot)) => vm
            .regs
            .get(slot)
            .copied()
            .unwrap_or(Value::UNDEFINED)
            .bits(),
        None => Value::UNDEFINED.bits(),
    }
}

extern "C" fn turbo_set_callee_upvalue(
    vm: *mut Vm,
    closure_ptr: *const JsObject,
    index: u32,
    val_bits: u64,
) {
    let vm = unsafe { &mut *vm };
    let cid = unsafe { (*closure_ptr).extra } as usize;
    let Some(&uv_id) = vm
        .heap
        .closures
        .get(cid)
        .and_then(|c| c.upvalues.get(index as usize))
    else {
        return;
    };
    let val = Value::from_bits(val_bits);
    match vm.heap.upvalues.get_mut(uv_id as usize) {
        Some(kodra_vm::heap::UpvalueState::Closed(v)) => *v = val,
        Some(kodra_vm::heap::UpvalueState::Open(slot)) => {
            let s = *slot;
            if s < vm.regs.len() {
                vm.regs[s] = val;
            }
        }
        None => {}
    }
}

#[inline]
fn turbo_ic_insert(ic: &mut TurboPropIc, slot: TurboPropIcSlot, slot_epoch: u64) {
    // Preserve site metadata stored on `s0` (`flags`, `ic_idx`, `chunk_idx`).
    let (flags, ic_idx, chunk_idx) = (ic.s0.flags, ic.s0.ic_idx, ic.s0.chunk_idx);
    if slot.kind >= 3 && ic.ic_epoch != slot_epoch {
        // Any previously cached prototype/absent slot belonged to an older `ic_valid_epoch`.
        if ic.s0.kind >= 3 {
            ic.s0 = TurboPropIcSlot::EMPTY;
        }
        if ic.s1.kind >= 3 {
            ic.s1 = TurboPropIcSlot::EMPTY;
        }
        ic.ic_epoch = slot_epoch;
    }
    if ic.s0.shape_and_kind == slot.shape_and_kind {
        ic.s0 = slot;
    } else if ic.s1.shape_and_kind == slot.shape_and_kind {
        ic.s1 = slot;
    } else if ic.s0.kind == 0 {
        ic.s0 = slot;
    } else {
        ic.s1 = ic.s0;
        ic.s0 = slot;
    }
    ic.s0.flags = flags;
    ic.s0.ic_idx = ic_idx;
    ic.s0.chunk_idx = chunk_idx;
}

extern "C" fn turbo_get_prop_ic_fill(
    vm: *mut Vm,
    obj_bits: u64,
    chunk_idx: u32,
    ic_idx: u32,
    ic_ptr: *mut TurboPropIc,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let obj_val = Value::from_bits(obj_bits);
    let res = vm.get_prop_ic(obj_val, chunk_idx as usize, ic_idx as usize);
    vm.sync_jit_ptrs();
    let v = match res {
        Ok(v) => v,
        Err(e) => {
            vm.pending_exception_bits = e.bits();
            return JIT_EXCEPTION_BITS;
        }
    };
    if let Some(oid) = obj_val.as_obj_id() {
        if let Some(&obj) = vm.heap.objects.get(oid as usize) {
            if (obj.flags & FLAG_GC_FREE) == 0 && (obj.kind as u8) < (ObjKind::Proxy as u8) {
                let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
                let name = vm.interner.resolve(atom);
                let is_virtual = matches!(
                    (obj.kind, name),
                    (
                        ObjKind::Array
                            | ObjKind::TypedArray
                            | ObjKind::Closure
                            | ObjKind::BoundFn
                            | ObjKind::NativeFn,
                        "length"
                    ) | (ObjKind::Closure | ObjKind::BoundFn | ObjKind::NativeFn, "name")
                        | (ObjKind::Map | ObjKind::Set, "size")
                        | (ObjKind::RegExp, "lastIndex")
                );
                if !is_virtual && (obj.shape as usize) < vm.heap.shapes.shapes.len() {
                    let sh = vm.heap.shapes.get(obj.shape);
                    if !sh.may_have_own_accessor(atom) {
                        let key = (obj.shape as u64) | ((obj.kind as u64) << 32);
                        let new_slot = if let Some(slot_idx) = sh.lookup(atom) {
                            let idx = slot_idx as usize;
                            if idx < INLINE_SLOTS {
                                Some(TurboPropIcSlot {
                                    shape_and_kind: key,
                                    offset_or_idx: (16 + idx * 8) as u32,
                                    proto_oid: 0,
                                    kind: 1,
                                    flags: 0,
                                    ic_idx: 0,
                                    chunk_idx: 0,
                                })
                            } else {
                                Some(TurboPropIcSlot {
                                    shape_and_kind: key,
                                    offset_or_idx: (idx - INLINE_SLOTS) as u32,
                                    proto_oid: 0,
                                    kind: 2,
                                    flags: 0,
                                    ic_idx: 0,
                                    chunk_idx: 0,
                                })
                            }
                        } else {
                            // Walk clean prototype chain for ProtoInline / ProtoOverflow / Absent.
                            let mut cur_proto = sh.proto;
                            let mut depth = 0usize;
                            let mut found: Option<TurboPropIcSlot> = None;
                            let mut clean_end = true;
                            while cur_proto != kodra_vm::shape::INVALID_OBJ && depth < 16 {
                                depth += 1;
                                let Some(pobj) = vm.heap.objects.get(cur_proto as usize) else {
                                    clean_end = false;
                                    break;
                                };
                                if (pobj.flags & FLAG_GC_FREE) != 0
                                    || (pobj.flags & FLAG_IS_PROTO) == 0
                                    || (pobj.kind as u8) >= (ObjKind::Proxy as u8)
                                {
                                    clean_end = false;
                                    break;
                                }
                                let psh = vm.heap.shapes.get(pobj.shape);
                                if !vm.heap.accessors.is_empty()
                                    && vm.heap.accessors.contains_key(&(cur_proto, atom))
                                {
                                    // Cache clean compiled prototype getters (`kind == 6`) for
                                    // zero-reentry direct JIT->JIT dispatch!
                                    if let Some(acc) = vm.heap.accessors.get(&(cur_proto, atom)) {
                                        if let Some(getter_val) = acc.getter {
                                            if let Some(g_oid) = getter_val.as_obj_id() {
                                                if let Some(gobj) =
                                                    vm.heap.objects.get(g_oid as usize)
                                                {
                                                    if (gobj.flags & FLAG_GC_FREE) == 0
                                                        && gobj.kind == ObjKind::Closure
                                                    {
                                                        if let Some(cl) = vm
                                                            .heap
                                                            .closures
                                                            .get(gobj.extra as usize)
                                                        {
                                                            let gchunk = cl.chunk_idx as usize;
                                                            if vm
                                                                .jit_entries
                                                                .get(gchunk)
                                                                .copied()
                                                                .flatten()
                                                                .is_some()
                                                                && vm
                                                                    .jit_entry_flags
                                                                    .get(gchunk)
                                                                    .copied()
                                                                    .is_some_and(|ef| {
                                                                        (ef & (JIT_ENTRY_FLAG_CLASS_CTOR
                                                                            | JIT_ENTRY_FLAG_ASYNC_OR_GEN))
                                                                            == 0
                                                                    })
                                                            {
                                                                found = Some(TurboPropIcSlot {
                                                                    shape_and_kind: key,
                                                                    offset_or_idx: cl.chunk_idx,
                                                                    proto_oid: g_oid,
                                                                    kind: 6,
                                                                    flags: 0,
                                                                    ic_idx: 0,
                                                                    chunk_idx: 0,
                                                                });
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    clean_end = false;
                                    break;
                                }
                                if let Some(slot_idx) = psh.lookup(atom) {
                                    let idx = slot_idx as usize;
                                    found = Some(if idx < INLINE_SLOTS {
                                        TurboPropIcSlot {
                                            shape_and_kind: key,
                                            offset_or_idx: (16 + idx * 8) as u32,
                                            proto_oid: cur_proto,
                                            kind: 3,
                                            flags: 0,
                                            ic_idx: 0,
                                            chunk_idx: 0,
                                        }
                                    } else {
                                        TurboPropIcSlot {
                                            shape_and_kind: key,
                                            offset_or_idx: (idx - INLINE_SLOTS) as u32,
                                            proto_oid: cur_proto,
                                            kind: 4,
                                            flags: 0,
                                            ic_idx: 0,
                                            chunk_idx: 0,
                                        }
                                    });
                                    break;
                                }
                                cur_proto = psh.proto;
                            }
                            if found.is_some() {
                                found
                            } else if clean_end && cur_proto == kodra_vm::shape::INVALID_OBJ {
                                Some(TurboPropIcSlot {
                                    shape_and_kind: key,
                                    offset_or_idx: 0,
                                    proto_oid: 0,
                                    kind: 5,
                                    flags: 0,
                                    ic_idx: 0,
                                    chunk_idx: 0,
                                })
                            } else {
                                None
                            }
                        };
                        if let Some(slot) = new_slot {
                            if slot.kind >= 3 {
                                vm.watch_proto_atom(atom);
                            }
                            unsafe {
                                turbo_ic_insert(&mut *ic_ptr, slot, vm.ic_valid_epoch);
                            }
                        }
                    }
                }
            }
        }
    } else if obj_val.as_str_id().is_some() {
        // Cache `String.prototype` method/property lookups on primitive `TAG_STR` receivers!
        let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
        let name = vm.interner.resolve(atom);
        let is_index_or_length =
            name == "length" || name.as_bytes().first().is_some_and(u8::is_ascii_digit);
        if !is_index_or_length {
            let key = (TAG_STR_HI as u64) << 32;
            let mut cur_proto = vm.heap.string_proto;
            let mut depth = 0usize;
            let mut found: Option<TurboPropIcSlot> = None;
            let mut clean_end = true;
            while cur_proto != kodra_vm::shape::INVALID_OBJ && depth < 16 {
                depth += 1;
                let Some(pobj) = vm.heap.objects.get(cur_proto as usize) else {
                    clean_end = false;
                    break;
                };
                if (pobj.flags & FLAG_GC_FREE) != 0
                    || (pobj.flags & FLAG_IS_PROTO) == 0
                    || (pobj.kind as u8) >= (ObjKind::Proxy as u8)
                {
                    clean_end = false;
                    break;
                }
                let psh = vm.heap.shapes.get(pobj.shape);
                if !vm.heap.accessors.is_empty()
                    && vm.heap.accessors.contains_key(&(cur_proto, atom))
                {
                    clean_end = false;
                    break;
                }
                if let Some(slot_idx) = psh.lookup(atom) {
                    let idx = slot_idx as usize;
                    found = Some(if idx < INLINE_SLOTS {
                        TurboPropIcSlot {
                            shape_and_kind: key,
                            offset_or_idx: (16 + idx * 8) as u32,
                            proto_oid: cur_proto,
                            kind: 3,
                            flags: 0,
                            ic_idx: 0,
                            chunk_idx: 0,
                        }
                    } else {
                        TurboPropIcSlot {
                            shape_and_kind: key,
                            offset_or_idx: (idx - INLINE_SLOTS) as u32,
                            proto_oid: cur_proto,
                            kind: 4,
                            flags: 0,
                            ic_idx: 0,
                            chunk_idx: 0,
                        }
                    });
                    break;
                }
                cur_proto = psh.proto;
            }
            let new_slot = if found.is_some() {
                found
            } else if clean_end && cur_proto == kodra_vm::shape::INVALID_OBJ {
                Some(TurboPropIcSlot {
                    shape_and_kind: key,
                    offset_or_idx: 0,
                    proto_oid: 0,
                    kind: 5,
                    flags: 0,
                    ic_idx: 0,
                    chunk_idx: 0,
                })
            } else {
                None
            };
            if let Some(slot) = new_slot {
                if slot.kind >= 3 {
                    vm.watch_proto_atom(atom);
                }
                unsafe {
                    turbo_ic_insert(&mut *ic_ptr, slot, vm.ic_valid_epoch);
                }
            }
        }
    }
    v.bits()
}

extern "C" fn turbo_set_prop_ic_fill(
    vm: *mut Vm,
    obj_bits: u64,
    val_bits: u64,
    chunk_idx: u32,
    ic_idx: u32,
    ic_ptr: *mut TurboPropIc,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let obj_val = Value::from_bits(obj_bits);
    let val_v = Value::from_bits(val_bits);
    let pre = obj_val.as_obj_id().and_then(|oid| {
        let o = *vm.heap.objects.get(oid as usize)?;
        Some((oid, o.shape, o.kind, o.flags, o.slot_len))
    });
    let atom = if ic_idx == u16::MAX as u32 {
        kodra_ast::Atom(unsafe { (*ic_ptr).atom_id })
    } else {
        vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize)
    };
    let res = if ic_idx == u16::MAX as u32 {
        // Constant-string `BcOp::SetElem` lowered to `SetPropGeneric(ic_idx = u16::MAX)`:
        // fast direct `try_set_own_prop` on clean `Object.prototype` plain objects (zero string
        // allocation!), falling back to full `vm.set_elem` for everything else!
        let mut fast_done = false;
        if let Some((oid, pre_sh, pre_kind, pre_flags, _)) = pre {
            const FAST_FORBIDDEN: u8 = FLAG_GC_FREE
                | FLAG_FROZEN
                | FLAG_SEALED
                | FLAG_NON_EXTENSIBLE
                | FLAG_HAS_OWN_META
                | FLAG_IS_PROTO;
            let name = vm.interner.resolve(atom);
            let clean_key = name != "__proto__"
                && !name.starts_with("__kodra_priv_")
                && !name.as_bytes().first().is_some_and(u8::is_ascii_digit);
            if clean_key
                && oid != vm.global_obj
                && pre_kind == ObjKind::Plain
                && (pre_flags & FAST_FORBIDDEN) == 0
                && !vm.array_or_obj_proto_has_accessor
                && !vm.heap.oom_triggered
                && (pre_sh as usize) < vm.heap.shapes.shapes.len()
            {
                let sh = vm.heap.shapes.get(pre_sh);
                if sh.proto == vm.heap.object_proto
                    && !sh.has_own_accessor
                    && !sh.has_non_default_attrs()
                    && vm.heap.get_own_prop(vm.heap.object_proto, atom).is_none()
                    && vm.heap.try_set_own_prop(oid, atom, val_v).is_ok()
                {
                    fast_done = true;
                }
            }
        }
        if fast_done {
            Ok(())
        } else {
            let s = vm.interner.resolve(atom).to_owned();
            let k = Value::from_str_id(vm.heap.alloc_str(&s));
            vm.set_elem(obj_val, k, val_v)
        }
    } else {
        vm.set_prop_ic(obj_val, val_v, chunk_idx as usize, ic_idx as usize)
    };
    vm.sync_jit_ptrs();
    if let Err(e) = res {
        vm.pending_exception_bits = e.bits();
        return JIT_EXCEPTION_BITS;
    }
    if let Some((oid, pre_sh, pre_kind, pre_flags, pre_slot_len)) = pre {
        let forbidden = FLAG_GC_FREE | FLAG_FROZEN | FLAG_HAS_OWN_META | FLAG_IS_PROTO;
        if oid != vm.global_obj
            && (pre_kind as u8) < (ObjKind::Proxy as u8)
            && (pre_flags & forbidden) == 0
        {
            if let Some(&post) = vm.heap.objects.get(oid as usize) {
                if post.shape == pre_sh && (post.flags & forbidden) == 0 {
                    let name = vm.interner.resolve(atom);
                    let is_virtual = matches!(
                        (pre_kind, name),
                        (
                            ObjKind::Array
                                | ObjKind::TypedArray
                                | ObjKind::Closure
                                | ObjKind::BoundFn,
                            "length"
                        ) | (ObjKind::Closure | ObjKind::BoundFn, "name")
                    );
                    if !is_virtual && (pre_sh as usize) < vm.heap.shapes.shapes.len() {
                        let sh = vm.heap.shapes.get(pre_sh);
                        if !sh.may_have_own_accessor(atom) {
                            if let Some(slot_idx) = sh.lookup(atom) {
                                if sh.is_writable(slot_idx) {
                                    let idx = slot_idx as usize;
                                    let key = (pre_sh as u64) | ((pre_kind as u64) << 32);
                                    let slot = if idx < INLINE_SLOTS {
                                        TurboPropIcSlot {
                                            shape_and_kind: key,
                                            offset_or_idx: (16 + idx * 8) as u32,
                                            proto_oid: 0,
                                            kind: 1,
                                            flags: 0,
                                            ic_idx: 0,
                                            chunk_idx: 0,
                                        }
                                    } else {
                                        TurboPropIcSlot {
                                            shape_and_kind: key,
                                            offset_or_idx: (idx - INLINE_SLOTS) as u32,
                                            proto_oid: 0,
                                            kind: 2,
                                            flags: 0,
                                            ic_idx: 0,
                                            chunk_idx: 0,
                                        }
                                    };
                                    unsafe {
                                        turbo_ic_insert(&mut *ic_ptr, slot, 0);
                                    }
                                }
                            }
                        }
                    }
                } else if post.shape != pre_sh {
                    // Cache clean inline shape transitions (`kind == 3`, slots `0..INLINE_SLOTS`)
                    // on plain extensible objects with a clean prototype chain (no setter or
                    // non-writable inherited property for `atom`, watched via `ic_valid_epoch`!).
                    let trans_forbidden = forbidden | FLAG_NON_EXTENSIBLE | FLAG_SEALED;
                    let name = vm.interner.resolve(atom);
                    let clean_key = name != "__proto__"
                        && !name.starts_with("__kodra_priv_")
                        && !name.as_bytes().first().is_some_and(u8::is_ascii_digit);
                    if clean_key
                        && pre_kind == ObjKind::Plain
                        && post.kind == ObjKind::Plain
                        && (pre_flags & trans_forbidden) == 0
                        && (post.flags & trans_forbidden) == 0
                        && (pre_sh as usize) < vm.heap.shapes.shapes.len()
                        && (post.shape as usize) < vm.heap.shapes.shapes.len()
                    {
                        let old_sh = vm.heap.shapes.get(pre_sh);
                        let new_sh = vm.heap.shapes.get(post.shape);
                        let old_len = old_sh.prop_order.len();
                        let shape_ok = old_len < kodra_vm::shape::MAX_SHAPE_SLOTS
                            && !old_sh.has_own_accessor
                            && !new_sh.has_own_accessor
                            && !old_sh.has_non_default_attrs()
                            && !new_sh.has_non_default_attrs()
                            && old_sh.proto == new_sh.proto
                            && old_len + 1 == new_sh.prop_order.len()
                            && pre_slot_len as usize == old_len
                            && post.slot_len as usize == old_len + 1
                            && new_sh.lookup(atom) == Some(old_len as u16);
                        if shape_ok {
                            // Verify prototype chain has NO property or accessor for `atom`.
                            let mut cur_proto = old_sh.proto;
                            let mut depth = 0usize;
                            let mut clean_proto = true;
                            while cur_proto != kodra_vm::shape::INVALID_OBJ && depth < 16 {
                                depth += 1;
                                let Some(pobj) = vm.heap.objects.get(cur_proto as usize) else {
                                    clean_proto = false;
                                    break;
                                };
                                if (pobj.flags & FLAG_GC_FREE) != 0
                                    || (pobj.flags & FLAG_IS_PROTO) == 0
                                    || (pobj.kind as u8) >= (ObjKind::Proxy as u8)
                                {
                                    clean_proto = false;
                                    break;
                                }
                                let psh = vm.heap.shapes.get(pobj.shape);
                                if psh.lookup(atom).is_some()
                                    || (!vm.heap.accessors.is_empty()
                                        && vm.heap.accessors.contains_key(&(cur_proto, atom)))
                                {
                                    clean_proto = false;
                                    break;
                                }
                                cur_proto = psh.proto;
                            }
                            if clean_proto && cur_proto == kodra_vm::shape::INVALID_OBJ {
                                vm.watch_proto_atom(atom);
                                let slot = if old_len < INLINE_SLOTS {
                                    TurboPropIcSlot {
                                        shape_and_kind: (pre_sh as u64)
                                            | ((ObjKind::Plain as u64) << 32),
                                        offset_or_idx: (16 + old_len * 8) as u32,
                                        proto_oid: post.shape,
                                        kind: 3,
                                        flags: 0,
                                        ic_idx: 0,
                                        chunk_idx: 0,
                                    }
                                } else {
                                    TurboPropIcSlot {
                                        shape_and_kind: (pre_sh as u64)
                                            | ((ObjKind::Plain as u64) << 32),
                                        offset_or_idx: old_len as u32,
                                        proto_oid: post.shape,
                                        kind: 4,
                                        flags: 0,
                                        ic_idx: 0,
                                        chunk_idx: 0,
                                    }
                                };
                                unsafe {
                                    turbo_ic_insert(&mut *ic_ptr, slot, vm.ic_valid_epoch);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    0
}

/// Ultra-fast C-ABI target for `TurboPropIc kind == 4` (`OverflowTransition` on `SetPropGeneric`).
/// Called only after the shared stub proved `obj` is live, plain, extensible, unsealed,
/// `ic.ic_epoch == vm.ic_valid_epoch`, `obj.shape == pre_sh`, and `obj.slot_len == old_len`.
extern "C" fn turbo_set_prop_ov_trans_fast(
    vm: *mut Vm,
    oid: u32,
    val_bits: u64,
    old_len: u32,
    post_sh: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let val = Value::from_bits(val_bits);
    let prev_ov = vm.heap.objects[oid as usize].overflow;
    vm.heap.set_slot(oid, old_len as u16, val);
    if vm.heap.oom_triggered {
        vm.poll_jit_gc_request();
        if !vm.should_defer_oom_for_jit_unwind() {
            let exc = vm.trigger_termination(TerminationReason::OutOfMemory {
                used_bytes: vm.heap.allocated_bytes,
                limit_bytes: vm.heap.max_heap_bytes,
            });
            vm.sync_jit_ptrs();
            vm.pending_exception_bits = exc.bits();
            return JIT_EXCEPTION_BITS;
        }
    }
    if vm.heap.shape_slot_overflow {
        vm.heap.shape_slot_overflow = false;
        let exc = vm.throw_range_error("Too many object properties");
        vm.sync_jit_ptrs();
        vm.pending_exception_bits = exc.bits();
        return JIT_EXCEPTION_BITS;
    }
    vm.heap.objects[oid as usize].shape = post_sh;
    if prev_ov == NO_OVERFLOW
        || vm.overflow_headers_ptr != vm.heap.overflow_headers.as_ptr()
        || vm.objects_ptr != vm.heap.objects.as_ptr()
    {
        vm.sync_jit_ptrs();
    }
    0
}

/// O(1) shape + slot clone fast path for `Op::ObjectSpread` (`{ ...src, ... }`) when `dst` is a
/// fresh empty plain object and `src` is a clean plain object with default enumerable attributes.
/// Falls back to full `jit_object_spread` for Proxy, Array, accessors, non-enumerable or non-plain.
extern "C" fn turbo_object_spread_fast(vm: *mut Vm, dst_bits: u64, src_bits: u64) -> u64 {
    let vm_ref = unsafe { &mut *vm };
    if let (Some(doid), Some(soid)) = (
        Value::from_bits(dst_bits).as_obj_id(),
        Value::from_bits(src_bits).as_obj_id(),
    ) {
        if doid != soid && !vm_ref.heap.oom_triggered {
            if let (Some(&dst), Some(&src)) = (
                vm_ref.heap.objects.get(doid as usize),
                vm_ref.heap.objects.get(soid as usize),
            ) {
                const BAD_DST: u8 = FLAG_GC_FREE
                    | FLAG_FROZEN
                    | FLAG_SEALED
                    | FLAG_NON_EXTENSIBLE
                    | FLAG_HAS_OWN_META
                    | FLAG_IS_PROTO;
                const BAD_SRC: u8 = FLAG_GC_FREE | FLAG_HAS_OWN_META;
                if dst.kind == ObjKind::Plain
                    && dst.shape == vm_ref.heap.plain_root_shape
                    && dst.slot_len == 0
                    && dst.overflow == NO_OVERFLOW
                    && (dst.flags & BAD_DST) == 0
                    && src.kind == ObjKind::Plain
                    && (src.flags & BAD_SRC) == 0
                    && (src.shape as usize) < vm_ref.heap.shapes.shapes.len()
                {
                    let src_sh = vm_ref.heap.shapes.get(src.shape);
                    let nprops = src_sh.prop_order.len();
                    let ov_ok = nprops <= INLINE_SLOTS
                        || (src.overflow != NO_OVERFLOW
                            && vm_ref
                                .heap
                                .overflow_slots
                                .get(src.overflow as usize)
                                .is_some_and(|v| v.len() >= nprops - INLINE_SLOTS));
                    if ov_ok
                        && src_sh.proto == vm_ref.heap.object_proto
                        && !src_sh.has_own_accessor
                        && !src_sh.has_non_default_attrs()
                        && src.slot_len as usize == nprops
                        && !src_sh.prop_order.iter().any(|&a| {
                            let s = vm_ref.interner.resolve(a);
                            s.starts_with('\x01') && !s.starts_with("\x01sym:")
                        })
                    {
                        if nprops == 0 {
                            return Value::UNDEFINED.bits();
                        }
                        let new_ov = if nprops > INLINE_SLOTS {
                            let ov_len = vm_ref.heap.overflow_slots[src.overflow as usize].len();
                            if ov_len <= 16 {
                                let mut stack_buf = [Value::UNDEFINED; 16];
                                stack_buf[..ov_len].copy_from_slice(
                                    &vm_ref.heap.overflow_slots[src.overflow as usize],
                                );
                                vm_ref.heap.alloc_overflow_from_slice(&stack_buf[..ov_len])
                            } else {
                                let cloned =
                                    vm_ref.heap.overflow_slots[src.overflow as usize].clone();
                                vm_ref.heap.alloc_overflow(cloned)
                            }
                        } else {
                            NO_OVERFLOW
                        };
                        if vm_ref.heap.oom_triggered {
                            vm_ref.poll_jit_gc_request();
                            if !vm_ref.should_defer_oom_for_jit_unwind() {
                                let exc = vm_ref.trigger_termination(TerminationReason::OutOfMemory {
                                    used_bytes: vm_ref.heap.allocated_bytes,
                                    limit_bytes: vm_ref.heap.max_heap_bytes,
                                });
                                vm_ref.sync_jit_ptrs();
                                vm_ref.pending_exception_bits = exc.bits();
                                return JIT_EXCEPTION_BITS;
                            }
                        }
                        {
                            let dst_mut = &mut vm_ref.heap.objects[doid as usize];
                            dst_mut.shape = src.shape;
                            dst_mut.inline_slots = src.inline_slots;
                            dst_mut.slot_len = src.slot_len;
                            dst_mut.overflow = new_ov;
                        }
                        vm_ref.heap.mark_card_dirty(doid);
                        if new_ov != NO_OVERFLOW {
                            vm_ref.sync_jit_ptrs();
                        }
                        return Value::UNDEFINED.bits();
                    }
                }
            }
        }
    }
    jit_v06_helpers::jit_object_spread(vm, dst_bits, src_bits)
}

/// Run a comparison and box its result. Converting an object (or building the error) runs code
/// that can move the VM's tables, so the pointers cached for JIT code are refreshed.
#[inline]
fn turbo_compare(
    vm: *mut Vm,
    a: u64,
    b: u64,
    compare: impl FnOnce(&mut Vm, Value, Value) -> Result<bool, Value>,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let (a, b) = (Value::from_bits(a), Value::from_bits(b));
    let res = compare(vm, a, b);
    if a.is_obj() || b.is_obj() || res.is_err() {
        vm.sync_jit_ptrs();
    }
    match res {
        Ok(r) => Value::from_bool(r).bits(),
        Err(e) => {
            vm.pending_exception_bits = e.bits();
            JIT_EXCEPTION_BITS
        }
    }
}

extern "C" fn turbo_eq(vm: *mut Vm, a: u64, b: u64, is_neq: u32) -> u64 {
    turbo_compare(vm, a, b, |vm, a, b| {
        vm.try_abstract_eq(a, b).map(|eq| eq != (is_neq != 0))
    })
}

extern "C" fn turbo_lt(vm: *mut Vm, a: u64, b: u64) -> u64 {
    turbo_compare(vm, a, b, Vm::try_lt_values)
}

extern "C" fn turbo_lte(vm: *mut Vm, a: u64, b: u64) -> u64 {
    turbo_compare(vm, a, b, Vm::try_lte_values)
}

pub(crate) extern "C" fn turbo_str_substr_fast(
    vm: *mut Vm,
    str_bits: u64,
    start_bits: u64,
    len_bits: u64,
) -> u64 {
    let Some(sid) = Value::from_bits(str_bits).as_str_id() else {
        return Value::EMPTY.bits();
    };
    let vm_ref = unsafe { &*vm };
    let js = unsafe { vm_ref.heap.strings.get_unchecked(sid as usize) };
    if !js.is_ascii_fast() {
        return Value::EMPTY.bits();
    }
    let n = js.len() as i64;
    let sv = Value::from_bits(start_bits);
    let s_raw = if sv.is_int() {
        sv.as_int_unchecked() as i64
    } else if sv.is_undefined() || sv == Value::EMPTY {
        0
    } else {
        return Value::EMPTY.bits();
    };
    let start = if s_raw < 0 {
        (n + s_raw).max(0)
    } else {
        s_raw.min(n)
    };
    let lv = Value::from_bits(len_bits);
    let end = if lv.is_undefined() || lv == Value::EMPTY {
        n
    } else if lv.is_int() {
        let l = lv.as_int_unchecked() as i64;
        if l <= 0 {
            return Value::from_str_id(0).bits();
        }
        (start + l).min(n)
    } else {
        return Value::EMPTY.bits();
    };
    if start >= end {
        return Value::from_str_id(0).bits();
    }
    if start == 0 && end == n {
        return str_bits;
    }
    jit_fastpaths::jit_str_substring_fast(
        vm,
        str_bits,
        Value::from_int(start as i32).bits(),
        Value::from_int(end as i32).bits(),
    )
}

/// Returns `1` iff `obj_bits` is a live `ObjKind::RegExp` whose `last_index == 0`, else `0`.
extern "C" fn turbo_regexp_last_index_is_zero(vm: *const Vm, obj_bits: u64) -> u32 {
    let vm = unsafe { &*vm };
    let Some(oid) = Value::from_bits(obj_bits).as_obj_id() else {
        return 0;
    };
    vm.heap
        .objects
        .get(oid as usize)
        .filter(|o| (o.flags & FLAG_GC_FREE) == 0 && o.kind == ObjKind::RegExp)
        .and_then(|o| vm.heap.regexps.get(o.extra as usize))
        .is_some_and(|re| re.last_index == 0) as u32
}

/// C-ABI helper for `Op::DefinePropGeneric` (`BcOp::DefineProp` `flags == 0`, e.g. `{ a: 1, ...x }`).
pub extern "C" fn turbo_define_prop(
    vm: *mut Vm,
    obj_bits: u64,
    val_bits: u64,
    atom_u32: u32,
) -> u64 {
    let vm = unsafe { &mut *vm };
    let obj = Value::from_bits(obj_bits);
    let val = Value::from_bits(val_bits);
    let atom = kodra_ast::Atom(atom_u32);
    if let Some(oid) = obj.as_obj_id() {
        let o_obj = vm.heap.objects[oid as usize];
        let o_flags = o_obj.flags;
        let o_shape = o_obj.shape;
        let sh = vm.heap.shapes.get(o_shape);
        // Fast path: plain object with no custom property metadata (`FLAG_HAS_OWN_META == 1 << 7`),
        // no shape-embedded non-default attrs, and no own accessors on THIS shape -> zero string
        // allocation even when unrelated prototypes/objects elsewhere in the VM have getters!
        if (o_flags & FLAG_HAS_OWN_META) == 0
            && o_obj.kind == ObjKind::Plain
            && !sh.has_non_default_attrs()
            && !sh.has_own_accessor
            && !vm.heap.oom_triggered
            && vm.heap.try_set_own_prop(oid, atom, val).is_ok()
        {
            vm.sync_jit_ptrs();
            return Value::UNDEFINED.bits();
        }
        // Full spec fallback (handles `FLAG_HAS_OWN_META`, accessor removal, RangeError, OOM rescue).
        let s = vm.interner.resolve(atom).to_owned();
        let k = Value::from_str_id(vm.heap.alloc_str(&s));
        let res = vm.define_elem(obj, k, val);
        vm.sync_jit_ptrs();
        if let Err(e) = res {
            vm.pending_exception_bits = e.bits();
            return JIT_EXCEPTION_BITS;
        }
    }
    Value::UNDEFINED.bits()
}

pub(crate) extern "C" fn turbo_num_is_integer_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_num_is_integer_fast(a)
}

pub(crate) extern "C" fn turbo_num_is_safe_integer_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_num_is_safe_integer_fast(a)
}

pub(crate) extern "C" fn turbo_num_is_nan_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_num_is_nan_fast(a)
}

pub(crate) extern "C" fn turbo_num_is_finite_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_num_is_finite_fast(a)
}

pub(crate) extern "C" fn turbo_math_floor_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_floor_fast(a)
}

pub(crate) extern "C" fn turbo_math_ceil_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_ceil_fast(a)
}

pub(crate) extern "C" fn turbo_math_trunc_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_trunc_fast(a)
}

pub(crate) extern "C" fn turbo_math_round_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_round_fast(a)
}

pub(crate) extern "C" fn turbo_math_abs_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_abs_fast(a)
}

pub(crate) extern "C" fn turbo_math_sqrt_fast(_vm: *mut Vm, a: u64) -> u64 {
    jit_fastpaths::jit_math_sqrt_fast(a)
}

pub(crate) extern "C" fn turbo_math_imul_fast(_vm: *mut Vm, _this: u64, a: u64, b: u64) -> u64 {
    jit_fastpaths::jit_math_imul_fast(a, b)
}

extern "C" fn turbo_throw_stack_overflow(vm: *mut Vm) -> u64 {
    let vm = unsafe { &mut *vm };
    let exc = vm.throw_range_error("Maximum call stack size exceeded");
    vm.sync_jit_ptrs();
    vm.pending_exception_bits = exc.bits();
    JIT_EXCEPTION_BITS
}

/// Fast native `Array(arg0)` constructor (argc == 1): allocates dense hole-filled array for
/// `0 <= len <= 65_536` or 1-element array for non-number args; returns `EMPTY` on negative /
/// NaN / non-integer / huge lengths so `call_js_stub` falls back to `jit_call` (`RangeError` / sparse).
pub(crate) extern "C" fn turbo_array_ctor1_fast(vm: *mut Vm, arg0: u64) -> u64 {
    let vm = unsafe { &mut *vm };
    if vm.heap.oom_triggered {
        return Value::EMPTY.bits();
    }
    let v = Value::from_bits(arg0);
    if let Some(i) = v.as_int() {
        if i < 0 || (i as usize) > 65_536 {
            return Value::EMPTY.bits();
        }
        let oid = vm.heap.alloc_array_with_len(i as usize, Value::EMPTY);
        vm.sync_jit_ptrs();
        return Value::from_obj_id(oid).bits();
    }
    if let Some(f) = v.as_f64() {
        if !f.is_finite() || f < 0.0 || f > 65_536.0 || f.fract() != 0.0 {
            return Value::EMPTY.bits();
        }
        let oid = vm.heap.alloc_array_with_len(f as usize, Value::EMPTY);
        vm.sync_jit_ptrs();
        return Value::from_obj_id(oid).bits();
    }
    let oid = vm.heap.alloc_array_from_slice(&[v]);
    vm.sync_jit_ptrs();
    Value::from_obj_id(oid).bits()
}

extern "C" fn turbo_create_closure_parent_uvs(vm: *mut Vm, target_chunk: u32) -> u64 {
    let vm = unsafe { &mut *vm };
    let uv_len = vm.program.chunks[target_chunk as usize].upvalues.len();
    let oid = if uv_len == 0 {
        vm.heap.alloc_closure_from_slice(target_chunk, &[])
    } else if uv_len <= 16 {
        let mut buf = [0u32; 16];
        let tch = &vm.program.chunks[target_chunk as usize];
        for (dst, u) in buf[..uv_len].iter_mut().zip(tch.upvalues.iter()) {
            *dst = unsafe { *vm.jit_closure_uv_ptr.add(u.index as usize) };
        }
        vm.heap.alloc_closure_from_slice(target_chunk, &buf[..uv_len])
    } else {
        let uvs: Vec<u32> = vm.program.chunks[target_chunk as usize]
            .upvalues
            .iter()
            .map(|u| unsafe { *vm.jit_closure_uv_ptr.add(u.index as usize) })
            .collect();
        vm.heap.alloc_closure_from_slice(target_chunk, &uvs)
    };
    vm.init_closure_proto(oid, target_chunk as usize);
    vm.sync_jit_ptrs();
    Value::from_obj_id(oid).bits()
}

extern "C" fn turbo_call_js_ic_fill(
    vm: *mut Vm,
    callee: u64,
    this_val: u64,
    args_ptr: *const u64,
    packed_argc: u32,
    cell_ptr: *mut TurboCallIc,
) -> u64 {
    let real_argc = packed_argc & (CALL_ARGC_MASK as u32);
    let is_method = (packed_argc >> 31) != 0;
    let unwindable = (packed_argc & CALL_UNWINDABLE_FLAG) != 0;
    let res = if unwindable {
        jit_helpers::jit_call_at_unwindable(vm, callee, this_val, args_ptr, real_argc, u64::MAX)
    } else {
        jit_helpers::jit_call(vm, callee, this_val, args_ptr, real_argc)
    };
    if res == JIT_EXCEPTION_BITS
        || res == jit_fastpaths::JIT_GC_SAFEPOINT_BITS
        || cell_ptr.is_null()
    {
        return res;
    }
    let vm_ref = unsafe { &*vm };
    let Some(oid) = Value::from_bits(callee).as_obj_id() else {
        return res;
    };
    let Some(hdr) = vm_ref.heap.objects.get(oid as usize) else {
        return res;
    };
    if (hdr.flags & FLAG_GC_FREE) != 0 {
        return res;
    }
    let mut slot: Option<TurboCallIcSlot> = None;
    match hdr.kind {
        ObjKind::Closure => {
            if let Some(cl) = vm_ref.heap.closures.get(hdr.extra as usize) {
                let tchunk = cl.chunk_idx as usize;
                if vm_ref.jit_entries.get(tchunk).copied().flatten().is_some() {
                    if let Some(&eflags) = vm_ref.jit_entry_flags.get(tchunk) {
                        let disallowed = (eflags
                            & (JIT_ENTRY_FLAG_CLASS_CTOR | JIT_ENTRY_FLAG_ASYNC_OR_GEN))
                            != 0;
                        let safe_this = (eflags
                            & (JIT_ENTRY_FLAG_STRICT_OR_ARROW | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL))
                            != 0;
                        if !disallowed && (safe_this || is_method) {
                            slot = Some(TurboCallIcSlot {
                                callee_bits: callee,
                                uv_ptr: cl.upvalues.as_ptr() as u64,
                                bound_this: 0,
                                chunk_idx: cl.chunk_idx,
                                closure_oid: oid,
                                flags: if safe_this { 0 } else { 2 },
                                _pad: 0,
                            });
                        }
                    }
                }
            }
        }
        ObjKind::BoundFn => {
            if let Some(bf) = vm_ref.heap.bound_fns.get(hdr.extra as usize) {
                if bf.bound_args.is_empty() {
                    if let Some(tobj) = vm_ref.heap.objects.get(bf.target as usize) {
                        if (tobj.flags & FLAG_GC_FREE) == 0 && tobj.kind == ObjKind::Closure {
                            if let Some(cl) = vm_ref.heap.closures.get(tobj.extra as usize) {
                                let tchunk = cl.chunk_idx as usize;
                                if vm_ref.jit_entries.get(tchunk).copied().flatten().is_some() {
                                    if let Some(&eflags) = vm_ref.jit_entry_flags.get(tchunk) {
                                        let disallowed = (eflags
                                            & (JIT_ENTRY_FLAG_CLASS_CTOR
                                                | JIT_ENTRY_FLAG_ASYNC_OR_GEN))
                                            != 0;
                                        let this_ok = (eflags
                                            & (JIT_ENTRY_FLAG_STRICT_OR_ARROW
                                                | JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL))
                                            != 0
                                            || bf.bound_this.is_obj();
                                        if !disallowed && this_ok {
                                            slot = Some(TurboCallIcSlot {
                                                callee_bits: callee,
                                                uv_ptr: cl.upvalues.as_ptr() as u64,
                                                bound_this: bf.bound_this.bits(),
                                                chunk_idx: cl.chunk_idx,
                                                closure_oid: bf.target,
                                                flags: 1,
                                                _pad: 0,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ObjKind::NativeFn => {
            use kodra_vm::jit_fastpaths as fp;
            let hit: Option<(u32, usize)> = if is_method && oid == vm_ref.orig_fn_call_oid {
                Some((5, fp::jit_fn_call_fast as *const () as usize))
            } else if real_argc == 1 {
                if oid == vm_ref.orig_array_is_array_oid {
                    Some((3, fp::jit_array_is_array_fast as *const () as usize))
                } else if oid == vm_ref.orig_object_keys_oid {
                    Some((3, fp::jit_object_keys_fast as *const () as usize))
                } else if oid == vm_ref.orig_object_values_oid {
                    Some((3, fp::jit_object_values_fast as *const () as usize))
                } else if oid == vm_ref.orig_object_entries_oid {
                    Some((3, fp::jit_object_entries_fast as *const () as usize))
                } else if oid == vm_ref.orig_num_is_integer_oid {
                    Some((3, turbo_num_is_integer_fast as *const () as usize))
                } else if oid == vm_ref.orig_num_is_safe_integer_oid {
                    Some((3, turbo_num_is_safe_integer_fast as *const () as usize))
                } else if oid == vm_ref.orig_num_is_nan_oid {
                    Some((3, turbo_num_is_nan_fast as *const () as usize))
                } else if oid == vm_ref.orig_num_is_finite_oid {
                    Some((3, turbo_num_is_finite_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_floor_oid {
                    Some((3, turbo_math_floor_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_ceil_oid {
                    Some((3, turbo_math_ceil_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_trunc_oid {
                    Some((3, turbo_math_trunc_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_round_oid {
                    Some((3, turbo_math_round_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_abs_oid {
                    Some((3, turbo_math_abs_fast as *const () as usize))
                } else if oid == vm_ref.orig_math_sqrt_oid {
                    Some((3, turbo_math_sqrt_fast as *const () as usize))
                } else if !is_method
                    && vm_ref
                        .heap
                        .native_fns
                        .get(hdr.extra as usize)
                        .is_some_and(|nf| nf.name == kodra_ast::atoms::ARRAY)
                    && vm_ref
                        .heap
                        .get_own_prop(oid, kodra_ast::atoms::PROTOTYPE)
                        == Some(Value::from_obj_id(vm_ref.heap.array_proto))
                    && vm_ref
                        .interner
                        .lookup("isArray")
                        .and_then(|a| vm_ref.heap.get_own_prop(oid, a))
                        == Some(Value::from_obj_id(vm_ref.orig_array_is_array_oid))
                {
                    Some((3, turbo_array_ctor1_fast as *const () as usize))
                } else if is_method {
                    if oid == vm_ref.orig_array_push_oid {
                        Some((1, fp::jit_array_push1_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_char_code_at_oid {
                        Some((1, fp::jit_str_char_code_at_method_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_slice_oid {
                        Some((4, fp::jit_str_slice2_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_substring_oid {
                        Some((4, fp::jit_str_substring_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_substr_oid {
                        Some((4, turbo_str_substr_fast as *const () as usize))
                    } else if oid == vm_ref.orig_arr_at_oid {
                        Some((1, fp::jit_array_at_fast as *const () as usize))
                    } else if oid == vm_ref.orig_arr_some_oid {
                        Some((1, fp::jit_array_some_fast as *const () as usize))
                    } else if oid == vm_ref.orig_regexp_test_oid {
                        Some((1, fp::jit_regexp_test_fast as *const () as usize))
                    } else if oid == vm_ref.orig_regexp_exec_oid {
                        Some((1, fp::jit_regexp_exec_fast as *const () as usize))
                    } else if oid == vm_ref.orig_map_get_oid {
                        Some((1, fp::jit_map_get_fast as *const () as usize))
                    } else if oid == vm_ref.orig_map_has_oid {
                        Some((1, fp::jit_map_has_fast as *const () as usize))
                    } else if oid == vm_ref.orig_set_has_oid {
                        Some((1, fp::jit_set_has_fast as *const () as usize))
                    } else if oid == vm_ref.orig_set_add_oid {
                        Some((1, fp::jit_set_add_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some((1, fp::jit_str_index_of_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some((1, fp::jit_str_starts_with_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_ends_with_oid {
                        Some((1, fp::jit_str_ends_with_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_match_oid {
                        Some((1, fp::jit_str_match_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_split_oid {
                        Some((1, fp::jit_str_split1_fast as *const () as usize))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if is_method && real_argc == 0 {
                if oid == vm_ref.orig_array_pop_oid {
                    Some((0, fp::jit_array_pop_fast as *const () as usize))
                } else if oid == vm_ref.orig_str_to_lower_oid {
                    Some((0, fp::jit_str_to_lower_fast as *const () as usize))
                } else if oid == vm_ref.orig_str_trim_oid {
                    Some((0, fp::jit_str_trim_fast as *const () as usize))
                } else {
                    None
                }
            } else if real_argc == 2 {
                if oid == vm_ref.orig_math_imul_oid {
                    Some((2, turbo_math_imul_fast as *const () as usize))
                } else if is_method {
                    if oid == vm_ref.orig_str_slice_oid {
                        Some((2, fp::jit_str_slice2_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_substring_oid {
                        Some((2, fp::jit_str_substring_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_substr_oid {
                        Some((2, turbo_str_substr_fast as *const () as usize))
                    } else if oid == vm_ref.orig_map_set_oid {
                        Some((2, fp::jit_map_set_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_index_of_oid {
                        Some((2, fp::jit_str_index_of_from_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_starts_with_oid {
                        Some((2, fp::jit_str_starts_with_pos_fast as *const () as usize))
                    } else if oid == vm_ref.orig_str_replace_oid {
                        Some((2, fp::jit_str_replace_fast as *const () as usize))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((fast_kind, fn_addr)) = hit {
                slot = Some(TurboCallIcSlot {
                    callee_bits: callee,
                    uv_ptr: fn_addr as u64,
                    bound_this: 0,
                    chunk_idx: fast_kind,
                    closure_oid: oid,
                    flags: CALL_SLOT_FLAG_NATIVE,
                    _pad: 0,
                });
            } else {
                // Negative-cache unaccelerated NativeFns so hot calls jump straight to `jit_call`!
                slot = Some(TurboCallIcSlot {
                    callee_bits: callee,
                    uv_ptr: 0,
                    bound_this: 0,
                    chunk_idx: 0,
                    closure_oid: oid,
                    flags: CALL_SLOT_FLAG_NEG,
                    _pad: 0,
                });
            }
        }
        _ => {}
    }
    if let Some(new_slot) = slot {
        let cell = unsafe { &mut *cell_ptr };
        let cur_gc = vm_ref.heap.total_gc_runs as u64;
        if cell.gc_runs != cur_gc {
            cell.gc_runs = cur_gc;
            cell.slots = [TurboCallIcSlot::EMPTY; CALL_IC_WAYS];
            cell.slots[0] = new_slot;
        } else if let Some(pos) = cell
            .slots
            .iter()
            .position(|s| s.callee_bits == new_slot.callee_bits)
        {
            cell.slots[pos] = new_slot;
        } else {
            cell.slots.copy_within(0..(CALL_IC_WAYS - 1), 1);
            cell.slots[0] = new_slot;
        }
    }
    res
}

extern "C" fn turbo_get_elem_ic_fill(
    vm: *mut Vm,
    obj: u64,
    key: u64,
    cell_ptr: *mut TurboStrElemIc,
) -> u64 {
    let res = jit_helpers::jit_get_elem(vm, obj, key);
    if res == JIT_EXCEPTION_BITS || cell_ptr.is_null() {
        return res;
    }
    let vm_mut = unsafe { &mut *vm };
    let Some(oid) = Value::from_bits(obj).as_obj_id() else {
        return res;
    };
    let key_val = Value::from_bits(key);
    let (key_id, is_sym, atom, is_special, is_index_like) = if let Some(sid) = key_val.as_str_id() {
        if sid >= 0x8000_0000 {
            return res;
        }
        let key_str = vm_mut.heap.str_ref(sid);
        let is_special = matches!(key_str, "length" | "name" | "size" | "lastIndex");
        let is_index_like = key_str
            .as_bytes()
            .first()
            .is_some_and(|&b| b.is_ascii_digit() || b == b'-');
        let Some(atom) = vm_mut.interner.lookup(key_str) else {
            return res;
        };
        (sid, false, atom, is_special, is_index_like)
    } else if let Some(sym_id) = key_val.as_sym_id() {
        if sym_id >= 0x8000_0000 {
            return res;
        }
        let sym_key = format!("\x01sym:{sym_id}");
        let Some(atom) = vm_mut.interner.lookup(&sym_key) else {
            return res;
        };
        (sym_id, true, atom, false, false)
    } else {
        return res;
    };
    let Some(&hdr) = vm_mut.heap.objects.get(oid as usize) else {
        return res;
    };
    if (hdr.kind as u8) >= (ObjKind::Proxy as u8) || (hdr.flags & FLAG_GC_FREE) != 0 {
        return res;
    }
    if (is_special || is_index_like) && hdr.kind != ObjKind::Plain {
        return res;
    }
    let sh = vm_mut.heap.shapes.get(hdr.shape);
    if sh.has_own_accessor {
        return res;
    }
    if !vm_mut.heap.accessors.is_empty() && vm_mut.heap.accessors.contains_key(&(oid, atom)) {
        return res;
    }
    let enc = if let Some(slot) = sh.lookup(atom) {
        if (slot as usize) < INLINE_SLOTS {
            16u32 + (slot as u32) * 8
        } else {
            64u32 + ((slot as usize) - INLINE_SLOTS) as u32
        }
    } else {
        // Only cache `Absent` (`u32::MAX` -> `undefined`) on `ObjKind::Plain` objects so exotic
        // indexed/string/arguments objects never falsely hit `undefined` on numeric string keys!
        if hdr.kind != ObjKind::Plain {
            return res;
        }
        // Walk prototype chain to prove `Absent` (`u32::MAX` -> `undefined`) cleanly!
        let mut cur_proto = sh.proto;
        let mut depth = 0usize;
        let mut clean_absent = true;
        while cur_proto != kodra_vm::shape::INVALID_OBJ && depth < 16 {
            depth += 1;
            let Some(pobj) = vm_mut.heap.objects.get(cur_proto as usize) else {
                clean_absent = false;
                break;
            };
            if (pobj.flags & FLAG_GC_FREE) != 0
                || (pobj.flags & FLAG_IS_PROTO) == 0
                || (pobj.kind as u8) >= (ObjKind::Proxy as u8)
            {
                clean_absent = false;
                break;
            }
            let psh = vm_mut.heap.shapes.get(pobj.shape);
            if psh.lookup(atom).is_some()
                || (!vm_mut.heap.accessors.is_empty()
                    && vm_mut.heap.accessors.contains_key(&(cur_proto, atom)))
            {
                clean_absent = false;
                break;
            }
            cur_proto = psh.proto;
        }
        if !clean_absent || cur_proto != kodra_vm::shape::INVALID_OBJ {
            return res;
        }
        vm_mut.watch_proto_atom(atom);
        u32::MAX
    };
    let tag = (hdr.shape as u64)
        | ((key_id as u64) << 32)
        | if is_sym { 1u64 << 63 } else { 0 };
    let cell = unsafe { &mut *cell_ptr };
    let cur_gc = vm_mut.heap.total_gc_runs as u64;
    let cur_ep = vm_mut.ic_valid_epoch;
    if cell.gc_runs != cur_gc || (enc == u32::MAX && cell.ic_epoch != cur_ep) {
        cell.gc_runs = cur_gc;
        cell.ic_epoch = cur_ep;
        cell.tags = [u64::MAX; 4];
        cell.encs = [0; 4];
        cell.next_slot = 0;
    }
    for i in 0..4 {
        if cell.tags[i] == tag {
            cell.encs[i] = enc;
            return res;
        }
    }
    let idx = (cell.next_slot as usize) & 3;
    cell.tags[idx] = tag;
    cell.encs[idx] = enc;
    cell.next_slot = cell.next_slot.wrapping_add(1);
    res
}

/// Cold-stub 2-phase lazy materializer for scalar-replaced objects & arrays (`DeoptMatPlan`).
/// Runs strictly inside the cold deopt stub (while `jit_depth > 0`, so ZERO GC can interleave
/// between Phase 1 allocation and Phase 2 field/element population!). Returns updated `this_bits`,
/// or `JIT_EXCEPTION_BITS` cleanly on OOM/exception (NEVER clobbering `oid == 0`!).
extern "C" fn turbo_deopt_from_table(
    vm: *mut Vm,
    table_ptr: *const CompiledDeoptTable,
    entry_idx: u32,
    snap_ptr: *const u64,
    frame_rsp: *const u8,
) -> u64 {
    let table = unsafe { &*table_ptr };
    let entry = &table.entries[entry_idx as usize];
    unsafe {
        (*vm).record_turbo_deopt_pc(table.chunk_idx, entry.resume_pc);
    }
    let objects_base = unsafe { (*vm).objects_ptr as u64 };
    let gprs = unsafe { std::slice::from_raw_parts(snap_ptr, 16) };
    let xmms = unsafe { std::slice::from_raw_parts(snap_ptr.add(16), 14) };
    let read_boxed = |repr: Repr, loc: DeoptSrcLoc, as_u32: bool| -> u64 {
        let raw = match loc {
            DeoptSrcLoc::Gpr(r) => gprs[r as usize],
            DeoptSrcLoc::Xmm(x) => xmms[x as usize],
            DeoptSrcLoc::Spill(slot) => unsafe {
                *(frame_rsp.add((OFF_SPILLS + (slot as i32) * 8) as usize) as *const u64)
            },
            DeoptSrcLoc::Undef => {
                return match repr {
                    Repr::Tagged | Repr::Void => Value::UNDEFINED.bits(),
                    Repr::Int32 => TAG_INT,
                    Repr::Float64 => 0,
                    Repr::Bool => TAG_PRIM | 2,
                    Repr::ObjPtr => TAG_OBJ,
                };
            }
        };
        match repr {
            Repr::Tagged => raw,
            Repr::Int32 if as_u32 => {
                let u = raw as u32;
                if u <= (i32::MAX as u32) {
                    TAG_INT | (u as u64)
                } else {
                    (u as f64).to_bits()
                }
            }
            Repr::Int32 => TAG_INT | (raw & 0xFFFF_FFFF),
            Repr::Float64 => raw,
            Repr::Bool => TAG_PRIM | (((raw as u32).wrapping_add(2)) as u64),
            Repr::ObjPtr => TAG_OBJ | (raw.wrapping_sub(objects_base) >> 6),
            Repr::Void => Value::UNDEFINED.bits(),
        }
    };

    let frame_regs = table.frame_regs as usize;
    let mut stack_regs = [Value::UNDEFINED.bits(); 256];
    let mut heap_regs: Vec<u64> = Vec::new();
    let regs: &mut [u64] = if frame_regs <= stack_regs.len() {
        &mut stack_regs[..frame_regs]
    } else {
        heap_regs.resize(frame_regs, Value::UNDEFINED.bits());
        &mut heap_regs
    };
    for dv in &entry.vregs {
        if (dv.vreg as usize) < frame_regs {
            regs[dv.vreg as usize] = read_boxed(dv.repr, dv.loc, dv.as_u32);
        }
    }
    let mut this_bits = if entry.has_explicit_this {
        read_boxed(entry.this_repr, entry.this_loc, false)
    } else {
        unsafe { *(frame_rsp.add(OFF_THIS as usize) as *const u64) }
    };

    if let Some(ref plan) = entry.mat_plan {
        let mut ssa_and_this = Vec::with_capacity(entry.mat_scalars.len() + 1);
        for &(repr, loc) in &entry.mat_scalars {
            ssa_and_this.push(read_boxed(repr, loc, false));
        }
        ssa_and_this.push(this_bits);
        let new_this = turbo_deopt_materialize(
            vm,
            plan as *const CompiledDeoptMatPlan,
            regs.as_mut_ptr(),
            frame_regs as u32,
            ssa_and_this.as_ptr(),
        );
        if new_this == JIT_EXCEPTION_BITS {
            return JIT_EXCEPTION_BITS;
        }
        this_bits = new_this;
    }

    jit_v06_helpers::jit_deopt_resume(
        vm,
        table.chunk_idx,
        entry.resume_pc,
        regs.as_ptr(),
        frame_regs as u32,
        this_bits,
    )
}

extern "C" fn turbo_deopt_materialize(
    vm: *mut Vm,
    plan_ptr: *const CompiledDeoptMatPlan,
    regs_ptr: *mut u64,
    num_regs: u32,
    ssa_and_this_ptr: *const u64,
) -> u64 {
    #[inline]
    fn check_oom_or_term(vm_mut: &mut Vm) -> bool {
        if vm_mut.is_sandbox_terminated() {
            if vm_mut.pending_exception_bits == 0 {
                let _ = jit_helpers::jit_check_interrupt(vm_mut as *mut Vm, 0);
            }
            vm_mut.sync_jit_ptrs();
            return true;
        }
        if vm_mut.heap.oom_triggered {
            vm_mut.poll_jit_gc_request();
            if !vm_mut.should_defer_oom_for_jit_unwind() {
                let exc = vm_mut.trigger_termination(TerminationReason::OutOfMemory {
                    used_bytes: vm_mut.heap.allocated_bytes,
                    limit_bytes: vm_mut.heap.max_heap_bytes,
                });
                vm_mut.pending_exception_bits = exc.bits();
                vm_mut.sync_jit_ptrs();
                return true;
            }
        }
        false
    }

    let vm_pre = unsafe { &mut *vm };
    if check_oom_or_term(vm_pre) {
        return JIT_EXCEPTION_BITS;
    }

    let plan = unsafe { &*plan_ptr };
    let scalars = unsafe { std::slice::from_raw_parts(ssa_and_this_ptr, plan.total_scalars + 1) };
    let mut this_bits = scalars[plan.total_scalars];
    let n = plan.objs.len();
    let mut mat_oids: Vec<u32> = Vec::with_capacity(n);

    // Phase 1: allocate all shells (with `Value::UNDEFINED` placeholders) so cyclic & nested
    // references (`VirtualObj(j)`) resolve cleanly with exact pointer identity!
    for obj in &plan.objs {
        let oid = match &obj.kind {
            CompiledMatKind::PlainObject => {
                let vm_mut = unsafe { &mut *vm };
                let id = vm_mut.heap.alloc_plain_obj();
                if check_oom_or_term(vm_mut) {
                    return JIT_EXCEPTION_BITS;
                }
                id
            }
            CompiledMatKind::ObjectLiteral {
                chunk_idx,
                site_idx,
                fields,
            } => {
                let undefs = vec![Value::UNDEFINED.bits(); fields.len()];
                let bits = jit_helpers::jit_new_object_literal(
                    vm,
                    *chunk_idx,
                    *site_idx,
                    undefs.as_ptr(),
                    undefs.len() as u32,
                );
                let vm_mut = unsafe { &mut *vm };
                if bits == JIT_EXCEPTION_BITS {
                    vm_mut.sync_jit_ptrs();
                    return JIT_EXCEPTION_BITS;
                }
                let Some(id) = Value::from_bits(bits).as_obj_id() else {
                    if !check_oom_or_term(vm_mut) {
                        let exc = vm_mut.trigger_termination(TerminationReason::OutOfMemory {
                            used_bytes: vm_mut.heap.allocated_bytes,
                            limit_bytes: vm_mut.heap.max_heap_bytes,
                        });
                        vm_mut.pending_exception_bits = exc.bits();
                        vm_mut.sync_jit_ptrs();
                    }
                    return JIT_EXCEPTION_BITS;
                };
                if check_oom_or_term(vm_mut) {
                    return JIT_EXCEPTION_BITS;
                }
                id
            }
            CompiledMatKind::DenseArray { elems } => {
                let vm_mut = unsafe { &mut *vm };
                let id = vm_mut.heap.alloc_array_with_len(elems.len(), Value::UNDEFINED);
                if check_oom_or_term(vm_mut) {
                    return JIT_EXCEPTION_BITS;
                }
                id
            }
            CompiledMatKind::LazyEmptyArray { src } => {
                let raw = match *src {
                    CompiledMatVal::ScalarSlot(si) => scalars[si as usize],
                    CompiledMatVal::VirtualObj(_) => Value::EMPTY.bits(),
                };
                if raw == Value::EMPTY.bits() {
                    let vm_mut = unsafe { &mut *vm };
                    let id = vm_mut.heap.alloc_array_with_len(0, Value::UNDEFINED);
                    if check_oom_or_term(vm_mut) {
                        return JIT_EXCEPTION_BITS;
                    }
                    id
                } else if let Some(oid) = Value::from_bits(raw).as_obj_id() {
                    oid
                } else {
                    let vm_mut = unsafe { &mut *vm };
                    let id = vm_mut.heap.alloc_array_with_len(0, Value::UNDEFINED);
                    if check_oom_or_term(vm_mut) {
                        return JIT_EXCEPTION_BITS;
                    }
                    id
                }
            }
        };
        mat_oids.push(oid);
    }

    // Phase 2: populate all fields and array elements resolving both `ScalarSlot` and `VirtualObj`!
    let vm_mut = unsafe { &mut *vm };
    let resolve = |mv: CompiledMatVal| -> Value {
        match mv {
            CompiledMatVal::ScalarSlot(si) => Value::from_bits(scalars[si as usize]),
            CompiledMatVal::VirtualObj(j) => Value::from_obj_id(mat_oids[j as usize]),
        }
    };
    for (i, obj) in plan.objs.iter().enumerate() {
        let oid = mat_oids[i];
        match &obj.kind {
            CompiledMatKind::PlainObject => {}
            CompiledMatKind::ObjectLiteral { fields, .. } => {
                for (slot_idx, &fv) in fields.iter().enumerate() {
                    vm_mut.heap.set_slot(oid, slot_idx as u16, resolve(fv));
                }
            }
            CompiledMatKind::DenseArray { elems } => {
                let aid = vm_mut.heap.objects[oid as usize].extra as usize;
                for (ei, &ev) in elems.iter().enumerate() {
                    vm_mut.heap.arrays[aid][ei] = resolve(ev);
                }
            }
            CompiledMatKind::LazyEmptyArray { .. } => {}
        }
    }
    vm_mut.sync_jit_ptrs();

    // Phase 3: write materialized object pointers into all target bytecode vregs (and `this_bits`).
    let regs = unsafe { std::slice::from_raw_parts_mut(regs_ptr, num_regs as usize) };
    for (i, obj) in plan.objs.iter().enumerate() {
        let bits = Value::from_obj_id(mat_oids[i]).bits();
        for &vreg in &obj.target_vregs {
            if (vreg as usize) < regs.len() {
                regs[vreg as usize] = bits;
            }
        }
        if obj.is_this {
            this_bits = bits;
        }
    }
    this_bits
}

/// Statically prove that a non-`g`/non-`y`/non-`i` RegExp pattern can ONLY match strings
/// containing at least one non-ASCII code point (`>= 0x80`), e.g. `/[\uD800-\uDFFF]/`.
/// 100% conservative: returns `false` on any negated class, shorthand escape, or uncertain pattern!
fn regex_pattern_requires_non_ascii(pattern: &str, flags: &str) -> bool {
    if flags.contains('g') || flags.contains('y') || flags.contains('i') {
        return false;
    }
    let bytes = pattern.as_bytes();
    if bytes.len() < 3
        || bytes[0] != b'['
        || bytes[bytes.len() - 1] != b']'
        || bytes[1] == b'^'
        || kodra_ast::wtf16::has_sentinel(bytes)
    {
        return false;
    }
    let inner = &pattern[1..pattern.len() - 1];
    let chars: Vec<char> = inner.chars().collect();
    let mut i = 0usize;
    let mut count = 0usize;
    let parse_atom = |chars: &[char], idx: &mut usize| -> Option<u32> {
        let ch = *chars.get(*idx)?;
        if ch == '[' || ch == ']' {
            return None;
        }
        *idx += 1;
        if ch != '\\' {
            return Some(ch as u32);
        }
        let esc = *chars.get(*idx)?;
        *idx += 1;
        match esc {
            'x' => {
                let h1 = chars.get(*idx)?.to_digit(16)?;
                let h2 = chars.get(*idx + 1)?.to_digit(16)?;
                *idx += 2;
                Some((h1 << 4) | h2)
            }
            'u' => {
                if chars.get(*idx) == Some(&'{') {
                    *idx += 1;
                    let mut val = 0u32;
                    let mut digits = 0usize;
                    while let Some(&c) = chars.get(*idx) {
                        if c == '}' {
                            *idx += 1;
                            return (digits > 0 && val <= 0x10_FFFF).then_some(val);
                        }
                        let d = c.to_digit(16)?;
                        val = val.checked_mul(16)?.checked_add(d)?;
                        digits += 1;
                        *idx += 1;
                    }
                    None
                } else {
                    let mut val = 0u32;
                    for _ in 0..4 {
                        let d = chars.get(*idx)?.to_digit(16)?;
                        val = (val << 4) | d;
                        *idx += 1;
                    }
                    Some(val)
                }
            }
            _ => None,
        }
    };
    while i < chars.len() {
        let Some(lo) = parse_atom(&chars, &mut i) else {
            return false;
        };
        if lo < 0x80 {
            return false;
        }
        if chars.get(i) == Some(&'-') && i + 1 < chars.len() {
            i += 1;
            let Some(hi) = parse_atom(&chars, &mut i) else {
                return false;
            };
            if hi < lo {
                return false;
            }
        }
        count += 1;
    }
    count > 0
}

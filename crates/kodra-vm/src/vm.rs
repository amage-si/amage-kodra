use crate::builtins;
use crate::gc::INITIAL_GC_THRESHOLD;
use crate::heap::{
    map_key_hash, ArrayBufferData, ArrayHeader, ClosureHeader, ErrorData, GeneratorData,
    GeneratorState, Heap, IterKind, JsObject, NativeFnPtr, ObjKind, PendingFinally, PromiseData,
    PromiseState, RawStackFrame, UpvalueState, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE,
    FLAG_HAS_OWN_META, FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    MAX_DENSE_ARRAY_LEN, NO_EXTRA, NO_OVERFLOW, RAW_FRAME_ASYNC, RAW_FRAME_CONSTRUCT,
    RAW_FRAME_JIT, RAW_FRAME_MODULE, RAW_FRAME_NATIVE,
};
use crate::shape::{ShapeId, INVALID_OBJ};
use crate::value::{format_js_number, Value, JIT_BAILOUT_BITS, JIT_EXCEPTION_BITS};
use kodra_ast::{atoms, Atom, Interner};
use kodra_bytecode::{
    ChunkKind, CompiledProgram, Constant, Instr, ObjectLiteralSite, Op, PicEntry, PropIc, PIC_MAX,
};
use kodra_diag::codes;
use kodra_diag::{
    JitStats, JitTier, JitTraceOutcome, OffsetMap, OutputEvent, Phase, SourceId, SourceKind,
    SourceSpan, SourceTable, TraceBuffer,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::time::Instant;

/// Signature of a Cranelift JIT-compiled JS function.
///
/// Arguments: `(vm_ptr, this_bits, args_ptr, argc) -> result_bits` (or `JIT_EXCEPTION_BITS`).
pub type JitFn = extern "C" fn(*mut Vm, u64, *const u64, u32) -> u64;

/// Direct 1-argument register-passed JIT entry for hot callbacks (`map`, `filter`, closures):
/// `(vm_ptr, arg0_bits) -> result_bits` (or `JIT_EXCEPTION_BITS`).
pub type JitFn1 = extern "C" fn(*mut Vm, u64) -> u64;

/// Direct 2-argument register-passed JIT entry for comparators & reducers (`sort`, `reduce`):
/// `(vm_ptr, arg0_bits, arg1_bits) -> result_bits` (or `JIT_EXCEPTION_BITS`).
pub type JitCmp2Fn = extern "C" fn(*mut Vm, u64, u64) -> u64;

/// OSR (On-Stack Replacement) entry for transferring a hot loop from interpreter to JIT mid-call:
/// `(vm_ptr, regs_ptr, entry_pc) -> result_bits` (or `JIT_BAILOUT_BITS` / `JIT_EXCEPTION_BITS`).
pub type JitOsrFn = extern "C" fn(*mut Vm, *mut u64, u32) -> u64;

/// Direct x86-64 Baseline JIT entry for synchronous JS generators (`function*`):
/// `(vm_ptr, regs_ptr, this_bits, resume_pc, out_pc, out_dst_reg, out_status) -> result_bits`.
pub type GenJitFn = unsafe extern "C" fn(
    *mut Vm,
    *mut u64,
    u64,
    u32,
    *mut u32,
    *mut u16,
    *mut u32,
) -> u64;

/// Detailed result returned by a JIT compiler backend for observability (`VmStats` / `--trace-jit`).
#[derive(Debug, Clone)]
pub enum JitCompileOutcome {
    Compiled { func: JitFn, tier: JitTier },
    Ineligible(&'static str),
    Failed(String),
}

/// Pluggable JIT compiler backend (implemented by `kodra-jit` / `kodra-baseline`).
pub trait JitBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn>;

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.compile_chunk(vm, chunk_idx) {
            Some(func) => JitCompileOutcome::Compiled {
                func,
                tier: JitTier::BoxedFast,
            },
            None => JitCompileOutcome::Ineligible("ineligible"),
        }
    }

    /// Returns `true` when this backend provides an ultra-fast Tier-1 baseline compiler
    /// (`compile_chunk_baseline`) that collects IC/call feedback before Tier-2 Cranelift promotion.
    fn supports_baseline(&self) -> bool {
        false
    }

    /// Optional Tier-1 baseline compilation (~2–15 µs/chunk, 100% opcode coverage).
    fn compile_chunk_baseline(&mut self, _vm: &Vm, _chunk_idx: usize) -> JitCompileOutcome {
        JitCompileOutcome::Ineligible("no_baseline")
    }

    /// Optional Tier-2 optimizing compilation (called on promotion from Tier-1 with warm ICs).
    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_chunk_detailed(vm, chunk_idx)
    }

    /// Optional register-passed direct entries emitted alongside the last `compile_chunk_detailed`:
    /// `(1-arg callback, 2-arg comparator/reducer)`.
    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        (None, None)
    }

    /// Optional OSR entry for jumping from interpreter loop backedge `osr_pc` directly into native code.
    fn compile_chunk_osr(&mut self, _vm: &Vm, _chunk_idx: usize, _osr_pc: usize) -> Option<JitOsrFn> {
        None
    }

    /// Optional full-function (`pc = 0`) entry emitted alongside the last `compile_chunk_osr`.
    /// When returned, `Vm::try_osr_loop` immediately installs it into `jit_entries[chunk_idx]`
    /// (plus optional `jit_fn1_entries`/`jit_cmp2_entries`) so Call #2+ enters native x86-64 directly.
    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        None
    }

    /// Optional Tier-1 Baseline JIT compilation for synchronous `function*` generators.
    /// Returns `(func, num_regs)` on success.
    fn compile_chunk_generator(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        None
    }

    /// Hook invoked after [`Vm::restore_request_checkpoint`] truncates heap objects/strings back
    /// to `(obj_wm, str_wm)` so backends with embedded heap constants can evict post-watermark traces
    /// while keeping all pre-checkpoint compiled machine code hot.
    fn on_request_checkpoint_restore(&mut self, _obj_wm: usize, _str_wm: usize) {}

    /// Returns `true` when `compile_chunk_opt` compiles in `< 100 µs` (e.g. `ApexBackend`'s
    /// zero-Cranelift direct x86-64 compiler) rather than Cranelift's multi-millisecond pipeline,
    /// allowing much earlier Tier-2 promotion on warm real-world libraries (`zod`/`marked`/`acorn`).
    fn fast_tier2_promotion(&self) -> bool {
        false
    }
}

/// Chunk JIT compilation tier stored in `Vm::jit_tiers`.
pub const JIT_TIER_NONE: u8 = 0;
pub const JIT_TIER_BASELINE: u8 = 1;
pub const JIT_TIER_OPT: u8 = 2;
pub const JIT_TIER_REJECTED: u8 = 255;

/// Default call/backedge countdown for promoting a Tier-1 baseline chunk to Tier-2 Cranelift.
pub const JIT_TIER_COUNTER_INIT: i32 = 128;

/// Per-chunk dispatch bitflags stored in `Vm::jit_entry_flags` (readable directly from native JIT).
pub const JIT_ENTRY_FLAG_STRICT_OR_ARROW: u8 = 1 << 0;
pub const JIT_ENTRY_FLAG_CLASS_CTOR: u8 = 1 << 1;
pub const JIT_ENTRY_FLAG_IS_BASELINE: u8 = 1 << 2;
pub const JIT_ENTRY_FLAG_ASYNC_OR_GEN: u8 = 1 << 3;
/// Sloppy non-arrow function that never observes `this`, `arguments`, `eval`, or `super`/`new.target`,
/// so `Op::Call` (with `this = undefined`) can safely dispatch directly JIT->JIT without boxing `this`
/// to `globalThis` (unlocks `$ZodObjectJIT`'s `new Function(...)` validators!).
pub const JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL: u8 = 1 << 4;

/// Number of slots in the VM-wide direct-mapped megamorphic `GetProp` cache (`4096 × 16 B = 64 KiB`).
pub const PROP_STUB_CACHE_LEN: usize = 4096;
pub const PROP_STUB_CACHE_MASK: usize = PROP_STUB_CACHE_LEN - 1;
pub const PROP_STUB_HASH_MULT: u32 = 0x9E37_79B9;
/// Sentinel `PropStubEntry::proto_oid` marking a verified negative-lookup ("property absent -> `undefined`").
pub const PROP_STUB_MISSING: u32 = u32::MAX - 1;

#[inline]
fn alloc_prop_stub_cache() -> Box<[PropStubEntry; PROP_STUB_CACHE_LEN]> {
    vec![PropStubEntry::EMPTY; PROP_STUB_CACHE_LEN]
        .into_boxed_slice()
        .try_into()
        .ok()
        .expect("PROP_STUB_CACHE_LEN matches")
}

/// Indices into `Vm::internal_store_atoms` for O(1) zero-hash internal store lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum InternalStoreSlot {
    Pmeta = 0,
    Prim = 1,
    Iter = 2,
    RawJson = 3,
    SymReg = 4,
    SymRev = 5,
    KeyOrder = 6,
    PromHandled = 7,
    DummyPromise = 8,
    PromThenFn = 9,
    PromAllFulFn = 10,
    PromAllRejFn = 11,
}

pub(crate) const INTERNAL_STORE_COUNT: usize = 12;

const INTERNAL_STORE_NAMES: [&str; INTERNAL_STORE_COUNT] = [
    "\x01store:pmeta",
    "\x01store:prim",
    "\x01store:iter",
    "\x01store:raw_json",
    "\x01store:sym_reg",
    "\x01store:sym_rev",
    "\x01store:key_order",
    "\x01store:prom_handled",
    "\x01store:dummy_promise",
    "\x01store:prom_then_fn",
    "\x01store:prom_all_ful_fn",
    "\x01store:prom_all_rej_fn",
];

const WELL_KNOWN_SYM_KEY_STRS: [&str; 15] = [
    "\x01sym:0",
    "\x01sym:1",
    "\x01sym:2",
    "\x01sym:3",
    "\x01sym:4",
    "\x01sym:5",
    "\x01sym:6",
    "\x01sym:7",
    "\x01sym:8",
    "\x01sym:9",
    "\x01sym:10",
    "\x01sym:11",
    "\x01sym:12",
    "\x01sym:13",
    "\x01sym:14",
];

/// Pre-interned hot static atoms cached directly on `Vm` to eliminate repeated
/// `HashMap<Box<str>, Atom>` lookups across builtins and VM runtime paths.
#[derive(Clone, Copy)]
pub(crate) struct CachedCommonAtoms {
    pub writable: Atom,
    pub enumerable: Atom,
    pub configurable: Atom,
    pub ret: Atom,
    pub throw: Atom,
    pub index: Atom,
    pub input: Atom,
    pub groups: Atom,
    pub indices: Atom,
    pub cause: Atom,
    pub stack_trace_limit: Atom,
    pub prepare_stack_trace: Atom,
    pub agg_err_proto: Atom,
    pub sym_name_iterator: Atom,
    pub sym_name_async_iterator: Atom,
    pub sym_name_has_instance: Atom,
    pub sym_name_to_primitive: Atom,
    pub sym_name_to_string_tag: Atom,
    pub arr_iter_proto_key: Atom,
    pub map_iter_proto_key: Atom,
    pub set_iter_proto_key: Atom,
    pub str_iter_proto_key: Atom,
    pub regexp_str_iter_proto_key: Atom,
    pub well_known_sym_keys: [Atom; 15],
    pub legacy_sym_checked_len: usize,
    pub legacy_sym_atoms: [Atom; 15],
    pub small_ints: [Atom; 64],
}

impl CachedCommonAtoms {
    fn intern_all(interner: &mut Interner) -> Self {
        let mut well_known_sym_keys = [atoms::EMPTY; 15];
        for (i, &s) in WELL_KNOWN_SYM_KEY_STRS.iter().enumerate() {
            well_known_sym_keys[i] = interner.intern(s);
        }
        let mut small_ints = [atoms::EMPTY; 64];
        let mut buf = [0u8; 16];
        for (i, slot) in small_ints.iter_mut().enumerate() {
            *slot = interner.intern(format_u32_stack(i as u32, &mut buf));
        }
        Self {
            writable: interner.intern("writable"),
            enumerable: interner.intern("enumerable"),
            configurable: interner.intern("configurable"),
            ret: interner.intern("return"),
            throw: interner.intern("throw"),
            index: interner.intern("index"),
            input: interner.intern("input"),
            groups: interner.intern("groups"),
            indices: interner.intern("indices"),
            cause: interner.intern("cause"),
            stack_trace_limit: interner.intern("stackTraceLimit"),
            prepare_stack_trace: interner.intern("prepareStackTrace"),
            agg_err_proto: interner.intern("\x01agg_err_proto"),
            sym_name_iterator: interner.intern("iterator"),
            sym_name_async_iterator: interner.intern("asyncIterator"),
            sym_name_has_instance: interner.intern("hasInstance"),
            sym_name_to_primitive: interner.intern("toPrimitive"),
            sym_name_to_string_tag: interner.intern("toStringTag"),
            arr_iter_proto_key: interner.intern("\x01arr_iter_proto"),
            map_iter_proto_key: interner.intern("\x01map_iter_proto"),
            set_iter_proto_key: interner.intern("\x01set_iter_proto"),
            str_iter_proto_key: interner.intern("\x01str_iter_proto"),
            regexp_str_iter_proto_key: interner.intern("\x01regexp_str_iter_proto"),
            well_known_sym_keys,
            legacy_sym_checked_len: 0,
            legacy_sym_atoms: [Atom(u32::MAX); 15],
            small_ints,
        }
    }
}

/// Direct-mapped 16-byte entry in `Vm::prop_stub_cache` consulted inline by Tier-1 and Tier-2 JITs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropStubEntry {
    pub shape_id: u32,
    pub atom_id: u32,
    /// Slot index (`< INLINE_SLOTS` -> `inline_slots[enc]`, `>= INLINE_SLOTS` -> `overflow[enc - INLINE_SLOTS]`).
    pub enc: u32,
    /// `INVALID_OBJ` (`u32::MAX`) for own property reads, or prototype object ID for proto reads
    /// (guarded by `vm.prop_stub_epoch == vm.proto_epoch`).
    pub proto_oid: u32,
}

const _: () = assert!(std::mem::size_of::<PropStubEntry>() == 16);

impl PropStubEntry {
    pub const EMPTY: Self = Self {
        shape_id: u32::MAX,
        atom_id: u32::MAX,
        enc: 0,
        proto_oid: INVALID_OBJ,
    };
}

#[inline(always)]
pub const fn prop_stub_index(shape_id: u32, atom_id: u32) -> usize {
    ((shape_id.wrapping_mul(PROP_STUB_HASH_MULT) ^ atom_id) as usize) & PROP_STUB_CACHE_MASK
}

/// Sentinel PC indicating that a frame's exact bytecode PC was not recorded (e.g. optimized JIT).
pub const PC_UNKNOWN: u32 = u32::MAX;
pub const FRAME_JIT: u32 = 1 << 0;
pub const FRAME_CONSTRUCT: u32 = 1 << 1;
pub const FRAME_NATIVE: u32 = 1 << 2;

/// Compact 24-byte active call frame (GC roots `closure_obj` & `this_val`, tracks `chunk_idx` & `pc`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CallFrame {
    pub this_val: Value,
    pub closure_obj: u32,
    pub chunk_idx: u32,
    pub pc: u32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<CallFrame>() == 24);

/// Named source descriptor passed to [`Vm::eval_with_source`].
#[derive(Debug, Clone)]
pub struct EvalSource<'a> {
    pub filename: &'a str,
    pub executable: &'a str,
    /// Original source text shown in diagnostic snippets (if `None`, uses `executable`).
    pub original: Option<&'a str>,
    pub kind: SourceKind,
    pub offset_map: Option<OffsetMap>,
}

impl<'a> EvalSource<'a> {
    pub fn js(filename: &'a str, src: &'a str) -> Self {
        Self {
            filename,
            executable: src,
            original: None,
            kind: SourceKind::Js,
            offset_map: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RuntimeError {
    pub message: String,
    pub thrown: Value,
    pub kind: String,
    pub phase: Phase,
    pub code: Option<&'static str>,
    pub primary: Option<SourceSpan>,
    pub secondary_labels: Vec<(SourceSpan, String)>,
    pub hint: Option<String>,
    pub suggestion_replacement: Option<String>,
    pub frames: Vec<RawStackFrame>,
    pub frames_truncated: bool,
    pub omitted_frames: u32,
    /// Set when execution was forcibly stopped by a sandbox resource limit or interrupt.
    pub termination: Option<crate::sandbox::TerminationReason>,
}

impl RuntimeError {
    pub fn simple(message: String, thrown: Value) -> Self {
        Self {
            message,
            thrown,
            kind: "Error".to_owned(),
            phase: Phase::Runtime,
            code: None,
            primary: None,
            secondary_labels: Vec::new(),
            hint: None,
            suggestion_replacement: None,
            frames: Vec::new(),
            frames_truncated: false,
            omitted_frames: 0,
            termination: None,
        }
    }
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RuntimeError {}

#[derive(Debug, Clone, Copy)]
struct ExceptionHandler {
    frame_depth: usize,
    base: usize,
    err_reg: u16,
    catch_pc: u16,
    finally_pc: u16,
    with_len: u32,
}

#[derive(Clone, Copy)]
struct GenChainFrame {
    gen_oid: u32,
    gid: u32,
    chunk_idx: u32,
    pc: u32,
    iter_val_dst: u16,
    iter_done_dst: u16,
    code_ptr: *const Instr,
    prop_ics_ptr: *const PropIc,
    obj_sites_ptr: *const ObjectLiteralSite,
    regs_ptr: *mut Value,
}

#[derive(Clone, Copy)]
struct GenChildCacheEntry {
    parent_gid: u32,
    child_oid: u32,
    child_bits: u64,
    child_gid: u32,
    child_chunk: u32,
    code_ptr: *const Instr,
    prop_ics_ptr: *const PropIc,
    obj_sites_ptr: *const ObjectLiteralSite,
    regs_ptr: *mut Value,
}

impl GenChildCacheEntry {
    const EMPTY: Self = Self {
        parent_gid: u32::MAX,
        child_oid: 0,
        child_bits: 0,
        child_gid: 0,
        child_chunk: 0,
        code_ptr: std::ptr::null(),
        prop_ics_ptr: std::ptr::null(),
        obj_sites_ptr: std::ptr::null(),
        regs_ptr: std::ptr::null_mut(),
    };
}

#[derive(Debug, Clone, Copy)]
enum ExecOutcome {
    Returned(Value),
    /// Raw yielded value from `Op::Yield` (boxed into `{ value, done }` only by JS `.next()`).
    YieldedVal(Value),
    /// Pre-boxed `{ value, done }` iterator result forwarded directly by sync `Op::YieldStar`.
    YieldedObj(Value),
    CreatedGen(u32),
    /// An `async function` suspended at `Op::Await` on a pending `Promise` (`awaited_oid`).
    SuspendedAwait { gen_oid: u32, awaited_oid: u32 },
}

#[derive(Debug, Clone, Copy)]
enum OsrOutcome {
    Finished(ExecOutcome),
    /// Outermost OSR JIT frame exited cleanly at a GC safepoint; GC has already run at
    /// `jit_depth == 0 && native_depth == 0` and interpreter should resume at this PC.
    ResumeAt(usize),
}

#[derive(Debug, Clone, Copy)]
enum GenStepOut {
    YieldVal(Value),
    YieldObj(Value),
    Done(Value),
    SuspendedAwait { gen_oid: u32, awaited_oid: u32 },
}

#[derive(Debug, Clone, Copy)]
pub enum AwaitStep {
    Ready(Value),
    Suspend(u32),
}

#[derive(Debug, Clone, Copy)]
enum AsyncIterRes {
    Done,
    Value(Value),
    SuspendValue(u32),
}

const ASYNC_SUSPEND_AWAIT: u16 = u16::MAX;
const ASYNC_SUSPEND_ITER_CLOSE: u16 = u16::MAX - 1;

#[derive(Debug, Clone, Copy)]
enum GenResume {
    Next(Value),
    Return(Value),
    Throw(Value),
}

#[derive(Debug, Clone, Copy)]
enum YieldStarStep {
    Yield(Value),
    Done(Value),
    Return(Value),
}

#[derive(Debug, Clone, Copy)]
enum YieldStarOutcome {
    Continue(Value),
    ReturnOutcome(ExecOutcome),
    JumpPc(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct Microtask {
    pub(crate) callback: Value,
    pub(crate) arg: Value,
    pub(crate) target_promise: u32,
}

/// Core Kodra JavaScript Virtual Machine.
///
/// `#[repr(C)]` pins the first ten fields at constant byte offsets (`0`..`72`)
/// so Cranelift JIT code can perform inline-cached property loads (both inline & overflow slots),
/// dense array indexing, O(1) global slot reads, prototype epoch guards, and direct JIT dispatch.
#[repr(C)]
pub struct Vm {
    // --- JIT-pinned fast header (offsets 0, 8, 16, 24, 32, 40, 48, 56, 64, 72) ---
    pub objects_ptr: *const JsObject,
    pub objects_len: usize,
    pub pending_exception_bits: u64,
    pub global_slots_ptr: *const Value,
    pub array_headers_ptr: *const ArrayHeader,
    pub global_slots_len: usize,
    pub overflow_headers_ptr: *const ArrayHeader,
    pub proto_epoch: u64,
    pub jit_entries_ptr: *const Option<JitFn>,
    pub jit_entries_len: usize,

    // --- Extended JIT closure / upvalue pointers (after pinned header, accessed via offset_of!) ---
    pub jit_closure_obj: u32,
    pub jit_closure_uv_ptr: *const u32,
    pub upvalues_ptr: *mut UpvalueState,
    pub closure_headers_ptr: *const ClosureHeader,
    pub regs_ptr: *mut Value,

    // --- Core VM state ---
    pub heap: Heap,
    pub interner: Interner,
    pub program: CompiledProgram,
    pub global_slots: Vec<Value>,
    pub global_obj: u32,

    // Flat preallocated register stack (zero per-call allocation)
    pub regs: Vec<Value>,
    pub reg_top: usize,
    pub open_upvalues: Vec<(usize, u32)>,
    handlers: Vec<ExceptionHandler>,
    pub(crate) pending_finally_stack: Vec<PendingFinally>,
    pub(crate) microtasks: VecDeque<Microtask>,

    // Optional native JIT compiler and dispatch table
    pub jit_enabled: bool,
    pub jit_threshold: u32,
    pub jit_entries: Vec<Option<JitFn>>,
    jit_attempted: Vec<bool>,
    jit: Option<Box<dyn JitBackend>>,
    /// Active JIT frames on the native CPU stack (GC never collects while `jit_depth > 0`).
    pub jit_depth: usize,

    // Console capture (if `capture_output = true`) and timing origin
    pub capture_output: bool,
    pub output_lines: Vec<String>,
    pub start_instant: Instant,
    rng_state: u64,
    call_depth: usize,

    // Arena GC threshold & exact root stacks for active Rust frames
    pub gc_threshold: usize,
    pub(crate) active_frames: Vec<CallFrame>,
    pub(crate) temp_roots: Vec<Value>,
    pub(crate) active_microtask_promises: Vec<u32>,
    pub(crate) native_depth: usize,

    // Cached native helpers & OOM-safe array guards
    pub(crate) arguments_iter_fn: u32,
    orig_define_property: Option<NativeFnPtr>,
    orig_define_properties: Option<NativeFnPtr>,
    orig_array_ctor: Option<NativeFnPtr>,
    pub(crate) orig_array_iter: Option<Value>,
    pub(crate) orig_string_iter: Option<Value>,
    pub(crate) orig_map_iter: Option<Value>,
    pub(crate) orig_set_iter: Option<Value>,
    pub(crate) orig_iter_proto_iter: Option<Value>,
    pub(crate) orig_gen_next: Option<Value>,
    pub(crate) gen_next_clean_epoch: u64,
    pub(crate) clean_proxy_proto_epoch: u64,
    pub(crate) proxy_trap_atoms: [Atom; 13],
    pub(crate) sym_iter_atom: Option<Atom>,
    pub(crate) atom_get_own_prop_desc: Atom,
    pub(crate) atom_str_cache: Vec<u32>,
    pub(crate) str_atom_cache: Vec<Atom>,
    pub(crate) proxy_depth: u16,
    pub(crate) bigint_div_cache: crate::bigint::BigIntDivCache,
    pub(crate) const_cache: Vec<Vec<Value>>,
    /// Per-chunk `Op::Mul`+`Op::Mod` dead-temp fusion map (1 iff `code[i]` Mul + `code[i+1]` Mod can fuse safely).
    mul_mod_fuse: Vec<Option<Vec<u8>>>,

    // ES Module graph state (loader, cache, import.meta, active module stack)
    pub module_state: crate::modules::ModuleState,

    // Diagnostics, source registry, observability, and output routing (Pillar 1 v0.4)
    pub sources: SourceTable,
    pub max_stack_frames: usize,
    pub separate_stderr: bool,
    pub stderr_lines: Vec<String>,
    pub record_output_events: bool,
    pub max_output_bytes: usize,
    pub output_events: Vec<OutputEvent>,
    pub output_bytes_recorded: usize,
    pub output_truncated: bool,
    pub fail_on_pending_await: bool,
    pub unsettled_awaits: usize,
    pub jit_stats: JitStats,
    pub trace_jit: bool,
    pub trace_jit_stderr: bool,
    pub jit_trace: TraceBuffer,
    pub gc_total_pause_us: u64,
    pub gc_max_pause_us: u64,
    pub microtasks_drained: u64,
    pub(crate) last_throw_frames: Vec<RawStackFrame>,
    pub(crate) last_throw_truncated: bool,
    pub(crate) last_throw_omitted: u32,

    // Fast zero-copy coroutine generator chain & Proxy/Reflect hot-path caches (after JIT header)
    chunk_fast_gen: Vec<u8>,
    gen_chain_stack: Vec<GenChainFrame>,
    active_direct_gens: Vec<(u32, u32)>,
    pub orig_array_push_oid: u32,
    pub orig_weak_map_get_oid: u32,
    pub orig_weak_map_set_oid: u32,
    orig_reflect_get_oid: u32,
    orig_reflect_set_oid: u32,
    pub(crate) reflect_slot_cache: Box<[(u32, u32, u32, u16); REFLECT_SLOT_CACHE_LEN]>,
    pub(crate) proxy_handler_cache: [(u32, u16, u16, bool, u64); 4],

    // Wave 3 shared JIT ABI contracts (strictly after pinned offsets 0..=72)
    pub jit_fn1_entries: Vec<Option<JitFn1>>,
    pub jit_cmp2_entries: Vec<Option<JitCmp2Fn>>,
    pub jit_osr_entries: Vec<Option<(usize, JitOsrFn)>>,
    pub jit_free_buf_ptr: *mut u32,
    pub jit_free_buf_len: u32,
    pub(crate) jit_free_buf: Box<[u32; 256]>,

    // Wave 3 VM smart tier-up & OSR tracking (strictly after shared ABI fields)
    jit_osr_attempted: Vec<bool>,
    chunk_jit_profile: Vec<u8>,
    gen_fastmod_cache: [(u32, u64); 16],
    gen_child_cache: [GenChildCacheEntry; 4],
    gen_child_cache_epoch: u64,

    // Wave 4 shared sandbox & Web Platform contracts (strictly after pinned offsets 0..=72)
    /// Stable pointer to `sandbox.interrupt`'s `Arc<AtomicU32>` word for zero-indirection JIT polling.
    pub interrupt_word_ptr: *const std::sync::atomic::AtomicU32,
    /// Remaining deterministic fuel ticks (`u64::MAX` when unlimited).
    pub fuel_remaining: u64,
    pub sandbox: crate::sandbox::SandboxState,
    pub web_apis_state: crate::web_apis::WebApisState,
    pub web_streams_state: crate::web_streams::WebStreamsState,
    /// Effective call-depth cap (`sandbox.config.max_call_depth.unwrap_or(MAX_CALL_DEPTH)`),
    /// readable directly by Cranelift JIT wrappers via `offset_of!(Vm, effective_max_call_depth)`.
    pub effective_max_call_depth: usize,
    /// Active `new.target` for the currently executing construct call (`Value::UNDEFINED` for plain calls).
    /// Strictly placed at the END of `Vm` so JIT fast-header offsets `0..=72` never move!
    pub current_new_target: Value,
    /// Optional explicit `new.target` queued by an arrow function before `SuperConstruct`.
    pub(crate) pending_super_new_target: Value,
    /// Active `with (obj)` environment stack (GC-rooted; truncated on pop/return/unwind).
    pub(crate) with_stack: Vec<u32>,
    /// Initial clean shapes of `Array.prototype` & `Object.prototype` for O(1) sparse-hole skip.
    pub(crate) clean_array_proto_shape: u32,
    pub(crate) clean_object_proto_shape: u32,
    pub array_or_obj_proto_has_accessor: bool,
    /// Set to `1` when heap allocations cross `gc_threshold` while `jit_depth > 0`.
    /// Polled at JIT loop backedges (1-byte load) so outermost JIT frames can cleanly spill
    /// live registers, exit to `jit_depth == 0`, run mark-sweep GC, and re-enter via OSR.
    pub gc_requested: u8,
    /// Bytecode PC to resume at after a transient JIT GC safepoint exit.
    pub gc_bailout_pc: u32,
    /// Temporary boxed register snapshot written by JIT at a GC safepoint exit and
    /// immediately copied into `self.regs[base..base+max_regs]` BEFORE GC executes.
    pub gc_bailout_regs: Vec<Value>,
    /// Signals `exec_loop` (entered via `resume_after_gc_safepoint`) to re-enter OSR promptly.
    jit_osr_reenter_pending: bool,
    /// Per-chunk speculative guard deopt counter so polymorphic callees (e.g. `R6_yaml`)
    /// permanently retire monomorphic `jit_fn1_entries`/`jit_cmp2_entries` after 4 deopts.
    pub jit_deopt_counts: Vec<u8>,
    // v0.6 Tier-1 Baseline / Tier-2 Promotion & Call-Site Feedback contracts (strictly at end of Vm)
    /// Current JIT tier per chunk (`JIT_TIER_*`).
    pub jit_tiers: Vec<u8>,
    /// Per-chunk dispatch flags (`JIT_ENTRY_FLAG_*`) for 1-instruction native `Call`/`CallThis` guards.
    pub jit_entry_flags: Vec<u8>,
    /// Raw pointer to `jit_entry_flags` synced by `sync_jit_ptrs()`.
    pub jit_entry_flags_ptr: *const u8,
    /// Per-chunk countdown for Tier-1 -> Tier-2 promotion (decremented in baseline prologue/backedges).
    pub jit_tier_counters: Vec<i32>,
    /// Raw pointer to `jit_tier_counters` synced by `sync_jit_ptrs()`.
    pub jit_tier_counters_ptr: *mut i32,
    /// Lazy per-chunk polymorphic call-target feedback (`CallSiteFeedback`) for Tier-2 inlining.
    pub call_feedback: Vec<Vec<kodra_bytecode::CallSiteFeedback>>,
    /// Optional TypeScript type hints attached before the next `eval_with_source` call.
    pub pending_type_hints: Option<kodra_bytecode::ProgramTypeHints>,
    /// Initial per-chunk Tier-1 promotion countdown assigned when Baseline compiled the chunk
    /// (`0` if the chunk has not been compiled to Tier-1 Baseline).
    pub(crate) jit_tier_counter_inits: Vec<i32>,
    /// Original clean `RegExp.prototype.{exec,test,lastIndex}` values captured at VM init
    /// so `jit_regexp_test_fast` can validate intact built-in `RegExp.prototype` in O(1).
    pub(crate) orig_regexp_exec_val: Value,
    pub(crate) orig_regexp_test_val: Value,
    pub(crate) orig_regexp_li_getter: Value,
    pub(crate) orig_regexp_li_setter: Value,
    // v0.6.1 shared JIT/VM fast-path contracts (strictly at end of Vm so offsets 0..=72 never move!)
    /// GC-rooted NaN-boxed `TAG_STR` values for `typeof` results:
    /// `[0]=undefined, [1]=object, [2]=boolean, [3]=number, [4]=string, [5]=symbol, [6]=bigint, [7]=function`.
    pub typeof_str_bits: [u64; 8],
    /// Raw pointer to `heap.strings` synced by `sync_jit_ptrs()` for inline ASCII `GetLength`.
    pub strings_ptr: *const crate::heap::JsStr,
    /// `0` iff `heap.array_sparse_lengths.is_empty()` (unlocks inline `len == 0` in `Op::GetLength`!).
    pub has_sparse_arrays: u8,
    /// Monotonic epoch bumped on BOTH `proto_epoch` mutations AND mark-sweep GC cycles so unrooted
    /// JIT IC cells (`InstanceofIcCell`, `ConstructIcCell`) can validate cached `oid`s in 1 load.
    pub ic_valid_epoch: u64,
    /// Raw pointer to `prop_stub_cache` (`4096 × 16 B = 64 KiB`, direct-mapped megamorphic `GetProp` cache).
    pub prop_stub_cache_ptr: *mut PropStubEntry,
    /// `proto_epoch` snapshot at which prototype entries in `prop_stub_cache` were recorded.
    pub prop_stub_epoch: u64,
    pub(crate) prop_stub_cache: Box<[PropStubEntry; PROP_STUB_CACHE_LEN]>,
    /// Original built-in `Array.isArray`, `RegExp.prototype.test`, and `Function.prototype[Symbol.hasInstance]` OIDs.
    pub orig_array_is_array_oid: u32,
    pub orig_regexp_test_oid: u32,
    pub orig_fn_has_instance_oid: u32,
    // Embedding & async suspension state (strictly at end of Vm so fast-header offsets 0..=72 never move!)
    /// Optional embedder-owned host state (e.g. Convex request host / syscall provider).
    pub host_data: Option<Box<dyn std::any::Any>>,
    /// Additional GC-rooted JS values held by an embedder across async turns / GC cycles.
    pub host_roots: Vec<Value>,
    /// Rejected promise IDs that had no rejection handler attached when rejected (cleared when handled).
    pub(crate) unhandled_rejected_pids: Vec<u32>,
    /// Cached internal native function OID for resuming suspended `async function` frames.
    pub(crate) async_resume_fn_oid: u32,
    /// Cached settled dummy Promise OID used as `Microtask::target_promise` for async resumes.
    pub(crate) async_dummy_prom_oid: u32,
    // v0.7 Wave-2 JIT & VM fast-path contracts (strictly at END of Vm so offsets 0..=72 never move!)
    /// Move-stable raw pointer to 128 pinned single-byte ASCII string IDs (`ascii_char_sids_buf`).
    pub ascii_char_sids_ptr: *const u32,
    ascii_char_sids_buf: Box<[u32; 128]>,
    /// Gates populating `PROP_STUB_MISSING` into `prop_stub_cache` (`false` in Wave 1 until Wave 2
    /// updates Baseline & Tier-2 `prop_stub_cache` probes to check `proto_oid == PROP_STUB_MISSING`).
    pub missing_stub_enabled: bool,
    /// `proto_epoch` snapshot at which `Array.prototype[Symbol.iterator]` and
    /// `%ArrayIteratorPrototype%.next` were verified unmodified (auto-refreshed in `bump_proto_epoch`).
    pub array_iter_clean_epoch: u64,
    pub(crate) orig_iter_next: Option<Value>,
    pub(crate) arr_iter_proto: u32,
    pub(crate) orig_arr_iter_next: Option<Value>,
    /// `proto_epoch` snapshot at which `RegExp.prototype.{exec,test,lastIndex}` were verified clean.
    pub(crate) regexp_proto_clean_epoch: u64,
    /// Original built-in function OIDs for Wave-2 direct native JIT dispatch.
    pub orig_regexp_exec_oid: u32,
    pub orig_str_slice_oid: u32,
    pub orig_str_char_code_at_oid: u32,
    pub orig_str_index_of_oid: u32,
    pub orig_str_starts_with_oid: u32,
    pub orig_array_pop_oid: u32,
    pub orig_object_keys_oid: u32,
    pub orig_reflect_own_keys_oid: u32,
    pub orig_map_get_oid: u32,
    pub orig_set_has_oid: u32,
    // v0.7 Phase 1A hardening & V8 Stack Trace API fields (strictly at END of Vm)
    pub(crate) error_ctor_oid: u32,
    pub(crate) callsite_proto: u32,
    pub(crate) in_prepare_stack_trace: bool,
    // v0.8 non-ASCII UTF-16 index cache (strictly at VERY END of Vm so offsets 0..=72 never move!)
    pub(crate) utf16_cache: crate::utf16_cache::Utf16StrCache,
    // v0.8 Sync Generator Baseline JIT cache (strictly at VERY END of Vm)
    pub(crate) jit_gen_entries: Vec<Option<(GenJitFn, u16)>>,
    pub(crate) jit_gen_attempted: Vec<bool>,
    // v0.8.2 Fixed Mmap ObjectsArena & Pre-Cached Hot Atoms (strictly at VERY END of Vm)
    /// `true` iff `heap.objects` is backed by a fixed virtual `mmap` reservation whose base pointer
    /// (`objects_ptr`) stays invariant while `len <= capacity`. Flips to `false` on `Vec` fallback.
    pub objects_ptr_fixed: bool,
    pub(crate) internal_store_atoms: [Atom; INTERNAL_STORE_COUNT],
    pub(crate) cached_atoms: CachedCommonAtoms,
    // v0.9 Async Baseline JIT & Map/Set direct-native CallIc OIDs (strictly at VERY END of Vm)
    pub orig_map_has_oid: u32,
    pub orig_map_set_oid: u32,
    pub orig_set_add_oid: u32,
    /// Active `GeneratorData` index during `BaselineGenFn` execution (`u32::MAX` during initial
    /// stack-buffered async invocation before any suspension allocates a `GeneratorData`).
    pub jit_active_gen_gid: u32,
    /// Scratch buffer receiving flushed captured-local upvalues when an initial async JIT call
    /// suspends (`GEN_STATUS_AWAIT`) or bails out (`GEN_STATUS_BAILOUT`).
    pub jit_flushed_upvalues: Vec<(usize, u32)>,
    /// Original `Object.entries` builtin OID for direct-native CallIc & Tier-2 fast path.
    pub orig_object_entries_oid: u32,
    /// Direct-mapped 1024-entry polymorphic `Plain[str] = val` shape-transition cache
    /// `(old_shape, str_id, ic_valid_epoch, new_shape, slot)` accelerating object builders
    /// (`jsonToConvex`, `convexToJson`, `Object.fromEntries`, etc.) beyond the 3-way inline IC.
    pub(crate) set_elem_trans_cache: Box<[(u32, u32, u64, u32, u16); 1024]>,
    // Onda A1 generational GC & Delta/Undo RequestCheckpoint trackers (strictly at VERY END of Vm!)
    /// Set `true` whenever JIT code executes (`jit_depth` entered), cleared after GC so Minor GC
    /// knows whether `dirty_cards` alone is complete or if unbarriered JIT stores require old scan.
    pub(crate) jit_ran_since_gc: bool,
    /// Object watermark set by `capture_request_checkpoint` / `restore_request_checkpoint`
    /// (`usize::MAX` when no checkpoint is active).
    pub(crate) checkpoint_obj_wm: std::sync::atomic::AtomicUsize,
    /// `true` iff any `PropIc` recorded a `proto_obj >= checkpoint_obj_wm` since last restore.
    pub(crate) post_ckpt_proto_ic_dirty: bool,
    /// `true` iff `prop_stub_cache` recorded a `proto_oid >= checkpoint_obj_wm` since last restore.
    pub(crate) prop_stub_has_post_ckpt_proto: bool,
    /// `true` iff `const_cache` cached a post-checkpoint `str_id` or `bigint_id` since last restore.
    pub(crate) const_cache_post_ckpt_dirty: bool,
    /// `true` iff `Op::DynamicImport` ran since last checkpoint restore.
    pub(crate) dynamic_import_since_ckpt: bool,
    /// `true` iff any `ClosureData::home_proto` was mutated since last checkpoint restore.
    pub(crate) closures_home_proto_dirty: bool,
    // Onda D Stage-1 flat TypedArrayHeader table, CoW empty-array shape, and DataView builtin OIDs
    // (strictly at VERY END of Vm so fast-header offsets 0..=72 NEVER move!).
    pub typed_array_headers_ptr: *const crate::heap::TypedArrayHeader,
    pub typed_array_headers_len: usize,
    pub array_shape_id: u32,
    pub orig_dv_get_uint32_oid: u32,
    pub orig_dv_set_uint32_oid: u32,
    pub orig_dv_get_uint16_oid: u32,
    pub orig_dv_set_uint16_oid: u32,
    pub orig_dv_get_int32_oid: u32,
    pub orig_dv_set_int32_oid: u32,
    pub orig_dv_get_float64_oid: u32,
    pub orig_dv_set_float64_oid: u32,
    // Onda D Stage-2B real-world VM turbo fields (strictly at VERY END of Vm so offsets 0..=72 NEVER move!).
    pub regexp_match_shape_id: u32,
    pub orig_object_values_oid: u32,
    pub orig_object_assign_oid: u32,
    pub orig_str_replace_oid: u32,
    pub orig_str_match_oid: u32,
    pub orig_str_split_oid: u32,
    pub orig_object_create_oid: u32,
    pub orig_object_has_own_oid: u32,
    pub orig_obj_has_own_prop_oid: u32,
    pub orig_array_slice_oid: u32,
    pub orig_array_includes_oid: u32,
    pub orig_array_index_of_oid: u32,
    /// O(1) direct-indexed tag table (`oid -> FAST_NATIVE_*`, 0 = none) for zero-frame Tier-2
    /// `jit_call_at` native built-in intercepts (replaces 15-way branch chain with 1 byte load!).
    pub(crate) fast_native_tags: Vec<u8>,
    // v1.0 Pinnacle ABI contracts (strictly at VERY END of Vm so fast-header offsets 0..=72 NEVER move!).
    /// Unified Immix bump-pointer nursery cursor (`oid` of next unallocated object in current span).
    pub nursery_cur: u32,
    /// Exclusive upper bound `oid` of current contiguous nursery span (`nursery_cur == nursery_end` triggers refill).
    pub nursery_end: u32,
    /// `1` iff `[nursery_cur, nursery_end)` sits at the tail of `heap.objects` (O(1) truncate on flush).
    pub nursery_is_tail: u8,
    /// Move-stable raw pointer to the fixed 8 KiB L1 generational card table (`dirty_cards_buf`).
    /// JIT write barriers emit `mov byte ptr [dirty_cards_ptr + ((oid >> 9) & 8191)], 1` (zero branches!).
    pub dirty_cards_ptr: *mut u8,
    pub(crate) dirty_cards_buf: Box<[u8; 8192]>,
    /// Flat 16-byte `DataViewHeader` table synced 1:1 with `heap.data_views` for inline x86-64 `DataView.{get,set}*`.
    pub data_view_headers_ptr: *const crate::heap::DataViewHeader,
    pub data_view_headers_len: usize,
    /// Direct raw-pointer table parallel to `jit_gen_entries` (`chunk_idx -> fn_ptr as usize`, 0 = none)
    /// eliminating TLS/Mutex lookup in `lookup_gen_entry_fast` and enabling JIT-to-JIT generator resume.
    pub jit_gen_entries_ptr: *const usize,
    pub jit_gen_entries_len: usize,
    pub(crate) jit_gen_raw_ptrs: Vec<usize>,
}

pub(crate) const REFLECT_SLOT_CACHE_LEN: usize = 2048;
const REFLECT_SLOT_CACHE_MASK: u32 = (REFLECT_SLOT_CACHE_LEN - 1) as u32;

/// Snapshot entry for `kodra profile` hotspot reporting.
#[derive(Debug, Clone)]
pub struct ChunkProfileEntry {
    pub chunk_idx: usize,
    pub name: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub hot_count: u32,
    pub tier: u8,
    pub bytecode_len: usize,
    pub prop_ic_count: usize,
    pub megamorphic_ics: usize,
    pub has_type_hints: bool,
}

const MAX_CALL_DEPTH: usize = 4096;
const MAX_REENTRANT_JIT_DEPTH: usize = 1536;
const OSR_BACKEDGE_THRESHOLD: u32 = 256;

/// Cached 1-byte static JIT cost-model profile per bytecode chunk.
const JIT_PROF_UNKNOWN: u8 = 0;
/// Pure loop with empty `prop_ics` (compile on 1st call for immediate unboxed kernel).
const JIT_PROF_IMMEDIATE_LOOP: u8 = 1;
/// Compute/property/container loop: eligible for OSR at `OSR_BACKEDGE_THRESHOLD` on 1st call.
const JIT_PROF_COMPUTE_LOOP: u8 = 2;
/// Straight-line callback/method or recursive helper: compile at `jit_threshold`.
const JIT_PROF_HOT_HELPER: u8 = 3;
/// Builtin/generator/JSON/template orchestrator loop: defer JIT (prevents compile-latency waste & GC starvation).
const JIT_PROF_DEFERRED_LOOP: u8 = 4;
/// Non-loop, non-recursive zero-arg helper (e.g. `stats()`): defer JIT until called repeatedly.
const JIT_PROF_DEFERRED_HELPER_8: u8 = 5;
/// Non-loop, non-recursive closure factory (`CreateClosure`): defer JIT until called repeatedly.
const JIT_PROF_DEFERRED_HELPER_16: u8 = 6;
/// Large/branchy non-loop library method: warm up all overflow/proto/PIC `prop_ics` before JIT.
const JIT_PROF_DEFERRED_HELPER_32: u8 = 7;

/// Conservative sound liveness check: returns `true` ONLY if `reg` is guaranteed to be overwritten
/// (or the function returns) before any possible read along ALL reachable paths from `start_pc`.
fn is_reg_dead_from(code: &[Instr], start_pc: usize, reg: u16) -> bool {
    let n = code.len();
    if start_pc >= n {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(16);
    stack.push(start_pc);
    let mut steps = 0usize;
    while let Some(p) = stack.pop() {
        if p >= n || visited[p] {
            continue;
        }
        visited[p] = true;
        steps += 1;
        if steps > 64 {
            return false;
        }
        let ins = code[p];
        match ins.op {
            Op::LoadUndefined
            | Op::LoadNull
            | Op::LoadBool
            | Op::LoadInt
            | Op::LoadConst
            | Op::LoadThis
            | Op::GetGlobal
            | Op::GetUpvalue
            | Op::NewObject => {
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::Move
            | Op::AddIntImm
            | Op::Neg
            | Op::Not
            | Op::BitNot
            | Op::Typeof
            | Op::ToNumber
            | Op::GetLength
            | Op::GetProp => {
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
            | Op::GetElem => {
                if ins.a == reg || ins.b == reg {
                    return false;
                }
                if ins.dst == reg {
                    continue;
                }
                stack.push(p + 1);
            }
            Op::Inc | Op::Dec => {
                if ins.dst == reg {
                    return false;
                }
                stack.push(p + 1);
            }
            Op::Return => {
                if ins.a == reg {
                    return false;
                }
            }
            Op::ReturnUndefined => {}
            Op::Jump => {
                stack.push(ins.get_u32() as usize);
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
            _ => return false,
        }
    }
    true
}

const _: () = assert!(std::mem::offset_of!(Vm, objects_ptr) == 0);
const _: () = assert!(std::mem::offset_of!(Vm, objects_len) == 8);
const _: () = assert!(std::mem::offset_of!(Vm, pending_exception_bits) == 16);
const _: () = assert!(std::mem::offset_of!(Vm, global_slots_ptr) == 24);
const _: () = assert!(std::mem::offset_of!(Vm, array_headers_ptr) == 32);
const _: () = assert!(std::mem::offset_of!(Vm, global_slots_len) == 40);
const _: () = assert!(std::mem::offset_of!(Vm, overflow_headers_ptr) == 48);
const _: () = assert!(std::mem::offset_of!(Vm, proto_epoch) == 56);
const _: () = assert!(std::mem::offset_of!(Vm, jit_entries_ptr) == 64);
const _: () = assert!(std::mem::offset_of!(Vm, jit_entries_len) == 72);

// Wave-2 JIT field offsets (strictly after fast header `0..=72`).
pub const VM_ASCII_CHAR_SIDS_PTR_OFF: usize = std::mem::offset_of!(Vm, ascii_char_sids_ptr);
pub const VM_ARRAY_ITER_CLEAN_EPOCH_OFF: usize = std::mem::offset_of!(Vm, array_iter_clean_epoch);
pub const VM_ORIG_REGEXP_EXEC_OID_OFF: usize = std::mem::offset_of!(Vm, orig_regexp_exec_oid);
pub const VM_ORIG_STR_SLICE_OID_OFF: usize = std::mem::offset_of!(Vm, orig_str_slice_oid);
pub const VM_ORIG_STR_CHAR_CODE_AT_OID_OFF: usize =
    std::mem::offset_of!(Vm, orig_str_char_code_at_oid);
pub const VM_ORIG_STR_INDEX_OF_OID_OFF: usize = std::mem::offset_of!(Vm, orig_str_index_of_oid);
pub const VM_ORIG_STR_STARTS_WITH_OID_OFF: usize =
    std::mem::offset_of!(Vm, orig_str_starts_with_oid);
pub const VM_ORIG_ARRAY_POP_OID_OFF: usize = std::mem::offset_of!(Vm, orig_array_pop_oid);
pub const VM_ORIG_OBJECT_KEYS_OID_OFF: usize = std::mem::offset_of!(Vm, orig_object_keys_oid);
pub const VM_ORIG_REFLECT_OWN_KEYS_OID_OFF: usize =
    std::mem::offset_of!(Vm, orig_reflect_own_keys_oid);
pub const VM_ORIG_MAP_GET_OID_OFF: usize = std::mem::offset_of!(Vm, orig_map_get_oid);
pub const VM_ORIG_SET_HAS_OID_OFF: usize = std::mem::offset_of!(Vm, orig_set_has_oid);
// Onda D JIT field offsets (strictly after fast header `0..=72`).
pub const VM_TYPED_ARRAY_HEADERS_PTR_OFF: usize =
    std::mem::offset_of!(Vm, typed_array_headers_ptr);
pub const VM_TYPED_ARRAY_HEADERS_LEN_OFF: usize =
    std::mem::offset_of!(Vm, typed_array_headers_len);
pub const VM_ARRAY_SHAPE_ID_OFF: usize = std::mem::offset_of!(Vm, array_shape_id);
// v1.0 Pinnacle JIT field offsets (strictly after fast header `0..=72`).
pub const VM_NURSERY_CUR_OFF: usize = std::mem::offset_of!(Vm, nursery_cur);
pub const VM_NURSERY_END_OFF: usize = std::mem::offset_of!(Vm, nursery_end);
pub const VM_DIRTY_CARDS_PTR_OFF: usize = std::mem::offset_of!(Vm, dirty_cards_ptr);
pub const VM_DATA_VIEW_HEADERS_PTR_OFF: usize = std::mem::offset_of!(Vm, data_view_headers_ptr);
pub const VM_DATA_VIEW_HEADERS_LEN_OFF: usize = std::mem::offset_of!(Vm, data_view_headers_len);
pub const VM_JIT_GEN_ENTRIES_PTR_OFF: usize = std::mem::offset_of!(Vm, jit_gen_entries_ptr);
pub const VM_JIT_GEN_ENTRIES_LEN_OFF: usize = std::mem::offset_of!(Vm, jit_gen_entries_len);

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Vm {
    pub fn new() -> Self {
        let sandbox = crate::sandbox::SandboxState::new();
        let interrupt_word_ptr = sandbox.interrupt.as_ptr();
        let heap = Heap::new();
        let objects_ptr_fixed = heap.objects.is_fixed_mmap();
        let mut interner = Interner::new();
        let mut internal_store_atoms = [atoms::EMPTY; INTERNAL_STORE_COUNT];
        for (i, &name) in INTERNAL_STORE_NAMES.iter().enumerate() {
            internal_store_atoms[i] = interner.intern(name);
        }
        let cached_atoms = CachedCommonAtoms::intern_all(&mut interner);
        let mut vm = Self {
            objects_ptr: std::ptr::null(),
            objects_len: 0,
            pending_exception_bits: 0,
            global_slots_ptr: std::ptr::null(),
            array_headers_ptr: std::ptr::null(),
            global_slots_len: 0,
            overflow_headers_ptr: std::ptr::null(),
            proto_epoch: 1,
            jit_entries_ptr: std::ptr::null(),
            jit_entries_len: 0,
            jit_closure_obj: INVALID_OBJ,
            jit_closure_uv_ptr: std::ptr::null(),
            upvalues_ptr: std::ptr::null_mut(),
            closure_headers_ptr: std::ptr::null(),
            regs_ptr: std::ptr::null_mut(),
            heap,
            interner,
            program: CompiledProgram { chunks: Vec::new() },
            global_slots: vec![Value::EMPTY; 256],
            global_obj: INVALID_OBJ,
            regs: vec![Value::UNDEFINED; 16384],
            reg_top: 0,
            open_upvalues: Vec::with_capacity(64),
            handlers: Vec::with_capacity(32),
            pending_finally_stack: Vec::new(),
            microtasks: VecDeque::new(),
            jit_enabled: true,
            jit_threshold: 2,
            jit_entries: Vec::new(),
            jit_attempted: Vec::new(),
            jit: None,
            jit_depth: 0,
            capture_output: false,
            output_lines: Vec::new(),
            start_instant: Instant::now(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
            call_depth: 0,
            gc_threshold: INITIAL_GC_THRESHOLD,
            active_frames: Vec::with_capacity(64),
            temp_roots: Vec::with_capacity(16),
            active_microtask_promises: Vec::with_capacity(16),
            native_depth: 0,
            arguments_iter_fn: INVALID_OBJ,
            orig_define_property: None,
            orig_define_properties: None,
            orig_array_ctor: None,
            orig_array_iter: None,
            orig_string_iter: None,
            orig_map_iter: None,
            orig_set_iter: None,
            orig_iter_proto_iter: None,
            orig_gen_next: None,
            gen_next_clean_epoch: 0,
            clean_proxy_proto_epoch: 0,
            proxy_trap_atoms: [atoms::EMPTY; 13],
            sym_iter_atom: None,
            atom_get_own_prop_desc: atoms::EMPTY,
            atom_str_cache: Vec::new(),
            str_atom_cache: Vec::new(),
            proxy_depth: 0,
            bigint_div_cache: crate::bigint::BigIntDivCache::default(),
            const_cache: Vec::new(),
            mul_mod_fuse: Vec::new(),
            module_state: crate::modules::ModuleState::default(),
            sources: SourceTable::new(),
            max_stack_frames: 64,
            separate_stderr: false,
            stderr_lines: Vec::new(),
            record_output_events: false,
            max_output_bytes: 16 * 1024 * 1024,
            output_events: Vec::new(),
            output_bytes_recorded: 0,
            output_truncated: false,
            fail_on_pending_await: false,
            unsettled_awaits: 0,
            jit_stats: JitStats::default(),
            trace_jit: false,
            trace_jit_stderr: false,
            jit_trace: TraceBuffer::default(),
            gc_total_pause_us: 0,
            gc_max_pause_us: 0,
            microtasks_drained: 0,
            last_throw_frames: Vec::new(),
            last_throw_truncated: false,
            last_throw_omitted: 0,
            chunk_fast_gen: Vec::new(),
            gen_chain_stack: Vec::with_capacity(16),
            active_direct_gens: Vec::with_capacity(8),
            orig_array_push_oid: INVALID_OBJ,
            orig_weak_map_get_oid: INVALID_OBJ,
            orig_weak_map_set_oid: INVALID_OBJ,
            orig_reflect_get_oid: INVALID_OBJ,
            orig_reflect_set_oid: INVALID_OBJ,
            reflect_slot_cache: Box::new([(u32::MAX, u32::MAX, u32::MAX, 0); REFLECT_SLOT_CACHE_LEN]),
            proxy_handler_cache: [(u32::MAX, u16::MAX, u16::MAX, false, 0); 4],
            jit_fn1_entries: Vec::new(),
            jit_cmp2_entries: Vec::new(),
            jit_osr_entries: Vec::new(),
            jit_free_buf_ptr: std::ptr::null_mut(),
            jit_free_buf_len: 0,
            jit_free_buf: Box::new([0u32; 256]),
            jit_osr_attempted: Vec::new(),
            chunk_jit_profile: Vec::new(),
            gen_fastmod_cache: [(0, 0); 16],
            gen_child_cache: [GenChildCacheEntry::EMPTY; 4],
            gen_child_cache_epoch: u64::MAX,
            interrupt_word_ptr,
            fuel_remaining: u64::MAX,
            sandbox,
            web_apis_state: crate::web_apis::WebApisState::default(),
            web_streams_state: crate::web_streams::WebStreamsState::default(),
            effective_max_call_depth: MAX_CALL_DEPTH,
            current_new_target: Value::UNDEFINED,
            pending_super_new_target: Value::UNDEFINED,
            with_stack: Vec::new(),
            clean_array_proto_shape: 0,
            clean_object_proto_shape: 0,
            array_or_obj_proto_has_accessor: false,
            gc_requested: 0,
            gc_bailout_pc: 0,
            gc_bailout_regs: Vec::new(),
            jit_osr_reenter_pending: false,
            jit_deopt_counts: Vec::new(),
            jit_tiers: Vec::new(),
            jit_entry_flags: Vec::new(),
            jit_entry_flags_ptr: std::ptr::null(),
            jit_tier_counters: Vec::new(),
            jit_tier_counters_ptr: std::ptr::null_mut(),
            call_feedback: Vec::new(),
            pending_type_hints: None,
            jit_tier_counter_inits: Vec::new(),
            orig_regexp_exec_val: Value::EMPTY,
            orig_regexp_test_val: Value::EMPTY,
            orig_regexp_li_getter: Value::EMPTY,
            orig_regexp_li_setter: Value::EMPTY,
            typeof_str_bits: [0; 8],
            strings_ptr: std::ptr::null(),
            has_sparse_arrays: 0,
            ic_valid_epoch: 1,
            prop_stub_cache_ptr: std::ptr::null_mut(),
            prop_stub_epoch: 1,
            prop_stub_cache: alloc_prop_stub_cache(),
            orig_array_is_array_oid: INVALID_OBJ,
            orig_regexp_test_oid: INVALID_OBJ,
            orig_fn_has_instance_oid: INVALID_OBJ,
            host_data: None,
            host_roots: Vec::new(),
            unhandled_rejected_pids: Vec::new(),
            async_resume_fn_oid: INVALID_OBJ,
            async_dummy_prom_oid: INVALID_OBJ,
            ascii_char_sids_ptr: std::ptr::null(),
            ascii_char_sids_buf: Box::new([0u32; 128]),
            missing_stub_enabled: true,
            array_iter_clean_epoch: 0,
            orig_iter_next: None,
            arr_iter_proto: INVALID_OBJ,
            orig_arr_iter_next: None,
            regexp_proto_clean_epoch: 0,
            orig_regexp_exec_oid: INVALID_OBJ,
            orig_str_slice_oid: INVALID_OBJ,
            orig_str_char_code_at_oid: INVALID_OBJ,
            orig_str_index_of_oid: INVALID_OBJ,
            orig_str_starts_with_oid: INVALID_OBJ,
            orig_array_pop_oid: INVALID_OBJ,
            orig_object_keys_oid: INVALID_OBJ,
            orig_reflect_own_keys_oid: INVALID_OBJ,
            orig_map_get_oid: INVALID_OBJ,
            orig_set_has_oid: INVALID_OBJ,
            error_ctor_oid: INVALID_OBJ,
            callsite_proto: INVALID_OBJ,
            in_prepare_stack_trace: false,
            utf16_cache: crate::utf16_cache::Utf16StrCache::new(),
            jit_gen_entries: Vec::new(),
            jit_gen_attempted: Vec::new(),
            objects_ptr_fixed,
            internal_store_atoms,
            cached_atoms,
            orig_map_has_oid: INVALID_OBJ,
            orig_map_set_oid: INVALID_OBJ,
            orig_set_add_oid: INVALID_OBJ,
            jit_active_gen_gid: u32::MAX,
            jit_flushed_upvalues: Vec::new(),
            orig_object_entries_oid: INVALID_OBJ,
            set_elem_trans_cache: Box::new([(u32::MAX, u32::MAX, 0, u32::MAX, 0); 1024]),
            jit_ran_since_gc: false,
            checkpoint_obj_wm: std::sync::atomic::AtomicUsize::new(usize::MAX),
            post_ckpt_proto_ic_dirty: false,
            prop_stub_has_post_ckpt_proto: false,
            const_cache_post_ckpt_dirty: false,
            dynamic_import_since_ckpt: false,
            closures_home_proto_dirty: false,
            typed_array_headers_ptr: std::ptr::null(),
            typed_array_headers_len: 0,
            array_shape_id: 0,
            orig_dv_get_uint32_oid: INVALID_OBJ,
            orig_dv_set_uint32_oid: INVALID_OBJ,
            orig_dv_get_uint16_oid: INVALID_OBJ,
            orig_dv_set_uint16_oid: INVALID_OBJ,
            orig_dv_get_int32_oid: INVALID_OBJ,
            orig_dv_set_int32_oid: INVALID_OBJ,
            orig_dv_get_float64_oid: INVALID_OBJ,
            orig_dv_set_float64_oid: INVALID_OBJ,
            regexp_match_shape_id: 0,
            orig_object_values_oid: INVALID_OBJ,
            orig_object_assign_oid: INVALID_OBJ,
            orig_str_replace_oid: INVALID_OBJ,
            orig_str_match_oid: INVALID_OBJ,
            orig_str_split_oid: INVALID_OBJ,
            orig_object_create_oid: INVALID_OBJ,
            orig_object_has_own_oid: INVALID_OBJ,
            orig_obj_has_own_prop_oid: INVALID_OBJ,
            orig_array_slice_oid: INVALID_OBJ,
            orig_array_includes_oid: INVALID_OBJ,
            orig_array_index_of_oid: INVALID_OBJ,
            fast_native_tags: Vec::new(),
            nursery_cur: 0,
            nursery_end: 0,
            nursery_is_tail: 0,
            dirty_cards_ptr: std::ptr::null_mut(),
            dirty_cards_buf: Box::new([0u8; 8192]),
            data_view_headers_ptr: std::ptr::null(),
            data_view_headers_len: 0,
            jit_gen_entries_ptr: std::ptr::null(),
            jit_gen_entries_len: 0,
            jit_gen_raw_ptrs: Vec::new(),
        };
        vm.dirty_cards_ptr = vm.dirty_cards_buf.as_mut_ptr();
        vm.jit_free_buf_ptr = vm.jit_free_buf.as_mut_ptr();
        vm.prop_stub_cache_ptr = vm.prop_stub_cache.as_mut_ptr();
        *vm.ascii_char_sids_buf = vm.heap.ascii_char_sids;
        vm.ascii_char_sids_ptr = vm.ascii_char_sids_buf.as_ptr();
        for (slot, name) in [
            "undefined",
            "object",
            "boolean",
            "number",
            "string",
            "symbol",
            "bigint",
            "function",
        ]
        .iter()
        .enumerate()
        {
            vm.typeof_str_bits[slot] = Value::from_str_id(vm.heap.alloc_str(name)).bits();
        }
        builtins::install_builtins(&mut vm);
        if vm.heap.regexp_proto != INVALID_OBJ {
            let rp = vm.heap.regexp_proto;
            vm.orig_regexp_exec_val = vm.heap.get_own_prop(rp, atoms::EXEC).unwrap_or(Value::EMPTY);
            vm.orig_regexp_exec_oid = vm.orig_regexp_exec_val.as_obj_id().unwrap_or(INVALID_OBJ);
            vm.orig_regexp_test_val = vm.heap.get_own_prop(rp, atoms::TEST).unwrap_or(Value::EMPTY);
            vm.orig_regexp_test_oid = vm.orig_regexp_test_val.as_obj_id().unwrap_or(INVALID_OBJ);
            if let Some(acc) = vm.heap.accessors.get(&(rp, atoms::LAST_INDEX)) {
                vm.orig_regexp_li_getter = acc.getter.unwrap_or(Value::EMPTY);
                vm.orig_regexp_li_setter = acc.setter.unwrap_or(Value::EMPTY);
            }
        }
        if vm.heap.string_proto != INVALID_OBJ {
            let sp = vm.heap.string_proto;
            vm.orig_str_slice_oid = vm
                .heap
                .get_own_prop(sp, atoms::SLICE)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            vm.orig_str_char_code_at_oid = vm
                .heap
                .get_own_prop(sp, atoms::CHAR_CODE_AT)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            vm.orig_str_index_of_oid = vm
                .heap
                .get_own_prop(sp, atoms::INDEX_OF)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            vm.orig_str_starts_with_oid = vm
                .heap
                .get_own_prop(sp, atoms::STARTS_WITH)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            if let Some(a_rep) = vm.interner.lookup("replace") {
                vm.orig_str_replace_oid = vm
                    .heap
                    .get_own_prop(sp, a_rep)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_match) = vm.interner.lookup("match") {
                vm.orig_str_match_oid = vm
                    .heap
                    .get_own_prop(sp, a_match)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_split) = vm.interner.lookup("split") {
                vm.orig_str_split_oid = vm
                    .heap
                    .get_own_prop(sp, a_split)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
        }
        if let Some(obj_ctor) = vm.get_global(atoms::OBJECT).and_then(Value::as_obj_id) {
            vm.orig_object_keys_oid = vm
                .heap
                .get_own_prop(obj_ctor, atoms::KEYS)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            if let Some(a_entries) = vm.interner.lookup("entries") {
                vm.orig_object_entries_oid = vm
                    .heap
                    .get_own_prop(obj_ctor, a_entries)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_values) = vm.interner.lookup("values") {
                vm.orig_object_values_oid = vm
                    .heap
                    .get_own_prop(obj_ctor, a_values)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_assign) = vm.interner.lookup("assign") {
                vm.orig_object_assign_oid = vm
                    .heap
                    .get_own_prop(obj_ctor, a_assign)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_create) = vm.interner.lookup("create") {
                vm.orig_object_create_oid = vm
                    .heap
                    .get_own_prop(obj_ctor, a_create)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            if let Some(a_has_own) = vm.interner.lookup("hasOwn") {
                vm.orig_object_has_own_oid = vm
                    .heap
                    .get_own_prop(obj_ctor, a_has_own)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
        }
        if vm.heap.object_proto != INVALID_OBJ {
            if let Some(a_hop) = vm.interner.lookup("hasOwnProperty") {
                vm.orig_obj_has_own_prop_oid = vm
                    .heap
                    .get_own_prop(vm.heap.object_proto, a_hop)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
        }
        if vm.heap.map_proto != INVALID_OBJ {
            vm.orig_map_get_oid = vm
                .heap
                .get_own_prop(vm.heap.map_proto, atoms::GET)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            vm.orig_map_has_oid = vm
                .heap
                .get_own_prop(vm.heap.map_proto, atoms::HAS)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            if let Some(a_set) = vm.interner.lookup("set") {
                vm.orig_map_set_oid = vm
                    .heap
                    .get_own_prop(vm.heap.map_proto, a_set)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
        }
        if vm.heap.set_proto != INVALID_OBJ {
            vm.orig_set_has_oid = vm
                .heap
                .get_own_prop(vm.heap.set_proto, atoms::HAS)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            if let Some(a_add) = vm.interner.lookup("add") {
                vm.orig_set_add_oid = vm
                    .heap
                    .get_own_prop(vm.heap.set_proto, a_add)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
        }
        if vm.heap.data_view_proto != INVALID_OBJ {
            let dvp = vm.heap.data_view_proto;
            let dv_oid = |vm: &Vm, name: &str| -> u32 {
                vm.interner
                    .lookup(name)
                    .and_then(|a| vm.heap.get_own_prop(dvp, a))
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ)
            };
            vm.orig_dv_get_uint32_oid = dv_oid(&vm, "getUint32");
            vm.orig_dv_set_uint32_oid = dv_oid(&vm, "setUint32");
            vm.orig_dv_get_uint16_oid = dv_oid(&vm, "getUint16");
            vm.orig_dv_set_uint16_oid = dv_oid(&vm, "setUint16");
            vm.orig_dv_get_int32_oid = dv_oid(&vm, "getInt32");
            vm.orig_dv_set_int32_oid = dv_oid(&vm, "setInt32");
            vm.orig_dv_get_float64_oid = dv_oid(&vm, "getFloat64");
            vm.orig_dv_set_float64_oid = dv_oid(&vm, "setFloat64");
        }
        vm.array_shape_id = vm.heap.array_root_shape;
        vm.regexp_match_shape_id = vm.heap.regexp_match_shape;
        if vm.heap.iterator_proto != INVALID_OBJ {
            vm.orig_iter_next = vm.heap.get_own_prop(vm.heap.iterator_proto, atoms::NEXT);
        }
        if let Some(a_aip) = vm.interner.lookup("\x01arr_iter_proto") {
            if let Some(aip) = vm.get_global(a_aip).and_then(Value::as_obj_id) {
                vm.arr_iter_proto = aip;
                vm.orig_arr_iter_next = vm.heap.get_own_prop(aip, atoms::NEXT);
            }
        }
        if let Some(arr_ctor) = vm.get_global(atoms::ARRAY).and_then(Value::as_obj_id) {
            if let Some(oid) = vm
                .heap
                .get_own_prop(arr_ctor, atoms::IS_ARRAY)
                .and_then(Value::as_obj_id)
            {
                vm.orig_array_is_array_oid = oid;
            }
        }
        if vm.heap.function_proto != INVALID_OBJ {
            if let Some(sym_id) = vm.well_known_symbol_id("hasInstance") {
                let sym_atom = vm.symbol_key_atom(sym_id);
                if let Some(oid) = vm
                    .heap
                    .get_own_prop(vm.heap.function_proto, sym_atom)
                    .and_then(Value::as_obj_id)
                {
                    vm.orig_fn_has_instance_oid = oid;
                }
            }
        }
        if vm.heap.array_proto != INVALID_OBJ {
            if let Some(oid) = vm
                .heap
                .get_own_prop(vm.heap.array_proto, atoms::PUSH)
                .and_then(Value::as_obj_id)
            {
                vm.orig_array_push_oid = oid;
            }
            vm.orig_array_pop_oid = vm
                .heap
                .get_own_prop(vm.heap.array_proto, atoms::POP)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            vm.orig_array_slice_oid = vm
                .heap
                .get_own_prop(vm.heap.array_proto, atoms::SLICE)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
            if let Some(a_inc) = vm.interner.lookup("includes") {
                vm.orig_array_includes_oid = vm
                    .heap
                    .get_own_prop(vm.heap.array_proto, a_inc)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(INVALID_OBJ);
            }
            vm.orig_array_index_of_oid = vm
                .heap
                .get_own_prop(vm.heap.array_proto, atoms::INDEX_OF)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
        }
        if vm.heap.weak_map_proto != INVALID_OBJ {
            if let Some(oid) = vm
                .heap
                .get_own_prop(vm.heap.weak_map_proto, atoms::GET)
                .and_then(Value::as_obj_id)
            {
                vm.orig_weak_map_get_oid = oid;
            }
            if let Some(oid) = vm
                .heap
                .get_own_prop(vm.heap.weak_map_proto, atoms::SET_FN)
                .and_then(Value::as_obj_id)
            {
                vm.orig_weak_map_set_oid = oid;
            }
        }
        if let Some(reflect_oid) = vm.get_global(atoms::REFLECT).and_then(Value::as_obj_id) {
            if let Some(oid) = vm
                .heap
                .get_own_prop(reflect_oid, atoms::GET)
                .and_then(Value::as_obj_id)
            {
                vm.orig_reflect_get_oid = oid;
            }
            if let Some(oid) = vm
                .heap
                .get_own_prop(reflect_oid, atoms::SET_FN)
                .and_then(Value::as_obj_id)
            {
                vm.orig_reflect_set_oid = oid;
            }
            let own_keys_atom = vm.interner.intern("ownKeys");
            vm.orig_reflect_own_keys_oid = vm
                .heap
                .get_own_prop(reflect_oid, own_keys_atom)
                .and_then(Value::as_obj_id)
                .unwrap_or(INVALID_OBJ);
        }
        vm.rebuild_fast_native_tags();
        vm.hydrate_builtin_protos();
        vm.init_generator_protos();
        vm.install_array_oom_guards();
        for p in [
            vm.heap.object_proto,
            vm.heap.array_proto,
            vm.heap.function_proto,
            vm.heap.string_proto,
            vm.heap.number_proto,
            vm.heap.map_proto,
            vm.heap.set_proto,
            vm.heap.date_proto,
            vm.heap.regexp_proto,
            vm.heap.error_proto,
            vm.heap.type_error_proto,
            vm.heap.reference_error_proto,
            vm.heap.range_error_proto,
            vm.heap.syntax_error_proto,
            vm.heap.uri_error_proto,
            vm.heap.eval_error_proto,
            vm.heap.promise_proto,
            vm.heap.iterator_proto,
            vm.heap.async_iterator_proto,
            vm.heap.generator_proto,
            vm.heap.generator_fn_proto,
            vm.heap.async_fn_proto,
            vm.heap.async_generator_proto,
            vm.heap.async_generator_fn_proto,
            vm.heap.boolean_proto,
            vm.heap.symbol_proto,
            vm.heap.bigint_proto,
            vm.heap.array_buffer_proto,
            vm.heap.shared_array_buffer_proto,
            vm.heap.typed_array_proto,
            vm.heap.data_view_proto,
            vm.heap.weak_map_proto,
            vm.heap.weak_set_proto,
            vm.heap.weak_ref_proto,
        ] {
            if p != INVALID_OBJ {
                vm.heap.mark_as_proto(p);
            }
        }
        for p in vm.heap.typed_array_protos {
            if p != INVALID_OBJ {
                vm.heap.mark_as_proto(p);
            }
        }
        vm.heap.iter_result_shape = vm
            .heap
            .shapes
            .shape_for_keys(vm.heap.object_proto, &[atoms::VALUE, atoms::DONE]);
        vm.atom_get_own_prop_desc = vm.interner.intern("getOwnPropertyDescriptor");
        vm.proxy_trap_atoms = [
            atoms::GET,
            atoms::SET_FN,
            atoms::HAS,
            vm.interner.intern("deleteProperty"),
            atoms::APPLY,
            vm.interner.intern("construct"),
            vm.interner.intern("ownKeys"),
            vm.atom_get_own_prop_desc,
            atoms::DEFINE_PROPERTY,
            vm.interner.intern("getPrototypeOf"),
            vm.interner.intern("setPrototypeOf"),
            vm.interner.intern("isExtensible"),
            vm.interner.intern("preventExtensions"),
        ];
        vm.gen_next_clean_epoch = vm.proto_epoch;
        vm.clean_proxy_proto_epoch = 0;
        if vm.heap.array_proto != INVALID_OBJ {
            vm.clean_array_proto_shape = vm.heap.objects[vm.heap.array_proto as usize].shape;
        }
        if vm.heap.object_proto != INVALID_OBJ {
            vm.clean_object_proto_shape = vm.heap.objects[vm.heap.object_proto as usize].shape;
        }
        vm.array_or_obj_proto_has_accessor = false;
        vm.heap.sync_accessor_tracking();
        vm.refresh_array_iter_clean_epoch();
        vm.heap.alloc_since_gc = 0;
        vm.sync_jit_ptrs();
        vm
    }

    pub fn set_jit_backend(&mut self, backend: Box<dyn JitBackend>) {
        self.jit = Some(backend);
    }

    fn lookup_global_ctor_proto(&self, ctor_name: &str) -> Option<u32> {
        let atom = self.interner.lookup(ctor_name)?;
        let ctor_oid = self.get_global(atom)?.as_obj_id()?;
        self.heap
            .get_own_prop(ctor_oid, atoms::PROTOTYPE)?
            .as_obj_id()
    }

    /// Ensures Error subclass prototypes/root shapes, `boolean_proto`, `symbol_proto`, and
    /// `iterator_root_shape` are populated from globals whenever `install_builtins` created them
    /// on the constructors without directly writing the `Heap` cache fields.
    fn hydrate_builtin_protos(&mut self) {
        if self.heap.type_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("TypeError") {
                self.heap.type_error_proto = p;
            }
        }
        if self.heap.type_error_proto != INVALID_OBJ && self.heap.type_error_root_shape == 0 {
            self.heap.type_error_root_shape =
                self.heap.shapes.root_for_proto(self.heap.type_error_proto);
        }

        if self.heap.reference_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("ReferenceError") {
                self.heap.reference_error_proto = p;
            }
        }
        if self.heap.reference_error_proto != INVALID_OBJ
            && self.heap.reference_error_root_shape == 0
        {
            self.heap.reference_error_root_shape = self
                .heap
                .shapes
                .root_for_proto(self.heap.reference_error_proto);
        }

        if self.heap.range_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("RangeError") {
                self.heap.range_error_proto = p;
            }
        }
        if self.heap.range_error_proto != INVALID_OBJ && self.heap.range_error_root_shape == 0 {
            self.heap.range_error_root_shape =
                self.heap.shapes.root_for_proto(self.heap.range_error_proto);
        }

        if self.heap.syntax_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("SyntaxError") {
                self.heap.syntax_error_proto = p;
            }
        }
        if self.heap.syntax_error_proto != INVALID_OBJ && self.heap.syntax_error_root_shape == 0 {
            self.heap.syntax_error_root_shape =
                self.heap.shapes.root_for_proto(self.heap.syntax_error_proto);
        }

        if self.heap.uri_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("URIError") {
                self.heap.uri_error_proto = p;
            }
        }
        if self.heap.uri_error_proto != INVALID_OBJ && self.heap.uri_error_root_shape == 0 {
            self.heap.uri_error_root_shape =
                self.heap.shapes.root_for_proto(self.heap.uri_error_proto);
        }

        if self.heap.eval_error_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("EvalError") {
                self.heap.eval_error_proto = p;
            }
        }
        if self.heap.eval_error_proto != INVALID_OBJ && self.heap.eval_error_root_shape == 0 {
            self.heap.eval_error_root_shape =
                self.heap.shapes.root_for_proto(self.heap.eval_error_proto);
        }

        if self.heap.boolean_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("Boolean") {
                self.heap.boolean_proto = p;
            }
        }
        if self.heap.symbol_proto == INVALID_OBJ {
            if let Some(p) = self.lookup_global_ctor_proto("Symbol") {
                self.heap.symbol_proto = p;
            }
        }
        if self.heap.iterator_proto != INVALID_OBJ && self.heap.iterator_root_shape == 0 {
            self.heap.iterator_root_shape =
                self.heap.shapes.root_for_proto(self.heap.iterator_proto);
        }
        if let Some(sym_id) = self.well_known_symbol_id("iterator") {
            let sa = self.symbol_key_atom(sym_id);
            self.sym_iter_atom = Some(sa);
            self.orig_array_iter = self.heap.get_own_prop(self.heap.array_proto, sa);
            self.orig_string_iter = self.heap.get_own_prop(self.heap.string_proto, sa);
            self.orig_map_iter = self.heap.get_own_prop(self.heap.map_proto, sa);
            self.orig_set_iter = self.heap.get_own_prop(self.heap.set_proto, sa);
            if self.heap.iterator_proto != INVALID_OBJ {
                self.orig_iter_proto_iter = self.heap.get_own_prop(self.heap.iterator_proto, sa);
            }
        }
    }

    /// Initializes `%GeneratorPrototype%`, `%GeneratorFunction.prototype%`, and `%GeneratorFunction%`
    /// per ECMA-262 §27.3–§27.5.
    fn init_generator_protos(&mut self) {
        let iter_shape = if self.heap.iterator_proto != INVALID_OBJ && self.heap.iterator_root_shape != 0 {
            self.heap.iterator_root_shape
        } else {
            self.heap.plain_root_shape
        };
        let gen_proto = self.heap.alloc_obj(iter_shape, ObjKind::Plain, NO_EXTRA);
        self.heap.mark_as_proto(gen_proto);
        self.heap.generator_proto = gen_proto;
        self.heap.generator_root_shape = self.heap.shapes.root_for_proto(gen_proto);

        let def_gen_method = |vm: &mut Vm, obj: u32, name_str: &str, arity: i32, func: NativeFnPtr| {
            let atom = vm.interner.intern(name_str);
            let fn_oid = vm.heap.alloc_native_fn(atom, func);
            let name_sid = vm.heap.alloc_str(name_str);
            vm.heap.set_own_prop(fn_oid, atoms::LENGTH, Value::from_int(arity));
            vm.heap.set_own_prop(fn_oid, atoms::NAME, Value::from_str_id(name_sid));
            builtins::set_prop_attrs(vm, fn_oid, atoms::LENGTH, false, false, true);
            builtins::set_prop_attrs(vm, fn_oid, atoms::NAME, false, false, true);
            vm.heap.set_own_prop(obj, atom, Value::from_obj_id(fn_oid));
            builtins::set_prop_attrs(vm, obj, atom, true, false, true);
        };
        def_gen_method(self, gen_proto, "next", 1, generator_next);
        def_gen_method(self, gen_proto, "return", 1, generator_return);
        def_gen_method(self, gen_proto, "throw", 1, generator_throw);
        self.orig_gen_next = self.heap.get_own_prop(gen_proto, atoms::NEXT);

        let gen_fn_proto = self.heap.alloc_obj(self.heap.fn_root_shape, ObjKind::Plain, NO_EXTRA);
        self.heap.mark_as_proto(gen_fn_proto);
        self.heap.generator_fn_proto = gen_fn_proto;
        self.heap.generator_fn_root_shape = self.heap.shapes.root_for_proto(gen_fn_proto);

        self.heap
            .set_own_prop(gen_fn_proto, atoms::PROTOTYPE, Value::from_obj_id(gen_proto));
        builtins::set_prop_attrs(self, gen_fn_proto, atoms::PROTOTYPE, false, false, true);

        self.heap
            .set_own_prop(gen_proto, atoms::CONSTRUCTOR, Value::from_obj_id(gen_fn_proto));
        builtins::set_prop_attrs(self, gen_proto, atoms::CONSTRUCTOR, false, false, true);

        if let Some(sym_id) = self.well_known_symbol_id("toStringTag") {
            let tag_atom = self.symbol_key_atom(sym_id);
            let gen_tag = Value::from_str_id(self.heap.alloc_str("Generator"));
            self.heap.set_own_prop(gen_proto, tag_atom, gen_tag);
            builtins::set_prop_attrs(self, gen_proto, tag_atom, false, false, true);

            let gen_fn_tag = Value::from_str_id(self.heap.alloc_str("GeneratorFunction"));
            self.heap.set_own_prop(gen_fn_proto, tag_atom, gen_fn_tag);
            builtins::set_prop_attrs(self, gen_fn_proto, tag_atom, false, false, true);
        }

        // `%GeneratorFunction%` intrinsic constructor (accessible via `(function*(){}).constructor`)
        let gf_name_atom = self.interner.intern("GeneratorFunction");
        let gen_fn_ctor = self.heap.alloc_native_fn(gf_name_atom, generator_function_ctor);
        if let Some(fn_ctor_oid) = self.get_global(atoms::FUNCTION).and_then(Value::as_obj_id) {
            self.heap.set_proto(gen_fn_ctor, fn_ctor_oid);
        }
        let gf_name_sid = self.heap.alloc_str("GeneratorFunction");
        self.heap
            .set_own_prop(gen_fn_ctor, atoms::LENGTH, Value::from_int(1));
        self.heap
            .set_own_prop(gen_fn_ctor, atoms::NAME, Value::from_str_id(gf_name_sid));
        self.heap
            .set_own_prop(gen_fn_ctor, atoms::PROTOTYPE, Value::from_obj_id(gen_fn_proto));
        builtins::set_prop_attrs(self, gen_fn_ctor, atoms::LENGTH, false, false, true);
        builtins::set_prop_attrs(self, gen_fn_ctor, atoms::NAME, false, false, true);
        builtins::set_prop_attrs(self, gen_fn_ctor, atoms::PROTOTYPE, false, false, false);

        self.heap
            .set_own_prop(gen_fn_proto, atoms::CONSTRUCTOR, Value::from_obj_id(gen_fn_ctor));
        builtins::set_prop_attrs(self, gen_fn_proto, atoms::CONSTRUCTOR, false, false, true);

        // `%AsyncIteratorPrototype%`, `%AsyncGeneratorPrototype%`, `%AsyncGeneratorFunction%`
        let async_iter_proto = self.heap.alloc_plain_obj();
        self.heap.mark_as_proto(async_iter_proto);
        self.heap.async_iterator_proto = async_iter_proto;
        if let Some(sym_id) = self.well_known_symbol_id("asyncIterator") {
            let sym_atom = self.symbol_key_atom(sym_id);
            let fn_name = self.interner.intern("[Symbol.asyncIterator]");
            let fn_oid = self.heap.alloc_native_fn(fn_name, async_iterator_self);
            let name_sid = self.heap.alloc_str("[Symbol.asyncIterator]");
            self.heap.set_own_prop(fn_oid, atoms::LENGTH, Value::from_int(0));
            self.heap.set_own_prop(fn_oid, atoms::NAME, Value::from_str_id(name_sid));
            builtins::set_prop_attrs(self, fn_oid, atoms::LENGTH, false, false, true);
            builtins::set_prop_attrs(self, fn_oid, atoms::NAME, false, false, true);
            self.heap
                .set_own_prop(async_iter_proto, sym_atom, Value::from_obj_id(fn_oid));
            builtins::set_prop_attrs(self, async_iter_proto, sym_atom, true, false, true);
        }

        let async_iter_shape = self.heap.shapes.root_for_proto(async_iter_proto);
        let async_gen_proto = self.heap.alloc_obj(async_iter_shape, ObjKind::Plain, NO_EXTRA);
        self.heap.mark_as_proto(async_gen_proto);
        self.heap.async_generator_proto = async_gen_proto;
        self.heap.async_generator_root_shape = self.heap.shapes.root_for_proto(async_gen_proto);

        def_gen_method(self, async_gen_proto, "next", 1, async_generator_next);
        def_gen_method(self, async_gen_proto, "return", 1, async_generator_return);
        def_gen_method(self, async_gen_proto, "throw", 1, async_generator_throw);

        let async_gen_fn_proto = self.heap.alloc_obj(self.heap.fn_root_shape, ObjKind::Plain, NO_EXTRA);
        self.heap.mark_as_proto(async_gen_fn_proto);
        self.heap.async_generator_fn_proto = async_gen_fn_proto;
        self.heap.async_generator_fn_root_shape = self.heap.shapes.root_for_proto(async_gen_fn_proto);

        self.heap.set_own_prop(
            async_gen_fn_proto,
            atoms::PROTOTYPE,
            Value::from_obj_id(async_gen_proto),
        );
        builtins::set_prop_attrs(self, async_gen_fn_proto, atoms::PROTOTYPE, false, false, true);

        self.heap.set_own_prop(
            async_gen_proto,
            atoms::CONSTRUCTOR,
            Value::from_obj_id(async_gen_fn_proto),
        );
        builtins::set_prop_attrs(self, async_gen_proto, atoms::CONSTRUCTOR, false, false, true);

        if let Some(sym_id) = self.well_known_symbol_id("toStringTag") {
            let tag_atom = self.symbol_key_atom(sym_id);
            let ag_tag = Value::from_str_id(self.heap.alloc_str("AsyncGenerator"));
            self.heap.set_own_prop(async_gen_proto, tag_atom, ag_tag);
            builtins::set_prop_attrs(self, async_gen_proto, tag_atom, false, false, true);

            let agf_tag = Value::from_str_id(self.heap.alloc_str("AsyncGeneratorFunction"));
            self.heap.set_own_prop(async_gen_fn_proto, tag_atom, agf_tag);
            builtins::set_prop_attrs(self, async_gen_fn_proto, tag_atom, false, false, true);
        }

        let agf_name_atom = self.interner.intern("AsyncGeneratorFunction");
        let async_gen_fn_ctor = self
            .heap
            .alloc_native_fn(agf_name_atom, async_generator_function_ctor);
        if let Some(fn_ctor_oid) = self.get_global(atoms::FUNCTION).and_then(Value::as_obj_id) {
            self.heap.set_proto(async_gen_fn_ctor, fn_ctor_oid);
        }
        let agf_name_sid = self.heap.alloc_str("AsyncGeneratorFunction");
        self.heap
            .set_own_prop(async_gen_fn_ctor, atoms::LENGTH, Value::from_int(1));
        self.heap
            .set_own_prop(async_gen_fn_ctor, atoms::NAME, Value::from_str_id(agf_name_sid));
        self.heap.set_own_prop(
            async_gen_fn_ctor,
            atoms::PROTOTYPE,
            Value::from_obj_id(async_gen_fn_proto),
        );
        builtins::set_prop_attrs(self, async_gen_fn_ctor, atoms::LENGTH, false, false, true);
        builtins::set_prop_attrs(self, async_gen_fn_ctor, atoms::NAME, false, false, true);
        builtins::set_prop_attrs(self, async_gen_fn_ctor, atoms::PROTOTYPE, false, false, false);

        self.heap.set_own_prop(
            async_gen_fn_proto,
            atoms::CONSTRUCTOR,
            Value::from_obj_id(async_gen_fn_ctor),
        );
        builtins::set_prop_attrs(self, async_gen_fn_proto, atoms::CONSTRUCTOR, false, false, true);

        // `%AsyncFunctionPrototype%` & `%AsyncFunction%`
        let async_fn_proto = self.heap.alloc_obj(self.heap.fn_root_shape, ObjKind::Plain, NO_EXTRA);
        self.heap.mark_as_proto(async_fn_proto);
        self.heap.async_fn_proto = async_fn_proto;
        if let Some(sym_id) = self.well_known_symbol_id("toStringTag") {
            let tag_atom = self.symbol_key_atom(sym_id);
            let af_tag = Value::from_str_id(self.heap.alloc_str("AsyncFunction"));
            self.heap.set_own_prop(async_fn_proto, tag_atom, af_tag);
            builtins::set_prop_attrs(self, async_fn_proto, tag_atom, false, false, true);
        }
        let af_name_atom = self.interner.intern("AsyncFunction");
        let async_fn_ctor = self.heap.alloc_native_fn(af_name_atom, async_function_ctor);
        if let Some(fn_ctor_oid) = self.get_global(atoms::FUNCTION).and_then(Value::as_obj_id) {
            self.heap.set_proto(async_fn_ctor, fn_ctor_oid);
        }
        let af_name_sid = self.heap.alloc_str("AsyncFunction");
        self.heap.set_own_prop(async_fn_ctor, atoms::LENGTH, Value::from_int(1));
        self.heap.set_own_prop(async_fn_ctor, atoms::NAME, Value::from_str_id(af_name_sid));
        self.heap.set_own_prop(async_fn_ctor, atoms::PROTOTYPE, Value::from_obj_id(async_fn_proto));
        builtins::set_prop_attrs(self, async_fn_ctor, atoms::LENGTH, false, false, true);
        builtins::set_prop_attrs(self, async_fn_ctor, atoms::NAME, false, false, true);
        builtins::set_prop_attrs(self, async_fn_ctor, atoms::PROTOTYPE, false, false, false);
        self.heap.set_own_prop(async_fn_proto, atoms::CONSTRUCTOR, Value::from_obj_id(async_fn_ctor));
        builtins::set_prop_attrs(self, async_fn_proto, atoms::CONSTRUCTOR, false, false, true);
    }

    /// Wraps `Object.defineProperty`, `Object.defineProperties`, and `Array` with OOM-safe
    /// sparse-array guards while delegating all normal calls directly to the original builtins.
    fn install_array_oom_guards(&mut self) {
        if let Some(obj_ctor_oid) = self.get_global(atoms::OBJECT).and_then(Value::as_obj_id) {
            if let Some(dp_oid) = self
                .heap
                .get_own_prop(obj_ctor_oid, atoms::DEFINE_PROPERTY)
                .and_then(Value::as_obj_id)
            {
                let obj = self.heap.objects[dp_oid as usize];
                if obj.kind == ObjKind::NativeFn && obj.extra != NO_EXTRA {
                    let nf = &mut self.heap.native_fns[obj.extra as usize];
                    self.orig_define_property = Some(nf.func);
                    nf.func = guarded_object_define_property;
                }
            }
            if let Some(dps_atom) = self.interner.lookup("defineProperties") {
                if let Some(dps_oid) = self
                    .heap
                    .get_own_prop(obj_ctor_oid, dps_atom)
                    .and_then(Value::as_obj_id)
                {
                    let obj = self.heap.objects[dps_oid as usize];
                    if obj.kind == ObjKind::NativeFn && obj.extra != NO_EXTRA {
                        let nf = &mut self.heap.native_fns[obj.extra as usize];
                        self.orig_define_properties = Some(nf.func);
                        nf.func = guarded_object_define_properties;
                    }
                }
            }
        }
        if let Some(arr_ctor_oid) = self.get_global(atoms::ARRAY).and_then(Value::as_obj_id) {
            let obj = self.heap.objects[arr_ctor_oid as usize];
            if obj.kind == ObjKind::NativeFn && obj.extra != NO_EXTRA {
                let nf = &mut self.heap.native_fns[obj.extra as usize];
                self.orig_array_ctor = Some(nf.func);
                nf.func = guarded_array_ctor;
            }
        }
    }

    #[inline(always)]
    pub fn set_global(&mut self, atom: Atom, val: Value) {
        let idx = atom.0 as usize;
        if idx >= self.global_slots.len() {
            self.global_slots.resize((idx + 1).next_power_of_two(), Value::EMPTY);
        }
        self.global_slots[idx] = val;
        self.global_slots_ptr = self.global_slots.as_ptr();
        self.global_slots_len = self.global_slots.len();
    }

    #[inline(always)]
    pub(crate) fn clear_global_slot(&mut self, atom: Atom) {
        let idx = atom.0 as usize;
        if idx < self.global_slots.len() {
            self.global_slots[idx] = Value::EMPTY;
        }
    }

    #[inline]
    pub(crate) fn set_global_synced(&mut self, atom: Atom, val: Value) {
        self.set_global(atom, val);
        if self.global_obj != INVALID_OBJ && !self.interner.resolve(atom).starts_with('\x01') {
            self.heap.set_own_prop(self.global_obj, atom, val);
        }
    }

    #[inline]
    pub(crate) fn get_global_obj_fallback(&mut self, atom: Atom) -> Result<Option<Value>, Value> {
        if self.global_obj == INVALID_OBJ {
            return Ok(None);
        }
        if let Some(acc) = self.find_accessor(self.global_obj, atom) {
            return if let Some(g) = acc.getter {
                self.call_value(g, Value::from_obj_id(self.global_obj), &[]).map(Some)
            } else {
                Ok(Some(Value::UNDEFINED))
            };
        }
        if let Some((v, _, _)) = self.heap.get_prop_chain(self.global_obj, atom) {
            return Ok(Some(v));
        }
        Ok(None)
    }

    #[inline(always)]
    pub fn get_global(&self, atom: Atom) -> Option<Value> {
        let v = self.global_slots.get(atom.0 as usize).copied().unwrap_or(Value::EMPTY);
        if v != Value::EMPTY { Some(v) } else { None }
    }

    /// Refill the pre-allocated 256-object JIT free-ID slab (recycling `heap.free_objects` first,
    /// then extending `heap.objects` with `FLAG_GC_FREE` stubs so `heap.objects.len()` stays 100%
    /// sound and GC-safe at all times). Returns the new `jit_free_buf_len`.
    #[cold]
    #[inline(never)]
    pub fn refill_jit_obj_slab(&mut self) -> u32 {
        let mut count = 0usize;
        let buf = &mut *self.jit_free_buf;
        // Fill from `buf[255]` downward so JIT LIFO pop (`len - 1`) yields recycled IDs in the
        // exact order `free_objects.pop()` produces them (strictly ascending after GC's reverse
        // sweep) followed by fresh IDs `base+0..base+need-1` in strictly ascending order!
        while count < 256 {
            if let Some(id) = self.heap.free_objects.pop() {
                if self.heap.gc_scratch.card_table_active {
                    self.heap.gc_scratch.clear_old_object(id);
                }
                buf[255 - count] = id;
                count += 1;
            } else {
                break;
            }
        }
        if count < 256 {
            let need = 256 - count;
            let base = self.heap.objects.len();
            while base + need > self.heap.objects.capacity() {
                self.heap.grow_objects();
            }
            // Initialize only the 16-byte header (`FLAG_GC_FREE`, `Plain`, `slot_len=0`, `NO_EXTRA`,
            // `NO_OVERFLOW`) — cuts refill write traffic 4x since JIT inline alloc overwrites all 64B
            // on pop and GC sweep/mark only checks `flags & FLAG_GC_FREE` on unused slots.
            unsafe {
                let dst_base = self.heap.objects.as_mut_ptr().add(base);
                for i in 0..need {
                    let slot = dst_base.add(i);
                    std::ptr::addr_of_mut!((*slot).shape).write(0);
                    std::ptr::addr_of_mut!((*slot).kind).write(ObjKind::Plain);
                    std::ptr::addr_of_mut!((*slot).flags).write(FLAG_GC_FREE);
                    std::ptr::addr_of_mut!((*slot).slot_len).write(0);
                    std::ptr::addr_of_mut!((*slot).extra).write(NO_EXTRA);
                    std::ptr::addr_of_mut!((*slot).overflow).write(NO_OVERFLOW);
                    *buf.get_unchecked_mut(need - 1 - i) = (base + i) as u32;
                }
                self.heap.objects.set_len(base + need);
            }
            count = 256;
        }
        self.heap.alloc_since_gc += count;
        if self.heap.max_heap_bytes != 0 {
            let charge = count.saturating_mul(std::mem::size_of::<JsObject>());
            if self.heap.would_exceed_memory_limit(charge) {
                let next = self.heap.allocated_bytes.saturating_add(charge);
                self.heap.allocated_bytes = next;
                if next > self.heap.peak_allocated_bytes {
                    self.heap.peak_allocated_bytes = next;
                }
                self.heap.bytes_since_gc = self.heap.bytes_since_gc.saturating_add(charge);
                if self.heap.alloc_since_gc < (usize::MAX / 2) {
                    self.heap.alloc_since_gc = usize::MAX / 2;
                }
                self.gc_requested = 1;
            } else {
                self.heap.charge_bytes(charge);
            }
        }
        self.jit_free_buf_ptr = self.jit_free_buf.as_mut_ptr();
        self.jit_free_buf_len = count as u32;
        self.sync_jit_ptrs();
        count as u32
    }

    /// Arms `gc_requested = 1` when allocations cross `gc_threshold` inside JIT execution
    /// so the outermost JIT loop (`jit_depth == 1 && native_depth == 0`) exits cleanly at its
    /// next backedge safepoint to run GC at `jit_depth == 0`.
    #[inline(always)]
    pub fn poll_jit_gc_request(&mut self) {
        if self.jit_depth > 0
            && (self.heap.alloc_since_gc >= self.gc_threshold
                || (self.heap.max_heap_bytes != 0
                    && (self.heap.bytes_since_gc >= self.heap.gc_byte_budget
                        || self.heap.oom_triggered)))
        {
            self.gc_requested = 1;
        }
    }

    fn rebuild_fast_native_tags(&mut self) {
        let entries: [(u32, u8); 15] = [
            (self.orig_str_replace_oid, 1),
            (self.orig_array_slice_oid, 2),
            (self.orig_object_assign_oid, 3),
            (self.orig_str_split_oid, 4),
            (self.orig_str_match_oid, 5),
            (self.orig_object_values_oid, 6),
            (self.orig_object_create_oid, 7),
            (self.orig_object_has_own_oid, 8),
            (self.orig_obj_has_own_prop_oid, 9),
            (self.orig_array_includes_oid, 10),
            (self.orig_array_index_of_oid, 11),
            (self.orig_weak_map_get_oid, 12),
            (self.orig_weak_map_set_oid, 13),
            (self.orig_reflect_get_oid, 14),
            (self.orig_reflect_set_oid, 15),
        ];
        let max_oid = entries
            .iter()
            .filter_map(|&(oid, _)| (oid != INVALID_OBJ).then_some(oid as usize))
            .max();
        let Some(max_oid) = max_oid else {
            self.fast_native_tags.clear();
            return;
        };
        let mut table = vec![0u8; max_oid + 1];
        for (oid, tag) in entries {
            if oid != INVALID_OBJ {
                table[oid as usize] = tag;
            }
        }
        self.fast_native_tags = table;
    }

    #[inline(always)]
    pub fn sync_jit_ptrs(&mut self) {
        self.objects_ptr = self.heap.objects.as_ptr();
        self.objects_len = self.heap.objects.len();
        self.objects_ptr_fixed = self.heap.objects.is_fixed_mmap();
        self.array_headers_ptr = self.heap.array_headers.as_ptr();
        self.global_slots_ptr = self.global_slots.as_ptr();
        self.global_slots_len = self.global_slots.len();
        self.overflow_headers_ptr = self.heap.overflow_headers.as_ptr();
        self.jit_entries_ptr = self.jit_entries.as_ptr();
        self.jit_entries_len = self.jit_entries.len();
        self.upvalues_ptr = self.heap.upvalues.as_mut_ptr();
        self.closure_headers_ptr = self.heap.closure_headers.as_ptr();
        self.regs_ptr = self.regs.as_mut_ptr();
        self.jit_entry_flags_ptr = self.jit_entry_flags.as_ptr();
        self.jit_tier_counters_ptr = self.jit_tier_counters.as_mut_ptr();
        self.strings_ptr = self.heap.strings.as_ptr();
        self.has_sparse_arrays = (!self.heap.array_sparse_lengths.is_empty()) as u8;
        self.typed_array_headers_ptr = self.heap.typed_array_headers.as_ptr();
        self.typed_array_headers_len = self.heap.typed_array_headers.len();
        self.data_view_headers_ptr = self.heap.data_view_headers.as_ptr();
        self.data_view_headers_len = self.heap.data_view_headers.len();
        self.jit_gen_entries_ptr = self.jit_gen_raw_ptrs.as_ptr();
        self.jit_gen_entries_len = self.jit_gen_raw_ptrs.len();
        self.array_shape_id = self.heap.array_root_shape;
        self.regexp_match_shape_id = self.heap.regexp_match_shape;
        self.poll_jit_gc_request();
    }

    #[inline]
    fn compute_chunk_entry_flags(ch: &kodra_bytecode::Chunk) -> u8 {
        let mut f = 0u8;
        if ch.is_strict || ch.is_arrow {
            f |= JIT_ENTRY_FLAG_STRICT_OR_ARROW;
        } else if !ch.uses_arguments
            && !ch.skip_jit
            && !ch.code.iter().any(|ins| {
                matches!(
                    ins.op,
                    Op::LoadThis
                        | Op::LoadArguments
                        | Op::LoadSuperCtor
                        | Op::LoadSuperProto
                )
            })
        {
            f |= JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL;
        }
        if ch.is_class_ctor {
            f |= JIT_ENTRY_FLAG_CLASS_CTOR;
        }
        if ch.is_async || ch.is_generator {
            f |= JIT_ENTRY_FLAG_ASYNC_OR_GEN;
        }
        f
    }

    /// Compute the per-chunk Tier-1 -> Tier-2 promotion countdown from chunk size, profile, and TS hints.
    ///
    /// Balances warmup promotion of genuinely hot kernels/callbacks against Cranelift compile cost
    /// (which scales ~O(ops)):
    /// - TypeScript-hinted chunks: `24` (promotes rapidly during warmup for guarded unboxed Tier-2).
    /// - Short loops (`<= 40` ops): `256`; medium compute loops (`41..=96` ops): `1024`.
    /// - Short hot non-loop helpers (`<= 40` ops): `512` (`1024` if deferred), keeping short-burst
    ///   library getters/setters (e.g. `R5_jose` < 250 calls) in ~5us native Tier-1 Baseline while
    ///   promoting hot benchmarks (`06_shapes`, `13_string`, `14_tree`, `15_sort`, `02_fib`) cleanly.
    /// - Typed TS (`type_hints.is_some()`): `24` (instant Tier-2 promotion).
    /// - Small pure helpers (`<= 28` ops, no ICs/upvalues) & small loops (`<= 40` ops): `128..256`.
    /// - General library helpers (`<= 40` ops): `2048`; medium (`41..=96` ops): `6144` (loop `1024`).
    /// - Large functions (`> 96` ops): `(ops * 64).clamp(12288, 49152)` so burst workloads
    ///   (`R1..R6`) pay minimal Cranelift compile tax while running in 4-way-PIC Tier-1 Baseline,
    ///   and sustained workloads (`L3..L5`) promote hot functions cleanly to Tier-2 Cranelift.
    #[inline]
    pub(crate) fn compute_initial_tier_counter(ch: &kodra_bytecode::Chunk, profile: u8) -> i32 {
        if ch.type_hints.is_some() {
            return 24;
        }
        let ops = ch.code.len() as i32;
        let has_loop = matches!(
            profile,
            JIT_PROF_IMMEDIATE_LOOP | JIT_PROF_COMPUTE_LOOP | JIT_PROF_DEFERRED_LOOP
        );
        if has_loop {
            if ops <= 40 {
                return 256;
            }
            if ops <= 96 {
                return 1024;
            }
            return ops.saturating_mul(64).clamp(12288, 49152);
        }
        if ops <= 40 {
            if profile == JIT_PROF_HOT_HELPER {
                if ops <= 28 && ch.prop_ics.is_empty() && ch.upvalues.is_empty() {
                    return 128;
                }
                return 2048;
            }
            return 2048;
        }
        if ops <= 96 {
            return 6144;
        }
        ops.saturating_mul(64).clamp(12288, 49152)
    }

    /// Attach extracted TypeScript type hints to be applied on the next `eval_with_source` call.
    pub fn set_pending_type_hints(&mut self, hints: Option<kodra_bytecode::ProgramTypeHints>) {
        self.pending_type_hints = hints.filter(|h| !h.is_empty());
    }

    /// Return the top `top_n` hottest compiled chunks sorted by execution activity for `kodra profile`.
    pub fn profile_hot_chunks(&self, top_n: usize) -> Vec<ChunkProfileEntry> {
        let mut out: Vec<ChunkProfileEntry> = self
            .program
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, ch)| {
                let tier = self.jit_tiers.get(idx).copied().unwrap_or(JIT_TIER_NONE);
                let stored_init = self.jit_tier_counter_inits.get(idx).copied().unwrap_or(0);
                let rem = self.jit_tier_counters.get(idx).copied();
                let tier1_ticks = if stored_init > 0 {
                    match rem {
                        Some(r) if r < stored_init => stored_init.saturating_sub(r) as u32,
                        Some(r) if r > stored_init => stored_init as u32,
                        _ => 0,
                    }
                } else if tier == JIT_TIER_BASELINE {
                    match rem {
                        Some(r) if r < JIT_TIER_COUNTER_INIT => {
                            JIT_TIER_COUNTER_INIT.saturating_sub(r) as u32
                        }
                        _ => 0,
                    }
                } else {
                    0
                };
                let fb_hits: u32 = self
                    .call_feedback
                    .get(idx)
                    .map(|v| v.iter().map(|s| s.total_hits).fold(0u32, u32::saturating_add))
                    .unwrap_or(0);
                let eff_hot = ch.hot_count.saturating_add(tier1_ticks).max(fb_hits);
                if eff_hot == 0 && tier == JIT_TIER_NONE {
                    return None;
                }
                let name = ch
                    .name
                    .map(|a| self.interner.resolve(a).to_owned())
                    .unwrap_or_else(|| format!("<chunk#{idx}>"));
                let (file, line) = if ch.source_id.is_valid() && ch.span.is_valid() {
                    if let Some(sf) = self.sources.get(ch.source_id) {
                        let lc = sf.line_col_exec(ch.span.start);
                        (Some(sf.name.clone()), Some(lc.line))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                let megamorphic_ics = ch.prop_ics.iter().filter(|ic| ic.state == 255).count();
                Some(ChunkProfileEntry {
                    chunk_idx: idx,
                    name,
                    file,
                    line,
                    hot_count: eff_hot,
                    tier,
                    bytecode_len: ch.code.len(),
                    prop_ic_count: ch.prop_ics.len(),
                    megamorphic_ics,
                    has_type_hints: ch.type_hints.is_some(),
                })
            })
            .collect();
        out.sort_by(|a, b| {
            b.hot_count
                .cmp(&a.hot_count)
                .then_with(|| b.tier.cmp(&a.tier))
                .then_with(|| b.bytecode_len.cmp(&a.bytecode_len))
        });
        out.truncate(top_n);
        out
    }

    /// Record polymorphic call-target feedback at `(caller_chunk, pc)` for Tier-2 inlining.
    #[inline]
    pub fn record_call_feedback(
        &mut self,
        caller_chunk: usize,
        pc: u32,
        callee_chunk: u32,
        recv_shape: u32,
    ) {
        if caller_chunk >= self.call_feedback.len() {
            self.call_feedback.resize(self.program.chunks.len().max(caller_chunk + 1), Vec::new());
        }
        let sites = &mut self.call_feedback[caller_chunk];
        if let Some(s) = sites.iter_mut().find(|s| s.pc == pc) {
            s.record(callee_chunk, recv_shape);
        } else {
            let mut s = kodra_bytecode::CallSiteFeedback::new(pc);
            s.record(callee_chunk, recv_shape);
            sites.push(s);
        }
    }

    /// Promote a hot Tier-1 baseline chunk to Tier-2 Cranelift optimizing JIT.
    /// Installs the promoted function pointer into `self.jit_entries[chunk_idx]` in place.
    #[cold]
    #[inline(never)]
    pub fn promote_chunk_to_opt(&mut self, chunk_idx: usize) -> Option<JitFn> {
        if !self.jit_enabled || chunk_idx >= self.program.chunks.len() {
            return None;
        }
        if chunk_idx < self.jit_tiers.len()
            && matches!(self.jit_tiers[chunk_idx], JIT_TIER_OPT | JIT_TIER_REJECTED)
        {
            return self.jit_entries.get(chunk_idx).copied().flatten();
        }
        if self.should_skip_jit_for_heap_limit(chunk_idx) {
            if chunk_idx < self.jit_tier_counters.len() {
                self.jit_tier_counters[chunk_idx] = i32::MAX / 2;
            }
            return self.jit_entries.get(chunk_idx).copied().flatten();
        }
        let mut backend = self.jit.take()?;
        self.jit_stats.compile_attempts += 1;
        let t0 = Instant::now();
        let outcome = backend.compile_chunk_opt(self, chunk_idx);
        let (fast1, cmp2) = backend.take_last_fast_entries();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.jit_stats.compile_time_us += elapsed_us;
        self.jit = Some(backend);
        if chunk_idx < self.jit_tier_counters.len() {
            self.jit_tier_counters[chunk_idx] = i32::MAX / 2;
        }
        match outcome {
            JitCompileOutcome::Compiled { func, tier } => {
                self.jit_stats.recompiled_chunks += 1;
                match tier {
                    JitTier::PureI32 => self.jit_stats.pure_i32_chunks += 1,
                    JitTier::SpecLoop => self.jit_stats.spec_loop_chunks += 1,
                    JitTier::BoxedOpt => self.jit_stats.boxed_opt_chunks += 1,
                    JitTier::BoxedFast => self.jit_stats.boxed_fast_chunks += 1,
                    JitTier::Baseline => self.jit_stats.baseline_chunks += 1,
                }
                if self.trace_jit || self.trace_jit_stderr {
                    let ev = self.make_jit_trace_event(
                        chunk_idx,
                        elapsed_us,
                        JitTraceOutcome::Compiled(tier),
                    );
                    self.record_jit_trace(ev);
                }
                self.jit_entries[chunk_idx] = Some(func);
                if chunk_idx < self.jit_tiers.len() {
                    self.jit_tiers[chunk_idx] = JIT_TIER_OPT;
                }
                if chunk_idx < self.jit_entry_flags.len() {
                    self.jit_entry_flags[chunk_idx] &= !JIT_ENTRY_FLAG_IS_BASELINE;
                }
                if chunk_idx < self.jit_fn1_entries.len() && fast1.is_some() {
                    self.jit_fn1_entries[chunk_idx] = fast1;
                }
                if chunk_idx < self.jit_cmp2_entries.len() && cmp2.is_some() {
                    self.jit_cmp2_entries[chunk_idx] = cmp2;
                }
                Some(func)
            }
            JitCompileOutcome::Ineligible("defer_tier2") => {
                // Stage 1 -> Stage 2 re-arming: keep short bursts in supercharged Tier-1 Baseline,
                // then promote truly steady-state orchestrators to full Tier-2 Opt on the 2nd trigger.
                const DEFER_REARM_TICKS: i32 = 16_384;
                if chunk_idx < self.jit_tier_counters.len() {
                    self.jit_tier_counters[chunk_idx] = DEFER_REARM_TICKS;
                }
                if chunk_idx < self.jit_tier_counter_inits.len() {
                    self.jit_tier_counter_inits[chunk_idx] =
                        self.jit_tier_counter_inits[chunk_idx].saturating_add(DEFER_REARM_TICKS);
                }
                self.jit_entries.get(chunk_idx).copied().flatten()
            }
            JitCompileOutcome::Ineligible(_) | JitCompileOutcome::Failed(_) => {
                // Keep running the Tier-1 baseline function without repeatedly attempting promotion.
                if chunk_idx < self.jit_tiers.len() && self.jit_tiers[chunk_idx] == JIT_TIER_NONE {
                    self.jit_tiers[chunk_idx] = JIT_TIER_REJECTED;
                }
                self.jit_entries.get(chunk_idx).copied().flatten()
            }
        }
    }

    /// O(1) GC-safe conversion of an arena string ID to an interned `Atom` (zero allocation on hit).
    #[inline(always)]
    pub(crate) fn str_id_to_atom(&mut self, sid: u32) -> Atom {
        let idx = sid as usize;
        if idx < self.str_atom_cache.len() {
            let cached = self.str_atom_cache[idx];
            if cached.0 != u32::MAX {
                return cached;
            }
        }
        self.str_id_to_atom_slow(sid)
    }

    /// O(1) GC-safe read-only lookup of an arena string ID's `Atom` (checks `str_atom_cache` first).
    #[inline(always)]
    pub(crate) fn lookup_str_atom_cached(&self, sid: u32) -> Option<Atom> {
        let idx = sid as usize;
        if idx < self.str_atom_cache.len() {
            let cached = self.str_atom_cache[idx];
            if cached.0 != u32::MAX {
                return Some(cached);
            }
        }
        self.interner.lookup(self.heap.str_ref(sid))
    }

    /// O(1) conversion of a `u32` index to an `Atom` (uses pre-interned `small_ints` for `0..64`).
    #[inline(always)]
    pub(crate) fn u32_key_atom(&mut self, n: u32) -> Atom {
        if (n as usize) < self.cached_atoms.small_ints.len() {
            return self.cached_atoms.small_ints[n as usize];
        }
        let mut buf = [0u8; 16];
        let s = format_u32_stack(n, &mut buf);
        self.interner.intern(s)
    }

    #[cold]
    fn str_id_to_atom_slow(&mut self, sid: u32) -> Atom {
        let s = self.heap.str_ref(sid);
        let atom = self.interner.intern(s);
        let idx = sid as usize;
        if idx >= self.str_atom_cache.len() {
            self.str_atom_cache.resize(idx + 1, Atom(u32::MAX));
        }
        self.str_atom_cache[idx] = atom;
        atom
    }

    /// O(1) GC-safe conversion of an `Atom` to a JS String `Value` (zero allocation on hit).
    #[inline(always)]
    pub(crate) fn atom_to_str_val(&mut self, atom: Atom) -> Value {
        let idx = atom.0 as usize;
        if idx < self.atom_str_cache.len() {
            let sid = self.atom_str_cache[idx];
            if sid != u32::MAX {
                return Value::from_str_id(sid);
            }
        }
        self.atom_to_str_val_slow(atom)
    }

    #[cold]
    fn atom_to_str_val_slow(&mut self, atom: Atom) -> Value {
        let s = self.interner.resolve(atom);
        let sid = self.heap.alloc_str(s);
        let idx = atom.0 as usize;
        if idx >= self.atom_str_cache.len() {
            self.atom_str_cache.resize(idx + 1, u32::MAX);
        }
        self.atom_str_cache[idx] = sid;
        let sidx = sid as usize;
        if sidx >= self.str_atom_cache.len() {
            self.str_atom_cache.resize(sidx + 1, Atom(u32::MAX));
        }
        self.str_atom_cache[sidx] = atom;
        Value::from_str_id(sid)
    }

    #[inline(always)]
    pub fn bump_proto_epoch(&mut self) {
        let next = self.proto_epoch.wrapping_add(1);
        self.proto_epoch = if next == 0 { 1 } else { next };
        self.ic_valid_epoch = self.ic_valid_epoch.wrapping_add(1);
        if self.orig_array_iter.is_some() {
            self.refresh_array_iter_clean_epoch();
        }
    }

    #[inline(always)]
    pub fn note_proto_mutation(&mut self, oid: u32) {
        if self.heap.accessors.len() != self.heap.accessors_tracked_len {
            self.heap.sync_accessor_tracking();
        }
        if self.heap.is_proto(oid) {
            self.bump_proto_epoch();
        }
    }

    /// Re-verify whether `Array.prototype[Symbol.iterator]` and `%ArrayIteratorPrototype%.next`
    /// remain unmodified and sync `array_iter_clean_epoch = proto_epoch` when clean.
    pub fn refresh_array_iter_clean_epoch(&mut self) -> bool {
        let clean = self.check_array_iter_unmodified();
        if clean {
            self.array_iter_clean_epoch = self.proto_epoch;
        } else {
            self.array_iter_clean_epoch = 0;
        }
        clean
    }

    fn check_array_iter_unmodified(&self) -> bool {
        let Some(sym_atom) = self.sym_iter_atom else {
            return false;
        };
        let Some(orig_arr_it) = self.orig_array_iter else {
            return false;
        };
        let ap = self.heap.array_proto;
        if ap == INVALID_OBJ
            || !self.heap.is_proto(ap)
            || self.heap.accessors.contains_key(&(ap, sym_atom))
            || self.heap.get_own_prop(ap, sym_atom) != Some(orig_arr_it)
        {
            return false;
        }
        let ip = self.heap.iterator_proto;
        let aip = self.arr_iter_proto;
        let op = self.heap.object_proto;
        if ip == INVALID_OBJ || aip == INVALID_OBJ || op == INVALID_OBJ {
            return false;
        }
        if !self.heap.is_proto(ip)
            || !self.heap.is_proto(aip)
            || !self.heap.is_proto(op)
            || self.heap.get_proto(aip) != ip
            || self.heap.get_proto(ip) != op
            || self.heap.get_proto(op) != INVALID_OBJ
        {
            return false;
        }
        if self.heap.accessors.contains_key(&(ip, atoms::NEXT))
            || self.heap.get_own_prop(ip, atoms::NEXT) != self.orig_iter_next
        {
            return false;
        }
        if self.heap.accessors.contains_key(&(aip, atoms::NEXT))
            || self.heap.get_own_prop(aip, atoms::NEXT) != self.orig_arr_iter_next
        {
            return false;
        }
        if let Some(ret_atom) = Some(self.cached_atoms.ret) {
            for proto in [aip, ip, op] {
                if self.heap.get_own_prop(proto, ret_atom).is_some()
                    || self.heap.accessors.contains_key(&(proto, ret_atom))
                {
                    return false;
                }
            }
        }
        true
    }

    /// Verify that `oid`'s entire prototype chain is clean and lacks `atom` (no Proxy, no
    /// ModuleNamespace, no accessor, no own/inherited slot), marking every prototype object
    /// in the chain with `FLAG_IS_PROTO` so any future mutation bumps `proto_epoch`.
    pub fn proto_chain_is_clean_missing(&mut self, oid: u32, atom: Atom) -> bool {
        let obj = self.heap.objects[oid as usize];
        if (obj.kind as u8) >= (ObjKind::Proxy as u8) {
            return false;
        }
        if matches!(
            atom,
            atoms::LENGTH | atoms::NAME | atoms::SIZE | atoms::LAST_INDEX
        ) {
            return false;
        }
        let resolved = self.interner.resolve(atom);
        if resolved.starts_with("__kodra_priv_") {
            return false;
        }
        if matches!(obj.kind, ObjKind::Array | ObjKind::TypedArray)
            && parse_canonical_array_index(resolved).is_some()
        {
            return false;
        }
        let check_all_acc = self.heap.accessors.len() != self.heap.accessors_tracked_len;
        let bloom_hit = !self.heap.accessors.is_empty()
            && (check_all_acc
                || (self.heap.accessor_atoms_bloom & (1u64 << (atom.0 & 63))) != 0);
        let mut cur = oid;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let co = self.heap.objects[cur as usize];
            if matches!(co.kind, ObjKind::Proxy | ObjKind::ModuleNamespace)
                || (cur != oid && co.kind == ObjKind::TypedArray)
            {
                return false;
            }
            if cur != oid {
                self.heap.mark_as_proto(cur);
            }
            let sh = self.heap.shapes.get(co.shape);
            if bloom_hit
                && (check_all_acc || sh.has_own_accessor)
                && self.heap.accessors.contains_key(&(cur, atom))
            {
                return false;
            }
            if sh.lookup(atom).is_some() {
                return false;
            }
            cur = sh.proto;
            depth += 1;
        }
        cur == INVALID_OBJ
    }

    /// Record a verified negative lookup ("property absent -> `Value::UNDEFINED`") into the
    /// VM-wide `PropStubCache` (`proto_oid = PROP_STUB_MISSING`).
    #[inline]
    pub fn record_prop_stub_missing(&mut self, obj_kind: ObjKind, shape_id: u32, atom: Atom) {
        if (obj_kind as u8) >= (ObjKind::Proxy as u8) || obj_kind == ObjKind::TypedArray {
            return;
        }
        if self.heap.shapes.get(shape_id).has_own_accessor {
            return;
        }
        if matches!(
            atom,
            atoms::LENGTH | atoms::NAME | atoms::SIZE | atoms::LAST_INDEX
        ) {
            return;
        }
        let resolved = self.interner.resolve(atom);
        if resolved.starts_with("__kodra_priv_") {
            return;
        }
        if obj_kind == ObjKind::Array && parse_canonical_array_index(resolved).is_some() {
            return;
        }
        if self.prop_stub_epoch != self.proto_epoch {
            for e in self.prop_stub_cache.iter_mut() {
                if e.proto_oid != INVALID_OBJ {
                    *e = PropStubEntry::EMPTY;
                }
            }
            self.prop_stub_epoch = self.proto_epoch;
        }
        let idx = prop_stub_index(shape_id, atom.0);
        self.prop_stub_cache[idx] = PropStubEntry {
            shape_id,
            atom_id: atom.0,
            enc: 0,
            proto_oid: PROP_STUB_MISSING,
        };
    }

    /// Ensure `shape_id` is cached in `heap.shape_own_keys_cache` (returns `true` iff clean:
    /// `!has_own_accessor`, zero internal/symbol keys, zero canonical array index keys, and fits
    /// within the 4096-entry cache cap). Includes non-enumerable own string keys for `Reflect.ownKeys`
    /// and `own_property_keys_ordered`; enumerable-only callers check `!sh.has_non_enumerable()` or
    /// call [`Self::ensure_shape_enum_keys_cache`].
    #[inline]
    pub(crate) fn ensure_shape_own_keys_cache(&mut self, shape_id: crate::shape::ShapeId) -> bool {
        if self.heap.shape_own_keys_cache.contains_key(&shape_id) {
            return true;
        }
        self.populate_shape_own_keys_cache_cold(shape_id)
    }

    #[cold]
    #[inline(never)]
    fn populate_shape_own_keys_cache_cold(&mut self, shape_id: crate::shape::ShapeId) -> bool {
        if self.heap.shape_own_keys_cache.len() >= 4096 {
            return false;
        }
        let sh = self.heap.shapes.get(shape_id);
        if sh.has_own_accessor {
            return false;
        }
        for &atom in &sh.prop_order {
            let s = self.interner.resolve(atom);
            if s.starts_with('\x01') || parse_canonical_array_index(s).is_some() {
                return false;
            }
        }
        let atoms_vec = sh.prop_order.clone();
        let mut sids = Vec::with_capacity(atoms_vec.len());
        for &atom in &atoms_vec {
            let v = self.atom_to_str_val(atom);
            sids.push(v.as_str_id().unwrap());
        }
        self.heap
            .shape_own_keys_cache
            .insert(shape_id, (atoms_vec, sids));
        true
    }

    /// Ensure `shape_id` (typically with `sh.has_non_enumerable() == true`, e.g. Zod `_zod` shapes)
    /// is cached in `heap.shape_enum_keys_cache` (and `heap.shape_keys_cache`) with filtered
    /// enumerable `(atoms, sids, physical_slots)`. Returns `true` iff clean (`!has_own_accessor`,
    /// zero internal/symbol keys, zero canonical array index keys, within 4096 cap).
    #[inline]
    pub(crate) fn ensure_shape_enum_keys_cache(&mut self, shape_id: crate::shape::ShapeId) -> bool {
        if self.heap.shape_enum_keys_cache.contains_key(&shape_id) {
            return true;
        }
        self.populate_shape_enum_keys_cache_cold(shape_id)
    }

    #[cold]
    #[inline(never)]
    fn populate_shape_enum_keys_cache_cold(&mut self, shape_id: crate::shape::ShapeId) -> bool {
        if self.heap.shape_enum_keys_cache.len() >= 4096 {
            return false;
        }
        let sh = self.heap.shapes.get(shape_id);
        if sh.has_own_accessor {
            return false;
        }
        for &atom in &sh.prop_order {
            let s = self.interner.resolve(atom);
            if s.starts_with('\x01') || parse_canonical_array_index(s).is_some() {
                return false;
            }
        }
        let has_non_enum = sh.has_non_enumerable();
        let mut atoms_vec = Vec::with_capacity(sh.prop_order.len());
        let mut slots_vec = Vec::with_capacity(sh.prop_order.len());
        if !has_non_enum {
            atoms_vec.extend_from_slice(&sh.prop_order);
            for i in 0..sh.prop_order.len() {
                slots_vec.push(i as u16);
            }
        } else {
            for (slot_idx, &atom) in sh.prop_order.iter().enumerate() {
                if sh.is_enumerable(slot_idx as u16) {
                    atoms_vec.push(atom);
                    slots_vec.push(slot_idx as u16);
                }
            }
        }
        let mut sids = Vec::with_capacity(atoms_vec.len());
        for &atom in &atoms_vec {
            let v = self.atom_to_str_val(atom);
            sids.push(v.as_str_id().unwrap());
        }
        if self.heap.shape_keys_cache.len() < 4096
            && !self.heap.shape_keys_cache.contains_key(&shape_id)
        {
            self.heap.shape_keys_cache.insert(shape_id, sids.clone());
        }
        self.heap.shape_enum_keys_cache.insert(
            shape_id,
            crate::heap::ShapeEnumKeys {
                atoms: atoms_vec,
                sids,
                slots: slots_vec,
                clean_spread_shape: 0,
            },
        );
        true
    }

    /// Return (or build & cache) the clean default-attribute `Object.prototype` target `ShapeId`
    /// for spreading/assigning enumerable properties of `shape_id` onto an empty `{}` object.
    #[inline]
    pub(crate) fn get_or_build_enum_spread_shape(
        &mut self,
        shape_id: crate::shape::ShapeId,
    ) -> Option<crate::shape::ShapeId> {
        if !self.ensure_shape_enum_keys_cache(shape_id) {
            return None;
        }
        let cached = self.heap.shape_enum_keys_cache[&shape_id].clean_spread_shape;
        if cached != 0 {
            return Some(cached);
        }
        let atoms = self.heap.shape_enum_keys_cache[&shape_id].atoms.clone();
        let target_shape = self
            .heap
            .shapes
            .shape_for_keys(self.heap.object_proto, &atoms);
        if let Some(entry) = self.heap.shape_enum_keys_cache.get_mut(&shape_id) {
            entry.clean_spread_shape = target_shape;
        }
        Some(target_shape)
    }

    /// Walk EVERY intermediate prototype from `self.heap.get_proto(oid)` up to and including
    /// `owner`, marking each node with `FLAG_IS_PROTO`. Returns `false` (abort caching) if any
    /// intermediate node is `Proxy`/`ModuleNamespace` or `owner` cannot be reached within 64 hops.
    #[inline]
    fn mark_proto_chain_to_owner(&mut self, oid: u32, owner: u32) -> bool {
        let mut cur = self.heap.get_proto(oid);
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let ck = self.heap.objects[cur as usize].kind;
            if matches!(ck, ObjKind::Proxy | ObjKind::ModuleNamespace) {
                return false;
            }
            self.heap.mark_as_proto(cur);
            if cur == owner {
                return true;
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        false
    }

    /// Record a clean data property lookup into the VM-wide `PropStubCache`.
    #[inline]
    pub fn record_prop_stub(
        &mut self,
        obj_kind: ObjKind,
        shape_id: u32,
        atom: Atom,
        slot: u16,
        owner: u32,
        oid: u32,
    ) {
        if matches!(obj_kind, ObjKind::Proxy | ObjKind::ModuleNamespace) {
            return;
        }
        if self.heap.shapes.get(shape_id).has_own_accessor {
            return;
        }
        let is_proto = owner != oid;
        if matches!(atom, atoms::LENGTH | atoms::NAME | atoms::SIZE)
            && (is_proto || obj_kind != ObjKind::Plain)
        {
            return;
        }
        if is_proto {
            if !self.mark_proto_chain_to_owner(oid, owner) {
                return;
            }
            if (owner as usize)
                >= self
                    .checkpoint_obj_wm
                    .load(std::sync::atomic::Ordering::Relaxed)
            {
                self.prop_stub_has_post_ckpt_proto = true;
            }
            if self.prop_stub_epoch != self.proto_epoch {
                for e in self.prop_stub_cache.iter_mut() {
                    if e.proto_oid != INVALID_OBJ {
                        *e = PropStubEntry::EMPTY;
                    }
                }
                self.prop_stub_epoch = self.proto_epoch;
            }
        }
        let idx = prop_stub_index(shape_id, atom.0);
        self.prop_stub_cache[idx] = PropStubEntry {
            shape_id,
            atom_id: atom.0,
            enc: slot as u32,
            proto_oid: if is_proto { owner } else { INVALID_OBJ },
        };
    }

    /// O(1) epoch-cached check that `Object.prototype` has null proto and defines NONE of the
    /// 13 standard Proxy traps (own data property or accessor).
    #[inline(always)]
    pub(crate) fn object_proto_lacks_proxy_traps(&mut self) -> bool {
        if self.proto_epoch == self.clean_proxy_proto_epoch {
            return true;
        }
        self.check_object_proto_proxy_traps_cold()
    }

    #[cold]
    fn check_object_proto_proxy_traps_cold(&mut self) -> bool {
        let op = self.heap.object_proto;
        if op == INVALID_OBJ {
            return false;
        }
        let op_sh = self.heap.shapes.get(self.heap.objects[op as usize].shape);
        if op_sh.proto != INVALID_OBJ {
            return false;
        }
        for &a in &self.proxy_trap_atoms {
            if op_sh.lookup(a).is_some() || self.heap.accessors.contains_key(&(op, a)) {
                return false;
            }
        }
        self.clean_proxy_proto_epoch = self.proto_epoch;
        true
    }

    /// O(1) GC-safe cached lookup for immutable chunk constants (`Float`, `BigInt`, `Str`, `Func`).
    /// `Constant::RegExp` is never cached (must allocate a fresh instance on every evaluation).
    #[inline(always)]
    fn load_const_val(&mut self, chunk_idx: usize, ci: usize) -> Value {
        if let Some(chunk_cache) = self.const_cache.get(chunk_idx) {
            if let Some(&v) = chunk_cache.get(ci) {
                if v != Value::EMPTY {
                    return v;
                }
            }
        }
        self.load_const_val_slow(chunk_idx, ci)
    }

    #[cold]
    fn load_const_val_slow(&mut self, chunk_idx: usize, ci: usize) -> Value {
        let (val, cacheable) = match &self.program.chunks[chunk_idx].consts[ci] {
            Constant::Float(f) => (Value::from_f64(*f), true),
            Constant::BigInt(dec) => {
                let v = match dec.as_ref() {
                    "0" => Value::from_bigint_id(self.heap.bigint_zero_id),
                    "1" => Value::from_bigint_id(self.heap.bigint_one_id),
                    s => {
                        let bi = crate::bigint::BigIntVal::from_decimal_str(s).unwrap_or_default();
                        Value::from_bigint_id(self.heap.alloc_bigint(bi))
                    }
                };
                (v, true)
            }
            Constant::Str(s) => (Value::from_str_id(self.heap.alloc_str(s)), true),
            Constant::RegExp(pat, flags) => {
                let p = pat.clone();
                let f = flags.clone();
                (Value::from_obj_id(self.heap.alloc_regexp(p, f)), false)
            }
            Constant::Func(fidx) => (Value::from_int(*fidx as i32), true),
        };
        if cacheable {
            if chunk_idx >= self.const_cache.len() {
                self.const_cache.resize(self.program.chunks.len(), Vec::new());
            }
            let slot_vec = &mut self.const_cache[chunk_idx];
            if ci >= slot_vec.len() {
                slot_vec.resize(self.program.chunks[chunk_idx].consts.len(), Value::EMPTY);
            }
            slot_vec[ci] = val;
            if val.is_bigint()
                || val.as_str_id().is_some_and(|sid| {
                    (sid as usize)
                        >= self
                            .heap
                            .checkpoint_strings_len
                            .load(std::sync::atomic::Ordering::Relaxed)
                })
            {
                self.const_cache_post_ckpt_dirty = true;
            }
        }
        val
    }

    #[inline]
    pub fn next_random(&mut self) -> f64 {
        if let Some(rng) = self.sandbox.rng.as_mut() {
            return rng.next_f64();
        }
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Fill `dst` with random bytes (routes through `HostRng` when installed, or deterministic
    /// seeded PRNG when `sandbox.config.rng_seed` is configured, else OS/fallback entropy).
    pub fn fill_random_bytes(&mut self, dst: &mut [u8]) {
        if let Some(rng) = self.sandbox.rng.as_mut() {
            rng.fill_bytes(dst);
            return;
        }
        let mut i = 0usize;
        while i < dst.len() {
            let mut x = self.rng_state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.rng_state = x;
            let word = x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
            let take = (dst.len() - i).min(8);
            dst[i..i + take].copy_from_slice(&word[..take]);
            i += take;
        }
    }

    /// Current wall clock milliseconds for `Date.now()` / `new Date()` (respects `HostClock` & `fixed_now_ms`).
    #[inline]
    pub fn current_now_ms(&self) -> f64 {
        if let Some(clock) = self.sandbox.clock.as_deref() {
            return clock.now_ms();
        }
        if let Some(fixed) = self.sandbox.config.fixed_now_ms {
            return fixed;
        }
        crate::sandbox::SandboxState::system_now_ms()
    }

    /// Monotonic milliseconds for `performance.now()` (respects `HostClock` & `fixed_now_ms`).
    #[inline]
    pub fn performance_now_ms(&self) -> f64 {
        if let Some(clock) = self.sandbox.clock.as_deref() {
            return clock.performance_now_ms();
        }
        if self.sandbox.config.fixed_now_ms.is_some() {
            return (self.sandbox.elapsed_cpu_ns() as f64) / 1_000_000.0;
        }
        self.start_instant.elapsed().as_secs_f64() * 1000.0
    }

    /// Thread-safe handle allowing an external thread to interrupt/timeout this VM.
    pub fn interrupt_handle(&self) -> crate::sandbox::InterruptHandle {
        self.sandbox.interrupt.clone()
    }

    /// Apply a declarative [`crate::sandbox::SandboxConfig`] to this VM.
    pub fn configure_sandbox(&mut self, cfg: crate::sandbox::SandboxConfig) {
        self.capture_output = cfg.capture_console;
        if cfg.capture_console {
            self.separate_stderr = true;
            self.record_output_events = true;
        }
        self.max_output_bytes = cfg.max_output_bytes;
        self.heap.max_heap_bytes = cfg.max_heap_bytes.unwrap_or(0);
        self.heap.max_string_bytes = cfg.max_string_bytes.unwrap_or(0);
        self.heap.max_regexp_steps = cfg.max_regexp_steps.unwrap_or(0);
        self.heap.max_bigint_bits = cfg.max_bigint_bits.unwrap_or(0);
        self.heap.oom_triggered = false;
        self.effective_max_call_depth = cfg.max_call_depth.unwrap_or(MAX_CALL_DEPTH).max(1);
        if let Some(seed) = cfg.rng_seed {
            self.rng_state = if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            };
        }
        self.fuel_remaining = cfg.max_fuel.unwrap_or(u64::MAX);
        self.sandbox.fuel_limit = cfg.max_fuel.unwrap_or(0);
        crate::regexp::set_active_regexp_step_limit(self.heap.max_regexp_steps);
        self.sandbox.config = cfg;
        self.sandbox.reset_invocation();
    }

    /// Reset per-invocation sandbox state (termination, CPU timer, fuel, OOM flag, queued
    /// microtasks, and optionally captured console buffers) so a pooled VM isolate can be
    /// cleanly reused across requests.
    pub fn reset_sandbox_invocation(&mut self, clear_output: bool) {
        self.heap.oom_triggered = false;
        self.pending_exception_bits = 0;
        self.microtasks.clear();
        self.fuel_remaining = self.sandbox.config.max_fuel.unwrap_or(u64::MAX);
        self.sandbox.fuel_limit = self.sandbox.config.max_fuel.unwrap_or(0);
        self.effective_max_call_depth = self
            .sandbox
            .config
            .max_call_depth
            .unwrap_or(MAX_CALL_DEPTH)
            .max(1);
        if let Some(seed) = self.sandbox.config.rng_seed {
            self.rng_state = if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            };
        }
        self.sandbox.reset_invocation();
        if clear_output {
            self.output_lines.clear();
            self.stderr_lines.clear();
            self.output_events.clear();
            self.output_bytes_recorded = 0;
            self.output_truncated = false;
        }
    }

    /// Reset this VM's sandbox accounting and captured console output for clean reuse between
    /// serverless isolate invocations.
    pub fn reset_for_reuse(&mut self) {
        self.reset_sandbox_invocation(true);
    }

    pub fn set_host_clock(&mut self, clock: Box<dyn crate::sandbox::HostClock>) {
        self.sandbox.clock = Some(clock);
    }

    pub fn set_host_rng(&mut self, rng: Box<dyn crate::sandbox::HostRng>) {
        self.sandbox.rng = Some(rng);
    }

    pub fn set_host_fetch(&mut self, fetch: Box<dyn crate::sandbox::HostFetch>) {
        self.sandbox.fetch = Some(fetch);
    }

    pub fn pause_cpu_timer(&mut self) {
        self.sandbox.pause_cpu_timer();
    }

    pub fn resume_cpu_timer(&mut self) {
        self.sandbox.resume_cpu_timer();
    }

    pub fn termination_reason(&self) -> Option<&crate::sandbox::TerminationReason> {
        self.sandbox.termination.as_ref()
    }

    #[inline]
    pub fn fuel_remaining(&self) -> u64 {
        self.fuel_remaining
    }

    #[inline]
    pub fn fuel_consumed(&self) -> u64 {
        if self.sandbox.config.max_fuel.is_some() {
            self.sandbox.fuel_limit.saturating_sub(self.fuel_remaining)
        } else {
            0
        }
    }

    #[inline]
    pub fn elapsed_cpu_ms(&self) -> u64 {
        self.sandbox.elapsed_cpu_ms()
    }

    /// Zero-indirection relaxed load of the sandbox interrupt/budget word (`0` when unrestricted).
    #[inline(always)]
    pub(crate) fn interrupt_word_fast(&self) -> u32 {
        unsafe { (*self.interrupt_word_ptr).load(std::sync::atomic::Ordering::Relaxed) }
    }

    /// Returns `true` when execution has been forcibly terminated by any sandbox limit or interrupt.
    #[inline(always)]
    pub fn is_sandbox_terminated(&self) -> bool {
        self.sandbox.termination.is_some()
            || (self.interrupt_word_fast() & crate::sandbox::INTERRUPT_TERMINATE_MASK) != 0
    }

    /// Materialize the Error `Value` representing the active sandbox termination (recording the
    /// reason from `interrupt_word` if an external thread set it before the VM noticed).
    #[cold]
    #[inline(never)]
    fn termination_error_value(&mut self) -> Value {
        let reason = if let Some(existing) = self.sandbox.termination.clone() {
            existing
        } else {
            let word = self.sandbox.interrupt.load();
            if (word & crate::sandbox::INTERRUPT_OOM) != 0 {
                crate::sandbox::TerminationReason::OutOfMemory {
                    used_bytes: self.heap.allocated_bytes,
                    limit_bytes: self.heap.max_heap_bytes,
                }
            } else if (word & crate::sandbox::INTERRUPT_TIMEOUT) != 0 {
                crate::sandbox::TerminationReason::Timeout {
                    elapsed_ms: self.sandbox.elapsed_cpu_ms(),
                    limit_ms: self.sandbox.config.timeout_ms.unwrap_or(0),
                }
            } else if (word & crate::sandbox::INTERRUPT_FUEL) != 0 {
                crate::sandbox::TerminationReason::FuelExhausted {
                    limit: self.sandbox.fuel_limit,
                }
            } else {
                crate::sandbox::TerminationReason::Interrupted
            }
        };
        self.trigger_termination(reason)
    }

    /// Record an uncatchable sandbox termination and return a thrown Error `Value`.
    #[cold]
    #[inline(never)]
    pub fn trigger_termination(&mut self, reason: crate::sandbox::TerminationReason) -> Value {
        let code = reason.code();
        let msg = reason.message();
        match &reason {
            crate::sandbox::TerminationReason::Timeout { .. } => {
                self.sandbox.interrupt.trigger_timeout();
            }
            crate::sandbox::TerminationReason::FuelExhausted { .. } => {
                self.sandbox.interrupt.trigger_fuel();
            }
            crate::sandbox::TerminationReason::OutOfMemory { .. } => {
                self.sandbox.interrupt.trigger_oom();
            }
            crate::sandbox::TerminationReason::Interrupted => {
                self.sandbox.interrupt.interrupt();
            }
            crate::sandbox::TerminationReason::RegExpStepLimit { .. }
            | crate::sandbox::TerminationReason::BigIntBitLimit { .. } => {}
        }
        if self.sandbox.termination.is_none() {
            self.sandbox.termination = Some(reason);
        }
        self.alloc_rich_error("RangeError", msg, Some(code), None, None, None)
    }

    /// Attempt 1 rescue GC when `heap.oom_triggered` is active (strictly respecting
    /// `can_collect_garbage()` -> `jit_depth == 0 && native_depth == 0`) before raising OOM.
    #[cold]
    #[inline(never)]
    fn check_oom_with_rescue(&mut self) -> Result<(), Value> {
        if !self.heap.oom_triggered {
            return Ok(());
        }
        if self.can_collect_garbage() {
            self.maybe_collect_garbage_safe();
            if self.heap.max_heap_bytes == 0
                || self.heap.allocated_bytes <= self.heap.max_heap_bytes
            {
                self.heap.oom_triggered = false;
            }
        }
        if self.heap.oom_triggered {
            return Err(self.trigger_termination(
                crate::sandbox::TerminationReason::OutOfMemory {
                    used_bytes: self.heap.allocated_bytes,
                    limit_bytes: self.heap.max_heap_bytes,
                },
            ));
        }
        Ok(())
    }

    /// Slow-path interrupt / fuel / CPU deadline / OOM check (called when `interrupt_word != 0`).
    #[cold]
    #[inline(never)]
    pub fn check_interrupt_or_budget(&mut self, ticks: u64) -> Result<(), Value> {
        let word = self.sandbox.interrupt.load();
        if (word & crate::sandbox::INTERRUPT_TERMINATE_MASK) != 0
            || self.sandbox.termination.is_some()
        {
            return Err(self.termination_error_value());
        }
        if self.sandbox.config.max_fuel.is_some() && ticks > 0 {
            if self.fuel_remaining <= ticks {
                self.fuel_remaining = 0;
                return Err(self.trigger_termination(
                    crate::sandbox::TerminationReason::FuelExhausted {
                        limit: self.sandbox.fuel_limit,
                    },
                ));
            }
            self.fuel_remaining -= ticks;
        }
        if let Some(limit_ms) = self.sandbox.config.timeout_ms {
            let elapsed = self.sandbox.elapsed_cpu_ms();
            if elapsed >= limit_ms {
                return Err(self.trigger_termination(
                    crate::sandbox::TerminationReason::Timeout {
                        elapsed_ms: elapsed,
                        limit_ms,
                    },
                ));
            }
        }
        if self.heap.max_heap_bytes != 0 {
            self.heap.sync_dynamic_collection_bytes();
        }
        if self.heap.oom_triggered {
            self.check_oom_with_rescue()?;
        }
        Ok(())
    }

    /// Strided cold-path poll for interpreter / generator backedges and call entries.
    /// Reacts immediately to external interrupts, OOM, and exact fuel ticks, while amortizing
    /// `Instant::now()` CPU-clock reads across 64 backedges/calls.
    #[cold]
    #[inline(never)]
    fn poll_budget_tick_cold(&mut self) -> Result<(), Value> {
        let word = self.interrupt_word_fast();
        if (word & crate::sandbox::INTERRUPT_TERMINATE_MASK) != 0
            || self.sandbox.termination.is_some()
        {
            return Err(self.termination_error_value());
        }
        if self.sandbox.config.max_fuel.is_some() {
            if self.fuel_remaining <= 1 {
                self.fuel_remaining = 0;
                return Err(self.trigger_termination(
                    crate::sandbox::TerminationReason::FuelExhausted {
                        limit: self.sandbox.fuel_limit,
                    },
                ));
            }
            self.fuel_remaining -= 1;
        }
        let s = self.sandbox.budget_check_stride.wrapping_add(1);
        self.sandbox.budget_check_stride = s;
        if self.heap.max_heap_bytes != 0 && (s & 31) == 0 {
            self.heap.sync_dynamic_collection_bytes();
        }
        if self.heap.oom_triggered {
            self.check_oom_with_rescue()?;
        }
        if let Some(limit_ms) = self.sandbox.config.timeout_ms {
            if (s & 63) == 0 {
                let elapsed = self.sandbox.elapsed_cpu_ms();
                if elapsed >= limit_ms {
                    return Err(self.trigger_termination(
                        crate::sandbox::TerminationReason::Timeout {
                            elapsed_ms: elapsed,
                            limit_ms,
                        },
                    ));
                }
            }
        }
        Ok(())
    }

    /// Cold-path interrupt / budget poll invoked by Cranelift JIT helpers (`jit_check_interrupt`).
    /// For `ticks >= 64` (strided counted loops), checks timeout immediately; for `ticks == 1`
    /// (general loops), amortizes `Instant::now()` across 64 ticks while keeping fuel & interrupts exact.
    #[cold]
    #[inline(never)]
    pub(crate) fn poll_jit_interrupt_ticks(&mut self, ticks: u64) -> Result<(), Value> {
        if ticks == 1 {
            return self.poll_budget_tick_cold();
        }
        self.check_interrupt_or_budget(ticks)
    }

    /// Fast inline guard after any `ObjKind::NativeFn` call (zero overhead when unrestricted).
    #[inline(always)]
    fn post_native_sandbox_check(&mut self, res: Result<Value, Value>) -> Result<Value, Value> {
        if self.interrupt_word_fast() != 0
            || self.sandbox.termination.is_some()
            || self.heap.max_regexp_steps != 0
            || self.heap.max_heap_bytes != 0
        {
            return self.post_native_sandbox_check_cold(res);
        }
        res
    }

    #[cold]
    #[inline(never)]
    fn post_native_sandbox_check_cold(
        &mut self,
        res: Result<Value, Value>,
    ) -> Result<Value, Value> {
        if self.heap.max_regexp_steps != 0 {
            if let Err(err) = crate::regexp::check_regexp_step_limit(self) {
                return Err(err);
            }
        }
        if self.heap.max_heap_bytes != 0 {
            if let Some((used_bytes, limit_bytes)) = crate::json::take_json_oom_exceeded() {
                return Err(self.trigger_termination(
                    crate::sandbox::TerminationReason::OutOfMemory {
                        used_bytes,
                        limit_bytes,
                    },
                ));
            }
            self.heap.sync_dynamic_collection_bytes();
        }
        if self.is_sandbox_terminated() {
            return Err(self.termination_error_value());
        }
        if self.heap.max_heap_bytes != 0 && self.heap.oom_triggered {
            let root_val = match res {
                Ok(v) | Err(v) => v,
            };
            self.temp_roots.push(root_val);
            let rescue = self.check_oom_with_rescue();
            self.temp_roots.pop();
            if let Err(oom_err) = rescue {
                return Err(oom_err);
            }
        }
        res
    }

    /// When a hard heap limit is active (`max_heap_bytes != 0`), allow full Baseline, Tier-2,
    /// OSR, and Async JIT execution while heap usage is comfortably below half the limit.
    /// Loop-backedge GC safepoints (`JIT_GC_SAFEPOINT_BITS` / `GEN_STATUS_BAILOUT`) armed by
    /// `poll_jit_gc_request()` exit cleanly at `jit_depth == 0` so rescue GC collects transient
    /// garbage without false OOMs. Only when heap usage exceeds 50% of `max_heap_bytes` (or
    /// `oom_triggered` is set) do we stay in the interpreter for immediate allocation-site GC.
    #[inline(always)]
    fn should_skip_jit_for_heap_limit(&self, _chunk_idx: usize) -> bool {
        self.heap.max_heap_bytes != 0
            && (self.heap.oom_triggered
                || self.heap.allocated_bytes.saturating_mul(2) >= self.heap.max_heap_bytes)
    }

    /// Parse, compile, and execute a JavaScript source string (registered as `<eval>`).
    pub fn eval(&mut self, src: &str) -> Result<Value, RuntimeError> {
        self.eval_with_source(EvalSource {
            filename: "<eval>",
            executable: src,
            original: None,
            kind: SourceKind::Eval,
            offset_map: None,
        })
    }

    /// Parse, compile, and execute a named script (supporting original `.ts` source & optional `OffsetMap`).
    pub fn eval_with_source(&mut self, src: EvalSource<'_>) -> Result<Value, RuntimeError> {
        let pending_hints = self.pending_type_hints.take();
        let orig_str = src.original.unwrap_or(src.executable);
        let source_id = self.sources.register(
            src.filename.to_owned(),
            orig_str.to_owned(),
            src.kind,
            src.offset_map,
        );
        let ast = match kodra_parser::parse(src.executable, &mut self.interner) {
            Ok(ast) => ast,
            Err(e) => {
                let primary = if e.span.is_valid() {
                    Some(SourceSpan::new(source_id, e.span))
                } else {
                    None
                };
                let mut secondary = Vec::new();
                if let Some((sp, lbl)) = e.secondary_span {
                    if sp.is_valid() {
                        secondary.push((SourceSpan::new(source_id, sp), lbl));
                    }
                }
                let msg = e.message.clone();
                let thrown = self.alloc_rich_error(
                    "SyntaxError",
                    msg.clone(),
                    Some(e.code),
                    e.hint.clone(),
                    None,
                    primary,
                );
                return Err(RuntimeError {
                    message: format!("SyntaxError: {msg}"),
                    thrown,
                    kind: "SyntaxError".to_owned(),
                    phase: if e.code == codes::E1000_LEX_ERROR {
                        Phase::Lexer
                    } else {
                        Phase::Parser
                    },
                    code: Some(e.code),
                    primary,
                    secondary_labels: secondary,
                    hint: e.hint,
                    suggestion_replacement: None,
                    frames: Vec::new(),
                    frames_truncated: false,
                    omitted_frames: 0,
                    termination: None,
                });
            }
        };
        let mut compiled = match kodra_bytecode::compile_with_hints(
            &ast,
            &mut self.interner,
            pending_hints.as_ref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                let primary = if e.span.is_valid() {
                    Some(SourceSpan::new(source_id, e.span))
                } else {
                    None
                };
                let msg = e.message.clone();
                let thrown = self.alloc_rich_error(
                    "SyntaxError",
                    msg.clone(),
                    Some(e.code),
                    e.hint.clone(),
                    None,
                    primary,
                );
                return Err(RuntimeError {
                    message: format!("SyntaxError: {msg}"),
                    thrown,
                    kind: "SyntaxError".to_owned(),
                    phase: Phase::Compile,
                    code: Some(e.code),
                    primary,
                    secondary_labels: Vec::new(),
                    hint: e.hint,
                    suggestion_replacement: None,
                    frames: Vec::new(),
                    frames_truncated: false,
                    omitted_frames: 0,
                    termination: None,
                });
            }
        };
        compiled.set_source_id(source_id);
        self.run_program(compiled)
    }

    pub fn run_program(&mut self, compiled: CompiledProgram) -> Result<Value, RuntimeError> {
        let base_chunk = self.program.chunks.len();
        let added = compiled.chunks.len();
        // Remap chunk indices inside CreateClosure instructions if running multiple scripts in one VM
        let mut chunks = compiled.chunks;
        if base_chunk > 0 {
            for ch in &mut chunks {
                for ins in &mut ch.code {
                    if ins.op == Op::CreateClosure {
                        let old = ins.get_u32();
                        ins.set_u32(old + base_chunk as u32);
                    }
                }
            }
        }
        self.program.chunks.extend(chunks);
        let new_len = self.program.chunks.len();
        self.jit_entries.resize(new_len, None);
        self.jit_fn1_entries.resize(new_len, None);
        self.jit_cmp2_entries.resize(new_len, None);
        self.jit_osr_entries.resize(new_len, None);
        self.jit_attempted.resize(new_len, false);
        self.jit_osr_attempted.resize(new_len, false);
        self.chunk_jit_profile.resize(new_len, JIT_PROF_UNKNOWN);
        self.const_cache.resize(new_len, Vec::new());
        self.mul_mod_fuse.resize(new_len, None);
        self.jit_tiers.resize(new_len, JIT_TIER_NONE);
        self.jit_tier_counters.resize(new_len, JIT_TIER_COUNTER_INIT);
        self.jit_tier_counter_inits.resize(new_len, 0);
        if self.jit_entry_flags.len() < new_len {
            self.jit_entry_flags.reserve(new_len - self.jit_entry_flags.len());
            for i in self.jit_entry_flags.len()..new_len {
                let fl = Self::compute_chunk_entry_flags(&self.program.chunks[i]);
                self.jit_entry_flags.push(fl);
            }
        }
        self.jit_entry_flags_ptr = self.jit_entry_flags.as_ptr();
        self.jit_tier_counters_ptr = self.jit_tier_counters.as_mut_ptr();

        let _ = added;
        self.last_throw_frames.clear();
        self.last_throw_truncated = false;
        self.last_throw_omitted = 0;
        let is_top_level = self.call_depth == 0;
        if is_top_level {
            // Reset CPU timer for top-level invocation (never for nested eval/Function) without
            // clearing external termination flags already fired via InterruptHandle!
            if self.sandbox.config.timeout_ms.is_some() && !self.sandbox.cpu_timer_paused {
                self.sandbox.start_cpu_timer();
            }
            if self.interrupt_word_fast() != 0 || self.sandbox.termination.is_some() {
                if let Err(thrown) = self.check_interrupt_or_budget(0) {
                    return Err(self.runtime_error_from_thrown(thrown, Phase::Runtime));
                }
            }
        }
        struct RegexpLimitGuard(u64);
        impl Drop for RegexpLimitGuard {
            fn drop(&mut self) {
                crate::regexp::set_active_regexp_step_limit(self.0);
            }
        }
        let _regexp_limit_guard =
            RegexpLimitGuard(crate::regexp::set_active_regexp_step_limit(self.heap.max_regexp_steps));
        let script_closure = self.heap.alloc_closure(base_chunk as u32, Vec::new());
        let this_val = Value::from_obj_id(self.global_obj);
        let res = self.call_closure(script_closure, this_val, &[]);
        if self.is_sandbox_terminated() {
            self.microtasks.clear();
            let thrown = match res {
                Err(e) => e,
                Ok(_) => self.termination_error_value(),
            };
            return Err(self.runtime_error_from_thrown(thrown, Phase::Runtime));
        }
        // Root script result (or thrown exception) while draining microtasks, which may trigger GC
        let res_val = match res {
            Ok(v) | Err(v) => v,
        };
        self.temp_roots.push(res_val);
        self.drain_microtasks();
        self.temp_roots.pop();
        if self.is_sandbox_terminated() {
            let thrown = self.termination_error_value();
            return Err(self.runtime_error_from_thrown(thrown, Phase::Runtime));
        }
        res.map_err(|thrown| self.runtime_error_from_thrown(thrown, Phase::Runtime))
    }

    /// Build a rich [`RuntimeError`] from any thrown JS `Value` (preserving immutable ErrorData
    /// stack/code/hint/span when `thrown` is an `Error`, or using `last_throw_frames` for primitives).
    pub fn runtime_error_from_thrown(&mut self, thrown: Value, default_phase: Phase) -> RuntimeError {
        let formatted = self.format_exception(thrown);
        if let Some(oid) = thrown.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::Error {
                let ed = self.heap.errors[obj.extra as usize].clone();
                let kind = if ed.name.is_empty() {
                    "Error".to_owned()
                } else {
                    ed.name.to_string()
                };
                let phase = match ed.code {
                    Some(c) if c.starts_with("KODRA_E1") => Phase::Parser,
                    Some(c) if c.starts_with("KODRA_E2") => Phase::TypeScript,
                    Some(c) if c.starts_with("KODRA_E4") => Phase::Module,
                    Some(c) if c.starts_with("KODRA_E5") => Phase::Compile,
                    _ => default_phase,
                };
                return RuntimeError {
                    message: formatted,
                    thrown,
                    kind,
                    phase,
                    code: ed.code,
                    primary: ed.explicit_span,
                    secondary_labels: Vec::new(),
                    hint: ed.hint.map(|h| h.into_string()),
                    suggestion_replacement: ed.suggestion_replacement.map(|s| s.into_string()),
                    frames: ed.frames,
                    frames_truncated: ed.frames_truncated,
                    omitted_frames: ed.omitted_frames,
                    termination: self.sandbox.termination.clone(),
                };
            }
        }
        RuntimeError {
            message: formatted,
            thrown,
            kind: "Error".to_owned(),
            phase: default_phase,
            code: self
                .sandbox
                .termination
                .as_ref()
                .map(|t| t.code())
                .or(Some(codes::E3007_UNCAUGHT_ERROR)),
            primary: None,
            secondary_labels: Vec::new(),
            hint: None,
            suggestion_replacement: None,
            frames: self.last_throw_frames.clone(),
            frames_truncated: self.last_throw_truncated,
            omitted_frames: self.last_throw_omitted,
            termination: self.sandbox.termination.clone(),
        }
    }

    /// Centralized error allocator attaching an immutable creation stack & rich metadata.
    pub fn alloc_rich_error(
        &mut self,
        name: &str,
        message: String,
        code: Option<&'static str>,
        hint: Option<String>,
        suggestion_replacement: Option<String>,
        explicit_span: Option<SourceSpan>,
    ) -> Value {
        let (frames, frames_truncated, omitted_frames) = self.capture_raw_stack();
        let resolved_code = code.or_else(|| Some(crate::diag::default_runtime_code(name, &message)));
        let data = ErrorData {
            name: name.into(),
            message: message.into_boxed_str(),
            frames,
            frames_truncated,
            omitted_frames,
            code: resolved_code,
            hint: hint.map(String::into_boxed_str),
            suggestion_replacement: suggestion_replacement.map(String::into_boxed_str),
            explicit_span,
        };
        let id = self.heap.alloc_error_with_data(data, true);
        Value::from_obj_id(id)
    }

    pub fn format_exception(&mut self, thrown: Value) -> String {
        if let Some(oid) = thrown.as_obj_id() {
            if self.heap.objects[oid as usize].kind == ObjKind::Error {
                let ed = &self.heap.errors[self.heap.objects[oid as usize].extra as usize];
                let name = self
                    .heap
                    .get_prop_chain(oid, atoms::NAME)
                    .and_then(|(v, _, _)| v.as_str_id())
                    .map(|sid| self.heap.str_ref(sid).to_owned())
                    .unwrap_or_else(|| ed.name.to_string());
                let msg = self
                    .heap
                    .get_prop_chain(oid, atoms::MESSAGE)
                    .and_then(|(v, _, _)| v.as_str_id())
                    .map(|sid| self.heap.str_ref(sid).to_owned())
                    .unwrap_or_else(|| ed.message.to_string());
                if msg.is_empty() {
                    return name;
                }
                return format!("{name}: {msg}");
            }
            let name = self
                .heap
                .get_prop_chain(oid, atoms::NAME)
                .map(|(v, _, _)| self.val_to_rust_string(v));
            let msg = self
                .heap
                .get_prop_chain(oid, atoms::MESSAGE)
                .map(|(v, _, _)| self.val_to_rust_string(v));
            if let (Some(n), Some(m)) = (name, msg) {
                if m.is_empty() {
                    return n;
                }
                return format!("{n}: {m}");
            }
        }
        format!("Uncaught {}", self.val_to_rust_string(thrown))
    }

    #[inline]
    pub fn throw_type_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        self.alloc_rich_error("TypeError", m, Some(codes::E3002_TYPE_ERROR), None, None, None)
    }

    #[inline]
    pub fn throw_reference_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        self.alloc_rich_error(
            "ReferenceError",
            m,
            Some(codes::E3001_REFERENCE_ERROR),
            None,
            None,
            None,
        )
    }

    #[inline]
    pub fn throw_range_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        let code = if m.contains("Maximum call stack") {
            codes::E3008_STACK_OVERFLOW
        } else {
            codes::E3003_RANGE_ERROR
        };
        self.alloc_rich_error("RangeError", m, Some(code), None, None, None)
    }

    #[inline]
    pub fn throw_syntax_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        self.alloc_rich_error("SyntaxError", m, Some(codes::E3004_SYNTAX_ERROR), None, None, None)
    }

    #[inline]
    pub fn throw_uri_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        self.alloc_rich_error("URIError", m, Some(codes::E3005_URI_ERROR), None, None, None)
    }

    #[inline]
    pub fn throw_eval_error(&mut self, msg: impl Into<String>) -> Value {
        let m = msg.into();
        self.alloc_rich_error("EvalError", m, Some(codes::E3006_EVAL_ERROR), None, None, None)
    }

    /// Canonical internal property key atom for a JS `Symbol` (`"\x01sym:{sym_id}"`).
    /// Shared convention with `builtins.rs` (DO NOT CHANGE THIS FORMAT).
    #[inline]
    pub fn symbol_key_atom(&mut self, sym_id: u32) -> Atom {
        if (sym_id as usize) < self.cached_atoms.well_known_sym_keys.len() {
            return self.cached_atoms.well_known_sym_keys[sym_id as usize];
        }
        let mut buf = [0u8; 24];
        let s = format_sym_key_stack(sym_id, &mut buf);
        self.interner.intern(s)
    }

    /// Lookup a well-known Symbol ID on the global `Symbol` constructor (e.g. `"iterator"`).
    #[inline]
    pub fn well_known_symbol_id(&self, name: &str) -> Option<u32> {
        let sym_ctor_oid = self.get_global(atoms::SYMBOL)?.as_obj_id()?;
        let prop_atom = match name {
            "iterator" => self.cached_atoms.sym_name_iterator,
            "asyncIterator" => self.cached_atoms.sym_name_async_iterator,
            "hasInstance" => self.cached_atoms.sym_name_has_instance,
            "toPrimitive" => self.cached_atoms.sym_name_to_primitive,
            "toStringTag" => self.cached_atoms.sym_name_to_string_tag,
            _ => self.interner.lookup(name)?,
        };
        self.heap.get_own_prop(sym_ctor_oid, prop_atom)?.as_sym_id()
    }

    #[inline]
    pub fn is_truthy(&self, v: Value) -> bool {
        if v.is_int() {
            return v.as_int_unchecked() != 0;
        }
        if let Some(f) = v.as_f64() {
            return f != 0.0 && !f.is_nan();
        }
        if v == Value::TRUE {
            return true;
        }
        if v == Value::FALSE || v == Value::NULL || v == Value::UNDEFINED || v == Value::EMPTY {
            return false;
        }
        if let Some(sid) = v.as_str_id() {
            return !self.heap.str_ref(sid).is_empty();
        }
        if let Some(bid) = v.as_bigint_id() {
            return crate::bigint::bigint_is_truthy(self, bid);
        }
        true // Objects & Symbols are always truthy
    }

    #[inline]
    pub fn to_number(&self, v: Value) -> f64 {
        if v.is_int() {
            return v.as_int_unchecked() as f64;
        }
        if let Some(f) = v.as_f64() {
            return f;
        }
        if v == Value::NULL || v == Value::FALSE {
            return 0.0;
        }
        if v == Value::TRUE {
            return 1.0;
        }
        if v == Value::UNDEFINED {
            return f64::NAN;
        }
        if let Some(sid) = v.as_str_id() {
            let s = self.heap.str_ref(sid).trim();
            if s.is_empty() {
                return 0.0;
            }
            if s == "Infinity" || s == "+Infinity" {
                return f64::INFINITY;
            }
            if s == "-Infinity" {
                return f64::NEG_INFINITY;
            }
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                return u64::from_str_radix(hex, 16).map(|u| u as f64).unwrap_or(f64::NAN);
            }
            if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
                return u64::from_str_radix(bin, 2).map(|u| u as f64).unwrap_or(f64::NAN);
            }
            if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
                return u64::from_str_radix(oct, 8).map(|u| u as f64).unwrap_or(f64::NAN);
            }
            // Reject Rust-accepted case-insensitive "inf"/"infinity"/"nan" which are NaN in JS!
            let first = s.as_bytes()[0];
            if !first.is_ascii_digit() && first != b'+' && first != b'-' && first != b'.' {
                return f64::NAN;
            }
            if s.as_bytes().iter().any(|&b| b == b'i' || b == b'I' || b == b'n' || b == b'N') {
                return f64::NAN;
            }
            return s.parse::<f64>().unwrap_or(f64::NAN);
        }
        if v.is_obj() {
            if let Some(prim) = builtins::unbox_primitive(self, v) {
                return self.to_number(prim);
            }
        }
        f64::NAN
    }

    #[inline]
    pub fn to_i32(&self, v: Value) -> i32 {
        if v.is_int() {
            return v.as_int_unchecked();
        }
        Value::to_i32_from_f64(self.to_number(v))
    }

    pub fn val_to_rust_string(&self, v: Value) -> String {
        if let Some(sid) = v.as_str_id() {
            return self.heap.str_ref(sid).to_owned();
        }
        if let Some(i) = v.as_int() {
            return i.to_string();
        }
        if let Some(f) = v.as_f64() {
            return format_js_number(f);
        }
        if v == Value::UNDEFINED {
            return "undefined".to_owned();
        }
        if v == Value::NULL {
            return "null".to_owned();
        }
        if v == Value::TRUE {
            return "true".to_owned();
        }
        if v == Value::FALSE {
            return "false".to_owned();
        }
        if let Some(oid) = v.as_obj_id() {
            if let Some(prim) = builtins::unbox_primitive(self, v) {
                return self.val_to_rust_string(prim);
            }
            let obj = &self.heap.objects[oid as usize];
            match obj.kind {
                ObjKind::Array => {
                    let elems = &self.heap.arrays[obj.extra as usize];
                    let mut out = String::new();
                    for (i, &e) in elems.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        if !e.is_nullish() && e != Value::EMPTY {
                            out.push_str(&self.val_to_rust_string(e));
                        }
                    }
                    return out;
                }
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
                    return "function () { [native code] }".to_owned();
                }
                ObjKind::Error => {
                    let e = &self.heap.errors[obj.extra as usize];
                    if e.message.is_empty() {
                        return e.name.to_string();
                    }
                    return format!("{}: {}", e.name, e.message);
                }
                ObjKind::RegExp => {
                    let r = &self.heap.regexps[obj.extra as usize];
                    return format!("/{}/{}", r.pattern, r.flags);
                }
                ObjKind::Date => {
                    let ms = self.heap.dates[obj.extra as usize];
                    return builtins::format_iso_date(ms);
                }
                ObjKind::Generator => {
                    if self.heap.generators[obj.extra as usize].is_async {
                        return "[object AsyncGenerator]".to_owned();
                    }
                    return "[object Generator]".to_owned();
                }
                _ => return "[object Object]".to_owned(),
            }
        }
        if let Some(sy) = v.as_sym_id() {
            let desc = self.heap.symbols[sy as usize].as_deref().unwrap_or("");
            return format!("Symbol({desc})");
        }
        if let Some(bid) = v.as_bigint_id() {
            return crate::bigint::bigint_to_string(self, bid);
        }
        "undefined".to_owned()
    }

    #[inline]
    pub fn strict_eq(&self, a: Value, b: Value) -> bool {
        if a.bits() == b.bits() {
            // NaN !== NaN!
            return !a.as_f64().is_some_and(f64::is_nan);
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() == b.as_number().unwrap();
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.heap.str_ref(sa) == self.heap.str_ref(sb);
        }
        if let (Some(ba), Some(bb)) = (a.as_bigint_id(), b.as_bigint_id()) {
            return crate::bigint::bigint_strict_eq(self, ba, bb);
        }
        false
    }

    pub fn abstract_eq(&self, a: Value, b: Value) -> bool {
        if self.strict_eq(a, b) {
            return true;
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_abstract_eq(self, a, b);
        }
        if (a.is_null() && b.is_undefined()) || (a.is_undefined() && b.is_null()) {
            return true;
        }
        if a.is_number() && b.is_str() {
            return a.as_number().unwrap() == self.to_number(b);
        }
        if a.is_str() && b.is_number() {
            return self.to_number(a) == b.as_number().unwrap();
        }
        if a.is_bool() {
            let an = if a == Value::TRUE { 1.0 } else { 0.0 };
            return self.abstract_eq(Value::from_f64(an), b);
        }
        if b.is_bool() {
            let bn = if b == Value::TRUE { 1.0 } else { 0.0 };
            return self.abstract_eq(a, Value::from_f64(bn));
        }
        if a.is_obj() && !b.is_obj() && !b.is_nullish() {
            if let Some(p) = builtins::unbox_primitive(self, a) {
                return self.abstract_eq(p, b);
            }
        }
        if b.is_obj() && !a.is_obj() && !a.is_nullish() {
            if let Some(p) = builtins::unbox_primitive(self, b) {
                return self.abstract_eq(a, p);
            }
        }
        false
    }

    pub fn try_abstract_eq(&mut self, a: Value, b: Value) -> Result<bool, Value> {
        if self.strict_eq(a, b) {
            return Ok(true);
        }
        if (a.is_null() && b.is_undefined()) || (a.is_undefined() && b.is_null()) {
            return Ok(true);
        }
        if a.is_nullish() || b.is_nullish() {
            return Ok(false);
        }
        if a.is_bool() {
            let an = if a == Value::TRUE { 1.0 } else { 0.0 };
            return self.try_abstract_eq(Value::from_f64(an), b);
        }
        if b.is_bool() {
            let bn = if b == Value::TRUE { 1.0 } else { 0.0 };
            return self.try_abstract_eq(a, Value::from_f64(bn));
        }
        if a.is_obj() && !b.is_obj() {
            let pa = builtins::to_primitive_default(self, a)?;
            return self.try_abstract_eq(pa, b);
        }
        if b.is_obj() && !a.is_obj() {
            let pb = builtins::to_primitive_default(self, b)?;
            return self.try_abstract_eq(a, pb);
        }
        Ok(self.abstract_eq(a, b))
    }

    pub fn js_typeof(&mut self, v: Value) -> Value {
        let idx = if v.is_undefined() {
            0
        } else if v.is_null() {
            1
        } else if v.is_bool() {
            2
        } else if v.is_number() {
            3
        } else if v.is_str() {
            4
        } else if v.is_sym() {
            5
        } else if v.is_bigint() {
            6
        } else if let Some(oid) = v.as_obj_id() {
            match self.heap.objects[oid as usize].kind {
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => 7,
                ObjKind::Proxy if crate::proxy_reflect::proxy_is_callable(self, oid) => 7,
                _ => 1,
            }
        } else {
            0
        };
        Value::from_bits(self.typeof_str_bits[idx])
    }

    #[inline]
    pub fn add_values(&mut self, a: Value, b: Value) -> Value {
        // Ultra-fast int + int
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            return match ai.checked_add(bi) {
                Some(sum) => Value::from_int(sum),
                None => Value::from_f64((ai as f64) + (bi as f64)),
            };
        }
        // Fast number + number
        if a.is_number() && b.is_number() {
            return Value::from_f64(a.as_number().unwrap() + b.as_number().unwrap());
        }
        // String concatenation (zero intermediate String allocation fast paths)
        if a.is_str() || b.is_str() {
            return self.concat_two_values_fast(a, b);
        }
        Value::from_f64(self.to_number(a) + self.to_number(b))
    }

    #[inline]
    fn concat_two_values_fast(&mut self, a: Value, b: Value) -> Value {
        if let (Some(ida), Some(idb)) = (a.as_str_id(), b.as_str_id()) {
            return Value::from_str_id(self.heap.concat_str_ids(ida, idb));
        }
        if let (Some(ida), Some(bi)) = (a.as_str_id(), b.as_int()) {
            let mut ibuf = [0u8; 16];
            let num_s = format_i32_stack(bi, &mut ibuf);
            return Value::from_str_id(self.heap.concat_str_id_and_str(ida, num_s, true));
        }
        if let (Some(ai), Some(idb)) = (a.as_int(), b.as_str_id()) {
            let mut ibuf = [0u8; 16];
            let num_s = format_i32_stack(ai, &mut ibuf);
            let sb = self.heap.str_ref(idb);
            let total = num_s.len() + sb.len();
            if total <= 256 {
                let mut buf = [std::mem::MaybeUninit::<u8>::uninit(); 256];
                unsafe {
                    let dst = buf.as_mut_ptr() as *mut u8;
                    std::ptr::copy_nonoverlapping(num_s.as_ptr(), dst, num_s.len());
                    std::ptr::copy_nonoverlapping(sb.as_ptr(), dst.add(num_s.len()), sb.len());
                    let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst, total));
                    return Value::from_str_id(self.heap.alloc_str(s));
                }
            }
            let mut out = String::with_capacity(total);
            out.push_str(num_s);
            out.push_str(sb);
            return Value::from_str_id(self.heap.alloc_string(out));
        }
        if let Some(ida) = a.as_str_id() {
            if self.heap.strings[ida as usize].len() >= crate::heap::JS_STR_SLICE_MIN_LEN {
                let bs = self.val_to_rust_string(b);
                let is_ascii = crate::heap::is_ascii_simd(bs.as_bytes());
                return Value::from_str_id(self.heap.concat_str_id_and_str(ida, &bs, is_ascii));
            }
        }
        let mut s = self.val_to_rust_string(a);
        s.push_str(&self.val_to_rust_string(b));
        Value::from_str_id(self.heap.alloc_string(s))
    }

    #[inline]
    pub fn sub_values(&self, a: Value, b: Value) -> Value {
        if a.is_int() && b.is_int() {
            if let Some(d) = a.as_int_unchecked().checked_sub(b.as_int_unchecked()) {
                return Value::from_int(d);
            }
        }
        Value::from_f64(self.to_number(a) - self.to_number(b))
    }

    #[inline]
    pub fn mul_values(&self, a: Value, b: Value) -> Value {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            if !(ai == 0 && bi < 0) && !(bi == 0 && ai < 0) {
                if let Some(p) = ai.checked_mul(bi) {
                    return Value::from_int(p);
                }
            }
        }
        Value::from_f64(self.to_number(a) * self.to_number(b))
    }

    #[inline]
    pub fn div_values(&self, a: Value, b: Value) -> Value {
        Value::from_f64(self.to_number(a) / self.to_number(b))
    }

    #[inline]
    pub fn mod_values(&self, a: Value, b: Value) -> Value {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            if bi != 0 && !(ai == i32::MIN && bi == -1) && !(ai < 0 && ai % bi == 0) {
                return Value::from_int(ai % bi);
            }
        }
        Value::from_f64(self.to_number(a) % self.to_number(b))
    }

    #[inline]
    pub fn lt_values(&self, a: Value, b: Value) -> bool {
        if a.is_int() && b.is_int() {
            return a.as_int_unchecked() < b.as_int_unchecked();
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() < b.as_number().unwrap();
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.heap.str_ref(sa) < self.heap.str_ref(sb);
        }
        self.to_number(a) < self.to_number(b)
    }

    #[inline]
    pub fn lte_values(&self, a: Value, b: Value) -> bool {
        if a.is_int() && b.is_int() {
            return a.as_int_unchecked() <= b.as_int_unchecked();
        }
        if a.is_number() && b.is_number() {
            return a.as_number().unwrap() <= b.as_number().unwrap();
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return self.heap.str_ref(sa) <= self.heap.str_ref(sb);
        }
        self.to_number(a) <= self.to_number(b)
    }

    #[inline]
    pub fn try_to_number(&mut self, v: Value) -> Result<f64, Value> {
        if v.is_int() {
            return Ok(v.as_int_unchecked() as f64);
        }
        if let Some(f) = v.as_f64() {
            return Ok(f);
        }
        if v.is_sym() {
            return Err(self.throw_type_error("Cannot convert a Symbol value to a number"));
        }
        if v.is_bigint() {
            return Err(self.throw_type_error("Cannot convert a BigInt value to a number"));
        }
        if v.is_obj() {
            return builtins::to_number_checked(self, v);
        }
        Ok(self.to_number(v))
    }

    #[inline]
    pub fn try_to_i32(&mut self, v: Value) -> Result<i32, Value> {
        if v.is_int() {
            return Ok(v.as_int_unchecked());
        }
        Ok(Value::to_i32_from_f64(self.try_to_number(v)?))
    }

    #[inline]
    pub fn try_to_string_implicit(&mut self, v: Value) -> Result<String, Value> {
        if v.is_sym() {
            return Err(self.throw_type_error("Cannot convert a Symbol value to a string"));
        }
        Ok(self.val_to_rust_string(v))
    }

    #[inline(never)]
    pub fn try_add_values(&mut self, mut a: Value, mut b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            return Ok(match ai.checked_add(bi) {
                Some(sum) => Value::from_int(sum),
                None => Value::from_f64((ai as f64) + (bi as f64)),
            });
        }
        if a.is_number() && b.is_number() {
            return Ok(Value::from_f64(a.as_number().unwrap() + b.as_number().unwrap()));
        }
        if a.is_obj() {
            a = builtins::to_primitive_default(self, a)?;
        }
        if b.is_obj() {
            b = builtins::to_primitive_default(self, b)?;
        }
        if a.is_str() || b.is_str() {
            if a.is_sym() || b.is_sym() {
                return Err(self.throw_type_error("Cannot convert a Symbol value to a string"));
            }
            return Ok(self.concat_two_values_fast(a, b));
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_add(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na + nb))
    }

    #[inline(never)]
    pub fn try_sub_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            if let Some(d) = a.as_int_unchecked().checked_sub(b.as_int_unchecked()) {
                return Ok(Value::from_int(d));
            }
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_sub(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na - nb))
    }

    #[inline(never)]
    pub fn try_mul_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            if !(ai == 0 && bi < 0) && !(bi == 0 && ai < 0) {
                if let Some(p) = ai.checked_mul(bi) {
                    return Ok(Value::from_int(p));
                }
            }
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_mul(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na * nb))
    }

    #[inline(never)]
    pub fn try_div_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_div(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na / nb))
    }

    #[inline(never)]
    pub fn try_mod_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            if bi != 0 && !(ai == i32::MIN && bi == -1) && !(ai < 0 && ai % bi == 0) {
                return Ok(Value::from_int(ai % bi));
            }
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_mod(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na % nb))
    }

    #[inline(never)]
    pub fn try_lt_values(&mut self, mut a: Value, mut b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(a.as_int_unchecked() < b.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(a.as_number().unwrap() < b.as_number().unwrap());
        }
        if a.is_obj() {
            a = builtins::to_primitive(self, a, true)?;
        }
        if b.is_obj() {
            b = builtins::to_primitive(self, b, true)?;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sa) < self.heap.str_ref(sb));
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_lt(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(na < nb)
    }

    #[inline(never)]
    pub fn try_lte_values(&mut self, mut a: Value, mut b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(a.as_int_unchecked() <= b.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(a.as_number().unwrap() <= b.as_number().unwrap());
        }
        if a.is_obj() {
            a = builtins::to_primitive(self, a, true)?;
        }
        if b.is_obj() {
            b = builtins::to_primitive(self, b, true)?;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sa) <= self.heap.str_ref(sb));
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_lte(self, a, b);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(na <= nb)
    }

    #[inline(never)]
    pub fn try_gt_values(&mut self, mut a: Value, mut b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(b.as_int_unchecked() < a.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(b.as_number().unwrap() < a.as_number().unwrap());
        }
        if a.is_obj() {
            a = builtins::to_primitive(self, a, true)?;
        }
        if b.is_obj() {
            b = builtins::to_primitive(self, b, true)?;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sb) < self.heap.str_ref(sa));
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_lt(self, b, a);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(nb < na)
    }

    #[inline(never)]
    pub fn try_gte_values(&mut self, mut a: Value, mut b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(b.as_int_unchecked() <= a.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(b.as_number().unwrap() <= a.as_number().unwrap());
        }
        if a.is_obj() {
            a = builtins::to_primitive(self, a, true)?;
        }
        if b.is_obj() {
            b = builtins::to_primitive(self, b, true)?;
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sb) <= self.heap.str_ref(sa));
        }
        if a.is_bigint() || b.is_bigint() {
            return crate::bigint::bigint_lte(self, b, a);
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(nb <= na)
    }

    /// Resolve a property read with inline cache update.
    #[inline]
    pub fn set_top_frame_pc(&mut self, op_pc: u32) {
        if let Some(frame) = self.active_frames.last_mut() {
            frame.pc = op_pc;
        }
    }

    pub fn get_prop_ic(&mut self, obj_val: Value, chunk_idx: usize, ic_idx: usize) -> Result<Value, Value> {
        self.get_prop_ic_at(obj_val, chunk_idx, ic_idx, PC_UNKNOWN)
    }

    pub(crate) fn get_prop_ic_at(
        &mut self,
        obj_val: Value,
        chunk_idx: usize,
        ic_idx: usize,
        op_pc: u32,
    ) -> Result<Value, Value> {
        let atom = self.program.chunks[chunk_idx].prop_ics[ic_idx].atom;
        if let Some(oid) = obj_val.as_obj_id() {
            let obj_kind = self.heap.objects[oid as usize].kind;
            if obj_kind == ObjKind::Proxy {
                if op_pc != PC_UNKNOWN {
                    self.set_top_frame_pc(op_pc);
                }
                let key_val = self.atom_to_str_val(atom);
                return crate::proxy_reflect::proxy_get_normalized(self, oid, key_val, obj_val);
            }
            if obj_kind == ObjKind::ModuleNamespace {
                if op_pc != PC_UNKNOWN {
                    self.set_top_frame_pc(op_pc);
                }
                return crate::modules::module_ns_get(self, oid, atom);
            }
            let ic = &self.program.chunks[chunk_idx].prop_ics[ic_idx];
            let obj_shape = self.heap.objects[oid as usize].shape;
            // Monomorphic own-property IC HIT! (ZERO touch to active_frames, ZERO 96B copy!)
            if ic.state == 1 && ic.shape_id == obj_shape {
                let slot = ic.slot;
                return Ok(self.heap.get_slot(oid, slot));
            }
            // Monomorphic prototype-method IC HIT (epoch-guarded)!
            if ic.state == 3
                && ic.shape_id == obj_shape
                && ic.target_shape_id == (self.proto_epoch as u32)
                && (self.proto_epoch >> 32) == 0
            {
                let proto_obj = ic.proto_obj;
                let slot = ic.slot;
                return Ok(self.heap.get_slot(proto_obj, slot));
            }
            // Monomorphic negative-lookup ("absent -> undefined") IC HIT (epoch-guarded)!
            if ic.state == 5
                && ic.shape_id == obj_shape
                && ic.target_shape_id == (self.proto_epoch as u32)
                && (self.proto_epoch >> 32) == 0
            {
                return Ok(Value::UNDEFINED);
            }
            // 4-way Polymorphic IC HIT!
            if ic.state == 4 {
                let n = ic.pic_len as usize;
                for i in 0..n {
                    let e = ic.entries[i];
                    if e.shape_id == obj_shape {
                        if e.kind == 1 {
                            return Ok(self.heap.get_slot(oid, e.slot));
                        } else if e.kind == 3
                            && e.target_shape_id == (self.proto_epoch as u32)
                            && (self.proto_epoch >> 32) == 0
                        {
                            return Ok(self.heap.get_slot(e.proto_obj, e.slot));
                        } else if e.kind == 2
                            && e.target_shape_id == (self.proto_epoch as u32)
                            && (self.proto_epoch >> 32) == 0
                        {
                            return Ok(Value::UNDEFINED);
                        }
                        break;
                    }
                }
            }
            // Special dynamic properties (length on Array, size on Map/Set)
            if atom == atoms::LENGTH && self.heap.objects[oid as usize].kind == ObjKind::Array {
                let extra = self.heap.objects[oid as usize].extra;
                return Ok(self.heap.array_len_value(extra as usize));
            }
            if obj_kind == ObjKind::TypedArray && atom == atoms::LENGTH {
                return Ok(Value::from_number(
                    crate::typed_array::typed_array_length(self, oid) as f64,
                ));
            }
            if atom == atoms::SIZE {
                let obj = self.heap.objects[oid as usize];
                if obj.kind == ObjKind::Map {
                    return Ok(Value::from_int(self.heap.maps[obj.extra as usize].live_count as i32));
                }
                if obj.kind == ObjKind::Set {
                    return Ok(Value::from_int(self.heap.sets[obj.extra as usize].live_count as i32));
                }
            }
            // Virtual `length` & `name` own properties on Closure/BoundFn (unless deleted!)
            if (atom == atoms::LENGTH || atom == atoms::NAME)
                && matches!(obj_kind, ObjKind::Closure | ObjKind::BoundFn)
                && self.heap.get_own_prop(oid, atom).is_none()
                && !self.heap.accessors.contains_key(&(oid, atom))
                && !builtins::is_virtual_prop_deleted(self, oid, atom)
            {
                if atom == atoms::LENGTH {
                    return Ok(Value::from_int(builtins::fn_length_of_obj(self, oid)));
                } else {
                    let s = builtins::fn_name_of_obj(self, oid);
                    return Ok(Value::from_str_id(self.heap.alloc_string(s)));
                }
            }
            // Megamorphic IC: consult VM-wide `PropStubCache` in O(1) before walking prototype chain!
            if self.program.chunks[chunk_idx].prop_ics[ic_idx].state == 255 {
                let entry = self.prop_stub_cache[prop_stub_index(obj_shape, atom.0)];
                if entry.shape_id == obj_shape && entry.atom_id == atom.0 {
                    if entry.proto_oid == INVALID_OBJ {
                        return Ok(self.heap.get_slot(oid, entry.enc as u16));
                    }
                    if self.prop_stub_epoch == self.proto_epoch {
                        if entry.proto_oid == PROP_STUB_MISSING {
                            return Ok(Value::UNDEFINED);
                        }
                        return Ok(self.heap.get_slot(entry.proto_oid, entry.enc as u16));
                    }
                }
            }
            // Single-pass prototype chain walk: skips `accessors` completely when bloom misses,
            // invokes Proxy / ModuleNamespace prototypes per ECMA-262 §10.1.8.1, and checks
            // `has_own_accessor` + `shape.lookup` in ONE walk!
            let check_all_acc = self.heap.accessors.len() != self.heap.accessors_tracked_len;
            let maybe_accessor = !self.heap.accessors.is_empty()
                && (check_all_acc
                    || (self.heap.accessor_atoms_bloom & (1u64 << (atom.0 & 63))) != 0);
            let found_prop: Option<(Value, u32, u16)> = {
                let mut cur = oid;
                let mut depth = 0usize;
                let mut hit = None;
                let mut hit_acc: Option<crate::heap::Accessor> = None;
                while cur != INVALID_OBJ && depth < 64 {
                    let co = self.heap.objects[cur as usize];
                    if cur != oid {
                        if co.kind == ObjKind::Proxy {
                            if op_pc != PC_UNKNOWN {
                                self.set_top_frame_pc(op_pc);
                            }
                            let key_val = self.atom_to_str_val(atom);
                            return crate::proxy_reflect::proxy_get_normalized(
                                self, cur, key_val, obj_val,
                            );
                        }
                        if co.kind == ObjKind::ModuleNamespace {
                            if op_pc != PC_UNKNOWN {
                                self.set_top_frame_pc(op_pc);
                            }
                            return crate::modules::module_ns_get(self, cur, atom);
                        }
                    }
                    let shape = self.heap.shapes.get(co.shape);
                    if maybe_accessor && (check_all_acc || shape.has_own_accessor) {
                        if let Some(acc) = self.heap.accessors.get(&(cur, atom)) {
                            hit_acc = Some(acc.clone());
                            break;
                        }
                    }
                    if let Some(slot) = shape.lookup(atom) {
                        hit = Some((self.heap.get_slot(cur, slot), cur, slot));
                        break;
                    }
                    cur = shape.proto;
                    depth += 1;
                }
                if let Some(acc) = hit_acc {
                    if let Some(getter) = acc.getter {
                        if op_pc != PC_UNKNOWN {
                            self.set_top_frame_pc(op_pc);
                        }
                        return self.call_value(getter, obj_val, &[]);
                    }
                    if self.interner.resolve(atom).starts_with("__kodra_priv_") {
                        return Err(self.throw_type_error(
                            "Cannot read private member from an object whose class has only a setter",
                        ));
                    }
                    return Ok(Value::UNDEFINED);
                }
                hit
            };
            // IC populate (mono -> 4-way PIC -> mega)
            if let Some((val, owner, slot)) = found_prop {
                // Never cache Function.prototype.{length,name} on Closure/BoundFn shape (virtual own props!)
                if (atom == atoms::LENGTH || atom == atoms::NAME)
                    && matches!(obj_kind, ObjKind::Closure | ObjKind::BoundFn)
                    && owner != oid
                {
                    return Ok(val);
                }
                let proto_chain_ok = if owner != oid {
                    self.mark_proto_chain_to_owner(oid, owner)
                } else {
                    true
                };
                if proto_chain_ok && !self.heap.shapes.get(obj_shape).has_own_accessor {
                    self.record_prop_stub(obj_kind, obj_shape, atom, slot, owner, oid);
                    let kind = if owner == oid { 1u8 } else { 3u8 };
                    if kind == 1 || (self.proto_epoch >> 32) == 0 {
                        let target_val = if kind == 3 {
                            self.proto_epoch as u32
                        } else {
                            obj_shape
                        };
                        let new_entry = PicEntry {
                            shape_id: obj_shape,
                            target_shape_id: target_val,
                            proto_obj: if kind == 3 { owner } else { u32::MAX },
                            slot,
                            kind,
                            _pad: 0,
                        };
                        if kind == 3
                            && (owner as usize)
                                >= self
                                    .checkpoint_obj_wm
                                    .load(std::sync::atomic::Ordering::Relaxed)
                        {
                            self.post_ckpt_proto_ic_dirty = true;
                        }
                        let ic_mut = &mut self.program.chunks[chunk_idx].prop_ics[ic_idx];
                        match ic_mut.state {
                            0 => {
                                ic_mut.shape_id = obj_shape;
                                ic_mut.target_shape_id = target_val;
                                ic_mut.slot = slot;
                                ic_mut.proto_obj = new_entry.proto_obj;
                                ic_mut.state = kind;
                                ic_mut.pic_len = 1;
                                ic_mut.entries[0] = new_entry;
                            }
                            5 if ic_mut.shape_id == obj_shape => {
                                ic_mut.shape_id = obj_shape;
                                ic_mut.target_shape_id = target_val;
                                ic_mut.slot = slot;
                                ic_mut.proto_obj = new_entry.proto_obj;
                                ic_mut.state = kind;
                                ic_mut.pic_len = 1;
                                ic_mut.entries[0] = new_entry;
                            }
                            5 => {
                                // Promote monomorphic negative (5) + positive shape -> mixed 4-way PIC (4)!
                                ic_mut.entries[1] = new_entry;
                                ic_mut.pic_len = 2;
                                ic_mut.state = 4;
                            }
                            3 if ic_mut.shape_id == obj_shape => {
                                ic_mut.target_shape_id = target_val;
                                ic_mut.slot = slot;
                                ic_mut.proto_obj = new_entry.proto_obj;
                                ic_mut.state = kind;
                                ic_mut.entries[0] = new_entry;
                            }
                            1 | 3 if ic_mut.shape_id != obj_shape => {
                                ic_mut.entries[1] = new_entry;
                                ic_mut.pic_len = 2;
                                ic_mut.state = 4;
                            }
                            4 => {
                                let len = ic_mut.pic_len as usize;
                                if let Some(pos) =
                                    (0..len).find(|&i| ic_mut.entries[i].shape_id == obj_shape)
                                {
                                    ic_mut.entries[pos] = new_entry;
                                } else if len < PIC_MAX {
                                    ic_mut.entries[len] = new_entry;
                                    ic_mut.pic_len = (len + 1) as u8;
                                } else {
                                    ic_mut.state = 255;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                return Ok(val);
            }
            if self.interner.resolve(atom).starts_with("__kodra_priv_") {
                if op_pc != PC_UNKNOWN {
                    self.set_top_frame_pc(op_pc);
                }
                return Err(self.throw_type_error(
                    "Cannot read private member from an object whose class did not declare it",
                ));
            }
            // Cache verified negative lookup (`undefined`) when the prototype chain is completely clean.
            if self.proto_chain_is_clean_missing(oid, atom) {
                if self.missing_stub_enabled {
                    self.record_prop_stub_missing(obj_kind, obj_shape, atom);
                }
                if obj_kind == ObjKind::Plain && (self.proto_epoch >> 32) == 0 {
                    let ep32 = self.proto_epoch as u32;
                    let neg_entry = PicEntry {
                        shape_id: obj_shape,
                        target_shape_id: ep32,
                        proto_obj: INVALID_OBJ,
                        slot: 0,
                        kind: 2,
                        _pad: 0,
                    };
                    let ic_mut = &mut self.program.chunks[chunk_idx].prop_ics[ic_idx];
                    match ic_mut.state {
                        0 => {
                            ic_mut.shape_id = obj_shape;
                            ic_mut.target_shape_id = ep32;
                            ic_mut.slot = 0;
                            ic_mut.proto_obj = INVALID_OBJ;
                            ic_mut.state = 5;
                            ic_mut.pic_len = 1;
                            ic_mut.entries[0] = neg_entry;
                        }
                        3 if ic_mut.shape_id == obj_shape && ic_mut.target_shape_id != ep32 => {
                            ic_mut.target_shape_id = ep32;
                            ic_mut.slot = 0;
                            ic_mut.proto_obj = INVALID_OBJ;
                            ic_mut.state = 5;
                            ic_mut.pic_len = 1;
                            ic_mut.entries[0] = neg_entry;
                        }
                        1 | 3 if ic_mut.shape_id != obj_shape => {
                            // Promote monomorphic positive (1|3) + negative shape -> mixed 4-way PIC (4)!
                            ic_mut.entries[1] = neg_entry;
                            ic_mut.pic_len = 2;
                            ic_mut.state = 4;
                        }
                        5 => {
                            if ic_mut.shape_id == obj_shape {
                                ic_mut.target_shape_id = ep32;
                                ic_mut.entries[0].target_shape_id = ep32;
                            } else {
                                ic_mut.entries[1] = neg_entry;
                                ic_mut.pic_len = 2;
                                ic_mut.state = 4;
                            }
                        }
                        4 => {
                            let len = ic_mut.pic_len as usize;
                            if let Some(pos) =
                                (0..len).find(|&i| ic_mut.entries[i].shape_id == obj_shape)
                            {
                                if ic_mut.entries[pos].kind == 2
                                    || (ic_mut.entries[pos].kind == 3
                                        && ic_mut.entries[pos].target_shape_id != ep32)
                                {
                                    ic_mut.entries[pos] = neg_entry;
                                }
                            } else if len < PIC_MAX {
                                ic_mut.entries[len] = neg_entry;
                                ic_mut.pic_len = (len + 1) as u8;
                            } else {
                                ic_mut.state = 255;
                            }
                        }
                        _ => {}
                    }
                }
            }
            return Ok(Value::UNDEFINED);
        }
        // Primitive property lookup (String.prototype, Number.prototype, etc.)
        if op_pc != PC_UNKNOWN && obj_val.is_nullish() {
            self.set_top_frame_pc(op_pc);
        }
        if self.interner.resolve(atom).starts_with("__kodra_priv_") {
            if op_pc != PC_UNKNOWN {
                self.set_top_frame_pc(op_pc);
            }
            return Err(self.throw_type_error(
                "Cannot read private member from an object whose class did not declare it",
            ));
        }
        self.get_prim_prop(obj_val, atom)
    }

    pub fn get_prim_prop(&mut self, val: Value, atom: Atom) -> Result<Value, Value> {
        if let Some(sid) = val.as_str_id() {
            if atom == atoms::LENGTH {
                let js = &mut self.heap.strings[sid as usize];
                let len = if js.is_ascii_fast() {
                    js.len()
                } else {
                    self.utf16_cache.utf16_len(&self.heap, sid)
                };
                return Ok(Value::from_int(len as i32));
            }
            let proto = self.heap.string_proto;
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_number() {
            let proto = self.heap.number_proto;
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_bool() {
            let proto = if self.heap.boolean_proto != INVALID_OBJ {
                self.heap.boolean_proto
            } else {
                self.heap.object_proto
            };
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_sym() {
            let proto = if self.heap.symbol_proto != INVALID_OBJ {
                self.heap.symbol_proto
            } else {
                self.heap.object_proto
            };
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_bigint() {
            let proto = if self.heap.bigint_proto != INVALID_OBJ {
                self.heap.bigint_proto
            } else {
                self.heap.object_proto
            };
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_nullish() {
            let prop_name = self.interner.resolve(atom).to_owned();
            return Err(self.throw_type_error(format!(
                "Cannot read properties of {} (reading '{prop_name}')",
                if val.is_null() { "null" } else { "undefined" }
            )));
        }
        Ok(Value::UNDEFINED)
    }

    #[inline]
    fn is_prop_non_writable(&self, oid: u32, atom: Atom) -> bool {
        let has_own = self.heap.get_own_prop(oid, atom).is_some()
            || self.heap.accessors.contains_key(&(oid, atom));
        if has_own {
            if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
                if let Some((writable, _, _)) = builtins::get_prop_attrs(self, oid, atom) {
                    return !writable;
                }
            }
            return false;
        }
        let mut cur = self.heap.get_proto(oid);
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            if (self.heap.objects[cur as usize].flags & FLAG_HAS_OWN_META) != 0 {
                if self.heap.get_own_prop(cur, atom).is_some() {
                    if let Some((writable, _, _)) = builtins::get_prop_attrs(self, cur, atom) {
                        return !writable;
                    }
                    return false;
                }
            } else if self.heap.get_own_prop(cur, atom).is_some() {
                return false;
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        false
    }

    #[inline]
    pub(crate) fn is_current_strict(&self) -> bool {
        self.active_frames
            .last()
            .and_then(|f| self.program.chunks.get(f.chunk_idx as usize))
            .is_some_and(|ch| ch.is_strict)
    }

    /// Walk prototype chain of `oid` (starting at proto) to check if an inherited data property is non-writable.
    fn is_inherited_prop_non_writable(&self, oid: u32, atom: Atom) -> bool {
        let mut cur = self.heap.get_proto(oid);
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let flags = self.heap.objects[cur as usize].flags;
            if self.heap.accessors.contains_key(&(cur, atom)) {
                return false;
            }
            if self.heap.get_own_prop(cur, atom).is_some() {
                if (flags & FLAG_FROZEN) != 0 {
                    return true;
                }
                if (flags & FLAG_HAS_OWN_META) != 0 {
                    if let Some((w, _, _)) = builtins::get_prop_attrs(self, cur, atom) {
                        return !w;
                    }
                }
                return false;
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        false
    }

    /// Sloppy/strict primitive property write helper (checks prototype setter, throws in strict mode).
    fn set_prim_prop(&mut self, obj_val: Value, atom: Atom, val: Value, is_strict: bool) -> Result<(), Value> {
        if obj_val.is_nullish() {
            let prop_name = self.interner.resolve(atom).to_owned();
            let target_desc = if obj_val.is_null() { "null" } else { "undefined" };
            return Err(self.throw_type_error(format!(
                "Cannot set properties of {target_desc} (setting '{prop_name}')"
            )));
        }
        let proto = if obj_val.is_str() {
            self.heap.string_proto
        } else if obj_val.is_number() {
            self.heap.number_proto
        } else if obj_val.is_bool() {
            self.heap.boolean_proto
        } else if obj_val.is_sym() {
            self.heap.symbol_proto
        } else if obj_val.is_bigint() {
            self.heap.bigint_proto
        } else {
            INVALID_OBJ
        };
        if proto != INVALID_OBJ {
            if let Some(acc) = self.find_accessor(proto, atom) {
                if let Some(setter) = acc.setter {
                    self.call_value(setter, obj_val, &[val])?;
                    return Ok(());
                }
                if is_strict {
                    let prop_name = self.interner.resolve(atom).to_owned();
                    return Err(self.throw_type_error(format!(
                        "Cannot set property '{prop_name}' which has only a getter"
                    )));
                }
                return Ok(());
            }
        }
        if is_strict {
            let prop_name = self.interner.resolve(atom).to_owned();
            return Err(self.throw_type_error(format!(
                "Cannot create property '{prop_name}' on primitive value"
            )));
        }
        Ok(())
    }

    pub fn set_prop_ic(&mut self, obj_val: Value, val: Value, chunk_idx: usize, ic_idx: usize) -> Result<(), Value> {
        self.set_prop_ic_at(obj_val, val, chunk_idx, ic_idx, PC_UNKNOWN)
    }

    pub(crate) fn set_prop_ic_at(
        &mut self,
        obj_val: Value,
        val: Value,
        chunk_idx: usize,
        ic_idx: usize,
        op_pc: u32,
    ) -> Result<(), Value> {
        let is_strict = self
            .program
            .chunks
            .get(chunk_idx)
            .is_some_and(|c| c.is_strict);
        let Some(oid) = obj_val.as_obj_id() else {
            if op_pc != PC_UNKNOWN {
                self.set_top_frame_pc(op_pc);
            }
            let atom = self.program.chunks[chunk_idx].prop_ics[ic_idx].atom;
            return self.set_prim_prop(obj_val, atom, val, is_strict);
        };
        let obj_kind = self.heap.objects[oid as usize].kind;
        if obj_kind == ObjKind::Proxy {
            if op_pc != PC_UNKNOWN {
                self.set_top_frame_pc(op_pc);
            }
            let atom = self.program.chunks[chunk_idx].prop_ics[ic_idx].atom;
            let key_val = self.atom_to_str_val(atom);
            let ok = crate::proxy_reflect::proxy_set_normalized(self, oid, key_val, val, obj_val)?;
            if !ok && is_strict {
                return Err(self.throw_type_error("'set' on proxy returned falsish"));
            }
            return Ok(());
        }
        if obj_kind == ObjKind::ModuleNamespace {
            if is_strict {
                if op_pc != PC_UNKNOWN {
                    self.set_top_frame_pc(op_pc);
                }
                return Err(self.throw_type_error("Cannot assign to read only property of module namespace"));
            }
            return Ok(());
        }
        let obj_flags = self.heap.objects[oid as usize].flags;
        let is_restricted = (obj_flags & (FLAG_NON_EXTENSIBLE | FLAG_FROZEN | FLAG_HAS_OWN_META)) != 0
            || oid == self.global_obj;
        let obj_shape = self.heap.objects[oid as usize].shape;
        let atom = {
            let ic = &self.program.chunks[chunk_idx].prop_ics[ic_idx];
            if !is_restricted {
                // Monomorphic overwrite IC HIT! (ZERO touch to active_frames, ZERO 96B copy!)
                if ic.state == 1 && ic.shape_id == obj_shape {
                    let slot = ic.slot;
                    self.heap.set_slot(oid, slot, val);
                    self.note_proto_mutation(oid);
                    return Ok(());
                }
                // Monomorphic shape-transition IC HIT!
                if ic.state == 2 && ic.shape_id == obj_shape {
                    let target_shape = ic.target_shape_id;
                    let slot = ic.slot;
                    self.heap.objects[oid as usize].shape = target_shape;
                    self.heap.set_slot(oid, slot, val);
                    self.note_proto_mutation(oid);
                    return Ok(());
                }
                // 4-way Polymorphic SetProp IC HIT!
                if ic.state == 4 {
                    let n = ic.pic_len as usize;
                    for i in 0..n {
                        let e = ic.entries[i];
                        if e.shape_id == obj_shape {
                            if e.kind == 2 {
                                self.heap.objects[oid as usize].shape = e.target_shape_id;
                            }
                            self.heap.set_slot(oid, e.slot, val);
                            self.note_proto_mutation(oid);
                            return Ok(());
                        }
                    }
                }
            }
            ic.atom
        };
        // Virtual non-writable `name`/`length` on Closure/BoundFn
        if (atom == atoms::LENGTH || atom == atoms::NAME)
            && matches!(obj_kind, ObjKind::Closure | ObjKind::BoundFn)
            && self.heap.get_own_prop(oid, atom).is_none()
            && !self.heap.accessors.contains_key(&(oid, atom))
            && !builtins::is_virtual_prop_deleted(self, oid, atom)
        {
            if is_strict {
                let p = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{p}'"
                )));
            }
            return Ok(());
        }
        // Check setter accessor
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(setter) = acc.setter {
                if op_pc != PC_UNKNOWN {
                    self.set_top_frame_pc(op_pc);
                }
                self.call_value(setter, obj_val, &[val])?;
                return Ok(());
            }
            if acc.getter.is_some() {
                if is_strict {
                    let p = self.interner.resolve(atom).to_owned();
                    return Err(self.throw_type_error(format!(
                        "Cannot set property '{p}' which has only a getter"
                    )));
                }
                return Ok(());
            }
        }

        if (obj_flags & FLAG_FROZEN) != 0 {
            if is_strict {
                let p = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{p}' of frozen object"
                )));
            }
            return Ok(());
        }

        // Special `array.length = n`
        if atom == atoms::LENGTH && self.heap.objects[oid as usize].kind == ObjKind::Array {
            return self.set_array_length(oid, val);
        }

        if self.is_prop_non_writable(oid, atom) {
            if is_strict {
                let p = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{p}'"
                )));
            }
            return Ok(());
        }

        let has_own = self.heap.shapes.get(obj_shape).lookup(atom).is_some();
        if !has_own && self.interner.resolve(atom).starts_with("__kodra_priv_") {
            if op_pc != PC_UNKNOWN {
                self.set_top_frame_pc(op_pc);
            }
            return Err(self.throw_type_error(
                "Cannot write private member to an object whose class did not declare it",
            ));
        }
        if !has_own && self.is_inherited_prop_non_writable(oid, atom) {
            if is_strict {
                let p = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{p}'"
                )));
            }
            return Ok(());
        }
        // ECMA-262 §10.4.5.5: TypedArray exotic [[Set]] on prototype chain intercepts canonical numeric indices!
        if !has_own {
            let mut cur = self.heap.get_proto(oid);
            let mut depth = 0usize;
            while cur != INVALID_OBJ && depth < 64 {
                if self.heap.objects[cur as usize].kind == ObjKind::TypedArray {
                    let s = self.interner.resolve(atom);
                    let is_canonical_num = s == "-0"
                        || s == "NaN"
                        || s == "Infinity"
                        || s == "-Infinity"
                        || s.parse::<f64>().is_ok_and(|n| {
                            if n.is_nan() {
                                s == "NaN"
                            } else if n == 0.0 {
                                s == "0"
                            } else {
                                n.to_string() == s
                            }
                        });
                    if is_canonical_num {
                        return Ok(());
                    }
                }
                cur = self.heap.get_proto(cur);
                depth += 1;
            }
        }

        if (obj_flags & FLAG_NON_EXTENSIBLE) != 0 {
            if let Some(slot) = self.heap.shapes.get(obj_shape).lookup(atom) {
                self.heap.set_slot(oid, slot, val);
                if oid == self.global_obj {
                    self.set_global(atom, val);
                }
                self.note_proto_mutation(oid);
                return Ok(());
            }
            if is_strict {
                let p = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot add property '{p}', object is not extensible"
                )));
            }
            return Ok(());
        }

        if (atom == atoms::LENGTH || atom == atoms::NAME)
            && builtins::is_virtual_prop_deleted(self, oid, atom)
        {
            builtins::set_prop_attrs(self, oid, atom, true, true, true);
        }
        let (old_shape, new_shape, slot) = self.heap.set_own_prop(oid, atom, val);
        if oid == self.global_obj {
            self.set_global(atom, val);
        }
        self.note_proto_mutation(oid);
        let kind = if old_shape == new_shape { 1u8 } else { 2u8 };
        let ic_mut = &mut self.program.chunks[chunk_idx].prop_ics[ic_idx];
        match ic_mut.state {
            0 => {
                ic_mut.shape_id = old_shape;
                ic_mut.target_shape_id = new_shape;
                ic_mut.slot = slot;
                ic_mut.state = kind;
                ic_mut.pic_len = 1;
                ic_mut.entries[0] = PicEntry {
                    shape_id: old_shape,
                    target_shape_id: new_shape,
                    proto_obj: u32::MAX,
                    slot,
                    kind,
                    _pad: 0,
                };
            }
            1 | 2 if ic_mut.shape_id != old_shape => {
                ic_mut.entries[1] = PicEntry {
                    shape_id: old_shape,
                    target_shape_id: new_shape,
                    proto_obj: u32::MAX,
                    slot,
                    kind,
                    _pad: 0,
                };
                ic_mut.pic_len = 2;
                ic_mut.state = 4;
            }
            4 => {
                let len = ic_mut.pic_len as usize;
                let already = (0..len).any(|i| ic_mut.entries[i].shape_id == old_shape);
                if !already {
                    if len < PIC_MAX {
                        ic_mut.entries[len] = PicEntry {
                            shape_id: old_shape,
                            target_shape_id: new_shape,
                            proto_obj: u32::MAX,
                            slot,
                            kind,
                            _pad: 0,
                        };
                        ic_mut.pic_len = (len + 1) as u8;
                    } else {
                        ic_mut.state = 255;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// ES spec `ArraySetLength` (ECMA-262 §10.4.2.4): validates `uint32` length (throwing
    /// `RangeError` if invalid), caps dense backing at `MAX_DENSE_ARRAY_LEN`, and maintains
    /// `array_sparse_lengths` + sparse own-property truncation without OOM.
    pub fn set_array_length(&mut self, oid: u32, val: Value) -> Result<(), Value> {
        let num = self.try_to_number(val)?;
        if !num.is_finite() || num < 0.0 || num >= 4294967296.0 || num.fract() != 0.0 {
            return Err(self.throw_range_error("Invalid array length"));
        }
        let is_strict = self.is_current_strict();
        let obj = self.heap.objects[oid as usize];
        if (obj.flags & FLAG_FROZEN) != 0 {
            if is_strict {
                return Err(self.throw_type_error("Cannot assign to read only property 'length'"));
            }
            return Ok(());
        }
        if (obj.flags & FLAG_HAS_OWN_META) != 0 {
            if let Some((writable, _, _)) = builtins::get_prop_attrs(self, oid, atoms::LENGTH) {
                if !writable {
                    if is_strict {
                        return Err(self.throw_type_error("Cannot assign to read only property 'length'"));
                    }
                    return Ok(());
                }
            }
        }
        let new_len = num as u32;
        let aid = obj.extra as usize;
        let old_len = self.heap.array_len_u32(aid);

        if new_len < old_len {
            let new_len_usize = new_len as usize;
            if new_len_usize < self.heap.arrays[aid].len() {
                self.heap.arrays[aid].truncate(new_len_usize);
                self.heap.sync_array_header(aid);
            }
            if new_len_usize <= self.heap.arrays[aid].len() {
                if !self.heap.array_sparse_lengths.is_empty() {
                    self.heap.array_sparse_lengths.remove(&(aid as u32));
                }
            } else {
                self.heap.array_sparse_lengths.insert(aid as u32, (new_len, oid));
                self.has_sparse_arrays = 1;
            }
            // Delete any sparse own properties with canonical array index >= new_len
            if self.heap.objects[oid as usize].slot_len > 0 {
                let shape = self.heap.objects[oid as usize].shape;
                let to_delete: Vec<Atom> = self
                    .heap
                    .shapes
                    .get(shape)
                    .prop_order
                    .iter()
                    .copied()
                    .filter(|&a| {
                        parse_canonical_array_index(self.interner.resolve(a))
                            .is_some_and(|idx| idx >= new_len)
                    })
                    .collect();
                for a in to_delete {
                    self.heap.delete_own_prop(oid, a);
                }
            }
        } else if new_len > old_len {
            let new_len_usize = new_len as usize;
            let owned_aid = self.heap.ensure_owned_array_id(oid) as usize;
            if new_len_usize <= MAX_DENSE_ARRAY_LEN {
                self.heap.arrays[owned_aid].resize(new_len_usize, Value::EMPTY);
                self.heap.sync_array_header(owned_aid);
                if !self.heap.array_sparse_lengths.is_empty() {
                    self.heap.array_sparse_lengths.remove(&(owned_aid as u32));
                }
            } else {
                self.heap.array_sparse_lengths.insert(owned_aid as u32, (new_len, oid));
                self.has_sparse_arrays = 1;
            }
        }
        Ok(())
    }

    fn set_array_index(
        &mut self,
        oid: u32,
        aid: usize,
        idx: u32,
        val: Value,
        respect_flags: bool,
    ) -> Result<(), Value> {
        let is_strict = respect_flags && self.is_current_strict();
        let flags = self.heap.objects[oid as usize].flags;
        if respect_flags && (flags & FLAG_FROZEN) != 0 {
            if is_strict {
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{idx}'"
                )));
            }
            return Ok(());
        }
        if respect_flags && (flags & FLAG_HAS_OWN_META) != 0 {
            let mut buf = [0u8; 16];
            let s = format_u32_stack(idx, &mut buf);
            if let Some(atom) = self.interner.lookup(s) {
                if let Some(acc) = self.find_accessor(oid, atom) {
                    if let Some(setter) = acc.setter {
                        self.call_value(setter, Value::from_obj_id(oid), &[val])?;
                        return Ok(());
                    }
                    if acc.getter.is_some() {
                        if is_strict {
                            return Err(self.throw_type_error(format!(
                                "Cannot set property '{idx}' which has only a getter"
                            )));
                        }
                        return Ok(());
                    }
                }
                if let Some((writable, _, _)) = builtins::get_prop_attrs(self, oid, atom) {
                    if !writable {
                        if is_strict {
                            return Err(self.throw_type_error(format!(
                                "Cannot assign to read only property '{idx}'"
                            )));
                        }
                        return Ok(());
                    }
                }
            }
        }
        let u = idx as usize;
        if u < MAX_DENSE_ARRAY_LEN {
            if u < self.heap.arrays[aid].len() {
                if self.heap.arrays[aid][u] == Value::EMPTY && respect_flags {
                    if (flags & FLAG_NON_EXTENSIBLE) != 0 {
                        if is_strict {
                            return Err(self.throw_type_error(format!(
                                "Cannot add property '{idx}', object is not extensible"
                            )));
                        }
                        return Ok(());
                    }
                    let atom = self.u32_key_atom(idx);
                    if let Some(acc) = self.find_accessor(oid, atom) {
                        if let Some(setter) = acc.setter {
                            self.call_value(setter, Value::from_obj_id(oid), &[val])?;
                            return Ok(());
                        }
                        if acc.getter.is_some() {
                            if is_strict {
                                return Err(self.throw_type_error(format!(
                                    "Cannot set property '{idx}' which has only a getter"
                                )));
                            }
                            return Ok(());
                        }
                    }
                    if self.is_inherited_prop_non_writable(oid, atom) {
                        if is_strict {
                            return Err(self.throw_type_error(format!(
                                "Cannot assign to read only property '{idx}'"
                            )));
                        }
                        return Ok(());
                    }
                }
                self.heap.arrays[aid][u] = val;
                return Ok(());
            }
            if respect_flags && (flags & FLAG_NON_EXTENSIBLE) != 0 {
                if is_strict {
                    return Err(self.throw_type_error(format!(
                        "Cannot add property '{idx}', object is not extensible"
                    )));
                }
                return Ok(());
            }
            if respect_flags && (flags & FLAG_HAS_OWN_META) != 0 {
                if let Some((false, _, _)) = builtins::get_prop_attrs(self, oid, atoms::LENGTH) {
                    if is_strict {
                        return Err(self.throw_type_error("Cannot assign to read only property 'length'"));
                    }
                    return Ok(());
                }
            }
            let owned_aid = self.heap.ensure_owned_array_id_with_cap(oid, u + 1) as usize;
            self.heap.arrays[owned_aid].resize(u + 1, Value::EMPTY);
            self.heap.arrays[owned_aid][u] = val;
            self.heap.sync_array_header(owned_aid);
            return Ok(());
        }
        // Huge sparse index (>= MAX_DENSE_ARRAY_LEN and < u32::MAX): store as own property
        // without allocating gigabytes of dense backing memory!
        let mut buf = [0u8; 16];
        let s = format_u32_stack(idx, &mut buf);
        let atom = self.interner.intern(s);
        if respect_flags && (flags & FLAG_NON_EXTENSIBLE) != 0 {
            if self.heap.get_own_prop(oid, atom).is_none() {
                return Ok(());
            }
        }
        self.heap.set_own_prop(oid, atom, val);
        let owned_aid = self.heap.ensure_owned_array_id(oid) as usize;
        let new_len = idx + 1;
        if new_len > self.heap.array_len_u32(owned_aid) {
            self.heap.array_sparse_lengths.insert(owned_aid as u32, (new_len, oid));
            self.has_sparse_arrays = 1;
        }
        self.note_proto_mutation(oid);
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn find_accessor(&self, obj_id: u32, atom: Atom) -> Option<crate::heap::Accessor> {
        if self.heap.accessors.is_empty() {
            return None;
        }
        let check_all = self.heap.accessors.len() != self.heap.accessors_tracked_len;
        if !check_all && (self.heap.accessor_atoms_bloom & (1u64 << (atom.0 & 63))) == 0 {
            return None;
        }
        self.find_accessor_slow(obj_id, atom, check_all)
    }

    #[cold]
    #[inline(never)]
    fn find_accessor_slow(
        &self,
        obj_id: u32,
        atom: Atom,
        check_all: bool,
    ) -> Option<crate::heap::Accessor> {
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let shape_id = self.heap.objects[cur as usize].shape;
            let shape = self.heap.shapes.get(shape_id);
            if check_all || shape.has_own_accessor {
                if let Some(acc) = self.heap.accessors.get(&(cur, atom)) {
                    return Some(acc.clone());
                }
            }
            if shape.lookup(atom).is_some() {
                return None;
            }
            cur = shape.proto;
            depth += 1;
        }
        None
    }

    pub fn get_elem(&mut self, obj_val: Value, key_val: Value) -> Result<Value, Value> {
        if obj_val.is_nullish() {
            return Err(self.throw_type_error("Cannot read properties of null/undefined"));
        }
        if let Some(oid) = obj_val.as_obj_id() {
            let kind = self.heap.objects[oid as usize].kind;
            if kind == ObjKind::Proxy {
                return crate::proxy_reflect::proxy_get(self, oid, key_val, obj_val);
            }
            if kind == ObjKind::TypedArray && !key_val.is_sym() {
                if let Some(v) = crate::typed_array::get_typed_array_elem(self, oid, key_val)? {
                    return Ok(v);
                }
            }
            if kind == ObjKind::ModuleNamespace && !key_val.is_sym() {
                let atom = if let Some(sid) = key_val.as_str_id() {
                    self.str_id_to_atom(sid)
                } else {
                    let ks = self.val_to_rust_string(key_val);
                    self.interner.intern(&ks)
                };
                return crate::modules::module_ns_get(self, oid, atom);
            }
        }
        if let Some(sym_id) = key_val.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            if let Some(oid) = obj_val.as_obj_id() {
                if let Some(acc) = self.find_accessor(oid, atom) {
                    if let Some(getter) = acc.getter {
                        return self.call_value(getter, obj_val, &[]);
                    }
                    return Ok(Value::UNDEFINED);
                }
                if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atom) {
                    return Ok(v);
                }
                return Ok(Value::UNDEFINED);
            }
            return self.get_prim_prop(obj_val, atom);
        }
        if let Some(oid) = obj_val.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            let mut cached_str_atom: Option<Atom> = None;
            // Fast path for Plain object indexed by string key (`obj[str_key]` — zero String alloc, zero intern!)
            if obj.kind == ObjKind::Plain && (obj.flags & FLAG_HAS_OWN_META) == 0 {
                if let Some(sid) = key_val.as_str_id() {
                    let shape = obj.shape;
                    let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & REFLECT_SLOT_CACHE_MASK) as usize;
                    let gc_gen = self.heap.total_gc_runs as u32;
                    let e = self.reflect_slot_cache[idx];
                    if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                        let slot = e.3 as usize;
                        return Ok(if slot < INLINE_SLOTS {
                            obj.inline_slots[slot]
                        } else {
                            self.heap.overflow_slots[obj.overflow as usize][slot - INLINE_SLOTS]
                        });
                    }
                    let atom = self.str_id_to_atom(sid);
                    if let Some(slot) = self.heap.shapes.get(shape).lookup(atom) {
                        self.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                        return Ok(self.heap.get_slot(oid, slot));
                    }
                    cached_str_atom = Some(atom);
                }
            }
            if obj.kind == ObjKind::Array {
                let aid = obj.extra as usize;
                if let Some(idx) = key_val.as_int() {
                    if idx >= 0 {
                        let u = idx as usize;
                        let arr = &self.heap.arrays[aid];
                        if u < arr.len() && arr[u] != Value::EMPTY {
                            return Ok(arr[u]);
                        }
                        let atom = self.u32_key_atom(idx as u32);
                        if let Some(acc) = self.find_accessor(oid, atom) {
                            if let Some(getter) = acc.getter {
                                return self.call_value(getter, obj_val, &[]);
                            }
                            return Ok(Value::UNDEFINED);
                        }
                        return Ok(self
                            .heap
                            .get_prop_chain(oid, atom)
                            .map(|(v, _, _)| v)
                            .unwrap_or(Value::UNDEFINED));
                    }
                } else if let Some(f) = key_val.as_f64() {
                    if f >= 0.0 && f.fract() == 0.0 && f < (u32::MAX as f64) {
                        let u = f as usize;
                        let arr = &self.heap.arrays[aid];
                        if u < arr.len() && arr[u] != Value::EMPTY {
                            return Ok(arr[u]);
                        }
                        let atom = self.u32_key_atom(f as u32);
                        if let Some(acc) = self.find_accessor(oid, atom) {
                            if let Some(getter) = acc.getter {
                                return self.call_value(getter, obj_val, &[]);
                            }
                            return Ok(Value::UNDEFINED);
                        }
                        return Ok(self
                            .heap
                            .get_prop_chain(oid, atom)
                            .map(|(v, _, _)| v)
                            .unwrap_or(Value::UNDEFINED));
                    }
                }
            }
            let atom = if let Some(a) = cached_str_atom {
                a
            } else if let Some(sid) = key_val.as_str_id() {
                if obj.kind == ObjKind::Array {
                    let aid = obj.extra as usize;
                    if let Some(idx) = parse_canonical_array_index(self.heap.str_ref(sid)) {
                        let arr = &self.heap.arrays[aid];
                        if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                            return Ok(arr[idx as usize]);
                        }
                    }
                }
                self.str_id_to_atom(sid)
            } else {
                let key_str = self.val_to_rust_string(key_val);
                if obj.kind == ObjKind::Array {
                    let aid = obj.extra as usize;
                    if let Some(idx) = parse_canonical_array_index(&key_str) {
                        let arr = &self.heap.arrays[aid];
                        if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                            return Ok(arr[idx as usize]);
                        }
                    }
                }
                self.interner.intern(&key_str)
            };
            if atom == atoms::LENGTH && obj.kind == ObjKind::Array {
                return Ok(self.heap.array_len_value(obj.extra as usize));
            }
            if (atom == atoms::LENGTH || atom == atoms::NAME)
                && matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn)
                && self.heap.get_own_prop(oid, atom).is_none()
                && !self.heap.accessors.contains_key(&(oid, atom))
                && !builtins::is_virtual_prop_deleted(self, oid, atom)
            {
                if atom == atoms::LENGTH {
                    return Ok(Value::from_int(builtins::fn_length_of_obj(self, oid)));
                } else {
                    let s = builtins::fn_name_of_obj(self, oid);
                    return Ok(Value::from_str_id(self.heap.alloc_string(s)));
                }
            }
            if let Some(acc) = self.find_accessor(oid, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, obj_val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if let Some(sid) = obj_val.as_str_id() {
            if let Some(idx) = key_val.as_int() {
                if idx >= 0 {
                    let u = idx as usize;
                    let js = &self.heap.strings[sid as usize];
                    if js.is_ascii_fast() {
                        let bytes = js.as_bytes();
                        if u < bytes.len() {
                            let b = unsafe { *bytes.get_unchecked(u) };
                            return Ok(Value::from_str_id(self.heap.ascii_char_sids[b as usize]));
                        }
                        return Ok(Value::UNDEFINED);
                    }
                    let s = js.as_str();
                    if let Some(ch) = s.chars().nth(u) {
                        let mut buf = [0u8; 4];
                        let cs = ch.encode_utf8(&mut buf);
                        return Ok(Value::from_str_id(self.heap.alloc_str(cs)));
                    }
                }
                return Ok(Value::UNDEFINED);
            }
            let (opt_idx, atom) = if let Some(ksid) = key_val.as_str_id() {
                let idx = parse_canonical_array_index(self.heap.str_ref(ksid));
                let a = if idx.is_some() {
                    atoms::EMPTY
                } else {
                    self.str_id_to_atom(ksid)
                };
                (idx, a)
            } else {
                let key_str = self.val_to_rust_string(key_val);
                let idx = parse_canonical_array_index(&key_str);
                let a = if idx.is_some() {
                    atoms::EMPTY
                } else {
                    self.interner.intern(&key_str)
                };
                (idx, a)
            };
            if let Some(idx) = opt_idx {
                let u = idx as usize;
                let js = &self.heap.strings[sid as usize];
                if js.is_ascii_fast() {
                    let bytes = js.as_bytes();
                    if u < bytes.len() {
                        let b = unsafe { *bytes.get_unchecked(u) };
                        return Ok(Value::from_str_id(self.heap.ascii_char_sids[b as usize]));
                    }
                    return Ok(Value::UNDEFINED);
                }
                let s = js.as_str();
                if let Some(ch) = s.chars().nth(u) {
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    return Ok(Value::from_str_id(self.heap.alloc_str(cs)));
                }
                let fallback_atom = if let Some(ksid) = key_val.as_str_id() {
                    self.str_id_to_atom(ksid)
                } else {
                    self.u32_key_atom(idx)
                };
                return self.get_prim_prop(obj_val, fallback_atom);
            }
            return self.get_prim_prop(obj_val, atom);
        }
        let atom = if let Some(ksid) = key_val.as_str_id() {
            self.str_id_to_atom(ksid)
        } else {
            let key_str = self.val_to_rust_string(key_val);
            self.interner.intern(&key_str)
        };
        self.get_prim_prop(obj_val, atom)
    }

    pub fn set_elem(&mut self, obj_val: Value, key_val: Value, val: Value) -> Result<(), Value> {
        let is_strict = self.is_current_strict();
        let Some(oid) = obj_val.as_obj_id() else {
            let atom = if let Some(sym_id) = key_val.as_sym_id() {
                self.symbol_key_atom(sym_id)
            } else if let Some(ksid) = key_val.as_str_id() {
                self.str_id_to_atom(ksid)
            } else {
                let ks = self.val_to_rust_string(key_val);
                self.interner.intern(&ks)
            };
            return self.set_prim_prop(obj_val, atom, val, is_strict);
        };
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Proxy {
            let ok = crate::proxy_reflect::proxy_set(self, oid, key_val, val, obj_val)?;
            if !ok && is_strict {
                return Err(self.throw_type_error("'set' on proxy returned falsish"));
            }
            return Ok(());
        }
        if obj.kind == ObjKind::TypedArray && !key_val.is_sym() {
            if crate::typed_array::set_typed_array_elem(self, oid, key_val, val)? {
                return Ok(());
            }
        }
        if obj.kind == ObjKind::ModuleNamespace {
            if is_strict {
                return Err(self.throw_type_error("Cannot assign to read only property of module namespace"));
            }
            return Ok(());
        }
        let flags = obj.flags;

        if let Some(sym_id) = key_val.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            if let Some(acc) = self.find_accessor(oid, atom) {
                if let Some(setter) = acc.setter {
                    self.call_value(setter, obj_val, &[val])?;
                    return Ok(());
                }
                if acc.getter.is_some() {
                    if is_strict {
                        return Err(self.throw_type_error("Cannot set property which has only a getter"));
                    }
                    return Ok(());
                }
            }
            if (flags & FLAG_FROZEN) != 0 || self.is_prop_non_writable(oid, atom) {
                if is_strict {
                    return Err(self.throw_type_error("Cannot assign to read only property"));
                }
                return Ok(());
            }
            let has_own = self.heap.get_own_prop(oid, atom).is_some();
            if !has_own && self.is_inherited_prop_non_writable(oid, atom) {
                if is_strict {
                    return Err(self.throw_type_error("Cannot assign to read only property"));
                }
                return Ok(());
            }
            if (flags & FLAG_NON_EXTENSIBLE) != 0 && !has_own {
                if is_strict {
                    return Err(self.throw_type_error("Cannot add property, object is not extensible"));
                }
                return Ok(());
            }
            self.heap.set_own_prop(oid, atom, val);
            self.note_proto_mutation(oid);
            return Ok(());
        }

        let mut cached_str_atom: Option<Atom> = None;
        if obj.kind == ObjKind::Plain
            && (flags & (FLAG_HAS_OWN_META | FLAG_SEALED | FLAG_FROZEN)) == 0
            && oid != self.global_obj
        {
            if let Some(sid) = key_val.as_str_id() {
                let shape = obj.shape;
                let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & REFLECT_SLOT_CACHE_MASK) as usize;
                let gc_gen = self.heap.total_gc_runs as u32;
                let e = self.reflect_slot_cache[idx];
                let slot_opt = if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                    Some(e.3)
                } else {
                    let atom = self.str_id_to_atom(sid);
                    cached_str_atom = Some(atom);
                    let found = self.heap.shapes.get(shape).lookup(atom);
                    if let Some(slot) = found {
                        self.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                    }
                    found
                };
                if let Some(slot) = slot_opt {
                    self.heap.set_slot(oid, slot, val);
                    if (flags & FLAG_IS_PROTO) != 0 {
                        self.bump_proto_epoch();
                    }
                    return Ok(());
                }
            }
        }

        if obj.kind == ObjKind::Array {
            let aid = obj.extra as usize;
            if let Some(idx) = key_val.as_int() {
                if idx >= 0 {
                    return self.set_array_index(oid, aid, idx as u32, val, true);
                }
            } else if let Some(f) = key_val.as_f64() {
                if f >= 0.0 && f.fract() == 0.0 && f < (u32::MAX as f64) {
                    return self.set_array_index(oid, aid, f as u32, val, true);
                }
            }
        }

        let atom = if let Some(a) = cached_str_atom {
            a
        } else if let Some(sid) = key_val.as_str_id() {
            if obj.kind == ObjKind::Array {
                let ks = self.heap.str_ref(sid);
                if ks == "length" {
                    return self.set_array_length(oid, val);
                }
                if let Some(idx) = parse_canonical_array_index(ks) {
                    return self.set_array_index(oid, obj.extra as usize, idx, val, true);
                }
            }
            self.str_id_to_atom(sid)
        } else {
            let key_str = self.val_to_rust_string(key_val);
            if obj.kind == ObjKind::Array {
                if key_str == "length" {
                    return self.set_array_length(oid, val);
                }
                if let Some(idx) = parse_canonical_array_index(&key_str) {
                    return self.set_array_index(oid, obj.extra as usize, idx, val, true);
                }
            }
            self.interner.intern(&key_str)
        };
        if (atom == atoms::LENGTH || atom == atoms::NAME)
            && matches!(obj.kind, ObjKind::Closure | ObjKind::BoundFn)
            && self.heap.get_own_prop(oid, atom).is_none()
            && !self.heap.accessors.contains_key(&(oid, atom))
            && !builtins::is_virtual_prop_deleted(self, oid, atom)
        {
            if is_strict {
                let key_str = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{key_str}'"
                )));
            }
            return Ok(());
        }
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(setter) = acc.setter {
                self.call_value(setter, obj_val, &[val])?;
                return Ok(());
            }
            if acc.getter.is_some() {
                if is_strict {
                    let key_str = self.interner.resolve(atom).to_owned();
                    return Err(self.throw_type_error(format!(
                        "Cannot set property '{key_str}' which has only a getter"
                    )));
                }
                return Ok(());
            }
        }
        if (flags & FLAG_FROZEN) != 0 || self.is_prop_non_writable(oid, atom) {
            if is_strict {
                let key_str = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{key_str}'"
                )));
            }
            return Ok(());
        }
        let has_own = self.heap.get_own_prop(oid, atom).is_some();
        if !has_own && self.is_inherited_prop_non_writable(oid, atom) {
            if is_strict {
                let key_str = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot assign to read only property '{key_str}'"
                )));
            }
            return Ok(());
        }
        if (flags & FLAG_NON_EXTENSIBLE) != 0 && !has_own {
            if is_strict {
                let key_str = self.interner.resolve(atom).to_owned();
                return Err(self.throw_type_error(format!(
                    "Cannot add property '{key_str}', object is not extensible"
                )));
            }
            return Ok(());
        }
        if (atom == atoms::LENGTH || atom == atoms::NAME)
            && builtins::is_virtual_prop_deleted(self, oid, atom)
        {
            builtins::set_prop_attrs(self, oid, atom, true, true, true);
        }
        self.heap.set_own_prop(oid, atom, val);
        if oid == self.global_obj {
            self.set_global(atom, val);
        }
        self.note_proto_mutation(oid);
        Ok(())
    }

    /// Define an own computed property (used by `{ [key]: val }` and computed class fields).
    pub fn define_elem(&mut self, obj_val: Value, key_val: Value, val: Value) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot define property on non-object"));
        };
        let key_prim = if key_val.is_obj() {
            let (atom, _) = self.to_prop_key_for_method(key_val)?;
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::Array {
                let key_str = self.interner.resolve(atom).to_owned();
                if key_str == "length" {
                    return self.set_array_length(oid, val);
                }
                if let Some(idx) = parse_canonical_array_index(&key_str) {
                    return self.set_array_index(oid, obj.extra as usize, idx, val, false);
                }
            }
            if !self.heap.accessors.is_empty() && self.heap.remove_accessor(oid, atom).is_some() {
                self.heap.maybe_clear_obj_accessor(oid);
            }
            self.heap.set_own_prop(oid, atom, val);
            if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
                builtins::set_prop_attrs(self, oid, atom, true, true, true);
            }
            self.note_proto_mutation(oid);
            return Ok(());
        } else {
            key_val
        };
        if let Some(sym_id) = key_prim.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            if !self.heap.accessors.is_empty() && self.heap.remove_accessor(oid, atom).is_some() {
                self.heap.maybe_clear_obj_accessor(oid);
            }
            self.heap.set_own_prop(oid, atom, val);
            if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
                builtins::set_prop_attrs(self, oid, atom, true, true, true);
            }
            self.note_proto_mutation(oid);
            return Ok(());
        }
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let aid = obj.extra as usize;
            if let Some(idx) = key_prim.as_int() {
                if idx >= 0 {
                    return self.set_array_index(oid, aid, idx as u32, val, false);
                }
            } else if let Some(f) = key_prim.as_f64() {
                if f >= 0.0 && f.fract() == 0.0 && f < (u32::MAX as f64) {
                    return self.set_array_index(oid, aid, f as u32, val, false);
                }
            }
        }
        let atom = if let Some(sid) = key_prim.as_str_id() {
            if obj.kind == ObjKind::Array {
                let ks = self.heap.str_ref(sid);
                if ks == "length" {
                    return self.set_array_length(oid, val);
                }
                if let Some(idx) = parse_canonical_array_index(ks) {
                    return self.set_array_index(oid, obj.extra as usize, idx, val, false);
                }
            }
            self.str_id_to_atom(sid)
        } else {
            let key_str = self.val_to_rust_string(key_prim);
            if obj.kind == ObjKind::Array {
                if key_str == "length" {
                    return self.set_array_length(oid, val);
                }
                if let Some(idx) = parse_canonical_array_index(&key_str) {
                    return self.set_array_index(oid, obj.extra as usize, idx, val, false);
                }
            }
            self.interner.intern(&key_str)
        };
        if !self.heap.accessors.is_empty() && self.heap.remove_accessor(oid, atom).is_some() {
            self.heap.maybe_clear_obj_accessor(oid);
        }
        self.heap.set_own_prop(oid, atom, val);
        if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
            builtins::set_prop_attrs(self, oid, atom, true, true, true);
        }
        self.note_proto_mutation(oid);
        Ok(())
    }

    /// Sound conservative liveness check for `Op::Mul tmp, a, b; Op::Mod dst, tmp, m` fusion:
    /// returns a non-null pointer iff at least one instruction in `chunk_idx` can safely fuse `(a * b) % m`.
    #[inline(always)]
    fn get_or_compute_mul_mod_fuse(&mut self, chunk_idx: usize) -> *const u8 {
        if let Some(Some(v)) = self.mul_mod_fuse.get(chunk_idx) {
            return if v.is_empty() { std::ptr::null() } else { v.as_ptr() };
        }
        self.compute_mul_mod_fuse_cold(chunk_idx)
    }

    #[cold]
    #[inline(never)]
    fn compute_mul_mod_fuse_cold(&mut self, chunk_idx: usize) -> *const u8 {
        if chunk_idx >= self.mul_mod_fuse.len() {
            self.mul_mod_fuse.resize(self.program.chunks.len(), None);
        }
        if let Some(ref v) = self.mul_mod_fuse[chunk_idx] {
            return if v.is_empty() { std::ptr::null() } else { v.as_ptr() };
        }
        let code = &self.program.chunks[chunk_idx].code;
        let n = code.len();
        let has_candidate = n >= 2
            && !code
                .iter()
                .any(|ins| matches!(ins.op, Op::PushHandler | Op::CreateClosure))
            && (0..n - 1).any(|i| {
                code[i].op == Op::Mul
                    && code[i + 1].op == Op::Mod
                    && code[i + 1].a == code[i].dst
                    && code[i + 1].b != code[i].dst
            });
        if !has_candidate {
            self.mul_mod_fuse[chunk_idx] = Some(Vec::new());
            return std::ptr::null();
        }
        // Mark all jump targets so we never fuse across a branch landing directly on `Op::Mod`.
        let mut is_target = vec![false; n];
        for ins in code {
            let tgt = match ins.op {
                Op::Jump | Op::JumpIfFalse | Op::JumpIfTrue | Op::JumpIfNullish
                | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
                Op::LtJumpFalse | Op::LteJumpFalse | Op::GtJumpFalse | Op::GteJumpFalse
                | Op::StrictEqJumpFalse | Op::StrictNeqJumpFalse => Some(ins.b as usize),
                _ => None,
            };
            if let Some(t) = tgt {
                if t < n {
                    is_target[t] = true;
                }
            }
        }
        let mut flags = vec![0u8; n];
        let mut any = false;
        for i in 0..n - 1 {
            let m_ins = code[i];
            let mod_ins = code[i + 1];
            if m_ins.op == Op::Mul
                && mod_ins.op == Op::Mod
                && mod_ins.a == m_ins.dst
                && mod_ins.b != m_ins.dst
                && !is_target[i + 1]
            {
                let tmp = m_ins.dst;
                let dead = mod_ins.dst == tmp || is_reg_dead_from(code, i + 2, tmp);
                if dead {
                    flags[i] = 1;
                    any = true;
                }
            }
        }
        if !any {
            self.mul_mod_fuse[chunk_idx] = Some(Vec::new());
            return std::ptr::null();
        }
        let ptr = flags.as_ptr();
        self.mul_mod_fuse[chunk_idx] = Some(flags);
        ptr
    }

    /// Cold helper for calls with >4 args so `exec_loop` keeps a compact stack frame for deep recursion.
    #[cold]
    #[inline(never)]
    fn call_many_args(
        &mut self,
        callee: Value,
        this_val: Value,
        arg_start: usize,
        argc: usize,
    ) -> Result<Value, Value> {
        if argc <= 8 {
            let mut small_args = [Value::UNDEFINED; 8];
            small_args[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
            self.call_value(callee, this_val, &small_args[..argc])
        } else {
            let vec_args = self.regs[arg_start..arg_start + argc].to_vec();
            self.call_value(callee, this_val, &vec_args)
        }
    }

    pub fn call_value(&mut self, callee: Value, this_val: Value, args: &[Value]) -> Result<Value, Value> {
        let Some(oid) = callee.as_obj_id() else {
            return Err(self.throw_type_error(format!(
                "{} is not a function",
                self.val_to_rust_string(callee)
            )));
        };
        let (kind, extra) = {
            let obj = &self.heap.objects[oid as usize];
            (obj.kind, obj.extra)
        };
        match kind {
            ObjKind::Closure => self.call_closure(oid, this_val, args),
            ObjKind::NativeFn => {
                let func = self.heap.native_fns[extra as usize].func;
                let prev_nt = self.current_new_target;
                self.current_new_target = Value::UNDEFINED;
                self.native_depth += 1;
                let out = func(self, this_val, args);
                self.native_depth -= 1;
                self.current_new_target = prev_nt;
                self.post_native_sandbox_check(out)
            }
            ObjKind::BoundFn => {
                let idx = extra as usize;
                let target = self.heap.bound_fns[idx].target;
                let bound_this = self.heap.bound_fns[idx].bound_this;
                if self.heap.bound_fns[idx].bound_args.is_empty() {
                    let (t_kind, t_extra) = {
                        let t_obj = &self.heap.objects[target as usize];
                        (t_obj.kind, t_obj.extra)
                    };
                    if t_kind == ObjKind::NativeFn {
                        let func = self.heap.native_fns[t_extra as usize].func;
                        let prev_nt = self.current_new_target;
                        self.current_new_target = Value::UNDEFINED;
                        self.native_depth += 1;
                        let out = func(self, bound_this, args);
                        self.native_depth -= 1;
                        self.current_new_target = prev_nt;
                        self.post_native_sandbox_check(out)
                    } else {
                        self.call_value(Value::from_obj_id(target), bound_this, args)
                    }
                } else {
                    let mut combined = self.heap.bound_fns[idx].bound_args.clone();
                    combined.extend_from_slice(args);
                    self.call_value(Value::from_obj_id(target), bound_this, &combined)
                }
            }
            ObjKind::Proxy => crate::proxy_reflect::proxy_apply(self, oid, this_val, args),
            _ => Err(self.throw_type_error("Value is not a function")),
        }
    }

    pub(crate) fn is_native_constructor(&self, oid: u32) -> bool {
        if oid == self.heap.function_proto {
            return false;
        }
        let v = Value::from_obj_id(oid);
        if let Some(proxy_atom) = self.interner.lookup("Proxy") {
            if self.get_global(proxy_atom) == Some(v) {
                return true;
            }
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::NativeFn
                && self.heap.native_fns[obj.extra as usize].name == proxy_atom
            {
                return true;
            }
        }
        if self.heap.accessors.contains_key(&(oid, atoms::PROTOTYPE)) {
            return true;
        }
        self.heap.get_own_prop(oid, atoms::PROTOTYPE).is_some()
            && matches!(
                builtins::get_prop_attrs(self, oid, atoms::PROTOTYPE),
                Some((false, false, false))
            )
    }

    pub(crate) fn is_constructor(&self, v: Value) -> bool {
        self.is_constructor_depth(v, 0)
    }

    fn is_constructor_depth(&self, v: Value, depth: usize) -> bool {
        if depth > 64 {
            return false;
        }
        let Some(oid) = v.as_obj_id() else {
            return false;
        };
        let obj = self.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::Closure => {
                let cid = obj.extra as usize;
                let cidx = self.heap.closures[cid].chunk_idx as usize;
                let ch = &self.program.chunks[cidx];
                !ch.is_generator && !ch.is_arrow && !ch.is_async && !ch.is_method
            }
            ObjKind::BoundFn => {
                let target = self.heap.bound_fns[obj.extra as usize].target;
                target != INVALID_OBJ
                    && self.is_constructor_depth(Value::from_obj_id(target), depth + 1)
            }
            ObjKind::Proxy => {
                let p = &self.heap.proxies[obj.extra as usize];
                !p.revoked
                    && p.target != INVALID_OBJ
                    && self.is_constructor_depth(Value::from_obj_id(p.target), depth + 1)
            }
            ObjKind::NativeFn => self.is_native_constructor(oid),
            _ => false,
        }
    }

    pub fn construct_value(&mut self, callee: Value, args: &[Value]) -> Result<Value, Value> {
        self.construct_value_with_new_target(callee, args, callee)
    }

    pub fn construct_value_with_new_target(
        &mut self,
        callee: Value,
        args: &[Value],
        new_target: Value,
    ) -> Result<Value, Value> {
        let Some(oid) = callee.as_obj_id() else {
            return Err(self.throw_type_error("Constructor is not a function"));
        };
        let obj = self.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::NativeFn => {
                if !self.is_native_constructor(oid) {
                    return Err(self.throw_type_error("Value is not a constructor"));
                }
                if self.get_global(atoms::SYMBOL) == Some(callee)
                    || self
                        .interner
                        .lookup("BigInt")
                        .and_then(|a| self.get_global(a))
                        == Some(callee)
                {
                    return Err(self.throw_type_error("Value is not a constructor"));
                }
                let func = self.heap.native_fns[obj.extra as usize].func;
                let prev_nt = self.current_new_target;
                self.current_new_target = new_target;
                self.native_depth += 1;
                let out = func(self, Value::UNDEFINED, args);
                self.native_depth -= 1;
                self.current_new_target = prev_nt;
                let out = self.post_native_sandbox_check(out)?;
                // Auto-propagate `newTarget.prototype` for native constructors that didn't customize proto
                // (e.g. TypedArray, ArrayBuffer, SharedArrayBuffer, DataView, RegExp, WeakMap/Set/Ref).
                if new_target != callee {
                    if let (Some(ret_oid), Some(nt_oid)) = (out.as_obj_id(), new_target.as_obj_id())
                    {
                        let callee_def_proto = self
                            .heap
                            .get_own_prop(oid, atoms::PROTOTYPE)
                            .and_then(Value::as_obj_id);
                        if callee_def_proto.is_some_and(|dp| self.heap.get_proto(ret_oid) == dp) {
                            let nt_proto_val = self.get_prop_atom_plain(nt_oid, atoms::PROTOTYPE)?;
                            if let Some(nt_proto) = nt_proto_val.as_obj_id() {
                                self.heap.mark_as_proto(nt_proto);
                                self.heap.set_proto(ret_oid, nt_proto);
                            }
                        }
                    }
                }
                Ok(out)
            }
            ObjKind::BoundFn => {
                let idx = obj.extra as usize;
                let target = self.heap.bound_fns[idx].target;
                let target_val = Value::from_obj_id(target);
                if !self.is_constructor(target_val) {
                    return Err(self.throw_type_error("Not a constructor"));
                }
                let nt = if new_target == callee { target_val } else { new_target };
                if self.heap.bound_fns[idx].bound_args.is_empty() {
                    self.construct_value_with_new_target(target_val, args, nt)
                } else {
                    let mut combined = self.heap.bound_fns[idx].bound_args.clone();
                    combined.extend_from_slice(args);
                    self.construct_value_with_new_target(target_val, &combined, nt)
                }
            }
            ObjKind::Closure => {
                let cid = obj.extra as usize;
                let cidx = self.heap.closures[cid].chunk_idx as usize;
                let (is_bad, is_derived) = {
                    let ch = &self.program.chunks[cidx];
                    (
                        ch.is_generator || ch.is_arrow || ch.is_async || ch.is_method,
                        ch.is_derived_ctor,
                    )
                };
                if is_bad {
                    return Err(self.throw_type_error("Value is not a constructor"));
                }
                let prev_nt = self.current_new_target;
                self.current_new_target = new_target;
                if is_derived {
                    // Derived class constructor starts with uninitialized `this` (`Value::EMPTY`)
                    let res = self.call_closure_with_flags(oid, Value::EMPTY, args, FRAME_CONSTRUCT);
                    self.current_new_target = prev_nt;
                    return res;
                }
                // OrdinaryCreateFromConstructor(newTarget, fallbackProto)
                let proto = if let Some(nt_oid) = new_target.as_obj_id() {
                    let pv = self.get_prop_atom_plain(nt_oid, atoms::PROTOTYPE);
                    match pv {
                        Ok(v) => v.as_obj_id().unwrap_or(self.heap.object_proto),
                        Err(e) => {
                            self.current_new_target = prev_nt;
                            return Err(e);
                        }
                    }
                } else {
                    self.heap
                        .get_own_prop(oid, atoms::PROTOTYPE)
                        .and_then(Value::as_obj_id)
                        .unwrap_or(self.heap.object_proto)
                };
                self.heap.mark_as_proto(proto);
                let shape = self.heap.shapes.root_for_proto(proto);
                let instance = self.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
                let inst_val = Value::from_obj_id(instance);
                let ret = self.call_closure_with_flags(oid, inst_val, args, FRAME_CONSTRUCT);
                self.current_new_target = prev_nt;
                let ret = ret?;
                if ret.is_obj() {
                    Ok(ret)
                } else {
                    Ok(inst_val)
                }
            }
            ObjKind::Proxy => crate::proxy_reflect::proxy_construct(self, oid, args, new_target),
            _ => Err(self.throw_type_error("Not a constructor")),
        }
    }

    fn get_prop_atom_plain(&mut self, oid: u32, atom: Atom) -> Result<Value, Value> {
        let obj_kind = self.heap.objects[oid as usize].kind;
        if obj_kind == ObjKind::Proxy {
            let kv = self.atom_to_str_val(atom);
            return crate::proxy_reflect::proxy_get(self, oid, kv, Value::from_obj_id(oid));
        }
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(getter) = acc.getter {
                return self.call_value(getter, Value::from_obj_id(oid), &[]);
            }
            return Ok(Value::UNDEFINED);
        }
        Ok(self
            .heap
            .get_prop_chain(oid, atom)
            .map(|(v, _, _)| v)
            .unwrap_or(Value::UNDEFINED))
    }

    /// Deoptimization trampoline entry called by `kodra-jit`: temporarily replaces the top
    /// `FRAME_JIT` frame for `chunk_idx` so interpreter fallback never produces duplicate frames,
    /// records `jit_deopts` stats & optional trace events, and runs the closure cleanly.
    pub fn deopt_run_closure(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
        reason: &'static str,
    ) -> Result<Value, Value> {
        self.jit_stats.jit_deopts += 1;
        if self.trace_jit || self.trace_jit_stderr {
            let ev = self.make_jit_trace_event(chunk_idx, 0, JitTraceOutcome::Deopt(reason));
            self.record_jit_trace(ev);
        }
        let popped = if self
            .active_frames
            .last()
            .is_some_and(|f| (f.flags & FRAME_JIT) != 0 && f.chunk_idx as usize == chunk_idx)
        {
            self.active_frames.pop()
        } else {
            None
        };
        let res = self.call_closure(closure_obj, this_val, args);
        if let Some(frame) = popped {
            self.active_frames.push(frame);
        }
        res
    }

    /// Direct inline JIT-first closure dispatch used by `proxy_reflect.rs` and `jit_call_at`
    /// (skips `call_closure` -> `call_closure_with_flags` indirection without inflating `exec_loop`).
    #[inline(always)]
    pub(crate) fn call_closure_fast(
        &mut self,
        closure_obj: u32,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, Value> {
        if self.call_depth >= self.effective_max_call_depth {
            return Err(self.throw_stack_overflow_cold());
        }
        if self.interrupt_word_fast() != 0 {
            self.poll_budget_tick_cold()?;
        }
        let cid = unsafe { self.heap.objects.get_unchecked(closure_obj as usize).extra as usize };
        let chunk_idx = unsafe { self.heap.closures.get_unchecked(cid).chunk_idx as usize };
        let (is_class_ctor, is_strict, is_arrow, is_async_fn) = {
            let ch = &self.program.chunks[chunk_idx];
            (
                ch.is_class_ctor,
                ch.is_strict,
                ch.is_arrow,
                ch.is_async && !ch.is_generator,
            )
        };
        if is_class_ctor {
            return Err(self.throw_type_error("Class constructor cannot be invoked without 'new'"));
        }
        let this_val = if !is_strict && !is_arrow && !this_val.is_obj() {
            if this_val.is_nullish() {
                Value::from_obj_id(self.global_obj)
            } else {
                builtins::box_primitive_obj(self, this_val)?
            }
        } else {
            this_val
        };
        let prev_nt = self.current_new_target;
        self.current_new_target = Value::UNDEFINED;
        let out = if self.jit_enabled && !self.should_skip_jit_for_heap_limit(chunk_idx) {
            if is_async_fn {
                if let Some(r) = self.try_run_async_jit_initial(
                    closure_obj,
                    cid,
                    chunk_idx,
                    this_val,
                    args,
                    0,
                ) {
                    self.current_new_target = prev_nt;
                    return r;
                }
            }
            if args.len() == 1 {
                if let Some(fn1) = self.jit_fn1_entries[chunk_idx] {
                    let r = self.invoke_jit_fn1(fn1, closure_obj, cid, chunk_idx, this_val, args[0]);
                    self.current_new_target = prev_nt;
                    return r;
                }
            } else if args.len() == 2 {
                if let Some(cmp2) = self.jit_cmp2_entries[chunk_idx] {
                    let r = self.invoke_jit_cmp2(
                        cmp2,
                        closure_obj,
                        cid,
                        chunk_idx,
                        this_val,
                        args[0],
                        args[1],
                    );
                    self.current_new_target = prev_nt;
                    return r;
                }
            }
            if let Some(jit_fn) = self.jit_entries[chunk_idx] {
                let r = self.invoke_jit(jit_fn, closure_obj, cid, chunk_idx, this_val, args);
                self.current_new_target = prev_nt;
                return r;
            }
            if let Some((_, osr_fn)) = self.jit_osr_entries[chunk_idx] {
                if let Some(res) =
                    self.invoke_jit_osr_entry0(osr_fn, closure_obj, cid, chunk_idx, this_val, args)
                {
                    self.current_new_target = prev_nt;
                    return res;
                }
            }
            self.call_closure_with_flags(closure_obj, this_val, args, 0)
        } else {
            self.call_closure_with_flags(closure_obj, this_val, args, 0)
        };
        self.current_new_target = prev_nt;
        out
    }

    #[inline(always)]
    fn chunk_jit_profile(&mut self, chunk_idx: usize) -> u8 {
        if chunk_idx < self.chunk_jit_profile.len() {
            let p = self.chunk_jit_profile[chunk_idx];
            if p != JIT_PROF_UNKNOWN {
                return p;
            }
        }
        self.classify_chunk_jit_profile_cold(chunk_idx)
    }

    /// Static bytecode cost-model classifier (1 byte cached per chunk, 0 allocations on hot path).
    ///
    /// Distinguishes:
    /// - pure/compute loops (immediate compile or backedge OSR on call #1),
    /// - builtin/generator/JSON/template orchestrators (deferred JIT so 1–2× calls stay in the
    ///   fast interpreter with 0 ms Cranelift compile overhead and uninterrupted GC cycles),
    /// - hot callbacks & recursive helpers (compile at `jit_threshold`),
    /// - cold zero-arg helpers & closure factories (deferred until called repeatedly).
    #[cold]
    #[inline(never)]
    fn classify_chunk_jit_profile_cold(&mut self, chunk_idx: usize) -> u8 {
        if self.chunk_jit_profile.len() < self.program.chunks.len() {
            self.chunk_jit_profile
                .resize(self.program.chunks.len(), JIT_PROF_UNKNOWN);
        }
        let ch = &self.program.chunks[chunk_idx];
        let code = &ch.code;

        let mut loops: [(usize, usize); 16] = [(0, 0); 16];
        let mut loop_count = 0usize;
        let mut has_loop = false;
        let mut has_create_closure = false;
        let mut has_call_op = false;
        let mut is_self_recursive = false;
        let mut has_jit_container_global = false;
        let self_name = ch.name;

        for (pc, ins) in code.iter().enumerate() {
            match ins.op {
                Op::Jump | Op::JumpIfTrue | Op::JumpIfFalse => {
                    let target = ins.get_u32() as usize;
                    if target <= pc {
                        has_loop = true;
                        if loop_count < loops.len() {
                            loops[loop_count] = (target, pc);
                            loop_count += 1;
                        }
                    }
                }
                Op::CreateClosure => {
                    has_create_closure = true;
                }
                Op::Call
                | Op::CallThis
                | Op::CallSpread
                | Op::Construct
                | Op::ConstructSpread => {
                    has_call_op = true;
                }
                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    if self_name == Some(atom) {
                        is_self_recursive = true;
                    }
                    if !has_jit_container_global {
                        let name = self.interner.resolve(atom);
                        if matches!(
                            name,
                            "Map"
                                | "Set"
                                | "WeakMap"
                                | "WeakSet"
                                | "DataView"
                                | "Int8Array"
                                | "Uint8Array"
                                | "Uint8ClampedArray"
                                | "Int16Array"
                                | "Uint16Array"
                                | "Int32Array"
                                | "Uint32Array"
                                | "Float16Array"
                                | "Float32Array"
                                | "Float64Array"
                                | "BigInt64Array"
                                | "BigUint64Array"
                        ) {
                            has_jit_container_global = true;
                        }
                    }
                }
                _ => {}
            }
        }

        let profile = if !has_loop {
            if is_self_recursive {
                JIT_PROF_HOT_HELPER
            } else if has_create_closure {
                JIT_PROF_DEFERRED_HELPER_16
            } else if code.len() > 64 && (ch.prop_ics.len() >= 6 || has_call_op) {
                JIT_PROF_DEFERRED_HELPER_32
            } else if code.len() > 28 && has_call_op && ch.prop_ics.len() >= 3 {
                JIT_PROF_DEFERRED_HELPER_16
            } else if ch.param_count == 0 && has_call_op {
                JIT_PROF_DEFERRED_HELPER_8
            } else {
                JIT_PROF_HOT_HELPER
            }
        } else {
            let mut has_bulk_json = false;
            let mut has_iter_in_loop = false;
            let mut has_concat_in_loop = false;
            let mut any_loop_calls = 0usize;

            for (pc, ins) in code.iter().enumerate() {
                let in_any_loop = loops[..loop_count].iter().any(|&(lo, hi)| pc >= lo && pc <= hi);
                if !in_any_loop {
                    continue;
                }
                match ins.op {
                    Op::GetGlobal => {
                        if self.interner.resolve(Atom(ins.get_u32())) == "JSON" {
                            has_bulk_json = true;
                        }
                    }
                    Op::IterInit | Op::IterNext | Op::ForInKeys => {
                        has_iter_in_loop = true;
                    }
                    Op::ConcatStr => {
                        has_concat_in_loop = true;
                    }
                    Op::Call | Op::CallThis | Op::CallSpread => {
                        any_loop_calls += 1;
                    }
                    _ => {}
                }
            }

            // Evaluate innermost loops: if every innermost loop is dominated by opaque calls/constructors,
            // JIT compilation adds latency & holds `jit_depth > 0` (starving GC) for negligible gain.
            let mut innermost_count = 0usize;
            let mut call_dominated_innermost = 0usize;
            for idx in 0..loop_count {
                let (lo, hi) = loops[idx];
                let contains_inner = (0..loop_count).any(|j| {
                    j != idx && loops[j].0 >= lo && loops[j].1 <= hi && (loops[j].0 > lo || loops[j].1 < hi)
                });
                if contains_inner {
                    continue;
                }
                innermost_count += 1;
                let mut l_calls = 0usize;
                let mut l_constructs = 0usize;
                let mut l_compute = 0usize;
                let mut l_props = 0usize;
                for ins in &code[lo..=hi] {
                    match ins.op {
                        Op::Call | Op::CallThis | Op::CallSpread => l_calls += 1,
                        Op::Construct | Op::ConstructSpread => l_constructs += 1,
                        Op::Add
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
                        | Op::GetElem
                        | Op::SetElem => l_compute += 1,
                        Op::GetProp | Op::SetProp | Op::GetLength => l_props += 1,
                        _ => {}
                    }
                }
                let call_weight = l_calls + l_constructs * 2;
                let non_method_props = l_props.saturating_sub(l_calls);
                if call_weight >= 3 && (l_compute + non_method_props) < call_weight * 3 {
                    call_dominated_innermost += 1;
                }
            }

            let is_orchestrator = !has_jit_container_global
                && (has_bulk_json
                    || has_iter_in_loop
                    || (has_concat_in_loop && any_loop_calls >= 3)
                    || (innermost_count > 0 && call_dominated_innermost == innermost_count));

            if is_orchestrator {
                JIT_PROF_DEFERRED_LOOP
            } else if ch.prop_ics.is_empty() && ch.kind == ChunkKind::Function {
                JIT_PROF_IMMEDIATE_LOOP
            } else {
                JIT_PROF_COMPUTE_LOOP
            }
        };

        self.chunk_jit_profile[chunk_idx] = profile;
        profile
    }

    /// Invoke a JS closure, automatically using Cranelift JIT if hot & eligible!
    #[inline(never)]
    pub fn call_closure(&mut self, closure_obj: u32, this_val: Value, args: &[Value]) -> Result<Value, Value> {
        self.call_closure_with_flags(closure_obj, this_val, args, 0)
    }

    pub(crate) fn call_closure_with_flags(
        &mut self,
        closure_obj: u32,
        this_val: Value,
        args: &[Value],
        frame_flags: u32,
    ) -> Result<Value, Value> {
        if self.call_depth >= self.effective_max_call_depth {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        if self.interrupt_word_fast() != 0 {
            self.poll_budget_tick_cold()?;
        }
        let cid = self.heap.objects[closure_obj as usize].extra as usize;
        let chunk_idx = self.heap.closures[cid].chunk_idx as usize;
        let (is_class_ctor, is_strict, is_arrow, is_async_fn) = {
            let ch = &self.program.chunks[chunk_idx];
            (
                ch.is_class_ctor,
                ch.is_strict,
                ch.is_arrow,
                ch.is_async && !ch.is_generator,
            )
        };
        let is_construct = (frame_flags & FRAME_CONSTRUCT) != 0;
        if is_class_ctor && !is_construct {
            return Err(self.throw_type_error("Class constructor cannot be invoked without 'new'"));
        }
        let this_val = if !is_strict && !is_arrow && !is_construct && !this_val.is_obj() {
            if this_val.is_nullish() {
                Value::from_obj_id(self.global_obj)
            } else {
                builtins::box_primitive_obj(self, this_val)?
            }
        } else {
            this_val
        };
        let prev_nt = self.current_new_target;
        if !is_construct {
            self.current_new_target = Value::UNDEFINED;
        }

        // Fast Cranelift / Baseline JIT dispatch (supports upvalue closures, direct register entries,
        // dual-entry OSR, AND resumable x86-64 Baseline JIT for `async` functions!)
        if self.jit_enabled && !self.should_skip_jit_for_heap_limit(chunk_idx) {
            if is_async_fn {
                if let Some(r) = self.try_run_async_jit_initial(
                    closure_obj,
                    cid,
                    chunk_idx,
                    this_val,
                    args,
                    frame_flags,
                ) {
                    if !is_construct {
                        self.current_new_target = prev_nt;
                    }
                    return r;
                }
            }
            if args.len() == 1 {
                if let Some(fn1) = self.jit_fn1_entries[chunk_idx] {
                    let r = self.invoke_jit_fn1(fn1, closure_obj, cid, chunk_idx, this_val, args[0]);
                    if !is_construct { self.current_new_target = prev_nt; }
                    return r;
                }
            } else if args.len() == 2 {
                if let Some(cmp2) = self.jit_cmp2_entries[chunk_idx] {
                    let r = self.invoke_jit_cmp2(
                        cmp2,
                        closure_obj,
                        cid,
                        chunk_idx,
                        this_val,
                        args[0],
                        args[1],
                    );
                    if !is_construct { self.current_new_target = prev_nt; }
                    return r;
                }
            }
            if let Some(jit_fn) = self.jit_entries[chunk_idx] {
                let r = self.invoke_jit(jit_fn, closure_obj, cid, chunk_idx, this_val, args);
                if !is_construct { self.current_new_target = prev_nt; }
                return r;
            }
            if let Some((_, osr_fn)) = self.jit_osr_entries[chunk_idx] {
                if let Some(res) =
                    self.invoke_jit_osr_entry0(osr_fn, closure_obj, cid, chunk_idx, this_val, args)
                {
                    if !is_construct { self.current_new_target = prev_nt; }
                    return res;
                }
            }
            if !self.jit_attempted[chunk_idx] {
                let hc = {
                    let ch = &mut self.program.chunks[chunk_idx];
                    ch.hot_count = ch.hot_count.saturating_add(1);
                    ch.hot_count
                };
                let has_baseline = self.jit.as_ref().is_some_and(|b| b.supports_baseline());
                let prof = self.chunk_jit_profile(chunk_idx);
                let effective_threshold = if self.jit_threshold == 0 {
                    0
                } else if has_baseline {
                    match prof {
                        JIT_PROF_IMMEDIATE_LOOP => 1,
                        JIT_PROF_COMPUTE_LOOP | JIT_PROF_HOT_HELPER => self.jit_threshold.min(4),
                        JIT_PROF_DEFERRED_LOOP => self.jit_threshold.max(8),
                        JIT_PROF_DEFERRED_HELPER_8
                        | JIT_PROF_DEFERRED_HELPER_16
                        | JIT_PROF_DEFERRED_HELPER_32 => self.jit_threshold.max(4).min(8),
                        _ => self.jit_threshold.min(4),
                    }
                } else {
                    match prof {
                        JIT_PROF_IMMEDIATE_LOOP => 1,
                        JIT_PROF_COMPUTE_LOOP | JIT_PROF_HOT_HELPER => self.jit_threshold,
                        JIT_PROF_DEFERRED_LOOP | JIT_PROF_DEFERRED_HELPER_8 => {
                            self.jit_threshold.max(8)
                        }
                        JIT_PROF_DEFERRED_HELPER_16 => self.jit_threshold.max(16),
                        JIT_PROF_DEFERRED_HELPER_32 => self.jit_threshold.max(32),
                        _ => self.jit_threshold,
                    }
                };
                if hc >= effective_threshold {
                    if let Some(jit_fn) = self.try_compile_jit_cold(chunk_idx) {
                        let r = self.invoke_jit(jit_fn, closure_obj, cid, chunk_idx, this_val, args);
                        if !is_construct { self.current_new_target = prev_nt; }
                        return r;
                    }
                }
            }
        }

        let r = self.run_interpreter(closure_obj, chunk_idx, this_val, args, frame_flags);
        if !is_construct {
            self.current_new_target = prev_nt;
        }
        r
    }

    #[cold]
    #[inline(never)]
    fn try_compile_jit_cold(&mut self, chunk_idx: usize) -> Option<JitFn> {
        self.jit_attempted[chunk_idx] = true;
        let ch = &self.program.chunks[chunk_idx];
        // Sync generators (`function*`) and non-generator `async` functions are compiled by
        // `compile_chunk_generator` (`BaselineGenFn` ABI); never attempt standard `JitFn`
        // compilation or inflate `jit_stats.rejected_chunks`.
        let is_derived_ctor = ch.is_derived_ctor;
        if ch.skip_jit || ch.is_generator || ch.is_async {
            return None;
        }
        let mut backend = self.jit.take()?;
        if is_derived_ctor && !backend.supports_baseline() {
            self.jit = Some(backend);
            return None;
        }
        self.jit_stats.compile_attempts += 1;
        let t0 = Instant::now();
        let use_baseline_first = backend.supports_baseline()
            && (is_derived_ctor || self.chunk_jit_profile(chunk_idx) != JIT_PROF_IMMEDIATE_LOOP);
        let outcome = if use_baseline_first {
            match backend.compile_chunk_baseline(self, chunk_idx) {
                ok @ JitCompileOutcome::Compiled { .. } => ok,
                _ => backend.compile_chunk_detailed(self, chunk_idx),
            }
        } else {
            backend.compile_chunk_detailed(self, chunk_idx)
        };
        let (fast1, cmp2) = backend.take_last_fast_entries();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.jit_stats.compile_time_us += elapsed_us;
        self.jit = Some(backend);
        match outcome {
            JitCompileOutcome::Compiled { func: jit_fn, tier } => {
                self.jit_stats.compiled_chunks += 1;
                match tier {
                    JitTier::PureI32 => self.jit_stats.pure_i32_chunks += 1,
                    JitTier::SpecLoop => self.jit_stats.spec_loop_chunks += 1,
                    JitTier::BoxedOpt => self.jit_stats.boxed_opt_chunks += 1,
                    JitTier::BoxedFast => self.jit_stats.boxed_fast_chunks += 1,
                    JitTier::Baseline => self.jit_stats.baseline_chunks += 1,
                }
                if self.trace_jit || self.trace_jit_stderr {
                    let ev = self.make_jit_trace_event(
                        chunk_idx,
                        elapsed_us,
                        JitTraceOutcome::Compiled(tier),
                    );
                    self.record_jit_trace(ev);
                }
                self.jit_entries[chunk_idx] = Some(jit_fn);
                if chunk_idx < self.jit_tiers.len() {
                    self.jit_tiers[chunk_idx] = if tier == JitTier::Baseline {
                        JIT_TIER_BASELINE
                    } else {
                        JIT_TIER_OPT
                    };
                }
                if chunk_idx < self.jit_entry_flags.len() {
                    if tier == JitTier::Baseline {
                        self.jit_entry_flags[chunk_idx] |= JIT_ENTRY_FLAG_IS_BASELINE;
                        let prof = self.chunk_jit_profile(chunk_idx);
                        let raw_counter =
                            Self::compute_initial_tier_counter(&self.program.chunks[chunk_idx], prof);
                        let fast_t2 = self
                            .jit
                            .as_ref()
                            .is_some_and(|b| b.fast_tier2_promotion());
                        let init_counter = if fast_t2 && self.program.chunks[chunk_idx].type_hints.is_none() {
                            // Apex `LoopCompiler` compiles in ~50–250 µs (vs ~20 ms Cranelift):
                            // floor 64 collects full 4-way PropIC + CallSiteFeedback on polymorphic
                            // helpers, while cap 256 promotes hot large functions during warmup
                            // instead of double-compiling halfway through short bursts (`R1..R6`).
                            (raw_counter / 32).clamp(64, 256)
                        } else {
                            raw_counter
                        };
                        if chunk_idx < self.jit_tier_counters.len() {
                            self.jit_tier_counters[chunk_idx] = init_counter;
                        }
                        if chunk_idx >= self.jit_tier_counter_inits.len() {
                            self.jit_tier_counter_inits.resize(self.program.chunks.len(), 0);
                        }
                        self.jit_tier_counter_inits[chunk_idx] = init_counter;
                    } else {
                        self.jit_entry_flags[chunk_idx] &= !JIT_ENTRY_FLAG_IS_BASELINE;
                    }
                }
                if chunk_idx < self.jit_fn1_entries.len() {
                    self.jit_fn1_entries[chunk_idx] = fast1;
                }
                if chunk_idx < self.jit_cmp2_entries.len() {
                    self.jit_cmp2_entries[chunk_idx] = cmp2;
                }
                Some(jit_fn)
            }
            JitCompileOutcome::Ineligible(reason) => {
                self.jit_stats.rejected_chunks += 1;
                if self.trace_jit || self.trace_jit_stderr {
                    let ev = self.make_jit_trace_event(
                        chunk_idx,
                        elapsed_us,
                        JitTraceOutcome::Ineligible(reason),
                    );
                    self.record_jit_trace(ev);
                }
                None
            }
            JitCompileOutcome::Failed(msg) => {
                self.jit_stats.compilation_failures += 1;
                if self.trace_jit || self.trace_jit_stderr {
                    let ev = self.make_jit_trace_event(
                        chunk_idx,
                        elapsed_us,
                        JitTraceOutcome::Failed(msg),
                    );
                    self.record_jit_trace(ev);
                }
                None
            }
        }
    }

    #[inline(always)]
    fn push_active_frame_fast(&mut self, frame: CallFrame) {
        let len = self.active_frames.len();
        if len < self.active_frames.capacity() {
            unsafe {
                self.active_frames.as_mut_ptr().add(len).write(frame);
                self.active_frames.set_len(len + 1);
            }
        } else {
            self.active_frames.push(frame);
        }
    }

    #[inline]
    fn invoke_jit(
        &mut self,
        jit_fn: JitFn,
        closure_obj: u32,
        cid: usize,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, Value> {
        if self.jit_depth >= MAX_REENTRANT_JIT_DEPTH
            || self.call_depth >= self.effective_max_call_depth
        {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        self.call_depth += 1;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: PC_UNKNOWN,
            flags: FRAME_JIT,
        });
        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe {
            self.heap.closures.get_unchecked(cid).upvalues.as_ptr()
        };
        self.pending_exception_bits = 0;
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }
        let raw_args_ptr = args.as_ptr() as *const u64;
        let ret_bits = jit_fn(self as *mut Vm, this_val.bits(), raw_args_ptr, args.len() as u32);
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.active_frames.pop();
        self.jit_depth -= 1;
        self.call_depth -= 1;
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Err(err);
        }
        if ret_bits == crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
            return self.resume_after_gc_safepoint(closure_obj, chunk_idx, this_val);
        }
        Ok(Value::from_bits(ret_bits))
    }

    #[inline]
    fn invoke_jit_fn1(
        &mut self,
        fn1: JitFn1,
        closure_obj: u32,
        cid: usize,
        chunk_idx: usize,
        this_val: Value,
        arg0: Value,
    ) -> Result<Value, Value> {
        if self.jit_depth >= MAX_REENTRANT_JIT_DEPTH
            || self.call_depth >= self.effective_max_call_depth
        {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        self.call_depth += 1;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: PC_UNKNOWN,
            flags: FRAME_JIT,
        });
        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe {
            self.heap.closures.get_unchecked(cid).upvalues.as_ptr()
        };
        self.pending_exception_bits = 0;
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }
        let ret_bits = fn1(self as *mut Vm, arg0.bits());
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.active_frames.pop();
        self.jit_depth -= 1;
        self.call_depth -= 1;
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Err(err);
        }
        if ret_bits == crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
            return self.resume_after_gc_safepoint(closure_obj, chunk_idx, this_val);
        }
        Ok(Value::from_bits(ret_bits))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn invoke_jit_cmp2(
        &mut self,
        cmp2: JitCmp2Fn,
        closure_obj: u32,
        cid: usize,
        chunk_idx: usize,
        this_val: Value,
        arg0: Value,
        arg1: Value,
    ) -> Result<Value, Value> {
        if self.jit_depth >= MAX_REENTRANT_JIT_DEPTH
            || self.call_depth >= self.effective_max_call_depth
        {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        self.call_depth += 1;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: PC_UNKNOWN,
            flags: FRAME_JIT,
        });
        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe {
            self.heap.closures.get_unchecked(cid).upvalues.as_ptr()
        };
        self.pending_exception_bits = 0;
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }
        let ret_bits = cmp2(self as *mut Vm, arg0.bits(), arg1.bits());
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.active_frames.pop();
        self.jit_depth -= 1;
        self.call_depth -= 1;
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Err(err);
        }
        if ret_bits == crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
            return self.resume_after_gc_safepoint(closure_obj, chunk_idx, this_val);
        }
        Ok(Value::from_bits(ret_bits))
    }

    /// Dual-entry invocation of an already-compiled OSR function at `entry_pc = 0` (zero recompile!).
    /// Passes `regs_ptr[0..param_count]` and `regs_ptr[max_regs] = this_val.bits()`.
    /// Returns `None` on `JIT_BAILOUT_BITS` so caller seamlessly falls back to interpreter.
    #[inline]
    fn invoke_jit_osr_entry0(
        &mut self,
        osr_fn: JitOsrFn,
        closure_obj: u32,
        cid: usize,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
    ) -> Option<Result<Value, Value>> {
        if self.jit_depth >= MAX_REENTRANT_JIT_DEPTH
            || self.call_depth >= self.effective_max_call_depth
        {
            return Some(Err(self.throw_range_error("Maximum call stack size exceeded")));
        }
        let (max_regs, param_count) = {
            let ch = &self.program.chunks[chunk_idx];
            (ch.max_regs as usize, ch.param_count as usize)
        };
        self.call_depth += 1;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: PC_UNKNOWN,
            flags: FRAME_JIT,
        });
        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe {
            self.heap.closures.get_unchecked(cid).upvalues.as_ptr()
        };
        self.pending_exception_bits = 0;
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }
        let copy_n = param_count.min(args.len());
        let ret_bits = if max_regs < 64 {
            let mut buf = [Value::UNDEFINED.bits(); 64];
            for i in 0..copy_n {
                buf[i] = args[i].bits();
            }
            buf[max_regs] = this_val.bits();
            osr_fn(self as *mut Vm, buf.as_mut_ptr(), 0)
        } else {
            let mut buf = vec![Value::UNDEFINED.bits(); max_regs + 1];
            for i in 0..copy_n {
                buf[i] = args[i].bits();
            }
            buf[max_regs] = this_val.bits();
            osr_fn(self as *mut Vm, buf.as_mut_ptr(), 0)
        };
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.active_frames.pop();
        self.jit_depth -= 1;
        self.call_depth -= 1;
        if ret_bits == JIT_BAILOUT_BITS {
            self.jit_stats.jit_deopts += 1;
            return None;
        }
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Some(Err(err));
        }
        if ret_bits == crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
            return Some(self.resume_after_gc_safepoint(closure_obj, chunk_idx, this_val));
        }
        Some(Ok(Value::from_bits(ret_bits)))
    }

    /// Cold continuation after an outermost JIT frame (`jit_depth == 1 && native_depth == 0`)
    /// exited cleanly at a loop-backedge GC safepoint. Copies spilled live registers into the
    /// GC-rooted `self.regs` window, runs mark-sweep GC at `jit_depth == 0 && native_depth == 0`,
    /// and resumes in `exec_loop` at `gc_bailout_pc` with immediate OSR re-entry armed.
    #[cold]
    #[inline(never)]
    fn resume_after_gc_safepoint(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        this_val: Value,
    ) -> Result<Value, Value> {
        let resume_pc = self.gc_bailout_pc as usize;
        let frame_regs = self.program.chunks[chunk_idx].max_regs as usize;
        self.call_depth += 1;
        let base = self.reg_top;
        let needed = base + frame_regs + 4;
        if needed > self.regs.len() {
            self.regs
                .resize(needed.max(self.regs.len() * 2), Value::UNDEFINED);
        }
        let prev_top = self.reg_top;
        self.reg_top = base + frame_regs;

        let copy_n = frame_regs.min(self.gc_bailout_regs.len());
        if copy_n > 0 {
            self.regs[base..base + copy_n].copy_from_slice(&self.gc_bailout_regs[..copy_n]);
        }
        if copy_n < frame_regs {
            self.regs[base + copy_n..base + frame_regs].fill(Value::UNDEFINED);
        }
        self.gc_bailout_regs.clear();

        self.active_frames.push(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: resume_pc as u32,
            flags: 0,
        });
        let root_mark = self.temp_roots.len();
        let finally_mark = self.pending_finally_stack.len();
        self.gc_requested = 0;
        self.maybe_collect_garbage_safe();

        let handler_mark = self.handlers.len();
        let with_mark = self.with_stack.len();
        self.jit_osr_reenter_pending = true;
        let res = self.exec_loop(
            closure_obj,
            chunk_idx,
            base,
            frame_regs,
            this_val,
            &[],
            resume_pc,
            None,
            None,
        );
        self.jit_osr_reenter_pending = false;

        if self.pending_finally_stack.len() != finally_mark {
            self.pending_finally_stack.truncate(finally_mark);
        }
        if self.temp_roots.len() != root_mark {
            self.temp_roots.truncate(root_mark);
        }
        self.active_frames.pop();
        if self.handlers.len() != handler_mark {
            self.handlers.truncate(handler_mark);
        }
        if self.with_stack.len() != with_mark {
            self.with_stack.truncate(with_mark);
        }
        if !self.open_upvalues.is_empty() {
            self.close_upvalues_from(base);
        }
        self.reg_top = prev_top;
        self.call_depth -= 1;
        match res {
            Ok(ExecOutcome::Returned(v)) => Ok(v),
            Ok(ExecOutcome::CreatedGen(gen_oid)) => Ok(Value::from_obj_id(gen_oid)),
            Ok(ExecOutcome::YieldedVal(v)) | Ok(ExecOutcome::YieldedObj(v)) => Ok(v),
            Ok(ExecOutcome::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }) => Ok(self.finish_suspended_async(gen_oid, awaited_oid)),
            Err(e) => Err(e),
        }
    }

    /// Cold OSR (On-Stack Replacement) tier-up helper invoked on hot loop backedges inside `exec_loop`.
    /// Takes only 2 arguments (`base`, `target_pc`) and reads frame metadata from `active_frames.last()`
    /// so `exec_loop`'s native stack frame stays strictly compact (~512 B).
    #[cold]
    #[inline(never)]
    fn try_osr_enter_cold(
        &mut self,
        base: usize,
        target_pc: usize,
    ) -> Option<Result<OsrOutcome, Value>> {
        if self.jit_depth >= MAX_REENTRANT_JIT_DEPTH {
            return None;
        }
        if self
            .handlers
            .last()
            .is_some_and(|h| h.frame_depth == self.call_depth)
            || self
                .pending_finally_stack
                .last()
                .is_some_and(|pf| pf.frame_depth == self.call_depth)
        {
            return None;
        }
        if !self.open_upvalues.is_empty()
            && self.open_upvalues.iter().any(|&(slot, _)| slot >= base)
        {
            return None;
        }
        let frame_idx = self.active_frames.len().checked_sub(1)?;
        let (closure_obj, chunk_idx, this_val) = {
            let f = self.active_frames[frame_idx];
            (f.closure_obj, f.chunk_idx as usize, f.this_val)
        };
        let (eligible_chunk, max_regs) = {
            let ch = &self.program.chunks[chunk_idx];
            (
                ch.kind == ChunkKind::Function
                    && !ch.is_generator
                    && !ch.is_async
                    && !ch.uses_arguments
                    && !ch.has_rest_param
                    && !ch.skip_jit,
                ch.max_regs as usize,
            )
        };
        if !eligible_chunk || self.should_skip_jit_for_heap_limit(chunk_idx) {
            return None;
        }
        let prof = self.chunk_jit_profile(chunk_idx);
        if prof != JIT_PROF_COMPUTE_LOOP
            && prof != JIT_PROF_IMMEDIATE_LOOP
            && self.jit_entries[chunk_idx].is_none()
            && self.jit_osr_entries[chunk_idx].is_none()
        {
            return None;
        }
        if self.jit_osr_attempted.len() < self.program.chunks.len() {
            self.jit_osr_attempted
                .resize(self.program.chunks.len(), false);
        }
        let osr_fn = if let Some((_, f)) = self.jit_osr_entries[chunk_idx] {
            f
        } else {
            if self.jit_osr_attempted[chunk_idx] {
                return None;
            }
            self.jit_osr_attempted[chunk_idx] = true;
            let mut backend = self.jit.take()?;
            let t0 = Instant::now();
            let compiled = backend.compile_chunk_osr(self, chunk_idx, target_pc);
            let elapsed_us = t0.elapsed().as_micros() as u64;
            let osr_full_entry = if compiled.is_some() {
                backend.take_last_osr_entry()
            } else {
                None
            };
            self.jit = Some(backend);
            let f = match compiled {
                Some(f) => f,
                None => {
                    // Declined (e.g. SpecLoop/PureI32/TaI32 candidate or unsupported op):
                    // leave `jit_attempted[chunk_idx] = false` so call #2 can compile the optimal entry!
                    return None;
                }
            };
            self.jit_stats.compile_attempts += 1;
            self.jit_stats.compiled_chunks += 1;
            self.jit_stats.compile_time_us += elapsed_us;
            self.jit_osr_entries[chunk_idx] = Some((target_pc, f));
            self.jit_attempted[chunk_idx] = true;
            let mut trace_tier = JitTier::BoxedFast;
            if let Some((func, fn1, cmp2)) = osr_full_entry {
                if chunk_idx < self.jit_entries.len() {
                    self.jit_entries[chunk_idx] = Some(func);
                }
                if let Some(f1) = fn1 {
                    if chunk_idx < self.jit_fn1_entries.len() {
                        self.jit_fn1_entries[chunk_idx] = Some(f1);
                    }
                }
                if let Some(c2) = cmp2 {
                    if chunk_idx < self.jit_cmp2_entries.len() {
                        self.jit_cmp2_entries[chunk_idx] = Some(c2);
                    }
                }
                if chunk_idx < self.jit_tiers.len() {
                    self.jit_tiers[chunk_idx] = JIT_TIER_OPT;
                }
                if chunk_idx < self.jit_entry_flags.len() {
                    self.jit_entry_flags[chunk_idx] &= !JIT_ENTRY_FLAG_IS_BASELINE;
                }
                self.jit_stats.boxed_opt_chunks += 1;
                trace_tier = JitTier::BoxedOpt;
            }
            if self.trace_jit || self.trace_jit_stderr {
                let ev = self.make_jit_trace_event(
                    chunk_idx,
                    elapsed_us,
                    JitTraceOutcome::Compiled(trace_tier),
                );
                self.record_jit_trace(ev);
            }
            f
        };

        if base + max_regs >= self.regs.len() {
            self.regs.resize(base + max_regs + 4, Value::UNDEFINED);
        }
        self.regs[base + max_regs] = this_val;

        let prev_flags = self.active_frames[frame_idx].flags;
        let prev_pc = self.active_frames[frame_idx].pc;
        self.active_frames[frame_idx].flags |= FRAME_JIT;
        self.active_frames[frame_idx].pc = PC_UNKNOWN;

        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        let cid = self.heap.objects[closure_obj as usize].extra as usize;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = self.heap.closures[cid].upvalues.as_ptr();
        self.pending_exception_bits = 0;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.sync_jit_ptrs();

        let regs_ptr = unsafe { self.regs.as_mut_ptr().add(base) as *mut u64 };
        let ret_bits = osr_fn(self as *mut Vm, regs_ptr, target_pc as u32);

        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.jit_depth -= 1;

        if ret_bits == crate::jit_fastpaths::JIT_GC_SAFEPOINT_BITS {
            let resume_pc = self.gc_bailout_pc as usize;
            let copy_n = max_regs.min(self.gc_bailout_regs.len());
            if copy_n > 0 {
                self.regs[base..base + copy_n].copy_from_slice(&self.gc_bailout_regs[..copy_n]);
            }
            if copy_n < max_regs {
                self.regs[base + copy_n..base + max_regs].fill(Value::UNDEFINED);
            }
            self.gc_bailout_regs.clear();
            self.active_frames[frame_idx].flags = prev_flags;
            self.active_frames[frame_idx].pc = resume_pc as u32;
            self.gc_requested = 0;
            self.maybe_collect_garbage_safe();
            return Some(Ok(OsrOutcome::ResumeAt(resume_pc)));
        }
        if ret_bits == JIT_BAILOUT_BITS {
            self.active_frames[frame_idx].flags = prev_flags;
            self.active_frames[frame_idx].pc = prev_pc;
            self.jit_stats.jit_deopts += 1;
            return None;
        }
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Some(Err(err));
        }
        self.clear_frame_pending_finally();
        Some(Ok(OsrOutcome::Finished(ExecOutcome::Returned(
            Value::from_bits(ret_bits),
        ))))
    }

    fn capture_upvalue(&mut self, stack_idx: usize) -> u32 {
        for &(slot, uv_id) in &self.open_upvalues {
            if slot == stack_idx {
                return uv_id;
            }
        }
        let uv_id = self.heap.alloc_upvalue(UpvalueState::Open(stack_idx));
        self.open_upvalues.push((stack_idx, uv_id));
        uv_id
    }

    fn close_upvalues_from(&mut self, from_stack_idx: usize) {
        let regs = &self.regs;
        let upvalues = &mut self.heap.upvalues;
        self.open_upvalues.retain(|&(slot, uv_id)| {
            if slot >= from_stack_idx {
                upvalues[uv_id as usize] = UpvalueState::Closed(regs[slot]);
                false
            } else {
                true
            }
        });
    }

    /// Compact non-inlined dispatch for hot Proxy/Reflect/WeakMap native builtins called from
    /// `exec_loop`'s `Op::CallThis` (keeps `exec_loop`'s stack frame compact while bypassing
    /// indirect calls, `[Value; 4]` copying, and `native_depth` churn).
    #[inline(never)]
    fn call_proxy_builtin_from_regs(
        &mut self,
        oid: u32,
        this_arg: Value,
        arg_start: usize,
        argc: usize,
    ) -> Result<Value, Value> {
        if oid == self.orig_weak_map_get_oid {
            let k = if argc >= 1 {
                self.regs[arg_start]
            } else {
                Value::UNDEFINED
            };
            return crate::proxy_reflect::weak_map_get_fast(self, this_arg, k);
        }
        if oid == self.orig_weak_map_set_oid {
            let k = if argc >= 1 {
                self.regs[arg_start]
            } else {
                Value::UNDEFINED
            };
            let v = if argc >= 2 {
                self.regs[arg_start + 1]
            } else {
                Value::UNDEFINED
            };
            return crate::proxy_reflect::weak_map_set_fast(self, this_arg, k, v);
        }
        if oid == self.orig_reflect_get_oid {
            let target = if argc >= 1 {
                self.regs[arg_start]
            } else {
                Value::UNDEFINED
            };
            let key = if argc >= 2 {
                self.regs[arg_start + 1]
            } else {
                Value::UNDEFINED
            };
            let recv = if argc >= 3 {
                self.regs[arg_start + 2]
            } else {
                target
            };
            return crate::proxy_reflect::reflect_get_fast(self, target, key, recv).map(|(v, _)| v);
        }
        let target = if argc >= 1 {
            self.regs[arg_start]
        } else {
            Value::UNDEFINED
        };
        let key = if argc >= 2 {
            self.regs[arg_start + 1]
        } else {
            Value::UNDEFINED
        };
        let val = if argc >= 3 {
            self.regs[arg_start + 2]
        } else {
            Value::UNDEFINED
        };
        let recv = if argc >= 4 {
            self.regs[arg_start + 3]
        } else {
            target
        };
        crate::proxy_reflect::reflect_set_fast(self, target, key, val, recv).map(|(v, _)| v)
    }

    #[inline(never)]
    fn run_interpreter(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
        frame_flags: u32,
    ) -> Result<Value, Value> {
        self.call_depth += 1;
        let base = self.reg_top;
        let max_regs = self.program.chunks[chunk_idx].max_regs as usize;
        let param_count = self.program.chunks[chunk_idx].param_count as usize;
        let has_rest = self.program.chunks[chunk_idx].has_rest_param;
        let frame_regs = max_regs.max(param_count + usize::from(has_rest));
        let needed = base + frame_regs + 4;
        if needed > self.regs.len() {
            self.regs.resize(needed.max(self.regs.len() * 2), Value::UNDEFINED);
        }
        let prev_top = self.reg_top;
        self.reg_top = base + frame_regs;

        // Copy arguments directly into r0..r(copy_n-1) and fill remaining frame slots with undefined
        let copy_n = param_count.min(args.len());
        if copy_n > 0 {
            self.regs[base..base + copy_n].copy_from_slice(&args[..copy_n]);
        }
        if copy_n < frame_regs {
            self.regs[base + copy_n..base + frame_regs].fill(Value::UNDEFINED);
        }
        if has_rest {
            let rest_elems = if args.len() > param_count {
                args[param_count..].to_vec()
            } else {
                Vec::new()
            };
            let rest_arr = self.heap.alloc_array(rest_elems);
            self.regs[base + param_count] = Value::from_obj_id(rest_arr);
        }

        self.active_frames.push(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: 0,
            flags: frame_flags,
        });
        let root_mark = self.temp_roots.len();
        if args.len() > param_count {
            self.temp_roots.extend_from_slice(&args[param_count..]);
        }
        let finally_mark = self.pending_finally_stack.len();
        if self.heap.alloc_since_gc >= self.gc_threshold {
            self.maybe_collect_garbage_safe();
        }
        let handler_mark = self.handlers.len();
        let with_mark = self.with_stack.len();
        let res = self.exec_loop(
            closure_obj,
            chunk_idx,
            base,
            frame_regs,
            this_val,
            args,
            0,
            None,
            None,
        );

        if self.pending_finally_stack.len() != finally_mark {
            self.pending_finally_stack.truncate(finally_mark);
        }
        if self.temp_roots.len() != root_mark {
            self.temp_roots.truncate(root_mark);
        }
        self.active_frames.pop();
        if self.handlers.len() != handler_mark {
            self.handlers.truncate(handler_mark);
        }
        if self.with_stack.len() != with_mark {
            self.with_stack.truncate(with_mark);
        }
        if !self.open_upvalues.is_empty() {
            self.close_upvalues_from(base);
        }
        self.reg_top = prev_top;
        self.call_depth -= 1;
        match res {
            Ok(ExecOutcome::Returned(v)) => Ok(v),
            Ok(ExecOutcome::CreatedGen(gen_oid)) => Ok(Value::from_obj_id(gen_oid)),
            Ok(ExecOutcome::YieldedVal(v)) | Ok(ExecOutcome::YieldedObj(v)) => Ok(v),
            Ok(ExecOutcome::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }) => Ok(self.finish_suspended_async(gen_oid, awaited_oid)),
            Err(e) => {
                if self.program.chunks[chunk_idx].is_async
                    && !self.program.chunks[chunk_idx].is_generator
                    && !self.is_sandbox_terminated()
                {
                    Ok(self.alloc_rejected_promise(e))
                } else {
                    Err(e)
                }
            }
        }
    }

    fn get_or_create_arguments_iter_fn(&mut self) -> u32 {
        if self.arguments_iter_fn != INVALID_OBJ {
            return self.arguments_iter_fn;
        }
        let f = self.heap.alloc_native_fn(atoms::VALUES, arguments_values_iter);
        self.arguments_iter_fn = f;
        f
    }

    fn alloc_arguments_object(&mut self, args: &[Value]) -> u32 {
        let oid = self.heap.alloc_plain_obj();
        self.heap.objects[oid as usize].flags |= FLAG_ARGUMENTS;
        for (i, &arg) in args.iter().enumerate() {
            let atom = self.u32_key_atom(i as u32);
            self.heap.set_own_prop(oid, atom, arg);
        }
        self.heap
            .set_own_prop(oid, atoms::LENGTH, Value::from_int(args.len() as i32));
        if let Some(sym_id) = self.well_known_symbol_id("iterator") {
            let sym_atom = self.symbol_key_atom(sym_id);
            let iter_fn = self.get_or_create_arguments_iter_fn();
            self.heap
                .set_own_prop(oid, sym_atom, Value::from_obj_id(iter_fn));
        }
        oid
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_loop(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        frame_regs: usize,
        this_val: Value,
        args: &[Value],
        start_pc: usize,
        gen_oid: Option<u32>,
        initial_arguments: Option<u32>,
    ) -> Result<ExecOutcome, Value> {
        let mut pc: usize = start_pc;
        let mut backedges: u32 = 0;
        let mut osr_reenter_pending: bool = if self.jit_osr_reenter_pending {
            self.jit_osr_reenter_pending = false;
            true
        } else {
            false
        };
        let frame_idx = self.active_frames.len() - 1;
        let cid = self.heap.objects[closure_obj as usize].extra as usize;
        let mut cached_arguments: Option<u32> = initial_arguments;
        // SAFETY: `Chunk.code` is immutable and append-only in `self.program.chunks`; its
        // heap buffer never moves or frees for the lifetime of `Vm`, even if `eval()` appends new chunks.
        let code_ptr: *const Instr = self.program.chunks[chunk_idx].code.as_ptr();
        let fuse_ptr: *const u8 = self.get_or_compute_mul_mod_fuse(chunk_idx);
        #[cfg(debug_assertions)]
        let code_len: usize = self.program.chunks[chunk_idx].code.len();

        macro_rules! try_or_throw {
            ($expr:expr) => {
                match $expr {
                    Ok(v) => v,
                    Err(err_val) => {
                        if let Some(next_pc) = self.unwind_local(err_val) {
                            pc = next_pc;
                            continue;
                        }
                        return Err(err_val);
                    }
                }
            };
        }

        macro_rules! check_backedge_interrupt {
            ($target:expr) => {
                if $target < pc && self.interrupt_word_fast() != 0 {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    try_or_throw!(self.poll_budget_tick_cold());
                }
            };
        }

        loop {
            #[cfg(debug_assertions)]
            debug_assert!(pc < code_len);
            let ins: Instr = unsafe { *code_ptr.add(pc) };
            pc += 1;
            match ins.op {
                Op::Move => {
                    self.regs[base + ins.dst as usize] = self.regs[base + ins.a as usize];
                }
                Op::LoadUndefined => {
                    self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                }
                Op::LoadNull => {
                    self.regs[base + ins.dst as usize] = Value::NULL;
                }
                Op::LoadBool => {
                    self.regs[base + ins.dst as usize] = Value::from_bool(ins.flags != 0);
                }
                Op::LoadInt => {
                    self.regs[base + ins.dst as usize] = Value::from_int(ins.get_i32());
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let val = self.load_const_val(chunk_idx, ci);
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::LoadThis => {
                    self.regs[base + ins.dst as usize] = this_val;
                }
                Op::LoadSuperCtor => match ins.flags {
                    0 => {
                        // ECMA-262 13.3.7.2 GetSuperConstructor(): live [[GetPrototypeOf]] of active ctor
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let coid = self.active_frames[frame_idx].closure_obj;
                        let ctor = if coid != INVALID_OBJ {
                            if self.heap.objects[coid as usize].kind == ObjKind::Proxy {
                                try_or_throw!(crate::proxy_reflect::proxy_get_proto(self, coid))
                            } else {
                                let proto = self.heap.get_proto(coid);
                                if proto != INVALID_OBJ {
                                    Value::from_obj_id(proto)
                                } else {
                                    Value::NULL
                                }
                            }
                        } else {
                            Value::UNDEFINED
                        };
                        self.regs[base + ins.dst as usize] = ctor;
                    }
                    1 => {
                        // LoadNewTarget
                        self.regs[base + ins.dst as usize] = self.current_new_target;
                    }
                    2 => {
                        // LoadCallee (for Named Function Expressions)
                        let coid = self.active_frames[frame_idx].closure_obj;
                        self.regs[base + ins.dst as usize] = if coid != INVALID_OBJ {
                            Value::from_obj_id(coid)
                        } else {
                            Value::UNDEFINED
                        };
                    }
                    3 => {
                        // CheckThisInit (for derived class constructors)
                        let v = self.regs[base + ins.a as usize];
                        if v == Value::EMPTY {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let err = self.throw_reference_error(
                                "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
                            );
                            try_or_throw!(Err(err));
                        }
                        self.regs[base + ins.dst as usize] = v;
                    }
                    4 => {
                        // CheckSuperNotCalled
                        let v = self.regs[base + ins.a as usize];
                        if v != Value::EMPTY {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let err = self.throw_reference_error(
                                "Super constructor may only be called once",
                            );
                            try_or_throw!(Err(err));
                        }
                    }
                    5 => {
                        // LoadEmpty
                        self.regs[base + ins.dst as usize] = Value::EMPTY;
                    }
                    6 => {
                        // ThrowConstAssign
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let err = self.throw_type_error("Assignment to constant variable.");
                        try_or_throw!(Err(err));
                    }
                    7 => {
                        // CheckDerivedReturn (dst = a if obj, else b if a is undefined & b != EMPTY, else error)
                        let ret_v = self.regs[base + ins.a as usize];
                        let this_v = self.regs[base + ins.b as usize];
                        if ret_v.is_obj() {
                            self.regs[base + ins.dst as usize] = ret_v;
                        } else if ret_v.is_undefined() {
                            if this_v == Value::EMPTY {
                                self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                let err = self.throw_reference_error(
                                    "Must call super constructor in derived class before accessing 'this' or returning from derived constructor",
                                );
                                try_or_throw!(Err(err));
                            }
                            self.regs[base + ins.dst as usize] = this_v;
                        } else {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let err = self.throw_type_error(
                                "Derived constructors may only return object or undefined",
                            );
                            try_or_throw!(Err(err));
                        }
                    }
                    8 => {
                        // SetPendingSuperNewTarget (arrow function calling super())
                        self.pending_super_new_target = self.regs[base + ins.a as usize];
                    }
                    9 => {
                        // CheckTdz: throw ReferenceError if register holds Value::EMPTY
                        let v = self.regs[base + ins.a as usize];
                        if v == Value::EMPTY {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let err = self.throw_reference_error(
                                "Cannot access variable before initialization",
                            );
                            try_or_throw!(Err(err));
                        }
                        self.regs[base + ins.dst as usize] = v;
                    }
                    10 => {
                        // PushWith: ToObject(regs[a]) -> push onto with_stack
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let v = self.regs[base + ins.a as usize];
                        let oid = try_or_throw!(builtins::to_object_checked(self, v));
                        self.with_stack.push(oid);
                    }
                    11 => {
                        // PopWith
                        self.with_stack.pop();
                    }
                    12 => {
                        // WithRead (dst = val or Value::EMPTY, imm_u32 = atom)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let atom = Atom(ins.get_u32());
                        let mut out = Value::EMPTY;
                        let n = self.with_stack.len();
                        for i in (0..n).rev() {
                            let oid = self.with_stack[i];
                            if try_or_throw!(builtins::with_obj_has_binding(self, oid, atom)) {
                                out = try_or_throw!(builtins::get_prop_atom_checked(self, oid, atom));
                                break;
                            }
                        }
                        self.regs[base + ins.dst as usize] = out;
                    }
                    13 => {
                        // IsNotEmpty (dst = bool(regs[a] != Value::EMPTY))
                        let v = self.regs[base + ins.a as usize];
                        self.regs[base + ins.dst as usize] = Value::from_bool(v != Value::EMPTY);
                    }
                    14 => {
                        // WithResolve (dst = Value::from_obj_id(oid) or Value::EMPTY, imm_u32 = atom)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let atom = Atom(ins.get_u32());
                        let mut out = Value::EMPTY;
                        let n = self.with_stack.len();
                        for i in (0..n).rev() {
                            let oid = self.with_stack[i];
                            if try_or_throw!(builtins::with_obj_has_binding(self, oid, atom)) {
                                out = Value::from_obj_id(oid);
                                break;
                            }
                        }
                        self.regs[base + ins.dst as usize] = out;
                    }
                    15 => {
                        // WithWrite (dst = obj_reg, a = val_reg, b = ic_idx)
                        let op_pc = (pc - 1) as u32;
                        self.active_frames[frame_idx].pc = op_pc;
                        let obj_v = self.regs[base + ins.dst as usize];
                        let val_v = self.regs[base + ins.a as usize];
                        if self.program.chunks[chunk_idx].is_strict {
                            if let Some(woid) = obj_v.as_obj_id() {
                                let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                                let still_exists = try_or_throw!(builtins::has_property_atom(self, woid, atom));
                                if !still_exists {
                                    let name = self.interner.resolve(atom).to_owned();
                                    let err = self.throw_reference_error(format!("{name} is not defined"));
                                    try_or_throw!(Err(err));
                                }
                            }
                        }
                        try_or_throw!(self.set_prop_ic_at(obj_v, val_v, chunk_idx, ins.b as usize, op_pc));
                    }
                    16 => {
                        // WithLookupCall (dst = fn_or_empty, a = this_reg, b = ic_idx)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                        let mut fn_out = Value::EMPTY;
                        let mut this_out = Value::UNDEFINED;
                        let n = self.with_stack.len();
                        for i in (0..n).rev() {
                            let oid = self.with_stack[i];
                            if try_or_throw!(builtins::with_obj_has_binding(self, oid, atom)) {
                                fn_out = try_or_throw!(builtins::get_prop_atom_checked(self, oid, atom));
                                this_out = Value::from_obj_id(oid);
                                break;
                            }
                        }
                        self.regs[base + ins.dst as usize] = fn_out;
                        self.regs[base + ins.a as usize] = this_out;
                    }
                    17 => {
                        // WithDelete (dst = bool or Value::EMPTY, imm_u32 = atom)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let atom = Atom(ins.get_u32());
                        let mut out = Value::EMPTY;
                        let n = self.with_stack.len();
                        for i in (0..n).rev() {
                            let oid = self.with_stack[i];
                            if try_or_throw!(builtins::with_obj_has_binding(self, oid, atom)) {
                                let ok = try_or_throw!(self.exec_delete_prop(Value::from_obj_id(oid), atom));
                                out = Value::from_bool(ok);
                                break;
                            }
                        }
                        self.regs[base + ins.dst as usize] = out;
                    }
                    18 => {
                        // DeleteGlobal (dst = bool, imm_u32 = atom)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let atom = Atom(ins.get_u32());
                        let g = self.global_obj;
                        let ok = if g != INVALID_OBJ {
                            try_or_throw!(self.exec_delete_prop(Value::from_obj_id(g), atom))
                        } else {
                            true
                        };
                        self.regs[base + ins.dst as usize] = Value::from_bool(ok);
                    }
                    19 => {
                        // ThrowSuperDelete
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let err = self.throw_reference_error("Unsupported reference to 'super'");
                        try_or_throw!(Err(err));
                    }
                    20 => {
                        // CoalesceEmptyToUndef (dst = if regs[a] == EMPTY { UNDEFINED } else { regs[a] })
                        let v = self.regs[base + ins.a as usize];
                        self.regs[base + ins.dst as usize] =
                            if v == Value::EMPTY { Value::UNDEFINED } else { v };
                    }
                    21 => {
                        // ToPropertyKey (dst = ToPropertyKey(regs[a]))
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let v = self.regs[base + ins.a as usize];
                        let pk = try_or_throw!(self.to_property_key_val(v));
                        self.regs[base + ins.dst as usize] = pk;
                    }
                    22 => {
                        // GetSuperProp (dst = super_proto in / result out, a = receiver, b = ic_idx)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let sp = self.regs[base + ins.dst as usize];
                        let recv = self.regs[base + ins.a as usize];
                        let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                        let v = try_or_throw!(self.get_prop_with_receiver(sp, recv, atom));
                        self.regs[base + ins.dst as usize] = v;
                    }
                    23 => {
                        // GetSuperElem (dst = super_proto in / result out, a = receiver, b = key_reg)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let sp = self.regs[base + ins.dst as usize];
                        let recv = self.regs[base + ins.a as usize];
                        let key = self.regs[base + ins.b as usize];
                        let (atom, _) = try_or_throw!(self.to_prop_key_for_method(key));
                        let v = try_or_throw!(self.get_prop_with_receiver(sp, recv, atom));
                        self.regs[base + ins.dst as usize] = v;
                    }
                    24 => {
                        // NewDisposeScope (dst = internal array holding flat triples [val, method, is_async])
                        let oid = self.heap.alloc_array(Vec::new());
                        self.regs[base + ins.dst as usize] = Value::from_obj_id(oid);
                    }
                    25 => {
                        // AddDisposable (dst = list_reg, a = val_reg, b = is_await_flag)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let list_v = self.regs[base + ins.dst as usize];
                        let val = self.regs[base + ins.a as usize];
                        let is_await = ins.b != 0;
                        try_or_throw!(self.add_disposable_resource(list_v, val, is_await));
                    }
                    26 => {
                        // DisposeSync (dst = list_reg, a = err_reg, b = has_err_reg)
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let list_v = self.regs[base + ins.dst as usize];
                        let initial_err = if self.is_truthy(self.regs[base + ins.b as usize]) {
                            Some(self.regs[base + ins.a as usize])
                        } else {
                            None
                        };
                        try_or_throw!(self.dispose_sync_list(list_v, initial_err));
                    }
                    27 => {
                        // PopDisposable (dst = base_reg -> [method_or_empty, val, is_async], a = list_reg)
                        let list_v = self.regs[base + ins.a as usize];
                        let mut method = Value::EMPTY;
                        let mut val = Value::UNDEFINED;
                        let mut is_async = Value::FALSE;
                        if let Some(loid) = list_v.as_obj_id() {
                            let aid = self.heap.objects[loid as usize].extra as usize;
                            let arr = &mut self.heap.arrays[aid];
                            if arr.len() >= 3 {
                                is_async = arr.pop().unwrap();
                                method = arr.pop().unwrap();
                                val = arr.pop().unwrap();
                                self.heap.sync_array_header(aid);
                            }
                        }
                        self.regs[base + ins.dst as usize] = method;
                        self.regs[base + ins.dst as usize + 1] = val;
                        self.regs[base + ins.dst as usize + 2] = is_async;
                    }
                    28 => {
                        // MergeSuppressed (dst = cur_err_reg, a = has_err_reg, b = new_err_reg)
                        let new_err = self.regs[base + ins.b as usize];
                        if self.is_truthy(self.regs[base + ins.a as usize]) {
                            let prev_err = self.regs[base + ins.dst as usize];
                            let sup = builtins::create_suppressed_error(self, new_err, prev_err);
                            self.regs[base + ins.dst as usize] = sup;
                        } else {
                            self.regs[base + ins.dst as usize] = new_err;
                            self.regs[base + ins.a as usize] = Value::TRUE;
                        }
                    }
                    _ => {}
                }
                Op::LoadSuperProto => {
                    let home = self.heap.closures[cid].home_proto;
                    let super_proto = if home != INVALID_OBJ {
                        let p = self.heap.get_proto(home);
                        if p != INVALID_OBJ { Value::from_obj_id(p) } else { Value::NULL }
                    } else if let Some(oid) = this_val.as_obj_id() {
                        let p1 = self.heap.get_proto(oid);
                        let p2 = if p1 != INVALID_OBJ { self.heap.get_proto(p1) } else { INVALID_OBJ };
                        if p2 != INVALID_OBJ { Value::from_obj_id(p2) } else { Value::NULL }
                    } else {
                        Value::NULL
                    };
                    self.regs[base + ins.dst as usize] = super_proto;
                }
                Op::LoadArguments => {
                    let oid = if let Some(cached) = cached_arguments {
                        cached
                    } else {
                        let obj_id = self.alloc_arguments_object(args);
                        cached_arguments = Some(obj_id);
                        self.temp_roots.push(Value::from_obj_id(obj_id));
                        obj_id
                    };
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(oid);
                }
                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    if let Some(v) = self.get_global(atom) {
                        self.regs[base + ins.dst as usize] = v;
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        if let Some(v) = try_or_throw!(self.get_global_obj_fallback(atom)) {
                            self.regs[base + ins.dst as usize] = v;
                        } else {
                            let err = self.exec_get_global_missing(atom);
                            try_or_throw!(Err(err));
                        }
                    }
                }
                Op::SetGlobal => {
                    let atom = Atom(ins.get_u32());
                    let val = self.regs[base + ins.dst as usize];
                    let g = self.global_obj;
                    let is_strict = self.program.chunks[chunk_idx].is_strict;
                    if g != INVALID_OBJ {
                        if let Some(acc) = self.find_accessor(g, atom) {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            if let Some(setter) = acc.setter {
                                try_or_throw!(self.call_value(setter, Value::from_obj_id(g), &[val]));
                                continue;
                            }
                            if acc.getter.is_some() {
                                if is_strict {
                                    let name = self.interner.resolve(atom).to_owned();
                                    let err = self.throw_type_error(format!(
                                        "Cannot set property '{name}' which has only a getter"
                                    ));
                                    try_or_throw!(Err(err));
                                }
                                continue;
                            }
                        }
                    }
                    let exists = self.get_global(atom).is_some()
                        || (g != INVALID_OBJ && self.heap.get_prop_chain(g, atom).is_some());
                    if is_strict && !exists {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let name = self.interner.resolve(atom).to_owned();
                        let err = self.throw_reference_error(format!("{name} is not defined"));
                        try_or_throw!(Err(err));
                    }
                    if g != INVALID_OBJ && self.is_prop_non_writable(g, atom) {
                        if is_strict {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let name = self.interner.resolve(atom).to_owned();
                            let err = self.throw_type_error(format!(
                                "Cannot assign to read only property '{name}'"
                            ));
                            try_or_throw!(Err(err));
                        }
                        continue;
                    }
                    self.set_global_synced(atom, val);
                }
                Op::DefineGlobal => {
                    let atom = Atom(ins.get_u32());
                    if ins.flags == 1 {
                        // Hoist global `var`: define as undefined ONLY if absent
                        let has_on_obj = self.global_obj != INVALID_OBJ
                            && (self.heap.get_own_prop(self.global_obj, atom).is_some()
                                || self.heap.accessors.contains_key(&(self.global_obj, atom)));
                        if self.get_global(atom).is_none() && !has_on_obj {
                            self.set_global_synced(atom, Value::UNDEFINED);
                        }
                    } else {
                        let val = self.regs[base + ins.dst as usize];
                        self.set_global_synced(atom, val);
                    }
                }
                Op::TypeofGlobal => {
                    let atom = Atom(ins.get_u32());
                    let v = if let Some(v) = self.get_global(atom) {
                        v
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        try_or_throw!(self.get_global_obj_fallback(atom)).unwrap_or(Value::UNDEFINED)
                    };
                    self.regs[base + ins.dst as usize] = self.js_typeof(v);
                }
                Op::GetUpvalue => {
                    let uv_id = self.heap.closures[cid].upvalues[ins.a as usize];
                    let val = match self.heap.upvalues[uv_id as usize] {
                        UpvalueState::Open(slot) => self.regs[slot],
                        UpvalueState::Closed(v) => v,
                    };
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::SetUpvalue => {
                    let uv_id = self.heap.closures[cid].upvalues[ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    match &mut self.heap.upvalues[uv_id as usize] {
                        UpvalueState::Open(slot) => self.regs[*slot] = val,
                        UpvalueState::Closed(v) => *v = val,
                    }
                }
                Op::CloseUpvalues => {
                    self.close_upvalues_from(base + ins.a as usize);
                }
                Op::Add => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        self.regs[base + ins.dst as usize] = match ai.checked_add(bi) {
                            Some(sum) => Value::from_int(sum),
                            None => Value::from_f64((ai as f64) + (bi as f64)),
                        };
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(a.as_number().unwrap() + b.as_number().unwrap());
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] = try_or_throw!(self.try_add_values(a, b));
                    }
                }
                Op::Sub => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        self.regs[base + ins.dst as usize] = match ai.checked_sub(bi) {
                            Some(d) => Value::from_int(d),
                            None => Value::from_f64((ai as f64) - (bi as f64)),
                        };
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(a.as_number().unwrap() - b.as_number().unwrap());
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] = try_or_throw!(self.try_sub_values(a, b));
                    }
                }
                Op::Mul => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        self.regs[base + ins.dst as usize] =
                            if !(ai == 0 && bi < 0) && !(bi == 0 && ai < 0) {
                                match ai.checked_mul(bi) {
                                    Some(p) => Value::from_int(p),
                                    None => Value::from_f64((ai as f64) * (bi as f64)),
                                }
                            } else {
                                Value::from_f64((ai as f64) * (bi as f64))
                            };
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(a.as_number().unwrap() * b.as_number().unwrap());
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        // Fused `(a * b) % m` when liveness analysis proved `Mul`'s dst is dead after `Mod`!
                        if !fuse_ptr.is_null() && unsafe { *fuse_ptr.add(pc - 1) } != 0 {
                            let next_ins = unsafe { *code_ptr.add(pc) };
                            let mv = self.regs[base + next_ins.b as usize];
                            if let Some(mid) = mv.as_bigint_id() {
                                match crate::bigint::bigint_mul_mod_ids(self, aid, bid, mid) {
                                    Ok(v) => {
                                        self.regs[base + next_ins.dst as usize] = v;
                                        pc += 1;
                                        continue;
                                    }
                                    Err(e) => {
                                        self.active_frames[frame_idx].pc = pc as u32;
                                        try_or_throw!(Err(e));
                                    }
                                }
                            }
                        }
                        match crate::bigint::bigint_mul_ids(self, aid, bid) {
                            Ok(v) => self.regs[base + ins.dst as usize] = v,
                            Err(e) => {
                                self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                try_or_throw!(Err(e));
                            }
                        }
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] = try_or_throw!(self.try_mul_values(a, b));
                    }
                }
                Op::Div => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    if a.is_number() && b.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(a.as_number().unwrap() / b.as_number().unwrap());
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] = try_or_throw!(self.try_div_values(a, b));
                    }
                }
                Op::Mod => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        self.regs[base + ins.dst as usize] =
                            if bi != 0 && !(ai == i32::MIN && bi == -1) && !(ai < 0 && ai % bi == 0) {
                                Value::from_int(ai % bi)
                            } else {
                                Value::from_f64((ai as f64) % (bi as f64))
                            };
                    } else if a.is_number() && b.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(a.as_number().unwrap() % b.as_number().unwrap());
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        match crate::bigint::bigint_mod_ids(self, aid, bid) {
                            Ok(v) => self.regs[base + ins.dst as usize] = v,
                            Err(e) => {
                                self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                try_or_throw!(Err(e));
                            }
                        }
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] = try_or_throw!(self.try_mod_values(a, b));
                    }
                }
                Op::Pow => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_number() && bv.is_number() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_f64(av.as_number().unwrap().powf(bv.as_number().unwrap()));
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        if av.is_bigint() || bv.is_bigint() {
                            self.regs[base + ins.dst as usize] =
                                try_or_throw!(crate::bigint::bigint_pow(self, av, bv));
                        } else {
                            let a = try_or_throw!(self.try_to_number(av));
                            let b = try_or_throw!(self.try_to_number(bv));
                            self.regs[base + ins.dst as usize] = Value::from_f64(a.powf(b));
                        }
                    }
                }
                Op::AddIntImm => {
                    let a = self.regs[base + ins.a as usize];
                    let imm = ins.b as i16 as i32;
                    if a.is_int() {
                        let res = match a.as_int_unchecked().checked_add(imm) {
                            Some(s) => Value::from_int(s),
                            None => Value::from_f64((a.as_int_unchecked() as f64) + (imm as f64)),
                        };
                        self.regs[base + ins.dst as usize] = res;
                    } else {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(self.try_add_values(a, Value::from_int(imm)));
                    }
                }
                Op::Inc => {
                    let r = base + ins.dst as usize;
                    let v = self.regs[r];
                    if v.is_int() {
                        let i = v.as_int_unchecked();
                        self.regs[r] = match i.checked_add(1) {
                            Some(n) => Value::from_int(n),
                            None => Value::from_f64((i as f64) + 1.0),
                        };
                    } else if v.is_bigint() {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[r] = try_or_throw!(crate::bigint::bigint_inc(self, v));
                    } else {
                        if !v.is_number() {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        }
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[r] = Value::from_f64(n + 1.0);
                    }
                }
                Op::Dec => {
                    let r = base + ins.dst as usize;
                    let v = self.regs[r];
                    if v.is_int() {
                        let i = v.as_int_unchecked();
                        self.regs[r] = match i.checked_sub(1) {
                            Some(n) => Value::from_int(n),
                            None => Value::from_f64((i as f64) - 1.0),
                        };
                    } else if v.is_bigint() {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[r] = try_or_throw!(crate::bigint::bigint_dec(self, v));
                    } else {
                        if !v.is_number() {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        }
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[r] = Value::from_f64(n - 1.0);
                    }
                }
                Op::BitAnd => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_int() && bv.is_int() {
                        self.regs[base + ins.dst as usize] =
                            Value::from_int(av.as_int_unchecked() & bv.as_int_unchecked());
                    } else if let (Some(aid), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) {
                        if bid == self.heap.bigint_one_id {
                            let ba = &self.heap.bigints[aid as usize];
                            let odd = !ba.is_zero() && (ba.limbs[0] & 1) != 0;
                            self.regs[base + ins.dst as usize] = Value::from_bigint_id(if odd {
                                self.heap.bigint_one_id
                            } else {
                                self.heap.bigint_zero_id
                            });
                        } else {
                            self.regs[base + ins.dst as usize] =
                                try_or_throw!(crate::bigint::bigint_bitand(self, av, bv));
                        }
                    } else if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_bitand(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av));
                        let b = try_or_throw!(self.try_to_i32(bv));
                        self.regs[base + ins.dst as usize] = Value::from_int(a & b);
                    }
                }
                Op::BitOr => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_bitor(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av));
                        let b = try_or_throw!(self.try_to_i32(bv));
                        self.regs[base + ins.dst as usize] = Value::from_int(a | b);
                    }
                }
                Op::BitXor => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_bitxor(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av));
                        let b = try_or_throw!(self.try_to_i32(bv));
                        self.regs[base + ins.dst as usize] = Value::from_int(a ^ b);
                    }
                }
                Op::Shl => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_shl(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av));
                        let b = (try_or_throw!(self.try_to_i32(bv)) as u32) & 0x1F;
                        self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shl(b));
                    }
                }
                Op::Shr => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_int() && bv.is_int() {
                        let a = av.as_int_unchecked();
                        let b = (bv.as_int_unchecked() as u32) & 0x1F;
                        self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shr(b));
                    } else if let (Some(aid), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_shr_ids(self, aid, bid));
                    } else if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_shr(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av));
                        let b = (try_or_throw!(self.try_to_i32(bv)) as u32) & 0x1F;
                        self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shr(b));
                    }
                }
                Op::Ushr => {
                    let av = self.regs[base + ins.a as usize];
                    let bv = self.regs[base + ins.b as usize];
                    if av.is_bigint() || bv.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_ushr(self, av, bv));
                    } else {
                        let a = try_or_throw!(self.try_to_i32(av)) as u32;
                        let b = (try_or_throw!(self.try_to_i32(bv)) as u32) & 0x1F;
                        let r = a.wrapping_shr(b);
                        self.regs[base + ins.dst as usize] = if r <= i32::MAX as u32 {
                            Value::from_int(r as i32)
                        } else {
                            Value::from_f64(r as f64)
                        };
                    }
                }
                Op::Neg => {
                    let v = self.regs[base + ins.a as usize];
                    if v.is_int() {
                        let i = v.as_int_unchecked();
                        self.regs[base + ins.dst as usize] = if i == 0 {
                            Value::from_f64(-0.0)
                        } else if let Some(n) = i.checked_neg() {
                            Value::from_int(n)
                        } else {
                            Value::from_f64(-(i as f64))
                        };
                    } else if v.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_neg(self, v));
                    } else {
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[base + ins.dst as usize] = Value::from_f64(-n);
                    }
                }
                Op::ToNumber => {
                    let v = self.regs[base + ins.a as usize];
                    if ins.flags == 1 {
                        // ToNumeric (postfix ++ / --): preserves BigInt!
                        if v.is_number() || v.is_bigint() {
                            self.regs[base + ins.dst as usize] = v;
                        } else {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            let prim = if v.is_obj() {
                                try_or_throw!(builtins::to_primitive(self, v, true))
                            } else {
                                v
                            };
                            if prim.is_bigint() {
                                self.regs[base + ins.dst as usize] = prim;
                            } else {
                                let n = try_or_throw!(self.try_to_number(prim));
                                self.regs[base + ins.dst as usize] = Value::from_number(n);
                            }
                        }
                    } else {
                        if !v.is_number() {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        }
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[base + ins.dst as usize] = Value::from_number(n);
                    }
                }
                Op::Not => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(!self.is_truthy(v));
                }
                Op::BitNot => {
                    let v = self.regs[base + ins.a as usize];
                    if v.is_bigint() {
                        self.regs[base + ins.dst as usize] =
                            try_or_throw!(crate::bigint::bigint_bitnot(self, v));
                    } else {
                        let i = try_or_throw!(self.try_to_i32(v));
                        self.regs[base + ins.dst as usize] = Value::from_int(!i);
                    }
                }
                Op::Typeof => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = self.js_typeof(v);
                }
                Op::Eq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let eq = if a.is_obj() ^ b.is_obj() {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        try_or_throw!(self.try_abstract_eq(a, b))
                    } else {
                        self.abstract_eq(a, b)
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(eq);
                }
                Op::Neq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let eq = if a.is_obj() ^ b.is_obj() {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        try_or_throw!(self.try_abstract_eq(a, b))
                    } else {
                        self.abstract_eq(a, b)
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(!eq);
                }
                Op::StrictEq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.strict_eq(a, b));
                }
                Op::StrictNeq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(!self.strict_eq(a, b));
                }
                Op::Lt => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = if a.is_int() && b.is_int() {
                        a.as_int_unchecked() < b.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        crate::bigint::bigint_lt_ids(self, aid, bid)
                    } else {
                        try_or_throw!(self.try_lt_values(a, b))
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Lte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = if a.is_int() && b.is_int() {
                        a.as_int_unchecked() <= b.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        crate::bigint::bigint_lte_ids(self, aid, bid)
                    } else {
                        try_or_throw!(self.try_lte_values(a, b))
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Gt => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = if a.is_int() && b.is_int() {
                        b.as_int_unchecked() < a.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        crate::bigint::bigint_lt_ids(self, bid, aid)
                    } else {
                        try_or_throw!(self.try_gt_values(a, b))
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Gte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = if a.is_int() && b.is_int() {
                        b.as_int_unchecked() <= a.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (a.as_bigint_id(), b.as_bigint_id()) {
                        crate::bigint::bigint_lte_ids(self, bid, aid)
                    } else {
                        try_or_throw!(self.try_gte_values(a, b))
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::In => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let key_val = self.regs[base + ins.a as usize];
                    let obj_val = self.regs[base + ins.b as usize];
                    let found = try_or_throw!(self.exec_in_op(key_val, obj_val));
                    self.regs[base + ins.dst as usize] = Value::from_bool(found);
                }
                Op::Instanceof => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let lhs = self.regs[base + ins.a as usize];
                    let rhs = self.regs[base + ins.b as usize];
                    let res = try_or_throw!(self.eval_instanceof(lhs, rhs));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Jump => {
                    let target = ins.get_u32() as usize;
                    if target < pc {
                        if self.interrupt_word_fast() != 0 {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            try_or_throw!(self.poll_budget_tick_cold());
                        }
                        if self.heap.alloc_since_gc >= self.gc_threshold {
                            self.maybe_collect_garbage_safe();
                        }
                        backedges = backedges.wrapping_add(1);
                        if self.jit_enabled && gen_oid.is_none() {
                            let want_osr = if osr_reenter_pending {
                                if self.jit_osr_entries[chunk_idx].is_some() {
                                    true
                                } else {
                                    backedges == 4
                                }
                            } else {
                                backedges == OSR_BACKEDGE_THRESHOLD
                            };
                            if want_osr {
                                osr_reenter_pending = false;
                                match self.try_osr_enter_cold(base, target) {
                                    Some(Ok(OsrOutcome::Finished(out))) => return Ok(out),
                                    Some(Ok(OsrOutcome::ResumeAt(resume_pc))) => {
                                        pc = resume_pc;
                                        backedges = 0;
                                        osr_reenter_pending = true;
                                        continue;
                                    }
                                    Some(Err(err)) => return Err(err),
                                    None => {}
                                }
                            }
                        }
                    }
                    pc = target;
                }
                Op::JumpIfFalse => {
                    if !self.is_truthy(self.regs[base + ins.dst as usize]) {
                        let target = ins.get_u32() as usize;
                        check_backedge_interrupt!(target);
                        if target < pc && self.heap.alloc_since_gc >= self.gc_threshold {
                            self.maybe_collect_garbage_safe();
                        }
                        pc = target;
                    }
                }
                Op::JumpIfTrue => {
                    if self.is_truthy(self.regs[base + ins.dst as usize]) {
                        let target = ins.get_u32() as usize;
                        check_backedge_interrupt!(target);
                        if target < pc && self.heap.alloc_since_gc >= self.gc_threshold {
                            self.maybe_collect_garbage_safe();
                        }
                        pc = target;
                    }
                }
                Op::JumpIfNullish => {
                    if self.regs[base + ins.dst as usize].is_nullish() {
                        let target = ins.get_u32() as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::JumpIfNotNullish => {
                    if !self.regs[base + ins.dst as usize].is_nullish() {
                        let target = ins.get_u32() as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::LtJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    let ok = if l.is_int() && r.is_int() {
                        l.as_int_unchecked() < r.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (l.as_bigint_id(), r.as_bigint_id()) {
                        crate::bigint::bigint_lt_ids(self, aid, bid)
                    } else {
                        try_or_throw!(self.try_lt_values(l, r))
                    };
                    if !ok {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::LteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    let ok = if l.is_int() && r.is_int() {
                        l.as_int_unchecked() <= r.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (l.as_bigint_id(), r.as_bigint_id()) {
                        crate::bigint::bigint_lte_ids(self, aid, bid)
                    } else {
                        try_or_throw!(self.try_lte_values(l, r))
                    };
                    if !ok {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::GtJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    let ok = if l.is_int() && r.is_int() {
                        r.as_int_unchecked() < l.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (l.as_bigint_id(), r.as_bigint_id()) {
                        crate::bigint::bigint_lt_ids(self, bid, aid)
                    } else {
                        try_or_throw!(self.try_gt_values(l, r))
                    };
                    if !ok {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::GteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    let ok = if l.is_int() && r.is_int() {
                        r.as_int_unchecked() <= l.as_int_unchecked()
                    } else if let (Some(aid), Some(bid)) = (l.as_bigint_id(), r.as_bigint_id()) {
                        crate::bigint::bigint_lte_ids(self, bid, aid)
                    } else {
                        try_or_throw!(self.try_gte_values(l, r))
                    };
                    if !ok {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::StrictEqJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !self.strict_eq(l, r) {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::StrictNeqJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if self.strict_eq(l, r) {
                        let target = ins.b as usize;
                        check_backedge_interrupt!(target);
                        pc = target;
                    }
                }
                Op::NewObject => {
                    let id = self.heap.alloc_plain_obj();
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(id);
                }
                Op::NewObjectLiteral => {
                    let site_idx = ins.a as usize;
                    let val_base = base + ins.b as usize;
                    let count = ins.flags as usize;
                    let mut shape = self.program.chunks[chunk_idx].obj_sites[site_idx].cached_shape_id;
                    if shape == u32::MAX {
                        shape = self.resolve_obj_literal_shape(chunk_idx, site_idx);
                    }
                    let id = self.heap.alloc_literal_obj(shape, &self.regs[val_base..val_base + count]);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(id);
                }
                Op::NewArray => {
                    let len = ins.b as usize;
                    let id = if len == 0 {
                        self.heap.alloc_empty_array()
                    } else {
                        let start = base + ins.a as usize;
                        let elems = self.regs[start..start + len].to_vec();
                        self.heap.alloc_array(elems)
                    };
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(id);
                }
                Op::ArrayPush => {
                    let arr_val = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    if let Some(oid) = arr_val.as_obj_id() {
                        let extra = self.heap.ensure_owned_array_id_with_cap(oid, 4) as usize;
                        let prev_cap = self.heap.arrays[extra].capacity();
                        self.heap.arrays[extra].push(val);
                        let new_cap = self.heap.arrays[extra].capacity();
                        if new_cap != prev_cap && self.heap.max_heap_bytes != 0 {
                            self.heap.charge_bytes(
                                (new_cap - prev_cap).saturating_mul(std::mem::size_of::<Value>()),
                            );
                        }
                        self.heap.sync_array_header(extra);
                    }
                }
                Op::ArraySpread => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let arr_val = self.regs[base + ins.dst as usize];
                    let src = self.regs[base + ins.a as usize];
                    let items = try_or_throw!(self.collect_strict_iterable(src));
                    if !items.is_empty() {
                        if let Some(oid) = arr_val.as_obj_id() {
                            let extra =
                                self.heap.ensure_owned_array_id_with_cap(oid, items.len()) as usize;
                            self.heap.arrays[extra].extend(items);
                            self.heap.sync_array_header(extra);
                        }
                    }
                }
                Op::ObjectSpread => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let dst_val = self.regs[base + ins.dst as usize];
                    let src_val = self.regs[base + ins.a as usize];
                    try_or_throw!(self.exec_object_spread(dst_val, src_val));
                }
                Op::GetProp => {
                    let obj = self.regs[base + ins.a as usize];
                    let ic_idx = ins.b as usize;
                    // Inline monomorphic IC hit (zero function call, zero 96B PropIc copy!)
                    if let Some(oid) = obj.as_obj_id() {
                        let o = &self.heap.objects[oid as usize];
                        if o.kind != ObjKind::Proxy && o.kind != ObjKind::ModuleNamespace {
                            let ic = &self.program.chunks[chunk_idx].prop_ics[ic_idx];
                            if ic.state == 1 && ic.shape_id == o.shape {
                                let slot = ic.slot;
                                self.regs[base + ins.dst as usize] = self.heap.get_slot(oid, slot);
                                continue;
                            }
                            if ic.state == 3
                                && ic.shape_id == o.shape
                                && ic.target_shape_id == (self.proto_epoch as u32)
                                && (self.proto_epoch >> 32) == 0
                            {
                                let proto_obj = ic.proto_obj;
                                let slot = ic.slot;
                                self.regs[base + ins.dst as usize] =
                                    self.heap.get_slot(proto_obj, slot);
                                continue;
                            }
                            if ic.state == 5
                                && ic.shape_id == o.shape
                                && ic.target_shape_id == (self.proto_epoch as u32)
                                && (self.proto_epoch >> 32) == 0
                            {
                                self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                                continue;
                            }
                        }
                    }
                    let val = try_or_throw!(self.get_prop_ic_at(
                        obj,
                        chunk_idx,
                        ic_idx,
                        (pc - 1) as u32
                    ));
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::SetProp => {
                    let obj = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    let ic_idx = ins.b as usize;
                    // Inline monomorphic IC hit (zero function call, zero 96B PropIc copy!)
                    if let Some(oid) = obj.as_obj_id() {
                        let o = &self.heap.objects[oid as usize];
                        if o.kind != ObjKind::Proxy
                            && o.kind != ObjKind::ModuleNamespace
                            && (o.flags & (FLAG_NON_EXTENSIBLE | FLAG_FROZEN | FLAG_HAS_OWN_META)) == 0
                        {
                            let ic = &self.program.chunks[chunk_idx].prop_ics[ic_idx];
                            if ic.state == 1 && ic.shape_id == o.shape {
                                let slot = ic.slot;
                                let is_proto = (o.flags & FLAG_IS_PROTO) != 0;
                                self.heap.set_slot(oid, slot, val);
                                if is_proto {
                                    self.bump_proto_epoch();
                                }
                                continue;
                            }
                            if ic.state == 2 && ic.shape_id == o.shape {
                                let target_shape = ic.target_shape_id;
                                let slot = ic.slot;
                                let is_proto = (o.flags & FLAG_IS_PROTO) != 0;
                                self.heap.objects[oid as usize].shape = target_shape;
                                self.heap.set_slot(oid, slot, val);
                                if is_proto {
                                    self.bump_proto_epoch();
                                }
                                continue;
                            }
                        }
                    }
                    try_or_throw!(self.set_prop_ic_at(
                        obj,
                        val,
                        chunk_idx,
                        ic_idx,
                        (pc - 1) as u32
                    ));
                }
                Op::DefineProp => {
                    let obj = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    if let Some(oid) = obj.as_obj_id() {
                        if ins.flags == 1 {
                            self.active_frames[frame_idx].pc = (pc - 1) as u32;
                            if self.interner.resolve(atom).starts_with("__kodra_priv_")
                                && (self.heap.get_own_prop(oid, atom).is_some()
                                    || self.heap.accessors.contains_key(&(oid, atom)))
                            {
                                let err = self.throw_type_error(
                                    "Cannot initialize private field twice on the same object",
                                );
                                try_or_throw!(Err(err));
                            }
                            let o_flags = self.heap.objects[oid as usize].flags;
                            if (o_flags & FLAG_HAS_OWN_META) != 0
                                && matches!(builtins::get_prop_attrs(self, oid, atom), Some((_, _, false)))
                            {
                                let name = self.interner.resolve(atom).to_owned();
                                let err = self.throw_type_error(format!("Cannot redefine property: {name}"));
                                try_or_throw!(Err(err));
                            }
                        }
                        if !self.heap.accessors.is_empty()
                            && self.heap.remove_accessor(oid, atom).is_some()
                        {
                            self.heap.maybe_clear_obj_accessor(oid);
                        }
                        self.heap.set_own_prop(oid, atom, val);
                        if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
                            builtins::set_prop_attrs(self, oid, atom, true, true, true);
                        }
                    }
                }
                Op::DefineComputedProp => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let obj = self.regs[base + ins.dst as usize];
                    let key = self.regs[base + ins.a as usize];
                    let val = self.regs[base + ins.b as usize];
                    if ins.flags == 0 {
                        try_or_throw!(self.define_elem(obj, key, val));
                    } else {
                        try_or_throw!(self.define_computed_method(obj, key, val, ins.flags));
                    }
                }
                Op::DeleteProp => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let obj = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    let ok = try_or_throw!(self.exec_delete_prop(obj, atom));
                    if !ok && self.program.chunks[chunk_idx].is_strict {
                        let name = self.interner.resolve(atom).to_owned();
                        let err = self.throw_type_error(format!(
                            "Cannot delete property '{name}' of object"
                        ));
                        try_or_throw!(Err(err));
                    }
                    self.regs[base + ins.dst as usize] = Value::from_bool(ok);
                }
                Op::GetElem => {
                    let obj = self.regs[base + ins.a as usize];
                    let key = self.regs[base + ins.b as usize];
                    // Fast path for dense array integer indexing (zero touch to active_frames!)
                    let mut fast_done = false;
                    if let (Some(oid), Some(idx)) = (obj.as_obj_id(), key.as_int()) {
                        if idx >= 0 {
                            let o = &self.heap.objects[oid as usize];
                            if o.kind == ObjKind::Array {
                                let arr = &self.heap.arrays[o.extra as usize];
                                if (idx as usize) < arr.len() {
                                    let v = arr[idx as usize];
                                    if v != Value::EMPTY {
                                        self.regs[base + ins.dst as usize] = v;
                                        fast_done = true;
                                    }
                                }
                            }
                        }
                    }
                    if !fast_done {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let val = try_or_throw!(self.get_elem(obj, key));
                        self.regs[base + ins.dst as usize] = val;
                    }
                }
                Op::SetElem => {
                    let obj = self.regs[base + ins.dst as usize];
                    let key = self.regs[base + ins.a as usize];
                    let val = self.regs[base + ins.b as usize];
                    let mut fast_done = false;
                    if let (Some(oid), Some(idx)) = (obj.as_obj_id(), key.as_int()) {
                        if idx >= 0 {
                            let (o_kind, o_flags, o_extra) = {
                                let o = &self.heap.objects[oid as usize];
                                (o.kind, o.flags, o.extra)
                            };
                            if o_kind == ObjKind::Array
                                && (o_flags & (FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META)) == 0
                            {
                                let aid = o_extra as usize;
                                if (idx as usize) < self.heap.arrays[aid].len() {
                                    self.heap.arrays[aid][idx as usize] = val;
                                    fast_done = true;
                                }
                            }
                        }
                    }
                    if !fast_done {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        try_or_throw!(self.set_elem(obj, key, val));
                    }
                }
                Op::DeleteElem => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let obj = self.regs[base + ins.a as usize];
                    let key = self.regs[base + ins.b as usize];
                    let ok = try_or_throw!(self.exec_delete_elem(obj, key));
                    if !ok && self.program.chunks[chunk_idx].is_strict {
                        let err = self.throw_type_error("Cannot delete property of object");
                        try_or_throw!(Err(err));
                    }
                    self.regs[base + ins.dst as usize] = Value::from_bool(ok);
                }
                Op::GetLength => {
                    let obj = self.regs[base + ins.a as usize];
                    if let Some(oid) = obj.as_obj_id() {
                        let o = &self.heap.objects[oid as usize];
                        if o.kind == ObjKind::Array {
                            let extra = o.extra as usize;
                            self.regs[base + ins.dst as usize] = self.heap.array_len_value(extra);
                            continue;
                        }
                    } else if let Some(sid) = obj.as_str_id() {
                        let js = &mut self.heap.strings[sid as usize];
                        let len = if js.is_ascii_fast() {
                            js.len()
                        } else {
                            self.utf16_cache.utf16_len(&self.heap, sid)
                        };
                        self.regs[base + ins.dst as usize] = Value::from_int(len as i32);
                        continue;
                    }
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let val = try_or_throw!(self.exec_get_length_slow(obj));
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::CreateClosure => {
                    let target_chunk = ins.get_u32() as usize;
                    let obj_id = self.exec_create_closure(target_chunk, base, cid);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(obj_id);
                }
                Op::Call => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let arg_start = base + ins.b as usize;
                    let res = if argc == 0 {
                        self.call_value(callee, Value::UNDEFINED, &[])
                    } else if argc <= 4 {
                        let mut a = [Value::UNDEFINED; 4];
                        a[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                        self.call_value(callee, Value::UNDEFINED, &a[..argc])
                    } else {
                        self.call_many_args(callee, Value::UNDEFINED, arg_start, argc)
                    };
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::CallThis => {
                    let op_pc = pc - 1;
                    self.active_frames[frame_idx].pc = op_pc as u32;
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let this_arg = self.regs[base + ins.b as usize];
                    let arg_start = base + ins.b as usize + 1;
                    if let Some(oid) = callee.as_obj_id() {
                        if oid == self.orig_array_push_oid && argc == 1 {
                            if let Some(arr_oid) = this_arg.as_obj_id() {
                                let arr_obj = &self.heap.objects[arr_oid as usize];
                                if arr_obj.kind == ObjKind::Array
                                    && (arr_obj.flags
                                        & (FLAG_IS_PROTO
                                            | FLAG_ARGUMENTS
                                            | FLAG_HAS_OWN_META
                                            | FLAG_FROZEN
                                            | FLAG_SEALED
                                            | FLAG_NON_EXTENSIBLE))
                                        == 0
                                    && self.heap.array_sparse_lengths.is_empty()
                                    && !self.array_or_obj_proto_has_accessor
                                {
                                    let aid =
                                        self.heap.ensure_owned_array_id_with_cap(arr_oid, 4)
                                            as usize;
                                    let val = self.regs[arg_start];
                                    let arr = &mut self.heap.arrays[aid];
                                    let prev_cap = arr.capacity();
                                    arr.push(val);
                                    let new_cap = arr.capacity();
                                    let new_len = arr.len();
                                    self.heap.array_headers[aid] = ArrayHeader {
                                        ptr: arr.as_mut_ptr(),
                                        len: new_len,
                                    };
                                    if new_cap != prev_cap && self.heap.max_heap_bytes != 0 {
                                        self.heap.charge_bytes(
                                            (new_cap - prev_cap)
                                                .saturating_mul(std::mem::size_of::<Value>()),
                                        );
                                    }
                                    self.regs[base + ins.dst as usize] =
                                        Value::from_int(new_len as i32);
                                    continue;
                                }
                            }
                        }
                        let (o_kind, o_extra) = {
                            let o = &self.heap.objects[oid as usize];
                            (o.kind, o.extra)
                        };
                        if o_kind == ObjKind::NativeFn && argc <= 4 {
                            if oid == self.orig_weak_map_get_oid
                                || oid == self.orig_weak_map_set_oid
                                || oid == self.orig_reflect_get_oid
                                || oid == self.orig_reflect_set_oid
                            {
                                let res = self.call_proxy_builtin_from_regs(
                                    oid, this_arg, arg_start, argc,
                                );
                                self.regs[base + ins.dst as usize] = try_or_throw!(res);
                                continue;
                            }
                            let func = self.heap.native_fns[o_extra as usize].func;
                            self.native_depth += 1;
                            let res = if argc == 0 {
                                func(self, this_arg, &[])
                            } else {
                                let mut a = [Value::UNDEFINED; 4];
                                a[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                                func(self, this_arg, &a[..argc])
                            };
                            self.native_depth -= 1;
                            let res = self.post_native_sandbox_check(res);
                            self.regs[base + ins.dst as usize] = try_or_throw!(res);
                            continue;
                        }
                        if o_kind == ObjKind::Closure && argc <= 4 {
                            let res = if argc == 0 {
                                self.call_closure(oid, this_arg, &[])
                            } else {
                                let mut a = [Value::UNDEFINED; 4];
                                a[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                                self.call_closure(oid, this_arg, &a[..argc])
                            };
                            self.regs[base + ins.dst as usize] = try_or_throw!(res);
                            continue;
                        }
                    }
                    let res = self.exec_call_this_slow(
                        chunk_idx,
                        op_pc,
                        callee,
                        this_arg,
                        arg_start,
                        argc,
                    );
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::CallSpread => {
                    let op_pc = pc - 1;
                    self.active_frames[frame_idx].pc = op_pc as u32;
                    let callee = self.regs[base + ins.a as usize];
                    let is_method = ins.flags != 0;
                    let recv = if is_method {
                        self.regs[base + ins.dst as usize]
                    } else {
                        Value::UNDEFINED
                    };
                    let args_val = self.regs[base + ins.b as usize];
                    let res = self.exec_call_spread(
                        chunk_idx,
                        op_pc,
                        callee,
                        recv,
                        args_val,
                        is_method,
                    );
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::Construct => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let arg_start = base + ins.b as usize;
                    let res = self.exec_construct(callee, arg_start, argc);
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::ConstructSpread => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let callee = self.regs[base + ins.a as usize];
                    let args_val = self.regs[base + ins.b as usize];
                    let res = if ins.flags == 1 {
                        let nt = if !self.pending_super_new_target.is_undefined() {
                            let v = self.pending_super_new_target;
                            self.pending_super_new_target = Value::UNDEFINED;
                            v
                        } else {
                            self.current_new_target
                        };
                        self.exec_construct_spread_with_nt(callee, args_val, nt)
                    } else {
                        self.exec_construct_spread(callee, args_val)
                    };
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::Return => {
                    self.clear_frame_pending_finally();
                    return Ok(ExecOutcome::Returned(self.regs[base + ins.a as usize]));
                }
                Op::ReturnUndefined => {
                    self.clear_frame_pending_finally();
                    return Ok(ExecOutcome::Returned(Value::UNDEFINED));
                }
                Op::PushHandler => {
                    self.handlers.push(ExceptionHandler {
                        frame_depth: self.call_depth,
                        base,
                        err_reg: ins.dst,
                        catch_pc: ins.a,
                        finally_pc: ins.b,
                        with_len: self.with_stack.len() as u32,
                    });
                }
                Op::PopHandler => {
                    self.handlers.pop();
                }
                Op::Throw => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let err_val = self.regs[base + ins.a as usize];
                    let is_err_obj = err_val
                        .as_obj_id()
                        .is_some_and(|oid| self.heap.objects[oid as usize].kind == ObjKind::Error);
                    if !is_err_obj {
                        let (frames, trunc, omitted) = self.capture_raw_stack();
                        self.last_throw_frames = frames;
                        self.last_throw_truncated = trunc;
                        self.last_throw_omitted = omitted;
                    }
                    try_or_throw!(Err(err_val));
                }
                Op::EndFinally => {
                    let cur_pc = (pc - 1) as u16;
                    if ins.flags != 0 {
                        // Early abrupt exit (`break`/`continue`/`return`) out of a `finally` block:
                        // pop ONLY the enclosing finally entries whose PC range does NOT contain the
                        // jump target (preserving any outer `finally` that stays active!).
                        let code = &self.program.chunks[chunk_idx].code;
                        let mut target_pc: Option<u16> = None;
                        let mut scan = pc;
                        let limit = (pc + 16).min(code.len());
                        while scan < limit {
                            let s = code[scan];
                            if s.op == Op::Jump {
                                target_pc = Some(s.get_u32() as u16);
                                break;
                            }
                            if matches!(s.op, Op::Return | Op::ReturnUndefined) {
                                break;
                            }
                            scan += 1;
                        }
                        if let Some(tpc) = target_pc {
                            self.pop_exited_pending_finally(tpc);
                        } else if self
                            .pending_finally_stack
                            .last()
                            .is_some_and(|pf| pf.frame_depth == self.call_depth)
                        {
                            self.pending_finally_stack.pop();
                        }
                    } else {
                        // Normal end of a `finally` block at `cur_pc`:
                        // first prune any bypassed inner entries whose range does not cover `cur_pc`.
                        self.pop_exited_pending_finally(cur_pc);
                        if self.pending_finally_stack.last().is_some_and(|pf| {
                            pf.frame_depth == self.call_depth && pf.end_pc == cur_pc
                        }) {
                            let top = self.pending_finally_stack.pop().unwrap();
                            if let Some(err_val) = top.err {
                                try_or_throw!(Err(err_val));
                            } else if let Some(ret_val) = top.ret {
                                if let Some(next_pc) = self.unwind_return(ret_val) {
                                    pc = next_pc;
                                } else {
                                    return Ok(ExecOutcome::Returned(ret_val));
                                }
                            }
                        }
                    }
                }
                Op::ForInKeys => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let obj = self.regs[base + ins.a as usize];
                    let arr = try_or_throw!(self.exec_for_in_keys(obj));
                    self.regs[base + ins.dst as usize] = arr;
                }
                Op::IterInit => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let iterable = self.regs[base + ins.a as usize];
                    let iter = if ins.flags != 0 {
                        try_or_throw!(self.async_iter_init(iterable)).0
                    } else {
                        try_or_throw!(self.iter_init(iterable))
                    };
                    self.regs[base + ins.dst as usize] = iter;
                }
                Op::IterNext => {
                    let iter_val = self.regs[base + ins.a as usize];
                    // Mark done=true before stepping so abrupt next() does not trigger IteratorClose
                    self.regs[base + ins.b as usize] = Value::TRUE;
                    if ins.flags == 0 {
                        if let Some(iter_oid) = iter_val.as_obj_id() {
                            if self.heap.objects[iter_oid as usize].kind == ObjKind::Generator {
                                if let Some(gid) = self.is_native_sync_generator_next(iter_oid) {
                                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                    let (is_simple, g_state, g_chunk) = {
                                        let g = &self.heap.generators[gid];
                                        (g.is_simple, g.state, g.chunk_idx as usize)
                                    };
                                    let step = if is_simple
                                        && matches!(
                                            g_state,
                                            GeneratorState::SuspendedYield
                                                | GeneratorState::SuspendedStart
                                        )
                                        && self.is_chunk_fast_gen(g_chunk)
                                    {
                                        self.step_simple_gen_chain(iter_oid, gid)
                                    } else if is_simple && g_state == GeneratorState::SuspendedYield
                                    {
                                        self.resume_sync_gen_next_fast(iter_oid, gid)
                                    } else {
                                        self.resume_generator_core(
                                            iter_oid,
                                            gid,
                                            GenResume::Next(Value::UNDEFINED),
                                            false,
                                        )
                                    };
                                    match try_or_throw!(step) {
                                        GenStepOut::YieldVal(val) => {
                                            self.regs[base + ins.dst as usize] = val;
                                            self.regs[base + ins.b as usize] = Value::FALSE;
                                        }
                                        GenStepOut::Done(_) => {
                                            self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                                        }
                                        GenStepOut::YieldObj(res_obj) => {
                                            let val = try_or_throw!(
                                                self.get_prop_atom_val(res_obj, atoms::VALUE)
                                            );
                                            self.regs[base + ins.dst as usize] = val;
                                            self.regs[base + ins.b as usize] = Value::FALSE;
                                        }
                                        GenStepOut::SuspendedAwait { .. } => {
                                            self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    if ins.flags != 0 {
                        let can_suspend = !self.fail_on_pending_await
                            && self.program.chunks[chunk_idx].is_async
                            && !self.program.chunks[chunk_idx].is_generator
                            && self.with_stack.is_empty();
                        if can_suspend {
                            let next_fn =
                                try_or_throw!(self.get_prop_atom_val(iter_val, atoms::NEXT));
                            let raw_res = try_or_throw!(self.call_value(next_fn, iter_val, &[]));
                            match try_or_throw!(self.resolve_awaitable_for_async(raw_res)) {
                                AwaitStep::Ready(res_obj) => {
                                    match try_or_throw!(self.unpack_async_iter_result(res_obj)) {
                                        AsyncIterRes::Done => {
                                            self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                                            self.regs[base + ins.b as usize] = Value::TRUE;
                                        }
                                        AsyncIterRes::Value(v) => {
                                            self.regs[base + ins.dst as usize] = v;
                                            self.regs[base + ins.b as usize] = Value::FALSE;
                                        }
                                        AsyncIterRes::SuspendValue(v_prom_oid) => {
                                            self.regs[base + ins.b as usize] = Value::FALSE;
                                            let g_oid = self.suspend_async_frame(
                                                gen_oid,
                                                closure_obj,
                                                chunk_idx,
                                                base,
                                                frame_regs,
                                                this_val,
                                                args,
                                                pc,
                                                ins.dst,
                                                cached_arguments,
                                                ASYNC_SUSPEND_AWAIT,
                                            );
                                            return Ok(ExecOutcome::SuspendedAwait {
                                                gen_oid: g_oid,
                                                awaited_oid: v_prom_oid,
                                            });
                                        }
                                    }
                                }
                                AwaitStep::Suspend(res_prom_oid) => {
                                    let g_oid = self.suspend_async_frame(
                                        gen_oid,
                                        closure_obj,
                                        chunk_idx,
                                        base,
                                        frame_regs,
                                        this_val,
                                        args,
                                        pc,
                                        ins.dst,
                                        cached_arguments,
                                        ins.b,
                                    );
                                    return Ok(ExecOutcome::SuspendedAwait {
                                        gen_oid: g_oid,
                                        awaited_oid: res_prom_oid,
                                    });
                                }
                            }
                        } else {
                            let (val, done) = try_or_throw!(self.async_iter_next(iter_val));
                            self.regs[base + ins.dst as usize] = val;
                            self.regs[base + ins.b as usize] = Value::from_bool(done);
                        }
                    } else {
                        let (val, done) = try_or_throw!(self.iter_next(iter_val));
                        self.regs[base + ins.dst as usize] = val;
                        self.regs[base + ins.b as usize] = Value::from_bool(done);
                    }
                }
                Op::IterClose => {
                    let iter_val = self.regs[base + ins.a as usize];
                    let done_val = self.regs[base + ins.b as usize];
                    if !self.is_truthy(done_val) {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        self.regs[base + ins.b as usize] = Value::TRUE;
                        let is_abrupt = (ins.flags & 1) != 0;
                        let is_async = (ins.flags & 2) != 0;
                        if is_async {
                            let can_suspend = !is_abrupt
                                && !self.fail_on_pending_await
                                && self.program.chunks[chunk_idx].is_async
                                && !self.program.chunks[chunk_idx].is_generator
                                && self.with_stack.is_empty();
                            if can_suspend {
                                if let Some(close_prom_oid) =
                                    try_or_throw!(self.async_iterator_close_suspendable(iter_val))
                                {
                                    let g_oid = self.suspend_async_frame(
                                        gen_oid,
                                        closure_obj,
                                        chunk_idx,
                                        base,
                                        frame_regs,
                                        this_val,
                                        args,
                                        pc,
                                        0,
                                        cached_arguments,
                                        ASYNC_SUSPEND_ITER_CLOSE,
                                    );
                                    return Ok(ExecOutcome::SuspendedAwait {
                                        gen_oid: g_oid,
                                        awaited_oid: close_prom_oid,
                                    });
                                }
                            } else {
                                try_or_throw!(self.async_iterator_close(iter_val, is_abrupt));
                            }
                        } else {
                            try_or_throw!(self.iterator_close(iter_val, is_abrupt));
                        }
                    }
                }
                Op::RequireObjectCoercible => {
                    let v = self.regs[base + ins.a as usize];
                    if v.is_nullish() {
                        self.active_frames[frame_idx].pc = (pc - 1) as u32;
                        let err = self.throw_type_error(
                            "Cannot destructure property of 'undefined' or 'null'",
                        );
                        try_or_throw!(Err(err));
                    }
                }
                Op::ConcatStr => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let start = base + ins.a as usize;
                    let count = ins.b as usize;
                    let val = try_or_throw!(self.exec_concat_str(start, count));
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::WrapPromise => {
                    let val = self.regs[base + ins.a as usize];
                    let p = self.alloc_resolved_promise(val);
                    self.regs[base + ins.dst as usize] = p;
                }
                Op::Await => {
                    let val = self.regs[base + ins.a as usize];
                    // Fast inline path when no microtasks are queued: settled Promise or primitive!
                    if self.microtasks.is_empty() {
                        if let Some(oid) = val.as_obj_id() {
                            let o = &self.heap.objects[oid as usize];
                            if o.kind == ObjKind::Promise {
                                let pid = o.extra;
                                let pd = &self.heap.promises[pid as usize];
                                if pd.state == PromiseState::Fulfilled {
                                    self.regs[base + ins.dst as usize] = pd.result;
                                    continue;
                                }
                                if pd.state == PromiseState::Rejected {
                                    let err = pd.result;
                                    self.mark_promise_handled_pid(pid);
                                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                    try_or_throw!(Err(err));
                                }
                            }
                        } else {
                            self.regs[base + ins.dst as usize] = val;
                            continue;
                        }
                    }
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let can_suspend = !self.fail_on_pending_await
                        && self.program.chunks[chunk_idx].is_async
                        && !self.program.chunks[chunk_idx].is_generator
                        && self.with_stack.is_empty();
                    if can_suspend {
                        match try_or_throw!(self.resolve_awaitable_for_async(val)) {
                            AwaitStep::Ready(awaited) => {
                                self.regs[base + ins.dst as usize] = awaited;
                            }
                            AwaitStep::Suspend(awaited_oid) => {
                                let g_oid = if let Some(existing) = gen_oid {
                                    self.save_generator_suspension(
                                        existing,
                                        base,
                                        frame_regs,
                                        pc,
                                        ins.dst,
                                        cached_arguments,
                                        None,
                                        None,
                                        false,
                                        false,
                                    );
                                    existing
                                } else {
                                    self.create_async_suspension_gen(
                                        closure_obj,
                                        chunk_idx,
                                        base,
                                        frame_regs,
                                        this_val,
                                        args,
                                        pc,
                                        ins.dst,
                                        cached_arguments,
                                    )
                                };
                                return Ok(ExecOutcome::SuspendedAwait {
                                    gen_oid: g_oid,
                                    awaited_oid,
                                });
                            }
                        }
                    } else {
                        let awaited = try_or_throw!(self.await_value(val));
                        self.regs[base + ins.dst as usize] = awaited;
                    }
                }
                Op::Yield => {
                    if ins.flags == 0 {
                        if let Some(g_oid) = gen_oid {
                            let is_async = self.program.chunks[chunk_idx].is_async;
                            if !is_async {
                                let yielded = self.regs[base + ins.a as usize];
                                let gid = self.heap.objects[g_oid as usize].extra as usize;
                                // Inline zero-overhead suspension for simple sync generators!
                                if self.handlers.last().is_none_or(|h| h.frame_depth != self.call_depth)
                                    && self.open_upvalues.is_empty()
                                    && cached_arguments.is_none()
                                    && self
                                        .pending_finally_stack
                                        .last()
                                        .is_none_or(|pf| pf.frame_depth != self.call_depth)
                                    && self.heap.generators[gid].saved_args.is_empty()
                                    && self.heap.generators[gid].args_obj.is_none()
                                {
                                    let g = &mut self.heap.generators[gid];
                                    g.pc = pc;
                                    g.yield_dst = ins.dst;
                                    if g.saved_regs.len() == frame_regs {
                                        g.saved_regs
                                            .copy_from_slice(&self.regs[base..base + frame_regs]);
                                    } else {
                                        g.saved_regs.clear();
                                        g.saved_regs
                                            .extend_from_slice(&self.regs[base..base + frame_regs]);
                                    }
                                    g.state = GeneratorState::SuspendedYield;
                                    g.is_simple = true;
                                    return Ok(ExecOutcome::YieldedVal(yielded));
                                }
                                self.active_frames[frame_idx].pc = (pc - 1) as u32;
                                self.save_generator_suspension(
                                    g_oid,
                                    base,
                                    frame_regs,
                                    pc,
                                    ins.dst,
                                    cached_arguments,
                                    None,
                                    None,
                                    false,
                                    false,
                                );
                                return Ok(ExecOutcome::YieldedVal(yielded));
                            }
                        }
                    }
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    if ins.flags == 1 {
                        let g_oid = try_or_throw!(self.create_initial_generator(
                            closure_obj,
                            chunk_idx,
                            base,
                            frame_regs,
                            this_val,
                            args,
                            pc,
                            cached_arguments,
                        ));
                        return Ok(ExecOutcome::CreatedGen(g_oid));
                    }
                    let is_async = self.program.chunks[chunk_idx].is_async;
                    let mut yielded = self.regs[base + ins.a as usize];
                    if is_async {
                        yielded = try_or_throw!(self.await_value(yielded));
                    }
                    if let Some(g_oid) = gen_oid {
                        self.save_generator_suspension(
                            g_oid,
                            base,
                            frame_regs,
                            pc,
                            ins.dst,
                            cached_arguments,
                            None,
                            None,
                            false,
                            false,
                        );
                        return Ok(ExecOutcome::YieldedVal(yielded));
                    }
                    self.regs[base + ins.dst as usize] = yielded;
                }
                Op::YieldStar => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let iterable = self.regs[base + ins.a as usize];
                    match try_or_throw!(self.exec_yield_star(
                        chunk_idx,
                        base,
                        frame_regs,
                        pc,
                        ins.dst,
                        gen_oid,
                        cached_arguments,
                        iterable,
                    )) {
                        YieldStarOutcome::Continue(val) => {
                            self.regs[base + ins.dst as usize] = val;
                        }
                        YieldStarOutcome::ReturnOutcome(outcome) => {
                            return Ok(outcome);
                        }
                        YieldStarOutcome::JumpPc(next_pc) => {
                            pc = next_pc;
                        }
                    }
                }
                Op::CreateClass => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let ctor_val = self.regs[base + ins.a as usize];
                    let super_val = if ins.b != 0xFFFF {
                        Some(self.regs[base + ins.b as usize])
                    } else {
                        None
                    };
                    let res = try_or_throw!(self.exec_create_class(ctor_val, super_val));
                    self.regs[base + ins.dst as usize] = res;
                }
                Op::DefineMethod => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    let target = self.regs[base + ins.dst as usize];
                    let func = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    if let Some(oid) = target.as_obj_id() {
                        try_or_throw!(self.define_method_on_obj(oid, atom, None, func, ins.flags));
                    }
                }
                Op::DynamicImport => {
                    self.active_frames[frame_idx].pc = (pc - 1) as u32;
                    self.dynamic_import_since_ckpt = true;
                    let spec = self.regs[base + ins.a as usize];
                    let phase = ins.flags & 3;
                    let opts = if (ins.flags & 4) != 0 {
                        Some(self.regs[base + ins.b as usize])
                    } else {
                        None
                    };
                    let prom = try_or_throw!(crate::modules::dynamic_import_with_phase(
                        self, spec, opts, phase
                    ));
                    self.regs[base + ins.dst as usize] = prom;
                }
                Op::LoadImportMeta => {
                    let meta = crate::modules::load_import_meta(self);
                    self.regs[base + ins.dst as usize] = meta;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_get_global_missing(&mut self, atom: Atom) -> Value {
        let name = self.interner.resolve(atom).to_owned();
        let (hint, rep) = match self.suggest_reference_error(&name) {
            Some((h, r)) => (Some(h), Some(r)),
            None => (None, None),
        };
        self.alloc_rich_error(
            "ReferenceError",
            format!("{name} is not defined"),
            Some(codes::E3001_REFERENCE_ERROR),
            hint,
            rep,
            None,
        )
    }

    #[cold]
    #[inline(never)]
    fn resolve_obj_literal_shape(&mut self, chunk_idx: usize, site_idx: usize) -> u32 {
        let keys = self.program.chunks[chunk_idx].obj_sites[site_idx].keys.clone();
        let shape = self.heap.shapes.shape_for_keys(self.heap.object_proto, &keys);
        self.program.chunks[chunk_idx].obj_sites[site_idx].cached_shape_id = shape;
        shape
    }

    #[inline(never)]
    pub(crate) fn exec_in_op(&mut self, key_val: Value, obj_val: Value) -> Result<bool, Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot use 'in' operator on non-object"));
        };
        let atom = builtins::val_to_prop_key_atom(self, key_val)?;
        let mut cur = oid;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let co = self.heap.objects[cur as usize];
            if co.kind == ObjKind::Proxy {
                let kv = builtins::atom_to_key_val(self, atom);
                return crate::proxy_reflect::proxy_has(self, cur, kv);
            }
            if co.kind == ObjKind::ModuleNamespace {
                return Ok(crate::modules::module_ns_has(self, cur, atom));
            }
            if co.kind == ObjKind::TypedArray {
                let ks = self.interner.resolve(atom).to_owned();
                if crate::typed_array::has_typed_array_elem(self, cur, &ks) {
                    return Ok(true);
                }
            }
            if co.kind == ObjKind::Array && (co.flags & builtins::FLAG_IS_ITERATOR) == 0 {
                if atom == atoms::LENGTH {
                    return Ok(true);
                }
                let ks = self.interner.resolve(atom);
                if let Some(idx) = parse_canonical_array_index(ks) {
                    let arr = &self.heap.arrays[co.extra as usize];
                    if (idx as usize) < arr.len() && arr[idx as usize] != Value::EMPTY {
                        return Ok(true);
                    }
                }
            }
            if matches!(co.kind, ObjKind::Closure | ObjKind::BoundFn)
                && (atom == atoms::LENGTH || atom == atoms::NAME)
                && !builtins::is_virtual_prop_deleted(self, cur, atom)
            {
                return Ok(true);
            }
            if self.heap.get_own_prop(cur, atom).is_some()
                || self.heap.accessors.contains_key(&(cur, atom))
            {
                return Ok(true);
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        Ok(false)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_object_spread(&mut self, dst_val: Value, src_val: Value) -> Result<(), Value> {
        if let (Some(doid), Some(soid)) = (dst_val.as_obj_id(), src_val.as_obj_id()) {
            let src_kind = self.heap.objects[soid as usize].kind;
            let src_extra = self.heap.objects[soid as usize].extra;
            if src_kind == ObjKind::Proxy {
                let own = crate::proxy_reflect::proxy_own_keys(self, soid)?;
                let enum_atom = self.cached_atoms.enumerable;
                for kv in own {
                    let desc = crate::proxy_reflect::proxy_get_own_prop_desc(self, soid, kv)?;
                    let Some(desc_oid) = desc.as_obj_id() else { continue };
                    let is_enum = builtins::get_prop_atom_checked(self, desc_oid, enum_atom)
                        .map(|v| self.is_truthy(v))?;
                    if is_enum {
                        let v = crate::proxy_reflect::proxy_get_normalized(self, soid, kv, src_val)?;
                        let atom = builtins::val_to_prop_key_atom(self, kv)?;
                        self.heap.set_own_prop(doid, atom, v);
                    }
                }
                return Ok(());
            }
            if src_kind == ObjKind::Array {
                let elems = self.heap.arrays[src_extra as usize].clone();
                for (i, v) in elems.into_iter().enumerate() {
                    if v == Value::EMPTY {
                        continue;
                    }
                    let atom = self.u32_key_atom(i as u32);
                    self.heap.set_own_prop(doid, atom, v);
                }
            }
            let shape_id = self.heap.objects[soid as usize].shape;
            let keys = self.heap.shapes.get(shape_id).prop_order.clone();
            for (slot, k) in keys.into_iter().enumerate() {
                let resolved = self.interner.resolve(k);
                if resolved.starts_with('\x01') && !resolved.starts_with("\x01sym:") {
                    continue;
                }
                if let Some((_, enumerable, _)) = builtins::get_prop_attrs(self, soid, k) {
                    if !enumerable {
                        continue;
                    }
                }
                let v = self.heap.get_slot(soid, slot as u16);
                self.heap.set_own_prop(doid, k, v);
            }
            if !self.heap.accessors.is_empty()
                && (self.heap.objects[soid as usize].flags & FLAG_HAS_OWN_META) != 0
            {
                let acc_atoms: Vec<Atom> = self
                    .heap
                    .accessors
                    .keys()
                    .filter_map(|&(o, a)| if o == soid { Some(a) } else { None })
                    .collect();
                for k in acc_atoms {
                    let resolved = self.interner.resolve(k);
                    if resolved.starts_with('\x01') && !resolved.starts_with("\x01sym:") {
                        continue;
                    }
                    if let Some((_, enumerable, _)) = builtins::get_prop_attrs(self, soid, k) {
                        if !enumerable {
                            continue;
                        }
                    }
                    let v = self.get_prop_atom_val(src_val, k)?;
                    self.heap.set_own_prop(doid, k, v);
                }
            }
        } else if let (Some(doid), Some(sid)) = (dst_val.as_obj_id(), src_val.as_str_id()) {
            let chars: Vec<char> = self.heap.str_ref(sid).chars().collect();
            let mut cbuf = [0u8; 4];
            for (i, ch) in chars.into_iter().enumerate() {
                let atom = self.u32_key_atom(i as u32);
                let cs = ch.encode_utf8(&mut cbuf);
                let v = Value::from_str_id(self.heap.alloc_str(cs));
                self.heap.set_own_prop(doid, atom, v);
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_delete_prop(&mut self, obj: Value, atom: Atom) -> Result<bool, Value> {
        if obj.is_nullish() {
            return Err(self.throw_type_error("Cannot convert undefined or null to object"));
        }
        let Some(oid) = obj.as_obj_id() else {
            return Ok(true);
        };
        let (o_kind, o_flags) = {
            let o = &self.heap.objects[oid as usize];
            (o.kind, o.flags)
        };
        if o_kind == ObjKind::Proxy {
            let kv = self.atom_to_str_val(atom);
            crate::proxy_reflect::proxy_delete(self, oid, kv)
        } else if o_kind == ObjKind::ModuleNamespace {
            Ok(!crate::modules::module_ns_has(self, oid, atom))
        } else if atom == atoms::LENGTH && o_kind == ObjKind::Array {
            Ok(false)
        } else if atom == atoms::PROTOTYPE
            && o_kind == ObjKind::Closure
            && self.heap.get_own_prop(oid, atoms::PROTOTYPE).is_some()
            && !matches!(builtins::get_prop_attrs(self, oid, atoms::PROTOTYPE), Some((_, _, true)))
        {
            Ok(false)
        } else if (o_flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
            let has_virtual = (atom == atoms::LENGTH || atom == atoms::NAME)
                && matches!(o_kind, ObjKind::Closure | ObjKind::BoundFn)
                && !builtins::is_virtual_prop_deleted(self, oid, atom);
            Ok(!has_virtual
                && self.heap.get_own_prop(oid, atom).is_none()
                && !self.heap.accessors.contains_key(&(oid, atom)))
        } else if (o_flags & FLAG_HAS_OWN_META) != 0
            && matches!(builtins::get_prop_attrs(self, oid, atom), Some((_, _, false)))
        {
            Ok(false)
        } else {
            if self.heap.remove_accessor(oid, atom).is_some() {
                self.heap.maybe_clear_obj_accessor(oid);
            }
            let _ = self.heap.delete_own_prop(oid, atom);
            self.note_proto_mutation(oid);
            if oid == self.global_obj {
                self.clear_global_slot(atom);
            }
            if (atom == atoms::LENGTH || atom == atoms::NAME)
                && matches!(o_kind, ObjKind::Closure | ObjKind::BoundFn | ObjKind::NativeFn)
            {
                builtins::mark_virtual_prop_deleted(self, oid, atom);
            } else {
                builtins::clear_prop_attrs(self, oid, atom);
            }
            Ok(true)
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_delete_elem(&mut self, obj: Value, key: Value) -> Result<bool, Value> {
        if obj.is_nullish() {
            return Err(self.throw_type_error("Cannot convert undefined or null to object"));
        }
        let Some(oid) = obj.as_obj_id() else {
            return Ok(true);
        };
        let (o_kind, o_flags, o_extra) = {
            let o = &self.heap.objects[oid as usize];
            (o.kind, o.flags, o.extra)
        };
        if o_kind == ObjKind::Proxy {
            return crate::proxy_reflect::proxy_delete(self, oid, key);
        }
        if o_kind == ObjKind::ModuleNamespace {
            if let Some(sym_id) = key.as_sym_id() {
                let atom = self.symbol_key_atom(sym_id);
                return Ok(!crate::modules::module_ns_has(self, oid, atom));
            }
            let atom = if let Some(sid) = key.as_str_id() {
                self.str_id_to_atom(sid)
            } else {
                let ks = self.val_to_rust_string(key);
                self.interner.intern(&ks)
            };
            return Ok(!crate::modules::module_ns_has(self, oid, atom));
        }
        let sealed = (o_flags & (FLAG_SEALED | FLAG_FROZEN)) != 0;
        let has_meta = (o_flags & FLAG_HAS_OWN_META) != 0;
        if let Some(sym_id) = key.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            if sealed {
                Ok(self.heap.get_own_prop(oid, atom).is_none()
                    && !self.heap.accessors.contains_key(&(oid, atom)))
            } else if has_meta
                && matches!(builtins::get_prop_attrs(self, oid, atom), Some((_, _, false)))
            {
                Ok(false)
            } else {
                if self.heap.remove_accessor(oid, atom).is_some() {
                    self.heap.maybe_clear_obj_accessor(oid);
                }
                let ok = self.heap.delete_own_prop(oid, atom);
                self.note_proto_mutation(oid);
                Ok(ok)
            }
        } else {
            let key_sid = key.as_str_id();
            let k_owned;
            let k: &str = if let Some(sid) = key_sid {
                self.heap.str_ref(sid)
            } else {
                k_owned = self.val_to_rust_string(key);
                &k_owned
            };
            if o_kind == ObjKind::TypedArray {
                // ECMA-262 §10.4.5.4 TypedArray.[[Delete]](P): valid integer index returns false; invalid numeric index returns true.
                if crate::typed_array::has_typed_array_elem(self, oid, k) {
                    return Ok(false);
                }
                if k == "-0"
                    || k == "NaN"
                    || k == "Infinity"
                    || k == "-Infinity"
                    || k.parse::<f64>().is_ok_and(|n| {
                        let s = self.val_to_rust_string(Value::from_f64(n));
                        s == k
                    })
                {
                    return Ok(true);
                }
            }
            if o_kind == ObjKind::Array && k == "length" {
                Ok(false)
            } else if o_kind == ObjKind::Closure
                && k == "prototype"
                && self.heap.get_own_prop(oid, atoms::PROTOTYPE).is_some()
                && !matches!(builtins::get_prop_attrs(self, oid, atoms::PROTOTYPE), Some((_, _, true)))
            {
                Ok(false)
            } else if o_kind == ObjKind::Array
                && parse_canonical_array_index(k)
                    .is_some_and(|idx| (idx as usize) < self.heap.arrays[o_extra as usize].len())
            {
                let idx = parse_canonical_array_index(k).unwrap() as usize;
                let looked_atom = if let Some(sid) = key_sid {
                    self.lookup_str_atom_cached(sid)
                } else {
                    self.interner.lookup(k)
                };
                let non_cfg = has_meta
                    && looked_atom.is_some_and(|a| {
                        matches!(builtins::get_prop_attrs(self, oid, a), Some((_, _, false)))
                    });
                let has_el = self.heap.arrays[o_extra as usize][idx] != Value::EMPTY;
                if (sealed && has_el) || non_cfg {
                    Ok(false)
                } else {
                    self.heap.arrays[o_extra as usize][idx] = Value::EMPTY;
                    if let Some(a) = looked_atom {
                        if self.heap.remove_accessor(oid, a).is_some() {
                            self.heap.maybe_clear_obj_accessor(oid);
                        }
                    }
                    Ok(true)
                }
            } else {
                let atom = if let Some(sid) = key_sid {
                    self.str_id_to_atom(sid)
                } else {
                    self.interner.intern(k)
                };
                if sealed {
                    let has_virtual = (atom == atoms::LENGTH || atom == atoms::NAME)
                        && matches!(o_kind, ObjKind::Closure | ObjKind::BoundFn)
                        && !builtins::is_virtual_prop_deleted(self, oid, atom);
                    Ok(!has_virtual
                        && self.heap.get_own_prop(oid, atom).is_none()
                        && !self.heap.accessors.contains_key(&(oid, atom)))
                } else if has_meta
                    && matches!(builtins::get_prop_attrs(self, oid, atom), Some((_, _, false)))
                {
                    Ok(false)
                } else {
                    if self.heap.remove_accessor(oid, atom).is_some() {
                        self.heap.maybe_clear_obj_accessor(oid);
                    }
                    let _ = self.heap.delete_own_prop(oid, atom);
                    self.note_proto_mutation(oid);
                    if oid == self.global_obj {
                        self.clear_global_slot(atom);
                    }
                    if (atom == atoms::LENGTH || atom == atoms::NAME)
                        && matches!(o_kind, ObjKind::Closure | ObjKind::BoundFn | ObjKind::NativeFn)
                    {
                        builtins::mark_virtual_prop_deleted(self, oid, atom);
                    }
                    Ok(true)
                }
            }
        }
    }

    #[inline(never)]
    fn exec_get_length_slow(&mut self, obj: Value) -> Result<Value, Value> {
        if let Some(oid) = obj.as_obj_id() {
            let o_kind = self.heap.objects[oid as usize].kind;
            if o_kind == ObjKind::Proxy {
                let kv = self.atom_to_str_val(atoms::LENGTH);
                crate::proxy_reflect::proxy_get_normalized(self, oid, kv, obj)
            } else if o_kind == ObjKind::TypedArray {
                Ok(Value::from_number(
                    crate::typed_array::typed_array_length(self, oid) as f64,
                ))
            } else if matches!(o_kind, ObjKind::Closure | ObjKind::BoundFn)
                && self.heap.get_own_prop(oid, atoms::LENGTH).is_none()
                && !self.heap.accessors.contains_key(&(oid, atoms::LENGTH))
                && !builtins::is_virtual_prop_deleted(self, oid, atoms::LENGTH)
            {
                Ok(Value::from_int(builtins::fn_length_of_obj(self, oid)))
            } else if let Some(acc) = self.find_accessor(oid, atoms::LENGTH) {
                if let Some(getter) = acc.getter {
                    self.call_value(getter, obj, &[])
                } else {
                    Ok(Value::UNDEFINED)
                }
            } else if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atoms::LENGTH) {
                Ok(v)
            } else {
                Ok(Value::UNDEFINED)
            }
        } else {
            self.get_prim_prop(obj, atoms::LENGTH)
        }
    }

    #[inline(never)]
    fn exec_create_closure(&mut self, target_chunk: usize, base: usize, cid: usize) -> u32 {
        let descs = self.program.chunks[target_chunk].upvalues.clone();
        let mut uvs = Vec::with_capacity(descs.len());
        for d in descs {
            if d.is_local {
                uvs.push(self.capture_upvalue(base + d.index as usize));
            } else {
                uvs.push(self.heap.closures[cid].upvalues[d.index as usize]);
            }
        }
        let obj_id = self.heap.alloc_closure(target_chunk as u32, uvs);
        self.init_closure_proto(obj_id, target_chunk);
        obj_id
    }

    #[cold]
    #[inline(never)]
    fn exec_call_this_slow(
        &mut self,
        chunk_idx: usize,
        op_pc: usize,
        callee: Value,
        this_arg: Value,
        arg_start: usize,
        argc: usize,
    ) -> Result<Value, Value> {
        if !builtins::is_callable(self, callee) {
            let err = if let Some((msg, hint, rep, sp)) =
                self.diagnose_call_this_error(chunk_idx, op_pc, this_arg, callee)
            {
                self.alloc_rich_error(
                    "TypeError",
                    msg,
                    Some(codes::E3002_TYPE_ERROR),
                    hint,
                    rep,
                    sp,
                )
            } else {
                self.throw_type_error(format!(
                    "{} is not a function",
                    self.val_to_rust_string(callee)
                ))
            };
            return Err(err);
        }
        self.call_many_args(callee, this_arg, arg_start, argc)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_call_spread(
        &mut self,
        chunk_idx: usize,
        op_pc: usize,
        callee: Value,
        recv: Value,
        args_val: Value,
        is_method: bool,
    ) -> Result<Value, Value> {
        let args = self.collect_strict_iterable(args_val)?;
        if is_method && !builtins::is_callable(self, callee) {
            if let Some((msg, hint, rep, sp)) =
                self.diagnose_call_this_error(chunk_idx, op_pc, recv, callee)
            {
                let err = self.alloc_rich_error(
                    "TypeError",
                    msg,
                    Some(codes::E3002_TYPE_ERROR),
                    hint,
                    rep,
                    sp,
                );
                return Err(err);
            }
        }
        let root_mark = self.temp_roots.len();
        self.temp_roots.extend_from_slice(&args);
        let res = self.call_value(callee, recv, &args);
        self.temp_roots.truncate(root_mark);
        res
    }

    #[inline(never)]
    fn exec_construct(&mut self, callee: Value, arg_start: usize, argc: usize) -> Result<Value, Value> {
        let mut small_args = [Value::UNDEFINED; 8];
        if argc <= 8 {
            small_args[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
            self.construct_value(callee, &small_args[..argc])
        } else {
            let vec_args = self.regs[arg_start..arg_start + argc].to_vec();
            self.construct_value(callee, &vec_args)
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_construct_spread(&mut self, callee: Value, args_val: Value) -> Result<Value, Value> {
        self.exec_construct_spread_with_nt(callee, args_val, callee)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_construct_spread_with_nt(
        &mut self,
        callee: Value,
        args_val: Value,
        new_target: Value,
    ) -> Result<Value, Value> {
        let pushed_jit_frame = self.maybe_push_active_jit_closure_frame();
        let args = match self.collect_strict_iterable(args_val) {
            Ok(a) => a,
            Err(e) => {
                if pushed_jit_frame {
                    self.active_frames.pop();
                }
                return Err(e);
            }
        };
        let root_mark = self.temp_roots.len();
        self.temp_roots.extend_from_slice(&args);
        let res = self.construct_value_with_new_target(callee, &args, new_target);
        self.temp_roots.truncate(root_mark);
        if pushed_jit_frame {
            self.active_frames.pop();
        }
        res
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_for_in_keys(&mut self, obj: Value) -> Result<Value, Value> {
        if let Some(oid) = obj.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            if o.kind == ObjKind::Plain
                && (o.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
                && o.shape != 0
            {
                let sh = self.heap.shapes.get(o.shape);
                let proto = sh.proto;
                let has_non_enum = sh.has_non_enumerable();
                let proto_clean = proto == INVALID_OBJ
                    || (proto == self.heap.object_proto
                        && self.heap.objects[proto as usize].shape
                            == self.clean_object_proto_shape);
                if proto_clean {
                    if !has_non_enum && self.ensure_shape_own_keys_cache(o.shape) {
                        let n = self.heap.shape_own_keys_cache[&o.shape].1.len();
                        if n <= 64 {
                            let mut stack = [Value::UNDEFINED; 64];
                            {
                                let sids = &self.heap.shape_own_keys_cache[&o.shape].1;
                                for (i, &sid) in sids.iter().enumerate() {
                                    stack[i] = Value::from_str_id(sid);
                                }
                            }
                            return Ok(Value::from_obj_id(
                                self.heap.alloc_array_from_slice(&stack[..n]),
                            ));
                        }
                        let vals: Vec<Value> = self.heap.shape_own_keys_cache[&o.shape]
                            .1
                            .iter()
                            .map(|&sid| Value::from_str_id(sid))
                            .collect();
                        return Ok(Value::from_obj_id(self.heap.alloc_array_from_slice(&vals)));
                    } else if has_non_enum && self.ensure_shape_enum_keys_cache(o.shape) {
                        let n = self.heap.shape_enum_keys_cache[&o.shape].sids.len();
                        if n <= 64 {
                            let mut stack = [Value::UNDEFINED; 64];
                            {
                                let sids = &self.heap.shape_enum_keys_cache[&o.shape].sids;
                                for (i, &sid) in sids.iter().enumerate() {
                                    stack[i] = Value::from_str_id(sid);
                                }
                            }
                            return Ok(Value::from_obj_id(
                                self.heap.alloc_array_from_slice(&stack[..n]),
                            ));
                        }
                        let vals: Vec<Value> = self.heap.shape_enum_keys_cache[&o.shape]
                            .sids
                            .iter()
                            .map(|&sid| Value::from_str_id(sid))
                            .collect();
                        return Ok(Value::from_obj_id(self.heap.alloc_array_from_slice(&vals)));
                    }
                }
            }
        }
        let mut keys = Vec::new();
        if let Some(oid) = obj.as_obj_id() {
            let (o_kind, o_extra) = {
                let o = &self.heap.objects[oid as usize];
                (o.kind, o.extra)
            };
            if o_kind == ObjKind::Proxy {
                let own = crate::proxy_reflect::proxy_own_keys(self, oid)?;
                let enum_atom = self.cached_atoms.enumerable;
                for k in own {
                    if !k.is_sym() {
                        let desc = crate::proxy_reflect::proxy_get_own_prop_desc(self, oid, k)?;
                        if let Some(doid) = desc.as_obj_id() {
                            let e = self
                                .heap
                                .get_prop_chain(doid, enum_atom)
                                .map(|(v, _, _)| self.is_truthy(v))
                                .unwrap_or(false);
                            if e {
                                keys.push(k);
                            }
                        }
                    }
                }
                return Ok(Value::from_obj_id(self.heap.alloc_array(keys)));
            } else if o_kind == ObjKind::TypedArray {
                for s in crate::typed_array::typed_array_own_index_keys(self, oid) {
                    keys.push(Value::from_str_id(self.heap.alloc_str(&s)));
                }
            } else if o_kind == ObjKind::Array {
                let len = self.heap.arrays[o_extra as usize].len();
                for i in 0..len {
                    if self.heap.arrays[o_extra as usize][i] == Value::EMPTY {
                        continue;
                    }
                    let s = self.heap.alloc_string(i.to_string());
                    keys.push(Value::from_str_id(s));
                }
            }
            let mut seen = rustc_hash::FxHashSet::default();
            let mut cur = oid;
            let mut depth = 0;
            while cur != INVALID_OBJ && depth < 64 {
                if cur == self.heap.object_proto || cur == self.heap.array_proto {
                    break;
                }
                let shape = self.heap.objects[cur as usize].shape;
                let prop_order = self.heap.shapes.get(shape).prop_order.clone();
                for atom in prop_order {
                    if seen.insert(atom) {
                        let resolved = self.interner.resolve(atom);
                        if resolved.starts_with('\x01') {
                            continue;
                        }
                        if let Some((_, enumerable, _)) = builtins::get_prop_attrs(self, cur, atom) {
                            if !enumerable {
                                continue;
                            }
                        }
                        let s = resolved.to_owned();
                        let sid = self.heap.alloc_str(&s);
                        keys.push(Value::from_str_id(sid));
                    }
                }
                if !self.heap.accessors.is_empty()
                    && (self.heap.objects[cur as usize].flags & FLAG_HAS_OWN_META) != 0
                {
                    let acc_atoms: Vec<Atom> = self
                        .heap
                        .accessors
                        .keys()
                        .filter_map(|&(o, a)| if o == cur { Some(a) } else { None })
                        .collect();
                    for atom in acc_atoms {
                        if seen.insert(atom) {
                            let resolved = self.interner.resolve(atom);
                            if resolved.starts_with('\x01') {
                                continue;
                            }
                            if let Some((_, enumerable, _)) =
                                builtins::get_prop_attrs(self, cur, atom)
                            {
                                if !enumerable {
                                    continue;
                                }
                            }
                            let s = resolved.to_owned();
                            let sid = self.heap.alloc_str(&s);
                            keys.push(Value::from_str_id(sid));
                        }
                    }
                }
                cur = self.heap.get_proto(cur);
                depth += 1;
            }
        } else if let Some(sid) = obj.as_str_id() {
            let len = self.utf16_cache.utf16_len(&self.heap, sid);
            let mut buf = [0u8; 16];
            for i in 0..len {
                let s = self.heap.alloc_str(format_u32_stack(i as u32, &mut buf));
                keys.push(Value::from_str_id(s));
            }
        }
        Ok(Value::from_obj_id(self.heap.alloc_array(keys)))
    }

    #[inline(never)]
    fn exec_concat_str(&mut self, mut start: usize, mut count: usize) -> Result<Value, Value> {
        const STACK_CAP: usize = 512;
        while count > 0
            && self.regs[start]
                .as_str_id()
                .is_some_and(|sid| sid == 0 || self.heap.strings[sid as usize].is_empty())
        {
            start += 1;
            count -= 1;
        }
        if count == 0 {
            return Ok(Value::from_str_id(0));
        }
        if count == 1 && self.regs[start].is_str() {
            return Ok(self.regs[start]);
        }
        if count >= 2 {
            if let Some(sid0) = self.regs[start].as_str_id() {
                if self.heap.strings[sid0 as usize].len() >= crate::heap::JS_STR_SLICE_MIN_LEN {
                    if count == 2 {
                        if let Some(sid1) = self.regs[start + 1].as_str_id() {
                            return Ok(Value::from_str_id(self.heap.concat_str_ids(sid0, sid1)));
                        }
                    }
                    let mut tail_buf = [std::mem::MaybeUninit::<u8>::uninit(); STACK_CAP];
                    let dst_base = tail_buf.as_mut_ptr() as *mut u8;
                    let mut pos = 0usize;
                    let mut ibuf = [0u8; 16];
                    let mut spilled: Option<String> = None;
                    for i in 1..count {
                        let v = self.regs[start + i];
                        if let Some(ref mut out) = spilled {
                            if let Some(sid) = v.as_str_id() {
                                out.push_str(self.heap.str_ref(sid));
                            } else if v.is_int() {
                                out.push_str(format_i32_stack(v.as_int_unchecked(), &mut ibuf));
                            } else if v == Value::TRUE {
                                out.push_str("true");
                            } else if v == Value::FALSE {
                                out.push_str("false");
                            } else if v == Value::NULL {
                                out.push_str("null");
                            } else if v == Value::UNDEFINED {
                                out.push_str("undefined");
                            } else {
                                let part = self.try_to_string_implicit(v)?;
                                out.push_str(&part);
                            }
                            continue;
                        }
                        let pb: &[u8] = if let Some(sid) = v.as_str_id() {
                            self.heap.str_ref(sid).as_bytes()
                        } else if v.is_int() {
                            format_i32_stack(v.as_int_unchecked(), &mut ibuf).as_bytes()
                        } else if v == Value::TRUE {
                            b"true"
                        } else if v == Value::FALSE {
                            b"false"
                        } else if v == Value::NULL {
                            b"null"
                        } else if v == Value::UNDEFINED {
                            b"undefined"
                        } else if v.is_sym() {
                            return Err(
                                self.throw_type_error("Cannot convert a Symbol value to a string")
                            );
                        } else {
                            let mut out = String::with_capacity(pos + (count - i) * 16);
                            out.push_str(unsafe {
                                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                    dst_base, pos,
                                ))
                            });
                            let part = self.try_to_string_implicit(v)?;
                            out.push_str(&part);
                            spilled = Some(out);
                            continue;
                        };
                        let n = pb.len();
                        if pos + n <= STACK_CAP {
                            unsafe {
                                std::ptr::copy_nonoverlapping(pb.as_ptr(), dst_base.add(pos), n);
                            }
                            pos += n;
                        } else {
                            let mut out = String::with_capacity(pos + n + (count - i) * 16);
                            out.push_str(unsafe {
                                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                    dst_base, pos,
                                ))
                            });
                            out.push_str(unsafe { std::str::from_utf8_unchecked(pb) });
                            spilled = Some(out);
                        }
                    }
                    if let Some(tail) = spilled {
                        let is_ascii = crate::heap::is_ascii_simd(tail.as_bytes());
                        return Ok(Value::from_str_id(
                            self.heap.concat_str_id_and_str(sid0, &tail, is_ascii),
                        ));
                    }
                    let tail = unsafe {
                        std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst_base, pos))
                    };
                    let is_ascii = crate::heap::is_ascii_simd(tail.as_bytes());
                    return Ok(Value::from_str_id(
                        self.heap.concat_str_id_and_str(sid0, tail, is_ascii),
                    ));
                }
            }
        }
        let mut buf = [std::mem::MaybeUninit::<u8>::uninit(); STACK_CAP];
        let dst_base = buf.as_mut_ptr() as *mut u8;
        let mut pos = 0usize;
        let mut ibuf = [0u8; 16];
        for i in 0..count {
            let v = self.regs[start + i];
            let pb: &[u8] = if let Some(sid) = v.as_str_id() {
                self.heap.str_ref(sid).as_bytes()
            } else if v.is_int() {
                format_i32_stack(v.as_int_unchecked(), &mut ibuf).as_bytes()
            } else if v == Value::TRUE {
                b"true"
            } else if v == Value::FALSE {
                b"false"
            } else if v == Value::NULL {
                b"null"
            } else if v == Value::UNDEFINED {
                b"undefined"
            } else if v.is_sym() {
                return Err(self.throw_type_error("Cannot convert a Symbol value to a string"));
            } else {
                let prefix = unsafe { std::slice::from_raw_parts(dst_base, pos) };
                return self.exec_concat_str_spill(prefix, start + i, count - i);
            };
            let n = pb.len();
            if pos + n <= STACK_CAP {
                unsafe {
                    std::ptr::copy_nonoverlapping(pb.as_ptr(), dst_base.add(pos), n);
                }
                pos += n;
            } else {
                let prefix = unsafe { std::slice::from_raw_parts(dst_base, pos) };
                return self.exec_concat_str_spill(prefix, start + i, count - i);
            }
        }
        // SAFETY: every appended piece is valid UTF-8.
        let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst_base, pos)) };
        Ok(Value::from_str_id(self.heap.alloc_str(s)))
    }

    #[cold]
    #[inline(never)]
    fn exec_concat_str_spill(
        &mut self,
        prefix: &[u8],
        start: usize,
        rem_count: usize,
    ) -> Result<Value, Value> {
        let mut out = String::with_capacity(prefix.len() + rem_count * 16);
        // SAFETY: `prefix` consists solely of valid UTF-8 chunks.
        out.push_str(unsafe { std::str::from_utf8_unchecked(prefix) });
        let mut ibuf = [0u8; 16];
        for i in 0..rem_count {
            let v = self.regs[start + i];
            if let Some(sid) = v.as_str_id() {
                out.push_str(self.heap.str_ref(sid));
            } else if v.is_int() {
                out.push_str(format_i32_stack(v.as_int_unchecked(), &mut ibuf));
            } else if v == Value::TRUE {
                out.push_str("true");
            } else if v == Value::FALSE {
                out.push_str("false");
            } else if v == Value::NULL {
                out.push_str("null");
            } else if v == Value::UNDEFINED {
                out.push_str("undefined");
            } else {
                let part = self.try_to_string_implicit(v)?;
                out.push_str(&part);
            }
        }
        Ok(Value::from_str_id(self.heap.alloc_string(out)))
    }

    #[inline(never)]
    pub(crate) fn concat_values_slice(&mut self, mut slice: &[Value]) -> Result<Value, Value> {
        const STACK_CAP: usize = 512;
        while !slice.is_empty()
            && slice[0]
                .as_str_id()
                .is_some_and(|sid| sid == 0 || self.heap.strings[sid as usize].is_empty())
        {
            slice = &slice[1..];
        }
        if slice.is_empty() {
            return Ok(Value::from_str_id(0));
        }
        if slice.len() == 1 && slice[0].is_str() {
            return Ok(slice[0]);
        }
        if slice.len() >= 2 {
            if let Some(sid0) = slice[0].as_str_id() {
                if self.heap.strings[sid0 as usize].len() >= crate::heap::JS_STR_SLICE_MIN_LEN {
                    if slice.len() == 2 {
                        if let Some(sid1) = slice[1].as_str_id() {
                            return Ok(Value::from_str_id(self.heap.concat_str_ids(sid0, sid1)));
                        }
                    }
                    let mut tail_buf = [std::mem::MaybeUninit::<u8>::uninit(); STACK_CAP];
                    let dst_base = tail_buf.as_mut_ptr() as *mut u8;
                    let mut pos = 0usize;
                    let mut ibuf = [0u8; 16];
                    let mut spilled: Option<String> = None;
                    for (idx, &v) in slice[1..].iter().enumerate() {
                        if let Some(ref mut out) = spilled {
                            if let Some(sid) = v.as_str_id() {
                                out.push_str(self.heap.str_ref(sid));
                            } else if v.is_int() {
                                out.push_str(format_i32_stack(v.as_int_unchecked(), &mut ibuf));
                            } else if v == Value::TRUE {
                                out.push_str("true");
                            } else if v == Value::FALSE {
                                out.push_str("false");
                            } else if v == Value::NULL {
                                out.push_str("null");
                            } else if v == Value::UNDEFINED {
                                out.push_str("undefined");
                            } else {
                                let part = self.try_to_string_implicit(v)?;
                                out.push_str(&part);
                            }
                            continue;
                        }
                        let pb: &[u8] = if let Some(sid) = v.as_str_id() {
                            self.heap.str_ref(sid).as_bytes()
                        } else if v.is_int() {
                            format_i32_stack(v.as_int_unchecked(), &mut ibuf).as_bytes()
                        } else if v == Value::TRUE {
                            b"true"
                        } else if v == Value::FALSE {
                            b"false"
                        } else if v == Value::NULL {
                            b"null"
                        } else if v == Value::UNDEFINED {
                            b"undefined"
                        } else if v.is_sym() {
                            return Err(
                                self.throw_type_error("Cannot convert a Symbol value to a string")
                            );
                        } else {
                            let mut out = String::with_capacity(pos + (slice.len() - idx) * 16);
                            out.push_str(unsafe {
                                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                    dst_base, pos,
                                ))
                            });
                            let part = self.try_to_string_implicit(v)?;
                            out.push_str(&part);
                            spilled = Some(out);
                            continue;
                        };
                        let n = pb.len();
                        if pos + n <= STACK_CAP {
                            unsafe {
                                std::ptr::copy_nonoverlapping(pb.as_ptr(), dst_base.add(pos), n);
                            }
                            pos += n;
                        } else {
                            let mut out = String::with_capacity(pos + n + (slice.len() - idx) * 16);
                            out.push_str(unsafe {
                                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                    dst_base, pos,
                                ))
                            });
                            out.push_str(unsafe { std::str::from_utf8_unchecked(pb) });
                            spilled = Some(out);
                        }
                    }
                    if let Some(tail) = spilled {
                        let is_ascii = crate::heap::is_ascii_simd(tail.as_bytes());
                        return Ok(Value::from_str_id(
                            self.heap.concat_str_id_and_str(sid0, &tail, is_ascii),
                        ));
                    }
                    let tail = unsafe {
                        std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst_base, pos))
                    };
                    let is_ascii = crate::heap::is_ascii_simd(tail.as_bytes());
                    return Ok(Value::from_str_id(
                        self.heap.concat_str_id_and_str(sid0, tail, is_ascii),
                    ));
                }
            }
        }
        let mut buf = [std::mem::MaybeUninit::<u8>::uninit(); STACK_CAP];
        let dst_base = buf.as_mut_ptr() as *mut u8;
        let mut pos = 0usize;
        let mut ibuf = [0u8; 16];
        for (idx, &v) in slice.iter().enumerate() {
            let pb: &[u8] = if let Some(sid) = v.as_str_id() {
                self.heap.str_ref(sid).as_bytes()
            } else if v.is_int() {
                format_i32_stack(v.as_int_unchecked(), &mut ibuf).as_bytes()
            } else if v == Value::TRUE {
                b"true"
            } else if v == Value::FALSE {
                b"false"
            } else if v == Value::NULL {
                b"null"
            } else if v == Value::UNDEFINED {
                b"undefined"
            } else if v.is_sym() {
                return Err(self.throw_type_error("Cannot convert a Symbol value to a string"));
            } else {
                let prefix = unsafe { std::slice::from_raw_parts(dst_base, pos) };
                return self.concat_values_slice_spill(prefix, &slice[idx..]);
            };
            let n = pb.len();
            if pos + n <= STACK_CAP {
                unsafe {
                    std::ptr::copy_nonoverlapping(pb.as_ptr(), dst_base.add(pos), n);
                }
                pos += n;
            } else {
                let prefix = unsafe { std::slice::from_raw_parts(dst_base, pos) };
                return self.concat_values_slice_spill(prefix, &slice[idx..]);
            }
        }
        let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(dst_base, pos)) };
        Ok(Value::from_str_id(self.heap.alloc_str(s)))
    }

    #[cold]
    #[inline(never)]
    fn concat_values_slice_spill(
        &mut self,
        prefix: &[u8],
        rest: &[Value],
    ) -> Result<Value, Value> {
        let mut out = String::with_capacity(prefix.len() + rest.len() * 16);
        out.push_str(unsafe { std::str::from_utf8_unchecked(prefix) });
        let mut ibuf = [0u8; 16];
        for &v in rest {
            if let Some(sid) = v.as_str_id() {
                out.push_str(self.heap.str_ref(sid));
            } else if v.is_int() {
                out.push_str(format_i32_stack(v.as_int_unchecked(), &mut ibuf));
            } else if v == Value::TRUE {
                out.push_str("true");
            } else if v == Value::FALSE {
                out.push_str("false");
            } else if v == Value::NULL {
                out.push_str("null");
            } else if v == Value::UNDEFINED {
                out.push_str("undefined");
            } else {
                let part = self.try_to_string_implicit(v)?;
                out.push_str(&part);
            }
        }
        Ok(Value::from_str_id(self.heap.alloc_string(out)))
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_yield_star(
        &mut self,
        chunk_idx: usize,
        base: usize,
        frame_regs: usize,
        pc: usize,
        dst: u16,
        gen_oid: Option<u32>,
        cached_arguments: Option<u32>,
        iterable: Value,
    ) -> Result<YieldStarOutcome, Value> {
        let is_async = self.program.chunks[chunk_idx].is_async;
        if is_async {
            let (inner_iter, sync_wrap) = self.async_iter_init(iterable)?;
            let ys_root = self.temp_roots.len();
            self.temp_roots.push(inner_iter);
            let next_method = match self.get_prop_atom_val(inner_iter, atoms::NEXT) {
                Ok(m) => m,
                Err(e) => {
                    self.temp_roots.truncate(ys_root);
                    return Err(e);
                }
            };
            self.temp_roots.push(next_method);
            let step = self.step_async_yield_star(
                inner_iter,
                next_method,
                sync_wrap,
                GenResume::Next(Value::UNDEFINED),
            );
            self.temp_roots.truncate(ys_root);
            match step? {
                YieldStarStep::Done(val) => Ok(YieldStarOutcome::Continue(val)),
                YieldStarStep::Yield(val) => {
                    if let Some(g_oid) = gen_oid {
                        self.save_generator_suspension(
                            g_oid,
                            base,
                            frame_regs,
                            pc,
                            dst,
                            cached_arguments,
                            Some(inner_iter),
                            Some(next_method),
                            true,
                            sync_wrap,
                        );
                        return Ok(YieldStarOutcome::ReturnOutcome(ExecOutcome::YieldedVal(val)));
                    }
                    Ok(YieldStarOutcome::Continue(val))
                }
                YieldStarStep::Return(val) => {
                    if let Some(next_pc) = self.unwind_return(val) {
                        Ok(YieldStarOutcome::JumpPc(next_pc))
                    } else {
                        Ok(YieldStarOutcome::ReturnOutcome(ExecOutcome::Returned(val)))
                    }
                }
            }
        } else {
            let inner_iter = self.iter_init(iterable)?;
            let ys_root = self.temp_roots.len();
            self.temp_roots.push(inner_iter);
            let step = self.step_yield_star(inner_iter, GenResume::Next(Value::UNDEFINED));
            self.temp_roots.truncate(ys_root);
            match step? {
                YieldStarStep::Done(val) => Ok(YieldStarOutcome::Continue(val)),
                YieldStarStep::Yield(inner_res) => {
                    if let Some(g_oid) = gen_oid {
                        self.save_generator_suspension(
                            g_oid,
                            base,
                            frame_regs,
                            pc,
                            dst,
                            cached_arguments,
                            Some(inner_iter),
                            None,
                            false,
                            false,
                        );
                        return Ok(YieldStarOutcome::ReturnOutcome(ExecOutcome::YieldedObj(
                            inner_res,
                        )));
                    }
                    Ok(YieldStarOutcome::Continue(inner_res))
                }
                YieldStarStep::Return(val) => {
                    if let Some(next_pc) = self.unwind_return(val) {
                        Ok(YieldStarOutcome::JumpPc(next_pc))
                    } else {
                        Ok(YieldStarOutcome::ReturnOutcome(ExecOutcome::Returned(val)))
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn exec_create_class(
        &mut self,
        ctor_val: Value,
        super_val: Option<Value>,
    ) -> Result<Value, Value> {
        let ctor_oid = ctor_val.as_obj_id().unwrap();
        let ctor_cid_home = self.heap.objects[ctor_oid as usize].extra as usize;
        if let Some(ctor_proto) = self
            .heap
            .get_own_prop(ctor_oid, atoms::PROTOTYPE)
            .and_then(Value::as_obj_id)
        {
            builtins::set_prop_attrs(self, ctor_proto, atoms::CONSTRUCTOR, true, false, true);
            self.heap.closures[ctor_cid_home].home_proto = ctor_proto;
            self.heap.mark_card_dirty(ctor_oid);
            self.closures_home_proto_dirty = true;
        }
        builtins::set_prop_attrs(self, ctor_oid, atoms::PROTOTYPE, false, false, false);
        let ctor_cid = self.heap.objects[ctor_oid as usize].extra as usize;
        let ctor_chunk_idx = self.heap.closures[ctor_cid].chunk_idx as usize;
        let ctor_name_str = self.program.chunks[ctor_chunk_idx]
            .name
            .map(|a| self.interner.resolve(a).to_owned())
            .unwrap_or_default();
        let name_sid = self.heap.alloc_string(ctor_name_str);
        self.heap
            .set_own_prop(ctor_oid, atoms::NAME, Value::from_str_id(name_sid));
        builtins::set_prop_attrs(self, ctor_oid, atoms::NAME, false, false, true);
        if let Some(super_val) = super_val {
            if super_val.is_null() {
                if let Some(ctor_proto) = self
                    .heap
                    .get_own_prop(ctor_oid, atoms::PROTOTYPE)
                    .and_then(Value::as_obj_id)
                {
                    self.heap.set_proto(ctor_proto, INVALID_OBJ);
                }
            } else if let Some(super_oid) = super_val.as_obj_id() {
                if !self.is_constructor(super_val) {
                    return Err(
                        self.throw_type_error("Class extends value is not a constructor or null")
                    );
                }
                let super_proto_val = self.get_prop_atom_plain(super_oid, atoms::PROTOTYPE)?;
                if !super_proto_val.is_obj() && !super_proto_val.is_null() {
                    return Err(self.throw_type_error(
                        "Class extends value does not have valid prototype property",
                    ));
                }
                if let Some(ctor_proto) = self
                    .heap
                    .get_own_prop(ctor_oid, atoms::PROTOTYPE)
                    .and_then(Value::as_obj_id)
                {
                    let sp = super_proto_val.as_obj_id().unwrap_or(INVALID_OBJ);
                    self.heap.set_proto(ctor_proto, sp);
                }
                self.heap.set_proto(ctor_oid, super_oid);
            } else {
                return Err(
                    self.throw_type_error("Class extends value is not a constructor or null")
                );
            }
        }
        Ok(ctor_val)
    }

    #[inline]
    fn clear_frame_pending_finally(&mut self) {
        let depth = self.call_depth;
        while self
            .pending_finally_stack
            .last()
            .is_some_and(|pf| pf.frame_depth == depth)
        {
            self.pending_finally_stack.pop();
        }
    }

    #[inline]
    fn pop_exited_pending_finally(&mut self, target_pc: u16) {
        let depth = self.call_depth;
        while let Some(&top) = self.pending_finally_stack.last() {
            if top.frame_depth != depth {
                break;
            }
            if top.finally_pc <= target_pc && target_pc <= top.end_pc {
                break;
            }
            self.pending_finally_stack.pop();
        }
    }

    /// Find the exact `Op::EndFinally(flags=0)` PC matching a `finally` block starting at `finally_pc`.
    fn find_matching_end_finally_pc(&self, finally_pc: u16) -> u16 {
        let Some(frame) = self.active_frames.last() else {
            return finally_pc;
        };
        let Some(ch) = self.program.chunks.get(frame.chunk_idx as usize) else {
            return finally_pc;
        };
        let code = &ch.code;
        let mut p = finally_pc as usize;
        let mut depth = 0usize;
        while p < code.len() {
            let ins = code[p];
            if ins.op == Op::PushHandler && ins.b != 0xFFFF {
                depth += 1;
            } else if ins.op == Op::EndFinally && ins.flags == 0 {
                if depth == 0 {
                    return p as u16;
                }
                depth -= 1;
            }
            p += 1;
        }
        finally_pc
    }

    fn unwind_local(&mut self, err_val: Value) -> Option<usize> {
        if self.is_sandbox_terminated() {
            // Sandbox terminations are UNCATCHABLE by JS `try`/`catch`/`finally`!
            while let Some(&h) = self.handlers.last() {
                if h.frame_depth != self.call_depth {
                    break;
                }
                self.handlers.pop();
            }
            self.clear_frame_pending_finally();
            return None;
        }
        while let Some(&h) = self.handlers.last() {
            if h.frame_depth != self.call_depth {
                self.clear_frame_pending_finally();
                return None;
            }
            self.handlers.pop();
            if self.with_stack.len() > h.with_len as usize {
                self.with_stack.truncate(h.with_len as usize);
            }
            if h.catch_pc != 0xFFFF {
                self.pop_exited_pending_finally(h.catch_pc);
                self.regs[h.base + h.err_reg as usize] = err_val;
                if h.finally_pc != 0xFFFF {
                    self.handlers.push(ExceptionHandler {
                        frame_depth: h.frame_depth,
                        base: h.base,
                        err_reg: h.err_reg,
                        catch_pc: 0xFFFF,
                        finally_pc: h.finally_pc,
                        with_len: h.with_len,
                    });
                }
                return Some(h.catch_pc as usize);
            }
            if h.finally_pc != 0xFFFF {
                self.pop_exited_pending_finally(h.finally_pc);
                let end_pc = self.find_matching_end_finally_pc(h.finally_pc);
                self.pending_finally_stack.push(PendingFinally {
                    frame_depth: self.call_depth,
                    finally_pc: h.finally_pc,
                    end_pc,
                    err: Some(err_val),
                    ret: None,
                });
                return Some(h.finally_pc as usize);
            }
        }
        self.clear_frame_pending_finally();
        None
    }

    fn unwind_return(&mut self, ret_val: Value) -> Option<usize> {
        if self.is_sandbox_terminated() {
            while let Some(&h) = self.handlers.last() {
                if h.frame_depth != self.call_depth {
                    break;
                }
                self.handlers.pop();
            }
            self.clear_frame_pending_finally();
            return None;
        }
        while let Some(&h) = self.handlers.last() {
            if h.frame_depth != self.call_depth {
                self.clear_frame_pending_finally();
                return None;
            }
            self.handlers.pop();
            if self.with_stack.len() > h.with_len as usize {
                self.with_stack.truncate(h.with_len as usize);
            }
            if h.finally_pc != 0xFFFF {
                self.pop_exited_pending_finally(h.finally_pc);
                let end_pc = self.find_matching_end_finally_pc(h.finally_pc);
                self.pending_finally_stack.push(PendingFinally {
                    frame_depth: self.call_depth,
                    finally_pc: h.finally_pc,
                    end_pc,
                    err: None,
                    ret: Some(ret_val),
                });
                return Some(h.finally_pc as usize);
            }
        }
        self.clear_frame_pending_finally();
        None
    }

    pub fn init_closure_proto(&mut self, obj_id: u32, target_chunk: usize) {
        let (is_generator, is_async, is_arrow, is_method, fn_length, param_count) = {
            let ch = &self.program.chunks[target_chunk];
            (
                ch.is_generator,
                ch.is_async,
                ch.is_arrow,
                ch.is_method,
                ch.fn_length,
                ch.param_count,
            )
        };
        if is_generator {
            let (fn_proto, gen_root_shape) = if is_async {
                (
                    self.heap.async_generator_fn_proto,
                    self.heap.async_generator_root_shape,
                )
            } else {
                (self.heap.generator_fn_proto, self.heap.generator_root_shape)
            };
            if fn_proto != INVALID_OBJ {
                self.heap.set_proto(obj_id, fn_proto);
            }
            let shape = if gen_root_shape != 0 {
                gen_root_shape
            } else {
                self.heap.plain_root_shape
            };
            let proto = self.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
            self.heap.mark_as_proto(proto);
            self.heap
                .set_own_prop(obj_id, atoms::PROTOTYPE, Value::from_obj_id(proto));
            builtins::set_prop_attrs(self, obj_id, atoms::PROTOTYPE, true, false, false);
        } else if is_async {
            if self.heap.async_fn_proto != INVALID_OBJ {
                self.heap.set_proto(obj_id, self.heap.async_fn_proto);
            }
        } else if !is_arrow && !is_method {
            let proto = self.heap.alloc_plain_obj();
            self.heap.mark_as_proto(proto);
            self.heap
                .set_own_prop(proto, atoms::CONSTRUCTOR, Value::from_obj_id(obj_id));
            self.heap
                .set_own_prop(obj_id, atoms::PROTOTYPE, Value::from_obj_id(proto));
        }
        if fn_length != param_count {
            self.heap
                .set_own_prop(obj_id, atoms::LENGTH, Value::from_int(fn_length as i32));
            builtins::set_prop_attrs(self, obj_id, atoms::LENGTH, false, false, true);
        }
    }

    pub fn await_value(&mut self, val: Value) -> Result<Value, Value> {
        if !self.microtasks.is_empty() {
            self.drain_microtasks();
        }
        if self.is_sandbox_terminated() {
            return Err(self.termination_error_value());
        }
        let Some(oid) = val.as_obj_id() else {
            return Ok(val);
        };
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Promise {
            let (state, result) = {
                let pd = &self.heap.promises[obj.extra as usize];
                (pd.state, pd.result)
            };
            return match state {
                PromiseState::Fulfilled => Ok(result),
                PromiseState::Rejected => {
                    self.mark_promise_handled_pid(obj.extra);
                    Err(result)
                }
                PromiseState::Pending => {
                    self.unsettled_awaits += 1;
                    if self.fail_on_pending_await {
                        Err(self.alloc_rich_error(
                            "Error",
                            "Awaited Promise never settled".to_owned(),
                            Some(codes::E3009_UNSETTLED_AWAIT),
                            Some("Ensure the Promise calls resolve() or reject() on every path.".to_owned()),
                            None,
                            None,
                        ))
                    } else {
                        Ok(Value::UNDEFINED)
                    }
                }
            };
        }
        // Check custom thenable (`val.then`)
        let then_val = self.get_prop_atom_val(val, atoms::THEN)?;
        let is_callable = then_val.as_obj_id().is_some_and(|toid| {
            matches!(
                self.heap.objects[toid as usize].kind,
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
            )
        });
        if !is_callable {
            return Ok(val);
        }
        let (p_oid, pid) = self.alloc_pending_promise();
        let res_nf = self
            .heap
            .alloc_native_fn(atoms::RESOLVE, internal_promise_resolve);
        let rej_nf = self
            .heap
            .alloc_native_fn(atoms::REJECT, internal_promise_reject);
        let res_bf = self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: res_nf,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        let rej_bf = self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: rej_nf,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(Value::from_obj_id(p_oid));
        self.temp_roots.push(Value::from_obj_id(res_bf));
        self.temp_roots.push(Value::from_obj_id(rej_bf));
        let call_res = self.call_value(
            then_val,
            val,
            &[Value::from_obj_id(res_bf), Value::from_obj_id(rej_bf)],
        );
        self.drain_microtasks();
        self.temp_roots.truncate(root_mark);
        if let Err(e) = call_res {
            if self.heap.promises[pid as usize].state == PromiseState::Pending {
                return Err(e);
            }
        }
        let (p_state, p_result) = {
            let pd = &self.heap.promises[pid as usize];
            (pd.state, pd.result)
        };
        match p_state {
            PromiseState::Fulfilled => {
                if p_result.bits() != val.bits() && p_result.is_obj() {
                    let r_oid = p_result.as_obj_id().unwrap();
                    if self.heap.objects[r_oid as usize].kind == ObjKind::Promise {
                        return self.await_value(p_result);
                    }
                }
                Ok(p_result)
            }
            PromiseState::Rejected => Err(p_result),
            PromiseState::Pending => {
                self.unsettled_awaits += 1;
                if self.fail_on_pending_await {
                    Err(self.alloc_rich_error(
                        "Error",
                        "Awaited Promise never settled".to_owned(),
                        Some(codes::E3009_UNSETTLED_AWAIT),
                        Some("Ensure the Promise calls resolve() or reject() on every path.".to_owned()),
                        None,
                        None,
                    ))
                } else {
                    Ok(Value::UNDEFINED)
                }
            }
        }
    }

    /// ECMA-262 §7.4.1 `GetIterator(obj, async)`: checks `[Symbol.asyncIterator]` first,
    /// falling back to `[Symbol.iterator]` (returning `(iter, is_sync_fallback)`).
    fn async_iter_init(&mut self, iterable: Value) -> Result<(Value, bool), Value> {
        if iterable.is_nullish() {
            return Err(self.throw_type_error("Value is not async iterable"));
        }
        if let Some(sym_id) = self.well_known_symbol_id("asyncIterator") {
            let sym_atom = self.symbol_key_atom(sym_id);
            if let Some(method) = self.get_method_val(iterable, sym_atom)? {
                let iter = self.call_value(method, iterable, &[])?;
                if !iter.is_obj() {
                    return Err(self.throw_type_error(
                        "Result of the Symbol.asyncIterator method is not an object",
                    ));
                }
                return Ok((iter, false));
            }
        }
        let sync_iter = self.iter_init(iterable)?;
        Ok((sync_iter, true))
    }

    fn async_iter_next(&mut self, iter_val: Value) -> Result<(Value, bool), Value> {
        let next_fn = self.get_prop_atom_val(iter_val, atoms::NEXT)?;
        let raw_res = self.call_value(next_fn, iter_val, &[])?;
        let res = self.await_value(raw_res)?;
        if !res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(res);
        let done_res = self.get_prop_atom_val(res, atoms::DONE);
        let done_val = match done_res {
            Ok(v) => v,
            Err(e) => {
                self.temp_roots.truncate(root_mark);
                return Err(e);
            }
        };
        if self.is_truthy(done_val) {
            self.temp_roots.truncate(root_mark);
            return Ok((Value::UNDEFINED, true));
        }
        let val_res = self.get_prop_atom_val(res, atoms::VALUE);
        self.temp_roots.truncate(root_mark);
        let raw_val = val_res?;
        let val = self.await_value(raw_val)?;
        Ok((val, false))
    }

    fn async_iterator_close(&mut self, iter_val: Value, is_abrupt: bool) -> Result<(), Value> {
        if !iter_val.is_obj() {
            return Ok(());
        }
        let ret_atom = self.cached_atoms.ret;
        if is_abrupt {
            if let Ok(func) = self.get_prop_atom_val(iter_val, ret_atom) {
                if !func.is_nullish() {
                    if let Ok(raw) = self.call_value(func, iter_val, &[]) {
                        let _ = self.await_value(raw);
                    }
                }
            }
            return Ok(());
        }
        let Some(ret_fn) = self.get_method_val(iter_val, ret_atom)? else {
            return Ok(());
        };
        let raw = self.call_value(ret_fn, iter_val, &[])?;
        let res = self.await_value(raw)?;
        if !res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        Ok(())
    }

    fn step_async_yield_star(
        &mut self,
        inner_iter: Value,
        next_method: Value,
        sync_wrap: bool,
        resume: GenResume,
    ) -> Result<YieldStarStep, Value> {
        let (raw_res, is_return) = match resume {
            GenResume::Next(sent) => {
                let res = self.call_value(next_method, inner_iter, &[sent])?;
                (res, false)
            }
            GenResume::Throw(err) => {
                let throw_atom = self.cached_atoms.throw;
                if let Some(throw_fn) = self.get_method_val(inner_iter, throw_atom)? {
                    let res = self.call_value(throw_fn, inner_iter, &[err])?;
                    (res, false)
                } else {
                    self.async_iterator_close(inner_iter, false)?;
                    return Err(
                        self.throw_type_error("The iterator does not provide a 'throw' method")
                    );
                }
            }
            GenResume::Return(val) => {
                let ret_atom = self.cached_atoms.ret;
                if let Some(ret_fn) = self.get_method_val(inner_iter, ret_atom)? {
                    let res = self.call_value(ret_fn, inner_iter, &[val])?;
                    (res, true)
                } else {
                    let awaited = self.await_value(val)?;
                    return Ok(YieldStarStep::Return(awaited));
                }
            }
        };
        let inner_res = self.await_value(raw_res)?;
        if !inner_res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(inner_res);
        let done_res = self.get_prop_atom_val(inner_res, atoms::DONE);
        let done_val = match done_res {
            Ok(v) => v,
            Err(e) => {
                self.temp_roots.truncate(root_mark);
                return Err(e);
            }
        };
        let done = self.is_truthy(done_val);
        let val_res = self.get_prop_atom_val(inner_res, atoms::VALUE);
        self.temp_roots.truncate(root_mark);
        let mut v = val_res?;
        if sync_wrap {
            v = self.await_value(v)?;
        }
        if done {
            return Ok(if is_return {
                YieldStarStep::Return(v)
            } else {
                YieldStarStep::Done(v)
            });
        }
        if !sync_wrap {
            v = self.await_value(v)?;
        }
        Ok(YieldStarStep::Yield(v))
    }

    #[inline(always)]
    fn make_iter_result(&mut self, value: Value, done: bool) -> Value {
        let shape = self.heap.iter_result_shape;
        if shape != 0 {
            let oid = self.heap.alloc_literal_obj(shape, &[value, Value::from_bool(done)]);
            return Value::from_obj_id(oid);
        }
        let oid = self.heap.alloc_plain_obj();
        self.heap.set_own_prop(oid, atoms::VALUE, value);
        self.heap
            .set_own_prop(oid, atoms::DONE, Value::from_bool(done));
        Value::from_obj_id(oid)
    }

    fn get_prop_atom_val(&mut self, obj_val: Value, atom: Atom) -> Result<Value, Value> {
        if let Some(oid) = obj_val.as_obj_id() {
            if let Some(acc) = self.find_accessor(oid, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, obj_val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        self.get_prim_prop(obj_val, atom)
    }

    pub(crate) fn get_method_val(&mut self, obj_val: Value, atom: Atom) -> Result<Option<Value>, Value> {
        let func = self.get_prop_atom_val(obj_val, atom)?;
        if func.is_nullish() {
            return Ok(None);
        }
        let is_callable = func.as_obj_id().is_some_and(|oid| {
            matches!(
                self.heap.objects[oid as usize].kind,
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
            )
        });
        if !is_callable {
            return Err(self.throw_type_error("Property is not a function"));
        }
        Ok(Some(func))
    }

    fn iterator_close(&mut self, iter_val: Value, is_abrupt: bool) -> Result<(), Value> {
        if !iter_val.is_obj() {
            return Ok(());
        }
        let ret_atom = self.cached_atoms.ret;
        if is_abrupt {
            if let Ok(func) = self.get_prop_atom_val(iter_val, ret_atom) {
                if !func.is_nullish() {
                    let _ = self.call_value(func, iter_val, &[]);
                }
            }
            return Ok(());
        }
        let Some(ret_fn) = self.get_method_val(iter_val, ret_atom)? else {
            return Ok(());
        };
        let res = self.call_value(ret_fn, iter_val, &[])?;
        if !res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        Ok(())
    }

    fn step_yield_star(
        &mut self,
        inner_iter: Value,
        resume: GenResume,
    ) -> Result<YieldStarStep, Value> {
        let (inner_res, is_return) = match resume {
            GenResume::Next(sent) => {
                let next_fn = self.get_prop_atom_val(inner_iter, atoms::NEXT)?;
                let res = self.call_value(next_fn, inner_iter, &[sent])?;
                (res, false)
            }
            GenResume::Throw(err) => {
                let throw_atom = self.cached_atoms.throw;
                if let Some(throw_fn) = self.get_method_val(inner_iter, throw_atom)? {
                    let res = self.call_value(throw_fn, inner_iter, &[err])?;
                    (res, false)
                } else {
                    self.iterator_close(inner_iter, false)?;
                    return Err(
                        self.throw_type_error("The iterator does not provide a 'throw' method")
                    );
                }
            }
            GenResume::Return(val) => {
                let ret_atom = self.cached_atoms.ret;
                if let Some(ret_fn) = self.get_method_val(inner_iter, ret_atom)? {
                    let res = self.call_value(ret_fn, inner_iter, &[val])?;
                    (res, true)
                } else {
                    return Ok(YieldStarStep::Return(val));
                }
            }
        };
        if !inner_res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(inner_res);
        let done_res = self.get_prop_atom_val(inner_res, atoms::DONE);
        let done_val = match done_res {
            Ok(v) => v,
            Err(e) => {
                self.temp_roots.truncate(root_mark);
                return Err(e);
            }
        };
        if self.is_truthy(done_val) {
            let val_res = self.get_prop_atom_val(inner_res, atoms::VALUE);
            self.temp_roots.truncate(root_mark);
            let v = val_res?;
            return Ok(if is_return {
                YieldStarStep::Return(v)
            } else {
                YieldStarStep::Done(v)
            });
        }
        self.temp_roots.truncate(root_mark);
        Ok(YieldStarStep::Yield(inner_res))
    }

    fn snapshot_open_upvalues(&mut self, base: usize, out: &mut Vec<(usize, u32)>) {
        let regs = &self.regs;
        let upvalues = &mut self.heap.upvalues;
        self.open_upvalues.retain(|&(slot, uv_id)| {
            if slot >= base {
                upvalues[uv_id as usize] = UpvalueState::Closed(regs[slot]);
                let rel = slot - base;
                if !out.iter().any(|&(_, id)| id == uv_id) {
                    out.push((rel, uv_id));
                }
                false
            } else {
                true
            }
        });
    }

    fn restore_open_upvalues(&mut self, base: usize, saved: &[(usize, u32)]) {
        for &(rel, uv_id) in saved {
            let slot = base + rel;
            if let UpvalueState::Closed(v) = self.heap.upvalues[uv_id as usize] {
                self.regs[slot] = v;
            }
            self.heap.upvalues[uv_id as usize] = UpvalueState::Open(slot);
            self.open_upvalues.push((slot, uv_id));
        }
    }

    fn snapshot_frame_handlers(&mut self, depth: usize) -> Vec<(u16, u16, u16)> {
        let mut split = self.handlers.len();
        while split > 0 && self.handlers[split - 1].frame_depth == depth {
            split -= 1;
        }
        self.handlers
            .drain(split..)
            .map(|h| (h.err_reg, h.catch_pc, h.finally_pc))
            .collect()
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn create_initial_generator(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        frame_regs: usize,
        this_val: Value,
        args: &[Value],
        pc: usize,
        cached_arguments: Option<u32>,
    ) -> Result<u32, Value> {
        let is_async = self.program.chunks[chunk_idx].is_async;
        let proto_val = self.get_prop_atom_val(Value::from_obj_id(closure_obj), atoms::PROTOTYPE)?;
        let default_proto = if is_async {
            self.heap.async_generator_proto
        } else {
            self.heap.generator_proto
        };
        let gen_proto = proto_val.as_obj_id().unwrap_or(default_proto);
        let saved_regs = self.regs[base..base + frame_regs].to_vec();
        let saved_handlers = self.snapshot_frame_handlers(self.call_depth);
        let mut saved_upvalues = Vec::new();
        self.snapshot_open_upvalues(base, &mut saved_upvalues);
        let saved_args = if self.program.chunks[chunk_idx].uses_arguments {
            args.to_vec()
        } else {
            Vec::new()
        };
        let is_simple = !is_async
            && saved_handlers.is_empty()
            && saved_upvalues.is_empty()
            && cached_arguments.is_none()
            && saved_args.is_empty();
        let gen_data = GeneratorData {
            closure_obj,
            chunk_idx: chunk_idx as u32,
            this_val,
            pc,
            yield_dst: 0,
            saved_regs,
            saved_handlers,
            saved_upvalues,
            args_obj: cached_arguments,
            saved_args,
            yield_star_iter: None,
            yield_star_next: None,
            yield_star_async: false,
            yield_star_sync_wrap: false,
            pending_finally_stack: Vec::new(),
            is_async,
            state: GeneratorState::SuspendedStart,
            is_simple,
            cached_clean_shape: u32::MAX,
            cached_clean_epoch: 0,
            async_iter_done_reg: ASYNC_SUSPEND_AWAIT,
        };
        Ok(self.heap.alloc_generator(gen_proto, gen_data))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn save_generator_suspension(
        &mut self,
        gen_oid: u32,
        base: usize,
        frame_regs: usize,
        next_pc: usize,
        yield_dst: u16,
        cached_arguments: Option<u32>,
        yield_star_iter: Option<Value>,
        yield_star_next: Option<Value>,
        yield_star_async: bool,
        yield_star_sync_wrap: bool,
    ) {
        let gid = self.heap.objects[gen_oid as usize].extra as usize;
        let has_frame_handlers = self
            .handlers
            .last()
            .is_some_and(|h| h.frame_depth == self.call_depth);
        let has_open_uvs =
            !self.open_upvalues.is_empty() && self.open_upvalues.iter().any(|&(s, _)| s >= base);
        let saved_upvalues = if has_open_uvs {
            let mut v = Vec::new();
            self.snapshot_open_upvalues(base, &mut v);
            Some(v)
        } else {
            None
        };
        let mut fin_split = self.pending_finally_stack.len();
        while fin_split > 0 && self.pending_finally_stack[fin_split - 1].frame_depth == self.call_depth
        {
            fin_split -= 1;
        }
        let g = &mut self.heap.generators[gid];
        g.pc = next_pc;
        g.yield_dst = yield_dst;
        // Reuse existing `saved_regs` heap allocation across yields (zero malloc/free per yield!)
        g.saved_regs.clear();
        g.saved_regs
            .extend_from_slice(&self.regs[base..base + frame_regs]);
        g.saved_handlers.clear();
        if has_frame_handlers {
            let mut split = self.handlers.len();
            while split > 0 && self.handlers[split - 1].frame_depth == self.call_depth {
                split -= 1;
            }
            g.saved_handlers.extend(
                self.handlers
                    .drain(split..)
                    .map(|h| (h.err_reg, h.catch_pc, h.finally_pc)),
            );
        }
        if let Some(uvs) = saved_upvalues {
            g.saved_upvalues = uvs;
        } else {
            g.saved_upvalues.clear();
        }
        if cached_arguments.is_some() {
            g.args_obj = cached_arguments;
        }
        g.yield_star_iter = yield_star_iter;
        g.yield_star_next = yield_star_next;
        g.yield_star_async = yield_star_async;
        g.yield_star_sync_wrap = yield_star_sync_wrap;
        g.pending_finally_stack.clear();
        if fin_split < self.pending_finally_stack.len() {
            g.pending_finally_stack
                .extend(self.pending_finally_stack.drain(fin_split..));
        }
        g.async_iter_done_reg = ASYNC_SUSPEND_AWAIT;
        g.state = GeneratorState::SuspendedYield;
        g.is_simple = !g.is_async
            && g.saved_handlers.is_empty()
            && g.saved_upvalues.is_empty()
            && g.args_obj.is_none()
            && g.saved_args.is_empty()
            && g.yield_star_iter.is_none()
            && g.pending_finally_stack.is_empty();
    }

    /// GC entry point that roots any direct-executing zero-copy generator chain frames
    /// (since `gc.rs` skips `g.saved_regs` when `g.state == GeneratorState::Executing`).
    #[cold]
    #[inline(never)]
    fn maybe_collect_garbage_safe(&mut self) {
        if !self.can_collect_garbage() {
            self.poll_jit_gc_request();
            return;
        }
        if self.gen_chain_stack.is_empty() && self.active_direct_gens.is_empty() {
            let _ = self.collect_garbage();
            self.gc_requested = 0;
            if self.heap.max_heap_bytes != 0
                && self.heap.allocated_bytes <= self.heap.max_heap_bytes
            {
                self.heap.oom_triggered = false;
            }
            return;
        }
        let root_mark = self.temp_roots.len();
        for i in 0..self.gen_chain_stack.len() {
            let f = self.gen_chain_stack[i];
            self.temp_roots.push(Value::from_obj_id(f.gen_oid));
            let regs_len = self.heap.generators[f.gid as usize].saved_regs.len();
            for r in 0..regs_len {
                let v = self.heap.generators[f.gid as usize].saved_regs[r];
                self.temp_roots.push(v);
            }
        }
        for i in 0..self.active_direct_gens.len() {
            let (gen_oid, gid) = self.active_direct_gens[i];
            self.temp_roots.push(Value::from_obj_id(gen_oid));
            let regs_len = self.heap.generators[gid as usize].saved_regs.len();
            for r in 0..regs_len {
                let v = self.heap.generators[gid as usize].saved_regs[r];
                self.temp_roots.push(v);
            }
        }
        let _ = self.collect_garbage();
        self.gc_requested = 0;
        if self.heap.max_heap_bytes != 0 && self.heap.allocated_bytes <= self.heap.max_heap_bytes {
            self.heap.oom_triggered = false;
        }
        self.temp_roots.truncate(root_mark);
    }

    #[inline(always)]
    fn is_chunk_fast_gen(&mut self, chunk_idx: usize) -> bool {
        if chunk_idx < self.chunk_fast_gen.len() {
            let f = self.chunk_fast_gen[chunk_idx];
            if f != 0 {
                return f == 1;
            }
        }
        self.compute_chunk_fast_gen_cold(chunk_idx)
    }

    #[cold]
    #[inline(never)]
    fn compute_chunk_fast_gen_cold(&mut self, chunk_idx: usize) -> bool {
        if self.chunk_fast_gen.len() < self.program.chunks.len() {
            self.chunk_fast_gen.resize(self.program.chunks.len(), 0);
        }
        let ch = &self.program.chunks[chunk_idx];
        let eligible = ch.is_generator
            && !ch.is_async
            && !ch.uses_arguments
            && !ch.skip_jit
            && ch.upvalues.is_empty()
            && ch.code.iter().all(|ins| {
                matches!(
                    ins.op,
                    Op::Move
                        | Op::LoadUndefined
                        | Op::LoadNull
                        | Op::LoadBool
                        | Op::LoadInt
                        | Op::LoadConst
                        | Op::LoadThis
                        | Op::GetGlobal
                        | Op::SetGlobal
                        | Op::DefineGlobal
                        | Op::TypeofGlobal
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
                        | Op::NewObject
                        | Op::NewObjectLiteral
                        | Op::NewArray
                        | Op::ArrayPush
                        | Op::GetProp
                        | Op::SetProp
                        | Op::DefineProp
                        | Op::DefineComputedProp
                        | Op::DeleteProp
                        | Op::GetElem
                        | Op::SetElem
                        | Op::DeleteElem
                        | Op::GetLength
                        | Op::Call
                        | Op::CallThis
                        | Op::Construct
                        | Op::Return
                        | Op::ReturnUndefined
                        | Op::Throw
                        | Op::IterInit
                        | Op::IterNext
                        | Op::IterClose
                        | Op::RequireObjectCoercible
                        | Op::ConcatStr
                        | Op::Yield
                )
            });
        self.chunk_fast_gen[chunk_idx] = if eligible { 1 } else { 2 };
        eligible
    }

    #[cold]
    #[inline(never)]
    fn materialize_gen_chain_frames(
        &mut self,
        stack_base: usize,
        cur_gen_oid: u32,
        cur_gid: usize,
        cur_chunk_idx: usize,
        cur_op_pc: u32,
    ) -> usize {
        let saved_frames = self.active_frames.len();
        for i in stack_base..self.gen_chain_stack.len() {
            let f = self.gen_chain_stack[i];
            let g = &self.heap.generators[f.gid as usize];
            self.active_frames.push(CallFrame {
                this_val: g.this_val,
                closure_obj: g.closure_obj,
                chunk_idx: g.chunk_idx,
                pc: f.pc.saturating_sub(1),
                flags: 0,
            });
        }
        let g = &self.heap.generators[cur_gid];
        self.active_frames.push(CallFrame {
            this_val: g.this_val,
            closure_obj: g.closure_obj,
            chunk_idx: cur_chunk_idx as u32,
            pc: cur_op_pc,
            flags: 0,
        });
        self.active_direct_gens.push((cur_gen_oid, cur_gid as u32));
        saved_frames
    }

    #[cold]
    #[inline(never)]
    fn unwind_gen_chain_on_err(&mut self, stack_base: usize, cur_gid: usize) {
        self.heap.generators[cur_gid].clear_state();
        self.call_depth -= 1;
        while self.gen_chain_stack.len() > stack_base {
            let f = self.gen_chain_stack.pop().unwrap();
            self.heap.generators[f.gid as usize].clear_state();
            self.call_depth -= 1;
        }
    }

    /// Cold handler for infrequent opcodes and slow paths inside `step_simple_gen_chain`,
    /// keeping the hot coroutine loop compact in L1 I-cache with zero register spills.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_simple_gen_cold_op(
        &mut self,
        stack_base: usize,
        cur_gen_oid: u32,
        cur_gid: usize,
        cur_chunk_idx: usize,
        mut pc: usize,
    ) -> Result<usize, Value> {
        let op_pc = (pc - 1) as u32;
        let ins = self.program.chunks[cur_chunk_idx].code[op_pc as usize];
        let saved_frames = self.materialize_gen_chain_frames(
            stack_base,
            cur_gen_oid,
            cur_gid,
            cur_chunk_idx,
            op_pc,
        );
        let out: Result<(), Value> = (|| {
            macro_rules! cg_get {
                ($r:expr) => {
                    self.heap.generators[cur_gid].saved_regs[$r as usize]
                };
            }
            macro_rules! cg_set {
                ($r:expr, $v:expr) => {
                    self.heap.generators[cur_gid].saved_regs[$r as usize] = $v;
                };
            }
            match ins.op {
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let val = self.load_const_val(cur_chunk_idx, ci);
                    cg_set!(ins.dst, val);
                }
                Op::LoadThis => {
                    let tv = self.heap.generators[cur_gid].this_val;
                    cg_set!(ins.dst, tv);
                }
                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    if let Some(v) = self.get_global(atom) {
                        cg_set!(ins.dst, v);
                    } else if let Some(v) = self.get_global_obj_fallback(atom)? {
                        cg_set!(ins.dst, v);
                    } else {
                        return Err(self.exec_get_global_missing(atom));
                    }
                }
                Op::SetGlobal | Op::DefineGlobal => {
                    let atom = Atom(ins.get_u32());
                    let val = cg_get!(ins.dst);
                    self.set_global_synced(atom, val);
                }
                Op::TypeofGlobal => {
                    let atom = Atom(ins.get_u32());
                    let v = self.get_global(atom).unwrap_or(Value::UNDEFINED);
                    let tv = self.js_typeof(v);
                    cg_set!(ins.dst, tv);
                }
                Op::Add => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let v = self.try_add_values(a, b)?;
                    cg_set!(ins.dst, v);
                }
                Op::Sub => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let v = self.try_sub_values(a, b)?;
                    cg_set!(ins.dst, v);
                }
                Op::Mul => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let v = self.try_mul_values(a, b)?;
                    cg_set!(ins.dst, v);
                }
                Op::Div => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let v = if a.is_number() && b.is_number() {
                        Value::from_f64(a.as_number().unwrap() / b.as_number().unwrap())
                    } else {
                        self.try_div_values(a, b)?
                    };
                    cg_set!(ins.dst, v);
                }
                Op::Mod => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let v = self.try_mod_values(a, b)?;
                    cg_set!(ins.dst, v);
                }
                Op::Pow => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_number() && bv.is_number() {
                        Value::from_f64(av.as_number().unwrap().powf(bv.as_number().unwrap()))
                    } else if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_pow(self, av, bv)?
                    } else {
                        let a = self.try_to_number(av)?;
                        let b = self.try_to_number(bv)?;
                        Value::from_f64(a.powf(b))
                    };
                    cg_set!(ins.dst, v);
                }
                Op::AddIntImm => {
                    let a = cg_get!(ins.a);
                    let imm = ins.b as i16 as i32;
                    let v = self.try_add_values(a, Value::from_int(imm))?;
                    cg_set!(ins.dst, v);
                }
                Op::Inc => {
                    let v = cg_get!(ins.dst);
                    let nv = if v.is_bigint() {
                        crate::bigint::bigint_inc(self, v)?
                    } else {
                        Value::from_f64(self.try_to_number(v)? + 1.0)
                    };
                    cg_set!(ins.dst, nv);
                }
                Op::Dec => {
                    let v = cg_get!(ins.dst);
                    let nv = if v.is_bigint() {
                        crate::bigint::bigint_dec(self, v)?
                    } else {
                        Value::from_f64(self.try_to_number(v)? - 1.0)
                    };
                    cg_set!(ins.dst, nv);
                }
                Op::BitAnd => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_int() && bv.is_int() {
                        Value::from_int(av.as_int_unchecked() & bv.as_int_unchecked())
                    } else if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_bitand(self, av, bv)?
                    } else {
                        Value::from_int(self.try_to_i32(av)? & self.try_to_i32(bv)?)
                    };
                    cg_set!(ins.dst, v);
                }
                Op::BitOr => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_int() && bv.is_int() {
                        Value::from_int(av.as_int_unchecked() | bv.as_int_unchecked())
                    } else if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_bitor(self, av, bv)?
                    } else {
                        Value::from_int(self.try_to_i32(av)? | self.try_to_i32(bv)?)
                    };
                    cg_set!(ins.dst, v);
                }
                Op::BitXor => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_int() && bv.is_int() {
                        Value::from_int(av.as_int_unchecked() ^ bv.as_int_unchecked())
                    } else if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_bitxor(self, av, bv)?
                    } else {
                        Value::from_int(self.try_to_i32(av)? ^ self.try_to_i32(bv)?)
                    };
                    cg_set!(ins.dst, v);
                }
                Op::Shl => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_shl(self, av, bv)?
                    } else {
                        let a = self.try_to_i32(av)?;
                        let b = (self.try_to_i32(bv)? as u32) & 0x1F;
                        Value::from_int(a.wrapping_shl(b))
                    };
                    cg_set!(ins.dst, v);
                }
                Op::Shr => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_shr(self, av, bv)?
                    } else {
                        let a = self.try_to_i32(av)?;
                        let b = (self.try_to_i32(bv)? as u32) & 0x1F;
                        Value::from_int(a.wrapping_shr(b))
                    };
                    cg_set!(ins.dst, v);
                }
                Op::Ushr => {
                    let av = cg_get!(ins.a);
                    let bv = cg_get!(ins.b);
                    let v = if av.is_bigint() || bv.is_bigint() {
                        crate::bigint::bigint_ushr(self, av, bv)?
                    } else {
                        let a = self.try_to_i32(av)? as u32;
                        let b = (self.try_to_i32(bv)? as u32) & 0x1F;
                        let r = a.wrapping_shr(b);
                        if r <= i32::MAX as u32 {
                            Value::from_int(r as i32)
                        } else {
                            Value::from_f64(r as f64)
                        }
                    };
                    cg_set!(ins.dst, v);
                }
                Op::Neg => {
                    let v = cg_get!(ins.a);
                    let nv = if v.is_int() {
                        let i = v.as_int_unchecked();
                        if i == 0 {
                            Value::from_f64(-0.0)
                        } else if let Some(n) = i.checked_neg() {
                            Value::from_int(n)
                        } else {
                            Value::from_f64(-(i as f64))
                        }
                    } else if v.is_bigint() {
                        crate::bigint::bigint_neg(self, v)?
                    } else {
                        Value::from_f64(-self.try_to_number(v)?)
                    };
                    cg_set!(ins.dst, nv);
                }
                Op::ToNumber => {
                    let v = cg_get!(ins.a);
                    if ins.flags == 1 && (v.is_number() || v.is_bigint()) {
                        cg_set!(ins.dst, v);
                    } else if ins.flags == 1 {
                        let prim = if v.is_obj() {
                            builtins::to_primitive(self, v, true)?
                        } else {
                            v
                        };
                        if prim.is_bigint() {
                            cg_set!(ins.dst, prim);
                        } else {
                            let n = self.try_to_number(prim)?;
                            cg_set!(ins.dst, Value::from_number(n));
                        }
                    } else {
                        let n = self.try_to_number(v)?;
                        cg_set!(ins.dst, Value::from_number(n));
                    }
                }
                Op::Not => {
                    let v = cg_get!(ins.a);
                    cg_set!(ins.dst, Value::from_bool(!self.is_truthy(v)));
                }
                Op::BitNot => {
                    let v = cg_get!(ins.a);
                    let nv = if v.is_bigint() {
                        crate::bigint::bigint_bitnot(self, v)?
                    } else {
                        Value::from_int(!self.try_to_i32(v)?)
                    };
                    cg_set!(ins.dst, nv);
                }
                Op::Typeof => {
                    let v = cg_get!(ins.a);
                    let tv = self.js_typeof(v);
                    cg_set!(ins.dst, tv);
                }
                Op::Eq => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let eq = if a.is_obj() ^ b.is_obj() {
                        self.try_abstract_eq(a, b)?
                    } else {
                        self.abstract_eq(a, b)
                    };
                    cg_set!(ins.dst, Value::from_bool(eq));
                }
                Op::Neq => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let eq = if a.is_obj() ^ b.is_obj() {
                        self.try_abstract_eq(a, b)?
                    } else {
                        self.abstract_eq(a, b)
                    };
                    cg_set!(ins.dst, Value::from_bool(!eq));
                }
                Op::StrictEq => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    cg_set!(ins.dst, Value::from_bool(self.strict_eq(a, b)));
                }
                Op::StrictNeq => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    cg_set!(ins.dst, Value::from_bool(!self.strict_eq(a, b)));
                }
                Op::JumpIfNullish => {
                    if cg_get!(ins.dst).is_nullish() {
                        let target = ins.get_u32() as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::JumpIfNotNullish => {
                    if !cg_get!(ins.dst).is_nullish() {
                        let target = ins.get_u32() as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::LteJumpFalse => {
                    let l = cg_get!(ins.dst);
                    let r = cg_get!(ins.a);
                    if !self.try_lte_values(l, r)? {
                        let target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::GtJumpFalse => {
                    let l = cg_get!(ins.dst);
                    let r = cg_get!(ins.a);
                    if !self.try_lt_values(r, l)? {
                        let target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::GteJumpFalse => {
                    let l = cg_get!(ins.dst);
                    let r = cg_get!(ins.a);
                    if !self.try_lte_values(r, l)? {
                        let target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::StrictNeqJumpFalse => {
                    let l = cg_get!(ins.dst);
                    let r = cg_get!(ins.a);
                    if self.strict_eq(l, r) {
                        let target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            self.poll_budget_tick_cold()?;
                        }
                        pc = target;
                    }
                }
                Op::Lt => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let res = self.try_lt_values(a, b)?;
                    cg_set!(ins.dst, Value::from_bool(res));
                }
                Op::Lte => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let res = self.try_lte_values(a, b)?;
                    cg_set!(ins.dst, Value::from_bool(res));
                }
                Op::Gt => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let res = self.try_lt_values(b, a)?;
                    cg_set!(ins.dst, Value::from_bool(res));
                }
                Op::Gte => {
                    let a = cg_get!(ins.a);
                    let b = cg_get!(ins.b);
                    let res = self.try_lte_values(b, a)?;
                    cg_set!(ins.dst, Value::from_bool(res));
                }
                Op::In => {
                    let kv = cg_get!(ins.a);
                    let ov = cg_get!(ins.b);
                    let found = self.exec_in_op(kv, ov)?;
                    cg_set!(ins.dst, Value::from_bool(found));
                }
                Op::Instanceof => {
                    let lhs = cg_get!(ins.a);
                    let rhs = cg_get!(ins.b);
                    let res = self.eval_instanceof(lhs, rhs)?;
                    cg_set!(ins.dst, Value::from_bool(res));
                }
                Op::NewObject => {
                    let id = self.heap.alloc_plain_obj();
                    cg_set!(ins.dst, Value::from_obj_id(id));
                }
                Op::ArrayPush => {
                    let arr_val = cg_get!(ins.dst);
                    let val = cg_get!(ins.a);
                    if let Some(oid) = arr_val.as_obj_id() {
                        let extra = self.heap.ensure_owned_array_id_with_cap(oid, 4) as usize;
                        self.heap.arrays[extra].push(val);
                        self.heap.sync_array_header(extra);
                    }
                }
                Op::GetProp => {
                    let obj = cg_get!(ins.a);
                    let val = self.get_prop_ic_at(obj, cur_chunk_idx, ins.b as usize, op_pc)?;
                    cg_set!(ins.dst, val);
                }
                Op::SetProp => {
                    let obj = cg_get!(ins.dst);
                    let val = cg_get!(ins.a);
                    self.set_prop_ic_at(obj, val, cur_chunk_idx, ins.b as usize, op_pc)?;
                }
                Op::DefineProp => {
                    let obj = cg_get!(ins.dst);
                    let val = cg_get!(ins.a);
                    let atom = self.program.chunks[cur_chunk_idx].prop_ics[ins.b as usize].atom;
                    if let Some(oid) = obj.as_obj_id() {
                        if !self.heap.accessors.is_empty()
                            && self.heap.remove_accessor(oid, atom).is_some()
                        {
                            self.heap.maybe_clear_obj_accessor(oid);
                        }
                        self.heap.set_own_prop(oid, atom, val);
                        if (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0 {
                            builtins::set_prop_attrs(self, oid, atom, true, true, true);
                        }
                    }
                }
                Op::DefineComputedProp => {
                    let obj = cg_get!(ins.dst);
                    let key = cg_get!(ins.a);
                    let val = cg_get!(ins.b);
                    if ins.flags == 0 {
                        self.define_elem(obj, key, val)?;
                    } else {
                        self.define_computed_method(obj, key, val, ins.flags)?;
                    }
                }
                Op::DeleteProp => {
                    let obj = cg_get!(ins.a);
                    let atom = self.program.chunks[cur_chunk_idx].prop_ics[ins.b as usize].atom;
                    let ok = self.exec_delete_prop(obj, atom)?;
                    cg_set!(ins.dst, Value::from_bool(ok));
                }
                Op::GetElem => {
                    let obj = cg_get!(ins.a);
                    let key = cg_get!(ins.b);
                    let val = self.get_elem(obj, key)?;
                    cg_set!(ins.dst, val);
                }
                Op::SetElem => {
                    let obj = cg_get!(ins.dst);
                    let key = cg_get!(ins.a);
                    let val = cg_get!(ins.b);
                    self.set_elem(obj, key, val)?;
                }
                Op::DeleteElem => {
                    let obj = cg_get!(ins.a);
                    let key = cg_get!(ins.b);
                    let ok = self.exec_delete_elem(obj, key)?;
                    cg_set!(ins.dst, Value::from_bool(ok));
                }
                Op::GetLength => {
                    let obj = cg_get!(ins.a);
                    let val = self.exec_get_length_slow(obj)?;
                    cg_set!(ins.dst, val);
                }
                Op::CallThis => {
                    let callee = cg_get!(ins.a);
                    let argc = ins.flags as usize;
                    let this_arg = cg_get!(ins.b);
                    let arg_start = ins.b as usize + 1;
                    let res = if argc == 0 {
                        self.call_value(callee, this_arg, &[])?
                    } else if argc <= 4 {
                        let mut a = [Value::UNDEFINED; 4];
                        a[..argc].copy_from_slice(
                            &self.heap.generators[cur_gid].saved_regs[arg_start..arg_start + argc],
                        );
                        self.call_value(callee, this_arg, &a[..argc])?
                    } else {
                        let v = self.heap.generators[cur_gid].saved_regs
                            [arg_start..arg_start + argc]
                            .to_vec();
                        self.call_value(callee, this_arg, &v)?
                    };
                    cg_set!(ins.dst, res);
                }
                Op::Call => {
                    let callee = cg_get!(ins.a);
                    let argc = ins.flags as usize;
                    let arg_start = ins.b as usize;
                    let res = if argc == 0 {
                        self.call_value(callee, Value::UNDEFINED, &[])?
                    } else if argc <= 4 {
                        let mut a = [Value::UNDEFINED; 4];
                        a[..argc].copy_from_slice(
                            &self.heap.generators[cur_gid].saved_regs[arg_start..arg_start + argc],
                        );
                        self.call_value(callee, Value::UNDEFINED, &a[..argc])?
                    } else {
                        let v = self.heap.generators[cur_gid].saved_regs
                            [arg_start..arg_start + argc]
                            .to_vec();
                        self.call_value(callee, Value::UNDEFINED, &v)?
                    };
                    cg_set!(ins.dst, res);
                }
                Op::Construct => {
                    let callee = cg_get!(ins.a);
                    let argc = ins.flags as usize;
                    let arg_start = ins.b as usize;
                    let res = if argc == 0 {
                        self.construct_value(callee, &[])?
                    } else if argc <= 4 {
                        let mut a = [Value::UNDEFINED; 4];
                        a[..argc].copy_from_slice(
                            &self.heap.generators[cur_gid].saved_regs[arg_start..arg_start + argc],
                        );
                        self.construct_value(callee, &a[..argc])?
                    } else {
                        let v = self.heap.generators[cur_gid].saved_regs
                            [arg_start..arg_start + argc]
                            .to_vec();
                        self.construct_value(callee, &v)?
                    };
                    cg_set!(ins.dst, res);
                }
                Op::IterInit => {
                    let iterable = cg_get!(ins.a);
                    let iter = if ins.flags != 0 {
                        self.async_iter_init(iterable)?.0
                    } else {
                        self.iter_init(iterable)?
                    };
                    cg_set!(ins.dst, iter);
                }
                Op::IterNext => {
                    let iter_val = cg_get!(ins.a);
                    let (val, done) = if ins.flags != 0 {
                        self.async_iter_next(iter_val)?
                    } else {
                        self.iter_next(iter_val)?
                    };
                    cg_set!(ins.dst, val);
                    cg_set!(ins.b, Value::from_bool(done));
                }
                Op::IterClose => {
                    let iter_val = cg_get!(ins.a);
                    let done_val = cg_get!(ins.b);
                    if !self.is_truthy(done_val) {
                        cg_set!(ins.b, Value::TRUE);
                        let is_abrupt = (ins.flags & 1) != 0;
                        let is_async = (ins.flags & 2) != 0;
                        if is_async {
                            self.async_iterator_close(iter_val, is_abrupt)?;
                        } else {
                            self.iterator_close(iter_val, is_abrupt)?;
                        }
                    }
                }
                Op::RequireObjectCoercible => {
                    if cg_get!(ins.a).is_nullish() {
                        return Err(self.throw_type_error(
                            "Cannot destructure property of 'undefined' or 'null'",
                        ));
                    }
                }
                Op::ConcatStr => {
                    let start = ins.a as usize;
                    let count = ins.b as usize;
                    let slice = self.heap.generators[cur_gid].saved_regs[start..start + count]
                        .to_vec();
                    let val = self.concat_values_slice(&slice)?;
                    cg_set!(ins.dst, val);
                }
                Op::Throw => {
                    let err_val = cg_get!(ins.a);
                    let is_err_obj = err_val
                        .as_obj_id()
                        .is_some_and(|oid| self.heap.objects[oid as usize].kind == ObjKind::Error);
                    if !is_err_obj {
                        let (frames, trunc, omitted) = self.capture_raw_stack();
                        self.last_throw_frames = frames;
                        self.last_throw_truncated = trunc;
                        self.last_throw_omitted = omitted;
                    }
                    return Err(err_val);
                }
                _ => unreachable!("unexpected cold opcode in fast generator loop: {:?}", ins.op),
            }
            Ok(())
        })();
        self.active_direct_gens.pop();
        self.active_frames.truncate(saved_frames);
        self.gen_child_cache = [GenChildCacheEntry::EMPTY; 4];
        if let Err(e) = out {
            self.unwind_gen_chain_on_err(stack_base, cur_gid);
            return Err(e);
        }
        Ok(pc)
    }

    #[cold]
    #[inline(never)]
    fn step_simple_gen_cmp_cold(
        &mut self,
        stack_base: usize,
        cur_gen_oid: u32,
        cur_gid: usize,
        cur_chunk_idx: usize,
        op_pc: u32,
        l: Value,
        r: Value,
        is_lte: bool,
    ) -> Result<bool, Value> {
        let saved_frames = self.materialize_gen_chain_frames(
            stack_base,
            cur_gen_oid,
            cur_gid,
            cur_chunk_idx,
            op_pc,
        );
        let out = if is_lte {
            self.try_lte_values(l, r)
        } else {
            self.try_lt_values(l, r)
        };
        self.active_direct_gens.pop();
        self.active_frames.truncate(saved_frames);
        if let Err(e) = out {
            self.unwind_gen_chain_on_err(stack_base, cur_gid);
            return Err(e);
        }
        out
    }

    #[cold]
    #[inline(never)]
    fn throw_stack_overflow_cold(&mut self) -> Value {
        self.throw_range_error("Maximum call stack size exceeded")
    }

    #[cold]
    #[inline(never)]
    fn gen_backedge_gc_cold(&mut self, cur_gen_oid: u32, cur_gid: usize) -> *mut Value {
        self.active_direct_gens.push((cur_gen_oid, cur_gid as u32));
        self.maybe_collect_garbage_safe();
        self.active_direct_gens.pop();
        self.gen_child_cache = [GenChildCacheEntry::EMPTY; 4];
        self.gen_child_cache_epoch = self
            .proto_epoch
            .wrapping_add((self.heap.total_gc_runs as u64).rotate_left(32));
        self.heap.generators[cur_gid].saved_regs.as_mut_ptr()
    }

    #[cold]
    #[inline(never)]
    fn gen_backedge_interrupt_cold(
        &mut self,
        stack_base: usize,
        cur_gen_oid: u32,
        cur_gid: usize,
        cur_chunk_idx: usize,
        op_pc: u32,
    ) -> Result<*mut Value, Value> {
        let saved_frames = self.materialize_gen_chain_frames(
            stack_base,
            cur_gen_oid,
            cur_gid,
            cur_chunk_idx,
            op_pc,
        );
        let out = self.poll_budget_tick_cold();
        self.active_direct_gens.pop();
        self.active_frames.truncate(saved_frames);
        if let Err(e) = out {
            self.unwind_gen_chain_on_err(stack_base, cur_gid);
            return Err(e);
        }
        Ok(self.heap.generators[cur_gid].saved_regs.as_mut_ptr())
    }

    #[cold]
    #[inline(never)]
    fn gen_strict_eq_cold(&self, a: Value, b: Value) -> bool {
        self.strict_eq(a, b)
    }

    #[cold]
    #[inline(never)]
    fn gen_is_truthy_cold(&self, v: Value) -> bool {
        self.is_truthy(v)
    }

    #[cold]
    #[inline(never)]
    fn gen_alloc_obj_grow_cold(&mut self) -> u32 {
        self.heap.grow_objects();
        self.objects_ptr_fixed = self.heap.objects.is_fixed_mmap();
        let len = self.heap.objects.len();
        unsafe {
            self.heap.objects.set_len(len + 1);
        }
        len as u32
    }

    #[cold]
    #[inline(never)]
    fn gen_fastmod_miss_cold(&mut self, a: u32, d: u32, slot: usize) -> u32 {
        let c = (u64::MAX / (d as u64)).wrapping_add(1);
        self.gen_fastmod_cache[slot] = (d, c);
        let lowbits = c.wrapping_mul(a as u64);
        (((lowbits as u128) * (d as u128)) >> 64) as u32
    }

    /// Exact Lemire (2019) `a % d` for `u32` (`d >= 1`) using a direct-mapped 16-entry reciprocal cache.
    /// Replaces 15-cycle hardware `div` with 1 cache load + 2 pipelined multiplies (~4 cycles).
    #[inline(always)]
    fn gen_fastmod_u32(&mut self, a: u32, d: u32) -> u32 {
        if (d & (d - 1)) == 0 {
            return a & (d - 1);
        }
        let slot = ((d ^ (d >> 4)) & 15) as usize;
        let (cd, cc) = unsafe { *self.gen_fastmod_cache.get_unchecked(slot) };
        if cd == d {
            let lowbits = cc.wrapping_mul(a as u64);
            return (((lowbits as u128) * (d as u128)) >> 64) as u32;
        }
        self.gen_fastmod_miss_cold(a, d, slot)
    }

    #[cold]
    #[inline(never)]
    fn gen_new_obj_lit_cold(
        &mut self,
        cur_chunk_idx: usize,
        site_idx: usize,
        regs_ptr: *const Value,
        src_reg: usize,
        count: usize,
    ) -> u32 {
        let mut shape = self.program.chunks[cur_chunk_idx].obj_sites[site_idx].cached_shape_id;
        if shape == u32::MAX {
            shape = self.resolve_obj_literal_shape(cur_chunk_idx, site_idx);
        }
        let vals = unsafe { std::slice::from_raw_parts(regs_ptr.add(src_reg), count) }.to_vec();
        self.heap.alloc_literal_obj(shape, &vals)
    }

    #[inline(never)]
    fn gen_new_array_fast(&mut self, regs_ptr: *const Value, a: u16, len: usize) -> Value {
        let oid = if len == 0 {
            self.heap.alloc_empty_array()
        } else {
            let elems = unsafe { std::slice::from_raw_parts(regs_ptr.add(a as usize), len) }.to_vec();
            self.heap.alloc_array(elems)
        };
        Value::from_obj_id(oid)
    }

    #[cold]
    #[inline(never)]
    fn gen_array_push_grow_cold(&mut self, aid: usize, val: Value) -> usize {
        let arr = &mut self.heap.arrays[aid];
        let prev_cap = arr.capacity();
        if prev_cap == 0 {
            arr.reserve(16);
        }
        arr.push(val);
        let new_cap = arr.capacity();
        let new_len = arr.len();
        self.heap.array_headers[aid] = ArrayHeader {
            ptr: arr.as_mut_ptr(),
            len: new_len,
        };
        if new_cap != prev_cap && self.heap.max_heap_bytes != 0 {
            self.heap.charge_bytes(
                (new_cap - prev_cap).saturating_mul(std::mem::size_of::<Value>()),
            );
        }
        new_len
    }

    #[cold]
    #[inline(never)]
    fn gen_overflow_slot_get_cold(&self, overflow: u32, slot: usize) -> Value {
        self.heap.overflow_slots[overflow as usize][slot - INLINE_SLOTS]
    }

    #[cold]
    #[inline(never)]
    fn gen_stack_push_cold(&mut self, frame: GenChainFrame) {
        self.gen_chain_stack.push(frame);
    }

    #[cold]
    #[inline(never)]
    fn gen_warmup_child_cold(&mut self, child_oid: u32, child_gid: usize) -> bool {
        let (is_simple, state, child_chunk) = {
            let g = &self.heap.generators[child_gid];
            (g.is_simple, g.state, g.chunk_idx as usize)
        };
        if !is_simple
            || !matches!(
                state,
                GeneratorState::SuspendedStart | GeneratorState::SuspendedYield
            )
            || self.call_depth >= self.effective_max_call_depth
        {
            return false;
        }
        self.is_native_sync_generator_next(child_oid).is_some()
            && self.is_chunk_fast_gen(child_chunk)
    }

    #[cold]
    #[inline(never)]
    fn clear_gen_child_cache_cold(&mut self, cur_epoch: u64) {
        self.gen_child_cache_epoch = cur_epoch;
        self.gen_child_cache = [GenChildCacheEntry::EMPTY; 4];
    }

    #[cold]
    #[inline(never)]
    fn gen_iter_next_cache_miss_cold(
        &mut self,
        cur_gid: usize,
        iter_val: Value,
    ) -> Option<GenChildCacheEntry> {
        let child_oid = iter_val.as_obj_id()?;
        let co = unsafe { self.heap.objects.get_unchecked(child_oid as usize) };
        if co.kind != ObjKind::Generator
            || co.extra == NO_EXTRA
            || co.slot_len != 0
            || (co.flags & FLAG_HAS_OWN_META) != 0
        {
            return None;
        }
        let child_gid = co.extra as usize;
        let cg = unsafe { self.heap.generators.get_unchecked(child_gid) };
        let child_chunk = cg.chunk_idx as usize;
        let fast_ready = cg.cached_clean_shape == co.shape
            && cg.cached_clean_epoch == self.proto_epoch
            && cg.is_simple
            && cg.state == GeneratorState::SuspendedYield
            && child_chunk < self.chunk_fast_gen.len()
            && unsafe { *self.chunk_fast_gen.get_unchecked(child_chunk) } == 1
            && self.call_depth < self.effective_max_call_depth;
        if !(fast_ready || self.gen_warmup_child_cold(child_oid, child_gid)) {
            return None;
        }
        let (child_code_ptr, child_ics_ptr, child_sites_ptr) = {
            let ch = unsafe { self.program.chunks.get_unchecked(child_chunk) };
            (
                ch.code.as_ptr(),
                ch.prop_ics.as_ptr(),
                ch.obj_sites.as_ptr(),
            )
        };
        let child_rptr = unsafe {
            self.heap
                .generators
                .get_unchecked_mut(child_gid)
                .saved_regs
                .as_mut_ptr()
        };
        let entry = GenChildCacheEntry {
            parent_gid: cur_gid as u32,
            child_oid,
            child_bits: iter_val.bits(),
            child_gid: child_gid as u32,
            child_chunk: child_chunk as u32,
            code_ptr: child_code_ptr,
            prop_ics_ptr: child_ics_ptr,
            obj_sites_ptr: child_sites_ptr,
            regs_ptr: child_rptr,
        };
        self.gen_child_cache[cur_gid & 3] = entry;
        Some(entry)
    }

    /// Initial native x86-64 Baseline JIT execution for non-generator `async` functions (`pc = 0`).
    ///
    /// Executes directly on a stack-allocated register buffer (zero `GeneratorData` allocation when
    /// the function finishes without suspending!), suspends cleanly on `GEN_STATUS_AWAIT` (4),
    /// hands off seamlessly to `exec_loop` on `GEN_STATUS_BAILOUT` (2), and wraps uncaught
    /// exceptions into a rejected `Promise` on `GEN_STATUS_EXCEPTION` (3).
    #[inline]
    fn try_run_async_jit_initial(
        &mut self,
        closure_obj: u32,
        cid: usize,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
        frame_flags: u32,
    ) -> Option<Result<Value, Value>> {
        if self.jit.is_none()
            || self.jit_depth >= self.effective_max_call_depth
            || self.call_depth >= self.effective_max_call_depth
            || self.is_sandbox_terminated()
            || self.gc_requested != 0
        {
            return None;
        }
        if chunk_idx >= self.program.chunks.len() {
            return None;
        }
        if self.jit_gen_entries.len() < self.program.chunks.len() {
            self.jit_gen_entries.resize(self.program.chunks.len(), None);
            self.jit_gen_attempted
                .resize(self.program.chunks.len(), false);
        }
        let entry = match self.jit_gen_entries[chunk_idx] {
            Some(e) => e,
            None => {
                if self.jit_gen_attempted[chunk_idx] {
                    return None;
                }
                let (hc, code_len, skip_jit) = {
                    let ch = &mut self.program.chunks[chunk_idx];
                    ch.hot_count = ch.hot_count.saturating_add(1);
                    (ch.hot_count, ch.code.len(), ch.skip_jit)
                };
                if skip_jit {
                    self.jit_gen_attempted[chunk_idx] = true;
                    return None;
                }
                // Compile real async handlers (`>= 12` ops, e.g. Convex queries/mutations & loops)
                // on call #1 (~5-15 us compile cost vs tens of ms of interpreted loops!), while
                // keeping 1-shot tiny stubs (`< 12` ops) at threshold 2.
                let thresh = if code_len >= 12 { 1 } else { 2 };
                if hc < thresh {
                    return None;
                }
                self.jit_gen_attempted[chunk_idx] = true;
                self.jit_stats.compile_attempts += 1;
                let mut backend = self.jit.take()?;
                let t0 = Instant::now();
                let compiled = backend.compile_chunk_generator(self, chunk_idx);
                let dt_us = t0.elapsed().as_micros() as u64;
                self.jit = Some(backend);
                self.jit_stats.compile_time_us = self.jit_stats.compile_time_us.saturating_add(dt_us);
                if let Some(e) = compiled {
                    self.jit_gen_entries[chunk_idx] = Some(e);
                    if chunk_idx < self.jit_tiers.len() {
                        self.jit_tiers[chunk_idx] = JIT_TIER_BASELINE;
                    }
                    self.jit_stats.compiled_chunks += 1;
                    self.jit_stats.baseline_chunks += 1;
                    e
                } else {
                    return None;
                }
            }
        };

        let (gen_fn, num_regs) = entry;
        let frame_regs = num_regs as usize;
        let (param_count, has_rest) = {
            let ch = &self.program.chunks[chunk_idx];
            (ch.param_count as usize, ch.has_rest_param)
        };
        let copy_n = param_count.min(args.len());
        let mut stack_buf = [Value::UNDEFINED.bits(); 64];
        let mut heap_buf: Vec<u64> = Vec::new();
        let regs_slice: &mut [u64] = if frame_regs <= 64 {
            &mut stack_buf[..frame_regs]
        } else {
            heap_buf.resize(frame_regs, Value::UNDEFINED.bits());
            heap_buf.as_mut_slice()
        };
        for i in 0..copy_n {
            regs_slice[i] = args[i].bits();
        }
        if has_rest {
            let rest_elems = if args.len() > param_count {
                args[param_count..].to_vec()
            } else {
                Vec::new()
            };
            let rest_arr = self.heap.alloc_array(rest_elems);
            regs_slice[param_count] = Value::from_obj_id(rest_arr).bits();
        }

        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        let prev_active_gid = self.jit_active_gen_gid;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe { self.heap.closures.get_unchecked(cid).upvalues.as_ptr() };
        self.jit_active_gen_gid = u32::MAX;
        self.jit_flushed_upvalues.clear();
        self.pending_exception_bits = 0;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.call_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: 0,
            flags: frame_flags | FRAME_JIT,
        });
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }

        let mut out_pc: u32 = 0;
        let mut out_dst: u16 = u16::MAX;
        let mut out_status: u32 = 2;
        let ret_bits = unsafe {
            gen_fn(
                self as *mut Vm,
                regs_slice.as_mut_ptr(),
                this_val.bits(),
                0,
                &mut out_pc,
                &mut out_dst,
                &mut out_status,
            )
        };

        self.active_frames.pop();
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.jit_active_gen_gid = prev_active_gid;
        self.jit_depth -= 1;
        self.call_depth -= 1;

        match out_status {
            0 => {
                // GEN_STATUS_RETURN: `Op::WrapPromise` already wrapped return value in a Promise!
                self.jit_flushed_upvalues.clear();
                let ret_val = Value::from_bits(ret_bits);
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(ret_val);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(ret_val))
            }
            4 => {
                // GEN_STATUS_AWAIT: allocate `GeneratorData` suspension frame & attach resume reaction!
                let awaited_oid = Value::from_bits(ret_bits).as_obj_id().unwrap();
                let saved_upvalues = std::mem::take(&mut self.jit_flushed_upvalues);
                let mut saved_regs = Vec::with_capacity(frame_regs);
                for &bits in regs_slice.iter() {
                    saved_regs.push(Value::from_bits(bits));
                }
                let gen_data = GeneratorData {
                    closure_obj,
                    chunk_idx: chunk_idx as u32,
                    this_val,
                    pc: out_pc as usize,
                    yield_dst: out_dst,
                    saved_regs,
                    saved_handlers: Vec::new(),
                    saved_upvalues,
                    args_obj: None,
                    saved_args: Vec::new(),
                    yield_star_iter: None,
                    yield_star_next: None,
                    yield_star_async: false,
                    yield_star_sync_wrap: false,
                    pending_finally_stack: Vec::new(),
                    is_async: true,
                    state: GeneratorState::SuspendedYield,
                    is_simple: false,
                    cached_clean_shape: u32::MAX,
                    cached_clean_epoch: 0,
                    async_iter_done_reg: ASYNC_SUSPEND_AWAIT,
                };
                let proto = self.heap.async_generator_proto;
                let gen_oid = self.heap.alloc_generator(proto, gen_data);
                let out_prom = self.finish_suspended_async(gen_oid, awaited_oid);
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(out_prom);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(out_prom))
            }
            2 => {
                // GEN_STATUS_BAILOUT: seamlessly hand off in-progress registers & upvalues to `exec_loop`!
                let flushed_uvs = std::mem::take(&mut self.jit_flushed_upvalues);
                Some(self.resume_async_initial_bailout(
                    closure_obj,
                    chunk_idx,
                    this_val,
                    args,
                    frame_flags,
                    out_pc as usize,
                    regs_slice,
                    flushed_uvs,
                ))
            }
            _ => {
                // GEN_STATUS_EXCEPTION (3): reject returned Promise (unless sandbox terminated!)
                self.jit_flushed_upvalues.clear();
                let exc_val = Value::from_bits(self.pending_exception_bits);
                self.pending_exception_bits = 0;
                if self.is_sandbox_terminated() {
                    return Some(Err(exc_val));
                }
                let rej = self.alloc_rejected_promise(exc_val);
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(rej);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(rej))
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn resume_async_initial_bailout(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
        frame_flags: u32,
        bail_pc: usize,
        regs_slice: &[u64],
        flushed_uvs: Vec<(usize, u32)>,
    ) -> Result<Value, Value> {
        let frame_regs = regs_slice.len();
        self.call_depth += 1;
        let base = self.reg_top;
        let needed = base + frame_regs + 4;
        if needed > self.regs.len() {
            self.regs
                .resize(needed.max(self.regs.len() * 2), Value::UNDEFINED);
        }
        let prev_top = self.reg_top;
        self.reg_top = base + frame_regs;
        for (i, &bits) in regs_slice.iter().enumerate() {
            self.regs[base + i] = Value::from_bits(bits);
        }
        if !flushed_uvs.is_empty() {
            self.restore_open_upvalues(base, &flushed_uvs);
        }

        self.active_frames.push(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: bail_pc as u32,
            flags: frame_flags,
        });
        let root_mark = self.temp_roots.len();
        let param_count = self.program.chunks[chunk_idx].param_count as usize;
        if args.len() > param_count {
            self.temp_roots.extend_from_slice(&args[param_count..]);
        }
        let finally_mark = self.pending_finally_stack.len();
        if self.jit_depth == 0 && self.gc_requested != 0 {
            self.maybe_collect_garbage_safe();
        }
        let handler_mark = self.handlers.len();
        let with_mark = self.with_stack.len();
        let res = self.exec_loop(
            closure_obj,
            chunk_idx,
            base,
            frame_regs,
            this_val,
            args,
            bail_pc,
            None,
            None,
        );

        if self.pending_finally_stack.len() != finally_mark {
            self.pending_finally_stack.truncate(finally_mark);
        }
        if self.temp_roots.len() != root_mark {
            self.temp_roots.truncate(root_mark);
        }
        self.active_frames.pop();
        if self.handlers.len() != handler_mark {
            self.handlers.truncate(handler_mark);
        }
        if self.with_stack.len() != with_mark {
            self.with_stack.truncate(with_mark);
        }
        if !self.open_upvalues.is_empty() {
            self.close_upvalues_from(base);
        }
        self.reg_top = prev_top;
        self.call_depth -= 1;
        match res {
            Ok(ExecOutcome::Returned(v)) => Ok(v),
            Ok(ExecOutcome::CreatedGen(gen_oid)) => Ok(Value::from_obj_id(gen_oid)),
            Ok(ExecOutcome::YieldedVal(v)) | Ok(ExecOutcome::YieldedObj(v)) => Ok(v),
            Ok(ExecOutcome::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }) => Ok(self.finish_suspended_async(gen_oid, awaited_oid)),
            Err(e) => {
                if !self.is_sandbox_terminated() {
                    Ok(self.alloc_rejected_promise(e))
                } else {
                    Err(e)
                }
            }
        }
    }

    /// Zero-copy, single-frame coroutine stepper for chained simple sync generators.
    ///
    /// Executes directly inside each generator's preallocated `saved_regs` buffer (zero
    /// register memcpy on yield/resume), switches between chained generators in-place via
    /// `self.gen_chain_stack`, and keeps ONLY hot opcodes inline (all rare opcodes & slow
    /// paths live in `#[cold]` helpers for maximum L1 I-cache density and zero spills).
    /// Try executing one step of a synchronous generator OR a resumed non-generator `async` function
    /// directly inside `kodra-baseline`'s in-place x86-64 Resumable JIT (`GenJitFn`).
    ///
    /// Returns `Some(Ok/Err)` when the frame yielded, awaited, returned, or threw natively; returns
    /// `None` if ineligible or if the JIT hit a per-op bailout (`YieldStar`, `PushHandler`,
    /// `gc_requested`, or sandbox interrupt), leaving `g.pc` & `g.saved_regs` ready for the
    /// exact interpreter to resume with zero lost state.
    #[inline]
    fn try_step_gen_jit(
        &mut self,
        gen_oid: u32,
        gid: usize,
        sent_val: Value,
    ) -> Option<Result<GenStepOut, Value>> {
        if !self.jit_enabled
            || self.jit.is_none()
            || self.jit_depth >= self.effective_max_call_depth
            || self.call_depth >= self.effective_max_call_depth
            || self.is_sandbox_terminated()
            || self.gc_requested != 0
        {
            return None;
        }
        let (chunk_idx, closure_obj, this_val, state, is_async) = {
            let g = unsafe { self.heap.generators.get_unchecked(gid) };
            if !g.saved_handlers.is_empty()
                || g.yield_star_iter.is_some()
                || !g.pending_finally_stack.is_empty()
                || g.args_obj.is_some()
                || !g.saved_args.is_empty()
                || (!g.is_async && !g.saved_upvalues.is_empty())
                || (g.is_async && g.async_iter_done_reg != ASYNC_SUSPEND_AWAIT)
                || !matches!(
                    g.state,
                    GeneratorState::SuspendedStart | GeneratorState::SuspendedYield
                )
            {
                return None;
            }
            (
                g.chunk_idx as usize,
                g.closure_obj,
                g.this_val,
                g.state,
                g.is_async,
            )
        };
        if chunk_idx >= self.program.chunks.len() {
            return None;
        }
        // Reject async generators (`async function*`), allow sync generators & plain `async` functions!
        if is_async && self.program.chunks[chunk_idx].is_generator {
            return None;
        }
        if self.jit_gen_entries.len() < self.program.chunks.len() {
            self.jit_gen_entries.resize(self.program.chunks.len(), None);
            self.jit_gen_attempted
                .resize(self.program.chunks.len(), false);
        }
        let entry = match self.jit_gen_entries[chunk_idx] {
            Some(e) => e,
            None => {
                if self.jit_gen_attempted[chunk_idx] {
                    return None;
                }
                let (hc, code_len, skip_jit) = {
                    let ch = &mut self.program.chunks[chunk_idx];
                    ch.hot_count = ch.hot_count.saturating_add(1);
                    (ch.hot_count, ch.code.len(), ch.skip_jit)
                };
                if skip_jit {
                    self.jit_gen_attempted[chunk_idx] = true;
                    return None;
                }
                let thresh = if is_async && code_len >= 12 { 1 } else { 2 };
                if hc < thresh {
                    return None;
                }
                self.jit_gen_attempted[chunk_idx] = true;
                self.jit_stats.compile_attempts += 1;
                let mut backend = self.jit.take()?;
                let t0 = std::time::Instant::now();
                let compiled = backend.compile_chunk_generator(self, chunk_idx);
                let dt_us = t0.elapsed().as_micros() as u64;
                self.jit = Some(backend);
                self.jit_stats.compile_time_us = self.jit_stats.compile_time_us.saturating_add(dt_us);
                if let Some(e) = compiled {
                    self.jit_gen_entries[chunk_idx] = Some(e);
                    if chunk_idx < self.jit_tiers.len() {
                        self.jit_tiers[chunk_idx] = JIT_TIER_BASELINE;
                    }
                    self.jit_stats.compiled_chunks += 1;
                    self.jit_stats.baseline_chunks += 1;
                    e
                } else {
                    return None;
                }
            }
        };

        let (gen_fn, num_regs) = entry;
        let (regs_ptr, resume_pc) = {
            let h = &mut self.heap;
            let g = unsafe { h.generators.get_unchecked_mut(gid) };
            let req = num_regs as usize;
            if g.saved_regs.len() < req {
                g.saved_regs.resize(req, Value::UNDEFINED);
            }
            if state == GeneratorState::SuspendedYield && g.yield_dst != u16::MAX {
                let dst = g.yield_dst as usize;
                g.saved_regs[dst] = sent_val;
                if !g.saved_upvalues.is_empty() {
                    for &(rel, uv_id) in &g.saved_upvalues {
                        if rel == dst {
                            if let Some(slot) = h.upvalues.get_mut(uv_id as usize) {
                                *slot = UpvalueState::Closed(sent_val);
                            }
                        }
                    }
                }
            }
            g.state = GeneratorState::Executing;
            (g.saved_regs.as_mut_ptr() as *mut u64, g.pc as u32)
        };

        let cid = unsafe { self.heap.objects.get_unchecked(closure_obj as usize).extra as usize };
        let prev_jit_closure_obj = self.jit_closure_obj;
        let prev_jit_closure_uv_ptr = self.jit_closure_uv_ptr;
        let prev_active_gid = self.jit_active_gen_gid;
        self.jit_closure_obj = closure_obj;
        self.jit_closure_uv_ptr = unsafe { self.heap.closures.get_unchecked(cid).upvalues.as_ptr() };
        self.jit_active_gen_gid = gid as u32;
        self.pending_exception_bits = 0;
        self.jit_ran_since_gc = true;
        self.jit_depth += 1;
        self.call_depth += 1;
        self.jit_stats.jit_entry_calls += 1;
        self.push_active_frame_fast(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: resume_pc,
            flags: FRAME_JIT,
        });
        if self.jit_depth == 1
            || self.objects_ptr != self.heap.objects.as_ptr()
            || self.objects_len != self.heap.objects.len()
            || self.upvalues_ptr != self.heap.upvalues.as_mut_ptr()
            || self.regs_ptr != self.regs.as_mut_ptr()
        {
            self.sync_jit_ptrs();
        }

        let mut out_pc: u32 = resume_pc;
        let mut out_dst: u16 = u16::MAX;
        let mut out_status: u32 = 2;
        let ret_bits = unsafe {
            gen_fn(
                self as *mut Vm,
                regs_ptr,
                this_val.bits(),
                resume_pc,
                &mut out_pc,
                &mut out_dst,
                &mut out_status,
            )
        };

        self.active_frames.pop();
        self.jit_closure_obj = prev_jit_closure_obj;
        self.jit_closure_uv_ptr = prev_jit_closure_uv_ptr;
        self.jit_active_gen_gid = prev_active_gid;
        self.jit_depth -= 1;
        self.call_depth -= 1;

        match out_status {
            0 => {
                // GEN_STATUS_RETURN
                self.heap.generators[gid].clear_state();
                let ret_val = Value::from_bits(ret_bits);
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(ret_val);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(GenStepOut::Done(ret_val)))
            }
            1 => {
                // GEN_STATUS_YIELD
                let g = unsafe { self.heap.generators.get_unchecked_mut(gid) };
                g.state = GeneratorState::SuspendedYield;
                g.pc = out_pc as usize;
                g.yield_dst = out_dst;
                let yv = Value::from_bits(ret_bits);
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(Value::from_obj_id(gen_oid));
                    self.temp_roots.push(yv);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(GenStepOut::YieldVal(yv)))
            }
            4 => {
                // GEN_STATUS_AWAIT (resumed async function suspended at another `Op::Await`)
                let g = unsafe { self.heap.generators.get_unchecked_mut(gid) };
                g.state = GeneratorState::SuspendedYield;
                g.pc = out_pc as usize;
                g.yield_dst = out_dst;
                g.async_iter_done_reg = ASYNC_SUSPEND_AWAIT;
                let awaited_oid = Value::from_bits(ret_bits).as_obj_id().unwrap();
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(Value::from_obj_id(gen_oid));
                    self.temp_roots.push(Value::from_obj_id(awaited_oid));
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Ok(GenStepOut::SuspendedAwait {
                    gen_oid,
                    awaited_oid,
                }))
            }
            2 => {
                // GEN_STATUS_BAILOUT: leave `saved_regs` in place and hand off seamlessly to interpreter
                let g = unsafe { self.heap.generators.get_unchecked_mut(gid) };
                g.state = GeneratorState::SuspendedYield;
                g.pc = out_pc as usize;
                g.yield_dst = u16::MAX;
                g.async_iter_done_reg = ASYNC_SUSPEND_AWAIT;
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(Value::from_obj_id(gen_oid));
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                None
            }
            _ => {
                // GEN_STATUS_EXCEPTION (3)
                self.heap.generators[gid].clear_state();
                let exc_val = Value::from_bits(self.pending_exception_bits);
                self.pending_exception_bits = 0;
                if self.jit_depth == 0 && self.gc_requested != 0 {
                    let rm = self.temp_roots.len();
                    self.temp_roots.push(exc_val);
                    self.maybe_collect_garbage_safe();
                    self.temp_roots.truncate(rm);
                }
                Some(Err(exc_val))
            }
        }
    }

    #[inline(never)]
    fn step_simple_gen_chain(
        &mut self,
        root_gen_oid: u32,
        root_gid: usize,
    ) -> Result<GenStepOut, Value> {
        if self.call_depth >= self.effective_max_call_depth {
            return Err(self.throw_stack_overflow_cold());
        }
        if self.interrupt_word_fast() != 0 {
            self.poll_budget_tick_cold()?;
        }
        if let Some(res) = self.try_step_gen_jit(root_gen_oid, root_gid, Value::UNDEFINED) {
            return res;
        }
        let stack_base = self.gen_chain_stack.len();
        self.call_depth += 1;

        let (mut cur_gen_oid, mut cur_gid, mut cur_chunk_idx, mut pc, mut regs_ptr) = {
            let g = unsafe { self.heap.generators.get_unchecked_mut(root_gid) };
            let was_yield = g.state == GeneratorState::SuspendedYield;
            g.state = GeneratorState::Executing;
            let rptr = g.saved_regs.as_mut_ptr();
            if was_yield && g.yield_dst != u16::MAX {
                unsafe {
                    *rptr.add(g.yield_dst as usize) = Value::UNDEFINED;
                }
            }
            (root_gen_oid, root_gid, g.chunk_idx as usize, g.pc, rptr)
        };
        let (mut code_ptr, mut prop_ics_ptr, mut obj_sites_ptr) = {
            let ch = unsafe { self.program.chunks.get_unchecked(cur_chunk_idx) };
            (
                ch.code.as_ptr(),
                ch.prop_ics.as_ptr(),
                ch.obj_sites.as_ptr(),
            )
        };
        let array_push_bits = Value::from_obj_id(self.orig_array_push_oid).bits();
        let cur_cache_epoch = self
            .proto_epoch
            .wrapping_add((self.heap.total_gc_runs as u64).rotate_left(32));
        if self.gen_child_cache_epoch != cur_cache_epoch {
            self.clear_gen_child_cache_cold(cur_cache_epoch);
        }

        macro_rules! rget {
            ($r:expr) => {
                unsafe { *regs_ptr.add($r as usize) }
            };
        }
        macro_rules! rset {
            ($r:expr, $v:expr) => {
                unsafe {
                    *regs_ptr.add($r as usize) = $v;
                }
            };
        }
        macro_rules! fast_strict_eq {
            ($a:expr, $b:expr) => {{
                let av = $a;
                let bv = $b;
                if av.is_int() && bv.is_int() {
                    av.bits() == bv.bits()
                } else {
                    self.gen_strict_eq_cold(av, bv)
                }
            }};
        }
        macro_rules! fast_is_truthy {
            ($v:expr) => {{
                let vv = $v;
                if vv == Value::TRUE {
                    true
                } else if vv == Value::FALSE || vv.is_nullish() {
                    false
                } else if vv.is_int() {
                    vv.as_int_unchecked() != 0
                } else {
                    self.gen_is_truthy_cold(vv)
                }
            }};
        }

        loop {
            let mut ins: Instr = unsafe { *code_ptr.add(pc) };
            pc += 1;
            match ins.op {
                Op::Move => {
                    let v = rget!(ins.a);
                    rset!(ins.dst, v);
                    continue;
                }
                Op::LoadUndefined => {
                    rset!(ins.dst, Value::UNDEFINED);
                    continue;
                }
                Op::LoadNull => {
                    rset!(ins.dst, Value::NULL);
                    continue;
                }
                Op::LoadBool => {
                    rset!(ins.dst, Value::from_bool(ins.flags != 0));
                    continue;
                }
                Op::LoadInt => {
                    let imm = ins.get_i32();
                    rset!(ins.dst, Value::from_int(imm));
                    // Universal 2-op fusion for `LoadInt r_tmp, IMM` + integer binary op using `r_tmp`
                    let next = unsafe { *code_ptr.add(pc) };
                    if next.b == ins.dst {
                        match next.op {
                            Op::Mod if imm > 0 => {
                                let a = rget!(next.a);
                                if a.is_int() {
                                    let ai = a.as_int_unchecked();
                                    if ai >= 0 {
                                        let rem = self.gen_fastmod_u32(ai as u32, imm as u32);
                                        rset!(next.dst, Value::from_int(rem as i32));
                                        pc += 1;
                                    }
                                }
                            }
                            Op::Mul => {
                                let a = rget!(next.a);
                                if a.is_int() {
                                    let ai = a.as_int_unchecked();
                                    if !(ai == 0 && imm < 0) && !(imm == 0 && ai < 0) {
                                        if let Some(p) = ai.checked_mul(imm) {
                                            rset!(next.dst, Value::from_int(p));
                                            pc += 1;
                                        }
                                    }
                                }
                            }
                            Op::Shr => {
                                let a = rget!(next.a);
                                if a.is_int() {
                                    rset!(
                                        next.dst,
                                        Value::from_int(
                                            a.as_int_unchecked().wrapping_shr((imm as u32) & 0x1F)
                                        )
                                    );
                                    pc += 1;
                                }
                            }
                            Op::StrictNeq => {
                                let a = rget!(next.a);
                                if a.is_int() {
                                    rset!(next.dst, Value::from_bool(a.as_int_unchecked() != imm));
                                    pc += 1;
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                Op::Add => {
                    let a = rget!(ins.a);
                    let b = rget!(ins.b);
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        rset!(
                            ins.dst,
                            match ai.checked_add(bi) {
                                Some(sum) => Value::from_int(sum),
                                None => Value::from_f64((ai as f64) + (bi as f64)),
                            }
                        );
                        continue;
                    }
                }
                Op::Sub => {
                    let a = rget!(ins.a);
                    let b = rget!(ins.b);
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        rset!(
                            ins.dst,
                            match ai.checked_sub(bi) {
                                Some(d) => Value::from_int(d),
                                None => Value::from_f64((ai as f64) - (bi as f64)),
                            }
                        );
                        continue;
                    }
                }
                Op::Mul => {
                    let a = rget!(ins.a);
                    let b = rget!(ins.b);
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        if !(ai == 0 && bi < 0) && !(bi == 0 && ai < 0) {
                            if let Some(p) = ai.checked_mul(bi) {
                                rset!(ins.dst, Value::from_int(p));
                                continue;
                            }
                        }
                    }
                }
                Op::Mod => {
                    let a = rget!(ins.a);
                    let b = rget!(ins.b);
                    if a.is_int() && b.is_int() {
                        let ai = a.as_int_unchecked();
                        let bi = b.as_int_unchecked();
                        if ai >= 0 && bi > 0 {
                            rset!(ins.dst, Value::from_int(((ai as u32) % (bi as u32)) as i32));
                            continue;
                        }
                    }
                }
                Op::Shr => {
                    let av = rget!(ins.a);
                    let bv = rget!(ins.b);
                    if av.is_int() && bv.is_int() {
                        let a = av.as_int_unchecked();
                        let b = (bv.as_int_unchecked() as u32) & 0x1F;
                        rset!(ins.dst, Value::from_int(a.wrapping_shr(b)));
                        continue;
                    }
                }
                Op::Inc => {
                    let v = rget!(ins.dst);
                    if v.is_int() {
                        let i = v.as_int_unchecked();
                        let next_int = i.checked_add(1);
                        rset!(
                            ins.dst,
                            match next_int {
                                Some(n) => Value::from_int(n),
                                None => Value::from_f64((i as f64) + 1.0),
                            }
                        );
                        // Fuse loop-tail `Inc; Jump -> LtJumpFalse` (every JS `for (let i = 0; i < n; i++)`!)
                        let next = unsafe { *code_ptr.add(pc) };
                        if next.op == Op::Jump {
                            let target = next.get_u32() as usize;
                            if target <= pc {
                                if self.interrupt_word_fast() != 0 {
                                    regs_ptr = self.gen_backedge_interrupt_cold(
                                        stack_base,
                                        cur_gen_oid,
                                        cur_gid,
                                        cur_chunk_idx,
                                        pc as u32,
                                    )?;
                                }
                                if self.heap.alloc_since_gc >= self.gc_threshold {
                                    regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                                }
                            }
                            pc = target;
                            if let Some(n) = next_int {
                                let head = unsafe { *code_ptr.add(pc) };
                                if head.op == Op::LtJumpFalse && head.dst == ins.dst {
                                    let r = rget!(head.a);
                                    if r.is_int() {
                                        if n < r.as_int_unchecked() {
                                            pc += 1;
                                        } else {
                                            pc = head.b as usize;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                }
                Op::Jump => {
                    let target = ins.get_u32() as usize;
                    if target < pc {
                        if self.interrupt_word_fast() != 0 {
                            regs_ptr = self.gen_backedge_interrupt_cold(
                                stack_base,
                                cur_gen_oid,
                                cur_gid,
                                cur_chunk_idx,
                                (pc - 1) as u32,
                            )?;
                        }
                        if self.heap.alloc_since_gc >= self.gc_threshold {
                            regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                        }
                    }
                    pc = target;
                    continue;
                }
                Op::JumpIfFalse => {
                    if !fast_is_truthy!(rget!(ins.dst)) {
                        let mut target = ins.get_u32() as usize;
                        if target < pc {
                            if self.interrupt_word_fast() != 0 {
                                regs_ptr = self.gen_backedge_interrupt_cold(
                                    stack_base,
                                    cur_gen_oid,
                                    cur_gid,
                                    cur_chunk_idx,
                                    (pc - 1) as u32,
                                )?;
                            }
                            if self.heap.alloc_since_gc >= self.gc_threshold {
                                regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                            }
                        }
                        let t_ins = unsafe { *code_ptr.add(target) };
                        if t_ins.op == Op::Jump {
                            let jt = t_ins.get_u32() as usize;
                            if jt < target {
                                if self.interrupt_word_fast() != 0 {
                                    regs_ptr = self.gen_backedge_interrupt_cold(
                                        stack_base,
                                        cur_gen_oid,
                                        cur_gid,
                                        cur_chunk_idx,
                                        target as u32,
                                    )?;
                                }
                                if self.heap.alloc_since_gc >= self.gc_threshold {
                                    regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                                }
                            }
                            target = jt;
                        }
                        pc = target;
                    }
                    continue;
                }
                Op::JumpIfTrue => {
                    if fast_is_truthy!(rget!(ins.dst)) {
                        let target = ins.get_u32() as usize;
                        if target < pc {
                            if self.interrupt_word_fast() != 0 {
                                regs_ptr = self.gen_backedge_interrupt_cold(
                                    stack_base,
                                    cur_gen_oid,
                                    cur_gid,
                                    cur_chunk_idx,
                                    (pc - 1) as u32,
                                )?;
                            }
                            if self.heap.alloc_since_gc >= self.gc_threshold {
                                regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                            }
                        }
                        pc = target;
                    }
                    continue;
                }
                Op::LtJumpFalse => {
                    let l = rget!(ins.dst);
                    let r = rget!(ins.a);
                    let ok = if l.is_int() && r.is_int() {
                        l.as_int_unchecked() < r.as_int_unchecked()
                    } else {
                        let res = self.step_simple_gen_cmp_cold(
                            stack_base,
                            cur_gen_oid,
                            cur_gid,
                            cur_chunk_idx,
                            (pc - 1) as u32,
                            l,
                            r,
                            false,
                        )?;
                        regs_ptr = unsafe {
                            self.heap
                                .generators
                                .get_unchecked_mut(cur_gid)
                                .saved_regs
                                .as_mut_ptr()
                        };
                        res
                    };
                    if !ok {
                        let target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            regs_ptr = self.gen_backedge_interrupt_cold(
                                stack_base,
                                cur_gen_oid,
                                cur_gid,
                                cur_chunk_idx,
                                (pc - 1) as u32,
                            )?;
                        }
                        pc = target;
                    }
                    continue;
                }
                Op::StrictEqJumpFalse => {
                    if !fast_strict_eq!(rget!(ins.dst), rget!(ins.a)) {
                        let mut target = ins.b as usize;
                        if target < pc && self.interrupt_word_fast() != 0 {
                            regs_ptr = self.gen_backedge_interrupt_cold(
                                stack_base,
                                cur_gen_oid,
                                cur_gid,
                                cur_chunk_idx,
                                (pc - 1) as u32,
                            )?;
                        }
                        let t_ins = unsafe { *code_ptr.add(target) };
                        if t_ins.op == Op::Jump {
                            let jt = t_ins.get_u32() as usize;
                            if jt < target {
                                if self.interrupt_word_fast() != 0 {
                                    regs_ptr = self.gen_backedge_interrupt_cold(
                                        stack_base,
                                        cur_gen_oid,
                                        cur_gid,
                                        cur_chunk_idx,
                                        target as u32,
                                    )?;
                                }
                                if self.heap.alloc_since_gc >= self.gc_threshold {
                                    regs_ptr = self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                                }
                            }
                            target = jt;
                        }
                        pc = target;
                    }
                    continue;
                }
                Op::NewObjectLiteral => {
                    let site_idx = ins.a as usize;
                    let count = ins.flags as usize;
                    let shape = unsafe { (*obj_sites_ptr.add(site_idx)).cached_shape_id };
                    let src = ins.b as usize;
                    let id = if shape != u32::MAX && count <= INLINE_SLOTS {
                        self.heap.alloc_since_gc += 1;
                        let id = if let Some(id) = self.heap.free_objects.pop() {
                            id
                        } else if self.heap.objects.len() < self.heap.objects.capacity() {
                            let len = self.heap.objects.len();
                            unsafe {
                                self.heap.objects.set_len(len + 1);
                            }
                            len as u32
                        } else {
                            self.gen_alloc_obj_grow_cold()
                        };
                        // Write 64B JsObject directly in-place (zero stack temporary & zero 64B memcpy!)
                        unsafe {
                            let dst = self.heap.objects.as_mut_ptr().add(id as usize);
                            (*dst).shape = shape;
                            (*dst).kind = ObjKind::Plain;
                            (*dst).flags = 0;
                            (*dst).slot_len = count as u16;
                            (*dst).extra = NO_EXTRA;
                            (*dst).overflow = crate::heap::NO_OVERFLOW;
                            let sp = regs_ptr.add(src);
                            let dp = (*dst).inline_slots.as_mut_ptr();
                            match count {
                                3 => {
                                    *dp = *sp;
                                    *dp.add(1) = *sp.add(1);
                                    *dp.add(2) = *sp.add(2);
                                    *dp.add(3) = Value::UNDEFINED;
                                    *dp.add(4) = Value::UNDEFINED;
                                    *dp.add(5) = Value::UNDEFINED;
                                }
                                4 => {
                                    *dp = *sp;
                                    *dp.add(1) = *sp.add(1);
                                    *dp.add(2) = *sp.add(2);
                                    *dp.add(3) = *sp.add(3);
                                    *dp.add(4) = Value::UNDEFINED;
                                    *dp.add(5) = Value::UNDEFINED;
                                }
                                _ => {
                                    for i in 0..INLINE_SLOTS {
                                        *dp.add(i) = if i < count {
                                            *sp.add(i)
                                        } else {
                                            Value::UNDEFINED
                                        };
                                    }
                                }
                            }
                        }
                        id
                    } else {
                        self.gen_new_obj_lit_cold(cur_chunk_idx, site_idx, regs_ptr, src, count)
                    };
                    rset!(ins.dst, Value::from_obj_id(id));
                    continue;
                }
                Op::NewArray => {
                    let v = self.gen_new_array_fast(regs_ptr, ins.a, ins.b as usize);
                    rset!(ins.dst, v);
                    continue;
                }
                Op::GetProp => {
                    let obj = rget!(ins.a);
                    let ic_idx = ins.b as usize;
                    if let Some(oid) = obj.as_obj_id() {
                        let o = unsafe { self.heap.objects.get_unchecked(oid as usize) };
                        if o.kind != ObjKind::Proxy && o.kind != ObjKind::ModuleNamespace {
                            let ic = unsafe { &*prop_ics_ptr.add(ic_idx) };
                            let o_shape = o.shape;
                            if ic.state == 1 && ic.shape_id == o_shape {
                                let slot = ic.slot as usize;
                                let mut last_val = if slot < INLINE_SLOTS {
                                    o.inline_slots[slot]
                                } else {
                                    self.gen_overflow_slot_get_cold(o.overflow, slot)
                                };
                                let mut last_dst = ins.dst;
                                rset!(last_dst, last_val);
                                // Batch consecutive monomorphic `GetProp`s off the same loaded `JsObject`!
                                if last_dst != ins.a {
                                    loop {
                                        let nxt = unsafe { *code_ptr.add(pc) };
                                        if nxt.op == Op::GetProp && nxt.a == ins.a {
                                            let ic2 = unsafe { &*prop_ics_ptr.add(nxt.b as usize) };
                                            if ic2.state == 1
                                                && ic2.shape_id == o_shape
                                                && (ic2.slot as usize) < INLINE_SLOTS
                                            {
                                                last_val = o.inline_slots[ic2.slot as usize];
                                                last_dst = nxt.dst;
                                                rset!(last_dst, last_val);
                                                pc += 1;
                                                if last_dst == ins.a {
                                                    break;
                                                }
                                                continue;
                                            }
                                        }
                                        break;
                                    }
                                }
                                // Fuse `GetProp + JumpIfFalse` (e.g. `if (ev.valid)` filter pipelines!)
                                let nxt = unsafe { *code_ptr.add(pc) };
                                if nxt.op == Op::JumpIfFalse && nxt.dst == last_dst {
                                    if last_val == Value::TRUE {
                                        pc += 1;
                                    } else if last_val == Value::FALSE || last_val.is_nullish() {
                                        let mut target = nxt.get_u32() as usize;
                                        if target <= pc && self.interrupt_word_fast() != 0 {
                                            regs_ptr = self.gen_backedge_interrupt_cold(
                                                stack_base,
                                                cur_gen_oid,
                                                cur_gid,
                                                cur_chunk_idx,
                                                pc as u32,
                                            )?;
                                        }
                                        let t_ins = unsafe { *code_ptr.add(target) };
                                        if t_ins.op == Op::Jump {
                                            let jt = t_ins.get_u32() as usize;
                                            if jt < target {
                                                if self.interrupt_word_fast() != 0 {
                                                    regs_ptr = self.gen_backedge_interrupt_cold(
                                                        stack_base,
                                                        cur_gen_oid,
                                                        cur_gid,
                                                        cur_chunk_idx,
                                                        target as u32,
                                                    )?;
                                                }
                                                if self.heap.alloc_since_gc >= self.gc_threshold {
                                                    regs_ptr = self.gen_backedge_gc_cold(
                                                        cur_gen_oid,
                                                        cur_gid,
                                                    );
                                                }
                                            }
                                            target = jt;
                                        }
                                        pc = target;
                                    }
                                }
                                continue;
                            }
                            if ic.state == 3
                                && ic.shape_id == o_shape
                                && ic.target_shape_id == (self.proto_epoch as u32)
                                && (self.proto_epoch >> 32) == 0
                            {
                                let po = unsafe {
                                    self.heap.objects.get_unchecked(ic.proto_obj as usize)
                                };
                                let slot = ic.slot as usize;
                                let v = if slot < INLINE_SLOTS {
                                    po.inline_slots[slot]
                                } else {
                                    unsafe {
                                        *self
                                            .heap
                                            .overflow_headers
                                            .get_unchecked(po.overflow as usize)
                                            .ptr
                                            .add(slot - INLINE_SLOTS)
                                    }
                                };
                                rset!(ins.dst, v);
                                continue;
                            }
                        }
                    }
                }
                Op::GetLength => {
                    let obj = rget!(ins.a);
                    if let Some(oid) = obj.as_obj_id() {
                        let o = unsafe { self.heap.objects.get_unchecked(oid as usize) };
                        if o.kind == ObjKind::Array && self.heap.array_sparse_lengths.is_empty() {
                            let len = unsafe {
                                self.heap.array_headers.get_unchecked(o.extra as usize).len
                            };
                            rset!(ins.dst, Value::from_int(len as i32));
                            continue;
                        }
                    }
                }
                Op::CallThis => {
                    let callee = rget!(ins.a);
                    let argc = ins.flags as usize;
                    if argc == 1 && callee.bits() == array_push_bits {
                        let this_arg = rget!(ins.b);
                        if let Some(arr_oid) = this_arg.as_obj_id() {
                            let arr_obj =
                                unsafe { self.heap.objects.get_unchecked(arr_oid as usize) };
                            if arr_obj.kind == ObjKind::Array
                                && (arr_obj.flags
                                    & (FLAG_ARGUMENTS
                                        | FLAG_HAS_OWN_META
                                        | FLAG_FROZEN
                                        | FLAG_SEALED
                                        | FLAG_NON_EXTENSIBLE))
                                    == 0
                                && self.heap.array_sparse_lengths.is_empty()
                            {
                                let aid = self
                                    .heap
                                    .ensure_owned_array_id_with_cap(arr_oid, 16)
                                    as usize;
                                let val = rget!(ins.b + 1);
                                let arr = unsafe { self.heap.arrays.get_unchecked_mut(aid) };
                                let len = arr.len();
                                let new_len = if len < arr.capacity() {
                                    unsafe {
                                        arr.as_mut_ptr().add(len).write(val);
                                        arr.set_len(len + 1);
                                        self.heap.array_headers.get_unchecked_mut(aid).len =
                                            len + 1;
                                    }
                                    len + 1
                                } else {
                                    self.gen_array_push_grow_cold(aid, val)
                                };
                                let len_val = Value::from_int(new_len as i32);
                                rset!(ins.dst, len_val);
                                // Fuse `arr.push(x); if (arr.length === limit)` (streaming batch loops!)
                                let n1 = unsafe { *code_ptr.add(pc) };
                                if n1.op == Op::GetLength && rget!(n1.a).bits() == this_arg.bits() {
                                    rset!(n1.dst, len_val);
                                    pc += 1;
                                    let n2 = unsafe { *code_ptr.add(pc) };
                                    if n2.op == Op::StrictEqJumpFalse && n2.dst == n1.dst {
                                        let rhs = rget!(n2.a);
                                        if rhs.is_int() {
                                            if (new_len as i32) != rhs.as_int_unchecked() {
                                                let mut target = n2.b as usize;
                                                if target <= pc && self.interrupt_word_fast() != 0 {
                                                    regs_ptr = self.gen_backedge_interrupt_cold(
                                                        stack_base,
                                                        cur_gen_oid,
                                                        cur_gid,
                                                        cur_chunk_idx,
                                                        pc as u32,
                                                    )?;
                                                }
                                                let t_ins = unsafe { *code_ptr.add(target) };
                                                if t_ins.op == Op::Jump {
                                                    let jt = t_ins.get_u32() as usize;
                                                    if jt < target {
                                                        if self.interrupt_word_fast() != 0 {
                                                            regs_ptr = self
                                                                .gen_backedge_interrupt_cold(
                                                                    stack_base,
                                                                    cur_gen_oid,
                                                                    cur_gid,
                                                                    cur_chunk_idx,
                                                                    target as u32,
                                                                )?;
                                                        }
                                                        if self.heap.alloc_since_gc
                                                            >= self.gc_threshold
                                                        {
                                                            regs_ptr = self.gen_backedge_gc_cold(
                                                                cur_gen_oid,
                                                                cur_gid,
                                                            );
                                                        }
                                                    }
                                                    target = jt;
                                                }
                                                pc = target;
                                            } else {
                                                pc += 1;
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }
                Op::IterNext => {
                    let mut switched = false;
                    'next_child: loop {
                        let iter_val = rget!(ins.a);
                        if ins.flags == 0 && self.call_depth < self.effective_max_call_depth {
                            // Ultra-fast 4-entry direct coroutine link cache (cold miss moved out of hot loop!)
                            let cached = unsafe { *self.gen_child_cache.get_unchecked(cur_gid & 3) };
                            let ce_opt = if cached.parent_gid == cur_gid as u32
                                && cached.child_bits == iter_val.bits()
                            {
                                Some(cached)
                            } else {
                                self.gen_iter_next_cache_miss_cold(cur_gid, iter_val)
                            };
                            if let Some(ce) = ce_opt {
                                let cg_mut = unsafe {
                                    self.heap.generators.get_unchecked_mut(ce.child_gid as usize)
                                };
                                let st = cg_mut.state;
                                if st == GeneratorState::SuspendedYield
                                    || st == GeneratorState::SuspendedStart
                                {
                                    cg_mut.state = GeneratorState::Executing;
                                    let mut child_pc = cg_mut.pc;
                                    let child_ydst = cg_mut.yield_dst as usize;
                                    let frame = GenChainFrame {
                                        gen_oid: cur_gen_oid,
                                        gid: cur_gid as u32,
                                        chunk_idx: cur_chunk_idx as u32,
                                        pc: pc as u32,
                                        iter_val_dst: ins.dst,
                                        iter_done_dst: ins.b,
                                        code_ptr,
                                        prop_ics_ptr,
                                        obj_sites_ptr,
                                        regs_ptr,
                                    };
                                    let slen = self.gen_chain_stack.len();
                                    if slen < self.gen_chain_stack.capacity() {
                                        unsafe {
                                            self.gen_chain_stack
                                                .as_mut_ptr()
                                                .add(slen)
                                                .write(frame);
                                            self.gen_chain_stack.set_len(slen + 1);
                                        }
                                    } else {
                                        self.gen_stack_push_cold(frame);
                                    }
                                    self.call_depth += 1;
                                    let child_rptr = ce.regs_ptr;
                                    if st == GeneratorState::SuspendedYield {
                                        unsafe {
                                            *child_rptr.add(child_ydst) = Value::UNDEFINED;
                                        }
                                    }
                                    cur_gen_oid = ce.child_oid;
                                    cur_gid = ce.child_gid as usize;
                                    cur_chunk_idx = ce.child_chunk as usize;
                                    code_ptr = ce.code_ptr;
                                    prop_ics_ptr = ce.prop_ics_ptr;
                                    obj_sites_ptr = ce.obj_sites_ptr;
                                    regs_ptr = child_rptr;
                                    let first_ins = unsafe { *code_ptr.add(child_pc) };
                                    if first_ins.op == Op::Jump {
                                        let target = first_ins.get_u32() as usize;
                                        if target <= child_pc {
                                            if self.interrupt_word_fast() != 0 {
                                                regs_ptr = self.gen_backedge_interrupt_cold(
                                                    stack_base,
                                                    cur_gen_oid,
                                                    cur_gid,
                                                    cur_chunk_idx,
                                                    child_pc as u32,
                                                )?;
                                            }
                                            if self.heap.alloc_since_gc >= self.gc_threshold {
                                                regs_ptr =
                                                    self.gen_backedge_gc_cold(cur_gen_oid, cur_gid);
                                            }
                                        }
                                        child_pc = target;
                                    }
                                    let next_ins = unsafe { *code_ptr.add(child_pc) };
                                    if next_ins.op == Op::IterNext {
                                        pc = child_pc + 1;
                                        ins = next_ins;
                                        continue 'next_child;
                                    }
                                    pc = child_pc;
                                    switched = true;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                    if switched {
                        continue;
                    }
                }
                Op::Yield => {
                    let yielded = rget!(ins.a);
                    let g_mut = unsafe { self.heap.generators.get_unchecked_mut(cur_gid) };
                    g_mut.pc = pc;
                    g_mut.yield_dst = ins.dst;
                    g_mut.state = GeneratorState::SuspendedYield;
                    if self.gen_chain_stack.len() > stack_base {
                        let parent = unsafe { self.gen_chain_stack.pop().unwrap_unchecked() };
                        self.call_depth -= 1;
                        unsafe {
                            *parent.regs_ptr.add(parent.iter_val_dst as usize) = yielded;
                            *parent.regs_ptr.add(parent.iter_done_dst as usize) = Value::FALSE;
                        }
                        cur_gen_oid = parent.gen_oid;
                        cur_gid = parent.gid as usize;
                        cur_chunk_idx = parent.chunk_idx as usize;
                        let mut next_pc = parent.pc as usize;
                        code_ptr = parent.code_ptr;
                        prop_ics_ptr = parent.prop_ics_ptr;
                        obj_sites_ptr = parent.obj_sites_ptr;
                        regs_ptr = parent.regs_ptr;
                        // Universal `for..of` post-IterNext fusion: since `done` is known `false`,
                        // skip `JumpIfTrue(done)` and absorb following `Move(loop_var, val)`!
                        let n1 = unsafe { *code_ptr.add(next_pc) };
                        if n1.op == Op::JumpIfTrue && n1.dst == parent.iter_done_dst {
                            next_pc += 1;
                            let n2 = unsafe { *code_ptr.add(next_pc) };
                            if n2.op == Op::Move && n2.a == parent.iter_val_dst {
                                rset!(n2.dst, yielded);
                                next_pc += 1;
                            }
                        }
                        pc = next_pc;
                        continue;
                    }
                    self.call_depth -= 1;
                    return Ok(GenStepOut::YieldVal(yielded));
                }
                Op::Return | Op::ReturnUndefined => {
                    let ret_val = if ins.op == Op::Return {
                        rget!(ins.a)
                    } else {
                        Value::UNDEFINED
                    };
                    unsafe { self.heap.generators.get_unchecked_mut(cur_gid) }.clear_state();
                    self.call_depth -= 1;
                    if self.gen_chain_stack.len() > stack_base {
                        let parent = unsafe { self.gen_chain_stack.pop().unwrap_unchecked() };
                        self.gen_child_cache[parent.gid as usize & 3].parent_gid = u32::MAX;
                        unsafe {
                            *parent.regs_ptr.add(parent.iter_val_dst as usize) = Value::UNDEFINED;
                            *parent.regs_ptr.add(parent.iter_done_dst as usize) = Value::TRUE;
                        }
                        cur_gen_oid = parent.gen_oid;
                        cur_gid = parent.gid as usize;
                        cur_chunk_idx = parent.chunk_idx as usize;
                        let mut next_pc = parent.pc as usize;
                        code_ptr = parent.code_ptr;
                        prop_ics_ptr = parent.prop_ics_ptr;
                        obj_sites_ptr = parent.obj_sites_ptr;
                        regs_ptr = parent.regs_ptr;
                        let n1 = unsafe { *code_ptr.add(next_pc) };
                        if n1.op == Op::JumpIfTrue && n1.dst == parent.iter_done_dst {
                            next_pc = n1.get_u32() as usize;
                        }
                        pc = next_pc;
                        continue;
                    }
                    return Ok(GenStepOut::Done(ret_val));
                }
                _ => {}
            }
            // Single shared cold fallthrough for all infrequent opcodes & slow paths
            // (`pc` passed by value and `ins` reloaded inside cold helper -> zero loop-header spills!)
            pc = self.step_simple_gen_cold_op(
                stack_base,
                cur_gen_oid,
                cur_gid,
                cur_chunk_idx,
                pc,
            )?;
            regs_ptr = unsafe {
                self.heap
                    .generators
                    .get_unchecked_mut(cur_gid)
                    .saved_regs
                    .as_mut_ptr()
            };
        }
    }

    /// Ultra-lean resume path for simple sync generators (`SuspendedYield`, `is_simple == true`, `.next(undefined)`).
    #[inline(never)]
    fn resume_sync_gen_next_fast(&mut self, gen_oid: u32, gid: usize) -> Result<GenStepOut, Value> {
        if self.call_depth >= self.effective_max_call_depth {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        if self.interrupt_word_fast() != 0 {
            self.poll_budget_tick_cold()?;
        }
        if let Some(res) = self.try_step_gen_jit(gen_oid, gid, Value::UNDEFINED) {
            return res;
        }
        let (closure_obj, chunk_idx, this_val, start_pc, yield_dst, frame_regs) = {
            let g = &mut self.heap.generators[gid];
            g.state = GeneratorState::Executing;
            (
                g.closure_obj,
                g.chunk_idx as usize,
                g.this_val,
                g.pc,
                g.yield_dst,
                g.saved_regs.len(),
            )
        };
        self.call_depth += 1;
        let base = self.reg_top;
        let needed = base + frame_regs + 4;
        if needed > self.regs.len() {
            self.regs.resize(needed.max(self.regs.len() * 2), Value::UNDEFINED);
        }
        let prev_top = self.reg_top;
        self.reg_top = base + frame_regs;
        {
            let g = &self.heap.generators[gid];
            self.regs[base..base + frame_regs].copy_from_slice(&g.saved_regs);
        }
        if yield_dst != u16::MAX {
            self.regs[base + yield_dst as usize] = Value::UNDEFINED;
        }

        let finally_mark = self.pending_finally_stack.len();

        let handler_mark = self.handlers.len();
        self.active_frames.push(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: start_pc as u32,
            flags: 0,
        });
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(Value::from_obj_id(gen_oid));

        let outcome = self.exec_loop(
            closure_obj,
            chunk_idx,
            base,
            frame_regs,
            this_val,
            &[],
            start_pc,
            Some(gen_oid),
            None,
        );

        if self.pending_finally_stack.len() != finally_mark {
            self.pending_finally_stack.truncate(finally_mark);
        }
        self.temp_roots.truncate(root_mark);
        self.active_frames.pop();
        if self.handlers.len() != handler_mark {
            self.handlers.truncate(handler_mark);
        }
        self.reg_top = prev_top;
        self.call_depth -= 1;

        match outcome {
            Ok(ExecOutcome::YieldedVal(val)) => Ok(GenStepOut::YieldVal(val)),
            Ok(ExecOutcome::YieldedObj(iter_res)) => Ok(GenStepOut::YieldObj(iter_res)),
            Ok(ExecOutcome::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }) => Ok(GenStepOut::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }),
            Ok(ExecOutcome::Returned(ret_val)) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.heap.generators[gid].clear_state();
                Ok(GenStepOut::Done(ret_val))
            }
            Ok(ExecOutcome::CreatedGen(new_oid)) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.heap.generators[gid].clear_state();
                Ok(GenStepOut::YieldObj(Value::from_obj_id(new_oid)))
            }
            Err(err_val) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.heap.generators[gid].clear_state();
                Err(err_val)
            }
        }
    }

    fn resume_generator(
        &mut self,
        this_gen: Value,
        resume: GenResume,
        expect_async: bool,
    ) -> Result<Value, Value> {
        let Some(gen_oid) = this_gen.as_obj_id() else {
            return Err(self.throw_type_error("Method called on incompatible receiver"));
        };
        let obj = self.heap.objects[gen_oid as usize];
        if obj.kind != ObjKind::Generator || obj.extra == NO_EXTRA {
            return Err(self.throw_type_error("Method called on incompatible receiver"));
        }
        let gid = obj.extra as usize;
        if self.heap.generators[gid].is_async != expect_async {
            return Err(self.throw_type_error("Method called on incompatible receiver"));
        }
        match self.resume_generator_core(gen_oid, gid, resume, expect_async)? {
            GenStepOut::YieldVal(v) => Ok(self.make_iter_result(v, false)),
            GenStepOut::YieldObj(obj_res) => Ok(obj_res),
            GenStepOut::Done(v) => Ok(self.make_iter_result(v, true)),
            GenStepOut::SuspendedAwait {
                gen_oid,
                awaited_oid,
            } => Ok(self.finish_suspended_async(gen_oid, awaited_oid)),
        }
    }

    #[inline(never)]
    fn resume_generator_core(
        &mut self,
        gen_oid: u32,
        gid: usize,
        mut resume: GenResume,
        expect_async: bool,
    ) -> Result<GenStepOut, Value> {
        if self.call_depth >= self.effective_max_call_depth {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        if self.interrupt_word_fast() != 0 {
            self.poll_budget_tick_cold()?;
        }

        let state = self.heap.generators[gid].state;
        match state {
            GeneratorState::Executing => {
                return Err(self.throw_type_error("Generator is already running"));
            }
            GeneratorState::Completed => {
                return match resume {
                    GenResume::Next(_) => Ok(GenStepOut::Done(Value::UNDEFINED)),
                    GenResume::Return(v) => {
                        let v = if expect_async { self.await_value(v)? } else { v };
                        Ok(GenStepOut::Done(v))
                    }
                    GenResume::Throw(e) => Err(e),
                };
            }
            GeneratorState::SuspendedStart => match resume {
                GenResume::Return(v) => {
                    self.heap.generators[gid].clear_state();
                    let v = if expect_async { self.await_value(v)? } else { v };
                    return Ok(GenStepOut::Done(v));
                }
                GenResume::Throw(e) => {
                    self.heap.generators[gid].clear_state();
                    return Err(e);
                }
                GenResume::Next(_) => {}
            },
            GeneratorState::SuspendedYield => {}
        }

        if !expect_async {
            if let GenResume::Next(sent_val) = resume {
                if let Some(res) = self.try_step_gen_jit(gen_oid, gid, sent_val) {
                    return res;
                }
            }
        }

        let (
            closure_obj,
            chunk_idx,
            this_val,
            mut start_pc,
            yield_dst,
            frame_regs,
            has_handlers,
            has_upvalues,
            args_obj,
            has_saved_args,
            yield_star_iter,
            yield_star_next,
            yield_star_async,
            yield_star_sync_wrap,
            has_gen_finally,
            async_iter_done_reg,
        ) = {
            let g = &mut self.heap.generators[gid];
            g.state = GeneratorState::Executing;
            let done_reg = g.async_iter_done_reg;
            g.async_iter_done_reg = ASYNC_SUSPEND_AWAIT;
            (
                g.closure_obj,
                g.chunk_idx as usize,
                g.this_val,
                g.pc,
                g.yield_dst,
                g.saved_regs.len(),
                !g.saved_handlers.is_empty(),
                !g.saved_upvalues.is_empty(),
                g.args_obj,
                !g.saved_args.is_empty(),
                g.yield_star_iter.take(),
                g.yield_star_next.take(),
                g.yield_star_async,
                g.yield_star_sync_wrap,
                !g.pending_finally_stack.is_empty(),
                done_reg,
            )
        };

        self.call_depth += 1;
        let base = self.reg_top;
        let needed = base + frame_regs + 4;
        if needed > self.regs.len() {
            self.regs.resize(needed.max(self.regs.len() * 2), Value::UNDEFINED);
        }
        let prev_top = self.reg_top;
        self.reg_top = base + frame_regs;
        {
            let g = &mut self.heap.generators[gid];
            self.regs[base..base + frame_regs].copy_from_slice(&g.saved_regs);
            // Keep `g.saved_regs` allocated capacity for zero-alloc reuse on next yield!
            g.saved_regs.clear();
        }
        if has_upvalues {
            let saved_upvalues = std::mem::take(&mut self.heap.generators[gid].saved_upvalues);
            self.restore_open_upvalues(base, &saved_upvalues);
        }

        let finally_mark = self.pending_finally_stack.len();
        if has_gen_finally {
            let depth = self.call_depth;
            let g = &mut self.heap.generators[gid];
            for mut pf in g.pending_finally_stack.drain(..) {
                pf.frame_depth = depth;
                self.pending_finally_stack.push(pf);
            }
        }

        let handler_mark = self.handlers.len();
        if has_handlers {
            let depth = self.call_depth;
            let with_len = self.with_stack.len() as u32;
            let g = &mut self.heap.generators[gid];
            for &(err_reg, catch_pc, finally_pc) in &g.saved_handlers {
                self.handlers.push(ExceptionHandler {
                    frame_depth: depth,
                    base,
                    err_reg,
                    catch_pc,
                    finally_pc,
                    with_len,
                });
            }
            g.saved_handlers.clear();
        }

        self.active_frames.push(CallFrame {
            this_val,
            closure_obj,
            chunk_idx: chunk_idx as u32,
            pc: start_pc as u32,
            flags: 0,
        });
        let root_mark = self.temp_roots.len();
        let this_gen = Value::from_obj_id(gen_oid);
        self.temp_roots.push(this_gen);
        if let Some(aoid) = args_obj {
            self.temp_roots.push(Value::from_obj_id(aoid));
        }
        let saved_args_owned: Vec<Value>;
        let saved_args_slice: &[Value] = if has_saved_args {
            saved_args_owned = self.heap.generators[gid].saved_args.clone();
            self.temp_roots.extend_from_slice(&saved_args_owned);
            &saved_args_owned
        } else {
            &[]
        };
        if let Some(ys_iter) = yield_star_iter {
            self.temp_roots.push(ys_iter);
        }
        if let Some(ys_next) = yield_star_next {
            self.temp_roots.push(ys_next);
        }
        match resume {
            GenResume::Next(v) | GenResume::Return(v) | GenResume::Throw(v) => {
                if !v.is_undefined() {
                    self.temp_roots.push(v);
                }
            }
        }

        let mut early_outcome: Option<Result<ExecOutcome, Value>> = None;

        if let Some(inner_iter) = yield_star_iter {
            let step = if yield_star_async {
                let nm = yield_star_next.unwrap_or(Value::UNDEFINED);
                self.step_async_yield_star(inner_iter, nm, yield_star_sync_wrap, resume)
            } else {
                self.step_yield_star(inner_iter, resume)
            };
            match step {
                Ok(YieldStarStep::Yield(val_or_res)) => {
                    self.save_generator_suspension(
                        gen_oid,
                        base,
                        frame_regs,
                        start_pc,
                        yield_dst,
                        args_obj,
                        Some(inner_iter),
                        yield_star_next,
                        yield_star_async,
                        yield_star_sync_wrap,
                    );
                    let out = if yield_star_async {
                        ExecOutcome::YieldedVal(val_or_res)
                    } else {
                        ExecOutcome::YieldedObj(val_or_res)
                    };
                    early_outcome = Some(Ok(out));
                }
                Ok(YieldStarStep::Done(val)) => {
                    self.regs[base + yield_dst as usize] = val;
                }
                Ok(YieldStarStep::Return(val)) => {
                    if let Some(fin_pc) = self.unwind_return(val) {
                        start_pc = fin_pc;
                    } else {
                        early_outcome = Some(Ok(ExecOutcome::Returned(val)));
                    }
                }
                Err(err_val) => {
                    if let Some(catch_pc) = self.unwind_local(err_val) {
                        start_pc = catch_pc;
                    } else {
                        early_outcome = Some(Err(err_val));
                    }
                }
            }
        } else if state == GeneratorState::SuspendedYield {
            if expect_async {
                if let GenResume::Return(v) = resume {
                    match self.await_value(v) {
                        Ok(awaited) => resume = GenResume::Return(awaited),
                        Err(e) => resume = GenResume::Throw(e),
                    }
                }
            }
            match resume {
                GenResume::Next(v) => {
                    if async_iter_done_reg == ASYNC_SUSPEND_ITER_CLOSE {
                        // Async `IterClose` resolved; check object requirement per ECMA-262 if non-abrupt
                        if !v.is_obj() {
                            let err = self.throw_type_error("Iterator result is not an object");
                            if let Some(next_pc) = self.unwind_local(err) {
                                start_pc = next_pc;
                            } else {
                                early_outcome = Some(Err(err));
                            }
                        }
                    } else if async_iter_done_reg != ASYNC_SUSPEND_AWAIT {
                        // Async `IterNext` resolved with `{ value, done }`
                        match self.unpack_async_iter_result(v) {
                            Ok(AsyncIterRes::Done) => {
                                self.regs[base + yield_dst as usize] = Value::UNDEFINED;
                                self.regs[base + async_iter_done_reg as usize] = Value::TRUE;
                            }
                            Ok(AsyncIterRes::Value(item_val)) => {
                                self.regs[base + yield_dst as usize] = item_val;
                                self.regs[base + async_iter_done_reg as usize] = Value::FALSE;
                            }
                            Ok(AsyncIterRes::SuspendValue(v_prom_oid)) => {
                                self.regs[base + async_iter_done_reg as usize] = Value::FALSE;
                                self.save_generator_suspension(
                                    gen_oid,
                                    base,
                                    frame_regs,
                                    start_pc,
                                    yield_dst,
                                    args_obj,
                                    None,
                                    None,
                                    false,
                                    false,
                                );
                                early_outcome = Some(Ok(ExecOutcome::SuspendedAwait {
                                    gen_oid,
                                    awaited_oid: v_prom_oid,
                                }));
                            }
                            Err(err_val) => {
                                if let Some(next_pc) = self.unwind_local(err_val) {
                                    start_pc = next_pc;
                                } else {
                                    early_outcome = Some(Err(err_val));
                                }
                            }
                        }
                    } else if yield_dst != u16::MAX {
                        self.regs[base + yield_dst as usize] = v;
                    }
                }
                GenResume::Throw(err_val) => {
                    if let Some(next_pc) = self.unwind_local(err_val) {
                        start_pc = next_pc;
                    } else {
                        early_outcome = Some(Err(err_val));
                    }
                }
                GenResume::Return(ret_val) => {
                    if let Some(fin_pc) = self.unwind_return(ret_val) {
                        start_pc = fin_pc;
                    } else {
                        early_outcome = Some(Ok(ExecOutcome::Returned(ret_val)));
                    }
                }
            }
        }

        let outcome = match early_outcome {
            Some(o) => o,
            None => self.exec_loop(
                closure_obj,
                chunk_idx,
                base,
                frame_regs,
                this_val,
                saved_args_slice,
                start_pc,
                Some(gen_oid),
                args_obj,
            ),
        };

        if self.pending_finally_stack.len() != finally_mark {
            self.pending_finally_stack.truncate(finally_mark);
        }
        if self.temp_roots.len() != root_mark {
            self.temp_roots.truncate(root_mark);
        }
        self.active_frames.pop();
        if self.handlers.len() != handler_mark {
            self.handlers.truncate(handler_mark);
        }

        match outcome {
            Ok(ExecOutcome::YieldedVal(val)) => {
                // Frame was already snapshotted & open upvalues saved/closed by save_generator_suspension
                self.reg_top = prev_top;
                self.call_depth -= 1;
                Ok(GenStepOut::YieldVal(val))
            }
            Ok(ExecOutcome::YieldedObj(iter_res)) => {
                self.reg_top = prev_top;
                self.call_depth -= 1;
                Ok(GenStepOut::YieldObj(iter_res))
            }
            Ok(ExecOutcome::SuspendedAwait {
                gen_oid,
                awaited_oid,
            }) => {
                self.reg_top = prev_top;
                self.call_depth -= 1;
                Ok(GenStepOut::SuspendedAwait {
                    gen_oid,
                    awaited_oid,
                })
            }
            Ok(ExecOutcome::Returned(ret_val)) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.reg_top = prev_top;
                self.call_depth -= 1;
                self.heap.generators[gid].clear_state();
                Ok(GenStepOut::Done(ret_val))
            }
            Ok(ExecOutcome::CreatedGen(new_oid)) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.reg_top = prev_top;
                self.call_depth -= 1;
                self.heap.generators[gid].clear_state();
                Ok(GenStepOut::YieldObj(Value::from_obj_id(new_oid)))
            }
            Err(err_val) => {
                if !self.open_upvalues.is_empty() {
                    self.close_upvalues_from(base);
                }
                self.reg_top = prev_top;
                self.call_depth -= 1;
                self.heap.generators[gid].clear_state();
                Err(err_val)
            }
        }
    }

    fn set_method_fn_name(&mut self, fn_oid: u32, key_display: &str, kind: u8) {
        let prefix = match kind {
            1 => "get ",
            2 => "set ",
            _ => "",
        };
        let full = format!("{prefix}{key_display}");
        let sid = self.heap.alloc_string(full);
        self.heap
            .set_own_prop(fn_oid, atoms::NAME, Value::from_str_id(sid));
        builtins::set_prop_attrs(self, fn_oid, atoms::NAME, false, false, true);
    }

    fn to_property_key_val(&mut self, v: Value) -> Result<Value, Value> {
        if v.is_int() || v.is_str() || v.is_sym() {
            return Ok(v);
        }
        let mut prim = v;
        if prim.is_obj() {
            if let Some(tp_id) = self.well_known_symbol_id("toPrimitive") {
                let tp_atom = self.symbol_key_atom(tp_id);
                if let Some(tp_fn) = self.get_method_val(prim, tp_atom)? {
                    let hint = Value::from_str_id(self.heap.alloc_str("string"));
                    let res = self.call_value(tp_fn, prim, &[hint])?;
                    if res.is_obj() {
                        return Err(self.throw_type_error("Cannot convert object to primitive value"));
                    }
                    prim = res;
                }
            }
            if prim.is_obj() {
                if let Some(ts_fn) = self.get_method_val(prim, atoms::TO_STRING)? {
                    let res = self.call_value(ts_fn, prim, &[])?;
                    if !res.is_obj() {
                        prim = res;
                    }
                }
            }
            if prim.is_obj() {
                if let Some(vo_fn) = self.get_method_val(prim, atoms::VALUE_OF)? {
                    let res = self.call_value(vo_fn, prim, &[])?;
                    if !res.is_obj() {
                        prim = res;
                    }
                }
            }
            if prim.is_obj() {
                return Err(self.throw_type_error("Cannot convert object to primitive value"));
            }
        }
        if prim.is_sym() {
            return Ok(prim);
        }
        let s = self.val_to_rust_string(prim);
        let sid = self.heap.alloc_string(s);
        Ok(Value::from_str_id(sid))
    }

    fn get_prop_with_receiver(
        &mut self,
        lookup_val: Value,
        receiver: Value,
        atom: Atom,
    ) -> Result<Value, Value> {
        if lookup_val.is_nullish() {
            let prop_name = self.interner.resolve(atom).to_owned();
            return Err(self.throw_type_error(format!(
                "Cannot read properties of {} (reading '{prop_name}')",
                if lookup_val.is_null() { "null" } else { "undefined" }
            )));
        }
        let Some(start_oid) = lookup_val.as_obj_id() else {
            return self.get_prop_atom_val(lookup_val, atom);
        };
        let mut cur = start_oid;
        let mut depth = 0usize;
        while cur != INVALID_OBJ && depth < 64 {
            let obj = self.heap.objects[cur as usize];
            if obj.kind == ObjKind::Proxy {
                let kv = self.atom_to_str_val(atom);
                return crate::proxy_reflect::proxy_get_normalized(self, cur, kv, receiver);
            }
            if let Some(acc) = self.heap.accessors.get(&(cur, atom)).cloned() {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, receiver, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            if let Some(v) = self.heap.get_own_prop(cur, atom) {
                return Ok(v);
            }
            if obj.kind == ObjKind::Array {
                let s = self.interner.resolve(atom);
                if let Ok(idx) = s.parse::<usize>() {
                    let arr = &self.heap.arrays[obj.extra as usize];
                    if idx < arr.len() && arr[idx] != Value::EMPTY {
                        return Ok(arr[idx]);
                    }
                }
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        Ok(Value::UNDEFINED)
    }

    pub(crate) fn define_method_on_obj(
        &mut self,
        oid: u32,
        atom: Atom,
        sym_display: Option<&str>,
        func: Value,
        flags: u8,
    ) -> Result<(), Value> {
        let kind = flags & 3;
        let non_enum = (flags & 4) != 0;
        let o_flags = self.heap.objects[oid as usize].flags;
        let o_kind = self.heap.objects[oid as usize].kind;
        if atom == atoms::PROTOTYPE
            && o_kind == ObjKind::Closure
            && self.heap.get_own_prop(oid, atoms::PROTOTYPE).is_some()
            && !matches!(builtins::get_prop_attrs(self, oid, atoms::PROTOTYPE), Some((_, _, true)))
        {
            return Err(self.throw_type_error("Cannot redefine property: prototype"));
        }
        if (o_flags & FLAG_HAS_OWN_META) != 0
            && matches!(builtins::get_prop_attrs(self, oid, atom), Some((_, _, false)))
        {
            let name = self.interner.resolve(atom).to_owned();
            return Err(self.throw_type_error(format!("Cannot redefine property: {name}")));
        }
        self.note_proto_mutation(oid);
        let is_priv = self.interner.resolve(atom).starts_with("__kodra_priv_");
        if let Some(fn_oid) = func.as_obj_id() {
            let fn_obj = self.heap.objects[fn_oid as usize];
            if fn_obj.kind == ObjKind::Closure {
                self.heap.closures[fn_obj.extra as usize].home_proto = oid;
                self.heap.mark_card_dirty(fn_oid);
                self.closures_home_proto_dirty = true;
                let key_display = if let Some(d) = sym_display {
                    d.to_owned()
                } else {
                    let raw = self.interner.resolve(atom);
                    if let Some(rest) = raw.strip_prefix("__kodra_priv_") {
                        if let Some(pos) = rest.find('_') {
                            format!("#{}", &rest[pos + 1..])
                        } else {
                            raw.to_owned()
                        }
                    } else {
                        raw.to_owned()
                    }
                };
                self.set_method_fn_name(fn_oid, &key_display, kind);
            }
        }
        match kind {
            0 => {
                let has_meta = (self.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META) != 0;
                if has_meta && self.heap.remove_accessor(oid, atom).is_some() {
                    self.heap.maybe_clear_obj_accessor(oid);
                }
                self.heap.set_own_prop(oid, atom, func);
                if is_priv {
                    builtins::set_prop_attrs(self, oid, atom, false, false, true);
                } else if non_enum {
                    builtins::set_prop_attrs(self, oid, atom, true, false, true);
                } else if has_meta {
                    builtins::set_prop_attrs(self, oid, atom, true, true, true);
                }
            }
            1 => {
                builtins::record_key_order_for_accessor(self, oid, atom);
                self.heap.delete_own_prop(oid, atom);
                self.heap.set_accessor_getter(oid, atom, func);
                if oid == self.heap.array_proto || oid == self.heap.object_proto {
                    self.array_or_obj_proto_has_accessor = true;
                }
                builtins::set_prop_attrs(self, oid, atom, false, !non_enum, true);
            }
            2 => {
                builtins::record_key_order_for_accessor(self, oid, atom);
                self.heap.delete_own_prop(oid, atom);
                self.heap.set_accessor_setter(oid, atom, func);
                if oid == self.heap.array_proto || oid == self.heap.object_proto {
                    self.array_or_obj_proto_has_accessor = true;
                }
                builtins::set_prop_attrs(self, oid, atom, false, !non_enum, true);
            }
            _ => {}
        }
        Ok(())
    }

    fn to_prop_key_for_method(&mut self, key: Value) -> Result<(Atom, Option<String>), Value> {
        let mut prim = key;
        if prim.is_obj() {
            if let Some(tp_id) = self.well_known_symbol_id("toPrimitive") {
                let tp_atom = self.symbol_key_atom(tp_id);
                if let Some(tp_fn) = self.get_method_val(prim, tp_atom)? {
                    let hint = Value::from_str_id(self.heap.alloc_str("string"));
                    let res = self.call_value(tp_fn, prim, &[hint])?;
                    if res.is_obj() {
                        return Err(self.throw_type_error("Cannot convert object to primitive value"));
                    }
                    prim = res;
                }
            }
            if prim.is_obj() {
                if let Some(ts_fn) = self.get_method_val(prim, atoms::TO_STRING)? {
                    let res = self.call_value(ts_fn, prim, &[])?;
                    if !res.is_obj() {
                        prim = res;
                    }
                }
            }
            if prim.is_obj() {
                if let Some(vo_fn) = self.get_method_val(prim, atoms::VALUE_OF)? {
                    let res = self.call_value(vo_fn, prim, &[])?;
                    if !res.is_obj() {
                        prim = res;
                    }
                }
            }
            if prim.is_obj() {
                return Err(self.throw_type_error("Cannot convert object to primitive value"));
            }
        }
        if let Some(sym_id) = prim.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            let display = match self
                .heap
                .symbols
                .get(sym_id as usize)
                .and_then(|d| d.as_deref())
            {
                Some(d) => format!("[{d}]"),
                None => String::new(),
            };
            return Ok((atom, Some(display)));
        }
        if let Some(sid) = prim.as_str_id() {
            return Ok((self.str_id_to_atom(sid), None));
        }
        let s = self.val_to_rust_string(prim);
        let atom = self.interner.intern(&s);
        Ok((atom, None))
    }

    pub(crate) fn define_computed_method(
        &mut self,
        obj_val: Value,
        key_val: Value,
        val: Value,
        flags: u8,
    ) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot define property on non-object"));
        };
        let (atom, sym_display) = self.to_prop_key_for_method(key_val)?;
        self.define_method_on_obj(oid, atom, sym_display.as_deref(), val, flags)?;
        Ok(())
    }

    pub(crate) fn eval_instanceof(&mut self, lhs: Value, rhs: Value) -> Result<bool, Value> {
        let Some(roid) = rhs.as_obj_id() else {
            return Err(self.throw_type_error("Right-hand side of 'instanceof' is not an object"));
        };
        // ES6 §12.10.4 InstanceofOperator: check `[Symbol.hasInstance]` first!
        if let Some(sym_id) = self.well_known_symbol_id("hasInstance") {
            let sym_atom = self.symbol_key_atom(sym_id);
            let has_inst = if self.heap.objects[roid as usize].kind == ObjKind::Proxy {
                crate::proxy_reflect::proxy_get_normalized(
                    self,
                    roid,
                    Value::from_sym_id(sym_id),
                    rhs,
                )?
            } else if let Some(acc) = self.find_accessor(roid, sym_atom) {
                if let Some(getter) = acc.getter {
                    self.call_value(getter, rhs, &[])?
                } else {
                    Value::UNDEFINED
                }
            } else {
                self.heap
                    .get_prop_chain(roid, sym_atom)
                    .map(|(v, _, _)| v)
                    .unwrap_or(Value::UNDEFINED)
            };
            if !has_inst.is_nullish() {
                let res = self.call_value(has_inst, rhs, &[lhs])?;
                return Ok(self.is_truthy(res));
            }
        }
        // Unwrap BoundFn target chain and verify RHS is callable
        let mut target_oid = roid;
        let mut unwrap_depth = 0;
        loop {
            let kind = self.heap.objects[target_oid as usize].kind;
            match kind {
                ObjKind::BoundFn if unwrap_depth < 64 => {
                    let next = self.heap.bound_fns[self.heap.objects[target_oid as usize].extra as usize].target;
                    if next == INVALID_OBJ {
                        return Err(self.throw_type_error("Right-hand side of 'instanceof' is not callable"));
                    }
                    target_oid = next;
                    unwrap_depth += 1;
                }
                ObjKind::Closure | ObjKind::NativeFn => break,
                _ => {
                    return Err(self.throw_type_error("Right-hand side of 'instanceof' is not callable"));
                }
            }
        }
        let Some(loid) = lhs.as_obj_id() else {
            return Ok(false);
        };
        let proto_val = if let Some(acc) = self.find_accessor(target_oid, atoms::PROTOTYPE) {
            if let Some(getter) = acc.getter {
                self.call_value(getter, Value::from_obj_id(target_oid), &[])?
            } else {
                Value::UNDEFINED
            }
        } else {
            self.heap
                .get_prop_chain(target_oid, atoms::PROTOTYPE)
                .map(|(v, _, _)| v)
                .unwrap_or(Value::UNDEFINED)
        };
        let Some(target_proto) = proto_val.as_obj_id() else {
            return Err(self.throw_type_error("Function has non-object prototype in instanceof check"));
        };
        let mut cur = if self.heap.objects[loid as usize].kind == ObjKind::Proxy {
            crate::proxy_reflect::proxy_get_proto(self, loid)?.as_obj_id().unwrap_or(INVALID_OBJ)
        } else {
            self.heap.get_proto(loid)
        };
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            if cur == target_proto {
                return Ok(true);
            }
            cur = if self.heap.objects[cur as usize].kind == ObjKind::Proxy {
                crate::proxy_reflect::proxy_get_proto(self, cur)?.as_obj_id().unwrap_or(INVALID_OBJ)
            } else {
                self.heap.get_proto(cur)
            };
            depth += 1;
        }
        Ok(false)
    }

    #[inline]
    fn proto_iter_overridden(
        &self,
        proto: u32,
        orig_iter: Option<Value>,
        sym_atom: Option<Atom>,
    ) -> bool {
        let Some(sa) = sym_atom else {
            return false;
        };
        if proto == INVALID_OBJ {
            return false;
        }
        if !self.heap.accessors.is_empty() && self.heap.accessors.contains_key(&(proto, sa)) {
            return true;
        }
        let cur = self.heap.get_own_prop(proto, sa);
        match orig_iter {
            Some(expected) => cur != Some(expected),
            None => cur.is_some(),
        }
    }

    /// Fast O(1) check that a sync `ObjKind::Generator` uses unmodified `%GeneratorPrototype%.next`
    /// with no own or intermediate-prototype `next` override or accessor (3-compare cached hit!).
    #[inline(always)]
    fn is_native_sync_generator_next(&mut self, iter_oid: u32) -> Option<usize> {
        let (kind, extra, slot_len, flags, shape) = {
            let obj = &self.heap.objects[iter_oid as usize];
            (obj.kind, obj.extra, obj.slot_len, obj.flags, obj.shape)
        };
        if kind != ObjKind::Generator
            || extra == NO_EXTRA
            || slot_len != 0
            || (flags & FLAG_HAS_OWN_META) != 0
        {
            return None;
        }
        let gid = extra as usize;
        let g = &self.heap.generators[gid];
        if g.cached_clean_shape == shape && g.cached_clean_epoch == self.proto_epoch {
            return Some(gid);
        }
        self.verify_native_sync_generator_next_cold(gid, shape)
    }

    #[cold]
    fn verify_native_sync_generator_next_cold(&mut self, gid: usize, shape: u32) -> Option<usize> {
        if self.heap.generators[gid].is_async {
            return None;
        }
        let gen_proto = self.heap.generator_proto;
        if gen_proto == INVALID_OBJ {
            return None;
        }
        let p1 = self.heap.shapes.get(shape).proto;
        if p1 != gen_proto {
            if p1 == INVALID_OBJ {
                return None;
            }
            let p1_obj = &self.heap.objects[p1 as usize];
            if p1_obj.slot_len != 0
                || (p1_obj.flags & FLAG_HAS_OWN_META) != 0
                || self.heap.shapes.get(p1_obj.shape).proto != gen_proto
            {
                return None;
            }
        }
        if self.proto_epoch != self.gen_next_clean_epoch {
            if self.heap.get_own_prop(gen_proto, atoms::NEXT) != self.orig_gen_next
                || self.heap.accessors.contains_key(&(gen_proto, atoms::NEXT))
            {
                return None;
            }
            self.gen_next_clean_epoch = self.proto_epoch;
        }
        let g = &mut self.heap.generators[gid];
        g.cached_clean_shape = shape;
        g.cached_clean_epoch = self.proto_epoch;
        Some(gid)
    }

    /// ES6 §7.4.1 `GetIterator`: fast path for unmodified native iterables, full `[Symbol.iterator]`
    /// protocol for custom JS iterables, subclasses, and overridden iterators.
    pub fn iter_init(&mut self, iterable: Value) -> Result<Value, Value> {
        if iterable.is_nullish() {
            return Err(self.throw_type_error("Value is not iterable"));
        }

        let sym_iter_atom = self.sym_iter_atom.or_else(|| {
            self.well_known_symbol_id("iterator")
                .map(|id| self.symbol_key_atom(id))
        });

        if let Some(oid) = iterable.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            let has_own_override = (o.slot_len > 0 || !self.heap.accessors.is_empty())
                && sym_iter_atom.is_some_and(|sa| {
                    self.heap.get_own_prop(oid, sa).is_some()
                        || (!self.heap.accessors.is_empty()
                            && self.heap.accessors.contains_key(&(oid, sa)))
                });
            if !has_own_override {
                let proto = self.heap.get_proto(oid);
                match o.kind {
                    ObjKind::Generator
                        if o.extra != NO_EXTRA
                            && (o.flags & FLAG_HAS_OWN_META) == 0
                            && !self.heap.generators[o.extra as usize].is_async
                            && self.heap.generator_proto != INVALID_OBJ
                            && self.heap.iterator_proto != INVALID_OBJ =>
                    {
                        let gen_proto = self.heap.generator_proto;
                        let chain_ok = proto == gen_proto
                            || (proto != INVALID_OBJ
                                && self.heap.objects[proto as usize].slot_len == 0
                                && (self.heap.objects[proto as usize].flags & FLAG_HAS_OWN_META) == 0
                                && self.heap.get_proto(proto) == gen_proto);
                        if chain_ok
                            && self.heap.get_proto(gen_proto) == self.heap.iterator_proto
                            && sym_iter_atom.is_none_or(|sa| {
                                self.heap.get_own_prop(gen_proto, sa).is_none()
                                    && !self.heap.accessors.contains_key(&(gen_proto, sa))
                            })
                            && !self.proto_iter_overridden(
                                self.heap.iterator_proto,
                                self.orig_iter_proto_iter,
                                sym_iter_atom,
                            )
                        {
                            return Ok(iterable);
                        }
                    }
                    ObjKind::Array
                        if proto == self.heap.array_proto
                            && self.array_iter_clean_epoch == self.proto_epoch
                            && !self.proto_iter_overridden(
                                self.heap.array_proto,
                                self.orig_array_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        return Ok(Value::from_obj_id(self.heap.alloc_iter(IterKind::Array {
                            aid: o.extra,
                            oid,
                        })));
                    }
                    ObjKind::Map
                        if proto == self.heap.map_proto
                            && !self.proto_iter_overridden(
                                self.heap.map_proto,
                                self.orig_map_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        return Ok(Value::from_obj_id(self.heap.alloc_iter(IterKind::Map(o.extra))));
                    }
                    ObjKind::Set
                        if proto == self.heap.set_proto
                            && !self.proto_iter_overridden(
                                self.heap.set_proto,
                                self.orig_set_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        return Ok(Value::from_obj_id(self.heap.alloc_iter(IterKind::Set(o.extra))));
                    }
                    ObjKind::Iterator
                        if self.heap.iterator_proto == INVALID_OBJ
                            || (proto == self.heap.iterator_proto
                                && !self.proto_iter_overridden(
                                    self.heap.iterator_proto,
                                    self.orig_iter_proto_iter,
                                    sym_iter_atom,
                                )) =>
                    {
                        return Ok(iterable);
                    }
                    _ => {}
                }
            }
        } else if let Some(sid) = iterable.as_str_id() {
            if !self.proto_iter_overridden(
                self.heap.string_proto,
                self.orig_string_iter,
                sym_iter_atom,
            ) {
                return Ok(Value::from_obj_id(self.heap.alloc_iter(IterKind::String(sid))));
            }
        }

        if let Some(sym_atom) = sym_iter_atom {
            let method = if let Some(oid) = iterable.as_obj_id() {
                if let Some(acc) = self.find_accessor(oid, sym_atom) {
                    if let Some(getter) = acc.getter {
                        self.call_value(getter, iterable, &[])?
                    } else {
                        Value::UNDEFINED
                    }
                } else {
                    self.heap
                        .get_prop_chain(oid, sym_atom)
                        .map(|(v, _, _)| v)
                        .unwrap_or(Value::UNDEFINED)
                }
            } else {
                self.get_prim_prop(iterable, sym_atom)?
            };
            if method.is_nullish() {
                return Err(self.throw_type_error("Value is not iterable"));
            }
            let is_callable = method.as_obj_id().is_some_and(|foid| {
                matches!(
                    self.heap.objects[foid as usize].kind,
                    ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
                )
            });
            if !is_callable {
                return Err(
                    self.throw_type_error("Result of the Symbol.iterator method is not a function")
                );
            }
            let iter = self.call_value(method, iterable, &[])?;
            if !iter.is_obj() {
                return Err(
                    self.throw_type_error("Result of the Symbol.iterator method is not an object")
                );
            }
            return Ok(iter);
        }

        if let Some(oid) = iterable.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            if o.kind == ObjKind::Iterator {
                return Ok(iterable);
            }
            if o.kind == ObjKind::Plain && (o.flags & FLAG_ARGUMENTS) != 0 {
                return arguments_values_iter(self, iterable, &[]);
            }
        }
        Err(self.throw_type_error("Value is not iterable"))
    }

    /// ES6 §7.4.5 `IteratorStep`: fast path for native `ObjKind::Iterator`, full `.next()` protocol
    /// for custom JS iterators.
    pub fn iter_next(&mut self, iter_val: Value) -> Result<(Value, bool), Value> {
        let Some(iter_oid) = iter_val.as_obj_id() else {
            return Err(self.throw_type_error("Iterator is not an object"));
        };
        let iter_obj = self.heap.objects[iter_oid as usize];
        if iter_obj.kind == ObjKind::Generator {
            if let Some(gid) = self.is_native_sync_generator_next(iter_oid) {
                let (is_simple, g_state, g_chunk) = {
                    let g = &self.heap.generators[gid];
                    (g.is_simple, g.state, g.chunk_idx as usize)
                };
                let step = if is_simple
                    && matches!(
                        g_state,
                        GeneratorState::SuspendedYield | GeneratorState::SuspendedStart
                    )
                    && self.is_chunk_fast_gen(g_chunk)
                {
                    self.step_simple_gen_chain(iter_oid, gid)?
                } else if is_simple && g_state == GeneratorState::SuspendedYield {
                    self.resume_sync_gen_next_fast(iter_oid, gid)?
                } else {
                    self.resume_generator_core(
                        iter_oid,
                        gid,
                        GenResume::Next(Value::UNDEFINED),
                        false,
                    )?
                };
                return match step {
                    GenStepOut::YieldVal(val) => Ok((val, false)),
                    GenStepOut::Done(_) => Ok((Value::UNDEFINED, true)),
                    GenStepOut::YieldObj(res_obj) => {
                        // Forwarded `{ value, done: false }` from sync `yield*`
                        let val = self.get_prop_atom_val(res_obj, atoms::VALUE)?;
                        Ok((val, false))
                    }
                    GenStepOut::SuspendedAwait { .. } => Ok((Value::UNDEFINED, true)),
                };
            }
        }
        if iter_obj.kind == ObjKind::Iterator {
            let has_own_next = iter_obj.slot_len > 0
                && self.heap.get_own_prop(iter_oid, atoms::NEXT).is_some();
            let has_acc_next = !self.heap.accessors.is_empty()
                && self.heap.accessors.contains_key(&(iter_oid, atoms::NEXT));
            let is_arr_iter = matches!(
                self.heap.iters[iter_obj.extra as usize].kind,
                IterKind::Array { .. }
            );
            let proto_next_ok = !is_arr_iter || self.array_iter_clean_epoch == self.proto_epoch;
            if !has_own_next && !has_acc_next && proto_next_ok {
                return self.step_iterator(iter_obj.extra as usize);
            }
        }

        let next_fn = if let Some(acc) = self.find_accessor(iter_oid, atoms::NEXT) {
            if let Some(getter) = acc.getter {
                self.call_value(getter, iter_val, &[])?
            } else {
                Value::UNDEFINED
            }
        } else {
            self.heap
                .get_prop_chain(iter_oid, atoms::NEXT)
                .map(|(v, _, _)| v)
                .unwrap_or(Value::UNDEFINED)
        };
        let result = self.call_value(next_fn, iter_val, &[])?;
        let Some(res_oid) = result.as_obj_id() else {
            return Err(self.throw_type_error("Iterator result is not an object"));
        };

        let root_mark = self.temp_roots.len();
        self.temp_roots.push(result);

        let done_res = if let Some(acc) = self.find_accessor(res_oid, atoms::DONE) {
            if let Some(getter) = acc.getter {
                self.call_value(getter, result, &[])
            } else {
                Ok(Value::UNDEFINED)
            }
        } else {
            Ok(self
                .heap
                .get_prop_chain(res_oid, atoms::DONE)
                .map(|(v, _, _)| v)
                .unwrap_or(Value::UNDEFINED))
        };
        let done_val = match done_res {
            Ok(v) => v,
            Err(e) => {
                self.temp_roots.truncate(root_mark);
                return Err(e);
            }
        };
        if self.is_truthy(done_val) {
            self.temp_roots.truncate(root_mark);
            return Ok((Value::UNDEFINED, true));
        }

        let val_res = if let Some(acc) = self.find_accessor(res_oid, atoms::VALUE) {
            if let Some(getter) = acc.getter {
                self.call_value(getter, result, &[])
            } else {
                Ok(Value::UNDEFINED)
            }
        } else {
            Ok(self
                .heap
                .get_prop_chain(res_oid, atoms::VALUE)
                .map(|(v, _, _)| v)
                .unwrap_or(Value::UNDEFINED))
        };
        self.temp_roots.truncate(root_mark);
        let val = val_res?;
        Ok((val, false))
    }

    fn drain_iterator_rooted(&mut self, iter_val: Value) -> Result<Vec<Value>, Value> {
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(iter_val);
        let items_start = self.temp_roots.len();
        loop {
            match self.iter_next(iter_val) {
                Ok((val, done)) => {
                    if done {
                        break;
                    }
                    self.temp_roots.push(val);
                }
                Err(e) => {
                    self.temp_roots.truncate(root_mark);
                    return Err(e);
                }
            }
        }
        let out = self.temp_roots[items_start..].to_vec();
        self.temp_roots.truncate(root_mark);
        Ok(out)
    }

    /// Strict ES6 iterable collection (used by `[...x]`, `fn(...x)`, `new Fn(...x)`).
    pub fn collect_strict_iterable(&mut self, val: Value) -> Result<Vec<Value>, Value> {
        if val.is_nullish() {
            return Err(self.throw_type_error("Value is not iterable"));
        }
        let sym_iter_atom = self
            .well_known_symbol_id("iterator")
            .map(|id| self.symbol_key_atom(id));

        if let Some(oid) = val.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            let has_own_override = sym_iter_atom.is_some_and(|sa| {
                self.heap.get_own_prop(oid, sa).is_some()
                    || (!self.heap.accessors.is_empty()
                        && self.heap.accessors.contains_key(&(oid, sa)))
            });
            if !has_own_override {
                let proto = self.heap.get_proto(oid);
                match o.kind {
                    ObjKind::Array
                        if proto == self.heap.array_proto
                            && !self.proto_iter_overridden(
                                self.heap.array_proto,
                                self.orig_array_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        if !self.heap.array_sparse_lengths.is_empty()
                            && self.heap.array_sparse_lengths.contains_key(&o.extra)
                        {
                            return Err(self.throw_range_error("Invalid array length"));
                        }
                        if !self.heap.arrays[o.extra as usize].contains(&Value::EMPTY) {
                            return Ok(self.heap.arrays[o.extra as usize].clone());
                        }
                    }
                    ObjKind::Set
                        if proto == self.heap.set_proto
                            && !self.proto_iter_overridden(
                                self.heap.set_proto,
                                self.orig_set_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let s = &self.heap.sets[o.extra as usize];
                        return Ok(s.items.iter().copied().filter(|&v| v != Value::EMPTY).collect());
                    }
                    ObjKind::Map
                        if proto == self.heap.map_proto
                            && !self.proto_iter_overridden(
                                self.heap.map_proto,
                                self.orig_map_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let pairs: Vec<(Value, Value)> = self.heap.maps[o.extra as usize]
                            .entries
                            .iter()
                            .copied()
                            .filter(|&(k, _)| k != Value::EMPTY)
                            .collect();
                        let mut out = Vec::with_capacity(pairs.len());
                        for (k, v) in pairs {
                            out.push(Value::from_obj_id(self.heap.alloc_array(vec![k, v])));
                        }
                        return Ok(out);
                    }
                    ObjKind::Iterator
                        if self.heap.iterator_proto == INVALID_OBJ
                            || (proto == self.heap.iterator_proto
                                && !self.proto_iter_overridden(
                                    self.heap.iterator_proto,
                                    self.orig_iter_proto_iter,
                                    sym_iter_atom,
                                )) =>
                    {
                        return self.drain_iterator_rooted(val);
                    }
                    _ => {}
                }
            }
        } else if let Some(sid) = val.as_str_id() {
            if !self.proto_iter_overridden(
                self.heap.string_proto,
                self.orig_string_iter,
                sym_iter_atom,
            ) {
                let chars: Vec<char> = self.heap.str_ref(sid).chars().collect();
                let mut out = Vec::with_capacity(chars.len());
                let mut buf = [0u8; 4];
                for ch in chars {
                    let s = ch.encode_utf8(&mut buf);
                    out.push(Value::from_str_id(self.heap.alloc_str(s)));
                }
                return Ok(out);
            }
        }

        let iter_val = self.iter_init(val)?;
        self.drain_iterator_rooted(iter_val)
    }

    /// General iterable OR array-like collection (used by `Array.from`, `fn.apply`, `Object.fromEntries`, etc.).
    pub fn collect_iterable(&mut self, val: Value) -> Result<Vec<Value>, Value> {
        if val.is_nullish() {
            return Err(self.throw_type_error("Value is not iterable"));
        }
        let sym_iter_atom = self
            .well_known_symbol_id("iterator")
            .map(|id| self.symbol_key_atom(id));

        if let Some(oid) = val.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            let has_own_override = sym_iter_atom.is_some_and(|sa| {
                self.heap.get_own_prop(oid, sa).is_some()
                    || (!self.heap.accessors.is_empty()
                        && self.heap.accessors.contains_key(&(oid, sa)))
            });
            if !has_own_override {
                let proto = self.heap.get_proto(oid);
                match o.kind {
                    ObjKind::Array
                        if proto == self.heap.array_proto
                            && !self.proto_iter_overridden(
                                self.heap.array_proto,
                                self.orig_array_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        if !self.heap.array_sparse_lengths.is_empty()
                            && self.heap.array_sparse_lengths.contains_key(&o.extra)
                        {
                            return Err(self.throw_range_error("Invalid array length"));
                        }
                        if !self.heap.arrays[o.extra as usize].contains(&Value::EMPTY) {
                            return Ok(self.heap.arrays[o.extra as usize].clone());
                        }
                    }
                    ObjKind::Set
                        if proto == self.heap.set_proto
                            && !self.proto_iter_overridden(
                                self.heap.set_proto,
                                self.orig_set_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let s = &self.heap.sets[o.extra as usize];
                        return Ok(s.items.iter().copied().filter(|&v| v != Value::EMPTY).collect());
                    }
                    ObjKind::Map
                        if proto == self.heap.map_proto
                            && !self.proto_iter_overridden(
                                self.heap.map_proto,
                                self.orig_map_iter,
                                sym_iter_atom,
                            ) =>
                    {
                        let pairs: Vec<(Value, Value)> = self.heap.maps[o.extra as usize]
                            .entries
                            .iter()
                            .copied()
                            .filter(|&(k, _)| k != Value::EMPTY)
                            .collect();
                        let mut out = Vec::with_capacity(pairs.len());
                        for (k, v) in pairs {
                            out.push(Value::from_obj_id(self.heap.alloc_array(vec![k, v])));
                        }
                        return Ok(out);
                    }
                    ObjKind::Iterator
                        if self.heap.iterator_proto == INVALID_OBJ
                            || (proto == self.heap.iterator_proto
                                && !self.proto_iter_overridden(
                                    self.heap.iterator_proto,
                                    self.orig_iter_proto_iter,
                                    sym_iter_atom,
                                )) =>
                    {
                        return self.drain_iterator_rooted(val);
                    }
                    _ => {}
                }
            }
            // Check custom `[Symbol.iterator]` if present on the object/prototype chain
            if let Some(sym_atom) = sym_iter_atom {
                let has_iter_prop = self.heap.get_prop_chain(oid, sym_atom).is_some()
                    || self.find_accessor(oid, sym_atom).is_some();
                if has_iter_prop {
                    let iter_val = self.iter_init(val)?;
                    return self.drain_iterator_rooted(iter_val);
                }
            }
            // Fallback: Array-like `{ length: N }` (including `arguments`)
            let len_opt = if let Some(acc) = self.find_accessor(oid, atoms::LENGTH) {
                if let Some(getter) = acc.getter {
                    Some(self.call_value(getter, val, &[])?)
                } else {
                    Some(Value::UNDEFINED)
                }
            } else {
                self.heap.get_prop_chain(oid, atoms::LENGTH).map(|(v, _, _)| v)
            };
            if let Some(len_v) = len_opt {
                let len_num = self.try_to_number(len_v)?;
                let len = if len_num.is_nan() || len_num <= 0.0 {
                    0usize
                } else if !len_num.is_finite() {
                    MAX_DENSE_ARRAY_LEN
                } else {
                    (len_num.trunc() as usize).min(MAX_DENSE_ARRAY_LEN)
                };
                let root_mark = self.temp_roots.len();
                for i in 0..len {
                    match self.get_elem(val, Value::from_int(i as i32)) {
                        Ok(item) => self.temp_roots.push(item),
                        Err(e) => {
                            self.temp_roots.truncate(root_mark);
                            return Err(e);
                        }
                    }
                }
                let out = self.temp_roots[root_mark..].to_vec();
                self.temp_roots.truncate(root_mark);
                return Ok(out);
            }
        }
        if let Some(sid) = val.as_str_id() {
            if self.proto_iter_overridden(
                self.heap.string_proto,
                self.orig_string_iter,
                sym_iter_atom,
            ) {
                let iter_val = self.iter_init(val)?;
                return self.drain_iterator_rooted(iter_val);
            }
            let chars: Vec<char> = self.heap.str_ref(sid).chars().collect();
            let mut out = Vec::with_capacity(chars.len());
            let mut buf = [0u8; 4];
            for ch in chars {
                let s = ch.encode_utf8(&mut buf);
                out.push(Value::from_str_id(self.heap.alloc_str(s)));
            }
            return Ok(out);
        }
        Err(self.throw_type_error("Value is not iterable"))
    }

    fn step_iterator(&mut self, iter_id: usize) -> Result<(Value, bool), Value> {
        let kind = self.heap.iters[iter_id].kind.clone();
        let idx = self.heap.iters[iter_id].index;
        match kind {
            IterKind::Array { aid, oid } => {
                let aid = if aid == crate::heap::EMPTY_ARRAY_HEADER_ID && oid != INVALID_OBJ {
                    self.heap.objects[oid as usize].extra
                } else {
                    aid
                };
                let dense_len = self.heap.arrays[aid as usize].len();
                if idx < dense_len {
                    let v = self.heap.arrays[aid as usize][idx];
                    self.heap.iters[iter_id].index = idx + 1;
                    if v != Value::EMPTY {
                        Ok((v, false))
                    } else if oid != INVALID_OBJ {
                        let k = if idx <= i32::MAX as usize {
                            Value::from_int(idx as i32)
                        } else {
                            Value::from_f64(idx as f64)
                        };
                        Ok((self.get_elem(Value::from_obj_id(oid), k)?, false))
                    } else {
                        // Fallback when no array object ID is attached: check Array.prototype
                        let mut found = Value::UNDEFINED;
                        if self.heap.array_proto != INVALID_OBJ {
                            let mut buf = [0u8; 16];
                            let s = format_u32_stack(idx as u32, &mut buf);
                            if let Some(atom) = self.interner.lookup(s) {
                                if let Some((pv, _, _)) =
                                    self.heap.get_prop_chain(self.heap.array_proto, atom)
                                {
                                    found = pv;
                                }
                            }
                        }
                        Ok((found, false))
                    }
                } else if !self.heap.array_sparse_lengths.is_empty() {
                    if let Some(&(sparse_len, sparse_oid)) =
                        self.heap.array_sparse_lengths.get(&aid)
                    {
                        if idx < sparse_len as usize {
                            self.heap.iters[iter_id].index = idx + 1;
                            let target_oid = if oid != INVALID_OBJ { oid } else { sparse_oid };
                            let k = if idx <= i32::MAX as usize {
                                Value::from_int(idx as i32)
                            } else {
                                Value::from_f64(idx as f64)
                            };
                            return Ok((self.get_elem(Value::from_obj_id(target_oid), k)?, false));
                        }
                    }
                    self.heap.iters[iter_id].kind = IterKind::Empty;
                    Ok((Value::UNDEFINED, true))
                } else {
                    self.heap.iters[iter_id].kind = IterKind::Empty;
                    Ok((Value::UNDEFINED, true))
                }
            }
            IterKind::String(sid) => {
                let s = self.heap.str_ref(sid);
                if let Some(ch) = s.chars().nth(idx) {
                    self.heap.iters[iter_id].index = idx + 1;
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    Ok((Value::from_str_id(self.heap.alloc_str(cs)), false))
                } else {
                    Ok((Value::UNDEFINED, true))
                }
            }
            IterKind::Set(set_id) => {
                let items = &self.heap.sets[set_id as usize].items;
                let mut i = idx;
                while i < items.len() && items[i] == Value::EMPTY {
                    i += 1;
                }
                if i < items.len() {
                    let v = items[i];
                    self.heap.iters[iter_id].index = i + 1;
                    Ok((v, false))
                } else {
                    Ok((Value::UNDEFINED, true))
                }
            }
            IterKind::Map(map_id) => {
                let entries = &self.heap.maps[map_id as usize].entries;
                let mut i = idx;
                while i < entries.len() && entries[i].0 == Value::EMPTY {
                    i += 1;
                }
                if i < entries.len() {
                    let (k, v) = entries[i];
                    self.heap.iters[iter_id].index = i + 1;
                    let pair = self.heap.alloc_array(vec![k, v]);
                    Ok((Value::from_obj_id(pair), false))
                } else {
                    Ok((Value::UNDEFINED, true))
                }
            }
            IterKind::Empty => Ok((Value::UNDEFINED, true)),
        }
    }

    pub fn alloc_pending_promise(&mut self) -> (u32, u32) {
        self.heap.alloc_promise_data(PromiseData {
            state: PromiseState::Pending,
            result: Value::UNDEFINED,
            reactions: Vec::new(),
        })
    }

    pub fn alloc_resolved_promise(&mut self, val: Value) -> Value {
        if let Some(oid) = val.as_obj_id() {
            if self.heap.objects[oid as usize].kind == ObjKind::Promise {
                return val;
            }
        }
        let (oid, _) = self.heap.alloc_promise_data(PromiseData {
            state: PromiseState::Fulfilled,
            result: val,
            reactions: Vec::new(),
        });
        Value::from_obj_id(oid)
    }

    pub fn alloc_rejected_promise(&mut self, reason: Value) -> Value {
        let (oid, pid) = self.heap.alloc_promise_data(PromiseData {
            state: PromiseState::Rejected,
            result: reason,
            reactions: Vec::new(),
        });
        self.unhandled_rejected_pids.push(pid);
        Value::from_obj_id(oid)
    }

    pub fn settle_promise(&mut self, pid: u32, state: PromiseState, result: Value) {
        let pd = &mut self.heap.promises[pid as usize];
        if pd.state != PromiseState::Pending {
            return;
        }
        pd.state = state;
        pd.result = result;
        let reactions = std::mem::take(&mut pd.reactions);
        if state == PromiseState::Rejected && reactions.is_empty() {
            self.unhandled_rejected_pids.push(pid);
        }
        for r in reactions {
            let cb = match state {
                PromiseState::Fulfilled => r.on_fulfilled,
                PromiseState::Rejected => r.on_rejected,
                PromiseState::Pending => None,
            };
            if let Some(callback) = cb {
                self.microtasks.push_back(Microtask {
                    callback,
                    arg: result,
                    target_promise: r.target_promise,
                });
            } else {
                self.settle_promise(r.target_promise, state, result);
            }
        }
    }

    #[inline]
    pub fn mark_promise_handled_pid(&mut self, pid: u32) {
        if !self.unhandled_rejected_pids.is_empty() {
            self.unhandled_rejected_pids.retain(|&p| p != pid);
        }
    }

    /// Single-step `Op::Await` entry point for `kodra-baseline`'s native `async` JIT.
    /// Returns `(value_or_awaited_oid_bits, status)` where `status` is:
    /// - `0`: ready (`value_bits` is the awaited JS value)
    /// - `1`: suspend (`value_bits` is the pending Promise `Value::from_obj_id(oid).bits()`)
    /// - `2`: exception (`self.pending_exception_bits` is set, returns `JIT_EXCEPTION_BITS`)
    pub fn baseline_async_await_step(&mut self, val: Value, pc: u32) -> (u64, u32) {
        if self.microtasks.is_empty() {
            if let Some(oid) = val.as_obj_id() {
                let o = self.heap.objects[oid as usize];
                if o.kind == ObjKind::Promise {
                    let pid = o.extra;
                    let (state, result) = {
                        let pd = &self.heap.promises[pid as usize];
                        (pd.state, pd.result)
                    };
                    match state {
                        PromiseState::Fulfilled => return (result.bits(), 0),
                        PromiseState::Rejected => {
                            self.mark_promise_handled_pid(pid);
                            if let Some(f) = self.active_frames.last_mut() {
                                f.pc = pc;
                            }
                            self.pending_exception_bits = result.bits();
                            return (JIT_EXCEPTION_BITS, 2);
                        }
                        PromiseState::Pending => {
                            if !self.fail_on_pending_await && self.with_stack.is_empty() {
                                return (val.bits(), 1);
                            }
                        }
                    }
                }
            } else {
                return (val.bits(), 0);
            }
        }
        if let Some(f) = self.active_frames.last_mut() {
            f.pc = pc;
        }
        if !self.fail_on_pending_await && self.with_stack.is_empty() {
            match self.resolve_awaitable_for_async(val) {
                Ok(AwaitStep::Ready(awaited)) => {
                    self.sync_jit_ptrs();
                    (awaited.bits(), 0)
                }
                Ok(AwaitStep::Suspend(awaited_oid)) => {
                    self.sync_jit_ptrs();
                    (Value::from_obj_id(awaited_oid).bits(), 1)
                }
                Err(e) => {
                    self.sync_jit_ptrs();
                    self.pending_exception_bits = e.bits();
                    (JIT_EXCEPTION_BITS, 2)
                }
            }
        } else {
            match self.await_value(val) {
                Ok(awaited) => {
                    self.sync_jit_ptrs();
                    (awaited.bits(), 0)
                }
                Err(e) => {
                    self.sync_jit_ptrs();
                    self.pending_exception_bits = e.bits();
                    (JIT_EXCEPTION_BITS, 2)
                }
            }
        }
    }

    pub fn resolve_awaitable_for_async(&mut self, val: Value) -> Result<AwaitStep, Value> {
        if self.is_sandbox_terminated() {
            return Err(self.termination_error_value());
        }
        let Some(oid) = val.as_obj_id() else {
            if !self.microtasks.is_empty() {
                self.drain_microtasks();
                if self.is_sandbox_terminated() {
                    return Err(self.termination_error_value());
                }
            }
            return Ok(AwaitStep::Ready(val));
        };
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Promise {
            let pid = obj.extra;
            let (state, result) = {
                let pd = &self.heap.promises[pid as usize];
                (pd.state, pd.result)
            };
            return match state {
                PromiseState::Pending => Ok(AwaitStep::Suspend(oid)),
                PromiseState::Fulfilled => {
                    if !self.microtasks.is_empty() {
                        self.drain_microtasks();
                        if self.is_sandbox_terminated() {
                            return Err(self.termination_error_value());
                        }
                    }
                    Ok(AwaitStep::Ready(result))
                }
                PromiseState::Rejected => {
                    self.mark_promise_handled_pid(pid);
                    if !self.microtasks.is_empty() {
                        self.drain_microtasks();
                        if self.is_sandbox_terminated() {
                            return Err(self.termination_error_value());
                        }
                    }
                    Err(result)
                }
            };
        }
        // Custom thenable (`val.then`)
        let then_val = self.get_prop_atom_val(val, atoms::THEN)?;
        let is_callable = then_val.as_obj_id().is_some_and(|toid| {
            matches!(
                self.heap.objects[toid as usize].kind,
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
            )
        });
        if !is_callable {
            return Ok(AwaitStep::Ready(val));
        }
        let (p_oid, pid) = self.alloc_pending_promise();
        let res_nf = self
            .heap
            .alloc_native_fn(atoms::RESOLVE, internal_promise_resolve);
        let rej_nf = self
            .heap
            .alloc_native_fn(atoms::REJECT, internal_promise_reject);
        let res_bf = self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: res_nf,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        let rej_bf = self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: rej_nf,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(Value::from_obj_id(p_oid));
        self.temp_roots.push(Value::from_obj_id(res_bf));
        self.temp_roots.push(Value::from_obj_id(rej_bf));
        let call_res = self.call_value(
            then_val,
            val,
            &[Value::from_obj_id(res_bf), Value::from_obj_id(rej_bf)],
        );
        self.temp_roots.truncate(root_mark);
        if let Err(e) = call_res {
            if self.heap.promises[pid as usize].state == PromiseState::Pending {
                return Err(e);
            }
        }
        let (p_state, p_result) = {
            let pd = &self.heap.promises[pid as usize];
            (pd.state, pd.result)
        };
        match p_state {
            PromiseState::Pending => Ok(AwaitStep::Suspend(p_oid)),
            PromiseState::Fulfilled => {
                if p_result.bits() != val.bits() && p_result.is_obj() {
                    let r_oid = p_result.as_obj_id().unwrap();
                    if self.heap.objects[r_oid as usize].kind == ObjKind::Promise {
                        return self.resolve_awaitable_for_async(p_result);
                    }
                }
                Ok(AwaitStep::Ready(p_result))
            }
            PromiseState::Rejected => {
                self.mark_promise_handled_pid(pid);
                Err(p_result)
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn create_async_suspension_gen(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        frame_regs: usize,
        this_val: Value,
        args: &[Value],
        next_pc: usize,
        yield_dst: u16,
        cached_arguments: Option<u32>,
    ) -> u32 {
        let saved_regs = self.regs[base..base + frame_regs].to_vec();
        let saved_handlers = self.snapshot_frame_handlers(self.call_depth);
        let mut saved_upvalues = Vec::new();
        self.snapshot_open_upvalues(base, &mut saved_upvalues);
        let saved_args = if self.program.chunks[chunk_idx].uses_arguments {
            args.to_vec()
        } else {
            Vec::new()
        };
        let mut fin_split = self.pending_finally_stack.len();
        while fin_split > 0 && self.pending_finally_stack[fin_split - 1].frame_depth == self.call_depth
        {
            fin_split -= 1;
        }
        let pending_finally_stack: Vec<PendingFinally> =
            self.pending_finally_stack.drain(fin_split..).collect();
        let gen_data = GeneratorData {
            closure_obj,
            chunk_idx: chunk_idx as u32,
            this_val,
            pc: next_pc,
            yield_dst,
            saved_regs,
            saved_handlers,
            saved_upvalues,
            args_obj: cached_arguments,
            saved_args,
            yield_star_iter: None,
            yield_star_next: None,
            yield_star_async: false,
            yield_star_sync_wrap: false,
            pending_finally_stack,
            is_async: true,
            state: GeneratorState::SuspendedYield,
            is_simple: false,
            cached_clean_shape: u32::MAX,
            cached_clean_epoch: 0,
            async_iter_done_reg: ASYNC_SUSPEND_AWAIT,
        };
        let proto = self.heap.async_generator_proto;
        self.heap.alloc_generator(proto, gen_data)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn suspend_async_frame(
        &mut self,
        existing_gen_oid: Option<u32>,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        frame_regs: usize,
        this_val: Value,
        args: &[Value],
        next_pc: usize,
        yield_dst: u16,
        cached_arguments: Option<u32>,
        async_iter_done_reg: u16,
    ) -> u32 {
        let g_oid = if let Some(existing) = existing_gen_oid {
            self.save_generator_suspension(
                existing,
                base,
                frame_regs,
                next_pc,
                yield_dst,
                cached_arguments,
                None,
                None,
                false,
                false,
            );
            existing
        } else {
            self.create_async_suspension_gen(
                closure_obj,
                chunk_idx,
                base,
                frame_regs,
                this_val,
                args,
                next_pc,
                yield_dst,
                cached_arguments,
            )
        };
        let gid = self.heap.objects[g_oid as usize].extra as usize;
        self.heap.generators[gid].async_iter_done_reg = async_iter_done_reg;
        g_oid
    }

    fn unpack_async_iter_result(&mut self, res: Value) -> Result<AsyncIterRes, Value> {
        if !res.is_obj() {
            return Err(self.throw_type_error("Iterator result is not an object"));
        }
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(res);
        let done_res = self.get_prop_atom_val(res, atoms::DONE);
        let done_val = match done_res {
            Ok(v) => v,
            Err(e) => {
                self.temp_roots.truncate(root_mark);
                return Err(e);
            }
        };
        if self.is_truthy(done_val) {
            self.temp_roots.truncate(root_mark);
            return Ok(AsyncIterRes::Done);
        }
        let val_res = self.get_prop_atom_val(res, atoms::VALUE);
        self.temp_roots.truncate(root_mark);
        let raw_val = val_res?;
        match self.resolve_awaitable_for_async(raw_val)? {
            AwaitStep::Ready(v) => Ok(AsyncIterRes::Value(v)),
            AwaitStep::Suspend(prom_oid) => Ok(AsyncIterRes::SuspendValue(prom_oid)),
        }
    }

    fn async_iterator_close_suspendable(&mut self, iter_val: Value) -> Result<Option<u32>, Value> {
        if !iter_val.is_obj() {
            return Ok(None);
        }
        let ret_atom = self.cached_atoms.ret;
        let Some(ret_fn) = self.get_method_val(iter_val, ret_atom)? else {
            return Ok(None);
        };
        let raw_res = self.call_value(ret_fn, iter_val, &[])?;
        match self.resolve_awaitable_for_async(raw_res)? {
            AwaitStep::Ready(res) => {
                if !res.is_obj() {
                    return Err(self.throw_type_error("Iterator result is not an object"));
                }
                Ok(None)
            }
            AwaitStep::Suspend(prom_oid) => Ok(Some(prom_oid)),
        }
    }

    fn finish_suspended_async(&mut self, gen_oid: u32, awaited_oid: u32) -> Value {
        let root_mark = self.temp_roots.len();
        self.temp_roots.push(Value::from_obj_id(gen_oid));
        self.temp_roots.push(Value::from_obj_id(awaited_oid));
        let (out_prom_oid, _) = self.alloc_pending_promise();
        self.temp_roots.push(Value::from_obj_id(out_prom_oid));
        self.attach_async_resume_reaction(awaited_oid, gen_oid, out_prom_oid);
        self.temp_roots.truncate(root_mark);
        Value::from_obj_id(out_prom_oid)
    }

    fn ensure_async_resume_helpers(&mut self) -> (u32, u32) {
        if self.async_resume_fn_oid == INVALID_OBJ {
            let name = self.interner.intern("\x01async_resume");
            self.async_resume_fn_oid = self.heap.alloc_native_fn(name, internal_async_resume);
        }
        if self.async_dummy_prom_oid == INVALID_OBJ {
            let (oid, _) = self.heap.alloc_promise_data(PromiseData {
                state: PromiseState::Fulfilled,
                result: Value::UNDEFINED,
                reactions: Vec::new(),
            });
            self.async_dummy_prom_oid = oid;
        }
        let dummy_pid = self.heap.objects[self.async_dummy_prom_oid as usize].extra;
        (self.async_resume_fn_oid, dummy_pid)
    }

    fn attach_async_resume_reaction(&mut self, awaited_oid: u32, gen_oid: u32, out_prom_oid: u32) {
        let (resume_fn_oid, dummy_pid) = self.ensure_async_resume_helpers();
        let awaited_pid = self.heap.objects[awaited_oid as usize].extra;
        self.mark_promise_handled_pid(awaited_pid);
        let ful_cb = Value::from_obj_id(self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: resume_fn_oid,
            bound_this: Value::from_obj_id(gen_oid),
            bound_args: vec![Value::from_obj_id(out_prom_oid), Value::FALSE],
        }));
        let rej_cb = Value::from_obj_id(self.heap.alloc_bound_fn(crate::heap::BoundFnData {
            target: resume_fn_oid,
            bound_this: Value::from_obj_id(gen_oid),
            bound_args: vec![Value::from_obj_id(out_prom_oid), Value::TRUE],
        }));
        let (state, result) = {
            let pd = &self.heap.promises[awaited_pid as usize];
            (pd.state, pd.result)
        };
        match state {
            PromiseState::Pending => {
                self.heap.promises[awaited_pid as usize].reactions.push(
                    crate::heap::PromiseReaction {
                        on_fulfilled: Some(ful_cb),
                        on_rejected: Some(rej_cb),
                        target_promise: dummy_pid,
                    },
                );
            }
            PromiseState::Fulfilled => {
                self.enqueue_microtask(ful_cb, result, dummy_pid);
            }
            PromiseState::Rejected => {
                self.enqueue_microtask(rej_cb, result, dummy_pid);
            }
        }
    }

    fn adopt_value_into_promise(&mut self, target_pid: u32, val: Value) {
        if let Some(oid) = val.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::Promise {
                let inner_pid = obj.extra;
                if inner_pid == target_pid {
                    let err = self.throw_type_error("Chaining cycle detected for promise");
                    self.settle_promise(target_pid, PromiseState::Rejected, err);
                    return;
                }
                self.mark_promise_handled_pid(inner_pid);
                let (state, res) = {
                    let pd = &self.heap.promises[inner_pid as usize];
                    (pd.state, pd.result)
                };
                match state {
                    PromiseState::Fulfilled => {
                        self.settle_promise(target_pid, PromiseState::Fulfilled, res);
                    }
                    PromiseState::Rejected => {
                        self.settle_promise(target_pid, PromiseState::Rejected, res);
                    }
                    PromiseState::Pending => {
                        self.heap.promises[inner_pid as usize].reactions.push(
                            crate::heap::PromiseReaction {
                                on_fulfilled: None,
                                on_rejected: None,
                                target_promise: target_pid,
                            },
                        );
                    }
                }
                return;
            }
        }
        self.settle_promise(target_pid, PromiseState::Fulfilled, val);
    }

    // ---------- Embedder Host API ----------

    /// Attach arbitrary embedder-owned host state (e.g. Convex syscall/op host).
    #[inline]
    pub fn set_host_data(&mut self, data: Box<dyn std::any::Any>) {
        self.host_data = Some(data);
    }

    /// Detach and return embedder-owned host state.
    #[inline]
    pub fn take_host_data(&mut self) -> Option<Box<dyn std::any::Any>> {
        self.host_data.take()
    }

    /// Downcast mutable access to embedder-owned host state.
    #[inline]
    pub fn host_data_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.host_data.as_mut()?.downcast_mut::<T>()
    }

    /// Push a JS value onto the embedder GC root stack (preserved across microtasks & GC cycles).
    #[inline]
    pub fn push_host_root(&mut self, v: Value) -> usize {
        let idx = self.host_roots.len();
        self.host_roots.push(v);
        idx
    }

    /// Clear all embedder GC roots.
    #[inline]
    pub fn clear_host_roots(&mut self) {
        self.host_roots.clear();
    }

    /// Current monotonic prototype mutation epoch (changed whenever any prototype object mutates).
    #[inline]
    pub fn proto_epoch(&self) -> u64 {
        self.proto_epoch
    }

    /// Allocate a JS string value from a Rust `&str`.
    #[inline]
    pub fn alloc_string_val(&mut self, s: &str) -> Value {
        Value::from_str_id(self.heap.alloc_str(s))
    }

    /// Allocate a native JS Error object with the given error class name (e.g. `"Error"`, `"TypeError"`) and message.
    #[inline]
    pub fn alloc_error_with_name(&mut self, name: &str, message: &str) -> Value {
        self.alloc_rich_error(name, message.to_owned(), None, None, None, None)
    }

    /// Returns `true` if `v` is an `ObjKind::Error` instance.
    #[inline]
    pub fn is_error_value(&self, v: Value) -> bool {
        v.as_obj_id()
            .is_some_and(|oid| self.heap.objects[oid as usize].kind == ObjKind::Error)
    }

    /// Read a string-keyed property from any JS value, including `ModuleNamespace`, `Proxy`, and accessors.
    pub fn get_prop_str(&mut self, obj_val: Value, key: &str) -> Result<Value, Value> {
        let atom = self.interner.intern(key);
        if let Some(oid) = obj_val.as_obj_id() {
            let kind = self.heap.objects[oid as usize].kind;
            if kind == ObjKind::ModuleNamespace {
                return crate::modules::module_ns_get(self, oid, atom);
            }
            if kind == ObjKind::Proxy {
                let key_val = self.atom_to_str_val(atom);
                return crate::proxy_reflect::proxy_get_normalized(self, oid, key_val, obj_val);
            }
        }
        self.get_prop_atom_val(obj_val, atom)
    }

    /// Set an own data property on an object by Rust `&str` key.
    #[inline]
    pub fn set_own_prop_str(&mut self, oid: u32, key: &str, val: Value) {
        let atom = self.interner.intern(key);
        self.heap.set_own_prop(oid, atom, val);
    }

    /// Allocate a `NativeFn` and install it as an own property on `obj_oid`.
    pub fn define_native_method(
        &mut self,
        obj_oid: u32,
        name: &str,
        arity: i32,
        func: NativeFnPtr,
    ) -> u32 {
        let atom = self.interner.intern(name);
        let fn_oid = self.heap.alloc_native_fn(atom, func);
        let name_val = Value::from_str_id(self.heap.alloc_str(name));
        self.heap.set_own_prop(fn_oid, atoms::NAME, name_val);
        self.heap
            .set_own_prop(fn_oid, atoms::LENGTH, Value::from_int(arity));
        self.heap
            .set_own_prop(obj_oid, atom, Value::from_obj_id(fn_oid));
        fn_oid
    }

    /// Inspect a Promise object's `(PromiseState, result)` if `oid` is an `ObjKind::Promise`.
    #[inline]
    pub fn promise_state(&self, oid: u32) -> Option<(PromiseState, Value)> {
        let obj = self.heap.objects.get(oid as usize)?;
        if obj.kind != ObjKind::Promise || obj.extra == NO_EXTRA {
            return None;
        }
        let pd = self.heap.promises.get(obj.extra as usize)?;
        Some((pd.state, pd.result))
    }

    /// Settle a pending Promise object by its object ID (`oid`). Returns `true` if `oid` was a Promise.
    #[inline]
    pub fn settle_promise_obj(&mut self, oid: u32, state: PromiseState, result: Value) -> bool {
        let Some(obj) = self.heap.objects.get(oid as usize).copied() else {
            return false;
        };
        if obj.kind != ObjKind::Promise || obj.extra == NO_EXTRA {
            return false;
        }
        self.settle_promise(obj.extra, state, result);
        true
    }

    /// Parse a JSON string directly into a JS `Value` on this VM's heap.
    #[inline]
    pub fn parse_json_str(&mut self, src: &str) -> Result<Value, String> {
        crate::json::json_parse(src, &mut self.heap, &mut self.interner)
    }

    /// Serialize a JS `Value` to JSON text using the VM's native JSON serializer.
    #[inline]
    pub fn stringify_json_val(&self, val: Value) -> Result<Option<String>, String> {
        crate::json::json_stringify(val, &self.heap, &self.interner)
    }

    /// Return all currently unhandled rejected promises as `(promise_id, reason)` in rejection order.
    pub fn unhandled_rejection_reasons(&self) -> Vec<(u32, Value)> {
        self.unhandled_rejected_pids
            .iter()
            .filter_map(|&pid| {
                let pd = self.heap.promises.get(pid as usize)?;
                (pd.state == PromiseState::Rejected).then_some((pid, pd.result))
            })
            .collect()
    }

    /// Clear tracked unhandled rejected promise IDs (e.g. between requests on a warm VM).
    #[inline]
    pub fn clear_unhandled_rejections(&mut self) {
        self.unhandled_rejected_pids.clear();
    }

    pub fn enqueue_microtask(&mut self, callback: Value, arg: Value, target_promise: u32) {
        self.microtasks.push_back(Microtask {
            callback,
            arg,
            target_promise,
        });
    }

    pub fn drain_microtasks(&mut self) {
        while let Some(task) = self.microtasks.pop_front() {
            if self.interrupt_word_fast() != 0 {
                if self.poll_budget_tick_cold().is_err() {
                    self.microtasks.clear();
                    break;
                }
            }
            self.microtasks_drained += 1;
            self.active_microtask_promises.push(task.target_promise);
            let root_mark = self.temp_roots.len();
            self.temp_roots.push(task.callback);
            self.temp_roots.push(task.arg);
            let call_res = self.call_value(task.callback, Value::UNDEFINED, &[task.arg]);
            self.temp_roots.truncate(root_mark);
            if self.is_sandbox_terminated() {
                self.active_microtask_promises.pop();
                self.microtasks.clear();
                break;
            }
            match call_res {
                Ok(v) => {
                    if let Some(oid) = v.as_obj_id() {
                        if self.heap.objects[oid as usize].kind == ObjKind::Promise {
                            let inner_pid = self.heap.objects[oid as usize].extra;
                            let (inner_state, inner_result) = {
                                let inner = &self.heap.promises[inner_pid as usize];
                                (inner.state, inner.result)
                            };
                            match inner_state {
                                PromiseState::Fulfilled => {
                                    self.settle_promise(task.target_promise, PromiseState::Fulfilled, inner_result);
                                }
                                PromiseState::Rejected => {
                                    self.settle_promise(task.target_promise, PromiseState::Rejected, inner_result);
                                }
                                PromiseState::Pending => {
                                    self.heap.promises[inner_pid as usize].reactions.push(
                                        crate::heap::PromiseReaction {
                                            on_fulfilled: None,
                                            on_rejected: None,
                                            target_promise: task.target_promise,
                                        },
                                    );
                                }
                            }
                            self.active_microtask_promises.pop();
                            continue;
                        }
                    }
                    self.settle_promise(task.target_promise, PromiseState::Fulfilled, v);
                }
                Err(e) => {
                    self.settle_promise(task.target_promise, PromiseState::Rejected, e);
                }
            }
            self.active_microtask_promises.pop();
        }
        self.drain_finalization_registries();
    }

    /// Invoke any queued `FinalizationRegistry` cleanup callbacks discovered during GC sweep.
    pub fn drain_finalization_registries(&mut self) {
        while !self.heap.pending_finalizers.is_empty() {
            if self.is_sandbox_terminated() {
                self.heap.pending_finalizers.clear();
                break;
            }
            let batch = std::mem::take(&mut self.heap.pending_finalizers);
            for (cb, held) in batch {
                let root_mark = self.temp_roots.len();
                self.temp_roots.push(cb);
                self.temp_roots.push(held);
                let _ = self.call_value(cb, Value::UNDEFINED, &[held]);
                self.temp_roots.truncate(root_mark);
                if self.is_sandbox_terminated() {
                    break;
                }
            }
            // Drain any microtasks scheduled by finalization callbacks
            if !self.microtasks.is_empty() && !self.is_sandbox_terminated() {
                self.drain_microtasks();
            }
        }
    }

    fn add_disposable_resource(
        &mut self,
        list_v: Value,
        val: Value,
        is_await: bool,
    ) -> Result<(), Value> {
        let Some(loid) = list_v.as_obj_id() else {
            return Ok(());
        };
        if val.is_nullish() {
            if is_await {
                let aid = self.heap.ensure_owned_array_id_with_cap(loid, 3) as usize;
                self.heap.arrays[aid].push(Value::UNDEFINED);
                self.heap.arrays[aid].push(Value::UNDEFINED);
                self.heap.arrays[aid].push(Value::TRUE);
                self.heap.sync_array_header(aid);
            }
            return Ok(());
        }
        if !val.is_obj() {
            return Err(self.throw_type_error(
                "Disposable resource must be an object, null, or undefined",
            ));
        }
        let (method, entry_is_async) = if is_await {
            let k_async = builtins::sym_key_atom(self, builtins::SYM_ASYNC_DISPOSE);
            if let Some(m) = self.get_method_val(val, k_async)? {
                (m, true)
            } else {
                let k_sync = builtins::sym_key_atom(self, builtins::SYM_DISPOSE);
                let Some(m) = self.get_method_val(val, k_sync)? else {
                    return Err(self.throw_type_error(
                        "Object is not async disposable (missing [Symbol.asyncDispose] and [Symbol.dispose])",
                    ));
                };
                (m, false)
            }
        } else {
            let k_sync = builtins::sym_key_atom(self, builtins::SYM_DISPOSE);
            let Some(m) = self.get_method_val(val, k_sync)? else {
                return Err(self.throw_type_error(
                    "Object is not disposable (missing [Symbol.dispose])",
                ));
            };
            (m, false)
        };
        let aid = self.heap.ensure_owned_array_id_with_cap(loid, 3) as usize;
        self.heap.arrays[aid].push(val);
        self.heap.arrays[aid].push(method);
        self.heap.arrays[aid].push(Value::from_bool(entry_is_async));
        self.heap.sync_array_header(aid);
        Ok(())
    }

    fn dispose_sync_list(
        &mut self,
        list_v: Value,
        mut cur_err: Option<Value>,
    ) -> Result<(), Value> {
        let Some(loid) = list_v.as_obj_id() else {
            if let Some(e) = cur_err {
                return Err(e);
            }
            return Ok(());
        };
        let aid = self.heap.objects[loid as usize].extra as usize;
        if aid == crate::heap::EMPTY_ARRAY_HEADER_ID as usize {
            if let Some(e) = cur_err {
                return Err(e);
            }
            return Ok(());
        }
        let items = std::mem::take(&mut self.heap.arrays[aid]);
        self.heap.sync_array_header(aid);
        let mut i = items.len();
        while i >= 3 {
            i -= 3;
            let val = items[i];
            let method = items[i + 1];
            if !method.is_undefined() {
                if let Err(new_err) = self.call_value(method, val, &[]) {
                    cur_err = Some(match cur_err {
                        Some(prev) => builtins::create_suppressed_error(self, new_err, prev),
                        None => new_err,
                    });
                }
            }
        }
        if let Some(e) = cur_err {
            return Err(e);
        }
        Ok(())
    }
}

/// `extern "C"` runtime helpers called directly by Cranelift JIT-compiled functions.
pub mod jit_helpers {
    use super::*;

    #[inline]
    fn fail(vm: &mut Vm, err: Value) -> u64 {
        vm.pending_exception_bits = err.bits();
        JIT_EXCEPTION_BITS
    }

    pub extern "C" fn jit_add(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let av = Value::from_bits(a);
        let bv = Value::from_bits(b);
        if (av.is_str() || av.is_number()) && (bv.is_str() || bv.is_number()) {
            let res = vm.add_values(av, bv).bits();
            vm.strings_ptr = vm.heap.strings.as_ptr();
            return res;
        }
        match vm.try_add_values(av, bv) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                res.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_sub(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.try_sub_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                res.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_mul(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.try_mul_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                res.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_div(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.try_div_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                res.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_mod(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.try_mod_values(Value::from_bits(a), Value::from_bits(b)) {
            Ok(res) => {
                vm.sync_jit_ptrs();
                res.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_lt(vm: *mut Vm, a: u64, b: u64) -> u32 {
        let vm = unsafe { &*vm };
        u32::from(vm.lt_values(Value::from_bits(a), Value::from_bits(b)))
    }

    pub extern "C" fn jit_lte(vm: *mut Vm, a: u64, b: u64) -> u32 {
        let vm = unsafe { &*vm };
        u32::from(vm.lte_values(Value::from_bits(a), Value::from_bits(b)))
    }

    pub extern "C" fn jit_strict_eq(vm: *mut Vm, a: u64, b: u64) -> u32 {
        let vm = unsafe { &*vm };
        u32::from(vm.strict_eq(Value::from_bits(a), Value::from_bits(b)))
    }

    pub extern "C" fn jit_abstract_eq(vm: *mut Vm, a: u64, b: u64) -> u32 {
        let vm = unsafe { &*vm };
        u32::from(vm.abstract_eq(Value::from_bits(a), Value::from_bits(b)))
    }

    pub extern "C" fn jit_is_truthy(vm: *mut Vm, a: u64) -> u32 {
        let vm = unsafe { &*vm };
        u32::from(vm.is_truthy(Value::from_bits(a)))
    }

    pub extern "C" fn jit_to_i32(vm: *mut Vm, a: u64) -> i32 {
        let vm = unsafe { &*vm };
        vm.to_i32(Value::from_bits(a))
    }

    pub extern "C" fn jit_refill_obj_slab(vm: *mut Vm) -> u32 {
        let vm = unsafe { &mut *vm };
        vm.refill_jit_obj_slab()
    }

    /// Cold-path sandbox interrupt/fuel/timeout check invoked by Cranelift JIT code whenever
    /// `*vm.interrupt_word_ptr != 0`. Returns `0` to continue or `1` if terminated (with
    /// `vm.pending_exception_bits` populated).
    pub extern "C" fn jit_check_interrupt(vm: *mut Vm, ticks: u64) -> u32 {
        let vm = unsafe { &mut *vm };
        match vm.poll_jit_interrupt_ticks(ticks) {
            Ok(()) => 0,
            Err(exc) => {
                vm.pending_exception_bits = exc.bits();
                1
            }
        }
    }

    pub extern "C" fn jit_to_f64(vm: *mut Vm, a: u64) -> f64 {
        let vm = unsafe { &*vm };
        vm.to_number(Value::from_bits(a))
    }

    pub extern "C" fn jit_inc_dec(vm: *mut Vm, a: u64, delta: i32) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = Value::from_bits(a);
        let res = if v.is_bigint() {
            if delta >= 0 {
                crate::bigint::bigint_inc(vm, v)
            } else {
                crate::bigint::bigint_dec(vm, v)
            }
        } else {
            vm.try_to_number(v)
                .map(|n| Value::from_f64(n + (delta as f64)))
        };
        match res {
            Ok(out) => {
                vm.sync_jit_ptrs();
                out.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_neg_slow(vm: *mut Vm, a: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = Value::from_bits(a);
        let res = if v.is_bigint() {
            crate::bigint::bigint_neg(vm, v)
        } else {
            vm.try_to_number(v).map(|n| Value::from_f64(-n))
        };
        match res {
            Ok(out) => {
                vm.sync_jit_ptrs();
                out.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_get_global(vm: *mut Vm, atom: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let atom = Atom(atom);
        if let Some(v) = vm.get_global(atom) {
            return v.bits();
        }
        match vm.get_global_obj_fallback(atom) {
            Ok(Some(v)) => {
                vm.sync_jit_ptrs();
                return v.bits();
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                return fail(vm, e);
            }
            Ok(None) => {}
        }
        let name = vm.interner.resolve(atom).to_owned();
        let (hint, rep) = match vm.suggest_reference_error(&name) {
            Some((h, r)) => (Some(h), Some(r)),
            None => (None, None),
        };
        let err = vm.alloc_rich_error(
            "ReferenceError",
            format!("{name} is not defined"),
            Some(codes::E3001_REFERENCE_ERROR),
            hint,
            rep,
            None,
        );
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    pub extern "C" fn jit_set_global(vm: *mut Vm, atom: u32, val: u64) {
        let vm = unsafe { &mut *vm };
        vm.set_global_synced(Atom(atom), Value::from_bits(val));
    }

    pub extern "C" fn jit_get_prop(vm: *mut Vm, obj: u64, chunk_idx: u32, ic_idx: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.get_prop_ic(Value::from_bits(obj), chunk_idx as usize, ic_idx as usize) {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_set_prop(vm: *mut Vm, obj: u64, val: u64, chunk_idx: u32, ic_idx: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        match vm.set_prop_ic(Value::from_bits(obj), Value::from_bits(val), chunk_idx as usize, ic_idx as usize) {
            Ok(()) => {
                vm.sync_jit_ptrs();
                0
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_get_elem(vm: *mut Vm, obj: u64, key: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let obj_val = Value::from_bits(obj);
        let key_val = Value::from_bits(key);
        if let Some(oid) = obj_val.as_obj_id() {
            let o = &vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Array {
                if let Some(idx) = key_val.as_int() {
                    if idx >= 0 {
                        let arr = &vm.heap.arrays[o.extra as usize];
                        if (idx as usize) < arr.len() {
                            let v = arr[idx as usize];
                            if v != Value::EMPTY {
                                return v.bits();
                            }
                        }
                    }
                }
            } else if o.kind == ObjKind::Plain && (o.flags & FLAG_HAS_OWN_META) == 0 {
                if let Some(sid) = key_val.as_str_id() {
                    let shape = o.shape;
                    let idx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & REFLECT_SLOT_CACHE_MASK) as usize;
                    let gc_gen = vm.heap.total_gc_runs as u32;
                    let e = vm.reflect_slot_cache[idx];
                    if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                        let slot = e.3 as usize;
                        let v = if slot < INLINE_SLOTS {
                            o.inline_slots[slot]
                        } else {
                            vm.heap.overflow_slots[o.overflow as usize][slot - INLINE_SLOTS]
                        };
                        return v.bits();
                    }
                    let atom = vm.str_id_to_atom(sid);
                    if let Some(slot) = vm.heap.shapes.get(shape).lookup(atom) {
                        vm.reflect_slot_cache[idx] = (shape, sid, gc_gen, slot);
                        return vm.heap.get_slot(oid, slot).bits();
                    }
                }
            }
        }
        match vm.get_elem(obj_val, key_val) {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_set_elem(vm: *mut Vm, obj: u64, key: u64, val: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let obj_val = Value::from_bits(obj);
        let key_val = Value::from_bits(key);
        let val_v = Value::from_bits(val);
        if let Some(oid) = obj_val.as_obj_id() {
            let (o_kind, o_flags, o_shape, o_extra) = {
                let o = &vm.heap.objects[oid as usize];
                (o.kind, o.flags, o.shape, o.extra)
            };
            if o_kind == ObjKind::Array
                && (o_flags & (FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META))
                    == 0
            {
                if let Some(idx) = key_val.as_int() {
                    if idx >= 0 {
                        let arr = &mut vm.heap.arrays[o_extra as usize];
                        if (idx as usize) < arr.len() {
                            arr[idx as usize] = val_v;
                            return 0;
                        }
                    }
                }
            } else if o_kind == ObjKind::Plain
                && (o_flags & (FLAG_FROZEN | FLAG_SEALED | FLAG_HAS_OWN_META)) == 0
            {
                if let Some(sid) = key_val.as_str_id() {
                    // 1. O(1) polymorphic shape-transition fast path (handles both inline AND
                    //    overflow property additions on clean `Object.prototype` plain objects).
                    const TRANS_FORBIDDEN: u8 = FLAG_FROZEN
                        | FLAG_SEALED
                        | FLAG_NON_EXTENSIBLE
                        | FLAG_HAS_OWN_META
                        | FLAG_IS_PROTO;
                    let t_idx = (o_shape.wrapping_mul(0x9E37_79B9) ^ sid) as usize & 1023;
                    if oid != vm.global_obj && (o_flags & TRANS_FORBIDDEN) == 0 {
                        let te = vm.set_elem_trans_cache[t_idx];
                        if te.0 == o_shape
                            && te.1 == sid
                            && te.2 == vm.ic_valid_epoch
                            && vm.heap.objects[oid as usize].slot_len == te.4
                        {
                            vm.heap.objects[oid as usize].shape = te.3;
                            vm.heap.set_slot(oid, te.4, val_v);
                            vm.overflow_headers_ptr = vm.heap.overflow_headers.as_ptr();
                            if vm.heap.max_heap_bytes != 0 {
                                vm.poll_jit_gc_request();
                            }
                            return 0;
                        }
                    }
                    // 2. Existing-property overwrite fast path (inline AND overflow slots).
                    let idx = ((o_shape.wrapping_mul(0x9E37_79B9) ^ sid) & REFLECT_SLOT_CACHE_MASK) as usize;
                    let gc_gen = vm.heap.total_gc_runs as u32;
                    let e = vm.reflect_slot_cache[idx];
                    let slot_opt = if e.0 == o_shape && e.1 == sid && e.2 == gc_gen {
                        Some(e.3)
                    } else {
                        let atom = vm.str_id_to_atom(sid);
                        let found = vm.heap.shapes.get(o_shape).lookup(atom);
                        if let Some(slot) = found {
                            vm.reflect_slot_cache[idx] = (o_shape, sid, gc_gen, slot);
                        }
                        found
                    };
                    if let Some(slot) = slot_opt {
                        vm.heap.set_slot(oid, slot, val_v);
                        vm.overflow_headers_ptr = vm.heap.overflow_headers.as_ptr();
                        if (o_flags & FLAG_IS_PROTO) != 0 {
                            vm.bump_proto_epoch();
                        }
                        return 0;
                    }
                }
            }
        }
        let pre_trans = obj_val.as_obj_id().and_then(|oid| {
            if oid == vm.global_obj {
                return None;
            }
            let sid = key_val.as_str_id()?;
            let o = &vm.heap.objects[oid as usize];
            const TRANS_FORBIDDEN: u8 =
                FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META | FLAG_IS_PROTO;
            (o.kind == ObjKind::Plain
                && (o.flags & TRANS_FORBIDDEN) == 0
                && !vm.array_or_obj_proto_has_accessor
                && vm.heap.shapes.get(o.shape).proto == vm.heap.object_proto
                && !vm.heap.shapes.get(o.shape).has_own_accessor)
                .then_some((oid, o.shape, sid))
        });
        match vm.set_elem(obj_val, key_val, val_v) {
            Ok(()) => {
                if let Some((oid, old_shape, sid)) = pre_trans {
                    let hdr = vm.heap.objects[oid as usize];
                    const TRANS_FORBIDDEN: u8 = FLAG_FROZEN
                        | FLAG_SEALED
                        | FLAG_NON_EXTENSIBLE
                        | FLAG_HAS_OWN_META
                        | FLAG_IS_PROTO;
                    if hdr.shape != old_shape
                        && hdr.kind == ObjKind::Plain
                        && (hdr.flags & TRANS_FORBIDDEN) == 0
                        && !vm.array_or_obj_proto_has_accessor
                    {
                        let old_sh = vm.heap.shapes.get(old_shape);
                        let new_sh = vm.heap.shapes.get(hdr.shape);
                        if !new_sh.has_own_accessor
                            && new_sh.proto == vm.heap.object_proto
                            && old_sh.prop_order.len() + 1 == new_sh.prop_order.len()
                            && hdr.slot_len as usize == new_sh.prop_order.len()
                        {
                            let s = vm.heap.str_ref(sid);
                            if s != "__proto__"
                                && !s.starts_with("__kodra_priv_")
                                && !s.as_bytes().first().is_some_and(u8::is_ascii_digit)
                            {
                                if let Some(atom) = vm.interner.lookup(s) {
                                    if vm.heap.get_own_prop(vm.heap.object_proto, atom).is_none()
                                        && new_sh.lookup(atom)
                                            == Some(old_sh.prop_order.len() as u16)
                                    {
                                        let t_idx = (old_shape.wrapping_mul(0x9E37_79B9) ^ sid)
                                            as usize
                                            & 1023;
                                        vm.set_elem_trans_cache[t_idx] = (
                                            old_shape,
                                            sid,
                                            vm.ic_valid_epoch,
                                            hdr.shape,
                                            old_sh.prop_order.len() as u16,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                vm.sync_jit_ptrs();
                0
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_get_length(vm: *mut Vm, obj: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = Value::from_bits(obj);
        if let Some(oid) = v.as_obj_id() {
            let o = &vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Array {
                return vm.heap.array_len_value(o.extra as usize).bits();
            }
        } else if let Some(sid) = v.as_str_id() {
            let js = &mut vm.heap.strings[sid as usize];
            let len = if js.is_ascii_fast() {
                js.len()
            } else {
                vm.utf16_cache.utf16_len(&vm.heap, sid)
            };
            return Value::from_int(len as i32).bits();
        }
        let res = vm.exec_get_length_slow(v);
        vm.sync_jit_ptrs();
        match res {
            Ok(out) => out.bits(),
            Err(e) => fail(vm, e),
        }
    }

    pub extern "C" fn jit_load_const(vm: *mut Vm, chunk_idx: u32, const_idx: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let ci = chunk_idx as usize;
        let idx = const_idx as usize;
        if let Some(chunk_cache) = vm.const_cache.get(ci) {
            if let Some(&v) = chunk_cache.get(idx) {
                if v != Value::EMPTY {
                    return v.bits();
                }
            }
        }
        let val = vm.load_const_val_slow(ci, idx);
        vm.sync_jit_ptrs();
        val.bits()
    }

    pub extern "C" fn jit_new_object(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let id = vm.heap.alloc_plain_obj();
        vm.objects_ptr = vm.heap.objects.as_ptr();
        vm.objects_len = vm.heap.objects.len();
        vm.objects_ptr_fixed = vm.heap.objects.is_fixed_mmap();
        vm.poll_jit_gc_request();
        Value::from_obj_id(id).bits()
    }

    pub extern "C" fn jit_new_object_literal(
        vm: *mut Vm,
        chunk_idx: u32,
        site_idx: u32,
        vals_ptr: *const u64,
        count: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let mut shape = vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id;
        if shape == u32::MAX {
            let keys = vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].keys.clone();
            shape = vm.heap.shapes.shape_for_keys(vm.heap.object_proto, &keys);
            vm.program.chunks[chunk_idx as usize].obj_sites[site_idx as usize].cached_shape_id = shape;
        }
        let slice = unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, count as usize) };
        let id = vm.heap.alloc_literal_obj(shape, slice);
        vm.objects_ptr = vm.heap.objects.as_ptr();
        vm.objects_len = vm.heap.objects.len();
        vm.objects_ptr_fixed = vm.heap.objects.is_fixed_mmap();
        if count as usize > INLINE_SLOTS {
            vm.overflow_headers_ptr = vm.heap.overflow_headers.as_ptr();
        }
        vm.poll_jit_gc_request();
        Value::from_obj_id(id).bits()
    }

    pub extern "C" fn jit_new_array(vm: *mut Vm, vals_ptr: *const u64, len: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let id = if len == 0 {
            vm.heap.alloc_empty_array()
        } else {
            let elems =
                unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) }
                    .to_vec();
            vm.heap.alloc_array(elems)
        };
        vm.sync_jit_ptrs();
        Value::from_obj_id(id).bits()
    }

    pub extern "C" fn jit_call(
        vm: *mut Vm,
        callee: u64,
        this_val: u64,
        args_ptr: *const u64,
        argc: u32,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let pushed_jit_frame = vm.maybe_push_active_jit_closure_frame();
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        let r = vm.call_value(Value::from_bits(callee), Value::from_bits(this_val), args);
        if pushed_jit_frame {
            vm.active_frames.pop();
        }
        match r {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_construct(vm: *mut Vm, callee: u64, args_ptr: *const u64, argc: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let pushed_jit_frame = vm.maybe_push_active_jit_closure_frame();
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        let r = vm.construct_value(Value::from_bits(callee), args);
        if pushed_jit_frame {
            vm.active_frames.pop();
        }
        match r {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_concat_str(vm: *mut Vm, vals_ptr: *const u64, count: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let slice = unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, count as usize) };
        match vm.concat_values_slice(slice) {
            Ok(v) => {
                vm.strings_ptr = vm.heap.strings.as_ptr();
                vm.poll_jit_gc_request();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_typeof(vm: *mut Vm, val: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        vm.js_typeof(Value::from_bits(val)).bits()
    }

    pub extern "C" fn jit_create_closure(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let oid = vm.heap.alloc_closure(target_chunk, Vec::new());
        vm.init_closure_proto(oid, target_chunk as usize);
        vm.sync_jit_ptrs();
        Value::from_obj_id(oid).bits()
    }

    /// Guarded logical site helper for JIT slow calls: updates top frame's `pc` ONLY if the top
    /// frame belongs to `chunk_idx`; otherwise pushes a temporary logical frame (preventing
    /// `DirectJit` or inlined callees from ever blaming the caller chunk!).
    #[inline]
    fn enter_jit_logical_site(vm: &mut Vm, chunk_idx: u32, op_pc: u32) -> Option<u32> {
        if let Some(top) = vm.active_frames.last_mut() {
            if top.chunk_idx == chunk_idx {
                let prev = top.pc;
                top.pc = op_pc;
                return Some(prev);
            }
        }
        vm.active_frames.push(CallFrame {
            this_val: Value::UNDEFINED,
            closure_obj: INVALID_OBJ,
            chunk_idx,
            pc: op_pc,
            flags: FRAME_JIT,
        });
        None
    }

    #[inline]
    fn leave_jit_logical_site(vm: &mut Vm, saved: Option<u32>) {
        match saved {
            Some(prev_pc) => {
                if let Some(top) = vm.active_frames.last_mut() {
                    top.pc = prev_pc;
                }
            }
            None => {
                vm.active_frames.pop();
            }
        }
    }

    #[inline(always)]
    fn unpack_site(site: u64) -> (u32, u32) {
        ((site >> 32) as u32, site as u32)
    }

    pub extern "C" fn jit_call_at(
        vm: *mut Vm,
        callee: u64,
        this_val: u64,
        args_ptr: *const u64,
        argc: u32,
        site: u64,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let callee_v = Value::from_bits(callee);
        let this_v = Value::from_bits(this_val);
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        // O(1) zero-frame-overhead inline dispatch for pure non-throwing built-in native hits:
        // 1 bounds check skips user closures (`oid >= fast_native_tags.len()`), 1 byte load skips
        // all other built-ins (`tag == 0`), and a compact jump table dispatches the 15 hottest
        // Tier-2 natives without `enter_jit_logical_site` / `call_value` / 18-field `sync_jit_ptrs`!
        if let Some(oid) = callee_v.as_obj_id() {
            let idx = oid as usize;
            if idx < vm.fast_native_tags.len() {
                let tag = unsafe { *vm.fast_native_tags.get_unchecked(idx) };
                if tag != 0 {
                    match tag {
                        1 if argc == 2 => {
                            let r = crate::jit_fastpaths::jit_str_replace_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                                args[1].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        2 if argc <= 2 => {
                            let s_bits = if argc >= 1 { args[0].bits() } else { Value::EMPTY.bits() };
                            let e_bits = if argc >= 2 { args[1].bits() } else { Value::EMPTY.bits() };
                            let r = crate::jit_fastpaths::jit_array_slice_fast(
                                vm, this_val, s_bits, e_bits,
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        3 if argc == 2 => {
                            let r = crate::jit_fastpaths::jit_object_assign2_fast(
                                vm,
                                args[0].bits(),
                                args[1].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        4 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_str_split1_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        5 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_str_match_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        6 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_object_values_fast(vm, args[0].bits());
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        7 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_object_create1_fast(vm, args[0].bits());
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        8 if argc == 2 => {
                            let r = crate::jit_fastpaths::jit_object_has_own_fast(
                                vm,
                                args[0].bits(),
                                args[1].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        9 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_object_has_own_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        10 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_array_includes1_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        11 if argc == 1 => {
                            let r = crate::jit_fastpaths::jit_array_index_of1_fast(
                                vm,
                                this_val,
                                args[0].bits(),
                            );
                            if r != Value::EMPTY.bits() {
                                return r;
                            }
                        }
                        12 => {
                            if let Some(wm_oid) = this_v.as_obj_id() {
                                let wm_obj = unsafe { vm.heap.objects.get_unchecked(wm_oid as usize) };
                                if wm_obj.kind == ObjKind::WeakMap {
                                    let k = args.first().copied().unwrap_or(Value::UNDEFINED);
                                    if k.is_obj() {
                                        let kb = k.bits();
                                        let wm = unsafe {
                                            vm.heap.weak_maps.get_unchecked_mut(wm_obj.extra as usize)
                                        };
                                        if wm.inline_key == kb {
                                            return wm.inline_val.bits();
                                        }
                                        if wm.entries.is_empty() {
                                            return Value::UNDEFINED.bits();
                                        }
                                        if let Some(&v) = wm.entries.get(&kb) {
                                            wm.inline_key = kb;
                                            wm.inline_val = v;
                                            return v.bits();
                                        }
                                        return Value::UNDEFINED.bits();
                                    }
                                }
                            }
                        }
                        13 => {
                            if let Some(wm_oid) = this_v.as_obj_id() {
                                let wm_obj = unsafe { vm.heap.objects.get_unchecked(wm_oid as usize) };
                                if wm_obj.kind == ObjKind::WeakMap {
                                    let k = args.first().copied().unwrap_or(Value::UNDEFINED);
                                    if k.is_obj() {
                                        let kb = k.bits();
                                        let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                                        let wm = unsafe {
                                            vm.heap.weak_maps.get_unchecked_mut(wm_obj.extra as usize)
                                        };
                                        if wm.entries.is_empty() {
                                            if wm.inline_key == 0 || wm.inline_key == kb {
                                                wm.inline_key = kb;
                                                wm.inline_val = val;
                                                return this_val;
                                            }
                                            let prev_k = wm.inline_key;
                                            let prev_v = wm.inline_val;
                                            wm.entries.reserve(4);
                                            wm.entries.insert(prev_k, prev_v);
                                        }
                                        wm.entries.insert(kb, val);
                                        wm.inline_key = kb;
                                        wm.inline_val = val;
                                        return this_val;
                                    }
                                }
                            }
                        }
                        14 => {
                            if let Some(t_oid) = args.first().copied().and_then(Value::as_obj_id) {
                                if let Some(sid) = args.get(1).copied().and_then(Value::as_str_id) {
                                    let obj = unsafe { vm.heap.objects.get_unchecked(t_oid as usize) };
                                    if obj.kind == ObjKind::Plain && (obj.flags & FLAG_HAS_OWN_META) == 0 {
                                        let shape = obj.shape;
                                        let cidx = ((shape.wrapping_mul(0x9E37_79B9) ^ sid) & REFLECT_SLOT_CACHE_MASK) as usize;
                                        let gc_gen = vm.heap.total_gc_runs as u32;
                                        let e = vm.reflect_slot_cache[cidx];
                                        if e.0 == shape && e.1 == sid && e.2 == gc_gen {
                                            let slot = e.3 as usize;
                                            if slot < INLINE_SLOTS {
                                                return obj.inline_slots[slot].bits();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        15 => {
                            if let Some(t_oid) = args.first().copied().and_then(Value::as_obj_id) {
                                if let Some(sid) = args.get(1).copied().and_then(Value::as_str_id) {
                                    let val_v = args.get(2).copied().unwrap_or(Value::UNDEFINED);
                                    let recv = if args.len() < 4 { args[0] } else { args[3] };
                                    if let Some(r_bits) =
                                        crate::proxy_reflect::reflect_set_inline_hit(vm, t_oid, sid, val_v, recv)
                                    {
                                        return r_bits;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let (chunk_idx, op_pc) = unpack_site(site);
        let saved = enter_jit_logical_site(vm, chunk_idx, op_pc);
        if let Some(oid) = callee_v.as_obj_id() {
            if oid == vm.orig_reflect_get_oid {
                let target = args.first().copied().unwrap_or(Value::UNDEFINED);
                let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                let recv = if args.len() < 3 { target } else { args[2] };
                let r = crate::proxy_reflect::reflect_get_fast(vm, target, key, recv);
                leave_jit_logical_site(vm, saved);
                return match r {
                    Ok((v, true)) => v.bits(),
                    Ok((v, false)) => {
                        vm.sync_jit_ptrs();
                        v.bits()
                    }
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
            if oid == vm.orig_reflect_set_oid {
                let target = args.first().copied().unwrap_or(Value::UNDEFINED);
                let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                let val = args.get(2).copied().unwrap_or(Value::UNDEFINED);
                let recv = if args.len() < 4 { target } else { args[3] };
                let r = crate::proxy_reflect::reflect_set_fast(vm, target, key, val, recv);
                leave_jit_logical_site(vm, saved);
                return match r {
                    Ok((v, true)) => v.bits(),
                    Ok((v, false)) => {
                        vm.sync_jit_ptrs();
                        v.bits()
                    }
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
            if oid == vm.orig_weak_map_get_oid {
                let k = args.first().copied().unwrap_or(Value::UNDEFINED);
                let r = crate::proxy_reflect::weak_map_get_fast(vm, this_v, k);
                leave_jit_logical_site(vm, saved);
                return match r {
                    Ok(v) => v.bits(),
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
            if oid == vm.orig_weak_map_set_oid {
                let k = args.first().copied().unwrap_or(Value::UNDEFINED);
                let v = args.get(1).copied().unwrap_or(Value::UNDEFINED);
                let r = crate::proxy_reflect::weak_map_set_fast(vm, this_v, k, v);
                leave_jit_logical_site(vm, saved);
                return match r {
                    Ok(out) => out.bits(),
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
            let (kind, extra) = {
                let obj = &vm.heap.objects[oid as usize];
                (obj.kind, obj.extra)
            };
            let res = match kind {
                ObjKind::Closure => {
                    if (chunk_idx as usize) < vm.jit_tiers.len()
                        && vm.jit_tiers[chunk_idx as usize] == JIT_TIER_BASELINE
                    {
                        let callee_chunk = vm.heap.closures[extra as usize].chunk_idx;
                        let recv_shape = this_v
                            .as_obj_id()
                            .map(|ro| vm.heap.objects[ro as usize].shape)
                            .unwrap_or(u32::MAX);
                        vm.record_call_feedback(chunk_idx as usize, op_pc, callee_chunk, recv_shape);
                    }
                    vm.call_closure_fast(oid, this_v, args)
                }
                ObjKind::NativeFn => {
                    let func = vm.heap.native_fns[extra as usize].func;
                    let prev_nt = vm.current_new_target;
                    vm.current_new_target = Value::UNDEFINED;
                    vm.native_depth += 1;
                    let out = func(vm, this_v, args);
                    vm.native_depth -= 1;
                    vm.current_new_target = prev_nt;
                    vm.post_native_sandbox_check(out)
                }
                _ => vm.call_value(callee_v, this_v, args),
            };
            leave_jit_logical_site(vm, saved);
            return match res {
                Ok(v) => {
                    vm.sync_jit_ptrs();
                    v.bits()
                }
                Err(e) => {
                    vm.sync_jit_ptrs();
                    fail(vm, e)
                }
            };
        }
        let res = vm.call_value(callee_v, this_v, args);
        leave_jit_logical_site(vm, saved);
        match res {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_construct_at(
        vm: *mut Vm,
        callee: u64,
        args_ptr: *const u64,
        argc: u32,
        site: u64,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let (chunk_idx, op_pc) = unpack_site(site);
        let saved = enter_jit_logical_site(vm, chunk_idx, op_pc);
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        let res = vm.construct_value(Value::from_bits(callee), args);
        leave_jit_logical_site(vm, saved);
        match res {
            Ok(v) => {
                vm.sync_jit_ptrs();
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_get_global_at(vm: *mut Vm, atom: u32, site: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let atom = Atom(atom);
        if let Some(v) = vm.get_global(atom) {
            return v.bits();
        }
        match vm.get_global_obj_fallback(atom) {
            Ok(Some(v)) => {
                vm.sync_jit_ptrs();
                return v.bits();
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                return fail(vm, e);
            }
            Ok(None) => {}
        }
        let (chunk_idx, op_pc) = unpack_site(site);
        let saved = enter_jit_logical_site(vm, chunk_idx, op_pc);
        let name = vm.interner.resolve(atom).to_owned();
        let (hint, rep) = match vm.suggest_reference_error(&name) {
            Some((h, r)) => (Some(h), Some(r)),
            None => (None, None),
        };
        let err = vm.alloc_rich_error(
            "ReferenceError",
            format!("{name} is not defined"),
            Some(codes::E3001_REFERENCE_ERROR),
            hint,
            rep,
            None,
        );
        leave_jit_logical_site(vm, saved);
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    pub extern "C" fn jit_get_prop_at(
        vm: *mut Vm,
        obj: u64,
        ic_idx: u32,
        site: u64,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let obj_val = Value::from_bits(obj);
        let (chunk_idx, op_pc) = unpack_site(site);
        let saved = enter_jit_logical_site(vm, chunk_idx, op_pc);
        if let Some(oid) = obj_val.as_obj_id() {
            if unsafe { vm.heap.objects.get_unchecked(oid as usize).kind } == ObjKind::Proxy {
                let atom = unsafe {
                    vm.program
                        .chunks
                        .get_unchecked(chunk_idx as usize)
                        .prop_ics
                        .get_unchecked(ic_idx as usize)
                        .atom
                };
                let key_val = vm.atom_to_str_val(atom);
                let res = crate::proxy_reflect::proxy_get_normalized(vm, oid, key_val, obj_val);
                leave_jit_logical_site(vm, saved);
                return match res {
                    Ok(v) => {
                        if vm.objects_ptr != vm.heap.objects.as_ptr()
                            || vm.objects_len != vm.heap.objects.len()
                            || vm.array_headers_ptr != vm.heap.array_headers.as_ptr()
                            || vm.upvalues_ptr != vm.heap.upvalues.as_mut_ptr()
                            || vm.regs_ptr != vm.regs.as_mut_ptr()
                            || vm.strings_ptr != vm.heap.strings.as_ptr()
                        {
                            vm.sync_jit_ptrs();
                        }
                        v.bits()
                    }
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
        }
        let res = vm.get_prop_ic(obj_val, chunk_idx as usize, ic_idx as usize);
        leave_jit_logical_site(vm, saved);
        match res {
            Ok(v) => {
                if vm.objects_ptr != vm.heap.objects.as_ptr()
                    || vm.objects_len != vm.heap.objects.len()
                    || vm.array_headers_ptr != vm.heap.array_headers.as_ptr()
                    || vm.overflow_headers_ptr != vm.heap.overflow_headers.as_ptr()
                    || vm.upvalues_ptr != vm.heap.upvalues.as_mut_ptr()
                    || vm.regs_ptr != vm.regs.as_mut_ptr()
                    || vm.strings_ptr != vm.heap.strings.as_ptr()
                {
                    vm.sync_jit_ptrs();
                }
                v.bits()
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }

    pub extern "C" fn jit_set_prop_at(
        vm: *mut Vm,
        obj: u64,
        val: u64,
        ic_idx: u32,
        site: u64,
    ) -> u64 {
        let vm = unsafe { &mut *vm };
        let obj_val = Value::from_bits(obj);
        let val_v = Value::from_bits(val);
        let (chunk_idx, op_pc) = unpack_site(site);
        let saved = enter_jit_logical_site(vm, chunk_idx, op_pc);
        if let Some(oid) = obj_val.as_obj_id() {
            if unsafe { vm.heap.objects.get_unchecked(oid as usize).kind } == ObjKind::Proxy {
                let atom = unsafe {
                    vm.program
                        .chunks
                        .get_unchecked(chunk_idx as usize)
                        .prop_ics
                        .get_unchecked(ic_idx as usize)
                        .atom
                };
                let key_val = vm.atom_to_str_val(atom);
                let res =
                    crate::proxy_reflect::proxy_set_normalized(vm, oid, key_val, val_v, obj_val);
                leave_jit_logical_site(vm, saved);
                return match res {
                    Ok(_) => {
                        if vm.objects_ptr != vm.heap.objects.as_ptr()
                            || vm.objects_len != vm.heap.objects.len()
                            || vm.array_headers_ptr != vm.heap.array_headers.as_ptr()
                            || vm.upvalues_ptr != vm.heap.upvalues.as_mut_ptr()
                            || vm.regs_ptr != vm.regs.as_mut_ptr()
                            || vm.strings_ptr != vm.heap.strings.as_ptr()
                        {
                            vm.sync_jit_ptrs();
                        }
                        0
                    }
                    Err(e) => {
                        vm.sync_jit_ptrs();
                        fail(vm, e)
                    }
                };
            }
        }
        let res = vm.set_prop_ic(obj_val, val_v, chunk_idx as usize, ic_idx as usize);
        leave_jit_logical_site(vm, saved);
        match res {
            Ok(()) => {
                if vm.objects_ptr != vm.heap.objects.as_ptr()
                    || vm.objects_len != vm.heap.objects.len()
                    || vm.array_headers_ptr != vm.heap.array_headers.as_ptr()
                    || vm.overflow_headers_ptr != vm.heap.overflow_headers.as_ptr()
                    || vm.upvalues_ptr != vm.heap.upvalues.as_mut_ptr()
                    || vm.regs_ptr != vm.regs.as_mut_ptr()
                    || vm.strings_ptr != vm.heap.strings.as_ptr()
                {
                    vm.sync_jit_ptrs();
                }
                0
            }
            Err(e) => {
                vm.sync_jit_ptrs();
                fail(vm, e)
            }
        }
    }
}

// ---------- Stack-allocated key formatters & VM native helpers ----------

#[inline]
fn format_i32_stack(n: i32, buf: &mut [u8; 16]) -> &str {
    if n == 0 {
        buf[0] = b'0';
        return unsafe { std::str::from_utf8_unchecked(&buf[..1]) };
    }
    let neg = n < 0;
    let mut u = n.unsigned_abs();
    let mut pos = buf.len();
    while u > 0 {
        pos -= 1;
        buf[pos] = b'0' + (u % 10) as u8;
        u /= 10;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

#[inline]
fn format_u32_stack(mut n: u32, buf: &mut [u8; 16]) -> &str {
    if n == 0 {
        buf[0] = b'0';
        // SAFETY: `b'0'` is valid UTF-8.
        return unsafe { std::str::from_utf8_unchecked(&buf[..1]) };
    }
    let mut pos = buf.len();
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    // SAFETY: only ASCII digits were written.
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

#[inline]
fn format_sym_key_stack(sym_id: u32, buf: &mut [u8; 24]) -> &str {
    const PREFIX: &[u8] = b"\x01sym:";
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    let mut nbuf = [0u8; 16];
    let num_s = format_u32_stack(sym_id, &mut nbuf);
    let total = PREFIX.len() + num_s.len();
    buf[PREFIX.len()..total].copy_from_slice(num_s.as_bytes());
    // SAFETY: prefix and digits are valid UTF-8.
    unsafe { std::str::from_utf8_unchecked(&buf[..total]) }
}

/// ECMA-262 §6.1.7 canonical array index (`0..=u32::MAX - 1`, no leading zeros except `"0"`).
#[inline]
pub(crate) fn parse_canonical_array_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b.len() > 1 && b[0] == b'0' {
        return None;
    }
    let mut v: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
    }
    if v < u32::MAX as u64 {
        Some(v as u32)
    } else {
        None
    }
}

/// Native `%GeneratorPrototype%.next(value)`
fn generator_next(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let out = if arg.is_undefined() {
        if let Some(gen_oid) = this.as_obj_id() {
            let obj = vm.heap.objects[gen_oid as usize];
            if obj.kind == ObjKind::Generator && obj.extra != NO_EXTRA {
                let gid = obj.extra as usize;
                let (is_async, is_simple, g_state, g_chunk) = {
                    let g = &vm.heap.generators[gid];
                    (g.is_async, g.is_simple, g.state, g.chunk_idx as usize)
                };
                if !is_async
                    && is_simple
                    && matches!(
                        g_state,
                        GeneratorState::SuspendedYield | GeneratorState::SuspendedStart
                    )
                    && vm.is_chunk_fast_gen(g_chunk)
                {
                    vm.step_simple_gen_chain(gen_oid, gid).map(|step| match step {
                        GenStepOut::YieldVal(v) => vm.make_iter_result(v, false),
                        GenStepOut::YieldObj(obj_res) => obj_res,
                        GenStepOut::Done(v) => vm.make_iter_result(v, true),
                        GenStepOut::SuspendedAwait { .. } => {
                            vm.make_iter_result(Value::UNDEFINED, true)
                        }
                    })
                } else {
                    vm.resume_generator(this, GenResume::Next(arg), false)
                }
            } else {
                vm.resume_generator(this, GenResume::Next(arg), false)
            }
        } else {
            vm.resume_generator(this, GenResume::Next(arg), false)
        }
    } else {
        vm.resume_generator(this, GenResume::Next(arg), false)
    };
    if dec {
        vm.native_depth += 1;
    }
    out
}

/// Native `%GeneratorPrototype%.return(value)`
fn generator_return(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let out = vm.resume_generator(this, GenResume::Return(arg), false);
    if dec {
        vm.native_depth += 1;
    }
    out
}

/// Native `%GeneratorPrototype%.throw(exception)`
fn generator_throw(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let out = vm.resume_generator(this, GenResume::Throw(arg), false);
    if dec {
        vm.native_depth += 1;
    }
    out
}

fn async_iterator_self(_vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(this)
}

fn internal_promise_resolve(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(pid) = this.as_int() {
        let v = args.first().copied().unwrap_or(Value::UNDEFINED);
        vm.settle_promise(pid as u32, PromiseState::Fulfilled, v);
    }
    Ok(Value::UNDEFINED)
}

fn internal_promise_reject(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(pid) = this.as_int() {
        let r = args.first().copied().unwrap_or(Value::UNDEFINED);
        vm.settle_promise(pid as u32, PromiseState::Rejected, r);
    }
    Ok(Value::UNDEFINED)
}

fn internal_async_resume(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(gen_oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let Some(out_prom_oid) = args.first().copied().and_then(Value::as_obj_id) else {
        return Ok(Value::UNDEFINED);
    };
    let is_throw = args.get(1).copied().unwrap_or(Value::FALSE) == Value::TRUE;
    let resume_val = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let out_pid = vm.heap.objects[out_prom_oid as usize].extra;
    let gid = vm.heap.objects[gen_oid as usize].extra as usize;
    let resume = if is_throw {
        GenResume::Throw(resume_val)
    } else {
        GenResume::Next(resume_val)
    };
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let step = vm.resume_generator_core(gen_oid, gid, resume, false);
    if dec {
        vm.native_depth += 1;
    }
    if vm.is_sandbox_terminated() {
        return Ok(Value::UNDEFINED);
    }
    match step {
        Ok(GenStepOut::Done(ret_val)) => {
            vm.adopt_value_into_promise(out_pid, ret_val);
        }
        Ok(GenStepOut::SuspendedAwait {
            gen_oid: next_gen_oid,
            awaited_oid,
        }) => {
            vm.attach_async_resume_reaction(awaited_oid, next_gen_oid, out_prom_oid);
        }
        Ok(GenStepOut::YieldVal(v)) | Ok(GenStepOut::YieldObj(v)) => {
            vm.adopt_value_into_promise(out_pid, v);
        }
        Err(err_val) => {
            vm.settle_promise(out_pid, PromiseState::Rejected, err_val);
        }
    }
    Ok(Value::UNDEFINED)
}

/// Native `%AsyncGeneratorPrototype%.next(value)`
fn async_generator_next(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let res = vm.resume_generator(this, GenResume::Next(arg), true);
    if dec {
        vm.native_depth += 1;
    }
    match res {
        Ok(v) => Ok(vm.alloc_resolved_promise(v)),
        Err(e) if vm.is_sandbox_terminated() => Err(e),
        Err(e) => Ok(vm.alloc_rejected_promise(e)),
    }
}

/// Native `%AsyncGeneratorPrototype%.return(value)`
fn async_generator_return(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let res = vm.resume_generator(this, GenResume::Return(arg), true);
    if dec {
        vm.native_depth += 1;
    }
    match res {
        Ok(v) => Ok(vm.alloc_resolved_promise(v)),
        Err(e) if vm.is_sandbox_terminated() => Err(e),
        Err(e) => Ok(vm.alloc_rejected_promise(e)),
    }
}

/// Native `%AsyncGeneratorPrototype%.throw(exception)`
fn async_generator_throw(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let dec = vm.native_depth > 0;
    if dec {
        vm.native_depth -= 1;
    }
    let res = vm.resume_generator(this, GenResume::Throw(arg), true);
    if dec {
        vm.native_depth += 1;
    }
    match res {
        Ok(v) => Ok(vm.alloc_resolved_promise(v)),
        Err(e) if vm.is_sandbox_terminated() => Err(e),
        Err(e) => Ok(vm.alloc_rejected_promise(e)),
    }
}

/// Native `%AsyncFunction%` intrinsic constructor
fn async_function_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if !vm.sandbox.config.allow_eval {
        return Err(vm.alloc_rich_error(
            "EvalError",
            "Code generation from strings disallowed by sandbox".to_owned(),
            None,
            None,
            None,
            None,
        ));
    }
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let mut p = String::new();
        for (i, &a) in args[..last].iter().enumerate() {
            if i > 0 {
                p.push(',');
            }
            p.push_str(&builtins::to_string_checked(vm, a)?);
        }
        let b = builtins::to_string_checked(vm, args[last])?;
        (p, b)
    };
    let src = format!("(async function anonymous({params}\n) {{\n{body}\n}})");
    match vm.eval(&src) {
        Ok(v) => Ok(v),
        Err(e) => Err(e.thrown),
    }
}

/// Native `%AsyncGeneratorFunction%` intrinsic constructor
fn async_generator_function_ctor(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    if !vm.sandbox.config.allow_eval {
        return Err(vm.alloc_rich_error(
            "EvalError",
            "Code generation from strings disallowed by sandbox".to_owned(),
            None,
            None,
            None,
            None,
        ));
    }
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let mut p = String::new();
        for (i, &a) in args[..last].iter().enumerate() {
            if i > 0 {
                p.push(',');
            }
            p.push_str(&vm.try_to_string_implicit(a)?);
        }
        let b = vm.try_to_string_implicit(args[last])?;
        (p, b)
    };
    let src = format!("(async function* anonymous({params}\n) {{\n{body}\n}})");
    match vm.eval(&src) {
        Ok(v) => Ok(v),
        Err(e) => Err(e.thrown),
    }
}

/// Native `%GeneratorFunction%` intrinsic constructor: `GeneratorFunction(p1, ..., body)`
fn generator_function_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if !vm.sandbox.config.allow_eval {
        return Err(vm.alloc_rich_error(
            "EvalError",
            "Code generation from strings disallowed by sandbox".to_owned(),
            None,
            None,
            None,
            None,
        ));
    }
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let mut p = String::new();
        for (i, &a) in args[..last].iter().enumerate() {
            if i > 0 {
                p.push(',');
            }
            p.push_str(&vm.try_to_string_implicit(a)?);
        }
        let b = vm.try_to_string_implicit(args[last])?;
        (p, b)
    };
    let src = format!("(function* anonymous({params}\n) {{\n{body}\n}})");
    match vm.eval(&src) {
        Ok(v) => Ok(v),
        Err(e) => Err(e.thrown),
    }
}

/// Native `[Symbol.iterator]` attached to `arguments` objects (snapshots `this[0..this.length]`).
fn arguments_values_iter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(vm.throw_type_error("Cannot convert undefined or null to object"));
    }
    let len_key = Value::from_str_id(vm.heap.alloc_str("length"));
    let len_val = vm.get_elem(this, len_key)?;
    let len_num = vm.try_to_number(len_val)?;
    let len = if len_num.is_nan() || len_num <= 0.0 {
        0usize
    } else if !len_num.is_finite() {
        MAX_DENSE_ARRAY_LEN
    } else {
        (len_num.trunc() as usize).min(MAX_DENSE_ARRAY_LEN)
    };
    let root_mark = vm.temp_roots.len();
    for i in 0..len {
        match vm.get_elem(this, Value::from_int(i as i32)) {
            Ok(item) => vm.temp_roots.push(item),
            Err(e) => {
                vm.temp_roots.truncate(root_mark);
                return Err(e);
            }
        }
    }
    let elems = vm.temp_roots[root_mark..].to_vec();
    vm.temp_roots.truncate(root_mark);
    let tmp_arr = vm.heap.alloc_array(elems);
    let aid = vm.heap.objects[tmp_arr as usize].extra;
    let iter = vm.heap.alloc_iter(IterKind::Array { aid, oid: tmp_arr });
    Ok(Value::from_obj_id(iter))
}

fn guarded_object_define_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if let (Some(oid), Some(doid)) = (obj.as_obj_id(), desc.as_obj_id()) {
        let target_obj = vm.heap.objects[oid as usize];
        if target_obj.kind == ObjKind::Array && !key.is_sym() {
            let sparse_idx = if let Some(i) = key.as_int() {
                if i >= 0 && (i as usize) >= MAX_DENSE_ARRAY_LEN {
                    Some((i as u32, None))
                } else {
                    None
                }
            } else if let Some(sid) = key.as_str_id() {
                parse_canonical_array_index(vm.heap.str_ref(sid))
                    .filter(|&idx| (idx as usize) >= MAX_DENSE_ARRAY_LEN)
                    .map(|idx| (idx, Some(sid)))
            } else {
                let ks = vm.val_to_rust_string(key);
                parse_canonical_array_index(&ks)
                    .filter(|&idx| (idx as usize) >= MAX_DENSE_ARRAY_LEN)
                    .map(|idx| (idx, None))
            };
            if let Some((idx, opt_sid)) = sparse_idx {
                let has_get_or_set = vm.heap.get_prop_chain(doid, atoms::GET).is_some()
                    || vm.heap.get_prop_chain(doid, atoms::SET_FN).is_some();
                if !has_get_or_set {
                    let atom = if let Some(sid) = opt_sid {
                        vm.str_id_to_atom(sid)
                    } else {
                        vm.u32_key_atom(idx)
                    };
                    let exists = vm.heap.get_own_prop(oid, atom).is_some()
                        || vm.heap.accessors.contains_key(&(oid, atom));
                    if !exists && (target_obj.flags & FLAG_NON_EXTENSIBLE) != 0 {
                        return Err(vm.throw_type_error(format!(
                            "Cannot define property {idx}, object is not extensible"
                        )));
                    }
                    if let Some((val, _, _)) = vm.heap.get_prop_chain(doid, atoms::VALUE) {
                        vm.set_array_index(oid, target_obj.extra as usize, idx, val, false)?;
                    } else if !exists {
                        vm.set_array_index(
                            oid,
                            target_obj.extra as usize,
                            idx,
                            Value::UNDEFINED,
                            false,
                        )?;
                    }
                    return Ok(obj);
                }
            }
        }
    }
    if let Some(orig) = vm.orig_define_property {
        return orig(vm, this, args);
    }
    Ok(obj)
}

fn guarded_object_define_properties(
    vm: &mut Vm,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let props = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if let (Some(oid), Some(poid)) = (obj.as_obj_id(), props.as_obj_id()) {
        if vm.heap.objects[oid as usize].kind == ObjKind::Array {
            let pshape = vm.heap.objects[poid as usize].shape;
            let prop_order = &vm.heap.shapes.get(pshape).prop_order;
            let needs_guard = prop_order.iter().any(|&atom| {
                let s = vm.interner.resolve(atom);
                parse_canonical_array_index(s)
                    .is_some_and(|idx| (idx as usize) >= MAX_DENSE_ARRAY_LEN)
            });
            if needs_guard {
                let mut indices: Vec<(u32, Atom, u16)> = Vec::new();
                let mut strings: Vec<(Atom, u16)> = Vec::new();
                for (slot, &atom) in prop_order.iter().enumerate() {
                    let s = vm.interner.resolve(atom);
                    if s.starts_with("\x01sym:") {
                        continue;
                    }
                    if let Some(idx) = parse_canonical_array_index(s) {
                        indices.push((idx, atom, slot as u16));
                    } else {
                        strings.push((atom, slot as u16));
                    }
                }
                indices.sort_unstable_by_key(|&(idx, _, _)| idx);
                let mut ordered: Vec<(Atom, u16)> = Vec::with_capacity(indices.len() + strings.len());
                for (_, a, s) in indices {
                    ordered.push((a, s));
                }
                ordered.extend(strings);
                for (atom, slot) in ordered {
                    let desc = vm.heap.get_slot(poid, slot);
                    let ks = vm.interner.resolve(atom).to_owned();
                    let k_val = Value::from_str_id(vm.heap.alloc_str(&ks));
                    guarded_object_define_property(vm, Value::UNDEFINED, &[obj, k_val, desc])?;
                }
                return Ok(obj);
            }
        }
    }
    if let Some(orig) = vm.orig_define_properties {
        return orig(vm, this, args);
    }
    Ok(obj)
}

fn guarded_array_ctor(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.len() == 1 && args[0].is_number() {
        let n = args[0].as_number().unwrap();
        if !n.is_finite() || n < 0.0 || n >= 4294967296.0 || n.fract() != 0.0 {
            return Err(vm.throw_range_error("Invalid array length"));
        }
        let u = n as usize;
        if u > MAX_DENSE_ARRAY_LEN {
            let oid = vm.heap.alloc_array(Vec::new());
            let aid = vm.heap.objects[oid as usize].extra;
            vm.heap.array_sparse_lengths.insert(aid, (u as u32, oid));
            vm.has_sparse_arrays = 1;
            return Ok(Value::from_obj_id(oid));
        }
    }
    if let Some(orig) = vm.orig_array_ctor {
        return orig(vm, this, args);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
}

// ============================================================================
// v0.7 Phase 1A: Stack Capture Skipping, BaseRuntimeImage, RequestCheckpoint,
// and Zero-JSON Direct Value / Shape Embedder Primitives
// ============================================================================

#[derive(Clone)]
struct HeapImage {
    objects: Vec<JsObject>,
    overflow_slots: Vec<Vec<Value>>,
    strings: Vec<crate::heap::JsStr>,
    str_intern: FxHashMap<crate::heap::JsStr, u32>,
    arrays: Vec<Vec<Value>>,
    array_sparse_lengths: FxHashMap<u32, (u32, u32)>,
    closures: Vec<crate::heap::ClosureData>,
    upvalues: Vec<UpvalueState>,
    native_fns: Vec<crate::heap::NativeFnData>,
    bound_fns: Vec<crate::heap::BoundFnData>,
    maps: Vec<crate::heap::MapData>,
    sets: Vec<crate::heap::SetData>,
    dates: Vec<f64>,
    regexps: Vec<crate::heap::RegExpData>,
    regexp_match_shape: ShapeId,
    errors: Vec<ErrorData>,
    prepared_error_stacks: FxHashMap<u32, Value>,
    promises: Vec<PromiseData>,
    iters: Vec<crate::heap::IterData>,
    generators: Vec<GeneratorData>,
    bigints: Vec<crate::bigint::BigIntVal>,
    array_buffers: Vec<ArrayBufferData>,
    typed_arrays: Vec<crate::heap::TypedArrayData>,
    data_views: Vec<crate::heap::DataViewData>,
    proxies: Vec<crate::heap::ProxyData>,
    weak_maps: Vec<crate::heap::WeakMapData>,
    weak_sets: Vec<crate::heap::WeakSetData>,
    weak_refs: Vec<crate::heap::WeakRefData>,
    module_namespaces: Vec<crate::heap::ModuleNamespaceData>,
    symbols: Vec<Option<Box<str>>>,
    accessors: FxHashMap<(u32, Atom), crate::heap::Accessor>,
    accessor_atoms_bloom: u64,
    accessors_tracked_len: usize,
    shapes: crate::shape::ShapeTable,

    object_proto: u32,
    array_proto: u32,
    function_proto: u32,
    string_proto: u32,
    number_proto: u32,
    map_proto: u32,
    set_proto: u32,
    date_proto: u32,
    regexp_proto: u32,
    error_proto: u32,
    type_error_proto: u32,
    reference_error_proto: u32,
    range_error_proto: u32,
    syntax_error_proto: u32,
    uri_error_proto: u32,
    eval_error_proto: u32,
    promise_proto: u32,
    iterator_proto: u32,
    async_iterator_proto: u32,
    generator_proto: u32,
    generator_fn_proto: u32,
    async_fn_proto: u32,
    async_generator_proto: u32,
    async_generator_fn_proto: u32,
    boolean_proto: u32,
    symbol_proto: u32,
    bigint_proto: u32,
    array_buffer_proto: u32,
    shared_array_buffer_proto: u32,
    typed_array_proto: u32,
    typed_array_protos: [u32; crate::heap::TypedArrayKind::COUNT],
    data_view_proto: u32,
    weak_map_proto: u32,
    weak_set_proto: u32,
    weak_ref_proto: u32,
    finalization_registry_proto: u32,
    suppressed_error_proto: u32,
    disposable_stack_proto: u32,
    async_disposable_stack_proto: u32,
    finalization_registries: Vec<crate::heap::FinalizationRegistryData>,
    finalization_registry_by_oid: FxHashMap<u32, usize>,
    pending_finalizers: Vec<(Value, Value)>,
    disposable_stacks: Vec<crate::heap::DisposableStackData>,
    disposable_stack_by_oid: FxHashMap<u32, usize>,

    plain_root_shape: ShapeId,
    array_root_shape: ShapeId,
    fn_root_shape: ShapeId,
    map_root_shape: ShapeId,
    set_root_shape: ShapeId,
    date_root_shape: ShapeId,
    regexp_root_shape: ShapeId,
    error_root_shape: ShapeId,
    type_error_root_shape: ShapeId,
    reference_error_root_shape: ShapeId,
    range_error_root_shape: ShapeId,
    syntax_error_root_shape: ShapeId,
    uri_error_root_shape: ShapeId,
    eval_error_root_shape: ShapeId,
    promise_root_shape: ShapeId,
    iterator_root_shape: ShapeId,
    arr_iter_root_shape: ShapeId,
    generator_root_shape: ShapeId,
    generator_fn_root_shape: ShapeId,
    async_generator_root_shape: ShapeId,
    async_generator_fn_root_shape: ShapeId,
    array_buffer_root_shape: ShapeId,
    shared_array_buffer_root_shape: ShapeId,
    typed_array_root_shapes: [ShapeId; crate::heap::TypedArrayKind::COUNT],
    data_view_root_shape: ShapeId,
    weak_map_root_shape: ShapeId,
    weak_set_root_shape: ShapeId,
    weak_ref_root_shape: ShapeId,
    iter_result_shape: ShapeId,
    bigint_zero_id: u32,
    bigint_one_id: u32,
    has_heap_bigints: bool,

    free_objects: Vec<u32>,
    free_arrays: Vec<u32>,
    free_overflow: Vec<u32>,
    free_strings: Vec<u32>,
    free_closures: Vec<u32>,
    free_upvalues: Vec<u32>,
    free_maps: Vec<u32>,
    free_sets: Vec<u32>,
    free_dates: Vec<u32>,
    free_regexps: Vec<u32>,
    free_errors: Vec<u32>,
    free_promises: Vec<u32>,
    free_iters: Vec<u32>,
    free_generators: Vec<u32>,
    free_bigints: Vec<u32>,
    free_array_buffers: Vec<u32>,
    free_typed_arrays: Vec<u32>,
    free_data_views: Vec<u32>,
    free_proxies: Vec<u32>,
    free_weak_maps: Vec<u32>,
    free_weak_sets: Vec<u32>,
    free_weak_refs: Vec<u32>,
    free_module_namespaces: Vec<u32>,
    free_bound_fns: Vec<u32>,
    free_native_fns: Vec<u32>,

    str_l1: [[u64; 2]; 256],
    ascii_char_sids: [u32; 128],
    clean_spread_shapes: FxHashSet<ShapeId>,
    shape_keys_cache: FxHashMap<ShapeId, Vec<u32>>,
    shape_own_keys_cache: FxHashMap<ShapeId, (Vec<Atom>, Vec<u32>)>,
    shape_enum_keys_cache: FxHashMap<ShapeId, crate::heap::ShapeEnumKeys>,
}

/// Move-safe, `Send + Sync` immutable clone of a post-bootstrap `Vm` image (e.g. post-`setup.js`).
///
/// Constructing fresh isolates via [`Vm::from_base_image`] skips 100% of bootstrap parsing,
/// bytecode compilation, and script evaluation while re-establishing all internal JIT/heap pointers.
#[derive(Clone)]
pub struct BaseRuntimeImage {
    heap: HeapImage,
    interner: Interner,
    program: CompiledProgram,
    global_slots: Vec<Value>,
    global_obj: u32,
    proto_epoch: u64,
    arguments_iter_fn: u32,
    orig_define_property: Option<NativeFnPtr>,
    orig_define_properties: Option<NativeFnPtr>,
    orig_array_ctor: Option<NativeFnPtr>,
    orig_array_iter: Option<Value>,
    orig_string_iter: Option<Value>,
    orig_map_iter: Option<Value>,
    orig_set_iter: Option<Value>,
    orig_iter_proto_iter: Option<Value>,
    orig_gen_next: Option<Value>,
    gen_next_clean_epoch: u64,
    clean_proxy_proto_epoch: u64,
    proxy_trap_atoms: [Atom; 13],
    sym_iter_atom: Option<Atom>,
    atom_get_own_prop_desc: Atom,
    sources_snapshot: Vec<(String, String, SourceKind, Option<OffsetMap>)>,
    orig_array_push_oid: u32,
    orig_weak_map_get_oid: u32,
    orig_weak_map_set_oid: u32,
    orig_reflect_get_oid: u32,
    orig_reflect_set_oid: u32,
    web_apis_state: crate::web_apis::WebApisState,
    web_streams_state: crate::web_streams::WebStreamsState,
    clean_array_proto_shape: u32,
    clean_object_proto_shape: u32,
    array_or_obj_proto_has_accessor: bool,
    orig_regexp_exec_val: Value,
    orig_regexp_test_val: Value,
    orig_regexp_li_getter: Value,
    orig_regexp_li_setter: Value,
    typeof_str_bits: [u64; 8],
    orig_array_is_array_oid: u32,
    orig_regexp_test_oid: u32,
    orig_fn_has_instance_oid: u32,
    async_resume_fn_oid: u32,
    async_dummy_prom_oid: u32,
    missing_stub_enabled: bool,
    array_iter_clean_epoch: u64,
    orig_iter_next: Option<Value>,
    arr_iter_proto: u32,
    orig_arr_iter_next: Option<Value>,
    regexp_proto_clean_epoch: u64,
    orig_regexp_exec_oid: u32,
    orig_str_slice_oid: u32,
    orig_str_char_code_at_oid: u32,
    orig_str_index_of_oid: u32,
    orig_str_starts_with_oid: u32,
    orig_array_pop_oid: u32,
    orig_object_keys_oid: u32,
    orig_object_entries_oid: u32,
    orig_reflect_own_keys_oid: u32,
    orig_map_get_oid: u32,
    orig_map_has_oid: u32,
    orig_map_set_oid: u32,
    orig_set_has_oid: u32,
    orig_set_add_oid: u32,
    orig_dv_get_uint32_oid: u32,
    orig_dv_set_uint32_oid: u32,
    orig_dv_get_uint16_oid: u32,
    orig_dv_set_uint16_oid: u32,
    orig_dv_get_int32_oid: u32,
    orig_dv_set_int32_oid: u32,
    orig_dv_get_float64_oid: u32,
    orig_dv_set_float64_oid: u32,
    orig_object_values_oid: u32,
    orig_object_assign_oid: u32,
    orig_str_replace_oid: u32,
    orig_str_match_oid: u32,
    orig_str_split_oid: u32,
    orig_object_create_oid: u32,
    orig_object_has_own_oid: u32,
    orig_obj_has_own_prop_oid: u32,
    orig_array_slice_oid: u32,
    orig_array_includes_oid: u32,
    orig_array_index_of_oid: u32,
    error_ctor_oid: u32,
    callsite_proto: u32,
    module_cache: FxHashMap<String, u32>,
    module_meta_cache: FxHashMap<String, u32>,
    module_env_roots: Vec<u32>,
    module_records: FxHashMap<String, crate::modules::ModuleRecord>,
    module_cells: Vec<crate::modules::BindingCell>,
    internal_store_atoms: [Atom; INTERNAL_STORE_COUNT],
    cached_atoms: CachedCommonAtoms,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BaseRuntimeImage>();
};

/// Fast per-request arena checkpoint captured after module evaluation on a warm `Vm`.
///
/// [`Vm::restore_request_checkpoint`] restores every pre-watermark mutable arena prefix and
/// truncates post-watermark allocations while keeping `Heap::shapes` strictly monotonic and
/// preserving 100% of compiled Baseline & Tier-2 JIT machine code hot across requests.
#[derive(Clone)]
pub struct RequestCheckpoint {
    objects: Vec<JsObject>,
    overflow_slots: Vec<Vec<Value>>,
    strings: Vec<crate::heap::JsStr>,
    str_intern: FxHashMap<crate::heap::JsStr, u32>,
    str_l1: [[u64; 2]; 256],
    arrays: Vec<Vec<Value>>,
    array_sparse_lengths: FxHashMap<u32, (u32, u32)>,
    closures: Vec<crate::heap::ClosureData>,
    upvalues: Vec<UpvalueState>,
    native_fns: Vec<crate::heap::NativeFnData>,
    bound_fns: Vec<crate::heap::BoundFnData>,
    maps: Vec<crate::heap::MapData>,
    sets: Vec<crate::heap::SetData>,
    dates: Vec<f64>,
    regexps: Vec<crate::heap::RegExpData>,
    errors: Vec<ErrorData>,
    prepared_error_stacks: FxHashMap<u32, Value>,
    promises: Vec<PromiseData>,
    iters: Vec<crate::heap::IterData>,
    generators: Vec<GeneratorData>,
    bigints: Vec<crate::bigint::BigIntVal>,
    array_buffers: Vec<ArrayBufferData>,
    typed_arrays: Vec<crate::heap::TypedArrayData>,
    data_views: Vec<crate::heap::DataViewData>,
    proxies: Vec<crate::heap::ProxyData>,
    weak_maps: Vec<crate::heap::WeakMapData>,
    weak_sets: Vec<crate::heap::WeakSetData>,
    weak_refs: Vec<crate::heap::WeakRefData>,
    module_namespaces: Vec<crate::heap::ModuleNamespaceData>,
    symbols: Vec<Option<Box<str>>>,
    accessors: FxHashMap<(u32, Atom), crate::heap::Accessor>,
    accessor_atoms_bloom: u64,
    accessors_tracked_len: usize,
    accessors_gen: u64,
    finalization_registries: Vec<crate::heap::FinalizationRegistryData>,
    finalization_registry_by_oid: FxHashMap<u32, usize>,
    pending_finalizers: Vec<(Value, Value)>,
    disposable_stacks: Vec<crate::heap::DisposableStackData>,
    disposable_stack_by_oid: FxHashMap<u32, usize>,

    free_objects: Vec<u32>,
    free_arrays: Vec<u32>,
    free_overflow: Vec<u32>,
    free_strings: Vec<u32>,
    free_closures: Vec<u32>,
    free_upvalues: Vec<u32>,
    free_maps: Vec<u32>,
    free_sets: Vec<u32>,
    free_dates: Vec<u32>,
    free_regexps: Vec<u32>,
    free_errors: Vec<u32>,
    free_promises: Vec<u32>,
    free_iters: Vec<u32>,
    free_generators: Vec<u32>,
    free_bigints: Vec<u32>,
    free_array_buffers: Vec<u32>,
    free_typed_arrays: Vec<u32>,
    free_data_views: Vec<u32>,
    free_proxies: Vec<u32>,
    free_weak_maps: Vec<u32>,
    free_weak_sets: Vec<u32>,
    free_weak_refs: Vec<u32>,
    free_module_namespaces: Vec<u32>,
    free_bound_fns: Vec<u32>,
    free_native_fns: Vec<u32>,

    total_gc_runs: usize,
    has_heap_bigints: bool,
    has_sparse_arrays: u8,
    alloc_since_gc: usize,
    allocated_bytes: usize,
    peak_allocated_bytes: usize,
    oom_triggered: bool,
    bytes_since_gc: usize,
    gc_byte_budget: usize,
    tracked_collection_bytes: usize,

    global_slots: Vec<Value>,
    proto_epoch: u64,
    chunks_len: usize,
    web_apis_state: crate::web_apis::WebApisState,
    web_streams_state: crate::web_streams::WebStreamsState,
    callsite_proto: u32,
    async_resume_fn_oid: u32,
    async_dummy_prom_oid: u32,
    module_cache: FxHashMap<String, u32>,
    module_active_stack: Vec<String>,
    module_meta_cache: FxHashMap<String, u32>,
    module_env_roots: Vec<u32>,
    module_records: FxHashMap<String, crate::modules::ModuleRecord>,
    module_cells: Vec<crate::modules::BindingCell>,
    all_modules_evaluated: bool,
    rng_state: u64,
}

impl Vm {
    /// If executing inside JIT (`jit_depth > 0`) and `jit_closure_obj` belongs to a chunk not
    /// currently on top of `active_frames` (e.g. a DirectJit callee), push a temporary logical
    /// frame so error stack capture and `Error.prepareStackTrace` always observe the active frame.
    #[inline]
    pub(crate) fn maybe_push_active_jit_closure_frame(&mut self) -> bool {
        if self.jit_depth == 0 || self.jit_closure_obj == INVALID_OBJ {
            return false;
        }
        let oid = self.jit_closure_obj;
        if (oid as usize) >= self.heap.objects.len() {
            return false;
        }
        let obj = self.heap.objects[oid as usize];
        if obj.kind != ObjKind::Closure {
            return false;
        }
        let cidx = self.heap.closures[obj.extra as usize].chunk_idx;
        if self.active_frames.last().is_some_and(|f| f.chunk_idx == cidx) {
            return false;
        }
        self.active_frames.push(CallFrame {
            this_val: Value::UNDEFINED,
            closure_obj: oid,
            chunk_idx: cidx,
            pc: PC_UNKNOWN,
            flags: FRAME_JIT,
        });
        true
    }

    /// Capture raw stack frames for `Error` construction / `Error.captureStackTrace(target, constructorOpt?)`,
    /// optionally skipping all frames from the top up to and including `skip_ctor_oid`.
    /// Also respects runtime-assigned closure `.name` (e.g. esbuild `keepNames: true` via
    /// `Object.defineProperty(fn, "name", { value: "handler" })`), matching V8's `CallSite.getFunctionName()`.
    pub(crate) fn capture_raw_stack_skipping(
        &mut self,
        skip_ctor_oid: Option<u32>,
    ) -> (Vec<RawStackFrame>, bool, u32) {
        let skip_chunk = skip_ctor_oid.and_then(|skip_oid| {
            if (skip_oid as usize) < self.heap.objects.len()
                && self.heap.objects[skip_oid as usize].kind == ObjKind::Closure
            {
                Some(self.heap.closures[self.heap.objects[skip_oid as usize].extra as usize].chunk_idx)
            } else {
                None
            }
        });

        let cap = self.max_stack_frames.max(1);
        let mut out = Vec::with_capacity(self.active_frames.len().min(cap));
        let mut omitted = 0u32;
        let mut found_skip = skip_ctor_oid.is_none();

        for i in (0..self.active_frames.len()).rev() {
            let frame = self.active_frames[i];
            if !found_skip {
                let skip_oid = skip_ctor_oid.unwrap();
                let matches_ctor = frame.closure_obj == skip_oid
                    || skip_chunk.is_some_and(|c| frame.chunk_idx == c);
                if matches_ctor {
                    found_skip = true;
                }
                continue;
            }
            let is_native = (frame.flags & FRAME_NATIVE) != 0 || frame.chunk_idx == u32::MAX;
            if !is_native {
                if let Some(chunk) = self.program.chunks.get(frame.chunk_idx as usize) {
                    if matches!(
                        chunk.kind,
                        ChunkKind::ModuleFactory | ChunkKind::InternalHelper
                    ) {
                        continue;
                    }
                    if chunk
                        .name
                        .is_some_and(|a| self.interner.resolve(a).starts_with('\x01'))
                    {
                        continue;
                    }
                }
            }
            if out.len() >= cap {
                omitted = omitted.saturating_add(1);
                continue;
            }
            let mut flags = 0u8;
            if (frame.flags & FRAME_JIT) != 0 {
                flags |= RAW_FRAME_JIT;
            }
            if (frame.flags & FRAME_CONSTRUCT) != 0 {
                flags |= RAW_FRAME_CONSTRUCT;
            }
            let mut runtime_name = Atom(0);
            if is_native {
                flags |= RAW_FRAME_NATIVE;
            } else {
                if let Some(chunk) = self.program.chunks.get(frame.chunk_idx as usize) {
                    if chunk.kind == ChunkKind::ModuleBody {
                        flags |= RAW_FRAME_MODULE;
                    }
                    if chunk.is_async {
                        flags |= RAW_FRAME_ASYNC;
                    }
                }
                if frame.closure_obj != INVALID_OBJ
                    && (frame.closure_obj as usize) < self.heap.objects.len()
                {
                    if let Some(nv) = self.heap.get_own_prop(frame.closure_obj, atoms::NAME) {
                        if let Some(sid) = nv.as_str_id() {
                            let s = self.heap.str_ref(sid);
                            if !s.is_empty() && !s.starts_with('\x01') {
                                runtime_name = self.str_id_to_atom(sid);
                            }
                        }
                    }
                }
            }
            out.push(RawStackFrame {
                chunk_idx: frame.chunk_idx,
                pc: frame.pc,
                native_name: runtime_name,
                flags,
            });
        }
        (out, omitted > 0, omitted)
    }

    /// Capture a deep, move-safe, `Send + Sync` clone of the current `Vm` state (e.g. post-`setup.js`).
    pub fn capture_base_image(&self) -> BaseRuntimeImage {
        let mut free_objects = self.heap.free_objects.clone();
        if self.jit_free_buf_len > 0 {
            free_objects.extend_from_slice(&self.jit_free_buf[..self.jit_free_buf_len as usize]);
        }
        let mut sources_snapshot = Vec::with_capacity(self.sources.len());
        for i in 0..self.sources.len() {
            if let Some(sf) = self.sources.get(SourceId(i as u32)) {
                sources_snapshot.push((
                    sf.name.clone(),
                    sf.source.clone(),
                    sf.kind,
                    sf.offset_map.clone(),
                ));
            }
        }
        let heap = HeapImage {
            objects: self.heap.objects.to_vec(),
            overflow_slots: self.heap.overflow_slots.clone(),
            strings: self.heap.strings.clone(),
            str_intern: self.heap.str_intern.clone(),
            arrays: self.heap.arrays.clone(),
            array_sparse_lengths: self.heap.array_sparse_lengths.clone(),
            closures: self.heap.closures.clone(),
            upvalues: self.heap.upvalues.clone(),
            native_fns: self.heap.native_fns.clone(),
            bound_fns: self.heap.bound_fns.clone(),
            maps: self.heap.maps.clone(),
            sets: self.heap.sets.clone(),
            dates: self.heap.dates.clone(),
            regexps: self.heap.regexps.clone(),
            regexp_match_shape: self.heap.regexp_match_shape,
            errors: self.heap.errors.clone(),
            prepared_error_stacks: self.heap.prepared_error_stacks.clone(),
            promises: self.heap.promises.clone(),
            iters: self.heap.iters.clone(),
            generators: self.heap.generators.clone(),
            bigints: self.heap.bigints.clone(),
            array_buffers: self.heap.array_buffers.clone(),
            typed_arrays: self.heap.typed_arrays.clone(),
            data_views: self.heap.data_views.clone(),
            proxies: self.heap.proxies.clone(),
            weak_maps: self.heap.weak_maps.clone(),
            weak_sets: self.heap.weak_sets.clone(),
            weak_refs: self.heap.weak_refs.clone(),
            module_namespaces: self.heap.module_namespaces.clone(),
            symbols: self.heap.symbols.clone(),
            accessors: self.heap.accessors.clone(),
            accessor_atoms_bloom: self.heap.accessor_atoms_bloom,
            accessors_tracked_len: self.heap.accessors_tracked_len,
            shapes: self.heap.shapes.clone(),
            object_proto: self.heap.object_proto,
            array_proto: self.heap.array_proto,
            function_proto: self.heap.function_proto,
            string_proto: self.heap.string_proto,
            number_proto: self.heap.number_proto,
            map_proto: self.heap.map_proto,
            set_proto: self.heap.set_proto,
            date_proto: self.heap.date_proto,
            regexp_proto: self.heap.regexp_proto,
            error_proto: self.heap.error_proto,
            type_error_proto: self.heap.type_error_proto,
            reference_error_proto: self.heap.reference_error_proto,
            range_error_proto: self.heap.range_error_proto,
            syntax_error_proto: self.heap.syntax_error_proto,
            uri_error_proto: self.heap.uri_error_proto,
            eval_error_proto: self.heap.eval_error_proto,
            promise_proto: self.heap.promise_proto,
            iterator_proto: self.heap.iterator_proto,
            async_iterator_proto: self.heap.async_iterator_proto,
            generator_proto: self.heap.generator_proto,
            generator_fn_proto: self.heap.generator_fn_proto,
            async_fn_proto: self.heap.async_fn_proto,
            async_generator_proto: self.heap.async_generator_proto,
            async_generator_fn_proto: self.heap.async_generator_fn_proto,
            boolean_proto: self.heap.boolean_proto,
            symbol_proto: self.heap.symbol_proto,
            bigint_proto: self.heap.bigint_proto,
            array_buffer_proto: self.heap.array_buffer_proto,
            shared_array_buffer_proto: self.heap.shared_array_buffer_proto,
            typed_array_proto: self.heap.typed_array_proto,
            typed_array_protos: self.heap.typed_array_protos,
            data_view_proto: self.heap.data_view_proto,
            weak_map_proto: self.heap.weak_map_proto,
            weak_set_proto: self.heap.weak_set_proto,
            weak_ref_proto: self.heap.weak_ref_proto,
            finalization_registry_proto: self.heap.finalization_registry_proto,
            suppressed_error_proto: self.heap.suppressed_error_proto,
            disposable_stack_proto: self.heap.disposable_stack_proto,
            async_disposable_stack_proto: self.heap.async_disposable_stack_proto,
            finalization_registries: self.heap.finalization_registries.clone(),
            finalization_registry_by_oid: self.heap.finalization_registry_by_oid.clone(),
            pending_finalizers: self.heap.pending_finalizers.clone(),
            disposable_stacks: self.heap.disposable_stacks.clone(),
            disposable_stack_by_oid: self.heap.disposable_stack_by_oid.clone(),
            plain_root_shape: self.heap.plain_root_shape,
            array_root_shape: self.heap.array_root_shape,
            fn_root_shape: self.heap.fn_root_shape,
            map_root_shape: self.heap.map_root_shape,
            set_root_shape: self.heap.set_root_shape,
            date_root_shape: self.heap.date_root_shape,
            regexp_root_shape: self.heap.regexp_root_shape,
            error_root_shape: self.heap.error_root_shape,
            type_error_root_shape: self.heap.type_error_root_shape,
            reference_error_root_shape: self.heap.reference_error_root_shape,
            range_error_root_shape: self.heap.range_error_root_shape,
            syntax_error_root_shape: self.heap.syntax_error_root_shape,
            uri_error_root_shape: self.heap.uri_error_root_shape,
            eval_error_root_shape: self.heap.eval_error_root_shape,
            promise_root_shape: self.heap.promise_root_shape,
            iterator_root_shape: self.heap.iterator_root_shape,
            arr_iter_root_shape: self.heap.arr_iter_root_shape,
            generator_root_shape: self.heap.generator_root_shape,
            generator_fn_root_shape: self.heap.generator_fn_root_shape,
            async_generator_root_shape: self.heap.async_generator_root_shape,
            async_generator_fn_root_shape: self.heap.async_generator_fn_root_shape,
            array_buffer_root_shape: self.heap.array_buffer_root_shape,
            shared_array_buffer_root_shape: self.heap.shared_array_buffer_root_shape,
            typed_array_root_shapes: self.heap.typed_array_root_shapes,
            data_view_root_shape: self.heap.data_view_root_shape,
            weak_map_root_shape: self.heap.weak_map_root_shape,
            weak_set_root_shape: self.heap.weak_set_root_shape,
            weak_ref_root_shape: self.heap.weak_ref_root_shape,
            iter_result_shape: self.heap.iter_result_shape,
            bigint_zero_id: self.heap.bigint_zero_id,
            bigint_one_id: self.heap.bigint_one_id,
            has_heap_bigints: self.heap.has_heap_bigints,
            free_objects,
            free_arrays: self.heap.free_arrays.clone(),
            free_overflow: self.heap.free_overflow.clone(),
            free_strings: self.heap.free_strings.clone(),
            free_closures: self.heap.free_closures.clone(),
            free_upvalues: self.heap.free_upvalues.clone(),
            free_maps: self.heap.free_maps.clone(),
            free_sets: self.heap.free_sets.clone(),
            free_dates: self.heap.free_dates.clone(),
            free_regexps: self.heap.free_regexps.clone(),
            free_errors: self.heap.free_errors.clone(),
            free_promises: self.heap.free_promises.clone(),
            free_iters: self.heap.free_iters.clone(),
            free_generators: self.heap.free_generators.clone(),
            free_bigints: self.heap.free_bigints.clone(),
            free_array_buffers: self.heap.free_array_buffers.clone(),
            free_typed_arrays: self.heap.free_typed_arrays.clone(),
            free_data_views: self.heap.free_data_views.clone(),
            free_proxies: self.heap.free_proxies.clone(),
            free_weak_maps: self.heap.free_weak_maps.clone(),
            free_weak_sets: self.heap.free_weak_sets.clone(),
            free_weak_refs: self.heap.free_weak_refs.clone(),
            free_module_namespaces: self.heap.free_module_namespaces.clone(),
            free_bound_fns: self.heap.free_bound_fns.clone(),
            free_native_fns: self.heap.free_native_fns.clone(),
            str_l1: self.heap.str_l1,
            ascii_char_sids: self.heap.ascii_char_sids,
            clean_spread_shapes: self.heap.clean_spread_shapes.clone(),
            shape_keys_cache: self.heap.shape_keys_cache.clone(),
            shape_own_keys_cache: self.heap.shape_own_keys_cache.clone(),
            shape_enum_keys_cache: self.heap.shape_enum_keys_cache.clone(),
        };

        BaseRuntimeImage {
            heap,
            interner: self.interner.clone(),
            program: self.program.clone(),
            global_slots: self.global_slots.clone(),
            global_obj: self.global_obj,
            proto_epoch: self.proto_epoch,
            arguments_iter_fn: self.arguments_iter_fn,
            orig_define_property: self.orig_define_property,
            orig_define_properties: self.orig_define_properties,
            orig_array_ctor: self.orig_array_ctor,
            orig_array_iter: self.orig_array_iter,
            orig_string_iter: self.orig_string_iter,
            orig_map_iter: self.orig_map_iter,
            orig_set_iter: self.orig_set_iter,
            orig_iter_proto_iter: self.orig_iter_proto_iter,
            orig_gen_next: self.orig_gen_next,
            gen_next_clean_epoch: self.gen_next_clean_epoch,
            clean_proxy_proto_epoch: self.clean_proxy_proto_epoch,
            proxy_trap_atoms: self.proxy_trap_atoms,
            sym_iter_atom: self.sym_iter_atom,
            atom_get_own_prop_desc: self.atom_get_own_prop_desc,
            sources_snapshot,
            orig_array_push_oid: self.orig_array_push_oid,
            orig_weak_map_get_oid: self.orig_weak_map_get_oid,
            orig_weak_map_set_oid: self.orig_weak_map_set_oid,
            orig_reflect_get_oid: self.orig_reflect_get_oid,
            orig_reflect_set_oid: self.orig_reflect_set_oid,
            web_apis_state: self.web_apis_state.clone(),
            web_streams_state: self.web_streams_state.clone(),
            clean_array_proto_shape: self.clean_array_proto_shape,
            clean_object_proto_shape: self.clean_object_proto_shape,
            array_or_obj_proto_has_accessor: self.array_or_obj_proto_has_accessor,
            orig_regexp_exec_val: self.orig_regexp_exec_val,
            orig_regexp_test_val: self.orig_regexp_test_val,
            orig_regexp_li_getter: self.orig_regexp_li_getter,
            orig_regexp_li_setter: self.orig_regexp_li_setter,
            typeof_str_bits: self.typeof_str_bits,
            orig_array_is_array_oid: self.orig_array_is_array_oid,
            orig_regexp_test_oid: self.orig_regexp_test_oid,
            orig_fn_has_instance_oid: self.orig_fn_has_instance_oid,
            async_resume_fn_oid: self.async_resume_fn_oid,
            async_dummy_prom_oid: self.async_dummy_prom_oid,
            missing_stub_enabled: self.missing_stub_enabled,
            array_iter_clean_epoch: self.array_iter_clean_epoch,
            orig_iter_next: self.orig_iter_next,
            arr_iter_proto: self.arr_iter_proto,
            orig_arr_iter_next: self.orig_arr_iter_next,
            regexp_proto_clean_epoch: self.regexp_proto_clean_epoch,
            orig_regexp_exec_oid: self.orig_regexp_exec_oid,
            orig_str_slice_oid: self.orig_str_slice_oid,
            orig_str_char_code_at_oid: self.orig_str_char_code_at_oid,
            orig_str_index_of_oid: self.orig_str_index_of_oid,
            orig_str_starts_with_oid: self.orig_str_starts_with_oid,
            orig_array_pop_oid: self.orig_array_pop_oid,
            orig_object_keys_oid: self.orig_object_keys_oid,
            orig_object_entries_oid: self.orig_object_entries_oid,
            orig_reflect_own_keys_oid: self.orig_reflect_own_keys_oid,
            orig_map_get_oid: self.orig_map_get_oid,
            orig_map_has_oid: self.orig_map_has_oid,
            orig_map_set_oid: self.orig_map_set_oid,
            orig_set_has_oid: self.orig_set_has_oid,
            orig_set_add_oid: self.orig_set_add_oid,
            orig_dv_get_uint32_oid: self.orig_dv_get_uint32_oid,
            orig_dv_set_uint32_oid: self.orig_dv_set_uint32_oid,
            orig_dv_get_uint16_oid: self.orig_dv_get_uint16_oid,
            orig_dv_set_uint16_oid: self.orig_dv_set_uint16_oid,
            orig_dv_get_int32_oid: self.orig_dv_get_int32_oid,
            orig_dv_set_int32_oid: self.orig_dv_set_int32_oid,
            orig_dv_get_float64_oid: self.orig_dv_get_float64_oid,
            orig_dv_set_float64_oid: self.orig_dv_set_float64_oid,
            orig_object_values_oid: self.orig_object_values_oid,
            orig_object_assign_oid: self.orig_object_assign_oid,
            orig_str_replace_oid: self.orig_str_replace_oid,
            orig_str_match_oid: self.orig_str_match_oid,
            orig_str_split_oid: self.orig_str_split_oid,
            orig_object_create_oid: self.orig_object_create_oid,
            orig_object_has_own_oid: self.orig_object_has_own_oid,
            orig_obj_has_own_prop_oid: self.orig_obj_has_own_prop_oid,
            orig_array_slice_oid: self.orig_array_slice_oid,
            orig_array_includes_oid: self.orig_array_includes_oid,
            orig_array_index_of_oid: self.orig_array_index_of_oid,
            error_ctor_oid: self.error_ctor_oid,
            callsite_proto: self.callsite_proto,
            module_cache: self.module_state.cache.clone(),
            module_meta_cache: self.module_state.meta_cache.clone(),
            module_env_roots: self.module_state.env_roots.clone(),
            module_records: self.module_state.records.clone(),
            module_cells: self.module_state.cells.clone(),
            internal_store_atoms: self.internal_store_atoms,
            cached_atoms: self.cached_atoms,
        }
    }

    /// Construct a fresh, independent `Vm` directly from a [`BaseRuntimeImage`], skipping 100%
    /// of bootstrap parsing and evaluation.
    pub fn from_base_image(img: &BaseRuntimeImage) -> Vm {
        let hi = &img.heap;
        let mut heap = Heap {
            objects: crate::heap::ObjectsArena::from_slice(&hi.objects),
            overflow_slots: hi.overflow_slots.clone(),
            overflow_headers: Vec::with_capacity(hi.overflow_slots.len()),
            strings: hi.strings.clone(),
            str_intern: hi.str_intern.clone(),
            arrays: hi.arrays.clone(),
            array_headers: Vec::with_capacity(hi.arrays.len()),
            array_sparse_lengths: hi.array_sparse_lengths.clone(),
            closures: hi.closures.clone(),
            closure_headers: Vec::with_capacity(hi.closures.len()),
            upvalues: hi.upvalues.clone(),
            native_fns: hi.native_fns.clone(),
            bound_fns: hi.bound_fns.clone(),
            maps: hi.maps.clone(),
            sets: hi.sets.clone(),
            dates: hi.dates.clone(),
            regexps: hi.regexps.clone(),
            regexp_compiled: vec![None; hi.regexps.len()],
            regexp_match_shape: hi.regexp_match_shape,
            errors: hi.errors.clone(),
            prepared_error_stacks: hi.prepared_error_stacks.clone(),
            promises: hi.promises.clone(),
            iters: hi.iters.clone(),
            generators: hi.generators.clone(),
            bigints: hi.bigints.clone(),
            array_buffers: hi.array_buffers.clone(),
            typed_arrays: hi.typed_arrays.clone(),
            typed_array_headers: Vec::with_capacity(hi.typed_arrays.len()),
            data_views: hi.data_views.clone(),
            data_view_headers: Vec::with_capacity(hi.data_views.len()),
            proxies: hi.proxies.clone(),
            weak_maps: hi.weak_maps.clone(),
            weak_sets: hi.weak_sets.clone(),
            weak_refs: hi.weak_refs.clone(),
            module_namespaces: hi.module_namespaces.clone(),
            symbols: hi.symbols.clone(),
            accessors: hi.accessors.clone(),
            accessor_atoms_bloom: hi.accessor_atoms_bloom,
            accessors_tracked_len: hi.accessors_tracked_len,
            accessors_gen: 0,
            shapes: hi.shapes.clone(),
            object_proto: hi.object_proto,
            array_proto: hi.array_proto,
            function_proto: hi.function_proto,
            string_proto: hi.string_proto,
            number_proto: hi.number_proto,
            map_proto: hi.map_proto,
            set_proto: hi.set_proto,
            date_proto: hi.date_proto,
            regexp_proto: hi.regexp_proto,
            error_proto: hi.error_proto,
            type_error_proto: hi.type_error_proto,
            reference_error_proto: hi.reference_error_proto,
            range_error_proto: hi.range_error_proto,
            syntax_error_proto: hi.syntax_error_proto,
            uri_error_proto: hi.uri_error_proto,
            eval_error_proto: hi.eval_error_proto,
            promise_proto: hi.promise_proto,
            iterator_proto: hi.iterator_proto,
            async_iterator_proto: hi.async_iterator_proto,
            generator_proto: hi.generator_proto,
            generator_fn_proto: hi.generator_fn_proto,
            async_fn_proto: hi.async_fn_proto,
            async_generator_proto: hi.async_generator_proto,
            async_generator_fn_proto: hi.async_generator_fn_proto,
            boolean_proto: hi.boolean_proto,
            symbol_proto: hi.symbol_proto,
            bigint_proto: hi.bigint_proto,
            array_buffer_proto: hi.array_buffer_proto,
            shared_array_buffer_proto: hi.shared_array_buffer_proto,
            typed_array_proto: hi.typed_array_proto,
            typed_array_protos: hi.typed_array_protos,
            data_view_proto: hi.data_view_proto,
            weak_map_proto: hi.weak_map_proto,
            weak_set_proto: hi.weak_set_proto,
            weak_ref_proto: hi.weak_ref_proto,
            finalization_registry_proto: hi.finalization_registry_proto,
            suppressed_error_proto: hi.suppressed_error_proto,
            disposable_stack_proto: hi.disposable_stack_proto,
            async_disposable_stack_proto: hi.async_disposable_stack_proto,
            finalization_registries: hi.finalization_registries.clone(),
            finalization_registry_by_oid: hi.finalization_registry_by_oid.clone(),
            pending_finalizers: hi.pending_finalizers.clone(),
            disposable_stacks: hi.disposable_stacks.clone(),
            disposable_stack_by_oid: hi.disposable_stack_by_oid.clone(),
            plain_root_shape: hi.plain_root_shape,
            array_root_shape: hi.array_root_shape,
            fn_root_shape: hi.fn_root_shape,
            map_root_shape: hi.map_root_shape,
            set_root_shape: hi.set_root_shape,
            date_root_shape: hi.date_root_shape,
            regexp_root_shape: hi.regexp_root_shape,
            error_root_shape: hi.error_root_shape,
            type_error_root_shape: hi.type_error_root_shape,
            reference_error_root_shape: hi.reference_error_root_shape,
            range_error_root_shape: hi.range_error_root_shape,
            syntax_error_root_shape: hi.syntax_error_root_shape,
            uri_error_root_shape: hi.uri_error_root_shape,
            eval_error_root_shape: hi.eval_error_root_shape,
            promise_root_shape: hi.promise_root_shape,
            iterator_root_shape: hi.iterator_root_shape,
            arr_iter_root_shape: hi.arr_iter_root_shape,
            generator_root_shape: hi.generator_root_shape,
            generator_fn_root_shape: hi.generator_fn_root_shape,
            async_generator_root_shape: hi.async_generator_root_shape,
            async_generator_fn_root_shape: hi.async_generator_fn_root_shape,
            array_buffer_root_shape: hi.array_buffer_root_shape,
            shared_array_buffer_root_shape: hi.shared_array_buffer_root_shape,
            typed_array_root_shapes: hi.typed_array_root_shapes,
            data_view_root_shape: hi.data_view_root_shape,
            weak_map_root_shape: hi.weak_map_root_shape,
            weak_set_root_shape: hi.weak_set_root_shape,
            weak_ref_root_shape: hi.weak_ref_root_shape,
            iter_result_shape: hi.iter_result_shape,
            bigint_zero_id: hi.bigint_zero_id,
            bigint_one_id: hi.bigint_one_id,
            has_heap_bigints: hi.has_heap_bigints,
            free_objects: hi.free_objects.clone(),
            free_arrays: hi.free_arrays.clone(),
            free_overflow: hi.free_overflow.clone(),
            free_strings: hi.free_strings.clone(),
            free_closures: hi.free_closures.clone(),
            free_upvalues: hi.free_upvalues.clone(),
            free_maps: hi.free_maps.clone(),
            free_sets: hi.free_sets.clone(),
            free_dates: hi.free_dates.clone(),
            free_regexps: hi.free_regexps.clone(),
            free_errors: hi.free_errors.clone(),
            free_promises: hi.free_promises.clone(),
            free_iters: hi.free_iters.clone(),
            free_generators: hi.free_generators.clone(),
            free_bigints: hi.free_bigints.clone(),
            free_array_buffers: hi.free_array_buffers.clone(),
            free_typed_arrays: hi.free_typed_arrays.clone(),
            free_data_views: hi.free_data_views.clone(),
            free_proxies: hi.free_proxies.clone(),
            free_weak_maps: hi.free_weak_maps.clone(),
            free_weak_sets: hi.free_weak_sets.clone(),
            free_weak_refs: hi.free_weak_refs.clone(),
            free_module_namespaces: hi.free_module_namespaces.clone(),
            free_bound_fns: hi.free_bound_fns.clone(),
            free_native_fns: hi.free_native_fns.clone(),
            alloc_since_gc: 0,
            max_heap_bytes: 0,
            max_string_bytes: 0,
            max_regexp_steps: 0,
            max_bigint_bits: 0,
            allocated_bytes: 0,
            peak_allocated_bytes: 0,
            oom_triggered: false,
            bytes_since_gc: 0,
            gc_byte_budget: 0,
            tracked_collection_bytes: 0,
            total_gc_runs: 0,
            total_freed_objects: 0,
            total_freed_strings: 0,
            str_l1: hi.str_l1,
            str_buf_pool: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            str_pool_demand_mask: 0,
            has_str_slices: false,
            checkpoint_strings_len: std::sync::atomic::AtomicUsize::new(0),
            shape_keys_cache: hi.shape_keys_cache.clone(),
            shape_own_keys_cache: hi.shape_own_keys_cache.clone(),
            shape_enum_keys_cache: hi.shape_enum_keys_cache.clone(),
            ascii_char_sids: hi.ascii_char_sids,
            clean_spread_shapes: hi.clean_spread_shapes.clone(),
            gc_scratch: crate::gc::GcScratch::default(),
        };
        heap.sync_all_array_headers();
        heap.sync_all_overflow_headers();
        heap.sync_all_closure_headers();
        heap.sync_all_typed_array_headers();

        let program = img.program.clone();
        let n_chunks = program.chunks.len();
        let mut jit_entry_flags = Vec::with_capacity(n_chunks);
        for ch in &program.chunks {
            jit_entry_flags.push(Self::compute_chunk_entry_flags(ch));
        }

        let mut sources = SourceTable::new();
        for (name, src, kind, map) in &img.sources_snapshot {
            sources.register(name.clone(), src.clone(), *kind, map.clone());
        }

        let mut module_state = crate::modules::ModuleState::default();
        module_state.cache = img.module_cache.clone();
        module_state.meta_cache = img.module_meta_cache.clone();
        module_state.env_roots = img.module_env_roots.clone();
        module_state.records = img.module_records.clone();
        module_state.cells = img.module_cells.clone();

        let sandbox = crate::sandbox::SandboxState::new();
        let interrupt_word_ptr = sandbox.interrupt.as_ptr();
        let has_sparse = (!heap.array_sparse_lengths.is_empty()) as u8;
        let ascii_sids = heap.ascii_char_sids;
        let objects_ptr_fixed = heap.objects.is_fixed_mmap();

        let mut vm = Self {
            objects_ptr: std::ptr::null(),
            objects_len: 0,
            pending_exception_bits: 0,
            global_slots_ptr: std::ptr::null(),
            array_headers_ptr: std::ptr::null(),
            global_slots_len: 0,
            overflow_headers_ptr: std::ptr::null(),
            proto_epoch: img.proto_epoch,
            jit_entries_ptr: std::ptr::null(),
            jit_entries_len: 0,
            jit_closure_obj: INVALID_OBJ,
            jit_closure_uv_ptr: std::ptr::null(),
            upvalues_ptr: std::ptr::null_mut(),
            closure_headers_ptr: std::ptr::null(),
            regs_ptr: std::ptr::null_mut(),
            heap,
            interner: img.interner.clone(),
            program,
            global_slots: img.global_slots.clone(),
            global_obj: img.global_obj,
            regs: vec![Value::UNDEFINED; 16384],
            reg_top: 0,
            open_upvalues: Vec::with_capacity(64),
            handlers: Vec::with_capacity(32),
            pending_finally_stack: Vec::new(),
            microtasks: VecDeque::new(),
            jit_enabled: true,
            jit_threshold: 2,
            jit_entries: vec![None; n_chunks],
            jit_attempted: vec![false; n_chunks],
            jit: None,
            jit_depth: 0,
            capture_output: false,
            output_lines: Vec::new(),
            start_instant: Instant::now(),
            rng_state: 0x9E37_79B9_7F4A_7C15,
            call_depth: 0,
            gc_threshold: INITIAL_GC_THRESHOLD,
            active_frames: Vec::with_capacity(64),
            temp_roots: Vec::with_capacity(16),
            active_microtask_promises: Vec::with_capacity(16),
            native_depth: 0,
            arguments_iter_fn: img.arguments_iter_fn,
            orig_define_property: img.orig_define_property,
            orig_define_properties: img.orig_define_properties,
            orig_array_ctor: img.orig_array_ctor,
            orig_array_iter: img.orig_array_iter,
            orig_string_iter: img.orig_string_iter,
            orig_map_iter: img.orig_map_iter,
            orig_set_iter: img.orig_set_iter,
            orig_iter_proto_iter: img.orig_iter_proto_iter,
            orig_gen_next: img.orig_gen_next,
            gen_next_clean_epoch: img.gen_next_clean_epoch,
            clean_proxy_proto_epoch: img.clean_proxy_proto_epoch,
            proxy_trap_atoms: img.proxy_trap_atoms,
            sym_iter_atom: img.sym_iter_atom,
            atom_get_own_prop_desc: img.atom_get_own_prop_desc,
            atom_str_cache: Vec::new(),
            str_atom_cache: Vec::new(),
            proxy_depth: 0,
            bigint_div_cache: crate::bigint::BigIntDivCache::default(),
            const_cache: vec![Vec::new(); n_chunks],
            mul_mod_fuse: vec![None; n_chunks],
            module_state,
            sources,
            max_stack_frames: 64,
            separate_stderr: false,
            stderr_lines: Vec::new(),
            record_output_events: false,
            max_output_bytes: 16 * 1024 * 1024,
            output_events: Vec::new(),
            output_bytes_recorded: 0,
            output_truncated: false,
            fail_on_pending_await: false,
            unsettled_awaits: 0,
            jit_stats: JitStats::default(),
            trace_jit: false,
            trace_jit_stderr: false,
            jit_trace: TraceBuffer::default(),
            gc_total_pause_us: 0,
            gc_max_pause_us: 0,
            microtasks_drained: 0,
            last_throw_frames: Vec::new(),
            last_throw_truncated: false,
            last_throw_omitted: 0,
            chunk_fast_gen: Vec::new(),
            gen_chain_stack: Vec::with_capacity(16),
            active_direct_gens: Vec::with_capacity(8),
            orig_array_push_oid: img.orig_array_push_oid,
            orig_weak_map_get_oid: img.orig_weak_map_get_oid,
            orig_weak_map_set_oid: img.orig_weak_map_set_oid,
            orig_reflect_get_oid: img.orig_reflect_get_oid,
            orig_reflect_set_oid: img.orig_reflect_set_oid,
            reflect_slot_cache: Box::new([(u32::MAX, u32::MAX, u32::MAX, 0); REFLECT_SLOT_CACHE_LEN]),
            proxy_handler_cache: [(u32::MAX, u16::MAX, u16::MAX, false, 0); 4],
            jit_fn1_entries: vec![None; n_chunks],
            jit_cmp2_entries: vec![None; n_chunks],
            jit_osr_entries: vec![None; n_chunks],
            jit_free_buf_ptr: std::ptr::null_mut(),
            jit_free_buf_len: 0,
            jit_free_buf: Box::new([0u32; 256]),
            jit_osr_attempted: vec![false; n_chunks],
            chunk_jit_profile: vec![JIT_PROF_UNKNOWN; n_chunks],
            gen_fastmod_cache: [(0, 0); 16],
            gen_child_cache: [GenChildCacheEntry::EMPTY; 4],
            gen_child_cache_epoch: u64::MAX,
            interrupt_word_ptr,
            fuel_remaining: u64::MAX,
            sandbox,
            web_apis_state: img.web_apis_state.clone(),
            web_streams_state: img.web_streams_state.clone(),
            effective_max_call_depth: MAX_CALL_DEPTH,
            current_new_target: Value::UNDEFINED,
            pending_super_new_target: Value::UNDEFINED,
            with_stack: Vec::new(),
            clean_array_proto_shape: img.clean_array_proto_shape,
            clean_object_proto_shape: img.clean_object_proto_shape,
            array_or_obj_proto_has_accessor: img.array_or_obj_proto_has_accessor,
            gc_requested: 0,
            gc_bailout_pc: 0,
            gc_bailout_regs: Vec::new(),
            jit_osr_reenter_pending: false,
            jit_deopt_counts: Vec::new(),
            jit_tiers: vec![JIT_TIER_NONE; n_chunks],
            jit_entry_flags,
            jit_entry_flags_ptr: std::ptr::null(),
            jit_tier_counters: vec![JIT_TIER_COUNTER_INIT; n_chunks],
            jit_tier_counters_ptr: std::ptr::null_mut(),
            call_feedback: Vec::new(),
            pending_type_hints: None,
            jit_tier_counter_inits: vec![0; n_chunks],
            orig_regexp_exec_val: img.orig_regexp_exec_val,
            orig_regexp_test_val: img.orig_regexp_test_val,
            orig_regexp_li_getter: img.orig_regexp_li_getter,
            orig_regexp_li_setter: img.orig_regexp_li_setter,
            typeof_str_bits: img.typeof_str_bits,
            strings_ptr: std::ptr::null(),
            has_sparse_arrays: has_sparse,
            ic_valid_epoch: 1,
            prop_stub_cache_ptr: std::ptr::null_mut(),
            prop_stub_epoch: img.proto_epoch,
            prop_stub_cache: alloc_prop_stub_cache(),
            orig_array_is_array_oid: img.orig_array_is_array_oid,
            orig_regexp_test_oid: img.orig_regexp_test_oid,
            orig_fn_has_instance_oid: img.orig_fn_has_instance_oid,
            host_data: None,
            host_roots: Vec::new(),
            unhandled_rejected_pids: Vec::new(),
            async_resume_fn_oid: img.async_resume_fn_oid,
            async_dummy_prom_oid: img.async_dummy_prom_oid,
            ascii_char_sids_ptr: std::ptr::null(),
            ascii_char_sids_buf: Box::new(ascii_sids),
            missing_stub_enabled: img.missing_stub_enabled,
            array_iter_clean_epoch: img.array_iter_clean_epoch,
            orig_iter_next: img.orig_iter_next,
            arr_iter_proto: img.arr_iter_proto,
            orig_arr_iter_next: img.orig_arr_iter_next,
            regexp_proto_clean_epoch: img.regexp_proto_clean_epoch,
            orig_regexp_exec_oid: img.orig_regexp_exec_oid,
            orig_str_slice_oid: img.orig_str_slice_oid,
            orig_str_char_code_at_oid: img.orig_str_char_code_at_oid,
            orig_str_index_of_oid: img.orig_str_index_of_oid,
            orig_str_starts_with_oid: img.orig_str_starts_with_oid,
            orig_array_pop_oid: img.orig_array_pop_oid,
            orig_object_keys_oid: img.orig_object_keys_oid,
            orig_reflect_own_keys_oid: img.orig_reflect_own_keys_oid,
            orig_map_get_oid: img.orig_map_get_oid,
            orig_set_has_oid: img.orig_set_has_oid,
            error_ctor_oid: img.error_ctor_oid,
            callsite_proto: img.callsite_proto,
            in_prepare_stack_trace: false,
            utf16_cache: crate::utf16_cache::Utf16StrCache::new(),
            jit_gen_entries: vec![None; n_chunks],
            jit_gen_attempted: vec![false; n_chunks],
            objects_ptr_fixed,
            internal_store_atoms: img.internal_store_atoms,
            cached_atoms: img.cached_atoms,
            orig_map_has_oid: img.orig_map_has_oid,
            orig_map_set_oid: img.orig_map_set_oid,
            orig_set_add_oid: img.orig_set_add_oid,
            jit_active_gen_gid: u32::MAX,
            jit_flushed_upvalues: Vec::new(),
            orig_object_entries_oid: img.orig_object_entries_oid,
            set_elem_trans_cache: Box::new([(u32::MAX, u32::MAX, 0, u32::MAX, 0); 1024]),
            jit_ran_since_gc: false,
            checkpoint_obj_wm: std::sync::atomic::AtomicUsize::new(usize::MAX),
            post_ckpt_proto_ic_dirty: false,
            prop_stub_has_post_ckpt_proto: false,
            const_cache_post_ckpt_dirty: false,
            dynamic_import_since_ckpt: false,
            closures_home_proto_dirty: false,
            typed_array_headers_ptr: std::ptr::null(),
            typed_array_headers_len: 0,
            array_shape_id: 0,
            orig_dv_get_uint32_oid: img.orig_dv_get_uint32_oid,
            orig_dv_set_uint32_oid: img.orig_dv_set_uint32_oid,
            orig_dv_get_uint16_oid: img.orig_dv_get_uint16_oid,
            orig_dv_set_uint16_oid: img.orig_dv_set_uint16_oid,
            orig_dv_get_int32_oid: img.orig_dv_get_int32_oid,
            orig_dv_set_int32_oid: img.orig_dv_set_int32_oid,
            orig_dv_get_float64_oid: img.orig_dv_get_float64_oid,
            orig_dv_set_float64_oid: img.orig_dv_set_float64_oid,
            regexp_match_shape_id: img.heap.regexp_match_shape,
            orig_object_values_oid: img.orig_object_values_oid,
            orig_object_assign_oid: img.orig_object_assign_oid,
            orig_str_replace_oid: img.orig_str_replace_oid,
            orig_str_match_oid: img.orig_str_match_oid,
            orig_str_split_oid: img.orig_str_split_oid,
            orig_object_create_oid: img.orig_object_create_oid,
            orig_object_has_own_oid: img.orig_object_has_own_oid,
            orig_obj_has_own_prop_oid: img.orig_obj_has_own_prop_oid,
            orig_array_slice_oid: img.orig_array_slice_oid,
            orig_array_includes_oid: img.orig_array_includes_oid,
            orig_array_index_of_oid: img.orig_array_index_of_oid,
            fast_native_tags: Vec::new(),
            nursery_cur: 0,
            nursery_end: 0,
            nursery_is_tail: 0,
            dirty_cards_ptr: std::ptr::null_mut(),
            dirty_cards_buf: Box::new([0u8; 8192]),
            data_view_headers_ptr: std::ptr::null(),
            data_view_headers_len: 0,
            jit_gen_entries_ptr: std::ptr::null(),
            jit_gen_entries_len: 0,
            jit_gen_raw_ptrs: Vec::new(),
        };
        vm.dirty_cards_ptr = vm.dirty_cards_buf.as_mut_ptr();
        vm.rebuild_fast_native_tags();
        vm.jit_free_buf_ptr = vm.jit_free_buf.as_mut_ptr();
        vm.prop_stub_cache_ptr = vm.prop_stub_cache.as_mut_ptr();
        vm.ascii_char_sids_ptr = vm.ascii_char_sids_buf.as_ptr();
        vm.refresh_array_iter_clean_epoch();
        vm.sync_jit_ptrs();
        vm
    }

    /// Capture a fast per-request checkpoint after module evaluation on a warm `Vm`.
    pub fn capture_request_checkpoint(&self) -> RequestCheckpoint {
        // Freeze pre-checkpoint strings against in-place prefix-sharing appends & record object wm!
        let cur_str_wm = self
            .heap
            .checkpoint_strings_len
            .load(std::sync::atomic::Ordering::Relaxed);
        if self.heap.strings.len() > cur_str_wm {
            self.heap
                .checkpoint_strings_len
                .store(self.heap.strings.len(), std::sync::atomic::Ordering::Relaxed);
        }
        self.checkpoint_obj_wm
            .store(self.heap.objects.len(), std::sync::atomic::Ordering::Relaxed);

        let mut free_objects = self.heap.free_objects.clone();
        if self.jit_free_buf_len > 0 {
            free_objects.extend_from_slice(&self.jit_free_buf[..self.jit_free_buf_len as usize]);
        }
        let all_modules_evaluated = self
            .module_state
            .records
            .values()
            .all(|r| r.state == crate::modules::ModuleEvalState::Evaluated);
        RequestCheckpoint {
            objects: self.heap.objects.to_vec(),
            overflow_slots: self.heap.overflow_slots.clone(),
            strings: self.heap.strings.clone(),
            str_intern: self.heap.str_intern.clone(),
            str_l1: self.heap.str_l1,
            arrays: self.heap.arrays.clone(),
            array_sparse_lengths: self.heap.array_sparse_lengths.clone(),
            closures: self.heap.closures.clone(),
            upvalues: self.heap.upvalues.clone(),
            native_fns: self.heap.native_fns.clone(),
            bound_fns: self.heap.bound_fns.clone(),
            maps: self.heap.maps.clone(),
            sets: self.heap.sets.clone(),
            dates: self.heap.dates.clone(),
            regexps: self.heap.regexps.clone(),
            errors: self.heap.errors.clone(),
            prepared_error_stacks: self.heap.prepared_error_stacks.clone(),
            promises: self.heap.promises.clone(),
            iters: self.heap.iters.clone(),
            generators: self.heap.generators.clone(),
            bigints: self.heap.bigints.clone(),
            array_buffers: self.heap.array_buffers.clone(),
            typed_arrays: self.heap.typed_arrays.clone(),
            data_views: self.heap.data_views.clone(),
            proxies: self.heap.proxies.clone(),
            weak_maps: self.heap.weak_maps.clone(),
            weak_sets: self.heap.weak_sets.clone(),
            weak_refs: self.heap.weak_refs.clone(),
            module_namespaces: self.heap.module_namespaces.clone(),
            symbols: self.heap.symbols.clone(),
            accessors: self.heap.accessors.clone(),
            accessor_atoms_bloom: self.heap.accessor_atoms_bloom,
            accessors_tracked_len: self.heap.accessors_tracked_len,
            accessors_gen: self.heap.accessors_gen,
            finalization_registries: self.heap.finalization_registries.clone(),
            finalization_registry_by_oid: self.heap.finalization_registry_by_oid.clone(),
            pending_finalizers: self.heap.pending_finalizers.clone(),
            disposable_stacks: self.heap.disposable_stacks.clone(),
            disposable_stack_by_oid: self.heap.disposable_stack_by_oid.clone(),
            free_objects,
            free_arrays: self.heap.free_arrays.clone(),
            free_overflow: self.heap.free_overflow.clone(),
            free_strings: self.heap.free_strings.clone(),
            free_closures: self.heap.free_closures.clone(),
            free_upvalues: self.heap.free_upvalues.clone(),
            free_maps: self.heap.free_maps.clone(),
            free_sets: self.heap.free_sets.clone(),
            free_dates: self.heap.free_dates.clone(),
            free_regexps: self.heap.free_regexps.clone(),
            free_errors: self.heap.free_errors.clone(),
            free_promises: self.heap.free_promises.clone(),
            free_iters: self.heap.free_iters.clone(),
            free_generators: self.heap.free_generators.clone(),
            free_bigints: self.heap.free_bigints.clone(),
            free_array_buffers: self.heap.free_array_buffers.clone(),
            free_typed_arrays: self.heap.free_typed_arrays.clone(),
            free_data_views: self.heap.free_data_views.clone(),
            free_proxies: self.heap.free_proxies.clone(),
            free_weak_maps: self.heap.free_weak_maps.clone(),
            free_weak_sets: self.heap.free_weak_sets.clone(),
            free_weak_refs: self.heap.free_weak_refs.clone(),
            free_module_namespaces: self.heap.free_module_namespaces.clone(),
            free_bound_fns: self.heap.free_bound_fns.clone(),
            free_native_fns: self.heap.free_native_fns.clone(),
            total_gc_runs: self.heap.total_gc_runs,
            has_heap_bigints: self.heap.has_heap_bigints,
            has_sparse_arrays: self.has_sparse_arrays,
            alloc_since_gc: self.heap.alloc_since_gc,
            allocated_bytes: self.heap.allocated_bytes,
            peak_allocated_bytes: self.heap.peak_allocated_bytes,
            oom_triggered: self.heap.oom_triggered,
            bytes_since_gc: self.heap.bytes_since_gc,
            gc_byte_budget: self.heap.gc_byte_budget,
            tracked_collection_bytes: self.heap.tracked_collection_bytes,
            global_slots: self.global_slots.clone(),
            proto_epoch: self.proto_epoch,
            chunks_len: self.program.chunks.len(),
            web_apis_state: self.web_apis_state.clone(),
            web_streams_state: self.web_streams_state.clone(),
            callsite_proto: self.callsite_proto,
            async_resume_fn_oid: self.async_resume_fn_oid,
            async_dummy_prom_oid: self.async_dummy_prom_oid,
            module_cache: self.module_state.cache.clone(),
            module_active_stack: self.module_state.active_stack.clone(),
            module_meta_cache: self.module_state.meta_cache.clone(),
            module_env_roots: self.module_state.env_roots.clone(),
            module_records: self.module_state.records.clone(),
            module_cells: self.module_state.cells.clone(),
            all_modules_evaluated,
            rng_state: self.rng_state,
        }
    }

    /// Restore all JS heap/global/module state back to `ckpt` while keeping `Heap::shapes`
    /// strictly monotonic and preserving 100% of compiled Baseline & Tier-2 JIT machine code hot.
    pub fn restore_request_checkpoint(&mut self, ckpt: &RequestCheckpoint) {
        let obj_wm = ckpt.objects.len();
        let str_wm = ckpt.strings.len();
        let gc_ran = self.heap.total_gc_runs != ckpt.total_gc_runs;
        let proto_changed = self.proto_epoch != ckpt.proto_epoch;

        self.checkpoint_obj_wm
            .store(obj_wm, std::sync::atomic::Ordering::Relaxed);
        self.heap
            .checkpoint_strings_len
            .store(str_wm, std::sync::atomic::Ordering::Relaxed);

        // 1. Discard any dynamic chunks added during the request (`eval`/`new Function`), while
        // keeping `0..ckpt.chunks_len` compiled Baseline & Tier-2 machine code 100% HOT!
        if self.program.chunks.len() > ckpt.chunks_len {
            let n = ckpt.chunks_len;
            self.program.chunks.truncate(n);
            self.jit_entries.truncate(n);
            self.jit_fn1_entries.truncate(n);
            self.jit_cmp2_entries.truncate(n);
            self.jit_osr_entries.truncate(n);
            self.jit_attempted.truncate(n);
            self.jit_osr_attempted.truncate(n);
            self.chunk_jit_profile.truncate(n);
            self.const_cache.truncate(n);
            self.mul_mod_fuse.truncate(n);
            self.jit_tiers.truncate(n);
            self.jit_entry_flags.truncate(n);
            self.jit_tier_counters.truncate(n);
            self.jit_tier_counter_inits.truncate(n);
            if self.jit_gen_entries.len() > n {
                self.jit_gen_entries.truncate(n);
            }
            if self.jit_gen_attempted.len() > n {
                self.jit_gen_attempted.truncate(n);
            }
            if self.jit_deopt_counts.len() > n {
                self.jit_deopt_counts.truncate(n);
            }
            if self.call_feedback.len() > n {
                self.call_feedback.truncate(n);
            }
            if self.chunk_fast_gen.len() > n {
                self.chunk_fast_gen.truncate(n);
            }
        }

        // Scrub PropIcs referencing a post-watermark prototype object ONLY when one was actually recorded!
        if self.post_ckpt_proto_ic_dirty {
            for ch in &mut self.program.chunks {
                for ic in &mut ch.prop_ics {
                    let bad_mono = ic.proto_obj != INVALID_OBJ && (ic.proto_obj as usize) >= obj_wm;
                    let bad_pic = ic
                        .entries
                        .iter()
                        .any(|e| e.proto_obj != INVALID_OBJ && (e.proto_obj as usize) >= obj_wm);
                    if bad_mono || bad_pic {
                        ic.state = 0;
                        ic.pic_len = 0;
                        ic.proto_obj = INVALID_OBJ;
                        for e in &mut ic.entries {
                            e.proto_obj = INVALID_OBJ;
                        }
                    }
                }
            }
            self.post_ckpt_proto_ic_dirty = false;
        }

        // 2. Restore objects & mutable arena prefixes (NOTE: `self.heap.shapes` is NEVER truncated!).
        self.jit_free_buf_len = 0;
        self.heap.objects.reset_from_slice(&ckpt.objects);

        // Diff-restore `overflow_slots` & `arrays`: read-only slice compare skips untouched Vecs with
        // ZERO memcpy, ZERO malloc/free, and ZERO redundant `sync_all_*_headers`!
        let ov_wm = ckpt.overflow_slots.len();
        if self.heap.overflow_slots.len() >= ov_wm && self.heap.overflow_headers.len() >= ov_wm {
            self.heap.overflow_slots.truncate(ov_wm);
            self.heap.overflow_headers.truncate(ov_wm);
            for i in 0..ov_wm {
                let cur = &mut self.heap.overflow_slots[i];
                let saved = &ckpt.overflow_slots[i];
                if cur.as_slice() != saved.as_slice() {
                    cur.clone_from(saved);
                    self.heap.overflow_headers[i] = ArrayHeader {
                        ptr: cur.as_mut_ptr(),
                        len: cur.len(),
                    };
                }
            }
        } else {
            self.heap.overflow_slots.clone_from(&ckpt.overflow_slots);
            self.heap.sync_all_overflow_headers();
        }

        let arr_wm = ckpt.arrays.len();
        if self.heap.arrays.len() >= arr_wm && self.heap.array_headers.len() >= arr_wm {
            self.heap.arrays.truncate(arr_wm);
            self.heap.array_headers.truncate(arr_wm);
            for i in 0..arr_wm {
                let cur = &mut self.heap.arrays[i];
                let saved = &ckpt.arrays[i];
                if cur.as_slice() != saved.as_slice() {
                    cur.clone_from(saved);
                    self.heap.array_headers[i] = ArrayHeader {
                        ptr: cur.as_mut_ptr(),
                        len: cur.len(),
                    };
                }
            }
        } else {
            self.heap.arrays.clone_from(&ckpt.arrays);
            self.heap.sync_all_array_headers();
        }
        if !self.heap.array_sparse_lengths.is_empty() || !ckpt.array_sparse_lengths.is_empty() {
            self.heap
                .array_sparse_lengths
                .clone_from(&ckpt.array_sparse_lengths);
        }

        // Strings: delta-prune `str_intern` when `!gc_ran` (avoids scanning 3,000+ intern buckets!).
        let no_ckpt_free_strs = ckpt.free_strings.is_empty();
        if !gc_ran {
            let cur_str_len = self.heap.strings.len();
            if no_ckpt_free_strs && cur_str_len >= str_wm {
                if self.heap.str_intern.len() != ckpt.str_intern.len() {
                    let added = cur_str_len - str_wm;
                    if added <= 256 {
                        for idx in str_wm..cur_str_len {
                            let js = &self.heap.strings[idx];
                            if !js.is_slice() && js.len() <= crate::heap::STR_INTERN_MAX_LEN {
                                let s = js.as_str();
                                if self.heap.str_intern.get(s) == Some(&(idx as u32)) {
                                    self.heap.str_intern.remove(s);
                                }
                            }
                        }
                    }
                    if self.heap.str_intern.len() != ckpt.str_intern.len() {
                        let strings = &self.heap.strings;
                        self.heap.str_intern.retain(|_, &mut id| {
                            (id as usize) < str_wm && (id == 0 || !strings[id as usize].is_empty())
                        });
                        if self.heap.str_intern.len() != ckpt.str_intern.len() {
                            self.heap.str_intern.clone_from(&ckpt.str_intern);
                        }
                    }
                }
                self.heap.strings.truncate(str_wm);
            } else {
                self.heap.strings.truncate(str_wm);
                for &fid in &ckpt.free_strings {
                    if (fid as usize) < str_wm {
                        self.heap.strings[fid as usize] = crate::heap::JsStr::EMPTY;
                    }
                }
                let strings = &self.heap.strings;
                self.heap.str_intern.retain(|_, &mut id| {
                    (id as usize) < str_wm && (id == 0 || !strings[id as usize].is_empty())
                });
                if self.heap.str_intern.len() != ckpt.str_intern.len() {
                    self.heap.str_intern.clone_from(&ckpt.str_intern);
                }
            }
        } else {
            self.heap.strings.clone_from(&ckpt.strings);
            self.heap.has_str_slices = false;
            self.heap.str_intern.clone_from(&ckpt.str_intern);
        }
        self.heap.str_l1 = ckpt.str_l1;

        // Immutable-after-creation arenas when `!gc_ran`: truncate + restore any pre-ckpt free slots
        // (eliminates thousands of Vec/Box<str> clones on `closures`, `regexps`, `bound_fns`, `symbols`!)
        if !gc_ran && self.heap.closures.len() >= ckpt.closures.len() {
            let n = ckpt.closures.len();
            self.heap.closures.truncate(n);
            self.heap.closure_headers.truncate(n);
            for &fid in &ckpt.free_closures {
                let idx = fid as usize;
                if idx < n {
                    self.heap.closures[idx] = ckpt.closures[idx].clone();
                    let cl = &self.heap.closures[idx];
                    self.heap.closure_headers[idx] = ClosureHeader {
                        chunk_idx: cl.chunk_idx,
                        uv_len: cl.upvalues.len() as u32,
                        uv_ptr: cl.upvalues.as_ptr(),
                    };
                }
            }
            if self.closures_home_proto_dirty {
                for i in 0..n {
                    self.heap.closures[i].home_proto = ckpt.closures[i].home_proto;
                }
            }
        } else {
            self.heap.closures.clone_from(&ckpt.closures);
            self.heap.sync_all_closure_headers();
        }
        self.closures_home_proto_dirty = false;

        self.heap.upvalues.clone_from(&ckpt.upvalues);

        if !gc_ran && self.heap.native_fns.len() >= ckpt.native_fns.len() {
            let n = ckpt.native_fns.len();
            self.heap.native_fns.truncate(n);
            for &fid in &ckpt.free_native_fns {
                if (fid as usize) < n {
                    self.heap.native_fns[fid as usize] = ckpt.native_fns[fid as usize];
                }
            }
        } else {
            self.heap.native_fns.clone_from(&ckpt.native_fns);
        }

        if !gc_ran && self.heap.bound_fns.len() >= ckpt.bound_fns.len() {
            let n = ckpt.bound_fns.len();
            self.heap.bound_fns.truncate(n);
            for &fid in &ckpt.free_bound_fns {
                if (fid as usize) < n {
                    self.heap.bound_fns[fid as usize] = ckpt.bound_fns[fid as usize].clone();
                }
            }
        } else {
            self.heap.bound_fns.clone_from(&ckpt.bound_fns);
        }

        // Maps & Sets: skip cloning untouched maps (e.g. 2,000-entry `STORE_PMETA` FxHashMap!)
        let map_wm = ckpt.maps.len();
        if self.heap.maps.len() >= map_wm {
            self.heap.maps.truncate(map_wm);
            for i in 0..map_wm {
                let cur = &mut self.heap.maps[i];
                let saved = &ckpt.maps[i];
                if cur.live_count != saved.live_count || cur.entries != saved.entries {
                    cur.clone_from(saved);
                }
            }
        } else {
            self.heap.maps.clone_from(&ckpt.maps);
        }

        let set_wm = ckpt.sets.len();
        if self.heap.sets.len() >= set_wm {
            self.heap.sets.truncate(set_wm);
            for i in 0..set_wm {
                let cur = &mut self.heap.sets[i];
                let saved = &ckpt.sets[i];
                if cur.live_count != saved.live_count || cur.items != saved.items {
                    cur.clone_from(saved);
                }
            }
        } else {
            self.heap.sets.clone_from(&ckpt.sets);
        }

        if !self.heap.dates.is_empty() || !ckpt.dates.is_empty() {
            self.heap.dates.clone_from(&ckpt.dates);
        }

        // RegExps: `pattern` and `flags` are immutable when `!gc_ran`; restore ONLY `last_index`!
        let rx_wm = ckpt.regexps.len();
        if !gc_ran && self.heap.regexps.len() >= rx_wm {
            self.heap.regexps.truncate(rx_wm);
            for &fid in &ckpt.free_regexps {
                if (fid as usize) < rx_wm {
                    self.heap.regexps[fid as usize] = ckpt.regexps[fid as usize].clone();
                }
            }
            for i in 0..rx_wm {
                self.heap.regexps[i].last_index = ckpt.regexps[i].last_index;
            }
        } else {
            self.heap.regexps.clone_from(&ckpt.regexps);
        }
        self.heap.regexp_compiled.truncate(rx_wm);
        for &fid in &ckpt.free_regexps {
            if (fid as usize) < self.heap.regexp_compiled.len() {
                self.heap.regexp_compiled[fid as usize] = None;
            }
        }

        if !self.heap.errors.is_empty() || !ckpt.errors.is_empty() {
            self.heap.errors.clone_from(&ckpt.errors);
        }
        if !self.heap.prepared_error_stacks.is_empty() || !ckpt.prepared_error_stacks.is_empty() {
            self.heap
                .prepared_error_stacks
                .clone_from(&ckpt.prepared_error_stacks);
        }
        if !self.heap.promises.is_empty() || !ckpt.promises.is_empty() {
            self.heap.promises.clone_from(&ckpt.promises);
        }
        if !self.heap.iters.is_empty() || !ckpt.iters.is_empty() {
            self.heap.iters.clone_from(&ckpt.iters);
        }
        if !self.heap.generators.is_empty() || !ckpt.generators.is_empty() {
            self.heap.generators.clone_from(&ckpt.generators);
        }
        if self.heap.bigints.len() != ckpt.bigints.len() || gc_ran {
            self.heap.bigints.clone_from(&ckpt.bigints);
        }
        let mut ta_headers_dirty = false;
        if !self.heap.array_buffers.is_empty() || !ckpt.array_buffers.is_empty() {
            self.heap.array_buffers.clone_from(&ckpt.array_buffers);
            ta_headers_dirty = true;
        }
        if !self.heap.typed_arrays.is_empty() || !ckpt.typed_arrays.is_empty() {
            self.heap.typed_arrays.clone_from(&ckpt.typed_arrays);
            ta_headers_dirty = true;
        }
        if ta_headers_dirty {
            self.heap.sync_all_typed_array_headers();
        }
        if !self.heap.data_views.is_empty() || !ckpt.data_views.is_empty() {
            self.heap.data_views.clone_from(&ckpt.data_views);
        }
        if !self.heap.proxies.is_empty() || !ckpt.proxies.is_empty() {
            self.heap.proxies.clone_from(&ckpt.proxies);
        }
        if !self.heap.weak_maps.is_empty() || !ckpt.weak_maps.is_empty() {
            self.heap.weak_maps.clone_from(&ckpt.weak_maps);
        }
        if !self.heap.weak_sets.is_empty() || !ckpt.weak_sets.is_empty() {
            self.heap.weak_sets.clone_from(&ckpt.weak_sets);
        }
        if !self.heap.weak_refs.is_empty() || !ckpt.weak_refs.is_empty() {
            self.heap.weak_refs.clone_from(&ckpt.weak_refs);
        }
        if !gc_ran && self.heap.module_namespaces.len() >= ckpt.module_namespaces.len() {
            let n = ckpt.module_namespaces.len();
            self.heap.module_namespaces.truncate(n);
            for &fid in &ckpt.free_module_namespaces {
                if (fid as usize) < n {
                    self.heap.module_namespaces[fid as usize] =
                        ckpt.module_namespaces[fid as usize].clone();
                }
            }
        } else if !self.heap.module_namespaces.is_empty() || !ckpt.module_namespaces.is_empty() {
            self.heap
                .module_namespaces
                .clone_from(&ckpt.module_namespaces);
        }
        // Symbols are strictly append-only & immutable -> O(1) truncate, ZERO Box<str> clones!
        if self.heap.symbols.len() >= ckpt.symbols.len() {
            self.heap.symbols.truncate(ckpt.symbols.len());
        } else {
            self.heap.symbols.clone_from(&ckpt.symbols);
        }
        // Accessors: skip FxHashMap clone completely when `accessors_gen` & len match!
        if self.heap.accessors_gen != ckpt.accessors_gen
            || self.heap.accessors.len() != ckpt.accessors.len()
            || self.heap.accessors.len() != self.heap.accessors_tracked_len
        {
            self.heap.accessors.clone_from(&ckpt.accessors);
            self.heap.accessor_atoms_bloom = ckpt.accessor_atoms_bloom;
            self.heap.accessors_tracked_len = ckpt.accessors_tracked_len;
            self.heap.accessors_gen = ckpt.accessors_gen;
        }
        if !self.heap.finalization_registries.is_empty() || !ckpt.finalization_registries.is_empty()
        {
            self.heap
                .finalization_registries
                .clone_from(&ckpt.finalization_registries);
        }
        if !self.heap.finalization_registry_by_oid.is_empty()
            || !ckpt.finalization_registry_by_oid.is_empty()
        {
            self.heap
                .finalization_registry_by_oid
                .clone_from(&ckpt.finalization_registry_by_oid);
        }
        if !self.heap.pending_finalizers.is_empty() || !ckpt.pending_finalizers.is_empty() {
            self.heap
                .pending_finalizers
                .clone_from(&ckpt.pending_finalizers);
        }
        if !self.heap.disposable_stacks.is_empty() || !ckpt.disposable_stacks.is_empty() {
            self.heap
                .disposable_stacks
                .clone_from(&ckpt.disposable_stacks);
        }
        if !self.heap.disposable_stack_by_oid.is_empty() || !ckpt.disposable_stack_by_oid.is_empty()
        {
            self.heap
                .disposable_stack_by_oid
                .clone_from(&ckpt.disposable_stack_by_oid);
        }

        macro_rules! restore_free_vec {
            ($dst:expr, $src:expr) => {
                if !$dst.is_empty() || !$src.is_empty() {
                    if $src.is_empty() {
                        $dst.clear();
                    } else if $dst != $src {
                        $dst.clone_from($src);
                    }
                }
            };
        }
        restore_free_vec!(&mut self.heap.free_objects, &ckpt.free_objects);
        restore_free_vec!(&mut self.heap.free_arrays, &ckpt.free_arrays);
        restore_free_vec!(&mut self.heap.free_overflow, &ckpt.free_overflow);
        restore_free_vec!(&mut self.heap.free_strings, &ckpt.free_strings);
        restore_free_vec!(&mut self.heap.free_closures, &ckpt.free_closures);
        restore_free_vec!(&mut self.heap.free_upvalues, &ckpt.free_upvalues);
        restore_free_vec!(&mut self.heap.free_maps, &ckpt.free_maps);
        restore_free_vec!(&mut self.heap.free_sets, &ckpt.free_sets);
        restore_free_vec!(&mut self.heap.free_dates, &ckpt.free_dates);
        restore_free_vec!(&mut self.heap.free_regexps, &ckpt.free_regexps);
        restore_free_vec!(&mut self.heap.free_errors, &ckpt.free_errors);
        restore_free_vec!(&mut self.heap.free_promises, &ckpt.free_promises);
        restore_free_vec!(&mut self.heap.free_iters, &ckpt.free_iters);
        restore_free_vec!(&mut self.heap.free_generators, &ckpt.free_generators);
        restore_free_vec!(&mut self.heap.free_bigints, &ckpt.free_bigints);
        restore_free_vec!(&mut self.heap.free_array_buffers, &ckpt.free_array_buffers);
        restore_free_vec!(&mut self.heap.free_typed_arrays, &ckpt.free_typed_arrays);
        restore_free_vec!(&mut self.heap.free_data_views, &ckpt.free_data_views);
        restore_free_vec!(&mut self.heap.free_proxies, &ckpt.free_proxies);
        restore_free_vec!(&mut self.heap.free_weak_maps, &ckpt.free_weak_maps);
        restore_free_vec!(&mut self.heap.free_weak_sets, &ckpt.free_weak_sets);
        restore_free_vec!(&mut self.heap.free_weak_refs, &ckpt.free_weak_refs);
        restore_free_vec!(
            &mut self.heap.free_module_namespaces,
            &ckpt.free_module_namespaces
        );
        restore_free_vec!(&mut self.heap.free_bound_fns, &ckpt.free_bound_fns);
        restore_free_vec!(&mut self.heap.free_native_fns, &ckpt.free_native_fns);

        self.heap.has_heap_bigints = ckpt.has_heap_bigints;
        self.has_sparse_arrays = ckpt.has_sparse_arrays;
        self.heap.alloc_since_gc = ckpt.alloc_since_gc;
        self.heap.allocated_bytes = ckpt.allocated_bytes;
        self.heap.peak_allocated_bytes = ckpt.peak_allocated_bytes;
        self.heap.oom_triggered = ckpt.oom_triggered;
        self.heap.bytes_since_gc = ckpt.bytes_since_gc;
        self.heap.gc_byte_budget = ckpt.gc_byte_budget;
        self.heap.tracked_collection_bytes = ckpt.tracked_collection_bytes;

        // 3. Monotonic epoch invalidation for string/OID caches without touching JIT machine code!
        self.heap.total_gc_runs = self.heap.total_gc_runs.wrapping_add(1);
        self.ic_valid_epoch = self.ic_valid_epoch.wrapping_add(1);
        if proto_changed {
            self.proto_epoch = self.proto_epoch.wrapping_add(1);
            self.regexp_proto_clean_epoch = 0;
            self.gen_next_clean_epoch = 0;
            self.clean_proxy_proto_epoch = 0;
        }
        // `prop_stub_cache` (64 KiB): keep own-property stubs AND pre-checkpoint prototype stubs
        // 100% HOT when no post-checkpoint prototype was cached and `proto_epoch` did not change!
        if self.prop_stub_has_post_ckpt_proto || proto_changed {
            for e in self.prop_stub_cache.iter_mut() {
                if e.proto_oid != INVALID_OBJ {
                    *e = PropStubEntry::EMPTY;
                }
            }
            self.prop_stub_has_post_ckpt_proto = false;
        }
        self.prop_stub_epoch = self.proto_epoch;
        // `reflect_slot_cache` (32 KiB) validates `e.2 == heap.total_gc_runs as u32`, so bumping
        // `total_gc_runs` already invalidates every entry in O(1) without a 32 KiB memset!
        if (self.heap.total_gc_runs as u32) == 0 {
            self.reflect_slot_cache
                .fill((u32::MAX, u32::MAX, u32::MAX, 0));
        }
        self.proxy_handler_cache = [(u32::MAX, u16::MAX, u16::MAX, false, 0); 4];
        self.gen_fastmod_cache = [(0, 0); 16];
        self.gen_child_cache = [GenChildCacheEntry::EMPTY; 4];
        self.gen_child_cache_epoch = u64::MAX;
        if gc_ran || !no_ckpt_free_strs {
            self.heap.shape_keys_cache.clear();
            self.heap.shape_own_keys_cache.clear();
            self.heap.shape_enum_keys_cache.clear();
            self.utf16_cache.clear();
            self.atom_str_cache.clear();
            self.str_atom_cache.clear();
            for c in &mut self.const_cache {
                c.clear();
            }
        } else {
            if !self.heap.shape_keys_cache.is_empty() {
                self.heap
                    .shape_keys_cache
                    .retain(|_, sids| sids.iter().all(|&s| (s as usize) < str_wm));
            }
            if !self.heap.shape_own_keys_cache.is_empty() {
                self.heap
                    .shape_own_keys_cache
                    .retain(|_, (_, sids)| sids.iter().all(|&s| (s as usize) < str_wm));
            }
            if !self.heap.shape_enum_keys_cache.is_empty() {
                self.heap
                    .shape_enum_keys_cache
                    .retain(|_, entry| entry.sids.iter().all(|&s| (s as usize) < str_wm));
            }
            self.utf16_cache
                .retain_marked(|sid| (sid as usize) < str_wm);
            for slot in &mut self.atom_str_cache {
                if *slot != u32::MAX && (*slot as usize) >= str_wm {
                    *slot = u32::MAX;
                }
            }
            if self.str_atom_cache.len() > str_wm {
                self.str_atom_cache.truncate(str_wm);
            }
            if self.const_cache_post_ckpt_dirty {
                let bi_wm = ckpt.bigints.len();
                for c in &mut self.const_cache {
                    for slot in c {
                        if let Some(sid) = slot.as_str_id() {
                            if (sid as usize) >= str_wm {
                                *slot = Value::EMPTY;
                            }
                        } else if let Some(bid) = slot.as_bigint_id() {
                            if (bid as usize) >= bi_wm {
                                *slot = Value::EMPTY;
                            }
                        }
                    }
                }
            }
        }
        self.const_cache_post_ckpt_dirty = false;
        self.cached_atoms.legacy_sym_checked_len = 0;

        // 4. Restore globals, module cells/state, web platform side tables, and reset transient stacks.
        self.global_slots.clone_from(&ckpt.global_slots);
        let modules_clean = ckpt.all_modules_evaluated
            && !self.dynamic_import_since_ckpt
            && self.module_state.records.len() == ckpt.module_records.len()
            && self.module_state.cache.len() == ckpt.module_cache.len()
            && self.module_state.meta_cache.len() == ckpt.module_meta_cache.len()
            && self.module_state.env_roots == ckpt.module_env_roots;
        if !modules_clean {
            self.module_state.cache.clone_from(&ckpt.module_cache);
            self.module_state
                .meta_cache
                .clone_from(&ckpt.module_meta_cache);
            self.module_state
                .env_roots
                .clone_from(&ckpt.module_env_roots);
            self.module_state.records.clone_from(&ckpt.module_records);
        }
        if !self.module_state.active_stack.is_empty() || !ckpt.module_active_stack.is_empty() {
            self.module_state
                .active_stack
                .clone_from(&ckpt.module_active_stack);
        }
        let cells_wm = ckpt.module_cells.len();
        if self.module_state.cells.len() >= cells_wm {
            self.module_state.cells.truncate(cells_wm);
            for i in 0..cells_wm {
                let cur = &mut self.module_state.cells[i];
                let saved = &ckpt.module_cells[i];
                if cur.initialized != saved.initialized
                    || cur.materialized != saved.materialized
                    || cur.ns_targets.len() != saved.ns_targets.len()
                    || cur.imp_targets.len() != saved.imp_targets.len()
                {
                    cur.clone_from(saved);
                }
            }
        } else {
            self.module_state.cells.clone_from(&ckpt.module_cells);
        }
        self.dynamic_import_since_ckpt = false;

        self.web_apis_state.clone_from(&ckpt.web_apis_state);
        self.web_streams_state.clone_from(&ckpt.web_streams_state);
        self.callsite_proto = ckpt.callsite_proto;
        self.async_resume_fn_oid = ckpt.async_resume_fn_oid;
        self.async_dummy_prom_oid = ckpt.async_dummy_prom_oid;
        self.rng_state = ckpt.rng_state;

        self.microtasks.clear();
        self.pending_exception_bits = 0;
        self.unhandled_rejected_pids.clear();
        self.temp_roots.clear();
        self.host_roots.clear();
        self.active_frames.clear();
        self.active_microtask_promises.clear();
        self.handlers.clear();
        self.pending_finally_stack.clear();
        self.open_upvalues.clear();
        self.with_stack.clear();
        self.gen_chain_stack.clear();
        self.active_direct_gens.clear();
        self.reg_top = 0;
        self.call_depth = 0;
        self.gc_requested = 0;
        self.gc_bailout_regs.clear();
        self.current_new_target = Value::UNDEFINED;
        self.pending_super_new_target = Value::UNDEFINED;
        self.in_prepare_stack_trace = false;
        self.last_throw_frames.clear();
        self.last_throw_truncated = false;
        self.last_throw_omitted = 0;
        self.output_lines.clear();
        self.stderr_lines.clear();
        self.output_events.clear();
        self.output_bytes_recorded = 0;
        self.output_truncated = false;
        self.unsettled_awaits = 0;
        self.jit_active_gen_gid = u32::MAX;
        self.jit_flushed_upvalues.clear();
        self.jit_ran_since_gc = false;
        self.heap.gc_scratch.invalidate_sticky();
        if let Some(jit) = self.jit.as_mut() {
            jit.on_request_checkpoint_restore(obj_wm, str_wm);
        }

        // 5. Reclaim physical mmap tail pages & bloated Vec/HashMap capacities from spike requests
        // while keeping warm headroom so normal requests pay zero reallocations.
        self.heap.shrink_after_checkpoint_restore();
        if self.regs.capacity() > 8192 {
            self.regs.shrink_to(4096);
        }
        let sac_target = self.str_atom_cache.len().saturating_mul(2).max(2048);
        if self.str_atom_cache.capacity() > sac_target.saturating_mul(2) {
            self.str_atom_cache.shrink_to(sac_target);
        }
        if self.microtasks.capacity() > 512 {
            self.microtasks.shrink_to(128);
        }
        if self.temp_roots.capacity() > 1024 {
            self.temp_roots.shrink_to(256);
        }
        if self.gc_bailout_regs.capacity() > 1024 {
            self.gc_bailout_regs.shrink_to(0);
        }
        if self.output_lines.capacity() > 256 {
            self.output_lines.shrink_to(64);
        }
        if self.output_events.capacity() > 256 {
            self.output_events.shrink_to(64);
        }

        self.refresh_array_iter_clean_epoch();
        self.sync_jit_ptrs();
    }

    // --- C15 Superpower #1: Zero-JSON Direct Value / Shape Embedder APIs ---

    #[inline]
    pub fn intern_atom(&mut self, s: &str) -> Atom {
        self.interner.intern(s)
    }

    #[inline]
    pub fn resolve_atom(&self, atom: Atom) -> &str {
        self.interner.resolve(atom)
    }

    /// Walk or extend the plain-object shape tree for `atoms` with ZERO object allocations.
    #[inline]
    pub fn find_or_create_plain_shape(&mut self, atoms: &[Atom]) -> ShapeId {
        let mut shape = self.heap.plain_root_shape;
        for &atom in atoms {
            let (next, _) = self.heap.shapes.transition_add(shape, atom);
            shape = next;
        }
        shape
    }

    /// Allocate a plain JS object directly at `shape_id` populated from `slots` (zero shape transitions!).
    #[inline]
    pub fn alloc_plain_obj_with_shape(&mut self, shape_id: ShapeId, slots: &[Value]) -> Value {
        let expected = self.heap.shapes.get(shape_id).prop_count();
        if slots.len() >= expected {
            Value::from_obj_id(self.heap.alloc_literal_obj(shape_id, &slots[..expected]))
        } else {
            let mut padded = Vec::with_capacity(expected);
            padded.extend_from_slice(slots);
            padded.resize(expected, Value::UNDEFINED);
            Value::from_obj_id(self.heap.alloc_literal_obj(shape_id, &padded))
        }
    }

    /// Allocate a dense JS `Array` directly from a slice of `Value`s.
    #[inline]
    pub fn alloc_array_from_slice_val(&mut self, vals: &[Value]) -> Value {
        Value::from_obj_id(self.heap.alloc_array_from_slice(vals))
    }

    /// Allocate a JS `BigInt` directly from a signed 64-bit integer (reusing pinned `0n`/`1n`).
    #[inline]
    pub fn alloc_bigint_i64(&mut self, n: i64) -> Value {
        if n == 0 {
            return Value::from_bigint_id(self.heap.bigint_zero_id);
        }
        if n == 1 {
            return Value::from_bigint_id(self.heap.bigint_one_id);
        }
        Value::from_bigint_id(self.heap.alloc_bigint(crate::bigint::BigIntVal::from_i64(n)))
    }

    /// Extract an exact `i64` from a JS `BigInt` value (`None` if non-BigInt or out of `i64` range).
    #[inline]
    pub fn as_bigint_i64(&self, v: Value) -> Option<i64> {
        let bid = v.as_bigint_id()?;
        let bi = self.heap.bigints.get(bid as usize)?;
        let limbs = bi.limbs.as_slice();
        if limbs.len() > 2 {
            return None;
        }
        let lo = limbs.first().copied().unwrap_or(0) as u64;
        let hi = limbs.get(1).copied().unwrap_or(0) as u64;
        let mag = lo | (hi << 32);
        if bi.neg {
            if mag == (i64::MIN as u64) {
                Some(i64::MIN)
            } else if mag <= (i64::MAX as u64) {
                Some(-(mag as i64))
            } else {
                None
            }
        } else if mag <= (i64::MAX as u64) {
            Some(mag as i64)
        } else {
            None
        }
    }

    /// Allocate a JS `ArrayBuffer` directly from raw bytes (zero Base64/JSON encoding).
    #[inline]
    pub fn alloc_array_buffer_from_bytes(&mut self, bytes: &[u8]) -> Value {
        let oid = self.heap.alloc_array_buffer(ArrayBufferData {
            data: bytes.to_vec(),
            max_byte_length: None,
            detached: false,
            shared: false,
            immutable: false,
        });
        Value::from_obj_id(oid)
    }

    /// Borrow the raw bytes of a live (non-detached) JS `ArrayBuffer`.
    #[inline]
    pub fn as_array_buffer_bytes(&self, v: Value) -> Option<&[u8]> {
        let oid = v.as_obj_id()?;
        let obj = self.heap.objects.get(oid as usize)?;
        if obj.kind != ObjKind::ArrayBuffer {
            return None;
        }
        let buf = self.heap.array_buffers.get(obj.extra as usize)?;
        if buf.detached {
            return None;
        }
        Some(&buf.data)
    }

    #[inline]
    pub fn is_array_buffer(&self, v: Value) -> bool {
        v.as_obj_id()
            .and_then(|oid| self.heap.objects.get(oid as usize))
            .is_some_and(|obj| obj.kind == ObjKind::ArrayBuffer)
    }

    #[inline]
    pub fn is_array(&self, v: Value) -> bool {
        v.as_obj_id()
            .and_then(|oid| self.heap.objects.get(oid as usize))
            .is_some_and(|obj| {
                obj.kind == ObjKind::Array && (obj.flags & builtins::FLAG_IS_ITERATOR) == 0
            })
    }

    /// Borrow the dense element slice of a non-sparse JS `Array`.
    #[inline]
    pub fn array_slice(&self, v: Value) -> Option<&[Value]> {
        let oid = v.as_obj_id()?;
        let obj = self.heap.objects.get(oid as usize)?;
        if obj.kind != ObjKind::Array || (obj.flags & builtins::FLAG_IS_ITERATOR) != 0 {
            return None;
        }
        if !self.heap.array_sparse_lengths.is_empty()
            && self.heap.array_sparse_lengths.contains_key(&obj.extra)
        {
            return None;
        }
        self.heap.arrays.get(obj.extra as usize).map(Vec::as_slice)
    }

    /// Read enumerable own string-keyed properties of `oid` into `out` (fast-pathing clean
    /// `ObjKind::Plain` objects directly via `shape_own_keys_cache`, and falling back cleanly
    /// for objects with accessors, custom property descriptors, or `Proxy` traps).
    pub fn read_plain_own_props(
        &mut self,
        oid: u32,
        out: &mut Vec<(Atom, Value)>,
    ) -> Result<(), Value> {
        out.clear();
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Plain
            && (obj.flags & (FLAG_HAS_OWN_META | FLAG_ARGUMENTS)) == 0
        {
            let has_non_enum = self.heap.shapes.get(obj.shape).has_non_enumerable();
            if !has_non_enum && self.ensure_shape_own_keys_cache(obj.shape) {
                let atoms = &self.heap.shape_own_keys_cache[&obj.shape].0;
                let n = atoms.len();
                out.reserve(n);
                let inline_n = n.min(INLINE_SLOTS);
                for i in 0..inline_n {
                    out.push((atoms[i], obj.inline_slots[i]));
                }
                if n > INLINE_SLOTS {
                    let ov = &self.heap.overflow_slots[obj.overflow as usize];
                    for i in INLINE_SLOTS..n {
                        out.push((atoms[i], ov[i - INLINE_SLOTS]));
                    }
                }
                return Ok(());
            } else if has_non_enum && self.ensure_shape_enum_keys_cache(obj.shape) {
                let entry = &self.heap.shape_enum_keys_cache[&obj.shape];
                let n = entry.atoms.len();
                out.reserve(n);
                let ov = if obj.overflow != NO_OVERFLOW {
                    Some(self.heap.overflow_slots[obj.overflow as usize].as_slice())
                } else {
                    None
                };
                for i in 0..n {
                    let slot = entry.slots[i] as usize;
                    let v = if slot < INLINE_SLOTS {
                        obj.inline_slots[slot]
                    } else {
                        ov.unwrap()[slot - INLINE_SLOTS]
                    };
                    out.push((entry.atoms[i], v));
                }
                return Ok(());
            }
        }
        if obj.kind == ObjKind::Proxy {
            let own = crate::proxy_reflect::proxy_own_keys(self, oid)?;
            let enum_atom = self.cached_atoms.enumerable;
            let root_mark = self.temp_roots.len();
            self.temp_roots.extend_from_slice(&own);
            for k in own {
                if k.is_sym() {
                    continue;
                }
                let desc = match crate::proxy_reflect::proxy_get_own_prop_desc(self, oid, k) {
                    Ok(d) => d,
                    Err(e) => {
                        self.temp_roots.truncate(root_mark);
                        return Err(e);
                    }
                };
                let enumerable = desc
                    .as_obj_id()
                    .and_then(|doid| self.heap.get_prop_chain(doid, enum_atom))
                    .is_some_and(|(v, _, _)| self.is_truthy(v));
                if !enumerable {
                    continue;
                }
                let val = match crate::proxy_reflect::proxy_get_normalized(
                    self,
                    oid,
                    k,
                    Value::from_obj_id(oid),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        self.temp_roots.truncate(root_mark);
                        return Err(e);
                    }
                };
                self.temp_roots.push(val);
                let atom = if let Some(sid) = k.as_str_id() {
                    self.str_id_to_atom(sid)
                } else {
                    let ks = self.val_to_rust_string(k);
                    self.interner.intern(&ks)
                };
                out.push((atom, val));
            }
            self.temp_roots.truncate(root_mark);
            return Ok(());
        }
        let keys = builtins::own_property_keys_ordered(self, oid, false);
        let root_mark = self.temp_roots.len();
        for atom in keys {
            if !builtins::is_own_prop_present_and_enumerable(self, oid, atom) {
                continue;
            }
            let val = match builtins::get_prop_atom_checked(self, oid, atom) {
                Ok(v) => v,
                Err(e) => {
                    self.temp_roots.truncate(root_mark);
                    return Err(e);
                }
            };
            self.temp_roots.push(val);
            out.push((atom, val));
        }
        self.temp_roots.truncate(root_mark);
        Ok(())
    }

    #[inline]
    pub fn truncate_host_roots(&mut self, len: usize) {
        self.host_roots.truncate(len);
    }

    #[inline]
    pub fn host_roots_len(&self) -> usize {
        self.host_roots.len()
    }
}

// Keep `PropIc` imported cleanly
#[allow(dead_code)]
fn _use_prop_ic(_: PropIc) {}
#[allow(dead_code)]
fn _use_map_hash(h: &Heap, v: Value) -> u64 {
    map_key_hash(h, v)
}

#[cfg(test)]
mod vm_core_tests {
    use super::*;
    use kodra_bytecode::Chunk;

    fn eval_str(src: &str) -> String {
        let mut vm = Vm::new();
        let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
        vm.val_to_rust_string(val)
    }

    #[test]
    fn error_subclass_prototypes_and_prim_protos() {
        assert_eq!(
            eval_str(r#"
                const out = [];
                try { null.x; } catch (e) { out.push(e instanceof TypeError, e instanceof Error, !(e instanceof RangeError)); }
                try { notDefinedVar123; } catch (e) { out.push(e instanceof ReferenceError, e instanceof Error); }
                try { [].length = -1; } catch (e) { out.push(e instanceof RangeError, e instanceof Error); }
                try { decodeURI("%E0%A4%A"); } catch (e) { out.push(e instanceof URIError, e instanceof Error); }
                out.push((true).toString(), (false).valueOf());
                out.join(",")
            "#),
            "true,true,true,true,true,true,true,true,true,true,false"
        );

        let mut vm = Vm::new();
        let uri = vm.throw_uri_error("bad uri");
        let ev = vm.throw_eval_error("bad eval");
        let uri_oid = uri.as_obj_id().unwrap();
        let ev_oid = ev.as_obj_id().unwrap();
        assert_eq!(vm.heap.get_proto(uri_oid), vm.heap.uri_error_proto);
        assert_eq!(vm.heap.get_proto(ev_oid), vm.heap.eval_error_proto);

        // Symbol.prototype lookup via get_prim_prop
        let sym_proto = vm.heap.alloc_plain_obj();
        vm.heap.mark_as_proto(sym_proto);
        vm.heap.symbol_proto = sym_proto;
        let tag_atom = vm.interner.intern("myTag");
        let tag_val = Value::from_str_id(vm.heap.alloc_str("sym-proto-ok"));
        vm.heap.set_own_prop(sym_proto, tag_atom, tag_val);
        let sym_id = vm.heap.symbols.len() as u32;
        vm.heap.symbols.push(Some("test".into()));
        let got = vm.get_prim_prop(Value::from_sym_id(sym_id), tag_atom).unwrap();
        assert_eq!(vm.val_to_rust_string(got), "sym-proto-ok");
    }

    #[test]
    fn load_arguments_real_object_and_iterator() {
        let mut vm = Vm::new();
        // Install a test Symbol.iterator on Symbol so arguments gets [Symbol.iterator]
        vm.eval("Symbol.iterator = Symbol('Symbol.iterator');").unwrap();

        // Build a function chunk that executes Op::LoadArguments twice (testing identity)
        let mut chunk = Chunk::new(Some(vm.interner.intern("argFn")));
        chunk.param_count = 1;
        chunk.max_regs = 4;
        chunk.uses_arguments = true;
        // r1 = LoadArguments, r2 = LoadArguments, r3 = (r1 === r2), return r1
        chunk.code.push(Instr::new(Op::LoadArguments, 1, 0, 0));
        chunk.code.push(Instr::new(Op::LoadArguments, 2, 0, 0));
        chunk.code.push(Instr::new(Op::StrictEq, 3, 1, 2));
        let ic_same = chunk.prop_ics.len() as u16;
        let same_atom = vm.interner.intern("sameRef");
        chunk.prop_ics.push(PropIc::new(same_atom));
        chunk.code.push(Instr::new(Op::SetProp, 1, 3, ic_same));
        chunk.code.push(Instr::new(Op::Return, 0, 1, 0));

        let cidx = vm.program.chunks.len() as u32;
        vm.program.chunks.push(chunk);
        vm.jit_entries.push(None);
        vm.jit_fn1_entries.push(None);
        vm.jit_cmp2_entries.push(None);
        vm.jit_osr_entries.push(None);
        vm.jit_attempted.push(false);
        vm.jit_osr_attempted.push(false);
        vm.chunk_jit_profile.push(JIT_PROF_UNKNOWN);
        vm.jit_tiers.push(JIT_TIER_NONE);
        vm.jit_tier_counters.push(JIT_TIER_COUNTER_INIT);
        vm.jit_entry_flags.push(Vm::compute_chunk_entry_flags(&vm.program.chunks[cidx as usize]));
        vm.jit_entry_flags_ptr = vm.jit_entry_flags.as_ptr();
        vm.jit_tier_counters_ptr = vm.jit_tier_counters.as_mut_ptr();
        let fn_oid = vm.heap.alloc_closure(cidx, Vec::new());
        let fn_atom = vm.interner.intern("argFn");
        vm.set_global(fn_atom, Value::from_obj_id(fn_oid));

        let res = vm
            .eval(r#"
                const a = argFn(10, "hi", 30, 40);
                const spread = [...a];
                const forOf = [];
                for (const x of a) forOf.push(x);
                [
                    Array.isArray(a),
                    typeof a,
                    a.length,
                    a[0], a[1], a[2], a[3],
                    a.sameRef,
                    spread.join("-"),
                    forOf.join("-"),
                ].join("|")
            "#)
            .unwrap();
        assert_eq!(
            vm.val_to_rust_string(res),
            "false|object|4|10|hi|30|40|true|10-hi-30-40|10-hi-30-40"
        );
    }

    #[test]
    fn symbol_keys_and_custom_iterator_protocol() {
        assert_eq!(
            eval_str(r#"
                Symbol.iterator = Symbol("Symbol.iterator");
                const s1 = Symbol("dup");
                const s2 = Symbol("dup");
                const obj = { [s1]: 11, [s2]: 22, a: 1 };
                obj[s1] = 111;
                const forInKeys = [];
                for (const k in obj) forInKeys.push(k);
                const spreadObj = { ...obj };
                const delOk = delete obj[s2];

                // Custom iterable with getter guard on done:true
                let valueReadAfterDone = false;
                const custom = {
                    [Symbol.iterator]() {
                        let i = 0;
                        return {
                            next() {
                                if (i < 3) return { value: (i++) * 10, done: false };
                                return {
                                    done: true,
                                    get value() { valueReadAfterDone = true; return 999; }
                                };
                            }
                        };
                    }
                };
                const seen = [];
                for (const x of custom) seen.push(x);
                const arrSpread = [...custom];
                const [d0, d1, ...dRest] = custom;

                // Array with own [Symbol.iterator] override
                const customArr = [1, 2, 3];
                customArr[Symbol.iterator] = function() {
                    let k = 0;
                    return { next() { return k < 2 ? { value: 90 + (k++), done: false } : { done: true }; } };
                };
                const overrideSpread = [...customArr];

                // Non-iterable error checks
                let nonIterErr = false;
                try { for (const x of {}) {} } catch (e) { nonIterErr = e instanceof TypeError; }
                let badIterErr = false;
                try { for (const x of { [Symbol.iterator]: 42 }) {} } catch (e) { badIterErr = e instanceof TypeError; }
                let badResErr = false;
                try { for (const x of { [Symbol.iterator]() { return { next() { return 123; } }; } }) {} }
                catch (e) { badResErr = e instanceof TypeError; }

                [
                    obj[s1], s1 in obj, s2 in obj, delOk,
                    forInKeys.join(","),
                    spreadObj[s1], spreadObj[s2],
                    seen.join(","), arrSpread.join(","),
                    d0, d1, dRest.join(","),
                    valueReadAfterDone,
                    overrideSpread.join(","),
                    nonIterErr, badIterErr, badResErr,
                ].join("|")
            "#),
            "111|true|false|true|a|111|22|0,10,20|0,10,20|0|10|20|false|90,91|true|true|true"
        );
    }

    #[test]
    fn sparse_arrays_and_oom_elimination() {
        assert_eq!(
            eval_str(r#"
                // Non-index huge numbers (> 2^32 - 2) must NOT grow array length or OOM
                const a = [0, 1, 2];
                a[4294967295] = "maxu32";
                a[4294967296] = "over";
                a["9007199254740988"] = "safe";
                const r1 = [a.length, a[4294967295], a[4294967296], a["9007199254740988"]].join(",");

                // Max valid array index (2^32 - 2) sets length = 2^32 - 1 without OOM
                const b = [10, 20, 30];
                b[4294967294] = 999;
                const bLenBefore = b.length;
                const bValBefore = b[4294967294];
                b.length = 2;
                const r2 = [bLenBefore, bValBefore, b.length, b[1], b[2] === undefined, b[4294967294] === undefined].join(",");

                // Object.defineProperty & defineProperties with huge index
                const c = [];
                Object.defineProperty(c, 4294967294, { value: 100 });
                const d = [];
                Object.defineProperties(d, { "4294967294": { value: 200 } });
                const r3 = [c.length, c[4294967294], c.hasOwnProperty("4294967294"), d.length, d[4294967294]].join(",");

                // Invalid array lengths throw RangeError
                let rangeErrs = 0;
                for (const bad of [-1, 1.5, NaN, Infinity, 4294967296]) {
                    try { const x = []; x.length = bad; } catch (e) { if (e instanceof RangeError) rangeErrs++; }
                    try { new Array(bad); } catch (e) { if (e instanceof RangeError) rangeErrs++; }
                }

                [r1, r2, r3, rangeErrs].join("|")
            "#),
            "3,maxu32,over,safe|4294967295,999,2,20,true,true|4294967295,100,true,4294967295,200|10"
        );
    }

    #[test]
    fn symbol_conversion_type_errors_eval_syntax_and_object_integrity() {
        assert_eq!(
            eval_str(r#"
                const s = Symbol("x");
                let errs = 0;
                const ops = [
                    () => +s,
                    () => -s,
                    () => ~s,
                    () => s + 1,
                    () => "" + s,
                    () => `${s}`,
                    () => s - 1,
                    () => s * 2,
                    () => s / 2,
                    () => s % 2,
                    () => s ** 2,
                    () => s | 0,
                    () => s < 1,
                    () => s <= 1,
                    () => s > 1,
                    () => s >= 1,
                    () => { let v = s; v++; },
                ];
                for (const fn of ops) {
                    try { fn(); } catch (e) { if (e instanceof TypeError) errs++; }
                }
                const explicitOk = String(s) === "Symbol(x)" && (s == s) && !(s == 1) && !(s == "Symbol(x)");

                // Frozen / sealed / non-extensible integrity
                const f = Object.freeze({ a: 1 });
                f.a = 99;
                f.b = 2;
                const fDel = delete f.a;
                const sObj = Object.seal({ a: 1 });
                sObj.a = 42;
                sObj.b = 2;
                const sDel = delete sObj.a;
                const ne = Object.preventExtensions({ a: 1 });
                ne.a = 7;
                ne.b = 2;
                const neDel = delete ne.a;

                [
                    errs, explicitOk,
                    f.a, f.b === undefined, fDel,
                    sObj.a, sObj.b === undefined, sDel,
                    ne.a === undefined, ne.b === undefined, neDel
                ].join("|")
            "#),
            "17|true|1|true|false|42|true|false|true|true|true"
        );

        // eval parse error carries real SyntaxError in RuntimeError.thrown
        let mut vm = Vm::new();
        let err = vm.eval("function ({").unwrap_err();
        assert!(err.thrown.is_obj());
        let oid = err.thrown.as_obj_id().unwrap();
        assert_eq!(vm.heap.objects[oid as usize].kind, ObjKind::Error);
        assert_eq!(vm.heap.get_proto(oid), vm.heap.syntax_error_proto);
    }

    #[test]
    fn gc_sweeps_sparse_arrays_and_preserves_custom_iter_and_arguments_iter() {
        let mut vm = Vm::new();
        vm.gc_threshold = 256;
        vm.eval(r#"
            Symbol.iterator = Symbol("Symbol.iterator");
            for (let i = 0; i < 50; i++) {
                const dead = [];
                dead[4294967294] = i;
            }
            let live = [];
            live[4294967294] = 777;
            const custom = {
                [Symbol.iterator]() {
                    let k = 0;
                    return {
                        next() {
                            for (let j = 0; j < 20; j++) ({ tmp: j });
                            return k < 5 ? { value: { v: k++ }, done: false } : { done: true };
                        }
                    };
                }
            };
            const collected = [...custom].map(o => o.v).join(",");
            globalThis.__gcCheck = live.length + ":" + live[4294967294] + ":" + collected;
        "#)
        .unwrap();
        vm.collect_garbage();
        assert_eq!(
            vm.heap.array_sparse_lengths.len(),
            1,
            "all 50 dead sparse arrays should be swept, leaving only global `live`"
        );
        let check = vm.eval("globalThis.__gcCheck").unwrap();
        assert_eq!(vm.val_to_rust_string(check), "4294967295:777:0,1,2,3,4");
        vm.eval("live = null;").unwrap();
        vm.collect_garbage();
        assert_eq!(
            vm.heap.array_sparse_lengths.len(),
            0,
            "once `live` is cleared, array_sparse_lengths should be empty"
        );
    }

    #[test]
    fn osr_tierup_bailout_exception_dual_entry_and_fast_abi() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static OSR_COMPILES: AtomicUsize = AtomicUsize::new(0);
        static OSR_MID_CALLS: AtomicUsize = AtomicUsize::new(0);
        static OSR_ENTRY0_CALLS: AtomicUsize = AtomicUsize::new(0);
        static OSR_THIS_SEEN: AtomicUsize = AtomicUsize::new(0);
        static FN1_CALLS: AtomicUsize = AtomicUsize::new(0);
        static CMP2_CALLS: AtomicUsize = AtomicUsize::new(0);
        static OSR_MAX_REGS: AtomicUsize = AtomicUsize::new(0);

        // Mode: 0 = complete sum + this.bias, 1 = bailout, 2 = throw exception
        static OSR_MODE: AtomicUsize = AtomicUsize::new(0);

        extern "C" fn mock_osr_fn(vm_ptr: *mut Vm, regs_ptr: *mut u64, entry_pc: u32) -> u64 {
            let vm = unsafe { &mut *vm_ptr };
            assert!(vm.jit_depth >= 1, "jit_depth must be >= 1 inside OSR");
            let mode = OSR_MODE.load(Ordering::Relaxed);
            if mode == 1 {
                return JIT_BAILOUT_BITS;
            }
            if mode == 2 {
                let err = vm.throw_type_error("osr-boom");
                vm.pending_exception_bits = err.bits();
                return JIT_EXCEPTION_BITS;
            }
            let max_regs = OSR_MAX_REGS.load(Ordering::Relaxed);
            let this_bits = unsafe { *regs_ptr.add(max_regs) };
            let this_val = Value::from_bits(this_bits);
            if this_val.as_int() == Some(77) {
                OSR_THIS_SEEN.fetch_add(1, Ordering::Relaxed);
            }
            let n = Value::from_bits(unsafe { *regs_ptr.add(0) })
                .as_int()
                .expect("r0 = n");
            if entry_pc == 0 {
                OSR_ENTRY0_CALLS.fetch_add(1, Ordering::Relaxed);
                let mut acc: i32 = 0;
                for i in 0..n {
                    acc = acc.wrapping_add(i);
                }
                return Value::from_int(acc + this_val.as_int().unwrap_or(0)).bits();
            }
            OSR_MID_CALLS.fetch_add(1, Ordering::Relaxed);
            // Read current interpreter register state: chunk has (r0=n, r1=acc, r2=i)
            let mut acc = Value::from_bits(unsafe { *regs_ptr.add(1) })
                .as_int()
                .expect("r1 = acc");
            let mut i = Value::from_bits(unsafe { *regs_ptr.add(2) })
                .as_int()
                .expect("r2 = i");
            while i < n {
                acc = acc.wrapping_add(i);
                i += 1;
            }
            Value::from_int(acc + this_val.as_int().unwrap_or(0)).bits()
        }

        extern "C" fn mock_jit_fn(
            _vm: *mut Vm,
            _this: u64,
            args: *const u64,
            argc: u32,
        ) -> u64 {
            let a = if argc >= 1 {
                Value::from_bits(unsafe { *args }).as_int().unwrap_or(0)
            } else {
                0
            };
            if argc == 1 {
                return Value::from_int(a * 3 + 1).bits();
            }
            let b = if argc >= 2 {
                Value::from_bits(unsafe { *args.add(1) })
                    .as_int()
                    .unwrap_or(0)
            } else {
                0
            };
            Value::from_int(a - b).bits()
        }

        extern "C" fn mock_fn1(_vm: *mut Vm, arg0: u64) -> u64 {
            FN1_CALLS.fetch_add(1, Ordering::Relaxed);
            let x = Value::from_bits(arg0).as_int().unwrap_or(0);
            Value::from_int(x * 3 + 1).bits()
        }

        extern "C" fn mock_cmp2(_vm: *mut Vm, arg0: u64, arg1: u64) -> u64 {
            CMP2_CALLS.fetch_add(1, Ordering::Relaxed);
            let a = Value::from_bits(arg0).as_int().unwrap_or(0);
            let b = Value::from_bits(arg1).as_int().unwrap_or(0);
            Value::from_int(a - b).bits()
        }

        struct MockBackend {
            target_osr_chunk: usize,
            pending_fast: (Option<JitFn1>, Option<JitCmp2Fn>),
        }

        impl JitBackend for MockBackend {
            fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> Option<JitFn> {
                Some(mock_jit_fn)
            }

            fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
                if vm.program.chunks[chunk_idx].kind != ChunkKind::Function {
                    return JitCompileOutcome::Ineligible("non-function");
                }
                let pc = vm.program.chunks[chunk_idx].param_count;
                self.pending_fast = if pc == 1 {
                    (Some(mock_fn1), None)
                } else if pc == 2 {
                    (None, Some(mock_cmp2))
                } else {
                    (None, None)
                };
                JitCompileOutcome::Compiled {
                    func: mock_jit_fn,
                    tier: JitTier::BoxedFast,
                }
            }

            fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
                std::mem::take(&mut self.pending_fast)
            }

            fn compile_chunk_osr(
                &mut self,
                vm: &Vm,
                chunk_idx: usize,
                _osr_pc: usize,
            ) -> Option<JitOsrFn> {
                if chunk_idx != self.target_osr_chunk {
                    return None;
                }
                OSR_COMPILES.fetch_add(1, Ordering::Relaxed);
                OSR_MAX_REGS.store(vm.program.chunks[chunk_idx].max_regs as usize, Ordering::Relaxed);
                Some(mock_osr_fn)
            }
        }

        // Build a small compute-loop function chunk manually:
        // fn sumWithThis(n) { let acc = 0; for (let i = 0; i < n; i++) acc += i; return acc + this; }
        // Give it one PropIc so the cost model classifies it as `JIT_PROF_COMPUTE_LOOP`
        // (waits for IC warmup on call #1 instead of immediate pre-call JIT, triggering OSR at backedge 256).
        // regs: r0 = n, r1 = acc, r2 = i, r3 = this, r4 = tmp
        let make_loop_chunk = |vm: &mut Vm| -> (usize, u32) {
            let mut ch = Chunk::new(Some(vm.interner.intern("sumWithThis")));
            ch.param_count = 1;
            ch.max_regs = 5;
            ch.is_strict = true;
            let dummy_atom = vm.interner.intern("bias");
            ch.prop_ics.push(PropIc::new(dummy_atom));
            ch.code.push(Instr::new(Op::LoadInt, 1, 0, 0)); // 0: acc = 0
            ch.code.push(Instr::new(Op::LoadInt, 2, 0, 0)); // 1: i = 0
            ch.code.push(Instr::new(Op::LtJumpFalse, 2, 0, 6)); // 2: if !(i < n) goto 6
            ch.code.push(Instr::new(Op::Add, 1, 1, 2)); // 3: acc = acc + i
            ch.code.push(Instr::new(Op::Inc, 2, 2, 0)); // 4: i++
            ch.code.push(Instr::imm_u32(Op::Jump, 0, 2)); // 5: goto 2 (backedge -> 2)
            ch.code.push(Instr::new(Op::LoadThis, 3, 0, 0)); // 6: r3 = this
            ch.code.push(Instr::new(Op::Add, 1, 1, 3)); // 7: acc = acc + this
            ch.code.push(Instr::new(Op::Return, 0, 1, 0)); // 8: return acc
            let cidx = vm.program.chunks.len();
            vm.program.chunks.push(ch);
            vm.jit_entries.push(None);
            vm.jit_fn1_entries.push(None);
            vm.jit_cmp2_entries.push(None);
            vm.jit_osr_entries.push(None);
            vm.jit_attempted.push(false);
            vm.jit_osr_attempted.push(false);
            vm.chunk_jit_profile.push(JIT_PROF_UNKNOWN);
            vm.jit_tiers.push(JIT_TIER_NONE);
            vm.jit_tier_counters.push(JIT_TIER_COUNTER_INIT);
            vm.jit_entry_flags.push(Vm::compute_chunk_entry_flags(&vm.program.chunks[cidx]));
            vm.jit_entry_flags_ptr = vm.jit_entry_flags.as_ptr();
            vm.jit_tier_counters_ptr = vm.jit_tier_counters.as_mut_ptr();
            let fn_oid = vm.heap.alloc_closure(cidx as u32, Vec::new());
            (cidx, fn_oid)
        };

        // 1) Normal OSR mid-loop entry + dual-entry (entry_pc = 0) reuse on call #2
        OSR_COMPILES.store(0, Ordering::Relaxed);
        OSR_MID_CALLS.store(0, Ordering::Relaxed);
        OSR_ENTRY0_CALLS.store(0, Ordering::Relaxed);
        OSR_THIS_SEEN.store(0, Ordering::Relaxed);
        OSR_MODE.store(0, Ordering::Relaxed);
        {
            let mut vm = Vm::new();
            let (cidx, fn_oid) = make_loop_chunk(&mut vm);
            vm.set_jit_backend(Box::new(MockBackend {
                target_osr_chunk: cidx,
                pending_fast: (None, None),
            }));
            let expected = (0..500i32).sum::<i32>() + 77;
            let r1 = vm
                .call_value(
                    Value::from_obj_id(fn_oid),
                    Value::from_int(77),
                    &[Value::from_int(500)],
                )
                .unwrap();
            assert_eq!(r1.as_int(), Some(expected));
            assert_eq!(vm.jit_depth, 0);
            assert_eq!(OSR_COMPILES.load(Ordering::Relaxed), 1);
            assert_eq!(OSR_MID_CALLS.load(Ordering::Relaxed), 1);
            assert_eq!(OSR_ENTRY0_CALLS.load(Ordering::Relaxed), 0);
            assert!(vm.jit_attempted[cidx], "successful OSR must prevent duplicate recompile");

            // Call #2 must hit dual-entry entry_pc == 0 with zero recompile
            let expected2 = (0..400i32).sum::<i32>() + 77;
            let r2 = vm
                .call_value(
                    Value::from_obj_id(fn_oid),
                    Value::from_int(77),
                    &[Value::from_int(400)],
                )
                .unwrap();
            assert_eq!(r2.as_int(), Some(expected2));
            assert_eq!(vm.jit_depth, 0);
            assert_eq!(OSR_COMPILES.load(Ordering::Relaxed), 1);
            assert_eq!(OSR_ENTRY0_CALLS.load(Ordering::Relaxed), 1);
            assert_eq!(OSR_THIS_SEEN.load(Ordering::Relaxed), 2);
        }

        // 2) OSR bailout seamlessly continues interpreter loop to exact result
        OSR_MODE.store(1, Ordering::Relaxed);
        {
            let mut vm = Vm::new();
            let (cidx, fn_oid) = make_loop_chunk(&mut vm);
            vm.set_jit_backend(Box::new(MockBackend {
                target_osr_chunk: cidx,
                pending_fast: (None, None),
            }));
            let expected = (0..400i32).sum::<i32>() + 77;
            let r = vm
                .call_value(
                    Value::from_obj_id(fn_oid),
                    Value::from_int(77),
                    &[Value::from_int(400)],
                )
                .unwrap();
            assert_eq!(r.as_int(), Some(expected));
            assert_eq!(vm.jit_depth, 0);
            assert!(vm.jit_stats.jit_deopts >= 1);
        }

        // 3) OSR exception propagates cleanly with jit_depth restored to 0
        OSR_MODE.store(2, Ordering::Relaxed);
        {
            let mut vm = Vm::new();
            let (cidx, fn_oid) = make_loop_chunk(&mut vm);
            vm.set_jit_backend(Box::new(MockBackend {
                target_osr_chunk: cidx,
                pending_fast: (None, None),
            }));
            let err = vm
                .call_value(
                    Value::from_obj_id(fn_oid),
                    Value::from_int(77),
                    &[Value::from_int(400)],
                )
                .unwrap_err();
            assert_eq!(vm.jit_depth, 0);
            assert!(vm.val_to_rust_string(err).contains("osr-boom"));
        }

        // 4) JitFn1 and JitCmp2Fn direct dispatch via call_closure_fast
        FN1_CALLS.store(0, Ordering::Relaxed);
        CMP2_CALLS.store(0, Ordering::Relaxed);
        {
            let mut vm = Vm::new();
            vm.jit_threshold = 0;
            vm.set_jit_backend(Box::new(MockBackend {
                target_osr_chunk: usize::MAX,
                pending_fast: (None, None),
            }));
            let out = vm
                .eval(r#"
                    function f1(x) { return x * 3 + 1; }
                    function f2(a, b) { return a - b; }
                    let s = 0;
                    for (let i = 0; i < 4; i++) s += f1(i) + f2(10, i);
                    s
                "#)
                .unwrap();
            assert_eq!(out.as_int(), Some(56));
            assert!(FN1_CALLS.load(Ordering::Relaxed) >= 3);
            assert!(CMP2_CALLS.load(Ordering::Relaxed) >= 3);
        }
    }

    #[test]
    fn type_hints_wiring_script_and_es_module() {
        use kodra_bytecode::{ChunkTypeHints, ProgramTypeHints, TsTypeHint};

        // 1. Script eval_with_source consumes pending_type_hints and stamps matching chunks
        let src = concat!(
            "function sum2(a, b) { return a + b; }\n",
            "const sq = (n) => n * n;\n",
            "sum2(3, 4) + sq(5);\n",
        );
        let sum_off = src.find("function sum2").unwrap() as u32;
        let sq_off = src.find("(n) =>").unwrap() as u32;
        let mut hints = ProgramTypeHints {
            functions: vec![
                (
                    sum_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number, TsTypeHint::Number],
                        return_type: TsTypeHint::Number,
                        this_fields: Vec::new(),
                    },
                ),
                (
                    sq_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Int32],
                        return_type: TsTypeHint::Int32,
                        this_fields: Vec::new(),
                    },
                ),
            ],
        };
        hints.functions.sort_by_key(|&(o, _)| o);

        let mut vm = Vm::new();
        vm.set_pending_type_hints(Some(hints.clone()));
        let res = vm.eval_with_source(EvalSource::js("typed.ts", src)).unwrap();
        assert_eq!(res.as_int(), Some(32));
        assert!(vm.pending_type_hints.is_none(), "pending_type_hints must be consumed");

        let sum_ch = vm
            .program
            .chunks
            .iter()
            .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "sum2"))
            .expect("sum2 chunk");
        assert_eq!(
            sum_ch.type_hints.as_deref().map(|h| h.return_type),
            Some(TsTypeHint::Number)
        );
        let sq_ch = vm
            .program
            .chunks
            .iter()
            .find(|c| c.is_arrow && c.span.start == sq_off)
            .expect("sq arrow chunk");
        assert_eq!(
            sq_ch.type_hints.as_deref().map(|h| h.return_type),
            Some(TsTypeHint::Int32)
        );

        // Parse error must still consume pending_type_hints so they never leak to next eval
        vm.set_pending_type_hints(Some(hints));
        assert!(vm.eval_with_source(EvalSource::js("bad.ts", "function (")).is_err());
        assert!(vm.pending_type_hints.is_none());

        // 2. ES module eval_module_loaded threads LoadedModule::type_hints into module chunks
        let mod_src = concat!(
            "export function mul(a, b) { return a * b; }\n",
            "export const dbl = (x) => x * 2;\n",
            "export const out = mul(6, 7) + dbl(5);\n",
        );
        let mul_off = mod_src.find("function mul").unwrap() as u32;
        let dbl_off = mod_src.find("(x) =>").unwrap() as u32;
        let mut mod_hints = ProgramTypeHints {
            functions: vec![
                (
                    mul_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number, TsTypeHint::Number],
                        return_type: TsTypeHint::Number,
                        this_fields: Vec::new(),
                    },
                ),
                (
                    dbl_off,
                    ChunkTypeHints {
                        param_types: vec![TsTypeHint::Number],
                        return_type: TsTypeHint::Number,
                        this_fields: Vec::new(),
                    },
                ),
            ],
        };
        mod_hints.functions.sort_by_key(|&(o, _)| o);

        let mut mod_vm = Vm::new();
        let loaded = crate::modules::LoadedModule::js(mod_src.to_owned()).with_type_hints(mod_hints);
        let ns_oid = crate::modules::eval_module_loaded(&mut mod_vm, "math.mts", loaded).unwrap();
        let out_atom = mod_vm.interner.intern("out");
        let out_val = crate::modules::module_ns_get(&mut mod_vm, ns_oid, out_atom).unwrap();
        assert_eq!(out_val.as_int(), Some(52));

        let mul_ch = mod_vm
            .program
            .chunks
            .iter()
            .find(|c| c.name.is_some_and(|a| mod_vm.interner.resolve(a) == "mul"))
            .expect("mul module chunk");
        assert!(mul_ch.type_hints.is_some(), "ES module function should receive type_hints");

        let dbl_ch = mod_vm
            .program
            .chunks
            .iter()
            .find(|c| c.is_arrow && c.span.start == dbl_off)
            .expect("dbl module arrow chunk");
        assert!(dbl_ch.type_hints.is_some(), "ES module arrow should receive type_hints");

        assert!(
            mod_vm
                .program
                .chunks
                .iter()
                .filter(|c| matches!(c.kind, ChunkKind::ModuleFactory | ChunkKind::ModuleBody))
                .all(|c| c.type_hints.is_none()),
            "synthetic module factory/body chunks must never receive user type hints"
        );
    }

    #[test]
    fn smart_tier_counter_and_profile_hot_chunks_accounting() {
        use kodra_bytecode::{Chunk, ChunkTypeHints, TsTypeHint};

        let make_chunk = |ops: usize, with_hints: bool| -> Chunk {
            let mut ch = Chunk::new(None);
            ch.code.resize(ops, Instr::new(Op::LoadUndefined, 0, 0, 0));
            if with_hints {
                ch.type_hints = Some(Box::new(ChunkTypeHints {
                    param_types: vec![TsTypeHint::Number],
                    return_type: TsTypeHint::Number,
                    this_fields: Vec::new(),
                }));
            }
            ch
        };

        // TS-hinted chunks promote rapidly during warmup (24)
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(140, true), JIT_PROF_DEFERRED_HELPER_32), 24);

        // Short loops & short helpers
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(20, false), JIT_PROF_COMPUTE_LOOP), 256);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(20, false), JIT_PROF_HOT_HELPER), 128);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(32, false), JIT_PROF_HOT_HELPER), 2048);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(40, false), JIT_PROF_DEFERRED_HELPER_32), 2048);

        // Medium chunks: 1024 with loop, 6144 without loop
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(64, false), JIT_PROF_COMPUTE_LOOP), 1024);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(64, false), JIT_PROF_DEFERRED_HELPER_16), 6144);

        // Large branchy library chunks (> 96 ops): sustained-load budget clamped to [12288, 49152]
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(100, false), JIT_PROF_DEFERRED_HELPER_32), 12288);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(250, false), JIT_PROF_COMPUTE_LOOP), 16000);
        assert_eq!(Vm::compute_initial_tier_counter(&make_chunk(900, false), JIT_PROF_COMPUTE_LOOP), 49152);

        // Verify profile_hot_chunks accurately uses per-chunk initial counters without under/over-counting
        let mut vm = Vm::new();
        vm.eval("function tiny(x){return x+1;} function big(x){return x+2;} function cold(x){return x;}").unwrap();
        let find_idx = |name: &str| {
            vm.program
                .chunks
                .iter()
                .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
                .unwrap()
        };
        let i_tiny = find_idx("tiny");
        let i_big = find_idx("big");
        let i_cold = find_idx("cold");

        // `tiny`: promoted after exhausting 24 Tier-1 ticks (rem set to i32::MAX / 2)
        vm.program.chunks[i_tiny].hot_count = 2;
        vm.jit_tiers[i_tiny] = JIT_TIER_OPT;
        vm.jit_tier_counter_inits[i_tiny] = 24;
        vm.jit_tier_counters[i_tiny] = i32::MAX / 2;

        // `big`: running in Tier-1 Baseline with init=2048, 300 ticks elapsed (rem=1748)
        vm.program.chunks[i_big].hot_count = 4;
        vm.jit_tiers[i_big] = JIT_TIER_BASELINE;
        vm.jit_tier_counter_inits[i_big] = 2048;
        vm.jit_tier_counters[i_big] = 1748;

        // `cold`: interpreter-only (3 calls), never compiled to Baseline
        vm.program.chunks[i_cold].hot_count = 3;
        vm.jit_tiers[i_cold] = JIT_TIER_NONE;
        vm.jit_tier_counter_inits[i_cold] = 0;

        let prof = vm.profile_hot_chunks(10);
        let get_hot = |idx: usize| prof.iter().find(|e| e.chunk_idx == idx).unwrap().hot_count;
        assert_eq!(get_hot(i_big), 304, "4 interp + 300 baseline ticks = 304");
        assert_eq!(get_hot(i_tiny), 26, "2 interp + 24 baseline ticks before promotion = 26");
        assert_eq!(get_hot(i_cold), 3, "interpreter-only chunk must not be inflated");
    }

    #[test]
    fn jit_regexp_test_fast_parity_and_fallbacks() {
        let mut vm = Vm::new();
        let re_simple = vm.eval("/hello\\s+world/i").unwrap();
        let re_global = vm.eval("/ab/g").unwrap();
        let re_sticky = vm.eval("/\\d+/y").unwrap();
        let re_utf8 = vm.eval("/caf[eé]/u").unwrap();
        let re_frozen = vm.eval("const r = /a/g; Object.freeze(r); r").unwrap();
        let re_custom = vm.eval("const r2 = /a/; r2.exec = () => null; r2").unwrap();

        let s_match = Value::from_str_id(vm.heap.alloc_str("Say HELLO   world!"));
        let s_miss = Value::from_str_id(vm.heap.alloc_str("goodbye"));
        let s_ab = Value::from_str_id(vm.heap.alloc_str("ab_ab"));
        let s_num = Value::from_str_id(vm.heap.alloc_str("123x456"));
        let s_utf8 = Value::from_str_id(vm.heap.alloc_str("un café"));

        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_simple.bits(), s_match.bits()),
            Value::TRUE.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_simple.bits(), s_miss.bits()),
            Value::FALSE.bits()
        );

        // Global lastIndex advances and resets to 0 on miss
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_global.bits(), s_ab.bits()),
            Value::TRUE.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_global.bits(), s_ab.bits()),
            Value::TRUE.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_global.bits(), s_ab.bits()),
            Value::FALSE.bits()
        );
        let g_oid = re_global.as_obj_id().unwrap();
        assert_eq!(vm.heap.regexps[vm.heap.objects[g_oid as usize].extra as usize].last_index, 0);

        // Sticky regex
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_sticky.bits(), s_num.bits()),
            Value::TRUE.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_sticky.bits(), s_num.bits()),
            Value::FALSE.bits()
        );

        // UTF-8 string support
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_utf8.bits(), s_utf8.bits()),
            Value::TRUE.bits()
        );

        // Slow-path fallbacks return Value::EMPTY.bits()
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, Value::from_int(1).bits(), s_match.bits()),
            Value::EMPTY.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_simple.bits(), Value::from_int(1).bits()),
            Value::EMPTY.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_frozen.bits(), s_match.bits()),
            Value::EMPTY.bits()
        );
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_custom.bits(), s_match.bits()),
            Value::EMPTY.bits()
        );

        // Prototype mutation invalidates the fast path immediately
        vm.eval("RegExp.prototype.exec = () => null;").unwrap();
        assert_eq!(
            crate::jit_fastpaths::jit_regexp_test_fast(&mut vm, re_simple.bits(), s_match.bits()),
            Value::EMPTY.bits()
        );
    }
}

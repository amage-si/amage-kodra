pub mod bigint;
pub mod builtins;
pub mod diag;
pub mod gc;
pub mod heap;
pub mod intl;
pub mod iterator_helpers;
pub mod jit_fastpaths;
pub mod jit_v06_helpers;
pub mod json;
pub mod modules;
pub mod proxy_reflect;
pub mod regexp;
pub mod regexp_jit;
pub(crate) mod regexp_resharp;
pub mod sandbox;
pub mod shape;
pub mod typed_array;
pub(crate) mod utf16_cache;
pub mod value;
pub mod vm;
pub mod web_apis;
pub mod web_streams;

pub use bigint::BigIntVal;
pub use gc::{GcStats, INITIAL_GC_THRESHOLD};
pub use sandbox::{
    FetchRequest, FetchResponse, HostClock, HostFetch, HostRng, InterruptHandle, SandboxConfig,
    SandboxState, TerminationReason, INTERRUPT_BUDGET_WATCH, INTERRUPT_CANCELLED, INTERRUPT_FUEL,
    INTERRUPT_NONE, INTERRUPT_OOM, INTERRUPT_TERMINATE_MASK, INTERRUPT_TIMEOUT,
};
pub use heap::{
    ArrayBufferData, ArrayHeader, DataViewData, DataViewHeader, ErrorData, GeneratorData,
    GeneratorState, Heap, JsObject, ModuleNamespaceData, NativeFnPtr, ObjKind, PendingFinally,
    PromiseState, ProxyData, RawStackFrame, TypedArrayData, TypedArrayHeader, TypedArrayKind,
    WeakMapData, WeakRefData, WeakSetData, DV_FLAG_DETACHED_OR_RESIZABLE, DV_FLAG_IMMUTABLE,
    EMPTY_ARRAY_HEADER_ID, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE, FLAG_GC_MARK,
    FLAG_HAS_OWN_META, FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS,
    MAX_DENSE_ARRAY_LEN, TA_FLAG_DETACHED_OR_RESIZABLE, TA_FLAG_IMMUTABLE,
};
pub use modules::{
    CompiledModuleCache, FileSystemModuleLoader, InMemoryModuleLoader, LoadedModule,
    ModuleLoadError, ModuleLoadErrorKind, ModuleLoader, ModuleState, SourceTransform,
};
pub use shape::{
    CanonicalShapeRecipe, Shape, ShapeId, ShapeTable, SHAPE_ATTR_CONFIGURABLE, SHAPE_ATTR_DEFAULT,
    SHAPE_ATTR_ENUMERABLE, SHAPE_ATTR_WRITABLE,
};
pub use value::{
    format_js_number, Value, JIT_BAILOUT_BITS, JIT_EXCEPTION_BITS, TAG_BIGINT, TAG_INT, TAG_OBJ,
    TAG_PRIM, TAG_STR, TAG_SYM,
};
pub use kodra_diag::Phase;
pub use jit_fastpaths::{ConstructIcCell, InstanceofIcCell};
pub use vm::{
    jit_helpers, prop_stub_index, AwaitStep, BaseRuntimeImage, BundleSnapshotFp, CallFrame,
    ChunkProfileEntry, EvalSource, GenJitFn, JitBackend, JitBackendVmPtrs, JitCmp2Fn,
    JitCompileOutcome, JitFn, JitFn1, JitOsrFn, PropStubEntry, RequestCheckpoint, RuntimeError,
    Vm, WorkerVmScratch, FRAME_CONSTRUCT, FRAME_JIT, FRAME_NATIVE,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR,
    JIT_ENTRY_FLAG_IS_BASELINE, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL, JIT_ENTRY_FLAG_STRICT_OR_ARROW,
    JIT_TIER_BASELINE, JIT_TIER_COUNTER_INIT, JIT_TIER_NONE, JIT_TIER_OPT, JIT_TIER_REJECTED,
    JIT_TIER_TURBO,
    PC_UNKNOWN, PROP_STUB_CACHE_LEN, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT, PROP_STUB_MISSING,
    VM_ARRAY_ITER_CLEAN_EPOCH_OFF, VM_ARRAY_SHAPE_ID_OFF, VM_ASCII_CHAR_SIDS_PTR_OFF,
    VM_ORIG_ARRAY_POP_OID_OFF, VM_ORIG_MAP_GET_OID_OFF, VM_ORIG_OBJECT_KEYS_OID_OFF,
    VM_ORIG_REFLECT_OWN_KEYS_OID_OFF, VM_ORIG_REGEXP_EXEC_OID_OFF, VM_ORIG_SET_HAS_OID_OFF,
    VM_ORIG_STR_CHAR_CODE_AT_OID_OFF, VM_ORIG_STR_INDEX_OF_OID_OFF, VM_ORIG_STR_SLICE_OID_OFF,
    VM_ORIG_STR_STARTS_WITH_OID_OFF, VM_TYPED_ARRAY_HEADERS_LEN_OFF,
    VM_TYPED_ARRAY_HEADERS_PTR_OFF, VM_NURSERY_CUR_OFF, VM_NURSERY_END_OFF,
    VM_DIRTY_CARDS_PTR_OFF, VM_DATA_VIEW_HEADERS_PTR_OFF, VM_DATA_VIEW_HEADERS_LEN_OFF,
    VM_JIT_GEN_ENTRIES_PTR_OFF, VM_JIT_GEN_ENTRIES_LEN_OFF, VM_GC_UNWIND_GEN_CALL_DST_OFF,
    VM_GC_BAILOUT_CALL_DST_OFF, VM_GC_BAILOUT_PREPARED_OFF, VM_NATIVE_DEPTH_OFF,
    VM_MAX_HEAP_BYTES_OFF, VM_STR_ITER_CLEAN_CELL_OFF, VM_BASELINE_IC_BASES_PTR_OFF,
    VM_LOOP_IC_BASES_PTR_OFF, VM_TURBO_IC_BASES_PTR_OFF, VM_SET_PROP_STUB_PTR_OFF,
    VM_STR_ELEM_STUB_PTR_OFF, VM_SET_STR_ELEM_STUB_PTR_OFF,
};

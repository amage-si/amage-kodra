pub mod bigint;
pub mod builtins;
pub mod diag;
pub mod gc;
pub mod heap;
pub mod intl;
pub mod jit_fastpaths;
pub mod jit_v06_helpers;
pub mod json;
pub mod modules;
pub mod proxy_reflect;
pub mod regexp;
pub(crate) mod regexp_resharp;
pub mod sandbox;
pub mod shape;
pub mod typed_array;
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
    ArrayBufferData, ArrayHeader, DataViewData, ErrorData, GeneratorData, GeneratorState, Heap,
    JsObject, ModuleNamespaceData, NativeFnPtr, ObjKind, PromiseState, ProxyData, RawStackFrame,
    TypedArrayData, TypedArrayKind, WeakMapData, WeakRefData, WeakSetData, FLAG_ARGUMENTS,
    FLAG_FROZEN, FLAG_GC_FREE, FLAG_GC_MARK, FLAG_HAS_OWN_META, FLAG_IS_PROTO,
    FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, MAX_DENSE_ARRAY_LEN,
};
pub use modules::{
    FileSystemModuleLoader, InMemoryModuleLoader, LoadedModule, ModuleLoadError,
    ModuleLoadErrorKind, ModuleLoader, ModuleState, SourceTransform,
};
pub use shape::{Shape, ShapeId, ShapeTable};
pub use value::{
    format_js_number, Value, JIT_BAILOUT_BITS, JIT_EXCEPTION_BITS, TAG_BIGINT, TAG_INT, TAG_OBJ,
    TAG_PRIM, TAG_STR, TAG_SYM,
};
pub use kodra_diag::Phase;
pub use jit_fastpaths::{ConstructIcCell, InstanceofIcCell};
pub use vm::{
    jit_helpers, prop_stub_index, CallFrame, ChunkProfileEntry, EvalSource, JitBackend, JitCmp2Fn,
    JitCompileOutcome, JitFn, JitFn1, JitOsrFn, PropStubEntry, RuntimeError, Vm, FRAME_CONSTRUCT,
    FRAME_JIT, FRAME_NATIVE, JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR,
    JIT_ENTRY_FLAG_IS_BASELINE, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL, JIT_ENTRY_FLAG_STRICT_OR_ARROW,
    JIT_TIER_BASELINE, JIT_TIER_COUNTER_INIT, JIT_TIER_NONE, JIT_TIER_OPT, JIT_TIER_REJECTED,
    PC_UNKNOWN, PROP_STUB_CACHE_LEN, PROP_STUB_CACHE_MASK, PROP_STUB_HASH_MULT,
};

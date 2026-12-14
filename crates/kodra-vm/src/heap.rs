use crate::bigint::BigIntVal;
use crate::shape::{ShapeId, ShapeTable, INVALID_OBJ};
use crate::value::Value;
use kodra_ast::Atom;
use rustc_hash::{FxHashMap, FxHashSet};

pub const INLINE_SLOTS: usize = 6;
pub const NO_EXTRA: u32 = u32::MAX;
pub const NO_OVERFLOW: u32 = u32::MAX;
/// `JsObject.flags` bit 0: object is used as a prototype (mutations bump `Vm::proto_epoch`).
pub const FLAG_IS_PROTO: u8 = 1 << 0;
/// `JsObject.flags` bit 1: mark bit used by the arena mark-sweep GC.
pub const FLAG_GC_MARK: u8 = 1 << 1;
/// `JsObject.flags` bit 2: slot is currently on the GC free list.
pub const FLAG_GC_FREE: u8 = 1 << 2;
/// `JsObject.flags` bit 3: object is non-extensible (`Object.preventExtensions`).
pub const FLAG_NON_EXTENSIBLE: u8 = 1 << 3;
/// `JsObject.flags` bit 4: object is sealed (`Object.seal`).
pub const FLAG_SEALED: u8 = 1 << 4;
/// `JsObject.flags` bit 5: object is frozen (`Object.freeze`).
pub const FLAG_FROZEN: u8 = 1 << 5;
/// `JsObject.flags` bit 6: object is a function `arguments` object (iterable fallback when `Symbol.iterator` is absent).
pub const FLAG_ARGUMENTS: u8 = 1 << 6;
/// `JsObject.flags` bit 7: object has non-default property descriptor metadata in `\x01store:pmeta`.
pub const FLAG_HAS_OWN_META: u8 = 1 << 7;
/// Maximum dense backing `Vec<Value>` length (~32 MB). Indices `>= MAX_DENSE_ARRAY_LEN`
/// (up to `u32::MAX - 1`) are stored sparsely as own properties + `array_sparse_lengths`.
pub const MAX_DENSE_ARRAY_LEN: usize = 4_194_304;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjKind {
    Plain = 0,
    Array = 1,
    Closure = 2,
    NativeFn = 3,
    BoundFn = 4,
    Map = 5,
    Set = 6,
    Date = 7,
    RegExp = 8,
    Error = 9,
    Promise = 10,
    Iterator = 11,
    Generator = 12,
    ArrayBuffer = 13,
    TypedArray = 14,
    DataView = 15,
    Proxy = 16,
    WeakMap = 17,
    WeakSet = 18,
    WeakRef = 19,
    ModuleNamespace = 20,
}

/// Cache-line-aligned (64-byte) JS Object.
///
/// Layout (guaranteed by `#[repr(C)]` for direct Cranelift JIT inline loads):
/// - offset  0: `shape: u32`
/// - offset  4: `kind: ObjKind (u8)`, `flags: u8`, `slot_len: u16`
/// - offset  8: `extra: u32` (handle into side table for Array/Closure/Map/etc.)
/// - offset 12: `overflow: u32` (`u32::MAX` when <= 6 properties)
/// - offset 16: `inline_slots: [Value; 6]` (48 bytes)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JsObject {
    pub shape: ShapeId,
    pub kind: ObjKind,
    pub flags: u8,
    pub slot_len: u16,
    pub extra: u32,
    pub overflow: u32,
    pub inline_slots: [Value; INLINE_SLOTS],
}

const _: () = assert!(std::mem::size_of::<JsObject>() == 64);

impl JsObject {
    #[inline]
    pub const fn new(shape: ShapeId, kind: ObjKind, extra: u32) -> Self {
        Self {
            shape,
            kind,
            flags: 0,
            slot_len: 0,
            extra,
            overflow: NO_OVERFLOW,
            inline_slots: [Value::UNDEFINED; INLINE_SLOTS],
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClosureData {
    pub chunk_idx: u32,
    pub upvalues: Vec<u32>,
    /// Home prototype (for class methods `super.m()`) or superclass ctor (for `super(...)`).
    pub home_proto: u32,
}

#[repr(C, u8)]
#[derive(Debug, Clone, Copy)]
pub enum UpvalueState {
    /// Open: points directly to `vm.regs[stack_idx]`.
    Open(usize) = 0,
    /// Closed: owns the captured value after the defining frame returns.
    Closed(Value) = 1,
}

const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);

/// `#[repr(C)]` flat closure metadata header for direct Cranelift JIT closure & upvalue dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ClosureHeader {
    pub chunk_idx: u32,
    pub uv_len: u32,
    pub uv_ptr: *const u32,
}

const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);

pub type NativeFnPtr = fn(&mut crate::vm::Vm, Value, &[Value]) -> Result<Value, Value>;

#[derive(Clone, Copy)]
pub struct NativeFnData {
    pub name: Atom,
    pub func: NativeFnPtr,
}

#[derive(Debug, Clone)]
pub struct BoundFnData {
    pub target: u32,
    pub bound_this: Value,
    pub bound_args: Vec<Value>,
}

/// Insertion-ordered JS `Map` backing store (using NaN-boxed `Value` key bits with `SameValueZero`).
#[derive(Debug, Clone, Default)]
pub struct MapData {
    pub entries: Vec<(Value, Value)>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct SetData {
    pub items: Vec<Value>,
    pub index: FxHashMap<u64, usize>,
    pub live_count: usize,
}

#[derive(Debug, Clone)]
pub struct RegExpData {
    pub pattern: Box<str>,
    pub flags: Box<str>,
    pub last_index: usize,
}

pub const RAW_FRAME_JIT: u8 = 1 << 0;
pub const RAW_FRAME_CONSTRUCT: u8 = 1 << 1;
pub const RAW_FRAME_NATIVE: u8 = 1 << 2;
pub const RAW_FRAME_MODULE: u8 = 1 << 3;
pub const RAW_FRAME_ASYNC: u8 = 1 << 4;

/// Compact scalar-only stack frame captured at error creation time (16 bytes, zero heap roots!).
///
/// Never stores closures or `this` object references so retained `Error` objects can never
/// keep arbitrary JS object graphs alive across GC cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawStackFrame {
    pub chunk_idx: u32,
    pub pc: u32,
    pub native_name: Atom,
    pub flags: u8,
}

#[derive(Debug, Clone, Default)]
pub struct ErrorData {
    pub name: Box<str>,
    pub message: Box<str>,
    pub frames: Vec<RawStackFrame>,
    pub frames_truncated: bool,
    pub omitted_frames: u32,
    pub code: Option<&'static str>,
    pub hint: Option<Box<str>>,
    pub suggestion_replacement: Option<Box<str>>,
    pub explicit_span: Option<kodra_diag::SourceSpan>,
}

impl ErrorData {
    pub fn simple(name: &str, message: String) -> Self {
        Self {
            name: name.into(),
            message: message.into_boxed_str(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromiseState {
    Pending,
    Fulfilled,
    Rejected,
}

#[derive(Debug, Clone)]
pub struct PromiseReaction {
    pub on_fulfilled: Option<Value>,
    pub on_rejected: Option<Value>,
    pub target_promise: u32,
}

#[derive(Debug, Clone)]
pub struct PromiseData {
    pub state: PromiseState,
    pub result: Value,
    pub reactions: Vec<PromiseReaction>,
}

#[derive(Debug, Clone)]
pub enum IterKind {
    Array(u32),
    String(u32),
    Map(u32),
    Set(u32),
    Empty,
}

#[derive(Debug, Clone)]
pub struct IterData {
    pub kind: IterKind,
    pub index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratorState {
    SuspendedStart,
    SuspendedYield,
    Executing,
    Completed,
}

#[derive(Debug, Clone)]
pub struct GeneratorData {
    pub closure_obj: u32,
    pub chunk_idx: u32,
    pub this_val: Value,
    pub pc: usize,
    pub yield_dst: u16,
    pub saved_regs: Vec<Value>,
    pub saved_handlers: Vec<(u16, u16, u16)>,
    pub saved_upvalues: Vec<(usize, u32)>,
    pub args_obj: Option<u32>,
    pub saved_args: Vec<Value>,
    pub yield_star_iter: Option<Value>,
    pub yield_star_next: Option<Value>,
    pub yield_star_async: bool,
    pub yield_star_sync_wrap: bool,
    pub pending_finally_err: Option<Value>,
    pub pending_finally_ret: Option<Value>,
    pub is_async: bool,
    pub state: GeneratorState,
    /// `true` iff no handlers, upvalues, args_obj, saved_args, yield*, or pending finally state exist.
    pub is_simple: bool,
    /// Cached shape & `proto_epoch` verifying unmodified `%GeneratorPrototype%.next` in 3 compares.
    pub cached_clean_shape: ShapeId,
    pub cached_clean_epoch: u64,
}

impl GeneratorData {
    pub fn empty_completed() -> Self {
        Self {
            closure_obj: INVALID_OBJ,
            chunk_idx: 0,
            this_val: Value::UNDEFINED,
            pc: 0,
            yield_dst: 0,
            saved_regs: Vec::new(),
            saved_handlers: Vec::new(),
            saved_upvalues: Vec::new(),
            args_obj: None,
            saved_args: Vec::new(),
            yield_star_iter: None,
            yield_star_next: None,
            yield_star_async: false,
            yield_star_sync_wrap: false,
            pending_finally_err: None,
            pending_finally_ret: None,
            is_async: false,
            state: GeneratorState::Completed,
            is_simple: false,
            cached_clean_shape: u32::MAX,
            cached_clean_epoch: 0,
        }
    }

    pub fn clear_state(&mut self) {
        self.saved_regs.clear();
        self.saved_handlers.clear();
        self.saved_upvalues.clear();
        self.args_obj = None;
        self.saved_args.clear();
        self.yield_star_iter = None;
        self.yield_star_next = None;
        self.yield_star_async = false;
        self.yield_star_sync_wrap = false;
        self.pending_finally_err = None;
        self.pending_finally_ret = None;
        self.state = GeneratorState::Completed;
        self.is_simple = false;
    }
}

#[derive(Debug, Clone)]
pub struct Accessor {
    pub getter: Option<Value>,
    pub setter: Option<Value>,
}

#[derive(Debug, Clone, Default)]
pub struct ArrayBufferData {
    pub data: Vec<u8>,
    pub max_byte_length: Option<usize>,
    pub detached: bool,
    pub shared: bool,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedArrayKind {
    Int8 = 0,
    Uint8 = 1,
    Uint8Clamped = 2,
    Int16 = 3,
    Uint16 = 4,
    Int32 = 5,
    Uint32 = 6,
    Float16 = 7,
    Float32 = 8,
    Float64 = 9,
    BigInt64 = 10,
    BigUint64 = 11,
}

impl TypedArrayKind {
    pub const COUNT: usize = 12;

    #[inline]
    pub const fn element_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 | Self::BigInt64 | Self::BigUint64 => 8,
        }
    }

    #[inline]
    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::BigInt64 | Self::BigUint64)
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float16 => "Float16Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
            Self::BigInt64 => "BigInt64Array",
            Self::BigUint64 => "BigUint64Array",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TypedArrayData {
    pub kind: TypedArrayKind,
    pub buffer_oid: u32,
    pub byte_offset: usize,
    /// `None` means auto-length tracking a resizable `ArrayBuffer` (ECMA-262 §23.2).
    pub byte_length: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct DataViewData {
    pub buffer_oid: u32,
    pub byte_offset: usize,
    pub byte_length: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProxyData {
    pub target: u32,
    pub handler: u32,
    pub revoked: bool,
}

#[derive(Debug, Clone)]
pub struct WeakMapData {
    /// Keyed by raw `Value::bits()` (object or non-registered symbol).
    pub entries: FxHashMap<u64, Value>,
    /// Fast 1-entry inline storage (used alone when `entries.is_empty()`) and MRU cache when non-empty.
    /// `0` means empty/invalid (all valid weak key `Value::bits()` have high tag bits `>= 0xfffc`).
    pub inline_key: u64,
    pub inline_val: Value,
}

impl Default for WeakMapData {
    #[inline]
    fn default() -> Self {
        Self {
            entries: FxHashMap::default(),
            inline_key: 0,
            inline_val: Value::UNDEFINED,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WeakSetData {
    /// Keyed by raw `Value::bits()` (object or non-registered symbol).
    pub items: FxHashSet<u64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WeakRefData {
    /// Raw `Value::bits()` of weakly held object/symbol, cleared to `None` when collected.
    pub target: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct ModuleNamespaceData {
    /// Sorted live export bindings `(export_name, module_env_oid, local_atom)`.
    pub live_bindings: Vec<(Atom, u32, Atom)>,
}

/// `#[repr(C)]` flat array data header for zero-overhead JIT `GetElem` / `SetElem` fast paths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ArrayHeader {
    pub ptr: *mut Value,
    pub len: usize,
}

const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);

/// Data-oriented contiguous arena heap.
///
/// Zero `Rc`, zero `RefCell`, zero per-object `malloc` for objects <= 6 properties.
pub struct Heap {
    pub objects: Vec<JsObject>,
    pub overflow_slots: Vec<Vec<Value>>,
    pub overflow_headers: Vec<ArrayHeader>,
    pub strings: Vec<Box<str>>,
    pub str_intern: FxHashMap<Box<str>, u32>,
    pub arrays: Vec<Vec<Value>>,
    pub array_headers: Vec<ArrayHeader>,
    /// Logical `(length, oid)` overrides for sparse arrays whose length exceeds their dense backing `Vec`.
    pub array_sparse_lengths: FxHashMap<u32, (u32, u32)>,
    pub closures: Vec<ClosureData>,
    pub closure_headers: Vec<ClosureHeader>,
    pub upvalues: Vec<UpvalueState>,
    pub native_fns: Vec<NativeFnData>,
    pub bound_fns: Vec<BoundFnData>,
    pub maps: Vec<MapData>,
    pub sets: Vec<SetData>,
    pub dates: Vec<f64>,
    pub regexps: Vec<RegExpData>,
    pub errors: Vec<ErrorData>,
    pub promises: Vec<PromiseData>,
    pub iters: Vec<IterData>,
    pub generators: Vec<GeneratorData>,
    pub bigints: Vec<BigIntVal>,
    pub array_buffers: Vec<ArrayBufferData>,
    pub typed_arrays: Vec<TypedArrayData>,
    pub data_views: Vec<DataViewData>,
    pub proxies: Vec<ProxyData>,
    pub weak_maps: Vec<WeakMapData>,
    pub weak_sets: Vec<WeakSetData>,
    pub weak_refs: Vec<WeakRefData>,
    pub module_namespaces: Vec<ModuleNamespaceData>,
    pub symbols: Vec<Option<Box<str>>>,
    pub accessors: FxHashMap<(u32, Atom), Accessor>,
    pub shapes: ShapeTable,

    // Built-in prototype object IDs (initialized on VM startup)
    pub object_proto: u32,
    pub array_proto: u32,
    pub function_proto: u32,
    pub string_proto: u32,
    pub number_proto: u32,
    pub map_proto: u32,
    pub set_proto: u32,
    pub date_proto: u32,
    pub regexp_proto: u32,
    pub error_proto: u32,
    pub type_error_proto: u32,
    pub reference_error_proto: u32,
    pub range_error_proto: u32,
    pub syntax_error_proto: u32,
    pub uri_error_proto: u32,
    pub eval_error_proto: u32,
    pub promise_proto: u32,
    pub iterator_proto: u32,
    pub async_iterator_proto: u32,
    pub generator_proto: u32,
    pub generator_fn_proto: u32,
    pub async_generator_proto: u32,
    pub async_generator_fn_proto: u32,
    pub boolean_proto: u32,
    pub symbol_proto: u32,
    pub bigint_proto: u32,
    pub array_buffer_proto: u32,
    pub shared_array_buffer_proto: u32,
    pub typed_array_proto: u32,
    pub typed_array_protos: [u32; TypedArrayKind::COUNT],
    pub data_view_proto: u32,
    pub weak_map_proto: u32,
    pub weak_set_proto: u32,
    pub weak_ref_proto: u32,

    // Cached root shapes for zero-lookup allocation in hot paths
    pub plain_root_shape: ShapeId,
    pub array_root_shape: ShapeId,
    pub fn_root_shape: ShapeId,
    pub map_root_shape: ShapeId,
    pub set_root_shape: ShapeId,
    pub date_root_shape: ShapeId,
    pub regexp_root_shape: ShapeId,
    pub error_root_shape: ShapeId,
    pub type_error_root_shape: ShapeId,
    pub reference_error_root_shape: ShapeId,
    pub range_error_root_shape: ShapeId,
    pub syntax_error_root_shape: ShapeId,
    pub uri_error_root_shape: ShapeId,
    pub eval_error_root_shape: ShapeId,
    pub promise_root_shape: ShapeId,
    pub iterator_root_shape: ShapeId,
    pub generator_root_shape: ShapeId,
    pub generator_fn_root_shape: ShapeId,
    pub async_generator_root_shape: ShapeId,
    pub async_generator_fn_root_shape: ShapeId,
    pub array_buffer_root_shape: ShapeId,
    pub shared_array_buffer_root_shape: ShapeId,
    pub typed_array_root_shapes: [ShapeId; TypedArrayKind::COUNT],
    pub data_view_root_shape: ShapeId,
    pub weak_map_root_shape: ShapeId,
    pub weak_set_root_shape: ShapeId,
    pub weak_ref_root_shape: ShapeId,
    /// Cached `{ value, done }` shape for zero-transition iterator result allocation.
    pub iter_result_shape: ShapeId,
    /// Permanently pinned `0n` and `1n` BigInt IDs (always marked as GC roots).
    pub bigint_zero_id: u32,
    pub bigint_one_id: u32,
    /// `true` iff any `BigIntVal` in `self.bigints` may hold a heap-allocated `InlineLimbs::Heap`.
    /// When `false`, GC sweeps `bigints` purely via the compact mark BitSet without touching `self.bigints`!
    pub has_heap_bigints: bool,

    // GC free lists for O(1) slot reuse across all arena tables
    pub free_objects: Vec<u32>,
    pub free_arrays: Vec<u32>,
    pub free_overflow: Vec<u32>,
    pub free_strings: Vec<u32>,
    pub free_closures: Vec<u32>,
    pub free_upvalues: Vec<u32>,
    pub free_maps: Vec<u32>,
    pub free_sets: Vec<u32>,
    pub free_dates: Vec<u32>,
    pub free_regexps: Vec<u32>,
    pub free_errors: Vec<u32>,
    pub free_promises: Vec<u32>,
    pub free_iters: Vec<u32>,
    pub free_generators: Vec<u32>,
    pub free_bigints: Vec<u32>,
    pub free_array_buffers: Vec<u32>,
    pub free_typed_arrays: Vec<u32>,
    pub free_data_views: Vec<u32>,
    pub free_proxies: Vec<u32>,
    pub free_weak_maps: Vec<u32>,
    pub free_weak_sets: Vec<u32>,
    pub free_weak_refs: Vec<u32>,
    pub free_module_namespaces: Vec<u32>,
    pub free_bound_fns: Vec<u32>,
    pub free_native_fns: Vec<u32>,

    // GC allocation & collection telemetry
    pub alloc_since_gc: usize,
    pub total_gc_runs: usize,
    pub total_freed_objects: usize,
    pub total_freed_strings: usize,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub fn new() -> Self {
        let mut heap = Self {
            objects: Vec::with_capacity(4096),
            overflow_slots: Vec::with_capacity(256),
            overflow_headers: Vec::with_capacity(256),
            strings: Vec::with_capacity(2048),
            str_intern: FxHashMap::with_capacity_and_hasher(2048, Default::default()),
            arrays: Vec::with_capacity(1024),
            array_headers: Vec::with_capacity(1024),
            array_sparse_lengths: FxHashMap::default(),
            closures: Vec::with_capacity(256),
            closure_headers: Vec::with_capacity(256),
            upvalues: Vec::with_capacity(256),
            native_fns: Vec::with_capacity(256),
            bound_fns: Vec::with_capacity(32),
            maps: Vec::with_capacity(64),
            sets: Vec::with_capacity(64),
            dates: Vec::with_capacity(64),
            regexps: Vec::with_capacity(64),
            errors: Vec::with_capacity(32),
            promises: Vec::with_capacity(64),
            iters: Vec::with_capacity(64),
            generators: Vec::with_capacity(32),
            bigints: Vec::with_capacity(64),
            array_buffers: Vec::with_capacity(32),
            typed_arrays: Vec::with_capacity(32),
            data_views: Vec::with_capacity(16),
            proxies: Vec::with_capacity(32),
            weak_maps: Vec::with_capacity(16),
            weak_sets: Vec::with_capacity(16),
            weak_refs: Vec::with_capacity(16),
            module_namespaces: Vec::with_capacity(16),
            symbols: Vec::with_capacity(32),
            accessors: FxHashMap::default(),
            shapes: ShapeTable::new(),
            object_proto: INVALID_OBJ,
            array_proto: INVALID_OBJ,
            function_proto: INVALID_OBJ,
            string_proto: INVALID_OBJ,
            number_proto: INVALID_OBJ,
            map_proto: INVALID_OBJ,
            set_proto: INVALID_OBJ,
            date_proto: INVALID_OBJ,
            regexp_proto: INVALID_OBJ,
            error_proto: INVALID_OBJ,
            type_error_proto: INVALID_OBJ,
            reference_error_proto: INVALID_OBJ,
            range_error_proto: INVALID_OBJ,
            syntax_error_proto: INVALID_OBJ,
            uri_error_proto: INVALID_OBJ,
            eval_error_proto: INVALID_OBJ,
            promise_proto: INVALID_OBJ,
            iterator_proto: INVALID_OBJ,
            async_iterator_proto: INVALID_OBJ,
            generator_proto: INVALID_OBJ,
            generator_fn_proto: INVALID_OBJ,
            async_generator_proto: INVALID_OBJ,
            async_generator_fn_proto: INVALID_OBJ,
            boolean_proto: INVALID_OBJ,
            symbol_proto: INVALID_OBJ,
            bigint_proto: INVALID_OBJ,
            array_buffer_proto: INVALID_OBJ,
            shared_array_buffer_proto: INVALID_OBJ,
            typed_array_proto: INVALID_OBJ,
            typed_array_protos: [INVALID_OBJ; TypedArrayKind::COUNT],
            data_view_proto: INVALID_OBJ,
            weak_map_proto: INVALID_OBJ,
            weak_set_proto: INVALID_OBJ,
            weak_ref_proto: INVALID_OBJ,
            plain_root_shape: 0,
            array_root_shape: 0,
            fn_root_shape: 0,
            map_root_shape: 0,
            set_root_shape: 0,
            date_root_shape: 0,
            regexp_root_shape: 0,
            error_root_shape: 0,
            type_error_root_shape: 0,
            reference_error_root_shape: 0,
            range_error_root_shape: 0,
            syntax_error_root_shape: 0,
            uri_error_root_shape: 0,
            eval_error_root_shape: 0,
            promise_root_shape: 0,
            iterator_root_shape: 0,
            generator_root_shape: 0,
            generator_fn_root_shape: 0,
            async_generator_root_shape: 0,
            async_generator_fn_root_shape: 0,
            array_buffer_root_shape: 0,
            shared_array_buffer_root_shape: 0,
            typed_array_root_shapes: [0; TypedArrayKind::COUNT],
            data_view_root_shape: 0,
            weak_map_root_shape: 0,
            weak_set_root_shape: 0,
            weak_ref_root_shape: 0,
            iter_result_shape: 0,
            bigint_zero_id: 0,
            bigint_one_id: 1,
            has_heap_bigints: false,
            free_objects: Vec::new(),
            free_arrays: Vec::new(),
            free_overflow: Vec::new(),
            free_strings: Vec::new(),
            free_closures: Vec::new(),
            free_upvalues: Vec::new(),
            free_maps: Vec::new(),
            free_sets: Vec::new(),
            free_dates: Vec::new(),
            free_regexps: Vec::new(),
            free_errors: Vec::new(),
            free_promises: Vec::new(),
            free_iters: Vec::new(),
            free_generators: Vec::new(),
            free_bigints: Vec::new(),
            free_array_buffers: Vec::new(),
            free_typed_arrays: Vec::new(),
            free_data_views: Vec::new(),
            free_proxies: Vec::new(),
            free_weak_maps: Vec::new(),
            free_weak_sets: Vec::new(),
            free_weak_refs: Vec::new(),
            free_module_namespaces: Vec::new(),
            free_bound_fns: Vec::new(),
            free_native_fns: Vec::new(),
            alloc_since_gc: 0,
            total_gc_runs: 0,
            total_freed_objects: 0,
            total_freed_strings: 0,
        };
        // String 0 is always empty string ""
        heap.alloc_str("");
        // BigInt 0 is always `0n` and BigInt 1 is always `1n` (pinned GC roots)
        heap.bigint_zero_id = heap.alloc_bigint(BigIntVal::zero());
        heap.bigint_one_id = heap.alloc_bigint(BigIntVal::from_u64(1));
        heap.alloc_since_gc = 0;
        heap
    }

    #[inline(always)]
    fn alloc_string_slot(&mut self, boxed: Box<str>) -> u32 {
        self.alloc_since_gc += 1;
        if let Some(id) = self.free_strings.pop() {
            self.strings[id as usize] = boxed;
            id
        } else {
            let id = self.strings.len() as u32;
            self.strings.push(boxed);
            id
        }
    }

    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> u32 {
        if s.len() <= 32 {
            if let Some(&id) = self.str_intern.get(s) {
                return id;
            }
            let boxed: Box<str> = s.into();
            let id = self.alloc_string_slot(boxed.clone());
            self.str_intern.insert(boxed, id);
            return id;
        }
        self.alloc_string_slot(s.into())
    }

    #[inline]
    pub fn alloc_string(&mut self, s: String) -> u32 {
        if s.len() <= 32 {
            if let Some(&id) = self.str_intern.get(s.as_str()) {
                return id;
            }
            let boxed: Box<str> = s.into_boxed_str();
            let id = self.alloc_string_slot(boxed.clone());
            self.str_intern.insert(boxed, id);
            return id;
        }
        self.alloc_string_slot(s.into_boxed_str())
    }

    #[inline]
    pub fn str_ref(&self, id: u32) -> &str {
        &self.strings[id as usize]
    }

    #[inline]
    pub fn alloc_obj(&mut self, shape: ShapeId, kind: ObjKind, extra: u32) -> u32 {
        self.alloc_since_gc += 1;
        let obj = JsObject::new(shape, kind, extra);
        if let Some(id) = self.free_objects.pop() {
            self.objects[id as usize] = obj;
            id
        } else {
            let id = self.objects.len() as u32;
            self.objects.push(obj);
            id
        }
    }

    #[inline]
    pub fn alloc_plain_obj(&mut self) -> u32 {
        self.alloc_obj(self.plain_root_shape, ObjKind::Plain, NO_EXTRA)
    }

    #[inline]
    pub fn alloc_overflow(&mut self, mut ov: Vec<Value>) -> u32 {
        let hdr = ArrayHeader {
            ptr: ov.as_mut_ptr(),
            len: ov.len(),
        };
        if let Some(ov_id) = self.free_overflow.pop() {
            let idx = ov_id as usize;
            self.overflow_slots[idx] = ov;
            self.overflow_headers[idx] = hdr;
            ov_id
        } else {
            let ov_id = self.overflow_slots.len() as u32;
            self.overflow_slots.push(ov);
            self.overflow_headers.push(hdr);
            ov_id
        }
    }

    /// Allocate a plain object directly in a cached final `ShapeId` with its initial slot values!
    #[inline(always)]
    pub fn alloc_literal_obj(&mut self, shape: ShapeId, vals: &[Value]) -> u32 {
        self.alloc_since_gc += 1;
        let len = vals.len();
        let overflow = if len > INLINE_SLOTS {
            self.alloc_overflow(vals[INLINE_SLOTS..].to_vec())
        } else {
            NO_OVERFLOW
        };
        let inline_n = len.min(INLINE_SLOTS);
        if let Some(id) = self.free_objects.pop() {
            let obj = &mut self.objects[id as usize];
            obj.shape = shape;
            obj.kind = ObjKind::Plain;
            obj.flags = 0;
            obj.slot_len = len as u16;
            obj.extra = NO_EXTRA;
            obj.overflow = overflow;
            obj.inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
            if inline_n < INLINE_SLOTS {
                obj.inline_slots[inline_n..].fill(Value::UNDEFINED);
            }
            id
        } else {
            let mut inline_slots = [Value::UNDEFINED; INLINE_SLOTS];
            inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
            let id = self.objects.len() as u32;
            self.objects.push(JsObject {
                shape,
                kind: ObjKind::Plain,
                flags: 0,
                slot_len: len as u16,
                extra: NO_EXTRA,
                overflow,
                inline_slots,
            });
            id
        }
    }

    #[inline]
    pub fn sync_overflow_header(&mut self, ov_id: usize) {
        let ov = &mut self.overflow_slots[ov_id];
        self.overflow_headers[ov_id] = ArrayHeader {
            ptr: ov.as_mut_ptr(),
            len: ov.len(),
        };
    }

    #[inline]
    pub fn mark_as_proto(&mut self, obj_id: u32) {
        if obj_id != INVALID_OBJ && (obj_id as usize) < self.objects.len() {
            self.objects[obj_id as usize].flags |= FLAG_IS_PROTO;
        }
    }

    #[inline]
    pub fn is_proto(&self, obj_id: u32) -> bool {
        (obj_id as usize) < self.objects.len()
            && (self.objects[obj_id as usize].flags & FLAG_IS_PROTO) != 0
    }

    #[inline]
    pub fn alloc_array(&mut self, mut elems: Vec<Value>) -> u32 {
        let hdr = ArrayHeader {
            ptr: elems.as_mut_ptr(),
            len: elems.len(),
        };
        let arr_id = if let Some(id) = self.free_arrays.pop() {
            let idx = id as usize;
            self.arrays[idx] = elems;
            self.array_headers[idx] = hdr;
            if !self.array_sparse_lengths.is_empty() {
                self.array_sparse_lengths.remove(&id);
            }
            id
        } else {
            let id = self.arrays.len() as u32;
            self.arrays.push(elems);
            self.array_headers.push(hdr);
            id
        };
        self.alloc_obj(self.array_root_shape, ObjKind::Array, arr_id)
    }

    #[inline]
    pub fn array_len_u32(&self, arr_id: usize) -> u32 {
        let dense = self.arrays[arr_id].len() as u32;
        if !self.array_sparse_lengths.is_empty() {
            if let Some(&(sparse_len, _)) = self.array_sparse_lengths.get(&(arr_id as u32)) {
                return sparse_len.max(dense);
            }
        }
        dense
    }

    #[inline]
    pub fn array_len_value(&self, arr_id: usize) -> Value {
        let len = self.array_len_u32(arr_id);
        if len <= i32::MAX as u32 {
            Value::from_int(len as i32)
        } else {
            Value::from_f64(len as f64)
        }
    }

    #[inline]
    pub fn sync_array_header(&mut self, arr_id: usize) {
        let arr = &mut self.arrays[arr_id];
        self.array_headers[arr_id] = ArrayHeader {
            ptr: arr.as_mut_ptr(),
            len: arr.len(),
        };
    }

    pub fn sync_all_array_headers(&mut self) {
        for (i, arr) in self.arrays.iter_mut().enumerate() {
            self.array_headers[i] = ArrayHeader {
                ptr: arr.as_mut_ptr(),
                len: arr.len(),
            };
        }
    }

    #[inline]
    pub fn alloc_closure(&mut self, chunk_idx: u32, upvalues: Vec<u32>) -> u32 {
        let hdr = ClosureHeader {
            chunk_idx,
            uv_len: upvalues.len() as u32,
            uv_ptr: upvalues.as_ptr(),
        };
        let data = ClosureData {
            chunk_idx,
            upvalues,
            home_proto: INVALID_OBJ,
        };
        let cid = if let Some(id) = self.free_closures.pop() {
            let idx = id as usize;
            self.closures[idx] = data;
            self.closure_headers[idx] = hdr;
            id
        } else {
            let id = self.closures.len() as u32;
            self.closures.push(data);
            self.closure_headers.push(hdr);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::Closure, cid)
    }

    #[inline]
    pub fn alloc_upvalue(&mut self, state: UpvalueState) -> u32 {
        if let Some(id) = self.free_upvalues.pop() {
            self.upvalues[id as usize] = state;
            id
        } else {
            let id = self.upvalues.len() as u32;
            self.upvalues.push(state);
            id
        }
    }

    #[inline]
    pub fn alloc_native_fn(&mut self, name: Atom, func: NativeFnPtr) -> u32 {
        let data = NativeFnData { name, func };
        let nid = if let Some(id) = self.free_native_fns.pop() {
            self.native_fns[id as usize] = data;
            id
        } else {
            let id = self.native_fns.len() as u32;
            self.native_fns.push(data);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::NativeFn, nid)
    }

    #[inline]
    pub fn alloc_bound_fn(&mut self, data: BoundFnData) -> u32 {
        let bid = if let Some(id) = self.free_bound_fns.pop() {
            self.bound_fns[id as usize] = data;
            id
        } else {
            let id = self.bound_fns.len() as u32;
            self.bound_fns.push(data);
            id
        };
        self.alloc_obj(self.fn_root_shape, ObjKind::BoundFn, bid)
    }

    #[inline]
    pub fn alloc_map(&mut self, data: MapData) -> u32 {
        let mid = if let Some(id) = self.free_maps.pop() {
            self.maps[id as usize] = data;
            id
        } else {
            let id = self.maps.len() as u32;
            self.maps.push(data);
            id
        };
        self.alloc_obj(self.map_root_shape, ObjKind::Map, mid)
    }

    #[inline]
    pub fn alloc_set(&mut self, data: SetData) -> u32 {
        let sid = if let Some(id) = self.free_sets.pop() {
            self.sets[id as usize] = data;
            id
        } else {
            let id = self.sets.len() as u32;
            self.sets.push(data);
            id
        };
        self.alloc_obj(self.set_root_shape, ObjKind::Set, sid)
    }

    #[inline]
    pub fn alloc_date(&mut self, ms: f64) -> u32 {
        let did = if let Some(id) = self.free_dates.pop() {
            self.dates[id as usize] = ms;
            id
        } else {
            let id = self.dates.len() as u32;
            self.dates.push(ms);
            id
        };
        self.alloc_obj(self.date_root_shape, ObjKind::Date, did)
    }

    #[inline]
    pub fn alloc_regexp(&mut self, pattern: Box<str>, flags: Box<str>) -> u32 {
        let data = RegExpData {
            pattern,
            flags,
            last_index: 0,
        };
        let rid = if let Some(id) = self.free_regexps.pop() {
            self.regexps[id as usize] = data;
            id
        } else {
            let id = self.regexps.len() as u32;
            self.regexps.push(data);
            id
        };
        self.alloc_obj(self.regexp_root_shape, ObjKind::RegExp, rid)
    }

    #[inline]
    pub fn alloc_promise_data(&mut self, data: PromiseData) -> (u32, u32) {
        let pid = if let Some(id) = self.free_promises.pop() {
            self.promises[id as usize] = data;
            id
        } else {
            let id = self.promises.len() as u32;
            self.promises.push(data);
            id
        };
        let oid = self.alloc_obj(self.promise_root_shape, ObjKind::Promise, pid);
        (oid, pid)
    }

    #[inline]
    pub fn alloc_iter(&mut self, kind: IterKind) -> u32 {
        let data = IterData { kind, index: 0 };
        let iid = if let Some(id) = self.free_iters.pop() {
            self.iters[id as usize] = data;
            id
        } else {
            let id = self.iters.len() as u32;
            self.iters.push(data);
            id
        };
        let shape = if self.iterator_proto != INVALID_OBJ && self.iterator_root_shape != 0 {
            self.iterator_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::Iterator, iid)
    }

    #[inline]
    pub fn alloc_generator(&mut self, proto: u32, data: GeneratorData) -> u32 {
        let gid = if let Some(id) = self.free_generators.pop() {
            self.generators[id as usize] = data;
            id
        } else {
            let id = self.generators.len() as u32;
            self.generators.push(data);
            id
        };
        let shape = if proto == self.generator_proto && self.generator_root_shape != 0 {
            self.generator_root_shape
        } else if proto == self.async_generator_proto && self.async_generator_root_shape != 0 {
            self.async_generator_root_shape
        } else if proto != INVALID_OBJ {
            self.mark_as_proto(proto);
            self.shapes.root_for_proto(proto)
        } else if self.generator_root_shape != 0 {
            self.generator_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::Generator, gid)
    }

    #[inline]
    pub fn alloc_bigint(&mut self, bi: BigIntVal) -> u32 {
        self.alloc_since_gc += 1;
        if bi.is_heap_allocated() {
            self.has_heap_bigints = true;
        }
        if let Some(id) = self.free_bigints.pop() {
            self.bigints[id as usize] = bi;
            id
        } else {
            let id = self.bigints.len() as u32;
            self.bigints.push(bi);
            id
        }
    }

    /// Reserve a `BigIntVal` slot in-place (avoids 72-byte stack-to-heap copy on recycled slots!).
    #[inline(always)]
    pub fn alloc_bigint_slot(&mut self) -> (u32, &mut BigIntVal) {
        self.alloc_since_gc += 1;
        if let Some(id) = self.free_bigints.pop() {
            (id, &mut self.bigints[id as usize])
        } else {
            let id = self.bigints.len() as u32;
            self.bigints.push(BigIntVal::zero());
            (id, &mut self.bigints[id as usize])
        }
    }

    #[inline]
    pub fn alloc_array_buffer(&mut self, data: ArrayBufferData) -> u32 {
        let shared = data.shared;
        let id = if let Some(fid) = self.free_array_buffers.pop() {
            self.array_buffers[fid as usize] = data;
            fid
        } else {
            let nid = self.array_buffers.len() as u32;
            self.array_buffers.push(data);
            nid
        };
        let shape = if shared && self.shared_array_buffer_proto != INVALID_OBJ {
            self.shared_array_buffer_root_shape
        } else if self.array_buffer_proto != INVALID_OBJ {
            self.array_buffer_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::ArrayBuffer, id)
    }

    #[inline]
    pub fn alloc_typed_array(&mut self, data: TypedArrayData) -> u32 {
        let kidx = data.kind as usize;
        let id = if let Some(fid) = self.free_typed_arrays.pop() {
            self.typed_arrays[fid as usize] = data;
            fid
        } else {
            let nid = self.typed_arrays.len() as u32;
            self.typed_arrays.push(data);
            nid
        };
        let shape = if self.typed_array_protos[kidx] != INVALID_OBJ {
            self.typed_array_root_shapes[kidx]
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::TypedArray, id)
    }

    #[inline]
    pub fn alloc_data_view(&mut self, data: DataViewData) -> u32 {
        let id = if let Some(fid) = self.free_data_views.pop() {
            self.data_views[fid as usize] = data;
            fid
        } else {
            let nid = self.data_views.len() as u32;
            self.data_views.push(data);
            nid
        };
        let shape = if self.data_view_proto != INVALID_OBJ {
            self.data_view_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::DataView, id)
    }

    #[inline]
    pub fn alloc_proxy(&mut self, target: u32, handler: u32) -> u32 {
        let data = ProxyData {
            target,
            handler,
            revoked: false,
        };
        let id = if let Some(fid) = self.free_proxies.pop() {
            self.proxies[fid as usize] = data;
            fid
        } else {
            let nid = self.proxies.len() as u32;
            self.proxies.push(data);
            nid
        };
        let null_shape = self.shapes.root_for_proto(INVALID_OBJ);
        self.alloc_obj(null_shape, ObjKind::Proxy, id)
    }

    #[inline]
    pub fn alloc_weak_map(&mut self) -> u32 {
        let id = if let Some(fid) = self.free_weak_maps.pop() {
            self.weak_maps[fid as usize] = WeakMapData::default();
            fid
        } else {
            let nid = self.weak_maps.len() as u32;
            self.weak_maps.push(WeakMapData::default());
            nid
        };
        let shape = if self.weak_map_proto != INVALID_OBJ {
            self.weak_map_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakMap, id)
    }

    #[inline]
    pub fn alloc_weak_set(&mut self) -> u32 {
        let id = if let Some(fid) = self.free_weak_sets.pop() {
            self.weak_sets[fid as usize] = WeakSetData::default();
            fid
        } else {
            let nid = self.weak_sets.len() as u32;
            self.weak_sets.push(WeakSetData::default());
            nid
        };
        let shape = if self.weak_set_proto != INVALID_OBJ {
            self.weak_set_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakSet, id)
    }

    #[inline]
    pub fn alloc_weak_ref(&mut self, target_bits: u64) -> u32 {
        let data = WeakRefData {
            target: Some(target_bits),
        };
        let id = if let Some(fid) = self.free_weak_refs.pop() {
            self.weak_refs[fid as usize] = data;
            fid
        } else {
            let nid = self.weak_refs.len() as u32;
            self.weak_refs.push(data);
            nid
        };
        let shape = if self.weak_ref_proto != INVALID_OBJ {
            self.weak_ref_root_shape
        } else {
            self.plain_root_shape
        };
        self.alloc_obj(shape, ObjKind::WeakRef, id)
    }

    #[inline]
    pub fn alloc_module_namespace(&mut self, data: ModuleNamespaceData) -> u32 {
        let id = if let Some(fid) = self.free_module_namespaces.pop() {
            self.module_namespaces[fid as usize] = data;
            fid
        } else {
            let nid = self.module_namespaces.len() as u32;
            self.module_namespaces.push(data);
            nid
        };
        let null_shape = self.shapes.root_for_proto(INVALID_OBJ);
        self.alloc_obj(null_shape, ObjKind::ModuleNamespace, id)
    }

    #[inline]
    pub fn alloc_error(&mut self, name: &str, message: String) -> u32 {
        let data = ErrorData::simple(name, message);
        self.alloc_error_with_data(data, true)
    }

    #[inline]
    pub fn alloc_error_with_data(&mut self, data: ErrorData, define_own_name_msg: bool) -> u32 {
        let name_copy: Box<str> = data.name.clone();
        let msg_copy: Box<str> = data.message.clone();
        let shape = match &*name_copy {
            "TypeError" if self.type_error_proto != INVALID_OBJ => self.type_error_root_shape,
            "ReferenceError" if self.reference_error_proto != INVALID_OBJ => {
                self.reference_error_root_shape
            }
            "RangeError" if self.range_error_proto != INVALID_OBJ => self.range_error_root_shape,
            "SyntaxError" if self.syntax_error_proto != INVALID_OBJ => self.syntax_error_root_shape,
            "URIError" if self.uri_error_proto != INVALID_OBJ => self.uri_error_root_shape,
            "EvalError" if self.eval_error_proto != INVALID_OBJ => self.eval_error_root_shape,
            _ => self.error_root_shape,
        };
        let eid = if let Some(id) = self.free_errors.pop() {
            self.errors[id as usize] = data;
            id
        } else {
            let id = self.errors.len() as u32;
            self.errors.push(data);
            id
        };
        let obj = self.alloc_obj(shape, ObjKind::Error, eid);
        if define_own_name_msg {
            let name_val = Value::from_str_id(self.alloc_str(&name_copy));
            let msg_val = Value::from_str_id(self.alloc_str(&msg_copy));
            self.set_own_prop(obj, kodra_ast::atoms::NAME, name_val);
            self.set_own_prop(obj, kodra_ast::atoms::MESSAGE, msg_val);
        }
        obj
    }

    #[inline]
    pub fn get_slot(&self, obj_id: u32, slot: u16) -> Value {
        let obj = &self.objects[obj_id as usize];
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            obj.inline_slots[idx]
        } else {
            self.overflow_slots[obj.overflow as usize][idx - INLINE_SLOTS]
        }
    }

    #[inline]
    pub fn set_slot(&mut self, obj_id: u32, slot: u16, val: Value) {
        let idx = slot as usize;
        if idx < INLINE_SLOTS {
            let obj = &mut self.objects[obj_id as usize];
            obj.inline_slots[idx] = val;
            if slot + 1 > obj.slot_len {
                obj.slot_len = slot + 1;
            }
        } else {
            let ov_idx = idx - INLINE_SLOTS;
            let mut ov_id = self.objects[obj_id as usize].overflow;
            if ov_id == NO_OVERFLOW {
                ov_id = self.alloc_overflow(Vec::with_capacity(8));
                self.objects[obj_id as usize].overflow = ov_id;
            }
            let ov = &mut self.overflow_slots[ov_id as usize];
            if ov_idx >= ov.len() {
                ov.resize(ov_idx + 1, Value::UNDEFINED);
                self.overflow_headers[ov_id as usize] = ArrayHeader {
                    ptr: ov.as_mut_ptr(),
                    len: ov.len(),
                };
            }
            ov[ov_idx] = val;
            if slot + 1 > self.objects[obj_id as usize].slot_len {
                self.objects[obj_id as usize].slot_len = slot + 1;
            }
        }
    }

    #[inline]
    pub fn get_own_prop(&self, obj_id: u32, key: Atom) -> Option<Value> {
        let shape = self.objects[obj_id as usize].shape;
        let slot = self.shapes.get(shape).lookup(key)?;
        Some(self.get_slot(obj_id, slot))
    }

    /// Set own property, transitioning shape if new, returning `(old_shape, new_shape, slot)`.
    #[inline]
    pub fn set_own_prop(&mut self, obj_id: u32, key: Atom, val: Value) -> (ShapeId, ShapeId, u16) {
        let old_shape = self.objects[obj_id as usize].shape;
        if let Some(slot) = self.shapes.get(old_shape).lookup(key) {
            self.set_slot(obj_id, slot, val);
            return (old_shape, old_shape, slot);
        }
        let (new_shape, slot) = self.shapes.transition_add(old_shape, key);
        self.objects[obj_id as usize].shape = new_shape;
        self.set_slot(obj_id, slot, val);
        (old_shape, new_shape, slot)
    }

    pub fn delete_own_prop(&mut self, obj_id: u32, key: Atom) -> bool {
        let old_shape = self.objects[obj_id as usize].shape;
        if (self.objects[obj_id as usize].flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
            return self.shapes.get(old_shape).lookup(key).is_none();
        }
        let (new_shape, removed) = self.shapes.without_key(old_shape, key);
        let Some(rem_slot) = removed else {
            return true;
        };
        let old_len = self.objects[obj_id as usize].slot_len as usize;
        let mut vals = Vec::with_capacity(old_len.saturating_sub(1));
        for s in 0..old_len {
            if s != rem_slot as usize {
                vals.push(self.get_slot(obj_id, s as u16));
            }
        }
        self.objects[obj_id as usize].shape = new_shape;
        self.objects[obj_id as usize].slot_len = vals.len() as u16;
        let inline_n = vals.len().min(INLINE_SLOTS);
        self.objects[obj_id as usize].inline_slots[..inline_n].copy_from_slice(&vals[..inline_n]);
        if inline_n < INLINE_SLOTS {
            self.objects[obj_id as usize].inline_slots[inline_n..INLINE_SLOTS]
                .fill(Value::UNDEFINED);
        }
        if vals.len() > INLINE_SLOTS {
            let ov_id = self.objects[obj_id as usize].overflow;
            if ov_id != NO_OVERFLOW {
                self.overflow_slots[ov_id as usize] = vals[INLINE_SLOTS..].to_vec();
                self.sync_overflow_header(ov_id as usize);
            } else {
                let id = self.alloc_overflow(vals[INLINE_SLOTS..].to_vec());
                self.objects[obj_id as usize].overflow = id;
            }
        } else {
            self.objects[obj_id as usize].overflow = NO_OVERFLOW;
        }
        true
    }

    /// Lookup property walking the prototype chain. Returns `(value, owner_obj_id, slot_if_found)`.
    #[inline]
    pub fn get_prop_chain(&self, obj_id: u32, key: Atom) -> Option<(Value, u32, u16)> {
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            let shape_id = self.objects[cur as usize].shape;
            let shape = self.shapes.get(shape_id);
            if let Some(slot) = shape.lookup(key) {
                return Some((self.get_slot(cur, slot), cur, slot));
            }
            cur = shape.proto;
            depth += 1;
        }
        None
    }

    #[inline]
    pub fn set_proto(&mut self, obj_id: u32, new_proto: u32) {
        self.mark_as_proto(new_proto);
        let old_shape = self.objects[obj_id as usize].shape;
        let new_shape = self.shapes.with_proto(old_shape, new_proto);
        self.objects[obj_id as usize].shape = new_shape;
    }

    #[inline]
    pub fn get_proto(&self, obj_id: u32) -> u32 {
        let shape = self.objects[obj_id as usize].shape;
        self.shapes.get(shape).proto
    }
}

/// Canonical key for Map/Set (`SameValueZero`: `-0` == `+0`, `NaN` == `NaN`, string equality by content).
#[inline]
pub fn map_key_hash(heap: &Heap, v: Value) -> u64 {
    if v.is_int() {
        let i = v.as_int_unchecked();
        return if i == 0 { 0u64 } else { Value::from_int(i).bits() };
    }
    if let Some(f) = v.as_f64() {
        if f == 0.0 {
            return 0u64;
        }
        if f.is_nan() {
            return Value::NAN.bits();
        }
        let i = f as i32;
        if (i as f64) == f {
            return Value::from_int(i).bits();
        }
        return f.to_bits();
    }
    if let Some(sid) = v.as_str_id() {
        let s = heap.str_ref(sid);
        // All live strings with `len <= 32` are canonically interned in `Heap::str_intern`,
        // so `v.bits()` (`TAG_STR | sid`) is globally unique with zero hashing or string deref!
        if s.len() <= 32 {
            return v.bits();
        }
        // Hash non-interned strings (>32 bytes) into the reserved `0xFFF8_...` tag space
        // (strictly disjoint from all finite/Inf `f64`, canonical `NaN`, and `TAG_INT..=TAG_BIGINT`).
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        0x517cc1b727220a95u64.hash(&mut h);
        s.hash(&mut h);
        return (h.finish() & 0x0000_FFFF_FFFF_FFFF) | 0xFFF8_0000_0000_0001;
    }
    if let Some(bid) = v.as_bigint_id() {
        return crate::bigint::bigint_hash_key(heap, bid);
    }
    v.bits()
}

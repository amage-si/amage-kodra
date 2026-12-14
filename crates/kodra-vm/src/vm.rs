use crate::builtins;
use crate::gc::INITIAL_GC_THRESHOLD;
use crate::heap::{
    map_key_hash, ArrayHeader, Heap, IterKind, JsObject, NativeFnPtr, ObjKind, PromiseData,
    PromiseState, UpvalueState, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_NON_EXTENSIBLE, FLAG_SEALED,
    MAX_DENSE_ARRAY_LEN, NO_EXTRA,
};
use crate::shape::INVALID_OBJ;
use crate::value::{format_js_number, Value, JIT_EXCEPTION_BITS};
use kodra_ast::{atoms, Atom, Interner};
use kodra_bytecode::{CompiledProgram, Constant, Instr, Op, PicEntry, PropIc, PIC_MAX};
use std::collections::VecDeque;
use std::time::Instant;

/// Signature of a Cranelift JIT-compiled JS function.
///
/// Arguments: `(vm_ptr, this_bits, args_ptr, argc) -> result_bits` (or `JIT_EXCEPTION_BITS`).
pub type JitFn = extern "C" fn(*mut Vm, u64, *const u64, u32) -> u64;

/// Pluggable JIT compiler backend (implemented by `kodra-jit`).
pub trait JitBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn>;
}

#[derive(Debug, Clone)]
pub struct RuntimeError {
    pub message: String,
    pub thrown: Value,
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
    pub pending_finally_err: Option<Value>,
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
    pub(crate) active_frames: Vec<(u32, Value)>,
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
}

const MAX_CALL_DEPTH: usize = 4096;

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

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Vm {
    pub fn new() -> Self {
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
            heap: Heap::new(),
            interner: Interner::new(),
            program: CompiledProgram { chunks: Vec::new() },
            global_slots: vec![Value::EMPTY; 256],
            global_obj: INVALID_OBJ,
            regs: vec![Value::UNDEFINED; 16384],
            reg_top: 0,
            open_upvalues: Vec::with_capacity(64),
            handlers: Vec::with_capacity(32),
            pending_finally_err: None,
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
        };
        builtins::install_builtins(&mut vm);
        vm.hydrate_builtin_protos();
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
            vm.heap.boolean_proto,
            vm.heap.symbol_proto,
        ] {
            if p != INVALID_OBJ {
                vm.heap.mark_as_proto(p);
            }
        }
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
            self.orig_array_iter = self.heap.get_own_prop(self.heap.array_proto, sa);
            self.orig_string_iter = self.heap.get_own_prop(self.heap.string_proto, sa);
            self.orig_map_iter = self.heap.get_own_prop(self.heap.map_proto, sa);
            self.orig_set_iter = self.heap.get_own_prop(self.heap.set_proto, sa);
            if self.heap.iterator_proto != INVALID_OBJ {
                self.orig_iter_proto_iter = self.heap.get_own_prop(self.heap.iterator_proto, sa);
            }
        }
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
    pub fn get_global(&self, atom: Atom) -> Option<Value> {
        let v = self.global_slots.get(atom.0 as usize).copied().unwrap_or(Value::EMPTY);
        if v != Value::EMPTY { Some(v) } else { None }
    }

    #[inline(always)]
    pub fn sync_jit_ptrs(&mut self) {
        self.objects_ptr = self.heap.objects.as_ptr();
        self.objects_len = self.heap.objects.len();
        self.array_headers_ptr = self.heap.array_headers.as_ptr();
        self.global_slots_ptr = self.global_slots.as_ptr();
        self.global_slots_len = self.global_slots.len();
        self.overflow_headers_ptr = self.heap.overflow_headers.as_ptr();
        self.jit_entries_ptr = self.jit_entries.as_ptr();
        self.jit_entries_len = self.jit_entries.len();
    }

    #[inline(always)]
    pub fn note_proto_mutation(&mut self, oid: u32) {
        if self.heap.is_proto(oid) {
            self.proto_epoch = self.proto_epoch.wrapping_add(1);
        }
    }

    #[inline]
    pub fn next_random(&mut self) -> f64 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Parse, compile, and execute a JavaScript source string.
    pub fn eval(&mut self, src: &str) -> Result<Value, RuntimeError> {
        let ast = match kodra_parser::parse(src, &mut self.interner) {
            Ok(ast) => ast,
            Err(e) => {
                let msg = e.to_string();
                let thrown = self.throw_syntax_error(msg.clone());
                return Err(RuntimeError { message: msg, thrown });
            }
        };
        let compiled = match kodra_bytecode::compile(&ast, &mut self.interner) {
            Ok(c) => c,
            Err(e) => {
                let msg = e.to_string();
                let thrown = self.throw_syntax_error(msg.clone());
                return Err(RuntimeError { message: msg, thrown });
            }
        };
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
        self.jit_entries.resize(self.program.chunks.len(), None);
        self.jit_attempted.resize(self.program.chunks.len(), false);

        let _ = added;
        let script_closure = self.heap.alloc_closure(base_chunk as u32, Vec::new());
        let this_val = Value::from_obj_id(self.global_obj);
        let res = self.call_closure(script_closure, this_val, &[]);
        // Root script result (or thrown exception) while draining microtasks, which may trigger GC
        let res_val = match res {
            Ok(v) | Err(v) => v,
        };
        self.temp_roots.push(res_val);
        self.drain_microtasks();
        self.temp_roots.pop();
        res.map_err(|thrown| {
            let msg = self.format_exception(thrown);
            RuntimeError { message: msg, thrown }
        })
    }

    pub fn format_exception(&mut self, thrown: Value) -> String {
        if let Some(oid) = thrown.as_obj_id() {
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
        let id = self.heap.alloc_error("TypeError", msg.into());
        Value::from_obj_id(id)
    }

    #[inline]
    pub fn throw_reference_error(&mut self, msg: impl Into<String>) -> Value {
        let id = self.heap.alloc_error("ReferenceError", msg.into());
        Value::from_obj_id(id)
    }

    #[inline]
    pub fn throw_range_error(&mut self, msg: impl Into<String>) -> Value {
        let id = self.heap.alloc_error("RangeError", msg.into());
        Value::from_obj_id(id)
    }

    #[inline]
    pub fn throw_syntax_error(&mut self, msg: impl Into<String>) -> Value {
        let id = self.heap.alloc_error("SyntaxError", msg.into());
        Value::from_obj_id(id)
    }

    #[inline]
    pub fn throw_uri_error(&mut self, msg: impl Into<String>) -> Value {
        let id = self.heap.alloc_error("URIError", msg.into());
        Value::from_obj_id(id)
    }

    #[inline]
    pub fn throw_eval_error(&mut self, msg: impl Into<String>) -> Value {
        let id = self.heap.alloc_error("EvalError", msg.into());
        Value::from_obj_id(id)
    }

    /// Canonical internal property key atom for a JS `Symbol` (`"\x01sym:{sym_id}"`).
    /// Shared convention with `builtins.rs` (DO NOT CHANGE THIS FORMAT).
    #[inline]
    pub fn symbol_key_atom(&mut self, sym_id: u32) -> Atom {
        let mut buf = [0u8; 24];
        let s = format_sym_key_stack(sym_id, &mut buf);
        self.interner.intern(s)
    }

    /// Lookup a well-known Symbol ID on the global `Symbol` constructor (e.g. `"iterator"`).
    #[inline]
    pub fn well_known_symbol_id(&self, name: &str) -> Option<u32> {
        let sym_ctor_atom = self.interner.lookup("Symbol")?;
        let sym_ctor_oid = self.get_global(sym_ctor_atom)?.as_obj_id()?;
        let prop_atom = self.interner.lookup(name)?;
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
            return s.parse::<f64>().unwrap_or(f64::NAN);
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
            let obj = &self.heap.objects[oid as usize];
            match obj.kind {
                ObjKind::Array => {
                    let elems = &self.heap.arrays[obj.extra as usize];
                    let mut out = String::new();
                    for (i, &e) in elems.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        if !e.is_nullish() {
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
                _ => return "[object Object]".to_owned(),
            }
        }
        if let Some(sy) = v.as_sym_id() {
            let desc = self.heap.symbols[sy as usize].as_deref().unwrap_or("");
            return format!("Symbol({desc})");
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
        false
    }

    pub fn abstract_eq(&self, a: Value, b: Value) -> bool {
        if self.strict_eq(a, b) {
            return true;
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
        false
    }

    pub fn js_typeof(&mut self, v: Value) -> Value {
        let s = if v.is_undefined() {
            "undefined"
        } else if v.is_null() {
            "object"
        } else if v.is_bool() {
            "boolean"
        } else if v.is_number() {
            "number"
        } else if v.is_str() {
            "string"
        } else if v.is_sym() {
            "symbol"
        } else if let Some(oid) = v.as_obj_id() {
            match self.heap.objects[oid as usize].kind {
                ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => "function",
                _ => "object",
            }
        } else {
            "undefined"
        };
        let id = self.heap.alloc_str(s);
        Value::from_str_id(id)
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
        // String concatenation
        if a.is_str() || b.is_str() {
            let mut s = self.val_to_rust_string(a);
            s.push_str(&self.val_to_rust_string(b));
            return Value::from_str_id(self.heap.alloc_string(s));
        }
        Value::from_f64(self.to_number(a) + self.to_number(b))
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

    #[inline]
    pub fn try_add_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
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
        if a.is_str() || b.is_str() {
            if a.is_sym() || b.is_sym() {
                return Err(self.throw_type_error("Cannot convert a Symbol value to a string"));
            }
            let mut s = self.val_to_rust_string(a);
            s.push_str(&self.val_to_rust_string(b));
            return Ok(Value::from_str_id(self.heap.alloc_string(s)));
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na + nb))
    }

    #[inline]
    pub fn try_sub_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            if let Some(d) = a.as_int_unchecked().checked_sub(b.as_int_unchecked()) {
                return Ok(Value::from_int(d));
            }
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na - nb))
    }

    #[inline]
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
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na * nb))
    }

    #[inline]
    pub fn try_div_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na / nb))
    }

    #[inline]
    pub fn try_mod_values(&mut self, a: Value, b: Value) -> Result<Value, Value> {
        if a.is_int() && b.is_int() {
            let ai = a.as_int_unchecked();
            let bi = b.as_int_unchecked();
            if bi != 0 && !(ai == i32::MIN && bi == -1) && !(ai < 0 && ai % bi == 0) {
                return Ok(Value::from_int(ai % bi));
            }
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(Value::from_f64(na % nb))
    }

    #[inline]
    pub fn try_lt_values(&mut self, a: Value, b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(a.as_int_unchecked() < b.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(a.as_number().unwrap() < b.as_number().unwrap());
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sa) < self.heap.str_ref(sb));
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(na < nb)
    }

    #[inline]
    pub fn try_lte_values(&mut self, a: Value, b: Value) -> Result<bool, Value> {
        if a.is_int() && b.is_int() {
            return Ok(a.as_int_unchecked() <= b.as_int_unchecked());
        }
        if a.is_number() && b.is_number() {
            return Ok(a.as_number().unwrap() <= b.as_number().unwrap());
        }
        if let (Some(sa), Some(sb)) = (a.as_str_id(), b.as_str_id()) {
            return Ok(self.heap.str_ref(sa) <= self.heap.str_ref(sb));
        }
        let na = self.try_to_number(a)?;
        let nb = self.try_to_number(b)?;
        Ok(na <= nb)
    }

    /// Resolve a property read with inline cache update.
    pub fn get_prop_ic(&mut self, obj_val: Value, chunk_idx: usize, ic_idx: usize) -> Result<Value, Value> {
        let atom = self.program.chunks[chunk_idx].prop_ics[ic_idx].atom;
        if let Some(oid) = obj_val.as_obj_id() {
            let ic = self.program.chunks[chunk_idx].prop_ics[ic_idx];
            let obj_shape = self.heap.objects[oid as usize].shape;
            // Monomorphic own-property IC HIT!
            if ic.state == 1 && ic.shape_id == obj_shape {
                return Ok(self.heap.get_slot(oid, ic.slot));
            }
            // Monomorphic prototype-method IC HIT!
            if ic.state == 3 && ic.shape_id == obj_shape {
                return Ok(self.heap.get_slot(ic.proto_obj, ic.slot));
            }
            // 4-way Polymorphic IC HIT!
            if ic.state == 4 {
                let n = ic.pic_len as usize;
                for i in 0..n {
                    let e = ic.entries[i];
                    if e.shape_id == obj_shape {
                        return Ok(if e.kind == 1 {
                            self.heap.get_slot(oid, e.slot)
                        } else {
                            self.heap.get_slot(e.proto_obj, e.slot)
                        });
                    }
                }
            }
            // Special dynamic properties (length on Array, size on Map/Set)
            if atom == atoms::LENGTH && self.heap.objects[oid as usize].kind == ObjKind::Array {
                let extra = self.heap.objects[oid as usize].extra;
                return Ok(self.heap.array_len_value(extra as usize));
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
            // Check getter accessor
            if let Some(acc) = self.find_accessor(oid, atom) {
                if let Some(getter) = acc.getter {
                    return self.call_value(getter, obj_val, &[]);
                }
                return Ok(Value::UNDEFINED);
            }
            // Full prototype chain lookup + IC populate (mono -> 4-way PIC -> mega)
            if let Some((val, owner, slot)) = self.heap.get_prop_chain(oid, atom) {
                let kind = if owner == oid { 1u8 } else { 3u8 };
                if owner != oid {
                    self.heap.mark_as_proto(owner);
                }
                let ic_mut = &mut self.program.chunks[chunk_idx].prop_ics[ic_idx];
                match ic_mut.state {
                    0 => {
                        ic_mut.shape_id = obj_shape;
                        ic_mut.slot = slot;
                        ic_mut.proto_obj = if kind == 3 { owner } else { u32::MAX };
                        ic_mut.state = kind;
                        ic_mut.pic_len = 1;
                        ic_mut.entries[0] = PicEntry {
                            shape_id: obj_shape,
                            target_shape_id: obj_shape,
                            proto_obj: ic_mut.proto_obj,
                            slot,
                            kind,
                            _pad: 0,
                        };
                    }
                    1 | 3 if ic_mut.shape_id != obj_shape => {
                        ic_mut.entries[1] = PicEntry {
                            shape_id: obj_shape,
                            target_shape_id: obj_shape,
                            proto_obj: if kind == 3 { owner } else { u32::MAX },
                            slot,
                            kind,
                            _pad: 0,
                        };
                        ic_mut.pic_len = 2;
                        ic_mut.state = 4;
                    }
                    4 => {
                        let len = ic_mut.pic_len as usize;
                        let already = (0..len).any(|i| ic_mut.entries[i].shape_id == obj_shape);
                        if !already {
                            if len < PIC_MAX {
                                ic_mut.entries[len] = PicEntry {
                                    shape_id: obj_shape,
                                    target_shape_id: obj_shape,
                                    proto_obj: if kind == 3 { owner } else { u32::MAX },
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
                return Ok(val);
            }
            if atom == atoms::LENGTH {
                let obj = self.heap.objects[oid as usize];
                if obj.kind == ObjKind::Closure {
                    let cidx = self.heap.closures[obj.extra as usize].chunk_idx as usize;
                    return Ok(Value::from_int(self.program.chunks[cidx].param_count as i32));
                }
            }
            return Ok(Value::UNDEFINED);
        }
        // Primitive property lookup (String.prototype, Number.prototype, etc.)
        self.get_prim_prop(obj_val, atom)
    }

    pub fn get_prim_prop(&mut self, val: Value, atom: Atom) -> Result<Value, Value> {
        if let Some(sid) = val.as_str_id() {
            if atom == atoms::LENGTH {
                return Ok(Value::from_int(self.heap.str_ref(sid).encode_utf16().count() as i32));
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
        if val.is_nullish() {
            let prop_name = self.interner.resolve(atom).to_owned();
            return Err(self.throw_type_error(format!(
                "Cannot read properties of {} (reading '{prop_name}')",
                if val.is_null() { "null" } else { "undefined" }
            )));
        }
        Ok(Value::UNDEFINED)
    }

    pub fn set_prop_ic(&mut self, obj_val: Value, val: Value, chunk_idx: usize, ic_idx: usize) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot set property on non-object"));
        };
        let obj_flags = self.heap.objects[oid as usize].flags;
        let is_restricted = (obj_flags & (FLAG_NON_EXTENSIBLE | FLAG_FROZEN)) != 0;
        let ic = self.program.chunks[chunk_idx].prop_ics[ic_idx];
        let obj_shape = self.heap.objects[oid as usize].shape;

        if !is_restricted {
            // Monomorphic overwrite IC HIT!
            if ic.state == 1 && ic.shape_id == obj_shape {
                self.heap.set_slot(oid, ic.slot, val);
                self.note_proto_mutation(oid);
                return Ok(());
            }
            // Monomorphic shape-transition IC HIT!
            if ic.state == 2 && ic.shape_id == obj_shape {
                self.heap.objects[oid as usize].shape = ic.target_shape_id;
                self.heap.set_slot(oid, ic.slot, val);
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

        let atom = ic.atom;
        // Check setter accessor
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(setter) = acc.setter {
                self.call_value(setter, obj_val, &[val])?;
                return Ok(());
            }
            if acc.getter.is_some() {
                return Ok(());
            }
        }

        if (obj_flags & FLAG_FROZEN) != 0 {
            return Ok(());
        }

        // Special `array.length = n`
        if atom == atoms::LENGTH && self.heap.objects[oid as usize].kind == ObjKind::Array {
            return self.set_array_length(oid, val);
        }

        if (obj_flags & FLAG_NON_EXTENSIBLE) != 0 {
            if let Some(slot) = self.heap.shapes.get(obj_shape).lookup(atom) {
                self.heap.set_slot(oid, slot, val);
                self.note_proto_mutation(oid);
            }
            return Ok(());
        }

        let (old_shape, new_shape, slot) = self.heap.set_own_prop(oid, atom, val);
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
        let obj = self.heap.objects[oid as usize];
        if (obj.flags & FLAG_FROZEN) != 0 {
            return Ok(());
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
            if new_len_usize <= MAX_DENSE_ARRAY_LEN {
                self.heap.arrays[aid].resize(new_len_usize, Value::UNDEFINED);
                self.heap.sync_array_header(aid);
                if !self.heap.array_sparse_lengths.is_empty() {
                    self.heap.array_sparse_lengths.remove(&(aid as u32));
                }
            } else {
                self.heap.array_sparse_lengths.insert(aid as u32, (new_len, oid));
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
        let flags = self.heap.objects[oid as usize].flags;
        if respect_flags && (flags & FLAG_FROZEN) != 0 {
            return Ok(());
        }
        let u = idx as usize;
        if u < MAX_DENSE_ARRAY_LEN {
            if u < self.heap.arrays[aid].len() {
                self.heap.arrays[aid][u] = val;
                return Ok(());
            }
            if respect_flags && (flags & FLAG_NON_EXTENSIBLE) != 0 {
                return Ok(());
            }
            self.heap.arrays[aid].resize(u + 1, Value::UNDEFINED);
            self.heap.arrays[aid][u] = val;
            self.heap.sync_array_header(aid);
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
        let new_len = idx + 1;
        if new_len > self.heap.array_len_u32(aid) {
            self.heap.array_sparse_lengths.insert(aid as u32, (new_len, oid));
        }
        self.note_proto_mutation(oid);
        Ok(())
    }

    fn find_accessor(&self, obj_id: u32, atom: Atom) -> Option<crate::heap::Accessor> {
        if self.heap.accessors.is_empty() {
            return None;
        }
        let mut cur = obj_id;
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            if let Some(acc) = self.heap.accessors.get(&(cur, atom)) {
                return Some(acc.clone());
            }
            cur = self.heap.get_proto(cur);
            depth += 1;
        }
        None
    }

    pub fn get_elem(&mut self, obj_val: Value, key_val: Value) -> Result<Value, Value> {
        if obj_val.is_nullish() {
            return Err(self.throw_type_error("Cannot read properties of null/undefined"));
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
            if obj.kind == ObjKind::Array {
                let aid = obj.extra as usize;
                if let Some(idx) = key_val.as_int() {
                    if idx >= 0 {
                        let u = idx as usize;
                        let arr = &self.heap.arrays[aid];
                        if u < arr.len() {
                            return Ok(arr[u]);
                        }
                        let mut buf = [0u8; 16];
                        let atom = self.interner.intern(format_u32_stack(idx as u32, &mut buf));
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
                        if u < arr.len() {
                            return Ok(arr[u]);
                        }
                        let mut buf = [0u8; 16];
                        let atom = self.interner.intern(format_u32_stack(f as u32, &mut buf));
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
            let key_str = self.val_to_rust_string(key_val);
            if obj.kind == ObjKind::Array {
                let aid = obj.extra as usize;
                if let Some(idx) = parse_canonical_array_index(&key_str) {
                    let arr = &self.heap.arrays[aid];
                    if (idx as usize) < arr.len() {
                        return Ok(arr[idx as usize]);
                    }
                }
            }
            let atom = self.interner.intern(&key_str);
            if atom == atoms::LENGTH && obj.kind == ObjKind::Array {
                return Ok(self.heap.array_len_value(obj.extra as usize));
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
            if atom == atoms::LENGTH && obj.kind == ObjKind::Closure {
                let cidx = self.heap.closures[obj.extra as usize].chunk_idx as usize;
                return Ok(Value::from_int(self.program.chunks[cidx].param_count as i32));
            }
            return Ok(Value::UNDEFINED);
        }
        if let Some(sid) = obj_val.as_str_id() {
            if let Some(idx) = key_val.as_int() {
                if idx >= 0 {
                    let s = self.heap.str_ref(sid);
                    if let Some(ch) = s.chars().nth(idx as usize) {
                        let mut buf = [0u8; 4];
                        let cs = ch.encode_utf8(&mut buf);
                        return Ok(Value::from_str_id(self.heap.alloc_str(cs)));
                    }
                }
                return Ok(Value::UNDEFINED);
            }
            let key_str = self.val_to_rust_string(key_val);
            if let Some(idx) = parse_canonical_array_index(&key_str) {
                let s = self.heap.str_ref(sid);
                if let Some(ch) = s.chars().nth(idx as usize) {
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    return Ok(Value::from_str_id(self.heap.alloc_str(cs)));
                }
            }
            let atom = self.interner.intern(&key_str);
            return self.get_prim_prop(obj_val, atom);
        }
        let key_str = self.val_to_rust_string(key_val);
        let atom = self.interner.intern(&key_str);
        self.get_prim_prop(obj_val, atom)
    }

    pub fn set_elem(&mut self, obj_val: Value, key_val: Value, val: Value) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot set element on non-object"));
        };
        let obj = self.heap.objects[oid as usize];
        let flags = obj.flags;

        if let Some(sym_id) = key_val.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            if let Some(acc) = self.find_accessor(oid, atom) {
                if let Some(setter) = acc.setter {
                    self.call_value(setter, obj_val, &[val])?;
                    return Ok(());
                }
                if acc.getter.is_some() {
                    return Ok(());
                }
            }
            if (flags & FLAG_FROZEN) != 0 {
                return Ok(());
            }
            if (flags & FLAG_NON_EXTENSIBLE) != 0 && self.heap.get_own_prop(oid, atom).is_none() {
                return Ok(());
            }
            self.heap.set_own_prop(oid, atom, val);
            self.note_proto_mutation(oid);
            return Ok(());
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

        let key_str = self.val_to_rust_string(key_val);
        if obj.kind == ObjKind::Array {
            if key_str == "length" {
                return self.set_array_length(oid, val);
            }
            if let Some(idx) = parse_canonical_array_index(&key_str) {
                return self.set_array_index(oid, obj.extra as usize, idx, val, true);
            }
        }

        let atom = self.interner.intern(&key_str);
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(setter) = acc.setter {
                self.call_value(setter, obj_val, &[val])?;
                return Ok(());
            }
            if acc.getter.is_some() {
                return Ok(());
            }
        }
        if (flags & FLAG_FROZEN) != 0 {
            return Ok(());
        }
        if (flags & FLAG_NON_EXTENSIBLE) != 0 && self.heap.get_own_prop(oid, atom).is_none() {
            return Ok(());
        }
        self.heap.set_own_prop(oid, atom, val);
        self.note_proto_mutation(oid);
        Ok(())
    }

    /// Define an own computed property (used by `{ [key]: val }` and computed class methods).
    pub fn define_elem(&mut self, obj_val: Value, key_val: Value, val: Value) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot define property on non-object"));
        };
        if let Some(sym_id) = key_val.as_sym_id() {
            let atom = self.symbol_key_atom(sym_id);
            self.heap.set_own_prop(oid, atom, val);
            self.note_proto_mutation(oid);
            return Ok(());
        }
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let aid = obj.extra as usize;
            if let Some(idx) = key_val.as_int() {
                if idx >= 0 {
                    return self.set_array_index(oid, aid, idx as u32, val, false);
                }
            } else if let Some(f) = key_val.as_f64() {
                if f >= 0.0 && f.fract() == 0.0 && f < (u32::MAX as f64) {
                    return self.set_array_index(oid, aid, f as u32, val, false);
                }
            }
        }
        let key_str = self.val_to_rust_string(key_val);
        if obj.kind == ObjKind::Array {
            if key_str == "length" {
                return self.set_array_length(oid, val);
            }
            if let Some(idx) = parse_canonical_array_index(&key_str) {
                return self.set_array_index(oid, obj.extra as usize, idx, val, false);
            }
        }
        let atom = self.interner.intern(&key_str);
        self.heap.set_own_prop(oid, atom, val);
        self.note_proto_mutation(oid);
        Ok(())
    }

    pub fn call_value(&mut self, callee: Value, this_val: Value, args: &[Value]) -> Result<Value, Value> {
        let Some(oid) = callee.as_obj_id() else {
            return Err(self.throw_type_error(format!(
                "{} is not a function",
                self.val_to_rust_string(callee)
            )));
        };
        let obj = self.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::Closure => self.call_closure(oid, this_val, args),
            ObjKind::NativeFn => {
                let func = self.heap.native_fns[obj.extra as usize].func;
                self.native_depth += 1;
                let out = func(self, this_val, args);
                self.native_depth -= 1;
                out
            }
            ObjKind::BoundFn => {
                let bf = self.heap.bound_fns[obj.extra as usize].clone();
                let mut combined = bf.bound_args;
                combined.extend_from_slice(args);
                self.call_value(Value::from_obj_id(bf.target), bf.bound_this, &combined)
            }
            _ => Err(self.throw_type_error("Value is not a function")),
        }
    }

    pub fn construct_value(&mut self, callee: Value, args: &[Value]) -> Result<Value, Value> {
        let Some(oid) = callee.as_obj_id() else {
            return Err(self.throw_type_error("Constructor is not a function"));
        };
        let obj = self.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::NativeFn => {
                let func = self.heap.native_fns[obj.extra as usize].func;
                // Native constructors (Map, Set, Date, Error, Promise, Array, RegExp) construct and return the instance
                self.native_depth += 1;
                let out = func(self, Value::UNDEFINED, args);
                self.native_depth -= 1;
                out
            }
            ObjKind::Closure => {
                let proto = self
                    .heap
                    .get_own_prop(oid, atoms::PROTOTYPE)
                    .and_then(Value::as_obj_id)
                    .unwrap_or(self.heap.object_proto);
                self.heap.mark_as_proto(proto);
                let shape = self.heap.shapes.root_for_proto(proto);
                let instance = self.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
                let inst_val = Value::from_obj_id(instance);
                let ret = self.call_closure(oid, inst_val, args)?;
                if ret.is_obj() {
                    Ok(ret)
                } else {
                    Ok(inst_val)
                }
            }
            _ => Err(self.throw_type_error("Not a constructor")),
        }
    }

    /// Invoke a JS closure, automatically using Cranelift JIT if hot & eligible!
    pub fn call_closure(&mut self, closure_obj: u32, this_val: Value, args: &[Value]) -> Result<Value, Value> {
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(self.throw_range_error("Maximum call stack size exceeded"));
        }
        let cid = self.heap.objects[closure_obj as usize].extra as usize;
        let chunk_idx = self.heap.closures[cid].chunk_idx as usize;

        // Fast Cranelift JIT dispatch (for closure-free functions)
        if self.jit_enabled && self.heap.closures[cid].upvalues.is_empty() {
            if let Some(jit_fn) = self.jit_entries[chunk_idx] {
                return self.invoke_jit(jit_fn, this_val, args);
            }
            let hc = {
                let ch = &mut self.program.chunks[chunk_idx];
                ch.hot_count = ch.hot_count.saturating_add(1);
                ch.hot_count
            };
            let has_loop = self.program.chunks[chunk_idx]
                .code
                .iter()
                .enumerate()
                .any(|(i, ins)| ins.op == Op::Jump && (ins.get_u32() as usize) < i);
            let effective_threshold = if has_loop && self.program.chunks[chunk_idx].prop_ics.is_empty() {
                1
            } else {
                self.jit_threshold
            };
            if hc >= effective_threshold && !self.jit_attempted[chunk_idx] {
                self.jit_attempted[chunk_idx] = true;
                if let Some(mut backend) = self.jit.take() {
                    let compiled = backend.compile_chunk(self, chunk_idx);
                    self.jit = Some(backend);
                    if let Some(jit_fn) = compiled {
                        self.jit_entries[chunk_idx] = Some(jit_fn);
                        return self.invoke_jit(jit_fn, this_val, args);
                    }
                }
            }
        }

        self.run_interpreter(closure_obj, chunk_idx, this_val, args)
    }

    #[inline]
    fn invoke_jit(&mut self, jit_fn: JitFn, this_val: Value, args: &[Value]) -> Result<Value, Value> {
        self.call_depth += 1;
        self.jit_depth += 1;
        self.pending_exception_bits = 0;
        self.sync_jit_ptrs();
        let raw_args_ptr = args.as_ptr() as *const u64;
        let ret_bits = jit_fn(self as *mut Vm, this_val.bits(), raw_args_ptr, args.len() as u32);
        self.jit_depth -= 1;
        self.call_depth -= 1;
        if ret_bits == JIT_EXCEPTION_BITS {
            let err = Value::from_bits(self.pending_exception_bits);
            self.pending_exception_bits = 0;
            return Err(err);
        }
        Ok(Value::from_bits(ret_bits))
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

    fn run_interpreter(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        this_val: Value,
        args: &[Value],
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

        // Initialize registers & copy arguments directly into r0..r(param_count-1)
        for i in 0..frame_regs {
            self.regs[base + i] = Value::UNDEFINED;
        }
        let copy_n = param_count.min(args.len());
        for i in 0..copy_n {
            self.regs[base + i] = args[i];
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

        self.active_frames.push((closure_obj, this_val));
        let root_mark = self.temp_roots.len();
        if args.len() > param_count {
            self.temp_roots.extend_from_slice(&args[param_count..]);
        }
        if self.heap.alloc_since_gc >= self.gc_threshold {
            self.maybe_collect_garbage_cold();
        }

        let handler_mark = self.handlers.len();
        let res = self.exec_loop(closure_obj, chunk_idx, base, this_val, args);

        self.temp_roots.truncate(root_mark);
        self.active_frames.pop();
        self.handlers.truncate(handler_mark);
        self.close_upvalues_from(base);
        self.reg_top = prev_top;
        self.call_depth -= 1;
        res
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
        let mut buf = [0u8; 16];
        for (i, &arg) in args.iter().enumerate() {
            let s = format_u32_stack(i as u32, &mut buf);
            let atom = self.interner.intern(s);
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

    fn exec_loop(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, Value> {
        let mut pc: usize = 0;
        let cid = self.heap.objects[closure_obj as usize].extra as usize;
        let mut cached_arguments: Option<u32> = None;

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

        loop {
            let ins: Instr = self.program.chunks[chunk_idx].code[pc];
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
                    let val = match &self.program.chunks[chunk_idx].consts[ci] {
                        Constant::Float(f) => Value::from_f64(*f),
                        Constant::Str(s) => {
                            let s_clone = s.clone();
                            Value::from_str_id(self.heap.alloc_str(&s_clone))
                        }
                        Constant::RegExp(pat, flags) => {
                            let p = pat.clone();
                            let f = flags.clone();
                            Value::from_obj_id(self.heap.alloc_regexp(p, f))
                        }
                        Constant::Func(fidx) => Value::from_int(*fidx as i32),
                    };
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::LoadThis => {
                    self.regs[base + ins.dst as usize] = this_val;
                }
                Op::LoadSuperCtor => {
                    let home = self.heap.closures[cid].home_proto;
                    let ctor = if home != INVALID_OBJ {
                        Value::from_obj_id(home)
                    } else {
                        let mut found = Value::UNDEFINED;
                        if let Some(oid) = this_val.as_obj_id() {
                            let p1 = self.heap.get_proto(oid);
                            if p1 != INVALID_OBJ {
                                let p2 = self.heap.get_proto(p1);
                                if p2 != INVALID_OBJ {
                                    if let Some((c, _, _)) = self.heap.get_prop_chain(p2, atoms::CONSTRUCTOR) {
                                        found = c;
                                    }
                                }
                            }
                        }
                        found
                    };
                    self.regs[base + ins.dst as usize] = ctor;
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
                    } else if let Some((v, _, _)) = self.heap.get_prop_chain(self.global_obj, atom) {
                        self.regs[base + ins.dst as usize] = v;
                    } else {
                        let name = self.interner.resolve(atom).to_owned();
                        let err = self.throw_reference_error(format!("{name} is not defined"));
                        try_or_throw!(Err(err));
                    }
                }
                Op::SetGlobal => {
                    let atom = Atom(ins.get_u32());
                    let val = self.regs[base + ins.dst as usize];
                    self.set_global(atom, val);
                }
                Op::DefineGlobal => {
                    let atom = Atom(ins.get_u32());
                    let val = self.regs[base + ins.dst as usize];
                    self.set_global(atom, val);
                }
                Op::TypeofGlobal => {
                    let atom = Atom(ins.get_u32());
                    let v = self.get_global(atom).unwrap_or(Value::UNDEFINED);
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
                    self.regs[base + ins.dst as usize] = try_or_throw!(self.try_add_values(a, b));
                }
                Op::Sub => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = try_or_throw!(self.try_sub_values(a, b));
                }
                Op::Mul => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = try_or_throw!(self.try_mul_values(a, b));
                }
                Op::Div => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = try_or_throw!(self.try_div_values(a, b));
                }
                Op::Mod => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = try_or_throw!(self.try_mod_values(a, b));
                }
                Op::Pow => {
                    let a = try_or_throw!(self.try_to_number(self.regs[base + ins.a as usize]));
                    let b = try_or_throw!(self.try_to_number(self.regs[base + ins.b as usize]));
                    self.regs[base + ins.dst as usize] = Value::from_f64(a.powf(b));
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
                    } else {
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
                    } else {
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[r] = Value::from_f64(n - 1.0);
                    }
                }
                Op::BitAnd => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    let b = try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize]));
                    self.regs[base + ins.dst as usize] = Value::from_int(a & b);
                }
                Op::BitOr => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    let b = try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize]));
                    self.regs[base + ins.dst as usize] = Value::from_int(a | b);
                }
                Op::BitXor => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    let b = try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize]));
                    self.regs[base + ins.dst as usize] = Value::from_int(a ^ b);
                }
                Op::Shl => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    let b = (try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize])) as u32) & 0x1F;
                    self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shl(b));
                }
                Op::Shr => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    let b = (try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize])) as u32) & 0x1F;
                    self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shr(b));
                }
                Op::Ushr => {
                    let a = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize])) as u32;
                    let b = (try_or_throw!(self.try_to_i32(self.regs[base + ins.b as usize])) as u32) & 0x1F;
                    let r = a.wrapping_shr(b);
                    self.regs[base + ins.dst as usize] = if r <= i32::MAX as u32 {
                        Value::from_int(r as i32)
                    } else {
                        Value::from_f64(r as f64)
                    };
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
                    } else {
                        let n = try_or_throw!(self.try_to_number(v));
                        self.regs[base + ins.dst as usize] = Value::from_f64(-n);
                    }
                }
                Op::ToNumber => {
                    let v = self.regs[base + ins.a as usize];
                    let n = try_or_throw!(self.try_to_number(v));
                    self.regs[base + ins.dst as usize] = Value::from_number(n);
                }
                Op::Not => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(!self.is_truthy(v));
                }
                Op::BitNot => {
                    let i = try_or_throw!(self.try_to_i32(self.regs[base + ins.a as usize]));
                    self.regs[base + ins.dst as usize] = Value::from_int(!i);
                }
                Op::Typeof => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = self.js_typeof(v);
                }
                Op::Eq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.abstract_eq(a, b));
                }
                Op::Neq => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(!self.abstract_eq(a, b));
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
                    let res = try_or_throw!(self.try_lt_values(a, b));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Lte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = try_or_throw!(self.try_lte_values(a, b));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Gt => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = try_or_throw!(self.try_lt_values(b, a));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Gte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    let res = try_or_throw!(self.try_lte_values(b, a));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::In => {
                    let key_val = self.regs[base + ins.a as usize];
                    let obj_val = self.regs[base + ins.b as usize];
                    let Some(oid) = obj_val.as_obj_id() else {
                        let err = self.throw_type_error("Cannot use 'in' operator on non-object");
                        if let Some(next_pc) = self.unwind_local(err) {
                            pc = next_pc;
                            continue;
                        }
                        return Err(err);
                    };
                    let found = if let Some(sym_id) = key_val.as_sym_id() {
                        let atom = self.symbol_key_atom(sym_id);
                        self.heap.get_prop_chain(oid, atom).is_some()
                            || self.find_accessor(oid, atom).is_some()
                    } else {
                        let key_str = self.val_to_rust_string(key_val);
                        let mut hit = false;
                        if self.heap.objects[oid as usize].kind == ObjKind::Array {
                            if key_str == "length" {
                                hit = true;
                            } else if let Some(idx) = parse_canonical_array_index(&key_str) {
                                let extra = self.heap.objects[oid as usize].extra as usize;
                                hit = (idx as usize) < self.heap.arrays[extra].len();
                            }
                        }
                        if !hit {
                            let atom = self.interner.intern(&key_str);
                            hit = self.heap.get_prop_chain(oid, atom).is_some()
                                || self.find_accessor(oid, atom).is_some();
                        }
                        hit
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(found);
                }
                Op::Instanceof => {
                    let lhs = self.regs[base + ins.a as usize];
                    let rhs = self.regs[base + ins.b as usize];
                    let res = try_or_throw!(self.eval_instanceof(lhs, rhs));
                    self.regs[base + ins.dst as usize] = Value::from_bool(res);
                }
                Op::Jump => {
                    let target = ins.get_u32() as usize;
                    if target < pc && self.heap.alloc_since_gc >= self.gc_threshold {
                        self.maybe_collect_garbage_cold();
                    }
                    pc = target;
                }
                Op::JumpIfFalse => {
                    if !self.is_truthy(self.regs[base + ins.dst as usize]) {
                        let target = ins.get_u32() as usize;
                        if target < pc && self.heap.alloc_since_gc >= self.gc_threshold {
                            self.maybe_collect_garbage_cold();
                        }
                        pc = target;
                    }
                }
                Op::JumpIfTrue => {
                    if self.is_truthy(self.regs[base + ins.dst as usize]) {
                        let target = ins.get_u32() as usize;
                        if target < pc && self.heap.alloc_since_gc >= self.gc_threshold {
                            self.maybe_collect_garbage_cold();
                        }
                        pc = target;
                    }
                }
                Op::JumpIfNullish => {
                    if self.regs[base + ins.dst as usize].is_nullish() {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::JumpIfNotNullish => {
                    if !self.regs[base + ins.dst as usize].is_nullish() {
                        pc = ins.get_u32() as usize;
                    }
                }
                Op::LtJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !try_or_throw!(self.try_lt_values(l, r)) {
                        pc = ins.b as usize;
                    }
                }
                Op::LteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !try_or_throw!(self.try_lte_values(l, r)) {
                        pc = ins.b as usize;
                    }
                }
                Op::GtJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !try_or_throw!(self.try_lt_values(r, l)) {
                        pc = ins.b as usize;
                    }
                }
                Op::GteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !try_or_throw!(self.try_lte_values(r, l)) {
                        pc = ins.b as usize;
                    }
                }
                Op::StrictEqJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !self.strict_eq(l, r) {
                        pc = ins.b as usize;
                    }
                }
                Op::StrictNeqJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if self.strict_eq(l, r) {
                        pc = ins.b as usize;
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
                        let keys = self.program.chunks[chunk_idx].obj_sites[site_idx].keys.clone();
                        shape = self.heap.shapes.shape_for_keys(self.heap.object_proto, &keys);
                        self.program.chunks[chunk_idx].obj_sites[site_idx].cached_shape_id = shape;
                    }
                    let id = self.heap.alloc_literal_obj(shape, &self.regs[val_base..val_base + count]);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(id);
                }
                Op::NewArray => {
                    let len = ins.b as usize;
                    let elems = if len == 0 {
                        Vec::new()
                    } else {
                        let start = base + ins.a as usize;
                        self.regs[start..start + len].to_vec()
                    };
                    let id = self.heap.alloc_array(elems);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(id);
                }
                Op::ArrayPush => {
                    let arr_val = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    if let Some(oid) = arr_val.as_obj_id() {
                        let extra = self.heap.objects[oid as usize].extra as usize;
                        self.heap.arrays[extra].push(val);
                        self.heap.sync_array_header(extra);
                    }
                }
                Op::ArraySpread => {
                    let arr_val = self.regs[base + ins.dst as usize];
                    let src = self.regs[base + ins.a as usize];
                    let items = try_or_throw!(self.collect_strict_iterable(src));
                    if let Some(oid) = arr_val.as_obj_id() {
                        let extra = self.heap.objects[oid as usize].extra as usize;
                        self.heap.arrays[extra].extend(items);
                        self.heap.sync_array_header(extra);
                    }
                }
                Op::ObjectSpread => {
                    let dst_val = self.regs[base + ins.dst as usize];
                    let src_val = self.regs[base + ins.a as usize];
                    if let (Some(doid), Some(soid)) = (dst_val.as_obj_id(), src_val.as_obj_id()) {
                        let src_obj = self.heap.objects[soid as usize];
                        if src_obj.kind == ObjKind::Array {
                            let elems = self.heap.arrays[src_obj.extra as usize].clone();
                            let mut buf = [0u8; 16];
                            for (i, v) in elems.into_iter().enumerate() {
                                let atom =
                                    self.interner.intern(format_u32_stack(i as u32, &mut buf));
                                self.heap.set_own_prop(doid, atom, v);
                            }
                        }
                        let shape_id = self.heap.objects[soid as usize].shape;
                        let keys = self.heap.shapes.get(shape_id).prop_order.clone();
                        for (slot, k) in keys.into_iter().enumerate() {
                            let v = self.heap.get_slot(soid, slot as u16);
                            self.heap.set_own_prop(doid, k, v);
                        }
                    } else if let (Some(doid), Some(sid)) =
                        (dst_val.as_obj_id(), src_val.as_str_id())
                    {
                        let chars: Vec<char> = self.heap.str_ref(sid).chars().collect();
                        let mut ibuf = [0u8; 16];
                        let mut cbuf = [0u8; 4];
                        for (i, ch) in chars.into_iter().enumerate() {
                            let atom = self.interner.intern(format_u32_stack(i as u32, &mut ibuf));
                            let cs = ch.encode_utf8(&mut cbuf);
                            let v = Value::from_str_id(self.heap.alloc_str(cs));
                            self.heap.set_own_prop(doid, atom, v);
                        }
                    }
                }
                Op::GetProp => {
                    let obj = self.regs[base + ins.a as usize];
                    let val = try_or_throw!(self.get_prop_ic(obj, chunk_idx, ins.b as usize));
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::SetProp => {
                    let obj = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    try_or_throw!(self.set_prop_ic(obj, val, chunk_idx, ins.b as usize));
                }
                Op::DefineProp => {
                    let obj = self.regs[base + ins.dst as usize];
                    let val = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    if let Some(oid) = obj.as_obj_id() {
                        self.heap.set_own_prop(oid, atom, val);
                    }
                }
                Op::DefineComputedProp => {
                    let obj = self.regs[base + ins.dst as usize];
                    let key = self.regs[base + ins.a as usize];
                    let val = self.regs[base + ins.b as usize];
                    try_or_throw!(self.define_elem(obj, key, val));
                }
                Op::DeleteProp => {
                    let obj = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    let ok = if let Some(oid) = obj.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        if atom == atoms::LENGTH && o.kind == ObjKind::Array {
                            false
                        } else if (o.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
                            self.heap.get_own_prop(oid, atom).is_none()
                                && !self.heap.accessors.contains_key(&(oid, atom))
                        } else {
                            self.note_proto_mutation(oid);
                            self.heap.accessors.remove(&(oid, atom));
                            self.heap.delete_own_prop(oid, atom)
                        }
                    } else {
                        true
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(ok);
                }
                Op::GetElem => {
                    let obj = self.regs[base + ins.a as usize];
                    let key = self.regs[base + ins.b as usize];
                    let val = try_or_throw!(self.get_elem(obj, key));
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::SetElem => {
                    let obj = self.regs[base + ins.dst as usize];
                    let key = self.regs[base + ins.a as usize];
                    let val = self.regs[base + ins.b as usize];
                    try_or_throw!(self.set_elem(obj, key, val));
                }
                Op::DeleteElem => {
                    let obj = self.regs[base + ins.a as usize];
                    let key = self.regs[base + ins.b as usize];
                    let ok = if let Some(oid) = obj.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        let sealed = (o.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0;
                        if let Some(sym_id) = key.as_sym_id() {
                            let atom = self.symbol_key_atom(sym_id);
                            if sealed {
                                self.heap.get_own_prop(oid, atom).is_none()
                                    && !self.heap.accessors.contains_key(&(oid, atom))
                            } else {
                                self.note_proto_mutation(oid);
                                self.heap.accessors.remove(&(oid, atom));
                                self.heap.delete_own_prop(oid, atom)
                            }
                        } else {
                            let k = self.val_to_rust_string(key);
                            if o.kind == ObjKind::Array && k == "length" {
                                false
                            } else if o.kind == ObjKind::Array
                                && parse_canonical_array_index(&k)
                                    .is_some_and(|idx| (idx as usize) < self.heap.arrays[o.extra as usize].len())
                            {
                                if sealed {
                                    false
                                } else {
                                    let idx = parse_canonical_array_index(&k).unwrap() as usize;
                                    self.heap.arrays[o.extra as usize][idx] = Value::UNDEFINED;
                                    true
                                }
                            } else {
                                let atom = self.interner.intern(&k);
                                if sealed {
                                    self.heap.get_own_prop(oid, atom).is_none()
                                        && !self.heap.accessors.contains_key(&(oid, atom))
                                } else {
                                    self.note_proto_mutation(oid);
                                    self.heap.accessors.remove(&(oid, atom));
                                    self.heap.delete_own_prop(oid, atom)
                                }
                            }
                        }
                    } else {
                        true
                    };
                    self.regs[base + ins.dst as usize] = Value::from_bool(ok);
                }
                Op::GetLength => {
                    let obj = self.regs[base + ins.a as usize];
                    let val = if let Some(oid) = obj.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        if o.kind == ObjKind::Array {
                            self.heap.array_len_value(o.extra as usize)
                        } else if let Some(acc) = self.find_accessor(oid, atoms::LENGTH) {
                            if let Some(getter) = acc.getter {
                                try_or_throw!(self.call_value(getter, obj, &[]))
                            } else {
                                Value::UNDEFINED
                            }
                        } else if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atoms::LENGTH) {
                            v
                        } else if o.kind == ObjKind::Closure {
                            let cidx = self.heap.closures[o.extra as usize].chunk_idx as usize;
                            Value::from_int(self.program.chunks[cidx].param_count as i32)
                        } else {
                            Value::UNDEFINED
                        }
                    } else if let Some(sid) = obj.as_str_id() {
                        Value::from_int(self.heap.str_ref(sid).encode_utf16().count() as i32)
                    } else {
                        try_or_throw!(self.get_prim_prop(obj, atoms::LENGTH))
                    };
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::CreateClosure => {
                    let target_chunk = ins.get_u32() as usize;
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
                    // Give non-arrow functions a `.prototype` object for `new`
                    if !self.program.chunks[target_chunk].is_arrow {
                        let proto = self.heap.alloc_plain_obj();
                        self.heap.mark_as_proto(proto);
                        self.heap.set_own_prop(proto, atoms::CONSTRUCTOR, Value::from_obj_id(obj_id));
                        self.heap.set_own_prop(obj_id, atoms::PROTOTYPE, Value::from_obj_id(proto));
                    }
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(obj_id);
                }
                Op::Call => {
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let arg_start = base + ins.b as usize;
                    let mut small_args = [Value::UNDEFINED; 8];
                    let res = if argc <= 8 {
                        small_args[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                        self.call_value(callee, Value::UNDEFINED, &small_args[..argc])
                    } else {
                        let vec_args = self.regs[arg_start..arg_start + argc].to_vec();
                        self.call_value(callee, Value::UNDEFINED, &vec_args)
                    };
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::CallThis => {
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let this_arg = self.regs[base + ins.b as usize];
                    let arg_start = base + ins.b as usize + 1;
                    let mut small_args = [Value::UNDEFINED; 8];
                    let res = if argc <= 8 {
                        small_args[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                        self.call_value(callee, this_arg, &small_args[..argc])
                    } else {
                        let vec_args = self.regs[arg_start..arg_start + argc].to_vec();
                        self.call_value(callee, this_arg, &vec_args)
                    };
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::CallSpread => {
                    let callee = self.regs[base + ins.a as usize];
                    let recv = if ins.flags != 0 {
                        self.regs[base + ins.dst as usize]
                    } else {
                        Value::UNDEFINED
                    };
                    let args_val = self.regs[base + ins.b as usize];
                    let args = try_or_throw!(self.collect_strict_iterable(args_val));
                    let root_mark = self.temp_roots.len();
                    self.temp_roots.extend_from_slice(&args);
                    let res = self.call_value(callee, recv, &args);
                    self.temp_roots.truncate(root_mark);
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::Construct => {
                    let callee = self.regs[base + ins.a as usize];
                    let argc = ins.flags as usize;
                    let arg_start = base + ins.b as usize;
                    let mut small_args = [Value::UNDEFINED; 8];
                    let res = if argc <= 8 {
                        small_args[..argc].copy_from_slice(&self.regs[arg_start..arg_start + argc]);
                        self.construct_value(callee, &small_args[..argc])
                    } else {
                        let vec_args = self.regs[arg_start..arg_start + argc].to_vec();
                        self.construct_value(callee, &vec_args)
                    };
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::ConstructSpread => {
                    let callee = self.regs[base + ins.a as usize];
                    let args_val = self.regs[base + ins.b as usize];
                    let args = try_or_throw!(self.collect_strict_iterable(args_val));
                    let root_mark = self.temp_roots.len();
                    self.temp_roots.extend_from_slice(&args);
                    let res = self.construct_value(callee, &args);
                    self.temp_roots.truncate(root_mark);
                    self.regs[base + ins.dst as usize] = try_or_throw!(res);
                }
                Op::Return => {
                    return Ok(self.regs[base + ins.a as usize]);
                }
                Op::ReturnUndefined => {
                    return Ok(Value::UNDEFINED);
                }
                Op::PushHandler => {
                    self.handlers.push(ExceptionHandler {
                        frame_depth: self.call_depth,
                        base,
                        err_reg: ins.dst,
                        catch_pc: ins.a,
                        finally_pc: ins.b,
                    });
                }
                Op::PopHandler => {
                    self.handlers.pop();
                }
                Op::Throw => {
                    let err_val = self.regs[base + ins.a as usize];
                    try_or_throw!(Err(err_val));
                }
                Op::EndFinally => {
                    if let Some(err_val) = self.pending_finally_err.take() {
                        try_or_throw!(Err(err_val));
                    }
                }
                Op::ForInKeys => {
                    let obj = self.regs[base + ins.a as usize];
                    let mut keys = Vec::new();
                    if let Some(oid) = obj.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        if o.kind == ObjKind::Array {
                            let len = self.heap.arrays[o.extra as usize].len();
                            for i in 0..len {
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
                                    if resolved.starts_with("\x01sym:") {
                                        continue;
                                    }
                                    let s = resolved.to_owned();
                                    let sid = self.heap.alloc_str(&s);
                                    keys.push(Value::from_str_id(sid));
                                }
                            }
                            cur = self.heap.get_proto(cur);
                            depth += 1;
                        }
                    } else if let Some(sid) = obj.as_str_id() {
                        let len = self.heap.str_ref(sid).encode_utf16().count();
                        let mut buf = [0u8; 16];
                        for i in 0..len {
                            let s = self.heap.alloc_str(format_u32_stack(i as u32, &mut buf));
                            keys.push(Value::from_str_id(s));
                        }
                    }
                    let arr = self.heap.alloc_array(keys);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(arr);
                }
                Op::IterInit => {
                    let iterable = self.regs[base + ins.a as usize];
                    let iter = try_or_throw!(self.iter_init(iterable));
                    self.regs[base + ins.dst as usize] = iter;
                }
                Op::IterNext => {
                    let iter_val = self.regs[base + ins.a as usize];
                    let (val, done) = try_or_throw!(self.iter_next(iter_val));
                    self.regs[base + ins.dst as usize] = val;
                    self.regs[base + ins.b as usize] = Value::from_bool(done);
                }
                Op::ConcatStr => {
                    let start = base + ins.a as usize;
                    let count = ins.b as usize;
                    let mut out = String::new();
                    for i in 0..count {
                        let v = self.regs[start + i];
                        let part = try_or_throw!(self.try_to_string_implicit(v));
                        out.push_str(&part);
                    }
                    let sid = self.heap.alloc_string(out);
                    self.regs[base + ins.dst as usize] = Value::from_str_id(sid);
                }
                Op::WrapPromise => {
                    let val = self.regs[base + ins.a as usize];
                    let p = self.alloc_resolved_promise(val);
                    self.regs[base + ins.dst as usize] = p;
                }
                Op::Await => {
                    self.drain_microtasks();
                    let val = self.regs[base + ins.a as usize];
                    if let Some(oid) = val.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        if o.kind == ObjKind::Promise {
                            let pd = self.heap.promises[o.extra as usize].clone();
                            match pd.state {
                                PromiseState::Fulfilled => {
                                    self.regs[base + ins.dst as usize] = pd.result;
                                }
                                PromiseState::Rejected => {
                                    try_or_throw!(Err(pd.result));
                                }
                                PromiseState::Pending => {
                                    self.regs[base + ins.dst as usize] = Value::UNDEFINED;
                                }
                            }
                            continue;
                        }
                    }
                    self.regs[base + ins.dst as usize] = val;
                }
                Op::CreateClass => {
                    let ctor_val = self.regs[base + ins.a as usize];
                    let ctor_oid = ctor_val.as_obj_id().unwrap();
                    if ins.b != 0xFFFF {
                        let super_val = self.regs[base + ins.b as usize];
                        if let Some(super_oid) = super_val.as_obj_id() {
                            // Bind constructor's `home_proto` to `super_oid` so `super(...)` works at any depth!
                            let ctor_cid = self.heap.objects[ctor_oid as usize].extra as usize;
                            self.heap.closures[ctor_cid].home_proto = super_oid;
                            if let Some(super_proto) = self
                                .heap
                                .get_own_prop(super_oid, atoms::PROTOTYPE)
                                .and_then(Value::as_obj_id)
                            {
                                if let Some(ctor_proto) = self
                                    .heap
                                    .get_own_prop(ctor_oid, atoms::PROTOTYPE)
                                    .and_then(Value::as_obj_id)
                                {
                                    self.heap.set_proto(ctor_proto, super_proto);
                                }
                            }
                            self.heap.set_proto(ctor_oid, super_oid);
                        }
                    }
                    self.regs[base + ins.dst as usize] = ctor_val;
                }
                Op::DefineMethod => {
                    let target = self.regs[base + ins.dst as usize];
                    let func = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    if let Some(oid) = target.as_obj_id() {
                        self.note_proto_mutation(oid);
                        // Record home object on method closure so `super.method()` resolves `proto(home_proto)`!
                        if let Some(fn_oid) = func.as_obj_id() {
                            let fn_obj = self.heap.objects[fn_oid as usize];
                            if fn_obj.kind == ObjKind::Closure {
                                self.heap.closures[fn_obj.extra as usize].home_proto = oid;
                            }
                        }
                        match ins.flags {
                            0 => {
                                self.heap.set_own_prop(oid, atom, func);
                            }
                            1 => {
                                let acc = self.heap.accessors.entry((oid, atom)).or_insert(
                                    crate::heap::Accessor { getter: None, setter: None },
                                );
                                acc.getter = Some(func);
                            }
                            2 => {
                                let acc = self.heap.accessors.entry((oid, atom)).or_insert(
                                    crate::heap::Accessor { getter: None, setter: None },
                                );
                                acc.setter = Some(func);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn unwind_local(&mut self, err_val: Value) -> Option<usize> {
        while let Some(&h) = self.handlers.last() {
            if h.frame_depth != self.call_depth {
                return None;
            }
            self.handlers.pop();
            if h.catch_pc != 0xFFFF {
                self.regs[h.base + h.err_reg as usize] = err_val;
                if h.finally_pc != 0xFFFF {
                    self.handlers.push(ExceptionHandler {
                        frame_depth: h.frame_depth,
                        base: h.base,
                        err_reg: h.err_reg,
                        catch_pc: 0xFFFF,
                        finally_pc: h.finally_pc,
                    });
                }
                return Some(h.catch_pc as usize);
            }
            if h.finally_pc != 0xFFFF {
                self.pending_finally_err = Some(err_val);
                return Some(h.finally_pc as usize);
            }
        }
        None
    }

    fn eval_instanceof(&mut self, lhs: Value, rhs: Value) -> Result<bool, Value> {
        let Some(roid) = rhs.as_obj_id() else {
            return Err(self.throw_type_error("Right-hand side of 'instanceof' is not an object"));
        };
        // ES6 §12.10.4 InstanceofOperator: check `[Symbol.hasInstance]` first!
        if let Some(sym_id) = self.well_known_symbol_id("hasInstance") {
            let sym_atom = self.symbol_key_atom(sym_id);
            let has_inst = if let Some(acc) = self.find_accessor(roid, sym_atom) {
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
        let mut cur = self.heap.get_proto(loid);
        let mut depth = 0;
        while cur != INVALID_OBJ && depth < 64 {
            if cur == target_proto {
                return Ok(true);
            }
            cur = self.heap.get_proto(cur);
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

    /// ES6 §7.4.1 `GetIterator`: fast path for unmodified native iterables, full `[Symbol.iterator]`
    /// protocol for custom JS iterables, subclasses, and overridden iterators.
    pub fn iter_init(&mut self, iterable: Value) -> Result<Value, Value> {
        if iterable.is_nullish() {
            return Err(self.throw_type_error("Value is not iterable"));
        }

        let sym_iter_atom = self
            .well_known_symbol_id("iterator")
            .map(|id| self.symbol_key_atom(id));

        if let Some(oid) = iterable.as_obj_id() {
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
                        return Ok(Value::from_obj_id(self.heap.alloc_iter(IterKind::Array(o.extra))));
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
        if iter_obj.kind == ObjKind::Iterator {
            let has_own_next = iter_obj.slot_len > 0
                && self.heap.get_own_prop(iter_oid, atoms::NEXT).is_some();
            let has_acc_next = !self.heap.accessors.is_empty()
                && self.heap.accessors.contains_key(&(iter_oid, atoms::NEXT));
            if !has_own_next && !has_acc_next {
                return Ok(self.step_iterator(iter_obj.extra as usize));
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
                        return Ok(self.heap.arrays[o.extra as usize].clone());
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
                        return Ok(self.heap.arrays[o.extra as usize].clone());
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

    fn step_iterator(&mut self, iter_id: usize) -> (Value, bool) {
        let kind = self.heap.iters[iter_id].kind.clone();
        let idx = self.heap.iters[iter_id].index;
        match kind {
            IterKind::Array(aid) => {
                let dense_len = self.heap.arrays[aid as usize].len();
                if idx < dense_len {
                    let v = self.heap.arrays[aid as usize][idx];
                    self.heap.iters[iter_id].index = idx + 1;
                    (v, false)
                } else if !self.heap.array_sparse_lengths.is_empty() {
                    if let Some(&(sparse_len, arr_oid)) = self.heap.array_sparse_lengths.get(&aid) {
                        if idx < sparse_len as usize {
                            self.heap.iters[iter_id].index = idx + 1;
                            let mut buf = [0u8; 16];
                            let s = format_u32_stack(idx as u32, &mut buf);
                            let v = self
                                .interner
                                .lookup(s)
                                .and_then(|atom| self.heap.get_prop_chain(arr_oid, atom))
                                .map(|(v, _, _)| v)
                                .unwrap_or(Value::UNDEFINED);
                            return (v, false);
                        }
                    }
                    (Value::UNDEFINED, true)
                } else {
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::String(sid) => {
                let s = self.heap.str_ref(sid);
                if let Some(ch) = s.chars().nth(idx) {
                    self.heap.iters[iter_id].index = idx + 1;
                    let mut buf = [0u8; 4];
                    let cs = ch.encode_utf8(&mut buf);
                    (Value::from_str_id(self.heap.alloc_str(cs)), false)
                } else {
                    (Value::UNDEFINED, true)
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
                    (v, false)
                } else {
                    (Value::UNDEFINED, true)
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
                    (Value::from_obj_id(pair), false)
                } else {
                    (Value::UNDEFINED, true)
                }
            }
            IterKind::Empty => (Value::UNDEFINED, true),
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
        let (oid, _) = self.heap.alloc_promise_data(PromiseData {
            state: PromiseState::Rejected,
            result: reason,
            reactions: Vec::new(),
        });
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

    pub fn enqueue_microtask(&mut self, callback: Value, arg: Value, target_promise: u32) {
        self.microtasks.push_back(Microtask {
            callback,
            arg,
            target_promise,
        });
    }

    pub fn drain_microtasks(&mut self) {
        while let Some(task) = self.microtasks.pop_front() {
            self.active_microtask_promises.push(task.target_promise);
            let root_mark = self.temp_roots.len();
            self.temp_roots.push(task.callback);
            self.temp_roots.push(task.arg);
            let call_res = self.call_value(task.callback, Value::UNDEFINED, &[task.arg]);
            self.temp_roots.truncate(root_mark);
            match call_res {
                Ok(v) => {
                    if let Some(oid) = v.as_obj_id() {
                        if self.heap.objects[oid as usize].kind == ObjKind::Promise {
                            let inner_pid = self.heap.objects[oid as usize].extra;
                            let inner = self.heap.promises[inner_pid as usize].clone();
                            match inner.state {
                                PromiseState::Fulfilled => {
                                    self.settle_promise(task.target_promise, PromiseState::Fulfilled, inner.result);
                                }
                                PromiseState::Rejected => {
                                    self.settle_promise(task.target_promise, PromiseState::Rejected, inner.result);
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
        let res = vm.add_values(Value::from_bits(a), Value::from_bits(b));
        vm.sync_jit_ptrs();
        res.bits()
    }

    pub extern "C" fn jit_sub(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &*vm };
        vm.sub_values(Value::from_bits(a), Value::from_bits(b)).bits()
    }

    pub extern "C" fn jit_mul(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &*vm };
        vm.mul_values(Value::from_bits(a), Value::from_bits(b)).bits()
    }

    pub extern "C" fn jit_div(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &*vm };
        vm.div_values(Value::from_bits(a), Value::from_bits(b)).bits()
    }

    pub extern "C" fn jit_mod(vm: *mut Vm, a: u64, b: u64) -> u64 {
        let vm = unsafe { &*vm };
        vm.mod_values(Value::from_bits(a), Value::from_bits(b)).bits()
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

    pub extern "C" fn jit_to_f64(vm: *mut Vm, a: u64) -> f64 {
        let vm = unsafe { &*vm };
        vm.to_number(Value::from_bits(a))
    }

    pub extern "C" fn jit_get_global(vm: *mut Vm, atom: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let atom = Atom(atom);
        if let Some(v) = vm.get_global(atom) {
            return v.bits();
        }
        if let Some((v, _, _)) = vm.heap.get_prop_chain(vm.global_obj, atom) {
            return v.bits();
        }
        let name = vm.interner.resolve(atom).to_owned();
        let err = vm.throw_reference_error(format!("{name} is not defined"));
        vm.sync_jit_ptrs();
        fail(vm, err)
    }

    pub extern "C" fn jit_set_global(vm: *mut Vm, atom: u32, val: u64) {
        let vm = unsafe { &mut *vm };
        vm.set_global(Atom(atom), Value::from_bits(val));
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
        match vm.get_elem(Value::from_bits(obj), Value::from_bits(key)) {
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
        match vm.set_elem(Value::from_bits(obj), Value::from_bits(key), Value::from_bits(val)) {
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

    pub extern "C" fn jit_get_length(vm: *mut Vm, obj: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = Value::from_bits(obj);
        let res = if let Some(oid) = v.as_obj_id() {
            let o = vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Array {
                Ok(vm.heap.array_len_value(o.extra as usize))
            } else if let Some(acc) = vm.find_accessor(oid, atoms::LENGTH) {
                if let Some(getter) = acc.getter {
                    vm.call_value(getter, v, &[])
                } else {
                    Ok(Value::UNDEFINED)
                }
            } else if let Some((x, _, _)) = vm.heap.get_prop_chain(oid, atoms::LENGTH) {
                Ok(x)
            } else if o.kind == ObjKind::Closure {
                let cidx = vm.heap.closures[o.extra as usize].chunk_idx as usize;
                Ok(Value::from_int(vm.program.chunks[cidx].param_count as i32))
            } else {
                Ok(Value::UNDEFINED)
            }
        } else if let Some(sid) = v.as_str_id() {
            Ok(Value::from_int(vm.heap.str_ref(sid).encode_utf16().count() as i32))
        } else {
            vm.get_prim_prop(v, atoms::LENGTH)
        };
        vm.sync_jit_ptrs();
        match res {
            Ok(out) => out.bits(),
            Err(e) => fail(vm, e),
        }
    }

    pub extern "C" fn jit_load_const(vm: *mut Vm, chunk_idx: u32, const_idx: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let val = match &vm.program.chunks[chunk_idx as usize].consts[const_idx as usize] {
            Constant::Float(f) => Value::from_f64(*f),
            Constant::Str(s) => {
                let s_clone = s.clone();
                Value::from_str_id(vm.heap.alloc_str(&s_clone))
            }
            Constant::RegExp(p, f) => {
                let pat = p.clone();
                let fl = f.clone();
                Value::from_obj_id(vm.heap.alloc_regexp(pat, fl))
            }
            Constant::Func(fi) => Value::from_int(*fi as i32),
        };
        vm.sync_jit_ptrs();
        val.bits()
    }

    pub extern "C" fn jit_new_object(vm: *mut Vm) -> u64 {
        let vm = unsafe { &mut *vm };
        let id = vm.heap.alloc_plain_obj();
        vm.sync_jit_ptrs();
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
        vm.sync_jit_ptrs();
        Value::from_obj_id(id).bits()
    }

    pub extern "C" fn jit_new_array(vm: *mut Vm, vals_ptr: *const u64, len: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let elems = if len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) }.to_vec()
        };
        let id = vm.heap.alloc_array(elems);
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
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        match vm.call_value(Value::from_bits(callee), Value::from_bits(this_val), args) {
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
        let args = if argc == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(args_ptr as *const Value, argc as usize) }
        };
        match vm.construct_value(Value::from_bits(callee), args) {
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
        let mut out = String::new();
        for &v in slice {
            out.push_str(&vm.val_to_rust_string(v));
        }
        let sid = vm.heap.alloc_string(out);
        vm.sync_jit_ptrs();
        Value::from_str_id(sid).bits()
    }

    pub extern "C" fn jit_typeof(vm: *mut Vm, val: u64) -> u64 {
        let vm = unsafe { &mut *vm };
        let v = vm.js_typeof(Value::from_bits(val));
        vm.sync_jit_ptrs();
        v.bits()
    }

    pub extern "C" fn jit_create_closure(vm: *mut Vm, target_chunk: u32) -> u64 {
        let vm = unsafe { &mut *vm };
        let oid = vm.heap.alloc_closure(target_chunk, Vec::new());
        if !vm.program.chunks[target_chunk as usize].is_arrow {
            let proto = vm.heap.alloc_plain_obj();
            vm.heap.set_own_prop(proto, atoms::CONSTRUCTOR, Value::from_obj_id(oid));
            vm.heap.set_own_prop(oid, atoms::PROTOTYPE, Value::from_obj_id(proto));
        }
        vm.sync_jit_ptrs();
        Value::from_obj_id(oid).bits()
    }
}

// ---------- Stack-allocated key formatters & VM native helpers ----------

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
    let iter = vm.heap.alloc_iter(IterKind::Array(aid));
    Ok(Value::from_obj_id(iter))
}

fn guarded_object_define_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    if let (Some(oid), Some(doid)) = (obj.as_obj_id(), desc.as_obj_id()) {
        let target_obj = vm.heap.objects[oid as usize];
        if target_obj.kind == ObjKind::Array && !key.is_sym() {
            let ks = vm.val_to_rust_string(key);
            let has_get_or_set = vm.heap.get_prop_chain(doid, atoms::GET).is_some()
                || vm.heap.get_prop_chain(doid, atoms::SET_FN).is_some();
            if !has_get_or_set {
                if ks == "length" {
                    if let Some((val, _, _)) = vm.heap.get_prop_chain(doid, atoms::VALUE) {
                        vm.set_array_length(oid, val)?;
                    }
                    return Ok(obj);
                }
                if let Some(idx) = parse_canonical_array_index(&ks) {
                    if (idx as usize) >= MAX_DENSE_ARRAY_LEN {
                        let atom = vm.interner.intern(&ks);
                        let exists = vm.heap.get_own_prop(oid, atom).is_some()
                            || vm.heap.accessors.contains_key(&(oid, atom));
                        if !exists && (target_obj.flags & FLAG_NON_EXTENSIBLE) != 0 {
                            return Err(vm.throw_type_error(format!(
                                "Cannot define property {ks}, object is not extensible"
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
                s == "length"
                    || parse_canonical_array_index(s)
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
            return Ok(Value::from_obj_id(oid));
        }
    }
    if let Some(orig) = vm.orig_array_ctor {
        return orig(vm, this, args);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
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
        vm.jit_attempted.push(false);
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
}

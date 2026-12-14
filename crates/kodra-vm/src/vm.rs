use crate::builtins;
use crate::gc::INITIAL_GC_THRESHOLD;
use crate::heap::{
    map_key_hash, ArrayHeader, Heap, IterKind, JsObject, ObjKind, PromiseData, PromiseState,
    UpvalueState, NO_EXTRA,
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
        };
        builtins::install_builtins(&mut vm);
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
        let ast = kodra_parser::parse(src, &mut self.interner).map_err(|e| RuntimeError {
            message: e.to_string(),
            thrown: Value::UNDEFINED,
        })?;
        let compiled = kodra_bytecode::compile(&ast, &mut self.interner).map_err(|e| RuntimeError {
            message: e.to_string(),
            thrown: Value::UNDEFINED,
        })?;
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
                return Ok(Value::from_int(self.heap.arrays[extra as usize].len() as i32));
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
            if let Some((v, _, _)) = self.heap.get_prop_chain(self.heap.string_proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_number() {
            if let Some((v, _, _)) = self.heap.get_prop_chain(self.heap.number_proto, atom) {
                return Ok(v);
            }
            return Ok(Value::UNDEFINED);
        }
        if val.is_bool() {
            if let Some((v, _, _)) = self.heap.get_prop_chain(self.heap.object_proto, atom) {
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
        let ic = self.program.chunks[chunk_idx].prop_ics[ic_idx];
        let obj_shape = self.heap.objects[oid as usize].shape;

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

        let atom = ic.atom;
        // Check setter accessor
        if let Some(acc) = self.find_accessor(oid, atom) {
            if let Some(setter) = acc.setter {
                self.call_value(setter, obj_val, &[val])?;
                return Ok(());
            }
        }

        // Special `array.length = n`
        if atom == atoms::LENGTH && self.heap.objects[oid as usize].kind == ObjKind::Array {
            let new_len = self.to_i32(val).max(0) as usize;
            let extra = self.heap.objects[oid as usize].extra as usize;
            self.heap.arrays[extra].resize(new_len, Value::UNDEFINED);
            self.heap.sync_array_header(extra);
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
        if let Some(oid) = obj_val.as_obj_id() {
            let obj = self.heap.objects[oid as usize];
            if obj.kind == ObjKind::Array {
                if let Some(idx) = key_val.as_int() {
                    if idx >= 0 {
                        let arr = &self.heap.arrays[obj.extra as usize];
                        return Ok(arr.get(idx as usize).copied().unwrap_or(Value::UNDEFINED));
                    }
                } else if let Some(f) = key_val.as_f64() {
                    if f >= 0.0 && f.fract() == 0.0 && f < (u32::MAX as f64) {
                        let arr = &self.heap.arrays[obj.extra as usize];
                        return Ok(arr.get(f as usize).copied().unwrap_or(Value::UNDEFINED));
                    }
                }
            }
            let key_str = self.val_to_rust_string(key_val);
            if obj.kind == ObjKind::Array {
                if let Ok(idx) = key_str.parse::<usize>() {
                    let arr = &self.heap.arrays[obj.extra as usize];
                    return Ok(arr.get(idx).copied().unwrap_or(Value::UNDEFINED));
                }
            }
            let atom = self.interner.intern(&key_str);
            if atom == atoms::LENGTH && obj.kind == ObjKind::Array {
                return Ok(Value::from_int(self.heap.arrays[obj.extra as usize].len() as i32));
            }
            if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atom) {
                return Ok(v);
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
            let atom = self.interner.intern(&key_str);
            return self.get_prim_prop(obj_val, atom);
        }
        if obj_val.is_nullish() {
            return Err(self.throw_type_error("Cannot read properties of null/undefined"));
        }
        Ok(Value::UNDEFINED)
    }

    pub fn set_elem(&mut self, obj_val: Value, key_val: Value, val: Value) -> Result<(), Value> {
        let Some(oid) = obj_val.as_obj_id() else {
            return Err(self.throw_type_error("Cannot set element on non-object"));
        };
        let obj = self.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            if let Some(idx) = key_val.as_int() {
                if idx >= 0 {
                    let arr = &mut self.heap.arrays[obj.extra as usize];
                    let u = idx as usize;
                    if u >= arr.len() {
                        arr.resize(u + 1, Value::UNDEFINED);
                        self.heap.sync_array_header(obj.extra as usize);
                    } else {
                        arr[u] = val;
                        return Ok(());
                    }
                    self.heap.arrays[obj.extra as usize][u] = val;
                    return Ok(());
                }
            }
        }
        let key_str = self.val_to_rust_string(key_val);
        if obj.kind == ObjKind::Array {
            if let Ok(u) = key_str.parse::<usize>() {
                let arr = &mut self.heap.arrays[obj.extra as usize];
                if u >= arr.len() {
                    arr.resize(u + 1, Value::UNDEFINED);
                    self.heap.sync_array_header(obj.extra as usize);
                }
                self.heap.arrays[obj.extra as usize][u] = val;
                return Ok(());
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
        if self.heap.alloc_since_gc >= self.gc_threshold {
            self.maybe_collect_garbage_cold();
        }

        let handler_mark = self.handlers.len();
        let res = self.exec_loop(closure_obj, chunk_idx, base, this_val);

        self.active_frames.pop();
        self.handlers.truncate(handler_mark);
        self.close_upvalues_from(base);
        self.reg_top = prev_top;
        self.call_depth -= 1;
        res
    }

    fn exec_loop(
        &mut self,
        closure_obj: u32,
        chunk_idx: usize,
        base: usize,
        this_val: Value,
    ) -> Result<Value, Value> {
        let mut pc: usize = 0;
        let cid = self.heap.objects[closure_obj as usize].extra as usize;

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
                    let arr = self.heap.alloc_array(Vec::new());
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(arr);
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
                    self.regs[base + ins.dst as usize] = self.add_values(a, b);
                }
                Op::Sub => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = self.sub_values(a, b);
                }
                Op::Mul => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = self.mul_values(a, b);
                }
                Op::Div => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = self.div_values(a, b);
                }
                Op::Mod => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = self.mod_values(a, b);
                }
                Op::Pow => {
                    let a = self.to_number(self.regs[base + ins.a as usize]);
                    let b = self.to_number(self.regs[base + ins.b as usize]);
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
                        self.regs[base + ins.dst as usize] = self.add_values(a, Value::from_int(imm));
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
                        self.regs[r] = Value::from_f64(self.to_number(v) + 1.0);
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
                        self.regs[r] = Value::from_f64(self.to_number(v) - 1.0);
                    }
                }
                Op::BitAnd => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]);
                    let b = self.to_i32(self.regs[base + ins.b as usize]);
                    self.regs[base + ins.dst as usize] = Value::from_int(a & b);
                }
                Op::BitOr => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]);
                    let b = self.to_i32(self.regs[base + ins.b as usize]);
                    self.regs[base + ins.dst as usize] = Value::from_int(a | b);
                }
                Op::BitXor => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]);
                    let b = self.to_i32(self.regs[base + ins.b as usize]);
                    self.regs[base + ins.dst as usize] = Value::from_int(a ^ b);
                }
                Op::Shl => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]);
                    let b = (self.to_i32(self.regs[base + ins.b as usize]) as u32) & 0x1F;
                    self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shl(b));
                }
                Op::Shr => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]);
                    let b = (self.to_i32(self.regs[base + ins.b as usize]) as u32) & 0x1F;
                    self.regs[base + ins.dst as usize] = Value::from_int(a.wrapping_shr(b));
                }
                Op::Ushr => {
                    let a = self.to_i32(self.regs[base + ins.a as usize]) as u32;
                    let b = (self.to_i32(self.regs[base + ins.b as usize]) as u32) & 0x1F;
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
                        self.regs[base + ins.dst as usize] = Value::from_f64(-self.to_number(v));
                    }
                }
                Op::ToNumber => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = Value::from_number(self.to_number(v));
                }
                Op::Not => {
                    let v = self.regs[base + ins.a as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(!self.is_truthy(v));
                }
                Op::BitNot => {
                    let i = self.to_i32(self.regs[base + ins.a as usize]);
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
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.lt_values(a, b));
                }
                Op::Lte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.lte_values(a, b));
                }
                Op::Gt => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.lt_values(b, a));
                }
                Op::Gte => {
                    let a = self.regs[base + ins.a as usize];
                    let b = self.regs[base + ins.b as usize];
                    self.regs[base + ins.dst as usize] = Value::from_bool(self.lte_values(b, a));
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
                    let key_str = self.val_to_rust_string(key_val);
                    let mut found = false;
                    if self.heap.objects[oid as usize].kind == ObjKind::Array {
                        if let Ok(idx) = key_str.parse::<usize>() {
                            let extra = self.heap.objects[oid as usize].extra as usize;
                            found = idx < self.heap.arrays[extra].len();
                        }
                    }
                    if !found {
                        let atom = self.interner.intern(&key_str);
                        found = self.heap.get_prop_chain(oid, atom).is_some();
                    }
                    self.regs[base + ins.dst as usize] = Value::from_bool(found);
                }
                Op::Instanceof => {
                    let lhs = self.regs[base + ins.a as usize];
                    let rhs = self.regs[base + ins.b as usize];
                    let mut result = false;
                    if let (Some(loid), Some(roid)) = (lhs.as_obj_id(), rhs.as_obj_id()) {
                        if let Some(target_proto) = self
                            .heap
                            .get_own_prop(roid, atoms::PROTOTYPE)
                            .and_then(Value::as_obj_id)
                        {
                            let mut cur = self.heap.get_proto(loid);
                            let mut depth = 0;
                            while cur != INVALID_OBJ && depth < 64 {
                                if cur == target_proto {
                                    result = true;
                                    break;
                                }
                                cur = self.heap.get_proto(cur);
                                depth += 1;
                            }
                        }
                    }
                    self.regs[base + ins.dst as usize] = Value::from_bool(result);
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
                    if !self.lt_values(l, r) {
                        pc = ins.b as usize;
                    }
                }
                Op::LteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !self.lte_values(l, r) {
                        pc = ins.b as usize;
                    }
                }
                Op::GtJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !self.lt_values(r, l) {
                        pc = ins.b as usize;
                    }
                }
                Op::GteJumpFalse => {
                    let l = self.regs[base + ins.dst as usize];
                    let r = self.regs[base + ins.a as usize];
                    if !self.lte_values(r, l) {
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
                    let items = try_or_throw!(self.collect_iterable(src));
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
                        let shape_id = self.heap.objects[soid as usize].shape;
                        let keys = self.heap.shapes.get(shape_id).prop_order.clone();
                        for (slot, k) in keys.into_iter().enumerate() {
                            let v = self.heap.get_slot(soid, slot as u16);
                            self.heap.set_own_prop(doid, k, v);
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
                    try_or_throw!(self.set_elem(obj, key, val));
                }
                Op::DeleteProp => {
                    let obj = self.regs[base + ins.a as usize];
                    let atom = self.program.chunks[chunk_idx].prop_ics[ins.b as usize].atom;
                    let ok = if let Some(oid) = obj.as_obj_id() {
                        self.note_proto_mutation(oid);
                        self.heap.delete_own_prop(oid, atom)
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
                    if let Some(oid) = obj.as_obj_id() {
                        let k = self.val_to_rust_string(key);
                        let atom = self.interner.intern(&k);
                        self.heap.delete_own_prop(oid, atom);
                    }
                    self.regs[base + ins.dst as usize] = Value::TRUE;
                }
                Op::GetLength => {
                    let obj = self.regs[base + ins.a as usize];
                    let val = if let Some(oid) = obj.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        if o.kind == ObjKind::Array {
                            Value::from_int(self.heap.arrays[o.extra as usize].len() as i32)
                        } else if let Some((v, _, _)) = self.heap.get_prop_chain(oid, atoms::LENGTH) {
                            v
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
                    let args = try_or_throw!(self.collect_iterable(args_val));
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
                    let args = try_or_throw!(self.collect_iterable(args_val));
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
                                    let s = self.interner.resolve(atom).to_owned();
                                    let sid = self.heap.alloc_str(&s);
                                    keys.push(Value::from_str_id(sid));
                                }
                            }
                            cur = self.heap.get_proto(cur);
                            depth += 1;
                        }
                    }
                    let arr = self.heap.alloc_array(keys);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(arr);
                }
                Op::IterInit => {
                    let iterable = self.regs[base + ins.a as usize];
                    let kind = if let Some(oid) = iterable.as_obj_id() {
                        let o = self.heap.objects[oid as usize];
                        match o.kind {
                            ObjKind::Array => IterKind::Array(o.extra),
                            ObjKind::Map => IterKind::Map(o.extra),
                            ObjKind::Set => IterKind::Set(o.extra),
                            _ => IterKind::Empty,
                        }
                    } else if let Some(sid) = iterable.as_str_id() {
                        IterKind::String(sid)
                    } else {
                        let err = self.throw_type_error("Value is not iterable");
                        if let Some(next_pc) = self.unwind_local(err) {
                            pc = next_pc;
                            continue;
                        }
                        return Err(err);
                    };
                    let obj = self.heap.alloc_iter(kind);
                    self.regs[base + ins.dst as usize] = Value::from_obj_id(obj);
                }
                Op::IterNext => {
                    let iter_obj = self.regs[base + ins.a as usize].as_obj_id().unwrap();
                    let iter_id = self.heap.objects[iter_obj as usize].extra as usize;
                    let (val, done) = self.step_iterator(iter_id);
                    self.regs[base + ins.dst as usize] = val;
                    self.regs[base + ins.b as usize] = Value::from_bool(done);
                }
                Op::ConcatStr => {
                    let start = base + ins.a as usize;
                    let count = ins.b as usize;
                    let mut out = String::new();
                    for i in 0..count {
                        let v = self.regs[start + i];
                        out.push_str(&self.val_to_rust_string(v));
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

    pub fn collect_iterable(&mut self, val: Value) -> Result<Vec<Value>, Value> {
        if let Some(oid) = val.as_obj_id() {
            let o = self.heap.objects[oid as usize];
            match o.kind {
                ObjKind::Array => return Ok(self.heap.arrays[o.extra as usize].clone()),
                ObjKind::Set => {
                    let s = &self.heap.sets[o.extra as usize];
                    return Ok(s.items.iter().copied().filter(|&v| v != Value::EMPTY).collect());
                }
                ObjKind::Map => {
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
                _ => {
                    // Array-like `{ length: N }`
                    if let Some((len_v, _, _)) = self.heap.get_prop_chain(oid, atoms::LENGTH) {
                        let len = self.to_i32(len_v).max(0) as usize;
                        let mut out = Vec::with_capacity(len);
                        for i in 0..len {
                            out.push(self.get_elem(val, Value::from_int(i as i32))?);
                        }
                        return Ok(out);
                    }
                }
            }
        }
        if let Some(sid) = val.as_str_id() {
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
                let arr = &self.heap.arrays[aid as usize];
                if idx < arr.len() {
                    let v = arr[idx];
                    self.heap.iters[iter_id].index = idx + 1;
                    (v, false)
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
                Ok(Value::from_int(vm.heap.arrays[o.extra as usize].len() as i32))
            } else {
                Ok(vm.heap.get_prop_chain(oid, atoms::LENGTH).map(|(x, _, _)| x).unwrap_or(Value::UNDEFINED))
            }
        } else if let Some(sid) = v.as_str_id() {
            Ok(Value::from_int(vm.heap.str_ref(sid).encode_utf16().count() as i32))
        } else {
            vm.get_prim_prop(v, atoms::LENGTH)
        };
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

// Keep `PropIc` imported cleanly
#[allow(dead_code)]
fn _use_prop_ic(_: PropIc) {}
#[allow(dead_code)]
fn _use_map_hash(h: &Heap, v: Value) -> u64 {
    map_key_hash(h, v)
}

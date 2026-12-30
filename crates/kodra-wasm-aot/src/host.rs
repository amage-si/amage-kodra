//! Ready-to-use Wasmtime 51 Host Linker & Runtime (`WasmDynamicRuntime` / `WasmHostRuntime`)
//! backing the `"kodra"` Dynamic Host ABI with a live [`kodra_vm::Vm`].

use crate::dynamic_emit::{KODRA_HOST_MODULE, KODRA_MEMORY_EXPORT, KODRA_SP_EXPORT};
use crate::emit::{CompileMode, DynamicCompileOptions, ExportedFunctionInfo, WasmCompileReport};
use crate::compile_program_dynamic;
use kodra_ast::{atoms, Atom};
use kodra_vm::heap::{NativeFnPtr, FLAG_FROZEN, FLAG_SEALED};
use kodra_vm::sandbox::{SandboxConfig, TerminationReason};
use kodra_vm::shape::INVALID_OBJ;
use kodra_vm::{jit_helpers, ObjKind, RuntimeError, Value, Vm, JIT_EXCEPTION_BITS};
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::{Deref, DerefMut};
use wasmtime::{
    format_err, Caller, Config, Engine, Instance, Linker, Module, Store, StoreLimits,
    StoreLimitsBuilder, Trap, Val,
};

/// Marker error message used when a void-returning `"kodra"` host import raises a JS exception
/// (the actual JS error value is stored in `vm.pending_exception_bits`).
const KODRA_JS_EXCEPTION_TRAP: &str = "__kodra_js_exception__";

/// Alias for [`WasmDynamicRuntime`].
pub type WasmHostRuntime = WasmDynamicRuntime;

/// Complete list of `"kodra"` host import function names registered by [`link_kodra_host`].
pub const KODRA_HOST_IMPORTS: &[&str] = &[
    "add",
    "sub",
    "mul",
    "div",
    "mod",
    "pow",
    "lt",
    "lte",
    "eq",
    "strict_eq",
    "is_truthy",
    "to_number",
    "typeof",
    "typeof_global",
    "load_const",
    "get_global",
    "set_global",
    "get_prop",
    "set_prop",
    "define_prop",
    "define_method",
    "define_computed_prop",
    "delete_prop",
    "get_elem",
    "set_elem",
    "delete_elem",
    "get_length",
    "new_object",
    "new_object_literal",
    "new_array",
    "array_push",
    "array_spread",
    "object_spread",
    "call",
    "call_spread",
    "construct",
    "construct_spread",
    "concat_str",
    "create_closure",
    "for_in_keys",
    "iter_init",
    "iter_next",
    "iter_close",
    "in_op",
    "instanceof",
    "require_object_coercible",
    "throw",
    "throw_stack_overflow",
];

/// An instantiated WebAssembly module bound to a `wasmtime::Store<Vm>`.
#[derive(Clone)]
pub struct WasmModuleInstance {
    pub instance: Instance,
    pub exports: FxHashMap<String, ExportedFunctionInfo>,
    pub mode: CompileMode,
    pub wasm_size: usize,
}

impl WasmModuleInstance {
    pub fn has_export(&self, name: &str) -> bool {
        self.exports.contains_key(name)
    }

    pub fn export_info(&self, name: &str) -> Option<&ExportedFunctionInfo> {
        self.exports.get(name)
    }
}

/// Store data abstraction allowing both `Store<Vm>` and `Store<WasmSandboxState>`
/// to share the exact same `"kodra"` Dynamic Host ABI linker and call path.
pub trait HasVm: 'static {
    fn vm(&self) -> &Vm;
    fn vm_mut(&mut self) -> &mut Vm;
}

impl HasVm for Vm {
    #[inline]
    fn vm(&self) -> &Vm {
        self
    }

    #[inline]
    fn vm_mut(&mut self) -> &mut Vm {
        self
    }
}

/// Hard Wasmtime 51 sandbox limits (`StoreLimits`, `fuel`, `epoch_interruption`) combined with
/// optional [`kodra_vm::SandboxConfig`] propagated onto the embedded [`kodra_vm::Vm`].
#[derive(Debug, Clone)]
pub struct WasmSandboxLimits {
    /// Hard cap on guest Wasm linear memory in bytes (enforced by `wasmtime::StoreLimits`).
    pub max_memory_bytes: usize,
    /// Hard cap on guest Wasm table elements (enforced by `wasmtime::StoreLimits`).
    pub max_table_elements: u32,
    /// Deterministic Wasm instruction fuel budget (`Config::consume_fuel(true)`).
    pub fuel: Option<u64>,
    /// Cooperative epoch deadline (`Config::epoch_interruption(true)` + `increment_epoch()`).
    pub epoch_deadline: Option<u64>,
    /// Optional JS VM sandbox policy applied to the embedded [`kodra_vm::Vm`].
    pub vm_sandbox: Option<SandboxConfig>,
}

impl Default for WasmSandboxLimits {
    fn default() -> Self {
        Self {
            max_memory_bytes: 16 * 1024 * 1024,
            max_table_elements: 10_000,
            fuel: Some(50_000_000),
            epoch_deadline: None,
            vm_sandbox: Some(SandboxConfig::convex_default()),
        }
    }
}

impl WasmSandboxLimits {
    /// Serverless isolate preset (16 MiB Wasm linear memory, 10k table elements,
    /// 50M Wasm fuel ticks, epoch interruption ready, plus `SandboxConfig::convex_default()`).
    pub fn convex_default() -> Self {
        Self {
            max_memory_bytes: 16 * 1024 * 1024,
            max_table_elements: 10_000,
            fuel: Some(50_000_000),
            epoch_deadline: Some(1),
            vm_sandbox: Some(SandboxConfig::convex_default()),
        }
    }
}

/// Wasmtime store payload pairing a live [`kodra_vm::Vm`] with [`wasmtime::StoreLimits`].
pub struct WasmSandboxState {
    pub vm: Vm,
    limits: StoreLimits,
}

impl WasmSandboxState {
    #[inline]
    pub fn limits(&self) -> &StoreLimits {
        &self.limits
    }
}

impl HasVm for WasmSandboxState {
    #[inline]
    fn vm(&self) -> &Vm {
        &self.vm
    }

    #[inline]
    fn vm_mut(&mut self) -> &mut Vm {
        &mut self.vm
    }
}

impl Deref for WasmSandboxState {
    type Target = Vm;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.vm
    }
}

impl DerefMut for WasmSandboxState {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.vm
    }
}

/// Hardened Wasmtime 51 runtime with `StoreLimits`, deterministic `fuel`, `epoch_interruption`,
/// and automatic [`kodra_vm::SandboxConfig`] propagation to the embedded [`kodra_vm::Vm`].
pub struct WasmSandboxedRuntime {
    engine: Engine,
    linker: Linker<WasmSandboxState>,
    limits: WasmSandboxLimits,
}

impl WasmSandboxedRuntime {
    /// Build a sandboxed Wasmtime 51 runtime enforcing `limits`.
    pub fn new(limits: WasmSandboxLimits) -> wasmtime::Result<Self> {
        let mut cfg = Config::new();
        if limits.fuel.is_some() {
            cfg.consume_fuel(true);
        }
        if limits.epoch_deadline.is_some() {
            cfg.epoch_interruption(true);
        }
        let engine = Engine::new(&cfg)?;
        let mut linker = Linker::new(&engine);
        link_kodra_host_for(&mut linker)?;
        Ok(Self {
            engine,
            linker,
            limits,
        })
    }

    #[inline]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    #[inline]
    pub fn linker(&self) -> &Linker<WasmSandboxState> {
        &self.linker
    }

    #[inline]
    pub fn linker_mut(&mut self) -> &mut Linker<WasmSandboxState> {
        &mut self.linker
    }

    #[inline]
    pub fn limits(&self) -> &WasmSandboxLimits {
        &self.limits
    }

    /// Advance the engine's epoch counter (safe to call from a watchdog thread to interrupt guests).
    #[inline]
    pub fn increment_epoch(&self) {
        self.engine.increment_epoch();
    }

    /// Wrap a [`kodra_vm::Vm`] in a sandboxed `Store<WasmSandboxState>` enforcing `StoreLimits`,
    /// `fuel`, `epoch_deadline`, and `vm_sandbox`.
    pub fn new_store(&self, mut vm: Vm) -> wasmtime::Result<Store<WasmSandboxState>> {
        if let Some(ref vm_cfg) = self.limits.vm_sandbox {
            vm.configure_sandbox(vm_cfg.clone());
        }
        let store_limits = StoreLimitsBuilder::new()
            .memory_size(self.limits.max_memory_bytes)
            .table_elements(self.limits.max_table_elements as usize)
            .instances(16)
            .memories(4)
            .tables(4)
            .build();
        let mut store = Store::new(
            &self.engine,
            WasmSandboxState {
                vm,
                limits: store_limits,
            },
        );
        store.limiter(|s| &mut s.limits);
        if let Some(fuel) = self.limits.fuel {
            store.set_fuel(fuel)?;
        }
        if let Some(deadline) = self.limits.epoch_deadline {
            store.set_epoch_deadline(deadline);
        }
        Ok(store)
    }

    /// Return remaining Wasm fuel in `store`, if fuel metering is enabled.
    #[inline]
    pub fn remaining_fuel(&self, store: &Store<WasmSandboxState>) -> Option<u64> {
        store.get_fuel().ok()
    }

    /// Set/refill Wasm fuel on `store`.
    #[inline]
    pub fn set_fuel(&self, store: &mut Store<WasmSandboxState>, fuel: u64) -> wasmtime::Result<()> {
        store.set_fuel(fuel)
    }

    /// Set the relative epoch deadline on `store`.
    #[inline]
    pub fn set_epoch_deadline(
        &self,
        store: &mut Store<WasmSandboxState>,
        ticks_beyond_current: u64,
    ) {
        store.set_epoch_deadline(ticks_beyond_current);
    }

    pub fn instantiate(
        &self,
        store: &mut Store<WasmSandboxState>,
        wasm_bytes: &[u8],
    ) -> wasmtime::Result<WasmModuleInstance> {
        instantiate_impl(&self.engine, &self.linker, store, wasm_bytes)
    }

    pub fn instantiate_report(
        &self,
        store: &mut Store<WasmSandboxState>,
        report: &WasmCompileReport,
    ) -> wasmtime::Result<WasmModuleInstance> {
        instantiate_report_impl(&self.engine, &self.linker, store, report)
    }

    pub fn compile_and_instantiate_js(
        &self,
        store: &mut Store<WasmSandboxState>,
        js_src: &str,
        run_top_level: bool,
    ) -> Result<(WasmCompileReport, WasmModuleInstance), RuntimeError> {
        self.compile_and_instantiate_js_with_options(
            store,
            js_src,
            run_top_level,
            DynamicCompileOptions::default(),
        )
    }

    pub fn compile_and_instantiate_js_with_options(
        &self,
        store: &mut Store<WasmSandboxState>,
        js_src: &str,
        run_top_level: bool,
        options: DynamicCompileOptions,
    ) -> Result<(WasmCompileReport, WasmModuleInstance), RuntimeError> {
        compile_and_instantiate_js_impl(
            &self.engine,
            &self.linker,
            store,
            js_src,
            run_top_level,
            options,
        )
    }

    pub fn call_fn(
        &self,
        store: &mut Store<WasmSandboxState>,
        inst: &WasmModuleInstance,
        name: &str,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, RuntimeError> {
        call_fn_impl(store, inst, name, this_val, args, self.limits.fuel)
    }
}

/// Ready-to-use Wasmtime 51 runtime with the full `"kodra"` Dynamic Host ABI pre-linked.
pub struct WasmDynamicRuntime {
    engine: Engine,
    linker: Linker<Vm>,
}

impl WasmDynamicRuntime {
    /// Create a new Wasmtime 51 runtime with all `"kodra"` host imports linked.
    pub fn new() -> wasmtime::Result<Self> {
        let engine = Engine::default();
        let mut linker = Linker::new(&engine);
        link_kodra_host(&mut linker)?;
        Ok(Self { engine, linker })
    }

    /// Create a hardened sandboxed runtime enforcing [`WasmSandboxLimits`].
    pub fn new_sandboxed(limits: WasmSandboxLimits) -> wasmtime::Result<WasmSandboxedRuntime> {
        WasmSandboxedRuntime::new(limits)
    }

    /// Create a runtime from a custom Wasmtime [`Engine`] configuration.
    pub fn with_engine(engine: Engine) -> wasmtime::Result<Self> {
        let mut linker = Linker::new(&engine);
        link_kodra_host(&mut linker)?;
        Ok(Self { engine, linker })
    }

    #[inline]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    #[inline]
    pub fn increment_epoch(&self) {
        self.engine.increment_epoch();
    }

    #[inline]
    pub fn linker(&self) -> &Linker<Vm> {
        &self.linker
    }

    #[inline]
    pub fn linker_mut(&mut self) -> &mut Linker<Vm> {
        &mut self.linker
    }

    /// Wrap a live [`kodra_vm::Vm`] inside a Wasmtime [`Store<Vm>`] for this engine.
    pub fn new_store(&self, vm: Vm) -> Store<Vm> {
        Store::new(&self.engine, vm)
    }

    /// Validate, compile, and instantiate a `.wasm` binary (either `DynamicHost` or `Standalone`)
    /// against `store`.
    pub fn instantiate(
        &self,
        store: &mut Store<Vm>,
        wasm_bytes: &[u8],
    ) -> wasmtime::Result<WasmModuleInstance> {
        instantiate_impl(&self.engine, &self.linker, store, wasm_bytes)
    }

    /// Instantiate a compiled [`WasmCompileReport`], preserving export metadata.
    pub fn instantiate_report(
        &self,
        store: &mut Store<Vm>,
        report: &WasmCompileReport,
    ) -> wasmtime::Result<WasmModuleInstance> {
        instantiate_report_impl(&self.engine, &self.linker, store, report)
    }

    /// End-to-end helper: parse & compile JavaScript source using `store`'s `Vm::interner`,
    /// install its chunks into `Vm::program` (and run top-level script setup if `run_top_level`),
    /// AOT-compile all eligible functions in `CompileMode::DynamicHost` with exact `chunk_idx`
    /// synchronization, and instantiate inside Wasmtime 51!
    pub fn compile_and_instantiate_js(
        &self,
        store: &mut Store<Vm>,
        js_src: &str,
        run_top_level: bool,
    ) -> Result<(WasmCompileReport, WasmModuleInstance), RuntimeError> {
        self.compile_and_instantiate_js_with_options(
            store,
            js_src,
            run_top_level,
            DynamicCompileOptions::default(),
        )
    }

    /// Same as [`Self::compile_and_instantiate_js`] with custom [`DynamicCompileOptions`].
    pub fn compile_and_instantiate_js_with_options(
        &self,
        store: &mut Store<Vm>,
        js_src: &str,
        run_top_level: bool,
        options: DynamicCompileOptions,
    ) -> Result<(WasmCompileReport, WasmModuleInstance), RuntimeError> {
        compile_and_instantiate_js_impl(
            &self.engine,
            &self.linker,
            store,
            js_src,
            run_top_level,
            options,
        )
    }

    /// Invoke an exported function on `inst` with `this_val` and `args`, automatically:
    /// - Padding missing arguments with `Value::UNDEFINED`.
    /// - Guarding `vm.jit_depth` so mark-sweep GC never sweeps values live in Wasm locals.
    /// - Saving/restoring `$sp` on trap/exception.
    /// - Translating `JIT_EXCEPTION_BITS` / `vm.pending_exception_bits` into `Err(RuntimeError)`.
    pub fn call_fn(
        &self,
        store: &mut Store<Vm>,
        inst: &WasmModuleInstance,
        name: &str,
        this_val: Value,
        args: &[Value],
    ) -> Result<Value, RuntimeError> {
        call_fn_impl(store, inst, name, this_val, args, None)
    }
}

fn instantiate_impl<T: HasVm>(
    engine: &Engine,
    linker: &Linker<T>,
    store: &mut Store<T>,
    wasm_bytes: &[u8],
) -> wasmtime::Result<WasmModuleInstance> {
    let module = Module::new(engine, wasm_bytes)?;
    let instance = linker.instantiate(&mut *store, &module)?;
    let is_dynamic = instance.get_global(&mut *store, KODRA_SP_EXPORT).is_some();
    Ok(WasmModuleInstance {
        instance,
        exports: FxHashMap::default(),
        mode: if is_dynamic {
            CompileMode::DynamicHost
        } else {
            CompileMode::Standalone
        },
        wasm_size: wasm_bytes.len(),
    })
}

fn instantiate_report_impl<T: HasVm>(
    engine: &Engine,
    linker: &Linker<T>,
    store: &mut Store<T>,
    report: &WasmCompileReport,
) -> wasmtime::Result<WasmModuleInstance> {
    let module = Module::new(engine, &report.wasm_bytes)?;
    let instance = linker.instantiate(&mut *store, &module)?;
    let mut exports = FxHashMap::default();
    for info in &report.exports {
        exports.insert(info.name.clone(), info.clone());
    }
    Ok(WasmModuleInstance {
        instance,
        exports,
        mode: report.mode,
        wasm_size: report.wasm_bytes.len(),
    })
}

fn compile_and_instantiate_js_impl<T: HasVm>(
    engine: &Engine,
    linker: &Linker<T>,
    store: &mut Store<T>,
    js_src: &str,
    run_top_level: bool,
    mut options: DynamicCompileOptions,
) -> Result<(WasmCompileReport, WasmModuleInstance), RuntimeError> {
    let vm = store.data_mut().vm_mut();
    let ast = match kodra_parser::parse(js_src, &mut vm.interner) {
        Ok(ast) => ast,
        Err(e) if e.message.contains("export declaration") => {
            // Support ES-module `export function` / `export const` sources even when
            // `kodra_parser::parse` enforces strict Script-goal syntax.
            let stripped = strip_top_level_exports(js_src);
            kodra_parser::parse(&stripped, &mut vm.interner).map_err(|e2| {
                let msg = e2.to_string();
                let thrown = vm.throw_syntax_error(msg.clone());
                RuntimeError::simple(msg, thrown)
            })?
        }
        Err(e) => {
            let msg = e.to_string();
            let thrown = vm.throw_syntax_error(msg.clone());
            return Err(RuntimeError::simple(msg, thrown));
        }
    };
    let compiled = kodra_bytecode::compile(&ast, &mut vm.interner).map_err(|e| {
        let msg = e.to_string();
        let thrown = vm.throw_syntax_error(msg.clone());
        RuntimeError::simple(msg, thrown)
    })?;

    let base_chunk = vm.program.chunks.len() as u32;
    if run_top_level {
        vm.run_program(compiled.clone())?;
    } else {
        // Register chunks cleanly by executing an empty chunk-0 stub so `jit_attempted`
        // stays synchronized with `vm.program.chunks`.
        let mut stub_prog = compiled.clone();
        if let Some(script_chunk) = stub_prog.chunks.first_mut() {
            let shared = std::sync::Arc::make_mut(&mut script_chunk.shared);
            shared.code = vec![kodra_bytecode::Instr::new(
                kodra_bytecode::Op::ReturnUndefined,
                0,
                0,
                0,
            )]
            .into_boxed_slice();
        }
        vm.run_program(stub_prog)?;
    }

    options.chunk_idx_offset = base_chunk;
    let report = compile_program_dynamic(&compiled, &vm.interner, options).map_err(|e| {
        let msg = format!("Wasm AOT compilation error: {e}");
        let thrown = vm.throw_type_error(msg.clone());
        RuntimeError::simple(msg, thrown)
    })?;

    let inst = instantiate_report_impl(engine, linker, store, &report).map_err(|e| {
        let msg = format!("Wasmtime instantiation error: {e}");
        let thrown = store.data_mut().vm_mut().throw_type_error(msg.clone());
        RuntimeError::simple(msg, thrown)
    })?;

    Ok((report, inst))
}

fn call_fn_impl<T: HasVm>(
    store: &mut Store<T>,
    inst: &WasmModuleInstance,
    name: &str,
    this_val: Value,
    args: &[Value],
    configured_fuel: Option<u64>,
) -> Result<Value, RuntimeError> {
    let Some(func) = inst.instance.get_func(&mut *store, name) else {
        let msg = format!("Wasm export '{name}' not found");
        let thrown = store.data_mut().vm_mut().throw_reference_error(msg.clone());
        return Err(RuntimeError::simple(msg, thrown));
    };

    let wasm_arity = func.ty(&*store).params().len();
    let has_this_param = inst
        .exports
        .get(name)
        .map(|e| e.has_this_param)
        .unwrap_or(inst.mode == CompileMode::DynamicHost);

    let mut stack_args = [Val::I64(Value::UNDEFINED.bits() as i64); 16];
    let mut heap_args: Vec<Val> = Vec::new();
    let wasm_args: &mut [Val] = if wasm_arity <= 16 {
        &mut stack_args[..wasm_arity]
    } else {
        heap_args.resize(wasm_arity, Val::I64(Value::UNDEFINED.bits() as i64));
        &mut heap_args[..]
    };

    if has_this_param && wasm_arity > 0 {
        wasm_args[0] = Val::I64(this_val.bits() as i64);
        for (i, slot) in wasm_args[1..].iter_mut().enumerate() {
            let v = args.get(i).copied().unwrap_or(Value::UNDEFINED);
            *slot = Val::I64(v.bits() as i64);
        }
    } else {
        for (i, slot) in wasm_args.iter_mut().enumerate() {
            let v = args.get(i).copied().unwrap_or(Value::UNDEFINED);
            *slot = Val::I64(v.bits() as i64);
        }
    }

    let sp_global = inst.instance.get_global(&mut *store, KODRA_SP_EXPORT);
    let saved_sp = sp_global.as_ref().map(|g| g.get(&mut *store));

    // Guard GC while Wasm locals hold live NaN-boxed handles!
    store.data_mut().vm_mut().jit_depth += 1;
    let mut results = [Val::I64(0)];
    let call_res = func.call(&mut *store, wasm_args, &mut results);
    store.data_mut().vm_mut().jit_depth -= 1;

    match call_res {
        Ok(()) => {
            let bits = match results[0] {
                Val::I64(v) => v as u64,
                _ => Value::UNDEFINED.bits(),
            };
            if bits == JIT_EXCEPTION_BITS {
                let vm = store.data_mut().vm_mut();
                let err_bits = vm.pending_exception_bits;
                vm.pending_exception_bits = 0;
                let thrown = Value::from_bits(err_bits);
                return Err(vm.runtime_error_from_thrown(thrown, kodra_vm::Phase::Runtime));
            }
            Ok(Value::from_bits(bits))
        }
        Err(trap_err) => {
            if let (Some(g), Some(prev)) = (sp_global, saved_sp) {
                let _ = g.set(&mut *store, prev);
            }
            let vm = store.data_mut().vm_mut();
            let pending = vm.pending_exception_bits;
            if pending != 0 {
                vm.pending_exception_bits = 0;
                let thrown = Value::from_bits(pending);
                return Err(vm.runtime_error_from_thrown(thrown, kodra_vm::Phase::Runtime));
            }
            if let Some(trap) = trap_err.downcast_ref::<Trap>() {
                match trap {
                    Trap::OutOfFuel => {
                        let reason = TerminationReason::FuelExhausted {
                            limit: configured_fuel.unwrap_or(0),
                        };
                        let msg = format!("Wasm trap (OutOfFuel): {}", reason.message());
                        let thrown = vm.trigger_termination(reason);
                        return Err(RuntimeError::simple(msg, thrown));
                    }
                    Trap::Interrupt => {
                        let reason = TerminationReason::Interrupted;
                        let msg = "Wasm trap (Interrupt): execution exceeded epoch deadline".to_owned();
                        let thrown = vm.trigger_termination(reason);
                        return Err(RuntimeError::simple(msg, thrown));
                    }
                    Trap::AllocationTooLarge => {
                        let reason = TerminationReason::OutOfMemory {
                            used_bytes: vm.heap.allocated_bytes,
                            limit_bytes: vm.heap.max_heap_bytes,
                        };
                        let msg = format!("Wasm trap (AllocationTooLarge): {}", reason.message());
                        let thrown = vm.trigger_termination(reason);
                        return Err(RuntimeError::simple(msg, thrown));
                    }
                    _ => {}
                }
            }
            if let Some(reason) = vm.sandbox.termination.clone() {
                let msg = reason.message();
                let thrown = vm.throw_range_error(msg.clone());
                return Err(RuntimeError::simple(msg, thrown));
            }
            let msg = format!("Wasm trap: {trap_err}");
            let thrown = vm.throw_range_error(msg.clone());
            Err(RuntimeError::simple(msg, thrown))
        }
    }
}

fn strip_top_level_exports(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("export ") {
            if rest.starts_with("function ")
                || rest.starts_with("async function ")
                || rest.starts_with("const ")
                || rest.starts_with("let ")
                || rest.starts_with("var ")
                || rest.starts_with("class ")
            {
                let indent = &line[..line.len() - trimmed.len()];
                out.push_str(indent);
                out.push_str(rest);
                continue;
            }
            if let Some(def_rest) = rest.strip_prefix("default ") {
                let indent = &line[..line.len() - trimmed.len()];
                out.push_str(indent);
                out.push_str("const __default_export = ");
                out.push_str(def_rest);
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

/// Register a Rust native function directly as a global on `vm` (e.g., host syscalls).
pub fn register_native_global(vm: &mut Vm, name: &str, func: NativeFnPtr) -> u32 {
    let atom = vm.interner.intern(name);
    let oid = vm.heap.alloc_native_fn(atom, func);
    let name_sid = vm.heap.alloc_str(name);
    vm.heap
        .set_own_prop(oid, atoms::NAME, Value::from_str_id(name_sid));
    vm.set_global(atom, Value::from_obj_id(oid));
    oid
}

/// Attach a Rust native function as an own method on an existing `vm` object (e.g. `ctx.db.get`).
pub fn set_native_method(vm: &mut Vm, obj_id: u32, name: &str, func: NativeFnPtr) -> u32 {
    let atom = vm.interner.intern(name);
    let fn_oid = vm.heap.alloc_native_fn(atom, func);
    let name_sid = vm.heap.alloc_str(name);
    vm.heap
        .set_own_prop(fn_oid, atoms::NAME, Value::from_str_id(name_sid));
    vm.heap
        .set_own_prop(obj_id, atom, Value::from_obj_id(fn_oid));
    fn_oid
}

// ============================================================================
// Linear Memory Helpers & VM Utilities
// ============================================================================

enum SmallValues {
    Inline([Value; 16], usize),
    Heap(Vec<Value>),
}

impl SmallValues {
    #[inline]
    fn as_slice(&self) -> &[Value] {
        match self {
            SmallValues::Inline(arr, n) => &arr[..*n],
            SmallValues::Heap(v) => v.as_slice(),
        }
    }
}

fn read_wasm_values<T: HasVm>(
    caller: &mut Caller<'_, T>,
    ptr: i32,
    count: i32,
) -> wasmtime::Result<SmallValues> {
    let n = usize::try_from(count)
        .map_err(|_| format_err!("negative Wasm value count {count}"))?;
    if n == 0 {
        return Ok(SmallValues::Inline([Value::UNDEFINED; 16], 0));
    }
    let start = u32::try_from(ptr)
        .map_err(|_| format_err!("negative Wasm linear memory pointer {ptr}"))?
        as usize;
    let byte_len = n
        .checked_mul(8)
        .ok_or_else(|| format_err!("Wasm value slice length overflow"))?;
    let end = start
        .checked_add(byte_len)
        .ok_or_else(|| format_err!("Wasm value slice address overflow"))?;
    let mem = caller
        .get_export(KODRA_MEMORY_EXPORT)
        .and_then(|e| e.into_memory())
        .ok_or_else(|| format_err!("Wasm module missing exported \"{KODRA_MEMORY_EXPORT}\""))?;
    let data = mem.data(&caller);
    let bytes = data.get(start..end).ok_or_else(|| {
        format_err!(
            "Wasm memory read out of bounds: {start}..{end} (len {})",
            data.len()
        )
    })?;

    if n <= 16 {
        let mut buf = [Value::UNDEFINED; 16];
        for (i, chunk) in bytes.chunks_exact(8).enumerate() {
            let bits = u64::from_le_bytes(chunk.try_into().unwrap());
            buf[i] = Value::from_bits(bits);
        }
        Ok(SmallValues::Inline(buf, n))
    } else {
        let mut out = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(8) {
            let bits = u64::from_le_bytes(chunk.try_into().unwrap());
            out.push(Value::from_bits(bits));
        }
        Ok(SmallValues::Heap(out))
    }
}

#[inline]
fn fail_i64(vm: &mut Vm, err: Value) -> i64 {
    vm.pending_exception_bits = err.bits();
    JIT_EXCEPTION_BITS as i64
}

#[inline]
fn fail_i32(vm: &mut Vm, err: Value) -> i32 {
    vm.pending_exception_bits = err.bits();
    -1
}

#[inline]
fn fail_trap(vm: &mut Vm, err: Value) -> wasmtime::Error {
    vm.pending_exception_bits = err.bits();
    format_err!("{KODRA_JS_EXCEPTION_TRAP}")
}

fn find_accessor_in_chain(vm: &Vm, oid: u32, atom: Atom) -> Option<kodra_vm::heap::Accessor> {
    if vm.heap.accessors.is_empty() {
        return None;
    }
    let mut cur = oid;
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if let Some(acc) = vm.heap.accessors.get(&(cur, atom)) {
            return Some(acc.clone());
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    None
}

fn typed_array_len(vm: &Vm, extra: usize) -> usize {
    let ta = vm.heap.typed_arrays[extra];
    let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
    let buf = &vm.heap.array_buffers[buf_extra];
    if buf.detached {
        return 0;
    }
    let blen = match ta.byte_length {
        Some(n) if ta.byte_offset + n <= buf.data.len() => n,
        Some(_) => return 0,
        None => buf.data.len().saturating_sub(ta.byte_offset),
    };
    blen / ta.kind.element_size()
}

fn parse_canonical_array_index(s: &str) -> Option<u32> {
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

fn eval_pow(vm: &mut Vm, av: Value, bv: Value) -> Result<Value, Value> {
    if av.is_bigint() || bv.is_bigint() {
        let (Some(_), Some(bid)) = (av.as_bigint_id(), bv.as_bigint_id()) else {
            return Err(vm.throw_type_error(
                "Cannot mix BigInt and other types, use explicit conversions",
            ));
        };
        let exp_bi = vm.heap.bigints[bid as usize].clone();
        if exp_bi.neg && !exp_bi.is_zero() {
            return Err(vm.throw_range_error("Exponent must be positive"));
        }
        if exp_bi.is_zero() {
            let one = vm.heap.alloc_bigint(kodra_vm::BigIntVal::from_u64(1));
            return Ok(Value::from_bigint_id(one));
        }
        let mut exp = exp_bi.to_u64_wrapping();
        let mut acc = Value::from_bigint_id(vm.heap.alloc_bigint(kodra_vm::BigIntVal::from_u64(1)));
        let mut base = av;
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = vm.try_mul_values(acc, base)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = vm.try_mul_values(base, base)?;
            }
        }
        return Ok(acc);
    }
    let a = vm.try_to_number(av)?;
    let b = vm.try_to_number(bv)?;
    Ok(Value::from_f64(kodra_vm::jit_v06_helpers::js_pow(a, b)))
}

fn eval_instanceof(vm: &mut Vm, lhs: Value, rhs: Value) -> Result<bool, Value> {
    let Some(roid) = rhs.as_obj_id() else {
        return Err(vm.throw_type_error("Right-hand side of 'instanceof' is not an object"));
    };
    if let Some(sym_id) = vm.well_known_symbol_id("hasInstance") {
        let sym_atom = vm.symbol_key_atom(sym_id);
        let has_inst = if let Some(acc) = find_accessor_in_chain(vm, roid, sym_atom) {
            if let Some(getter) = acc.getter {
                vm.call_value(getter, rhs, &[])?
            } else {
                Value::UNDEFINED
            }
        } else {
            vm.heap
                .get_prop_chain(roid, sym_atom)
                .map(|(v, _, _)| v)
                .unwrap_or(Value::UNDEFINED)
        };
        if !has_inst.is_nullish() {
            let res = vm.call_value(has_inst, rhs, &[lhs])?;
            return Ok(vm.is_truthy(res));
        }
    }
    let mut target_oid = roid;
    let mut unwrap_depth = 0;
    loop {
        let kind = vm.heap.objects[target_oid as usize].kind;
        match kind {
            ObjKind::BoundFn if unwrap_depth < 64 => {
                let next = vm.heap.bound_fns[vm.heap.objects[target_oid as usize].extra as usize].target;
                if next == INVALID_OBJ {
                    return Err(vm.throw_type_error("Right-hand side of 'instanceof' is not callable"));
                }
                target_oid = next;
                unwrap_depth += 1;
            }
            ObjKind::Closure | ObjKind::NativeFn => break,
            _ => {
                return Err(vm.throw_type_error("Right-hand side of 'instanceof' is not callable"));
            }
        }
    }
    let Some(loid) = lhs.as_obj_id() else {
        return Ok(false);
    };
    let proto_val = if let Some(acc) = find_accessor_in_chain(vm, target_oid, atoms::PROTOTYPE) {
        if let Some(getter) = acc.getter {
            vm.call_value(getter, Value::from_obj_id(target_oid), &[])?
        } else {
            Value::UNDEFINED
        }
    } else {
        vm.heap
            .get_prop_chain(target_oid, atoms::PROTOTYPE)
            .map(|(v, _, _)| v)
            .unwrap_or(Value::UNDEFINED)
    };
    let Some(target_proto) = proto_val.as_obj_id() else {
        return Err(vm.throw_type_error("Function has non-object prototype in instanceof check"));
    };
    let mut cur = vm.heap.get_proto(loid);
    let mut depth = 0;
    while cur != INVALID_OBJ && depth < 64 {
        if cur == target_proto {
            return Ok(true);
        }
        cur = vm.heap.get_proto(cur);
        depth += 1;
    }
    Ok(false)
}

// ============================================================================
// Wasmtime 51 `"kodra"` Linker Registration
// ============================================================================

#[inline]
fn check_vm_sandbox_alloc(vm: &mut Vm, extra_bytes: usize) -> wasmtime::Result<()> {
    let limit = vm.heap.max_heap_bytes;
    if limit == 0 && !vm.sandbox.interrupt.is_terminated() {
        return Ok(());
    }
    if vm.sandbox.interrupt.is_terminated() {
        let err = vm.check_interrupt_or_budget(0).err().unwrap_or(Value::UNDEFINED);
        return Err(fail_trap(vm, err));
    }
    if limit != 0 {
        // O(1) lower-bound estimate that stays compatible with fine-grained `allocated_bytes`
        // accounting without double-charging.
        let approx = vm
            .heap
            .allocated_bytes
            .max(
                vm.heap
                    .objects
                    .len()
                    .saturating_mul(64)
                    .saturating_add(vm.heap.strings.len().saturating_mul(32)),
            )
            .saturating_add(extra_bytes);
        if vm.heap.oom_triggered || approx > limit {
            vm.heap.oom_triggered = true;
            let err = vm.trigger_termination(TerminationReason::OutOfMemory {
                used_bytes: approx,
                limit_bytes: limit,
            });
            return Err(fail_trap(vm, err));
        }
    }
    Ok(())
}

/// Register all `"kodra"` Dynamic Host ABI functions onto `linker` for `Store<Vm>`.
pub fn link_kodra_host(linker: &mut Linker<Vm>) -> wasmtime::Result<()> {
    link_kodra_host_for(linker)
}

/// Register all `"kodra"` Dynamic Host ABI functions onto a generic `Linker<T: HasVm>`
/// (used by both [`WasmDynamicRuntime`] and [`WasmSandboxedRuntime`]).
pub fn link_kodra_host_for<T: HasVm>(linker: &mut Linker<T>) -> wasmtime::Result<()> {
    // --- Arithmetic & Comparison Slow Fallbacks ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "add",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_add_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "sub",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_sub_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "mul",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_mul_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "div",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_div_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "mod",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_mod_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "pow",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match eval_pow(vm, Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "lt",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i32 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_lt_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(res) => i32::from(res),
                Err(e) => fail_i32(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "lte",
        |mut caller: Caller<'_, T>, a: i64, b: i64| -> i32 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_lte_values(Value::from_bits(a as u64), Value::from_bits(b as u64)) {
                Ok(res) => i32::from(res),
                Err(e) => fail_i32(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "eq",
        |caller: Caller<'_, T>, a: i64, b: i64| -> i32 {
            let vm = caller.data().vm();
            i32::from(vm.abstract_eq(Value::from_bits(a as u64), Value::from_bits(b as u64)))
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "strict_eq",
        |caller: Caller<'_, T>, a: i64, b: i64| -> i32 {
            let vm = caller.data().vm();
            i32::from(vm.strict_eq(Value::from_bits(a as u64), Value::from_bits(b as u64)))
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "is_truthy",
        |caller: Caller<'_, T>, v: i64| -> i32 {
            i32::from(caller.data().vm().is_truthy(Value::from_bits(v as u64)))
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "to_number",
        |mut caller: Caller<'_, T>, v: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.try_to_number(Value::from_bits(v as u64)) {
                Ok(n) => Value::from_f64(n).bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "typeof",
        |mut caller: Caller<'_, T>, v: i64| -> i64 {
            caller.data_mut().vm_mut().js_typeof(Value::from_bits(v as u64)).bits() as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "typeof_global",
        |mut caller: Caller<'_, T>, atom_id: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let v = vm.get_global(Atom(atom_id as u32)).unwrap_or(Value::UNDEFINED);
            vm.js_typeof(v).bits() as i64
        },
    )?;

    // --- Constants & Globals ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "load_const",
        |mut caller: Caller<'_, T>, chunk_idx: i32, const_idx: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            jit_helpers::jit_load_const(vm as *mut Vm, chunk_idx as u32, const_idx as u32) as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "get_global",
        |mut caller: Caller<'_, T>, atom_id: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            jit_helpers::jit_get_global(vm as *mut Vm, atom_id as u32) as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "set_global",
        |mut caller: Caller<'_, T>, atom_id: i32, val: i64| {
            caller
                .data_mut()
                .vm_mut()
                .set_global(Atom(atom_id as u32), Value::from_bits(val as u64));
        },
    )?;

    // --- Property & Element Access ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "get_prop",
        |mut caller: Caller<'_, T>, obj: i64, chunk_idx: i32, ic_idx: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.get_prop_ic(
                Value::from_bits(obj as u64),
                chunk_idx as usize,
                ic_idx as usize,
            ) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "set_prop",
        |mut caller: Caller<'_, T>,
         obj: i64,
         val: i64,
         chunk_idx: i32,
         ic_idx: i32|
         -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            match vm.set_prop_ic(
                Value::from_bits(obj as u64),
                Value::from_bits(val as u64),
                chunk_idx as usize,
                ic_idx as usize,
            ) {
                Ok(()) => Ok(()),
                Err(e) => Err(fail_trap(vm, e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "define_prop",
        |mut caller: Caller<'_, T>, obj: i64, val: i64, chunk_idx: i32, ic_idx: i32| {
            let vm = caller.data_mut().vm_mut();
            let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
            if let Some(oid) = Value::from_bits(obj as u64).as_obj_id() {
                if !vm.heap.accessors.is_empty() && vm.heap.remove_accessor(oid, atom).is_some() {
                    vm.heap.maybe_clear_obj_accessor(oid);
                }
                vm.heap
                    .set_own_prop(oid, atom, Value::from_bits(val as u64));
                vm.note_proto_mutation(oid);
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "define_method",
        |mut caller: Caller<'_, T>,
         target: i64,
         func: i64,
         chunk_idx: i32,
         ic_idx: i32,
         flags: i32| {
            let vm = caller.data_mut().vm_mut();
            let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
            let func_val = Value::from_bits(func as u64);
            if let Some(oid) = Value::from_bits(target as u64).as_obj_id() {
                if let Some(foid) = func_val.as_obj_id() {
                    if vm.heap.objects[foid as usize].kind == ObjKind::Closure {
                        let extra = vm.heap.objects[foid as usize].extra as usize;
                        vm.heap.closures[extra].home_proto = oid;
                    }
                }
                match flags & 3 {
                    0 => {
                        if !vm.heap.accessors.is_empty()
                            && vm.heap.remove_accessor(oid, atom).is_some()
                        {
                            vm.heap.maybe_clear_obj_accessor(oid);
                        }
                        vm.heap.set_own_prop(oid, atom, func_val);
                    }
                    1 => {
                        vm.heap.set_accessor_getter(oid, atom, func_val);
                    }
                    2 => {
                        vm.heap.set_accessor_setter(oid, atom, func_val);
                    }
                    _ => {}
                }
                vm.note_proto_mutation(oid);
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "define_computed_prop",
        |mut caller: Caller<'_, T>, obj: i64, key: i64, val: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            match vm.define_elem(
                Value::from_bits(obj as u64),
                Value::from_bits(key as u64),
                Value::from_bits(val as u64),
            ) {
                Ok(()) => Ok(()),
                Err(e) => Err(fail_trap(vm, e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "delete_prop",
        |mut caller: Caller<'_, T>, obj: i64, chunk_idx: i32, ic_idx: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let atom = vm.program.chunks[chunk_idx as usize].prop_ic_atom(ic_idx as usize);
            let ok = if let Some(oid) = Value::from_bits(obj as u64).as_obj_id() {
                let o = vm.heap.objects[oid as usize];
                if atom == atoms::LENGTH && o.kind == ObjKind::Array {
                    false
                } else if (o.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0 {
                    vm.heap.get_own_prop(oid, atom).is_none()
                        && !vm.heap.accessors.contains_key(&(oid, atom))
                } else {
                    if vm.heap.remove_accessor(oid, atom).is_some() {
                        vm.heap.maybe_clear_obj_accessor(oid);
                    }
                    let ok = vm.heap.delete_own_prop(oid, atom);
                    vm.note_proto_mutation(oid);
                    ok
                }
            } else {
                true
            };
            Value::from_bool(ok).bits() as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "get_elem",
        |mut caller: Caller<'_, T>, obj: i64, key: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.get_elem(Value::from_bits(obj as u64), Value::from_bits(key as u64)) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "set_elem",
        |mut caller: Caller<'_, T>, obj: i64, key: i64, val: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            match vm.set_elem(
                Value::from_bits(obj as u64),
                Value::from_bits(key as u64),
                Value::from_bits(val as u64),
            ) {
                Ok(()) => Ok(()),
                Err(e) => Err(fail_trap(vm, e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "delete_elem",
        |mut caller: Caller<'_, T>, obj: i64, key: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let obj_v = Value::from_bits(obj as u64);
            let key_v = Value::from_bits(key as u64);
            let ok = if let Some(oid) = obj_v.as_obj_id() {
                let o = vm.heap.objects[oid as usize];
                let sealed = (o.flags & (FLAG_SEALED | FLAG_FROZEN)) != 0;
                if let Some(sym_id) = key_v.as_sym_id() {
                    let atom = vm.symbol_key_atom(sym_id);
                    if sealed {
                        vm.heap.get_own_prop(oid, atom).is_none()
                            && !vm.heap.accessors.contains_key(&(oid, atom))
                    } else {
                        if vm.heap.remove_accessor(oid, atom).is_some() {
                            vm.heap.maybe_clear_obj_accessor(oid);
                        }
                        let ok = vm.heap.delete_own_prop(oid, atom);
                        vm.note_proto_mutation(oid);
                        ok
                    }
                } else {
                    let k = vm.val_to_rust_string(key_v);
                    if o.kind == ObjKind::Array && k == "length" {
                        false
                    } else if o.kind == ObjKind::Array
                        && parse_canonical_array_index(&k)
                            .is_some_and(|idx| (idx as usize) < vm.heap.arrays[o.extra as usize].len())
                    {
                        if sealed {
                            false
                        } else {
                            let idx = parse_canonical_array_index(&k).unwrap() as usize;
                            vm.heap.arrays[o.extra as usize][idx] = Value::EMPTY;
                            if let Some(atom) = vm.interner.lookup(&k) {
                                if vm.heap.remove_accessor(oid, atom).is_some() {
                                    vm.heap.maybe_clear_obj_accessor(oid);
                                }
                            }
                            true
                        }
                    } else if let Some(atom) = vm.interner.lookup(&k) {
                        if sealed {
                            vm.heap.get_own_prop(oid, atom).is_none()
                                && !vm.heap.accessors.contains_key(&(oid, atom))
                        } else {
                            if vm.heap.remove_accessor(oid, atom).is_some() {
                                vm.heap.maybe_clear_obj_accessor(oid);
                            }
                            let ok = vm.heap.delete_own_prop(oid, atom);
                            vm.note_proto_mutation(oid);
                            ok
                        }
                    } else {
                        true
                    }
                }
            } else {
                true
            };
            Value::from_bool(ok).bits() as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "get_length",
        |mut caller: Caller<'_, T>, obj: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            jit_helpers::jit_get_length(vm as *mut Vm, obj as u64) as i64
        },
    )?;

    // --- Object & Array Allocation ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "new_object",
        |mut caller: Caller<'_, T>| -> wasmtime::Result<i64> {
            let vm = caller.data_mut().vm_mut();
            check_vm_sandbox_alloc(vm, 64)?;
            let id = vm.heap.alloc_plain_obj();
            Ok(Value::from_obj_id(id).bits() as i64)
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "new_object_literal",
        |mut caller: Caller<'_, T>,
         chunk_idx: i32,
         site_idx: i32,
         args_ptr: i32,
         count: i32|
         -> wasmtime::Result<i64> {
            let vals = read_wasm_values(&mut caller, args_ptr, count)?;
            let vm = caller.data_mut().vm_mut();
            check_vm_sandbox_alloc(vm, 64 + vals.as_slice().len() * 8)?;
            let cidx = chunk_idx as usize;
            let sidx = site_idx as usize;
            let mut shape = vm.program.chunks[cidx].obj_site_cached_shape(sidx);
            if shape == u32::MAX {
                shape = {
                    let keys = &vm.program.chunks[cidx].shared.obj_site_keys[sidx];
                    vm.heap.shapes.shape_for_keys(vm.heap.object_proto, keys)
                };
                vm.program.chunks[cidx].set_obj_site_cached_shape(sidx, shape);
            }
            let id = vm.heap.alloc_literal_obj(shape, vals.as_slice());
            Ok(Value::from_obj_id(id).bits() as i64)
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "new_array",
        |mut caller: Caller<'_, T>, args_ptr: i32, len: i32| -> wasmtime::Result<i64> {
            let vals = read_wasm_values(&mut caller, args_ptr, len)?;
            let vm = caller.data_mut().vm_mut();
            check_vm_sandbox_alloc(vm, 64 + vals.as_slice().len() * 8)?;
            let id = vm.heap.alloc_array(vals.as_slice().to_vec());
            Ok(Value::from_obj_id(id).bits() as i64)
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "array_push",
        |mut caller: Caller<'_, T>, arr: i64, val: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            if let Some(oid) = Value::from_bits(arr as u64).as_obj_id() {
                let extra = vm.heap.objects[oid as usize].extra as usize;
                let extra_bytes = vm.heap.arrays[extra].len().saturating_add(1).saturating_mul(8);
                check_vm_sandbox_alloc(vm, extra_bytes)?;
                vm.heap.arrays[extra].push(Value::from_bits(val as u64));
                vm.heap.sync_array_header(extra);
            }
            Ok(())
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "array_spread",
        |mut caller: Caller<'_, T>, arr: i64, iterable: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            let items = match vm.collect_strict_iterable(Value::from_bits(iterable as u64)) {
                Ok(it) => it,
                Err(e) => return Err(fail_trap(vm, e)),
            };
            if let Some(oid) = Value::from_bits(arr as u64).as_obj_id() {
                let extra = vm.heap.objects[oid as usize].extra as usize;
                let extra_bytes = vm.heap.arrays[extra]
                    .len()
                    .saturating_add(items.len())
                    .saturating_mul(8);
                check_vm_sandbox_alloc(vm, extra_bytes)?;
                vm.heap.arrays[extra].extend(items);
                vm.heap.sync_array_header(extra);
            }
            Ok(())
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "object_spread",
        |mut caller: Caller<'_, T>, dst: i64, src: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            let dst_val = Value::from_bits(dst as u64);
            let src_val = Value::from_bits(src as u64);
            if let (Some(doid), Some(soid)) = (dst_val.as_obj_id(), src_val.as_obj_id()) {
                let src_obj = vm.heap.objects[soid as usize];
                if src_obj.kind == ObjKind::Array {
                    let elems = vm.heap.arrays[src_obj.extra as usize].clone();
                    for (i, v) in elems.into_iter().enumerate() {
                        let atom = vm.interner.intern(&i.to_string());
                        vm.heap.set_own_prop(doid, atom, v);
                    }
                }
                let shape_id = vm.heap.objects[soid as usize].shape;
                let keys = vm.heap.shapes.get(shape_id).prop_order.clone();
                for (slot, k) in keys.into_iter().enumerate() {
                    let resolved = vm.interner.resolve(k);
                    if resolved.starts_with('\x01') && !resolved.starts_with("\x01sym:") {
                        continue;
                    }
                    let v = vm.heap.get_slot(soid, slot as u16);
                    vm.heap.set_own_prop(doid, k, v);
                }
                if !vm.heap.accessors.is_empty() {
                    let acc_atoms: Vec<Atom> = vm
                        .heap
                        .accessors
                        .keys()
                        .filter_map(|&(o, a)| if o == soid { Some(a) } else { None })
                        .collect();
                    for k in acc_atoms {
                        let resolved = vm.interner.resolve(k);
                        if resolved.starts_with('\x01') && !resolved.starts_with("\x01sym:") {
                            continue;
                        }
                        if let Some(acc) = vm.heap.accessors.get(&(soid, k)).cloned() {
                            let v = if let Some(getter) = acc.getter {
                                match vm.call_value(getter, src_val, &[]) {
                                    Ok(v) => v,
                                    Err(e) => return Err(fail_trap(vm, e)),
                                }
                            } else {
                                Value::UNDEFINED
                            };
                            vm.heap.set_own_prop(doid, k, v);
                        }
                    }
                }
            } else if let (Some(doid), Some(sid)) = (dst_val.as_obj_id(), src_val.as_str_id()) {
                let chars: Vec<char> = vm.heap.str_ref(sid).chars().collect();
                let mut cbuf = [0u8; 4];
                for (i, ch) in chars.into_iter().enumerate() {
                    let atom = vm.interner.intern(&i.to_string());
                    let cs = ch.encode_utf8(&mut cbuf);
                    let v = Value::from_str_id(vm.heap.alloc_str(cs));
                    vm.heap.set_own_prop(doid, atom, v);
                }
            }
            Ok(())
        },
    )?;

    // --- Calls, Construction, Closures & Strings ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "call",
        |mut caller: Caller<'_, T>,
         callee: i64,
         this_val: i64,
         args_ptr: i32,
         argc: i32|
         -> wasmtime::Result<i64> {
            let args = read_wasm_values(&mut caller, args_ptr, argc)?;
            let vm = caller.data_mut().vm_mut();
            match vm.call_value(
                Value::from_bits(callee as u64),
                Value::from_bits(this_val as u64),
                args.as_slice(),
            ) {
                Ok(v) => Ok(v.bits() as i64),
                Err(e) => Ok(fail_i64(vm, e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "call_spread",
        |mut caller: Caller<'_, T>, callee: i64, this_val: i64, args_arr: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let args = match vm.collect_strict_iterable(Value::from_bits(args_arr as u64)) {
                Ok(a) => a,
                Err(e) => return fail_i64(vm, e),
            };
            match vm.call_value(
                Value::from_bits(callee as u64),
                Value::from_bits(this_val as u64),
                &args,
            ) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "construct",
        |mut caller: Caller<'_, T>,
         callee: i64,
         args_ptr: i32,
         argc: i32|
         -> wasmtime::Result<i64> {
            let args = read_wasm_values(&mut caller, args_ptr, argc)?;
            let vm = caller.data_mut().vm_mut();
            match vm.construct_value(Value::from_bits(callee as u64), args.as_slice()) {
                Ok(v) => Ok(v.bits() as i64),
                Err(e) => Ok(fail_i64(vm, e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "construct_spread",
        |mut caller: Caller<'_, T>, callee: i64, args_arr: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let args = match vm.collect_strict_iterable(Value::from_bits(args_arr as u64)) {
                Ok(a) => a,
                Err(e) => return fail_i64(vm, e),
            };
            match vm.construct_value(Value::from_bits(callee as u64), &args) {
                Ok(v) => v.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "concat_str",
        |mut caller: Caller<'_, T>, args_ptr: i32, count: i32| -> wasmtime::Result<i64> {
            let vals = read_wasm_values(&mut caller, args_ptr, count)?;
            let vm = caller.data_mut().vm_mut();
            let max_str = vm.sandbox.config.max_string_bytes.unwrap_or(usize::MAX);
            let mut out = String::new();
            for &v in vals.as_slice() {
                match vm.try_to_string_implicit(v) {
                    Ok(part) => {
                        if out.len().saturating_add(part.len()) > max_str {
                            let err = vm.throw_range_error("String length exceeds sandbox limit");
                            return Ok(fail_i64(vm, err));
                        }
                        out.push_str(&part);
                    }
                    Err(e) => return Ok(fail_i64(vm, e)),
                }
            }
            check_vm_sandbox_alloc(vm, out.len())?;
            let sid = vm.heap.alloc_string(out);
            Ok(Value::from_str_id(sid).bits() as i64)
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "create_closure",
        |mut caller: Caller<'_, T>, chunk_idx: i32| -> i64 {
            let vm = caller.data_mut().vm_mut();
            jit_helpers::jit_create_closure(vm as *mut Vm, chunk_idx as u32) as i64
        },
    )?;

    // --- Iteration, `in`, `instanceof`, Coercion & Exceptions ---
    linker.func_wrap(
        KODRA_HOST_MODULE,
        "for_in_keys",
        |mut caller: Caller<'_, T>, obj: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let obj_v = Value::from_bits(obj as u64);
            let mut keys = Vec::new();
            if let Some(oid) = obj_v.as_obj_id() {
                let o = vm.heap.objects[oid as usize];
                if o.kind == ObjKind::Array {
                    let len = vm.heap.arrays[o.extra as usize].len();
                    for i in 0..len {
                        let sid = vm.heap.alloc_string(i.to_string());
                        keys.push(Value::from_str_id(sid));
                    }
                } else if o.kind == ObjKind::TypedArray {
                    let len = typed_array_len(vm, o.extra as usize);
                    for i in 0..len {
                        let sid = vm.heap.alloc_string(i.to_string());
                        keys.push(Value::from_str_id(sid));
                    }
                }
                let mut seen: FxHashSet<Atom> = FxHashSet::default();
                let mut cur = oid;
                let mut depth = 0;
                while cur != INVALID_OBJ && depth < 64 {
                    if cur == vm.heap.object_proto || cur == vm.heap.array_proto {
                        break;
                    }
                    let shape = vm.heap.objects[cur as usize].shape;
                    let prop_order = vm.heap.shapes.get(shape).prop_order.clone();
                    for atom in prop_order {
                        if seen.insert(atom) {
                            let resolved = vm.interner.resolve(atom);
                            if resolved.starts_with('\x01') {
                                continue;
                            }
                            let s = resolved.to_owned();
                            let sid = vm.heap.alloc_str(&s);
                            keys.push(Value::from_str_id(sid));
                        }
                    }
                    if !vm.heap.accessors.is_empty() {
                        let acc_atoms: Vec<Atom> = vm
                            .heap
                            .accessors
                            .keys()
                            .filter_map(|&(o_id, a)| if o_id == cur { Some(a) } else { None })
                            .collect();
                        for atom in acc_atoms {
                            if seen.insert(atom) {
                                let resolved = vm.interner.resolve(atom);
                                if resolved.starts_with('\x01') {
                                    continue;
                                }
                                let s = resolved.to_owned();
                                let sid = vm.heap.alloc_str(&s);
                                keys.push(Value::from_str_id(sid));
                            }
                        }
                    }
                    cur = vm.heap.get_proto(cur);
                    depth += 1;
                }
            } else if let Some(sid) = obj_v.as_str_id() {
                let len = vm.heap.str_ref(sid).encode_utf16().count();
                for i in 0..len {
                    let s = vm.heap.alloc_string(i.to_string());
                    keys.push(Value::from_str_id(s));
                }
            }
            let arr = vm.heap.alloc_array(keys);
            Value::from_obj_id(arr).bits() as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "iter_init",
        |mut caller: Caller<'_, T>, iterable: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match vm.iter_init(Value::from_bits(iterable as u64)) {
                Ok(it) => it.bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "iter_next",
        |mut caller: Caller<'_, T>, iter: i64, done_ptr: i32| -> wasmtime::Result<i64> {
            let step = caller.data_mut().vm_mut().iter_next(Value::from_bits(iter as u64));
            match step {
                Ok((val, done)) => {
                    let mem = caller
                        .get_export(KODRA_MEMORY_EXPORT)
                        .and_then(|e| e.into_memory())
                        .ok_or_else(|| {
                            format_err!("Wasm module missing exported \"{KODRA_MEMORY_EXPORT}\"")
                        })?;
                    let addr = u32::try_from(done_ptr)
                        .map_err(|_| format_err!("negative Wasm done_ptr {done_ptr}"))?
                        as usize;
                    mem.write(&mut caller, addr, &i32::from(done).to_le_bytes())?;
                    Ok(val.bits() as i64)
                }
                Err(e) => Ok(fail_i64(caller.data_mut().vm_mut(), e)),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "iter_close",
        |mut caller: Caller<'_, T>, iter: i64, is_abrupt: i32| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            let iter_val = Value::from_bits(iter as u64);
            let Some(oid) = iter_val.as_obj_id() else {
                return Ok(());
            };
            let ret_atom = vm.interner.intern("return");
            let ret_fn = if let Some(acc) = find_accessor_in_chain(vm, oid, ret_atom) {
                if let Some(getter) = acc.getter {
                    match vm.call_value(getter, iter_val, &[]) {
                        Ok(v) => v,
                        Err(e) => {
                            if is_abrupt != 0 {
                                return Ok(());
                            }
                            return Err(fail_trap(vm, e));
                        }
                    }
                } else {
                    Value::UNDEFINED
                }
            } else {
                vm.heap
                    .get_prop_chain(oid, ret_atom)
                    .map(|(v, _, _)| v)
                    .unwrap_or(Value::UNDEFINED)
            };
            if ret_fn.is_nullish() {
                return Ok(());
            }
            match vm.call_value(ret_fn, iter_val, &[]) {
                Ok(res) => {
                    if is_abrupt == 0 && !res.is_obj() {
                        let err = vm.throw_type_error("Iterator result is not an object");
                        return Err(fail_trap(vm, err));
                    }
                    Ok(())
                }
                Err(e) => {
                    if is_abrupt != 0 {
                        Ok(())
                    } else {
                        Err(fail_trap(vm, e))
                    }
                }
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "in_op",
        |mut caller: Caller<'_, T>, key: i64, obj: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let key_val = Value::from_bits(key as u64);
            let obj_val = Value::from_bits(obj as u64);
            let Some(oid) = obj_val.as_obj_id() else {
                let err = vm.throw_type_error("Cannot use 'in' operator on non-object");
                return fail_i64(vm, err);
            };
            let found = if let Some(sym_id) = key_val.as_sym_id() {
                let atom = vm.symbol_key_atom(sym_id);
                vm.heap.get_prop_chain(oid, atom).is_some()
                    || find_accessor_in_chain(vm, oid, atom).is_some()
            } else {
                let key_str = vm.val_to_rust_string(key_val);
                let mut hit = false;
                let obj_kind = vm.heap.objects[oid as usize].kind;
                if obj_kind == ObjKind::TypedArray {
                    if let Some(idx) = parse_canonical_array_index(&key_str) {
                        let extra = vm.heap.objects[oid as usize].extra as usize;
                        hit = (idx as usize) < typed_array_len(vm, extra);
                    }
                } else if obj_kind == ObjKind::Array {
                    if key_str == "length" {
                        hit = true;
                    } else if let Some(idx) = parse_canonical_array_index(&key_str) {
                        let extra = vm.heap.objects[oid as usize].extra as usize;
                        hit = (idx as usize) < vm.heap.arrays[extra].len();
                    }
                }
                if !hit {
                    let atom = vm.interner.intern(&key_str);
                    hit = vm.heap.get_prop_chain(oid, atom).is_some()
                        || find_accessor_in_chain(vm, oid, atom).is_some();
                }
                hit
            };
            Value::from_bool(found).bits() as i64
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "instanceof",
        |mut caller: Caller<'_, T>, lhs: i64, rhs: i64| -> i64 {
            let vm = caller.data_mut().vm_mut();
            match eval_instanceof(
                vm,
                Value::from_bits(lhs as u64),
                Value::from_bits(rhs as u64),
            ) {
                Ok(b) => Value::from_bool(b).bits() as i64,
                Err(e) => fail_i64(vm, e),
            }
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "require_object_coercible",
        |mut caller: Caller<'_, T>, v: i64| -> wasmtime::Result<()> {
            let vm = caller.data_mut().vm_mut();
            if Value::from_bits(v as u64).is_nullish() {
                let err = vm.throw_type_error(
                    "Cannot destructure property of 'undefined' or 'null'",
                );
                return Err(fail_trap(vm, err));
            }
            Ok(())
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "throw",
        |mut caller: Caller<'_, T>, err: i64| {
            caller.data_mut().vm_mut().pending_exception_bits = err as u64;
        },
    )?;

    linker.func_wrap(
        KODRA_HOST_MODULE,
        "throw_stack_overflow",
        |mut caller: Caller<'_, T>| -> i64 {
            let vm = caller.data_mut().vm_mut();
            let err = vm.throw_range_error("Maximum call stack size exceeded");
            fail_i64(vm, err)
        },
    )?;

    Ok(())
}

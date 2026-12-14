//! Ahead-of-Time (AOT) JavaScript-to-WebAssembly (`wasm32`) compiler for `amage-kodra`.
//!
//! Compiles Kodra register bytecode (`CompiledProgram` / `Chunk`) directly into
//! self-contained, zero-import WebAssembly binary modules executable inside `wasmtime`.
//!
//! # Architecture
//! - **64-bit NaN-boxed register ABI**: Every Kodra register `r0..r(max_regs-1)` maps
//!   to a native WebAssembly `ValType::I64` local carrying the exact same 64-bit NaN-boxed
//!   `Value` bit layout as `kodra-vm`.
//! - **Structured CFG lowering**: Reducible JavaScript control-flow graphs (`if/else`,
//!   `for`, `while`, `do..while`, `switch`, `break`, `continue`, short-circuit `&&`/`||`/`??`)
//!   are lowered via Ramsey's "Beyond Relooper" dominator-tree algorithm directly to native
//!   Wasm `block`/`loop`/`if`/`br`/`br_if` with zero dispatcher overhead; irreducible CFGs
//!   fall back automatically to a `loop` + `br_table` PC dispatcher.
//! - **Automatic pure-`i32` fast paths**: Functions proven to operate exclusively on `i32`
//!   registers receive an internal unboxed `ValType::I32` fast-path function with exact
//!   ECMA-262 overflow bailout to the NaN-boxed `f64`-promoting body (plus an optional raw
//!   `(param i32 ...) -> (result i32)` entrypoint via [`compile_chunk_to_wasm_i32`]).

pub mod analysis;
pub mod cfg;
pub mod dynamic_emit;
pub mod emit;
pub mod helpers;
#[cfg(feature = "host-runtime")]
pub mod host;
pub mod value;

pub use cfg::LowerStrategy;
pub use dynamic_emit::{KODRA_HOST_MODULE, KODRA_MEMORY_EXPORT, KODRA_SP_EXPORT};
pub use emit::{
    CompileMode, CompileOptions, DynamicCompileOptions, ExportedFunctionInfo, WasmCompileReport,
};
#[cfg(feature = "host-runtime")]
pub use host::{
    link_kodra_host, register_native_global, set_native_method, WasmDynamicRuntime,
    WasmHostRuntime, WasmModuleInstance, KODRA_HOST_IMPORTS,
};
pub use value::{
    box_bool, box_f64, box_i32, box_null, box_number, box_undefined, is_f64, is_int, is_null,
    is_number, is_undefined, unbox_bool, unbox_i32, unbox_number, CANONICAL_NAN,
    JIT_EXCEPTION_BITS, NEG_ZERO_BITS, TAG_BIGINT, TAG_INT, TAG_MASK, TAG_OBJ, TAG_PRIM, TAG_STR,
    TAG_SYM, VAL_FALSE, VAL_NULL, VAL_TRUE, VAL_UNDEFINED,
};

use analysis::{
    analyze_chunk, analyze_chunk_dynamic, build_global_fn_map, collect_mutated_globals,
    compute_pure_i32_closure, ChunkAnalysis,
};
use dynamic_emit::emit_dynamic_module;
use emit::{emit_nanboxed_module, emit_raw_i32_module};
use kodra_ast::{Atom, Interner};
use kodra_bytecode::{CompiledProgram, Op};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::fmt;

/// Errors returned when a bytecode chunk or program cannot be AOT-compiled to Wasm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmAotError {
    InvalidChunkIndex(usize),
    UnsupportedFeature {
        chunk_idx: usize,
        reason: &'static str,
    },
    UnsupportedOpcode {
        chunk_idx: usize,
        pc: usize,
        op: Op,
    },
    UnresolvedGlobal {
        chunk_idx: usize,
        pc: usize,
        atom: Atom,
    },
    UnresolvedCall {
        chunk_idx: usize,
        pc: usize,
    },
    NotPureI32 {
        chunk_idx: usize,
    },
    NoEligibleFunctions,
}

impl fmt::Display for WasmAotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WasmAotError::InvalidChunkIndex(idx) => {
                write!(f, "invalid chunk index {idx}")
            }
            WasmAotError::UnsupportedFeature { chunk_idx, reason } => {
                write!(f, "chunk #{chunk_idx}: {reason}")
            }
            WasmAotError::UnsupportedOpcode { chunk_idx, pc, op } => {
                write!(f, "chunk #{chunk_idx} pc {pc}: unsupported opcode {op:?}")
            }
            WasmAotError::UnresolvedGlobal { chunk_idx, pc, atom } => {
                write!(
                    f,
                    "chunk #{chunk_idx} pc {pc}: unresolved global {atom:?}"
                )
            }
            WasmAotError::UnresolvedCall { chunk_idx, pc } => {
                write!(
                    f,
                    "chunk #{chunk_idx} pc {pc}: call target could not be statically resolved"
                )
            }
            WasmAotError::NotPureI32 { chunk_idx } => {
                write!(
                    f,
                    "chunk #{chunk_idx}: function is not provably pure-i32 eligible"
                )
            }
            WasmAotError::NoEligibleFunctions => {
                write!(f, "program contains no Wasm-AOT-eligible named functions")
            }
        }
    }
}

impl std::error::Error for WasmAotError {}

/// Compile a single Kodra bytecode chunk (plus any intra-module functions it transitively calls)
/// into a standalone `.wasm` binary exporting the entry function as `"main"`.
///
/// The exported function uses Kodra's 64-bit NaN-boxed ABI (`(param i64 ...) (result i64)`).
pub fn compile_chunk_to_wasm(
    program: &CompiledProgram,
    chunk_idx: usize,
) -> Result<Vec<u8>, WasmAotError> {
    compile_chunk_to_wasm_with_options(program, chunk_idx, "main", CompileOptions::default())
        .map(|r| r.wasm_bytes)
}

/// Compile a single Kodra bytecode chunk into a `.wasm` module exporting it under `export_name`.
pub fn compile_chunk_to_wasm_with_name(
    program: &CompiledProgram,
    chunk_idx: usize,
    export_name: &str,
) -> Result<Vec<u8>, WasmAotError> {
    compile_chunk_to_wasm_with_options(program, chunk_idx, export_name, CompileOptions::default())
        .map(|r| r.wasm_bytes)
}

/// Compile a single chunk with custom [`CompileOptions`], returning both bytes and diagnostics.
pub fn compile_chunk_to_wasm_with_options(
    program: &CompiledProgram,
    chunk_idx: usize,
    export_name: &str,
    options: CompileOptions,
) -> Result<WasmCompileReport, WasmAotError> {
    let global_fn_map = build_global_fn_map(program);
    let mut analyses: FxHashMap<usize, ChunkAnalysis> = FxHashMap::default();
    let mut order: Vec<usize> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(chunk_idx);

    while let Some(cidx) = queue.pop_front() {
        if analyses.contains_key(&cidx) {
            continue;
        }
        let a = analyze_chunk(program, cidx, &global_fn_map)?;
        for &callee in &a.direct_callees {
            if !analyses.contains_key(&callee) {
                queue.push_back(callee);
            }
        }
        order.push(cidx);
        analyses.insert(cidx, a);
    }

    let pure_i32 = compute_pure_i32_closure(&analyses);
    let exported = vec![(chunk_idx, export_name.to_owned())];
    Ok(emit_nanboxed_module(
        program,
        &order,
        &exported,
        &analyses,
        &pure_i32,
        options,
    ))
}

/// Compile a pure-`i32` Kodra chunk directly to a raw unboxed WebAssembly module whose
/// exported function has signature `(param i32 ...) (result i32)`.
///
/// Uses native 32-bit wrapping Wasm arithmetic with zero NaN-boxing overhead.
pub fn compile_chunk_to_wasm_i32(
    program: &CompiledProgram,
    chunk_idx: usize,
    export_name: &str,
) -> Result<Vec<u8>, WasmAotError> {
    let global_fn_map = build_global_fn_map(program);
    let mut analyses: FxHashMap<usize, ChunkAnalysis> = FxHashMap::default();
    let mut order: Vec<usize> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(chunk_idx);

    while let Some(cidx) = queue.pop_front() {
        if analyses.contains_key(&cidx) {
            continue;
        }
        let a = analyze_chunk(program, cidx, &global_fn_map)?;
        for &callee in &a.direct_callees {
            if !analyses.contains_key(&callee) {
                queue.push_back(callee);
            }
        }
        order.push(cidx);
        analyses.insert(cidx, a);
    }

    let pure_i32 = compute_pure_i32_closure(&analyses);
    if !pure_i32.contains(&chunk_idx) {
        return Err(WasmAotError::NotPureI32 { chunk_idx });
    }

    let exported = vec![(chunk_idx, export_name.to_owned())];
    Ok(emit_raw_i32_module(
        program,
        &order,
        &exported,
        &analyses,
        CompileOptions::default(),
    )
    .wasm_bytes)
}

/// Compile all AOT-eligible named functions in a `CompiledProgram` into a single
/// multi-function `.wasm` module, exporting each function under its JS name.
///
/// Ineligible chunks (e.g., functions using heap objects, strings, async, or captured upvalues)
/// are skipped automatically so mixed JS programs still AOT-compile every eligible function.
pub fn compile_program_to_wasm(
    program: &CompiledProgram,
    interner: &Interner,
) -> Result<Vec<u8>, WasmAotError> {
    compile_program_to_wasm_detailed(program, interner, CompileOptions::default())
        .map(|r| r.wasm_bytes)
}

/// Compile all AOT-eligible named functions in a `CompiledProgram`, returning the `.wasm`
/// binary together with per-export metadata (pure-`i32` fast path, lowering strategy, arity).
pub fn compile_program_to_wasm_detailed(
    program: &CompiledProgram,
    interner: &Interner,
    options: CompileOptions,
) -> Result<WasmCompileReport, WasmAotError> {
    let global_fn_map = build_global_fn_map(program);

    // 1. Analyze every non-script chunk independently.
    let mut ok_analyses: FxHashMap<usize, ChunkAnalysis> = FxHashMap::default();
    for cidx in 1..program.chunks.len() {
        if let Ok(a) = analyze_chunk(program, cidx, &global_fn_map) {
            ok_analyses.insert(cidx, a);
        }
    }

    // 2. Greatest fixed point of transitively eligible chunks (drop chunks calling ineligible callees).
    loop {
        let mut to_remove = Vec::new();
        for (&cidx, a) in &ok_analyses {
            if a.direct_callees.iter().any(|c| !ok_analyses.contains_key(c)) {
                to_remove.push(cidx);
            }
        }
        if to_remove.is_empty() {
            break;
        }
        for cidx in to_remove {
            ok_analyses.remove(&cidx);
        }
    }

    if ok_analyses.is_empty() {
        return Err(WasmAotError::NoEligibleFunctions);
    }

    let mut all_chunks: Vec<usize> = ok_analyses.keys().copied().collect();
    all_chunks.sort_unstable();

    // 3. Collect unique export names: prioritize top-level global bindings, then named chunks.
    let mut exported: Vec<(usize, String)> = Vec::new();
    let mut used_names: FxHashSet<String> = FxHashSet::default();
    let mut exported_chunks: FxHashSet<usize> = FxHashSet::default();

    // First export top-level globals (including `const foo = (x) => ...` bindings!)
    let mut top_level: Vec<(usize, Atom)> = global_fn_map
        .iter()
        .filter(|(_, cidx)| ok_analyses.contains_key(cidx))
        .map(|(&atom, &cidx)| (cidx, atom))
        .collect();
    top_level.sort_unstable_by_key(|&(cidx, _)| cidx);

    for (cidx, atom) in top_level {
        let name = interner.resolve(atom).to_owned();
        if used_names.insert(name.clone()) {
            exported.push((cidx, name));
            exported_chunks.insert(cidx);
        }
    }

    // Also export any other eligible named chunk whose name isn't already exported.
    for &cidx in &all_chunks {
        if exported_chunks.contains(&cidx) {
            continue;
        }
        if let Some(atom) = program.chunks[cidx].name {
            let name = interner.resolve(atom).to_owned();
            if used_names.insert(name.clone()) {
                exported.push((cidx, name));
                exported_chunks.insert(cidx);
            }
        }
    }

    if exported.is_empty() {
        return Err(WasmAotError::NoEligibleFunctions);
    }

    let pure_i32 = compute_pure_i32_closure(&ok_analyses);
    Ok(emit_nanboxed_module(
        program,
        &all_chunks,
        &exported,
        &ok_analyses,
        &pure_i32,
        options,
    ))
}

/// Compile a single Kodra bytecode chunk (plus any DynamicHost-eligible sibling functions
/// it transitively calls) into a [`CompileMode::DynamicHost`] `.wasm` module importing the
/// `"kodra"` Host ABI and exporting the entry function under `export_name`.
///
/// The exported function uses signature `(param $this i64, param $p0 i64, ...) -> (result i64)`.
pub fn compile_chunk_dynamic(
    program: &CompiledProgram,
    chunk_idx: usize,
    export_name: &str,
    options: DynamicCompileOptions,
) -> Result<WasmCompileReport, WasmAotError> {
    let global_fn_map = build_global_fn_map(program);
    let mutated_globals = collect_mutated_globals(program);

    let root = analyze_chunk_dynamic(program, chunk_idx, &global_fn_map, &mutated_globals)?;
    let mut analyses: FxHashMap<usize, ChunkAnalysis> = FxHashMap::default();
    let mut order: Vec<usize> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    if options.enable_direct_calls {
        for &callee in &root.direct_callees {
            if callee != chunk_idx {
                queue.push_back(callee);
            }
        }
    }
    order.push(chunk_idx);
    analyses.insert(chunk_idx, root);

    while let Some(cidx) = queue.pop_front() {
        if analyses.contains_key(&cidx) {
            continue;
        }
        // In DynamicHost mode, if a transitive callee is ineligible (e.g. async or upvalues),
        // simply skip it and let the caller dispatch dynamically through `kodra.call`!
        if let Ok(a) = analyze_chunk_dynamic(program, cidx, &global_fn_map, &mutated_globals) {
            if options.enable_direct_calls {
                for &callee in &a.direct_callees {
                    if !analyses.contains_key(&callee) {
                        queue.push_back(callee);
                    }
                }
            }
            order.push(cidx);
            analyses.insert(cidx, a);
        }
    }

    let exported = vec![(chunk_idx, export_name.to_owned())];
    Ok(emit_dynamic_module(
        program,
        &order,
        &exported,
        &analyses,
        options,
    ))
}

/// Compile all DynamicHost-eligible named functions in a `CompiledProgram` into a single
/// [`CompileMode::DynamicHost`] `.wasm` module importing `"kodra"` host functions backed
/// by `kodra_vm::Vm`.
///
/// Every exported function receives `(param $this i64, param $p0 i64, ...) -> (result i64)`.
pub fn compile_program_dynamic(
    program: &CompiledProgram,
    interner: &Interner,
    options: DynamicCompileOptions,
) -> Result<WasmCompileReport, WasmAotError> {
    let global_fn_map = build_global_fn_map(program);
    let mutated_globals = collect_mutated_globals(program);

    let mut ok_analyses: FxHashMap<usize, ChunkAnalysis> = FxHashMap::default();
    for cidx in 1..program.chunks.len() {
        if let Ok(a) = analyze_chunk_dynamic(program, cidx, &global_fn_map, &mutated_globals) {
            ok_analyses.insert(cidx, a);
        }
    }

    if ok_analyses.is_empty() {
        return Err(WasmAotError::NoEligibleFunctions);
    }

    let mut all_chunks: Vec<usize> = ok_analyses.keys().copied().collect();
    all_chunks.sort_unstable();

    let mut exported: Vec<(usize, String)> = Vec::new();
    let mut used_names: FxHashSet<String> = FxHashSet::default();
    let mut exported_chunks: FxHashSet<usize> = FxHashSet::default();

    let mut top_level: Vec<(usize, Atom)> = global_fn_map
        .iter()
        .filter(|(_, cidx)| ok_analyses.contains_key(cidx))
        .map(|(&atom, &cidx)| (cidx, atom))
        .collect();
    top_level.sort_unstable_by_key(|&(cidx, _)| cidx);

    for (cidx, atom) in top_level {
        let name = interner.resolve(atom).to_owned();
        if used_names.insert(name.clone()) {
            exported.push((cidx, name));
            exported_chunks.insert(cidx);
        }
    }

    for &cidx in &all_chunks {
        if exported_chunks.contains(&cidx) {
            continue;
        }
        if let Some(atom) = program.chunks[cidx].name {
            let name = interner.resolve(atom).to_owned();
            if used_names.insert(name.clone()) {
                exported.push((cidx, name));
                exported_chunks.insert(cidx);
            }
        }
    }

    if exported.is_empty() {
        return Err(WasmAotError::NoEligibleFunctions);
    }

    Ok(emit_dynamic_module(
        program,
        &all_chunks,
        &exported,
        &ok_analyses,
        options,
    ))
}

/// Convenience helper: parse JS source, compile to Kodra bytecode, and AOT-compile
/// all eligible named functions directly to a `.wasm` binary.
pub fn compile_js_to_wasm(src: &str) -> Result<WasmCompileReport, String> {
    let mut interner = Interner::new();
    let ast = kodra_parser::parse(src, &mut interner).map_err(|e| e.to_string())?;
    let program = kodra_bytecode::compile(&ast, &mut interner).map_err(|e| e.to_string())?;
    compile_program_to_wasm_detailed(&program, &interner, CompileOptions::default())
        .map_err(|e| e.to_string())
}

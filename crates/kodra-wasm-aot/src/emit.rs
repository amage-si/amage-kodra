//! WebAssembly binary code generator (`wasm-encoder 0.264.0`) for Kodra bytecode.
//!
//! Emits self-contained, zero-import `.wasm` modules with:
//! - Structured control-flow lowering (`block`/`loop`/`if`/`br`/`br_if`) for reducible CFGs
//!   and automatic `loop` + `br_table` PC dispatcher fallback for irreducible CFGs.
//! - Native 64-bit NaN-boxed `i32` and `f64` fast paths matching `kodra-vm` bit-for-bit.
//! - Automatic unboxed `i32` speculative fast-path functions with overflow bailout for
//!   pure-`i32` functions (like `fib`, `gcd`, bitwise loops), plus optional raw `i32` ABI.

use crate::analysis::{CallTarget, ChunkAnalysis, MathOp, PropRewrite};
use crate::cfg::{CondKind, LowerStrategy, StructuredNode, StructuredTerm, Terminator};
use crate::helpers::{
    build_abstract_eq_helper, build_f64_pow_helper, build_f64_rem_helper, build_is_truthy_helper,
    build_strict_eq_helper, build_to_f64_helper, build_to_i32_helper, HelperIndices,
};
use crate::value::{
    box_bool, box_f64, box_i32, CANONICAL_NAN, NEG_ZERO_BITS, PAYLOAD_MASK, TAG_FN_REF, TAG_INT,
    TAG_PRIM, VAL_FALSE, VAL_NULL, VAL_TRUE, VAL_UNDEFINED,
};
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, CompiledProgram, Constant, Op};
use rustc_hash::{FxHashMap, FxHashSet};
use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Ieee64,
    InstructionSink, Module, TypeSection, ValType,
};

/// Compilation mode determining whether the emitted `.wasm` module is self-contained
/// (zero imports) or uses the `"kodra"` Dynamic Host ABI backed by `kodra_vm::Vm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileMode {
    /// Zero-import standalone `.wasm` module (pure numbers, primitives & control flow).
    Standalone,
    /// Dynamic Host ABI importing `"kodra"` host functions backed by a live `kodra_vm::Vm`.
    DynamicHost,
}

/// Metadata about a single exported Wasm function produced by the AOT compiler.
#[derive(Debug, Clone)]
pub struct ExportedFunctionInfo {
    pub name: String,
    pub chunk_idx: usize,
    pub param_count: u16,
    pub used_i32_fast_path: bool,
    pub strategy: LowerStrategy,
    /// `true` when the exported Wasm function expects `this` as `param 0` before JS params
    /// (`DynamicHost` mode); `false` for `Standalone` zero-import functions.
    pub has_this_param: bool,
}

/// Complete result of compiling a program or chunk to WebAssembly.
#[derive(Debug, Clone)]
pub struct WasmCompileReport {
    pub wasm_bytes: Vec<u8>,
    pub exports: Vec<ExportedFunctionInfo>,
    pub mode: CompileMode,
    /// Names of `"kodra"` host functions imported by this module (empty for `Standalone`).
    pub imported_host_fns: Vec<&'static str>,
}

/// Compilation options for fine-grained control (e.g. testing `br_table` fallback).
#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    /// Enable speculative unboxed `i32` fast paths inside NaN-boxed modules (default: `true`).
    pub enable_i32_fast_path: bool,
    /// Force the `loop` + `br_table` dispatcher even for reducible CFGs (default: `false`).
    pub force_br_table: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            enable_i32_fast_path: true,
            force_br_table: false,
        }
    }
}

/// Compilation options for [`CompileMode::DynamicHost`] AOT modules.
#[derive(Debug, Clone, Copy)]
pub struct DynamicCompileOptions {
    /// Force the `loop` + `br_table` dispatcher even for reducible CFGs (default: `false`).
    pub force_br_table: bool,
    /// Offset added to every `chunk_idx` passed to `"kodra"` host imports when the
    /// `CompiledProgram` is appended to an existing `Vm::program` (default: `0`).
    pub chunk_idx_offset: u32,
    /// Allow direct intra-module Wasm `call` to non-mutated sibling functions compiled in
    /// the same `.wasm` module (default: `true`).
    pub enable_direct_calls: bool,
}

impl Default for DynamicCompileOptions {
    fn default() -> Self {
        Self {
            force_br_table: false,
            chunk_idx_offset: 0,
            enable_direct_calls: true,
        }
    }
}

/// Deduplicating builder for Wasm `TypeSection`.
pub(crate) struct TypePool {
    pub(crate) section: TypeSection,
    map: FxHashMap<(Vec<ValType>, Vec<ValType>), u32>,
}

impl TypePool {
    pub(crate) fn new() -> Self {
        Self {
            section: TypeSection::new(),
            map: FxHashMap::default(),
        }
    }

    pub(crate) fn intern(&mut self, params: Vec<ValType>, results: Vec<ValType>) -> u32 {
        let key = (params, results);
        if let Some(&idx) = self.map.get(&key) {
            return idx;
        }
        let idx = self.section.len();
        self.section.ty().function(key.0.clone(), key.1.clone());
        self.map.insert(key, idx);
        idx
    }
}

#[derive(Default)]
struct HelperNeeds {
    to_f64: bool,
    to_i32: bool,
    is_truthy: bool,
    f64_rem: bool,
    f64_pow: bool,
    strict_eq: bool,
    abstract_eq: bool,
}

fn scan_helper_needs(
    program: &CompiledProgram,
    chunk_indices: &[usize],
    analyses: &FxHashMap<usize, ChunkAnalysis>,
) -> HelperNeeds {
    let mut needs = HelperNeeds::default();
    for &cidx in chunk_indices {
        let chunk = &program.chunks[cidx];
        let analysis = &analyses[&cidx];
        for blk in &analysis.cfg.blocks {
            for &pc in &blk.body_pcs {
                match chunk.code[pc].op {
                    Op::Add
                    | Op::Sub
                    | Op::Mul
                    | Op::Div
                    | Op::AddIntImm
                    | Op::Inc
                    | Op::Dec
                    | Op::Neg
                    | Op::ToNumber
                    | Op::Lt
                    | Op::Lte
                    | Op::Gt
                    | Op::Gte => {
                        needs.to_f64 = true;
                    }
                    Op::Mod => {
                        needs.to_f64 = true;
                        needs.f64_rem = true;
                    }
                    Op::Pow => {
                        needs.to_f64 = true;
                        needs.f64_pow = true;
                    }
                    Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        needs.to_f64 = true;
                        needs.to_i32 = true;
                    }
                    Op::Not => {
                        needs.is_truthy = true;
                    }
                    Op::StrictEq | Op::StrictNeq => {
                        needs.strict_eq = true;
                    }
                    Op::Eq | Op::Neq => {
                        needs.to_f64 = true;
                        needs.strict_eq = true;
                        needs.abstract_eq = true;
                    }
                    Op::Call | Op::CallThis => {
                        if let Some(CallTarget::MathBuiltin(mop)) = analysis.call_targets.get(&pc) {
                            match mop {
                                MathOp::Imul | MathOp::Clz32 => {
                                    needs.to_f64 = true;
                                    needs.to_i32 = true;
                                }
                                _ => {
                                    needs.to_f64 = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::Branch { cond, .. } = blk.term {
                match cond {
                    CondKind::Truthy(_) => needs.is_truthy = true,
                    CondKind::Lt(..) | CondKind::Lte(..) | CondKind::Gt(..) | CondKind::Gte(..) => {
                        needs.to_f64 = true;
                    }
                    CondKind::StrictEq(..) | CondKind::StrictNeq(..) => {
                        needs.strict_eq = true;
                    }
                    CondKind::Nullish(_) => {}
                }
            }
        }
    }
    needs
}

/// Emit a complete NaN-boxed `.wasm` module exporting `exported_chunks` (each `(chunk_idx, name)`),
/// automatically including any transitive callees and internal helpers.
pub fn emit_nanboxed_module(
    program: &CompiledProgram,
    all_chunks: &[usize],
    exported_chunks: &[(usize, String)],
    analyses: &FxHashMap<usize, ChunkAnalysis>,
    pure_i32_chunks: &FxHashSet<usize>,
    options: CompileOptions,
) -> WasmCompileReport {
    let mut types = TypePool::new();
    let mut funcs = FunctionSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    // 1. Allocate function indices for needed internal helpers first.
    let needs = scan_helper_needs(program, all_chunks, analyses);
    let mut helpers = HelperIndices::default();
    let mut helper_bodies: Vec<Function> = Vec::new();
    let mut next_func_idx = 0u32;

    if needs.to_f64 {
        let ty = types.intern(vec![ValType::I64], vec![ValType::F64]);
        funcs.function(ty);
        helpers.to_f64 = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_to_f64_helper());
    }
    if needs.to_i32 {
        let ty = types.intern(vec![ValType::I64], vec![ValType::I32]);
        funcs.function(ty);
        helpers.to_i32 = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_to_i32_helper(helpers.to_f64.unwrap()));
    }
    if needs.is_truthy {
        let ty = types.intern(vec![ValType::I64], vec![ValType::I32]);
        funcs.function(ty);
        helpers.is_truthy = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_is_truthy_helper());
    }
    if needs.f64_rem {
        let ty = types.intern(vec![ValType::F64, ValType::F64], vec![ValType::F64]);
        funcs.function(ty);
        helpers.f64_rem = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_f64_rem_helper());
    }
    if needs.f64_pow {
        let ty = types.intern(vec![ValType::F64, ValType::F64], vec![ValType::F64]);
        funcs.function(ty);
        helpers.f64_pow = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_f64_pow_helper());
    }
    if needs.strict_eq {
        let ty = types.intern(vec![ValType::I64, ValType::I64], vec![ValType::I32]);
        funcs.function(ty);
        helpers.strict_eq = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_strict_eq_helper());
    }
    if needs.abstract_eq {
        let ty = types.intern(vec![ValType::I64, ValType::I64], vec![ValType::I32]);
        funcs.function(ty);
        helpers.abstract_eq = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_abstract_eq_helper(
            helpers.to_f64.unwrap(),
            helpers.strict_eq.unwrap(),
        ));
    }

    // 2. Assign Wasm function indices for every compiled chunk:
    //    - `boxed_idx[chunk_idx]`: full NaN-boxed i64 implementation
    //    - `fast_i32_idx[chunk_idx]`: speculative unboxed i32 -> i64 (>=0 payload, -1 bailout)
    //    - `entry_idx[chunk_idx]`: exported wrapper (or `boxed_idx` directly if not pure-i32)
    let mut boxed_idx: FxHashMap<usize, u32> = FxHashMap::default();
    let mut fast_i32_idx: FxHashMap<usize, u32> = FxHashMap::default();
    let mut entry_idx: FxHashMap<usize, u32> = FxHashMap::default();

    for &cidx in all_chunks {
        let pcount = program.chunks[cidx].param_count as usize;
        let ty_boxed = types.intern(vec![ValType::I64; pcount], vec![ValType::I64]);
        funcs.function(ty_boxed);
        let b_idx = next_func_idx;
        next_func_idx += 1;
        boxed_idx.insert(cidx, b_idx);

        if options.enable_i32_fast_path && pure_i32_chunks.contains(&cidx) {
            let ty_fast = types.intern(vec![ValType::I32; pcount], vec![ValType::I64]);
            funcs.function(ty_fast);
            let f_idx = next_func_idx;
            next_func_idx += 1;
            fast_i32_idx.insert(cidx, f_idx);

            // Wrapper with NaN-boxed signature dispatching to fast_i32 on all-int args!
            funcs.function(ty_boxed);
            let w_idx = next_func_idx;
            next_func_idx += 1;
            entry_idx.insert(cidx, w_idx);
        } else {
            entry_idx.insert(cidx, b_idx);
        }
    }

    // 3. Emit exports.
    let mut export_infos = Vec::with_capacity(exported_chunks.len());
    for (cidx, name) in exported_chunks {
        let wasm_fn = entry_idx[cidx];
        exports.export(name, ExportKind::Func, wasm_fn);
        let analysis = &analyses[cidx];
        let strategy = if !options.force_br_table && analysis.cfg.is_reducible {
            LowerStrategy::Structured
        } else {
            LowerStrategy::BrTable
        };
        export_infos.push(ExportedFunctionInfo {
            name: name.clone(),
            chunk_idx: *cidx,
            param_count: program.chunks[*cidx].param_count,
            used_i32_fast_path: fast_i32_idx.contains_key(cidx),
            strategy,
            has_this_param: false,
        });
    }

    // 4. Emit code bodies in exact function-index order!
    for hb in &helper_bodies {
        codes.function(hb);
    }

    for &cidx in all_chunks {
        let chunk = &program.chunks[cidx];
        let analysis = &analyses[&cidx];

        let boxed_fn = emit_nanboxed_chunk(
            program,
            chunk,
            analysis,
            &boxed_idx,
            helpers,
            options.force_br_table,
        );
        codes.function(&boxed_fn);

        if let Some(&f_idx) = fast_i32_idx.get(&cidx) {
            let fast_fn = emit_speculative_i32_chunk(
                program,
                chunk,
                analysis,
                &fast_i32_idx,
                options.force_br_table,
            );
            codes.function(&fast_fn);

            let wrapper_fn = emit_i32_dispatch_wrapper(
                chunk.param_count as u32,
                f_idx,
                boxed_idx[&cidx],
            );
            codes.function(&wrapper_fn);
        }
    }

    // 5. Assemble binary Wasm module (Type -> Function -> Export -> Code).
    let mut module = Module::new();
    module
        .section(&types.section)
        .section(&funcs)
        .section(&exports)
        .section(&codes);

    WasmCompileReport {
        wasm_bytes: module.finish(),
        exports: export_infos,
        mode: CompileMode::Standalone,
        imported_host_fns: Vec::new(),
    }
}

/// Emit a raw unboxed pure-`i32` `.wasm` module (`(param i32 ...) (result i32)`)
/// with zero NaN-boxing and zero runtime helpers.
pub fn emit_raw_i32_module(
    program: &CompiledProgram,
    all_chunks: &[usize],
    exported_chunks: &[(usize, String)],
    analyses: &FxHashMap<usize, ChunkAnalysis>,
    options: CompileOptions,
) -> WasmCompileReport {
    let mut types = TypePool::new();
    let mut funcs = FunctionSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    let mut fn_idx_map: FxHashMap<usize, u32> = FxHashMap::default();
    for (i, &cidx) in all_chunks.iter().enumerate() {
        let pcount = program.chunks[cidx].param_count as usize;
        let ty = types.intern(vec![ValType::I32; pcount], vec![ValType::I32]);
        funcs.function(ty);
        fn_idx_map.insert(cidx, i as u32);
    }

    let mut export_infos = Vec::with_capacity(exported_chunks.len());
    for (cidx, name) in exported_chunks {
        exports.export(name, ExportKind::Func, fn_idx_map[cidx]);
        let analysis = &analyses[cidx];
        let strategy = if !options.force_br_table && analysis.cfg.is_reducible {
            LowerStrategy::Structured
        } else {
            LowerStrategy::BrTable
        };
        export_infos.push(ExportedFunctionInfo {
            name: name.clone(),
            chunk_idx: *cidx,
            param_count: program.chunks[*cidx].param_count,
            used_i32_fast_path: true,
            strategy,
            has_this_param: false,
        });
    }

    for &cidx in all_chunks {
        let chunk = &program.chunks[cidx];
        let analysis = &analyses[&cidx];
        let f = emit_raw_i32_chunk(program, chunk, analysis, &fn_idx_map, options.force_br_table);
        codes.function(&f);
    }

    let mut module = Module::new();
    module
        .section(&types.section)
        .section(&funcs)
        .section(&exports)
        .section(&codes);

    WasmCompileReport {
        wasm_bytes: module.finish(),
        exports: export_infos,
        mode: CompileMode::Standalone,
        imported_host_fns: Vec::new(),
    }
}

/// Wrapper `(param i64 ...) (result i64)` that checks whether all arguments are `TAG_INT`,
/// calls `fast_i32_fn`, and falls back to `boxed_fn` on non-int args or `i32` overflow (`-1`).
fn emit_i32_dispatch_wrapper(param_count: u32, fast_i32_fn: u32, boxed_fn: u32) -> Function {
    // One scratch i64 local to hold fast_i32_fn return value.
    let res_local = param_count;
    let mut f = Function::new([(1, ValType::I64)]);
    let mut ins = f.instructions();

    if param_count == 0 {
        ins.call(fast_i32_fn)
            .local_tee(res_local)
            .i64_const(0)
            .i64_ge_s()
            .if_(BlockType::Empty)
            .local_get(res_local)
            .i64_const(TAG_INT as i64)
            .i64_or()
            .return_()
            .end();
    } else {
        // Check all parameters have TAG_INT using XOR+OR+SHR trick!
        for p in 0..param_count {
            ins.local_get(p).i64_const(TAG_INT as i64).i64_xor();
            if p > 0 {
                ins.i64_or();
            }
        }
        ins.i64_const(48)
            .i64_shr_u()
            .i64_eqz()
            .if_(BlockType::Empty);
        for p in 0..param_count {
            ins.local_get(p).i32_wrap_i64();
        }
        ins.call(fast_i32_fn)
            .local_tee(res_local)
            .i64_const(0)
            .i64_ge_s()
            .if_(BlockType::Empty)
            .local_get(res_local)
            .i64_const(TAG_INT as i64)
            .i64_or()
            .return_()
            .end()
            .end();
    }

    // Fallback to full NaN-boxed implementation
    for p in 0..param_count {
        ins.local_get(p);
    }
    ins.call(boxed_fn).end();
    f
}

// ============================================================================
// 1. Full NaN-boxed `i64` emitter
// ============================================================================

struct NanBoxLocals {
    s_i64_a: u32,
    s_i32_a: u32,
    s_i32_b: u32,
    s_pc: u32,
    s_f64_a: u32,
}

fn emit_nanboxed_chunk(
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    boxed_idx: &FxHashMap<usize, u32>,
    helpers: HelperIndices,
    force_br_table: bool,
) -> Function {
    let param_count = chunk.param_count as u32;
    let num_regs = (chunk.max_regs as u32).max(param_count);
    let extra_reg_locals = num_regs - param_count;

    // Local layout:
    //   0 .. param_count           : params (i64)
    //   param_count .. num_regs    : register locals (i64)
    //   num_regs                   : s_i64_a (i64)
    //   num_regs + 1               : s_i32_a (i32)
    //   num_regs + 2               : s_i32_b (i32)
    //   num_regs + 3               : s_pc    (i32)
    //   num_regs + 4               : s_f64_a (f64)
    let locs = NanBoxLocals {
        s_i64_a: num_regs,
        s_i32_a: num_regs + 1,
        s_i32_b: num_regs + 2,
        s_pc: num_regs + 3,
        s_f64_a: num_regs + 4,
    };

    let mut f = Function::new([
        (extra_reg_locals + 1, ValType::I64),
        (3, ValType::I32),
        (1, ValType::F64),
    ]);
    let mut ins = f.instructions();

    // Initialize non-parameter registers to JavaScript `undefined`.
    for r in param_count..num_regs {
        ins.i64_const(VAL_UNDEFINED as i64).local_set(r);
    }

    let structured = if force_br_table {
        None
    } else {
        analysis.cfg.build_structured()
    };

    if let Some(root) = structured {
        emit_nb_structured(
            &mut ins, program, chunk, analysis, boxed_idx, helpers, &locs, &root,
        );
    } else {
        emit_nb_br_table(
            &mut ins, program, chunk, analysis, boxed_idx, helpers, &locs,
        );
    }

    ins.i64_const(VAL_UNDEFINED as i64).end();
    f
}

#[allow(clippy::too_many_arguments)]
fn emit_nb_structured(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    boxed_idx: &FxHashMap<usize, u32>,
    helpers: HelperIndices,
    locs: &NanBoxLocals,
    node: &StructuredNode,
) {
    match node {
        StructuredNode::Block { inner, after, .. } => {
            ins.block(BlockType::Empty);
            emit_nb_structured(ins, program, chunk, analysis, boxed_idx, helpers, locs, inner);
            ins.end();
            emit_nb_structured(ins, program, chunk, analysis, boxed_idx, helpers, locs, after);
        }
        StructuredNode::Loop { body, .. } => {
            ins.loop_(BlockType::Empty);
            emit_nb_structured(ins, program, chunk, analysis, boxed_idx, helpers, locs, body);
            ins.end();
        }
        StructuredNode::Basic { blk, term } => {
            for &pc in &analysis.cfg.blocks[*blk].body_pcs {
                emit_nb_instr(ins, program, chunk, analysis, pc, boxed_idx, helpers, locs);
            }
            match term {
                StructuredTerm::Return(r) => {
                    ins.local_get(*r as u32).return_();
                }
                StructuredTerm::ReturnUndefined => {
                    ins.i64_const(VAL_UNDEFINED as i64).return_();
                }
                StructuredTerm::Br(depth) => {
                    ins.br(*depth);
                }
                StructuredTerm::Inline(child) => {
                    emit_nb_structured(
                        ins, program, chunk, analysis, boxed_idx, helpers, locs, child,
                    );
                }
                StructuredTerm::BranchBothBr {
                    cond,
                    then_depth,
                    else_depth,
                } => {
                    emit_nb_cond(ins, *cond, helpers);
                    ins.br_if(*then_depth).br(*else_depth);
                }
                StructuredTerm::BranchThenBr {
                    cond,
                    then_depth,
                    else_node,
                } => {
                    emit_nb_cond(ins, *cond, helpers);
                    ins.br_if(*then_depth);
                    emit_nb_structured(
                        ins, program, chunk, analysis, boxed_idx, helpers, locs, else_node,
                    );
                }
                StructuredTerm::BranchElseBr {
                    cond,
                    else_depth,
                    then_node,
                } => {
                    emit_nb_cond(ins, *cond, helpers);
                    ins.i32_eqz().br_if(*else_depth);
                    emit_nb_structured(
                        ins, program, chunk, analysis, boxed_idx, helpers, locs, then_node,
                    );
                }
                StructuredTerm::BranchIfElse {
                    cond,
                    then_node,
                    else_node,
                } => {
                    emit_nb_cond(ins, *cond, helpers);
                    ins.if_(BlockType::Empty);
                    emit_nb_structured(
                        ins, program, chunk, analysis, boxed_idx, helpers, locs, then_node,
                    );
                    ins.else_();
                    emit_nb_structured(
                        ins, program, chunk, analysis, boxed_idx, helpers, locs, else_node,
                    );
                    ins.end();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_nb_br_table(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    boxed_idx: &FxHashMap<usize, u32>,
    helpers: HelperIndices,
    locs: &NanBoxLocals,
) {
    let n = analysis.cfg.blocks.len();
    ins.i32_const(0).local_set(locs.s_pc);
    ins.loop_(BlockType::Empty);

    for _ in 0..n {
        ins.block(BlockType::Empty);
    }

    let targets: Vec<u32> = (0..n as u32).collect();
    let default_target = (n - 1) as u32;
    ins.local_get(locs.s_pc).br_table(targets, default_target);

    for (k, blk) in analysis.cfg.blocks.iter().enumerate() {
        ins.end(); // close block $b_k -> block k body starts here!
        for &pc in &blk.body_pcs {
            emit_nb_instr(ins, program, chunk, analysis, pc, boxed_idx, helpers, locs);
        }
        let dispatch_depth = (n - 1 - k) as u32;
        match blk.term {
            Terminator::Return(r) => {
                ins.local_get(r as u32).return_();
            }
            Terminator::ReturnUndefined => {
                ins.i64_const(VAL_UNDEFINED as i64).return_();
            }
            Terminator::Jump(dst) => {
                ins.i32_const(dst as i32)
                    .local_set(locs.s_pc)
                    .br(dispatch_depth);
            }
            Terminator::Branch {
                cond,
                then_blk,
                else_blk,
            } => {
                ins.i32_const(then_blk as i32).i32_const(else_blk as i32);
                emit_nb_cond(ins, cond, helpers);
                ins.select().local_set(locs.s_pc).br(dispatch_depth);
            }
        }
    }

    ins.end(); // close $dispatch loop
}

#[inline]
pub(crate) fn emit_is_int(ins: &mut InstructionSink<'_>, reg: u32) {
    ins.local_get(reg)
        .i64_const(48)
        .i64_shr_u()
        .i64_const(0xfff9)
        .i64_eq();
}

#[inline]
pub(crate) fn emit_both_int(ins: &mut InstructionSink<'_>, a: u32, b: u32) {
    ins.local_get(a)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .local_get(b)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .i64_or()
        .i64_const(48)
        .i64_shr_u()
        .i64_eqz();
}

#[inline]
pub(crate) fn emit_both_num(ins: &mut InstructionSink<'_>, a: u32, b: u32) {
    ins.local_get(a)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .local_get(b)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .i32_and();
}

/// Unbox a known-number (`< TAG_PRIM`) register to `f64`.
#[inline]
pub(crate) fn emit_unbox_num_to_f64(ins: &mut InstructionSink<'_>, reg: u32) {
    ins.local_get(reg)
        .i64_const(TAG_INT as i64)
        .i64_ge_u()
        .if_(BlockType::Result(ValType::F64))
        .local_get(reg)
        .i32_wrap_i64()
        .f64_convert_i32_s()
        .else_()
        .local_get(reg)
        .f64_reinterpret_i64()
        .end();
}

/// Box an `i32` currently on top of stack as `TAG_INT | u32`.
#[inline]
pub(crate) fn emit_box_i32_tos(ins: &mut InstructionSink<'_>) {
    ins.i64_extend_i32_u()
        .i64_const(TAG_INT as i64)
        .i64_or();
}

/// Box an `i64` in `val_local` as `TAG_INT | low32` if it fits in signed `i32`,
/// otherwise promote cleanly to IEEE-754 `f64` bits.
#[inline]
pub(crate) fn emit_box_i64_or_f64(ins: &mut InstructionSink<'_>, val_local: u32) {
    ins.local_get(val_local)
        .local_get(val_local)
        .i64_extend32_s()
        .i64_eq()
        .if_(BlockType::Result(ValType::I64))
        .local_get(val_local)
        .i64_const(PAYLOAD_MASK as i64)
        .i64_and()
        .i64_const(TAG_INT as i64)
        .i64_or()
        .else_()
        .local_get(val_local)
        .f64_convert_i64_s()
        .i64_reinterpret_f64()
        .end();
}

/// Evaluate a relational comparison (`<` or `<=`) leaving `i32` (`0` or `1`) on the stack.
fn emit_nb_rel_cmp(
    ins: &mut InstructionSink<'_>,
    lhs: u32,
    rhs: u32,
    is_lte: bool,
    helpers: HelperIndices,
) {
    emit_both_int(ins, lhs, rhs);
    ins.if_(BlockType::Result(ValType::I32));
    ins.local_get(lhs).i32_wrap_i64().local_get(rhs).i32_wrap_i64();
    if is_lte {
        ins.i32_le_s();
    } else {
        ins.i32_lt_s();
    }
    ins.else_();
    emit_both_num(ins, lhs, rhs);
    ins.if_(BlockType::Result(ValType::I32));
    emit_unbox_num_to_f64(ins, lhs);
    emit_unbox_num_to_f64(ins, rhs);
    if is_lte {
        ins.f64_le();
    } else {
        ins.f64_lt();
    }
    ins.else_();
    let to_f64 = helpers.to_f64.unwrap();
    ins.local_get(lhs)
        .call(to_f64)
        .local_get(rhs)
        .call(to_f64);
    if is_lte {
        ins.f64_le();
    } else {
        ins.f64_lt();
    }
    ins.end();
    ins.end();
}

/// Evaluate a NaN-boxed `CondKind` leaving `i32` (`0` or `1`) on the stack.
fn emit_nb_cond(ins: &mut InstructionSink<'_>, cond: CondKind, helpers: HelperIndices) {
    match cond {
        CondKind::Truthy(r) => {
            let reg = r as u32;
            // Inline fast path for Bool/Int before falling back to helper.
            ins.local_get(reg)
                .i64_const(VAL_TRUE as i64)
                .i64_eq()
                .if_(BlockType::Result(ValType::I32))
                .i32_const(1)
                .else_()
                .local_get(reg)
                .i64_const(VAL_FALSE as i64)
                .i64_eq()
                .if_(BlockType::Result(ValType::I32))
                .i32_const(0)
                .else_()
                .local_get(reg)
                .call(helpers.is_truthy.unwrap())
                .end()
                .end();
        }
        CondKind::Nullish(r) => {
            let reg = r as u32;
            ins.local_get(reg)
                .i64_const(VAL_UNDEFINED as i64)
                .i64_eq()
                .local_get(reg)
                .i64_const(VAL_NULL as i64)
                .i64_eq()
                .i32_or();
        }
        CondKind::Lt(a, b) => emit_nb_rel_cmp(ins, a as u32, b as u32, false, helpers),
        CondKind::Lte(a, b) => emit_nb_rel_cmp(ins, a as u32, b as u32, true, helpers),
        CondKind::Gt(a, b) => emit_nb_rel_cmp(ins, b as u32, a as u32, false, helpers),
        CondKind::Gte(a, b) => emit_nb_rel_cmp(ins, b as u32, a as u32, true, helpers),
        CondKind::StrictEq(a, b) => {
            emit_both_int(ins, a as u32, b as u32);
            ins.if_(BlockType::Result(ValType::I32))
                .local_get(a as u32)
                .local_get(b as u32)
                .i64_eq()
                .else_()
                .local_get(a as u32)
                .local_get(b as u32)
                .call(helpers.strict_eq.unwrap())
                .end();
        }
        CondKind::StrictNeq(a, b) => {
            emit_nb_cond(ins, CondKind::StrictEq(a, b), helpers);
            ins.i32_eqz();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_nb_instr(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    pc: usize,
    boxed_idx: &FxHashMap<usize, u32>,
    helpers: HelperIndices,
    locs: &NanBoxLocals,
) {
    let op_ins = chunk.code[pc];
    let dst = op_ins.dst as u32;
    let a = op_ins.a as u32;
    let b = op_ins.b as u32;

    match op_ins.op {
        Op::Move => {
            if dst != a {
                ins.local_get(a).local_set(dst);
            }
        }
        Op::LoadUndefined | Op::LoadThis => {
            ins.i64_const(VAL_UNDEFINED as i64).local_set(dst);
        }
        Op::LoadNull => {
            ins.i64_const(VAL_NULL as i64).local_set(dst);
        }
        Op::LoadBool => {
            ins.i64_const(box_bool(op_ins.flags != 0)).local_set(dst);
        }
        Op::LoadInt => {
            ins.i64_const(box_i32(op_ins.get_i32())).local_set(dst);
        }
        Op::LoadConst => {
            let ci = op_ins.get_u32() as usize;
            if let Constant::Float(f) = chunk.consts[ci] {
                ins.i64_const(box_f64(f)).local_set(dst);
            }
        }
        Op::GetGlobal => {
            let atom = Atom(op_ins.get_u32());
            if atom == atoms::NAN {
                ins.i64_const(CANONICAL_NAN as i64).local_set(dst);
            } else if atom == atoms::INFINITY {
                ins.i64_const(f64::INFINITY.to_bits() as i64).local_set(dst);
            } else if atom == atoms::UNDEFINED {
                ins.i64_const(VAL_UNDEFINED as i64).local_set(dst);
            } else if let Some(&target_idx) = analysis.global_fn_loads.get(&pc) {
                ins.i64_const((TAG_FN_REF | (target_idx as u64)) as i64)
                    .local_set(dst);
            } else {
                // Math object marker (never escaped)
                ins.i64_const(VAL_UNDEFINED as i64).local_set(dst);
            }
        }
        Op::CreateClosure => {
            let target_idx = chunk.resolve_closure_chunk(op_ins.get_u32()) as u64;
            ins.i64_const((TAG_FN_REF | target_idx) as i64)
                .local_set(dst);
        }
        Op::GetProp => {
            if let Some(&rw) = analysis.prop_rewrites.get(&pc) {
                match rw {
                    PropRewrite::MathConst(v) => {
                        ins.i64_const(box_f64(v)).local_set(dst);
                    }
                    PropRewrite::MathFn(_) => {
                        ins.i64_const(VAL_UNDEFINED as i64).local_set(dst);
                    }
                }
            }
        }
        Op::Add => {
            let to_f64 = helpers.to_f64.unwrap();
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .local_get(b)
                .i64_extend32_s()
                .i64_add()
                .local_set(locs.s_i64_a);
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.else_();
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_add().i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .f64_add()
                .i64_reinterpret_f64();
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Sub => {
            let to_f64 = helpers.to_f64.unwrap();
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .local_get(b)
                .i64_extend32_s()
                .i64_sub()
                .local_set(locs.s_i64_a);
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.else_();
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_sub().i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .f64_sub()
                .i64_reinterpret_f64();
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Mul => {
            let to_f64 = helpers.to_f64.unwrap();
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .local_get(b)
                .i64_extend32_s()
                .i64_mul()
                .local_set(locs.s_i64_a);
            // Check `-0.0`: prod == 0 && (a_i32 | b_i32) < 0
            ins.local_get(locs.s_i64_a)
                .i64_eqz()
                .local_get(a)
                .i32_wrap_i64()
                .local_get(b)
                .i32_wrap_i64()
                .i32_or()
                .i32_const(0)
                .i32_lt_s()
                .i32_and()
                .if_(BlockType::Result(ValType::I64))
                .i64_const(NEG_ZERO_BITS as i64)
                .else_();
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.end();
            ins.else_();
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_mul().i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .f64_mul()
                .i64_reinterpret_f64();
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Div => {
            let to_f64 = helpers.to_f64.unwrap();
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_div().i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .f64_div()
                .i64_reinterpret_f64();
            ins.end();
            ins.local_set(dst);
        }
        Op::Mod => {
            let to_f64 = helpers.to_f64.unwrap();
            let f64_rem = helpers.f64_rem.unwrap();
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i32_wrap_i64()
                .local_set(locs.s_i32_a)
                .local_get(b)
                .i32_wrap_i64()
                .local_tee(locs.s_i32_b)
                .i32_eqz()
                .if_(BlockType::Result(ValType::I64))
                .i64_const(CANONICAL_NAN as i64)
                .else_()
                .local_get(locs.s_i32_a)
                .local_get(locs.s_i32_b)
                .i32_rem_s()
                .local_tee(locs.s_i32_b)
                .i32_eqz()
                .local_get(locs.s_i32_a)
                .i32_const(0)
                .i32_lt_s()
                .i32_and()
                .if_(BlockType::Result(ValType::I64))
                .i64_const(NEG_ZERO_BITS as i64)
                .else_()
                .local_get(locs.s_i32_b);
            emit_box_i32_tos(ins);
            ins.end().end();
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .call(f64_rem)
                .i64_reinterpret_f64();
            ins.end();
            ins.local_set(dst);
        }
        Op::Pow => {
            let to_f64 = helpers.to_f64.unwrap();
            let f64_pow = helpers.f64_pow.unwrap();
            ins.local_get(a)
                .call(to_f64)
                .local_get(b)
                .call(to_f64)
                .call(f64_pow)
                .i64_reinterpret_f64()
                .local_set(dst);
        }
        Op::AddIntImm => {
            let imm = op_ins.b as i16 as i64;
            let to_f64 = helpers.to_f64.unwrap();
            emit_is_int(ins, a);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .i64_const(imm)
                .i64_add()
                .local_set(locs.s_i64_a);
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.else_();
            ins.local_get(a)
                .call(to_f64)
                .f64_const(Ieee64::from(imm as f64))
                .f64_add()
                .i64_reinterpret_f64();
            ins.end();
            ins.local_set(dst);
        }
        Op::Inc | Op::Dec => {
            let delta = if op_ins.op == Op::Inc { 1i64 } else { -1i64 };
            let to_f64 = helpers.to_f64.unwrap();
            emit_is_int(ins, dst);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(dst)
                .i64_extend32_s()
                .i64_const(delta)
                .i64_add()
                .local_set(locs.s_i64_a);
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.else_();
            ins.local_get(dst)
                .call(to_f64)
                .f64_const(Ieee64::from(delta as f64))
                .f64_add()
                .i64_reinterpret_f64();
            ins.end();
            ins.local_set(dst);
        }
        Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
            let to_i32 = helpers.to_i32.unwrap();
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Empty)
                .local_get(a)
                .i32_wrap_i64()
                .local_set(locs.s_i32_a)
                .local_get(b)
                .i32_wrap_i64()
                .local_set(locs.s_i32_b)
                .else_()
                .local_get(a)
                .call(to_i32)
                .local_set(locs.s_i32_a)
                .local_get(b)
                .call(to_i32)
                .local_set(locs.s_i32_b)
                .end();

            ins.local_get(locs.s_i32_a).local_get(locs.s_i32_b);
            match op_ins.op {
                Op::BitAnd => {
                    ins.i32_and();
                    emit_box_i32_tos(ins);
                }
                Op::BitOr => {
                    ins.i32_or();
                    emit_box_i32_tos(ins);
                }
                Op::BitXor => {
                    ins.i32_xor();
                    emit_box_i32_tos(ins);
                }
                Op::Shl => {
                    ins.i32_shl();
                    emit_box_i32_tos(ins);
                }
                Op::Shr => {
                    ins.i32_shr_s();
                    emit_box_i32_tos(ins);
                }
                Op::Ushr => {
                    ins.i32_shr_u()
                        .local_tee(locs.s_i32_a)
                        .i32_const(0)
                        .i32_ge_s()
                        .if_(BlockType::Result(ValType::I64))
                        .local_get(locs.s_i32_a);
                    emit_box_i32_tos(ins);
                    ins.else_()
                        .local_get(locs.s_i32_a)
                        .f64_convert_i32_u()
                        .i64_reinterpret_f64()
                        .end();
                }
                _ => unreachable!(),
            }
            ins.local_set(dst);
        }
        Op::BitNot => {
            let to_i32 = helpers.to_i32.unwrap();
            emit_is_int(ins, a);
            ins.if_(BlockType::Result(ValType::I32))
                .local_get(a)
                .i32_wrap_i64()
                .else_()
                .local_get(a)
                .call(to_i32)
                .end()
                .i32_const(-1)
                .i32_xor();
            emit_box_i32_tos(ins);
            ins.local_set(dst);
        }
        Op::Neg => {
            let to_f64 = helpers.to_f64.unwrap();
            emit_is_int(ins, a);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a).i32_wrap_i64().local_tee(locs.s_i32_a);
            // If 0 -> -0.0; if i32::MIN -> +2147483648.0; else box_i32(0 - x)
            ins.i32_eqz()
                .local_get(locs.s_i32_a)
                .i32_const(i32::MIN)
                .i32_eq()
                .i32_or()
                .if_(BlockType::Result(ValType::I64))
                .local_get(locs.s_i32_a)
                .f64_convert_i32_s()
                .f64_neg()
                .i64_reinterpret_f64()
                .else_()
                .i32_const(0)
                .local_get(locs.s_i32_a)
                .i32_sub();
            emit_box_i32_tos(ins);
            ins.end();
            ins.else_();
            ins.local_get(a).call(to_f64).f64_neg().i64_reinterpret_f64();
            ins.end();
            ins.local_set(dst);
        }
        Op::ToNumber => {
            let to_f64 = helpers.to_f64.unwrap();
            ins.local_get(a)
                .i64_const(TAG_PRIM as i64)
                .i64_lt_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(a)
                .else_()
                .local_get(a)
                .call(to_f64)
                .i64_reinterpret_f64()
                .end()
                .local_set(dst);
        }
        Op::Not => {
            ins.i64_const(VAL_FALSE as i64)
                .i64_const(VAL_TRUE as i64);
            emit_nb_cond(ins, CondKind::Truthy(op_ins.a), helpers);
            ins.select().local_set(dst);
        }
        Op::StrictEq | Op::StrictNeq => {
            let (t_val, f_val) = if op_ins.op == Op::StrictEq {
                (VAL_TRUE as i64, VAL_FALSE as i64)
            } else {
                (VAL_FALSE as i64, VAL_TRUE as i64)
            };
            ins.i64_const(t_val).i64_const(f_val);
            emit_nb_cond(ins, CondKind::StrictEq(op_ins.a, op_ins.b), helpers);
            ins.select().local_set(dst);
        }
        Op::Eq | Op::Neq => {
            let (t_val, f_val) = if op_ins.op == Op::Eq {
                (VAL_TRUE as i64, VAL_FALSE as i64)
            } else {
                (VAL_FALSE as i64, VAL_TRUE as i64)
            };
            ins.i64_const(t_val)
                .i64_const(f_val)
                .local_get(a)
                .local_get(b)
                .call(helpers.abstract_eq.unwrap())
                .select()
                .local_set(dst);
        }
        Op::Lt | Op::Lte | Op::Gt | Op::Gte => {
            let (lhs, rhs, is_lte) = match op_ins.op {
                Op::Lt => (a, b, false),
                Op::Lte => (a, b, true),
                Op::Gt => (b, a, false),
                Op::Gte => (b, a, true),
                _ => unreachable!(),
            };
            ins.i64_const(VAL_TRUE as i64)
                .i64_const(VAL_FALSE as i64);
            emit_nb_rel_cmp(ins, lhs, rhs, is_lte, helpers);
            ins.select().local_set(dst);
        }
        Op::Call | Op::CallThis => {
            let arg_base = if op_ins.op == Op::CallThis {
                b + 1
            } else {
                b
            };
            let argc = op_ins.flags as u32;
            match analysis.call_targets.get(&pc) {
                Some(&CallTarget::Chunk(target_idx)) => {
                    let target_params = program.chunks[target_idx].param_count as u32;
                    for i in 0..target_params {
                        if i < argc {
                            ins.local_get(arg_base + i);
                        } else {
                            ins.i64_const(VAL_UNDEFINED as i64);
                        }
                    }
                    ins.call(boxed_idx[&target_idx]).local_set(dst);
                }
                Some(&CallTarget::MathBuiltin(mop)) => {
                    emit_nb_math_call(ins, mop, arg_base, argc, dst, helpers, locs);
                }
                None => {}
            }
        }
        _ => {}
    }
}

fn emit_nb_math_call(
    ins: &mut InstructionSink<'_>,
    mop: MathOp,
    arg_base: u32,
    argc: u32,
    dst: u32,
    helpers: HelperIndices,
    locs: &NanBoxLocals,
) {
    match mop {
        MathOp::Sqrt | MathOp::Abs | MathOp::Floor | MathOp::Ceil | MathOp::Trunc => {
            if argc == 0 {
                ins.i64_const(CANONICAL_NAN as i64).local_set(dst);
                return;
            }
            let to_f64 = helpers.to_f64.unwrap();
            ins.local_get(arg_base).call(to_f64);
            match mop {
                MathOp::Sqrt => {
                    ins.f64_sqrt();
                }
                MathOp::Abs => {
                    ins.f64_abs();
                }
                MathOp::Floor => {
                    ins.f64_floor();
                }
                MathOp::Ceil => {
                    ins.f64_ceil();
                }
                MathOp::Trunc => {
                    ins.f64_trunc();
                }
                _ => unreachable!(),
            }
            ins.i64_reinterpret_f64().local_set(dst);
        }
        MathOp::Min | MathOp::Max => {
            let to_f64 = helpers.to_f64.unwrap();
            if argc == 0 {
                let v = if mop == MathOp::Min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                ins.i64_const(v.to_bits() as i64).local_set(dst);
                return;
            }
            ins.local_get(arg_base).call(to_f64).local_set(locs.s_f64_a);
            for i in 1..argc {
                ins.local_get(locs.s_f64_a)
                    .local_get(arg_base + i)
                    .call(to_f64);
                if mop == MathOp::Min {
                    ins.f64_min();
                } else {
                    ins.f64_max();
                }
                ins.local_set(locs.s_f64_a);
            }
            ins.local_get(locs.s_f64_a)
                .i64_reinterpret_f64()
                .local_set(dst);
        }
        MathOp::Imul => {
            let to_i32 = helpers.to_i32.unwrap();
            if argc >= 1 {
                ins.local_get(arg_base).call(to_i32);
            } else {
                ins.i32_const(0);
            }
            if argc >= 2 {
                ins.local_get(arg_base + 1).call(to_i32);
            } else {
                ins.i32_const(0);
            }
            ins.i32_mul();
            emit_box_i32_tos(ins);
            ins.local_set(dst);
        }
        MathOp::Clz32 => {
            let to_i32 = helpers.to_i32.unwrap();
            if argc >= 1 {
                ins.local_get(arg_base).call(to_i32);
            } else {
                ins.i32_const(0);
            }
            ins.i32_clz();
            emit_box_i32_tos(ins);
            ins.local_set(dst);
        }
    }
}

// ============================================================================
// 2. Speculative Unboxed `i32` Fast-Path Emitter (with exact overflow bailout)
// ============================================================================

struct I32Locals {
    s_i64: u32,
    s_i32_a: u32,
    s_pc: u32,
}

fn emit_speculative_i32_chunk(
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    fast_i32_idx: &FxHashMap<usize, u32>,
    force_br_table: bool,
) -> Function {
    emit_i32_chunk_impl(program, chunk, analysis, fast_i32_idx, force_br_table, true)
}

fn emit_raw_i32_chunk(
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    fn_idx_map: &FxHashMap<usize, u32>,
    force_br_table: bool,
) -> Function {
    emit_i32_chunk_impl(program, chunk, analysis, fn_idx_map, force_br_table, false)
}

fn emit_i32_chunk_impl(
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    callee_idx: &FxHashMap<usize, u32>,
    force_br_table: bool,
    checked_bailout: bool,
) -> Function {
    let param_count = chunk.param_count as u32;
    let num_regs = (chunk.max_regs as u32).max(param_count);
    let extra_reg_locals = num_regs - param_count;

    // Local layout:
    //   0 .. param_count          : params (i32)
    //   param_count .. num_regs   : register locals (i32)
    //   num_regs                  : s_i32_a (i32)
    //   num_regs + 1              : s_pc    (i32)
    //   num_regs + 2              : s_i64   (i64)
    let locs = I32Locals {
        s_i32_a: num_regs,
        s_pc: num_regs + 1,
        s_i64: num_regs + 2,
    };

    let mut f = if checked_bailout {
        Function::new([(extra_reg_locals + 2, ValType::I32), (1, ValType::I64)])
    } else {
        Function::new([(extra_reg_locals + 2, ValType::I32)])
    };
    let mut ins = f.instructions();

    let structured = if force_br_table {
        None
    } else {
        analysis.cfg.build_structured()
    };

    if let Some(root) = structured {
        emit_i32_structured(
            &mut ins,
            program,
            chunk,
            analysis,
            callee_idx,
            &locs,
            checked_bailout,
            &root,
        );
    } else {
        emit_i32_br_table(
            &mut ins,
            program,
            chunk,
            analysis,
            callee_idx,
            &locs,
            checked_bailout,
        );
    }

    if checked_bailout {
        ins.i64_const(-1).end();
    } else {
        ins.i32_const(0).end();
    }
    f
}

#[allow(clippy::too_many_arguments)]
fn emit_i32_structured(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    callee_idx: &FxHashMap<usize, u32>,
    locs: &I32Locals,
    checked_bailout: bool,
    node: &StructuredNode,
) {
    match node {
        StructuredNode::Block { inner, after, .. } => {
            ins.block(BlockType::Empty);
            emit_i32_structured(
                ins, program, chunk, analysis, callee_idx, locs, checked_bailout, inner,
            );
            ins.end();
            emit_i32_structured(
                ins, program, chunk, analysis, callee_idx, locs, checked_bailout, after,
            );
        }
        StructuredNode::Loop { body, .. } => {
            ins.loop_(BlockType::Empty);
            emit_i32_structured(
                ins, program, chunk, analysis, callee_idx, locs, checked_bailout, body,
            );
            ins.end();
        }
        StructuredNode::Basic { blk, term } => {
            for &pc in &analysis.cfg.blocks[*blk].body_pcs {
                emit_i32_instr(
                    ins, program, chunk, analysis, pc, callee_idx, locs, checked_bailout,
                );
            }
            match term {
                StructuredTerm::Return(r) => {
                    ins.local_get(*r as u32);
                    if checked_bailout {
                        ins.i64_extend_i32_u();
                    }
                    ins.return_();
                }
                StructuredTerm::ReturnUndefined => {
                    if checked_bailout {
                        ins.i64_const(-1).return_();
                    } else {
                        ins.i32_const(0).return_();
                    }
                }
                StructuredTerm::Br(depth) => {
                    ins.br(*depth);
                }
                StructuredTerm::Inline(child) => {
                    emit_i32_structured(
                        ins, program, chunk, analysis, callee_idx, locs, checked_bailout, child,
                    );
                }
                StructuredTerm::BranchBothBr {
                    cond,
                    then_depth,
                    else_depth,
                } => {
                    emit_i32_cond(ins, *cond);
                    ins.br_if(*then_depth).br(*else_depth);
                }
                StructuredTerm::BranchThenBr {
                    cond,
                    then_depth,
                    else_node,
                } => {
                    emit_i32_cond(ins, *cond);
                    ins.br_if(*then_depth);
                    emit_i32_structured(
                        ins, program, chunk, analysis, callee_idx, locs, checked_bailout, else_node,
                    );
                }
                StructuredTerm::BranchElseBr {
                    cond,
                    else_depth,
                    then_node,
                } => {
                    emit_i32_cond(ins, *cond);
                    ins.i32_eqz().br_if(*else_depth);
                    emit_i32_structured(
                        ins, program, chunk, analysis, callee_idx, locs, checked_bailout, then_node,
                    );
                }
                StructuredTerm::BranchIfElse {
                    cond,
                    then_node,
                    else_node,
                } => {
                    emit_i32_cond(ins, *cond);
                    ins.if_(BlockType::Empty);
                    emit_i32_structured(
                        ins, program, chunk, analysis, callee_idx, locs, checked_bailout, then_node,
                    );
                    ins.else_();
                    emit_i32_structured(
                        ins, program, chunk, analysis, callee_idx, locs, checked_bailout, else_node,
                    );
                    ins.end();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_i32_br_table(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    callee_idx: &FxHashMap<usize, u32>,
    locs: &I32Locals,
    checked_bailout: bool,
) {
    let n = analysis.cfg.blocks.len();
    ins.i32_const(0).local_set(locs.s_pc);
    ins.loop_(BlockType::Empty);

    for _ in 0..n {
        ins.block(BlockType::Empty);
    }

    let targets: Vec<u32> = (0..n as u32).collect();
    let default_target = (n - 1) as u32;
    ins.local_get(locs.s_pc).br_table(targets, default_target);

    for (k, blk) in analysis.cfg.blocks.iter().enumerate() {
        ins.end();
        for &pc in &blk.body_pcs {
            emit_i32_instr(
                ins, program, chunk, analysis, pc, callee_idx, locs, checked_bailout,
            );
        }
        let dispatch_depth = (n - 1 - k) as u32;
        match blk.term {
            Terminator::Return(r) => {
                ins.local_get(r as u32);
                if checked_bailout {
                    ins.i64_extend_i32_u();
                }
                ins.return_();
            }
            Terminator::ReturnUndefined => {
                if checked_bailout {
                    ins.i64_const(-1).return_();
                } else {
                    ins.i32_const(0).return_();
                }
            }
            Terminator::Jump(dst) => {
                ins.i32_const(dst as i32)
                    .local_set(locs.s_pc)
                    .br(dispatch_depth);
            }
            Terminator::Branch {
                cond,
                then_blk,
                else_blk,
            } => {
                ins.i32_const(then_blk as i32).i32_const(else_blk as i32);
                emit_i32_cond(ins, cond);
                ins.select().local_set(locs.s_pc).br(dispatch_depth);
            }
        }
    }

    ins.end();
}

#[inline]
fn emit_i32_cond(ins: &mut InstructionSink<'_>, cond: CondKind) {
    match cond {
        CondKind::Truthy(r) => {
            ins.local_get(r as u32).i32_const(0).i32_ne();
        }
        CondKind::Nullish(_) => {
            ins.i32_const(0);
        }
        CondKind::Lt(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_lt_s();
        }
        CondKind::Lte(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_le_s();
        }
        CondKind::Gt(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_gt_s();
        }
        CondKind::Gte(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_ge_s();
        }
        CondKind::StrictEq(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_eq();
        }
        CondKind::StrictNeq(a, b) => {
            ins.local_get(a as u32).local_get(b as u32).i32_ne();
        }
    }
}

/// Check if `locs.s_i64` fits in signed `i32`; bail out with `-1i64` if it overflowed,
/// otherwise store wrapped `i32` into `dst`.
#[inline]
fn emit_i32_check_ovf_and_store(ins: &mut InstructionSink<'_>, s_i64: u32, dst: u32) {
    ins.local_get(s_i64)
        .local_get(s_i64)
        .i64_extend32_s()
        .i64_ne()
        .if_(BlockType::Empty)
        .i64_const(-1)
        .return_()
        .end()
        .local_get(s_i64)
        .i32_wrap_i64()
        .local_set(dst);
}

#[allow(clippy::too_many_arguments)]
fn emit_i32_instr(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    pc: usize,
    callee_idx: &FxHashMap<usize, u32>,
    locs: &I32Locals,
    checked_bailout: bool,
) {
    let op_ins = chunk.code[pc];
    let dst = op_ins.dst as u32;
    let a = op_ins.a as u32;
    let b = op_ins.b as u32;

    match op_ins.op {
        Op::Move => {
            if dst != a {
                ins.local_get(a).local_set(dst);
            }
        }
        Op::LoadInt => {
            ins.i32_const(op_ins.get_i32()).local_set(dst);
        }
        Op::GetGlobal | Op::CreateClosure | Op::GetProp => {
            // Function / Math reference used statically at Call/CallThis; no runtime value needed.
        }
        Op::Add => {
            if checked_bailout {
                ins.local_get(a)
                    .i64_extend_i32_s()
                    .local_get(b)
                    .i64_extend_i32_s()
                    .i64_add()
                    .local_set(locs.s_i64);
                emit_i32_check_ovf_and_store(ins, locs.s_i64, dst);
            } else {
                ins.local_get(a).local_get(b).i32_add().local_set(dst);
            }
        }
        Op::Sub => {
            if checked_bailout {
                ins.local_get(a)
                    .i64_extend_i32_s()
                    .local_get(b)
                    .i64_extend_i32_s()
                    .i64_sub()
                    .local_set(locs.s_i64);
                emit_i32_check_ovf_and_store(ins, locs.s_i64, dst);
            } else {
                ins.local_get(a).local_get(b).i32_sub().local_set(dst);
            }
        }
        Op::Mul => {
            if checked_bailout {
                ins.local_get(a)
                    .i64_extend_i32_s()
                    .local_get(b)
                    .i64_extend_i32_s()
                    .i64_mul()
                    .local_set(locs.s_i64);
                // Bail out on `-0.0` (prod == 0 && (a | b) < 0)
                ins.local_get(locs.s_i64)
                    .i64_eqz()
                    .local_get(a)
                    .local_get(b)
                    .i32_or()
                    .i32_const(0)
                    .i32_lt_s()
                    .i32_and()
                    .if_(BlockType::Empty)
                    .i64_const(-1)
                    .return_()
                    .end();
                emit_i32_check_ovf_and_store(ins, locs.s_i64, dst);
            } else {
                ins.local_get(a).local_get(b).i32_mul().local_set(dst);
            }
        }
        Op::Mod => {
            if checked_bailout {
                // Bail out if b == 0 or (a < 0 && a % b == 0 -> -0.0)
                ins.local_get(b)
                    .i32_eqz()
                    .if_(BlockType::Empty)
                    .i64_const(-1)
                    .return_()
                    .end();
                ins.local_get(a)
                    .local_get(b)
                    .i32_rem_s()
                    .local_tee(locs.s_i32_a)
                    .i32_eqz()
                    .local_get(a)
                    .i32_const(0)
                    .i32_lt_s()
                    .i32_and()
                    .if_(BlockType::Empty)
                    .i64_const(-1)
                    .return_()
                    .end()
                    .local_get(locs.s_i32_a)
                    .local_set(dst);
            } else {
                ins.local_get(a).local_get(b).i32_rem_s().local_set(dst);
            }
        }
        Op::AddIntImm => {
            let imm = op_ins.b as i16 as i32;
            if checked_bailout {
                ins.local_get(a)
                    .i64_extend_i32_s()
                    .i64_const(imm as i64)
                    .i64_add()
                    .local_set(locs.s_i64);
                emit_i32_check_ovf_and_store(ins, locs.s_i64, dst);
            } else {
                ins.local_get(a).i32_const(imm).i32_add().local_set(dst);
            }
        }
        Op::Inc | Op::Dec => {
            let delta = if op_ins.op == Op::Inc { 1i32 } else { -1i32 };
            if checked_bailout {
                ins.local_get(dst)
                    .i64_extend_i32_s()
                    .i64_const(delta as i64)
                    .i64_add()
                    .local_set(locs.s_i64);
                emit_i32_check_ovf_and_store(ins, locs.s_i64, dst);
            } else {
                ins.local_get(dst).i32_const(delta).i32_add().local_set(dst);
            }
        }
        Op::BitAnd => {
            ins.local_get(a).local_get(b).i32_and().local_set(dst);
        }
        Op::BitOr => {
            ins.local_get(a).local_get(b).i32_or().local_set(dst);
        }
        Op::BitXor => {
            ins.local_get(a).local_get(b).i32_xor().local_set(dst);
        }
        Op::Shl => {
            ins.local_get(a).local_get(b).i32_shl().local_set(dst);
        }
        Op::Shr => {
            ins.local_get(a).local_get(b).i32_shr_s().local_set(dst);
        }
        Op::Ushr => {
            ins.local_get(a).local_get(b).i32_shr_u();
            if checked_bailout {
                ins.local_tee(locs.s_i32_a)
                    .i32_const(0)
                    .i32_lt_s()
                    .if_(BlockType::Empty)
                    .i64_const(-1)
                    .return_()
                    .end()
                    .local_get(locs.s_i32_a);
            }
            ins.local_set(dst);
        }
        Op::BitNot => {
            ins.local_get(a).i32_const(-1).i32_xor().local_set(dst);
        }
        Op::Neg => {
            if checked_bailout {
                ins.local_get(a)
                    .i32_eqz()
                    .local_get(a)
                    .i32_const(i32::MIN)
                    .i32_eq()
                    .i32_or()
                    .if_(BlockType::Empty)
                    .i64_const(-1)
                    .return_()
                    .end();
            }
            ins.i32_const(0).local_get(a).i32_sub().local_set(dst);
        }
        Op::Call | Op::CallThis => {
            let arg_base = if op_ins.op == Op::CallThis { b + 1 } else { b };
            match analysis.call_targets.get(&pc) {
                Some(&CallTarget::Chunk(target_idx)) => {
                    let target_params = program.chunks[target_idx].param_count as u32;
                    for i in 0..target_params {
                        ins.local_get(arg_base + i);
                    }
                    ins.call(callee_idx[&target_idx]);
                    if checked_bailout {
                        ins.local_tee(locs.s_i64)
                            .i64_const(0)
                            .i64_lt_s()
                            .if_(BlockType::Empty)
                            .i64_const(-1)
                            .return_()
                            .end()
                            .local_get(locs.s_i64)
                            .i32_wrap_i64()
                            .local_set(dst);
                    } else {
                        ins.local_set(dst);
                    }
                }
                Some(&CallTarget::MathBuiltin(MathOp::Imul)) => {
                    ins.local_get(arg_base)
                        .local_get(arg_base + 1)
                        .i32_mul()
                        .local_set(dst);
                }
                Some(&CallTarget::MathBuiltin(MathOp::Clz32)) => {
                    ins.local_get(arg_base).i32_clz().local_set(dst);
                }
                _ => {}
            }
        }
        _ => {}
    }
}

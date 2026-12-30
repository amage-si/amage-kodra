//! Dynamic Host ABI WebAssembly code generator (`CompileMode::DynamicHost`).
//!
//! Compiles Kodra bytecode into compact `wasm32` modules that:
//! - Keep all numeric (`i32` / `f64`), primitive, bitwise, comparison, and structured
//!   control-flow fast paths 100% inline inside WebAssembly with zero host calls.
//! - Import only the `"kodra"` host functions actually used by the compiled chunks,
//!   backed by a live `kodra_vm::Vm` inside `wasmtime::Store<Vm>`.
//! - Export a 1-page (64 KiB) linear memory (`"memory"`) and mutable downward bump
//!   stack pointer (`"__kodra_sp"`) so arbitrarily nested / recursive dynamic calls,
//!   object literals, arrays, and string concatenations never overwrite each other's
//!   argument buffers.
//! - Propagate JavaScript exceptions cleanly across any depth of Wasm frames via
//!   `JIT_EXCEPTION_BITS` while always restoring `$sp`.

use crate::analysis::{CallTarget, ChunkAnalysis};
use crate::cfg::{CondKind, LowerStrategy, StructuredNode, StructuredTerm, Terminator};
use crate::emit::{
    emit_both_int, emit_both_num, emit_box_i32_tos, emit_box_i64_or_f64, emit_is_int,
    emit_unbox_num_to_f64, CompileMode, DynamicCompileOptions, ExportedFunctionInfo, TypePool,
    WasmCompileReport,
};
use crate::helpers::{build_f64_rem_helper, build_to_f64_helper, build_to_i32_helper};
use crate::value::{
    box_bool, box_f64, box_i32, CANONICAL_NAN, JIT_EXCEPTION_BITS, NEG_ZERO_BITS, TAG_BIGINT,
    TAG_INT, TAG_MASK, TAG_PRIM, TAG_STR, VAL_EMPTY, VAL_FALSE, VAL_NULL, VAL_TRUE, VAL_UNDEFINED,
};
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, CompiledProgram, Constant, Op};
use rustc_hash::{FxHashMap, FxHashSet};
use wasm_encoder::{
    BlockType, CodeSection, ConstExpr, EntityType, ExportKind, ExportSection, Function,
    FunctionSection, GlobalSection, GlobalType, Ieee64, ImportSection, InstructionSink, MemArg,
    MemArgTarget, MemorySection, MemoryType, Module, ValType,
};

/// Host import namespace used by `CompileMode::DynamicHost` modules.
pub const KODRA_HOST_MODULE: &str = "kodra";

/// Exported name of the Wasm linear memory scratch buffer.
pub const KODRA_MEMORY_EXPORT: &str = "memory";

/// Exported name of the mutable `i32` downward stack pointer global for linear memory frames.
pub const KODRA_SP_EXPORT: &str = "__kodra_sp";

/// Initial linear memory size in 64 KiB Wasm pages (1 page = 65,536 bytes).
pub const INITIAL_MEM_PAGES: u64 = 1;

/// Initial value of `$sp` (top of the 1-page linear memory buffer).
pub const INITIAL_SP: i32 = (INITIAL_MEM_PAGES as i32) * 65_536;

const SP_GLOBAL_IDX: u32 = 0;

#[derive(Default)]
struct DynamicNeeds {
    // Host imports ("kodra".*)
    add: bool,
    sub: bool,
    mul: bool,
    div: bool,
    rem: bool,
    pow: bool,
    lt: bool,
    lte: bool,
    eq: bool,
    strict_eq: bool,
    is_truthy: bool,
    to_number: bool,
    js_typeof: bool,
    typeof_global: bool,
    load_const: bool,
    get_global: bool,
    set_global: bool,
    get_prop: bool,
    set_prop: bool,
    define_prop: bool,
    define_method: bool,
    define_computed_prop: bool,
    delete_prop: bool,
    get_elem: bool,
    set_elem: bool,
    delete_elem: bool,
    get_length: bool,
    new_object: bool,
    new_object_literal: bool,
    new_array: bool,
    array_push: bool,
    array_spread: bool,
    object_spread: bool,
    call: bool,
    call_spread: bool,
    construct: bool,
    construct_spread: bool,
    concat_str: bool,
    create_closure: bool,
    for_in_keys: bool,
    iter_init: bool,
    iter_next: bool,
    iter_close: bool,
    in_op: bool,
    instanceof: bool,
    require_object_coercible: bool,
    throw: bool,
    throw_stack_overflow: bool,

    // Internal pure-Wasm helpers
    helper_to_f64: bool,
    helper_to_i32: bool,
    helper_f64_rem: bool,
    helper_dyn_is_truthy: bool,
    helper_dyn_strict_eq: bool,
}

#[derive(Default, Clone, Copy)]
struct DynFuncIndices {
    // Host imports
    add: Option<u32>,
    sub: Option<u32>,
    mul: Option<u32>,
    div: Option<u32>,
    rem: Option<u32>,
    pow: Option<u32>,
    lt: Option<u32>,
    lte: Option<u32>,
    eq: Option<u32>,
    strict_eq: Option<u32>,
    is_truthy: Option<u32>,
    to_number: Option<u32>,
    js_typeof: Option<u32>,
    typeof_global: Option<u32>,
    load_const: Option<u32>,
    get_global: Option<u32>,
    set_global: Option<u32>,
    get_prop: Option<u32>,
    set_prop: Option<u32>,
    define_prop: Option<u32>,
    define_method: Option<u32>,
    define_computed_prop: Option<u32>,
    delete_prop: Option<u32>,
    get_elem: Option<u32>,
    set_elem: Option<u32>,
    delete_elem: Option<u32>,
    get_length: Option<u32>,
    new_object: Option<u32>,
    new_object_literal: Option<u32>,
    new_array: Option<u32>,
    array_push: Option<u32>,
    array_spread: Option<u32>,
    object_spread: Option<u32>,
    call: Option<u32>,
    call_spread: Option<u32>,
    construct: Option<u32>,
    construct_spread: Option<u32>,
    concat_str: Option<u32>,
    create_closure: Option<u32>,
    for_in_keys: Option<u32>,
    iter_init: Option<u32>,
    iter_next: Option<u32>,
    iter_close: Option<u32>,
    in_op: Option<u32>,
    instanceof: Option<u32>,
    require_object_coercible: Option<u32>,
    throw: Option<u32>,
    throw_stack_overflow: Option<u32>,

    // Internal pure-Wasm helpers
    helper_to_f64: Option<u32>,
    helper_to_i32: Option<u32>,
    helper_f64_rem: Option<u32>,
    helper_dyn_is_truthy: Option<u32>,
    helper_dyn_strict_eq: Option<u32>,
}

fn scan_dynamic_needs(
    program: &CompiledProgram,
    all_chunks: &[usize],
    compiled_set: &FxHashSet<usize>,
    analyses: &FxHashMap<usize, ChunkAnalysis>,
    options: DynamicCompileOptions,
) -> DynamicNeeds {
    let mut n = DynamicNeeds::default();

    for &cidx in all_chunks {
        let chunk = &program.chunks[cidx];
        let analysis = &analyses[&cidx];
        if analysis.max_mem_slots > 0 {
            n.throw_stack_overflow = true;
        }
        for blk in &analysis.cfg.blocks {
            for &pc in &blk.body_pcs {
                let ins = chunk.code[pc];
                match ins.op {
                    Op::LoadConst => {
                        let ci = ins.get_u32() as usize;
                        if !matches!(chunk.consts.get(ci), Some(Constant::Float(_))) {
                            n.load_const = true;
                        }
                    }
                    Op::GetGlobal => {
                        let atom = Atom(ins.get_u32());
                        if atom == atoms::NAN
                            || atom == atoms::INFINITY
                            || atom == atoms::UNDEFINED
                        {
                            // Inline constant
                        } else if options.enable_direct_calls
                            && analysis
                                .non_escaping_fn_loads
                                .get(&pc)
                                .is_some_and(|t| compiled_set.contains(t))
                        {
                            // Elided non-escaping direct-call load
                        } else {
                            n.get_global = true;
                        }
                    }
                    Op::SetGlobal | Op::DefineGlobal => n.set_global = true,
                    Op::TypeofGlobal => n.typeof_global = true,
                    Op::Add | Op::AddIntImm => n.add = true,
                    Op::Sub => n.sub = true,
                    Op::Mul => n.mul = true,
                    Op::Div => n.div = true,
                    Op::Mod => {
                        n.rem = true;
                        n.helper_f64_rem = true;
                    }
                    Op::Pow => n.pow = true,
                    Op::Inc | Op::Dec | Op::Neg | Op::ToNumber => {
                        n.to_number = true;
                    }
                    Op::BitAnd
                    | Op::BitOr
                    | Op::BitXor
                    | Op::Shl
                    | Op::Shr
                    | Op::Ushr
                    | Op::BitNot => {
                        n.to_number = true;
                        n.helper_to_f64 = true;
                        n.helper_to_i32 = true;
                    }
                    Op::Not => {
                        n.is_truthy = true;
                        n.helper_dyn_is_truthy = true;
                    }
                    Op::Typeof => n.js_typeof = true,
                    Op::Eq | Op::Neq => n.eq = true,
                    Op::StrictEq | Op::StrictNeq => {
                        n.strict_eq = true;
                        n.helper_dyn_strict_eq = true;
                    }
                    Op::Lt | Op::Gt => n.lt = true,
                    Op::Lte | Op::Gte => n.lte = true,
                    Op::In => n.in_op = true,
                    Op::Instanceof => n.instanceof = true,
                    Op::NewObject => n.new_object = true,
                    Op::NewObjectLiteral => n.new_object_literal = true,
                    Op::NewArray => n.new_array = true,
                    Op::ArrayPush => n.array_push = true,
                    Op::ArraySpread => n.array_spread = true,
                    Op::ObjectSpread => n.object_spread = true,
                    Op::GetProp => n.get_prop = true,
                    Op::SetProp => n.set_prop = true,
                    Op::DefineProp => n.define_prop = true,
                    Op::DefineMethod => n.define_method = true,
                    Op::DefineComputedProp => n.define_computed_prop = true,
                    Op::DeleteProp => n.delete_prop = true,
                    Op::GetElem => n.get_elem = true,
                    Op::SetElem => n.set_elem = true,
                    Op::DeleteElem => n.delete_elem = true,
                    Op::GetLength => n.get_length = true,
                    Op::CreateClosure => n.create_closure = true,
                    Op::Call => {
                        let is_direct = options.enable_direct_calls
                            && matches!(
                                analysis.call_targets.get(&pc),
                                Some(CallTarget::Chunk(t)) if compiled_set.contains(t)
                            );
                        if !is_direct {
                            n.call = true;
                        }
                    }
                    Op::CallThis => n.call = true,
                    Op::CallSpread => n.call_spread = true,
                    Op::Construct => n.construct = true,
                    Op::ConstructSpread => n.construct_spread = true,
                    Op::ConcatStr => n.concat_str = true,
                    Op::ForInKeys => n.for_in_keys = true,
                    Op::IterInit => n.iter_init = true,
                    Op::IterNext => n.iter_next = true,
                    Op::IterClose => {
                        n.iter_close = true;
                        n.is_truthy = true;
                        n.helper_dyn_is_truthy = true;
                    }
                    Op::RequireObjectCoercible => n.require_object_coercible = true,
                    Op::Throw => n.throw = true,
                    _ => {}
                }
            }
            if let Terminator::Branch { cond, .. } = blk.term {
                match cond {
                    CondKind::Truthy(_) => {
                        n.is_truthy = true;
                        n.helper_dyn_is_truthy = true;
                    }
                    CondKind::Nullish(_) => {}
                    CondKind::Lt(..) | CondKind::Gt(..) => n.lt = true,
                    CondKind::Lte(..) | CondKind::Gte(..) => n.lte = true,
                    CondKind::StrictEq(..) | CondKind::StrictNeq(..) => {
                        n.strict_eq = true;
                        n.helper_dyn_strict_eq = true;
                    }
                }
            }
        }
    }

    n
}

/// Emit a complete `CompileMode::DynamicHost` `.wasm` module exporting `"memory"`,
/// `"__kodra_sp"`, and all requested JS functions (each with `(param $this i64, ...args) -> i64`).
pub fn emit_dynamic_module(
    program: &CompiledProgram,
    all_chunks: &[usize],
    exported_chunks: &[(usize, String)],
    analyses: &FxHashMap<usize, ChunkAnalysis>,
    options: DynamicCompileOptions,
) -> WasmCompileReport {
    let compiled_set: FxHashSet<usize> = all_chunks.iter().copied().collect();
    let needs = scan_dynamic_needs(program, all_chunks, &compiled_set, analyses, options);

    let mut types = TypePool::new();
    let mut imports = ImportSection::new();
    let mut funcs = FunctionSection::new();
    let mut memories = MemorySection::new();
    let mut globals = GlobalSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    let mut idxs = DynFuncIndices::default();
    let mut imported_names: Vec<&'static str> = Vec::new();
    let mut next_func_idx = 0u32;

    macro_rules! add_import {
        ($cond:expr, $field:ident, $name:literal, $params:expr, $results:expr) => {
            if $cond {
                let ty = types.intern($params, $results);
                imports.import(KODRA_HOST_MODULE, $name, EntityType::Function(ty));
                idxs.$field = Some(next_func_idx);
                imported_names.push($name);
                next_func_idx += 1;
            }
        };
    }

    use ValType::{I32, I64};

    add_import!(needs.add, add, "add", vec![I64, I64], vec![I64]);
    add_import!(needs.sub, sub, "sub", vec![I64, I64], vec![I64]);
    add_import!(needs.mul, mul, "mul", vec![I64, I64], vec![I64]);
    add_import!(needs.div, div, "div", vec![I64, I64], vec![I64]);
    add_import!(needs.rem, rem, "mod", vec![I64, I64], vec![I64]);
    add_import!(needs.pow, pow, "pow", vec![I64, I64], vec![I64]);
    add_import!(needs.lt, lt, "lt", vec![I64, I64], vec![I32]);
    add_import!(needs.lte, lte, "lte", vec![I64, I64], vec![I32]);
    add_import!(needs.eq, eq, "eq", vec![I64, I64], vec![I32]);
    add_import!(needs.strict_eq, strict_eq, "strict_eq", vec![I64, I64], vec![I32]);
    add_import!(needs.is_truthy, is_truthy, "is_truthy", vec![I64], vec![I32]);
    add_import!(needs.to_number, to_number, "to_number", vec![I64], vec![I64]);
    add_import!(needs.js_typeof, js_typeof, "typeof", vec![I64], vec![I64]);
    add_import!(needs.typeof_global, typeof_global, "typeof_global", vec![I32], vec![I64]);
    add_import!(needs.load_const, load_const, "load_const", vec![I32, I32], vec![I64]);
    add_import!(needs.get_global, get_global, "get_global", vec![I32], vec![I64]);
    add_import!(needs.set_global, set_global, "set_global", vec![I32, I64], vec![]);
    add_import!(needs.get_prop, get_prop, "get_prop", vec![I64, I32, I32], vec![I64]);
    add_import!(needs.set_prop, set_prop, "set_prop", vec![I64, I64, I32, I32], vec![]);
    add_import!(needs.define_prop, define_prop, "define_prop", vec![I64, I64, I32, I32], vec![]);
    add_import!(
        needs.define_method,
        define_method,
        "define_method",
        vec![I64, I64, I32, I32, I32],
        vec![]
    );
    add_import!(
        needs.define_computed_prop,
        define_computed_prop,
        "define_computed_prop",
        vec![I64, I64, I64],
        vec![]
    );
    add_import!(needs.delete_prop, delete_prop, "delete_prop", vec![I64, I32, I32], vec![I64]);
    add_import!(needs.get_elem, get_elem, "get_elem", vec![I64, I64], vec![I64]);
    add_import!(needs.set_elem, set_elem, "set_elem", vec![I64, I64, I64], vec![]);
    add_import!(needs.delete_elem, delete_elem, "delete_elem", vec![I64, I64], vec![I64]);
    add_import!(needs.get_length, get_length, "get_length", vec![I64], vec![I64]);
    add_import!(needs.new_object, new_object, "new_object", vec![], vec![I64]);
    add_import!(
        needs.new_object_literal,
        new_object_literal,
        "new_object_literal",
        vec![I32, I32, I32, I32],
        vec![I64]
    );
    add_import!(needs.new_array, new_array, "new_array", vec![I32, I32], vec![I64]);
    add_import!(needs.array_push, array_push, "array_push", vec![I64, I64], vec![]);
    add_import!(needs.array_spread, array_spread, "array_spread", vec![I64, I64], vec![]);
    add_import!(needs.object_spread, object_spread, "object_spread", vec![I64, I64], vec![]);
    add_import!(needs.call, call, "call", vec![I64, I64, I32, I32], vec![I64]);
    add_import!(needs.call_spread, call_spread, "call_spread", vec![I64, I64, I64], vec![I64]);
    add_import!(needs.construct, construct, "construct", vec![I64, I32, I32], vec![I64]);
    add_import!(
        needs.construct_spread,
        construct_spread,
        "construct_spread",
        vec![I64, I64],
        vec![I64]
    );
    add_import!(needs.concat_str, concat_str, "concat_str", vec![I32, I32], vec![I64]);
    add_import!(needs.create_closure, create_closure, "create_closure", vec![I32], vec![I64]);
    add_import!(needs.for_in_keys, for_in_keys, "for_in_keys", vec![I64], vec![I64]);
    add_import!(needs.iter_init, iter_init, "iter_init", vec![I64], vec![I64]);
    add_import!(needs.iter_next, iter_next, "iter_next", vec![I64, I32], vec![I64]);
    add_import!(needs.iter_close, iter_close, "iter_close", vec![I64, I32], vec![]);
    add_import!(needs.in_op, in_op, "in_op", vec![I64, I64], vec![I64]);
    add_import!(needs.instanceof, instanceof, "instanceof", vec![I64, I64], vec![I64]);
    add_import!(
        needs.require_object_coercible,
        require_object_coercible,
        "require_object_coercible",
        vec![I64],
        vec![]
    );
    add_import!(needs.throw, throw, "throw", vec![I64], vec![]);
    add_import!(
        needs.throw_stack_overflow,
        throw_stack_overflow,
        "throw_stack_overflow",
        vec![],
        vec![I64]
    );

    // 2. Internal pure-Wasm helpers (defined right after imported functions).
    let mut helper_bodies: Vec<Function> = Vec::new();
    if needs.helper_to_f64 {
        let ty = types.intern(vec![I64], vec![ValType::F64]);
        funcs.function(ty);
        idxs.helper_to_f64 = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_to_f64_helper());
    }
    if needs.helper_to_i32 {
        let ty = types.intern(vec![I64], vec![I32]);
        funcs.function(ty);
        idxs.helper_to_i32 = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_to_i32_helper(idxs.helper_to_f64.unwrap()));
    }
    if needs.helper_f64_rem {
        let ty = types.intern(vec![ValType::F64, ValType::F64], vec![ValType::F64]);
        funcs.function(ty);
        idxs.helper_f64_rem = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_f64_rem_helper());
    }
    if needs.helper_dyn_is_truthy {
        let ty = types.intern(vec![I64], vec![I32]);
        funcs.function(ty);
        idxs.helper_dyn_is_truthy = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_dyn_is_truthy_helper(idxs.is_truthy.unwrap()));
    }
    if needs.helper_dyn_strict_eq {
        let ty = types.intern(vec![I64, I64], vec![I32]);
        funcs.function(ty);
        idxs.helper_dyn_strict_eq = Some(next_func_idx);
        next_func_idx += 1;
        helper_bodies.push(build_dyn_strict_eq_helper(idxs.strict_eq.unwrap()));
    }

    // 3. Assign Wasm function indices for every compiled chunk:
    //    signature = `(param $this i64, param $p0 i64, ..., param $p{n-1} i64) -> (result i64)`
    let mut wasm_fn_idx: FxHashMap<usize, u32> = FxHashMap::default();
    for &cidx in all_chunks {
        let pcount = program.chunks[cidx].param_count as usize;
        let ty = types.intern(vec![I64; pcount + 1], vec![I64]);
        funcs.function(ty);
        wasm_fn_idx.insert(cidx, next_func_idx);
        next_func_idx += 1;
    }

    // 4. Linear memory (1 page = 64 KiB) + downward bump stack pointer `$sp = 65536`.
    memories.memory(MemoryType {
        minimum: INITIAL_MEM_PAGES,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    globals.global(
        GlobalType {
            val_type: I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(INITIAL_SP),
    );

    // 5. Exports: `"memory"`, `"__kodra_sp"`, and all exported JS functions.
    exports.export(KODRA_MEMORY_EXPORT, ExportKind::Memory, 0);
    exports.export(KODRA_SP_EXPORT, ExportKind::Global, SP_GLOBAL_IDX);

    let mut export_infos = Vec::with_capacity(exported_chunks.len());
    for (cidx, name) in exported_chunks {
        exports.export(name, ExportKind::Func, wasm_fn_idx[cidx]);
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
            used_i32_fast_path: false,
            strategy,
            has_this_param: true,
        });
    }

    // 6. Emit code bodies in exact function-index order.
    for hb in &helper_bodies {
        codes.function(hb);
    }
    for &cidx in all_chunks {
        let f = emit_dynamic_chunk(
            program,
            cidx,
            &program.chunks[cidx],
            &analyses[&cidx],
            &wasm_fn_idx,
            idxs,
            options,
        );
        codes.function(&f);
    }

    // 7. Assemble binary Wasm module in strict canonical section order:
    //    Type -> Import -> Function -> Memory -> Global -> Export -> Code.
    let mut module = Module::new();
    module.section(&types.section);
    if !imported_names.is_empty() {
        module.section(&imports);
    }
    module
        .section(&funcs)
        .section(&memories)
        .section(&globals)
        .section(&exports)
        .section(&codes);

    WasmCompileReport {
        wasm_bytes: module.finish(),
        exports: export_infos,
        mode: CompileMode::DynamicHost,
        imported_host_fns: imported_names,
    }
}

// ============================================================================
// Internal Dynamic Helpers (inline fast paths + host slow fallbacks)
// ============================================================================

/// Helper `$__dyn_is_truthy(v: i64) -> i32`:
/// Inline for `i32`, `f64`, `bool`, `null`, `undefined`, `empty`, `Obj`, `Sym`;
/// delegates ONLY `TAG_STR` / `TAG_BIGINT` to `kodra.is_truthy`.
fn build_dyn_is_truthy_helper(host_is_truthy: u32) -> Function {
    // local 0: v (i64), local 1: f (f64)
    let mut f = Function::new([(1, ValType::F64)]);
    let mut ins = f.instructions();

    // TAG_INT -> low32 != 0
    ins.local_get(0)
        .i64_const(48)
        .i64_shr_u()
        .i64_const(0xfff9)
        .i64_eq()
        .if_(BlockType::Empty)
        .local_get(0)
        .i32_wrap_i64()
        .i32_const(0)
        .i32_ne()
        .return_()
        .end();

    // IEEE-754 f64 (< TAG_INT) -> (f < 0.0) | (f > 0.0)
    ins.local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_lt_u()
        .if_(BlockType::Empty)
        .local_get(0)
        .f64_reinterpret_i64()
        .local_tee(1)
        .f64_const(Ieee64::from(0.0))
        .f64_lt()
        .local_get(1)
        .f64_const(Ieee64::from(0.0))
        .f64_gt()
        .i32_or()
        .return_()
        .end();

    // VAL_TRUE -> 1
    ins.local_get(0)
        .i64_const(VAL_TRUE as i64)
        .i64_eq()
        .if_(BlockType::Empty)
        .i32_const(1)
        .return_()
        .end();

    // VAL_FALSE | VAL_NULL | VAL_UNDEFINED | VAL_EMPTY -> 0
    ins.local_get(0)
        .i64_const(VAL_FALSE as i64)
        .i64_eq()
        .local_get(0)
        .i64_const(VAL_NULL as i64)
        .i64_eq()
        .i32_or()
        .local_get(0)
        .i64_const(VAL_UNDEFINED as i64)
        .i64_eq()
        .i32_or()
        .local_get(0)
        .i64_const(VAL_EMPTY as i64)
        .i64_eq()
        .i32_or()
        .if_(BlockType::Empty)
        .i32_const(0)
        .return_()
        .end();

    // TAG_STR or TAG_BIGINT -> delegate to `kodra.is_truthy`
    ins.local_get(0)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_STR as i64)
        .i64_eq()
        .local_get(0)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_BIGINT as i64)
        .i64_eq()
        .i32_or()
        .if_(BlockType::Empty)
        .local_get(0)
        .call(host_is_truthy)
        .return_()
        .end();

    // Objects & Symbols are always truthy!
    ins.i32_const(1).end();
    f
}

/// Helper `$__dyn_strict_eq(a: i64, b: i64) -> i32`:
/// Inline for `i32`, `f64`, identical-bit non-NaNs, objects, symbols, primitives;
/// delegates ONLY different-handle `TAG_STR` / `TAG_BIGINT` pairs to `kodra.strict_eq`.
fn build_dyn_strict_eq_helper(host_strict_eq: u32) -> Function {
    // params: 0 = a (i64), 1 = b (i64)
    let mut f = Function::new([]);
    let mut ins = f.instructions();

    // Fast path: both TAG_INT -> a == b
    ins.local_get(0)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .local_get(1)
        .i64_const(TAG_INT as i64)
        .i64_xor()
        .i64_or()
        .i64_const(48)
        .i64_shr_u()
        .i64_eqz()
        .if_(BlockType::Empty)
        .local_get(0)
        .local_get(1)
        .i64_eq()
        .return_()
        .end();

    // Both numbers (< TAG_PRIM): compare as f64 (handles 0 === -0, Int(2) === Float(2.0), NaN !== NaN)
    ins.local_get(0)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .local_get(1)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .i32_and()
        .if_(BlockType::Empty);
    emit_unbox_num_to_f64(&mut ins, 0);
    emit_unbox_num_to_f64(&mut ins, 1);
    ins.f64_eq().return_().end();

    // At least one operand is >= TAG_PRIM (not a float/NaN): identical bits => strictly equal!
    ins.local_get(0)
        .local_get(1)
        .i64_eq()
        .if_(BlockType::Empty)
        .i32_const(1)
        .return_()
        .end();

    // Both strings (TAG_STR) or both BigInts (TAG_BIGINT) with different handles -> host compare.
    ins.local_get(0)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_STR as i64)
        .i64_eq()
        .local_get(1)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_STR as i64)
        .i64_eq()
        .i32_and()
        .local_get(0)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_BIGINT as i64)
        .i64_eq()
        .local_get(1)
        .i64_const(TAG_MASK as i64)
        .i64_and()
        .i64_const(TAG_BIGINT as i64)
        .i64_eq()
        .i32_and()
        .i32_or()
        .if_(BlockType::Empty)
        .local_get(0)
        .local_get(1)
        .call(host_strict_eq)
        .return_()
        .end();

    // Distinct objects, distinct primitives, or mismatched tags -> false
    ins.i32_const(0).end();
    f
}

// ============================================================================
// Per-Chunk DynamicHost Emitter
// ============================================================================

struct DynLocals {
    s_i64_a: u32,
    s_i32_a: u32,
    s_i32_b: u32,
    s_pc: u32,
    s_frame: u32,
    frame_bytes: i32,
}

#[inline(always)]
const fn reg_local(r: u16) -> u32 {
    (r as u32) + 1
}

#[inline(always)]
const fn reg_local_u32(r: u32) -> u32 {
    r + 1
}

#[inline]
fn emit_restore_sp(ins: &mut InstructionSink<'_>, locs: &DynLocals) {
    if locs.frame_bytes > 0 {
        ins.local_get(locs.s_frame)
            .i32_const(locs.frame_bytes)
            .i32_add()
            .global_set(SP_GLOBAL_IDX);
    }
}

/// Check `locs.s_i64_a == JIT_EXCEPTION_BITS`; if so, restore `$sp` and return `JIT_EXCEPTION_BITS`.
#[inline]
fn emit_check_exc_i64(ins: &mut InstructionSink<'_>, locs: &DynLocals) {
    ins.local_get(locs.s_i64_a)
        .i64_const(JIT_EXCEPTION_BITS as i64)
        .i64_eq()
        .if_(BlockType::Empty);
    emit_restore_sp(ins, locs);
    ins.i64_const(JIT_EXCEPTION_BITS as i64).return_().end();
}

/// Check `locs.s_i32_a < 0`; if so, restore `$sp` and return `JIT_EXCEPTION_BITS`.
#[inline]
fn emit_check_exc_i32(ins: &mut InstructionSink<'_>, locs: &DynLocals) {
    ins.local_get(locs.s_i32_a)
        .i32_const(0)
        .i32_lt_s()
        .if_(BlockType::Empty);
    emit_restore_sp(ins, locs);
    ins.i64_const(JIT_EXCEPTION_BITS as i64).return_().end();
}

/// Store `count` consecutive JS registers `base_reg .. base_reg + count` into the linear
/// memory scratch frame at `$s_frame + i * 8`.
#[inline]
fn emit_store_regs_to_frame(
    ins: &mut InstructionSink<'_>,
    base_reg: u32,
    count: u32,
    locs: &DynLocals,
) {
    for i in 0..count {
        ins.local_get(locs.s_frame)
            .local_get(reg_local_u32(base_reg + i))
            .i64_store(MemArg {
                offset: (i as u64) * 8,
                align: 3,
                target: MemArgTarget::Memory(0),
                ordering: None,
            });
    }
}

fn emit_dynamic_chunk(
    program: &CompiledProgram,
    chunk_idx: usize,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    wasm_fn_idx: &FxHashMap<usize, u32>,
    idxs: DynFuncIndices,
    options: DynamicCompileOptions,
) -> Function {
    let param_count = chunk.param_count as u32;
    let num_regs = (chunk.max_regs as u32).max(param_count);
    let extra_reg_locals = num_regs - param_count;
    let frame_bytes = (analysis.max_mem_slots as i32) * 8;

    // Local layout:
    //   0                            : $this (i64)
    //   1 ..= param_count            : JS params r0..r(param_count-1) (i64)
    //   (param_count+1) ..= num_regs : remaining JS registers (i64)
    //   num_regs + 1                 : s_i64_a (i64)
    //   num_regs + 2                 : s_i32_a (i32)
    //   num_regs + 3                 : s_i32_b (i32)
    //   num_regs + 4                 : s_pc    (i32)
    //   num_regs + 5                 : s_frame (i32)
    let locs = DynLocals {
        s_i64_a: num_regs + 1,
        s_i32_a: num_regs + 2,
        s_i32_b: num_regs + 3,
        s_pc: num_regs + 4,
        s_frame: num_regs + 5,
        frame_bytes,
    };

    let mut f = Function::new([(extra_reg_locals + 1, ValType::I64), (4, ValType::I32)]);
    let mut ins = f.instructions();

    // Initialize non-parameter registers to JavaScript `undefined`.
    for r in param_count..num_regs {
        ins.i64_const(VAL_UNDEFINED as i64)
            .local_set(reg_local_u32(r));
    }

    // Allocate linear-memory scratch frame from downward stack pointer `$sp`.
    if frame_bytes > 0 {
        ins.global_get(SP_GLOBAL_IDX)
            .i32_const(frame_bytes)
            .i32_sub()
            .local_tee(locs.s_frame)
            .i32_const(0)
            .i32_lt_s()
            .if_(BlockType::Empty)
            .call(idxs.throw_stack_overflow.unwrap())
            .return_()
            .end()
            .local_get(locs.s_frame)
            .global_set(SP_GLOBAL_IDX);
    }

    let structured = if options.force_br_table {
        None
    } else {
        analysis.cfg.build_structured()
    };

    let host_chunk_idx = (chunk_idx as u32 + options.chunk_idx_offset) as i32;

    if let Some(root) = structured {
        emit_dyn_structured(
            &mut ins,
            program,
            host_chunk_idx,
            chunk,
            analysis,
            wasm_fn_idx,
            idxs,
            options,
            &locs,
            &root,
        );
    } else {
        emit_dyn_br_table(
            &mut ins,
            program,
            host_chunk_idx,
            chunk,
            analysis,
            wasm_fn_idx,
            idxs,
            options,
            &locs,
        );
    }

    emit_restore_sp(&mut ins, &locs);
    ins.i64_const(VAL_UNDEFINED as i64).end();
    f
}

#[allow(clippy::too_many_arguments)]
fn emit_dyn_structured(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    host_chunk_idx: i32,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    wasm_fn_idx: &FxHashMap<usize, u32>,
    idxs: DynFuncIndices,
    options: DynamicCompileOptions,
    locs: &DynLocals,
    node: &StructuredNode,
) {
    match node {
        StructuredNode::Block { inner, after, .. } => {
            ins.block(BlockType::Empty);
            emit_dyn_structured(
                ins,
                program,
                host_chunk_idx,
                chunk,
                analysis,
                wasm_fn_idx,
                idxs,
                options,
                locs,
                inner,
            );
            ins.end();
            emit_dyn_structured(
                ins,
                program,
                host_chunk_idx,
                chunk,
                analysis,
                wasm_fn_idx,
                idxs,
                options,
                locs,
                after,
            );
        }
        StructuredNode::Loop { body, .. } => {
            ins.loop_(BlockType::Empty);
            emit_dyn_structured(
                ins,
                program,
                host_chunk_idx,
                chunk,
                analysis,
                wasm_fn_idx,
                idxs,
                options,
                locs,
                body,
            );
            ins.end();
        }
        StructuredNode::Basic { blk, term } => {
            for &pc in &analysis.cfg.blocks[*blk].body_pcs {
                emit_dyn_instr(
                    ins,
                    program,
                    host_chunk_idx,
                    chunk,
                    analysis,
                    pc,
                    wasm_fn_idx,
                    idxs,
                    options,
                    locs,
                );
            }
            match term {
                StructuredTerm::Return(r) => {
                    emit_restore_sp(ins, locs);
                    ins.local_get(reg_local(*r)).return_();
                }
                StructuredTerm::ReturnUndefined => {
                    emit_restore_sp(ins, locs);
                    ins.i64_const(VAL_UNDEFINED as i64).return_();
                }
                StructuredTerm::Br(depth) => {
                    ins.br(*depth);
                }
                StructuredTerm::Inline(child) => {
                    emit_dyn_structured(
                        ins,
                        program,
                        host_chunk_idx,
                        chunk,
                        analysis,
                        wasm_fn_idx,
                        idxs,
                        options,
                        locs,
                        child,
                    );
                }
                StructuredTerm::BranchBothBr {
                    cond,
                    then_depth,
                    else_depth,
                } => {
                    emit_dyn_cond(ins, *cond, idxs, locs);
                    ins.br_if(*then_depth).br(*else_depth);
                }
                StructuredTerm::BranchThenBr {
                    cond,
                    then_depth,
                    else_node,
                } => {
                    emit_dyn_cond(ins, *cond, idxs, locs);
                    ins.br_if(*then_depth);
                    emit_dyn_structured(
                        ins,
                        program,
                        host_chunk_idx,
                        chunk,
                        analysis,
                        wasm_fn_idx,
                        idxs,
                        options,
                        locs,
                        else_node,
                    );
                }
                StructuredTerm::BranchElseBr {
                    cond,
                    else_depth,
                    then_node,
                } => {
                    emit_dyn_cond(ins, *cond, idxs, locs);
                    ins.i32_eqz().br_if(*else_depth);
                    emit_dyn_structured(
                        ins,
                        program,
                        host_chunk_idx,
                        chunk,
                        analysis,
                        wasm_fn_idx,
                        idxs,
                        options,
                        locs,
                        then_node,
                    );
                }
                StructuredTerm::BranchIfElse {
                    cond,
                    then_node,
                    else_node,
                } => {
                    emit_dyn_cond(ins, *cond, idxs, locs);
                    ins.if_(BlockType::Empty);
                    emit_dyn_structured(
                        ins,
                        program,
                        host_chunk_idx,
                        chunk,
                        analysis,
                        wasm_fn_idx,
                        idxs,
                        options,
                        locs,
                        then_node,
                    );
                    ins.else_();
                    emit_dyn_structured(
                        ins,
                        program,
                        host_chunk_idx,
                        chunk,
                        analysis,
                        wasm_fn_idx,
                        idxs,
                        options,
                        locs,
                        else_node,
                    );
                    ins.end();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_dyn_br_table(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    host_chunk_idx: i32,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    wasm_fn_idx: &FxHashMap<usize, u32>,
    idxs: DynFuncIndices,
    options: DynamicCompileOptions,
    locs: &DynLocals,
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
            emit_dyn_instr(
                ins,
                program,
                host_chunk_idx,
                chunk,
                analysis,
                pc,
                wasm_fn_idx,
                idxs,
                options,
                locs,
            );
        }
        let dispatch_depth = (n - 1 - k) as u32;
        match blk.term {
            Terminator::Return(r) => {
                emit_restore_sp(ins, locs);
                ins.local_get(reg_local(r)).return_();
            }
            Terminator::ReturnUndefined => {
                emit_restore_sp(ins, locs);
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
                emit_dyn_cond(ins, cond, idxs, locs);
                ins.local_set(locs.s_i32_b)
                    .i32_const(then_blk as i32)
                    .i32_const(else_blk as i32)
                    .local_get(locs.s_i32_b)
                    .select()
                    .local_set(locs.s_pc)
                    .br(dispatch_depth);
            }
        }
    }

    ins.end();
}

/// Evaluate relational comparison (`<` or `<=`) on dynamic locals `lhs_loc`, `rhs_loc`,
/// leaving `i32` (`0` or `1`) on the stack (or returning `JIT_EXCEPTION_BITS` on error).
fn emit_dyn_rel_cmp(
    ins: &mut InstructionSink<'_>,
    lhs_loc: u32,
    rhs_loc: u32,
    is_lte: bool,
    idxs: DynFuncIndices,
    locs: &DynLocals,
) {
    emit_both_int(ins, lhs_loc, rhs_loc);
    ins.if_(BlockType::Result(ValType::I32));
    ins.local_get(lhs_loc)
        .i32_wrap_i64()
        .local_get(rhs_loc)
        .i32_wrap_i64();
    if is_lte {
        ins.i32_le_s();
    } else {
        ins.i32_lt_s();
    }
    ins.else_();
    emit_both_num(ins, lhs_loc, rhs_loc);
    ins.if_(BlockType::Result(ValType::I32));
    emit_unbox_num_to_f64(ins, lhs_loc);
    emit_unbox_num_to_f64(ins, rhs_loc);
    if is_lte {
        ins.f64_le();
    } else {
        ins.f64_lt();
    }
    ins.else_();
    let host_fn = if is_lte {
        idxs.lte.unwrap()
    } else {
        idxs.lt.unwrap()
    };
    ins.local_get(lhs_loc)
        .local_get(rhs_loc)
        .call(host_fn)
        .local_set(locs.s_i32_a);
    emit_check_exc_i32(ins, locs);
    ins.local_get(locs.s_i32_a);
    ins.end();
    ins.end();
}

fn emit_dyn_cond(
    ins: &mut InstructionSink<'_>,
    cond: CondKind,
    idxs: DynFuncIndices,
    locs: &DynLocals,
) {
    match cond {
        CondKind::Truthy(r) => {
            let loc = reg_local(r);
            ins.local_get(loc)
                .i64_const(VAL_TRUE as i64)
                .i64_eq()
                .if_(BlockType::Result(ValType::I32))
                .i32_const(1)
                .else_()
                .local_get(loc)
                .i64_const(VAL_FALSE as i64)
                .i64_eq()
                .if_(BlockType::Result(ValType::I32))
                .i32_const(0)
                .else_()
                .local_get(loc)
                .call(idxs.helper_dyn_is_truthy.unwrap())
                .end()
                .end();
        }
        CondKind::Nullish(r) => {
            let loc = reg_local(r);
            ins.local_get(loc)
                .i64_const(VAL_UNDEFINED as i64)
                .i64_eq()
                .local_get(loc)
                .i64_const(VAL_NULL as i64)
                .i64_eq()
                .i32_or();
        }
        CondKind::Lt(a, b) => emit_dyn_rel_cmp(ins, reg_local(a), reg_local(b), false, idxs, locs),
        CondKind::Lte(a, b) => emit_dyn_rel_cmp(ins, reg_local(a), reg_local(b), true, idxs, locs),
        CondKind::Gt(a, b) => emit_dyn_rel_cmp(ins, reg_local(b), reg_local(a), false, idxs, locs),
        CondKind::Gte(a, b) => emit_dyn_rel_cmp(ins, reg_local(b), reg_local(a), true, idxs, locs),
        CondKind::StrictEq(a, b) => {
            let la = reg_local(a);
            let lb = reg_local(b);
            emit_both_int(ins, la, lb);
            ins.if_(BlockType::Result(ValType::I32))
                .local_get(la)
                .local_get(lb)
                .i64_eq()
                .else_()
                .local_get(la)
                .local_get(lb)
                .call(idxs.helper_dyn_strict_eq.unwrap())
                .end();
        }
        CondKind::StrictNeq(a, b) => {
            emit_dyn_cond(ins, CondKind::StrictEq(a, b), idxs, locs);
            ins.i32_eqz();
        }
    }
}

/// Convert dynamic local `src_loc` to `i32` (ECMA-262 `ToInt32`), calling `kodra.to_number`
/// on non-numbers and propagating any JS exception (`Symbol` / `BigInt`).
fn emit_dyn_to_i32(
    ins: &mut InstructionSink<'_>,
    src_loc: u32,
    idxs: DynFuncIndices,
    locs: &DynLocals,
) {
    emit_is_int(ins, src_loc);
    ins.if_(BlockType::Result(ValType::I32))
        .local_get(src_loc)
        .i32_wrap_i64()
        .else_()
        .local_get(src_loc)
        .i64_const(TAG_PRIM as i64)
        .i64_lt_u()
        .if_(BlockType::Result(ValType::I32))
        .local_get(src_loc)
        .call(idxs.helper_to_i32.unwrap())
        .else_()
        .local_get(src_loc)
        .call(idxs.to_number.unwrap())
        .local_set(locs.s_i64_a);
    emit_check_exc_i64(ins, locs);
    ins.local_get(locs.s_i64_a)
        .call(idxs.helper_to_i32.unwrap())
        .end()
        .end();
}

#[allow(clippy::too_many_arguments)]
fn emit_dyn_instr(
    ins: &mut InstructionSink<'_>,
    program: &CompiledProgram,
    host_chunk_idx: i32,
    chunk: &Chunk,
    analysis: &ChunkAnalysis,
    pc: usize,
    wasm_fn_idx: &FxHashMap<usize, u32>,
    idxs: DynFuncIndices,
    options: DynamicCompileOptions,
    locs: &DynLocals,
) {
    let op_ins = chunk.code[pc];
    let dst = reg_local(op_ins.dst);
    let a = reg_local(op_ins.a);
    let b = reg_local(op_ins.b);

    match op_ins.op {
        Op::Move => {
            if dst != a {
                ins.local_get(a).local_set(dst);
            }
        }
        Op::LoadUndefined => {
            ins.i64_const(VAL_UNDEFINED as i64).local_set(dst);
        }
        Op::LoadThis => {
            ins.local_get(0).local_set(dst);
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
            if let Some(Constant::Float(f)) = chunk.consts.get(ci) {
                ins.i64_const(box_f64(*f)).local_set(dst);
            } else {
                ins.i32_const(host_chunk_idx)
                    .i32_const(ci as i32)
                    .call(idxs.load_const.unwrap())
                    .local_set(dst);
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
            } else if options.enable_direct_calls
                && analysis
                    .non_escaping_fn_loads
                    .get(&pc)
                    .is_some_and(|t| wasm_fn_idx.contains_key(t))
            {
                // Elided: only consumed by a resolved intra-module direct Wasm `call`.
            } else {
                ins.i32_const(atom.0 as i32)
                    .call(idxs.get_global.unwrap())
                    .local_set(locs.s_i64_a);
                emit_check_exc_i64(ins, locs);
                ins.local_get(locs.s_i64_a).local_set(dst);
            }
        }
        Op::SetGlobal | Op::DefineGlobal => {
            let atom = op_ins.get_u32() as i32;
            ins.i32_const(atom)
                .local_get(dst)
                .call(idxs.set_global.unwrap());
        }
        Op::TypeofGlobal => {
            let atom = op_ins.get_u32() as i32;
            ins.i32_const(atom)
                .call(idxs.typeof_global.unwrap())
                .local_set(dst);
        }
        Op::Add => {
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
                .local_get(b)
                .call(idxs.add.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a);
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Sub => {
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
                .local_get(b)
                .call(idxs.sub.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a);
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Mul => {
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .local_get(b)
                .i64_extend32_s()
                .i64_mul()
                .local_set(locs.s_i64_a);
            // `-0.0` when prod == 0 && (a_i32 | b_i32) < 0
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
                .local_get(b)
                .call(idxs.mul.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a);
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Div => {
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_div().i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .local_get(b)
                .call(idxs.div.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a);
            ins.end();
            ins.local_set(dst);
        }
        Op::Mod => {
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
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I64));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.call(idxs.helper_f64_rem.unwrap())
                .i64_reinterpret_f64();
            ins.else_();
            ins.local_get(a)
                .local_get(b)
                .call(idxs.rem.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a);
            ins.end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Pow => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.pow.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::AddIntImm => {
            let imm = op_ins.b as i16 as i32;
            emit_is_int(ins, a);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a)
                .i64_extend32_s()
                .i64_const(imm as i64)
                .i64_add()
                .local_set(locs.s_i64_a);
            emit_box_i64_or_f64(ins, locs.s_i64_a);
            ins.else_();
            ins.local_get(a)
                .i64_const(TAG_INT as i64)
                .i64_lt_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(a)
                .f64_reinterpret_i64()
                .f64_const(Ieee64::from(imm as f64))
                .f64_add()
                .i64_reinterpret_f64()
                .else_()
                .local_get(a)
                .i64_const(box_i32(imm))
                .call(idxs.add.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).end();
            ins.end();
            ins.local_set(dst);
        }
        Op::Inc | Op::Dec => {
            let delta = if op_ins.op == Op::Inc { 1i64 } else { -1i64 };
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
                .i64_const(TAG_INT as i64)
                .i64_lt_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(dst)
                .f64_reinterpret_i64()
                .f64_const(Ieee64::from(delta as f64))
                .f64_add()
                .i64_reinterpret_f64()
                .else_()
                .local_get(dst)
                .call(idxs.to_number.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            emit_unbox_num_to_f64(ins, locs.s_i64_a);
            ins.f64_const(Ieee64::from(delta as f64))
                .f64_add()
                .i64_reinterpret_f64()
                .end();
            ins.end();
            ins.local_set(dst);
        }
        Op::BitAnd | Op::BitOr | Op::BitXor | Op::Shl | Op::Shr | Op::Ushr => {
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Empty)
                .local_get(a)
                .i32_wrap_i64()
                .local_set(locs.s_i32_a)
                .local_get(b)
                .i32_wrap_i64()
                .local_set(locs.s_i32_b)
                .else_();
            emit_dyn_to_i32(ins, a, idxs, locs);
            ins.local_set(locs.s_i32_a);
            emit_dyn_to_i32(ins, b, idxs, locs);
            ins.local_set(locs.s_i32_b).end();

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
            emit_dyn_to_i32(ins, a, idxs, locs);
            ins.i32_const(-1).i32_xor();
            emit_box_i32_tos(ins);
            ins.local_set(dst);
        }
        Op::Neg => {
            emit_is_int(ins, a);
            ins.if_(BlockType::Result(ValType::I64));
            ins.local_get(a).i32_wrap_i64().local_tee(locs.s_i32_a);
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
            ins.local_get(a)
                .i64_const(TAG_INT as i64)
                .i64_lt_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(a)
                .f64_reinterpret_i64()
                .f64_neg()
                .i64_reinterpret_f64()
                .else_()
                .local_get(a)
                .call(idxs.to_number.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            emit_unbox_num_to_f64(ins, locs.s_i64_a);
            ins.f64_neg().i64_reinterpret_f64().end();
            ins.end();
            ins.local_set(dst);
        }
        Op::ToNumber => {
            ins.local_get(a)
                .i64_const(TAG_PRIM as i64)
                .i64_lt_u()
                .if_(BlockType::Result(ValType::I64))
                .local_get(a)
                .else_()
                .local_get(a)
                .call(idxs.to_number.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).end().local_set(dst);
        }
        Op::Not => {
            ins.i64_const(VAL_FALSE as i64)
                .i64_const(VAL_TRUE as i64);
            emit_dyn_cond(ins, CondKind::Truthy(op_ins.a), idxs, locs);
            ins.select().local_set(dst);
        }
        Op::Typeof => {
            ins.local_get(a)
                .call(idxs.js_typeof.unwrap())
                .local_set(dst);
        }
        Op::StrictEq | Op::StrictNeq => {
            let (t_val, f_val) = if op_ins.op == Op::StrictEq {
                (VAL_TRUE as i64, VAL_FALSE as i64)
            } else {
                (VAL_FALSE as i64, VAL_TRUE as i64)
            };
            ins.i64_const(t_val).i64_const(f_val);
            emit_dyn_cond(ins, CondKind::StrictEq(op_ins.a, op_ins.b), idxs, locs);
            ins.select().local_set(dst);
        }
        Op::Eq | Op::Neq => {
            let (t_val, f_val) = if op_ins.op == Op::Eq {
                (VAL_TRUE as i64, VAL_FALSE as i64)
            } else {
                (VAL_FALSE as i64, VAL_TRUE as i64)
            };
            emit_both_int(ins, a, b);
            ins.if_(BlockType::Result(ValType::I32))
                .local_get(a)
                .local_get(b)
                .i64_eq()
                .else_();
            emit_both_num(ins, a, b);
            ins.if_(BlockType::Result(ValType::I32));
            emit_unbox_num_to_f64(ins, a);
            emit_unbox_num_to_f64(ins, b);
            ins.f64_eq()
                .else_()
                .local_get(a)
                .local_get(b)
                .call(idxs.eq.unwrap())
                .end()
                .end()
                .local_set(locs.s_i32_a);
            ins.i64_const(t_val)
                .i64_const(f_val)
                .local_get(locs.s_i32_a)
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
            emit_dyn_rel_cmp(ins, lhs, rhs, is_lte, idxs, locs);
            ins.local_set(locs.s_i32_b)
                .i64_const(VAL_TRUE as i64)
                .i64_const(VAL_FALSE as i64)
                .local_get(locs.s_i32_b)
                .select()
                .local_set(dst);
        }
        Op::In => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.in_op.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::Instanceof => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.instanceof.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::NewObject => {
            ins.call(idxs.new_object.unwrap()).local_set(dst);
        }
        Op::NewObjectLiteral => {
            let site_idx = op_ins.a as i32;
            let val_base = op_ins.b as u32;
            let count = op_ins.flags as u32;
            if count > 0 {
                emit_store_regs_to_frame(ins, val_base, count, locs);
                ins.i32_const(host_chunk_idx)
                    .i32_const(site_idx)
                    .local_get(locs.s_frame)
                    .i32_const(count as i32);
            } else {
                ins.i32_const(host_chunk_idx)
                    .i32_const(site_idx)
                    .i32_const(0)
                    .i32_const(0);
            }
            ins.call(idxs.new_object_literal.unwrap()).local_set(dst);
        }
        Op::NewArray => {
            let base = op_ins.a as u32;
            let len = op_ins.b as u32;
            if len > 0 {
                emit_store_regs_to_frame(ins, base, len, locs);
                ins.local_get(locs.s_frame).i32_const(len as i32);
            } else {
                ins.i32_const(0).i32_const(0);
            }
            ins.call(idxs.new_array.unwrap()).local_set(dst);
        }
        Op::ArrayPush => {
            ins.local_get(dst)
                .local_get(a)
                .call(idxs.array_push.unwrap());
        }
        Op::ArraySpread => {
            ins.local_get(dst)
                .local_get(a)
                .call(idxs.array_spread.unwrap());
        }
        Op::ObjectSpread => {
            ins.local_get(dst)
                .local_get(a)
                .call(idxs.object_spread.unwrap());
        }
        Op::GetProp => {
            let ic_idx = op_ins.b as i32;
            ins.local_get(a)
                .i32_const(host_chunk_idx)
                .i32_const(ic_idx)
                .call(idxs.get_prop.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::SetProp => {
            let ic_idx = op_ins.b as i32;
            ins.local_get(dst)
                .local_get(a)
                .i32_const(host_chunk_idx)
                .i32_const(ic_idx)
                .call(idxs.set_prop.unwrap());
        }
        Op::DefineProp => {
            let ic_idx = op_ins.b as i32;
            ins.local_get(dst)
                .local_get(a)
                .i32_const(host_chunk_idx)
                .i32_const(ic_idx)
                .call(idxs.define_prop.unwrap());
        }
        Op::DefineMethod => {
            let ic_idx = op_ins.b as i32;
            ins.local_get(dst)
                .local_get(a)
                .i32_const(host_chunk_idx)
                .i32_const(ic_idx)
                .i32_const(op_ins.flags as i32)
                .call(idxs.define_method.unwrap());
        }
        Op::DefineComputedProp => {
            ins.local_get(dst)
                .local_get(a)
                .local_get(b)
                .call(idxs.define_computed_prop.unwrap());
        }
        Op::DeleteProp => {
            let ic_idx = op_ins.b as i32;
            ins.local_get(a)
                .i32_const(host_chunk_idx)
                .i32_const(ic_idx)
                .call(idxs.delete_prop.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::GetElem => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.get_elem.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::SetElem => {
            ins.local_get(dst)
                .local_get(a)
                .local_get(b)
                .call(idxs.set_elem.unwrap());
        }
        Op::DeleteElem => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.delete_elem.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::GetLength => {
            ins.local_get(a)
                .call(idxs.get_length.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::CreateClosure => {
            let target_chunk =
                (chunk.resolve_closure_chunk(op_ins.get_u32()) + options.chunk_idx_offset) as i32;
            ins.i32_const(target_chunk)
                .call(idxs.create_closure.unwrap())
                .local_set(dst);
        }
        Op::Call => {
            let arg_base = op_ins.b as u32;
            let argc = op_ins.flags as u32;
            if options.enable_direct_calls {
                if let Some(&CallTarget::Chunk(target_idx)) = analysis.call_targets.get(&pc) {
                    if let Some(&callee_wasm_idx) = wasm_fn_idx.get(&target_idx) {
                        let target_params = program.chunks[target_idx].param_count as u32;
                        // Pass `this = undefined`, then `target_params` args padded with `undefined`.
                        ins.i64_const(VAL_UNDEFINED as i64);
                        for i in 0..target_params {
                            if i < argc {
                                ins.local_get(reg_local_u32(arg_base + i));
                            } else {
                                ins.i64_const(VAL_UNDEFINED as i64);
                            }
                        }
                        ins.call(callee_wasm_idx).local_set(locs.s_i64_a);
                        emit_check_exc_i64(ins, locs);
                        ins.local_get(locs.s_i64_a).local_set(dst);
                        return;
                    }
                }
            }
            if argc > 0 {
                emit_store_regs_to_frame(ins, arg_base, argc, locs);
                ins.local_get(a)
                    .i64_const(VAL_UNDEFINED as i64)
                    .local_get(locs.s_frame)
                    .i32_const(argc as i32);
            } else {
                ins.local_get(a)
                    .i64_const(VAL_UNDEFINED as i64)
                    .i32_const(0)
                    .i32_const(0);
            }
            ins.call(idxs.call.unwrap()).local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::CallThis => {
            let this_loc = reg_local(op_ins.b);
            let arg_base = (op_ins.b as u32) + 1;
            let argc = op_ins.flags as u32;
            if argc > 0 {
                emit_store_regs_to_frame(ins, arg_base, argc, locs);
                ins.local_get(a)
                    .local_get(this_loc)
                    .local_get(locs.s_frame)
                    .i32_const(argc as i32);
            } else {
                ins.local_get(a)
                    .local_get(this_loc)
                    .i32_const(0)
                    .i32_const(0);
            }
            ins.call(idxs.call.unwrap()).local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::CallSpread => {
            ins.local_get(a);
            if op_ins.flags != 0 {
                ins.local_get(dst);
            } else {
                ins.i64_const(VAL_UNDEFINED as i64);
            }
            ins.local_get(b)
                .call(idxs.call_spread.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::Construct => {
            let arg_base = op_ins.b as u32;
            let argc = op_ins.flags as u32;
            if argc > 0 {
                emit_store_regs_to_frame(ins, arg_base, argc, locs);
                ins.local_get(a)
                    .local_get(locs.s_frame)
                    .i32_const(argc as i32);
            } else {
                ins.local_get(a).i32_const(0).i32_const(0);
            }
            ins.call(idxs.construct.unwrap()).local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::ConstructSpread => {
            ins.local_get(a)
                .local_get(b)
                .call(idxs.construct_spread.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::ConcatStr => {
            let base = op_ins.a as u32;
            let count = op_ins.b as u32;
            if count > 0 {
                emit_store_regs_to_frame(ins, base, count, locs);
                ins.local_get(locs.s_frame).i32_const(count as i32);
            } else {
                ins.i32_const(0).i32_const(0);
            }
            ins.call(idxs.concat_str.unwrap()).local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::ForInKeys => {
            ins.local_get(a)
                .call(idxs.for_in_keys.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::IterInit => {
            ins.local_get(a)
                .call(idxs.iter_init.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
        }
        Op::IterNext => {
            // Mark done=true before stepping so abrupt next() does not trigger IteratorClose.
            ins.i64_const(VAL_TRUE as i64).local_set(b);
            ins.local_get(a)
                .local_get(locs.s_frame)
                .call(idxs.iter_next.unwrap())
                .local_set(locs.s_i64_a);
            emit_check_exc_i64(ins, locs);
            ins.local_get(locs.s_i64_a).local_set(dst);
            // Read `done: i32` written by host at `$s_frame` and box into `b`.
            ins.i64_const(VAL_TRUE as i64)
                .i64_const(VAL_FALSE as i64)
                .local_get(locs.s_frame)
                .i32_load(MemArg {
                    offset: 0,
                    align: 2,
                    target: MemArgTarget::Memory(0),
                    ordering: None,
                })
                .select()
                .local_set(b);
        }
        Op::IterClose => {
            ins.local_get(b)
                .call(idxs.helper_dyn_is_truthy.unwrap())
                .i32_eqz()
                .if_(BlockType::Empty)
                .i64_const(VAL_TRUE as i64)
                .local_set(b)
                .local_get(a)
                .i32_const((op_ins.flags & 1) as i32)
                .call(idxs.iter_close.unwrap())
                .end();
        }
        Op::RequireObjectCoercible => {
            ins.local_get(a)
                .i64_const(VAL_UNDEFINED as i64)
                .i64_eq()
                .local_get(a)
                .i64_const(VAL_NULL as i64)
                .i64_eq()
                .i32_or()
                .if_(BlockType::Empty)
                .local_get(a)
                .call(idxs.require_object_coercible.unwrap())
                .end();
        }
        Op::Throw => {
            ins.local_get(a).call(idxs.throw.unwrap());
            emit_restore_sp(ins, locs);
            ins.i64_const(JIT_EXCEPTION_BITS as i64).return_();
        }
        _ => {}
    }
}

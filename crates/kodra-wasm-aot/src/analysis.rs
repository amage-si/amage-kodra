//! Static analysis over Kodra bytecode:
//! - Discovers top-level function bindings (`Atom -> chunk_idx`).
//! - Performs CFG dataflow analysis for static callees (`fib`, sibling functions, `Math.*`).
//! - Validates AOT eligibility with detailed diagnostics.
//! - Computes the greatest fixed point of pure-`i32` specializable functions.

use crate::cfg::{Cfg, CondKind, Terminator};
use crate::WasmAotError;
use kodra_ast::{atoms, Atom};
use kodra_bytecode::{Chunk, CompiledProgram, Constant, Op};
use rustc_hash::{FxHashMap, FxHashSet};

/// Native WebAssembly `Math.*` operations lowered without any host imports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathOp {
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Trunc,
    Min,
    Max,
    Imul,
    Clz32,
}

/// Statically resolved call target at an `Op::Call` or `Op::CallThis` PC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallTarget {
    /// Direct intra-module call to another compiled Kodra chunk.
    Chunk(usize),
    /// Direct native WebAssembly instruction lowering for `Math.*`.
    MathBuiltin(MathOp),
}

/// Static rewrite for `Op::GetProp` on `Math`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropRewrite {
    MathConst(f64),
    MathFn(MathOp),
}

/// Abstract static register value for callee / `Math` propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegVal {
    Uninit,
    ChunkFn(usize),
    MathObj,
    MathFn(MathOp),
    Dynamic,
}

impl RegVal {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (RegVal::Uninit, x) | (x, RegVal::Uninit) => x,
            (a, b) if a == b => a,
            _ => RegVal::Dynamic,
        }
    }
}

/// Definite-`i32` register state for sound pure-`i32` specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum I32State {
    Bottom,
    DefI32,
    FnRef,
    MathObj,
    MathIntFn(MathOp),
    Top,
}

impl I32State {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (I32State::Bottom, x) | (x, I32State::Bottom) => x,
            (a, b) if a == b => a,
            _ => I32State::Top,
        }
    }
}

/// Per-chunk analysis summary consumed by the Wasm emitter.
#[derive(Debug, Clone)]
pub struct ChunkAnalysis {
    pub chunk_idx: usize,
    pub cfg: Cfg,
    pub call_targets: FxHashMap<usize, CallTarget>,
    pub prop_rewrites: FxHashMap<usize, PropRewrite>,
    pub global_fn_loads: FxHashMap<usize, usize>,
    pub global_math_loads: FxHashSet<usize>,
    pub direct_callees: FxHashSet<usize>,
    pub local_pure_i32_ok: bool,
    /// DynamicHost mode: `GetGlobal` PCs whose loaded function value never escapes
    /// (only consumed as the callee of a resolved direct `Op::Call`), mapped to `target_chunk`.
    pub non_escaping_fn_loads: FxHashMap<usize, usize>,
    /// DynamicHost mode: max number of 8-byte linear-memory scratch slots needed by this chunk.
    pub max_mem_slots: u32,
}

/// Build `Atom -> chunk_idx` from chunk 0's top-level `CreateClosure` + `DefineGlobal`
/// bindings and every chunk's own declared `name`.
pub fn build_global_fn_map(program: &CompiledProgram) -> FxHashMap<Atom, usize> {
    let mut map = FxHashMap::default();
    if let Some(script) = program.chunks.first() {
        let mut reg_fn: FxHashMap<u16, usize> = FxHashMap::default();
        for ins in &script.code {
            match ins.op {
                Op::CreateClosure => {
                    let target = script.resolve_closure_chunk(ins.get_u32()) as usize;
                    if target < program.chunks.len() {
                        reg_fn.insert(ins.dst, target);
                    }
                }
                Op::Move => {
                    if let Some(&target) = reg_fn.get(&ins.a) {
                        reg_fn.insert(ins.dst, target);
                    } else {
                        reg_fn.remove(&ins.dst);
                    }
                }
                Op::DefineGlobal | Op::SetGlobal => {
                    if let Some(&target) = reg_fn.get(&ins.dst) {
                        map.insert(Atom(ins.get_u32()), target);
                    }
                }
                _ => {
                    reg_fn.remove(&ins.dst);
                }
            }
        }
    }
    for (idx, chunk) in program.chunks.iter().enumerate().skip(1) {
        if let Some(name) = chunk.name {
            map.entry(name).or_insert(idx);
        }
    }
    map
}

fn math_prop_rewrite(atom: Atom) -> Option<PropRewrite> {
    if atom == atoms::PI {
        Some(PropRewrite::MathConst(std::f64::consts::PI))
    } else if atom == atoms::E {
        Some(PropRewrite::MathConst(std::f64::consts::E))
    } else if atom == atoms::SQRT {
        Some(PropRewrite::MathFn(MathOp::Sqrt))
    } else if atom == atoms::ABS {
        Some(PropRewrite::MathFn(MathOp::Abs))
    } else if atom == atoms::FLOOR {
        Some(PropRewrite::MathFn(MathOp::Floor))
    } else if atom == atoms::CEIL {
        Some(PropRewrite::MathFn(MathOp::Ceil))
    } else if atom == atoms::TRUNC {
        Some(PropRewrite::MathFn(MathOp::Trunc))
    } else if atom == atoms::MIN {
        Some(PropRewrite::MathFn(MathOp::Min))
    } else if atom == atoms::MAX {
        Some(PropRewrite::MathFn(MathOp::Max))
    } else if atom == atoms::IMUL {
        Some(PropRewrite::MathFn(MathOp::Imul))
    } else if atom == atoms::CLZ32 {
        Some(PropRewrite::MathFn(MathOp::Clz32))
    } else {
        None
    }
}

/// Analyze a single chunk for eligibility, static call targets, `Math.*` intrinsics,
/// and local pure-`i32` compatibility.
pub fn analyze_chunk(
    program: &CompiledProgram,
    chunk_idx: usize,
    global_fn_map: &FxHashMap<Atom, usize>,
) -> Result<ChunkAnalysis, WasmAotError> {
    let chunk = program
        .chunks
        .get(chunk_idx)
        .ok_or(WasmAotError::InvalidChunkIndex(chunk_idx))?;

    if chunk.is_async {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "async functions are not supported in pure Wasm AOT",
        });
    }
    if chunk.has_rest_param {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "rest parameters are not supported in pure Wasm AOT",
        });
    }
    if !chunk.upvalues.is_empty() {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "closures capturing upvalues are not supported in pure Wasm AOT",
        });
    }

    let cfg = Cfg::build(chunk);
    let num_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
    let num_blks = cfg.blocks.len();

    // 1. Forward fixed-point dataflow for static callee / Math propagation.
    let mut blk_in = vec![vec![RegVal::Uninit; num_regs]; num_blks];
    for r in 0..chunk.param_count as usize {
        blk_in[0][r] = RegVal::Dynamic;
    }

    let mut changed = true;
    while changed {
        changed = false;
        for blk in &cfg.blocks {
            let mut state = blk_in[blk.id].clone();
            for &pc in &blk.body_pcs {
                step_regval(chunk, pc, global_fn_map, &mut state);
            }
            for &succ in &cfg.succs[blk.id] {
                for r in 0..num_regs {
                    let joined = blk_in[succ][r].join(state[r]);
                    if joined != blk_in[succ][r] {
                        blk_in[succ][r] = joined;
                        changed = true;
                    }
                }
            }
        }
    }

    // 2. Validate every reachable instruction and collect resolved targets.
    let mut call_targets = FxHashMap::default();
    let mut prop_rewrites = FxHashMap::default();
    let mut global_fn_loads = FxHashMap::default();
    let mut global_math_loads = FxHashSet::default();
    let mut direct_callees = FxHashSet::default();

    for blk in &cfg.blocks {
        let mut state = blk_in[blk.id].clone();
        for &pc in &blk.body_pcs {
            let ins = chunk.code[pc];
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis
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
                | Op::Eq
                | Op::Neq
                | Op::StrictEq
                | Op::StrictNeq
                | Op::Lt
                | Op::Lte
                | Op::Gt
                | Op::Gte => {}

                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    match chunk.consts.get(ci) {
                        Some(Constant::Float(_)) => {}
                        _ => {
                            return Err(WasmAotError::UnsupportedOpcode {
                                chunk_idx,
                                pc,
                                op: ins.op,
                            });
                        }
                    }
                }

                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    if atom == atoms::NAN || atom == atoms::INFINITY || atom == atoms::UNDEFINED {
                        // Builtin numeric/primitive constant.
                    } else if atom == atoms::MATH {
                        global_math_loads.insert(pc);
                    } else if let Some(&target_idx) = global_fn_map.get(&atom) {
                        global_fn_loads.insert(pc, target_idx);
                    } else if chunk.name == Some(atom) {
                        global_fn_loads.insert(pc, chunk_idx);
                    } else {
                        return Err(WasmAotError::UnresolvedGlobal {
                            chunk_idx,
                            pc,
                            atom,
                        });
                    }
                }

                Op::CreateClosure => {
                    let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
                    let target_chunk = program
                        .chunks
                        .get(target)
                        .ok_or(WasmAotError::InvalidChunkIndex(target))?;
                    if !target_chunk.upvalues.is_empty() {
                        return Err(WasmAotError::UnsupportedFeature {
                            chunk_idx,
                            reason: "nested closure capturing upvalues is not supported in Wasm AOT",
                        });
                    }
                }

                Op::GetProp => {
                    let obj_state = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                    let atom = chunk.prop_ic_atom_opt(ins.b as usize).ok_or(
                        WasmAotError::UnsupportedOpcode {
                            chunk_idx,
                            pc,
                            op: ins.op,
                        },
                    )?;
                    if obj_state == RegVal::MathObj {
                        if let Some(rw) = math_prop_rewrite(atom) {
                            prop_rewrites.insert(pc, rw);
                        } else {
                            return Err(WasmAotError::UnsupportedOpcode {
                                chunk_idx,
                                pc,
                                op: ins.op,
                            });
                        }
                    } else {
                        return Err(WasmAotError::UnsupportedOpcode {
                            chunk_idx,
                            pc,
                            op: ins.op,
                        });
                    }
                }

                Op::Call => {
                    let callee_state = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                    match callee_state {
                        RegVal::ChunkFn(target_idx) => {
                            call_targets.insert(pc, CallTarget::Chunk(target_idx));
                            direct_callees.insert(target_idx);
                        }
                        RegVal::MathFn(mop) => {
                            call_targets.insert(pc, CallTarget::MathBuiltin(mop));
                        }
                        _ => {
                            return Err(WasmAotError::UnresolvedCall { chunk_idx, pc });
                        }
                    }
                }

                Op::CallThis => {
                    let callee_state = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                    match callee_state {
                        RegVal::MathFn(mop) => {
                            call_targets.insert(pc, CallTarget::MathBuiltin(mop));
                        }
                        RegVal::ChunkFn(target_idx) => {
                            call_targets.insert(pc, CallTarget::Chunk(target_idx));
                            direct_callees.insert(target_idx);
                        }
                        _ => {
                            return Err(WasmAotError::UnresolvedCall { chunk_idx, pc });
                        }
                    }
                }

                _ => {
                    return Err(WasmAotError::UnsupportedOpcode {
                        chunk_idx,
                        pc,
                        op: ins.op,
                    });
                }
            }
            step_regval(chunk, pc, global_fn_map, &mut state);
        }
    }

    // 3. Sound local pure-i32 definite-type analysis over reachable CFG.
    let local_pure_i32_ok = check_local_pure_i32(
        program,
        chunk,
        &cfg,
        &call_targets,
        &prop_rewrites,
        &global_fn_loads,
        &global_math_loads,
    );

    Ok(ChunkAnalysis {
        chunk_idx,
        cfg,
        call_targets,
        prop_rewrites,
        global_fn_loads,
        global_math_loads,
        direct_callees,
        local_pure_i32_ok,
        non_escaping_fn_loads: FxHashMap::default(),
        max_mem_slots: 0,
    })
}

fn step_regval(
    chunk: &Chunk,
    pc: usize,
    global_fn_map: &FxHashMap<Atom, usize>,
    state: &mut [RegVal],
) {
    let ins = chunk.code[pc];
    let dst = ins.dst as usize;
    match ins.op {
        Op::Move => {
            if dst < state.len() && (ins.a as usize) < state.len() {
                state[dst] = state[ins.a as usize];
            }
        }
        Op::GetGlobal => {
            let atom = Atom(ins.get_u32());
            if dst < state.len() {
                if atom == atoms::MATH {
                    state[dst] = RegVal::MathObj;
                } else if let Some(&t) = global_fn_map.get(&atom) {
                    state[dst] = RegVal::ChunkFn(t);
                } else {
                    state[dst] = RegVal::Dynamic;
                }
            }
        }
        Op::CreateClosure => {
            if dst < state.len() {
                state[dst] = RegVal::ChunkFn(chunk.resolve_closure_chunk(ins.get_u32()) as usize);
            }
        }
        Op::GetProp => {
            if dst < state.len() {
                let obj = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                if obj == RegVal::MathObj {
                    if let Some(atom) = chunk.prop_ic_atom_opt(ins.b as usize) {
                        state[dst] = match math_prop_rewrite(atom) {
                            Some(PropRewrite::MathFn(mop)) => RegVal::MathFn(mop),
                            _ => RegVal::Dynamic,
                        };
                        return;
                    }
                }
                state[dst] = RegVal::Dynamic;
            }
        }
        Op::Inc | Op::Dec => {
            if dst < state.len() {
                state[dst] = RegVal::Dynamic;
            }
        }
        _ => {
            if dst < state.len() {
                state[dst] = RegVal::Dynamic;
            }
        }
    }
}

fn check_local_pure_i32(
    program: &CompiledProgram,
    chunk: &Chunk,
    cfg: &Cfg,
    call_targets: &FxHashMap<usize, CallTarget>,
    prop_rewrites: &FxHashMap<usize, PropRewrite>,
    global_fn_loads: &FxHashMap<usize, usize>,
    global_math_loads: &FxHashSet<usize>,
) -> bool {
    let num_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
    let num_blks = cfg.blocks.len();

    let mut blk_in = vec![vec![I32State::Bottom; num_regs]; num_blks];
    for r in 0..chunk.param_count as usize {
        blk_in[0][r] = I32State::DefI32;
    }

    let step = |pc: usize, state: &mut [I32State]| -> bool {
        let ins = chunk.code[pc];
        let is_i32 = |r: u16, s: &[I32State]| s.get(r as usize) == Some(&I32State::DefI32);
        match ins.op {
            Op::Move => {
                let v = state.get(ins.a as usize).copied().unwrap_or(I32State::Top);
                if v == I32State::Bottom || v == I32State::Top {
                    return false;
                }
                state[ins.dst as usize] = v;
                true
            }
            Op::LoadInt => {
                state[ins.dst as usize] = I32State::DefI32;
                true
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Mod
            | Op::BitAnd
            | Op::BitOr
            | Op::BitXor
            | Op::Shl
            | Op::Shr
            | Op::Ushr => {
                if !is_i32(ins.a, state) || !is_i32(ins.b, state) {
                    return false;
                }
                state[ins.dst as usize] = I32State::DefI32;
                true
            }
            Op::AddIntImm | Op::Neg | Op::BitNot => {
                if !is_i32(ins.a, state) {
                    return false;
                }
                state[ins.dst as usize] = I32State::DefI32;
                true
            }
            Op::Inc | Op::Dec => {
                if !is_i32(ins.dst, state) {
                    return false;
                }
                state[ins.dst as usize] = I32State::DefI32;
                true
            }
            Op::GetGlobal => {
                if global_fn_loads.contains_key(&pc) {
                    state[ins.dst as usize] = I32State::FnRef;
                    true
                } else if global_math_loads.contains(&pc) {
                    state[ins.dst as usize] = I32State::MathObj;
                    true
                } else {
                    false
                }
            }
            Op::CreateClosure => {
                state[ins.dst as usize] = I32State::FnRef;
                true
            }
            Op::GetProp => match prop_rewrites.get(&pc) {
                Some(PropRewrite::MathFn(mop @ (MathOp::Imul | MathOp::Clz32))) => {
                    state[ins.dst as usize] = I32State::MathIntFn(*mop);
                    true
                }
                _ => false,
            },
            Op::Call => match call_targets.get(&pc) {
                Some(&CallTarget::Chunk(target_idx)) => {
                    let target_params = program.chunks[target_idx].param_count as usize;
                    let argc = ins.flags as usize;
                    if argc < target_params {
                        // Missing JS argument would default to `undefined`, not i32.
                        return false;
                    }
                    let base = ins.b as usize;
                    for i in 0..target_params {
                        if !is_i32((base + i) as u16, state) {
                            return false;
                        }
                    }
                    state[ins.dst as usize] = I32State::DefI32;
                    true
                }
                Some(&CallTarget::MathBuiltin(MathOp::Imul)) => {
                    if ins.flags >= 2 && is_i32(ins.b, state) && is_i32(ins.b + 1, state) {
                        state[ins.dst as usize] = I32State::DefI32;
                        true
                    } else {
                        false
                    }
                }
                Some(&CallTarget::MathBuiltin(MathOp::Clz32)) => {
                    if ins.flags >= 1 && is_i32(ins.b, state) {
                        state[ins.dst as usize] = I32State::DefI32;
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            },
            Op::CallThis => match call_targets.get(&pc) {
                Some(&CallTarget::MathBuiltin(MathOp::Imul)) => {
                    if ins.flags >= 2 && is_i32(ins.b + 1, state) && is_i32(ins.b + 2, state) {
                        state[ins.dst as usize] = I32State::DefI32;
                        true
                    } else {
                        false
                    }
                }
                Some(&CallTarget::MathBuiltin(MathOp::Clz32)) => {
                    if ins.flags >= 1 && is_i32(ins.b + 1, state) {
                        state[ins.dst as usize] = I32State::DefI32;
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            },
            _ => false,
        }
    };

    // Fixed-point propagation of `I32State`.
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &cfg.blocks {
            let mut state = blk_in[blk.id].clone();
            for &pc in &blk.body_pcs {
                if !step(pc, &mut state) {
                    return false;
                }
            }
            for &succ in &cfg.succs[blk.id] {
                for r in 0..num_regs {
                    let joined = blk_in[succ][r].join(state[r]);
                    if joined != blk_in[succ][r] {
                        blk_in[succ][r] = joined;
                        changed = true;
                    }
                }
            }
        }
    }

    // Final verification pass over all body instructions + terminators.
    for blk in &cfg.blocks {
        let mut state = blk_in[blk.id].clone();
        for &pc in &blk.body_pcs {
            if !step(pc, &mut state) {
                return false;
            }
        }
        let is_i32 = |r: u16| state.get(r as usize) == Some(&I32State::DefI32);
        match blk.term {
            Terminator::Return(r) => {
                if !is_i32(r) {
                    return false;
                }
            }
            Terminator::ReturnUndefined => return false,
            Terminator::Jump(_) => {}
            Terminator::Branch { cond, .. } => match cond {
                CondKind::Truthy(r) => {
                    if !is_i32(r) {
                        return false;
                    }
                }
                CondKind::Nullish(_) => return false,
                CondKind::Lt(a, b)
                | CondKind::Lte(a, b)
                | CondKind::Gt(a, b)
                | CondKind::Gte(a, b)
                | CondKind::StrictEq(a, b)
                | CondKind::StrictNeq(a, b) => {
                    if !is_i32(a) || !is_i32(b) {
                        return false;
                    }
                }
            },
        }
    }

    true
}

/// Compute the greatest fixed point of pure-`i32` chunks across a set of analyzed chunks.
pub fn compute_pure_i32_closure(analyses: &FxHashMap<usize, ChunkAnalysis>) -> FxHashSet<usize> {
    let mut pure: FxHashSet<usize> = analyses
        .iter()
        .filter(|(_, a)| a.local_pure_i32_ok)
        .map(|(&idx, _)| idx)
        .collect();

    loop {
        let mut removed = Vec::new();
        for &idx in &pure {
            let a = &analyses[&idx];
            if a.direct_callees.iter().any(|c| !pure.contains(c)) {
                removed.push(idx);
            }
        }
        if removed.is_empty() {
            break;
        }
        for idx in removed {
            pure.remove(&idx);
        }
    }
    pure
}

/// Collect all global `Atom`s that may be mutated after initial script hoisting
/// (`SetGlobal` anywhere, or `DefineGlobal` in non-script chunks / repeated `DefineGlobal` in script).
pub fn collect_mutated_globals(program: &CompiledProgram) -> FxHashSet<Atom> {
    let mut mutated = FxHashSet::default();
    let mut seen_script_defs = FxHashSet::default();
    for (cidx, chunk) in program.chunks.iter().enumerate() {
        for ins in &chunk.code {
            match ins.op {
                Op::SetGlobal => {
                    mutated.insert(Atom(ins.get_u32()));
                }
                Op::DefineGlobal => {
                    let atom = Atom(ins.get_u32());
                    if cidx != 0 || !seen_script_defs.insert(atom) {
                        mutated.insert(atom);
                    }
                }
                _ => {}
            }
        }
    }
    mutated
}

fn is_dynamic_direct_callee_ok(program: &CompiledProgram, target_idx: usize) -> bool {
    let Some(c) = program.chunks.get(target_idx) else {
        return false;
    };
    !c.is_async && !c.is_generator && !c.has_rest_param && !c.uses_arguments && c.upvalues.is_empty()
}

fn step_regval_dynamic(
    program: &CompiledProgram,
    chunk: &Chunk,
    pc: usize,
    global_fn_map: &FxHashMap<Atom, usize>,
    mutated_globals: &FxHashSet<Atom>,
    state: &mut [RegVal],
) {
    let ins = chunk.code[pc];
    let dst = ins.dst as usize;
    match ins.op {
        Op::Move => {
            if dst < state.len() && (ins.a as usize) < state.len() {
                state[dst] = state[ins.a as usize];
            }
        }
        Op::GetGlobal => {
            let atom = Atom(ins.get_u32());
            if dst < state.len() {
                if !mutated_globals.contains(&atom) {
                    if let Some(&target) = global_fn_map.get(&atom) {
                        if is_dynamic_direct_callee_ok(program, target) {
                            state[dst] = RegVal::ChunkFn(target);
                            return;
                        }
                    }
                }
                state[dst] = RegVal::Dynamic;
            }
        }
        Op::IterNext => {
            if dst < state.len() {
                state[dst] = RegVal::Dynamic;
            }
            if (ins.b as usize) < state.len() {
                state[ins.b as usize] = RegVal::Dynamic;
            }
        }
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetProp
        | Op::DefineProp
        | Op::DefineMethod
        | Op::DefineComputedProp
        | Op::SetElem
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::Throw
        | Op::IterClose
        | Op::RequireObjectCoercible => {
            // None of these overwrite a register with a new value.
        }
        _ => {
            if dst < state.len() {
                state[dst] = RegVal::Dynamic;
            }
        }
    }
}

/// Returns `true` if `ins` reads register `r` (excluding the callee operand `ins.a` of a
/// resolved direct `Op::Call` when `ignore_direct_call_callee` is `true`).
fn instr_reads_reg(ins: kodra_bytecode::Instr, r: u16, ignore_direct_call_callee: bool) -> bool {
    let in_range = |base: u16, count: u16| r >= base && (r - base) < count;
    match ins.op {
        Op::LoadUndefined
        | Op::LoadNull
        | Op::LoadBool
        | Op::LoadInt
        | Op::LoadConst
        | Op::LoadThis
        | Op::GetGlobal
        | Op::TypeofGlobal
        | Op::NewObject
        | Op::CreateClosure => false,

        Op::Move
        | Op::Neg
        | Op::ToNumber
        | Op::Not
        | Op::BitNot
        | Op::Typeof
        | Op::AddIntImm
        | Op::GetProp
        | Op::DeleteProp
        | Op::GetLength
        | Op::ForInKeys
        | Op::IterInit
        | Op::IterNext
        | Op::Throw
        | Op::RequireObjectCoercible => ins.a == r,

        Op::Inc | Op::Dec | Op::SetGlobal | Op::DefineGlobal => ins.dst == r,

        Op::SetProp
        | Op::DefineProp
        | Op::DefineMethod
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread => ins.dst == r || ins.a == r,

        Op::SetElem | Op::DefineComputedProp => ins.dst == r || ins.a == r || ins.b == r,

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
        | Op::In
        | Op::Instanceof
        | Op::GetElem
        | Op::DeleteElem
        | Op::ConstructSpread
        | Op::IterClose => ins.a == r || ins.b == r,

        Op::NewObjectLiteral => in_range(ins.b, ins.flags as u16),
        Op::NewArray | Op::ConcatStr => in_range(ins.a, ins.b),
        Op::Call => {
            (!ignore_direct_call_callee && ins.a == r) || in_range(ins.b, ins.flags as u16)
        }
        Op::CallThis => ins.a == r || ins.b == r || in_range(ins.b + 1, ins.flags as u16),
        Op::Construct => ins.a == r || in_range(ins.b, ins.flags as u16),
        Op::CallSpread => ins.a == r || ins.b == r || (ins.flags != 0 && ins.dst == r),

        _ => true,
    }
}

fn term_reads_reg(term: Terminator, r: u16) -> bool {
    match term {
        Terminator::Return(x) => x == r,
        Terminator::ReturnUndefined | Terminator::Jump(_) => false,
        Terminator::Branch { cond, .. } => match cond {
            CondKind::Truthy(x) | CondKind::Nullish(x) => x == r,
            CondKind::Lt(a, b)
            | CondKind::Lte(a, b)
            | CondKind::Gt(a, b)
            | CondKind::Gte(a, b)
            | CondKind::StrictEq(a, b)
            | CondKind::StrictNeq(a, b) => a == r || b == r,
        },
    }
}

fn instr_writes_reg(ins: kodra_bytecode::Instr, r: u16) -> bool {
    match ins.op {
        Op::SetGlobal
        | Op::DefineGlobal
        | Op::SetProp
        | Op::DefineProp
        | Op::DefineMethod
        | Op::DefineComputedProp
        | Op::SetElem
        | Op::ArrayPush
        | Op::ArraySpread
        | Op::ObjectSpread
        | Op::Throw
        | Op::IterClose
        | Op::CloseUpvalues
        | Op::RequireObjectCoercible => false,
        Op::IterNext => ins.dst == r || ins.b == r,
        _ => ins.dst == r,
    }
}

/// Analyze a single chunk for `CompileMode::DynamicHost` eligibility, direct intra-module
/// call resolution, linear-memory scratch frame size, and non-escaping function loads.
pub fn analyze_chunk_dynamic(
    program: &CompiledProgram,
    chunk_idx: usize,
    global_fn_map: &FxHashMap<Atom, usize>,
    mutated_globals: &FxHashSet<Atom>,
) -> Result<ChunkAnalysis, WasmAotError> {
    let chunk = program
        .chunks
        .get(chunk_idx)
        .ok_or(WasmAotError::InvalidChunkIndex(chunk_idx))?;

    if chunk.is_async {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "async functions are not supported in DynamicHost Wasm AOT",
        });
    }
    if chunk.is_generator {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "generator functions are not supported in DynamicHost Wasm AOT",
        });
    }
    if chunk.has_rest_param {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "rest parameters are not supported in DynamicHost Wasm AOT",
        });
    }
    if chunk.uses_arguments {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "arguments object is not supported in DynamicHost Wasm AOT",
        });
    }
    if !chunk.upvalues.is_empty() {
        return Err(WasmAotError::UnsupportedFeature {
            chunk_idx,
            reason: "closures capturing upvalues are not supported in DynamicHost Wasm AOT",
        });
    }

    let cfg = Cfg::build(chunk);
    let num_regs = (chunk.max_regs as usize).max(chunk.param_count as usize);
    let num_blks = cfg.blocks.len();

    // 1. Forward dataflow for direct intra-module calls to non-mutated top-level functions.
    let mut blk_in = vec![vec![RegVal::Uninit; num_regs]; num_blks];
    for r in 0..chunk.param_count as usize {
        blk_in[0][r] = RegVal::Dynamic;
    }

    let mut changed = true;
    while changed {
        changed = false;
        for blk in &cfg.blocks {
            let mut state = blk_in[blk.id].clone();
            for &pc in &blk.body_pcs {
                step_regval_dynamic(program, chunk, pc, global_fn_map, mutated_globals, &mut state);
            }
            for &succ in &cfg.succs[blk.id] {
                for r in 0..num_regs {
                    let joined = blk_in[succ][r].join(state[r]);
                    if joined != blk_in[succ][r] {
                        blk_in[succ][r] = joined;
                        changed = true;
                    }
                }
            }
        }
    }

    // 2. Validate every reachable instruction and compute linear memory scratch frame size.
    let mut call_targets = FxHashMap::default();
    let mut global_fn_loads = FxHashMap::default();
    let mut direct_callees = FxHashSet::default();
    let mut max_mem_slots = 0u32;

    for blk in &cfg.blocks {
        let mut state = blk_in[blk.id].clone();
        for &pc in &blk.body_pcs {
            let ins = chunk.code[pc];
            match ins.op {
                Op::Move
                | Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadThis
                | Op::LoadConst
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
                | Op::NewObject
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread
                | Op::GetProp
                | Op::SetProp
                | Op::DefineProp
                | Op::DefineMethod
                | Op::DeleteProp
                | Op::GetElem
                | Op::SetElem
                | Op::DeleteElem
                | Op::GetLength
                | Op::CallSpread
                | Op::ConstructSpread
                | Op::Throw
                | Op::ForInKeys
                | Op::CloseUpvalues
                | Op::RequireObjectCoercible => {}

                Op::DefineComputedProp => {
                    if ins.flags != 0 {
                        return Err(WasmAotError::UnsupportedOpcode {
                            chunk_idx,
                            pc,
                            op: ins.op,
                        });
                    }
                }

                Op::IterInit => {
                    if ins.flags != 0 {
                        return Err(WasmAotError::UnsupportedFeature {
                            chunk_idx,
                            reason: "async iterators are not supported in DynamicHost Wasm AOT",
                        });
                    }
                }
                Op::IterNext => {
                    if ins.flags != 0 {
                        return Err(WasmAotError::UnsupportedFeature {
                            chunk_idx,
                            reason: "async iterators are not supported in DynamicHost Wasm AOT",
                        });
                    }
                    // Needs 4 bytes (1 8-byte slot) in linear memory for `done_ptr`.
                    max_mem_slots = max_mem_slots.max(1);
                }
                Op::IterClose => {
                    if (ins.flags & 2) != 0 {
                        return Err(WasmAotError::UnsupportedFeature {
                            chunk_idx,
                            reason: "async iterator close is not supported in DynamicHost Wasm AOT",
                        });
                    }
                }

                Op::NewObjectLiteral | Op::Construct | Op::CallThis => {
                    max_mem_slots = max_mem_slots.max(ins.flags as u32);
                }

                Op::NewArray | Op::ConcatStr => {
                    max_mem_slots = max_mem_slots.max(ins.b as u32);
                }

                Op::GetGlobal => {
                    let atom = Atom(ins.get_u32());
                    if !mutated_globals.contains(&atom) {
                        if let Some(&target_idx) = global_fn_map.get(&atom) {
                            if is_dynamic_direct_callee_ok(program, target_idx) {
                                global_fn_loads.insert(pc, target_idx);
                            }
                        }
                    }
                }

                Op::CreateClosure => {
                    let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
                    let target_chunk = program
                        .chunks
                        .get(target)
                        .ok_or(WasmAotError::InvalidChunkIndex(target))?;
                    if !target_chunk.upvalues.is_empty() {
                        return Err(WasmAotError::UnsupportedFeature {
                            chunk_idx,
                            reason: "nested closure capturing upvalues is not supported in DynamicHost Wasm AOT",
                        });
                    }
                }

                Op::Call => {
                    max_mem_slots = max_mem_slots.max(ins.flags as u32);
                    let callee_state = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                    if let RegVal::ChunkFn(target_idx) = callee_state {
                        call_targets.insert(pc, CallTarget::Chunk(target_idx));
                        direct_callees.insert(target_idx);
                    }
                }

                _ => {
                    return Err(WasmAotError::UnsupportedOpcode {
                        chunk_idx,
                        pc,
                        op: ins.op,
                    });
                }
            }
            step_regval_dynamic(program, chunk, pc, global_fn_map, mutated_globals, &mut state);
        }
    }

    // 3. Identify provably non-escaping `GetGlobal` loads of direct-call functions so we can
    //    skip calling `kodra.get_global` on hot recursive / helper call sites!
    let mut non_escaping_fn_loads = FxHashMap::default();
    if !global_fn_loads.is_empty() {
        let mut regs_read_outside_direct_callee = FxHashSet::default();
        for blk in &cfg.blocks {
            for &pc in &blk.body_pcs {
                let ins = chunk.code[pc];
                let is_direct_call =
                    ins.op == Op::Call && matches!(call_targets.get(&pc), Some(CallTarget::Chunk(_)));
                for r in 0..num_regs as u16 {
                    if instr_reads_reg(ins, r, is_direct_call) {
                        regs_read_outside_direct_callee.insert(r);
                    }
                }
            }
            for r in 0..num_regs as u16 {
                if term_reads_reg(blk.term, r) {
                    regs_read_outside_direct_callee.insert(r);
                }
            }
        }

        for blk in &cfg.blocks {
            for (pos, &pc) in blk.body_pcs.iter().enumerate() {
                let Some(&target_idx) = global_fn_loads.get(&pc) else {
                    continue;
                };
                let r = chunk.code[pc].dst;
                if !regs_read_outside_direct_callee.contains(&r) {
                    non_escaping_fn_loads.insert(pc, target_idx);
                    continue;
                }
                // Local block check: if `r` is overwritten before block exit and every read
                // before overwrite is strictly the callee of a resolved direct `Op::Call`, it
                // cannot escape either!
                let mut safe = false;
                for &next_pc in &blk.body_pcs[pos + 1..] {
                    let next_ins = chunk.code[next_pc];
                    let is_direct_call = next_ins.op == Op::Call
                        && matches!(call_targets.get(&next_pc), Some(CallTarget::Chunk(_)));
                    if instr_reads_reg(next_ins, r, is_direct_call) {
                        break;
                    }
                    if instr_writes_reg(next_ins, r) {
                        safe = true;
                        break;
                    }
                }
                if safe {
                    non_escaping_fn_loads.insert(pc, target_idx);
                }
            }
        }
    }

    Ok(ChunkAnalysis {
        chunk_idx,
        cfg,
        call_targets,
        prop_rewrites: FxHashMap::default(),
        global_fn_loads,
        global_math_loads: FxHashSet::default(),
        direct_callees,
        local_pure_i32_ok: false,
        non_escaping_fn_loads,
        max_mem_slots,
    })
}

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
                    let target = ins.get_u32() as usize;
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
                    let target = ins.get_u32() as usize;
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
                    let ic = chunk.prop_ics.get(ins.b as usize).ok_or(
                        WasmAotError::UnsupportedOpcode {
                            chunk_idx,
                            pc,
                            op: ins.op,
                        },
                    )?;
                    if obj_state == RegVal::MathObj {
                        if let Some(rw) = math_prop_rewrite(ic.atom) {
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
                state[dst] = RegVal::ChunkFn(ins.get_u32() as usize);
            }
        }
        Op::GetProp => {
            if dst < state.len() {
                let obj = state.get(ins.a as usize).copied().unwrap_or(RegVal::Dynamic);
                if obj == RegVal::MathObj {
                    if let Some(ic) = chunk.prop_ics.get(ins.b as usize) {
                        state[dst] = match math_prop_rewrite(ic.atom) {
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

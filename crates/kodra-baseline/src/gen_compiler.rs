//! Direct x86-64 Sync Generator Baseline JIT (`compile_generator_chunk`).
//!
//! Compiles synchronous JavaScript generator chunks (`function*`) into native x86-64 machine code
//! operating **directly in-place** on `GeneratorData.saved_regs` (`R13 = regs_ptr`, zero register
//! copy on entry/yield/bailout!) with an O(1) embedded `resume_pc` jump table.
//!
//! Design & Soundness:
//! - Shares the full Deegen-style template emitter in `compiler.rs` so hot loops, 2-way `CallIcCell`,
//!   4-way `PropIcCell` + `PropStubCache`, 2-way `SetPropIcCell`, 3-way `StrElemIcCell`/`SetStrElemIcCell`,
//!   inline `StrictEq`, inline ASCII `str[i]`/`GetLength`, slab `NewObject`/`NewObjectLiteral`/`NewArray`,
//!   and 13 direct native built-ins all execute at full native x86-64 speed inside generators!
//! - Never rejects a whole generator chunk just because it contains `Op::YieldStar` or `try`/`catch`/`finally`
//!   (`Op::PushHandler`/`Op::PopHandler`/`Op::EndFinally`) — instead emits a 2-instruction `BailoutToInterp`
//!   at those sites so all surrounding code runs natively while delegating those exact instructions to the
//!   100%-Test262-exact interpreter.
//! - Polls sandbox interrupts (`*vm.interrupt_word_ptr != 0`) and `vm.gc_requested != 0` on every loop
//!   backedge, bailing out cleanly (`GEN_STATUS_BAILOUT` at `target_pc`) with `saved_regs` already up-to-date.
//! - Uses heap-backed `IterData` for `for..of` inside generators (never stack-only iterators) so iterators
//!   survive `yield`, `yield*`, bailouts, and `g.return()`/`g.throw()` with 100% ECMA-262 fidelity.

#[cfg(all(target_arch = "x86_64", unix))]
use crate::compiler::{compile_generator_chunk_inner, CompileIcStores};
#[cfg(all(target_arch = "x86_64", unix))]
use crate::exec_mem::ExecMem;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_bytecode::{Chunk, Op};
use kodra_vm::Vm;

/// Status written to `*out_status` when the generator finishes via `return` or implicit fallthrough.
pub const GEN_STATUS_RETURN: u32 = 0;
/// Status written to `*out_status` when the generator suspends at `Op::Yield`.
pub const GEN_STATUS_YIELD: u32 = 1;
/// Status written to `*out_status` when the generator bails out cleanly to the interpreter at `*out_pc`.
pub const GEN_STATUS_BAILOUT: u32 = 2;
/// Status written to `*out_status` when an uncaught exception was thrown (`vm.pending_exception_bits`).
pub const GEN_STATUS_EXCEPTION: u32 = 3;

/// Maximum `chunk.max_regs` supported for sync generator baseline compilation.
pub const MAX_GEN_BASELINE_REGS: u16 = 256;

/// Entry signature for a Baseline-compiled sync generator step:
/// - `vm`: `*mut Vm` (caller must ensure `vm.jit_depth > 0`, `vm.jit_closure_obj`, and
///   `vm.jit_closure_uv_ptr` are set for the active generator closure and restored on return,
///   and only invoke when `saved_handlers`, `pending_finally_stack`, `saved_upvalues`, and
///   `yield_star_iter` are empty).
/// - `regs_ptr`: `*mut u64` (points directly to `GeneratorData.saved_regs.as_mut_ptr()`,
///   length `>= BaselineGenCode::num_regs`).
/// - `this_bits`: `u64` (generator's saved `this_val`).
/// - `resume_pc`: `u32` (bytecode PC to resume at; `0` on initial start or `initial_yield_pc + 1`
///   after initial yield).
/// - `out_pc`: `*mut u32` (receives next resume PC on `GEN_STATUS_YIELD` or current PC on
///   `GEN_STATUS_BAILOUT`).
/// - `out_dst_reg`: `*mut u16` (receives the `Op::Yield` dst register on `GEN_STATUS_YIELD` so
///   `next(sent_val)` writes `regs_ptr[dst] = sent_val` before the next step, or `u16::MAX` on
///   initial yield / bailout).
/// - `out_status`: `*mut u32` (`0` = Return(val), `1` = Yield(val), `2` = BailoutToInterp at
///   `*out_pc`, `3` = Exception in `vm.pending_exception_bits`).
/// Returns `u64` (`Value::bits()` of returned or yielded value, or `JIT_EXCEPTION_BITS` on exception).
pub type BaselineGenFn = unsafe extern "C" fn(
    vm: *mut Vm,
    regs_ptr: *mut u64,
    this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst_reg: *mut u16,
    out_status: *mut u32,
) -> u64;

/// Compiled sync generator native artifact owned by `BaselineJit`'s executable slab.
#[derive(Clone, Copy, Debug)]
pub struct BaselineGenCode {
    /// Native x86-64 step entry point.
    pub func: BaselineGenFn,
    /// Minimum `saved_regs` length required (`max(chunk.max_regs, param_count + has_rest_param)`).
    pub num_regs: u16,
    /// Number of bytecode instructions covered by the embedded `resume_pc` jump table.
    pub code_len: u32,
    /// `true` iff the compiled chunk contains at least one bailout site (`YieldStar` / handlers).
    pub has_bailouts: bool,
}

/// Static analysis summary for a sync generator chunk.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) struct GenChunkPlan {
    pub frame_regs: usize,
    pub max_scratch: usize,
    pub has_bailouts: bool,
    pub has_yield_star: bool,
    pub native_handlers: bool,
    pub has_captured_locals: bool,
    pub captured_locals: Vec<bool>,
}

/// Check whether all `PushHandler`/`PopHandler` pairs in `chunk` are pure non-yielding
/// iterator-destructuring guards (`catch_pc` starts with `Op::IterClose`, no `finally`,
/// no `Yield`/`YieldStar`, no backedges, and no jumps escaping out of the handler span).
#[cfg(all(target_arch = "x86_64", unix))]
fn can_use_native_destructuring_handlers(chunk: &Chunk, frame_regs: usize) -> bool {
    let code = &chunk.code;
    let mut stack: Vec<(usize, usize)> = Vec::new(); // (push_pc, catch_pc)
    let mut spans: Vec<(usize, usize)> = Vec::new(); // (push_pc, pop_pc)
    let mut total_pushes = 0usize;

    for (pc, ins) in code.iter().enumerate() {
        match ins.op {
            Op::PushHandler => {
                total_pushes += 1;
                if total_pushes > 24 || ins.b != 0xFFFF || ins.a == 0xFFFF {
                    return false;
                }
                let catch_pc = ins.a as usize;
                if catch_pc >= code.len()
                    || (ins.dst as usize) >= frame_regs
                    || code[catch_pc].op != Op::IterClose
                {
                    return false;
                }
                stack.push((pc, catch_pc));
            }
            Op::PopHandler => {
                let Some((push_pc, _)) = stack.pop() else {
                    return false;
                };
                spans.push((push_pc, pc));
            }
            Op::EndFinally => return false,
            Op::Yield | Op::YieldStar => {
                if !stack.is_empty() {
                    return false;
                }
            }
            _ => {}
        }
    }
    if !stack.is_empty() || total_pushes == 0 {
        return false;
    }

    // Verify no jump inside any handler span escapes the span or jumps backward.
    for &(push_pc, pop_pc) in &spans {
        for pc in (push_pc + 1)..pop_pc {
            let ins = code[pc];
            let target = match ins.op {
                Op::Jump
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => Some(ins.get_u32() as usize),
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => Some(ins.b as usize),
                _ => None,
            };
            if let Some(t) = target {
                if t <= pc || t > pop_pc {
                    return false;
                }
            }
        }
    }
    true
}

/// Verify sync generator eligibility and compute stack scratch requirements.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) fn analyze_gen_eligibility(vm: &Vm, chunk: &Chunk) -> Result<GenChunkPlan, &'static str> {
    if !chunk.is_generator {
        return Err("not_generator");
    }
    if chunk.is_async {
        return Err("async_generator");
    }
    if chunk.uses_arguments {
        return Err("uses_arguments");
    }
    if chunk.is_derived_ctor {
        return Err("derived_ctor");
    }
    if chunk.code.is_empty() {
        return Err("empty_chunk");
    }
    if chunk.code.len() > 65_536 {
        return Err("chunk_too_large");
    }
    let frame_regs = (chunk.max_regs as usize)
        .max(chunk.param_count as usize + usize::from(chunk.has_rest_param));
    if frame_regs > MAX_GEN_BASELINE_REGS as usize {
        return Err("too_many_regs");
    }

    let code_len = chunk.code.len();
    let mut max_scratch: usize = 4;
    let mut has_bailouts = false;
    let mut has_yield_star = false;
    let mut has_handlers = false;
    let mut has_captured_locals = false;
    let mut captured_locals: Vec<bool> = Vec::new();

    for ins in &chunk.code {
        match ins.op {
            Op::LoadArguments => return Err("uses_arguments"),
            Op::LoadSuperProto => return Err("super_proto"),
            Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
            Op::Await | Op::WrapPromise => return Err("async_op"),
            Op::LoadSuperCtor => {
                // Reject `eval`, `with`, `super`, `using` (only allow pure scalar/NFE sub-ops).
                if !matches!(ins.flags, 2 | 5 | 6 | 9 | 13 | 20) {
                    return Err("super_eval_or_with_op");
                }
            }
            Op::YieldStar => {
                // Fast-path native delegation for compiled sync generators & clean arrays,
                // with clean per-op bailout to interpreter for custom iterators / uncompiled callees.
                has_bailouts = true;
                has_yield_star = true;
            }
            Op::PushHandler | Op::PopHandler | Op::EndFinally => {
                has_handlers = true;
            }
            Op::IterInit | Op::IterNext => {
                if ins.flags != 0 {
                    return Err("async_iter");
                }
            }
            Op::IterClose => {
                if (ins.flags & 2) != 0 {
                    return Err("async_iter");
                }
            }
            Op::LoadConst => {
                if (ins.get_u32() as usize) >= chunk.consts.len() {
                    return Err("bad_const_idx");
                }
            }
            Op::GetUpvalue => {
                if (ins.a as usize) >= chunk.upvalues.len() {
                    return Err("bad_upvalue_idx");
                }
            }
            Op::SetUpvalue => {
                if (ins.dst as usize) >= chunk.upvalues.len() {
                    return Err("bad_upvalue_idx");
                }
            }
            Op::CreateClosure => {
                let target = ins.get_u32() as usize;
                let Some(tch) = vm.program.chunks.get(target) else {
                    return Err("bad_closure_chunk");
                };
                for u in &tch.upvalues {
                    if u.is_local {
                        if (u.index as usize) >= frame_regs {
                            return Err("bad_closure_local");
                        }
                        if captured_locals.is_empty() {
                            captured_locals.resize(frame_regs, false);
                        }
                        captured_locals[u.index as usize] = true;
                        has_captured_locals = true;
                    } else if (u.index as usize) >= chunk.upvalues.len() {
                        return Err("bad_closure_upvalue");
                    }
                }
            }
            Op::Jump
            | Op::JumpIfFalse
            | Op::JumpIfTrue
            | Op::JumpIfNullish
            | Op::JumpIfNotNullish => {
                if (ins.get_u32() as usize) >= code_len {
                    return Err("bad_jump_target");
                }
            }
            Op::LtJumpFalse
            | Op::LteJumpFalse
            | Op::GtJumpFalse
            | Op::GteJumpFalse
            | Op::StrictEqJumpFalse
            | Op::StrictNeqJumpFalse => {
                if (ins.b as usize) >= code_len {
                    return Err("bad_jump_target");
                }
            }
            Op::Call | Op::CallThis | Op::Construct | Op::NewObjectLiteral => {
                max_scratch = max_scratch.max(ins.flags as usize);
            }
            Op::NewArray | Op::ConcatStr => {
                max_scratch = max_scratch.max(ins.b as usize);
            }
            _ => {}
        }
    }

    let native_handlers =
        has_handlers && !has_captured_locals && can_use_native_destructuring_handlers(chunk, frame_regs);
    if has_handlers && !native_handlers {
        has_bailouts = true;
        if has_captured_locals {
            // Soundness guard: avoid handler bailouts while open upvalue cells are live on stack
            // in `resume_sync_gen_next_fast`.
            return Err("gen_captured_local_with_handler");
        }
    }

    Ok(GenChunkPlan {
        frame_regs,
        max_scratch,
        has_bailouts,
        has_yield_star,
        native_handlers,
        has_captured_locals,
        captured_locals,
    })
}

/// Compile synchronous generator `chunk_idx` into native x86-64 `BaselineGenCode`.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) fn compile_generator_chunk(
    exec_mem: &mut ExecMem,
    ics: &mut CompileIcStores<'_>,
    vm: &Vm,
    chunk_idx: usize,
) -> Result<BaselineGenCode, &'static str> {
    let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
        return Err("bad_chunk_idx");
    };
    let gplan = analyze_gen_eligibility(vm, chunk)?;
    compile_generator_chunk_inner(exec_mem, ics, vm, chunk_idx, gplan)
}

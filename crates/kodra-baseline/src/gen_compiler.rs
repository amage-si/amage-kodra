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
/// Status written to `*out_status` when an `async` function suspends at `Op::Await` on a pending Promise.
pub const GEN_STATUS_AWAIT: u32 = 4;
/// Internal status written to `*out_status` by an unmaterialized stack-buffered `FusedYsIcCell`
/// child (`vm.jit_active_gen_gid == u32::MAX`) at a tail `return yield*` site: the real suspended
/// leaf child OID is already in `GEN_HOT_TLS.pending_ys_bits`, so intermediate tail frames NEVER
/// materialize a `GeneratorData`!
pub const GEN_STATUS_TAIL_YIELD: u32 = 5;

/// Maximum `chunk.max_regs` supported for sync generator & `async` function baseline compilation.
pub const MAX_GEN_BASELINE_REGS: u16 = 512;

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

/// Static analysis summary for a sync generator or non-generator `async` function chunk.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) struct GenChunkPlan {
    pub frame_regs: usize,
    pub max_scratch: usize,
    pub is_async_fn: bool,
    pub has_bailouts: bool,
    pub has_yield_star: bool,
    pub native_handlers: bool,
    pub has_captured_locals: bool,
    pub captured_locals: Vec<bool>,
    pub fast_iter_slot: Vec<i16>,
    pub fast_iter_regs: Vec<u16>,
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
            Op::Yield | Op::YieldStar | Op::Await => {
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

/// Verify sync generator OR non-generator `async` function eligibility and compute stack layout.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) fn analyze_gen_eligibility(vm: &Vm, chunk: &Chunk) -> Result<GenChunkPlan, &'static str> {
    let is_async_fn = chunk.is_async && !chunk.is_generator;
    if !chunk.is_generator && !is_async_fn {
        return Err("not_generator_or_async");
    }
    if chunk.is_generator && chunk.is_async {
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
    let mut has_sync_iter_init = false;

    for ins in &chunk.code {
        match ins.op {
            Op::LoadArguments => return Err("uses_arguments"),
            Op::LoadSuperProto => {
                if (ins.dst as usize) >= frame_regs {
                    return Err("bad_reg");
                }
            }
            Op::DynamicImport | Op::LoadImportMeta => return Err("module_op"),
            Op::Await | Op::WrapPromise => {
                if !is_async_fn {
                    return Err("async_op");
                }
            }
            Op::Yield => {
                if is_async_fn {
                    return Err("generator_op");
                }
            }
            Op::LoadSuperCtor => {
                // Reject `eval`, `with`, `using` (allow pure scalar/NFE/`new.target`/`GetSuperProp` sub-ops).
                if ins.flags == 22 {
                    if (ins.dst as usize) >= frame_regs
                        || (ins.a as usize) >= frame_regs
                        || (ins.b as usize) >= chunk.prop_ic_count()
                    {
                        return Err("bad_reg");
                    }
                } else if !matches!(ins.flags, 1 | 2 | 5 | 6 | 9 | 13 | 20) {
                    return Err("super_eval_or_with_op");
                }
            }
            Op::YieldStar => {
                if is_async_fn {
                    return Err("generator_op");
                }
                // Fast-path native delegation for compiled sync generators & clean arrays,
                // with clean per-op bailout to interpreter for custom iterators / uncompiled callees.
                has_bailouts = true;
                has_yield_star = true;
            }
            Op::PushHandler | Op::PopHandler | Op::EndFinally => {
                has_handlers = true;
            }
            Op::IterInit => {
                if ins.flags != 0 {
                    return Err("async_iter");
                }
                has_sync_iter_init = true;
            }
            Op::IterNext => {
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
                let target = chunk.resolve_closure_chunk(ins.get_u32()) as usize;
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

    // Pure non-suspending destructuring guards (`const [a, b] = ...`) execute natively even when
    // the function also captures locals (`exc_lbl` already mirrors `err_reg` into `cells_off`!).
    let native_handlers = has_handlers
        && (is_async_fn || !has_captured_locals)
        && can_use_native_destructuring_handlers(chunk, frame_regs);
    if has_handlers && !native_handlers {
        has_bailouts = true;
        if !is_async_fn && has_captured_locals {
            // Soundness guard for sync generators inside `resume_sync_gen_next_fast`.
            return Err("gen_captured_local_with_handler");
        }
    }

    // Zero-alloc stack array & ASCII-string iteration (`for (const x of arr/str)`, `let [a, b] = str`)
    // inside BOTH sync generators and `async` functions!
    // Active fast iterators are automatically materialized onto the heap before any `GEN_STATUS_YIELD`,
    // `GEN_STATUS_AWAIT`, or `GEN_STATUS_BAILOUT` exit, so loops/destructurings without yields inside
    // run 100% zero-alloc!
    let mut fast_iter_slot = Vec::new();
    let mut fast_iter_regs = Vec::new();
    if has_sync_iter_init {
        const MAX_ASYNC_FAST_ITERS: usize = 16;
        let mut is_iter_init = vec![false; frame_regs];
        let mut bad = vec![false; frame_regs];
        let param_end =
            (chunk.param_count as usize + usize::from(chunk.has_rest_param)).min(frame_regs);
        for b in &mut bad[..param_end] {
            *b = true;
        }
        if has_captured_locals {
            for (r, &cap) in captured_locals.iter().enumerate() {
                if cap {
                    bad[r] = true;
                }
            }
        }
        let mark_bad = |bad: &mut [bool], r: u16| {
            if let Some(slot) = bad.get_mut(r as usize) {
                *slot = true;
            }
        };
        for ins in &chunk.code {
            match ins.op {
                Op::IterInit => {
                    mark_bad(&mut bad, ins.a);
                    if ins.flags == 0 && (ins.dst as usize) < frame_regs {
                        is_iter_init[ins.dst as usize] = true;
                    } else {
                        mark_bad(&mut bad, ins.dst);
                    }
                }
                Op::IterNext => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.b);
                    if ins.flags != 0 {
                        mark_bad(&mut bad, ins.a);
                    }
                }
                Op::IterClose => {
                    mark_bad(&mut bad, ins.b);
                    if (ins.flags & 2) != 0 {
                        mark_bad(&mut bad, ins.a);
                    }
                }
                Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadBool
                | Op::LoadInt
                | Op::LoadConst
                | Op::LoadThis
                | Op::GetGlobal
                | Op::TypeofGlobal
                | Op::GetUpvalue
                | Op::NewObject
                | Op::CreateClosure
                | Op::SetGlobal
                | Op::DefineGlobal
                | Op::Inc
                | Op::Dec
                | Op::JumpIfFalse
                | Op::JumpIfTrue
                | Op::JumpIfNullish
                | Op::JumpIfNotNullish => {
                    mark_bad(&mut bad, ins.dst);
                }
                Op::LoadSuperCtor => {
                    if ins.flags != 6 {
                        mark_bad(&mut bad, ins.dst);
                    }
                    if matches!(ins.flags, 9 | 13 | 20 | 22) {
                        mark_bad(&mut bad, ins.a);
                    }
                }
                Op::SetUpvalue | Op::Return | Op::Throw | Op::RequireObjectCoercible => {
                    mark_bad(&mut bad, ins.a);
                }
                Op::Move
                | Op::AddIntImm
                | Op::Neg
                | Op::ToNumber
                | Op::Not
                | Op::BitNot
                | Op::Typeof
                | Op::GetProp
                | Op::SetProp
                | Op::DefineProp
                | Op::DeleteProp
                | Op::GetLength
                | Op::ForInKeys
                | Op::ArrayPush
                | Op::ArraySpread
                | Op::ObjectSpread
                | Op::DefineMethod
                | Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse
                | Op::Await
                | Op::WrapPromise
                | Op::Yield
                | Op::YieldStar => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                }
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
                | Op::SetElem
                | Op::DeleteElem
                | Op::DefineComputedProp
                | Op::CallSpread
                | Op::ConstructSpread => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    mark_bad(&mut bad, ins.b);
                }
                Op::CreateClass => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    if ins.b != 0xFFFF {
                        mark_bad(&mut bad, ins.b);
                    }
                }
                Op::NewObjectLiteral => {
                    mark_bad(&mut bad, ins.dst);
                    for i in 0..ins.flags as u16 {
                        mark_bad(&mut bad, ins.b.wrapping_add(i));
                    }
                }
                Op::NewArray | Op::ConcatStr => {
                    mark_bad(&mut bad, ins.dst);
                    for i in 0..ins.b {
                        mark_bad(&mut bad, ins.a.wrapping_add(i));
                    }
                }
                Op::Call | Op::Construct => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    for i in 0..ins.flags as u16 {
                        mark_bad(&mut bad, ins.b.wrapping_add(i));
                    }
                }
                Op::CallThis => {
                    mark_bad(&mut bad, ins.dst);
                    mark_bad(&mut bad, ins.a);
                    mark_bad(&mut bad, ins.b);
                    for i in 0..ins.flags as u16 {
                        mark_bad(&mut bad, ins.b.wrapping_add(1 + i));
                    }
                }
                Op::PushHandler => {
                    if ins.a != 0xFFFF {
                        mark_bad(&mut bad, ins.dst);
                    }
                }
                Op::CloseUpvalues
                | Op::Jump
                | Op::ReturnUndefined
                | Op::PopHandler
                | Op::EndFinally => {}
                Op::LoadSuperProto => {
                    mark_bad(&mut bad, ins.dst);
                }
                Op::LoadArguments | Op::DynamicImport | Op::LoadImportMeta => {
                    unreachable!("rejected in first eligibility pass");
                }
            }
        }
        fast_iter_slot.resize(frame_regs, -1);
        for r in 0..frame_regs {
            if is_iter_init[r] && !bad[r] && fast_iter_regs.len() < MAX_ASYNC_FAST_ITERS {
                fast_iter_slot[r] = fast_iter_regs.len() as i16;
                fast_iter_regs.push(r as u16);
            }
        }
    }

    Ok(GenChunkPlan {
        frame_regs,
        max_scratch,
        is_async_fn,
        has_bailouts,
        has_yield_star,
        native_handlers,
        has_captured_locals,
        captured_locals,
        fast_iter_slot,
        fast_iter_regs,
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

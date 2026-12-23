//! `kodra-baseline` — Ultra-fast Tier-1 Deegen-style Direct x86-64 Template Baseline JIT.
//!
//! Design goals:
//! - Microsecond-scale compilation (~2–15 µs/chunk) directly to native machine code (zero IR/regalloc tax).
//! - Complete bytecode opcode coverage (try/catch/finally, throw, instanceof, in, ...rest, spreads,
//!   classes, closures, and synchronous generators via `compile_generator_chunk`).
//! - Inline 2-way `CallIcCell` for `Call` / `CallThis` (JS closures with automatic live Tier-2 pickup +
//!   13 direct native built-ins) with zero-copy arg passing when locals are uncaptured.
//! - 4-way runtime inline caches for `GetProp` (inline + overflow + prototype + negative) + `PropStubCache`,
//!   2-way `SetProp`, 3-way `StrElem` / `SetStrElem`, inline `NewObject` / `NewObjectLiteral` / `NewArray`.
//! - Built-in execution counters & `CallSiteFeedback` recording to promote truly hot functions to Tier-2 Cranelift.

#[cfg(all(target_arch = "x86_64", unix))]
mod compiler;
#[cfg(all(target_arch = "x86_64", unix))]
pub use kodra_x64::exec_mem;
mod gen_compiler;
#[cfg(all(target_arch = "x86_64", unix))]
mod helpers;
#[cfg(all(target_arch = "x86_64", unix))]
pub use kodra_x64::x64;

pub use gen_compiler::{
    BaselineGenCode, BaselineGenFn, GEN_STATUS_AWAIT, GEN_STATUS_BAILOUT, GEN_STATUS_EXCEPTION,
    GEN_STATUS_RETURN, GEN_STATUS_YIELD, MAX_GEN_BASELINE_REGS,
};

use kodra_vm::{JitCompileOutcome, Vm};

/// Tier-1 direct native baseline JIT compiler.
///
/// Field drop order is significant: `gen_reg_tokens` unregisters generator entries first,
/// `exec_mem` unmaps executable slabs next, and pinned runtime IC cell arenas are freed last.
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Default)]
pub struct BaselineJit {
    gen_reg_tokens: Vec<helpers::GenRegToken>,
    exec_mem: exec_mem::ExecMem,
    thunks: compiler::BaselineSharedThunks,
    scratch: compiler::CompileScratch,
    str_iter_clean: Option<Box<helpers::StrIterCleanCell>>,
    prop_ics: Vec<Box<[helpers::PropIcCell]>>,
    set_ics: Vec<Box<[helpers::SetPropIcCell]>>,
    str_const_cells: Vec<Box<[helpers::StrConstCell]>>,
    str_elem_ics: Vec<Box<[helpers::StrElemIcCell]>>,
    set_str_elem_ics: Vec<Box<[helpers::SetStrElemIcCell]>>,
    obj_lit_ics: Vec<Box<[helpers::ObjLitIcCell]>>,
    instanceof_ics: Vec<Box<[kodra_vm::InstanceofIcCell]>>,
    construct_ics: Vec<Box<[kodra_vm::ConstructIcCell]>>,
    call_ics: Vec<Box<[helpers::CallIcCell]>>,
    fused_ys_ics: Vec<Box<[helpers::FusedYsIcCell]>>,
    str_switch_cells: Vec<Box<[helpers::StrSwitchCell]>>,
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
#[derive(Default)]
pub struct BaselineJit;

impl BaselineJit {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if the baseline native emitter is available on this host target.
    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Compile `chunk_idx` into Tier-1 baseline machine code (`JitFn` ABI).
    pub fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let str_iter_cell_ptr = self
                .str_iter_clean
                .get_or_insert_with(|| Box::new(helpers::StrIterCleanCell::EMPTY))
                .as_mut() as *mut helpers::StrIterCleanCell;
            let mut ics = compiler::CompileIcStores {
                thunks: &mut self.thunks,
                scratch: &mut self.scratch,
                str_iter_clean_cell: str_iter_cell_ptr,
                prop_ics: &mut self.prop_ics,
                set_ics: &mut self.set_ics,
                str_const_cells: &mut self.str_const_cells,
                str_elem_ics: &mut self.str_elem_ics,
                set_str_elem_ics: &mut self.set_str_elem_ics,
                obj_lit_ics: &mut self.obj_lit_ics,
                instanceof_ics: &mut self.instanceof_ics,
                construct_ics: &mut self.construct_ics,
                call_ics: &mut self.call_ics,
                fused_ys_ics: &mut self.fused_ys_ics,
                str_switch_cells: &mut self.str_switch_cells,
                gen_reg_tokens: &mut self.gen_reg_tokens,
            };
            compiler::compile_chunk(&mut self.exec_mem, &mut ics, vm, chunk_idx)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
            JitCompileOutcome::Ineligible("unsupported_arch")
        }
    }

    /// Unregister generators compiled for chunks `>= chunks_len`. The registry is keyed by the
    /// address of the bytecode, which the allocator hands to the next chunk of the same size.
    pub fn forget_chunks_from(&mut self, chunks_len: usize) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.gen_reg_tokens
                .retain(|tok| (tok.chunk_idx as usize) < chunks_len);
            for pool in &mut self.fused_ys_ics {
                for cell in pool.iter_mut() {
                    if cell.ic_valid_epoch != u64::MAX
                        && (cell.child_chunk as usize) >= chunks_len
                    {
                        *cell = helpers::FusedYsIcCell::EMPTY;
                    }
                }
            }
            for pool in &mut self.str_switch_cells {
                for cell in pool.iter_mut() {
                    if (cell.chunk_idx as usize) >= chunks_len {
                        cell.gc_gen = u64::MAX;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let _ = chunks_len;
    }

    /// Compile synchronous generator `chunk_idx` into Tier-1 native machine code (`BaselineGenFn` ABI).
    ///
    /// Executes directly in-place on `GeneratorData.saved_regs` (zero register copy!) with an O(1)
    /// embedded `resume_pc` jump table, cleanly bailing out to the interpreter (`GEN_STATUS_BAILOUT`)
    /// only on `Op::YieldStar`, `try`/`catch`/`finally` handler ops, or backedge interrupt/GC requests.
    pub fn compile_generator_chunk(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Result<BaselineGenCode, &'static str> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let str_iter_cell_ptr = self
                .str_iter_clean
                .get_or_insert_with(|| Box::new(helpers::StrIterCleanCell::EMPTY))
                .as_mut() as *mut helpers::StrIterCleanCell;
            let mut ics = compiler::CompileIcStores {
                thunks: &mut self.thunks,
                scratch: &mut self.scratch,
                str_iter_clean_cell: str_iter_cell_ptr,
                prop_ics: &mut self.prop_ics,
                set_ics: &mut self.set_ics,
                str_const_cells: &mut self.str_const_cells,
                str_elem_ics: &mut self.str_elem_ics,
                set_str_elem_ics: &mut self.set_str_elem_ics,
                obj_lit_ics: &mut self.obj_lit_ics,
                instanceof_ics: &mut self.instanceof_ics,
                construct_ics: &mut self.construct_ics,
                call_ics: &mut self.call_ics,
                fused_ys_ics: &mut self.fused_ys_ics,
                str_switch_cells: &mut self.str_switch_cells,
                gen_reg_tokens: &mut self.gen_reg_tokens,
            };
            gen_compiler::compile_generator_chunk(&mut self.exec_mem, &mut ics, vm, chunk_idx)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
            Err("unsupported_arch")
        }
    }
}

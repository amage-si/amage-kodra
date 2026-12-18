//! `kodra-baseline` — Ultra-fast Tier-1 Deegen-style Direct x86-64 Template Baseline JIT.
//!
//! Design goals:
//! - Microsecond-scale compilation (~2–15 µs/chunk) directly to native machine code (zero IR/regalloc tax).
//! - Complete bytecode opcode coverage (try/catch, throw, instanceof, in, ...rest, spreads, classes, closures).
//! - Native direct `Call` / `CallThis` dispatch via `vm.jit_entries_ptr` & `vm.jit_entry_flags_ptr`
//!   with zero Rust `invoke_jit` round-trips for hot OO/library call graphs (`acorn`, `zod`, `marked`, `yaml`).
//! - 2-way runtime inline caches for `GetProp` (inline + overflow + prototype) and `SetProp`.
//! - Built-in execution counters & `CallSiteFeedback` recording to promote truly hot functions to Tier-2 Cranelift.

#[cfg(all(target_arch = "x86_64", unix))]
mod compiler;
#[cfg(all(target_arch = "x86_64", unix))]
mod exec_mem;
#[cfg(all(target_arch = "x86_64", unix))]
mod helpers;
#[cfg(all(target_arch = "x86_64", unix))]
mod x64;

use kodra_vm::{JitCompileOutcome, Vm};

/// Tier-1 direct native baseline JIT compiler.
///
/// Field drop order is significant: `exec_mem` is declared BEFORE runtime IC cells
/// so executable slabs are unmapped before the pinned runtime IC cells are freed.
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Default)]
pub struct BaselineJit {
    exec_mem: exec_mem::ExecMem,
    prop_ics: Vec<Box<helpers::PropIcCell>>,
    set_ics: Vec<Box<helpers::SetPropIcCell>>,
    str_const_cells: Vec<Box<helpers::StrConstCell>>,
    str_elem_ics: Vec<Box<helpers::StrElemIcCell>>,
    set_str_elem_ics: Vec<Box<helpers::SetStrElemIcCell>>,
    obj_lit_ics: Vec<Box<helpers::ObjLitIcCell>>,
    instanceof_ics: Vec<Box<kodra_vm::InstanceofIcCell>>,
    construct_ics: Vec<Box<kodra_vm::ConstructIcCell>>,
    call_fb_counts: Vec<Box<u8>>,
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
            compiler::compile_chunk(
                &mut self.exec_mem,
                &mut self.prop_ics,
                &mut self.set_ics,
                &mut self.str_const_cells,
                &mut self.str_elem_ics,
                &mut self.set_str_elem_ics,
                &mut self.obj_lit_ics,
                &mut self.instanceof_ics,
                &mut self.construct_ics,
                &mut self.call_fb_counts,
                vm,
                chunk_idx,
            )
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
            JitCompileOutcome::Ineligible("unsupported_arch")
        }
    }
}

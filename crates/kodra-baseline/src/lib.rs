//! `kodra-baseline` — Ultra-fast Tier-1 Deegen-style template / copy-and-patch baseline JIT.
//!
//! Design goals:
//! - Microsecond-scale compilation (~2–15 µs/chunk) directly to native machine code (zero IR/regalloc tax).
//! - 100% bytecode opcode coverage (zero chunks rejected for `try/catch`, `throw`, `instanceof`, `in`, `...rest`, etc.).
//! - Native direct `Call` / `CallThis` / `Construct` dispatch via `vm.jit_entries_ptr` & `vm.jit_entry_flags_ptr`
//!   with zero Rust `invoke_jit` round-trips for hot OO/library call graphs (`acorn`, `zod`, `marked`, `yaml`).
//! - Built-in execution counters & `CallSiteFeedback` recording to promote truly hot functions to Tier-2 Cranelift.

use kodra_vm::{JitCompileOutcome, Vm};

/// Tier-1 direct native baseline JIT compiler.
#[derive(Default)]
pub struct BaselineJit;

impl BaselineJit {
    pub fn new() -> Self {
        Self
    }

    /// Returns `true` if the baseline native emitter is available on this host target.
    #[inline]
    pub fn is_supported(&self) -> bool {
        false
    }

    /// Compile `chunk_idx` into Tier-1 baseline machine code (`JitFn` ABI).
    pub fn compile_chunk(&mut self, _vm: &Vm, _chunk_idx: usize) -> JitCompileOutcome {
        JitCompileOutcome::Ineligible("baseline_unimplemented")
    }
}

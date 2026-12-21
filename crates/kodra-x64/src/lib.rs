//! `kodra-x64` — Zero-dependency pure-Rust x86-64 machine code assembler and executable slab allocator.
//!
//! Shared leaf crate used by `kodra-vm` (native RegExp JIT), `kodra-baseline` (Tier-1 JIT),
//! and `kodra-apex` (Tier-2 Shape-Supercompiler & Direct x86-64 Loop Compiler).

#[cfg(all(target_arch = "x86_64", unix))]
pub mod exec_mem;
#[cfg(all(target_arch = "x86_64", unix))]
pub mod x64;

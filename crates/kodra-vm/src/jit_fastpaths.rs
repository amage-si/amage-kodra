//! Dedicated JIT C-ABI fast-path helpers (`Map`, `Set`, `String`, `Array`).
//!
//! Shared-contract module for v0.5 parallel development — owned exclusively by
//! the `jit-perf` worker so `kodra-jit` can call specialized VM fast paths
//! without conflicting on `vm.rs` or `builtins.rs`.

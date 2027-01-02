//! `kodra-apex` — First-Principles Shape-Supercompiling Direct x86-64 Optimizer (Zero Cranelift!).
//!
//! Architecture:
//! 1. **Online Shape-Driven Partial Evaluator (`specializer.rs`)**: walks hot bytecode chunks
//!    given observed argument shapes/identities (`EntryKey`), unrolling `Object.entries`/`Object.keys`
//!    loops virtually (`0` heap arrays), folding pure string/loop checks at compile time to `0`
//!    CPU instructions, inlining cross-function calls, and keeping intermediate objects purely
//!    virtual until they escape.
//! 2. **Flat Linear SSA IR (`ir.rs`)**: zero Phi nodes, zero Dominator Trees, O(N) DCE & liveness.
//! 3. **Direct x86-64 Machine Code Emitter (`codegen.rs`)**: compiles straight to our own
//!    `kodra_baseline::x64::Assembler` + `ExecMem` in `<100 µs/trace` with cold `APEX_DEOPT_BITS`
//!    side-exits that fall back seamlessly to native Tier-1 Baseline.
//! 4. **Polymorphic `ShapeDispatchTable` + Trampoline (`helpers.rs`, `lib.rs`)**: drop-in
//!    [`kodra_vm::JitBackend`] pairing Tier-1 Baseline with Apex Tier-2 (zero Cranelift!).

pub mod bb_cse;
pub mod codegen;
pub mod helpers;
pub mod ir;
pub mod loop_compiler;
pub mod micro_inline;
pub mod specializer;

use helpers::{
    apex_dispatch_1, apex_dispatch_2, apex_dispatch_n, ApexTraceFn, CompileMissOutcome,
    DispatchEntry, ShapeDispatchTable, DISPATCH_SLOTS, KEY_ARGC_N_BASE, KEY_ARRAY_SENTINEL,
    TBL_FLAG_LOOP_FALLBACK_TRIED, TBL_FLAG_PRIM_AFTER_GC, TBL_FLAG_PRIM_PROBED,
};
use ir::{
    ApexTrace, EntryKey, IrOp, PrologueGuard, APEX_DEOPT_BITS, PRIM_ID_JSON, PRIM_ID_NONE,
    PRIM_ID_SAFE_JSON,
};
use kodra_baseline::{exec_mem::ExecMem, BaselineJit, SharedBaselinePool, SharedBaselineStatsSnapshot};
use kodra_diag::JitTier;
use kodra_vm::{
    GenJitFn, JitBackend, JitBackendVmPtrs, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn,
    Value, Vm, JIT_EXCEPTION_BITS,
};
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Default hard executable-memory cap for a process-wide [`SharedJitCodePool`] (64 MiB).
pub const DEFAULT_SHARED_JIT_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Observability snapshot for a [`SharedJitCodePool`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SharedJitPoolStats {
    pub baseline: SharedBaselineStatsSnapshot,
    pub loop_pool: loop_compiler::SharedLoopStatsSnapshot,
    pub turbo: kodra_turbo::SharedTurboStatsSnapshot,
    pub mapped_exec_bytes: usize,
    pub used_exec_bytes: usize,
}

/// Process-wide, thread-safe (`Send + Sync`) JIT machine-code pool shared across pooled VMs
/// belonging to the same bundle / component.
///
/// Field drop order is significant: `shared_exec_mem` is dropped AFTER sub-pools' `Arc` references
/// only when all sub-pools AND all VMs holding an `Arc<SharedJitCodePool>` have been dropped.
pub struct SharedJitCodePool {
    #[cfg(all(target_arch = "x86_64", unix))]
    pub(crate) shared_exec_mem: Arc<Mutex<ExecMem>>,
    pub baseline: Arc<SharedBaselinePool>,
    pub loop_pool: Arc<loop_compiler::SharedLoopPool>,
    pub turbo: Arc<kodra_turbo::SharedTurboPool>,
}

impl Default for SharedJitCodePool {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedJitCodePool {
    pub fn new() -> Self {
        Self::with_max_bytes(DEFAULT_SHARED_JIT_MAX_BYTES)
    }

    pub fn with_max_bytes(max_bytes: usize) -> Self {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let shared_exec_mem = Arc::new(Mutex::new(ExecMem::with_max_bytes(max_bytes)));
            let baseline = Arc::new(SharedBaselinePool::with_exec_mem(Arc::clone(
                &shared_exec_mem,
            )));
            let loop_pool = Arc::new(loop_compiler::SharedLoopPool::with_exec_mem(Arc::clone(
                &shared_exec_mem,
            )));
            let turbo = Arc::new(kodra_turbo::SharedTurboPool::with_exec_mem(Arc::clone(
                &shared_exec_mem,
            )));
            Self {
                shared_exec_mem,
                baseline,
                loop_pool,
                turbo,
            }
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = max_bytes;
            let exec_mem = Arc::new(Mutex::new(ExecMem::with_max_bytes(0)));
            Self {
                baseline: Arc::new(SharedBaselinePool::new_stub()),
                loop_pool: Arc::new(loop_compiler::SharedLoopPool::with_exec_mem(Arc::clone(
                    &exec_mem,
                ))),
                turbo: Arc::new(kodra_turbo::SharedTurboPool::with_exec_mem(exec_mem)),
            }
        }
    }

    pub fn stats(&self) -> SharedJitPoolStats {
        #[cfg(all(target_arch = "x86_64", unix))]
        let (mapped_exec_bytes, used_exec_bytes) = {
            let mem = self.shared_exec_mem.lock().unwrap_or_else(|e| e.into_inner());
            (mem.mapped_bytes(), mem.total_bytes())
        };
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let (mapped_exec_bytes, used_exec_bytes) = (0, 0);
        SharedJitPoolStats {
            baseline: self.baseline.stats_snapshot(),
            loop_pool: self.loop_pool.stats_snapshot(),
            turbo: self.turbo.stats_snapshot(),
            mapped_exec_bytes,
            used_exec_bytes,
        }
    }

    /// Monotonic publication counter across all 3 tiers (`3` relaxed atomic loads, ~2 ns).
    /// Used by pooled VMs to skip redundant re-hydration passes in O(1) when unchanged.
    #[inline]
    pub fn generation(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.baseline
            .stats
            .compiles
            .load(Relaxed)
            .wrapping_add(self.loop_pool.compiles_count())
            .wrapping_add(self.turbo.compiles_count())
    }
}

/// Telemetry for observability & head-to-head benchmarking.
#[derive(Debug, Default, Clone)]
pub struct ApexStats {
    pub traces_compiled: usize,
    pub traces_rejected: usize,
    pub total_compile_us: u64,
    pub total_code_bytes: usize,
    pub dispatch_tables: usize,
}

/// Core Apex optimizer engine owning executable code slabs, per-chunk pinned
/// [`ShapeDispatchTable`]s, and GC-rooted constants.
///
/// Field drop order is significant: `exec_mem` is declared BEFORE `tables` so executable slabs
/// are unmapped before pinned `ShapeDispatchTable` allocations are freed.
pub struct ApexEngine {
    #[cfg(all(target_arch = "x86_64", unix))]
    exec_mem: ExecMem,
    tables: FxHashMap<u32, Box<ShapeDispatchTable>>,
    /// Direct x86-64 register-pinned loop & method compiler (dropped AFTER `exec_mem`!).
    loop_compiler: loop_compiler::LoopCompilerState,
    /// Tier-3 whole-function CFG-SSA optimizing compiler (`kodra-turbo`, zero Cranelift!).
    pub turbo: kodra_turbo::TurboEngine,
    /// Compiled `JitFn` trampolines per chunk.
    trampolines: FxHashMap<u32, (JitFn, Option<JitFn1>)>,
    /// What each compiled entry (`(chunk_idx, key_lo, key_hi)`) embeds, so `evict_above_watermarks`
    /// keeps all pre-checkpoint traces (`jsonToConvex`, etc.) hot while dropping any trace that
    /// names a value of the finished request.
    entry_deps: FxHashMap<(u32, u32, u32), TraceDeps>,
    pub stats: ApexStats,
}

/// Heap ids embedded in a trace or in a table's `prim_guards`.
#[derive(Clone, Copy, Default)]
struct TraceDeps {
    max_obj_id: Option<u32>,
    max_str_id: Option<u32>,
    /// Compiled after a GC inside a request: an id below the watermarks may name a slot the
    /// request reused, and the restore puts the checkpoint value back into it.
    after_gc: bool,
}

impl TraceDeps {
    fn record(&mut self, v: Value) {
        if let Some(o) = v.as_obj_id() {
            self.max_obj_id = self.max_obj_id.max(Some(o));
        } else if let Some(s) = v.as_str_id() {
            self.max_str_id = self.max_str_id.max(Some(s));
        }
    }

    fn survives_restore(&self, obj_wm: usize, str_wm: usize) -> bool {
        let embeds_ids = self.max_obj_id.is_some() || self.max_str_id.is_some();
        !(self.after_gc && embeds_ids)
            && self.max_obj_id.is_none_or(|o| (o as usize) < obj_wm)
            && self.max_str_id.is_none_or(|s| (s as usize) < str_wm)
    }
}

#[inline]
fn apex_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("KODRA_APEX_DEBUG").is_some())
}

impl Default for ApexEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ApexEngine {
    pub fn new() -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", unix))]
            exec_mem: ExecMem::new(),
            tables: FxHashMap::default(),
            loop_compiler: loop_compiler::LoopCompilerState::new(),
            turbo: kodra_turbo::TurboEngine::new(),
            trampolines: FxHashMap::default(),
            entry_deps: FxHashMap::default(),
            stats: ApexStats::default(),
        }
    }

    pub fn with_shared_pool(pool: &Arc<SharedJitCodePool>) -> Self {
        Self {
            #[cfg(all(target_arch = "x86_64", unix))]
            exec_mem: ExecMem::with_progressive_slabs(
                64 * 1024,
                kodra_baseline::exec_mem::MAX_EXEC_MEM_BYTES,
            ),
            tables: FxHashMap::default(),
            loop_compiler: loop_compiler::LoopCompilerState::with_shared_pool(Arc::clone(
                &pool.loop_pool,
            )),
            turbo: kodra_turbo::TurboEngine::with_shared_pool(Arc::clone(&pool.turbo)),
            trampolines: FxHashMap::default(),
            entry_deps: FxHashMap::default(),
            stats: ApexStats::default(),
        }
    }

    #[inline]
    pub fn sync_loop_ptrs_to_vm(&self, vm: &mut Vm) {
        self.loop_compiler.sync_to_vm(vm);
    }

    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Compile `chunk_idx` using Tier-3 whole-function CFG-SSA (`kodra-turbo`, zero Cranelift!).
    pub fn compile_turbo_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.compile_turbo_chunk_with_roots(vm, chunk_idx)
            .map(|(f, _)| f)
    }

    /// Compile `chunk_idx` using Tier-3 whole-function CFG-SSA, returning both the native entry
    /// and all embedded heap roots so `Vm` roots them across GC!
    pub fn compile_turbo_chunk_with_roots(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Option<(JitFn, Vec<Value>)> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.turbo
                .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
                .ok()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
            None
        }
    }

    /// Compile a general loop-heavy or OO method chunk directly to native x86-64 via our
    /// 2-pass `O(N)` register-pinned loop compiler (zero Cranelift!).
    pub fn compile_loop_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_loop_chunk_with_tier3(vm, chunk_idx, false)
    }

    /// Compile a Tier-2 loop chunk, optionally emitting a steady-state Tier-3 promotion counter.
    pub fn compile_loop_chunk_with_tier3(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        emit_tier3_check: bool,
    ) -> JitCompileOutcome {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.loop_compiler
                .compile_chunk_with_tier3_check(&mut self.exec_mem, vm, chunk_idx, emit_tier3_check)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx, emit_tier3_check);
            JitCompileOutcome::Ineligible("unsupported_arch")
        }
    }

    /// O(1) OSR compilation/lookup for `chunk_idx` at loop header `osr_pc` (zero Cranelift!).
    pub fn compile_loop_osr(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<JitOsrFn> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.loop_compiler
                .compile_chunk_osr(&mut self.exec_mem, vm, chunk_idx, osr_pc)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx, osr_pc);
            None
        }
    }

    /// Take the optional `(JitFn1, JitCmp2Fn)` fast entries emitted by the most recent
    /// `compile_loop_chunk` call.
    pub fn take_last_loop_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        self.loop_compiler.take_last_fast_entries()
    }

    /// Take the optional `JitOsrFn` emitted alongside the most recent `compile_loop_chunk` call.
    pub fn take_last_loop_compiled_osr(&mut self) -> Option<JitOsrFn> {
        self.loop_compiler.take_last_compiled_osr()
    }

    /// Take the `(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)` entry from the most recent
    /// `compile_loop_osr` call so `Vm` immediately promotes `jit_entries[chunk_idx]`.
    pub fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.loop_compiler.take_last_osr_entry()
    }

    /// Return (or create) the pinned [`ShapeDispatchTable`] pointer for `chunk_idx`.
    pub fn get_or_create_table_ptr(&mut self, chunk_idx: u32) -> *mut ShapeDispatchTable {
        let engine_ptr = self as *mut ApexEngine as *mut std::ffi::c_void;
        let entry = self.tables.entry(chunk_idx).or_insert_with(|| {
            self.stats.dispatch_tables += 1;
            let mut tbl = Box::new(ShapeDispatchTable::new(
                chunk_idx,
                engine_ptr,
                Self::compile_miss_trampoline,
            ));
            tbl.compile_loop_fallback = Some(Self::compile_loop_fallback_trampoline);
            tbl
        });
        (&mut **entry) as *mut ShapeDispatchTable
    }

    /// Specialize & compile `chunk_idx` for a concrete observed [`EntryKey`] into native x86-64.
    pub fn compile_for_key(
        &mut self,
        vm: &mut Vm,
        chunk_idx: u32,
        key: EntryKey,
        this_bits: u64,
        args: &[u64],
    ) -> Option<ApexTraceFn> {
        match self.compile_for_key_detailed(vm, chunk_idx, key, this_bits, args) {
            CompileMissOutcome::Compiled(f) => Some(f),
            CompileMissOutcome::TransientReject | CompileMissOutcome::PermanentReject => None,
        }
    }

    /// Detailed variant returning [`CompileMissOutcome`] so [`apex_dispatch_n`] can blacklist
    /// deterministic chunk-wide rejections on the very first miss.
    pub fn compile_for_key_detailed(
        &mut self,
        vm: &mut Vm,
        chunk_idx: u32,
        key: EntryKey,
        this_bits: u64,
        args: &[u64],
    ) -> CompileMissOutcome {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx, key, this_bits, args);
            return CompileMissOutcome::PermanentReject;
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let t0 = Instant::now();
            // Reuse cached `probe_prim_identity_with_guards` result stored on the chunk's table
            // when valid so we never re-probe on every specialization attempt!
            let cached_prim: Option<(u8, Vec<PrologueGuard>)> = self
                .tables
                .get(&chunk_idx)
                .filter(|t| {
                    (t.flags & TBL_FLAG_PRIM_PROBED) != 0
                        && (t.is_prim_identity != PRIM_ID_SAFE_JSON || t.prim_guards_hold(vm))
                })
                .map(|t| (t.is_prim_identity, t.prim_guards.clone()));

            let mut trace: ApexTrace = match specializer::specialize_chunk_with_prim(
                vm,
                chunk_idx,
                key,
                this_bits,
                args,
                cached_prim
                    .as_ref()
                    .map(|(mode, gs)| (*mode, gs.as_slice())),
            ) {
                Ok(t) => t,
                Err(why) => {
                    if apex_debug() {
                        eprintln!(
                            "[APEX] specialize_chunk({chunk_idx}, {key:?}) rejected: {why}"
                        );
                    }
                    self.stats.traces_rejected += 1;
                    return if specializer::is_permanent_rejection(why) {
                        CompileMissOutcome::PermanentReject
                    } else {
                        CompileMissOutcome::TransientReject
                    };
                }
            };
            trace.run_dce();
            trace.observed_args_mask = trace.compute_observed_args_mask();
            // Enforce table-wide dead error-arg elimination soundness: no arg erased to `""` on
            // recursive self-calls may ever be observed by any compiled trace of this chunk!
            if let Some(tbl) = self.tables.get(&chunk_idx) {
                let combined_erased = tbl.erased_str_args_mask | trace.erased_str_args_mask;
                let combined_observed = tbl.observed_args_mask | trace.observed_args_mask;
                if (combined_erased & combined_observed) != 0 {
                    self.stats.traces_rejected += 1;
                    return CompileMissOutcome::PermanentReject;
                }
            } else if (trace.erased_str_args_mask & trace.observed_args_mask) != 0 {
                self.stats.traces_rejected += 1;
                return CompileMissOutcome::PermanentReject;
            }
            // Compute ONLY the actually live heap constants remaining AFTER DCE (ignoring dead
            // compile-time `Object.entries` key strings that vanished during specialization!).
            let after_gc = vm.gc_ran_since_checkpoint();
            let mut deps = TraceDeps {
                after_gc,
                ..TraceDeps::default()
            };
            for root in collect_live_consts(&trace) {
                deps.record(root);
                vm.push_jit_trace_root(root);
            }
            let prim_mode = trace.prim_identity_mode;
            let obs_mask = trace.observed_args_mask;
            let erased_mask = trace.erased_str_args_mask;
            let self_ptr = self as *mut ApexEngine;
            let compiled = {
                // SAFETY: `resolve_table` only inserts into `self.tables` (pinned `Box`es), never
                // touching `self.exec_mem`.
                let engine_ref = unsafe { &mut *self_ptr };
                let exec_mem = &mut engine_ref.exec_mem;
                let tables = &mut engine_ref.tables;
                let stats = &mut engine_ref.stats;
                let engine_void = self_ptr as *mut std::ffi::c_void;
                let mut resolve_table = |target_chunk: u32| -> *mut ShapeDispatchTable {
                    let entry = tables.entry(target_chunk).or_insert_with(|| {
                        stats.dispatch_tables += 1;
                        let mut tbl = Box::new(ShapeDispatchTable::new(
                            target_chunk,
                            engine_void,
                            Self::compile_miss_trampoline,
                        ));
                        tbl.compile_loop_fallback = Some(Self::compile_loop_fallback_trampoline);
                        tbl
                    });
                    (&mut **entry) as *mut ShapeDispatchTable
                };
                codegen::compile_trace(exec_mem, vm, &trace, &mut resolve_table)
            };
            let elapsed_us = t0.elapsed().as_micros() as u64;
            match compiled {
                Ok((func, code_bytes)) => {
                    if apex_debug() {
                        eprintln!(
                            "[APEX] COMPILED chunk={chunk_idx} key={key:?} ops={} guards={} code={}B time={}us prim_mode={} obs={:#x} erased={:#x}",
                            trace.ops.len(),
                            trace.guards.len(),
                            code_bytes,
                            elapsed_us,
                            prim_mode,
                            obs_mask,
                            erased_mask,
                        );
                        eprintln!("  guards={:?}", trace.guards);
                        eprintln!("  ops={:?}", &trace.ops[..trace.ops.len().min(12)]);
                    }
                    self.stats.traces_compiled += 1;
                    self.stats.total_compile_us += elapsed_us;
                    self.stats.total_code_bytes += code_bytes;
                    let (klo, khi) = entry_key_to_pair(key);
                    self.entry_deps.insert((chunk_idx, klo, khi), deps);
                    let safe_guards = if prim_mode == PRIM_ID_SAFE_JSON
                        && cached_prim.as_ref().is_none_or(|(m, _)| *m != PRIM_ID_SAFE_JSON)
                    {
                        Some(specializer::probe_prim_identity_with_guards(vm, chunk_idx).1)
                    } else {
                        None
                    };
                    if let Some(tbl) = self.tables.get_mut(&chunk_idx) {
                        tbl.observed_args_mask |= obs_mask;
                        tbl.erased_str_args_mask |= erased_mask;
                        tbl.flags |= TBL_FLAG_PRIM_PROBED;
                        if prim_mode == PRIM_ID_JSON {
                            tbl.is_prim_identity = PRIM_ID_JSON;
                            tbl.prim_guards.clear();
                        } else if prim_mode == PRIM_ID_SAFE_JSON
                            && tbl.is_prim_identity == PRIM_ID_NONE
                        {
                            tbl.is_prim_identity = PRIM_ID_SAFE_JSON;
                            if let Some(gs) = safe_guards {
                                tbl.prim_guards = gs;
                                if after_gc {
                                    tbl.flags |= TBL_FLAG_PRIM_AFTER_GC;
                                }
                            }
                        }
                    }
                    CompileMissOutcome::Compiled(func)
                }
                Err(_) => {
                    self.stats.traces_rejected += 1;
                    CompileMissOutcome::PermanentReject
                }
            }
        }
    }

    fn compile_miss_trampoline(
        engine_ptr: *mut std::ffi::c_void,
        vm: &mut Vm,
        chunk_idx: u32,
        key: EntryKey,
        this_bits: u64,
        args: &[u64],
    ) -> CompileMissOutcome {
        let engine = unsafe { &mut *(engine_ptr as *mut ApexEngine) };
        engine.compile_for_key_detailed(vm, chunk_idx, key, this_bits, args)
    }

    fn compile_loop_fallback_trampoline(
        engine_ptr: *mut std::ffi::c_void,
        vm: &Vm,
        chunk_idx: u32,
    ) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        let engine = unsafe { &mut *(engine_ptr as *mut ApexEngine) };
        let tier3_cand = should_upgrade_to_turbo_steady(vm, chunk_idx as usize);
        match engine.compile_loop_chunk_with_tier3(vm, chunk_idx as usize, tier3_cand) {
            JitCompileOutcome::Compiled { func, .. } => {
                let (f1, c2) = engine.take_last_loop_fast_entries();
                // Suppress the 1-arg `JitFn1` bypass while awaiting steady-state Tier-3 promotion
                // so 1-arg upgrade candidates decrement `jit_tier_counters` and actually promote!
                Some((func, if tier3_cand { None } else { f1 }, c2))
            }
            _ => {
                let _ = engine.take_last_loop_fast_entries();
                None
            }
        }
    }

    /// Build (or fetch) the native `JitFn` + `JitFn1` entry trampoline for `chunk_idx`,
    /// backed by `fallback_jit` (Tier-1 Baseline) on any cold side-exit.
    pub fn build_chunk_trampoline(
        &mut self,
        vm: &Vm,
        chunk_idx: u32,
        fallback_jit: Option<JitFn>,
    ) -> Option<(JitFn, Option<JitFn1>)> {
        if !self.trampolines.contains_key(&chunk_idx)
            && !specializer::is_chunk_apex_candidate(vm, chunk_idx)
        {
            return None;
        }
        self.build_chunk_trampoline_unchecked(vm, chunk_idx, fallback_jit)
    }

    fn build_chunk_trampoline_unchecked(
        &mut self,
        vm: &Vm,
        chunk_idx: u32,
        fallback_jit: Option<JitFn>,
    ) -> Option<(JitFn, Option<JitFn1>)> {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx, fallback_jit);
            return None;
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            if let Some(&cached) = self.trampolines.get(&chunk_idx) {
                if let Some(tbl) = self.tables.get_mut(&chunk_idx) {
                    if fallback_jit.is_some() {
                        tbl.fallback_jit = fallback_jit;
                    }
                }
                return Some(cached);
            }
            let uses_this = specializer::chunk_uses_this(vm, chunk_idx);
            let (prim_mode, prim_guards) = if uses_this {
                (PRIM_ID_NONE, Vec::new())
            } else {
                specializer::probe_prim_identity_with_guards(vm, chunk_idx)
            };
            let tbl_ptr = self.get_or_create_table_ptr(chunk_idx);
            unsafe {
                (*tbl_ptr).fallback_jit = fallback_jit;
                (*tbl_ptr).uses_this = uses_this as u8;
                (*tbl_ptr).is_prim_identity = prim_mode;
                (*tbl_ptr).prim_guards = prim_guards.clone();
                (*tbl_ptr).flags |= TBL_FLAG_PRIM_PROBED;
                if vm.gc_ran_since_checkpoint() {
                    (*tbl_ptr).flags |= TBL_FLAG_PRIM_AFTER_GC;
                }
            }
            let param_count = vm
                .program
                .chunks
                .get(chunk_idx as usize)
                .map(|c| c.param_count as u8)
                .unwrap_or(0);
            let (jit_fn, jit_fn1) = codegen::emit_dispatch_trampoline_v2(
                &mut self.exec_mem,
                tbl_ptr,
                param_count,
                prim_mode,
                uses_this,
                &prim_guards,
            )
            .ok()?;
            self.trampolines.insert(chunk_idx, (jit_fn, jit_fn1));
            Some((jit_fn, jit_fn1))
        }
    }

    /// Direct Rust invocation helper (useful for tests & direct benchmarking).
    pub fn call_chunk_1(&mut self, vm: &mut Vm, chunk_idx: u32, arg0: Value) -> Option<Value> {
        let tbl_ptr = self.get_or_create_table_ptr(chunk_idx);
        let r = unsafe { apex_dispatch_1(vm as *mut Vm, tbl_ptr, arg0.bits()) };
        if r == APEX_DEOPT_BITS || r == JIT_EXCEPTION_BITS {
            None
        } else {
            Some(Value::from_bits(r))
        }
    }

    /// Direct Rust 2-arg invocation helper.
    pub fn call_chunk_2(
        &mut self,
        vm: &mut Vm,
        chunk_idx: u32,
        arg0: Value,
        arg1: Value,
    ) -> Option<Value> {
        let tbl_ptr = self.get_or_create_table_ptr(chunk_idx);
        let r = unsafe { apex_dispatch_2(vm as *mut Vm, tbl_ptr, arg0.bits(), arg1.bits()) };
        if r == APEX_DEOPT_BITS || r == JIT_EXCEPTION_BITS {
            None
        } else {
            Some(Value::from_bits(r))
        }
    }

    pub fn table_entry_count(&self, chunk_idx: u32) -> usize {
        self.tables
            .get(&chunk_idx)
            .map(|t| {
                let n = (t.len as usize).min(DISPATCH_SLOTS);
                t.entries[..n].iter().filter(|e| e.func.is_some()).count()
            })
            .unwrap_or(0)
    }

    pub fn table_spec_attempts(&self, chunk_idx: u32) -> u32 {
        self.tables
            .get(&chunk_idx)
            .map(|t| t.spec_attempts)
            .unwrap_or(0)
    }

    pub fn table_is_blacklisted(&self, chunk_idx: u32) -> bool {
        self.tables
            .get(&chunk_idx)
            .is_some_and(|t| t.blacklisted != 0)
    }

    /// Evict ONLY compiled dispatch entries that embed heap object IDs `>= obj_wm` or string IDs
    /// `>= str_wm` after [`Vm::restore_request_checkpoint`], keeping all pre-checkpoint traces
    /// (such as `jsonToConvex` / `convexToJson`) 100% hot across requests!
    pub fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) {
        let prefix_intact = !(obj_wm == 0 && str_wm == 0);
        let uv_wm = if prefix_intact { usize::MAX } else { 0 };
        let _ = self.evict_above_watermarks_ex(obj_wm, str_wm, uv_wm, prefix_intact);
    }

    /// Extended watermark eviction passing upvalue watermark `uv_wm` and `prefix_intact`, returning
    /// all evicted Tier-3 Turbo chunk indices so `Vm` clears stale `jit_entries[cidx]`.
    pub fn evict_above_watermarks_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) -> Vec<usize> {
        let eff_obj_wm = if prefix_intact { obj_wm } else { 0 };
        let eff_str_wm = if prefix_intact { str_wm } else { 0 };
        let entry_deps = &mut self.entry_deps;
        for (&chunk_idx, tbl) in self.tables.iter_mut() {
            Self::retain_entries(tbl, |e| {
                let key = (chunk_idx, e.key_lo, e.key_hi);
                let live = entry_deps
                    .get(&key)
                    .is_none_or(|d| d.survives_restore(eff_obj_wm, eff_str_wm));
                if !live {
                    entry_deps.remove(&key);
                }
                live
            });
            let mut prim_deps = TraceDeps {
                after_gc: (tbl.flags & TBL_FLAG_PRIM_AFTER_GC) != 0,
                ..TraceDeps::default()
            };
            for g in &tbl.prim_guards {
                for_each_guard_const(g, &mut |v| prim_deps.record(v));
            }
            if !prim_deps.survives_restore(eff_obj_wm, eff_str_wm) {
                tbl.forget_prim_identity();
            }
        }
        let mut evicted = self
            .loop_compiler
            .evict_above_watermarks_ex(eff_obj_wm, eff_str_wm, prefix_intact);
        evicted.extend(
            self.turbo
                .evict_above_watermarks_ex(obj_wm, str_wm, uv_wm, prefix_intact),
        );
        evicted
    }

    /// Drop every trace and stale Tier-3 chunk whose `GuardProtoEpoch` no longer matches `epoch`,
    /// returning evicted Turbo chunk indices so `Vm` clears `jit_entries[cidx]`.
    pub fn evict_stale_epoch(&mut self, epoch: u64) -> Vec<usize> {
        const MAX_EPOCH_EVICTIONS: u16 = 4;
        self.entry_deps.clear();
        for tbl in self.tables.values_mut() {
            if tbl.has_compiled_entries() {
                tbl.epoch_evictions += 1;
                let give_up = tbl.epoch_evictions >= MAX_EPOCH_EVICTIONS;
                tbl.blacklisted |= give_up as u8;
                Self::retain_entries(tbl, |e| e.func.is_none() && !give_up);
            }
            let stale =
                |g: &PrologueGuard| matches!(*g, PrologueGuard::ProtoEpoch(e) if e != epoch);
            if tbl.prim_guards.iter().any(stale) {
                tbl.forget_prim_identity();
            }
        }
        self.turbo.evict_stale_epoch(epoch)
    }

    /// Forget everything keyed by a chunk index `>= chunks_len`: the next request compiles other
    /// source code under those indices.
    pub fn forget_chunks_from(&mut self, chunks_len: usize) {
        let live = |chunk_idx: u32| (chunk_idx as usize) < chunks_len;
        self.trampolines.retain(|&c, _| live(c));
        self.entry_deps.retain(|&(c, _, _), _| live(c));
        for (&chunk_idx, tbl) in self.tables.iter_mut() {
            if !live(chunk_idx) {
                // Reset in place: machine code embeds the address of the table.
                let mut fresh = ShapeDispatchTable::new(
                    chunk_idx,
                    tbl.engine_ptr,
                    Self::compile_miss_trampoline,
                );
                fresh.compile_loop_fallback = tbl.compile_loop_fallback;
                **tbl = fresh;
            }
        }
        self.loop_compiler.forget_chunks_from(chunks_len);
        self.turbo.forget_chunks_from(chunks_len);
    }

    fn retain_entries(tbl: &mut ShapeDispatchTable, mut keep: impl FnMut(&DispatchEntry) -> bool) {
        let n = (tbl.len as usize).min(DISPATCH_SLOTS);
        let mut kept = 0usize;
        for i in 0..n {
            let e = tbl.entries[i];
            if keep(&e) {
                tbl.entries[kept] = e;
                kept += 1;
            }
        }
        tbl.entries[kept..n].fill(DispatchEntry::EMPTY);
        tbl.len = kept as u32;
    }
}

#[inline]
fn entry_key_to_pair(key: EntryKey) -> (u32, u32) {
    match key {
        EntryKey::Arg0PlainShape(s) => (s, u32::MAX),
        EntryKey::Arg0Array => (KEY_ARRAY_SENTINEL, u32::MAX),
        EntryKey::Arg0ExactObjArg1PlainShape {
            arg0_oid,
            arg1_shape,
        } => (arg1_shape, arg0_oid),
        EntryKey::Arg0PlainShapeArg1PlainShape {
            arg0_shape,
            arg1_shape,
        } => (arg1_shape, arg0_shape),
        EntryKey::Arg0PlainShapeN { shape, argc } => (shape, KEY_ARGC_N_BASE - (argc as u32)),
        EntryKey::Arg0ArrayN { argc } => (KEY_ARRAY_SENTINEL, KEY_ARGC_N_BASE - (argc as u32)),
        EntryKey::ThisExactObjArg0PlainShape {
            this_oid,
            arg0_shape,
            argc,
        } => (arg0_shape, this_oid | ((argc as u32) << 28)),
    }
}

fn for_each_guard_const(g: &PrologueGuard, f: &mut impl FnMut(Value)) {
    match *g {
        PrologueGuard::GlobalEq { expected_bits, .. }
        | PrologueGuard::UpvalueEq { expected_bits, .. }
        | PrologueGuard::ThisExactBits(expected_bits)
        | PrologueGuard::ArgExactBits { expected_bits, .. } => f(Value::from_bits(expected_bits)),
        PrologueGuard::ObjSlotEq {
            obj_oid,
            expected_bits,
            ..
        } => {
            f(Value::from_obj_id(obj_oid));
            f(Value::from_bits(expected_bits));
        }
        PrologueGuard::ProtoEpoch(_)
        | PrologueGuard::ArgPlainShape { .. }
        | PrologueGuard::ArgDenseArray { .. } => {}
    }
}

/// Heap values embedded in the guards and live ops of `trace`.
fn collect_live_consts(trace: &ApexTrace) -> Vec<Value> {
    let mut roots: Vec<Value> = Vec::new();
    let mut record = |v: Value| {
        if v.bits() >= kodra_vm::value::TAG_STR && !roots.contains(&v) {
            roots.push(v);
        }
    };
    for g in &trace.guards {
        for_each_guard_const(g, &mut record);
    }
    for op in &trace.ops {
        match *op {
            IrOp::Const(bits)
            | IrOp::GuardEqBits {
                expected_bits: bits,
                ..
            } => record(Value::from_bits(bits)),
            IrOp::GuardRegExpTest { re_oid, .. } => record(Value::from_obj_id(re_oid)),
            _ => {}
        }
    }
    roots
}

/// Complete Zero-Cranelift JIT Backend pairing `BaselineJit` (Tier-1) + `ApexEngine` (Tier-2).
///
/// Drop-in replacement for `LazyCraneliftJit` via `vm.set_jit_backend(Box::new(ApexBackend::new()))`,
/// OR usable as a hybrid tier where Apex handles shape-driven object/schema/array transforms first!
pub struct ApexBackend {
    baseline: BaselineJit,
    pub apex: Box<ApexEngine>,
    shared_pool: Option<Arc<SharedJitCodePool>>,
    last_hydrated_gen: usize,
    last_hydrated_fp: Option<kodra_vm::BundleSnapshotFp>,
    last_fn1: Option<JitFn1>,
    last_cmp2: Option<JitCmp2Fn>,
    last_compiled_osr: Option<JitOsrFn>,
    last_osr_turbo: Option<JitFn>,
    last_was_turbo: bool,
    last_jit_roots: Vec<Value>,
    evicted_jit_chunks: Vec<usize>,
}

impl Default for ApexBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ApexBackend {
    pub fn new() -> Self {
        Self {
            baseline: BaselineJit::new(),
            apex: Box::new(ApexEngine::new()),
            shared_pool: None,
            last_hydrated_gen: 0,
            last_hydrated_fp: None,
            last_fn1: None,
            last_cmp2: None,
            last_compiled_osr: None,
            last_osr_turbo: None,
            last_was_turbo: false,
            last_jit_roots: Vec::new(),
            evicted_jit_chunks: Vec::new(),
        }
    }

    /// Construct an `ApexBackend` sharing compiled machine code via a process-wide
    /// [`SharedJitCodePool`] while keeping all inline caches and heap roots strictly VM-local.
    pub fn with_shared_pool(pool: Arc<SharedJitCodePool>) -> Self {
        let apex = Box::new(ApexEngine::with_shared_pool(&pool));
        Self {
            baseline: BaselineJit::with_shared_pool(Arc::clone(&pool.baseline)),
            apex,
            shared_pool: Some(pool),
            last_hydrated_gen: 0,
            last_hydrated_fp: None,
            last_fn1: None,
            last_cmp2: None,
            last_compiled_osr: None,
            last_osr_turbo: None,
            last_was_turbo: false,
            last_jit_roots: Vec::new(),
            evicted_jit_chunks: Vec::new(),
        }
    }

    #[inline]
    pub fn shared_pool(&self) -> Option<&Arc<SharedJitCodePool>> {
        self.shared_pool.as_ref()
    }
}

impl JitBackend for ApexBackend {
    fn supports_baseline(&self) -> bool {
        self.baseline.is_supported()
    }

    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_detailed(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_fn1 = None;
        self.last_cmp2 = None;
        self.last_compiled_osr = None;
        self.last_jit_roots.clear();
        self.baseline.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_chunk_baseline(vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_compiled_osr = None;
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        let baseline_fallback = vm.jit_entries.get(chunk_idx).copied().flatten();
        if turbo_mode() == TurboMode::All && should_use_turbo(vm, chunk_idx) {
            if let Some((func, roots)) = self.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                self.last_fn1 = None;
                self.last_cmp2 = None;
                self.last_compiled_osr = None;
                self.last_was_turbo = true;
                self.last_jit_roots = roots;
                return JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::BoxedOpt,
                };
            }
        }
        if specializer::is_chunk_apex_candidate(vm, chunk_idx as u32) {
            // Single static scan & zero double-compilation: install the lightweight Apex
            // trampoline backed by Tier-1 Baseline on rare cold exits, and compile Tier-2
            // `loop_compiler` LAZILY only if the chunk ever blacklists at runtime!
            if let Some((func, fn1)) = self.apex.build_chunk_trampoline_unchecked(
                vm,
                chunk_idx as u32,
                baseline_fallback,
            ) {
                self.last_fn1 = fn1;
                self.last_cmp2 = None;
                return JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::SpecLoop,
                };
            }
        }
        if should_use_turbo(vm, chunk_idx) {
            if let Some((func, roots)) = self.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
                self.last_fn1 = None;
                self.last_cmp2 = None;
                self.last_compiled_osr = None;
                self.last_was_turbo = true;
                self.last_jit_roots = roots;
                return JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::BoxedOpt,
                };
            }
        }
        let tier3_cand = should_upgrade_to_turbo_steady(vm, chunk_idx);
        let out = self
            .apex
            .compile_loop_chunk_with_tier3(vm, chunk_idx, tier3_cand);
        let (f1, c2) = self.apex.take_last_loop_fast_entries();
        self.last_fn1 = if tier3_cand { None } else { f1 };
        self.last_cmp2 = c2;
        self.last_compiled_osr = self.apex.take_last_loop_compiled_osr();
        out
    }

    fn compile_chunk_turbo(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_fn1 = None;
        self.last_cmp2 = None;
        self.last_compiled_osr = None;
        self.last_jit_roots.clear();
        if !should_upgrade_to_turbo_steady(vm, chunk_idx) && !should_use_turbo(vm, chunk_idx) {
            return JitCompileOutcome::Ineligible("turbo_policy");
        }
        match self.apex.compile_turbo_chunk_with_roots(vm, chunk_idx) {
            Some((func, roots)) => {
                self.last_was_turbo = true;
                self.last_jit_roots = roots;
                JitCompileOutcome::Compiled {
                    func,
                    tier: JitTier::BoxedOpt,
                }
            }
            None => JitCompileOutcome::Ineligible("turbo_rejected"),
        }
    }

    fn is_turbo_upgrade_candidate(&self, vm: &Vm, chunk_idx: usize) -> bool {
        should_upgrade_to_turbo_steady(vm, chunk_idx)
    }

    fn take_last_compiled_is_turbo(&mut self) -> bool {
        std::mem::replace(&mut self.last_was_turbo, false)
    }

    fn take_last_jit_roots(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.last_jit_roots)
    }

    fn take_evicted_jit_chunks(&mut self) -> Vec<usize> {
        self.apex.loop_compiler.reclaim_retired_slabs();
        self.apex.turbo.reclaim_evicted_arenas();
        std::mem::take(&mut self.evicted_jit_chunks)
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        (self.last_fn1.take(), self.last_cmp2.take())
    }

    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        self.last_compiled_osr.take()
    }

    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, osr_pc: usize) -> Option<JitOsrFn> {
        self.last_osr_turbo = None;
        self.last_was_turbo = false;
        self.last_jit_roots.clear();
        let osr = self.apex.compile_loop_osr(vm, chunk_idx, osr_pc);
        if osr.is_some() && should_use_turbo(vm, chunk_idx) {
            // Finish the current mid-loop OSR via `loop_compiler`, while installing Tier-3
            // `kodra-turbo` as the full-function entry for Call #2+!
            if let Some((turbo_fn, roots)) = self.apex.compile_turbo_chunk_with_roots(vm, chunk_idx)
            {
                self.last_osr_turbo = Some(turbo_fn);
                self.last_was_turbo = true;
                self.last_jit_roots = roots;
            }
        }
        osr
    }

    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        let loop_entry = self.apex.take_last_osr_entry();
        if let Some(turbo_fn) = self.last_osr_turbo.take() {
            return Some((turbo_fn, None, None));
        }
        loop_entry
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.baseline
            .compile_generator_chunk(vm, chunk_idx)
            .ok()
            .map(|c| (c.func, c.num_regs))
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        let prefix_intact = !(obj_wm == 0 && str_wm == 0);
        let uv_wm = if prefix_intact { usize::MAX } else { 0 };
        self.on_request_checkpoint_restore_ex(obj_wm, str_wm, uv_wm, prefix_intact);
    }

    fn on_request_checkpoint_restore_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) {
        self.baseline.reclaim_retired_slabs();
        self.apex.loop_compiler.reclaim_retired_slabs();
        let evicted = self
            .apex
            .evict_above_watermarks_ex(obj_wm, str_wm, uv_wm, prefix_intact);
        self.evicted_jit_chunks.extend(evicted);
    }

    fn on_chunks_truncated(&mut self, chunks_len: usize) {
        self.apex.forget_chunks_from(chunks_len);
        self.baseline.forget_chunks_from(chunks_len);
        self.evicted_jit_chunks.retain(|&c| c < chunks_len);
    }

    fn on_proto_epoch_bumped(&mut self, epoch: u64) {
        let evicted = self.apex.evict_stale_epoch(epoch);
        self.evicted_jit_chunks.extend(evicted);
    }

    fn fast_tier2_promotion(&self) -> bool {
        true
    }

    fn vm_ic_ptrs(&self) -> JitBackendVmPtrs {
        let (set_prop_stub_ptr, str_elem_stub_ptr, set_str_elem_stub_ptr) =
            self.apex.loop_compiler.stub_ptrs();
        JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.baseline.ic_bases_ptr(),
            loop_ic_bases_ptr: self.apex.loop_compiler.ic_bases_ptr(),
            turbo_ic_bases_ptr: self.apex.turbo.ic_bases_ptr(),
            set_prop_stub_ptr,
            str_elem_stub_ptr,
            set_str_elem_stub_ptr,
        }
    }

    fn hydrate_shared_entries(&mut self, vm: &mut Vm) -> usize {
        let Some(pool) = self.shared_pool.as_ref() else {
            return 0;
        };
        let cur_gen = pool.generation();
        let cur_fp = vm.last_ckpt_fp();
        if cur_gen == 0 || (cur_gen == self.last_hydrated_gen && cur_fp == self.last_hydrated_fp) {
            return 0;
        }
        // Hydrate highest tier first: Tier-3 Turbo > Tier-2 Loop > Tier-1 Baseline.
        let n_turbo = self.apex.turbo.hydrate_from_shared_pool(vm);
        let n_loop = self.apex.loop_compiler.hydrate_from_shared_pool(vm);
        let n_base = self.baseline.hydrate_from_shared_pool(vm);
        // Record generation only when Loop/Turbo were eligible to hydrate (clean checkpoint state);
        // if a transient mid-request GC skipped Loop/Turbo, allow a future clean pass to catch up!
        if !vm.gc_ran_since_checkpoint() && vm.is_proto_clean_for_checkpoint() {
            self.last_hydrated_gen = cur_gen;
            self.last_hydrated_fp = cur_fp;
        }
        n_turbo + n_loop + n_base
    }
}

/// Helper C-ABI entry invoked by the `JitFn` dispatch trampoline when the inline fast lookup misses.
/// Calls [`apex_dispatch_1`] / [`apex_dispatch_2`] and falls back seamlessly to `table.fallback_jit`
/// on `APEX_DEOPT_BITS`.
pub unsafe extern "C" fn apex_trampoline_slow(
    vm: *mut Vm,
    table_ptr: *mut ShapeDispatchTable,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    let vm_ref = unsafe { &*vm };
    let res = if vm_ref.jit_depth >= 64 {
        APEX_DEOPT_BITS
    } else if (1..=4).contains(&argc) && !args_ptr.is_null() {
        unsafe { apex_dispatch_n(vm, table_ptr, this_bits, args_ptr, argc) }
    } else {
        let table = unsafe { &mut *table_ptr };
        if table.len == 0 && table.blacklisted == 0 {
            table.non_key_misses = table.non_key_misses.saturating_add(1);
            if table.non_key_misses >= 4 {
                table.blacklisted = 1;
            }
        }
        APEX_DEOPT_BITS
    };
    if res != APEX_DEOPT_BITS {
        return res;
    }
    if apex_debug() {
        static CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let c = CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if c < 10 {
            let table = unsafe { &*table_ptr };
            eprintln!("[APEX] trampoline_slow DEOPT #{c} chunk={} argc={argc} len={} blacklisted={}", table.chunk_idx, table.len, table.blacklisted);
        }
    }
    let table = unsafe { &mut *table_ptr };
    // Lazily promote fallback to Tier-2 `loop_compiler` once on blacklist OR when a mixed chunk
    // inserts its first negative-cached shape entry (so cold shapes tail-call Tier-2 directly!),
    // and self-heal `vm.jit_entries[chunk_idx]` when `blacklisted != 0 && len == 0`.
    let has_neg_entry = table.len > 0
        && table.entries[..(table.len as usize).min(DISPATCH_SLOTS)]
            .iter()
            .any(|e| e.func.is_none());
    if table.blacklisted != 0 || has_neg_entry {
        let vm_mut = unsafe { &mut *vm };
        let cidx = table.chunk_idx as usize;
        let mut loop_fast: Option<(Option<JitFn1>, Option<JitCmp2Fn>)> = None;
        if (table.flags & TBL_FLAG_LOOP_FALLBACK_TRIED) == 0 {
            table.flags |= TBL_FLAG_LOOP_FALLBACK_TRIED;
            if let Some(loop_cb) = table.compile_loop_fallback {
                if !table.engine_ptr.is_null() {
                    if let Some((loop_fn, f1, c2)) = loop_cb(table.engine_ptr, vm_mut, table.chunk_idx) {
                        let engine = unsafe { &*(table.engine_ptr as *const ApexEngine) };
                        engine.sync_loop_ptrs_to_vm(vm_mut);
                        table.fallback_jit = Some(loop_fn);
                        loop_fast = Some((f1, c2));
                    }
                }
            }
        }
        if table.blacklisted != 0 && table.len == 0 {
            if let Some(fb) = table.fallback_jit {
                if loop_fast.is_some() {
                    // Chunk permanently blacklisted with 0 specialized traces and promoted to
                    // `loop_compiler`: reclassify telemetry from `spec_loop_chunks` -> `boxed_opt_chunks`.
                    vm_mut.jit_stats.spec_loop_chunks =
                        vm_mut.jit_stats.spec_loop_chunks.saturating_sub(1);
                    vm_mut.jit_stats.boxed_opt_chunks += 1;
                }
                if cidx < vm_mut.jit_entries.len() {
                    vm_mut.jit_entries[cidx] = Some(fb);
                }
                if should_upgrade_to_turbo_steady(vm_mut, cidx)
                    && cidx < vm_mut.jit_tier_counters.len()
                {
                    vm_mut.jit_tier_counters[cidx] = 4_000;
                }
                if let Some((f1, c2)) = loop_fast {
                    vm_mut.set_jit_fn1_entry(cidx, f1);
                    vm_mut.set_jit_cmp2_entry(cidx, c2);
                } else {
                    vm_mut.set_jit_fn1_entry(cidx, None);
                }
                return fb(vm, this_bits, args_ptr, argc);
            }
        }
    }
    if let Some(fb) = table.fallback_jit {
        return fb(vm, this_bits, args_ptr, argc);
    }
    APEX_DEOPT_BITS
}

#[allow(dead_code)]
const _KEY_CHECK: u32 = KEY_ARRAY_SENTINEL;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TurboMode {
    Off,
    Auto,
    All,
}

#[inline]
fn turbo_mode() -> TurboMode {
    static MODE: std::sync::OnceLock<TurboMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("KODRA_TURBO").as_deref() {
        Ok("0") | Ok("off") | Ok("false") => TurboMode::Off,
        Ok("all") | Ok("force") => TurboMode::All,
        _ => TurboMode::Auto,
    })
}

/// Returns `true` if `ch` uses RegExp / string-splitting methods (`exec`, `match`, `replace`,
/// `split`) where Tier-2 `loop_compiler`'s zero-alloc `VirtualMatch` shines.
/// Chunks that only call `.test()` on a `Constant::RegExp` stay eligible for Tier-3!
fn uses_regexp_or_virtual_match(vm: &Vm, ch: &kodra_bytecode::Chunk) -> bool {
    ch.prop_ics.iter().any(|ic| {
        matches!(
            vm.interner.resolve(ic.atom),
            "exec" | "match" | "matchAll" | "replace" | "replaceAll" | "split"
        )
    })
}

/// Immediate Tier-3 selection (at Tier-1 -> Tier-2 promotion):
/// - `off`: never
/// - `all`: every chunk (subject to `KODRA_TURBO_MAX_CHUNK` & deopt retirement)
/// - `auto`: polymorphic loop chunks (`ic.state == 4 && pic_len in 2..=4 && has_loop`, e.g.
///   `06_shapes_polymorphic`) where `ShapeSwitch` + whole-function CFG-SSA wins decisively even
///   on 2 ms runs, adding `0.00 ms` compile tax to short-burst `R1..R6`!
fn should_use_turbo(vm: &Vm, chunk_idx: usize) -> bool {
    let mode = turbo_mode();
    if mode == TurboMode::Off {
        return false;
    }
    // Never re-compile a chunk that already retired due to repeated speculative deopts!
    if vm.jit_deopt_counts.get(chunk_idx).copied().unwrap_or(0) >= 2 {
        return false;
    }
    if mode == TurboMode::All {
        static MAX_CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if let Some(lim) = *MAX_CHUNK.get_or_init(|| {
            std::env::var("KODRA_TURBO_MAX_CHUNK")
                .ok()
                .and_then(|s| s.parse().ok())
        }) {
            return chunk_idx < lim;
        }
        return true;
    }
    auto_policy_picks_turbo(vm, chunk_idx)
}

/// The `KODRA_TURBO=auto` half of [`should_use_turbo`].
///
/// Tightly targets chunks where Tier-3 CFG-SSA + `ShapeSwitch` + whole-function unboxing/inlining
/// beats Tier-2 decisively (`06_shapes`, `04_resumo`, `11_closures`, `20_ts_svc`, `L3_acorn`
/// `evalTree`/`buildExprTree`/`transformTree`/`analyzeAst`, Convex comparators), while keeping
/// high-spill outer harnesses and megamorphic dispatchers (`R1_zod`/`L5_zod`/`R2_marked`/
/// `R3_acorn`/`R4_superjson`/`R6_yaml`) on Tier-2!
fn auto_policy_picks_turbo(vm: &Vm, chunk_idx: usize) -> bool {
    let Some(ch) = vm.program.chunks.get(chunk_idx) else {
        return false;
    };
    if ch.code.is_empty()
        || ch.code.len() > 110
        || ch.max_regs > 32
        || uses_regexp_or_virtual_match(vm, ch)
    {
        return false;
    }
    let has_poly_ic = ch
        .prop_ics
        .iter()
        .any(|ic| ic.state == 4 && (2..=4).contains(&ic.pic_len));
    let mega_prop_ics = ch.prop_ics.iter().filter(|ic| ic.state == 2).count();
    let has_mega_call = vm
        .call_feedback
        .get(chunk_idx)
        .is_some_and(|fbs| fbs.iter().any(|fb| fb.state == 255));
    let has_only_small_poly_calls = vm.call_feedback.get(chunk_idx).is_some_and(|fbs| {
        let mut saw_poly = false;
        for fb in fbs {
            if fb.state == 0 {
                continue;
            }
            if fb.state == 255 {
                return false;
            }
            let n = (fb.len as usize).min(4);
            if n == 0 {
                return false;
            }
            if n >= 2 {
                saw_poly = true;
            }
            for e in &fb.entries[..n] {
                if e.callee_chunk == u32::MAX
                    || !vm
                        .program
                        .chunks
                        .get(e.callee_chunk as usize)
                        .is_some_and(|c| !c.code.is_empty() && c.code.len() <= 40)
                {
                    return false;
                }
            }
        }
        saw_poly
    });
    let has_small_poly_proto_method_ic = !has_mega_call
        && vm
            .call_feedback
            .get(chunk_idx)
            .is_none_or(|fbs| fbs.iter().all(|fb| fb.state == 0))
        && ch.prop_ics.iter().any(|ic| {
            ic.state == 4
                && (2..=4).contains(&ic.pic_len)
                && ic.entries[..ic.pic_len as usize].iter().all(|e| {
                    if e.proto_obj == kodra_vm::shape::INVALID_OBJ
                        || (e.proto_obj as usize) >= vm.heap.objects.len()
                    {
                        return false;
                    }
                    let val = vm.heap.get_slot(e.proto_obj, e.slot);
                    let Some(oid) = val.as_obj_id() else {
                        return false;
                    };
                    let Some(obj) = vm.heap.objects.get(oid as usize) else {
                        return false;
                    };
                    if obj.kind != kodra_vm::heap::ObjKind::Closure {
                        return false;
                    }
                    let Some(cl) = vm.heap.closure_headers.get(obj.extra as usize) else {
                        return false;
                    };
                    vm.program
                        .chunks
                        .get(cl.chunk_idx as usize)
                        .is_some_and(|c| !c.code.is_empty() && c.code.len() <= 40)
                })
        });
    let has_inlinable_small_callee = vm.call_feedback.get(chunk_idx).is_some_and(|fbs| {
        fbs.iter().any(|fb| {
            fb.state == 1
                && fb.entries[0].callee_chunk != u32::MAX
                && vm
                    .program
                    .chunks
                    .get(fb.entries[0].callee_chunk as usize)
                    .is_some_and(|callee| !callee.code.is_empty() && callee.code.len() <= 40)
        })
    });
    let self_recursive_fb = vm.call_feedback.get(chunk_idx).is_some_and(|fbs| {
        fbs.iter().any(|fb| {
            fb.entries[..(fb.len as usize).min(4)]
                .iter()
                .any(|e| e.callee_chunk == chunk_idx as u32)
        })
    });
    let mut has_loop = false;
    let mut has_bitwise = false;
    let mut has_get_elem = false;
    let mut call_count = 0u32;
    let mut call_this_count = 0u32;
    let mut uses_this = false;
    let mut calls_self_name = false;
    let mut non_upvalue_prop_ics = 0u32;
    let mut upvalue_regs = [false; 64];
    let self_name = ch.name;
    for (pc, ins) in ch.code.iter().enumerate() {
        let dst_i = ins.dst as usize;
        match ins.op {
            kodra_bytecode::Op::GetUpvalue => {
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = true;
                }
            }
            kodra_bytecode::Op::Move => {
                let src_i = ins.a as usize;
                let v = src_i < upvalue_regs.len() && upvalue_regs[src_i];
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = v;
                }
            }
            kodra_bytecode::Op::GetProp => {
                let obj_i = ins.a as usize;
                let is_uv_obj = obj_i < upvalue_regs.len() && upvalue_regs[obj_i];
                if !is_uv_obj {
                    non_upvalue_prop_ics += 1;
                } else if let Some(name) = self_name {
                    // ESM `.mjs` module-scoped self-recursion reads `mod_env[self_name]` via `GetUpvalue + GetProp`!
                    if ch
                        .prop_ics
                        .get(ins.b as usize)
                        .is_some_and(|ic| ic.atom == name)
                    {
                        calls_self_name = true;
                    }
                }
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::Jump
            | kodra_bytecode::Op::JumpIfFalse
            | kodra_bytecode::Op::JumpIfTrue
            | kodra_bytecode::Op::JumpIfNullish
            | kodra_bytecode::Op::JumpIfNotNullish => {
                if (ins.get_u32() as usize) <= pc {
                    has_loop = true;
                }
            }
            kodra_bytecode::Op::LtJumpFalse
            | kodra_bytecode::Op::LteJumpFalse
            | kodra_bytecode::Op::GtJumpFalse
            | kodra_bytecode::Op::GteJumpFalse
            | kodra_bytecode::Op::StrictEqJumpFalse
            | kodra_bytecode::Op::StrictNeqJumpFalse => {
                if (ins.b as usize) <= pc {
                    has_loop = true;
                }
            }
            kodra_bytecode::Op::BitAnd
            | kodra_bytecode::Op::BitOr
            | kodra_bytecode::Op::BitXor
            | kodra_bytecode::Op::Shl
            | kodra_bytecode::Op::Shr
            | kodra_bytecode::Op::Ushr => {
                has_bitwise = true;
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::GetGlobal => {
                if let Some(name) = self_name {
                    if ins.get_u32() == name.0 {
                        calls_self_name = true;
                    }
                }
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::Call => {
                call_count += 1;
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::CallThis => {
                call_this_count += 1;
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::GetElem => {
                has_get_elem = true;
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::LoadThis => {
                uses_this = true;
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::SetProp
            | kodra_bytecode::Op::SetElem
            | kodra_bytecode::Op::SetGlobal
            | kodra_bytecode::Op::DefineGlobal
            | kodra_bytecode::Op::SetUpvalue
            | kodra_bytecode::Op::Return
            | kodra_bytecode::Op::ReturnUndefined
            | kodra_bytecode::Op::Throw => {}
            _ => {
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = false;
                }
            }
        }
    }
    let is_self_recursive = calls_self_name || self_recursive_fb;

    // 1. Compact TypedTS service loops (e.g. `summarize` in `20_typescript_real_service.ts`):
    //    whole-function inlining (`computeFee`), 4-way `TurboStrElemIc` (`out[cfg.plan]`),
    //    inline `JsStr` `===` and unboxed F64 fields beat both Tier-2 and V8/Bun!
    if ch.type_hints.is_some() && has_loop && ch.prop_ic_count() >= 8 && !has_mega_call {
        return true;
    }
    if uses_this || has_mega_call {
        return false;
    }

    // 2. Compact polymorphic compute loops (`06_shapes_polymorphic`, `analyzeAst` in `L3_acorn`):
    //    reject non-recursive high-call library parsers (`R6_yaml`) and megamorphic dispatchers!
    if has_poly_ic && mega_prop_ics <= 1 {
        if has_loop
            && (call_count + call_this_count == 0
                || is_self_recursive
                || (mega_prop_ics == 0
                    && call_count == 0
                    && call_this_count <= 2
                    && ch.code.len() <= 70
                    && (has_only_small_poly_calls || has_small_poly_proto_method_ic)))
        {
            return true;
        }
        if !has_loop && ch.code.len() <= 80 && call_count >= 1 && is_self_recursive {
            return true;
        }
    }

    // 3. Compact monomorphic compute loops (`04_resumo_cobranca`: 42 ops, 6 PropICs) AND
    //    compact string-hashing bitwise loops (`fnv1a`: `charCodeAt` + `Math.imul` + `>>> 0`,
    //    `call_this_count in 1..=2`, `!has_get_elem` so pure integer sum loops like `01_sum_loop`
    //    and TypedArray loops like `09_typed_array_binary` stay on Tier-2!).
    if has_loop && call_count == 0 && mega_prop_ics == 0 && ch.code.len() <= 60 {
        if (call_this_count == 0 && ch.prop_ic_count() >= 4)
            || (has_bitwise
                && ch.max_regs <= 16
                && call_this_count >= 1
                && call_this_count <= 2
                && !has_get_elem)
        {
            return true;
        }
    }

    // 4. Compact 2-arg object-property sort comparators (e.g. Convex catalog sort).
    let warm_mono_prop_ics = ch
        .prop_ics
        .iter()
        .filter(|ic| matches!(ic.state, 1 | 3 | 5))
        .count();
    if !has_loop
        && ch.param_count == 2
        && ch.code.len() <= 25
        && call_this_count == 0
        && mega_prop_ics == 0
        && warm_mono_prop_ics >= 2
    {
        return true;
    }

    // 5. Compact higher-order closure composition callbacks (`11_closures`): ONLY promote when
    //    `call_feedback` proves at least one monomorphic small JS closure callee (`<= 40` ops)!
    if !has_loop
        && !ch.upvalues.is_empty()
        && call_this_count == 0
        && mega_prop_ics == 0
        && has_inlinable_small_callee
        && ((ch.code.len() <= 35 && call_count >= 2)
            || (ch.code.len() <= 10 && call_count == 1 && ch.prop_ic_count() == 0))
    {
        return true;
    }

    // 6. Compact provably self-recursive property-dispatch AST/tree walkers (`evalAst`, `evalTree`,
    //    `transformTree`) without grabbing pure-integer `fib(n)` or ESM alloc-only builders
    //    (`buildAst`, `buildExprTree` whose ONLY PropICs are `module_env.buildExprTree`!).
    ch.code.len() <= 60
        && non_upvalue_prop_ics >= 2
        && mega_prop_ics <= 1
        && call_count >= 1
        && !has_loop
        && is_self_recursive
}

/// Steady-state Tier-2 -> Tier-3 upgrade candidate (`KODRA_TURBO=auto`, fires ONLY after 4,000
/// Tier-2 calls -> zero cold-start impact on `R1..R6` and short-burst requests!):
/// 1. Medium (`81..=180` ops, `max_regs <= 32`) polymorphic self-recursive tree/AST walkers
///    without `this` or megamorphic call sites (`analyzeAst`).
/// 2. Steady-state hot non-`this`, non-megamorphic, non-RegExp functions (`<= 750` ops,
///    `max_regs <= 128`, `mega_prop_ics == 0`, `!has_mega_call`) with warm property ICs or loops
///    (e.g. closure-factory validators, schema runners, data pipelines) where Tier-3 CFG-SSA,
///    closure-identity inlining, `for..of` unrolling, and PEA v4 amortize compile cost >100x!
fn should_upgrade_to_turbo_steady(vm: &Vm, chunk_idx: usize) -> bool {
    if turbo_mode() != TurboMode::Auto {
        return false;
    }
    if vm.jit_deopt_counts.get(chunk_idx).copied().unwrap_or(0) >= 2 {
        return false;
    }
    let Some(ch) = vm.program.chunks.get(chunk_idx) else {
        return false;
    };
    if ch.code.is_empty()
        || ch.code.len() > 750
        || ch.max_regs > 256
        || ch.is_async
        || ch.is_generator
        || ch.is_class_ctor
        || ch.is_derived_ctor
        || ch.skip_jit
    {
        return false;
    }
    if uses_regexp_or_virtual_match(vm, ch) {
        return false;
    }
    let has_poly_ic = ch
        .prop_ics
        .iter()
        .any(|ic| ic.state == 4 && (2..=4).contains(&ic.pic_len));
    // Count ONLY megamorphic `GetProp` ICs (`ic.state == 2` on `SetProp` is a shape-transitioning
    // field write on `{}`, which Tier-3 handles inline via `TurboPropIc kind == 3`!).
    let mega_get_prop_ics = ch
        .code
        .iter()
        .filter(|ins| {
            ins.op == kodra_bytecode::Op::GetProp
                && ch
                    .prop_ics
                    .get(ins.b as usize)
                    .is_some_and(|ic| ic.state == 2)
        })
        .count();
    let has_mega_call = vm
        .call_feedback
        .get(chunk_idx)
        .is_some_and(|fbs| fbs.iter().any(|fb| fb.state == 255));
    if has_mega_call || mega_get_prop_ics > 1 {
        return false;
    }
    let self_recursive_fb = vm.call_feedback.get(chunk_idx).is_some_and(|fbs| {
        fbs.iter().any(|fb| {
            fb.entries[..(fb.len as usize).min(4)]
                .iter()
                .any(|e| e.callee_chunk == chunk_idx as u32)
        })
    });
    let mut has_call = false;
    let mut uses_this = false;
    let mut has_handler = false;
    let mut has_hard_unsupported = false;
    let mut has_entry_iter = false;
    let mut seen_cond_branch = false;
    let mut has_alloc_call_arg = false;
    let mut non_upvalue_prop_ics = 0u32;
    let mut calls_self_name = false;
    let self_name = ch.name;
    // Track local `NewObjectLiteral` / `NewArray` allocations passed as arguments into `Call`/`CallThis`
    // (100% generic PEA scalar-replacement signal: validators, schema runners, payload pipelines!).
    let mut local_alloc_regs = [false; 256];
    let mut upvalue_regs = [false; 256];
    for ins in &ch.code {
        let dst_i = ins.dst as usize;
        match ins.op {
            kodra_bytecode::Op::NewObjectLiteral => {
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = true;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::GetUpvalue => {
                if dst_i < upvalue_regs.len() {
                    upvalue_regs[dst_i] = true;
                    local_alloc_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::Move => {
                let src_i = ins.a as usize;
                let a_flag = src_i < local_alloc_regs.len() && local_alloc_regs[src_i];
                let u_flag = src_i < upvalue_regs.len() && upvalue_regs[src_i];
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = a_flag;
                    upvalue_regs[dst_i] = u_flag;
                }
            }
            kodra_bytecode::Op::GetProp => {
                let obj_i = ins.a as usize;
                let is_uv_obj = obj_i < upvalue_regs.len() && upvalue_regs[obj_i];
                if !is_uv_obj {
                    non_upvalue_prop_ics += 1;
                } else if let Some(name) = self_name {
                    if ch
                        .prop_ics
                        .get(ins.b as usize)
                        .is_some_and(|ic| ic.atom == name)
                    {
                        calls_self_name = true;
                    }
                }
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::Call => {
                has_call = true;
                let argc = ins.flags as usize;
                for i in 0..argc {
                    let ar = ins.b as usize + i;
                    if ar < local_alloc_regs.len() && local_alloc_regs[ar] {
                        has_alloc_call_arg = true;
                    }
                }
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::CallThis => {
                let argc = ins.flags as usize;
                for i in 0..argc {
                    let ar = ins.b as usize + 1 + i;
                    if ar < local_alloc_regs.len() && local_alloc_regs[ar] {
                        has_alloc_call_arg = true;
                    }
                }
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::LoadThis => {
                uses_this = true;
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::PushHandler => has_handler = true,
            kodra_bytecode::Op::IterInit => {
                if !seen_cond_branch {
                    has_entry_iter = true;
                }
            }
            kodra_bytecode::Op::Yield
            | kodra_bytecode::Op::YieldStar
            | kodra_bytecode::Op::Await
            | kodra_bytecode::Op::ForInKeys
            | kodra_bytecode::Op::CallSpread
            | kodra_bytecode::Op::ConstructSpread => has_hard_unsupported = true,
            kodra_bytecode::Op::JumpIfFalse
            | kodra_bytecode::Op::JumpIfTrue
            | kodra_bytecode::Op::JumpIfNullish
            | kodra_bytecode::Op::JumpIfNotNullish
            | kodra_bytecode::Op::LtJumpFalse
            | kodra_bytecode::Op::LteJumpFalse
            | kodra_bytecode::Op::GtJumpFalse
            | kodra_bytecode::Op::GteJumpFalse
            | kodra_bytecode::Op::StrictEqJumpFalse
            | kodra_bytecode::Op::StrictNeqJumpFalse => {
                seen_cond_branch = true;
            }
            kodra_bytecode::Op::GetGlobal => {
                if let Some(name) = self_name {
                    if ins.get_u32() == name.0 {
                        calls_self_name = true;
                    }
                }
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
            kodra_bytecode::Op::Jump
            | kodra_bytecode::Op::SetProp
            | kodra_bytecode::Op::DefineProp
            | kodra_bytecode::Op::ArrayPush
            | kodra_bytecode::Op::ArraySpread
            | kodra_bytecode::Op::ObjectSpread
            | kodra_bytecode::Op::SetElem
            | kodra_bytecode::Op::SetGlobal
            | kodra_bytecode::Op::DefineGlobal
            | kodra_bytecode::Op::SetUpvalue
            | kodra_bytecode::Op::Return
            | kodra_bytecode::Op::ReturnUndefined
            | kodra_bytecode::Op::Throw => {}
            _ => {
                if dst_i < local_alloc_regs.len() {
                    local_alloc_regs[dst_i] = false;
                    upvalue_regs[dst_i] = false;
                }
            }
        }
    }
    let entry_handler = ch
        .code
        .first()
        .is_some_and(|i| i.op == kodra_bytecode::Op::PushHandler);
    let rule1 = !uses_this
        && !has_hard_unsupported
        && !has_entry_iter
        && (81..=180).contains(&ch.code.len())
        && ch.max_regs <= 32
        && mega_get_prop_ics == 0
        && non_upvalue_prop_ics >= 2
        && has_poly_ic
        && has_call
        && !has_handler
        && (calls_self_name || self_recursive_fb);
    let rule2 = !uses_this
        && !has_hard_unsupported
        && !has_entry_iter
        && mega_get_prop_ics <= 1
        && !entry_handler
        && has_alloc_call_arg
        && non_upvalue_prop_ics >= 4;
    (rule1 || rule2) && kodra_turbo::builder::is_chunk_eligible(vm, chunk_idx).is_ok()
}

#[cfg(test)]
mod turbo_policy_tests {
    use super::*;

    /// Runs `src` in the interpreter and asks the policy about its only 2-parameter function.
    fn picks_turbo(src: &str) -> bool {
        let mut vm = Vm::new();
        vm.eval(src).expect("the source runs");
        let mut two_params = (0..vm.program.chunks.len())
            .filter(|&i| vm.program.chunks[i].param_count == 2 && !vm.program.chunks[i].code.is_empty());
        let chunk = two_params.next().expect("a 2-parameter function");
        assert_eq!(two_params.next(), None);
        auto_policy_picks_turbo(&vm, chunk)
    }

    #[test]
    fn comparators_of_own_fields_go_to_tier3() {
        let rows = "const rows = []; for (let i = 0; i < 9; i++) rows.push({ code: 'c' + i, price: i * 7 % 5 });";
        assert!(picks_turbo(&format!(
            "{rows} rows.sort((a, b) => a.price - b.price || a.code.length - b.code.length);"
        )));
        // Cold caches say nothing about the fields yet.
        assert!(!picks_turbo("const cmp = (a, b) => a.price - b.price || a.code - b.code;"));
        // A thin wrapper over a native keeps the register-passed Tier-2 entry.
        assert!(!picks_turbo(&format!(
            "{rows} const byCode = (a, b) => a.code.localeCompare(b.code); rows.sort(byCode);"
        )));
    }

    #[test]
    fn policy_preserves_ast_walkers_and_rejects_megamorphic_dispatchers() {
        let src = r#"
function buildExprTree(depth, seed) {
  if (depth === 0) return { tag: 0, val: seed };
  return { tag: 1, op: depth & 3, left: buildExprTree(depth - 1, seed + 1), right: buildExprTree(depth - 1, seed + 2) };
}
function evalTree(node) {
  if (node.tag === 0) return node.val;
  const l = evalTree(node.left);
  const r = evalTree(node.right);
  return node.op === 0 ? (l + r) | 0 : (l - r) | 0;
}
function megaDispatch(arr, fns) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    s += fns[i % fns.length](arr[i].v);
  }
  return s;
}
const t = buildExprTree(5, 1);
evalTree(t);
const fns = [x => x + 1, x => x + 2, x => x + 3, x => x + 4];
const items = [{ v: 1 }, { a: 1, v: 2 }, { b: 1, v: 3 }, { c: 1, v: 4 }, { d: 1, v: 5 }];
for (let i = 0; i < 20; i++) megaDispatch(items, fns);
"#;
        let mut vm = Vm::new();
        vm.eval(src).expect("warmup");
        let idx_of = |name: &str| {
            vm.program
                .chunks
                .iter()
                .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
                .unwrap()
        };
        assert!(
            !auto_policy_picks_turbo(&vm, idx_of("buildExprTree")),
            "0-PropIC alloc-only builder stays in Tier-2"
        );
        assert!(
            auto_policy_picks_turbo(&vm, idx_of("evalTree")),
            "evalTree must pick Tier-3"
        );
        assert!(
            !auto_policy_picks_turbo(&vm, idx_of("megaDispatch")),
            "megamorphic dispatcher must stay in Tier-2"
        );
    }

    #[test]
    fn r3_polymorphic_method_loop_picks_tier3_on_osr() {
        let src = r#"
class PayEv {
  constructor(a, b) { this.a = a; this.b = b; this.kind = 1; }
  score(w) { return (this.a - this.b) * w; }
}
class RefEv {
  constructor(a, b) { this.b = b; this.tag = 2; this.a = a; this.kind = 2; }
  score(w) { return -(this.a + this.b) * w; }
}
class UseEv {
  constructor(a, b) { this.c = 1; this.a = a; this.b = b; this.kind = 3; }
  score(w) { return this.a * w + this.b; }
}
function aggregatePoly(events) {
  let sum = 0;
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    sum += ev.a + ev.score(1.05) + ev.kind;
  }
  return sum;
}
const evs = [];
for (let i = 0; i < 60; i++) {
  const m = i % 3;
  evs.push(m === 0 ? new PayEv(i, 1) : m === 1 ? new RefEv(i, 2) : new UseEv(i, 3));
}
aggregatePoly(evs);
"#;
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        vm.eval(src).expect("warmup");
        let idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "aggregatePoly"))
            .unwrap();
        assert!(
            auto_policy_picks_turbo(&vm, idx),
            "compact 3-shape polymorphic method-dispatch loop must pick Tier-3 even with empty call_feedback"
        );
    }

    #[test]
    fn apex_recursive_trace_and_map_respect_sandbox_fuel_and_heap_headroom() {
        // 1. Recursive Apex trace terminates cleanly under `max_fuel`!
        let src = r#"
function cloneObj(v) {
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) return v.map(x => cloneObj(x));
  const out = {};
  for (const [k, val] of Object.entries(v)) out[k] = cloneObj(val);
  return out;
}
const sample = { a: 1, b: { c: 2, d: [1, 2, 3] } };
for (let i = 0; i < 400; i++) cloneObj(sample);
"#;
        let mut vm = Vm::new();
        vm.jit_enabled = true;
        vm.jit_threshold = 1;
        vm.set_jit_backend(Box::new(ApexBackend::new()));
        vm.eval(src).expect("warmup");

        // Build a large dense array that would exceed a tight fuel limit inside `apex_map_dense_array_self_n`.
        vm.eval("globalThis.bigArr = new Array(50000).fill(1);").expect("bigArr");
        vm.configure_sandbox(kodra_vm::SandboxConfig {
            max_fuel: Some(3_000),
            ..kodra_vm::SandboxConfig::unrestricted()
        });
        let err = vm
            .eval("cloneObj(bigArr)")
            .expect_err("apex_map_dense_array_self_n must stop on max_fuel");
        assert_eq!(err.code, Some(kodra_diag::codes::E8002_FUEL_EXHAUSTED));
        assert_eq!(vm.jit_depth, 0);

        // 2. `ApexBackend` exposes Turbo GC roots & evicted chunks cleanly!
        let mut vm2 = Vm::new();
        vm2.eval(
            "class C {} C.prototype.tag = { n: 42 }; function run(c) { return c.tag; } for (let i = 0; i < 20; i++) run(new C());",
        )
        .expect("warmup");
        let run_idx = vm2
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm2.interner.resolve(a) == "run"))
            .unwrap();
        let mut backend = ApexBackend::new();
        let (_, roots) = backend
            .apex
            .compile_turbo_chunk_with_roots(&vm2, run_idx)
            .expect("compile turbo");
        assert!(
            !roots.is_empty(),
            "embedded prototype oid must produce live GC root"
        );
        backend.on_proto_epoch_bumped(vm2.proto_epoch + 1);
        let evicted = backend.take_evicted_jit_chunks();
        assert_eq!(evicted, vec![run_idx]);
    }
}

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
    TBL_FLAG_LOOP_FALLBACK_TRIED, TBL_FLAG_PRIM_PROBED,
};
use ir::{
    ApexTrace, EntryKey, IrOp, PrologueGuard, APEX_DEOPT_BITS, PRIM_ID_JSON, PRIM_ID_NONE,
    PRIM_ID_SAFE_JSON,
};
use kodra_baseline::{exec_mem::ExecMem, BaselineJit};
use kodra_diag::JitTier;
use kodra_vm::{
    GenJitFn, JitBackend, JitCmp2Fn, JitCompileOutcome, JitFn, JitFn1, JitOsrFn, Value, Vm,
    JIT_EXCEPTION_BITS,
};
use rustc_hash::FxHashMap;
use std::time::Instant;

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
    /// Compiled `JitFn` trampolines per chunk.
    trampolines: FxHashMap<u32, (JitFn, Option<JitFn1>)>,
    /// Per-compiled-entry `(max_obj_id, max_str_id)` referenced by live IR ops/guards so
    /// `evict_above_watermarks` keeps all pre-checkpoint traces (`jsonToConvex`, etc.) hot forever
    /// while dropping any trace referencing post-checkpoint objects/strings.
    entry_watermarks: FxHashMap<(u32, u32, u32), (Option<u32>, Option<u32>)>,
    pub stats: ApexStats,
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
            trampolines: FxHashMap::default(),
            entry_watermarks: FxHashMap::default(),
            stats: ApexStats::default(),
        }
    }

    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Compile a general loop-heavy or OO method chunk directly to native x86-64 via our
    /// 2-pass `O(N)` register-pinned loop compiler (zero Cranelift!).
    pub fn compile_loop_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.loop_compiler
                .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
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
                    if std::env::var_os("KODRA_APEX_DEBUG").is_some() {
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
            let (max_oid, max_sid, live_roots) = collect_live_const_bounds(&trace);
            for root in live_roots {
                vm.push_host_root(root);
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
                    if std::env::var_os("KODRA_APEX_DEBUG").is_some() {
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
                    self.entry_watermarks
                        .insert((chunk_idx, klo, khi), (max_oid, max_sid));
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
        match engine.compile_loop_chunk(vm, chunk_idx as usize) {
            JitCompileOutcome::Compiled { func, .. } => {
                let (f1, c2) = engine.take_last_loop_fast_entries();
                Some((func, f1, c2))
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
        for (&chunk_idx, tbl) in self.tables.iter_mut() {
            let n = (tbl.len as usize).min(DISPATCH_SLOTS);
            let mut keep = 0usize;
            for i in 0..n {
                let e = tbl.entries[i];
                let stale = self
                    .entry_watermarks
                    .get(&(chunk_idx, e.key_lo, e.key_hi))
                    .is_some_and(|&(mo, ms)| {
                        mo.is_some_and(|o| (o as usize) >= obj_wm)
                            || ms.is_some_and(|s| (s as usize) >= str_wm)
                    });
                if !stale {
                    tbl.entries[keep] = e;
                    keep += 1;
                } else {
                    self.entry_watermarks
                        .remove(&(chunk_idx, e.key_lo, e.key_hi));
                }
            }
            for i in keep..n {
                tbl.entries[i] = DispatchEntry::EMPTY;
            }
            tbl.len = keep as u32;
        }
        self.loop_compiler.evict_above_watermarks(obj_wm, str_wm);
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

fn collect_live_const_bounds(trace: &ApexTrace) -> (Option<u32>, Option<u32>, Vec<Value>) {
    let mut max_oid: Option<u32> = None;
    let mut max_sid: Option<u32> = None;
    let mut roots: Vec<Value> = Vec::new();
    let mut record = |bits: u64| {
        let v = Value::from_bits(bits);
        if let Some(o) = v.as_obj_id() {
            max_oid = Some(max_oid.map_or(o, |m| m.max(o)));
            if !roots.contains(&v) {
                roots.push(v);
            }
        } else if let Some(s) = v.as_str_id() {
            max_sid = Some(max_sid.map_or(s, |m| m.max(s)));
            if !roots.contains(&v) {
                roots.push(v);
            }
        } else if bits >= kodra_vm::value::TAG_STR && !roots.contains(&v) {
            roots.push(v);
        }
    };
    for g in &trace.guards {
        match *g {
            PrologueGuard::GlobalEq { expected_bits, .. }
            | PrologueGuard::UpvalueEq { expected_bits, .. }
            | PrologueGuard::ThisExactBits(expected_bits)
            | PrologueGuard::ArgExactBits { expected_bits, .. } => record(expected_bits),
            PrologueGuard::ObjSlotEq {
                obj_oid,
                expected_bits,
                ..
            } => {
                record(Value::from_obj_id(obj_oid).bits());
                record(expected_bits);
            }
            PrologueGuard::ProtoEpoch(_)
            | PrologueGuard::ArgPlainShape { .. }
            | PrologueGuard::ArgDenseArray { .. } => {}
        }
    }
    for op in &trace.ops {
        match *op {
            IrOp::Const(bits) | IrOp::GuardEqBits { expected_bits: bits, .. } => record(bits),
            IrOp::GuardRegExpTest { re_oid, .. } => record(Value::from_obj_id(re_oid).bits()),
            _ => {}
        }
    }
    (max_oid, max_sid, roots)
}

/// Complete Zero-Cranelift JIT Backend pairing `BaselineJit` (Tier-1) + `ApexEngine` (Tier-2).
///
/// Drop-in replacement for `LazyCraneliftJit` via `vm.set_jit_backend(Box::new(ApexBackend::new()))`,
/// OR usable as a hybrid tier where Apex handles shape-driven object/schema/array transforms first!
pub struct ApexBackend {
    baseline: BaselineJit,
    pub apex: Box<ApexEngine>,
    last_fn1: Option<JitFn1>,
    last_cmp2: Option<JitCmp2Fn>,
    last_compiled_osr: Option<JitOsrFn>,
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
            last_fn1: None,
            last_cmp2: None,
            last_compiled_osr: None,
        }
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
        self.baseline.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_chunk_baseline(vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.last_compiled_osr = None;
        let baseline_fallback = vm.jit_entries.get(chunk_idx).copied().flatten();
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
        let out = self.apex.compile_loop_chunk(vm, chunk_idx);
        let (f1, c2) = self.apex.take_last_loop_fast_entries();
        self.last_fn1 = f1;
        self.last_cmp2 = c2;
        self.last_compiled_osr = self.apex.take_last_loop_compiled_osr();
        out
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        (self.last_fn1.take(), self.last_cmp2.take())
    }

    fn take_last_compiled_osr(&mut self) -> Option<JitOsrFn> {
        self.last_compiled_osr.take()
    }

    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, osr_pc: usize) -> Option<JitOsrFn> {
        self.apex.compile_loop_osr(vm, chunk_idx, osr_pc)
    }

    fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        self.apex.take_last_osr_entry()
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.baseline
            .compile_generator_chunk(vm, chunk_idx)
            .ok()
            .map(|c| (c.func, c.num_regs))
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        self.apex.evict_above_watermarks(obj_wm, str_wm);
    }

    fn fast_tier2_promotion(&self) -> bool {
        true
    }
}

/// Hybrid Tier-2 JIT wrapper pairing **Kodra Apex** (first-principles shape-supercompiling
/// direct x86-64 optimizer for object/schema/array morphisms) with any inner [`JitBackend`]
/// (e.g. `LazyCraneliftJit` for general compute loops, OSR, and Baseline/Async/Generators).
pub struct HybridApexBackend<B: JitBackend> {
    pub inner: B,
    pub apex: Box<ApexEngine>,
    last_fn1: Option<JitFn1>,
    last_cmp2: Option<JitCmp2Fn>,
}

impl<B: JitBackend> HybridApexBackend<B> {
    pub fn new(inner: B) -> Self {
        Self {
            inner,
            apex: Box::new(ApexEngine::new()),
            last_fn1: None,
            last_cmp2: None,
        }
    }
}

impl<B: JitBackend> JitBackend for HybridApexBackend<B> {
    fn supports_baseline(&self) -> bool {
        self.inner.supports_baseline()
    }

    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.inner.compile_chunk(vm, chunk_idx)
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.compile_chunk_detailed(vm, chunk_idx)
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.inner.compile_chunk_baseline(vm, chunk_idx)
    }

    fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let fallback = vm.jit_entries.get(chunk_idx).copied().flatten();
        if let Some((func, fn1)) =
            self.apex
                .build_chunk_trampoline(vm, chunk_idx as u32, fallback)
        {
            self.last_fn1 = fn1;
            self.last_cmp2 = None;
            return JitCompileOutcome::Compiled {
                func,
                tier: JitTier::SpecLoop,
            };
        }
        let out = self.inner.compile_chunk_opt(vm, chunk_idx);
        let (f1, c2) = self.inner.take_last_fast_entries();
        self.last_fn1 = f1;
        self.last_cmp2 = c2;
        out
    }

    fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
        (self.last_fn1.take(), self.last_cmp2.take())
    }

    fn compile_chunk_osr(&mut self, vm: &Vm, chunk_idx: usize, osr_pc: usize) -> Option<JitOsrFn> {
        self.inner.compile_chunk_osr(vm, chunk_idx, osr_pc)
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        self.inner.compile_chunk_generator(vm, chunk_idx)
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        self.apex.evict_above_watermarks(obj_wm, str_wm);
        self.inner.on_request_checkpoint_restore(obj_wm, str_wm);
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
    if std::env::var_os("KODRA_APEX_DEBUG").is_some() {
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
                if let Some((f1, c2)) = loop_fast {
                    if cidx < vm_mut.jit_fn1_entries.len() {
                        vm_mut.jit_fn1_entries[cidx] = f1;
                    }
                    if cidx < vm_mut.jit_cmp2_entries.len() {
                        vm_mut.jit_cmp2_entries[cidx] = c2;
                    }
                } else if cidx < vm_mut.jit_fn1_entries.len() {
                    vm_mut.jit_fn1_entries[cidx] = None;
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

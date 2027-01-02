//! `kodra-turbo` — Zero-Cranelift Tier-3 Whole-Function CFG-SSA Optimizing Compiler.
//!
//! Pipeline:
//! 1. **CFG-SSA IR (`ir.rs`, `verify.rs`)**: flat arena-indexed Turboshaft-style CFG with block
//!    parameters, native `Int32` / `Float64` / `Bool` / `ObjPtr` / `Tagged` representations,
//!    first-class `ShapeSwitch` polymorphic dispatch, and zero-overhead cold `DeoptState` snapshots.
//! 2. **Bytecode -> CFG-SSA Builder (`builder.rs`)**: exact 256-reg liveness, warm IC &
//!    `CallSiteFeedback` lowering, whole-block polymorphic shape splitting, and depth-4 inlining.
//! 3. **Whole-Function Optimization Passes (`opt.rs`)**: Dominator-tree GVN, global shape/guard
//!    elimination, load-store forwarding, LICM, loop-variable `Int32`/`Float64` speculative
//!    unboxing, and DCE.
//! 4. **Linear Scan Register Allocator (`regalloc.rs`)**: Wimmer-Franz allocator across 11 GPRs
//!    and 14 XMMs with parallel-move edge resolution and per-call caller-save masks.
//! 5. **Direct x86-64 Codegen (`codegen.rs`)**: emits tight hot/cold split machine code directly
//!    through `kodra-x64` into `ExecMem` with universal `jit_deopt_resume` bailouts.

pub mod builder;
pub mod codegen;
pub mod effects;
pub mod fold;
pub mod ir;
pub mod opt;
pub mod pea;
pub mod regalloc;
pub mod verify;

use kodra_vm::{BundleSnapshotFp, CanonicalShapeRecipe, JitFn, Value, Vm};
use kodra_x64::exec_mem::ExecMem;
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

/// Telemetry counters for Tier-3 (`kodra-turbo`).
#[derive(Debug, Default, Clone)]
pub struct TurboStats {
    pub compiled_chunks: usize,
    pub rejected_chunks: usize,
    pub total_compile_us: u64,
    pub total_code_bytes: usize,
}

/// Complete compiled Tier-3 chunk metadata for sound watermark & `proto_epoch` eviction.
#[derive(Clone, Copy)]
pub struct TurboCompiledChunk {
    pub func: JitFn,
    pub code_bytes: usize,
    pub max_obj_id: Option<u32>,
    pub max_str_id: Option<u32>,
    pub max_uv_id: Option<u32>,
    pub after_gc: bool,
    pub compiled_proto_epoch: Option<u64>,
}

/// Key identifying a shareable Tier-3 Turbo compiled artifact across pooled VMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedTurboKey {
    pub fp: BundleSnapshotFp,
    pub chunk_code_ptr: usize,
    pub chunk_idx: u32,
    pub deopt_sig: u64,
}

/// Observability counters for [`SharedTurboPool`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SharedTurboStatsSnapshot {
    pub compiles: usize,
    pub hits: usize,
    pub hydrated: usize,
    pub dedup_races: usize,
    pub code_bytes: usize,
    pub entries: usize,
}

/// Immutable, `Send + Sync` Tier-3 Turbo native artifact shared across pooled VMs.
/// All per-VM IC cells and post-checkpoint resolved `ShapeId`s live exclusively in each VM's
/// private [`codegen::TurboIcSlab`] addressed through `[Rsp + OFF_IC_BASE]`.
pub struct SharedTurboChunk {
    pub func: JitFn,
    pub code_bytes: usize,
    pub slab_layout: Arc<codegen::TurboIcSlabLayout>,
    pub shape_alloc_required: Arc<[bool]>,
    pub roots: Arc<[Value]>,
    pub max_obj_id: Option<u32>,
    pub max_str_id: Option<u32>,
    pub max_uv_id: Option<u32>,
    pub compiled_proto_epoch: Option<u64>,
    _deopt_table: Option<Arc<codegen::CompiledDeoptTable>>,
    _chunk_code: Arc<kodra_bytecode::ChunkCode>,
}

// SAFETY: `func` points into immutable executable machine code pinned by `SharedTurboPool`'s
// `Arc<Mutex<ExecMem>>`; `_deopt_table` is immutable (`Sync`); `_chunk_code` prevents pointer-ABA.
unsafe impl Send for SharedTurboChunk {}
unsafe impl Sync for SharedTurboChunk {}

#[derive(Default)]
struct SharedTurboStats {
    compiles: AtomicUsize,
    hits: AtomicUsize,
    hydrated: AtomicUsize,
    dedup_races: AtomicUsize,
    code_bytes: AtomicUsize,
}

/// Process-wide thread-safe (`Send + Sync`) Tier-3 Turbo machine-code pool shared across pooled
/// VMs executing the same bundle snapshot.
///
/// Field drop order is significant: `exec_mem` is declared before `entries` so executable slabs
/// drop before pinned immutable `CompiledDeoptTable` / `ChunkCode` allocations.
pub struct SharedTurboPool {
    exec_mem: Arc<Mutex<ExecMem>>,
    entries: RwLock<FxHashMap<SharedTurboKey, Arc<SharedTurboChunk>>>,
    hydrate_index: RwLock<FxHashMap<BundleSnapshotFp, Vec<(u32, usize, Arc<SharedTurboChunk>)>>>,
    stats: SharedTurboStats,
}

impl SharedTurboPool {
    pub fn with_exec_mem(exec_mem: Arc<Mutex<ExecMem>>) -> Self {
        Self {
            exec_mem,
            entries: RwLock::new(FxHashMap::default()),
            hydrate_index: RwLock::new(FxHashMap::default()),
            stats: SharedTurboStats::default(),
        }
    }

    pub fn lookup(&self, key: &SharedTurboKey) -> Option<Arc<SharedTurboChunk>> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let found = guard.get(key).cloned();
        if found.is_some() {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    #[inline]
    pub fn compiles_count(&self) -> usize {
        self.stats.compiles.load(Ordering::Relaxed)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_or_get(
        &self,
        key: SharedTurboKey,
        assembled: codegen::AssembledTurbo,
        shape_alloc_required: Vec<bool>,
        roots: Vec<Value>,
        max_obj_id: Option<u32>,
        max_str_id: Option<u32>,
        max_uv_id: Option<u32>,
        compiled_proto_epoch: Option<u64>,
        chunk_code: Arc<kodra_bytecode::ChunkCode>,
    ) -> Result<(Arc<SharedTurboChunk>, bool), String> {
        let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = entries.get(&key) {
            self.stats.dedup_races.fetch_add(1, Ordering::Relaxed);
            return Ok((Arc::clone(existing), false));
        }
        let code_bytes = assembled.code.len();
        let ptr = {
            let mut mem = self.exec_mem.lock().unwrap_or_else(|e| e.into_inner());
            mem.emit_code(&assembled.code)
                .map_err(|e| format!("Shared ExecMem Turbo emit failed: {e}"))?
        };
        let func: JitFn = unsafe { std::mem::transmute(ptr) };
        let entry = Arc::new(SharedTurboChunk {
            func,
            code_bytes,
            slab_layout: assembled.slab_layout,
            shape_alloc_required: Arc::from(shape_alloc_required),
            roots: Arc::from(roots),
            max_obj_id,
            max_str_id,
            max_uv_id,
            compiled_proto_epoch,
            _deopt_table: assembled.deopt_table,
            _chunk_code: chunk_code,
        });
        entries.insert(key, Arc::clone(&entry));
        drop(entries);

        {
            let mut hi = self.hydrate_index.write().unwrap_or_else(|e| e.into_inner());
            let list = hi.entry(key.fp).or_default();
            if let Some(slot) = list
                .iter_mut()
                .find(|(cidx, cptr, _)| *cidx == key.chunk_idx && *cptr == key.chunk_code_ptr)
            {
                slot.2 = Arc::clone(&entry);
            } else {
                list.push((key.chunk_idx, key.chunk_code_ptr, Arc::clone(&entry)));
            }
        }
        self.stats.compiles.fetch_add(1, Ordering::Relaxed);
        self.stats.code_bytes.fetch_add(code_bytes, Ordering::Relaxed);
        Ok((entry, true))
    }

    pub fn entries_for_fp(&self, fp: BundleSnapshotFp) -> Vec<(u32, usize, Arc<SharedTurboChunk>)> {
        let hi = self.hydrate_index.read().unwrap_or_else(|e| e.into_inner());
        hi.get(&fp).cloned().unwrap_or_default()
    }

    pub fn record_hydrated(&self, n: usize) {
        if n > 0 {
            self.stats.hydrated.fetch_add(n, Ordering::Relaxed);
        }
    }

    pub fn stats_snapshot(&self) -> SharedTurboStatsSnapshot {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner()).len();
        SharedTurboStatsSnapshot {
            compiles: self.stats.compiles.load(Ordering::Relaxed),
            hits: self.stats.hits.load(Ordering::Relaxed),
            hydrated: self.stats.hydrated.load(Ordering::Relaxed),
            dedup_races: self.stats.dedup_races.load(Ordering::Relaxed),
            code_bytes: self.stats.code_bytes.load(Ordering::Relaxed),
            entries,
        }
    }
}

/// Canonical order-insensitive hash of a chunk's recorded Turbo deopt PCs (`0` when empty).
fn compute_deopt_sig(pcs: &[u32]) -> u64 {
    if pcs.is_empty() {
        return 0;
    }
    let mut sorted = [0u32; 16];
    let n = pcs.len().min(sorted.len());
    sorted[..n].copy_from_slice(&pcs[..n]);
    sorted[..n].sort_unstable();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut prev = u32::MAX;
    for &pc in &sorted[..n] {
        if pc != prev {
            prev = pc;
            h ^= pc as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Per-VM contiguous IC slab store indexed by `chunk_idx`, keeping replaced/evicted slabs alive
/// until `reclaim_retired()` runs once `Vm` clears `jit_entries` at `jit_depth == 0`.
#[derive(Default)]
struct TurboIcStore {
    bases: Vec<*mut u8>,
    slabs: Vec<Option<codegen::TurboIcSlab>>,
    retired_slabs: Vec<codegen::TurboIcSlab>,
    retired_chunks: Vec<usize>,
    /// Private (non-shared) per-chunk deopt side-tables (kept alive until `reclaim_retired()`).
    private_deopt_tables: FxHashMap<usize, Vec<Arc<codegen::CompiledDeoptTable>>>,
    retired_deopt_tables: Vec<Arc<codegen::CompiledDeoptTable>>,
}

impl TurboIcStore {
    #[inline]
    fn bases_ptr(&self) -> *const *mut u8 {
        if self.bases.is_empty() {
            std::ptr::null()
        } else {
            self.bases.as_ptr()
        }
    }

    fn install(
        &mut self,
        chunk_idx: usize,
        mut slab: codegen::TurboIcSlab,
        private_deopt: Option<Arc<codegen::CompiledDeoptTable>>,
    ) {
        if chunk_idx >= self.bases.len() {
            let new_len = chunk_idx + 1;
            self.bases.resize(new_len, std::ptr::null_mut());
            self.slabs.resize_with(new_len, || None);
        }
        if let Some(old) = self.slabs[chunk_idx].take() {
            self.retired_slabs.push(old);
        }
        self.bases[chunk_idx] = slab.base_ptr();
        self.slabs[chunk_idx] = Some(slab);
        if let Some(dt) = private_deopt {
            self.private_deopt_tables
                .entry(chunk_idx)
                .or_default()
                .push(dt);
        }
    }

    fn evict_chunk(&mut self, chunk_idx: usize) {
        if let Some(slot) = self.slabs.get_mut(chunk_idx) {
            if let Some(mut old) = slot.take() {
                old.scrub(0, false, true);
                self.retired_slabs.push(old);
                self.retired_chunks.push(chunk_idx);
            }
        }
        if let Some(dts) = self.private_deopt_tables.remove(&chunk_idx) {
            self.retired_deopt_tables.extend(dts);
        }
    }

    fn scrub_active(&mut self, obj_wm: usize, prefix_intact: bool) {
        for slab in self.slabs.iter_mut().flatten() {
            slab.scrub(obj_wm, prefix_intact, false);
        }
        for slab in &mut self.retired_slabs {
            slab.scrub(0, false, true);
        }
    }

    fn forget_chunks_from(&mut self, chunks_len: usize) {
        if self.slabs.len() > chunks_len {
            for slot in &mut self.slabs[chunks_len..] {
                if let Some(mut old) = slot.take() {
                    old.scrub(0, false, true);
                    self.retired_slabs.push(old);
                }
            }
            self.slabs.truncate(chunks_len);
            self.bases.truncate(chunks_len);
        }
        let to_retire: Vec<usize> = self
            .private_deopt_tables
            .keys()
            .copied()
            .filter(|&c| c >= chunks_len)
            .collect();
        for c in to_retire {
            if let Some(dts) = self.private_deopt_tables.remove(&c) {
                self.retired_deopt_tables.extend(dts);
            }
        }
        if self.private_deopt_tables.capacity() > 64
            && self.private_deopt_tables.len() * 4 < self.private_deopt_tables.capacity()
        {
            self.private_deopt_tables.shrink_to_fit();
        }
    }

    fn reclaim_retired(&mut self) {
        for cidx in self.retired_chunks.drain(..) {
            if cidx < self.bases.len() && self.slabs.get(cidx).is_none_or(|s| s.is_none()) {
                self.bases[cidx] = std::ptr::null_mut();
            }
        }
        self.retired_slabs.clear();
        self.retired_deopt_tables.clear();
        if self.retired_slabs.capacity() > 64 {
            self.retired_slabs.shrink_to_fit();
        }
        if self.retired_deopt_tables.capacity() > 64 {
            self.retired_deopt_tables.shrink_to_fit();
        }
    }

    fn active_count(&self) -> usize {
        self.slabs.iter().filter(|s| s.is_some()).count()
    }
}

/// Top-level Tier-3 whole-function CFG-SSA compiler engine (owns compiled metadata, per-VM
/// contiguous IC slabs, optional handle to a process-wide [`SharedTurboPool`], and telemetry).
#[derive(Default)]
pub struct TurboEngine {
    compiled: FxHashMap<usize, TurboCompiledChunk>,
    ic_store: TurboIcStore,
    shared_pool: Option<Arc<SharedTurboPool>>,
    /// Keeps adopted shared chunks pinned on this engine until drop.
    adopted_shared: Vec<Arc<SharedTurboChunk>>,
    pub stats: TurboStats,
}

impl TurboEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_shared_pool(pool: Arc<SharedTurboPool>) -> Self {
        Self {
            shared_pool: Some(pool),
            ..Self::default()
        }
    }

    #[inline]
    pub fn ic_bases_ptr(&self) -> *const *mut u8 {
        self.ic_store.bases_ptr()
    }

    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Hydrate pre-compiled Tier-3 Turbo entries from the attached [`SharedTurboPool`] into `vm`
    /// right after `capture_request_checkpoint()`, resolving any post-checkpoint canonical shapes
    /// into this VM's `ShapeTable` and installing per-VM IC slabs so Request #1 runs native x86-64.
    pub fn hydrate_from_shared_pool(&mut self, vm: &mut Vm) -> usize {
        let Some(pool) = self.shared_pool.clone() else {
            return 0;
        };
        if vm.gc_ran_since_checkpoint() || !vm.is_proto_clean_for_checkpoint() {
            return 0;
        }
        let Some(cfp) = vm.last_ckpt_fp() else {
            return 0;
        };
        let mut candidate_fps: [Option<BundleSnapshotFp>; 2] = [None, None];
        let mut n_fps = 0usize;
        if let Some(bfp) = vm.base_snapshot_fp() {
            if cfp.proto_epoch == bfp.proto_epoch {
                candidate_fps[n_fps] = Some(bfp);
                n_fps += 1;
            }
        }
        if candidate_fps[0] != Some(cfp) {
            candidate_fps[n_fps] = Some(cfp);
            n_fps += 1;
        }
        if n_fps == 0 {
            return 0;
        }
        let mut hydrated = 0usize;
        for fp in candidate_fps[..n_fps].iter().flatten().copied() {
            let entries = pool.entries_for_fp(fp);
            for (cidx_u32, cptr, shared) in entries {
                let cidx = cidx_u32 as usize;
                if cidx >= vm.program.chunks.len()
                    || vm.is_request_chunk(cidx)
                    || vm.jit_tier(cidx) >= kodra_vm::JIT_TIER_TURBO
                    || self.compiled.contains_key(&cidx)
                {
                    continue;
                }
                let ch = &vm.program.chunks[cidx];
                if Arc::as_ptr(&ch.shared) as usize != cptr {
                    continue;
                }
                if shared
                    .compiled_proto_epoch
                    .is_some_and(|ep| ep != u64::MAX && ep != vm.proto_epoch)
                {
                    continue;
                }
                let mut slab = codegen::TurboIcSlab::from_layout(&shared.slab_layout);
                if !shared.slab_layout.shape_recipes.is_empty() {
                    let dst = slab.local_shapes_mut();
                    for (i, recipe) in shared.slab_layout.shape_recipes.iter().enumerate() {
                        vm.mark_checkpoint_proto_durable(recipe.proto_oid);
                        dst[i] = vm.heap.shapes.resolve_canonical_recipe(recipe);
                    }
                }
                self.ic_store.install(cidx, slab, None);
                self.compiled.insert(
                    cidx,
                    TurboCompiledChunk {
                        func: shared.func,
                        code_bytes: shared.code_bytes,
                        max_obj_id: shared.max_obj_id,
                        max_str_id: shared.max_str_id,
                        max_uv_id: shared.max_uv_id,
                        after_gc: false,
                        compiled_proto_epoch: shared.compiled_proto_epoch,
                    },
                );
                for &r in shared.roots.iter() {
                    vm.push_jit_trace_root(r);
                }
                vm.install_hydrated_chunk(
                    cidx,
                    shared.func,
                    kodra_vm::JIT_TIER_TURBO,
                    None,
                    None,
                    None,
                    false,
                );
                self.adopted_shared.push(shared);
                hydrated += 1;
            }
        }
        pool.record_hydrated(hydrated);
        hydrated
    }

    /// Compile `chunk_idx` through the full Tier-3 pipeline (SSA Build -> Whole-Function Opt ->
    /// Linear Scan RegAlloc -> x86-64 Codegen) into `exec_mem` (or the attached [`SharedTurboPool`]).
    pub fn compile_chunk(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Result<(JitFn, Vec<Value>), &'static str> {
        if !self.is_supported() {
            return Err("unsupported_arch");
        }
        let t0 = Instant::now();
        let deopt_pcs = vm.turbo_deopt_pcs(chunk_idx as u32);
        let deopt_sig = compute_deopt_sig(deopt_pcs);

        // Check if this chunk is a candidate for the shared Tier-3 pool.
        let proto_clean = vm.is_proto_clean_for_checkpoint();
        let base_fp_opt = vm.base_snapshot_fp().filter(|bfp| {
            chunk_idx < bfp.chunks_len as usize
                && proto_clean
                && vm
                    .last_ckpt_fp()
                    .is_some_and(|cfp| cfp.proto_epoch == bfp.proto_epoch)
        });
        let shared_ctx = self.shared_pool.as_ref().and_then(|pool| {
            let ch = vm.program.chunks.get(chunk_idx)?;
            if vm.is_request_chunk(chunk_idx) || Arc::strong_count(&ch.shared) < 2 {
                return None;
            }
            let fp = vm.last_ckpt_fp()?;
            if vm.gc_ran_since_checkpoint() || !proto_clean {
                return None;
            }
            let key = SharedTurboKey {
                fp,
                chunk_code_ptr: Arc::as_ptr(&ch.shared) as usize,
                chunk_idx: chunk_idx as u32,
                deopt_sig,
            };
            Some((Arc::clone(pool), fp, key, Arc::clone(&ch.shared)))
        });

        // Fast-path pool HIT (base image prefix first, then full bundle checkpoint) BEFORE SSA!
        if let Some((ref pool, _, key, _)) = shared_ctx {
            let hit = base_fp_opt
                .filter(|bfp| *bfp != key.fp)
                .and_then(|bfp| {
                    let bkey = SharedTurboKey { fp: bfp, ..key };
                    pool.lookup(&bkey)
                })
                .or_else(|| pool.lookup(&key));
            if let Some(shared) = hit {
                if shared
                    .compiled_proto_epoch
                    .is_none_or(|ep| ep == u64::MAX || ep == vm.proto_epoch)
                {
                    let mut slab = codegen::TurboIcSlab::from_layout(&shared.slab_layout);
                    let mut shapes_ok = true;
                    if !shared.slab_layout.shape_recipes.is_empty() {
                        let dst = slab.local_shapes_mut();
                        for (i, recipe) in shared.slab_layout.shape_recipes.iter().enumerate() {
                            match vm.heap.shapes.find_canonical_recipe(recipe) {
                                Some(sid) => dst[i] = sid,
                                None => {
                                    if shared
                                        .shape_alloc_required
                                        .get(i)
                                        .copied()
                                        .unwrap_or(false)
                                    {
                                        shapes_ok = false;
                                        break;
                                    }
                                    dst[i] = u32::MAX;
                                }
                            }
                        }
                    }
                    if shapes_ok {
                        self.ic_store.install(chunk_idx, slab, None);
                        self.compiled.insert(
                            chunk_idx,
                            TurboCompiledChunk {
                                func: shared.func,
                                code_bytes: shared.code_bytes,
                                max_obj_id: shared.max_obj_id,
                                max_str_id: shared.max_str_id,
                                max_uv_id: shared.max_uv_id,
                                after_gc: false,
                                compiled_proto_epoch: shared.compiled_proto_epoch,
                            },
                        );
                        let roots = shared.roots.to_vec();
                        let func = shared.func;
                        self.adopted_shared.push(shared);
                        return Ok((func, roots));
                    }
                }
            }
        }

        let (mut func, mut roots) =
            match builder::SsaBuilder::build_with_deopt_pcs(vm, chunk_idx, deopt_pcs) {
                Ok(v) => v,
                Err(why) => {
                    self.stats.rejected_chunks += 1;
                    return Err(why);
                }
            };

        let pre_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        opt::optimize(&mut func);
        if let Err(e) = verify::verify_func(&func) {
            if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                eprintln!("[TURBO] verify failed chunk={chunk_idx}: {e}");
            }
            self.stats.rejected_chunks += 1;
            return Err("verify_failed");
        }
        let post_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        let ra = regalloc::allocate_registers(&func);
        let stubs = match codegen::global_shared_ic_stubs() {
            Ok(s) => s,
            Err(_) => {
                self.stats.rejected_chunks += 1;
                return Err("stub_emit_failed");
            }
        };

        // Scan final live IR + builder roots BEFORE codegen to capture EVERY embedded object,
        // string, upvalue, atom, chunk_idx, shape_id, and `proto_epoch` assumption!
        let mut max_oid: Option<u32> = None;
        let mut max_sid: Option<u32> = None;
        let mut max_uv: Option<u32> = None;
        let mut max_atom: Option<u32> = None;
        let mut max_chunk_ref: Option<u32> = None;
        let mut has_unshareable_prim = false;
        let mut compiled_proto_epoch: Option<u64> = None;
        let mut shape_slot_map: FxHashMap<u32, u32> = FxHashMap::default();
        let mut shape_recipes: Vec<CanonicalShapeRecipe> = Vec::new();
        let mut shape_local_ids: Vec<u32> = Vec::new();
        let mut shape_alloc_required: Vec<bool> = Vec::new();
        let mut shapes_shareable = shared_ctx.is_some();

        let shared_fp = shared_ctx.as_ref().map(|(_, fp, _, _)| *fp);

        for &r in &roots {
            if let Some(o) = r.as_obj_id() {
                max_oid = Some(max_oid.map_or(o, |m| m.max(o)));
            } else if let Some(s) = r.as_str_id() {
                max_sid = Some(max_sid.map_or(s, |m| m.max(s)));
            } else if r.as_sym_id().is_some() || r.as_bigint_id().is_some() {
                has_unshareable_prim = true;
            }
        }

        let mut max_direct_shape: Option<u32> = None;
        let mut register_shape = |sid: u32, is_alloc: bool| {
            let Some(fp) = shared_fp else {
                return;
            };
            if !shapes_shareable {
                return;
            }
            if sid < fp.shapes_len {
                max_direct_shape = Some(max_direct_shape.map_or(sid, |m| m.max(sid)));
                return;
            }
            if let Some(&slot) = shape_slot_map.get(&sid) {
                if is_alloc {
                    shape_alloc_required[slot as usize] = true;
                }
                return;
            }
            match vm.heap.shapes.extract_canonical_recipe(
                sid,
                fp.objects_len as usize,
                fp.interner_len as usize,
            ) {
                Some(recipe) => {
                    let slot = shape_recipes.len() as u32;
                    shape_slot_map.insert(sid, slot);
                    shape_recipes.push(recipe);
                    shape_local_ids.push(sid);
                    shape_alloc_required.push(is_alloc);
                }
                None => {
                    shapes_shareable = false;
                }
            }
        };

        for &bb in &ra.block_order {
            for &iid in &func.blocks[bb.idx()].insts {
                match func.insts[iid.idx()].op {
                    ir::Op::ConstTagged(bits)
                    | ir::Op::GuardExactBits { expected: bits, .. }
                    | ir::Op::CallDirectChunk {
                        callee_bits: bits, ..
                    } => {
                        if let ir::Op::CallDirectChunk { chunk_idx: ci, .. } =
                            func.insts[iid.idx()].op
                        {
                            max_chunk_ref = Some(max_chunk_ref.map_or(ci, |m| m.max(ci)));
                        }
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
                        } else if v.as_sym_id().is_some() || v.as_bigint_id().is_some() {
                            has_unshareable_prim = true;
                        }
                    }
                    ir::Op::CallFastNative { expected_oid, .. } => {
                        max_oid = Some(max_oid.map_or(expected_oid, |m| m.max(expected_oid)));
                        let v = Value::from_obj_id(expected_oid);
                        if !roots.contains(&v) {
                            roots.push(v);
                        }
                    }
                    ir::Op::LoadProtoInline { proto_oid, .. }
                    | ir::Op::LoadProtoOverflow { proto_oid, .. } => {
                        max_oid = Some(max_oid.map_or(proto_oid, |m| m.max(proto_oid)));
                        let v = Value::from_obj_id(proto_oid);
                        if !roots.contains(&v) {
                            roots.push(v);
                        }
                    }
                    ir::Op::LoadClosedUpvalue { uv_id } => {
                        max_uv = Some(max_uv.map_or(uv_id, |m| m.max(uv_id)));
                    }
                    ir::Op::GuardProtoEpoch { expected, .. } => {
                        compiled_proto_epoch = Some(expected);
                    }
                    ir::Op::LoadGlobal { atom, .. }
                    | ir::Op::StoreGlobal { atom, .. }
                    | ir::Op::DefinePropGeneric { atom, .. } => {
                        max_atom = Some(max_atom.map_or(atom.0, |m| m.max(atom.0)));
                    }
                    ir::Op::GetPropGeneric {
                        atom, chunk_idx: ci, ..
                    }
                    | ir::Op::SetPropGeneric {
                        atom, chunk_idx: ci, ..
                    } => {
                        max_atom = Some(max_atom.map_or(atom.0, |m| m.max(atom.0)));
                        max_chunk_ref = Some(max_chunk_ref.map_or(ci, |m| m.max(ci)));
                    }
                    ir::Op::LoadConstStr { chunk_idx: ci, .. }
                    | ir::Op::NewRegExp { chunk_idx: ci, .. }
                    | ir::Op::GuardClosureChunk { chunk_idx: ci, .. } => {
                        max_chunk_ref = Some(max_chunk_ref.map_or(ci, |m| m.max(ci)));
                    }
                    ir::Op::CreateClosure { target_chunk } => {
                        max_chunk_ref =
                            Some(max_chunk_ref.map_or(target_chunk, |m| m.max(target_chunk)));
                    }
                    ir::Op::GuardShape { shape_id, .. } => {
                        register_shape(shape_id, false);
                    }
                    ir::Op::ShapeSwitch { cases, .. } => {
                        for c in func.shape_case_slice(cases) {
                            register_shape(c.shape_id, false);
                        }
                    }
                    ir::Op::NewObjectLiteral {
                        shape_id,
                        chunk_idx: ci,
                        fields,
                        ..
                    } => {
                        max_chunk_ref = Some(max_chunk_ref.map_or(ci, |m| m.max(ci)));
                        if shape_id != u32::MAX
                            && func.value_list(fields).len() <= kodra_vm::INLINE_SLOTS
                        {
                            register_shape(shape_id, true);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Check lazy deopt materialization plans for any post-checkpoint chunk_idx references.
        for did in 0..func.deopts.len() {
            for obj in func.deopt_mat_plan(ir::DeoptId(did as u32)) {
                if let ir::VirtualDeoptKind::ObjectLiteral { chunk_idx: ci, .. } = obj.kind {
                    max_chunk_ref = Some(max_chunk_ref.map_or(ci, |m| m.max(ci)));
                }
            }
        }

        let can_share_base = base_fp_opt.is_some_and(|bfp| {
            shapes_shareable
                && !has_unshareable_prim
                && max_oid.is_none()
                && max_sid.is_none()
                && max_uv.is_none()
                && max_atom.is_none_or(|a| a < bfp.interner_len)
                && max_chunk_ref.is_none_or(|c| c < bfp.chunks_len)
                && compiled_proto_epoch.is_none_or(|ep| ep == vm.proto_epoch)
                && max_direct_shape.is_none_or(|s| s < bfp.shapes_len)
                && shape_recipes.iter().all(|r| {
                    (r.proto_oid == kodra_vm::shape::INVALID_OBJ
                        || r.proto_oid == bfp.object_proto
                        || r.proto_oid == bfp.array_proto
                        || r.proto_oid == bfp.string_proto)
                        && r.prop_order.iter().all(|a| a.0 < bfp.interner_len)
                })
        });
        let can_share = shared_ctx.as_ref().is_some_and(|(_, fp, _, _)| {
            shapes_shareable
                && !has_unshareable_prim
                && max_oid.is_none_or(|o| o < fp.objects_len)
                && max_sid.is_none_or(|s| s < fp.strings_len)
                && max_uv.is_none_or(|u| u < fp.upvalues_len)
                && max_atom.is_none_or(|a| a < fp.interner_len)
                && max_chunk_ref.is_none_or(|c| c < fp.chunks_len)
                && compiled_proto_epoch.is_none_or(|ep| ep == vm.proto_epoch)
        });

        let mut stored_proto_epoch = compiled_proto_epoch;
        let (jit_fn, code_bytes) = if can_share {
            let (pool, _, mut key, chunk_code) = shared_ctx.unwrap();
            if can_share_base {
                if let Some(bfp) = base_fp_opt {
                    key.fp = bfp;
                }
            }
            let assembled = match codegen::assemble_to_x64(
                stubs,
                vm,
                &func,
                &ra,
                &shape_slot_map,
                shape_recipes,
                true,
            ) {
                Ok(a) => a,
                Err(e) => {
                    if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                        eprintln!("[TURBO] shared codegen failed chunk={chunk_idx}: {e}");
                    }
                    self.stats.rejected_chunks += 1;
                    return Err("codegen_failed");
                }
            };
            let shared_proto_epoch = compiled_proto_epoch.map(|_| u64::MAX);
            let (shared, inserted) = match pool.insert_or_get(
                key,
                assembled,
                shape_alloc_required,
                roots.clone(),
                max_oid,
                max_sid,
                max_uv,
                shared_proto_epoch,
                chunk_code,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                        eprintln!("[TURBO] shared pool emit failed chunk={chunk_idx}: {e}");
                    }
                    self.stats.rejected_chunks += 1;
                    return Err("codegen_failed");
                }
            };
            let mut slab = codegen::TurboIcSlab::from_layout(&shared.slab_layout);
            let mut shapes_ok = true;
            if !shared.slab_layout.shape_recipes.is_empty() {
                let dst = slab.local_shapes_mut();
                if inserted && dst.len() == shape_local_ids.len() {
                    dst.copy_from_slice(&shape_local_ids);
                } else {
                    for (i, recipe) in shared.slab_layout.shape_recipes.iter().enumerate() {
                        match vm.heap.shapes.find_canonical_recipe(recipe) {
                            Some(sid) => dst[i] = sid,
                            None => {
                                if shared
                                    .shape_alloc_required
                                    .get(i)
                                    .copied()
                                    .unwrap_or(false)
                                {
                                    shapes_ok = false;
                                    break;
                                }
                                dst[i] = u32::MAX;
                            }
                        }
                    }
                }
            }
            if shapes_ok {
                self.ic_store.install(chunk_idx, slab, None);
                let f = shared.func;
                let cb = shared.code_bytes;
                roots = shared.roots.to_vec();
                stored_proto_epoch = shared.compiled_proto_epoch;
                self.adopted_shared.push(shared);
                (f, cb)
            } else {
                let compiled = match codegen::compile_to_x64(exec_mem, stubs, vm, &func, &ra) {
                    Ok(c) => c,
                    Err(e) => {
                        if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                            eprintln!("[TURBO] private fallback failed chunk={chunk_idx}: {e}");
                        }
                        self.stats.rejected_chunks += 1;
                        return Err("codegen_failed");
                    }
                };
                self.ic_store
                    .install(chunk_idx, compiled.slab, compiled.deopt_table);
                (compiled.func, compiled.code_bytes)
            }
        } else {
            let compiled = match codegen::compile_to_x64(exec_mem, stubs, vm, &func, &ra) {
                Ok(c) => c,
                Err(e) => {
                    if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
                        eprintln!("[TURBO] codegen failed chunk={chunk_idx}: {e}");
                    }
                    self.stats.rejected_chunks += 1;
                    return Err("codegen_failed");
                }
            };
            self.ic_store
                .install(chunk_idx, compiled.slab, compiled.deopt_table);
            (compiled.func, compiled.code_bytes)
        };

        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.stats.compiled_chunks += 1;
        self.stats.total_compile_us += elapsed_us;
        self.stats.total_code_bytes += code_bytes;

        if std::env::var_os("KODRA_TURBO_DEBUG").is_some() {
            let name = vm.program.chunks[chunk_idx]
                .name
                .map(|a| vm.interner.resolve(a))
                .unwrap_or("<anon>");
            eprintln!(
                "[TURBO] COMPILED chunk={chunk_idx} ({name}) shared={can_share} blocks={} insts={}->{} spills={} code={}B time={}us",
                func.blocks.len(),
                pre_insts,
                post_insts,
                ra.num_spill_slots,
                code_bytes,
                elapsed_us
            );
            if std::env::var_os("KODRA_TURBO_DUMP").is_some() {
                for &bb in &ra.block_order {
                    let b = &func.blocks[bb.idx()];
                    let params: Vec<String> = b
                        .params
                        .iter()
                        .map(|&p| format!("v{}:{:?}@{:?}", p.0, func.values[p.idx()].repr, ra.locs[p.idx()]))
                        .collect();
                    eprintln!("  bb{} (depth={} cold={}) params=[{}]:", bb.0, b.loop_depth, b.is_cold, params.join(", "));
                    for &iid in &b.insts {
                        let inst = func.insts[iid.idx()];
                        if inst.result.is_valid() {
                            eprintln!(
                                "    v{}:{:?}@{:?} = {:?} (pc={})",
                                inst.result.0,
                                func.values[inst.result.idx()].repr,
                                ra.locs[inst.result.idx()],
                                inst.op,
                                inst.bytecode_pc
                            );
                        } else {
                            eprintln!("    {:?} (pc={})", inst.op, inst.bytecode_pc);
                        }
                    }
                }
            }
        }

        self.compiled.insert(
            chunk_idx,
            TurboCompiledChunk {
                func: jit_fn,
                code_bytes,
                max_obj_id: max_oid,
                max_str_id: max_sid,
                max_uv_id: max_uv,
                after_gc: vm.gc_ran_since_checkpoint(),
                compiled_proto_epoch: stored_proto_epoch,
            },
        );
        Ok((jit_fn, roots))
    }

    /// Forget code compiled for chunks `>= chunks_len`, staging their pinned IC slabs for reclaim.
    pub fn forget_chunks_from(&mut self, chunks_len: usize) {
        self.compiled.retain(|&c, _| c < chunks_len);
        self.ic_store.forget_chunks_from(chunks_len);
    }

    /// Free slabs & private deopt tables queued by previous evictions once `Vm` has drained
    /// `take_evicted_jit_chunks()` and cleared `vm.jit_entries[cidx]` with `jit_depth == 0`.
    pub fn reclaim_evicted_arenas(&mut self) {
        self.ic_store.reclaim_retired();
    }

    /// Evict compiled Tier-3 entries that reference post-checkpoint heap objects/strings/upvalues
    /// (or post-GC recycled IDs when `!prefix_intact || after_gc`), scrubbing & staging their IC
    /// slabs for reclamation once `Vm` clears `jit_entries` via `take_evicted_jit_chunks()`!
    pub fn evict_above_watermarks_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        uv_wm: usize,
        prefix_intact: bool,
    ) -> Vec<usize> {
        let mut evicted = Vec::new();
        self.compiled.retain(|&cidx, e| {
            let embeds_any_id =
                e.max_obj_id.is_some() || e.max_str_id.is_some() || e.max_uv_id.is_some();
            let stale = ((e.after_gc || !prefix_intact) && embeds_any_id)
                || (!prefix_intact && obj_wm == 0 && e.compiled_proto_epoch == Some(u64::MAX))
                || e.max_obj_id.is_some_and(|o| (o as usize) >= obj_wm)
                || e.max_str_id.is_some_and(|s| (s as usize) >= str_wm)
                || e.max_uv_id.is_some_and(|u| (u as usize) >= uv_wm);
            if stale {
                evicted.push(cidx);
                false
            } else {
                true
            }
        });
        for &cidx in &evicted {
            self.ic_store.evict_chunk(cidx);
        }
        self.ic_store.scrub_active(obj_wm, prefix_intact);
        evicted
    }

    /// Legacy 2-watermark eviction wrapper.
    pub fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) -> Vec<usize> {
        let prefix_intact = !(obj_wm == 0 && str_wm == 0);
        let uv_wm = if prefix_intact { usize::MAX } else { 0 };
        self.evict_above_watermarks_ex(obj_wm, str_wm, uv_wm, prefix_intact)
    }

    /// Evict compiled Tier-3 chunks guarded by a stale `proto_epoch != epoch`, staging their slabs
    /// for reclamation once `Vm` clears `jit_entries[cidx]`.
    pub fn evict_stale_epoch(&mut self, epoch: u64) -> Vec<usize> {
        let mut evicted = Vec::new();
        self.compiled.retain(|&cidx, e| {
            if e.compiled_proto_epoch
                .is_some_and(|ep| ep != u64::MAX && ep != epoch)
            {
                evicted.push(cidx);
                false
            } else {
                true
            }
        });
        for &cidx in &evicted {
            self.ic_store.evict_chunk(cidx);
        }
        evicted
    }

    /// Number of active per-chunk IC slabs currently allocated (telemetry / leak testing).
    pub fn chunk_arena_count(&self) -> usize {
        self.ic_store.active_count()
    }
}

#[cfg(test)]
mod tests {
    use super::builder::*;
    use super::ir::*;
    use super::opt::*;
    use super::verify::*;
    use super::*;
    use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Vm};
    use kodra_x64::exec_mem::ExecMem;

    struct TestTurboBackend {
        exec_mem: ExecMem,
        turbo: TurboEngine,
        target_chunk: usize,
    }

    impl JitBackend for TestTurboBackend {
        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            if chunk_idx != self.target_chunk {
                return None;
            }
            self.turbo
                .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
                .ok()
                .map(|(f, _)| f)
        }

        fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            match self.compile_chunk(vm, chunk_idx) {
                Some(func) => JitCompileOutcome::Compiled {
                    func,
                    tier: kodra_diag::JitTier::BoxedOpt,
                },
                None => JitCompileOutcome::Ineligible("skip"),
            }
        }

        fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
            kodra_vm::JitBackendVmPtrs {
                turbo_ic_bases_ptr: self.turbo.ic_bases_ptr(),
                ..Default::default()
            }
        }
    }

    #[test]
    fn ir_smoke_loop_and_verify() {
        let mut f = TurboFunc::new(0, 1, 4);
        let entry = f.new_block(0);
        let hdr = f.new_block(4);
        let body = f.new_block(8);
        let exit = f.new_block(16);

        let (_, c0) = f.push_inst(entry, Op::ConstI32(0), 0);
        let (_, cn) = f.push_inst(entry, Op::ConstI32(100), 1);
        let (_, f0) = f.push_inst(entry, Op::ConstF64(0.0f64.to_bits()), 2);
        let args = f.push_value_list(&[c0, f0]);
        f.push_inst(entry, Op::Jump { target: hdr, args }, 3);

        let p_i = f.add_block_param(hdr, Repr::Int32, ValueType::Int32);
        let p_acc = f.add_block_param(hdr, Repr::Float64, ValueType::Number);
        let (_, cond) = f.push_inst(hdr, Op::CmpI32 { cc: IntCc::Lt, a: p_i, b: cn }, 4);
        f.push_inst(
            hdr,
            Op::Branch {
                cond,
                then_bb: body,
                then_args: ValueRange::EMPTY,
                else_bb: exit,
                else_args: ValueRange::EMPTY,
            },
            5,
        );

        let (_, i_f64) = f.push_inst(body, Op::I32ToF64 { val: p_i }, 8);
        let (_, acc2) = f.push_inst(body, Op::AddF64 { a: p_acc, b: i_f64 }, 9);
        let (_, c1) = f.push_inst(body, Op::ConstI32(1), 10);
        let (_, i2) = f.push_inst(body, Op::AddI32Wrap { a: p_i, b: c1 }, 11);
        let back_args = f.push_value_list(&[i2, acc2]);
        f.push_inst(body, Op::Jump { target: hdr, args: back_args }, 12);

        let (_, boxed) = f.push_inst(exit, Op::BoxF64 { val: p_acc }, 16);
        f.push_inst(exit, Op::Return { val: boxed }, 17);

        f.rebuild_preds();
        verify_func(&f).expect("CFG-SSA loop IR must verify cleanly");
        let (idom, rpo) = compute_domtree(&f);
        assert_eq!(rpo.len(), 4);
        assert!(dominates(&idom, entry, body));
        assert!(dominates(&idom, hdr, exit));
        assert!(!dominates(&idom, body, exit));
    }

    #[test]
    fn builder_lowers_polymorphic_shapes_with_inlining_and_verifies() {
        let src = r#"
class A {
  constructor(x, y) { this.x = x; this.y = y; this.kind = 1; }
  inner() { return this.x * 0.5 + this.y; }
  score(w) { return this.inner() * w; }
}
class B {
  constructor(x, y) { this.y = y; this.tag = 9; this.x = x; this.kind = 2; }
  inner() { return this.x - this.y * 0.25; }
  score(w) { return this.inner() * w + 1; }
}
function run(arr) {
  let sum = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const ev = arr[i];
    sum += ev.x + ev.score(1.5);
  }
  return sum;
}
const arr = [];
for (let i = 0; i < 20; i++) {
  arr.push((i & 1) === 0 ? new A(i * 1.25, 2) : new B(i * 0.75, 3));
}
run(arr);
"#;
        let mut vm = Vm::new();
        let ast = kodra_parser::parse(src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).expect("warmup must succeed");

        let run_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "run"))
            .expect("chunk `run` must exist");

        let (mut func, _roots) =
            SsaBuilder::build(&vm, run_idx).expect("SsaBuilder::build must succeed");
        verify_func(&func).expect("built CFG-SSA must verify cleanly");

        let has_shape_switch = func
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::ShapeSwitch { .. }));
        let has_call_js = func.insts.iter().any(|i| matches!(i.op, Op::CallJs { .. }));
        assert!(has_shape_switch, "expected polymorphic ShapeSwitch on `ev`");
        assert!(
            !has_call_js,
            "expected depth-2 inlining of score() + inner() with 0 CallJs"
        );

        let pre_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        optimize(&mut func);
        verify_func(&func).expect("optimized CFG-SSA must verify cleanly");
        let post_insts: usize = func.blocks.iter().map(|b| b.insts.len()).sum();
        assert!(
            post_insts < pre_insts,
            "expected whole-function opt to shrink IR ({post_insts} vs {pre_insts})"
        );

        let loop_hdr_unboxed: Vec<Repr> = func
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0 && !b.params.is_empty())
            .flat_map(|b| b.params.iter().map(|&p| func.values[p.idx()].repr))
            .collect();
        assert!(
            loop_hdr_unboxed.contains(&Repr::Int32),
            "expected Int32 unboxed loop counter, got {loop_hdr_unboxed:?}"
        );
        assert!(
            loop_hdr_unboxed.contains(&Repr::Float64),
            "expected Float64 unboxed loop accumulator, got {loop_hdr_unboxed:?}"
        );
    }

    #[test]
    fn turbo_executes_polymorphic_x64_and_deopts_cleanly_on_unseen_shape() {
        let src = r#"
class A {
  constructor(x, y) { this.x = x; this.y = y; this.kind = 1; }
  inner() { return this.x * 0.5 + this.y; }
  score(w) { return this.inner() * w; }
}
class B {
  constructor(x, y) { this.y = y; this.tag = 9; this.x = x; this.kind = 2; }
  inner() { return this.x - this.y * 0.25; }
  score(w) { return this.inner() * w + 1; }
}
class C {
  constructor(x, y) { this.extra = 42; this.x = x; this.y = y; this.kind = 3; }
  inner() { return this.x * 2 + this.y; }
  score(w) { return this.inner() * w - 5; }
}
function run(arr) {
  let sum = 0;
  let cnt = 0;
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const ev = arr[i];
    sum += ev.x + ev.score(1.5);
    cnt += ev.kind;
  }
  return sum + cnt;
}
const arr = [];
for (let i = 0; i < 40; i++) {
  arr.push((i & 1) === 0 ? new A(i * 1.25, 2) : new B(i * 0.75, 3));
}
const expectedWarm = run(arr);
const arrWithC = arr.slice();
arrWithC.push(new C(10, 4));
globalThis.__expectedWarm = expectedWarm;
globalThis.__arr = arr;
globalThis.__arrWithC = arrWithC;
"#;
        // 1. Run pure interpreter reference for both arrays.
        let mut vm_ref = Vm::new();
        let full_ref = format!("{src}\n[__expectedWarm, run(__arrWithC)];");
        let ast_ref = kodra_parser::parse(&full_ref, &mut vm_ref.interner).unwrap();
        let prog_ref = kodra_bytecode::compile(&ast_ref, &mut vm_ref.interner).unwrap();
        let ref_val = vm_ref.run_program(prog_ref).unwrap();
        let ref_oid = ref_val.as_obj_id().unwrap();
        let ref_arr_id = vm_ref.heap.objects[ref_oid as usize].extra as usize;
        let expected_warm = vm_ref.heap.arrays[ref_arr_id][0].as_number().unwrap();
        let expected_with_c = vm_ref.heap.arrays[ref_arr_id][1].as_number().unwrap();

        // 2. Warm up VM in interpreter, compile `run` directly to x86-64 with TurboEngine, execute!
        let mut vm = Vm::new();
        let ast = kodra_parser::parse(src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).unwrap();

        let run_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "run"))
            .unwrap();
        let mut backend = TestTurboBackend {
            exec_mem: ExecMem::new(),
            turbo: TurboEngine::new(),
            target_chunk: run_idx,
        };
        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, &vm, run_idx)
            .expect("Turbo compile must succeed");
        for r in roots {
            vm.push_host_root(r);
        }
        vm.set_jit_backend(Box::new(backend));
        vm.jit_entries[run_idx] = Some(jit_fn);
        vm.jit_tiers[run_idx] = kodra_vm::JIT_TIER_TURBO;

        // Invoke `run(__arr)` -> MUST run 100% native x86-64 with ZERO deopts and exact parity!
        let run_atom = vm.interner.intern("run");
        let arr_atom = vm.interner.intern("__arr");
        let arr_c_atom = vm.interner.intern("__arrWithC");
        let run_fn_val = vm.get_global(run_atom).unwrap();
        let arr_val = vm.get_global(arr_atom).unwrap();
        let arr_c_val = vm.get_global(arr_c_atom).unwrap();

        let got_warm = vm
            .call_value(run_fn_val, Value::UNDEFINED, &[arr_val])
            .expect("native Turbo execution must succeed")
            .as_number()
            .unwrap();
        assert!(
            (got_warm - expected_warm).abs() < 1e-9,
            "warm parity mismatch: got {got_warm}, expected {expected_warm}"
        );
        assert_eq!(
            vm.jit_stats.jit_deopts, 0,
            "expected ZERO deopts on warm polymorphic shapes"
        );

        // Now invoke `run(__arrWithC)` containing unseen shape `C` -> MUST deopt seamlessly mid-loop!
        let got_c = vm
            .call_value(run_fn_val, Value::UNDEFINED, &[arr_c_val])
            .expect("deopt resume on unseen shape C must succeed")
            .as_number()
            .unwrap();
        assert!(
            (got_c - expected_with_c).abs() < 1e-9,
            "deopt parity mismatch: got {got_c}, expected {expected_with_c}"
        );
        assert!(
            vm.jit_stats.jit_deopts >= 1,
            "expected speculative deopt on unseen shape C"
        );
    }

    #[test]
    fn turbo_runs_full_06_shapes_polymorphic_exact_parity() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/06_shapes_polymorphic.js"
        ))
        .expect("read 06_shapes_polymorphic.js");

        // Strip benchmark loop tail so we can warm once, compile `aggregatePolymorphic` with Turbo,
        // and verify exact parity + measure raw speedup!
        let cut = src
            .find("// Warmup")
            .expect("expected // Warmup marker in 06_shapes_polymorphic.js");
        let prefix = &src[..cut];
        let warm_src = format!(
            "{prefix}\nconst warmRes = aggregatePolymorphic(events);\nglobalThis.__events = events;\nglobalThis.__warmAcc = warmRes.gross + warmRes.weighted + warmRes.prioritySum + warmRes.payments - warmRes.refunds + warmRes.usages;\n"
        );

        let mut vm = Vm::new();
        let ast = kodra_parser::parse(&warm_src, &mut vm.interner).unwrap();
        let prog = kodra_bytecode::compile(&ast, &mut vm.interner).unwrap();
        vm.run_program(prog).unwrap();

        let warm_atom = vm.interner.intern("__warmAcc");
        let expected_acc = vm
            .get_global(warm_atom)
            .unwrap()
            .as_number()
            .unwrap();
        let agg_idx = vm
            .program
            .chunks
            .iter()
            .position(|c| {
                c.name
                    .is_some_and(|a| vm.interner.resolve(a) == "aggregatePolymorphic")
            })
            .unwrap();

        let mut exec_mem = ExecMem::new();
        let mut turbo = TurboEngine::new();
        let (jit_fn, roots) = turbo
            .compile_chunk(&mut exec_mem, &vm, agg_idx)
            .expect("Turbo must compile aggregatePolymorphic!");
        for r in roots {
            vm.push_host_root(r);
        }
        vm.turbo_ic_bases_ptr = turbo.ic_bases_ptr();
        vm.jit_entries[agg_idx] = Some(jit_fn);
        vm.jit_tiers[agg_idx] = kodra_vm::JIT_TIER_TURBO;

        let agg_atom = vm.interner.intern("aggregatePolymorphic");
        let agg_fn = vm.get_global(agg_atom).unwrap();
        let events_atom = vm.interner.intern("__events");
        let events_val = vm.get_global(events_atom).unwrap();

        // Execute 20 passes (exact benchmark workload!) and verify exact parity + ZERO deopts!
        let t0 = Instant::now();
        let mut total_acc = 0.0f64;
        for _ in 0..20 {
            let res_obj = vm
                .call_value(agg_fn, Value::UNDEFINED, &[events_val])
                .expect("Turbo aggregatePolymorphic must succeed");
            let oid = res_obj.as_obj_id().unwrap();
            let g = vm.heap.get_own_prop(oid, vm.interner.intern("gross")).unwrap().as_number().unwrap();
            let w = vm.heap.get_own_prop(oid, vm.interner.intern("weighted")).unwrap().as_number().unwrap();
            let p = vm.heap.get_own_prop(oid, vm.interner.intern("prioritySum")).unwrap().as_number().unwrap();
            let pay = vm.heap.get_own_prop(oid, vm.interner.intern("payments")).unwrap().as_number().unwrap();
            let refu = vm.heap.get_own_prop(oid, vm.interner.intern("refunds")).unwrap().as_number().unwrap();
            let usg = vm.heap.get_own_prop(oid, vm.interner.intern("usages")).unwrap().as_number().unwrap();
            let pass_acc = g + w + p + pay - refu + usg;
            assert!(
                (pass_acc - expected_acc).abs() < 1e-6,
                "06_shapes parity mismatch: got {pass_acc}, expected {expected_acc}"
            );
            total_acc += pass_acc;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(total_acc.round() as i64, 84_912_544);
        assert_eq!(vm.jit_stats.jit_deopts, 0, "expected 0 deopts in 06_shapes!");
        eprintln!(
            "[TURBO PROOF] 06_shapes_polymorphic 20 passes: {:.2}ms (code={}B, deopts=0, acc={})",
            elapsed_ms,
            turbo.stats.total_code_bytes,
            total_acc.round() as i64
        );
    }
}

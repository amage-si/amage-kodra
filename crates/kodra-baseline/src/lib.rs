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
//! - Position-independent, VM-independent machine code backed by a per-VM contiguous `ChunkIcSlab`
//!   (addressed via `Rbp`), enabling process-wide [`SharedBaselinePool`] code sharing across pooled VMs.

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

use kodra_bytecode::{Chunk, ChunkCode};
use kodra_diag::JitTier;
use kodra_vm::{JitCompileOutcome, JitFn, Vm};
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// Lookup key identifying a VM-independent compiled Tier-1 Baseline artifact inside
/// [`SharedBaselinePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedBaselineKey {
    pub chunk_code_ptr: usize,
    pub chunk_idx: u32,
    pub chunk_base: u32,
    pub is_gen: bool,
    /// FNV-1a signature of any embedder-redirected `prop_ics` atoms (`0` when unmodified).
    pub prop_ic_atoms_sig: u64,
}

/// Atomic observability counters for [`SharedBaselinePool`].
#[derive(Debug, Default)]
pub struct SharedBaselineStats {
    pub compiles: AtomicUsize,
    pub hits: AtomicUsize,
    pub hydrated: AtomicUsize,
    pub dedup_races: AtomicUsize,
    pub code_bytes: AtomicUsize,
}

/// Snapshot of [`SharedBaselineStats`] values.
#[derive(Debug, Default, Clone, Copy)]
pub struct SharedBaselineStatsSnapshot {
    pub compiles: usize,
    pub hits: usize,
    pub hydrated: usize,
    pub dedup_races: usize,
    pub code_bytes: usize,
    pub entries: usize,
}

/// Immutable compiled Tier-1 Baseline machine code + IC slab template shared across VMs.
pub struct SharedBaselineChunk {
    /// Holds a strong reference to `ChunkCode` so `key.chunk_code_ptr` is 100% immune to pointer-ABA.
    _chunk_code: Arc<ChunkCode>,
    pub key: SharedBaselineKey,
    pub entry_ptr: usize,
    pub code_bytes: usize,
    pub has_ic_slab: bool,
    pub ic_template: Box<[u8]>,
    pub fused_ys_offsets: Box<[u32]>,
    /// Exact `(ic_idx, atom_id)` overrides for embedder-redirected `prop_ics` (empty when unmodified).
    pub prop_ic_overrides: Box<[(u32, u32)]>,
    /// Immutable `const_indices` arrays referenced by `StrSwitchCell.const_indices_ptr` inside
    /// `ic_template`; pinned on the heap for the full lifetime of this shared artifact.
    _str_switch_consts: Box<[Box<[u32]>]>,
    pub gen_num_regs: u16,
    pub gen_code_len: u32,
    pub gen_has_bailouts: bool,
    pub gen_has_yield_star: bool,
    pub gen_is_async: bool,
}

// SAFETY: `SharedBaselineChunk` is strictly immutable after construction; `entry_ptr` points into
// `SharedBaselinePool`'s `ExecMem` (which outlives every VM holding an `Arc<SharedBaselinePool>`),
// and `_str_switch_consts` holds heap-pinned slices whose addresses never move.
unsafe impl Send for SharedBaselineChunk {}
unsafe impl Sync for SharedBaselineChunk {}

/// Process-wide thread-safe Tier-1 Baseline code pool shared by VMs running the same bundle.
///
/// Field drop order is significant: `exec_mem` is declared BEFORE `entries` so executable slabs
/// unmap cleanly before immutable `StrSwitchCell` constant metadata drops (after all VMs drop).
pub struct SharedBaselinePool {
    #[cfg(all(target_arch = "x86_64", unix))]
    exec_mem: Arc<Mutex<exec_mem::ExecMem>>,
    entries: RwLock<FxHashMap<SharedBaselineKey, Arc<SharedBaselineChunk>>>,
    pub stats: SharedBaselineStats,
}

impl SharedBaselinePool {
    #[cfg(all(target_arch = "x86_64", unix))]
    pub fn with_exec_mem(exec_mem: Arc<Mutex<exec_mem::ExecMem>>) -> Self {
        Self {
            exec_mem,
            entries: RwLock::new(FxHashMap::default()),
            stats: SharedBaselineStats::default(),
        }
    }

    #[cfg(not(all(target_arch = "x86_64", unix)))]
    pub fn new_stub() -> Self {
        Self {
            entries: RwLock::new(FxHashMap::default()),
            stats: SharedBaselineStats::default(),
        }
    }

    #[inline]
    pub fn get(&self, key: &SharedBaselineKey) -> Option<Arc<SharedBaselineChunk>> {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        map.get(key).map(Arc::clone)
    }

    pub fn snapshot_entries(&self) -> Vec<Arc<SharedBaselineChunk>> {
        let map = self.entries.read().unwrap_or_else(|e| e.into_inner());
        map.values().map(Arc::clone).collect()
    }

    pub fn stats_snapshot(&self) -> SharedBaselineStatsSnapshot {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner()).len();
        SharedBaselineStatsSnapshot {
            compiles: self.stats.compiles.load(Ordering::Relaxed),
            hits: self.stats.hits.load(Ordering::Relaxed),
            hydrated: self.stats.hydrated.load(Ordering::Relaxed),
            dedup_races: self.stats.dedup_races.load(Ordering::Relaxed),
            code_bytes: self.stats.code_bytes.load(Ordering::Relaxed),
            entries,
        }
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn get_or_publish_normal(
        &self,
        key: SharedBaselineKey,
        chunk_code: Arc<ChunkCode>,
        prop_ic_overrides: Box<[(u32, u32)]>,
        assembled: compiler::AssembledBaselineChunk,
    ) -> Result<Arc<SharedBaselineChunk>, String> {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            if *existing.prop_ic_overrides == *prop_ic_overrides {
                self.stats.dedup_races.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(existing));
            }
            return Err("prop_ic_override_hash_collision".to_string());
        }
        let code_bytes = assembled.code.len();
        let entry_ptr = {
            let mut mem = self.exec_mem.lock().unwrap_or_else(|e| e.into_inner());
            mem.emit_code(&assembled.code)? as usize
        };
        let art = Arc::new(SharedBaselineChunk {
            _chunk_code: chunk_code,
            key,
            entry_ptr,
            code_bytes,
            has_ic_slab: assembled.has_ic_slab,
            ic_template: assembled.ic_template,
            fused_ys_offsets: assembled.fused_ys_offsets,
            prop_ic_overrides,
            _str_switch_consts: assembled.str_switch_consts,
            gen_num_regs: 0,
            gen_code_len: 0,
            gen_has_bailouts: false,
            gen_has_yield_star: false,
            gen_is_async: false,
        });
        map.insert(key, Arc::clone(&art));
        self.stats.compiles.fetch_add(1, Ordering::Relaxed);
        self.stats
            .code_bytes
            .fetch_add(code_bytes, Ordering::Relaxed);
        Ok(art)
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn get_or_publish_gen(
        &self,
        key: SharedBaselineKey,
        chunk_code: Arc<ChunkCode>,
        prop_ic_overrides: Box<[(u32, u32)]>,
        assembled: compiler::AssembledGenChunk,
    ) -> Result<Arc<SharedBaselineChunk>, String> {
        let mut map = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            if *existing.prop_ic_overrides == *prop_ic_overrides {
                self.stats.dedup_races.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(existing));
            }
            return Err("prop_ic_override_hash_collision".to_string());
        }
        let code_bytes = assembled.assembled.code.len();
        let entry_ptr = {
            let mut mem = self.exec_mem.lock().unwrap_or_else(|e| e.into_inner());
            mem.emit_code(&assembled.assembled.code)? as usize
        };
        let art = Arc::new(SharedBaselineChunk {
            _chunk_code: chunk_code,
            key,
            entry_ptr,
            code_bytes,
            has_ic_slab: assembled.assembled.has_ic_slab,
            ic_template: assembled.assembled.ic_template,
            fused_ys_offsets: assembled.assembled.fused_ys_offsets,
            prop_ic_overrides,
            _str_switch_consts: assembled.assembled.str_switch_consts,
            gen_num_regs: assembled.num_regs,
            gen_code_len: assembled.code_len,
            gen_has_bailouts: assembled.has_bailouts,
            gen_has_yield_star: assembled.has_yield_star,
            gen_is_async: assembled.is_async,
        });
        map.insert(key, Arc::clone(&art));
        self.stats.compiles.fetch_add(1, Ordering::Relaxed);
        self.stats
            .code_bytes
            .fetch_add(code_bytes, Ordering::Relaxed);
        Ok(art)
    }
}

/// Per-VM contiguous 8-byte-aligned IC slab store for Tier-1 Baseline (`Rbp = bases[chunk_idx]`).
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Default)]
struct BaselineIcStore {
    bases: Vec<*mut u8>,
    slabs: Vec<Option<Box<[u64]>>>,
    fused_ys_offsets: Vec<Box<[u32]>>,
    /// Replaced slabs parked until `jit_depth == 0` (`reclaim_retired_slabs` / `forget_chunks_from` / `Drop`).
    retired_slabs: Vec<Box<[u64]>>,
}

#[cfg(all(target_arch = "x86_64", unix))]
impl BaselineIcStore {
    #[inline]
    fn bases_ptr(&self) -> *const *mut u8 {
        if self.bases.is_empty() {
            std::ptr::null()
        } else {
            self.bases.as_ptr()
        }
    }

    fn install_slab(
        &mut self,
        chunk_idx: usize,
        has_ic_slab: bool,
        ic_template: &[u8],
        fused_ys_offsets: &[u32],
    ) {
        if !has_ic_slab {
            return;
        }
        let req = chunk_idx + 1;
        if self.bases.len() < req {
            self.bases.resize(req, std::ptr::null_mut());
            self.slabs.resize_with(req, || None);
            self.fused_ys_offsets.resize_with(req, || Box::new([]));
        }
        if let Some(old) = self.slabs[chunk_idx].take() {
            self.retired_slabs.push(old);
        }
        if ic_template.is_empty() {
            self.bases[chunk_idx] = std::ptr::null_mut();
        } else {
            let words = ic_template.len().div_ceil(8);
            let mut slab = vec![0u64; words].into_boxed_slice();
            let base = slab.as_mut_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(ic_template.as_ptr(), base, ic_template.len());
            }
            self.bases[chunk_idx] = base;
            self.slabs[chunk_idx] = Some(slab);
        }
        if !fused_ys_offsets.is_empty() {
            self.fused_ys_offsets[chunk_idx] = fused_ys_offsets.to_vec().into_boxed_slice();
        } else if !self.fused_ys_offsets[chunk_idx].is_empty() {
            self.fused_ys_offsets[chunk_idx] = Box::new([]);
        }
    }

    fn forget_chunks_from(&mut self, chunks_len: usize) {
        self.retired_slabs.clear();
        if self.bases.len() > chunks_len {
            self.bases.truncate(chunks_len);
            self.slabs.truncate(chunks_len);
            self.fused_ys_offsets.truncate(chunks_len);
        }
        for (cidx, offsets) in self.fused_ys_offsets.iter().enumerate() {
            if offsets.is_empty() {
                continue;
            }
            let base = self.bases[cidx];
            if base.is_null() {
                continue;
            }
            for &off in offsets.iter() {
                let cell = unsafe { &mut *(base.add(off as usize) as *mut helpers::FusedYsIcCell) };
                if cell.ic_valid_epoch != u64::MAX && (cell.child_chunk as usize) >= chunks_len {
                    *cell = helpers::FusedYsIcCell::EMPTY;
                }
            }
        }
    }

    fn reclaim_retired_slabs(&mut self) {
        self.retired_slabs.clear();
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
fn vm_ascii_sids_shareable(vm: &Vm) -> bool {
    vm.heap.strings.first().is_some_and(|s| s.is_empty())
        && vm
            .heap
            .ascii_char_sids
            .iter()
            .enumerate()
            .all(|(b, &sid)| sid == (b as u32) + 1)
}

#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
fn chunk_prop_ic_atoms_sig(chunk: &Chunk) -> u64 {
    if chunk.prop_ics.is_empty() {
        return 0;
    }
    let mut modified = false;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, (ic, &orig)) in chunk
        .prop_ics
        .iter()
        .zip(chunk.shared.prop_ic_atoms.iter())
        .enumerate()
    {
        if ic.atom != orig {
            modified = true;
            h ^= ((i as u64) << 32) | (ic.atom.0 as u64);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    if modified { h.max(1) } else { 0 }
}

#[cfg(all(target_arch = "x86_64", unix))]
fn chunk_prop_ic_overrides(chunk: &Chunk) -> Box<[(u32, u32)]> {
    if chunk.prop_ics.is_empty() {
        return Box::new([]);
    }
    let mut out = Vec::new();
    for (i, (ic, &orig)) in chunk
        .prop_ics
        .iter()
        .zip(chunk.shared.prop_ic_atoms.iter())
        .enumerate()
    {
        if ic.atom != orig {
            out.push((i as u32, ic.atom.0));
        }
    }
    out.into_boxed_slice()
}

#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
fn chunk_matches_prop_ic_overrides(chunk: &Chunk, overrides: &[(u32, u32)]) -> bool {
    if chunk.prop_ics.is_empty() {
        return overrides.is_empty();
    }
    let mut ov_idx = 0usize;
    for (i, (ic, &orig)) in chunk
        .prop_ics
        .iter()
        .zip(chunk.shared.prop_ic_atoms.iter())
        .enumerate()
    {
        if ic.atom != orig {
            match overrides.get(ov_idx) {
                Some(&(oi, oa)) if oi as usize == i && oa == ic.atom.0 => ov_idx += 1,
                _ => return false,
            }
        }
    }
    ov_idx == overrides.len()
}

#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
fn is_chunk_shareable_baseline(vm: &Vm, chunk_idx: usize) -> bool {
    if vm.is_request_chunk(chunk_idx) {
        return false;
    }
    let Some(ch) = vm.program.chunks.get(chunk_idx) else {
        return false;
    };
    Arc::strong_count(&ch.shared) >= 2 && vm_ascii_sids_shareable(vm)
}

/// Tier-1 direct native baseline JIT compiler.
///
/// Field drop order is significant:
/// 1. `gen_reg_tokens` unregisters generator entries from the global registry first.
/// 2. `exec_mem` unmaps private executable slabs and `shared_pool` drops the pool reference.
/// 3. `ic_store` and `owned_str_switch_consts` free VM-local IC slabs and metadata last.
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Default)]
pub struct BaselineJit {
    gen_reg_tokens: Vec<helpers::GenRegToken>,
    exec_mem: exec_mem::ExecMem,
    shared_pool: Option<Arc<SharedBaselinePool>>,
    scratch: compiler::CompileScratch,
    ic_store: BaselineIcStore,
    owned_str_switch_consts: Vec<Box<[u32]>>,
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
#[derive(Default)]
pub struct BaselineJit;

impl BaselineJit {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a `BaselineJit` backed by a process-wide [`SharedBaselinePool`].
    pub fn with_shared_pool(pool: Arc<SharedBaselinePool>) -> Self {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            Self {
                exec_mem: exec_mem::ExecMem::with_progressive_slabs(
                    64 * 1024,
                    exec_mem::MAX_EXEC_MEM_BYTES,
                ),
                shared_pool: Some(pool),
                ..Self::default()
            }
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = pool;
            Self::default()
        }
    }

    /// Raw pointer to this VM's per-chunk Baseline IC slab base pointer table (`bases[chunk_idx]`).
    #[inline]
    pub fn ic_bases_ptr(&self) -> *const *mut u8 {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.ic_store.bases_ptr()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            std::ptr::null()
        }
    }

    /// Returns `true` if the baseline native emitter is available on this host target.
    #[inline]
    pub fn is_supported(&self) -> bool {
        cfg!(all(target_arch = "x86_64", unix))
    }

    /// Reclaim any retired IC slabs safely once `vm.jit_depth == 0`.
    pub fn reclaim_retired_slabs(&mut self) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.ic_store.reclaim_retired_slabs();
        }
    }

    /// Hydrate this VM's `jit_entries` / `jit_gen_entries` and per-VM IC slabs directly from
    /// the attached [`SharedBaselinePool`] so cold VMs execute native x86-64 on Request #1.
    pub fn hydrate_from_shared_pool(&mut self, vm: &mut Vm) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let Some(pool) = self.shared_pool.as_ref().map(Arc::clone) else {
                return 0;
            };
            if !vm_ascii_sids_shareable(vm) {
                return 0;
            }
            let snapshot = pool.snapshot_entries();
            let mut hydrated = 0usize;
            for art in snapshot {
                let cidx = art.key.chunk_idx as usize;
                if cidx >= vm.program.chunks.len() || vm.is_request_chunk(cidx) {
                    continue;
                }
                let ch = &vm.program.chunks[cidx];
                if (Arc::as_ptr(&ch.shared) as usize) != art.key.chunk_code_ptr
                    || ch.chunk_base != art.key.chunk_base
                    || !chunk_matches_prop_ic_overrides(ch, &art.prop_ic_overrides)
                {
                    continue;
                }
                if art.key.is_gen {
                    if vm.has_jit_gen_entry(cidx) {
                        continue;
                    }
                    self.ic_store.install_slab(
                        cidx,
                        art.has_ic_slab,
                        &art.ic_template,
                        &art.fused_ys_offsets,
                    );
                    let func: BaselineGenFn =
                        unsafe { std::mem::transmute::<usize, BaselineGenFn>(art.entry_ptr) };
                    if !art.gen_is_async {
                        self.gen_reg_tokens.push(helpers::register_gen_entry(
                            vm,
                            cidx,
                            func,
                            art.gen_num_regs,
                            art.gen_has_yield_star,
                        ));
                    }
                    vm.install_hydrated_generator(cidx, func, art.gen_num_regs);
                    hydrated += 1;
                } else {
                    if vm.has_jit_entry(cidx) {
                        continue;
                    }
                    self.ic_store.install_slab(
                        cidx,
                        art.has_ic_slab,
                        &art.ic_template,
                        &art.fused_ys_offsets,
                    );
                    let func: JitFn =
                        unsafe { std::mem::transmute::<usize, JitFn>(art.entry_ptr) };
                    vm.install_hydrated_chunk(
                        cidx,
                        func,
                        kodra_vm::JIT_TIER_BASELINE,
                        None,
                        None,
                        None,
                        false,
                    );
                    hydrated += 1;
                }
            }
            if hydrated > 0 {
                pool.stats.hydrated.fetch_add(hydrated, Ordering::Relaxed);
            }
            hydrated
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = vm;
            0
        }
    }

    /// Compile `chunk_idx` into Tier-1 baseline machine code (`JitFn` ABI).
    pub fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            if let Some(pool) = self.shared_pool.as_ref().map(Arc::clone) {
                if is_chunk_shareable_baseline(vm, chunk_idx) {
                    let ch = &vm.program.chunks[chunk_idx];
                    let prop_ic_atoms_sig = chunk_prop_ic_atoms_sig(ch);
                    let key = SharedBaselineKey {
                        chunk_code_ptr: Arc::as_ptr(&ch.shared) as usize,
                        chunk_idx: chunk_idx as u32,
                        chunk_base: ch.chunk_base,
                        is_gen: false,
                        prop_ic_atoms_sig,
                    };
                    if let Some(art) = pool.get(&key) {
                        if chunk_matches_prop_ic_overrides(ch, &art.prop_ic_overrides) {
                            pool.stats.hits.fetch_add(1, Ordering::Relaxed);
                            self.ic_store.install_slab(
                                chunk_idx,
                                art.has_ic_slab,
                                &art.ic_template,
                                &art.fused_ys_offsets,
                            );
                            let func: JitFn =
                                unsafe { std::mem::transmute::<usize, JitFn>(art.entry_ptr) };
                            return JitCompileOutcome::Compiled {
                                func,
                                tier: JitTier::Baseline,
                            };
                        }
                    }
                    let assembled = match compiler::compile_chunk_to_bytes(
                        &mut self.scratch,
                        vm,
                        chunk_idx,
                    ) {
                        compiler::AssembleOutcome::Assembled(a) => a,
                        compiler::AssembleOutcome::Ineligible(r) => {
                            return JitCompileOutcome::Ineligible(r)
                        }
                        compiler::AssembleOutcome::Failed(m) => {
                            return JitCompileOutcome::Failed(m)
                        }
                    };
                    let overrides = if prop_ic_atoms_sig == 0 {
                        Box::new([])
                    } else {
                        chunk_prop_ic_overrides(ch)
                    };
                    let art = match pool.get_or_publish_normal(
                        key,
                        Arc::clone(&ch.shared),
                        overrides,
                        assembled,
                    ) {
                        Ok(a) => a,
                        Err(m) => return JitCompileOutcome::Failed(m),
                    };
                    self.ic_store.install_slab(
                        chunk_idx,
                        art.has_ic_slab,
                        &art.ic_template,
                        &art.fused_ys_offsets,
                    );
                    let func: JitFn =
                        unsafe { std::mem::transmute::<usize, JitFn>(art.entry_ptr) };
                    return JitCompileOutcome::Compiled {
                        func,
                        tier: JitTier::Baseline,
                    };
                }
            }

            let assembled =
                match compiler::compile_chunk_to_bytes(&mut self.scratch, vm, chunk_idx) {
                    compiler::AssembleOutcome::Assembled(a) => a,
                    compiler::AssembleOutcome::Ineligible(r) => {
                        return JitCompileOutcome::Ineligible(r)
                    }
                    compiler::AssembleOutcome::Failed(m) => return JitCompileOutcome::Failed(m),
                };
            let entry_ptr = match self.exec_mem.emit_code(&assembled.code) {
                Ok(p) => p,
                Err(msg) => return JitCompileOutcome::Failed(msg),
            };
            self.ic_store.install_slab(
                chunk_idx,
                assembled.has_ic_slab,
                &assembled.ic_template,
                &assembled.fused_ys_offsets,
            );
            self.owned_str_switch_consts
                .extend(assembled.str_switch_consts.into_vec());
            let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
            JitCompileOutcome::Compiled {
                func,
                tier: JitTier::Baseline,
            }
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
            self.ic_store.forget_chunks_from(chunks_len);
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let _ = chunks_len;
    }

    /// Compile synchronous generator `chunk_idx` into Tier-1 native machine code (`BaselineGenFn` ABI).
    pub fn compile_generator_chunk(
        &mut self,
        vm: &Vm,
        chunk_idx: usize,
    ) -> Result<BaselineGenCode, &'static str> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            if let Some(pool) = self.shared_pool.as_ref().map(Arc::clone) {
                if is_chunk_shareable_baseline(vm, chunk_idx) {
                    let ch = &vm.program.chunks[chunk_idx];
                    let prop_ic_atoms_sig = chunk_prop_ic_atoms_sig(ch);
                    let key = SharedBaselineKey {
                        chunk_code_ptr: Arc::as_ptr(&ch.shared) as usize,
                        chunk_idx: chunk_idx as u32,
                        chunk_base: ch.chunk_base,
                        is_gen: true,
                        prop_ic_atoms_sig,
                    };
                    if let Some(art) = pool.get(&key) {
                        if chunk_matches_prop_ic_overrides(ch, &art.prop_ic_overrides) {
                            pool.stats.hits.fetch_add(1, Ordering::Relaxed);
                            self.ic_store.install_slab(
                                chunk_idx,
                                art.has_ic_slab,
                                &art.ic_template,
                                &art.fused_ys_offsets,
                            );
                            let func: BaselineGenFn =
                                unsafe { std::mem::transmute::<usize, BaselineGenFn>(art.entry_ptr) };
                            if !art.gen_is_async {
                                self.gen_reg_tokens.push(helpers::register_gen_entry(
                                    vm,
                                    chunk_idx,
                                    func,
                                    art.gen_num_regs,
                                    art.gen_has_yield_star,
                                ));
                            }
                            return Ok(BaselineGenCode {
                                func,
                                num_regs: art.gen_num_regs,
                                code_len: art.gen_code_len,
                                has_bailouts: art.gen_has_bailouts,
                            });
                        }
                    }
                    let assembled =
                        gen_compiler::assemble_generator_chunk(&mut self.scratch, vm, chunk_idx)?;
                    let overrides = if prop_ic_atoms_sig == 0 {
                        Box::new([])
                    } else {
                        chunk_prop_ic_overrides(ch)
                    };
                    let art = pool
                        .get_or_publish_gen(key, Arc::clone(&ch.shared), overrides, assembled)
                        .map_err(|_| "gen_exec_mem_failed")?;
                    self.ic_store.install_slab(
                        chunk_idx,
                        art.has_ic_slab,
                        &art.ic_template,
                        &art.fused_ys_offsets,
                    );
                    let func: BaselineGenFn =
                        unsafe { std::mem::transmute::<usize, BaselineGenFn>(art.entry_ptr) };
                    if !art.gen_is_async {
                        self.gen_reg_tokens.push(helpers::register_gen_entry(
                            vm,
                            chunk_idx,
                            func,
                            art.gen_num_regs,
                            art.gen_has_yield_star,
                        ));
                    }
                    return Ok(BaselineGenCode {
                        func,
                        num_regs: art.gen_num_regs,
                        code_len: art.gen_code_len,
                        has_bailouts: art.gen_has_bailouts,
                    });
                }
            }

            let assembled =
                gen_compiler::assemble_generator_chunk(&mut self.scratch, vm, chunk_idx)?;
            let entry_ptr = self
                .exec_mem
                .emit_code(&assembled.assembled.code)
                .map_err(|_| "gen_exec_mem_failed")?;
            self.ic_store.install_slab(
                chunk_idx,
                assembled.assembled.has_ic_slab,
                &assembled.assembled.ic_template,
                &assembled.assembled.fused_ys_offsets,
            );
            self.owned_str_switch_consts
                .extend(assembled.assembled.str_switch_consts.into_vec());
            let func: BaselineGenFn =
                unsafe { std::mem::transmute::<*const u8, BaselineGenFn>(entry_ptr) };
            if !assembled.is_async {
                self.gen_reg_tokens.push(helpers::register_gen_entry(
                    vm,
                    chunk_idx,
                    func,
                    assembled.num_regs,
                    assembled.has_yield_star,
                ));
            }
            Ok(BaselineGenCode {
                func,
                num_regs: assembled.num_regs,
                code_len: assembled.code_len,
                has_bailouts: assembled.has_bailouts,
            })
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (vm, chunk_idx);
            Err("unsupported_arch")
        }
    }
}

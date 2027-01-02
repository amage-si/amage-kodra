//! First-Principles 2-Pass O(N) Register-Pinned Direct x86-64 Loop & Method Compiler (Zero Cranelift!).
//!
//! Compiles general loop-heavy and OO JS chunks (`acorn`, `marked`, `zod`, `superjson`,
//! `searchGiantTable`, `exploreSpotlight`, tight numeric/array/bitwise loops) directly into
//! native System V AMD64 machine code in `< 80 µs/chunk` (50×–100× faster than Cranelift!)
//! over `kodra_baseline::x64::Assembler` + `ExecMem`.
//!
//! ### Architecture
//! 1. **Pass 1 (`O(N)` Static Eligibility, Loop-Weighted Pinning & `Int32` Inference, `< 10 µs`)**:
//!    - Computes exact loop nesting depth via difference array over all backward jumps.
//!    - Ranks virtual registers by loop-weighted access frequency (`1×` / `16×` / `64×`) and pins
//!      the top 3 hottest registers directly into callee-saved `Rbp`, `R14`, `R15` (zero spills
//!      across C-ABI helpers and JS calls, zero Phi moves at control-flow merges!).
//!    - Proves `UnboxedI32` for sound bitwise / bounded-counter registers (1-instruction 32-bit
//!      ALU, zero untagging/retagging, zero tag checks on dense array/string indexing!).
//!    - Tracks internal `TAG_U48` (`0xFFFF_xxxx_xxxx_xxxx`, exact unsigned 48-bit integers up to
//!      `281_474_976_710_655`, 100% lossless in IEEE-754 `f64`) for loop accumulators/counters
//!      that overflow `i32` (such as `sum(1_000_000) = 499_999_500_000` or `i32::MAX + 1`),
//!      canonicalizing to IEEE-754 `f64` via hardware `cvtsi2sd` before any value escapes!
//! 2. **Pass 2 (`O(N)` Single-Pass Direct x86-64 Emission with Hot/Cold Splitting)**:
//!    - Warm monomorphic `GetProp`/`SetProp` direct 3-instruction inline fast paths + pinned
//!      4-way `LoopPropIcCell` (inline own, overflow own, prototype, negative, `TAG_STR` methods)
//!      + global `PropStubCache` + 2-way `LoopSetPropIcCell` (with GC `slot_len` transition).
//!    - Inline dense `Array` & ASCII `String` `GetElem`, `SetElem`, `GetLength` + 3-way object ICs.
//!    - Inline 2-way `LoopCallIcCell` for direct JS-to-JS calls + 15 direct native built-ins.
//!    - Full sandbox interrupt polling and transient GC safepoints (`JIT_GC_SAFEPOINT_BITS`) on
//!      every loop backedge with complete pinned-register flush & `TAG_U48` canonicalization.

#[cfg(all(target_arch = "x86_64", unix))]
use crate::bb_cse::{
    self, CseSlotOp, CseSlotPlan, KnownSlotKind, ShapeSplitRegion, StackIterPlan,
};
#[cfg(all(target_arch = "x86_64", unix))]
use crate::micro_inline::{
    self, CallerInlinePlan, InlineBranch, InlineGuard, InlinePlanConfig, InlineSitePlan,
    SroaAllocKind, MAX_INLINE_DEPTH,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_ast::{atoms, Atom};
use kodra_baseline::exec_mem::ExecMem;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_baseline::x64::{Assembler, Cc, Label, Reg, Xmm, ROUNDSD_CEIL, ROUNDSD_FLOOR, ROUNDSD_TRUNC};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_bytecode::{Chunk, Constant, Instr, Op, TsTypeHint};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_diag::JitTier;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::heap::{
    ArrayHeader, ClosureHeader, Heap, IterKind, JsObject, JsStr, NativeFnPtr, ObjKind,
    TypedArrayHeader, TypedArrayKind, UpvalueState, EMPTY_ARRAY_HEADER_ID, NO_OVERFLOW,
    OBJECTS_ARENA_FIXED_CAP, STR_INTERN_MAX_LEN, TA_FLAG_DETACHED_OR_RESIZABLE, TA_FLAG_IMMUTABLE,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_fastpaths::{
    jit_arr_join_fast, jit_array_is_array_fast, jit_array_pop_fast, jit_array_push1_fast,
    jit_construct_fill_ic_with_uv, jit_dv_get_float64_fast, jit_dv_get_int32_fast, jit_dv_get_uint16_fast,
    jit_dv_get_uint32_fast, jit_dv_set_float64_fast, jit_dv_set_int32_fast, jit_dv_set_uint16_fast,
    jit_dv_set_uint32_fast, jit_gc_finish_spill, jit_gc_safepoint_flush_cells,
    jit_gc_safepoint_flush_handlers, jit_gc_safepoint_prepare, jit_gc_unwind_call_prepare,
    jit_gc_unwind_prepare_from_site, jit_map_get_fast, jit_map_has_fast,
    jit_map_set_fast, jit_materialize_array_iter, jit_new_array_fast, jit_object_entries_fast,
    jit_object_keys_fast, jit_object_spread_fast, jit_parse_ascii_span_number,
    jit_reflect_own_keys_fast, jit_regexp_exec_fast,
    jit_regexp_test_fast, jit_set_add_fast, jit_set_has_fast, jit_str_char_at_fast,
    jit_str_char_code_at_method_fast, jit_str_ends_with_fast, jit_str_index_of_from_fast,
    jit_str_slice2_fast, jit_str_starts_with_pos_fast, jit_str_substring_fast,
    jit_str_to_lower_fast, jit_str_trim_fast, JIT_GC_SAFEPOINT_BITS,
};
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::jit_v06_helpers;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::shape::CanonicalShapeRecipe;
#[cfg(all(target_arch = "x86_64", unix))]
use kodra_vm::{
    jit_helpers, BundleSnapshotFp, ConstructIcCell, JitCmp2Fn, JitFn, JitFn1, JitOsrFn,
    PropStubEntry, Value, FLAG_ARGUMENTS, FLAG_FROZEN, FLAG_GC_FREE, FLAG_HAS_OWN_META,
    FLAG_IS_PROTO, FLAG_NON_EXTENSIBLE, FLAG_SEALED, INLINE_SLOTS, JIT_BAILOUT_BITS,
    JIT_ENTRY_FLAG_ASYNC_OR_GEN, JIT_ENTRY_FLAG_CLASS_CTOR, JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL,
    JIT_ENTRY_FLAG_STRICT_OR_ARROW, JIT_EXCEPTION_BITS, JIT_TIER_OPT, PROP_STUB_CACHE_MASK,
    PROP_STUB_HASH_MULT, PROP_STUB_MISSING, TAG_INT, TAG_OBJ, TAG_PRIM, TAG_STR,
    VM_ARRAY_ITER_CLEAN_EPOCH_OFF, VM_ARRAY_SHAPE_ID_OFF, VM_ASCII_CHAR_SIDS_PTR_OFF,
    VM_LOOP_IC_BASES_PTR_OFF, VM_SET_PROP_STUB_PTR_OFF, VM_SET_STR_ELEM_STUB_PTR_OFF,
    VM_STR_ELEM_STUB_PTR_OFF, VM_TYPED_ARRAY_HEADERS_LEN_OFF, VM_TYPED_ARRAY_HEADERS_PTR_OFF,
};
#[cfg(all(target_arch = "x86_64", unix))]
#[allow(unused_imports)]
use kodra_vm::{
    DataViewHeader, DV_FLAG_DETACHED_OR_RESIZABLE, DV_FLAG_IMMUTABLE,
    VM_DATA_VIEW_HEADERS_LEN_OFF, VM_DATA_VIEW_HEADERS_PTR_OFF, VM_DIRTY_CARDS_PTR_OFF,
    VM_GC_BAILOUT_PREPARED_OFF, VM_JIT_GEN_ENTRIES_LEN_OFF, VM_JIT_GEN_ENTRIES_PTR_OFF,
    VM_NURSERY_CUR_OFF, VM_NURSERY_END_OFF,
};
use kodra_vm::{JitCompileOutcome, Vm};
#[cfg(all(target_arch = "x86_64", unix))]
use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(all(target_arch = "x86_64", unix))]
use std::sync::RwLock;

/// Full compiled entry points for a single `loop_compiler` chunk sharing one `ExecMem` allocation.
#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Clone, Copy)]
pub struct CompiledLoopEntry {
    pub func: JitFn,
    pub fn1: Option<JitFn1>,
    pub cmp2: Option<JitCmp2Fn>,
    pub osr_fn: Option<JitOsrFn>,
}

/// Observability counters for [`SharedLoopPool`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SharedLoopStatsSnapshot {
    pub entries: usize,
    pub compiles: usize,
    pub hits: usize,
    pub hydrated: usize,
    pub dedup_races: usize,
    pub code_bytes: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SharedLoopKey {
    fp: BundleSnapshotFp,
    chunk_code_ptr: usize,
    chunk_idx: u32,
    emit_tier3_check: bool,
}

/// Process-wide, thread-safe (`Send + Sync`) Tier-2 Loop Compiler machine-code pool shared across
/// pooled VMs that share the same immutable [`BundleSnapshotFp`] & `Arc<ChunkCode>`.
pub struct SharedLoopPool {
    #[cfg(all(target_arch = "x86_64", unix))]
    exec_mem: Arc<Mutex<ExecMem>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    entries: RwLock<FxHashMap<SharedLoopKey, Arc<x64_impl::SharedLoopChunk>>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    by_fp: RwLock<FxHashMap<BundleSnapshotFp, Vec<Arc<x64_impl::SharedLoopChunk>>>>,
    compiles: AtomicUsize,
    hits: AtomicUsize,
    hydrated: AtomicUsize,
    dedup_races: AtomicUsize,
    code_bytes: AtomicUsize,
}

impl SharedLoopPool {
    pub fn with_exec_mem(exec_mem: Arc<Mutex<ExecMem>>) -> Self {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let _ = exec_mem;
        Self {
            #[cfg(all(target_arch = "x86_64", unix))]
            exec_mem,
            #[cfg(all(target_arch = "x86_64", unix))]
            entries: RwLock::new(FxHashMap::default()),
            #[cfg(all(target_arch = "x86_64", unix))]
            by_fp: RwLock::new(FxHashMap::default()),
            compiles: AtomicUsize::new(0),
            hits: AtomicUsize::new(0),
            hydrated: AtomicUsize::new(0),
            dedup_races: AtomicUsize::new(0),
            code_bytes: AtomicUsize::new(0),
        }
    }

    pub fn stats_snapshot(&self) -> SharedLoopStatsSnapshot {
        #[cfg(all(target_arch = "x86_64", unix))]
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner()).len();
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let entries = 0;
        SharedLoopStatsSnapshot {
            entries,
            compiles: self.compiles.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            hydrated: self.hydrated.load(Ordering::Relaxed),
            dedup_races: self.dedup_races.load(Ordering::Relaxed),
            code_bytes: self.code_bytes.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn compiles_count(&self) -> usize {
        self.compiles.load(Ordering::Relaxed)
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn lookup(&self, key: &SharedLoopKey) -> Option<Arc<x64_impl::SharedLoopChunk>> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let found = guard.get(key).cloned();
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn insert_or_get(
        &self,
        key: SharedLoopKey,
        code: &[u8],
        osr_off: Option<usize>,
        fn1_off: Option<usize>,
        cmp2_off: Option<usize>,
        chunk_code: Arc<kodra_bytecode::ChunkCode>,
        slab_layout: x64_impl::LoopIcSlabLayout,
        cse_descs: Box<[x64_impl::CseGroupDesc]>,
        inline_reqs: Box<[x64_impl::InlineShapeReq]>,
    ) -> Result<(Arc<x64_impl::SharedLoopChunk>, bool), &'static str> {
        // Fast check under write lock before emitting into shared ExecMem (avoids duplicate RWX bytes).
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard.get(&key) {
                self.dedup_races.fetch_add(1, Ordering::Relaxed);
                return Ok((Arc::clone(existing), false));
            }
        }
        let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = entries.get(&key) {
            self.dedup_races.fetch_add(1, Ordering::Relaxed);
            return Ok((Arc::clone(existing), false));
        }
        let entry_ptr = {
            let mut mem = self.exec_mem.lock().unwrap_or_else(|e| e.into_inner());
            mem.emit_code(code).map_err(|_| "shared_exec_mem_full")?
        };
        let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
        let osr_fn: Option<JitOsrFn> = osr_off.map(|off| unsafe {
            std::mem::transmute::<*const u8, JitOsrFn>(entry_ptr.add(off))
        });
        let fn1: Option<JitFn1> = fn1_off.map(|off| unsafe {
            std::mem::transmute::<*const u8, JitFn1>(entry_ptr.add(off))
        });
        let cmp2: Option<JitCmp2Fn> = cmp2_off.map(|off| unsafe {
            std::mem::transmute::<*const u8, JitCmp2Fn>(entry_ptr.add(off))
        });
        let shared = Arc::new(x64_impl::SharedLoopChunk {
            _exec_mem: Arc::clone(&self.exec_mem),
            _chunk_code: chunk_code,
            chunk_idx: key.chunk_idx,
            emit_tier3_check: key.emit_tier3_check,
            func,
            fn1,
            cmp2,
            osr_fn,
            code_bytes: code.len(),
            slab_layout,
            cse_descs,
            inline_reqs,
        });
        entries.insert(key, Arc::clone(&shared));
        drop(entries);
        self.by_fp
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key.fp)
            .or_default()
            .push(Arc::clone(&shared));
        self.compiles.fetch_add(1, Ordering::Relaxed);
        self.code_bytes.fetch_add(code.len(), Ordering::Relaxed);
        Ok((shared, true))
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn entries_for_fp(&self, fp: BundleSnapshotFp) -> Vec<Arc<x64_impl::SharedLoopChunk>> {
        self.by_fp
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&fp)
            .cloned()
            .unwrap_or_default()
    }

    #[cfg(all(target_arch = "x86_64", unix))]
    fn record_hydrated(&self, count: usize) {
        if count > 0 {
            self.hydrated.fetch_add(count, Ordering::Relaxed);
        }
    }
}

// ============================================================================
// Owned Runtime IC State (MUST be dropped AFTER `ExecMem`!)
// ============================================================================

/// Owned runtime inline-cache cell pools for functions compiled by the Loop Compiler.
///
/// Field/drop order invariant: the caller's `ExecMem` must be dropped BEFORE `LoopCompilerState`
/// so no executable code can dereference pinned IC cells after they are freed.
#[derive(Default)]
pub struct LoopCompilerState {
    /// Per-chunk contiguous VM-local IC slabs (`vm.loop_ic_bases_ptr[chunk_idx]`).
    #[cfg(all(target_arch = "x86_64", unix))]
    ic_store: x64_impl::LoopIcStore,
    /// Optional process-wide shared Tier-2 machine-code pool.
    #[cfg(all(target_arch = "x86_64", unix))]
    shared_pool: Option<Arc<SharedLoopPool>>,
    /// Retained shared compiled chunks keeping their `ExecMem`, `ChunkCode`, `CseGroupDesc`,
    /// and `InlineShapeReq` allocations alive for the VM's lifetime.
    #[cfg(all(target_arch = "x86_64", unix))]
    adopted_shared: Vec<Arc<x64_impl::SharedLoopChunk>>,
    /// Cached compiled chunks (keyed by `chunk_idx`) so OSR & Tier-2 share one `ExecMem` image.
    #[cfg(all(target_arch = "x86_64", unix))]
    compiled_chunks: FxHashMap<usize, CompiledLoopEntry>,
    /// Cached `(chunk_idx, header_pc) -> JitOsrFn` OSR entry points.
    #[cfg(all(target_arch = "x86_64", unix))]
    osr_entries: FxHashMap<(usize, usize), JitOsrFn>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_fn1: Option<JitFn1>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_cmp2: Option<JitCmp2Fn>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_compiled_osr: Option<JitOsrFn>,
    #[cfg(all(target_arch = "x86_64", unix))]
    last_osr_entry: Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)>,
    #[cfg(all(target_arch = "x86_64", unix))]
    cold_thunks: x64_impl::ColdThunkCache,
    /// Cached per-`(callee_chunk_idx, arg_f64_mask)` local hints for micro-inlining
    /// (cleared for chunks `>= chunks_len` in `forget_chunks_from`).
    #[cfg(all(target_arch = "x86_64", unix))]
    callee_hints_cache: FxHashMap<(usize, u8), std::rc::Rc<x64_impl::CalleeLocalHints>>,
}

impl LoopCompilerState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_shared_pool(pool: Arc<SharedLoopPool>) -> Self {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let _ = pool;
        Self {
            #[cfg(all(target_arch = "x86_64", unix))]
            shared_pool: Some(pool),
            ..Self::default()
        }
    }

    /// Raw pointer to the per-VM `chunk_idx -> slab_base` array mirrored into `Vm::loop_ic_bases_ptr`.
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

    /// Raw pointers to the 3 VM-local stub caches (`set_prop`, `str_elem`, `set_str_elem`)
    /// mirrored onto `Vm` for process-wide shared cold IC thunks.
    #[inline]
    pub fn stub_ptrs(&self) -> (*mut u8, *mut u8, *mut u8) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.cold_thunks.stub_ptrs()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
        }
    }

    /// Mirror this state's IC-bases and stub-cache pointers directly onto `vm` (useful for
    /// standalone tests and dynamic `apex_trampoline_slow` Tier-2 promotion).
    #[inline]
    pub fn sync_to_vm(&self, vm: &mut Vm) {
        vm.loop_ic_bases_ptr = self.ic_bases_ptr();
        let (p_set, p_str, p_set_str) = self.stub_ptrs();
        vm.set_prop_stub_ptr = p_set;
        vm.str_elem_stub_ptr = p_str;
        vm.set_str_elem_stub_ptr = p_set_str;
    }

    /// Drop retired slabs at a quiescence point (`jit_depth == 0`).
    #[inline]
    pub fn reclaim_retired_slabs(&mut self) {
        #[cfg(all(target_arch = "x86_64", unix))]
        self.ic_store.reclaim_retired();
    }

    /// Eagerly hydrate this VM with already-compiled Tier-2 Loop chunks from the attached
    /// [`SharedLoopPool`] matching `vm.base_snapshot_fp()` and `vm.last_ckpt_fp()` (skipping
    /// chunks already hydrated at a higher tier such as Tier-3 Turbo!).
    pub fn hydrate_from_shared_pool(&mut self, vm: &mut Vm) -> usize {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = vm;
            0
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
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
            let mut stub_ready = false;
            let mut hydrated = 0usize;
            for fp in candidate_fps[..n_fps].iter().flatten().copied() {
                let entries = pool.entries_for_fp(fp);
                if entries.is_empty() {
                    continue;
                }
                if !stub_ready {
                    // Ensure the 3 per-VM stub caches exist BEFORE any hydrated code can call global thunks!
                    let _ = self.cold_thunks.ensure_stub_caches();
                    stub_ready = true;
                }
                for shared in entries {
                    let cidx = shared.chunk_idx as usize;
                    let Some(ch) = vm.program.chunks.get(cidx) else {
                        continue;
                    };
                    // Verify exact bytecode chunk identity (shared Arc pointer match).
                    if !Arc::ptr_eq(&ch.shared, &shared._chunk_code) {
                        continue;
                    }
                    // Respect higher-or-equal tier hydration (Tier-2 Opt / Tier-3 Turbo / Rejected)
                    // while allowing Tier-1 Baseline entries to upgrade cleanly to Tier-2 Loop!
                    if vm.jit_tier(cidx) >= kodra_vm::JIT_TIER_OPT {
                        continue;
                    }
                    if self.compiled_chunks.contains_key(&cidx) {
                        continue;
                    }
                    let slab = x64_impl::LoopIcSlab::instantiate_shared_mut(
                        &shared.slab_layout,
                        vm,
                        &shared.cse_descs,
                        &shared.inline_reqs,
                    );
                    if shared.slab_layout.has_slab() {
                        self.ic_store.install(cidx, slab);
                    }
                    self.compiled_chunks.insert(
                        cidx,
                        CompiledLoopEntry {
                            func: shared.func,
                            fn1: shared.fn1,
                            cmp2: shared.cmp2,
                            osr_fn: shared.osr_fn,
                        },
                    );
                    let fast1 = if shared.emit_tier3_check {
                        None
                    } else {
                        shared.fn1
                    };
                    let osr = shared.osr_fn.map(|f| (0usize, f));
                    vm.install_hydrated_chunk(
                        cidx,
                        shared.func,
                        JIT_TIER_OPT,
                        fast1,
                        shared.cmp2,
                        osr,
                        shared.emit_tier3_check,
                    );
                    self.adopted_shared.push(shared);
                    hydrated += 1;
                }
            }
            if hydrated > 0 {
                pool.record_hydrated(hydrated);
                self.sync_to_vm(vm);
            }
            hydrated
        }
    }

    /// Take the optional `(JitFn1, JitCmp2Fn)` fast entries emitted by the most recent
    /// `compile_chunk` call.
    pub fn take_last_fast_entries(&mut self) -> (Option<kodra_vm::JitFn1>, Option<kodra_vm::JitCmp2Fn>) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            (self.last_fn1.take(), self.last_cmp2.take())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            (None, None)
        }
    }

    /// Take the optional `JitOsrFn` emitted alongside the most recent `compile_chunk` call.
    pub fn take_last_compiled_osr(&mut self) -> Option<kodra_vm::JitOsrFn> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_compiled_osr.take()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            None
        }
    }

    /// Compile `chunk_idx` using the 2-pass O(N) register-pinned direct x86-64 compiler.
    pub fn compile_chunk(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
    ) -> JitCompileOutcome {
        self.compile_chunk_with_tier3_check(exec_mem, vm, chunk_idx, false)
    }

    /// Compile `chunk_idx` to Tier-2, optionally emitting a 5-instruction prologue countdown
    /// (`vm.jit_tier_counters_ptr[chunk_idx]`) for steady-state Tier-2 -> Tier-3 promotion.
    pub fn compile_chunk_with_tier3_check(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
        emit_tier3_check: bool,
    ) -> JitCompileOutcome {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (exec_mem, vm, chunk_idx, emit_tier3_check);
            JitCompileOutcome::Ineligible("unsupported_arch")
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_fn1 = None;
            self.last_cmp2 = None;
            self.last_compiled_osr = None;
            if let Some(entry) = self.compiled_chunks.get(&chunk_idx).copied() {
                self.last_fn1 = entry.fn1;
                self.last_cmp2 = entry.cmp2;
                self.last_compiled_osr = entry.osr_fn;
                return JitCompileOutcome::Compiled {
                    func: entry.func,
                    tier: JitTier::BoxedOpt,
                };
            }
            self.compile_chunk_x64(exec_mem, vm, chunk_idx, emit_tier3_check)
        }
    }

    /// Take the optional `(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)` entry from the most recent
    /// `compile_chunk_osr` call so `Vm::try_osr_enter_cold` can install `jit_entries[chunk_idx]`
    /// immediately for Call #2+ without ever falling back to `invoke_jit_osr_entry0`!
    pub fn take_last_osr_entry(&mut self) -> Option<(JitFn, Option<JitFn1>, Option<JitCmp2Fn>)> {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_osr_entry.take()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            None
        }
    }

    /// O(1) OSR compilation/lookup for `chunk_idx` at loop header `osr_pc`.
    /// Reuses an already-compiled `LoopCompiler` chunk's embedded `JitOsrFn` stub when present,
    /// or compiles the chunk once into `exec_mem` with all loop headers wired into the same stub.
    pub fn compile_chunk_osr(
        &mut self,
        exec_mem: &mut ExecMem,
        vm: &Vm,
        chunk_idx: usize,
        osr_pc: usize,
    ) -> Option<kodra_vm::JitOsrFn> {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (exec_mem, vm, chunk_idx, osr_pc);
            None
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.last_osr_entry = None;
            if let Some(&cached) = self.osr_entries.get(&(chunk_idx, osr_pc)) {
                if let Some(entry) = self.compiled_chunks.get(&chunk_idx).copied() {
                    self.last_osr_entry = Some((entry.func, entry.fn1, entry.cmp2));
                }
                return Some(cached);
            }
            if !self.compiled_chunks.contains_key(&chunk_idx) {
                match self.compile_chunk_x64(exec_mem, vm, chunk_idx, false) {
                    JitCompileOutcome::Compiled { .. } => {}
                    _ => return None,
                }
            }
            let entry = self.compiled_chunks.get(&chunk_idx).copied()?;
            let osr_fn = entry.osr_fn?;
            self.last_osr_entry = Some((entry.func, entry.fn1, entry.cmp2));
            self.osr_entries.insert((chunk_idx, osr_pc), osr_fn);
            Some(osr_fn)
        }
    }

    /// Forget code compiled for chunks `>= chunks_len`, whose indices now belong to other sources.
    pub fn forget_chunks_from(&mut self, chunks_len: usize) {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = chunks_len;
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.compiled_chunks.retain(|&c, _| c < chunks_len);
            self.osr_entries.retain(|&(c, _), _| c < chunks_len);
            self.callee_hints_cache.retain(|&(c, _), _| c < chunks_len);
            self.ic_store.forget_chunks_from(chunks_len);
        }
    }

    /// Scrub any IC entries referencing objects `>= obj_wm` or strings `>= str_wm` after
    /// `Vm::restore_request_checkpoint`, keeping all compiled x86-64 code and pre-checkpoint
    /// ICs 100% hot across same-lineage requests. If `!prefix_intact && obj_wm == 0` (checkpoint
    /// lineage switched), evict compiled chunks so dynamic `ckpt_base_proto_epoch` guards never
    /// outlive their checkpoint.
    pub fn evict_above_watermarks_ex(
        &mut self,
        obj_wm: usize,
        str_wm: usize,
        prefix_intact: bool,
    ) -> Vec<usize> {
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            let _ = (obj_wm, str_wm, prefix_intact);
            Vec::new()
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            if let Some(cache) = self.cold_thunks.set_stub_cache.as_deref_mut() {
                cache.fill(x64_impl::SetPropStubEntry::EMPTY);
            }
            if let Some(cache) = self.cold_thunks.str_elem_stub_cache.as_deref_mut() {
                cache.fill(x64_impl::StrElemStubEntry::EMPTY);
            }
            if let Some(cache) = self.cold_thunks.set_str_elem_stub_cache.as_deref_mut() {
                cache.fill(x64_impl::SetStrElemStubEntry::EMPTY);
            }
            if !prefix_intact && obj_wm == 0 {
                let evicted: Vec<usize> = self.compiled_chunks.keys().copied().collect();
                self.forget_chunks_from(0);
                return evicted;
            }
            self.ic_store.evict_above_watermarks(obj_wm, str_wm);
            Vec::new()
        }
    }

    pub fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) {
        let _ = self.evict_above_watermarks_ex(obj_wm, str_wm, true);
    }
}

// ============================================================================
// x86-64 Implementation
// ============================================================================

#[cfg(all(target_arch = "x86_64", unix))]
mod x64_impl {
    use super::*;

    // ---- Compile-time ABI layout verification ----

    const VM_OBJECTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, objects_ptr) as i32;
    const VM_GLOBAL_SLOTS_PTR_OFF: i32 = std::mem::offset_of!(Vm, global_slots_ptr) as i32;
    const VM_ARRAY_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, array_headers_ptr) as i32;
    const VM_GLOBAL_SLOTS_LEN_OFF: i32 = std::mem::offset_of!(Vm, global_slots_len) as i32;
    const VM_OVERFLOW_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, overflow_headers_ptr) as i32;
    const VM_PROTO_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, proto_epoch) as i32;
    const VM_CKPT_BASE_PROTO_EPOCH_OFF: i32 =
        std::mem::offset_of!(Vm, ckpt_base_proto_epoch) as i32;
    const VM_JIT_ENTRIES_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_ptr) as i32;
    const VM_JIT_ENTRIES_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_entries_len) as i32;
    const VM_JIT_CLOSURE_OBJ_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_obj) as i32;
    const VM_JIT_CLOSURE_UV_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_closure_uv_ptr) as i32;
    const VM_UPVALUES_PTR_OFF: i32 = std::mem::offset_of!(Vm, upvalues_ptr) as i32;
    const VM_CLOSURE_HEADERS_PTR_OFF: i32 = std::mem::offset_of!(Vm, closure_headers_ptr) as i32;
    const VM_REGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, regs_ptr) as i32;
    const VM_JIT_DEPTH_OFF: i32 = std::mem::offset_of!(Vm, jit_depth) as i32;
    const VM_EFFECTIVE_MAX_CALL_DEPTH_OFF: i32 =
        std::mem::offset_of!(Vm, effective_max_call_depth) as i32;
    const VM_INTERRUPT_WORD_PTR_OFF: i32 = std::mem::offset_of!(Vm, interrupt_word_ptr) as i32;
    const VM_GC_REQUESTED_OFF: i32 = std::mem::offset_of!(Vm, gc_requested) as i32;
    const VM_JIT_ENTRY_FLAGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_entry_flags_ptr) as i32;
    const VM_JIT_TIER_COUNTERS_PTR_OFF: i32 =
        std::mem::offset_of!(Vm, jit_tier_counters_ptr) as i32;
    const VM_TOTAL_GC_RUNS_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, total_gc_runs)) as i32;
    const VM_JIT_FREE_BUF_PTR_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_ptr) as i32;
    const VM_JIT_FREE_BUF_LEN_OFF: i32 = std::mem::offset_of!(Vm, jit_free_buf_len) as i32;
    const VM_CURRENT_NEW_TARGET_OFF: i32 = std::mem::offset_of!(Vm, current_new_target) as i32;
    const VM_TYPEOF_STR_BITS_OFF: i32 = std::mem::offset_of!(Vm, typeof_str_bits) as i32;
    const VM_STRINGS_PTR_OFF: i32 = std::mem::offset_of!(Vm, strings_ptr) as i32;
    const VM_HAS_SPARSE_ARRAYS_OFF: i32 = std::mem::offset_of!(Vm, has_sparse_arrays) as i32;
    const VM_ARRAY_OR_OBJ_PROTO_HAS_ACCESSOR_OFF: i32 =
        std::mem::offset_of!(Vm, array_or_obj_proto_has_accessor) as i32;
    const _: () = assert!(std::mem::size_of::<bool>() == 1);
    const VM_IC_VALID_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, ic_valid_epoch) as i32;
    const VM_PROP_STUB_CACHE_PTR_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_cache_ptr) as i32;
    const VM_PROP_STUB_EPOCH_OFF: i32 = std::mem::offset_of!(Vm, prop_stub_epoch) as i32;
    const VM_PLAIN_ROOT_SHAPE_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, plain_root_shape)) as i32;
    const VM_ARRAY_ROOT_SHAPE_OFF: i32 =
        (std::mem::offset_of!(Vm, heap) + std::mem::offset_of!(Heap, array_root_shape)) as i32;

    const _: () = assert!(VM_OBJECTS_PTR_OFF == 0);
    const _: () = assert!(std::mem::offset_of!(Vm, objects_len) == 8);
    const _: () = assert!(std::mem::offset_of!(Vm, pending_exception_bits) == 16);
    const _: () = assert!(VM_GLOBAL_SLOTS_PTR_OFF == 24);
    const _: () = assert!(VM_ARRAY_HEADERS_PTR_OFF == 32);
    const _: () = assert!(VM_GLOBAL_SLOTS_LEN_OFF == 40);
    const _: () = assert!(VM_OVERFLOW_HEADERS_PTR_OFF == 48);
    const _: () = assert!(VM_PROTO_EPOCH_OFF == 56);
    const _: () = assert!(VM_JIT_ENTRIES_PTR_OFF == 64);
    const _: () = assert!(VM_JIT_ENTRIES_LEN_OFF == 72);

    const _: () = assert!(std::mem::size_of::<JsObject>() == 64);
    const _: () = assert!(std::mem::offset_of!(JsObject, shape) == 0);
    const _: () = assert!(std::mem::offset_of!(JsObject, kind) == 4);
    const _: () = assert!(std::mem::offset_of!(JsObject, flags) == 5);
    const _: () = assert!(std::mem::offset_of!(JsObject, slot_len) == 6);
    const _: () = assert!(std::mem::offset_of!(JsObject, extra) == 8);
    const _: () = assert!(std::mem::offset_of!(JsObject, overflow) == 12);
    const _: () = assert!(std::mem::offset_of!(JsObject, inline_slots) == 16);
    const _: () = assert!(ObjKind::Plain as u8 == 0);
    const _: () = assert!(ObjKind::Array as u8 == 1);
    const _: () = assert!(ObjKind::Closure as u8 == 2);
    const _: () = assert!(ObjKind::NativeFn as u8 == 3);
    const _: () = assert!(ObjKind::BoundFn as u8 == 4);
    const _: () = assert!(ObjKind::Map as u8 == 5);
    const _: () = assert!(ObjKind::Set as u8 == 6);
    const _: () = assert!(ObjKind::RegExp as u8 == 8);
    const _: () = assert!(ObjKind::TypedArray as u8 == 14);
    const _: () = assert!(ObjKind::Proxy as u8 == 16);
    const _: () = assert!(ObjKind::ModuleNamespace as u8 == 20);
    const _: () = assert!(EMPTY_ARRAY_HEADER_ID == 0);

    const _: () = assert!(std::mem::size_of::<TypedArrayHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, len) == 8);
    const _: () = assert!(std::mem::offset_of!(TypedArrayHeader, kind_flags) == 12);
    const _: () = assert!(TypedArrayKind::Int8 as u8 == 0);
    const _: () = assert!(TypedArrayKind::Uint8 as u8 == 1);
    const _: () = assert!(TypedArrayKind::Uint8Clamped as u8 == 2);
    const _: () = assert!(TypedArrayKind::Int16 as u8 == 3);
    const _: () = assert!(TypedArrayKind::Uint16 as u8 == 4);
    const _: () = assert!(TypedArrayKind::Int32 as u8 == 5);
    const _: () = assert!(TypedArrayKind::Uint32 as u8 == 6);
    const _: () = assert!(TypedArrayKind::Float16 as u8 == 7);
    const _: () = assert!(TypedArrayKind::Float32 as u8 == 8);
    const _: () = assert!(TypedArrayKind::Float64 as u8 == 9);

    const _: () = assert!(std::mem::size_of::<ClosureHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(ClosureHeader, chunk_idx) == 0);
    const _: () = assert!(std::mem::offset_of!(ClosureHeader, uv_ptr) == 8);

    const _: () = assert!(std::mem::size_of::<ArrayHeader>() == 16);
    const _: () = assert!(std::mem::offset_of!(ArrayHeader, ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(ArrayHeader, len) == 8);

    const _: () = assert!(std::mem::size_of::<UpvalueState>() == 16);
    const _: () = assert!(std::mem::size_of::<JsStr>() == 24);

    const _: () = assert!(std::mem::size_of::<PropStubEntry>() == 16);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, shape_id) == 0);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, atom_id) == 4);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, enc) == 8);
    const _: () = assert!(std::mem::offset_of!(PropStubEntry, proto_oid) == 12);

    const _: () = assert!(std::mem::size_of::<ConstructIcCell>() == 24);

    const INVALID_OBJ: u32 = u32::MAX;
    const FLAG_IS_ITERATOR: u8 = 1 << 6;

    const TAG_INT_HI: i32 = 0xfff9;
    const TAG_PRIM_HI: i32 = 0xfffa;
    const TAG_STR_HI: i32 = 0xfffb;
    const TAG_OBJ_HI: i32 = 0xfffc;
    const TAG_SYM_HI: i32 = 0xfffd;
    const TAG_BIGINT_HI: i32 = 0xfffe;
    /// Internal-only tag for exact unsigned 48-bit integers (`2^31 .. 2^48 - 1`) kept in-frame so
    /// loops accumulating past `i32::MAX` (e.g. `sum(1_000_000)` or `i32::MAX + 1`) stay 100%
    /// register-native with zero C-ABI calls and canonicalize to exact `f64` via `cvtsi2sd` before
    /// any value escapes. Never collides with any valid JS `Value` (`<= 0xFFFE_...`).
    const TAG_U48_HI: i32 = 0xffff;
    const TAG_U48: u64 = 0xffff_0000_0000_0000;

    const SET_PROP_FORBIDDEN_FLAGS: u8 =
        FLAG_IS_PROTO | FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN | FLAG_ARGUMENTS;
    const SET_PROP_KIND_FLAGS_MASK: u32 = ((SET_PROP_FORBIDDEN_FLAGS as u32) << 8) | 0x00FF;
    /// Read-only `GetElem` string-key IC mask: allows `FLAG_HAS_OWN_META` (non-writable/non-enum
    /// data props, ESM `env_oid`) while `loop_get_str_elem_fill_ic` verifies per-atom
    /// `!sh.may_have_own_accessor(atom)` + `slot != Value::EMPTY`!
    const GET_PROP_KIND_FLAGS_MASK: u32 = 0x00FF;
    const SET_ELEM_FORBIDDEN_FLAGS: u8 =
        FLAG_FROZEN | FLAG_SEALED | FLAG_NON_EXTENSIBLE | FLAG_HAS_OWN_META;

    #[allow(dead_code)]
    const CALL_IC_FLAG_JS_SAFE_THIS: u32 = 0;
    const CALL_IC_FLAG_JS_SLOPPY_THIS: u32 = 1;
    const CALL_IC_FLAG_NO_UPVALUES: u32 = 2;
    #[allow(dead_code)]
    const CALL_IC_FLAG_BOUND_FN: u32 = 1 << 6;
    #[allow(dead_code)]
    const CALL_IC_FLAG_GENERIC_NATIVE: u32 = 1 << 7;
    #[allow(dead_code)]
    const CALL_IC_FLAG_DV_INLINE: u32 = 1 << 8;
    const CALL_IC_FLAG_NATIVE: u32 = 0x8000_0000;
    const CALL_IC_SPECIAL_MASK: u32 = CALL_IC_FLAG_NATIVE | CALL_IC_FLAG_JS_SLOPPY_THIS;
    const MATH_TAG_FLOOR: u32 = 1;
    const MATH_TAG_CEIL: u32 = 2;
    const MATH_TAG_TRUNC: u32 = 3;
    const MATH_TAG_ROUND: u32 = 4;
    const MATH_TAG_ABS: u32 = 5;
    const MATH_TAG_SQRT: u32 = 6;
    const MATH_TAG_IMUL: u32 = 7;
    const MATH_TAG_MIN: u32 = 21;
    const MATH_TAG_MAX: u32 = 22;

    // Fixed stack spill slots (relative to RSP, which is 16-byte aligned throughout the body):
    const SAVE_THIS_OFF: i32 = 0;
    const SAVE_COBJ_OFF: i32 = 8;
    const SAVE_UVP_OFF: i32 = 16;
    const SAVE_DEPTH_OFF: i32 = 24;
    const SAVE_NT_OFF: i32 = 32;
    const TMP_SLOT_OFF: i32 = 40;
    const TMP_SLOT2_OFF: i32 = 48;
    const TMP_SLOT3_OFF: i32 = 56;
    const HANDLER_SP_OFF: i32 = 64;
    const FINALLY_SP_OFF: i32 = 72;
    const TMP_SLOT4_OFF: i32 = 80;
    /// Per-VM contiguous IC-slab base pointer (`vm.loop_ic_bases_ptr[chunk_idx]`), loaded once in
    /// `emit_init_frame_auxiliary()` when `has_ic_slab == true`.
    const SAVE_IC_BASE_OFF: i32 = 88;
    const FIXED_SPILL_BYTES: usize = 96;

    const MAX_HANDLERS: usize = 24;
    const MAX_TA_HOIST_SLOTS: usize = 8;
    const MAX_CODE_LEN: usize = 3072;
    const MAX_LOOP_REGS: usize = 384;
    const JIT_STACK_BUDGET_BYTES: usize = 768 * 1024;
    const PINNED_HW_REGS: [Reg; 3] = [Reg::Rbp, Reg::R14, Reg::R15];

    // ========================================================================
    // Runtime Inline-Cache Cell Definitions
    // ========================================================================

    /// 4-way runtime `GetProp` IC cell (inline own, overflow own, prototype, negative, + `TAG_STR`
    /// prototype method cache guarded by `vm.ic_valid_epoch`).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopPropIcCell {
        pub shapes: [u32; 4],
        pub offs: [u32; 4],
        pub proto_oids: [u32; 4],
        pub epoch: u64,
        pub str_val: u64,
        pub str_epoch: u64,
        /// Self-adaptive monomorphic shape cache: updated by `insert_mru` whenever an own data
        /// slot matches `mono_enc`, allowing hot code to guard in 1 load with ZERO `offs[0]` check!
        pub mono_shape: u32,
        pub mono_enc: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopPropIcCell>() == 80);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, shapes) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, offs) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, proto_oids) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, epoch) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, str_val) == 56);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, str_epoch) == 64);
    const _: () = assert!(std::mem::offset_of!(LoopPropIcCell, mono_shape) == 72);

    impl LoopPropIcCell {
        const EMPTY: Self = Self {
            shapes: [u32::MAX; 4],
            offs: [0; 4],
            proto_oids: [u32::MAX; 4],
            epoch: 0,
            str_val: Value::EMPTY.bits(),
            str_epoch: u64::MAX,
            mono_shape: u32::MAX,
            mono_enc: u32::MAX,
        };

        #[inline(always)]
        fn insert_mru(&mut self, shape: u32, off: u32, proto_oid: u32, epoch: u64) {
            if (off & 0x4000_0000) != 0 && self.epoch != epoch {
                for i in 0..4 {
                    if (self.offs[i] & 0x4000_0000) != 0 {
                        self.shapes[i] = u32::MAX;
                        self.offs[i] = 0;
                        self.proto_oids[i] = u32::MAX;
                    }
                }
                self.epoch = epoch;
            }
            let pos = if self.shapes[0] == shape {
                0
            } else if self.shapes[1] == shape {
                1
            } else if self.shapes[2] == shape {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.shapes[i] = self.shapes[i - 1];
                self.offs[i] = self.offs[i - 1];
                self.proto_oids[i] = self.proto_oids[i - 1];
            }
            self.shapes[0] = shape;
            self.offs[0] = off;
            self.proto_oids[0] = proto_oid;
            if proto_oid == u32::MAX && off == self.mono_enc {
                self.mono_shape = shape;
            }
        }
    }

    /// 4-way runtime `SetProp` IC cell (64 bytes — fits in ONE 64-byte L1 cache line!
    /// Supports inline own overwrite, overflow own overwrite, & inline shape transitions).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopSetPropIcCell {
        pub shapes: [u32; 4],
        pub new_shapes: [u32; 4],
        pub offs: [u32; 4],
        pub epoch: u64,
        /// Self-adaptive monomorphic writable overwrite shape cache (updated iff `shape == new_shape && off == mono_enc`).
        pub mono_shape: u32,
        pub mono_enc: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopSetPropIcCell>() == 64);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, shapes) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, new_shapes) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, offs) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, epoch) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopSetPropIcCell, mono_shape) == 56);

    impl LoopSetPropIcCell {
        const EMPTY: Self = Self {
            shapes: [u32::MAX; 4],
            new_shapes: [u32::MAX; 4],
            offs: [0; 4],
            epoch: 0,
            mono_shape: u32::MAX,
            mono_enc: u32::MAX,
        };

        #[inline(always)]
        fn insert_mru(&mut self, shape: u32, new_shape: u32, off: u32, epoch: u64) {
            if (off & 0x4000_0000) != 0 && self.epoch != epoch {
                for i in 0..4 {
                    if (self.offs[i] & 0x4000_0000) != 0 {
                        self.shapes[i] = u32::MAX;
                        self.new_shapes[i] = u32::MAX;
                        self.offs[i] = 0;
                    }
                }
                self.epoch = epoch;
            }
            let pos = if self.shapes[0] == shape {
                0
            } else if self.shapes[1] == shape {
                1
            } else if self.shapes[2] == shape {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.shapes[i] = self.shapes[i - 1];
                self.new_shapes[i] = self.new_shapes[i - 1];
                self.offs[i] = self.offs[i - 1];
            }
            self.shapes[0] = shape;
            self.new_shapes[0] = new_shape;
            self.offs[0] = off;
            if shape == new_shape && (off & 0x4000_0000) == 0 && off == self.mono_enc {
                self.mono_shape = shape;
            }
        }
    }

    /// 4-way MRU `Op::In` IC cell (exact 64-byte cache line), guarded by
    /// `vm.ic_valid_epoch.wrapping_add((vm.heap.total_gc_runs as u64) << 32)` so Minor GC
    /// `str_id` recycling (which skips bumping `ic_valid_epoch`) can never poison cached keys.
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopInIcCell {
        pub keys: [u64; 4],
        pub shapes: [u32; 4],
        pub results: [u8; 4],
        pub _pad: u32,
        pub epoch: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopInIcCell>() == 64);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, keys) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, shapes) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, results) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopInIcCell, epoch) == 56);

    impl LoopInIcCell {
        pub(super) const EMPTY: Self = Self {
            keys: [Value::EMPTY.bits(); 4],
            shapes: [u32::MAX; 4],
            results: [0; 4],
            _pad: 0,
            epoch: u64::MAX,
        };

        #[inline(always)]
        fn insert_mru(&mut self, key_bits: u64, shape: u32, res: bool, ic_epoch: u64) {
            let r = res as u8;
            if self.epoch != ic_epoch {
                self.keys = [Value::EMPTY.bits(); 4];
                self.shapes = [u32::MAX; 4];
                self.results = [0; 4];
                self.keys[0] = key_bits;
                self.shapes[0] = shape;
                self.results[0] = r;
                self.epoch = ic_epoch;
                return;
            }
            let pos = if self.keys[0] == key_bits && self.shapes[0] == shape {
                0
            } else if self.keys[1] == key_bits && self.shapes[1] == shape {
                1
            } else if self.keys[2] == key_bits && self.shapes[2] == shape {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.keys[i] = self.keys[i - 1];
                self.shapes[i] = self.shapes[i - 1];
                self.results[i] = self.results[i - 1];
            }
            self.keys[0] = key_bits;
            self.shapes[0] = shape;
            self.results[0] = r;
        }
    }

    /// 8-way MRU `Op::Instanceof` IC cell + well-known built-in root-shape fast match
    /// (exact 64-byte L1 cache line), guarded by `vm.ic_valid_epoch`.
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopInstanceofIcCell {
        pub epoch: u64,
        pub rhs_oid: u32,
        pub target_proto: u32,
        pub shapes: [u32; 8],
        pub results: [u8; 8],
        pub builtin_root_shape: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopInstanceofIcCell>() == 64);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, rhs_oid) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, target_proto) == 12);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, shapes) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, results) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopInstanceofIcCell, builtin_root_shape) == 56);

    impl LoopInstanceofIcCell {
        pub(super) const EMPTY: Self = Self {
            epoch: u64::MAX,
            rhs_oid: u32::MAX,
            target_proto: u32::MAX,
            shapes: [u32::MAX; 8],
            results: [0; 8],
            builtin_root_shape: u32::MAX,
            _pad: 0,
        };

        #[inline(always)]
        fn insert_shape_mru(&mut self, shape: u32, matched: bool) {
            let r = matched as u8;
            let mut pos = 7usize;
            for i in 0..8 {
                if self.shapes[i] == shape || self.shapes[i] == u32::MAX {
                    pos = i;
                    break;
                }
            }
            for i in (1..=pos).rev() {
                self.shapes[i] = self.shapes[i - 1];
                self.results[i] = self.results[i - 1];
            }
            self.shapes[0] = shape;
            self.results[0] = r;
        }
    }

    /// 4-way `TAG_SYM` `Op::GetElem` IC cell (80 bytes) + cached `(sym_id -> atom_id)` for
    /// universal `PropStubCache` fallback across ANY symbol (`Symbol.toStringTag`, `Symbol.for(...)`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSymElemIcEntry {
        pub shape_id: u32,
        pub sym_id: u32,
        pub enc: u32,
        pub proto_oid: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSymElemIcCell {
        pub epoch: u64,
        pub cached_sym_id: u32,
        pub cached_atom_id: u32,
        pub entries: [LoopSymElemIcEntry; 4],
    }

    const _: () = assert!(std::mem::size_of::<LoopSymElemIcEntry>() == 16);
    const _: () = assert!(std::mem::size_of::<LoopSymElemIcCell>() == 80);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, cached_sym_id) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, cached_atom_id) == 12);
    const _: () = assert!(std::mem::offset_of!(LoopSymElemIcCell, entries) == 16);

    impl LoopSymElemIcCell {
        pub(super) const EMPTY_ENTRY: LoopSymElemIcEntry = LoopSymElemIcEntry {
            shape_id: u32::MAX,
            sym_id: u32::MAX,
            enc: 0,
            proto_oid: u32::MAX,
        };
        pub(super) const EMPTY: Self = Self {
            epoch: u64::MAX,
            cached_sym_id: u32::MAX,
            cached_atom_id: u32::MAX,
            entries: [Self::EMPTY_ENTRY; 4],
        };

        #[inline(always)]
        fn insert_mru(
            &mut self,
            epoch: u64,
            shape_id: u32,
            sym_id: u32,
            enc: u32,
            proto_oid: u32,
        ) {
            if self.epoch != epoch {
                self.entries = [Self::EMPTY_ENTRY; 4];
                self.epoch = epoch;
            }
            let pos = if self.entries[0].shape_id == shape_id && self.entries[0].sym_id == sym_id {
                0
            } else if self.entries[1].shape_id == shape_id && self.entries[1].sym_id == sym_id {
                1
            } else if self.entries[2].shape_id == shape_id && self.entries[2].sym_id == sym_id {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.entries[i] = self.entries[i - 1];
            }
            self.entries[0] = LoopSymElemIcEntry {
                shape_id,
                sym_id,
                enc,
                proto_oid,
            };
        }
    }

    /// 4-way GC-sound `Call` / `CallThis` IC cell (112 bytes: Way 0 hot inline, Ways 1..3 cold).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub(super) struct LoopCallIcCell {
        pub gc_gen: u64,
        pub callee0: u64,
        pub target0: u64,
        pub chunk0: u32,
        pub flags0: u32,
        pub callee1: u64,
        pub target1: u64,
        pub chunk1: u32,
        pub flags1: u32,
        pub callee2: u64,
        pub target2: u64,
        pub chunk2: u32,
        pub flags2: u32,
        pub callee3: u64,
        pub target3: u64,
        pub chunk3: u32,
        pub flags3: u32,
        pub fb_count: u8,
        pub mega: u8,
        pub _pad: [u8; 2],
        pub miss_count: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopCallIcCell>() == 112);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, gc_gen) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee0) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target0) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk0) == 24);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags0) == 28);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee1) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target1) == 40);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk1) == 48);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags1) == 52);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee2) == 56);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target2) == 64);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk2) == 72);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags2) == 76);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, callee3) == 80);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, target3) == 88);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, chunk3) == 96);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, flags3) == 100);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, fb_count) == 104);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, mega) == 105);
    const _: () = assert!(std::mem::offset_of!(LoopCallIcCell, miss_count) == 108);

    impl LoopCallIcCell {
        pub(super) const EMPTY: Self = Self {
            gc_gen: u64::MAX,
            callee0: Value::EMPTY.bits(),
            target0: 0,
            chunk0: u32::MAX,
            flags0: 0,
            callee1: Value::EMPTY.bits(),
            target1: 0,
            chunk1: u32::MAX,
            flags1: 0,
            callee2: Value::EMPTY.bits(),
            target2: 0,
            chunk2: u32::MAX,
            flags2: 0,
            callee3: Value::EMPTY.bits(),
            target3: 0,
            chunk3: u32::MAX,
            flags3: 0,
            fb_count: 0,
            mega: 0,
            _pad: [0; 2],
            miss_count: 0,
        };

        #[inline(always)]
        fn insert_mru(&mut self, gc_gen: u64, callee: u64, target: u64, chunk: u32, flags: u32) {
            if self.gc_gen != gc_gen {
                self.gc_gen = gc_gen;
                self.miss_count = 1;
                self.callee1 = Value::EMPTY.bits();
                self.target1 = 0;
                self.chunk1 = u32::MAX;
                self.flags1 = 0;
                self.callee2 = Value::EMPTY.bits();
                self.target2 = 0;
                self.chunk2 = u32::MAX;
                self.flags2 = 0;
                self.callee3 = Value::EMPTY.bits();
                self.target3 = 0;
                self.chunk3 = u32::MAX;
                self.flags3 = 0;
            } else if self.callee0 != callee {
                self.miss_count = self.miss_count.saturating_add(1);
                self.callee3 = self.callee2;
                self.target3 = self.target2;
                self.chunk3 = self.chunk2;
                self.flags3 = self.flags2;
                self.callee2 = self.callee1;
                self.target2 = self.target1;
                self.chunk2 = self.chunk1;
                self.flags2 = self.flags1;
                self.callee1 = self.callee0;
                self.target1 = self.target0;
                self.chunk1 = self.chunk0;
                self.flags1 = self.flags0;
            }
            self.callee0 = callee;
            self.target0 = target;
            self.chunk0 = chunk;
            self.flags0 = flags;
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopFusedCharCodeAtCell {
        pub valid_proto_epoch: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopFusedCharCodeAtCell>() == 8);

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopFusedMapSetCell {
        pub valid_proto_epoch: u64,
        pub allow_mask: u8,
        pub kind: u8,
        pub _pad: [u8; 6],
    }

    const _: () = assert!(std::mem::size_of::<LoopFusedMapSetCell>() == 16);
    const _: () = assert!(std::mem::offset_of!(LoopFusedMapSetCell, valid_proto_epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopFusedMapSetCell, allow_mask) == 8);

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct VirtualKeysSlot {
        pub sids_ptr: *const u32,
        pub len: usize,
        pub origin_oid: u32,
        pub origin_shape: u32,
        pub _pad: u64,
    }

    const _: () = assert!(std::mem::size_of::<VirtualKeysSlot>() == 32);
    const _: () = assert!(std::mem::offset_of!(VirtualKeysSlot, sids_ptr) == 0);
    const _: () = assert!(std::mem::offset_of!(VirtualKeysSlot, len) == 8);
    const _: () = assert!(std::mem::offset_of!(VirtualKeysSlot, origin_oid) == 16);
    const _: () = assert!(std::mem::offset_of!(VirtualKeysSlot, origin_shape) == 20);

    /// Runtime shape compatibility requirements for an inlined `ReceiverShapeMethod` or
    /// `CalleeChunkAndRecvShape` branch (including depth-2 zero-guard `this.method()` calls).
    #[derive(Clone)]
    pub(super) struct InlineShapeReq {
        pub method_atom: Option<Atom>,
        pub is_getter: bool,
        pub require_plain_kind: bool,
        pub callee_chunk_idx: usize,
        pub dynamic_uv: bool,
        pub closed_uv_ids: Vec<u32>,
        pub expected_proto_epoch: u64,
        pub known_this_props: Vec<(Atom, KnownSlotKind)>,
        pub depth2_this_calls: Vec<InlineShapeReq>,
    }

    /// Runtime shape compatibility descriptor for a monomorphic `bb_cse` `StartGroup`
    /// (covering all `UseGroup`, `SetPropFastPreserve`, and `CallRecvCse` consumers).
    #[derive(Clone)]
    pub(super) struct CseGroupDesc {
        pub require_plain_kind: bool,
        pub has_proto_member: bool,
        pub expected_proto_epoch: u64,
        pub members: Vec<bb_cse::CseGroupMember>,
        pub recv_calls: Vec<InlineShapeReq>,
    }

    /// Self-healing runtime shape cell for a `bb_cse` `StartGroup` (adapts `S_old -> S_new`
    /// on first miss whenever every group member & inlined receiver call remains compatible!).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopCseGroupCell {
        pub valid_shape: u32,
        pub _pad: u32,
        pub desc_ptr: *const CseGroupDesc,
    }

    const _: () = assert!(std::mem::offset_of!(LoopCseGroupCell, valid_shape) == 0);

    impl LoopCseGroupCell {
        const EMPTY: Self = Self {
            valid_shape: u32::MAX,
            _pad: 0,
            desc_ptr: std::ptr::null(),
        };
    }

    /// Self-healing runtime shape cell for single-branch `ReceiverShapeMethod` /
    /// `CalleeChunkAndRecvShape` inlined call sites.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopInlineShapeCell {
        pub valid_shape: u32,
        pub _pad: u32,
        pub req_ptr: *const InlineShapeReq,
    }

    const _: () = assert!(std::mem::offset_of!(LoopInlineShapeCell, valid_shape) == 0);

    impl LoopInlineShapeCell {
        const EMPTY: Self = Self {
            valid_shape: u32::MAX,
            _pad: 0,
            req_ptr: std::ptr::null(),
        };
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopStrConstCell {
        pub val_bits: u64,
        pub gc_gen: u64,
    }

    const _: () = assert!(std::mem::size_of::<LoopStrConstCell>() == 16);

    impl LoopStrConstCell {
        const EMPTY: Self = Self {
            val_bits: 0,
            gc_gen: u64::MAX,
        };
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopStrElemIcEntry {
        pub shape_id: u32,
        pub str_id: u32,
        pub byte_off: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopStrElemIcCell {
        pub gc_gen: u64,
        pub entries: [LoopStrElemIcEntry; 4],
    }

    const _: () = assert!(std::mem::size_of::<LoopStrElemIcCell>() == 72);

    impl LoopStrElemIcCell {
        const EMPTY_ENTRY: LoopStrElemIcEntry = LoopStrElemIcEntry {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            byte_off: 0,
            _pad: 0,
        };
        const EMPTY: Self = Self {
            gc_gen: u64::MAX,
            entries: [Self::EMPTY_ENTRY; 4],
        };

        #[inline(always)]
        fn insert_mru(&mut self, gc_gen: u64, shape_id: u32, str_id: u32, byte_off: u32) {
            if self.gc_gen != gc_gen {
                self.entries = [Self::EMPTY_ENTRY; 4];
                self.gc_gen = gc_gen;
            }
            let pos = if self.entries[0].shape_id == shape_id && self.entries[0].str_id == str_id {
                0
            } else if self.entries[1].shape_id == shape_id && self.entries[1].str_id == str_id {
                1
            } else if self.entries[2].shape_id == shape_id && self.entries[2].str_id == str_id {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.entries[i] = self.entries[i - 1];
            }
            self.entries[0] = LoopStrElemIcEntry {
                shape_id,
                str_id,
                byte_off,
                _pad: 0,
            };
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSetStrElemIcEntry {
        pub shape_id: u32,
        pub str_id: u32,
        pub byte_off: u32,
        pub new_shape: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSetStrElemIcCell {
        pub valid_epoch: u64,
        pub entries: [LoopSetStrElemIcEntry; 4],
    }

    const _: () = assert!(std::mem::size_of::<LoopSetStrElemIcCell>() == 72);

    impl LoopSetStrElemIcCell {
        const EMPTY_ENTRY: LoopSetStrElemIcEntry = LoopSetStrElemIcEntry {
            shape_id: u32::MAX,
            str_id: u32::MAX,
            byte_off: 0,
            new_shape: u32::MAX,
        };
        const EMPTY: Self = Self {
            valid_epoch: u64::MAX,
            entries: [Self::EMPTY_ENTRY; 4],
        };

        #[inline(always)]
        fn insert_mru(
            &mut self,
            valid_epoch: u64,
            shape_id: u32,
            str_id: u32,
            byte_off: u32,
            new_shape: u32,
        ) {
            if self.valid_epoch != valid_epoch {
                self.entries = [Self::EMPTY_ENTRY; 4];
                self.valid_epoch = valid_epoch;
            }
            let pos = if self.entries[0].shape_id == shape_id && self.entries[0].str_id == str_id {
                0
            } else if self.entries[1].shape_id == shape_id && self.entries[1].str_id == str_id {
                1
            } else if self.entries[2].shape_id == shape_id && self.entries[2].str_id == str_id {
                2
            } else {
                3
            };
            for i in (1..=pos).rev() {
                self.entries[i] = self.entries[i - 1];
            }
            self.entries[0] = LoopSetStrElemIcEntry {
                shape_id,
                str_id,
                byte_off,
                new_shape,
            };
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopObjLitIcCell {
        pub shape: u32,
        pub _pad: u32,
    }

    const _: () = assert!(std::mem::size_of::<LoopObjLitIcCell>() == 8);

    impl LoopObjLitIcCell {
        const EMPTY: Self = Self {
            shape: u32::MAX,
            _pad: 0,
        };
    }

    /// 2-way `super(...)` constructor IC cell for derived class constructors (`ConstructSpread`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct LoopSuperIcCell {
        pub epoch: u64,
        pub key0: u64,
        pub target0: u64,
        pub chunk0: u32,
        pub mode0: u32,
        pub key1: u64,
        pub target1: u64,
        pub chunk1: u32,
        pub mode1: u32,
    }

    impl LoopSuperIcCell {
        pub(super) const EMPTY: Self = Self {
            epoch: u64::MAX,
            key0: u64::MAX,
            target0: 0,
            chunk0: u32::MAX,
            mode0: 0,
            key1: u64::MAX,
            target1: 0,
            chunk1: u32::MAX,
            mode1: 0,
        };

        #[inline(always)]
        fn insert_mru(&mut self, epoch: u64, key: u64, target: u64, chunk: u32, mode: u32) {
            if self.epoch != epoch {
                *self = Self::EMPTY;
                self.epoch = epoch;
                self.key0 = key;
                self.target0 = target;
                self.chunk0 = chunk;
                self.mode0 = mode;
                return;
            }
            if self.key0 != key {
                self.key1 = self.key0;
                self.target1 = self.target0;
                self.chunk1 = self.chunk0;
                self.mode1 = self.mode0;
            }
            self.key0 = key;
            self.target0 = target;
            self.chunk0 = chunk;
            self.mode0 = mode;
        }
    }

    /// Cached compiled non-`/g,/y` `RegExp` cell for fused `LoadConst(RegExp) + .test(s)`.
    pub(super) struct LoopFusedRegExpCell {
        pub compiled: Option<Box<kodra_vm::regexp::CompiledRegex>>,
    }

    impl LoopFusedRegExpCell {
        const fn empty() -> Self {
            Self { compiled: None }
        }
    }

    /// Open-addressed `str_id` hash table for O(1) interned-string `switch` dispatch.
    /// Each table slot holds `(case_idx << 32) | sid` (`u64::MAX` = empty).
    #[repr(C)]
    pub(super) struct LoopStrSwitchCell {
        pub gc_gen: u64,
        pub table_ptr: *mut u64,
        pub mask: u32,
        pub num_cases: u32,
        pub chunk_idx: u32,
        pub _pad: u32,
        pub const_indices: Box<[u32]>,
        pub table_buf: Box<[u64]>,
    }

    const _: () = assert!(std::mem::offset_of!(LoopStrSwitchCell, gc_gen) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopStrSwitchCell, table_ptr) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopStrSwitchCell, mask) == 16);

    impl LoopStrSwitchCell {
        fn new(chunk_idx: u32, const_indices: &[u32]) -> Self {
            let n = const_indices.len();
            let table_len = (n.saturating_mul(2)).next_power_of_two().clamp(8, 256);
            let mut table_buf = vec![u64::MAX; table_len].into_boxed_slice();
            let table_ptr = table_buf.as_mut_ptr();
            Self {
                gc_gen: u64::MAX,
                table_ptr,
                mask: (table_len - 1) as u32,
                num_cases: n as u32,
                chunk_idx,
                _pad: 0,
                const_indices: const_indices.to_vec().into_boxed_slice(),
                table_buf,
            }
        }
    }

    /// Self-healing O(1) dispatch cell for constant-property / enum `switch` chains
    /// (`switch (x) { case ns.tok._break: ... }`, `switch (k) { case SyntaxKind.Id: ... }`).
    #[repr(C)]
    pub(super) struct LoopPropSwitchCell {
        pub valid_epoch: u64,
        pub expected_root_bits: u64,
        pub table_ptr: *const u64,
        pub vals_ptr: *const u16,
        pub min_key: i32,
        pub span_or_mask: u32,
        pub mode: u8,
        pub root_is_global: u8,
        pub root_uv_idx: u16,
        pub root_atom: u32,
        pub mid_atom: u32,
        pub num_cases: u32,
        pub chunk_idx: u32,
        pub start_pc: u32,
        pub mid_ic_idx: u16,
        pub _pad: u16,
        pub leaf_atoms: Box<[u32]>,
        pub leaf_ic_indices: Box<[u16]>,
        pub dense_buf: Vec<u16>,
        pub hash_keys: Vec<u64>,
        pub hash_vals: Vec<u16>,
    }

    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, valid_epoch) == 0);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, expected_root_bits) == 8);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, table_ptr) == 16);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, vals_ptr) == 24);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, min_key) == 32);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, span_or_mask) == 36);
    const _: () = assert!(std::mem::offset_of!(LoopPropSwitchCell, mode) == 40);

    impl LoopPropSwitchCell {
        #[allow(clippy::too_many_arguments)]
        fn new(
            chunk_idx: u32,
            start_pc: u32,
            root_is_global: bool,
            root_uv_idx: u16,
            root_atom: u32,
            mid_atom: u32,
            mid_ic_idx: u16,
            leaf_atoms: &[u32],
            leaf_ic_indices: &[u16],
        ) -> Self {
            Self {
                valid_epoch: u64::MAX,
                expected_root_bits: 0,
                table_ptr: std::ptr::null(),
                vals_ptr: std::ptr::null(),
                min_key: 0,
                span_or_mask: 0,
                mode: 0,
                root_is_global: u8::from(root_is_global),
                root_uv_idx,
                root_atom,
                mid_atom,
                num_cases: leaf_atoms.len() as u32,
                chunk_idx,
                start_pc,
                mid_ic_idx,
                _pad: 0,
                leaf_atoms: leaf_atoms.to_vec().into_boxed_slice(),
                leaf_ic_indices: leaf_ic_indices.to_vec().into_boxed_slice(),
                dense_buf: Vec::new(),
                hash_keys: Vec::new(),
                hash_vals: Vec::new(),
            }
        }
    }

    // ========================================================================
    // Per-VM Contiguous LoopIcSlab, LoopIcStore & SharedLoopChunk (Wave 3)
    // ========================================================================

    // Compile-time proof that all 16 Copy IC cell types can be safely sliced out of 8-byte aligned `Box<[u64]>`.
    const _: () = assert!(std::mem::align_of::<LoopPropIcCell>() <= 8 && std::mem::size_of::<LoopPropIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopSetPropIcCell>() <= 8 && std::mem::size_of::<LoopSetPropIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopCallIcCell>() <= 8 && std::mem::size_of::<LoopCallIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopStrConstCell>() <= 8 && std::mem::size_of::<LoopStrConstCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopStrElemIcCell>() <= 8 && std::mem::size_of::<LoopStrElemIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopSetStrElemIcCell>() <= 8 && std::mem::size_of::<LoopSetStrElemIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopSymElemIcCell>() <= 8 && std::mem::size_of::<LoopSymElemIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopObjLitIcCell>() <= 8 && std::mem::size_of::<LoopObjLitIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopInIcCell>() <= 8 && std::mem::size_of::<LoopInIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopInstanceofIcCell>() <= 8 && std::mem::size_of::<LoopInstanceofIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<ConstructIcCell>() <= 8 && std::mem::size_of::<ConstructIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopSuperIcCell>() <= 8 && std::mem::size_of::<LoopSuperIcCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopFusedCharCodeAtCell>() <= 8 && std::mem::size_of::<LoopFusedCharCodeAtCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopFusedMapSetCell>() <= 8 && std::mem::size_of::<LoopFusedMapSetCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopCseGroupCell>() <= 8 && std::mem::size_of::<LoopCseGroupCell>() % 8 == 0);
    const _: () = assert!(std::mem::align_of::<LoopInlineShapeCell>() <= 8 && std::mem::size_of::<LoopInlineShapeCell>() % 8 == 0);

    const AUX_FUSED_RE_SLOT: usize = 0;
    const AUX_STR_SWITCH_SLOT: usize = 1;
    const AUX_PROP_SWITCH_SLOT: usize = 2;
    const SLAB_AUX_HEADER_BYTES: usize = 24;

    /// Reference to a shape stored in a pre-seeded IC cell (`SlabCellInit`).
    #[derive(Clone, Copy, Debug)]
    pub(super) enum ShapeRef {
        /// Exact `ShapeId` (pre-checkpoint `< fp.shapes_len`, or private-compile local ID).
        Direct(u32),
        /// Index into `local_shapes[slot]` resolved per-VM via `CanonicalShapeRecipe`.
        Recipe(u32),
        /// No shape (`u32::MAX`).
        None,
    }

    #[derive(Clone)]
    pub(super) struct LoopShapeRecipeSlot {
        pub recipe: CanonicalShapeRecipe,
        pub alloc_required: bool,
    }

    #[derive(Clone)]
    pub(super) struct PropSwitchSpec {
        pub chunk_idx: u32,
        pub start_pc: u32,
        pub root_is_global: bool,
        pub root_uv_idx: u16,
        pub root_atom: u32,
        pub mid_atom: u32,
        pub mid_ic_idx: u16,
        pub leaf_atoms: Vec<u32>,
        pub leaf_ic_indices: Vec<u16>,
    }

    /// Recorded per-cell pre-seeding actions replayed when instantiating a [`LoopIcSlab`] for any VM.
    #[derive(Clone)]
    pub(super) enum SlabCellInit {
        ObjLit {
            idx: usize,
            shape: ShapeRef,
        },
        PropMonoEnc {
            idx: usize,
            mono_enc: u32,
        },
        PropMru {
            idx: usize,
            shape: ShapeRef,
            off: u32,
            proto_oid: u32,
            use_ic_epoch: bool,
        },
        PropStrMethod {
            idx: usize,
            method_bits: u64,
        },
        SetMonoEnc {
            idx: usize,
            mono_enc: u32,
        },
        SetMru {
            idx: usize,
            shape: ShapeRef,
            new_shape: ShapeRef,
            off: u32,
            use_proto_epoch: bool,
        },
        CseGroup {
            idx: usize,
            shape: ShapeRef,
            desc_idx: Option<usize>,
        },
        InlineShape {
            idx: usize,
            shape: ShapeRef,
            req_idx: Option<usize>,
        },
    }

    /// Immutable byte layout & template for instantiating a VM-local [`LoopIcSlab`].
    /// All 16 Copy IC arrays have fixed byte offsets known BEFORE emission; `local_shapes: [u32; K]`
    /// sits at `local_shapes_off` so post-checkpoint shape slots can be appended during emission!
    #[derive(Clone, Default)]
    pub(super) struct LoopIcSlabLayout {
        pub n_prop: usize,
        pub n_set: usize,
        pub n_call: usize,
        pub n_str_const: usize,
        pub n_str_elem: usize,
        pub n_set_str_elem: usize,
        pub n_sym_elem: usize,
        pub n_obj_lit: usize,
        pub n_in: usize,
        pub n_instanceof: usize,
        pub n_construct: usize,
        pub n_super: usize,
        pub n_fused_cca: usize,
        pub n_fused_ms: usize,
        pub n_cse_group: usize,
        pub n_inline_shape: usize,

        pub off_prop: usize,
        pub off_set: usize,
        pub off_call: usize,
        pub off_str_const: usize,
        pub off_str_elem: usize,
        pub off_set_str_elem: usize,
        pub off_sym_elem: usize,
        pub off_obj_lit: usize,
        pub off_in: usize,
        pub off_instanceof: usize,
        pub off_construct: usize,
        pub off_super: usize,
        pub off_fused_cca: usize,
        pub off_fused_ms: usize,
        pub off_cse_group: usize,
        pub off_inline_shape: usize,
        pub local_shapes_off: usize,

        pub n_fused_re: usize,
        pub fused_ms_kinds: Vec<u8>,
        pub str_switch_specs: Vec<(u32, Vec<u32>)>,
        pub prop_switch_specs: Vec<PropSwitchSpec>,
        pub shape_recipes: Vec<LoopShapeRecipeSlot>,
        pub inits: Vec<SlabCellInit>,
        pub snapshot_proto_epoch: u64,
        pub force_slab: bool,
    }

    impl LoopIcSlabLayout {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new(
            n_prop: usize,
            n_set: usize,
            n_call: usize,
            n_str_const: usize,
            n_str_elem: usize,
            n_set_str_elem: usize,
            n_sym_elem: usize,
            n_obj_lit: usize,
            n_in: usize,
            n_instanceof: usize,
            n_construct: usize,
            n_super: usize,
            n_fused_re: usize,
            n_fused_cca: usize,
            fused_ms_kinds: Vec<u8>,
            n_cse_group: usize,
            n_inline_shape: usize,
            str_switch_specs: Vec<(u32, Vec<u32>)>,
            prop_switch_specs: Vec<PropSwitchSpec>,
            snapshot_proto_epoch: u64,
            force_slab: bool,
        ) -> Self {
            let n_fused_ms = fused_ms_kinds.len();
            let mut cur = SLAB_AUX_HEADER_BYTES;
            let mut alloc = |n: usize, sz: usize| -> usize {
                let off = cur;
                cur += n * sz;
                off
            };
            let off_prop = alloc(n_prop, std::mem::size_of::<LoopPropIcCell>());
            let off_set = alloc(n_set, std::mem::size_of::<LoopSetPropIcCell>());
            let off_call = alloc(n_call, std::mem::size_of::<LoopCallIcCell>());
            let off_str_const = alloc(n_str_const, std::mem::size_of::<LoopStrConstCell>());
            let off_str_elem = alloc(n_str_elem, std::mem::size_of::<LoopStrElemIcCell>());
            let off_set_str_elem =
                alloc(n_set_str_elem, std::mem::size_of::<LoopSetStrElemIcCell>());
            let off_sym_elem = alloc(n_sym_elem, std::mem::size_of::<LoopSymElemIcCell>());
            let off_obj_lit = alloc(n_obj_lit, std::mem::size_of::<LoopObjLitIcCell>());
            let off_in = alloc(n_in, std::mem::size_of::<LoopInIcCell>());
            let off_instanceof = alloc(n_instanceof, std::mem::size_of::<LoopInstanceofIcCell>());
            let off_construct = alloc(n_construct, std::mem::size_of::<ConstructIcCell>());
            let off_super = alloc(n_super, std::mem::size_of::<LoopSuperIcCell>());
            let off_fused_cca =
                alloc(n_fused_cca, std::mem::size_of::<LoopFusedCharCodeAtCell>());
            let off_fused_ms = alloc(n_fused_ms, std::mem::size_of::<LoopFusedMapSetCell>());
            let off_cse_group = alloc(n_cse_group, std::mem::size_of::<LoopCseGroupCell>());
            let off_inline_shape =
                alloc(n_inline_shape, std::mem::size_of::<LoopInlineShapeCell>());
            let local_shapes_off = cur;
            Self {
                n_prop,
                n_set,
                n_call,
                n_str_const,
                n_str_elem,
                n_set_str_elem,
                n_sym_elem,
                n_obj_lit,
                n_in,
                n_instanceof,
                n_construct,
                n_super,
                n_fused_cca,
                n_fused_ms,
                n_cse_group,
                n_inline_shape,
                off_prop,
                off_set,
                off_call,
                off_str_const,
                off_str_elem,
                off_set_str_elem,
                off_sym_elem,
                off_obj_lit,
                off_in,
                off_instanceof,
                off_construct,
                off_super,
                off_fused_cca,
                off_fused_ms,
                off_cse_group,
                off_inline_shape,
                local_shapes_off,
                n_fused_re,
                fused_ms_kinds,
                str_switch_specs,
                prop_switch_specs,
                shape_recipes: Vec::new(),
                inits: Vec::new(),
                snapshot_proto_epoch,
                force_slab,
            }
        }

        #[inline]
        pub(super) fn has_slab(&self) -> bool {
            self.force_slab
                || self.local_shapes_off > SLAB_AUX_HEADER_BYTES
                || self.n_fused_re > 0
                || !self.str_switch_specs.is_empty()
                || !self.prop_switch_specs.is_empty()
                || !self.shape_recipes.is_empty()
        }

        #[inline]
        fn total_u64s(&self) -> usize {
            let shapes_bytes = (self.shape_recipes.len() * 4 + 7) & !7;
            (self.local_shapes_off + shapes_bytes) / 8
        }
    }

    /// Compact layout metadata stored in each live [`LoopIcSlab`] for O(N) watermark scrubbing.
    #[derive(Clone, Copy, Default)]
    struct SlabSliceCounts {
        n_prop: usize,
        off_prop: usize,
        n_set: usize,
        off_set: usize,
        n_call: usize,
        off_call: usize,
        n_str_const: usize,
        off_str_const: usize,
        n_str_elem: usize,
        off_str_elem: usize,
        n_set_str_elem: usize,
        off_set_str_elem: usize,
        n_sym_elem: usize,
        off_sym_elem: usize,
        n_in: usize,
        off_in: usize,
        n_instanceof: usize,
        off_instanceof: usize,
        n_construct: usize,
        off_construct: usize,
        n_super: usize,
        off_super: usize,
        n_fused_cca: usize,
        off_fused_cca: usize,
        n_fused_ms: usize,
        off_fused_ms: usize,
        n_cse_group: usize,
        off_cse_group: usize,
        n_inline_shape: usize,
        off_inline_shape: usize,
    }

    /// Per-VM owned IC slab for one Tier-2 Loop chunk.
    ///
    /// `raw[0..24]` holds 3 raw pointers (`fused_re`, `str_switch`, `prop_switch`) into the 3
    /// owned `Box<[...]>` slices right beside `raw`, so Drop runs cleanly with zero manual UB.
    pub(super) struct LoopIcSlab {
        raw: Box<[u64]>,
        _fused_re: Box<[LoopFusedRegExpCell]>,
        str_switch: Box<[LoopStrSwitchCell]>,
        prop_switch: Box<[LoopPropSwitchCell]>,
        _private_cse_descs: Box<[CseGroupDesc]>,
        _private_inline_reqs: Box<[InlineShapeReq]>,
        counts: SlabSliceCounts,
    }

    impl LoopIcSlab {
        #[inline]
        fn base_ptr(&self) -> *mut u8 {
            if self.raw.is_empty() {
                std::ptr::null_mut()
            } else {
                self.raw.as_ptr() as *mut u8
            }
        }

        #[inline]
        unsafe fn slice_mut<T>(raw: &mut [u64], byte_off: usize, len: usize) -> &mut [T] {
            if len == 0 {
                return &mut [];
            }
            unsafe {
                let ptr = (raw.as_mut_ptr() as *mut u8).add(byte_off) as *mut T;
                std::slice::from_raw_parts_mut(ptr, len)
            }
        }

        fn build_core(
            layout: &LoopIcSlabLayout,
            vm: &Vm,
            resolved_shapes: &[u32],
            cse_descs: &[CseGroupDesc],
            inline_reqs: &[InlineShapeReq],
            private_cse_descs: Box<[CseGroupDesc]>,
            private_inline_reqs: Box<[InlineShapeReq]>,
        ) -> Self {
            let mut raw = vec![0u64; layout.total_u64s()].into_boxed_slice();
            let mut fused_re: Box<[LoopFusedRegExpCell]> = (0..layout.n_fused_re)
                .map(|_| LoopFusedRegExpCell::empty())
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut str_switch: Box<[LoopStrSwitchCell]> = layout
                .str_switch_specs
                .iter()
                .map(|(cidx, ci)| LoopStrSwitchCell::new(*cidx, ci))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            let mut prop_switch: Box<[LoopPropSwitchCell]> = layout
                .prop_switch_specs
                .iter()
                .map(|ps| {
                    LoopPropSwitchCell::new(
                        ps.chunk_idx,
                        ps.start_pc,
                        ps.root_is_global,
                        ps.root_uv_idx,
                        ps.root_atom,
                        ps.mid_atom,
                        ps.mid_ic_idx,
                        &ps.leaf_atoms,
                        &ps.leaf_ic_indices,
                    )
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();

            if raw.len() >= 3 {
                raw[AUX_FUSED_RE_SLOT] = fused_re.as_mut_ptr() as usize as u64;
                raw[AUX_STR_SWITCH_SLOT] = str_switch.as_mut_ptr() as usize as u64;
                raw[AUX_PROP_SWITCH_SLOT] = prop_switch.as_mut_ptr() as usize as u64;
            }

            unsafe {
                Self::slice_mut::<LoopPropIcCell>(&mut raw, layout.off_prop, layout.n_prop)
                    .fill(LoopPropIcCell::EMPTY);
                Self::slice_mut::<LoopSetPropIcCell>(&mut raw, layout.off_set, layout.n_set)
                    .fill(LoopSetPropIcCell::EMPTY);
                Self::slice_mut::<LoopCallIcCell>(&mut raw, layout.off_call, layout.n_call)
                    .fill(LoopCallIcCell::EMPTY);
                Self::slice_mut::<LoopStrConstCell>(
                    &mut raw,
                    layout.off_str_const,
                    layout.n_str_const,
                )
                .fill(LoopStrConstCell::EMPTY);
                Self::slice_mut::<LoopStrElemIcCell>(
                    &mut raw,
                    layout.off_str_elem,
                    layout.n_str_elem,
                )
                .fill(LoopStrElemIcCell::EMPTY);
                Self::slice_mut::<LoopSetStrElemIcCell>(
                    &mut raw,
                    layout.off_set_str_elem,
                    layout.n_set_str_elem,
                )
                .fill(LoopSetStrElemIcCell::EMPTY);
                Self::slice_mut::<LoopSymElemIcCell>(
                    &mut raw,
                    layout.off_sym_elem,
                    layout.n_sym_elem,
                )
                .fill(LoopSymElemIcCell::EMPTY);
                Self::slice_mut::<LoopObjLitIcCell>(
                    &mut raw,
                    layout.off_obj_lit,
                    layout.n_obj_lit,
                )
                .fill(LoopObjLitIcCell::EMPTY);
                Self::slice_mut::<LoopInIcCell>(&mut raw, layout.off_in, layout.n_in)
                    .fill(LoopInIcCell::EMPTY);
                Self::slice_mut::<LoopInstanceofIcCell>(
                    &mut raw,
                    layout.off_instanceof,
                    layout.n_instanceof,
                )
                .fill(LoopInstanceofIcCell::EMPTY);
                Self::slice_mut::<ConstructIcCell>(
                    &mut raw,
                    layout.off_construct,
                    layout.n_construct,
                )
                .fill(ConstructIcCell::EMPTY);
                Self::slice_mut::<LoopSuperIcCell>(&mut raw, layout.off_super, layout.n_super)
                    .fill(LoopSuperIcCell::EMPTY);
                Self::slice_mut::<LoopFusedCharCodeAtCell>(
                    &mut raw,
                    layout.off_fused_cca,
                    layout.n_fused_cca,
                )
                .fill(LoopFusedCharCodeAtCell {
                    valid_proto_epoch: vm.proto_epoch,
                });
                let fms_slice = Self::slice_mut::<LoopFusedMapSetCell>(
                    &mut raw,
                    layout.off_fused_ms,
                    layout.n_fused_ms,
                );
                for (cell, &k) in fms_slice.iter_mut().zip(layout.fused_ms_kinds.iter()) {
                    let mask = check_fused_map_set_mask(vm, k);
                    *cell = LoopFusedMapSetCell {
                        valid_proto_epoch: if mask != 0 { vm.proto_epoch } else { u64::MAX },
                        allow_mask: mask,
                        kind: k,
                        _pad: [0; 6],
                    };
                }
                Self::slice_mut::<LoopCseGroupCell>(
                    &mut raw,
                    layout.off_cse_group,
                    layout.n_cse_group,
                )
                .fill(LoopCseGroupCell::EMPTY);
                Self::slice_mut::<LoopInlineShapeCell>(
                    &mut raw,
                    layout.off_inline_shape,
                    layout.n_inline_shape,
                )
                .fill(LoopInlineShapeCell::EMPTY);

                if !resolved_shapes.is_empty() {
                    let dst = Self::slice_mut::<u32>(
                        &mut raw,
                        layout.local_shapes_off,
                        resolved_shapes.len(),
                    );
                    dst.copy_from_slice(resolved_shapes);
                }
            }

            let resolve_ref = |sr: ShapeRef| -> u32 {
                match sr {
                    ShapeRef::Direct(s) => s,
                    ShapeRef::Recipe(slot) => resolved_shapes
                        .get(slot as usize)
                        .copied()
                        .unwrap_or(u32::MAX),
                    ShapeRef::None => u32::MAX,
                }
            };
            let proto_matches = if layout.snapshot_proto_epoch == u64::MAX {
                vm.is_proto_clean_for_checkpoint()
            } else {
                vm.proto_epoch == layout.snapshot_proto_epoch
            };

            for init in &layout.inits {
                unsafe {
                    match *init {
                        SlabCellInit::ObjLit { idx, shape } => {
                            let s = resolve_ref(shape);
                            Self::slice_mut::<LoopObjLitIcCell>(
                                &mut raw,
                                layout.off_obj_lit,
                                layout.n_obj_lit,
                            )[idx]
                                .shape = s;
                        }
                        SlabCellInit::PropMonoEnc { idx, mono_enc } => {
                            Self::slice_mut::<LoopPropIcCell>(
                                &mut raw,
                                layout.off_prop,
                                layout.n_prop,
                            )[idx]
                                .mono_enc = mono_enc;
                        }
                        SlabCellInit::PropMru {
                            idx,
                            shape,
                            off,
                            proto_oid,
                            use_ic_epoch,
                        } => {
                            if use_ic_epoch && !proto_matches {
                                continue;
                            }
                            let s = resolve_ref(shape);
                            if s != u32::MAX {
                                let ep = if use_ic_epoch { vm.ic_valid_epoch } else { 0 };
                                Self::slice_mut::<LoopPropIcCell>(
                                    &mut raw,
                                    layout.off_prop,
                                    layout.n_prop,
                                )[idx]
                                    .insert_mru(s, off, proto_oid, ep);
                            }
                        }
                        SlabCellInit::PropStrMethod { idx, method_bits } => {
                            if proto_matches {
                                let cell = &mut Self::slice_mut::<LoopPropIcCell>(
                                    &mut raw,
                                    layout.off_prop,
                                    layout.n_prop,
                                )[idx];
                                cell.str_val = method_bits;
                                cell.str_epoch = vm.ic_valid_epoch;
                            }
                        }
                        SlabCellInit::SetMonoEnc { idx, mono_enc } => {
                            Self::slice_mut::<LoopSetPropIcCell>(
                                &mut raw,
                                layout.off_set,
                                layout.n_set,
                            )[idx]
                                .mono_enc = mono_enc;
                        }
                        SlabCellInit::SetMru {
                            idx,
                            shape,
                            new_shape,
                            off,
                            use_proto_epoch,
                        } => {
                            if use_proto_epoch && !proto_matches {
                                continue;
                            }
                            let s = resolve_ref(shape);
                            let ns = resolve_ref(new_shape);
                            if s != u32::MAX && ns != u32::MAX {
                                let ep = if use_proto_epoch { vm.proto_epoch } else { 0 };
                                Self::slice_mut::<LoopSetPropIcCell>(
                                    &mut raw,
                                    layout.off_set,
                                    layout.n_set,
                                )[idx]
                                    .insert_mru(s, ns, off, ep);
                            }
                        }
                        SlabCellInit::CseGroup {
                            idx,
                            shape,
                            desc_idx,
                        } => {
                            let cell = &mut Self::slice_mut::<LoopCseGroupCell>(
                                &mut raw,
                                layout.off_cse_group,
                                layout.n_cse_group,
                            )[idx];
                            cell.valid_shape = resolve_ref(shape);
                            cell.desc_ptr = desc_idx
                                .and_then(|di| cse_descs.get(di))
                                .map_or(std::ptr::null(), |d| d as *const CseGroupDesc);
                        }
                        SlabCellInit::InlineShape {
                            idx,
                            shape,
                            req_idx,
                        } => {
                            let cell = &mut Self::slice_mut::<LoopInlineShapeCell>(
                                &mut raw,
                                layout.off_inline_shape,
                                layout.n_inline_shape,
                            )[idx];
                            cell.valid_shape = resolve_ref(shape);
                            cell.req_ptr = req_idx
                                .and_then(|ri| inline_reqs.get(ri))
                                .map_or(std::ptr::null(), |r| r as *const InlineShapeReq);
                        }
                    }
                }
            }

            let counts = SlabSliceCounts {
                n_prop: layout.n_prop,
                off_prop: layout.off_prop,
                n_set: layout.n_set,
                off_set: layout.off_set,
                n_call: layout.n_call,
                off_call: layout.off_call,
                n_str_const: layout.n_str_const,
                off_str_const: layout.off_str_const,
                n_str_elem: layout.n_str_elem,
                off_str_elem: layout.off_str_elem,
                n_set_str_elem: layout.n_set_str_elem,
                off_set_str_elem: layout.off_set_str_elem,
                n_sym_elem: layout.n_sym_elem,
                off_sym_elem: layout.off_sym_elem,
                n_in: layout.n_in,
                off_in: layout.off_in,
                n_instanceof: layout.n_instanceof,
                off_instanceof: layout.off_instanceof,
                n_construct: layout.n_construct,
                off_construct: layout.off_construct,
                n_super: layout.n_super,
                off_super: layout.off_super,
                n_fused_cca: layout.n_fused_cca,
                off_fused_cca: layout.off_fused_cca,
                n_fused_ms: layout.n_fused_ms,
                off_fused_ms: layout.off_fused_ms,
                n_cse_group: layout.n_cse_group,
                off_cse_group: layout.off_cse_group,
                n_inline_shape: layout.n_inline_shape,
                off_inline_shape: layout.off_inline_shape,
            };

            Self {
                raw,
                _fused_re: fused_re,
                str_switch,
                prop_switch,
                _private_cse_descs: private_cse_descs,
                _private_inline_reqs: private_inline_reqs,
                counts,
            }
        }

        /// Instantiate a slab for a **shared** compiled chunk using `&Vm` (read-only shape lookup).
        /// Returns `None` if an `alloc_required` shape recipe does not yet exist in `vm`.
        pub(super) fn try_instantiate_shared(
            layout: &LoopIcSlabLayout,
            vm: &Vm,
            cse_descs: &[CseGroupDesc],
            inline_reqs: &[InlineShapeReq],
        ) -> Option<Self> {
            let mut resolved = Vec::with_capacity(layout.shape_recipes.len());
            for slot in &layout.shape_recipes {
                match vm.heap.shapes.find_canonical_recipe(&slot.recipe) {
                    Some(sid) => resolved.push(sid),
                    None if slot.alloc_required => return None,
                    None => resolved.push(u32::MAX),
                }
            }
            Some(Self::build_core(
                layout,
                vm,
                &resolved,
                cse_descs,
                inline_reqs,
                Box::new([]),
                Box::new([]),
            ))
        }

        /// Instantiate a slab for a **shared** compiled chunk during hydration (`&mut Vm`),
        /// pre-creating every canonical shape and durably marking its prototype chain with
        /// `FLAG_IS_PROTO` so Request #1 hits hot ICs immediately and any prototype mutation
        /// bumps `vm.proto_epoch`.
        pub(super) fn instantiate_shared_mut(
            layout: &LoopIcSlabLayout,
            vm: &mut Vm,
            cse_descs: &[CseGroupDesc],
            inline_reqs: &[InlineShapeReq],
        ) -> Self {
            fn mark_req_protos(vm: &mut Vm, req: &InlineShapeReq) {
                for &(_, kind) in &req.known_this_props {
                    match kind {
                        KnownSlotKind::ProtoInline { proto_oid, .. }
                        | KnownSlotKind::ProtoOverflow { proto_oid, .. } => {
                            vm.mark_checkpoint_proto_durable(proto_oid);
                        }
                        _ => {}
                    }
                }
                for sub in &req.depth2_this_calls {
                    mark_req_protos(vm, sub);
                }
            }
            let mut resolved = Vec::with_capacity(layout.shape_recipes.len());
            for slot in &layout.shape_recipes {
                vm.mark_checkpoint_proto_durable(slot.recipe.proto_oid);
                let sid = vm.heap.shapes.resolve_canonical_recipe(&slot.recipe);
                resolved.push(sid);
            }
            for init in &layout.inits {
                if let SlabCellInit::PropMru { proto_oid, .. } = *init {
                    if proto_oid != u32::MAX {
                        vm.mark_checkpoint_proto_durable(proto_oid);
                    }
                }
            }
            for desc in cse_descs {
                for m in &desc.members {
                    match m.kind {
                        KnownSlotKind::ProtoInline { proto_oid, .. }
                        | KnownSlotKind::ProtoOverflow { proto_oid, .. } => {
                            vm.mark_checkpoint_proto_durable(proto_oid);
                        }
                        _ => {}
                    }
                }
                for rc in &desc.recv_calls {
                    mark_req_protos(vm, rc);
                }
            }
            for req in inline_reqs {
                mark_req_protos(vm, req);
            }
            Self::build_core(
                layout,
                vm,
                &resolved,
                cse_descs,
                inline_reqs,
                Box::new([]),
                Box::new([]),
            )
        }

        /// Instantiate a slab for a **private** compiled chunk, owning `cse_descs` & `inline_reqs`.
        pub(super) fn instantiate_private(
            layout: &LoopIcSlabLayout,
            vm: &Vm,
            resolved_shapes: &[u32],
            cse_descs: Box<[CseGroupDesc]>,
            inline_reqs: Box<[InlineShapeReq]>,
        ) -> Self {
            // SAFETY: `Box<[T]>` has a stable heap address when moved into `Self`!
            let cse_slice: &[CseGroupDesc] = unsafe {
                std::slice::from_raw_parts(cse_descs.as_ptr(), cse_descs.len())
            };
            let req_slice: &[InlineShapeReq] = unsafe {
                std::slice::from_raw_parts(inline_reqs.as_ptr(), inline_reqs.len())
            };
            Self::build_core(
                layout,
                vm,
                resolved_shapes,
                cse_slice,
                req_slice,
                cse_descs,
                inline_reqs,
            )
        }

        fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) {
            let c = self.counts;
            unsafe {
                for cell in Self::slice_mut::<LoopPropIcCell>(&mut self.raw, c.off_prop, c.n_prop) {
                    let mut scrubbed = false;
                    for i in 0..4 {
                        if cell.proto_oids[i] != u32::MAX && (cell.proto_oids[i] as usize) >= obj_wm
                        {
                            cell.shapes[i] = u32::MAX;
                            cell.offs[i] = 0;
                            cell.proto_oids[i] = u32::MAX;
                            scrubbed = true;
                        }
                    }
                    if scrubbed {
                        cell.epoch = u64::MAX;
                    }
                    let sv = Value::from_bits(cell.str_val);
                    if sv.as_obj_id().is_some_and(|o| (o as usize) >= obj_wm)
                        || sv.as_str_id().is_some_and(|s| (s as usize) >= str_wm)
                    {
                        cell.str_val = Value::EMPTY.bits();
                        cell.str_epoch = u64::MAX;
                    }
                }
                for cell in Self::slice_mut::<LoopCallIcCell>(&mut self.raw, c.off_call, c.n_call) {
                    let bad = [cell.callee0, cell.callee1, cell.callee2, cell.callee3]
                        .iter()
                        .any(|&v| {
                            Value::from_bits(v)
                                .as_obj_id()
                                .is_some_and(|o| (o as usize) >= obj_wm)
                        });
                    if bad {
                        *cell = LoopCallIcCell::EMPTY;
                    }
                }
                for cell in Self::slice_mut::<LoopStrConstCell>(
                    &mut self.raw,
                    c.off_str_const,
                    c.n_str_const,
                ) {
                    if Value::from_bits(cell.val_bits)
                        .as_str_id()
                        .is_some_and(|s| (s as usize) >= str_wm)
                    {
                        cell.val_bits = 0;
                        cell.gc_gen = u64::MAX;
                    }
                }
                for cell in Self::slice_mut::<LoopStrElemIcCell>(
                    &mut self.raw,
                    c.off_str_elem,
                    c.n_str_elem,
                ) {
                    if cell
                        .entries
                        .iter()
                        .any(|e| e.str_id != u32::MAX && (e.str_id as usize) >= str_wm)
                    {
                        cell.gc_gen = u64::MAX;
                        for e in &mut cell.entries {
                            e.shape_id = u32::MAX;
                            e.str_id = u32::MAX;
                        }
                    }
                }
                for cell in Self::slice_mut::<LoopSetStrElemIcCell>(
                    &mut self.raw,
                    c.off_set_str_elem,
                    c.n_set_str_elem,
                ) {
                    if cell
                        .entries
                        .iter()
                        .any(|e| e.str_id != u32::MAX && (e.str_id as usize) >= str_wm)
                    {
                        cell.valid_epoch = u64::MAX;
                        for e in &mut cell.entries {
                            e.shape_id = u32::MAX;
                            e.str_id = u32::MAX;
                        }
                    }
                }
                for cell in Self::slice_mut::<LoopSymElemIcCell>(
                    &mut self.raw,
                    c.off_sym_elem,
                    c.n_sym_elem,
                ) {
                    if cell
                        .entries
                        .iter()
                        .any(|e| e.proto_oid != u32::MAX && (e.proto_oid as usize) >= obj_wm)
                    {
                        *cell = LoopSymElemIcCell::EMPTY;
                    }
                }
                for cell in Self::slice_mut::<LoopInIcCell>(&mut self.raw, c.off_in, c.n_in) {
                    let bad = cell.keys.iter().any(|&k| {
                        let v = Value::from_bits(k);
                        v.as_str_id().is_some_and(|s| (s as usize) >= str_wm)
                            || v.as_obj_id().is_some_and(|o| (o as usize) >= obj_wm)
                    });
                    if bad {
                        *cell = LoopInIcCell::EMPTY;
                    }
                }
                for cell in Self::slice_mut::<LoopInstanceofIcCell>(
                    &mut self.raw,
                    c.off_instanceof,
                    c.n_instanceof,
                ) {
                    if (cell.rhs_oid != u32::MAX && (cell.rhs_oid as usize) >= obj_wm)
                        || (cell.target_proto != u32::MAX && (cell.target_proto as usize) >= obj_wm)
                    {
                        *cell = LoopInstanceofIcCell::EMPTY;
                    }
                }
                for cell in Self::slice_mut::<ConstructIcCell>(
                    &mut self.raw,
                    c.off_construct,
                    c.n_construct,
                ) {
                    if cell.ctor_oid != u32::MAX && (cell.ctor_oid as usize) >= obj_wm {
                        *cell = ConstructIcCell::EMPTY;
                    }
                }
                for cell in
                    Self::slice_mut::<LoopSuperIcCell>(&mut self.raw, c.off_super, c.n_super)
                {
                    let bad = |k: u64, t: u64| -> bool {
                        if k == u64::MAX {
                            return false;
                        }
                        ((k >> 32) as usize) >= obj_wm
                            || ((k as u32) as usize) >= obj_wm
                            || ((t as u32) as usize) >= obj_wm
                    };
                    if bad(cell.key0, cell.target0) || bad(cell.key1, cell.target1) {
                        *cell = LoopSuperIcCell::EMPTY;
                    }
                }
                for cell in Self::slice_mut::<LoopFusedCharCodeAtCell>(
                    &mut self.raw,
                    c.off_fused_cca,
                    c.n_fused_cca,
                ) {
                    cell.valid_proto_epoch = u64::MAX;
                }
                for cell in Self::slice_mut::<LoopFusedMapSetCell>(
                    &mut self.raw,
                    c.off_fused_ms,
                    c.n_fused_ms,
                ) {
                    cell.valid_proto_epoch = u64::MAX;
                    cell.allow_mask = 0;
                }
                for cell in Self::slice_mut::<LoopCseGroupCell>(
                    &mut self.raw,
                    c.off_cse_group,
                    c.n_cse_group,
                ) {
                    cell.valid_shape = u32::MAX;
                }
                for cell in Self::slice_mut::<LoopInlineShapeCell>(
                    &mut self.raw,
                    c.off_inline_shape,
                    c.n_inline_shape,
                ) {
                    cell.valid_shape = u32::MAX;
                }
                for cell in Self::slice_mut::<LoopSetPropIcCell>(&mut self.raw, c.off_set, c.n_set)
                {
                    if cell.epoch != 0 {
                        cell.epoch = u64::MAX;
                    }
                }
            }
            for cell in self.str_switch.iter_mut() {
                cell.gc_gen = u64::MAX;
            }
            for cell in self.prop_switch.iter_mut() {
                cell.valid_epoch = u64::MAX;
                cell.expected_root_bits = 0;
                cell.mode = 0;
            }
        }
    }

    /// VM-local indexed container of [`LoopIcSlab`]s mirrored into `Vm::loop_ic_bases_ptr`.
    #[derive(Default)]
    pub(super) struct LoopIcStore {
        slabs: Vec<Option<LoopIcSlab>>,
        bases: Box<[*mut u8]>,
        retired_slabs: Vec<LoopIcSlab>,
    }

    impl LoopIcStore {
        #[inline]
        pub(super) fn bases_ptr(&self) -> *const *mut u8 {
            if self.bases.is_empty() {
                std::ptr::null()
            } else {
                self.bases.as_ptr()
            }
        }

        pub(super) fn install(&mut self, chunk_idx: usize, slab: LoopIcSlab) {
            if chunk_idx >= self.slabs.len() {
                let new_len = (chunk_idx + 1).next_power_of_two().max(64);
                self.slabs.resize_with(new_len, || None);
                let mut new_bases = vec![std::ptr::null_mut(); new_len].into_boxed_slice();
                let copy_len = self.bases.len().min(new_len);
                new_bases[..copy_len].copy_from_slice(&self.bases[..copy_len]);
                self.bases = new_bases;
            }
            let ptr = slab.base_ptr();
            if let Some(old) = self.slabs[chunk_idx].replace(slab) {
                self.retired_slabs.push(old);
            }
            self.bases[chunk_idx] = ptr;
        }

        pub(super) fn evict_above_watermarks(&mut self, obj_wm: usize, str_wm: usize) {
            for slab in self.slabs.iter_mut().flatten() {
                slab.evict_above_watermarks(obj_wm, str_wm);
            }
        }

        pub(super) fn forget_chunks_from(&mut self, chunks_len: usize) {
            for idx in chunks_len..self.slabs.len() {
                if let Some(old) = self.slabs[idx].take() {
                    self.retired_slabs.push(old);
                }
                self.bases[idx] = std::ptr::null_mut();
            }
        }

        pub(super) fn reclaim_retired(&mut self) {
            self.retired_slabs.clear();
        }
    }

    /// Immutable, thread-safe (`Send + Sync`) compiled Tier-2 Loop chunk stored in [`SharedLoopPool`].
    pub(super) struct SharedLoopChunk {
        pub(super) _exec_mem: Arc<Mutex<ExecMem>>,
        pub(super) _chunk_code: Arc<kodra_bytecode::ChunkCode>,
        pub(super) chunk_idx: u32,
        pub(super) emit_tier3_check: bool,
        pub(super) func: JitFn,
        pub(super) fn1: Option<JitFn1>,
        pub(super) cmp2: Option<JitCmp2Fn>,
        pub(super) osr_fn: Option<JitOsrFn>,
        #[allow(dead_code)]
        pub(super) code_bytes: usize,
        pub(super) slab_layout: LoopIcSlabLayout,
        pub(super) cse_descs: Box<[CseGroupDesc]>,
        pub(super) inline_reqs: Box<[InlineShapeReq]>,
    }

    // SAFETY: Machine code bytes live inside `_exec_mem` (`Arc<Mutex<ExecMem>>`, immutable once
    // published), `_chunk_code` pins the bytecode, `cse_descs`/`inline_reqs` are immutable POD+Vec,
    // and all mutable per-VM state lives in each VM's private `LoopIcSlab`!
    unsafe impl Send for SharedLoopChunk {}
    unsafe impl Sync for SharedLoopChunk {}

    include!("cold_thunks.rs");
    include!("helpers_ic.rs");
    include!("analyze.rs");
    struct LoopEmitter<'a> {
        a: Assembler,
        chunk_idx: usize,
        chunk: &'a Chunk,
        plan: LoopPlan,
        cells_off: i32,
        handlers_off: i32,
        finally_stack_off: i32,
        iters_off: i32,
        ta_hoist_off: i32,
        cse_off: i32,
        inline_this_off: i32,
        split_recv_ptr_off: i32,
        vmatch_off: i32,
        vkeys_off: i32,
        entry_nt_off: i32,
        regs_off: i32,
        frame_bytes: i32,
        max_direct_depth: usize,
        #[allow(dead_code)]
        objects_ptr_fixed: bool,
        emit_tier3_check: bool,
        has_ic_slab: bool,
        /// `Some(fp)` when attempting to publish this chunk to `SharedLoopPool`.
        share_fp: Option<BundleSnapshotFp>,
        /// Flipped to `true` if emission encounters any non-shareable post-checkpoint VM ID.
        share_aborted: bool,
        /// Optional `BaseRuntimeImage` prefix fingerprint for cross-entrypoint sharing (`setup.js`).
        base_share_fp: Option<BundleSnapshotFp>,
        /// Stays `true` iff every emitted ID is strictly invariant across all VMs cloned from `base_share_fp`.
        base_share_ok: bool,
        /// Slab byte layout + dynamic post-checkpoint `shape_recipes` + pre-seed `inits`.
        slab_layout: LoopIcSlabLayout,
        /// Deduplication map `(compiling_vm_shape_id -> local_shapes_slot)` for post-checkpoint shapes.
        shape_slot_map: FxHashMap<u32, u32>,
        /// Compiling VM's local `ShapeId` for each `local_shapes[slot]` (used if private fallback).
        shape_local_ids: Vec<u32>,
        self_kernel_lbl: Option<Label>,
        self_entry_lbl: Option<Label>,
        epilogue_lbl: Label,
        return_unwind_lbl: Label,
        exc_lbl: Label,
        exc_ret_lbl: Label,
        stack_ovf_lbl: Label,
        gc_call_unwind_lbl: Option<Label>,
        gc_spill_lbl: Option<Label>,
        has_prepared_gc_unwind: bool,
        pc_labels: Vec<Label>,
        inline_stack: Vec<InlineFrameState<'a>>,
        /// Live caller CSE slot mask when currently emitting inside a pure inlined callee.
        active_caller_cse_mask: u8,
        /// Active specialized receiver shape inside a `ShapeSplitRegion` arm.
        active_split_recv: Option<SplitRecvState>,
        /// Local PC labels while emitting a `ShapeSplitRegion` arm or fallback.
        split_arm_labels: Option<SplitArmLabels>,
        /// Single-basic-block `LastDef` register forwarding tracker (`Rax` holds exact raw value of vreg).
        last_rax_vreg: Option<u16>,
        prop_arena_idx: usize,
        set_arena_idx: usize,
        call_arena_idx: usize,
        str_const_arena_idx: usize,
        str_elem_arena_idx: usize,
        set_str_elem_arena_idx: usize,
        sym_elem_arena_idx: usize,
        obj_lit_arena_idx: usize,
        in_arena_idx: usize,
        instanceof_arena_idx: usize,
        construct_arena_idx: usize,
        super_arena_idx: usize,
        fused_re_arena_idx: usize,
        fused_cca_arena_idx: usize,
        fused_ms_arena_idx: usize,
        cse_group_arena_idx: usize,
        inline_shape_arena_idx: usize,
        pending_cse_groups: Vec<(usize, usize, ShapeRef)>,
        built_cse_descs: Vec<CseGroupDesc>,
        built_inline_reqs: Vec<InlineShapeReq>,
        built_recv_cse_reqs: FxHashMap<usize, Option<InlineShapeReq>>,
        str_switch_arena_idx: usize,
        prop_switch_arena_idx: usize,
        #[allow(dead_code)]
        cold_thunks: ColdThunkTable,
        callee_hints_cache: &'a mut FxHashMap<(usize, u8), std::rc::Rc<CalleeLocalHints>>,
        vm: &'a Vm,
    }

    #[derive(Clone, Copy)]
    enum ShapeOperand {
        Imm(u32),
        LocalSlot(usize),
    }

    impl<'a> LoopEmitter<'a> {
        #[inline]
        fn check_share_chunk(&mut self, cidx: usize) {
            if let Some(fp) = self.share_fp {
                if cidx >= fp.chunks_len as usize {
                    self.share_aborted = true;
                }
            }
            if let Some(bfp) = self.base_share_fp {
                if cidx >= bfp.chunks_len as usize {
                    self.base_share_ok = false;
                }
            }
        }

        #[inline]
        fn check_share_oid(&mut self, oid: u32) {
            if let Some(fp) = self.share_fp {
                if oid != u32::MAX && oid >= fp.objects_len {
                    self.share_aborted = true;
                }
            }
            if oid != u32::MAX {
                self.base_share_ok = false;
            }
        }

        #[inline]
        fn check_share_str_id(&mut self, sid: u32) {
            if let Some(fp) = self.share_fp {
                if sid != u32::MAX && sid >= fp.strings_len {
                    self.share_aborted = true;
                }
            }
            if sid != u32::MAX {
                self.base_share_ok = false;
            }
        }

        #[inline]
        fn check_share_uv_id(&mut self, uid: u32) {
            if let Some(fp) = self.share_fp {
                if uid >= fp.upvalues_len {
                    self.share_aborted = true;
                }
            }
            self.base_share_ok = false;
        }

        #[inline]
        fn check_share_proto_epoch(&mut self, epoch: u64) {
            if self.share_fp.is_some() && epoch != self.vm.proto_epoch {
                self.share_aborted = true;
            }
            if self.base_share_fp.is_some() && epoch != self.vm.proto_epoch {
                self.base_share_ok = false;
            }
        }

        /// Compare `vm.proto_epoch` against `expected_epoch` (`ZF=1` iff equal).
        /// For shared/checkpointed compiles (`self.share_fp.is_some()`), compares dynamically
        /// against `[Rbx + VM_CKPT_BASE_PROTO_EPOCH_OFF]` (2 instructions, 0 `imm64`, survives
        /// clean `restore_request_checkpoint` epoch bumps across all VMs in the pool!).
        #[inline]
        fn emit_cmp_proto_epoch(&mut self, tmp1: Reg, tmp2: Reg, expected_epoch: u64) {
            self.check_share_proto_epoch(expected_epoch);
            self.a.mov_rm64(tmp1, Reg::Rbx, VM_PROTO_EPOCH_OFF);
            if self.share_fp.is_some() {
                self.a
                    .cmp_rm64(tmp1, Reg::Rbx, VM_CKPT_BASE_PROTO_EPOCH_OFF);
            } else {
                self.a.mov_r_imm64(tmp2, expected_epoch);
                self.a.cmp_rr(tmp1, tmp2);
            }
        }

        #[inline]
        fn check_share_pre_ckpt_shape(&mut self, sid: u32) {
            if let Some(fp) = self.share_fp {
                if sid >= fp.shapes_len {
                    self.share_aborted = true;
                }
            }
            if let Some(bfp) = self.base_share_fp {
                if sid >= bfp.shapes_len {
                    self.base_share_ok = false;
                }
            }
        }

        fn check_share_inline_req(&mut self, req: &InlineShapeReq) {
            self.check_share_chunk(req.callee_chunk_idx);
            self.check_share_proto_epoch(req.expected_proto_epoch);
            for &uid in &req.closed_uv_ids {
                self.check_share_uv_id(uid);
            }
            for &(_, kind) in &req.known_this_props {
                match kind {
                    KnownSlotKind::ProtoInline { proto_oid, .. }
                    | KnownSlotKind::ProtoOverflow { proto_oid, .. } => {
                        self.check_share_oid(proto_oid);
                    }
                    _ => {}
                }
            }
            for sub in &req.depth2_this_calls {
                self.check_share_inline_req(sub);
            }
        }

        /// Register `sid` for per-VM `local_shapes[slot]` indirection when `can_share()` and
        /// `sid >= fp.shapes_len`. Returns `ShapeOperand::Imm(sid)` with ZERO overhead for
        /// pre-checkpoint shapes or private compiles!
        fn shape_operand(&mut self, sid: u32, alloc_required: bool) -> ShapeOperand {
            let Some(fp) = self.share_fp else {
                return ShapeOperand::Imm(sid);
            };
            if self.share_aborted || sid < fp.shapes_len {
                if let Some(bfp) = self.base_share_fp {
                    if sid >= bfp.shapes_len {
                        self.base_share_ok = false;
                    }
                }
                return ShapeOperand::Imm(sid);
            }
            if !self.has_ic_slab {
                self.share_aborted = true;
                self.base_share_ok = false;
                return ShapeOperand::Imm(sid);
            }
            if let Some(&slot) = self.shape_slot_map.get(&sid) {
                if alloc_required {
                    self.slab_layout.shape_recipes[slot as usize].alloc_required = true;
                }
                return ShapeOperand::LocalSlot(
                    self.slab_layout.local_shapes_off + (slot as usize) * 4,
                );
            }
            match self
                .vm
                .heap
                .shapes
                .extract_canonical_recipe(sid, fp.objects_len as usize, fp.interner_len as usize)
            {
                Some(recipe) => {
                    if let Some(bfp) = self.base_share_fp {
                        let base_recipe_ok = (recipe.proto_oid == kodra_vm::shape::INVALID_OBJ
                            || recipe.proto_oid == bfp.object_proto
                            || recipe.proto_oid == bfp.array_proto
                            || recipe.proto_oid == bfp.string_proto)
                            && recipe.prop_order.iter().all(|a| a.0 < bfp.interner_len);
                        if !base_recipe_ok {
                            self.base_share_ok = false;
                        }
                    }
                    let slot = self.slab_layout.shape_recipes.len() as u32;
                    self.slab_layout.shape_recipes.push(LoopShapeRecipeSlot {
                        recipe,
                        alloc_required,
                    });
                    self.shape_local_ids.push(sid);
                    self.shape_slot_map.insert(sid, slot);
                    ShapeOperand::LocalSlot(
                        self.slab_layout.local_shapes_off + (slot as usize) * 4,
                    )
                }
                None => {
                    self.share_aborted = true;
                    self.base_share_ok = false;
                    ShapeOperand::Imm(sid)
                }
            }
        }

        /// Record a `ShapeRef` for pre-seeding a VM-local IC cell (never aborts sharing if a
        /// post-checkpoint shape isn't canonical — simply degrades that pre-seed to `ShapeRef::None`
        /// so the cell starts empty and warms on first use!).
        fn shape_ref_for_preseed(&mut self, sid: u32) -> ShapeRef {
            if sid == u32::MAX {
                return ShapeRef::None;
            }
            let Some(fp) = self.share_fp else {
                return ShapeRef::Direct(sid);
            };
            if self.share_aborted || sid < fp.shapes_len {
                if let Some(bfp) = self.base_share_fp {
                    if sid >= bfp.shapes_len {
                        self.base_share_ok = false;
                    }
                }
                return ShapeRef::Direct(sid);
            }
            if let Some(&slot) = self.shape_slot_map.get(&sid) {
                return ShapeRef::Recipe(slot);
            }
            match self
                .vm
                .heap
                .shapes
                .extract_canonical_recipe(sid, fp.objects_len as usize, fp.interner_len as usize)
            {
                Some(recipe) => {
                    if let Some(bfp) = self.base_share_fp {
                        let base_recipe_ok = (recipe.proto_oid == kodra_vm::shape::INVALID_OBJ
                            || recipe.proto_oid == bfp.object_proto
                            || recipe.proto_oid == bfp.array_proto
                            || recipe.proto_oid == bfp.string_proto)
                            && recipe.prop_order.iter().all(|a| a.0 < bfp.interner_len);
                        if !base_recipe_ok {
                            self.base_share_ok = false;
                        }
                    }
                    let slot = self.slab_layout.shape_recipes.len() as u32;
                    self.slab_layout.shape_recipes.push(LoopShapeRecipeSlot {
                        recipe,
                        alloc_required: false,
                    });
                    self.shape_local_ids.push(sid);
                    self.shape_slot_map.insert(sid, slot);
                    ShapeRef::Recipe(slot)
                }
                None => ShapeRef::None,
            }
        }

        /// Load `&slab[byte_off]` into `dst` (clobbers ONLY `dst`, preserves EFLAGS!).
        #[inline]
        fn emit_load_ic_ptr(&mut self, dst: Reg, byte_off: usize) {
            debug_assert!(self.has_ic_slab);
            self.a.mov_rm64(dst, Reg::Rsp, SAVE_IC_BASE_OFF);
            if byte_off != 0 {
                self.a.lea(dst, dst, byte_off as i32);
            }
        }

        /// Load `&aux_slice[elem_idx]` via `slab[aux_slot * 8]` into `dst` (clobbers ONLY `dst`, preserves EFLAGS!).
        #[inline]
        fn emit_load_aux_ic_ptr(&mut self, dst: Reg, aux_slot: usize, elem_byte_off: usize) {
            debug_assert!(self.has_ic_slab);
            self.a.mov_rm64(dst, Reg::Rsp, SAVE_IC_BASE_OFF);
            self.a.mov_rm64(dst, dst, (aux_slot * 8) as i32);
            if elem_byte_off != 0 {
                self.a.lea(dst, dst, elem_byte_off as i32);
            }
        }

        /// Compare `u32` at `[base + disp]` against `shape` (`ZF=1` on equal).
        /// Zero overhead for pre-checkpoint shapes; uses `tmp` (`!= base`) for post-checkpoint recipes.
        #[inline]
        fn emit_cmp_shape_mem(&mut self, base: Reg, disp: i32, shape: u32, tmp: Reg) {
            debug_assert!(base != tmp);
            match self.shape_operand(shape, false) {
                ShapeOperand::Imm(s) => self.a.cmp_m32_i(base, disp, s as i32),
                ShapeOperand::LocalSlot(off) => {
                    self.a.mov_rm64(tmp, Reg::Rsp, SAVE_IC_BASE_OFF);
                    self.a.mov_rm32(tmp, tmp, off as i32);
                    self.a.cmp_rm32(tmp, base, disp);
                }
            }
        }

        /// Compare 32-bit `shape_reg` against `shape` (`ZF=1` on equal).
        /// Zero overhead for pre-checkpoint shapes; uses `tmp` (`!= shape_reg`) for post-checkpoint recipes.
        #[inline]
        fn emit_cmp_shape_reg(&mut self, shape_reg: Reg, shape: u32, tmp: Reg) {
            debug_assert!(shape_reg != tmp);
            match self.shape_operand(shape, false) {
                ShapeOperand::Imm(s) => self.a.cmp32_ri(shape_reg, s as i32),
                ShapeOperand::LocalSlot(off) => {
                    self.a.mov_rm64(tmp, Reg::Rsp, SAVE_IC_BASE_OFF);
                    self.a.cmp_rm32(shape_reg, tmp, off as i32);
                }
            }
        }

        /// Store `new_shape` (`alloc_required = true`) into `[base + disp]`.
        /// Uses `tmp` (`!= base`) for post-checkpoint recipes.
        #[inline]
        fn emit_store_shape_mem(&mut self, base: Reg, disp: i32, new_shape: u32, tmp: Reg) {
            debug_assert!(base != tmp);
            match self.shape_operand(new_shape, true) {
                ShapeOperand::Imm(s) => self.a.mov_mi32(base, disp, s as i32),
                ShapeOperand::LocalSlot(off) => {
                    self.a.mov_rm64(tmp, Reg::Rsp, SAVE_IC_BASE_OFF);
                    self.a.mov_rm32(tmp, tmp, off as i32);
                    self.a.mov_mr32(base, disp, tmp);
                }
            }
        }

        #[inline]
        fn prop_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_prop + idx * std::mem::size_of::<LoopPropIcCell>()
        }
        #[inline]
        fn set_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_set + idx * std::mem::size_of::<LoopSetPropIcCell>()
        }
        #[inline]
        fn str_const_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_str_const + idx * std::mem::size_of::<LoopStrConstCell>()
        }
        #[inline]
        fn str_elem_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_str_elem + idx * std::mem::size_of::<LoopStrElemIcCell>()
        }
        #[inline]
        fn set_str_elem_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_set_str_elem + idx * std::mem::size_of::<LoopSetStrElemIcCell>()
        }
        #[inline]
        fn sym_elem_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_sym_elem + idx * std::mem::size_of::<LoopSymElemIcCell>()
        }
        #[inline]
        fn obj_lit_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_obj_lit + idx * std::mem::size_of::<LoopObjLitIcCell>()
        }
        #[inline]
        fn in_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_in + idx * std::mem::size_of::<LoopInIcCell>()
        }
        #[inline]
        fn instanceof_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_instanceof + idx * std::mem::size_of::<LoopInstanceofIcCell>()
        }
        #[inline]
        fn super_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_super + idx * std::mem::size_of::<LoopSuperIcCell>()
        }
        #[inline]
        fn fused_cca_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_fused_cca + idx * std::mem::size_of::<LoopFusedCharCodeAtCell>()
        }
        #[inline]
        fn fused_ms_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_fused_ms + idx * std::mem::size_of::<LoopFusedMapSetCell>()
        }
        #[inline]
        fn cse_group_cell_off(&self, idx: usize) -> usize {
            self.slab_layout.off_cse_group + idx * std::mem::size_of::<LoopCseGroupCell>()
        }
    }

    include!("emit_core.rs");
    include!("emit_calls.rs");
    include!("emit_props_alloc.rs");
    include!("emit_elems_loops.rs");

    impl LoopCompilerState {
        pub(super) fn compile_chunk_x64(
            &mut self,
            exec_mem: &mut ExecMem,
            vm: &Vm,
            chunk_idx: usize,
            emit_tier3_check: bool,
        ) -> JitCompileOutcome {
            let Some(chunk) = vm.program.chunks.get(chunk_idx) else {
                return JitCompileOutcome::Ineligible("bad_chunk_idx");
            };

            // Check whether this chunk is eligible for the process-wide `SharedLoopPool`.
            let proto_clean = vm.is_proto_clean_for_checkpoint();
            let base_fp_opt = vm.base_snapshot_fp().filter(|bfp| {
                chunk_idx < bfp.chunks_len as usize
                    && proto_clean
                    && vm
                        .last_ckpt_fp()
                        .is_some_and(|cfp| cfp.proto_epoch == bfp.proto_epoch)
            });
            let shared_ctx = self.shared_pool.as_ref().and_then(|pool| {
                if vm.is_request_chunk(chunk_idx) || Arc::strong_count(&chunk.shared) < 2 {
                    return None;
                }
                let fp = vm.last_ckpt_fp()?;
                if vm.gc_ran_since_checkpoint() || !proto_clean {
                    return None;
                }
                let key = SharedLoopKey {
                    fp,
                    chunk_code_ptr: Arc::as_ptr(&chunk.shared) as usize,
                    chunk_idx: chunk_idx as u32,
                    emit_tier3_check,
                };
                Some((Arc::clone(pool), fp, key, Arc::clone(&chunk.shared)))
            });

            // Fast-path pool HIT (base image prefix first, then full bundle checkpoint) BEFORE `analyze_chunk`!
            if let Some((ref pool, _, key, _)) = shared_ctx {
                let hit = base_fp_opt
                    .filter(|bfp| *bfp != key.fp)
                    .and_then(|bfp| {
                        let bkey = SharedLoopKey { fp: bfp, ..key };
                        pool.lookup(&bkey)
                    })
                    .or_else(|| pool.lookup(&key));
                if let Some(shared) = hit {
                    if let Some(slab) = LoopIcSlab::try_instantiate_shared(
                        &shared.slab_layout,
                        vm,
                        &shared.cse_descs,
                        &shared.inline_reqs,
                    ) {
                        let _ = self.cold_thunks.ensure_stub_caches();
                        if shared.slab_layout.has_slab() {
                            self.ic_store.install(chunk_idx, slab);
                        }
                        let entry = CompiledLoopEntry {
                            func: shared.func,
                            fn1: shared.fn1,
                            cmp2: shared.cmp2,
                            osr_fn: shared.osr_fn,
                        };
                        self.compiled_chunks.insert(chunk_idx, entry);
                        self.last_fn1 = entry.fn1;
                        self.last_cmp2 = entry.cmp2;
                        self.last_compiled_osr = entry.osr_fn;
                        self.adopted_shared.push(shared);
                        return JitCompileOutcome::Compiled {
                            func: entry.func,
                            tier: JitTier::BoxedOpt,
                        };
                    }
                }
            }

            let plan = match analyze_chunk(vm, chunk_idx, chunk, &mut self.callee_hints_cache) {
                Ok(p) => p,
                Err(reason) => return JitCompileOutcome::Ineligible(reason),
            };

            let mut cursor = FIXED_SPILL_BYTES;
            let cells_off = if plan.has_captured_locals {
                let off = align_up(cursor, 4);
                cursor = off + plan.frame_regs.max(1) * 4;
                off
            } else {
                0
            };
            let handlers_off = if plan.has_handlers {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 32;
                off
            } else {
                0
            };
            let finally_stack_off = if plan.has_finally {
                let off = align_up(cursor, 8);
                cursor = off + MAX_HANDLERS * 32;
                off
            } else {
                0
            };
            let iters_off = if !plan.fast_iter_regs.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.fast_iter_regs.len() * 16;
                off
            } else {
                0
            };
            let ta_hoist_off = if !plan.ta_hoist_slots.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + plan.ta_hoist_slots.len() * 16;
                off
            } else {
                0
            };
            let cse_off = if plan.cse_plan.num_slots > 0 {
                let off = align_up(cursor, 8);
                cursor = off + (plan.cse_plan.num_slots as usize) * 16;
                off
            } else {
                0
            };
            let inline_this_off = if !plan.inline_plan.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + MAX_INLINE_DEPTH * 24;
                off
            } else {
                0
            };
            let split_recv_ptr_off = if !plan.shape_split_regions.is_empty() {
                let off = align_up(cursor, 8);
                cursor = off + 16; // +0 = obj_ptr, +8 = cached ov_data_ptr
                off
            } else {
                0
            };
            let vmatch_off = if !plan.virtual_matches.is_empty() {
                let off = align_up(cursor, 16);
                cursor = off + 288;
                off
            } else {
                0
            };
            let vkeys_off = if !plan.virtual_obj_keys.is_empty() {
                let off = align_up(cursor, 16);
                cursor = off + plan.virtual_obj_keys.len() * 32;
                off
            } else {
                0
            };
            let entry_nt_off = if plan.uses_new_target {
                let off = align_up(cursor, 8);
                cursor = off + 8;
                off
            } else {
                0
            };
            let regs_off = align_up(cursor, 16);
            let min_bytes = regs_off + plan.total_frame_regs.max(1) * 8;
            let frame_bytes = if plan.has_reg_self_stub {
                // Lean self-recursive frame pushes ONLY `R13` + `pinned[0..pinned_len]` (`1..=4` pushes)
                // starting from `RSP % 16 == 8` (entry of `self_entry_lbl`).
                let push_cnt = 1 + plan.pinned_len;
                if (push_cnt & 1) == 1 {
                    align_up(min_bytes, 16)
                } else {
                    align_frame_8mod16(min_bytes)
                }
            } else {
                let fb = align_frame_8mod16(min_bytes);
                debug_assert_eq!(fb % 16, 8);
                fb
            };
            let max_direct_depth = (JIT_STACK_BUDGET_BYTES / (frame_bytes + 64)).clamp(128, 1024);

            #[derive(Default)]
            struct IcCounts {
                n_prop: usize,
                n_set: usize,
                n_call: usize,
                n_str_const: usize,
                n_str_elem: usize,
                n_set_str_elem: usize,
                n_sym_elem: usize,
                n_obj_lit: usize,
                n_in: usize,
                n_instanceof: usize,
                n_construct: usize,
                n_super: usize,
            }

            fn count_instr_ic(
                ch: &Chunk,
                ins: Instr,
                pin_map: Option<&[Option<(Reg, PinRepr)>]>,
                c: &mut IcCounts,
            ) {
                match ins.op {
                    Op::GetProp => c.n_prop += 1,
                    Op::SetProp => c.n_set += 1,
                    Op::Call | Op::CallThis => c.n_call += 1,
                    Op::LoadConst => {
                        let ci = ins.get_u32() as usize;
                        if let Some(Constant::Str(s)) = ch.consts.get(ci) {
                            if !(s.is_empty() || (s.len() == 1 && s.as_bytes()[0] < 128)) {
                                c.n_str_const += 1;
                            }
                        }
                    }
                    Op::GetElem => {
                        let key_unboxed = pin_map
                            .and_then(|pm| pm.get(ins.b as usize).copied().flatten())
                            .is_some_and(|(_, r)| r == PinRepr::UnboxedI32);
                        if !key_unboxed {
                            c.n_str_elem += 1;
                            c.n_sym_elem += 1;
                        }
                    }
                    Op::SetElem => {
                        let key_unboxed = pin_map
                            .and_then(|pm| pm.get(ins.a as usize).copied().flatten())
                            .is_some_and(|(_, r)| r == PinRepr::UnboxedI32);
                        if !key_unboxed {
                            c.n_set_str_elem += 1;
                        }
                    }
                    Op::NewObjectLiteral => {
                        let count = ins.flags as usize;
                        let site_idx = ins.a as usize;
                        if count <= INLINE_SLOTS
                            && ch
                                .obj_site_keys_opt(site_idx)
                                .is_some_and(|keys| keys.len() == count)
                        {
                            c.n_obj_lit += 1;
                        }
                    }
                    Op::In if ins.flags == 0 => c.n_in += 1,
                    Op::Instanceof => c.n_instanceof += 1,
                    Op::Construct => c.n_construct += 1,
                    Op::ConstructSpread if ins.flags == 1 => c.n_super += 1,
                    _ => {}
                }
            }

            fn count_inline_branch_ic(vm: &Vm, br: &InlineBranch, c: &mut IcCounts) {
                let callee_ch = &vm.program.chunks[br.callee_chunk_idx];
                if let Some(ee) = br.early_exit {
                    for cpc in 0..ee.prefix_end_pc {
                        count_instr_ic(callee_ch, callee_ch.code[cpc], None, c);
                    }
                    for cpc in ee.exit_block_pc..(ee.exit_block_pc + ee.exit_block_len) {
                        if cpc >= ee.prefix_end_pc {
                            count_instr_ic(callee_ch, callee_ch.code[cpc], None, c);
                        }
                    }
                    return;
                }
                for (cpc, &ins) in callee_ch.code.iter().enumerate() {
                    if br.is_nested_fused_get_prop(cpc) {
                        continue;
                    }
                    if let Some(nsite) = br.nested_site_at_pc(cpc) {
                        for nb in &nsite.branches {
                            count_inline_branch_ic(vm, nb, c);
                        }
                        continue;
                    }
                    count_instr_ic(callee_ch, ins, None, c);
                }
            }

            let mut counts = IcCounts::default();
            for (pc, &ins) in chunk.code.iter().enumerate() {
                if plan.skip_pc[pc] || plan.fused_add_bitor.get(pc).copied().flatten().is_some() {
                    continue;
                }
                if plan.fused_math_floor.get(pc).copied().flatten().is_some() {
                    continue;
                }
                if plan.int_switches.get(pc).and_then(|o| o.as_ref()).is_some()
                    || plan.str_switches.iter().any(|s| s.start_pc == pc)
                    || plan.prop_switches.iter().any(|s| s.start_pc == pc)
                    || plan.fused_regexp_tests.get(pc).copied().flatten().is_some()
                    || plan.fused_spread_str_len.get(pc).copied().flatten().is_some()
                    || plan.fused_char_code_at.get(pc).copied().flatten().is_some()
                    || plan.fused_map_set.get(pc).copied().flatten().is_some()
                {
                    continue;
                }
                if !matches!(
                    plan.sroa_pc_actions.get(pc).copied().unwrap_or(SroaPcAction::None),
                    SroaPcAction::None
                ) {
                    continue;
                }
                if plan.virtual_matches.iter().any(|vm_plan| {
                    vm_plan.exec_pc == pc || vm_plan.skip_pcs[pc] || vm_plan.uses_at_pc[pc].is_some()
                }) || plan.virtual_obj_keys.iter().any(|vk_plan| {
                    vk_plan.call_pc == pc || vk_plan.skip_pcs[pc] || vk_plan.uses_at_pc[pc].is_some()
                }) || plan.vkeys_val_loads.get(pc).copied().flatten().is_some()
                {
                    continue;
                }
                let mult = plan
                    .shape_split_regions
                    .iter()
                    .find(|r| pc >= r.start_pc && pc < r.end_pc)
                    .map_or(1usize, |r| (r.shape_count as usize) + 1);
                for _ in 0..mult {
                    if plan.inline_plan.is_fused_get_prop(pc) {
                        continue;
                    }
                    if let Some(site) = plan.inline_plan.site_at_pc(pc) {
                        for br in &site.branches {
                            count_inline_branch_ic(vm, br, &mut counts);
                        }
                        continue;
                    }
                    count_instr_ic(chunk, ins, Some(&plan.pin_map), &mut counts);
                }
            }
            let IcCounts {
                n_prop,
                n_set,
                n_call,
                n_str_const,
                n_str_elem,
                n_set_str_elem,
                n_sym_elem,
                n_obj_lit,
                n_in,
                n_instanceof,
                n_construct,
                n_super,
            } = counts;
            let n_fused_re = plan
                .fused_regexp_tests
                .iter()
                .filter(|x| x.is_some())
                .count();
            let n_fused_cca = plan
                .fused_char_code_at
                .iter()
                .filter(|x| x.is_some())
                .count();
            let fused_ms_kinds: Vec<u8> = plan
                .fused_map_set
                .iter()
                .flatten()
                .map(|fms| fms.kind as u8)
                .collect();
            let mut n_cse_group = 0usize;
            let mut n_inline_shape = 0usize;
            for pc in 0..chunk.code.len() {
                let mult = plan
                    .shape_split_regions
                    .iter()
                    .find(|r| pc >= r.start_pc && pc < r.end_pc)
                    .map_or(1usize, |r| (r.shape_count as usize) + 1);
                if matches!(
                    plan.cse_plan.ops.get(pc),
                    Some(CseSlotOp::StartGroup { .. })
                ) {
                    n_cse_group += mult;
                }
                if plan
                    .inline_plan
                    .site_at_pc(pc)
                    .is_some_and(|s| s.branches.len() == 1)
                {
                    n_inline_shape += mult;
                }
            }
            let str_switch_specs: Vec<(u32, Vec<u32>)> = plan
                .str_switches
                .iter()
                .map(|sw| (chunk_idx as u32, sw.const_indices.clone()))
                .collect();
            let prop_switch_specs: Vec<PropSwitchSpec> = plan
                .prop_switches
                .iter()
                .map(|ps| PropSwitchSpec {
                    chunk_idx: chunk_idx as u32,
                    start_pc: ps.start_pc as u32,
                    root_is_global: ps.root_is_global,
                    root_uv_idx: ps.root_uv_idx,
                    root_atom: ps.root_atom,
                    mid_atom: ps.mid_atom,
                    mid_ic_idx: ps.mid_ic_idx,
                    leaf_atoms: ps.leaf_atoms.clone(),
                    leaf_ic_indices: ps.leaf_ic_indices.clone(),
                })
                .collect();

            // Force a slab header whenever codegen may dynamically append post-checkpoint
            // `local_shapes` slots (inline guards, shape-split arms, or pre-frame self_prop_leaf).
            let force_slab = shared_ctx.is_some()
                && (!plan.inline_plan.is_empty()
                    || !plan.shape_split_regions.is_empty()
                    || plan.self_prop_leaf.is_some());
            let slab_layout = LoopIcSlabLayout::new(
                n_prop,
                n_set,
                n_call,
                n_str_const,
                n_str_elem,
                n_set_str_elem,
                n_sym_elem,
                n_obj_lit,
                n_in,
                n_instanceof,
                n_construct,
                n_super,
                n_fused_re,
                n_fused_cca,
                fused_ms_kinds,
                n_cse_group,
                n_inline_shape,
                str_switch_specs,
                prop_switch_specs,
                plan.snapshot_proto_epoch,
                force_slab,
            );
            let has_ic_slab = slab_layout.has_slab();

            let objects_ptr_fixed = vm.heap.objects.is_fixed_mmap()
                && vm.heap.objects.capacity() >= OBJECTS_ARENA_FIXED_CAP;

            let split_extra_ops: usize = plan
                .shape_split_regions
                .iter()
                .map(|r| (r.end_pc - r.start_pc) * (r.shape_count as usize + 1))
                .sum();
            let mut a = Assembler::with_capacity(
                256 + (chunk.code.len() + plan.inline_plan.total_inlined_ops + split_extra_ops)
                    * 64,
            );
            let self_kernel_lbl = plan.self_int_kernel.as_ref().map(|_| a.create_label());
            let self_entry_lbl = plan.has_reg_self_stub.then(|| a.create_label());
            let epilogue_lbl = a.create_label();
            let return_unwind_lbl = a.create_label();
            let exc_lbl = a.create_label();
            let exc_ret_lbl = a.create_label();
            let stack_ovf_lbl = a.create_label();
            let mut pc_labels = Vec::with_capacity(chunk.code.len());
            for _ in 0..chunk.code.len() {
                pc_labels.push(a.create_label());
            }

            let cold_thunks = self.cold_thunks.ensure_stub_caches();
            let share_fp = shared_ctx.as_ref().map(|(_, fp, _, _)| *fp);
            let base_share_fp = if share_fp.is_some() { base_fp_opt } else { None };
            let mut emitter = LoopEmitter {
                a,
                chunk_idx,
                chunk,
                plan,
                cells_off: cells_off as i32,
                handlers_off: handlers_off as i32,
                finally_stack_off: finally_stack_off as i32,
                iters_off: iters_off as i32,
                ta_hoist_off: ta_hoist_off as i32,
                cse_off: cse_off as i32,
                inline_this_off: inline_this_off as i32,
                split_recv_ptr_off: split_recv_ptr_off as i32,
                vmatch_off: vmatch_off as i32,
                vkeys_off: vkeys_off as i32,
                entry_nt_off: entry_nt_off as i32,
                regs_off: regs_off as i32,
                frame_bytes: frame_bytes as i32,
                max_direct_depth,
                objects_ptr_fixed,
                emit_tier3_check,
                has_ic_slab,
                share_fp,
                share_aborted: false,
                base_share_fp,
                base_share_ok: base_share_fp.is_some(),
                slab_layout,
                shape_slot_map: FxHashMap::default(),
                shape_local_ids: Vec::new(),
                self_kernel_lbl,
                self_entry_lbl,
                epilogue_lbl,
                return_unwind_lbl,
                exc_lbl,
                exc_ret_lbl,
                stack_ovf_lbl,
                gc_call_unwind_lbl: None,
                gc_spill_lbl: None,
                has_prepared_gc_unwind: false,
                pc_labels,
                inline_stack: Vec::new(),
                active_caller_cse_mask: 0,
                active_split_recv: None,
                split_arm_labels: None,
                last_rax_vreg: None,
                prop_arena_idx: 0,
                set_arena_idx: 0,
                call_arena_idx: 0,
                str_const_arena_idx: 0,
                str_elem_arena_idx: 0,
                set_str_elem_arena_idx: 0,
                sym_elem_arena_idx: 0,
                obj_lit_arena_idx: 0,
                in_arena_idx: 0,
                instanceof_arena_idx: 0,
                construct_arena_idx: 0,
                super_arena_idx: 0,
                fused_re_arena_idx: 0,
                fused_cca_arena_idx: 0,
                fused_ms_arena_idx: 0,
                cse_group_arena_idx: 0,
                inline_shape_arena_idx: 0,
                pending_cse_groups: Vec::new(),
                built_cse_descs: Vec::new(),
                built_inline_reqs: Vec::new(),
                built_recv_cse_reqs: FxHashMap::default(),
                str_switch_arena_idx: 0,
                prop_switch_arena_idx: 0,
                cold_thunks,
                callee_hints_cache: &mut self.callee_hints_cache,
                vm,
            };
            emitter.check_share_chunk(chunk_idx);

            emitter.emit_prologue();
            emitter.emit_body();
            emitter.emit_tails();

            // Finalize self-healing `CseGroupDesc` descriptors after all `CallRecvCse` inlined
            // branches have recorded their exact `InlineShapeReq`s.
            let pending_cse = std::mem::take(&mut emitter.pending_cse_groups);
            for (start_pc, gcell_idx, shape_ref) in pending_cse {
                let mut desc_idx_opt = None;
                if let Some(info) = emitter.plan.cse_plan.group_info_at(start_pc) {
                    let mut recv_calls = Vec::new();
                    let mut all_ok = true;
                    for &cpc in &info.call_pcs {
                        match emitter.built_recv_cse_reqs.get(&cpc) {
                            Some(Some(req)) => recv_calls.push(req.clone()),
                            Some(None) => {}
                            None => {
                                all_ok = false;
                                break;
                            }
                        }
                    }
                    if all_ok {
                        let desc = CseGroupDesc {
                            require_plain_kind: info.require_plain_kind,
                            has_proto_member: info.has_proto_member || !recv_calls.is_empty(),
                            expected_proto_epoch: emitter.plan.snapshot_proto_epoch,
                            members: info.members.clone(),
                            recv_calls,
                        };
                        emitter.check_share_proto_epoch(desc.expected_proto_epoch);
                        for m in &desc.members {
                            match m.kind {
                                KnownSlotKind::ProtoInline { proto_oid, .. }
                                | KnownSlotKind::ProtoOverflow { proto_oid, .. } => {
                                    emitter.check_share_oid(proto_oid);
                                }
                                _ => {}
                            }
                        }
                        for r in &desc.recv_calls {
                            emitter.check_share_inline_req(r);
                        }
                        let di = emitter.built_cse_descs.len();
                        emitter.built_cse_descs.push(desc);
                        desc_idx_opt = Some(di);
                    }
                }
                emitter.slab_layout.inits.push(SlabCellInit::CseGroup {
                    idx: gcell_idx,
                    shape: shape_ref,
                    desc_idx: desc_idx_opt,
                });
            }

            debug_assert!(emitter.prop_arena_idx <= emitter.slab_layout.n_prop);
            debug_assert!(emitter.set_arena_idx <= emitter.slab_layout.n_set);
            debug_assert!(emitter.call_arena_idx <= emitter.slab_layout.n_call);
            debug_assert!(emitter.str_const_arena_idx <= emitter.slab_layout.n_str_const);
            debug_assert!(emitter.str_elem_arena_idx <= emitter.slab_layout.n_str_elem);
            debug_assert!(emitter.set_str_elem_arena_idx <= emitter.slab_layout.n_set_str_elem);
            debug_assert!(emitter.sym_elem_arena_idx <= emitter.slab_layout.n_sym_elem);
            debug_assert!(emitter.obj_lit_arena_idx <= emitter.slab_layout.n_obj_lit);
            debug_assert!(emitter.in_arena_idx <= emitter.slab_layout.n_in);
            debug_assert!(emitter.instanceof_arena_idx <= emitter.slab_layout.n_instanceof);
            debug_assert!(emitter.construct_arena_idx <= emitter.slab_layout.n_construct);
            debug_assert!(emitter.super_arena_idx <= emitter.slab_layout.n_super);
            debug_assert!(emitter.fused_re_arena_idx <= emitter.slab_layout.n_fused_re);
            debug_assert!(emitter.fused_cca_arena_idx <= emitter.slab_layout.n_fused_cca);
            debug_assert!(emitter.fused_ms_arena_idx <= emitter.slab_layout.n_fused_ms);
            debug_assert!(emitter.cse_group_arena_idx <= emitter.slab_layout.n_cse_group);
            debug_assert!(emitter.inline_shape_arena_idx <= emitter.slab_layout.n_inline_shape);
            debug_assert!(emitter.str_switch_arena_idx <= emitter.slab_layout.str_switch_specs.len());
            debug_assert!(
                emitter.prop_switch_arena_idx <= emitter.slab_layout.prop_switch_specs.len()
            );

            // Emit compact shared-code entry stubs (`JitOsrFn`, `JitFn1`, `JitCmp2Fn`) inside the
            // SAME `ExecMem` allocation!
            let osr_off = if !emitter.plan.osr_headers.is_empty()
                && !emitter.plan.has_captured_locals
                && !chunk.is_derived_ctor
            {
                let off = emitter.a.pos();
                emitter.emit_osr_stub();
                Some(off)
            } else {
                None
            };
            let fn1_off = if chunk.param_count == 1
                && !emitter.plan.uses_this
                && !chunk.is_class_ctor
                && !chunk.is_derived_ctor
            {
                let off = emitter.a.pos();
                emitter.emit_fn1_stub();
                Some(off)
            } else {
                None
            };
            let cmp2_off = if chunk.param_count == 2
                && !emitter.plan.uses_this
                && !chunk.is_class_ctor
                && !chunk.is_derived_ctor
            {
                let off = emitter.a.pos();
                emitter.emit_cmp2_stub();
                Some(off)
            } else {
                None
            };

            let can_publish = shared_ctx.is_some() && !emitter.share_aborted;
            let publish_base_fp = if emitter.base_share_ok {
                emitter.base_share_fp
            } else {
                None
            };
            let mut slab_layout = emitter.slab_layout;
            let shape_local_ids = emitter.shape_local_ids;
            let mut cse_descs = emitter.built_cse_descs.into_boxed_slice();
            let mut inline_reqs = emitter.built_inline_reqs.into_boxed_slice();

            let code = match emitter.a.finish() {
                Ok(bytes) => bytes,
                Err(msg) => return JitCompileOutcome::Failed(msg),
            };

            // Publish to `SharedLoopPool` when eligible & zero non-shareable VM IDs were emitted!
            if can_publish {
                fn mark_req_dynamic_epoch(req: &mut InlineShapeReq) {
                    req.expected_proto_epoch = u64::MAX;
                    for sub in &mut req.depth2_this_calls {
                        mark_req_dynamic_epoch(sub);
                    }
                }
                slab_layout.snapshot_proto_epoch = u64::MAX;
                for d in cse_descs.iter_mut() {
                    d.expected_proto_epoch = u64::MAX;
                    for rc in &mut d.recv_calls {
                        mark_req_dynamic_epoch(rc);
                    }
                }
                for r in inline_reqs.iter_mut() {
                    mark_req_dynamic_epoch(r);
                }
                if let Some((pool, _, mut key, chunk_code)) = shared_ctx {
                    if let Some(bfp) = publish_base_fp {
                        key.fp = bfp;
                    }
                    if let Ok((shared, inserted)) = pool.insert_or_get(
                        key,
                        &code,
                        osr_off,
                        fn1_off,
                        cmp2_off,
                        chunk_code,
                        slab_layout.clone(),
                        cse_descs.clone(),
                        inline_reqs.clone(),
                    ) {
                        // On a concurrent dedup race (`!inserted`), verify this VM has every
                        // `alloc_required` shape needed by the winning entry before adopting it!
                        let adopt_slab = if inserted {
                            Some(LoopIcSlab::build_core(
                                &shared.slab_layout,
                                vm,
                                &shape_local_ids,
                                &shared.cse_descs,
                                &shared.inline_reqs,
                                Box::new([]),
                                Box::new([]),
                            ))
                        } else {
                            LoopIcSlab::try_instantiate_shared(
                                &shared.slab_layout,
                                vm,
                                &shared.cse_descs,
                                &shared.inline_reqs,
                            )
                        };
                        if let Some(slab) = adopt_slab {
                            if shared.slab_layout.has_slab() {
                                self.ic_store.install(chunk_idx, slab);
                            }
                            let entry = CompiledLoopEntry {
                                func: shared.func,
                                fn1: shared.fn1,
                                cmp2: shared.cmp2,
                                osr_fn: shared.osr_fn,
                            };
                            self.compiled_chunks.insert(chunk_idx, entry);
                            self.last_fn1 = entry.fn1;
                            self.last_cmp2 = entry.cmp2;
                            self.last_compiled_osr = entry.osr_fn;
                            self.adopted_shared.push(shared);
                            return JitCompileOutcome::Compiled {
                                func: entry.func,
                                tier: JitTier::BoxedOpt,
                            };
                        }
                    }
                }
            }

            // Private fallback: emit into this VM's private `exec_mem` with its own `LoopIcSlab`.
            let entry_ptr = match exec_mem.emit_code(&code) {
                Ok(p) => p,
                Err(msg) => return JitCompileOutcome::Failed(msg),
            };
            if slab_layout.has_slab() {
                let slab = LoopIcSlab::instantiate_private(
                    &slab_layout,
                    vm,
                    &shape_local_ids,
                    cse_descs,
                    inline_reqs,
                );
                self.ic_store.install(chunk_idx, slab);
            }

            let func: JitFn = unsafe { std::mem::transmute::<*const u8, JitFn>(entry_ptr) };
            let osr_fn: Option<JitOsrFn> = osr_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitOsrFn>(entry_ptr.add(off))
            });
            let fn1: Option<JitFn1> = fn1_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitFn1>(entry_ptr.add(off))
            });
            let cmp2: Option<JitCmp2Fn> = cmp2_off.map(|off| unsafe {
                std::mem::transmute::<*const u8, JitCmp2Fn>(entry_ptr.add(off))
            });

            self.compiled_chunks.insert(
                chunk_idx,
                CompiledLoopEntry {
                    func,
                    fn1,
                    cmp2,
                    osr_fn,
                },
            );
            self.last_fn1 = fn1;
            self.last_cmp2 = cmp2;
            self.last_compiled_osr = osr_fn;
            JitCompileOutcome::Compiled {
                func,
                tier: JitTier::BoxedOpt,
            }
        }
    }
}

// ============================================================================
// Tests & Benchmarks
// ============================================================================

#[cfg(all(test, target_arch = "x86_64", unix))]
mod tests {
    use super::*;
    use kodra_vm::{JitBackend, JitFn, SandboxConfig, TerminationReason, Value};
    use std::time::Instant;

    /// Minimal self-contained `JitBackend` backed exclusively by `LoopCompilerState` (zero Cranelift,
    /// zero Baseline!) so tests exercise the exact VM JIT entry, direct JS-to-JS calls, sandbox
    /// interrupt polling, and transient GC safepoint paths end-to-end!
    ///
    /// Drop order invariant: `exec_mem` declared BEFORE `state`!
    struct LoopOnlyBackend {
        exec_mem: ExecMem,
        state: LoopCompilerState,
    }

    impl LoopOnlyBackend {
        fn new() -> Self {
            Self {
                exec_mem: ExecMem::new(),
                state: LoopCompilerState::new(),
            }
        }
    }

    impl JitBackend for LoopOnlyBackend {
        fn supports_baseline(&self) -> bool {
            true
        }

        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            match self.compile_chunk_detailed(vm, chunk_idx) {
                JitCompileOutcome::Compiled { func, .. } => Some(func),
                _ => None,
            }
        }

        fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }

        fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }

        fn compile_chunk_opt(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
            self.state.compile_chunk(&mut self.exec_mem, vm, chunk_idx)
        }

        fn take_last_fast_entries(&mut self) -> (Option<JitFn1>, Option<JitCmp2Fn>) {
            self.state.take_last_fast_entries()
        }

        fn compile_chunk_osr(
            &mut self,
            vm: &Vm,
            chunk_idx: usize,
            osr_pc: usize,
        ) -> Option<JitOsrFn> {
            self.state
                .compile_chunk_osr(&mut self.exec_mem, vm, chunk_idx, osr_pc)
        }

        fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
            let (p_set, p_str, p_set_str) = self.state.stub_ptrs();
            kodra_vm::JitBackendVmPtrs {
                loop_ic_bases_ptr: self.state.ic_bases_ptr(),
                set_prop_stub_ptr: p_set,
                str_elem_stub_ptr: p_str,
                set_str_elem_stub_ptr: p_set_str,
                ..kodra_vm::JitBackendVmPtrs::default()
            }
        }
    }

    fn find_chunk(vm: &Vm, name: &str) -> usize {
        vm.program
            .chunks
            .iter()
            .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
            .unwrap_or_else(|| panic!("chunk '{name}' not found"))
    }

    fn val_to_str(vm: &Vm, v: Value) -> String {
        if let Some(sid) = v.as_str_id() {
            vm.heap.str_ref(sid).to_owned()
        } else if let Some(n) = v.as_number() {
            kodra_vm::format_js_number(n)
        } else if let Some(b) = v.as_bool() {
            b.to_string()
        } else if v.is_null() {
            "null".to_owned()
        } else if v.is_undefined() {
            "undefined".to_owned()
        } else {
            format!("{v:?}")
        }
    }

    fn run_interp_str(src: &str) -> String {
        let mut vm = Vm::new();
        vm.jit_enabled = false;
        let v = vm.eval(src).expect("interpreter eval failed");
        val_to_str(&vm, v)
    }

    fn run_loop_jit(src: &str) -> (Vm, Value) {
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        let v = vm.eval(src).expect("loop_compiler eval failed");
        (vm, v)
    }

    fn call_jit_direct(vm: &mut Vm, func: JitFn, this: Value, args: &[Value]) -> Value {
        let raw_args: Vec<u64> = args.iter().map(|v| v.bits()).collect();
        vm.sync_jit_ptrs();
        vm.jit_depth += 1;
        let bits = func(
            vm as *mut Vm,
            this.bits(),
            raw_args.as_ptr(),
            raw_args.len() as u32,
        );
        vm.jit_depth -= 1;
        assert_ne!(bits, JIT_EXCEPTION_BITS, "unexpected JIT exception");
        Value::from_bits(bits)
    }

    #[test]
    fn loop_compiler_integer_and_array_sum_parity_and_speed() {
        let src = r#"
            function sumN(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            function xorshiftPrng(seed, iters) {
                let x = seed | 0;
                for (let i = 0; i < iters; i++) {
                    x = x ^ (x << 13);
                    x = x ^ (x >>> 17);
                    x = x ^ (x << 5);
                }
                return x;
            }
            function arrayAccum(arr) {
                let s = 0;
                const len = arr.length;
                for (let i = 0; i < len; i++) {
                    s = s + arr[i];
                }
                return s;
            }
            function overflowEdge() {
                let a = 2147483647;
                a++;
                let b = 2147483647 + 1;
                let c = 2147483647;
                for (let i = 0; i < 4; i++) {
                    c = c + 1;
                }
                let negZero = 0 * -1;
                let inv = 1 / negZero; // -Infinity iff -0.0 was preserved!
                let loopOvf = 0;
                for (let k = 2147483646; k < 2147483650; k++) {
                    loopOvf = k;
                }
                let ushrNeg = (-1) >>> 0;
                return a + "|" + b + "|" + c + "|" + (inv === -Infinity) + "|" + loopOvf + "|" + ushrNeg;
            }
            const dense = [];
            for (let i = 0; i < 10000; i++) dense.push((i * 7 + 3) | 0);
            [
                sumN(1000000),
                xorshiftPrng(246353424, 200000),
                arrayAccum(dense),
                overflowEdge()
            ].join(",")
        "#;

        // 1. Exact Interpreter parity check (full suite including i32::MAX + 1 & -0.0!)
        let expected = run_interp_str(src);
        let (mut jit_vm, jit_res) = run_loop_jit(src);
        let formatted = val_to_str(&jit_vm, jit_res);
        assert_eq!(
            formatted, expected,
            "loop_compiler must match interpreter 100% bit-for-bit"
        );
        assert!(
            formatted.starts_with("499999500000,"),
            "sumN(1_000_000) must equal 499999500000, got: {formatted}"
        );
        assert!(
            formatted.ends_with("2147483648|2147483648|2147483651|true|2147483649|4294967295"),
            "i32::MAX+1 overflow, loop counter overflow, ushr(-1,0), and -0.0 must be exact, got: {formatted}"
        );

        // 2. Measure standalone compile time (< 200 µs!) and native execution speed (< 2 ms!)
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        let sum_idx = find_chunk(&jit_vm, "sumN");
        let prng_idx = find_chunk(&jit_vm, "xorshiftPrng");
        let arr_idx = find_chunk(&jit_vm, "arrayAccum");

        let t_comp = Instant::now();
        let sum_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, sum_idx) {
            JitCompileOutcome::Compiled { func, tier } => {
                assert_eq!(tier, JitTier::BoxedOpt);
                func
            }
            other => panic!("sumN compile failed: {other:?}"),
        };
        let sum_comp_us = t_comp.elapsed().as_micros();

        let t_prng_c = Instant::now();
        let prng_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, prng_idx) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("xorshiftPrng compile failed: {other:?}"),
        };
        let prng_comp_us = t_prng_c.elapsed().as_micros();

        let t_arr_c = Instant::now();
        let arr_fn = match state.compile_chunk(&mut exec_mem, &jit_vm, arr_idx) {
            JitCompileOutcome::Compiled { func, .. } => func,
            other => panic!("arrayAccum compile failed: {other:?}"),
        };
        let arr_comp_us = t_arr_c.elapsed().as_micros();
        jit_vm.detach_jit_backend();
        state.sync_to_vm(&mut jit_vm);

        // Warmup + best-of-5 timing for sum(1_000_000)
        let _ = call_jit_direct(&mut jit_vm, sum_fn, Value::UNDEFINED, &[Value::from_int(1_000_000)]);
        let mut best_sum_us = u128::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let r = call_jit_direct(
                &mut jit_vm,
                sum_fn,
                Value::UNDEFINED,
                &[Value::from_int(1_000_000)],
            );
            best_sum_us = best_sum_us.min(t0.elapsed().as_micros());
            assert_eq!(r.as_number(), Some(499_999_500_000.0));
        }

        let t_prng = Instant::now();
        let prng_r = call_jit_direct(
            &mut jit_vm,
            prng_fn,
            Value::UNDEFINED,
            &[Value::from_int(246353424), Value::from_int(1_000_000)],
        );
        let prng_us = t_prng.elapsed().as_micros();
        assert!(prng_r.is_int());

        let dense_val = jit_vm
            .get_global(jit_vm.interner.lookup("dense").unwrap())
            .unwrap();
        let t_arr = Instant::now();
        let arr_r = call_jit_direct(&mut jit_vm, arr_fn, Value::UNDEFINED, &[dense_val]);
        let arr_us = t_arr.elapsed().as_micros();
        assert_eq!(arr_r.as_number(), Some(349_995_000.0));

        eprintln!(
            "[LOOP_COMPILER TEST 1] compile: sumN={sum_comp_us}us prng={prng_comp_us}us arr={arr_comp_us}us | exec: sum(1M)={:.3}ms prng(1M)={:.3}ms arr(10k)={:.3}ms",
            best_sum_us as f64 / 1000.0,
            prng_us as f64 / 1000.0,
            arr_us as f64 / 1000.0,
        );

        assert!(
            sum_comp_us < 200,
            "sumN compile time must be < 200 µs, got {sum_comp_us} µs"
        );
        assert!(
            best_sum_us < 2000,
            "sum(1_000_000) must run in < 2 ms, got {:.3} ms",
            best_sum_us as f64 / 1000.0
        );
    }

    #[test]
    fn loop_compiler_oo_parser_loop_with_props_strings_and_calls() {
        let src = r#"
            function makeLexer(input) {
                return {
                    input: input,
                    len: input.length,
                    pos: 0,
                    tokens: [],
                    isIdentStart(ch) {
                        return (ch >= 65 && ch <= 90) || (ch >= 97 && ch <= 122) || ch === 95;
                    },
                    isIdentChar(ch) {
                        return (ch >= 65 && ch <= 90)
                            || (ch >= 97 && ch <= 122)
                            || (ch >= 48 && ch <= 57)
                            || ch === 95;
                    },
                    readWord() {
                        const start = this.pos;
                        const s = this.input;
                        const len = this.len;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (!this.isIdentChar(ch)) break;
                            this.pos = this.pos + 1;
                        }
                        return { type: "ident", start: start, end: this.pos };
                    },
                    readNumber() {
                        const start = this.pos;
                        const s = this.input;
                        const len = this.len;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (ch < 48 || ch > 57) break;
                            this.pos = this.pos + 1;
                        }
                        return { type: "num", start: start, end: this.pos };
                    },
                    tokenize() {
                        const s = this.input;
                        const len = this.len;
                        const out = this.tokens;
                        let hash = 0;
                        while (this.pos < len) {
                            const ch = s.charCodeAt(this.pos);
                            if (ch === 32 || ch === 10 || ch === 9) {
                                this.pos = this.pos + 1;
                            } else if (this.isIdentStart(ch)) {
                                const node = this.readWord();
                                out.push(node);
                                hash = (hash * 31 + (node.end - node.start)) | 0;
                            } else if (ch >= 48 && ch <= 57) {
                                const node = this.readNumber();
                                out.push(node);
                                hash = (hash * 31 + (node.end - node.start) + 7) | 0;
                            } else {
                                out.push({ type: "punct", start: this.pos, end: this.pos + 1 });
                                hash = (hash * 31 + ch) | 0;
                                this.pos = this.pos + 1;
                            }
                        }
                        return out.length + ":" + hash;
                    }
                };
            }

            const chunk = "function parseExpr(a, b, c) { let total_1 = a + b * 42; return total_1 - c; }\n";
            let source = "";
            for (let i = 0; i < 40; i++) source = source + chunk;

            function runBench() {
                const lex = makeLexer(source);
                return lex.tokenize();
            }
            runBench()
        "#;

        // 1. Exact Interpreter parity
        let expected = run_interp_str(src);

        let (mut jvm, jv) = run_loop_jit(src);
        let got = val_to_str(&jvm, jv);
        assert_eq!(got, expected, "OO parser/lexer loop must match interpreter 100%");

        // 2. Compile time & hot steady-state execution timing
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        let tok_idx = find_chunk(&jvm, "tokenize");
        let word_idx = find_chunk(&jvm, "readWord");
        let num_idx = find_chunk(&jvm, "readNumber");

        let t0 = Instant::now();
        let tok_out = state.compile_chunk(&mut exec_mem, &jvm, tok_idx);
        let word_out = state.compile_chunk(&mut exec_mem, &jvm, word_idx);
        let num_out = state.compile_chunk(&mut exec_mem, &jvm, num_idx);
        let comp_us = t0.elapsed().as_micros();
        assert!(matches!(tok_out, JitCompileOutcome::Compiled { .. }));
        assert!(matches!(word_out, JitCompileOutcome::Compiled { .. }));
        assert!(matches!(num_out, JitCompileOutcome::Compiled { .. }));

        // Run 20 iterations under LoopOnlyBackend to measure real steady-state speed
        let t_exec = Instant::now();
        for _ in 0..20 {
            let v = jvm.eval("runBench()").expect("loop_compiler runBench failed");
            assert_eq!(val_to_str(&jvm, v), expected);
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[LOOP_COMPILER TEST 2] OO parser/lexer: 3 methods compiled in {comp_us}us | 20x tokenize(3.1KB) = {exec_ms:.3}ms | result={got}"
        );
        assert!(
            comp_us < 600,
            "compiling 3 OO parser methods must be < 600 µs, got {comp_us} µs"
        );
    }

    #[test]
    fn loop_compiler_sandbox_interrupt_and_gc_safepoint_safety() {
        // Part A: Infinite loop must terminate cleanly on deterministic fuel limit!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            vm.configure_sandbox(SandboxConfig {
                max_fuel: Some(50_000),
                ..SandboxConfig::default()
            });
            let res = vm.eval(
                r#"
                function spinForever() {
                    let x = 0;
                    while (true) {
                        x = x + 1;
                    }
                    return x;
                }
                spinForever();
                "#,
            );
            assert!(res.is_err(), "infinite loop must terminate under max_fuel");
            assert!(
                matches!(
                    vm.sandbox.termination,
                    Some(TerminationReason::FuelExhausted { .. })
                ),
                "expected FuelExhausted, got {:?}",
                vm.sandbox.termination
            );
        }

        // Part B: Infinite loop must terminate cleanly on external INTERRUPT_CANCELLED!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            let handle = vm.interrupt_handle();
            let cancel_thread = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                handle.interrupt();
            });
            let res = vm.eval(
                r#"
                function spinCancel() {
                    let x = 0;
                    while (true) {
                        x = (x + 1) | 0;
                    }
                    return x;
                }
                spinCancel();
                "#,
            );
            cancel_thread.join().unwrap();
            assert!(res.is_err(), "infinite loop must terminate on INTERRUPT_CANCELLED");
            assert_eq!(
                vm.sandbox.termination,
                Some(TerminationReason::Interrupted),
                "expected TerminationReason::Interrupted"
            );
        }

        // Part C: 8+ MiB disposable object churn inside a tight compiled loop under a tight
        // 8 MiB heap cap must trigger transient GC safepoints (`JIT_GC_SAFEPOINT_BITS`) cleanly
        // and finish with the exact result & ZERO false OOM!
        {
            let mut vm = Vm::new();
            vm.set_jit_backend(Box::new(LoopOnlyBackend::new()));
            vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::default()
            });
            let gc_before = vm.heap.total_gc_runs;
            let res = vm
                .eval(
                    r#"
                    function churnGarbage(n) {
                        let acc = 0;
                        let sink = null;
                        for (let i = 0; i < n; i++) {
                            const tmp = { a: i, b: i + 1, c: i + 2, d: i + 3, e: i + 4 };
                            sink = tmp;
                            acc = acc + tmp.a;
                        }
                        return sink ? acc : -1;
                    }
                    churnGarbage(200000);
                    "#,
                )
                .expect("8 MiB disposable loop churn must survive via GC safepoints without OOM!");
            let gc_after = vm.heap.total_gc_runs;
            // 200,000 * 64B = 12.8 MiB (> 8 MiB limit!) so GC MUST have run via safepoint!
            assert_eq!(
                res.as_number(),
                Some(19_999_900_000.0),
                "churnGarbage(200000) exact sum across GC safepoints!"
            );
            assert!(
                gc_after > gc_before,
                "GC safepoint must have collected garbage during 12.8 MiB loop churn (gc runs: {gc_before} -> {gc_after})"
            );
            eprintln!(
                "[LOOP_COMPILER TEST 3] Sandbox fuel + cancel OK | GC safepoint churn(200k objs = 12.8 MiB under 8 MiB cap): gc_runs={} -> {}, sum={}",
                gc_before,
                gc_after,
                val_to_str(&vm, res)
            );
        }
    }

    #[test]
    fn loop_compiler_osr_and_fused_add_bitor_01_sum_exact() {
        let src = r#"
            function sumLoop(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = (s + i) | 0;
                }
                return s;
            }
            function fusedEdge(a, b) {
                let s = (a + b) | 0;
                let neg = 0;
                for (let i = -5; i < 5; i++) {
                    neg = (neg + i) | 0;
                }
                let zeroIter = 42;
                for (let i = 10; i < 5; i++) {
                    zeroIter = (zeroIter + i) | 0;
                }
                let wrap = 2147483640;
                for (let i = 0; i < 16; i++) {
                    wrap = (wrap + i) | 0;
                }
                return s + "|" + neg + "|" + zeroIter + "|" + wrap;
            }
            const first = sumLoop(5000000);
            const second = sumLoop(5000000);
            const full50m = sumLoop(50000000);
            const strFused = fusedEdge("10", 5);
            const fltFused = fusedEdge(1.9, 2.7);
            [first, second, full50m, strFused, fltFused].join(",")
        "#;

        // Run via full `ApexBackend` (tests OSR mid-loop + entry_pc=0 + fused 4x loop!)
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
        let v = vm.eval(src).expect("ApexBackend OSR eval failed");
        let got = val_to_str(&vm, v);

        // Exact mathematical values:
        // sum_{i=0}^{4_999_999} i = 12_499_997_500_000 mod 2^32 (signed) = -1703324592
        // sum_{i=0}^{49_999_999} i = 1_249_999_975_000_000 mod 2^32 (signed) = 1283106752
        // ("10" + 5) | 0 = "105" | 0 = 105; (1.9 + 2.7) | 0 = 4; neg = -5; wrap = (2147483640 + 120) as i32 = -2147483536
        let expect_sum5m = ((5_000_000i64 * 4_999_999i64 / 2) as i32).to_string();
        let expect_str = format!(
            "{expect_sum5m},{expect_sum5m},1283106752,105|-5|42|-2147483536,4|-5|42|-2147483536"
        );
        assert_eq!(got, expect_str, "OSR + fused (s+i)|0 mismatch");

        // Verify OSR chunk actually compiled & cached!
        let sum_idx = find_chunk(&vm, "sumLoop");
        assert!(
            vm.jit_osr_entries.get(sum_idx).copied().flatten().is_some()
                || vm.jit_entries[sum_idx].is_some(),
            "sumLoop must OSR or JIT-compile under ApexBackend"
        );

        // Verify GC safepoint + OSR re-entry inside a SINGLE call under 8 MiB heap cap!
        {
            let mut gc_vm = Vm::new();
            gc_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
            gc_vm.configure_sandbox(SandboxConfig {
                max_heap_bytes: Some(8 * 1024 * 1024),
                ..SandboxConfig::default()
            });
            let gc_before = gc_vm.heap.total_gc_runs;
            let res = gc_vm
                .eval(
                    r#"
                    function churnSingleCall(n) {
                        let s = 0;
                        let sink = null;
                        for (let i = 0; i < n; i++) {
                            const o = { a: i, b: i + 1, c: i + 2, d: i + 3, e: i + 4 };
                            sink = o;
                            s = (s + o.a) | 0;
                        }
                        return sink ? s : -1;
                    }
                    churnSingleCall(200000);
                    "#,
                )
                .expect("single-call OSR GC safepoint churn must succeed without OOM");
            let expect = (200_000i64 * 199_999i64 / 2) as i32;
            assert_eq!(res.as_number(), Some(expect as f64));
            assert!(
                gc_vm.heap.total_gc_runs > gc_before,
                "GC must have run via safepoint & re-entered OSR"
            );
        }

        // Verify max_fuel fires cleanly even on a fused `fast_i32_add_loop`!
        {
            let mut fuel_vm = Vm::new();
            fuel_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
            fuel_vm.configure_sandbox(SandboxConfig {
                max_fuel: Some(25_000),
                ..SandboxConfig::default()
            });
            let res = fuel_vm.eval(
                r#"
                function bigSum(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) s = (s + i) | 0;
                    return s;
                }
                bigSum(50000000);
                "#,
            );
            assert!(res.is_err(), "max_fuel must abort fused loop");
            assert!(matches!(
                fuel_vm.sandbox.termination,
                Some(TerminationReason::FuelExhausted { .. })
            ));
        }
    }

    #[test]
    fn loop_compiler_unlocked_ops_try_catch_finally_for_of_spread_captured_locals() {
        let src = r#"
            function tryCatchFinally(flag) {
                let log = "";
                let pinned = 10;
                try {
                    pinned = (pinned + 5) | 0;
                    try {
                        if (flag === 1) throw "boom";
                        if (flag === 2) return "early:" + pinned;
                        pinned = (pinned + 7) | 0;
                    } finally {
                        log = log + "F1(" + pinned + ")";
                    }
                } catch (e) {
                    log = log + "|C(" + e + "," + pinned + ")";
                } finally {
                    log = log + "|F2";
                }
                return log + "|R(" + pinned + ")";
            }

            function forOfTests() {
                // 1. Dense zero-alloc array + live push during iteration
                const a = [1, 2, 3];
                let s1 = 0;
                for (const x of a) {
                    s1 += x;
                    if (x === 2) a.push(10);
                }
                // 2. Sparse array with hole
                const sp = [1, , 3];
                let s2 = "";
                for (const x of sp) s2 += String(x) + ",";
                // 3. Custom iterator with return() close hook on break
                let closed = 0;
                const custom = {
                    [Symbol.iterator]() {
                        let i = 0;
                        return {
                            next() { return i < 5 ? { value: ++i, done: false } : { value: undefined, done: true }; },
                            return() { closed++; return { value: undefined, done: true }; }
                        };
                    }
                };
                let s3 = 0;
                for (const x of custom) {
                    s3 += x;
                    if (x === 3) break;
                }
                return s1 + "|" + s2 + "|" + s3 + ":" + closed;
            }

            function spreadAndForIn(base, extra) {
                const merged = { ...base, c: 99, ...extra };
                const arr = [0, ...[1, 2], 3, ...[4, 5]];
                const sumArgs = (x, y, z) => x * 100 + y * 10 + z;
                const callRes = sumArgs(...[7, 8, 9]);
                let keys = "";
                for (const k in merged) keys += k + "=" + merged[k] + ";";
                return keys + "|" + arr.join("-") + "|" + callRes;
            }

            function capturedClosures(n) {
                const fns = [];
                for (let i = 0; i < n; i++) {
                    let doubled = i * 2;
                    fns.push(() => doubled + i);
                }
                let errFn = null;
                try {
                    throw "caught_val";
                } catch (e) {
                    errFn = () => e + "!";
                }
                let total = 0;
                for (const fn of fns) total += fn();
                return total + "|" + errFn();
            }

            function runAll() {
                return [
                    tryCatchFinally(0),
                    tryCatchFinally(1),
                    tryCatchFinally(2),
                    forOfTests(),
                    spreadAndForIn({ a: 1, b: 2 }, { b: 20, d: 4 }),
                    capturedClosures(6),
                ].join(" || ");
            }
            let out = "";
            for (let k = 0; k < 20; k++) out = runAll();
            out
        "#;

        let expected = run_interp_str(src);
        let (jvm, jv) = run_loop_jit(src);
        assert_eq!(val_to_str(&jvm, jv), expected);

        // Verify ALL 4 unlocked functions compiled directly in `LoopCompilerState`!
        let mut exec_mem = ExecMem::new();
        let mut state = LoopCompilerState::new();
        for name in [
            "tryCatchFinally",
            "forOfTests",
            "spreadAndForIn",
            "capturedClosures",
        ] {
            let idx = find_chunk(&jvm, name);
            let out = state.compile_chunk(&mut exec_mem, &jvm, idx);
            assert!(
                matches!(out, JitCompileOutcome::Compiled { .. }),
                "{name} must compile in loop_compiler, got {out:?}"
            );
        }

        // Verify uncatchable sandbox `max_fuel` escapes `try/catch`!
        let mut sbox = Vm::new();
        sbox.set_jit_backend(Box::new(LoopOnlyBackend::new()));
        sbox.configure_sandbox(SandboxConfig {
            max_fuel: Some(20_000),
            ..SandboxConfig::default()
        });
        let res = sbox.eval(
            r#"
            function spinInTry() {
                try {
                    let x = 0;
                    while (true) x = (x + 1) | 0;
                } catch (e) {
                    return "SWALLOWED";
                }
            }
            spinInTry();
            "#,
        );
        assert!(res.is_err(), "sandbox fuel exhaustion must be uncatchable");
        assert!(matches!(
            sbox.sandbox.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ));
    }

    #[test]
    fn loop_compiler_ics_in_instanceof_getter_setprop4_sym_native_and_fast_entries() {
        let src = r#"
            function testInIc(objs) {
                let hits = 0;
                for (let i = 0; i < objs.length; i++) {
                    if ("x" in objs[i]) hits += 1;
                    if ("missing" in objs[i]) hits += 100;
                }
                return hits;
            }

            function testInstanceofIc(items, Custom) {
                let mask = 0;
                for (let i = 0; i < items.length; i++) {
                    const it = items[i];
                    if (it instanceof Promise) mask += 1;
                    if (it instanceof Array) mask += 2;
                    if (it instanceof Date) mask += 4;
                    if (it instanceof RegExp) mask += 8;
                    if (it instanceof Map) mask += 16;
                    if (it instanceof Set) mask += 32;
                    if (it instanceof Custom) mask += 64;
                }
                return mask;
            }

            function testProtoGetterAndSet4(list) {
                let total = 0;
                for (let i = 0; i < list.length; i++) {
                    const o = list[i];
                    total += o.computed;
                    o.tag = i;
                }
                return total;
            }

            function testSymElem(items) {
                let s = "";
                for (let i = 0; i < items.length; i++) {
                    s += String(items[i][Symbol.toStringTag]) + ",";
                }
                return s;
            }

            function testNatives(str, arr, wm, k1, k2) {
                wm.set(k1, 42);
                const got1 = wm.get(k1);
                const has1 = wm.has(k1);
                const has2 = wm.has(k2);
                const sub1 = str.substring(2, 7);
                const sub2 = str.substr(3, 4);
                const ch = str.charAt(1);
                const tr = "  hi  ".trim();
                const lo = "AbC".toLowerCase();
                const ew = str.endsWith("world");
                const jn = arr.join(":");
                const pr = Object.getPrototypeOf(k1) === Object.prototype;
                return [got1, has1, has2, sub1, sub2, ch, tr, lo, ew, jn, pr].join("|");
            }

            function testFastEntries(arr) {
                const mapped = arr.map((x) => x * 2 + 1);
                const filtered = mapped.filter((x) => x > 5);
                const sorted = filtered.slice().sort((a, b) => b - a);
                const sum = sorted.reduce((acc, v) => acc + v, 0);
                return sorted.join(",") + "=" + sum;
            }

            // 1. 4-way In + proto mutation
            const inProto = {};
            const inObjs = [
                { x: 1 },
                { a: 1, x: 2 },
                { b: 1, c: 2 },
                Object.create(inProto),
                { d: 1, e: 2, f: 3, x: 4 },
            ];
            let rIn1 = 0;
            for (let k = 0; k < 20; k++) rIn1 = testInIc(inObjs);
            inProto.x = 77; // invalidates proto epoch!
            const rIn2 = testInIc(inObjs);

            // 2. 8-way Instanceof + Object.create(Promise.prototype) + custom Symbol.hasInstance
            class Custom { constructor(v) { this.v = v; } }
            const customHasInst = { [Symbol.hasInstance](x) { return x && x.magic === 1; } };
            const instItems = [
                Promise.resolve(1),
                Object.create(Promise.prototype),
                [1, 2],
                new Date(0),
                /abc/,
                new Map(),
                new Set(),
                new Custom(1),
                { a: 1 },
                { b: 2, c: 3 },
                42,
                null,
            ];
            let rInst = 0;
            for (let k = 0; k < 20; k++) rInst = testInstanceofIc(instItems, Custom);
            const rCustomHi = ({ magic: 1 } instanceof customHasInst) + ":" + ({ magic: 0 } instanceof customHasInst);

            // 3. Prototype getter + 4-way SetProp + getter mutation
            const gProto = {
                get computed() { return this.base * 3; }
            };
            const gList = [
                Object.assign(Object.create(gProto), { base: 1 }),
                Object.assign(Object.create(gProto), { base: 2, a: 1 }),
                Object.assign(Object.create(gProto), { base: 3, b: 1, c: 2 }),
                Object.assign(Object.create(gProto), { base: 4, d: 1, e: 2, f: 3 }),
            ];
            let rGet1 = 0;
            for (let k = 0; k < 20; k++) rGet1 = testProtoGetterAndSet4(gList);
            Object.defineProperty(gProto, "computed", { value: 100, configurable: true });
            const rGet2 = testProtoGetterAndSet4(gList);

            // 4. 2-way TAG_SYM GetElem (`Symbol.toStringTag`)
            const symItems = [
                new Map(),
                new Set(),
                { [Symbol.toStringTag]: "OwnTag" },
                { plain: 1 },
            ];
            let rSym = "";
            for (let k = 0; k < 20; k++) rSym = testSymElem(symItems);

            // 5. Direct native built-ins + monkey-patch soundness
            const wm = new WeakMap();
            const k1 = {}, k2 = {};
            let rNat1 = "";
            for (let k = 0; k < 20; k++) rNat1 = testNatives("hello world", [1, 2, 3], wm, k1, k2);
            const origSub = String.prototype.substring;
            String.prototype.substring = function() { return "PATCHED"; };
            const rNat2 = testNatives("hello world", [1, 2, 3], wm, k1, k2);
            String.prototype.substring = origSub;

            // 6. JitFn1 & JitCmp2Fn fast entries
            let rFast = "";
            for (let k = 0; k < 20; k++) rFast = testFastEntries([1, 2, 3, 4, 5, 6]);

            [rIn1, rIn2, rInst, rCustomHi, rGet1, rGet2, rSym, rNat1, rNat2, rFast].join(" || ")
        "#;

        let expected = run_interp_str(src);
        let (jvm, jv) = run_loop_jit(src);
        assert_eq!(val_to_str(&jvm, jv), expected);

        // Also test full `ApexBackend` (verifies `take_last_fast_entries` wires `JitFn1` + `JitCmp2Fn`
        // AND `on_request_checkpoint_restore` scrubs all new IC pools cleanly!).
        let mut apex_vm = Vm::new();
        apex_vm.set_jit_backend(Box::new(crate::ApexBackend::new()));
        let av = apex_vm.eval(src).expect("ApexBackend eval failed");
        assert_eq!(val_to_str(&apex_vm, av), expected);

        let ckpt = apex_vm.capture_request_checkpoint();
        let after1 = apex_vm
            .eval("testInIc([{x:1}, {y:2}]) + '|' + testSymElem([new Map(), { [Symbol.toStringTag]: 'Req' }])")
            .unwrap();
        let after1_str = val_to_str(&apex_vm, after1);
        apex_vm.restore_request_checkpoint(&ckpt);
        let after2 = apex_vm
            .eval("testInIc([{x:1}, {y:2}]) + '|' + testSymElem([new Map(), { [Symbol.toStringTag]: 'Req' }])")
            .unwrap();
        assert_eq!(val_to_str(&apex_vm, after2), after1_str);
    }
}

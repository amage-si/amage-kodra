use crate::heap::{
    ArrayBufferData, ArrayHeader, BoundFnData, ClosureData, ClosureHeader, DataViewData, ErrorData,
    GeneratorData, GeneratorState, Heap, IterData, IterKind, JsObject, JsStr, MapData,
    ModuleNamespaceData, NativeFnData, ObjKind, PromiseData, PromiseReaction, PromiseState,
    ProxyData, RawStackFrame, RegExpData, SetData, TypedArrayData, UpvalueState,
    WeakMapData, WeakRefData, WeakSetData, FLAG_GC_FREE, FLAG_IS_PROTO, NO_EXTRA, NO_OVERFLOW,
};
use crate::sandbox::TerminationReason;
use crate::shape::INVALID_OBJ;
use crate::value::Value;
use crate::vm::Vm;
use kodra_ast::atoms;

/// Initial allocation count threshold before automatic arena GC triggers.
///
/// Sized above short benchmarks (`01..06`, which allocate <= 45,000 objects+strings)
/// so short workloads pay zero GC pause overhead while long-running loops collect smoothly.
pub const INITIAL_GC_THRESHOLD: usize = 65_536;

/// Maximum `Vec<Value>` capacity kept pooled inside dead `arrays` / `overflow_slots` slots
/// (64 × 8B = 512B max per recycled slot -> eliminates `malloc`/`free` churn while keeping memory bounded).
const MAX_POOLED_VEC_CAP: usize = 64;

/// Number of consecutive automatic Minor GC cycles before promoting to a Full Major GC.
const MAJOR_GC_INTERVAL: u8 = 8;

/// Log2 of the number of `JsObject`s covered by each byte in the generational card table (`1 << 9 = 512`).
const CARD_SHIFT: u32 = 9;

/// Minimum contiguous run of free object IDs coalesced into an Immix `free_spans` interval
/// instead of pushing individual `u32` entries onto `heap.free_objects`.
const FREE_SPAN_MIN_LEN: usize = 16;

/// Leaf-only hidden internal `Map`s keyed by `Value::from_int(owner_oid as i32)`:
/// their values are internal metadata objects/arrays or primitives (never user JS object graphs),
/// so they are traced in a single post-fixpoint pass instead of repeating every ephemeron iteration!
const WEAK_INTERNAL_LEAF_STORES: [&str; 4] = [
    "\x01store:pmeta",
    "\x01store:prim",
    "\x01store:raw_json",
    "\x01store:key_order",
];

/// Flag-only hidden internal `Map` keyed by `Value::from_int(owner_oid as i32)` (`Value::TRUE` values).
const WEAK_INTERNAL_FLAG_STORE: &str = "\x01store:prom_handled";

/// Summary statistics returned by a single mark-sweep garbage collection cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GcStats {
    pub live_objects: usize,
    pub freed_objects: usize,
    pub live_strings: usize,
    pub freed_strings: usize,
    pub freed_arrays: usize,
    pub freed_overflow: usize,
    pub total_runs: usize,
}

#[derive(Default)]
struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    #[inline]
    fn reset(&mut self, len: usize) {
        self.len = len;
        let words_needed = len.div_ceil(64);
        if self.words.len() < words_needed {
            self.words.resize(words_needed, 0);
        }
        if words_needed > 0 {
            self.words[..words_needed].fill(0);
        }
    }

    #[inline]
    fn populate_from_free_list(&mut self, free_list: &[u32], len: usize) -> bool {
        if free_list.is_empty() {
            self.len = 0;
            return false;
        }
        self.reset(len);
        let words = self.words.as_mut_ptr();
        for &id in free_list {
            let idx = id as usize;
            debug_assert!(idx < len);
            unsafe {
                *words.add(idx >> 6) |= 1u64 << (idx & 63);
            }
        }
        true
    }

    /// Set all bits in half-open interval `start..end` word-at-a-time (`O((end - start) / 64)`).
    #[inline]
    fn set_range(&mut self, start: usize, end: usize) {
        let end = end.min(self.len);
        if start >= end {
            return;
        }
        let w_start = start >> 6;
        let w_end = (end - 1) >> 6;
        let start_mask = !((1u64 << (start & 63)) - 1);
        let end_rem = end & 63;
        let end_mask = if end_rem == 0 {
            u64::MAX
        } else {
            (1u64 << end_rem) - 1
        };
        let words = self.words.as_mut_ptr();
        if w_start == w_end {
            unsafe {
                *words.add(w_start) |= start_mask & end_mask;
            }
        } else {
            unsafe {
                *words.add(w_start) |= start_mask;
                for w in (w_start + 1)..w_end {
                    *words.add(w) = u64::MAX;
                }
                *words.add(w_end) |= end_mask;
            }
        }
    }

    /// Populate bitmap from `free_list`, contiguous `free_spans` (1 word store per 64 objects!),
    /// and any extra returned JIT IDs. Returns `true` iff at least one bit was set.
    #[inline]
    fn populate_from_free_list_and_spans(
        &mut self,
        free_list: &[u32],
        free_spans: &[(u32, u32)],
        extra_ids: &[u32],
        len: usize,
    ) -> bool {
        if free_list.is_empty() && free_spans.is_empty() && extra_ids.is_empty() {
            self.len = 0;
            return false;
        }
        self.reset(len);
        let words = self.words.as_mut_ptr();
        for &id in free_list {
            let idx = id as usize;
            if idx < len {
                unsafe {
                    *words.add(idx >> 6) |= 1u64 << (idx & 63);
                }
            }
        }
        for &(s, e) in free_spans {
            self.set_range(s as usize, e as usize);
        }
        for &id in extra_ids {
            let idx = id as usize;
            if idx < len {
                unsafe {
                    *words.add(idx >> 6) |= 1u64 << (idx & 63);
                }
            }
        }
        true
    }

    /// Return `highest_set_bit + 1` (or `0` if empty) in O(dead_tail_words).
    #[inline]
    fn highest_set_bit_plus_one(&self) -> usize {
        if self.len == 0 {
            return 0;
        }
        let words = self.len.div_ceil(64);
        for w in (0..words).rev() {
            let mut word = unsafe { *self.words.get_unchecked(w) };
            let base = w << 6;
            let valid = (self.len - base).min(64);
            if valid < 64 {
                word &= (1u64 << valid) - 1;
            }
            if word != 0 {
                return base + (64 - word.leading_zeros() as usize);
            }
        }
        0
    }

    /// Shrink bitset logical length to `new_len` and zero any trailing bits `>= new_len`.
    #[inline]
    fn truncate_to(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        let old_words = self.len.div_ceil(64);
        let new_words = new_len.div_ceil(64);
        if new_words < old_words {
            self.words[new_words..old_words].fill(0);
        }
        let rem = new_len & 63;
        if rem != 0 && new_words > 0 {
            self.words[new_words - 1] &= (1u64 << rem) - 1;
        }
        self.len = new_len;
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
        (unsafe { *self.words.get_unchecked(idx >> 6) } & (1u64 << (idx & 63))) != 0
    }

    #[inline(always)]
    fn set(&mut self, idx: usize) {
        if idx < self.len {
            // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
            unsafe {
                *self.words.get_unchecked_mut(idx >> 6) |= 1u64 << (idx & 63);
            }
        }
    }

    #[inline(always)]
    fn clear_bit(&mut self, idx: usize) {
        if idx < self.len {
            // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
            unsafe {
                *self.words.get_unchecked_mut(idx >> 6) &= !(1u64 << (idx & 63));
            }
        }
    }

    /// Marks `idx` and returns `true` iff it was in bounds and not previously marked.
    #[inline(always)]
    fn test_and_set(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
        let word = unsafe { self.words.get_unchecked_mut(idx >> 6) };
        let mask = 1u64 << (idx & 63);
        if (*word & mask) != 0 {
            false
        } else {
            *word |= mask;
            true
        }
    }

    /// Count total set bits in `0..self.len` (word-at-a-time popcount).
    #[inline]
    fn count_ones(&self) -> usize {
        let words = self.len.div_ceil(64);
        let mut total = 0usize;
        for w in 0..words {
            // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
            let mut word = unsafe { *self.words.get_unchecked(w) };
            if (w + 1) * 64 > self.len {
                let rem = self.len - w * 64;
                word &= (1u64 << rem) - 1;
            }
            total += word.count_ones() as usize;
        }
        total
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    /// Bitwise OR `other` into `self` for all bits `0..min(self.len, other.len)`.
    #[inline]
    fn or_assign(&mut self, other: &BitSet) {
        let n = self.len.min(other.len);
        if n == 0 {
            return;
        }
        let words = n.div_ceil(64);
        let dst = self.words.as_mut_ptr();
        let src = other.words.as_ptr();
        for w in 0..words {
            unsafe {
                let mut sw = *src.add(w);
                if (w + 1) * 64 > n {
                    sw &= (1u64 << (n - w * 64)) - 1;
                }
                *dst.add(w) |= sw;
            }
        }
    }

    /// Invoke `f(idx)` for every set bit in `0..self.len` (word-at-a-time).
    #[inline]
    fn for_each_set(&self, mut f: impl FnMut(usize)) {
        let words = self.len.div_ceil(64);
        for w in 0..words {
            // SAFETY: `reset(len)` ensures `self.words.len() >= len.div_ceil(64)`.
            let mut word = unsafe { *self.words.get_unchecked(w) };
            if (w + 1) * 64 > self.len {
                let rem = self.len - w * 64;
                word &= (1u64 << rem) - 1;
            }
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                f((w << 6) | bit);
                word &= word - 1;
            }
        }
    }

    /// Shrink bloated backing `Vec<u64>` capacity after a checkpoint restore from a spike request.
    fn shrink_if_bloated(&mut self, expected_bits: usize) {
        let target_words = expected_bits.div_ceil(64).saturating_mul(2).max(64);
        if self.words.capacity() > target_words.saturating_mul(2) {
            self.words.clear();
            self.len = 0;
            self.words.shrink_to(target_words);
        }
    }
}

/// Reusable mark-sweep & non-moving sticky-mark GC scratch state owned by `Heap`
/// (default-empty on `Heap::new()` / `BaseRuntimeImage`, zero cold startup cost).
pub(crate) struct GcScratch {
    obj_worklist: Vec<u32>,
    promise_worklist: Vec<u32>,
    /// Compact L1-cache-resident object mark bitmap (1 bit/obj vs 64B stride dirty writes in `heap.objects`!).
    marked_objects: BitSet,
    marked_strings: BitSet,
    marked_arrays: BitSet,
    marked_overflow: BitSet,
    marked_closures: BitSet,
    marked_upvalues: BitSet,
    marked_native_fns: BitSet,
    marked_bound_fns: BitSet,
    marked_maps: BitSet,
    marked_sets: BitSet,
    marked_dates: BitSet,
    marked_regexps: BitSet,
    marked_errors: BitSet,
    marked_promises: BitSet,
    marked_iters: BitSet,
    marked_generators: BitSet,
    marked_bigints: BitSet,
    marked_array_buffers: BitSet,
    marked_typed_arrays: BitSet,
    marked_data_views: BitSet,
    marked_proxies: BitSet,
    marked_weak_maps: BitSet,
    marked_weak_sets: BitSet,
    marked_weak_refs: BitSet,
    marked_module_namespaces: BitSet,
    live_weak_maps: Vec<u32>,
    was_free_tmp: BitSet,
    mod_roots_tmp: Vec<u32>,
    /// Unmarked `(oid, getter, setter)` accessors from fixpoint iteration 1, avoiding full `FxHashMap`
    /// re-scans on iteration 2+ and skipping `heap.accessors.retain()` completely when empty!
    pending_accessors_tmp: Vec<(u32, Value, Value)>,

    // --- v0.8/v0.13 Non-Moving Sticky-Mark + HBT-64 Rust Dirty Words + Dirty Container Bitsets ---
    /// L1 bitmap of 64-object words (`w = oid >> 6`) dirtied by Rust writes since last GC (`8x` finer than 512-obj cards!).
    rust_dirty_words: Vec<u64>,
    /// L2 summary bitmap (`1` bit per `64` words of `rust_dirty_words` = `4,096` objects per bit -> O(#dirty) scan & reset!).
    rust_dirty_l2: Vec<u64>,
    rust_dirty_word_bits: usize,
    /// Dirty bitsets for mutable `Map` and `Set` side tables (updated on heap-ref inserts/overwrites).
    dirty_maps: BitSet,
    dirty_sets: BitSet,
    /// Gates write barriers (`false` on fresh `Heap::new()` / `BaseRuntimeImage` -> 0 startup bytes & 0 overhead).
    pub(crate) card_table_active: bool,
    /// `true` iff `old_marked_*` holds a valid promoted snapshot from the immediately preceding GC.
    /// Cleared unconditionally by `invalidate_sticky()` so Minor GC can NEVER run with empty `old_marked_*`.
    sticky_active: bool,
    /// Expected `heap.total_gc_runs` matching the sticky/prev snapshots below.
    /// Any external bump (e.g. `RequestCheckpoint::restore_request_checkpoint`) invalidates sticky state automatically!
    sticky_expected_gc_runs: usize,
    /// Previous GC's live object bitmap (`old_marked_objects`, swapped zero-copy with `marked_objects`),
    /// driving BOTH generational Minor GC old-gen pinning & O(N/64) monotonic free-list sweep!
    old_marked_objects: BitSet,
    prev_obj_len: usize,
    prev_live_objects: usize,
    last_major_live_objects: usize,
    prev_free_objects_sorted: bool,
    /// Previous GC's live string bitmap (`old_marked_strings`, swapped zero-copy with `marked_strings`).
    old_marked_strings: BitSet,
    prev_str_len: usize,
    prev_free_strings_len: usize,
    prev_free_strings_sorted: bool,
    /// Previous GC's live side-table bitmaps (swapped zero-copy with `marked_*` so Minor GC pins
    /// all old-gen backing slots and sweeps ONLY dead young allocations!).
    old_marked_arrays: BitSet,
    old_marked_overflow: BitSet,
    old_marked_closures: BitSet,
    old_marked_upvalues: BitSet,
    old_marked_native_fns: BitSet,
    old_marked_bound_fns: BitSet,
    old_marked_maps: BitSet,
    old_marked_sets: BitSet,
    old_marked_dates: BitSet,
    old_marked_regexps: BitSet,
    old_marked_errors: BitSet,
    old_marked_promises: BitSet,
    old_marked_iters: BitSet,
    old_marked_generators: BitSet,
    old_marked_bigints: BitSet,
    old_marked_array_buffers: BitSet,
    old_marked_typed_arrays: BitSet,
    old_marked_data_views: BitSet,
    old_marked_proxies: BitSet,
    old_marked_weak_maps: BitSet,
    old_marked_weak_sets: BitSet,
    old_marked_weak_refs: BitSet,
    old_marked_module_namespaces: BitSet,
    /// Consecutive automatic Minor GCs since last Major GC.
    minor_gc_streak: u8,
    /// Consecutive high-reclamation (`freed >= live`) cycles for smooth adaptive nursery sizing.
    churn_streak: u8,
    /// `heap.str_intern.len()` after the last Major GC (triggers Major upgrade if short-string intern table grows > 8k).
    last_major_intern_len: usize,

    // --- v1.0 Immix Nursery Spans, L1 8 KiB Card Table, StringBumpArena 0xFD, MatchArrayPool & 2048-bit Bloom ---
    /// Coalesced half-open `[start, end)` contiguous free object ID intervals (descending order so `pop()`
    /// yields the lowest `oid` span first for sequential cache locality).
    pub(crate) free_spans: Vec<(u32, u32)>,
    /// `true` iff JIT backends emit write barriers into `Vm::dirty_cards_ptr` on every heap-ref store
    /// (enables `cards_complete = true` during Minor GC even when `jit_ran_since_gc` is set).
    pub(crate) jit_write_barriers_active: bool,
    /// Bump-pointer string nursery (`0xFD` `JsStrArenaRepr`) closing the `25..=512B` `malloc`/`free` churn.
    pub(crate) str_arena: crate::heap::StringBumpArena,
    /// Reusable fixup buffer `(slice_sid, owner_sid, byte_off)` for live `0xFE` slices pointing into
    /// surviving `0xFD` arena strings promoted to owned `0xFF` during GC.
    arena_slice_fixups: Vec<(usize, usize, usize)>,
    /// Lazily pre-warmed reusable pool of small `Vec<Value>` buffers (cap 10) for `alloc_regexp_match_array`.
    pub(crate) match_array_pool: Vec<Vec<Value>>,
    pub(crate) match_array_pool_warmed: bool,
    /// Stash of small cleared `Vec<Value>` buffers displaced when `alloc_array(owned_vec)` reuses a
    /// `free_arrays` slot or on `RequestCheckpoint` truncate, avoiding `libc::free` + `libc::malloc`.
    pub(crate) pooled_array_vecs: Vec<Vec<Value>>,
    /// Stash of small cleared `Vec<Value>` overflow property slot buffers displaced on
    /// `alloc_overflow` overwrite or `RequestCheckpoint` truncate.
    pub(crate) pooled_overflow_vecs: Vec<Vec<Value>>,
    /// Stash of small cleared `Vec<u32>` upvalue buffers displaced by `alloc_closure`.
    pub(crate) pooled_uv_vecs: Vec<Vec<u32>>,
    /// 2048-bit (`[u64; 32]`, 256 B) L1-resident extended accessor-atom bloom filter synchronized with `accessors_gen`.
    pub(crate) accessor_atoms_bloom_ext: [u64; 32],
    /// `Heap::accessors_gen` matching `accessor_atoms_bloom_ext` (`u64::MAX` = unsynced / post-hydrate).
    pub(crate) accessor_bloom_ext_gen: u64,
    /// `(oid, atom)` pairs inserted or updated since the last GC cycle (avoids scanning 4,000+
    /// long-lived accessors on every Minor GC in Zod/schema-heavy workloads!).
    pub(crate) recent_accessors: Vec<(u32, kodra_ast::Atom)>,
    pub(crate) recent_accessors_overflow: bool,
}

impl Default for GcScratch {
    fn default() -> Self {
        Self {
            obj_worklist: Vec::new(),
            promise_worklist: Vec::new(),
            marked_objects: BitSet::default(),
            marked_strings: BitSet::default(),
            marked_arrays: BitSet::default(),
            marked_overflow: BitSet::default(),
            marked_closures: BitSet::default(),
            marked_upvalues: BitSet::default(),
            marked_native_fns: BitSet::default(),
            marked_bound_fns: BitSet::default(),
            marked_maps: BitSet::default(),
            marked_sets: BitSet::default(),
            marked_dates: BitSet::default(),
            marked_regexps: BitSet::default(),
            marked_errors: BitSet::default(),
            marked_promises: BitSet::default(),
            marked_iters: BitSet::default(),
            marked_generators: BitSet::default(),
            marked_bigints: BitSet::default(),
            marked_array_buffers: BitSet::default(),
            marked_typed_arrays: BitSet::default(),
            marked_data_views: BitSet::default(),
            marked_proxies: BitSet::default(),
            marked_weak_maps: BitSet::default(),
            marked_weak_sets: BitSet::default(),
            marked_weak_refs: BitSet::default(),
            marked_module_namespaces: BitSet::default(),
            live_weak_maps: Vec::new(),
            was_free_tmp: BitSet::default(),
            mod_roots_tmp: Vec::new(),
            pending_accessors_tmp: Vec::new(),
            rust_dirty_words: Vec::new(),
            rust_dirty_l2: Vec::new(),
            rust_dirty_word_bits: 0,
            dirty_maps: BitSet::default(),
            dirty_sets: BitSet::default(),
            card_table_active: false,
            sticky_active: false,
            sticky_expected_gc_runs: usize::MAX,
            old_marked_objects: BitSet::default(),
            prev_obj_len: 0,
            prev_live_objects: 0,
            last_major_live_objects: 0,
            prev_free_objects_sorted: false,
            old_marked_strings: BitSet::default(),
            prev_str_len: 0,
            prev_free_strings_len: 0,
            prev_free_strings_sorted: false,
            old_marked_arrays: BitSet::default(),
            old_marked_overflow: BitSet::default(),
            old_marked_closures: BitSet::default(),
            old_marked_upvalues: BitSet::default(),
            old_marked_native_fns: BitSet::default(),
            old_marked_bound_fns: BitSet::default(),
            old_marked_maps: BitSet::default(),
            old_marked_sets: BitSet::default(),
            old_marked_dates: BitSet::default(),
            old_marked_regexps: BitSet::default(),
            old_marked_errors: BitSet::default(),
            old_marked_promises: BitSet::default(),
            old_marked_iters: BitSet::default(),
            old_marked_generators: BitSet::default(),
            old_marked_bigints: BitSet::default(),
            old_marked_array_buffers: BitSet::default(),
            old_marked_typed_arrays: BitSet::default(),
            old_marked_data_views: BitSet::default(),
            old_marked_proxies: BitSet::default(),
            old_marked_weak_maps: BitSet::default(),
            old_marked_weak_sets: BitSet::default(),
            old_marked_weak_refs: BitSet::default(),
            old_marked_module_namespaces: BitSet::default(),
            minor_gc_streak: 0,
            churn_streak: 0,
            last_major_intern_len: 0,
            free_spans: Vec::new(),
            jit_write_barriers_active: false,
            str_arena: crate::heap::StringBumpArena::default(),
            arena_slice_fixups: Vec::new(),
            match_array_pool: Vec::new(),
            match_array_pool_warmed: false,
            pooled_array_vecs: Vec::new(),
            pooled_overflow_vecs: Vec::new(),
            pooled_uv_vecs: Vec::new(),
            accessor_atoms_bloom_ext: [0u64; 32],
            accessor_bloom_ext_gen: u64::MAX,
            recent_accessors: Vec::new(),
            recent_accessors_overflow: false,
        }
    }
}

impl GcScratch {
    #[inline(always)]
    pub(crate) fn record_recent_accessor(&mut self, oid: u32, atom: kodra_ast::Atom) {
        if !self.recent_accessors_overflow {
            let key = (oid, atom);
            if self.recent_accessors.last() != Some(&key) {
                if self.recent_accessors.len() < 4096 {
                    self.recent_accessors.push(key);
                } else {
                    self.recent_accessors_overflow = true;
                }
            }
        }
    }
    #[inline(always)]
    pub(crate) fn mark_card_dirty(&mut self, oid: u32) {
        let w = (oid >> 6) as usize;
        if w < self.rust_dirty_word_bits {
            let l1 = w >> 6;
            unsafe {
                *self.rust_dirty_words.get_unchecked_mut(l1) |= 1u64 << (w & 63);
                *self.rust_dirty_l2.get_unchecked_mut(l1 >> 6) |= 1u64 << (l1 & 63);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn mark_map_dirty(&mut self, mid: u32) {
        self.dirty_maps.set(mid as usize);
    }

    #[inline(always)]
    pub(crate) fn mark_set_dirty(&mut self, sid: u32) {
        self.dirty_sets.set(sid as usize);
    }

    #[inline(always)]
    pub(crate) fn clear_old_object(&mut self, oid: u32) {
        self.old_marked_objects.clear_bit(oid as usize);
    }

    /// Reclaim bloated GC mark bitsets & scratch worklists after a spike request restores back to
    /// a smaller checkpoint watermark.
    pub(crate) fn shrink_after_checkpoint(&mut self, obj_len: usize, str_len: usize) {
        #[inline]
        fn shrink_scratch_vec<T>(v: &mut Vec<T>, min_keep: usize) {
            if v.capacity() > min_keep.saturating_mul(4) {
                v.clear();
                v.shrink_to(min_keep);
            }
        }
        shrink_scratch_vec(&mut self.obj_worklist, 1024);
        shrink_scratch_vec(&mut self.promise_worklist, 256);
        shrink_scratch_vec(&mut self.live_weak_maps, 64);
        shrink_scratch_vec(&mut self.mod_roots_tmp, 128);
        shrink_scratch_vec(&mut self.pending_accessors_tmp, 128);
        shrink_scratch_vec(&mut self.arena_slice_fixups, 64);
        shrink_scratch_vec(&mut self.recent_accessors, 128);

        self.marked_objects.shrink_if_bloated(obj_len);
        self.old_marked_objects.shrink_if_bloated(obj_len);
        self.was_free_tmp.shrink_if_bloated(obj_len);
        self.marked_strings.shrink_if_bloated(str_len);
        self.old_marked_strings.shrink_if_bloated(str_len);
        self.marked_arrays.shrink_if_bloated(obj_len / 2);
        self.old_marked_arrays.shrink_if_bloated(obj_len / 2);
        self.marked_overflow.shrink_if_bloated(obj_len / 2);
        self.old_marked_overflow.shrink_if_bloated(obj_len / 2);
        self.marked_closures.shrink_if_bloated(obj_len / 4);
        self.old_marked_closures.shrink_if_bloated(obj_len / 4);
        self.marked_upvalues.shrink_if_bloated(obj_len / 4);
        self.old_marked_upvalues.shrink_if_bloated(obj_len / 4);

        let dirty_target = obj_len.div_ceil(4096).saturating_mul(2).max(64);
        if self.rust_dirty_words.capacity() > dirty_target.saturating_mul(2) {
            self.rust_dirty_words.clear();
            self.rust_dirty_words.shrink_to(dirty_target);
            self.rust_dirty_l2.clear();
            self.rust_dirty_l2.shrink_to(dirty_target.div_ceil(64).max(8));
            self.rust_dirty_word_bits = 0;
        }
    }

    pub(crate) fn invalidate_sticky(&mut self) {
        self.sticky_active = false;
        self.sticky_expected_gc_runs = usize::MAX;
        self.old_marked_objects.clear();
        self.prev_obj_len = 0;
        self.prev_live_objects = 0;
        self.last_major_live_objects = 0;
        self.prev_free_objects_sorted = false;
        self.old_marked_strings.clear();
        self.prev_str_len = 0;
        self.prev_free_strings_len = 0;
        self.prev_free_strings_sorted = false;
        self.old_marked_arrays.clear();
        self.old_marked_overflow.clear();
        self.old_marked_closures.clear();
        self.old_marked_upvalues.clear();
        self.old_marked_native_fns.clear();
        self.old_marked_bound_fns.clear();
        self.old_marked_maps.clear();
        self.old_marked_sets.clear();
        self.old_marked_dates.clear();
        self.old_marked_regexps.clear();
        self.old_marked_errors.clear();
        self.old_marked_promises.clear();
        self.old_marked_iters.clear();
        self.old_marked_generators.clear();
        self.old_marked_bigints.clear();
        self.old_marked_array_buffers.clear();
        self.old_marked_typed_arrays.clear();
        self.old_marked_data_views.clear();
        self.old_marked_proxies.clear();
        self.old_marked_weak_maps.clear();
        self.old_marked_weak_sets.clear();
        self.old_marked_weak_refs.clear();
        self.old_marked_module_namespaces.clear();
        self.rust_dirty_words.clear();
        self.rust_dirty_l2.clear();
        self.rust_dirty_word_bits = 0;
        self.dirty_maps.clear();
        self.dirty_sets.clear();
        self.card_table_active = false;
        self.minor_gc_streak = 0;
        self.churn_streak = 0;
        self.last_major_intern_len = 0;
        self.accessor_bloom_ext_gen = u64::MAX;
        self.recent_accessors.clear();
        self.recent_accessors_overflow = false;
    }

    /// Pre-seed all `marked_*` bitsets from `old_marked_*` at the start of a Minor GC so tracing
    /// stops immediately upon hitting any old object and sweeping skips all old-gen slots!
    fn seed_minor_marks_from_old(&mut self) {
        self.marked_objects.or_assign(&self.old_marked_objects);
        self.marked_strings.or_assign(&self.old_marked_strings);
        self.marked_arrays.or_assign(&self.old_marked_arrays);
        self.marked_overflow.or_assign(&self.old_marked_overflow);
        self.marked_closures.or_assign(&self.old_marked_closures);
        self.marked_upvalues.or_assign(&self.old_marked_upvalues);
        self.marked_native_fns.or_assign(&self.old_marked_native_fns);
        self.marked_bound_fns.or_assign(&self.old_marked_bound_fns);
        self.marked_maps.or_assign(&self.old_marked_maps);
        self.marked_sets.or_assign(&self.old_marked_sets);
        self.marked_dates.or_assign(&self.old_marked_dates);
        self.marked_regexps.or_assign(&self.old_marked_regexps);
        self.marked_errors.or_assign(&self.old_marked_errors);
        self.marked_promises.or_assign(&self.old_marked_promises);
        self.marked_iters.or_assign(&self.old_marked_iters);
        self.marked_generators.or_assign(&self.old_marked_generators);
        self.marked_bigints.or_assign(&self.old_marked_bigints);
        self.marked_array_buffers
            .or_assign(&self.old_marked_array_buffers);
        self.marked_typed_arrays
            .or_assign(&self.old_marked_typed_arrays);
        self.marked_data_views.or_assign(&self.old_marked_data_views);
        self.marked_proxies.or_assign(&self.old_marked_proxies);
        self.marked_weak_maps.or_assign(&self.old_marked_weak_maps);
        self.marked_weak_sets.or_assign(&self.old_marked_weak_sets);
        self.marked_weak_refs.or_assign(&self.old_marked_weak_refs);
        self.marked_module_namespaces
            .or_assign(&self.old_marked_module_namespaces);
    }

    /// Zero-copy swap of live bitsets into `old_marked_*` at the end of GC.
    fn promote_marks_to_old(&mut self) {
        std::mem::swap(&mut self.marked_objects, &mut self.old_marked_objects);
        std::mem::swap(&mut self.marked_strings, &mut self.old_marked_strings);
        std::mem::swap(&mut self.marked_arrays, &mut self.old_marked_arrays);
        std::mem::swap(&mut self.marked_overflow, &mut self.old_marked_overflow);
        std::mem::swap(&mut self.marked_closures, &mut self.old_marked_closures);
        std::mem::swap(&mut self.marked_upvalues, &mut self.old_marked_upvalues);
        std::mem::swap(&mut self.marked_native_fns, &mut self.old_marked_native_fns);
        std::mem::swap(&mut self.marked_bound_fns, &mut self.old_marked_bound_fns);
        std::mem::swap(&mut self.marked_maps, &mut self.old_marked_maps);
        std::mem::swap(&mut self.marked_sets, &mut self.old_marked_sets);
        std::mem::swap(&mut self.marked_dates, &mut self.old_marked_dates);
        std::mem::swap(&mut self.marked_regexps, &mut self.old_marked_regexps);
        std::mem::swap(&mut self.marked_errors, &mut self.old_marked_errors);
        std::mem::swap(&mut self.marked_promises, &mut self.old_marked_promises);
        std::mem::swap(&mut self.marked_iters, &mut self.old_marked_iters);
        std::mem::swap(&mut self.marked_generators, &mut self.old_marked_generators);
        std::mem::swap(&mut self.marked_bigints, &mut self.old_marked_bigints);
        std::mem::swap(
            &mut self.marked_array_buffers,
            &mut self.old_marked_array_buffers,
        );
        std::mem::swap(
            &mut self.marked_typed_arrays,
            &mut self.old_marked_typed_arrays,
        );
        std::mem::swap(&mut self.marked_data_views, &mut self.old_marked_data_views);
        std::mem::swap(&mut self.marked_proxies, &mut self.old_marked_proxies);
        std::mem::swap(&mut self.marked_weak_maps, &mut self.old_marked_weak_maps);
        std::mem::swap(&mut self.marked_weak_sets, &mut self.old_marked_weak_sets);
        std::mem::swap(&mut self.marked_weak_refs, &mut self.old_marked_weak_refs);
        std::mem::swap(
            &mut self.marked_module_namespaces,
            &mut self.old_marked_module_namespaces,
        );
    }

    /// Scan an old object's own inline/overflow property slots and closure `home_proto`
    /// for newly stored young references (unconditionally visits `overflow` even when `ov_idx` is
    /// already marked in `old_marked_overflow`).
    /// Note: every `Shape.proto` is already rooted by `root_protos()` in Step 1, so we skip the
    /// redundant `heap.shapes.get(obj.shape).proto` lookup here!
    #[inline]
    fn trace_old_object_slots(&mut self, heap: &Heap, oid: u32) {
        let obj = unsafe { heap.objects.get_unchecked(oid as usize) };
        if (obj.flags & FLAG_GC_FREE) != 0 {
            return;
        }
        if obj.kind == ObjKind::Closure && obj.extra != NO_EXTRA {
            let hp = heap.closures[obj.extra as usize].home_proto;
            if hp != INVALID_OBJ {
                self.mark_obj(hp);
            }
        } else if obj.kind == ObjKind::Array
            && obj.extra != crate::heap::EMPTY_ARRAY_HEADER_ID
            && obj.extra != NO_EXTRA
        {
            // An old CoW empty array (`extra == 0`) lazily materialized into a young `aid`
            // dirties this card; trace the newly attached young backing array & its elements!
            let aid = obj.extra as usize;
            if !self.old_marked_arrays.get(aid) {
                self.mark_array(heap, obj.extra);
            }
        }
        let inline_n = (obj.slot_len as usize).min(crate::heap::INLINE_SLOTS);
        if inline_n > 0 {
            let slots = unsafe { obj.inline_slots.get_unchecked(..inline_n) };
            self.mark_values_slice(slots);
        }
        let overflow = obj.overflow;
        if overflow != NO_OVERFLOW {
            let ov_idx = overflow as usize;
            self.marked_overflow.set(ov_idx);
            let ov = unsafe { heap.overflow_slots.get_unchecked(ov_idx) };
            if !ov.is_empty() {
                self.mark_values_slice(ov);
            }
        }
    }

    /// Scan an old generator's mutable fields for newly stored young references during Minor GC.
    #[inline]
    fn trace_old_generator(&mut self, heap: &Heap, gid: u32) {
        let g = &heap.generators[gid as usize];
        for item in &g.async_gen_queue {
            self.mark_value(item.arg);
            self.mark_obj(item.out_prom_oid);
        }
        if g.state == GeneratorState::Completed {
            return;
        }
        if let Some(aoid) = g.args_obj {
            self.mark_obj(aoid);
        }
        if let Some(v) = g.yield_star_iter {
            self.mark_value(v);
        }
        if let Some(v) = g.yield_star_next {
            self.mark_value(v);
        }
        for pf in &g.pending_finally_stack {
            if let Some(v) = pf.err {
                self.mark_value(v);
            }
            if let Some(v) = pf.ret {
                self.mark_value(v);
            }
        }
        if g.state != GeneratorState::Executing && !g.saved_regs.is_empty() {
            self.mark_values_slice(&g.saved_regs);
        }
        if !g.saved_args.is_empty() {
            self.mark_values_slice(&g.saved_args);
        }
        for &(_, uv_id) in &g.saved_upvalues {
            self.mark_upvalue(heap, uv_id);
        }
    }

    /// Scan remembered old-gen roots during Minor GC:
    /// - If `cards_complete`: scans JIT-dirtied 512-object cards via 8-byte SWAR skips + exact
    ///   `64`-object `HBT-64` Rust dirty words via `tzcnt`.
    /// - Otherwise performs a linear prefetchable sequential scan over `old_marked_objects`.
    /// - Scans ONLY dirty old `maps`/`sets` (`old_marked_* & dirty_*`), plus mutable `arrays`,
    ///   `upvalues`, `promises`, `generators`, `old_marked_weak_maps`, and `prepared_error_stacks`.
    fn trace_minor_remembered_set(
        &mut self,
        heap: &Heap,
        cards_complete: bool,
        jit_ran_since_gc: bool,
        jit_dirty_cards: &[u8],
        weak_leaf_mids: &[u32],
        weak_flag_mid: Option<u32>,
    ) {
        // 1. Old JsObject own inline/overflow slots (card-filtered when write barriers are complete!)
        let old_obj_len = self.old_marked_objects.len;
        if old_obj_len > 0 {
            let total_words = old_obj_len.div_ceil(64);
            if cards_complete {
                let scan_jit_cards = jit_ran_since_gc || self.jit_write_barriers_active;
                if scan_jit_cards && !jit_dirty_cards.is_empty() {
                    let total_cards = old_obj_len.div_ceil(1usize << CARD_SHIFT);
                    let check_slots = total_cards.min(jit_dirty_cards.len());
                    let q_cnt = check_slots.div_ceil(8);
                    let jit_ptr = jit_dirty_cards.as_ptr();
                    for q in 0..q_cnt {
                        let chunk = unsafe { std::ptr::read_unaligned(jit_ptr.add(q * 8) as *const u64) };
                        if chunk == 0 {
                            continue;
                        }
                        let base_m = q * 8;
                        let end_b = (check_slots - base_m).min(8);
                        for b in 0..end_b {
                            if unsafe { *jit_ptr.add(base_m + b) } == 0 {
                                continue;
                            }
                            let mut card = base_m + b;
                            while card < total_cards {
                                let w_start = card << 3;
                                let w_end = (w_start + 8).min(total_words);
                                for w in w_start..w_end {
                                    let mut word = unsafe { *self.old_marked_objects.words.get_unchecked(w) };
                                    if (w + 1) * 64 > old_obj_len {
                                        word &= (1u64 << (old_obj_len - w * 64)) - 1;
                                    }
                                    while word != 0 {
                                        let bit = word.trailing_zeros() as usize;
                                        let oid = ((w << 6) | bit) as u32;
                                        self.trace_old_object_slots(heap, oid);
                                        word &= word - 1;
                                    }
                                }
                                card += 8192;
                            }
                        }
                    }
                }
                let l2_len = self.rust_dirty_l2.len();
                for l2_idx in 0..l2_len {
                    let mut l2_w = unsafe { *self.rust_dirty_l2.get_unchecked(l2_idx) };
                    while l2_w != 0 {
                        let l1_off = l2_w.trailing_zeros() as usize;
                        l2_w &= l2_w - 1;
                        let l1_idx = (l2_idx << 6) | l1_off;
                        let mut rw = unsafe { *self.rust_dirty_words.get_unchecked(l1_idx) };
                        while rw != 0 {
                            let bit = rw.trailing_zeros() as usize;
                            rw &= rw - 1;
                            let w = (l1_idx << 6) | bit;
                            if w >= total_words {
                                continue;
                            }
                            if scan_jit_cards
                                && unsafe { *jit_dirty_cards.get_unchecked((w >> 3) & 8191) } != 0
                            {
                                continue;
                            }
                            let mut word = unsafe { *self.old_marked_objects.words.get_unchecked(w) };
                            if (w + 1) * 64 > old_obj_len {
                                word &= (1u64 << (old_obj_len - w * 64)) - 1;
                            }
                            while word != 0 {
                                let obit = word.trailing_zeros() as usize;
                                let oid = ((w << 6) | obit) as u32;
                                self.trace_old_object_slots(heap, oid);
                                word &= word - 1;
                            }
                        }
                    }
                }
            } else {
                for w in 0..total_words {
                    let mut word = unsafe { *self.old_marked_objects.words.get_unchecked(w) };
                    if (w + 1) * 64 > old_obj_len {
                        word &= (1u64 << (old_obj_len - w * 64)) - 1;
                    }
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        let oid = ((w << 6) | bit) as u32;
                        self.trace_old_object_slots(heap, oid);
                        word &= word - 1;
                    }
                }
            }
        }

        // 2. Old mutable container side tables (`arrays`, dirty `maps`, dirty `sets`, `upvalues`, `promises`, `generators`)
        let old_arr_len = self.old_marked_arrays.len;
        if old_arr_len > 0 {
            let ptr = self.old_marked_arrays.words.as_ptr();
            let words = old_arr_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) };
                if (w + 1) * 64 > old_arr_len {
                    word &= (1u64 << (old_arr_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let aid = (w << 6) | bit;
                    let elems = unsafe { heap.arrays.get_unchecked(aid) };
                    if !elems.is_empty() {
                        self.mark_values_slice(elems);
                    }
                    word &= word - 1;
                }
            }
        }

        let old_map_len = self.old_marked_maps.len.min(self.dirty_maps.len);
        if old_map_len > 0 {
            let ptr = self.old_marked_maps.words.as_ptr();
            let d_ptr = self.dirty_maps.words.as_ptr();
            let words = old_map_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) & *d_ptr.add(w) };
                if (w + 1) * 64 > old_map_len {
                    word &= (1u64 << (old_map_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let mid = ((w << 6) | bit) as u32;
                    let is_weak_store =
                        weak_flag_mid == Some(mid) || weak_leaf_mids.contains(&mid);
                    if !is_weak_store {
                        for &(k, v) in &heap.maps[mid as usize].entries {
                            if k != Value::EMPTY {
                                self.mark_value(k);
                                self.mark_value(v);
                            }
                        }
                    }
                    word &= word - 1;
                }
            }
        }

        let old_set_len = self.old_marked_sets.len.min(self.dirty_sets.len);
        if old_set_len > 0 {
            let ptr = self.old_marked_sets.words.as_ptr();
            let d_ptr = self.dirty_sets.words.as_ptr();
            let words = old_set_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) & *d_ptr.add(w) };
                if (w + 1) * 64 > old_set_len {
                    word &= (1u64 << (old_set_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let sid = (w << 6) | bit;
                    for &v in &heap.sets[sid].items {
                        if v != Value::EMPTY {
                            self.mark_value(v);
                        }
                    }
                    word &= word - 1;
                }
            }
        }
        let old_uv_len = self.old_marked_upvalues.len;
        if old_uv_len > 0 {
            let ptr = self.old_marked_upvalues.words.as_ptr();
            let words = old_uv_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) };
                if (w + 1) * 64 > old_uv_len {
                    word &= (1u64 << (old_uv_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let uv_id = (w << 6) | bit;
                    if let UpvalueState::Closed(v) = heap.upvalues[uv_id] {
                        self.mark_value(v);
                    }
                    word &= word - 1;
                }
            }
        }

        let old_prom_len = self.old_marked_promises.len;
        if old_prom_len > 0 {
            let ptr = self.old_marked_promises.words.as_ptr();
            let words = old_prom_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) };
                if (w + 1) * 64 > old_prom_len {
                    word &= (1u64 << (old_prom_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let pid = ((w << 6) | bit) as u32;
                    self.trace_promise(heap, pid);
                    word &= word - 1;
                }
            }
        }

        let old_gen_len = self.old_marked_generators.len;
        if old_gen_len > 0 {
            let ptr = self.old_marked_generators.words.as_ptr();
            let words = old_gen_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) };
                if (w + 1) * 64 > old_gen_len {
                    word &= (1u64 << (old_gen_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let gid = ((w << 6) | bit) as u32;
                    self.trace_old_generator(heap, gid);
                    word &= word - 1;
                }
            }
        }

        // Old live WeakMaps must participate in the ephemeron fixpoint (`oldKey -> youngVal`!)
        let old_wm_len = self.old_marked_weak_maps.len;
        if old_wm_len > 0 {
            let ptr = self.old_marked_weak_maps.words.as_ptr();
            let words = old_wm_len.div_ceil(64);
            for w in 0..words {
                let mut word = unsafe { *ptr.add(w) };
                if (w + 1) * 64 > old_wm_len {
                    word &= (1u64 << (old_wm_len - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let wmid = ((w << 6) | bit) as u32;
                    self.live_weak_maps.push(wmid);
                    word &= word - 1;
                }
            }
        }

        if !heap.prepared_error_stacks.is_empty() {
            for (&eid, &v) in &heap.prepared_error_stacks {
                if self.old_marked_errors.get(eid as usize) {
                    self.mark_value(v);
                }
            }
        }
        if !heap.arguments_map.is_empty() {
            for (&arg_oid, uvs) in &heap.arguments_map {
                if self.old_marked_objects.get(arg_oid as usize) {
                    for &uv_opt in uvs {
                        if let Some(uv_id) = uv_opt {
                            self.mark_upvalue(heap, uv_id);
                        }
                    }
                }
            }
        }
        if !heap.private_elements.is_empty() {
            for (&(oid, _, _), entry) in &heap.private_elements {
                if self.old_marked_objects.get(oid as usize) {
                    match *entry {
                        crate::heap::PrivateEntry::Field(v)
                        | crate::heap::PrivateEntry::Method(v) => self.mark_value(v),
                        crate::heap::PrivateEntry::Accessor { getter, setter } => {
                            if let Some(g) = getter {
                                self.mark_value(g);
                            }
                            if let Some(s) = setter {
                                self.mark_value(s);
                            }
                        }
                    }
                }
            }
        }
    }

    fn reset_card_table(&mut self, obj_n: usize, map_n: usize, set_n: usize) {
        // Clear only touched L1 dirty words via L2 summary (`O(#dirty)`), then ensure sizes cover arenas.
        for l2_idx in 0..self.rust_dirty_l2.len() {
            let mut l2_w = self.rust_dirty_l2[l2_idx];
            if l2_w != 0 {
                self.rust_dirty_l2[l2_idx] = 0;
                while l2_w != 0 {
                    let l1_off = l2_w.trailing_zeros() as usize;
                    l2_w &= l2_w - 1;
                    let l1_idx = (l2_idx << 6) | l1_off;
                    if l1_idx < self.rust_dirty_words.len() {
                        self.rust_dirty_words[l1_idx] = 0;
                    }
                }
            }
        }
        let word_bits = obj_n.div_ceil(64);
        let l1_needed = word_bits.div_ceil(64);
        let l2_needed = l1_needed.div_ceil(64);
        if self.rust_dirty_words.len() < l1_needed {
            self.rust_dirty_words.resize(l1_needed, 0);
        }
        if self.rust_dirty_l2.len() < l2_needed {
            self.rust_dirty_l2.resize(l2_needed, 0);
        }
        self.rust_dirty_word_bits = word_bits;
        self.dirty_maps.reset(map_n);
        self.dirty_sets.reset(set_n);
        self.card_table_active = true;
    }

    fn prepare(&mut self, heap: &Heap) {
        self.obj_worklist.clear();
        if self.obj_worklist.capacity() < 256 {
            self.obj_worklist.reserve(256);
        }
        self.promise_worklist.clear();
        self.live_weak_maps.clear();
        self.marked_objects.reset(heap.objects.len());
        self.marked_strings.reset(heap.strings.len());
        self.marked_arrays.reset(heap.arrays.len());
        self.marked_overflow.reset(heap.overflow_slots.len());
        self.marked_closures.reset(heap.closures.len());
        self.marked_upvalues.reset(heap.upvalues.len());
        self.marked_native_fns.reset(heap.native_fns.len());
        self.marked_bound_fns.reset(heap.bound_fns.len());
        self.marked_maps.reset(heap.maps.len());
        self.marked_sets.reset(heap.sets.len());
        self.marked_dates.reset(heap.dates.len());
        self.marked_regexps.reset(heap.regexps.len());
        self.marked_errors.reset(heap.errors.len());
        self.marked_promises.reset(heap.promises.len());
        self.marked_iters.reset(heap.iters.len());
        self.marked_generators.reset(heap.generators.len());
        self.marked_bigints.reset(heap.bigints.len());
        self.marked_array_buffers.reset(heap.array_buffers.len());
        self.marked_typed_arrays.reset(heap.typed_arrays.len());
        self.marked_data_views.reset(heap.data_views.len());
        self.marked_proxies.reset(heap.proxies.len());
        self.marked_weak_maps.reset(heap.weak_maps.len());
        self.marked_weak_sets.reset(heap.weak_sets.len());
        self.marked_weak_refs.reset(heap.weak_refs.len());
        self.marked_module_namespaces
            .reset(heap.module_namespaces.len());
    }

    #[inline(always)]
    fn mark_obj(&mut self, oid: u32) {
        if self.marked_objects.test_and_set(oid as usize) {
            self.obj_worklist.push(oid);
        }
    }

    #[inline(always)]
    fn mark_value(&mut self, val: Value) {
        let bits = val.bits();
        // Single-compare fast reject for f64, i32, undefined, null, bool, and EMPTY!
        if bits < crate::value::TAG_STR {
            return;
        }
        let tag = bits & crate::value::TAG_MASK;
        let id = bits as u32;
        if tag == crate::value::TAG_OBJ {
            if self.marked_objects.test_and_set(id as usize) {
                self.obj_worklist.push(id);
            }
        } else if tag == crate::value::TAG_STR {
            self.marked_strings.set(id as usize);
        } else if tag == crate::value::TAG_BIGINT {
            self.marked_bigints.set(id as usize);
        }
    }

    /// Tight register-hoisted loop over a slice of NaN-boxed `Value`s (arrays, inline/overflow slots,
    /// globals, register stack). Split-borrowing the bitset pointers + `obj_worklist` keeps them in CPU
    /// registers across `obj_worklist.push`, with a single unsigned compare skipping all non-heap values!
    #[inline(always)]
    fn mark_values_slice(&mut self, vals: &[Value]) {
        let obj_words = self.marked_objects.words.as_mut_ptr();
        let obj_len = self.marked_objects.len;
        let str_words = self.marked_strings.words.as_mut_ptr();
        let str_len = self.marked_strings.len;
        let bi_words = self.marked_bigints.words.as_mut_ptr();
        let bi_len = self.marked_bigints.len;
        let obj_wl = &mut self.obj_worklist;
        for &val in vals {
            let bits = val.bits();
            if bits < crate::value::TAG_STR {
                continue;
            }
            let tag = bits & crate::value::TAG_MASK;
            let id = (bits as u32) as usize;
            if tag == crate::value::TAG_OBJ {
                if id < obj_len {
                    unsafe {
                        let w = obj_words.add(id >> 6);
                        let mask = 1u64 << (id & 63);
                        if (*w & mask) == 0 {
                            *w |= mask;
                            obj_wl.push(id as u32);
                        }
                    }
                }
            } else if tag == crate::value::TAG_STR {
                if id < str_len {
                    unsafe {
                        *str_words.add(id >> 6) |= 1u64 << (id & 63);
                    }
                }
            } else if tag == crate::value::TAG_BIGINT && id < bi_len {
                unsafe {
                    *bi_words.add(id >> 6) |= 1u64 << (id & 63);
                }
            }
        }
    }

    #[inline(always)]
    fn mark_promise(&mut self, pid: u32) {
        if self.marked_promises.test_and_set(pid as usize) {
            self.promise_worklist.push(pid);
        }
    }

    #[inline]
    fn mark_upvalue(&mut self, heap: &Heap, uv_id: u32) {
        let idx = uv_id as usize;
        if self.marked_upvalues.test_and_set(idx) {
            if let UpvalueState::Closed(v) = heap.upvalues[idx] {
                self.mark_value(v);
            }
        }
    }

    #[inline]
    fn mark_array(&mut self, heap: &Heap, aid: u32) {
        let idx = aid as usize;
        if self.marked_arrays.test_and_set(idx) {
            let elems = unsafe { heap.arrays.get_unchecked(idx) };
            if !elems.is_empty() {
                self.mark_values_slice(elems);
            }
        }
    }

    #[inline]
    fn mark_closure(&mut self, heap: &Heap, cid: u32) {
        let idx = cid as usize;
        if self.marked_closures.test_and_set(idx) {
            let closure = &heap.closures[idx];
            if closure.home_proto != INVALID_OBJ {
                self.mark_obj(closure.home_proto);
            }
            for &uv_id in &closure.upvalues {
                self.mark_upvalue(heap, uv_id);
            }
        }
    }

    #[inline]
    fn mark_bound_fn(&mut self, heap: &Heap, bid: u32) {
        let idx = bid as usize;
        if self.marked_bound_fns.test_and_set(idx) {
            let bf = &heap.bound_fns[idx];
            let target = bf.target;
            let bound_this = bf.bound_this;
            if target != INVALID_OBJ {
                self.mark_obj(target);
                // `promise_ctor_fn` binds `pid` as an i32 `bound_this` on a NativeFn
                // named `resolve` or `reject`. Keep that PromiseData slot alive while
                // the resolve/reject function remains reachable!
                if (target as usize) < heap.objects.len() {
                    let target_obj = heap.objects[target as usize];
                    if target_obj.kind == ObjKind::NativeFn && target_obj.extra != NO_EXTRA {
                        if let Some(nf) = heap.native_fns.get(target_obj.extra as usize) {
                            if nf.name == atoms::RESOLVE || nf.name == atoms::REJECT {
                                if let Some(pid_i32) = bound_this.as_int() {
                                    if pid_i32 >= 0 && (pid_i32 as usize) < heap.promises.len() {
                                        self.mark_promise(pid_i32 as u32);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            self.mark_value(bound_this);
            for &v in &bf.bound_args {
                self.mark_value(v);
            }
        }
    }

    #[inline]
    fn mark_map(&mut self, heap: &Heap, mid: u32) {
        let idx = mid as usize;
        if self.marked_maps.test_and_set(idx) {
            for &(k, v) in &heap.maps[idx].entries {
                if k != Value::EMPTY {
                    self.mark_value(k);
                    self.mark_value(v);
                }
            }
        }
    }

    #[inline]
    fn mark_set(&mut self, heap: &Heap, sid: u32) {
        let idx = sid as usize;
        if self.marked_sets.test_and_set(idx) {
            for &v in &heap.sets[idx].items {
                if v != Value::EMPTY {
                    self.mark_value(v);
                }
            }
        }
    }

    #[inline]
    fn mark_iter(&mut self, heap: &Heap, iid: u32) {
        let idx = iid as usize;
        if self.marked_iters.test_and_set(idx) {
            match heap.iters[idx].kind {
                IterKind::Array { aid, oid } => {
                    self.mark_array(heap, aid);
                    if oid != INVALID_OBJ {
                        self.mark_obj(oid);
                    }
                }
                IterKind::String(sid) => self.marked_strings.set(sid as usize),
                IterKind::Map(mid) => self.mark_map(heap, mid),
                IterKind::Set(sid) => self.mark_set(heap, sid),
                IterKind::Builtin { target, done, .. } => {
                    if !done {
                        self.mark_value(target);
                    }
                }
                IterKind::Custom { target, next_fn } => {
                    if target != INVALID_OBJ {
                        self.mark_obj(target);
                    }
                    self.mark_value(next_fn);
                }
                IterKind::Empty => {}
            }
        }
    }

    #[inline]
    fn mark_error(&mut self, heap: &Heap, eid: u32) {
        let idx = eid as usize;
        if self.marked_errors.test_and_set(idx) {
            if !heap.prepared_error_stacks.is_empty() {
                if let Some(&v) = heap.prepared_error_stacks.get(&eid) {
                    self.mark_value(v);
                }
            }
        }
    }

    #[inline]
    fn mark_generator(&mut self, heap: &Heap, gid: u32) {
        let idx = gid as usize;
        if self.marked_generators.test_and_set(idx) {
            let g = &heap.generators[idx];
            if g.closure_obj != INVALID_OBJ {
                self.mark_obj(g.closure_obj);
            }
            self.mark_value(g.this_val);
            if let Some(aoid) = g.args_obj {
                self.mark_obj(aoid);
            }
            if let Some(v) = g.yield_star_iter {
                self.mark_value(v);
            }
            if let Some(v) = g.yield_star_next {
                self.mark_value(v);
            }
            for pf in &g.pending_finally_stack {
                if let Some(v) = pf.err {
                    self.mark_value(v);
                }
                if let Some(v) = pf.ret {
                    self.mark_value(v);
                }
            }
            if g.state != GeneratorState::Executing {
                for &v in &g.saved_regs {
                    self.mark_value(v);
                }
            }
            for &v in &g.saved_args {
                self.mark_value(v);
            }
            for &(_, uv_id) in &g.saved_upvalues {
                self.mark_upvalue(heap, uv_id);
            }
            for item in &g.async_gen_queue {
                self.mark_value(item.arg);
                self.mark_obj(item.out_prom_oid);
            }
        }
    }

    #[inline]
    fn trace_object(&mut self, heap: &Heap, oid: u32) {
        // SAFETY: `mark_obj` only pushes `oid < heap.objects.len()`.
        // Borrow `&JsObject` (avoid copying 64 bytes onto stack when `slot_len == 0`!).
        let obj = unsafe { heap.objects.get_unchecked(oid as usize) };
        if (obj.flags & FLAG_GC_FREE) != 0 {
            return;
        }

        // Trace ONLY populated inline property slots `0..slot_len.min(INLINE_SLOTS)`:
        // dense Arrays/Dates/RegExps/Closures/Promises/Generators have `slot_len == 0` (skip all 6!),
        // and 2-field objects (`{ kind, value }`, `{ value, done }`) trace 2 instead of 6!
        let inline_n = (obj.slot_len as usize).min(crate::heap::INLINE_SLOTS);
        if inline_n > 0 {
            let slots = unsafe { obj.inline_slots.get_unchecked(..inline_n) };
            self.mark_values_slice(slots);
        }

        // Trace overflow property slots if allocated
        let overflow = obj.overflow;
        if overflow != NO_OVERFLOW {
            let ov_idx = overflow as usize;
            if self.marked_overflow.test_and_set(ov_idx) {
                let ov = unsafe { heap.overflow_slots.get_unchecked(ov_idx) };
                if !ov.is_empty() {
                    self.mark_values_slice(ov);
                }
            }
        }

        // Note: every `Shape.proto` in `heap.shapes` is already rooted via `root_protos()` in step 1,
        // so we skip per-object `heap.shapes.get(obj.shape).proto` lookups in the hot trace loop!

        // Trace kind-specific side table entry (fast-path Array & Closure before cold match!)
        let extra = obj.extra;
        if extra != NO_EXTRA {
            let kind = obj.kind;
            if kind == ObjKind::Array {
                self.mark_array(heap, extra);
            } else if kind == ObjKind::Closure {
                self.mark_closure(heap, extra);
            } else {
                self.trace_object_extra_cold(heap, kind, extra);
            }
        }
    }

    #[inline(never)]
    fn trace_object_extra_cold(&mut self, heap: &Heap, kind: ObjKind, extra: u32) {
        match kind {
            ObjKind::Plain | ObjKind::Array | ObjKind::Closure => {}
            ObjKind::NativeFn => self.marked_native_fns.set(extra as usize),
            ObjKind::BoundFn => self.mark_bound_fn(heap, extra),
            ObjKind::Map => self.mark_map(heap, extra),
            ObjKind::Set => self.mark_set(heap, extra),
            ObjKind::Date => self.marked_dates.set(extra as usize),
            ObjKind::RegExp => self.marked_regexps.set(extra as usize),
            ObjKind::Error => self.mark_error(heap, extra),
            ObjKind::Promise => self.mark_promise(extra),
            ObjKind::Iterator => self.mark_iter(heap, extra),
            ObjKind::Generator => self.mark_generator(heap, extra),
            ObjKind::ArrayBuffer => self.marked_array_buffers.set(extra as usize),
            ObjKind::TypedArray => {
                if self.marked_typed_arrays.test_and_set(extra as usize) {
                    let buf_oid = heap.typed_arrays[extra as usize].buffer_oid;
                    if buf_oid != INVALID_OBJ {
                        self.mark_obj(buf_oid);
                    }
                }
            }
            ObjKind::DataView => {
                if self.marked_data_views.test_and_set(extra as usize) {
                    let buf_oid = heap.data_views[extra as usize].buffer_oid;
                    if buf_oid != INVALID_OBJ {
                        self.mark_obj(buf_oid);
                    }
                }
            }
            ObjKind::Proxy => {
                if self.marked_proxies.test_and_set(extra as usize) {
                    let p = heap.proxies[extra as usize];
                    if !p.revoked {
                        if p.target != INVALID_OBJ {
                            self.mark_obj(p.target);
                        }
                        if p.handler != INVALID_OBJ {
                            self.mark_obj(p.handler);
                        }
                    }
                }
            }
            ObjKind::WeakMap => {
                if self.marked_weak_maps.test_and_set(extra as usize) {
                    self.live_weak_maps.push(extra);
                }
            }
            ObjKind::WeakSet => {
                self.marked_weak_sets.set(extra as usize);
            }
            ObjKind::WeakRef => {
                self.marked_weak_refs.set(extra as usize);
            }
            ObjKind::ModuleNamespace => {
                if self.marked_module_namespaces.test_and_set(extra as usize) {
                    for &(_, env_oid, _) in &heap.module_namespaces[extra as usize].live_bindings {
                        if env_oid != INVALID_OBJ {
                            self.mark_obj(env_oid);
                        }
                    }
                }
            }
        }
    }

    fn trace_promise(&mut self, heap: &Heap, pid: u32) {
        let p = &heap.promises[pid as usize];
        self.mark_value(p.result);
        for r in &p.reactions {
            if let Some(v) = r.on_fulfilled {
                self.mark_value(v);
            }
            if let Some(v) = r.on_rejected {
                self.mark_value(v);
            }
            self.mark_promise(r.target_promise);
        }
    }

    #[inline]
    fn drain_worklists(&mut self, heap: &Heap) {
        while !self.obj_worklist.is_empty() || !self.promise_worklist.is_empty() {
            while let Some(oid) = self.obj_worklist.pop() {
                #[cfg(target_arch = "x86_64")]
                {
                    let wlen = self.obj_worklist.len();
                    if wlen >= 4 {
                        let next_oid = unsafe { *self.obj_worklist.get_unchecked(wlen - 4) };
                        unsafe {
                            let ptr = heap.objects.as_ptr().add(next_oid as usize) as *const i8;
                            std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                }
                self.trace_object(heap, oid);
            }
            while let Some(pid) = self.promise_worklist.pop() {
                self.trace_promise(heap, pid);
            }
        }
    }
}

impl Vm {
    /// Flush any unused Immix bump-pointer nursery tail `[nursery_cur, nursery_end)` back to `Heap`:
    /// - If the span sits at the tail of `heap.objects` (`nursery_is_tail != 0 && nursery_end == objects.len()`),
    ///   truncates `heap.objects` to `nursery_cur` in O(1) without ever faulting untouched virgin `mmap` pages!
    /// - Otherwise stamps `FLAG_GC_FREE` headers on the unused slots and returns `(nursery_cur, nursery_end)`
    ///   to `heap.free_spans` so GC and snapshots observe 100% initialized, sound object slots.
    pub fn flush_nursery_bump(&mut self) {
        let cur = self.nursery_cur;
        let end = self.nursery_end;
        let is_tail = self.nursery_is_tail;
        self.nursery_cur = 0;
        self.nursery_end = 0;
        self.nursery_is_tail = 0;
        if cur >= end {
            return;
        }
        let cur_u = cur as usize;
        let end_u = end as usize;
        if is_tail != 0 && end_u == self.heap.objects.len() {
            self.heap.objects.truncate(cur_u);
            let unused = end_u - cur_u;
            self.heap.alloc_since_gc = self.heap.alloc_since_gc.saturating_sub(unused);
            if self.heap.max_heap_bytes != 0 {
                self.heap
                    .release_bytes(unused.saturating_mul(std::mem::size_of::<JsObject>()));
            }
            self.objects_len = self.heap.objects.len();
        } else {
            let safe_end = end_u.min(self.heap.objects.len());
            if cur_u < safe_end {
                let ptr = self.heap.objects.as_mut_ptr();
                for idx in cur_u..safe_end {
                    unsafe {
                        let slot = ptr.add(idx);
                        std::ptr::addr_of_mut!((*slot).shape).write(0);
                        std::ptr::addr_of_mut!((*slot).kind).write(ObjKind::Plain);
                        std::ptr::addr_of_mut!((*slot).flags).write(FLAG_GC_FREE);
                        std::ptr::addr_of_mut!((*slot).slot_len).write(0);
                        std::ptr::addr_of_mut!((*slot).extra).write(NO_EXTRA);
                        std::ptr::addr_of_mut!((*slot).overflow).write(NO_OVERFLOW);
                        std::ptr::addr_of_mut!((*slot).inline_slots)
                            .write([Value::UNDEFINED; crate::heap::INLINE_SLOTS]);
                    }
                }
                let unused = safe_end - cur_u;
                self.heap.alloc_since_gc = self.heap.alloc_since_gc.saturating_sub(unused);
                if self.heap.max_heap_bytes != 0 {
                    self.heap
                        .release_bytes(unused.saturating_mul(std::mem::size_of::<JsObject>()));
                }
                self.heap.push_free_span(cur, safe_end as u32);
            }
        }
    }

    /// Refill the Immix bump-pointer nursery `[nursery_cur, nursery_end)` from `free_spans` (warm L2 lines)
    /// or a fresh zero-write tail span (up to 4096 objects), refresh JIT object pointers, and poll GC requests.
    /// Returns the number of objects in the newly acquired span (`end - start`).
    #[cold]
    #[inline(never)]
    pub extern "C" fn refill_nursery_span(&mut self) -> u32 {
        if self.heap.max_heap_bytes != 0 && self.heap.oom_triggered {
            self.poll_jit_gc_request();
            return 0;
        }
        if self.nursery_cur < self.nursery_end {
            self.flush_nursery_bump();
        }
        let (start, end, is_tail) = self.heap.pop_nursery_span(4096);
        let span_len = end.saturating_sub(start);
        self.nursery_cur = start;
        self.nursery_end = end;
        self.nursery_is_tail = is_tail as u8;
        self.objects_ptr = self.heap.objects.as_ptr();
        self.objects_len = self.heap.objects.len();
        self.heap.alloc_since_gc = self.heap.alloc_since_gc.saturating_add(span_len as usize);
        if self.heap.max_heap_bytes != 0 {
            self.heap
                .charge_bytes_cold((span_len as usize).saturating_mul(std::mem::size_of::<JsObject>()));
        }
        self.poll_jit_gc_request();
        span_len
    }

    /// Trigger an automatic mark-sweep GC cycle when allocations exceed `gc_threshold`
    /// and it is safe to collect (`jit_depth == 0` and `native_depth == 0`).
    #[inline(always)]
    pub fn maybe_collect_garbage(&mut self) {
        if self.heap.alloc_since_gc >= self.gc_threshold {
            self.maybe_collect_garbage_cold();
        }
    }

    /// Returns `true` iff it is safe to run mark-sweep GC right now (centralized invariant).
    #[inline(always)]
    pub fn can_collect_garbage(&self) -> bool {
        self.jit_depth == 0 && self.native_depth == 0
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn maybe_collect_garbage_cold(&mut self) {
        if self.can_collect_garbage() {
            let _ = self.collect_garbage_inner(false);
        }
    }

    /// Pre-check a large allocation (`extra_bytes`) against `heap.max_heap_bytes`.
    ///
    /// Fast path when `max_heap_bytes == 0` is a single predicted not-taken branch.
    /// When the requested allocation would exceed the sandbox budget, attempts one rescue GC
    /// if safe (`can_collect_garbage()`), and if still over budget triggers an uncatchable
    /// `TerminationReason::OutOfMemory` (`KODRA_E8003`) BEFORE Rust allocates any memory.
    #[inline(always)]
    pub(crate) fn ensure_heap_budget_or_oom(&mut self, extra_bytes: usize) -> Result<(), Value> {
        if self.heap.max_heap_bytes == 0 {
            return Ok(());
        }
        if !self.heap.would_exceed_memory_limit(extra_bytes) && !self.heap.oom_triggered {
            return Ok(());
        }
        self.ensure_heap_budget_or_oom_cold(extra_bytes)
    }

    #[cold]
    #[inline(never)]
    fn ensure_heap_budget_or_oom_cold(&mut self, extra_bytes: usize) -> Result<(), Value> {
        if self.can_collect_garbage() {
            // Always run a Full Major GC before declaring OOM so dead old-gen garbage
            // sitting below 50% of `max_heap_bytes` is reclaimed before a large allocation.
            let _ = self.collect_garbage_inner(true);
            if !self.heap.would_exceed_memory_limit(extra_bytes) && !self.heap.oom_triggered {
                return Ok(());
            }
        }
        self.heap.oom_triggered = true;
        let used_bytes = self.heap.allocated_bytes.saturating_add(extra_bytes);
        let limit_bytes = self.heap.max_heap_bytes;
        Err(self.trigger_termination(TerminationReason::OutOfMemory {
            used_bytes,
            limit_bytes,
        }))
    }

    /// Recompute exact live heap bytes across all arenas after a mark-sweep cycle when
    /// `heap.max_heap_bytes != 0`, clearing or confirming `oom_triggered` and adapting
    /// `gc_byte_budget` to the remaining headroom.
    #[cold]
    #[inline(never)]
    fn reconcile_sandbox_memory_after_gc(
        &mut self,
        ms: &GcScratch,
        live_objects: usize,
        live_strings: usize,
    ) {
        self.heap.recount_strong_collection_bytes();
        // Discard any pending lazy OnceCell growth notifications: full reconciliation below
        // recomputes exact live `approx_bytes()` across every surviving `CompiledRegexInner`.
        if crate::regexp::has_pending_lazy_regex_growth() {
            crate::regexp::drain_lazy_regex_growth(|_, _, _| {});
        }
        // Reuse the existing map allocation while rebuilding the deduplicated set of live
        // `CompiledRegexInner::compiled_id` entries for this GC cycle.
        let mut charged_regexp_inners = std::mem::take(&mut self.heap.charged_regexp_inners);
        charged_regexp_inners.clear();
        let heap = &self.heap;
        let mut live_bytes = 0usize;

        // 1. Live objects (64B each)
        live_bytes = live_bytes
            .saturating_add(live_objects.saturating_mul(std::mem::size_of::<JsObject>()));

        // 2. Live strings (24B header + heap capacity for non-inline strings + intern table)
        live_bytes = live_bytes
            .saturating_add(live_strings.saturating_mul(std::mem::size_of::<JsStr>()));
        let mut str_heap_bytes = 0usize;
        ms.marked_strings.for_each_set(|i| {
            str_heap_bytes = str_heap_bytes.saturating_add(heap.strings[i].heap_bytes());
        });
        live_bytes = live_bytes.saturating_add(str_heap_bytes);
        live_bytes = live_bytes.saturating_add(heap.str_intern.len().saturating_mul(32));

        // 3. Live arrays & overflow property vectors (backing Vec capacity * 8B + headers)
        let mut arr_bytes = 0usize;
        ms.marked_arrays.for_each_set(|i| {
            let cap_bytes = heap.arrays[i]
                .capacity()
                .saturating_mul(std::mem::size_of::<Value>());
            arr_bytes = arr_bytes
                .saturating_add(std::mem::size_of::<Vec<Value>>() + std::mem::size_of::<ArrayHeader>())
                .saturating_add(cap_bytes);
        });
        live_bytes = live_bytes.saturating_add(arr_bytes);

        let mut ov_bytes = 0usize;
        ms.marked_overflow.for_each_set(|i| {
            let cap_bytes = heap.overflow_slots[i]
                .capacity()
                .saturating_mul(std::mem::size_of::<Value>());
            ov_bytes = ov_bytes
                .saturating_add(std::mem::size_of::<Vec<Value>>() + std::mem::size_of::<ArrayHeader>())
                .saturating_add(cap_bytes);
        });
        live_bytes = live_bytes.saturating_add(ov_bytes);

        // 4. Live ArrayBuffers / SharedArrayBuffers
        let mut ab_bytes = 0usize;
        ms.marked_array_buffers.for_each_set(|i| {
            ab_bytes = ab_bytes
                .saturating_add(std::mem::size_of::<ArrayBufferData>())
                .saturating_add(heap.array_buffers[i].data.capacity());
        });
        live_bytes = live_bytes.saturating_add(ab_bytes);

        // 5. Live BigInts (slot + heap limbs when present)
        live_bytes = live_bytes.saturating_add(
            ms.marked_bigints
                .count_ones()
                .saturating_mul(std::mem::size_of::<crate::bigint::BigIntVal>()),
        );
        if heap.has_heap_bigints {
            let mut bi_heap = 0usize;
            ms.marked_bigints.for_each_set(|i| {
                bi_heap = bi_heap.saturating_add(heap.bigints[i].heap_bytes());
            });
            live_bytes = live_bytes.saturating_add(bi_heap);
        }

        // 6. Live Maps / Sets / WeakMaps / WeakSets / Accessors (struct headers + dynamic backing)
        live_bytes = live_bytes
            .saturating_add(
                ms.marked_maps
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<MapData>()),
            )
            .saturating_add(
                ms.marked_sets
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<SetData>()),
            )
            .saturating_add(
                ms.marked_weak_maps
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<WeakMapData>()),
            )
            .saturating_add(
                ms.marked_weak_sets
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<WeakSetData>()),
            );
        let coll_bytes = heap.live_collection_bytes();
        live_bytes = live_bytes.saturating_add(coll_bytes);

        // 7. Live closures, upvalues, native/bound functions
        let mut closure_bytes = 0usize;
        ms.marked_closures.for_each_set(|i| {
            closure_bytes = closure_bytes
                .saturating_add(std::mem::size_of::<ClosureData>() + std::mem::size_of::<ClosureHeader>())
                .saturating_add(heap.closures[i].upvalues.capacity().saturating_mul(4));
        });
        live_bytes = live_bytes
            .saturating_add(closure_bytes)
            .saturating_add(
                ms.marked_upvalues
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<UpvalueState>()),
            )
            .saturating_add(
                ms.marked_native_fns
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<NativeFnData>()),
            );
        let mut bound_bytes = 0usize;
        ms.marked_bound_fns.for_each_set(|i| {
            bound_bytes = bound_bytes
                .saturating_add(std::mem::size_of::<BoundFnData>())
                .saturating_add(
                    heap.bound_fns[i]
                        .bound_args
                        .capacity()
                        .saturating_mul(std::mem::size_of::<Value>()),
                );
        });
        live_bytes = live_bytes.saturating_add(bound_bytes);

        // 8. Live Dates, RegExps, Errors, Promises, Iterators, Generators
        live_bytes = live_bytes
            .saturating_add(
                ms.marked_dates
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<f64>()),
            )
            .saturating_add(
                ms.marked_iters
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<IterData>()),
            );
        let mut rx_bytes = 0usize;
        ms.marked_regexps.for_each_set(|i| {
            let rx = &heap.regexps[i];
            rx_bytes = rx_bytes
                .saturating_add(std::mem::size_of::<RegExpData>())
                .saturating_add(rx.pattern.len())
                .saturating_add(rx.flags.len());
            if let Some(Some(compiled)) = heap.regexp_compiled.get(i) {
                let cid = compiled.compiled_id;
                let bytes = compiled.approx_bytes();
                let prev = charged_regexp_inners.entry(cid).or_insert(0);
                if bytes > *prev {
                    rx_bytes = rx_bytes.saturating_add(bytes - *prev);
                    *prev = bytes;
                }
            }
        });
        live_bytes = live_bytes.saturating_add(rx_bytes);

        let mut err_bytes = 0usize;
        ms.marked_errors.for_each_set(|i| {
            let e = &heap.errors[i];
            err_bytes = err_bytes
                .saturating_add(std::mem::size_of::<ErrorData>())
                .saturating_add(e.name.len())
                .saturating_add(e.message.len())
                .saturating_add(
                    e.frames
                        .capacity()
                        .saturating_mul(std::mem::size_of::<RawStackFrame>()),
                );
        });
        live_bytes = live_bytes.saturating_add(err_bytes);

        let mut prom_bytes = 0usize;
        ms.marked_promises.for_each_set(|i| {
            prom_bytes = prom_bytes
                .saturating_add(std::mem::size_of::<PromiseData>())
                .saturating_add(
                    heap.promises[i]
                        .reactions
                        .capacity()
                        .saturating_mul(std::mem::size_of::<PromiseReaction>()),
                );
        });
        live_bytes = live_bytes.saturating_add(prom_bytes);

        let mut gen_bytes = 0usize;
        ms.marked_generators.for_each_set(|i| {
            let g = &heap.generators[i];
            gen_bytes = gen_bytes
                .saturating_add(std::mem::size_of::<GeneratorData>())
                .saturating_add(g.saved_regs.capacity().saturating_mul(8))
                .saturating_add(g.saved_args.capacity().saturating_mul(8))
                .saturating_add(g.saved_handlers.capacity().saturating_mul(12))
                .saturating_add(g.saved_upvalues.capacity().saturating_mul(16));
        });
        live_bytes = live_bytes.saturating_add(gen_bytes);

        // 9. TypedArrays, DataViews, Proxies, WeakRefs, ModuleNamespaces, Symbols
        live_bytes = live_bytes
            .saturating_add(
                ms.marked_typed_arrays
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<TypedArrayData>()),
            )
            .saturating_add(
                ms.marked_data_views
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<DataViewData>()),
            )
            .saturating_add(
                ms.marked_proxies
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<ProxyData>()),
            )
            .saturating_add(
                ms.marked_weak_refs
                    .count_ones()
                    .saturating_mul(std::mem::size_of::<WeakRefData>()),
            );
        let mut mod_bytes = 0usize;
        ms.marked_module_namespaces.for_each_set(|i| {
            mod_bytes = mod_bytes
                .saturating_add(std::mem::size_of::<ModuleNamespaceData>())
                .saturating_add(heap.module_namespaces[i].live_bindings.capacity().saturating_mul(12));
        });
        live_bytes = live_bytes.saturating_add(mod_bytes);

        let mut sym_bytes = heap
            .symbols
            .len()
            .saturating_mul(std::mem::size_of::<Option<Box<str>>>());
        for s in &heap.symbols {
            if let Some(desc) = s.as_deref() {
                sym_bytes = sym_bytes.saturating_add(desc.len());
            }
        }
        live_bytes = live_bytes.saturating_add(sym_bytes);

        // 10. ShapeTable & Interner growth above sandbox baseline (prevents uncharged O(N^2) shape OOM)
        let shape_raw = heap.shapes.total_bytes();
        let shape_total = heap.shapes.total_bytes_with_prop_indices();
        let shape_growth = shape_total.saturating_sub(heap.base_shape_bytes);
        let interner_total = self.interner.approx_bytes();
        let interner_growth = interner_total.saturating_sub(heap.base_interner_bytes);
        live_bytes = live_bytes
            .saturating_add(shape_growth)
            .saturating_add(interner_growth);

        // Apply exact reconciled live usage and adapt proactive GC watermark.
        let limit = self.heap.max_heap_bytes;
        self.heap.charged_regexp_inners = charged_regexp_inners;
        self.heap.regexp_accounting_gen = self.heap.regexp_accounting_gen.wrapping_add(1);
        self.heap.tracked_collection_bytes = coll_bytes;
        self.heap.tracked_shape_bytes = shape_raw;
        self.heap.tracked_interner_bytes = interner_total;
        self.heap.allocated_bytes = live_bytes;
        if live_bytes > self.heap.peak_allocated_bytes {
            self.heap.peak_allocated_bytes = live_bytes;
        }
        self.heap.bytes_since_gc = 0;

        if live_bytes > limit {
            self.heap.oom_triggered = true;
            self.sandbox.interrupt.trigger_oom();
            self.heap.gc_byte_budget = 16_384.min(limit.max(1));
        } else {
            self.heap.oom_triggered = false;
            let remaining = limit - live_bytes;
            let quarter = (limit / 4).max(4_096);
            self.heap.gc_byte_budget = (remaining / 2).min(quarter).max(1_024);
        }
    }

    /// Execute a mark-sweep collection over the arena heap.
    ///
    /// Automatic threshold-triggered cycles (`alloc_since_gc >= gc_threshold` with `max_heap_bytes == 0`)
    /// use non-moving sticky Minor GC (upgrading to Full Major GC every `MAJOR_GC_INTERVAL` cycles or
    /// on intern-table growth / checkpoint invalidation). Explicit manual calls (`alloc_since_gc < gc_threshold`)
    /// and sandboxed VMs (`max_heap_bytes != 0`) ALWAYS run a Full Major GC.
    ///
    /// Safety: Refuses to collect while `self.jit_depth > 0 || self.native_depth > 0` because
    /// Cranelift JIT code and active native Rust frames may hold unrooted NaN-boxed `Value`s.
    pub fn collect_garbage(&mut self) -> GcStats {
        let low_heap_pressure = self.heap.max_heap_bytes == 0
            || (!self.heap.oom_triggered
                && self.heap.allocated_bytes.saturating_mul(2) < self.heap.max_heap_bytes);
        let auto_triggered =
            self.heap.alloc_since_gc >= self.gc_threshold && low_heap_pressure;
        self.collect_garbage_inner(!auto_triggered)
    }

    fn collect_garbage_inner(&mut self, force_major: bool) -> GcStats {
        if !self.can_collect_garbage() {
            return GcStats::default();
        }
        let gc_started = std::time::Instant::now();

        // Flush any open Immix bump-pointer nursery tail BEFORE reading `objects.len()` or taking `gc_scratch`,
        // truncating unused virgin tail pages in O(1) or returning partial spans to `free_spans`.
        self.flush_nursery_bump();

        // Capture any unused pre-allocated JIT slab IDs WITHOUT pushing them onto `free_objects` yet,
        // preserving `free_objects[0..rem_free_len]` as a strictly descending prefix of the prior GC!
        let mut jit_ret_buf = [0u32; 256];
        let jit_ret_n = self.jit_free_buf_len as usize;
        if jit_ret_n > 0 {
            jit_ret_buf[..jit_ret_n].copy_from_slice(&self.jit_free_buf[..jit_ret_n]);
            self.jit_free_buf_len = 0;
        }

        let mut ms = std::mem::take(&mut self.heap.gc_scratch);
        let obj_n = self.heap.objects.len();
        let str_n = self.heap.strings.len();

        // Automatically invalidate sticky / monotonic snapshots whenever `total_gc_runs` changed
        // externally (e.g. `RequestCheckpoint::restore_request_checkpoint` or fresh `BaseRuntimeImage`)
        // or an arena shrank. Guarantees 100% soundness with zero edits to `vm.rs`!
        let sticky_valid = ms.sticky_active
            && self.heap.total_gc_runs == ms.sticky_expected_gc_runs
            && ms.prev_obj_len <= obj_n
            && ms.prev_str_len <= str_n
            && ms.old_marked_objects.len == ms.prev_obj_len
            && ms.old_marked_strings.len == ms.prev_str_len
            && ms.old_marked_arrays.len <= self.heap.arrays.len()
            && ms.old_marked_overflow.len <= self.heap.overflow_slots.len();
        if !sticky_valid {
            ms.invalidate_sticky();
        }

        let high_heap_pressure = self.heap.max_heap_bytes != 0
            && (self.heap.oom_triggered
                || self.heap.allocated_bytes.saturating_mul(2) >= self.heap.max_heap_bytes);
        let effective_major_interval = if self.heap.max_heap_bytes == 0
            && ms.churn_streak >= 4
            && ms.prev_live_objects >= 4_000
        {
            if ms.churn_streak >= 8 { 24 } else { 16 }
        } else {
            MAJOR_GC_INTERVAL
        };
        let is_major = force_major
            || !sticky_valid
            || high_heap_pressure
            || ms.minor_gc_streak >= effective_major_interval
            || ms.prev_live_objects
                > ms.last_major_live_objects
                    .saturating_mul(8)
                    .saturating_add(131_072)
            || self.heap.str_intern.len() > ms.last_major_intern_len.saturating_add(8_192);
        let can_fast_accessors = !is_major
            && sticky_valid
            && self.heap.accessors.len() == self.heap.accessors_tracked_len
            && !ms.recent_accessors_overflow;

        ms.prepare(&self.heap);
        if !is_major {
            ms.seed_minor_marks_from_old();
        }

        // Identify hidden `oid`-keyed internal store `Map`s (`\x01store:{pmeta,prim,iter,raw_json,key_order,prom_handled}`)
        // and pre-mark their `MapData` slots BEFORE Step 1 so `global_slots` marks the `Map` object itself
        // without blindly retaining values whose `owner_oid` is dead!
        let mut weak_leaf_mids = [0u32; WEAK_INTERNAL_LEAF_STORES.len()];
        let mut weak_leaf_count = 0usize;
        for &store_name in &WEAK_INTERNAL_LEAF_STORES {
            if let Some(atom) = self.interner.lookup(store_name) {
                if let Some(oid) = self.get_global(atom).and_then(Value::as_obj_id) {
                    if (oid as usize) < obj_n {
                        let obj = self.heap.objects[oid as usize];
                        if obj.kind == ObjKind::Map && obj.extra != NO_EXTRA {
                            let mid = obj.extra;
                            ms.marked_maps.set(mid as usize);
                            weak_leaf_mids[weak_leaf_count] = mid;
                            weak_leaf_count += 1;
                        }
                    }
                }
            }
        }
        let mut weak_flag_mid: Option<u32> = None;
        if let Some(atom) = self.interner.lookup(WEAK_INTERNAL_FLAG_STORE) {
            if let Some(oid) = self.get_global(atom).and_then(Value::as_obj_id) {
                if (oid as usize) < obj_n {
                    let obj = self.heap.objects[oid as usize];
                    if obj.kind == ObjKind::Map && obj.extra != NO_EXTRA {
                        let mid = obj.extra;
                        ms.marked_maps.set(mid as usize);
                        weak_flag_mid = Some(mid);
                    }
                }
            }
        }

        // --- 1. Root marking ---

        // String 0 is always the pinned empty string `""` (referenced directly as str_id 0).
        ms.marked_strings.set(0);
        // Array 0 is the permanently reserved immutable Copy-on-Write shared empty array header.
        debug_assert!(
            self.heap.arrays[crate::heap::EMPTY_ARRAY_HEADER_ID as usize].is_empty(),
            "shared EMPTY_ARRAY_HEADER_ID=0 was mutated!"
        );
        ms.marked_arrays
            .set(crate::heap::EMPTY_ARRAY_HEADER_ID as usize);
        // Permanently pinned single-byte ASCII table (0x00..=0x7F).
        for &sid in &self.heap.ascii_char_sids {
            ms.marked_strings.set(sid as usize);
        }
        // Pinned `0n` and `1n` BigInt singletons are always live.
        ms.marked_bigints.set(self.heap.bigint_zero_id as usize);
        ms.marked_bigints.set(self.heap.bigint_one_id as usize);

        // Preserve `shape_keys_cache` & `shape_own_keys_cache` across GC by marking their cached
        // string IDs (evicting only under OOM pressure or when exceeding the 4096-entry cap).
        let under_oom_pressure_phase1 = self.heap.max_heap_bytes != 0 && self.heap.oom_triggered;
        if under_oom_pressure_phase1 || self.heap.shape_keys_cache.len() > 4096 {
            self.heap.shape_keys_cache.clear();
        } else if !self.heap.shape_keys_cache.is_empty() {
            for sids in self.heap.shape_keys_cache.values() {
                for &sid in sids {
                    ms.marked_strings.set(sid as usize);
                }
            }
        }
        if under_oom_pressure_phase1 || self.heap.shape_own_keys_cache.len() > 4096 {
            self.heap.shape_own_keys_cache.clear();
        } else if !self.heap.shape_own_keys_cache.is_empty() {
            for (_, sids) in self.heap.shape_own_keys_cache.values() {
                for &sid in sids {
                    ms.marked_strings.set(sid as usize);
                }
            }
        }
        if under_oom_pressure_phase1 || self.heap.shape_enum_keys_cache.len() > 4096 {
            self.heap.shape_enum_keys_cache.clear();
        } else if !self.heap.shape_enum_keys_cache.is_empty() {
            for entry in self.heap.shape_enum_keys_cache.values() {
                for &sid in &entry.sids {
                    ms.marked_strings.set(sid as usize);
                }
            }
        }

        // Built-in prototypes & global object
        for proto in [
            self.heap.object_proto,
            self.heap.array_proto,
            self.heap.function_proto,
            self.heap.string_proto,
            self.heap.number_proto,
            self.heap.map_proto,
            self.heap.set_proto,
            self.heap.date_proto,
            self.heap.regexp_proto,
            self.heap.error_proto,
            self.heap.type_error_proto,
            self.heap.reference_error_proto,
            self.heap.range_error_proto,
            self.heap.syntax_error_proto,
            self.heap.uri_error_proto,
            self.heap.eval_error_proto,
            self.heap.promise_proto,
            self.heap.iterator_proto,
            self.heap.async_iterator_proto,
            self.heap.generator_proto,
            self.heap.generator_fn_proto,
            self.heap.async_fn_proto,
            self.heap.async_generator_proto,
            self.heap.async_generator_fn_proto,
            self.heap.boolean_proto,
            self.heap.symbol_proto,
            self.heap.bigint_proto,
            self.heap.array_buffer_proto,
            self.heap.shared_array_buffer_proto,
            self.heap.typed_array_proto,
            self.heap.data_view_proto,
            self.heap.weak_map_proto,
            self.heap.weak_set_proto,
            self.heap.weak_ref_proto,
            self.heap.finalization_registry_proto,
            self.heap.suppressed_error_proto,
            self.heap.disposable_stack_proto,
            self.heap.async_disposable_stack_proto,
            self.global_obj,
            self.arguments_iter_fn,
        ] {
            if proto != INVALID_OBJ {
                ms.mark_obj(proto);
            }
        }
        for proto in self.heap.typed_array_protos {
            if proto != INVALID_OBJ {
                ms.mark_obj(proto);
            }
        }
        // Module graph roots (cached namespaces, import.meta objects, module envs)
        ms.mod_roots_tmp.clear();
        ms.mod_roots_tmp.extend(self.module_state.gc_root_objects());
        for i in 0..ms.mod_roots_tmp.len() {
            let oid = ms.mod_roots_tmp[i];
            if oid != INVALID_OBJ {
                ms.mark_obj(oid);
            }
        }

        // Global variable slots (register-hoisted slice loop)
        ms.mark_values_slice(&self.global_slots);

        // Live interpreter register stack
        let top = self.reg_top.min(self.regs.len());
        ms.mark_values_slice(&self.regs[..top]);

        // Active call frames (`closure_obj`, `this_val`)
        for frame in &self.active_frames {
            if frame.closure_obj != INVALID_OBJ {
                ms.mark_obj(frame.closure_obj);
            }
            ms.mark_value(frame.this_val);
        }

        // Temporary VM-owned roots (e.g. script return value across microtask drain, spread args)
        for &v in &self.temp_roots {
            ms.mark_value(v);
        }
        // Embedder-owned roots (e.g. host pending promises / module namespaces across async turns)
        for &v in &self.host_roots {
            ms.mark_value(v);
        }
        // Values embedded in compiled JIT traces
        for &v in &self.jit_trace_roots {
            ms.mark_value(v);
        }
        if self.async_resume_fn_oid != INVALID_OBJ {
            ms.mark_obj(self.async_resume_fn_oid);
        }
        if self.async_dummy_prom_oid != INVALID_OBJ {
            ms.mark_obj(self.async_dummy_prom_oid);
        }
        for &pid in &self.unhandled_rejected_pids {
            ms.mark_promise(pid);
        }
        ms.mark_value(self.current_new_target);
        ms.mark_value(self.pending_super_new_target);
        for &oid in &self.with_stack {
            if oid != INVALID_OBJ {
                ms.mark_obj(oid);
            }
        }
        for &toid in self.heap.template_cache.values() {
            if toid != INVALID_OBJ {
                ms.mark_obj(toid);
            }
        }

        // Open upvalues on the active register stack
        for &(stack_idx, uv_id) in &self.open_upvalues {
            ms.mark_upvalue(&self.heap, uv_id);
            if stack_idx < self.regs.len() {
                ms.mark_value(self.regs[stack_idx]);
            }
        }

        // Pending exception / finally stack
        for pf in &self.pending_finally_stack {
            if let Some(v) = pf.err {
                ms.mark_value(v);
            }
            if let Some(v) = pf.ret {
                ms.mark_value(v);
            }
        }
        if self.pending_exception_bits != 0 {
            ms.mark_value(Value::from_bits(self.pending_exception_bits));
        }
        // Spilled JIT GC-safepoint registers, flushed captured-local upvalues, and unwound
        // multi-frame GC-safepoint stack (all rooted across mark-sweep at `jit_depth == 0`).
        for &v in &self.gc_bailout_regs {
            ms.mark_value(v);
        }
        for &(_, uv_id) in &self.jit_flushed_upvalues {
            ms.mark_upvalue(&self.heap, uv_id);
        }
        for pf in &self.jit_flushed_finally {
            if let Some(v) = pf.err {
                ms.mark_value(v);
            }
            if let Some(v) = pf.ret {
                ms.mark_value(v);
            }
        }
        for frame in &self.gc_unwind_stack {
            if frame.closure_obj != INVALID_OBJ {
                ms.mark_obj(frame.closure_obj);
            }
            ms.mark_value(frame.this_val);
            for &v in &frame.regs {
                ms.mark_value(v);
            }
            for &(_, uv_id) in &frame.open_upvalues {
                ms.mark_upvalue(&self.heap, uv_id);
            }
            for pf in &frame.pending_finally {
                if let Some(v) = pf.err {
                    ms.mark_value(v);
                }
                if let Some(v) = pf.ret {
                    ms.mark_value(v);
                }
            }
            if let Some(aoid) = frame.cached_arguments {
                ms.mark_obj(aoid);
            }
            for &v in &frame.saved_args {
                ms.mark_value(v);
            }
        }

        // Initial built-in `[Symbol.iterator]` & generator `.next` snapshots used for fast-path override checks
        for v in [
            self.orig_array_iter,
            self.orig_string_iter,
            self.orig_map_iter,
            self.orig_set_iter,
            self.orig_iter_proto_iter,
            self.orig_gen_next,
            self.orig_iter_next,
            self.orig_arr_iter_next,
        ]
        .into_iter()
        .flatten()
        {
            ms.mark_value(v);
        }
        // v0.6.1 / v0.7 pinned `typeof` & `Object.prototype.toString` string singletons
        for &bits in &self.typeof_str_bits {
            if bits != 0 {
                ms.mark_value(Value::from_bits(bits));
            }
        }
        for &bits in &self.to_string_tag_bits {
            if bits != 0 {
                ms.mark_value(Value::from_bits(bits));
            }
        }
        for oid in [
            self.orig_array_push_oid,
            self.orig_array_is_array_oid,
            self.orig_regexp_test_oid,
            self.orig_fn_has_instance_oid,
            self.arr_iter_proto,
            self.orig_regexp_exec_oid,
            self.orig_str_slice_oid,
            self.orig_str_char_code_at_oid,
            self.orig_str_index_of_oid,
            self.orig_str_starts_with_oid,
            self.orig_array_pop_oid,
            self.orig_object_keys_oid,
            self.orig_object_entries_oid,
            self.orig_reflect_own_keys_oid,
            self.orig_map_get_oid,
            self.orig_map_has_oid,
            self.orig_map_set_oid,
            self.orig_set_has_oid,
            self.orig_set_add_oid,
            self.orig_dv_get_uint32_oid,
            self.orig_dv_set_uint32_oid,
            self.orig_dv_get_uint16_oid,
            self.orig_dv_set_uint16_oid,
            self.orig_dv_get_int32_oid,
            self.orig_dv_set_int32_oid,
            self.orig_dv_get_float64_oid,
            self.orig_dv_set_float64_oid,
            self.orig_fn_call_oid,
            self.orig_str_substr_oid,
            self.error_ctor_oid,
            self.callsite_proto,
        ] {
            if oid != INVALID_OBJ {
                ms.mark_obj(oid);
            }
        }
        // `jit_call_at` recognizes these natives by OID alone, so the OID must stay theirs even
        // after a script removed the function from its holder.
        for (oid, &tag) in self.fast_native_tags.iter().enumerate() {
            if tag != 0 {
                ms.mark_obj(oid as u32);
            }
        }
        for v in [
            self.orig_regexp_exec_val,
            self.orig_regexp_test_val,
            self.orig_regexp_li_getter,
            self.orig_regexp_li_setter,
        ] {
            if v != Value::EMPTY {
                ms.mark_value(v);
            }
        }

        // Queued FinalizationRegistry cleanup jobs (callback + heldValue)
        for &(cb, held) in &self.heap.pending_finalizers {
            ms.mark_value(cb);
            ms.mark_value(held);
        }

        // Queued microtasks and currently executing microtask target promises
        for task in &self.microtasks {
            ms.mark_value(task.callback);
            ms.mark_value(task.arg);
            ms.mark_promise(task.target_promise);
        }
        for &pid in &self.active_microtask_promises {
            ms.mark_promise(pid);
        }

        // Unique prototype objects pinned by ShapeTable entries (~35 unique protos vs 1,200+ shapes!).
        // Every non-INVALID_OBJ `PropIc.proto_obj` / `PicEntry.proto_obj` in `self.program.chunks` is
        // exclusively resolved via `Shape.proto` (append-only in `ShapeTable::root_by_proto`), so
        // `root_protos()` already covers 100% of IC-pinned prototypes without scanning thousands of chunks!
        for proto in self.heap.shapes.root_protos() {
            if proto != INVALID_OBJ {
                ms.mark_obj(proto);
            }
        }

        #[cfg(debug_assertions)]
        {
            for ch in &self.program.chunks {
                for ic in &ch.prop_ics {
                    if ic.proto_obj != INVALID_OBJ {
                        debug_assert!(
                            ms.marked_objects.get(ic.proto_obj as usize),
                            "PropIc.proto_obj {} missing from ShapeTable::root_protos()",
                            ic.proto_obj
                        );
                    }
                    for entry in &ic.entries {
                        if entry.proto_obj != INVALID_OBJ {
                            debug_assert!(
                                ms.marked_objects.get(entry.proto_obj as usize),
                                "PicEntry.proto_obj {} missing from ShapeTable::root_protos()",
                                entry.proto_obj
                            );
                        }
                    }
                }
            }
        }

        // Web Platform APIs & Streams/Fetch prototype/internal object roots
        crate::web_apis::trace_web_apis_roots(&self.web_apis_state, &mut |oid| ms.mark_obj(oid));
        crate::web_apis::trace_web_apis_values(&self.web_apis_state, &mut |v| ms.mark_value(v));
        crate::web_streams::trace_web_streams_roots(&self.web_streams_state, &mut |oid| {
            ms.mark_obj(oid)
        });
        crate::web_streams::trace_web_streams_values(&self.web_streams_state, &mut |v| {
            ms.mark_value(v)
        });

        // --- 1b. Generational Minor GC remembered set (HBT-64 dirty words + L1 8 KiB dirty_cards_buf + dirty containers) ---
        if !is_major {
            let cards_complete = !self.jit_ran_since_gc || ms.jit_write_barriers_active;
            ms.trace_minor_remembered_set(
                &self.heap,
                cards_complete,
                self.jit_ran_since_gc,
                &self.dirty_cards_buf,
                &weak_leaf_mids[..weak_leaf_count],
                weak_flag_mid,
            );
        }

        // --- 2. Iterative worklist mark phase + WeakMap / Ephemeron Store / FinalizationRegistry / DisposableStack / Accessor fixpoint ---
        ms.drain_worklists(&self.heap);
        ms.pending_accessors_tmp.clear();
        let mut first_fixpt_pass = true;
        if !ms.live_weak_maps.is_empty()
            || !self.heap.finalization_registry_by_oid.is_empty()
            || !self.heap.disposable_stack_by_oid.is_empty()
            || !self.heap.arguments_map.is_empty()
            || !self.heap.private_elements.is_empty()
            || !self.heap.accessors.is_empty()
        {
            loop {
                let mut progressed = false;
                let mut idx = 0usize;
                while idx < ms.live_weak_maps.len() {
                    let wmid = ms.live_weak_maps[idx] as usize;
                    idx += 1;
                    let wm = &self.heap.weak_maps[wmid];
                    if wm.entries.is_empty() {
                        let kbits = wm.inline_key;
                        if kbits != 0 {
                            let val = wm.inline_val;
                            let k = Value::from_bits(kbits);
                            let key_live = if let Some(koid) = k.as_obj_id() {
                                ms.marked_objects.get(koid as usize)
                            } else {
                                k.is_sym()
                            };
                            if key_live {
                                let before_o = ms.obj_worklist.len();
                                let before_p = ms.promise_worklist.len();
                                ms.mark_value(val);
                                if ms.obj_worklist.len() > before_o
                                    || ms.promise_worklist.len() > before_p
                                {
                                    progressed = true;
                                }
                            }
                        }
                        continue;
                    }
                    for (&kbits, &val) in &wm.entries {
                        let k = Value::from_bits(kbits);
                        let key_live = if let Some(koid) = k.as_obj_id() {
                            ms.marked_objects.get(koid as usize)
                        } else {
                            k.is_sym()
                        };
                        if key_live {
                            let before_o = ms.obj_worklist.len();
                            let before_p = ms.promise_worklist.len();
                            ms.mark_value(val);
                            if ms.obj_worklist.len() > before_o
                                || ms.promise_worklist.len() > before_p
                            {
                                progressed = true;
                            }
                        }
                    }
                }
                // Live objects strongly root their out-of-band ES2022 private elements
                if !self.heap.private_elements.is_empty() {
                    let before_o = ms.obj_worklist.len();
                    let before_p = ms.promise_worklist.len();
                    for (&(oid, _, _), entry) in &self.heap.private_elements {
                        if ms.marked_objects.get(oid as usize) {
                            match *entry {
                                crate::heap::PrivateEntry::Field(v)
                                | crate::heap::PrivateEntry::Method(v) => ms.mark_value(v),
                                crate::heap::PrivateEntry::Accessor { getter, setter } => {
                                    if let Some(g) = getter {
                                        ms.mark_value(g);
                                    }
                                    if let Some(s) = setter {
                                        ms.mark_value(s);
                                    }
                                }
                            }
                        }
                    }
                    if ms.obj_worklist.len() > before_o || ms.promise_worklist.len() > before_p {
                        progressed = true;
                    }
                }
                // Live FinalizationRegistry strongly roots its callback and heldValues (NOT targets or tokens!)
                for (&reg_oid, &fr_idx) in &self.heap.finalization_registry_by_oid {
                    if ms.marked_objects.get(reg_oid as usize) {
                        let before_o = ms.obj_worklist.len();
                        let before_p = ms.promise_worklist.len();
                        let fr = &self.heap.finalization_registries[fr_idx];
                        ms.mark_value(fr.callback);
                        for entry in &fr.entries {
                            ms.mark_value(entry.held_value);
                        }
                        if ms.obj_worklist.len() > before_o || ms.promise_worklist.len() > before_p {
                            progressed = true;
                        }
                    }
                }
                // Live DisposableStack / AsyncDisposableStack strongly roots its resource entries
                for (&ds_oid, &ds_idx) in &self.heap.disposable_stack_by_oid {
                    if ms.marked_objects.get(ds_oid as usize) {
                        let before_o = ms.obj_worklist.len();
                        let before_p = ms.promise_worklist.len();
                        for entry in &self.heap.disposable_stacks[ds_idx].entries {
                            ms.mark_value(entry.value);
                            ms.mark_value(entry.method);
                        }
                        if ms.obj_worklist.len() > before_o || ms.promise_worklist.len() > before_p {
                            progressed = true;
                        }
                    }
                }
                // Live mapped sloppy `arguments` objects root their parameter upvalues
                if !self.heap.arguments_map.is_empty() {
                    for (&arg_oid, uvs) in &self.heap.arguments_map {
                        if ms.marked_objects.get(arg_oid as usize) {
                            let before_o = ms.obj_worklist.len();
                            let before_p = ms.promise_worklist.len();
                            for &uv_opt in uvs {
                                if let Some(uv_id) = uv_opt {
                                    ms.mark_upvalue(&self.heap, uv_id);
                                }
                            }
                            if ms.obj_worklist.len() > before_o
                                || ms.promise_worklist.len() > before_p
                            {
                                progressed = true;
                            }
                        }
                    }
                }
                // Live objects strongly root their own getter/setter accessor closures (dead owners
                // are NEVER rooted by `heap.accessors`, preventing leaks on objects with defineProperty
                // getters like `ZodError.message`).
                // On pass 1, collect unmarked entries into `pending_accessors_tmp`; subsequent passes
                // scan ONLY the tiny unmarked tail instead of re-scanning all 4,000+ HashMap buckets!
                if !self.heap.accessors.is_empty() {
                    let before_o = ms.obj_worklist.len();
                    let before_p = ms.promise_worklist.len();
                    if first_fixpt_pass {
                        if can_fast_accessors {
                            let ra_len = ms.recent_accessors.len();
                            for ri in 0..ra_len {
                                let (oid, atom) = ms.recent_accessors[ri];
                                if let Some(acc) = self.heap.accessors.get(&(oid, atom)) {
                                    if ms.marked_objects.get(oid as usize) {
                                        if let Some(g) = acc.getter {
                                            ms.mark_value(g);
                                        }
                                        if let Some(s) = acc.setter {
                                            ms.mark_value(s);
                                        }
                                    } else {
                                        ms.pending_accessors_tmp.push((
                                            oid,
                                            acc.getter.unwrap_or(Value::EMPTY),
                                            acc.setter.unwrap_or(Value::EMPTY),
                                        ));
                                    }
                                }
                            }
                        } else {
                            for (&(oid, _), acc) in &self.heap.accessors {
                                if ms.marked_objects.get(oid as usize) {
                                    if let Some(g) = acc.getter {
                                        ms.mark_value(g);
                                    }
                                    if let Some(s) = acc.setter {
                                        ms.mark_value(s);
                                    }
                                } else {
                                    ms.pending_accessors_tmp.push((
                                        oid,
                                        acc.getter.unwrap_or(Value::EMPTY),
                                        acc.setter.unwrap_or(Value::EMPTY),
                                    ));
                                }
                            }
                        }
                    } else if !ms.pending_accessors_tmp.is_empty() {
                        let mut pi = 0usize;
                        while pi < ms.pending_accessors_tmp.len() {
                            let (oid, g, s) = ms.pending_accessors_tmp[pi];
                            if ms.marked_objects.get(oid as usize) {
                                if g != Value::EMPTY {
                                    ms.mark_value(g);
                                }
                                if s != Value::EMPTY {
                                    ms.mark_value(s);
                                }
                                ms.pending_accessors_tmp.swap_remove(pi);
                            } else {
                                pi += 1;
                            }
                        }
                    }
                    if ms.obj_worklist.len() > before_o || ms.promise_worklist.len() > before_p {
                        progressed = true;
                    }
                }
                first_fixpt_pass = false;
                if !progressed {
                    break;
                }
                ms.drain_worklists(&self.heap);
            }
        }

        // Single post-fixpoint pass over leaf internal stores (`pmeta`, `prim`, `raw_json`, `key_order`):
        // marks live owners' internal metadata objects/arrays/primitives ONCE without triggering a
        // redundant second pass over `WeakMap`s and `accessors`!
        if weak_leaf_count > 0 {
            for widx in 0..weak_leaf_count {
                let mid = weak_leaf_mids[widx] as usize;
                let entries = &self.heap.maps[mid].entries;
                if entries.is_empty() {
                    continue;
                }
                for &(k, val) in entries {
                    if k != Value::EMPTY {
                        if let Some(oid_i) = k.as_int() {
                            if ms.marked_objects.get((oid_i as u32) as usize) {
                                ms.mark_value(val);
                            }
                        }
                    }
                }
            }
            if !ms.obj_worklist.is_empty() || !ms.promise_worklist.is_empty() {
                ms.drain_worklists(&self.heap);
            }
        }

        // 2b. Depth-1 zero-copy `0xFE` string slice owner pinning: ONE pass over `ms.marked_strings`
        // marks the backing `0xFF`/`0xFD` `owner_sid` for every live slice BEFORE arena promotion,
        // sweeping, and sandbox memory reconciliation. Zero cost when no slices exist.
        ms.arena_slice_fixups.clear();
        let has_arena_allocs = ms.str_arena.alloc_count > 0;
        if self.heap.has_str_slices {
            let words = str_n.div_ceil(64);
            let mut any_live_slice = false;
            for w in 0..words {
                let mut word = unsafe { *ms.marked_strings.words.get_unchecked(w) };
                if (w + 1) * 64 > str_n {
                    let rem = str_n - w * 64;
                    word &= (1u64 << rem) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let idx = (w << 6) | bit;
                    let sl = unsafe { self.heap.strings.get_unchecked(idx) };
                    if let Some(owner_sid) = sl.slice_owner_sid() {
                        any_live_slice = true;
                        let oidx = owner_sid as usize;
                        ms.marked_strings.set(oidx);
                        if has_arena_allocs {
                            let owner_js = unsafe { self.heap.strings.get_unchecked(oidx) };
                            if owner_js.is_arena() {
                                let byte_off = (sl.as_bytes().as_ptr() as usize)
                                    - (owner_js.as_bytes().as_ptr() as usize);
                                ms.arena_slice_fixups.push((idx, oidx, byte_off));
                            }
                        }
                    }
                    word &= word - 1;
                }
            }
            self.heap.has_str_slices = any_live_slice;
        }

        // 2c. Promote surviving `0xFD` `StringBumpArena` strings in-place to owned `0xFF` `JsStr`s
        // (and re-point any live `0xFE` slices borrowing from them) so all arena chunks reset in O(1)
        // after Step 3b with ZERO per-string `libc::free()`!
        if has_arena_allocs && ms.str_arena.min_sid < str_n {
            let lo = ms.str_arena.min_sid;
            let hi = ms.str_arena.max_sid.min(str_n - 1);
            let w_lo = lo >> 6;
            let w_hi = hi >> 6;
            for w in w_lo..=w_hi {
                let mut word = unsafe { *ms.marked_strings.words.get_unchecked(w) };
                if (w + 1) * 64 > str_n {
                    word &= (1u64 << (str_n - w * 64)) - 1;
                }
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    let idx = (w << 6) | bit;
                    let slot = unsafe { self.heap.strings.get_unchecked_mut(idx) };
                    if slot.is_arena() {
                        slot.promote_arena_to_heap();
                    }
                    word &= word - 1;
                }
            }
            for &(slice_sid, owner_sid, byte_off) in &ms.arena_slice_fixups {
                let new_base = unsafe { self.heap.strings.get_unchecked(owner_sid) }
                    .as_bytes()
                    .as_ptr();
                unsafe {
                    self.heap
                        .strings
                        .get_unchecked_mut(slice_sid)
                        .set_slice_ptr(new_base.add(byte_off));
                }
            }
            ms.arena_slice_fixups.clear();
        }

        // Prune & compact dead `owner_oid` entries from hidden internal store maps using
        // prefix-preserving tail compaction (ZERO `m.index` re-hashing for live prefix entries!).
        {
            let mut prune_mids = [0u32; WEAK_INTERNAL_LEAF_STORES.len() + 1];
            let mut prune_n = weak_leaf_count;
            prune_mids[..weak_leaf_count].copy_from_slice(&weak_leaf_mids[..weak_leaf_count]);
            if let Some(fmid) = weak_flag_mid {
                prune_mids[prune_n] = fmid;
                prune_n += 1;
            }
            for &mid in &prune_mids[..prune_n] {
                let m = &mut self.heap.maps[mid as usize];
                let len = m.entries.len();
                if len == 0 {
                    continue;
                }
                let mut first_dead = len;
                for (i, &(k, _)) in m.entries.iter().enumerate() {
                    let alive = k != Value::EMPTY
                        && k.as_int()
                            .is_some_and(|oid_i| ms.marked_objects.get((oid_i as u32) as usize));
                    if !alive {
                        first_dead = i;
                        break;
                    }
                }
                if first_dead < len {
                    let has_index = !m.index.is_empty();
                    let mut write_idx = first_dead;
                    if first_dead * 2 >= len {
                        // Prefix-preserving tail compaction: `0..first_dead` indices don't move,
                        // so `m.index` stays 100% valid for the entire live prefix!
                        for read_idx in first_dead..len {
                            let (k, v) = m.entries[read_idx];
                            if k == Value::EMPTY {
                                continue;
                            }
                            if let Some(oid_i) = k.as_int() {
                                let kh = if oid_i == 0 { 0u64 } else { k.bits() };
                                if ms.marked_objects.get((oid_i as u32) as usize) {
                                    m.entries[write_idx] = (k, v);
                                    if has_index {
                                        m.index.insert(kh, write_idx);
                                    }
                                    write_idx += 1;
                                } else if has_index {
                                    m.index.remove(&kh);
                                }
                            }
                        }
                        m.entries.truncate(write_idx);
                    } else {
                        for read_idx in first_dead..len {
                            let (k, v) = m.entries[read_idx];
                            if k != Value::EMPTY
                                && k.as_int().is_some_and(|oid_i| {
                                    ms.marked_objects.get((oid_i as u32) as usize)
                                })
                            {
                                m.entries[write_idx] = (k, v);
                                write_idx += 1;
                            }
                        }
                        m.entries.truncate(write_idx);
                        if has_index {
                            m.index.clear();
                            for (new_idx, &(k, _)) in m.entries.iter().enumerate() {
                                let oid_i = k.as_int_unchecked();
                                let kh = if oid_i == 0 { 0u64 } else { k.bits() };
                                m.index.insert(kh, new_idx);
                            }
                        }
                    }
                    m.live_count = m.entries.len();
                    if m.entries.capacity() > 512
                        && m.entries.len().saturating_mul(4) < m.entries.capacity()
                    {
                        m.entries.shrink_to(256);
                        if has_index {
                            m.index.shrink_to(256);
                        }
                    }
                }
            }
        }

        // Prune dead accessor entries ONLY if `pending_accessors_tmp` proved at least one dead owner
        // (or external code mutated `heap.accessors` directly without updating `accessors_tracked_len`).
        if !self.heap.accessors.is_empty()
            && (!ms.pending_accessors_tmp.is_empty()
                || self.heap.accessors.len() != self.heap.accessors_tracked_len)
        {
            if can_fast_accessors {
                for &(oid, atom) in &ms.recent_accessors {
                    if !ms.marked_objects.get(oid as usize) {
                        self.heap.accessors.remove(&(oid, atom));
                    }
                }
                self.heap.accessors_tracked_len = self.heap.accessors.len();
                if self.heap.accessors.is_empty() {
                    self.heap.accessor_atoms_bloom = 0;
                    ms.accessor_atoms_bloom_ext = [0u64; 32];
                    self.heap.accessors_gen = self.heap.accessors_gen.wrapping_add(1);
                    ms.accessor_bloom_ext_gen = self.heap.accessors_gen;
                }
            } else {
                let before = self.heap.accessors.len();
                self.heap
                    .accessors
                    .retain(|&(oid, _), _| ms.marked_objects.get(oid as usize));
                if self.heap.accessors.len() != before
                    || self.heap.accessors.len() != self.heap.accessors_tracked_len
                    || ms.accessor_bloom_ext_gen != self.heap.accessors_gen
                {
                    let mut bloom = 0u64;
                    let mut ext = [0u64; 32];
                    for &(_, atom) in self.heap.accessors.keys() {
                        bloom |= 1u64 << (atom.0 & 63);
                        let (w1, m1, w2, m2) = Heap::accessor_bloom_ext_bits(atom);
                        ext[w1] |= m1;
                        ext[w2] |= m2;
                    }
                    self.heap.accessor_atoms_bloom = bloom;
                    ms.accessor_atoms_bloom_ext = ext;
                    self.heap.accessors_tracked_len = self.heap.accessors.len();
                    self.heap.accessors_gen = self.heap.accessors_gen.wrapping_add(1);
                    ms.accessor_bloom_ext_gen = self.heap.accessors_gen;
                }
                if self.heap.accessors.capacity() > 512
                    && self.heap.accessors.len().saturating_mul(4) < self.heap.accessors.capacity()
                {
                    self.heap.accessors.shrink_to(256);
                }
            }
        }

        // Prune dead keys from live WeakMap/WeakSet and clear dead WeakRef targets (L1 BitSet lookup!)
        for &wmid in &ms.live_weak_maps {
            let wm = &mut self.heap.weak_maps[wmid as usize];
            if wm.inline_key != 0 {
                let k = Value::from_bits(wm.inline_key);
                let live = if let Some(koid) = k.as_obj_id() {
                    ms.marked_objects.get(koid as usize)
                } else {
                    k.is_sym()
                };
                if !live {
                    wm.inline_key = 0;
                    wm.inline_val = Value::UNDEFINED;
                }
            }
            if !wm.entries.is_empty() {
                wm.entries.retain(|&kbits, _| {
                    let k = Value::from_bits(kbits);
                    if let Some(koid) = k.as_obj_id() {
                        ms.marked_objects.get(koid as usize)
                    } else {
                        k.is_sym()
                    }
                });
            }
        }
        for i in 0..self.heap.weak_sets.len() {
            if ms.marked_weak_sets.get(i) {
                self.heap.weak_sets[i].items.retain(|&kbits| {
                    let k = Value::from_bits(kbits);
                    if let Some(koid) = k.as_obj_id() {
                        ms.marked_objects.get(koid as usize)
                    } else {
                        k.is_sym()
                    }
                });
            }
        }
        for i in 0..self.heap.weak_refs.len() {
            if ms.marked_weak_refs.get(i) {
                if let Some(tbits) = self.heap.weak_refs[i].target {
                    let t = Value::from_bits(tbits);
                    if let Some(toid) = t.as_obj_id() {
                        if !ms.marked_objects.get(toid as usize) {
                            self.heap.weak_refs[i].target = None;
                        }
                    }
                }
            }
        }
        // Sweep FinalizationRegistry targets/tokens & enqueue cleanup jobs for collected targets
        if !self.heap.finalization_registry_by_oid.is_empty() {
            let mut dead_regs = Vec::new();
            for (&reg_oid, &fr_idx) in &self.heap.finalization_registry_by_oid {
                if !ms.marked_objects.get(reg_oid as usize) {
                    dead_regs.push(reg_oid);
                    continue;
                }
                let fr = &mut self.heap.finalization_registries[fr_idx];
                let cb = fr.callback;
                let pending = &mut self.heap.pending_finalizers;
                fr.entries.retain_mut(|entry| {
                    let t = Value::from_bits(entry.target_bits);
                    let target_live = if let Some(toid) = t.as_obj_id() {
                        ms.marked_objects.get(toid as usize)
                    } else {
                        t.is_sym()
                    };
                    if !target_live {
                        pending.push((cb, entry.held_value));
                        return false;
                    }
                    if entry.unregister_token_bits != 0 {
                        let tok = Value::from_bits(entry.unregister_token_bits);
                        if let Some(tok_oid) = tok.as_obj_id() {
                            if !ms.marked_objects.get(tok_oid as usize) {
                                entry.unregister_token_bits = 0;
                            }
                        }
                    }
                    true
                });
            }
            for dead_oid in dead_regs {
                if let Some(fr_idx) = self.heap.finalization_registry_by_oid.remove(&dead_oid) {
                    self.heap.finalization_registries[fr_idx].entries.clear();
                    self.heap.finalization_registries[fr_idx].callback = Value::UNDEFINED;
                }
            }
        }
        // Drop dead DisposableStack / AsyncDisposableStack backing tables
        if !self.heap.disposable_stack_by_oid.is_empty() {
            let mut dead_ds = Vec::new();
            for &ds_oid in self.heap.disposable_stack_by_oid.keys() {
                if !ms.marked_objects.get(ds_oid as usize) {
                    dead_ds.push(ds_oid);
                }
            }
            for dead_oid in dead_ds {
                if let Some(ds_idx) = self.heap.disposable_stack_by_oid.remove(&dead_oid) {
                    self.heap.disposable_stacks[ds_idx].entries.clear();
                }
            }
        }
        // Drop dead mapped sloppy `arguments` entries
        if !self.heap.arguments_map.is_empty() {
            self.heap
                .arguments_map
                .retain(|&arg_oid, _| ms.marked_objects.get(arg_oid as usize));
        }
        // Drop dead out-of-band private elements
        if !self.heap.private_elements.is_empty() {
            self.heap
                .private_elements
                .retain(|&(oid, _, _), _| ms.marked_objects.get(oid as usize));
        }

        // --- 3. Sweep phase ---

        // Helper: coalesce contiguous runs of `>= FREE_SPAN_MIN_LEN` (16) free object IDs directly
        // into `free_spans` (descending order -> `pop()` returns lowest `oid` span first for sequential
        // L2 cache locality!) and emit isolated `< 16` runs into `free_list` (strictly descending).
        // Walks FORWARD `0..words` with hardware stream prefetching & software prefetch for newly-dead
        // `FLAG_GC_FREE` stamps, then reverses `free_spans`/`free_list` in O(runs) (< 1 µs)!
        #[inline]
        fn rebuild_free_list_with_spans(
            free_list: &mut Vec<u32>,
            free_spans: &mut Vec<(u32, u32)>,
            marked: &BitSet,
            n: usize,
            sweep_target: Option<(*mut u8, Option<*const u64>)>,
        ) {
            free_list.clear();
            free_spans.clear();
            if n == 0 {
                return;
            }
            let words = n.div_ceil(64);
            let m_ptr = marked.words.as_ptr();
            let mut run_start = 0usize;
            let mut run_end = 0usize;

            #[inline(always)]
            fn flush_run_fwd(
                free_list: &mut Vec<u32>,
                free_spans: &mut Vec<(u32, u32)>,
                rs: usize,
                re: usize,
            ) {
                let len = re - rs;
                if len == 0 {
                    return;
                }
                if len >= FREE_SPAN_MIN_LEN {
                    free_spans.push((rs as u32, re as u32));
                } else {
                    for idx in rs..re {
                        free_list.push(idx as u32);
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn stream_free_block_avx2(dst: *mut u8, w0: i64, w1: i64, undef: i64) {
                use std::arch::x86_64::*;
                let v0 = _mm256_set_epi64x(undef, undef, w1, w0);
                let v1 = _mm256_set1_epi64x(undef);
                let mut p = dst as *mut __m256i;
                unsafe {
                    for _ in 0..64usize {
                        _mm256_stream_si256(p, v0);
                        _mm256_stream_si256(p.add(1), v1);
                        p = p.add(2);
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            let use_nt_stream = sweep_target
                .is_some_and(|(obj_bytes, _)| n >= 327_680 && (obj_bytes as usize & 15) == 0);
            #[cfg(target_arch = "x86_64")]
            let use_avx2_nt = use_nt_stream
                && sweep_target.is_some_and(|(obj_bytes, _)| (obj_bytes as usize & 31) == 0)
                && {
                    static AVX2_FLAG: std::sync::atomic::AtomicU8 =
                        std::sync::atomic::AtomicU8::new(0);
                    let cached = AVX2_FLAG.load(std::sync::atomic::Ordering::Relaxed);
                    if cached != 0 {
                        cached == 2
                    } else {
                        let has = std::is_x86_feature_detected!("avx2");
                        AVX2_FLAG.store(
                            if has { 2 } else { 1 },
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        has
                    }
                };
            #[cfg(target_arch = "x86_64")]
            let mut did_nt_stream = false;
            #[cfg(target_arch = "x86_64")]
            let nt_w0 = (FLAG_GC_FREE as i64) << 40;
            #[cfg(target_arch = "x86_64")]
            let nt_w1 = ((NO_EXTRA as u64) | ((NO_OVERFLOW as u64) << 32)) as i64;
            #[cfg(target_arch = "x86_64")]
            let nt_undef = Value::UNDEFINED.bits() as i64;
            #[cfg(target_arch = "x86_64")]
            let (nt_lo, nt_hi) = unsafe {
                // Clean 64-byte free JsObject header (bytes 0..16) + [Value::UNDEFINED; 2] (bytes 16..64):
                // shape=0, kind=Plain(0), flags=FLAG_GC_FREE, slot_len=0, extra=NO_EXTRA, overflow=NO_OVERFLOW.
                (
                    std::arch::x86_64::_mm_set_epi64x(nt_w1, nt_w0),
                    std::arch::x86_64::_mm_set1_epi64x(nt_undef),
                )
            };

            for w in 0..words {
                let marked_w = unsafe { *m_ptr.add(w) };
                let base = w << 6;
                let valid_bits = (n - base).min(64);
                let valid_mask = if valid_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << valid_bits) - 1
                };
                let free_w = !marked_w & valid_mask;
                if free_w == 0 {
                    if run_end > run_start {
                        flush_run_fwd(free_list, free_spans, run_start, run_end);
                        run_start = 0;
                        run_end = 0;
                    }
                    continue;
                }
                if let Some((obj_bytes, opt_prev_free_ptr)) = sweep_target {
                    let prev_free_w = match opt_prev_free_ptr {
                        Some(fp) => unsafe { *fp.add(w) },
                        None => 0,
                    };
                    let mut newly_dead_w = free_w & !prev_free_w;
                    if newly_dead_w == u64::MAX {
                        #[cfg(target_arch = "x86_64")]
                        if use_nt_stream && base >= 131_072 {
                            // Slots `0..131_072` (first 8 MiB, popped first after GC) stay cached
                            // in L2/L3; above 8 MiB, full 64B cache-line non-temporal streaming stores
                            // (`VMOVNTDQ`/`MOVNTDQ`) eliminate RFO DRAM reads (2x lower DRAM traffic!)
                            // and avoid evicting live objects, JIT code, and the hot reuse zone!
                            if use_avx2_nt {
                                unsafe {
                                    stream_free_block_avx2(
                                        obj_bytes.add(base * 64),
                                        nt_w0,
                                        nt_w1,
                                        nt_undef,
                                    );
                                }
                            } else {
                                let mut dst = unsafe {
                                    obj_bytes.add(base * 64) as *mut std::arch::x86_64::__m128i
                                };
                                for _ in 0..64usize {
                                    unsafe {
                                        std::arch::x86_64::_mm_stream_si128(dst, nt_lo);
                                        std::arch::x86_64::_mm_stream_si128(dst.add(1), nt_hi);
                                        std::arch::x86_64::_mm_stream_si128(dst.add(2), nt_hi);
                                        std::arch::x86_64::_mm_stream_si128(dst.add(3), nt_hi);
                                        dst = dst.add(4);
                                    }
                                }
                            }
                            did_nt_stream = true;
                        } else {
                            let p = unsafe { obj_bytes.add(base * 64 + 5) };
                            for k in 0..64usize {
                                if (k & 7) == 0 && base + k + 16 < n {
                                    unsafe {
                                        std::arch::x86_64::_mm_prefetch(
                                            p.add((k + 16) * 64) as *const i8,
                                            std::arch::x86_64::_MM_HINT_T0,
                                        );
                                    }
                                }
                                unsafe {
                                    *p.add(k * 64) = FLAG_GC_FREE;
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let p = unsafe { obj_bytes.add(base * 64 + 5) };
                            for k in 0..64usize {
                                unsafe {
                                    *p.add(k * 64) = FLAG_GC_FREE;
                                }
                            }
                        }
                    } else {
                        while newly_dead_w != 0 {
                            let bit = newly_dead_w.trailing_zeros() as usize;
                            let idx = base | bit;
                            unsafe {
                                *obj_bytes.add(idx * 64 + 5) = FLAG_GC_FREE;
                            }
                            newly_dead_w &= newly_dead_w - 1;
                        }
                    }
                }
                if free_w == valid_mask {
                    let seg_end = base + valid_bits;
                    if run_end > run_start && run_end == base {
                        run_end = seg_end;
                    } else {
                        if run_end > run_start {
                            flush_run_fwd(free_list, free_spans, run_start, run_end);
                        }
                        run_start = base;
                        run_end = seg_end;
                    }
                    continue;
                }
                let mut rem = free_w;
                while rem != 0 {
                    let lo_bit = rem.trailing_zeros() as usize;
                    let shifted = rem >> lo_bit;
                    let ones_len = (!shifted).trailing_zeros() as usize;
                    let seg_start = base + lo_bit;
                    let seg_end = seg_start + ones_len;
                    if run_end > run_start && run_end == seg_start {
                        run_end = seg_end;
                    } else {
                        if run_end > run_start {
                            flush_run_fwd(free_list, free_spans, run_start, run_end);
                        }
                        run_start = seg_start;
                        run_end = seg_end;
                    }
                    let run_mask = if ones_len == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << ones_len) - 1) << lo_bit
                    };
                    rem &= !run_mask;
                }
            }
            if run_end > run_start {
                flush_run_fwd(free_list, free_spans, run_start, run_end);
            }
            #[cfg(target_arch = "x86_64")]
            if did_nt_stream {
                unsafe {
                    std::arch::x86_64::_mm_sfence();
                }
            }
            free_spans.reverse();
            free_list.reverse();
        }

        // Helper: rebuild a `free_list` in strictly descending order directly from `!marked`
        // in a single L1-cache-linear word pass (`u64::MAX` fast path, zero random scatter!).
        #[inline]
        fn rebuild_free_list_descending(
            free_list: &mut Vec<u32>,
            marked: &BitSet,
            n: usize,
            total_free: usize,
        ) {
            free_list.clear();
            if total_free == 0 {
                return;
            }
            free_list.reserve(total_free);
            let words = n.div_ceil(64);
            let m_ptr = marked.words.as_ptr();
            let mut dst = free_list.as_mut_ptr();
            for w in (0..words).rev() {
                let marked_w = unsafe { *m_ptr.add(w) };
                let valid_mask = if (w + 1) * 64 > n {
                    (1u64 << (n - w * 64)) - 1
                } else {
                    u64::MAX
                };
                let mut free_w = !marked_w & valid_mask;
                if free_w == u64::MAX {
                    let base = w << 6;
                    for k in (0..64usize).rev() {
                        unsafe {
                            *dst = (base + k) as u32;
                            dst = dst.add(1);
                        }
                    }
                } else {
                    while free_w != 0 {
                        let bit = 63 - (free_w.leading_zeros() as usize);
                        unsafe {
                            *dst = ((w << 6) | bit) as u32;
                            dst = dst.add(1);
                        }
                        free_w ^= 1u64 << bit;
                    }
                }
            }
            unsafe {
                free_list.set_len(total_free);
            }
        }

        // Helper macro: zero-touch sweep for pure-POD arenas (zero `Drop`, never read while free).
        // Rebuilds `free_list` directly from `!marked` with ZERO `populate_from_free_list` and ZERO arena writes!
        macro_rules! sweep_pod_arena {
            ($len:expr, $marked:expr, $free_list:expr) => {{
                let n: usize = $len;
                if n > 0 {
                    let live_cnt = $marked.count_ones();
                    let total_free = n - live_cnt;
                    if total_free > $free_list.len() {
                        rebuild_free_list_descending(&mut $free_list, &$marked, n, total_free);
                    }
                }
            }};
        }

        // Helper macro: word-at-a-time reverse sweep with O(n/64) early skip when `live + free == n`
        // (eliminates `populate_from_free_list` completely on untouched side arenas!) and pre-reserve.
        macro_rules! for_each_dead_slot {
            ($len:expr, $marked:expr, $free_list:expr, |$idx:ident| $body:block) => {{
                let n: usize = $len;
                if n > 0 {
                    let live_cnt = $marked.count_ones();
                    let cur_free = $free_list.len();
                    if live_cnt + cur_free < n {
                        let dead_cnt = n - live_cnt - cur_free;
                        $free_list.reserve(dead_cnt);
                        let has_free = ms.was_free_tmp.populate_from_free_list(&$free_list, n);
                        let words = n.div_ceil(64);
                        for w in (0..words).rev() {
                            let marked_w = unsafe { *$marked.words.get_unchecked(w) };
                            let free_w = if has_free {
                                unsafe { *ms.was_free_tmp.words.get_unchecked(w) }
                            } else {
                                0
                            };
                            let mut dead_w = !(marked_w | free_w);
                            if (w + 1) * 64 > n {
                                let rem = n - w * 64;
                                dead_w &= (1u64 << rem) - 1;
                            }
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                let $idx = (w << 6) | bit;
                                $body
                                dead_w ^= 1u64 << bit;
                            }
                        }
                    }
                }
            }};
        }

        // 3a. Objects arena: fused single-pass zero-read FLAG_GC_FREE stamp + Immix free_spans
        // coalescing! `freed_proto` is tracked in O(|protos|) via `proto_oids`, and `freed_callable`
        // comes directly from dead callable side arenas (Steps 3e/3g/3h/3u) with ZERO `JsObject` reads!
        let mut live_objects = 0usize;
        let mut freed_objects = 0usize;
        let mut freed_proto = false;
        let mut freed_callable = false;
        if !sticky_valid {
            self.heap.proto_oids.clear();
            for (oid, obj) in self.heap.objects.iter().enumerate() {
                if (obj.flags & (FLAG_IS_PROTO | FLAG_GC_FREE)) == FLAG_IS_PROTO {
                    if !ms.marked_objects.get(oid) {
                        freed_proto = true;
                        freed_callable = true;
                    } else {
                        self.heap.proto_oids.push(oid as u32);
                    }
                }
            }
        } else if !self.heap.proto_oids.is_empty() {
            let marked = &ms.marked_objects;
            self.heap.proto_oids.retain(|&oid| {
                if !marked.get(oid as usize) {
                    freed_proto = true;
                    freed_callable = true;
                    false
                } else {
                    true
                }
            });
        }
        let orig_obj_n = obj_n;
        let mut obj_n = obj_n;
        if obj_n > 0 {
            let rem_free_len = self.heap.free_objects.len();
            let old_free_spans_objs: usize =
                ms.free_spans.iter().map(|&(s, e)| (e - s) as usize).sum();
            live_objects = ms.marked_objects.count_ones();
            let total_free_after = obj_n - live_objects;
            let old_free_total = rem_free_len + old_free_spans_objs + jit_ret_n;
            freed_objects = total_free_after.saturating_sub(old_free_total);

            // Zero-write dead-tail truncation: when `>= 4096` contiguous dead objects sit at the
            // tail of `heap.objects` (with no freed prototypes and respecting any active
            // `RequestCheckpoint` watermark), `objects.truncate(trunc_len)` reclaims the entire
            // dead tail in 1 instruction with ZERO `FLAG_GC_FREE` DRAM writes!
            let mut truncated_tail = false;
            if freed_objects > 0 && !freed_proto {
                let live_tail = ms.marked_objects.highest_set_bit_plus_one();
                let ckpt_wm = self
                    .checkpoint_obj_wm
                    .load(std::sync::atomic::Ordering::Relaxed);
                let ckpt_floor = if ckpt_wm == usize::MAX {
                    0
                } else {
                    ckpt_wm.min(obj_n)
                };
                let trunc_len = live_tail.max(ckpt_floor);
                if obj_n.saturating_sub(trunc_len) >= 4096 {
                    self.heap.objects.truncate(trunc_len);
                    ms.marked_objects.truncate_to(trunc_len);
                    obj_n = trunc_len;
                    truncated_tail = true;
                }
            }

            if freed_objects == 0 && !truncated_tail {
                if jit_ret_n > 0 {
                    rebuild_free_list_with_spans(
                        &mut self.heap.free_objects,
                        &mut ms.free_spans,
                        &ms.marked_objects,
                        obj_n,
                        None,
                    );
                    ms.prev_free_objects_sorted = true;
                }
            } else if live_objects == obj_n {
                self.heap.free_objects.clear();
                ms.free_spans.clear();
                ms.prev_free_objects_sorted = true;
            } else {
                // Fast O(free_spans + words) bitmap population BEFORE clearing `free_objects`/`free_spans`:
                let has_free = ms.was_free_tmp.populate_from_free_list_and_spans(
                    &self.heap.free_objects,
                    &ms.free_spans,
                    &jit_ret_buf[..jit_ret_n],
                    obj_n,
                );
                let opt_f_ptr = if has_free {
                    Some(ms.was_free_tmp.words.as_ptr())
                } else {
                    None
                };
                let obj_bytes = self.heap.objects.as_mut_ptr() as *mut u8;
                rebuild_free_list_with_spans(
                    &mut self.heap.free_objects,
                    &mut ms.free_spans,
                    &ms.marked_objects,
                    obj_n,
                    Some((obj_bytes, opt_f_ptr)),
                );
                ms.prev_free_objects_sorted = true;
            }
        }
        debug_assert_eq!(
            live_objects
                + self.heap.free_objects.len()
                + ms.free_spans
                    .iter()
                    .map(|&(s, e)| (e - s) as usize)
                    .sum::<usize>(),
            obj_n
        );
        #[cfg(debug_assertions)]
        if ms.prev_free_objects_sorted && self.heap.free_objects.len() >= 2 {
            for win in self.heap.free_objects.windows(2) {
                debug_assert!(
                    win[0] > win[1],
                    "free_objects not strictly descending: {} <= {}",
                    win[0],
                    win[1]
                );
            }
        }
        #[cfg(debug_assertions)]
        if ms.free_spans.len() >= 2 {
            for win in ms.free_spans.windows(2) {
                debug_assert!(
                    win[0].0 >= win[1].1,
                    "free_spans not strictly descending/disjoint: {:?} vs {:?}",
                    win[0],
                    win[1]
                );
            }
        }
        #[cfg(debug_assertions)]
        for (&(oid, atom), acc) in &self.heap.accessors {
            let oidx = oid as usize;
            debug_assert!(
                oidx < obj_n
                    && ms.marked_objects.get(oidx)
                    && (self.heap.objects[oidx].flags & FLAG_GC_FREE) == 0,
                "GC invariant violated: heap.accessors owner oid={} atom={:?} was swept/unmarked (is_major={}, sticky_valid={}, can_fast_accessors={})",
                oid, atom, is_major, sticky_valid, can_fast_accessors
            );
            if let Some(goid) = acc.getter.and_then(Value::as_obj_id) {
                let gidx = goid as usize;
                debug_assert!(
                    gidx < obj_n
                        && ms.marked_objects.get(gidx)
                        && (self.heap.objects[gidx].flags & FLAG_GC_FREE) == 0,
                    "GC invariant violated: heap.accessors getter oid={} (owner={} atom={:?}) was swept/unmarked (is_major={}, sticky_valid={}, can_fast_accessors={})",
                    goid, oid, atom, is_major, sticky_valid, can_fast_accessors
                );
            }
            if let Some(soid) = acc.setter.and_then(Value::as_obj_id) {
                let sidx = soid as usize;
                debug_assert!(
                    sidx < obj_n
                        && ms.marked_objects.get(sidx)
                        && (self.heap.objects[sidx].flags & FLAG_GC_FREE) == 0,
                    "GC invariant violated: heap.accessors setter oid={} (owner={} atom={:?}) was swept/unmarked (is_major={}, sticky_valid={}, can_fast_accessors={})",
                    soid, oid, atom, is_major, sticky_valid, can_fast_accessors
                );
            }
        }

        // 3b. Strings & intern table: O(N/64) monotonic-floor sweep, reverse-push for ascending pop locality,
        // direct-remove `str_intern` when <= 32 internable strings died, and recycle demanded heap buffers.
        let under_oom_pressure = self.heap.max_heap_bytes != 0 && self.heap.oom_triggered;
        let mut live_strings = 0usize;
        let mut freed_strings = 0usize;
        let mut freed_internable_strings = 0usize;
        if str_n > 0 {
            let rem_str_free = self.heap.free_strings.len();
            live_strings = ms.marked_strings.count_ones();
            let total_str_free_after = str_n - live_strings;
            freed_strings = total_str_free_after.saturating_sub(rem_str_free);

            if freed_strings > 0 {
                let words = str_n.div_ceil(64);
                let m_ptr = ms.marked_strings.words.as_ptr();
                let str_atom_len = self.str_atom_cache.len();
                let demand_mask = if under_oom_pressure {
                    0
                } else {
                    self.heap.str_pool_demand_mask
                };
                // When only a handful of strings died (e.g. `12_map`: 2 dead out of 11,003),
                // remove directly from `str_intern` BEFORE clearing the string -> 0 table scan!
                let direct_prune = freed_strings <= 32;
                let use_str_floor = sticky_valid
                    && ms.prev_free_strings_sorted
                    && rem_str_free <= ms.prev_free_strings_len
                    && (rem_str_free == 0
                        || (self.heap.free_strings[rem_str_free - 1] as usize) < ms.prev_str_len);

                if use_str_floor {
                    let prev_n = ms.prev_str_len;
                    let floor = if rem_str_free > 0 {
                        self.heap.free_strings[rem_str_free - 1] as usize
                    } else {
                        prev_n
                    };
                    let prev_m_ptr = ms.old_marked_strings.words.as_ptr();
                    let strings = &mut self.heap.strings;
                    let str_buf_pool = &mut self.heap.str_buf_pool;
                    let str_intern = &mut self.heap.str_intern;

                    // Recycle newly-dead strings >= floor
                    let mut old_str_died = false;
                    let floor_w = (floor >> 6).min(words);
                    for w in (floor_w..words).rev() {
                        let marked_w = unsafe { *m_ptr.add(w) };
                        let base = w << 6;
                        let free_w = if base + 64 <= floor || base >= prev_n {
                            0u64
                        } else {
                            let mut v = unsafe { !*prev_m_ptr.add(w) };
                            if base < floor {
                                v &= !((1u64 << (floor - base)) - 1);
                            }
                            if base + 64 > prev_n {
                                v &= (1u64 << (prev_n - base)) - 1;
                            }
                            v
                        };
                        let valid_mask = if (w + 1) * 64 > str_n {
                            (1u64 << (str_n - w * 64)) - 1
                        } else {
                            u64::MAX
                        };
                        let above_mask = if w == (floor >> 6) {
                            !((1u64 << (floor & 63)) - 1)
                        } else {
                            u64::MAX
                        };
                        let mut dead_w = !(marked_w | free_w) & valid_mask & above_mask;
                        if dead_w != 0 {
                            old_str_died = true;
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                let idx = (w << 6) | bit;
                                let slot = unsafe { strings.get_unchecked_mut(idx) };
                                if direct_prune {
                                    if !slot.is_slice()
                                        && !slot.is_arena()
                                        && slot.len() <= crate::heap::STR_INTERN_MAX_LEN
                                    {
                                        let s = slot.as_str();
                                        if str_intern.get(s) == Some(&(idx as u32)) {
                                            str_intern.remove(s);
                                        }
                                    }
                                    slot.recycle_for_gc(str_buf_pool, demand_mask);
                                } else if slot.recycle_for_gc(str_buf_pool, demand_mask) {
                                    freed_internable_strings += 1;
                                }
                                if idx < str_atom_len {
                                    self.str_atom_cache[idx] = kodra_ast::Atom(u32::MAX);
                                }
                                dead_w ^= 1u64 << bit;
                            }
                        }
                    }

                    // Recycle newly-dead strings < floor (fast append if `!old_str_died`)
                    let below_end_w = floor.div_ceil(64).min(words);
                    if !old_str_died {
                        let free_strings = &mut self.heap.free_strings;
                        free_strings.reserve(freed_strings);
                        let mut dst = unsafe { free_strings.as_mut_ptr().add(rem_str_free) };
                        for w in (0..below_end_w).rev() {
                            let marked_w = unsafe { *m_ptr.add(w) };
                            let valid_mask = if (w + 1) * 64 > str_n {
                                (1u64 << (str_n - w * 64)) - 1
                            } else {
                                u64::MAX
                            };
                            let below_mask = if (w << 6) + 64 > floor {
                                (1u64 << (floor - (w << 6))) - 1
                            } else {
                                u64::MAX
                            };
                            let mut dead_w = !marked_w & valid_mask & below_mask;
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                let idx = (w << 6) | bit;
                                let slot = unsafe { strings.get_unchecked_mut(idx) };
                                if direct_prune {
                                    if !slot.is_slice()
                                        && !slot.is_arena()
                                        && slot.len() <= crate::heap::STR_INTERN_MAX_LEN
                                    {
                                        let s = slot.as_str();
                                        if str_intern.get(s) == Some(&(idx as u32)) {
                                            str_intern.remove(s);
                                        }
                                    }
                                    slot.recycle_for_gc(str_buf_pool, demand_mask);
                                } else if slot.recycle_for_gc(str_buf_pool, demand_mask) {
                                    freed_internable_strings += 1;
                                }
                                unsafe {
                                    *dst = idx as u32;
                                    dst = dst.add(1);
                                }
                                if idx < str_atom_len {
                                    self.str_atom_cache[idx] = kodra_ast::Atom(u32::MAX);
                                }
                                dead_w ^= 1u64 << bit;
                            }
                        }
                        unsafe {
                            free_strings.set_len(rem_str_free + freed_strings);
                        }
                    } else {
                        for w in (0..below_end_w).rev() {
                            let marked_w = unsafe { *m_ptr.add(w) };
                            let valid_mask = if (w + 1) * 64 > str_n {
                                (1u64 << (str_n - w * 64)) - 1
                            } else {
                                u64::MAX
                            };
                            let below_mask = if (w << 6) + 64 > floor {
                                (1u64 << (floor - (w << 6))) - 1
                            } else {
                                u64::MAX
                            };
                            let mut dead_w = !marked_w & valid_mask & below_mask;
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                let idx = (w << 6) | bit;
                                let slot = unsafe { strings.get_unchecked_mut(idx) };
                                if direct_prune {
                                    if !slot.is_slice()
                                        && !slot.is_arena()
                                        && slot.len() <= crate::heap::STR_INTERN_MAX_LEN
                                    {
                                        let s = slot.as_str();
                                        if str_intern.get(s) == Some(&(idx as u32)) {
                                            str_intern.remove(s);
                                        }
                                    }
                                    slot.recycle_for_gc(str_buf_pool, demand_mask);
                                } else if slot.recycle_for_gc(str_buf_pool, demand_mask) {
                                    freed_internable_strings += 1;
                                }
                                if idx < str_atom_len {
                                    self.str_atom_cache[idx] = kodra_ast::Atom(u32::MAX);
                                }
                                dead_w ^= 1u64 << bit;
                            }
                        }
                        rebuild_free_list_descending(
                            &mut self.heap.free_strings,
                            &ms.marked_strings,
                            str_n,
                            total_str_free_after,
                        );
                    }
                    ms.prev_free_strings_sorted = true;
                } else {
                    let has_free = ms
                        .was_free_tmp
                        .populate_from_free_list(&self.heap.free_strings, str_n);
                    let f_ptr = ms.was_free_tmp.words.as_ptr();
                    let strings = &mut self.heap.strings;
                    let str_buf_pool = &mut self.heap.str_buf_pool;
                    let str_intern = &mut self.heap.str_intern;
                    for w in (0..words).rev() {
                        let marked_w = unsafe { *m_ptr.add(w) };
                        let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                        let valid_mask = if (w + 1) * 64 > str_n {
                            (1u64 << (str_n - w * 64)) - 1
                        } else {
                            u64::MAX
                        };
                        let mut dead_w = !(marked_w | free_w) & valid_mask;
                        while dead_w != 0 {
                            let bit = 63 - (dead_w.leading_zeros() as usize);
                            let idx = (w << 6) | bit;
                            let slot = unsafe { strings.get_unchecked_mut(idx) };
                            if direct_prune {
                                // `0xFE` slices are never interned (`len >= 48 > 32`) and MUST NOT call
                                // `as_str()` here because a dead `0xFF` owner at a higher index may already
                                // have been swept in this reverse pass!
                                if !slot.is_slice()
                                    && !slot.is_arena()
                                    && slot.len() <= crate::heap::STR_INTERN_MAX_LEN
                                {
                                    let s = slot.as_str();
                                    if str_intern.get(s) == Some(&(idx as u32)) {
                                        str_intern.remove(s);
                                    }
                                }
                                slot.recycle_for_gc(str_buf_pool, demand_mask);
                            } else if slot.recycle_for_gc(str_buf_pool, demand_mask) {
                                freed_internable_strings += 1;
                            }
                            if idx < str_atom_len {
                                self.str_atom_cache[idx] = kodra_ast::Atom(u32::MAX);
                            }
                            dead_w ^= 1u64 << bit;
                        }
                    }
                    rebuild_free_list_descending(
                        &mut self.heap.free_strings,
                        &ms.marked_strings,
                        str_n,
                        total_str_free_after,
                    );
                    ms.prev_free_strings_sorted = true;
                }
            }
        }
        debug_assert_eq!(live_strings + self.heap.free_strings.len(), str_n);
        if freed_internable_strings > 0 {
            self.heap
                .str_intern
                .retain(|_, &mut id| ms.marked_strings.get(id as usize));
        }
        if freed_strings > 0 {
            for bucket in self.heap.str_l1.iter_mut() {
                for entry in bucket.iter_mut() {
                    let e = *entry;
                    if e != 0 && !ms.marked_strings.get((e as u32) as usize) {
                        *entry = 0;
                    }
                }
            }
            if !is_major && sticky_valid && self.recent_atom_str_slots.len() < 1024 {
                for &aidx in &self.recent_atom_str_slots {
                    if let Some(slot) = self.atom_str_cache.get_mut(aidx as usize) {
                        let sid = *slot;
                        if sid != u32::MAX && !ms.marked_strings.get(sid as usize) {
                            *slot = u32::MAX;
                        }
                    }
                }
            } else if !self.atom_str_cache.is_empty() {
                for slot in &mut self.atom_str_cache {
                    let sid = *slot;
                    if sid != u32::MAX && !ms.marked_strings.get(sid as usize) {
                        *slot = u32::MAX;
                    }
                }
            }
            if !is_major && sticky_valid && self.recent_const_cache_chunks.len() < 1024 {
                for &cidx in &self.recent_const_cache_chunks {
                    if let Some(chunk_consts) = self.const_cache.get_mut(cidx as usize) {
                        for slot in chunk_consts {
                            if let Some(sid) = slot.as_str_id() {
                                if !ms.marked_strings.get(sid as usize) {
                                    *slot = Value::EMPTY;
                                }
                            }
                        }
                    }
                }
            } else if !self.const_cache.is_empty() {
                for chunk_consts in &mut self.const_cache {
                    for slot in chunk_consts {
                        if let Some(sid) = slot.as_str_id() {
                            if !ms.marked_strings.get(sid as usize) {
                                *slot = Value::EMPTY;
                            }
                        }
                    }
                }
            }
        }

        // O(1) bulk reset of `StringBumpArena` (`0xFD`) chunks (all live `0xFD` strings were promoted
        // to `0xFF` in Step 2c; dead `0xFD` slots were cleared in Step 3b with zero `libc::free()`!).
        if has_arena_allocs || under_oom_pressure {
            ms.str_arena.reset_after_gc(under_oom_pressure);
        }

        if under_oom_pressure {
            for bucket in &mut self.heap.str_buf_pool {
                bucket.clear();
                bucket.shrink_to_fit();
            }
            ms.match_array_pool.clear();
            ms.match_array_pool.shrink_to_fit();
            ms.match_array_pool_warmed = false;
            ms.pooled_array_vecs.clear();
            ms.pooled_array_vecs.shrink_to_fit();
            ms.pooled_overflow_vecs.clear();
            ms.pooled_overflow_vecs.shrink_to_fit();
            ms.pooled_uv_vecs.clear();
            ms.pooled_uv_vecs.shrink_to_fit();
        }

        // 3c. Dense arrays & ArrayHeaders (pool small Vec<Value> buffers <= 64 cap -> ZERO malloc/free!)
        let mut freed_arrays = 0usize;
        let has_sparse = !self.heap.array_sparse_lengths.is_empty();
        for_each_dead_slot!(self.heap.arrays.len(), ms.marked_arrays, self.heap.free_arrays, |i| {
            debug_assert_ne!(i, crate::heap::EMPTY_ARRAY_HEADER_ID as usize);
            let arr = &mut self.heap.arrays[i];
            if !under_oom_pressure && arr.capacity() <= MAX_POOLED_VEC_CAP {
                arr.clear();
            } else {
                *arr = Vec::new();
            }
            self.heap.array_headers[i] = ArrayHeader {
                ptr: arr.as_mut_ptr(),
                len: 0,
            };
            if has_sparse {
                self.heap.array_sparse_lengths.remove(&(i as u32));
            }
            self.heap.free_arrays.push(i as u32);
            freed_arrays += 1;
        });

        // 3d. Overflow property slot vectors & headers (pool small Vec<Value> buffers <= 64 cap!)
        let mut freed_overflow = 0usize;
        for_each_dead_slot!(
            self.heap.overflow_slots.len(),
            ms.marked_overflow,
            self.heap.free_overflow,
            |i| {
                let ov = &mut self.heap.overflow_slots[i];
                if !under_oom_pressure && ov.capacity() <= MAX_POOLED_VEC_CAP {
                    ov.clear();
                } else {
                    *ov = Vec::new();
                }
                self.heap.overflow_headers[i] = ArrayHeader {
                    ptr: ov.as_mut_ptr(),
                    len: 0,
                };
                self.heap.free_overflow.push(i as u32);
                freed_overflow += 1;
            }
        );

        // 3e. Closures (pool small upvalue Vec <= 16 cap -> ZERO malloc/free on closure churn!)
        let mut freed_closures = 0usize;
        for_each_dead_slot!(self.heap.closures.len(), ms.marked_closures, self.heap.free_closures, |i| {
            let cl = &mut self.heap.closures[i];
            if !under_oom_pressure && cl.upvalues.capacity() <= 16 {
                cl.upvalues.clear();
            } else {
                cl.upvalues = Vec::new();
            }
            cl.chunk_idx = 0;
            cl.home_proto = INVALID_OBJ;
            self.heap.closure_headers[i] = ClosureHeader {
                chunk_idx: 0,
                uv_len: 0,
                uv_ptr: cl.upvalues.as_ptr(),
            };
            self.heap.free_closures.push(i as u32);
            freed_closures += 1;
        });
        if freed_closures > 0 {
            freed_callable = true;
        }

        // 3f. Upvalues (pure POD -> zero-touch bitset rebuild!)
        sweep_pod_arena!(self.heap.upvalues.len(), ms.marked_upvalues, self.heap.free_upvalues);

        // 3g. Native functions (pure POD -> zero-touch bitset rebuild!)
        let n_nf = self.heap.native_fns.len();
        if n_nf > 0 {
            let total_free = n_nf - ms.marked_native_fns.count_ones();
            if total_free > self.heap.free_native_fns.len() {
                freed_callable = true;
                rebuild_free_list_descending(
                    &mut self.heap.free_native_fns,
                    &ms.marked_native_fns,
                    n_nf,
                    total_free,
                );
            }
        }

        // 3h. Bound functions (on Major GC before any RequestCheckpoint, tail-truncate dead
        // trailing slots so one-shot ESM bootstrap bound fns don't leave tombstone tails).
        let mut freed_bound_fns = 0usize;
        if is_major
            && self
                .checkpoint_obj_wm
                .load(std::sync::atomic::Ordering::Relaxed)
                == usize::MAX
        {
            let live_tail = ms.marked_bound_fns.highest_set_bit_plus_one();
            if live_tail < self.heap.bound_fns.len() {
                freed_bound_fns += self.heap.bound_fns.len() - live_tail;
                self.heap.bound_fns.truncate(live_tail);
                ms.marked_bound_fns.truncate_to(live_tail);
                self.heap
                    .free_bound_fns
                    .retain(|&id| (id as usize) < live_tail);
            }
        }
        for_each_dead_slot!(self.heap.bound_fns.len(), ms.marked_bound_fns, self.heap.free_bound_fns, |i| {
            self.heap.bound_fns[i] = BoundFnData {
                target: INVALID_OBJ,
                bound_this: Value::UNDEFINED,
                bound_args: Vec::new(),
            };
            self.heap.free_bound_fns.push(i as u32);
            freed_bound_fns += 1;
        });
        if freed_bound_fns > 0 {
            freed_callable = true;
        }

        // 3i. Maps (recycle buffers <= 512 cap on Minor GC when unconstrained, <= 64 on Major GC/sandbox!)
        let map_set_pool_cap = if !is_major && self.heap.max_heap_bytes == 0 {
            512
        } else {
            MAX_POOLED_VEC_CAP
        };
        for_each_dead_slot!(self.heap.maps.len(), ms.marked_maps, self.heap.free_maps, |i| {
            let m = &mut self.heap.maps[i];
            if !under_oom_pressure
                && m.entries.capacity() <= map_set_pool_cap
                && m.index.capacity() <= map_set_pool_cap
            {
                m.entries.clear();
                m.index.clear();
                m.live_count = 0;
                m.entries_base = 0;
            } else {
                *m = MapData::default();
            }
            self.heap.free_maps.push(i as u32);
        });

        // 3j. Sets (recycle buffers <= 512 cap when unconstrained, <= 64 under sandbox -> ZERO malloc/free/rehash!)
        for_each_dead_slot!(self.heap.sets.len(), ms.marked_sets, self.heap.free_sets, |i| {
            let s = &mut self.heap.sets[i];
            if !under_oom_pressure
                && s.items.capacity() <= map_set_pool_cap
                && s.index.capacity() <= map_set_pool_cap
            {
                s.items.clear();
                s.index.clear();
                s.live_count = 0;
                s.items_base = 0;
            } else {
                *s = SetData::default();
            }
            self.heap.free_sets.push(i as u32);
        });

        // 3k. Dates (pure POD f64 -> zero-touch bitset rebuild!)
        sweep_pod_arena!(self.heap.dates.len(), ms.marked_dates, self.heap.free_dates);

        // 3l. RegExps
        for_each_dead_slot!(self.heap.regexps.len(), ms.marked_regexps, self.heap.free_regexps, |i| {
            self.heap.regexps[i] = RegExpData {
                pattern: Box::from(""),
                flags: Box::from(""),
                last_index: 0,
            };
            if i < self.heap.regexp_compiled.len() {
                self.heap.regexp_compiled[i] = None;
            }
            self.heap.free_regexps.push(i as u32);
        });

        // 3m. Errors
        let has_prep_stacks = !self.heap.prepared_error_stacks.is_empty();
        for_each_dead_slot!(self.heap.errors.len(), ms.marked_errors, self.heap.free_errors, |i| {
            self.heap.errors[i] = ErrorData::default();
            if has_prep_stacks {
                self.heap.prepared_error_stacks.remove(&(i as u32));
            }
            self.heap.free_errors.push(i as u32);
        });

        // 3n. Promises
        for_each_dead_slot!(self.heap.promises.len(), ms.marked_promises, self.heap.free_promises, |i| {
            self.heap.promises[i] = PromiseData {
                state: PromiseState::Pending,
                result: Value::UNDEFINED,
                reactions: Vec::new(),
            };
            self.heap.free_promises.push(i as u32);
        });

        // 3o. Iterators (pure POD -> zero-touch bitset rebuild, skips 12,500+ writes/GC on Zod!)
        sweep_pod_arena!(self.heap.iters.len(), ms.marked_iters, self.heap.free_iters);

        // 3p. Generators (pool small `saved_regs` <= 64 cap -> ZERO malloc/free on generator churn!)
        for_each_dead_slot!(self.heap.generators.len(), ms.marked_generators, self.heap.free_generators, |i| {
            let g = &mut self.heap.generators[i];
            if !under_oom_pressure && g.saved_regs.capacity() <= MAX_POOLED_VEC_CAP {
                g.clear_state();
                g.closure_obj = INVALID_OBJ;
                g.this_val = Value::UNDEFINED;
                g.cached_clean_shape = u32::MAX;
                g.cached_clean_epoch = 0;
                if g.saved_handlers.capacity() > MAX_POOLED_VEC_CAP {
                    g.saved_handlers = Vec::new();
                }
                if g.saved_upvalues.capacity() > MAX_POOLED_VEC_CAP {
                    g.saved_upvalues = Vec::new();
                }
                if g.saved_args.capacity() > MAX_POOLED_VEC_CAP {
                    g.saved_args = Vec::new();
                }
                if g.pending_finally_stack.capacity() > MAX_POOLED_VEC_CAP {
                    g.pending_finally_stack = Vec::new();
                }
            } else {
                *g = GeneratorData::empty_completed();
            }
            self.heap.free_generators.push(i as u32);
        });

        // 3q. BigInts
        let mut freed_bigints = 0usize;
        let bi_n = self.heap.bigints.len();
        if bi_n > 0 {
            let live_bi = ms.marked_bigints.count_ones();
            let total_bi_free = bi_n - live_bi;
            if total_bi_free > self.heap.free_bigints.len() {
                if !self.heap.has_heap_bigints {
                    // Fast POD sweep: every BigInt is inline (no Vec to drop) -> direct bitset rebuild!
                    freed_bigints = total_bi_free - self.heap.free_bigints.len();
                    rebuild_free_list_descending(
                        &mut self.heap.free_bigints,
                        &ms.marked_bigints,
                        bi_n,
                        total_bi_free,
                    );
                } else {
                    let has_free = ms
                        .was_free_tmp
                        .populate_from_free_list(&self.heap.free_bigints, bi_n);
                    let mut any_live_heap = false;
                    for i in 0..bi_n {
                        let marked = ms.marked_bigints.get(i);
                        if !marked && (!has_free || !ms.was_free_tmp.get(i)) {
                            self.heap.bigints[i].clear_for_gc();
                            self.heap.free_bigints.push(i as u32);
                            freed_bigints += 1;
                        } else if marked && self.heap.bigints[i].is_heap_allocated() {
                            any_live_heap = true;
                        }
                    }
                    self.heap.has_heap_bigints = any_live_heap;
                }
            }
        }
        if freed_bigints > 0 {
            self.bigint_div_cache.bid = u32::MAX;
            if !is_major && sticky_valid && self.recent_const_cache_chunks.len() < 1024 {
                for &cidx in &self.recent_const_cache_chunks {
                    if let Some(chunk_consts) = self.const_cache.get_mut(cidx as usize) {
                        for slot in chunk_consts {
                            if let Some(bid) = slot.as_bigint_id() {
                                if !ms.marked_bigints.get(bid as usize) {
                                    *slot = Value::EMPTY;
                                }
                            }
                        }
                    }
                }
            } else if !self.const_cache.is_empty() {
                for chunk_consts in &mut self.const_cache {
                    for slot in chunk_consts {
                        if let Some(bid) = slot.as_bigint_id() {
                            if !ms.marked_bigints.get(bid as usize) {
                                *slot = Value::EMPTY;
                            }
                        }
                    }
                }
            }
        }

        // 3r. ArrayBuffers
        for_each_dead_slot!(
            self.heap.array_buffers.len(),
            ms.marked_array_buffers,
            self.heap.free_array_buffers,
            |i| {
                self.heap.array_buffers[i] = ArrayBufferData::default();
                self.heap.free_array_buffers.push(i as u32);
            }
        );

        // 3s..3u. TypedArrays & DataViews (keep headers scrubbed 1:1!) / Proxies
        for_each_dead_slot!(
            self.heap.typed_arrays.len(),
            ms.marked_typed_arrays,
            self.heap.free_typed_arrays,
            |i| {
                if i < self.heap.typed_array_headers.len() {
                    self.heap.typed_array_headers[i] = crate::heap::TypedArrayHeader::DETACHED;
                }
                self.heap.free_typed_arrays.push(i as u32);
            }
        );
        for_each_dead_slot!(
            self.heap.data_views.len(),
            ms.marked_data_views,
            self.heap.free_data_views,
            |i| {
                if i < self.heap.data_view_headers.len() {
                    self.heap.data_view_headers[i] = crate::heap::DataViewHeader::DETACHED;
                }
                self.heap.free_data_views.push(i as u32);
            }
        );
        let n_px = self.heap.proxies.len();
        if n_px > 0 {
            let total_free = n_px - ms.marked_proxies.count_ones();
            if total_free > self.heap.free_proxies.len() {
                freed_callable = true;
                rebuild_free_list_descending(
                    &mut self.heap.free_proxies,
                    &ms.marked_proxies,
                    n_px,
                    total_free,
                );
            }
        }

        // 3v. WeakMaps / WeakSets / WeakRefs / ModuleNamespaces
        for_each_dead_slot!(self.heap.weak_maps.len(), ms.marked_weak_maps, self.heap.free_weak_maps, |i| {
            self.heap.weak_maps[i] = WeakMapData::default();
            self.heap.free_weak_maps.push(i as u32);
        });
        for_each_dead_slot!(self.heap.weak_sets.len(), ms.marked_weak_sets, self.heap.free_weak_sets, |i| {
            self.heap.weak_sets[i] = WeakSetData::default();
            self.heap.free_weak_sets.push(i as u32);
        });
        sweep_pod_arena!(self.heap.weak_refs.len(), ms.marked_weak_refs, self.heap.free_weak_refs);
        for_each_dead_slot!(
            self.heap.module_namespaces.len(),
            ms.marked_module_namespaces,
            self.heap.free_module_namespaces,
            |i| {
                self.heap.module_namespaces[i] = ModuleNamespaceData::default();
                self.heap.free_module_namespaces.push(i as u32);
            }
        );

        // Reconcile exact live sandbox memory BEFORE swapping/returning `ms`.
        if self.heap.max_heap_bytes != 0 {
            self.reconcile_sandbox_memory_after_gc(&ms, live_objects, live_strings);
        }

        // Selectively prune dead entries from `utf16_cache` (ZERO wipe of live non-ASCII strings!)
        // and scrub `prop_stub_cache` ONLY if a prototype object actually died (skips 64 KiB memset!).
        if freed_strings > 0 {
            self.utf16_cache
                .retain_marked(|sid| ms.marked_strings.get(sid as usize));
        }
        if freed_proto && self.prop_stub_has_proto {
            let mut any_left = false;
            for w in 0..crate::vm::PROP_STUB_MASK_WORDS {
                let mut bits = self.prop_stub_proto_mask[w];
                if bits == 0 {
                    continue;
                }
                let base = w << 6;
                let mut keep = 0u64;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    let slot = base | b;
                    let pid = self.prop_stub_cache[slot].proto_oid;
                    if pid != INVALID_OBJ {
                        if pid != crate::vm::PROP_STUB_MISSING
                            && !ms.marked_objects.get(pid as usize)
                        {
                            self.prop_stub_cache[slot] = crate::vm::PropStubEntry::EMPTY;
                        } else {
                            keep |= 1u64 << b;
                            any_left = true;
                        }
                    }
                    bits &= bits - 1;
                }
                self.prop_stub_proto_mask[w] = keep;
            }
            self.prop_stub_has_proto = any_left;
        }

        // Update generational streak counters & reset 512-object card table for next cycle.
        if is_major {
            ms.last_major_intern_len = self.heap.str_intern.len();
            ms.last_major_live_objects = live_objects;
            ms.minor_gc_streak = 0;
        } else {
            ms.minor_gc_streak = ms.minor_gc_streak.saturating_add(1);
        }
        ms.reset_card_table(obj_n, self.heap.maps.len(), self.heap.sets.len());
        let clear_cards = orig_obj_n.div_ceil(1usize << CARD_SHIFT).min(8192);
        if clear_cards > 0 {
            self.dirty_cards_buf[..clear_cards].fill(0);
        }
        self.jit_ran_since_gc = false;

        let total_live = live_objects + live_strings;
        let total_freed = freed_objects + freed_strings;
        let flat_live = live_objects
            <= ms.prev_live_objects
                .saturating_add(ms.prev_live_objects / 4)
                .saturating_add(1024);
        // Track sustained high-reclamation churn (`total_freed >= total_live`) so long-running
        // allocation-heavy workloads ramp their nursery smoothly (fewer GC pauses & IC flushes!)
        // while short scripts stay at `INITIAL_GC_THRESHOLD` (65,536) and sandboxed isolates
        // (`max_heap_bytes != 0`) strictly preserve the conservative 262k nursery ceiling.
        if total_freed >= total_live {
            ms.churn_streak = ms.churn_streak.saturating_add(1);
        } else {
            ms.churn_streak = 0;
        }
        let unconstrained_high_churn =
            self.heap.max_heap_bytes == 0 && ms.churn_streak >= 4 && flat_live && total_live >= 6_000;
        // Low object survival rate (`< 10%`): cap nursery to 262,144 objects (16 MiB = 50% of AMD
        // EPYC's 32 MiB CCD L3 cache) so high-churn AST/tree/validator working sets stay 100%
        // L3-resident instead of thrashing 64–128 MiB of `ObjectsArena` across DRAM!
        let low_obj_survival = live_objects.saturating_mul(10) < freed_objects;
        // Sustained mixed object+string churn (e.g. template/markdown rendering) OR long-running
        // steady-state churn (`churn_streak >= 24`, e.g. 500k JSON HTTP requests): ramp nursery
        // while staying L3-resident (`<= 327,680` objects ≈ 20 MiB) so GC count stays low without
        // evicting L3!
        let sustained_mixed_churn = self.heap.max_heap_bytes == 0
            && flat_live
            && ((ms.churn_streak >= 6 && freed_objects >= 16_384 && freed_strings >= 16_384)
                || ms.churn_streak >= 24);
        let l3_high_churn_cap = if low_obj_survival { 262_144 } else { 393_216 };
        let churn_nursery = if ms.churn_streak >= 2 {
            if unconstrained_high_churn {
                let shift = (ms.churn_streak - 1).min(3);
                (INITIAL_GC_THRESHOLD << shift).min(l3_high_churn_cap)
            } else if sustained_mixed_churn {
                let shift = (ms.churn_streak - 3).min(3);
                (INITIAL_GC_THRESHOLD << shift).min(327_680)
            } else if total_live >= 6_000 {
                let shift = (ms.churn_streak - 1).min(2);
                (INITIAL_GC_THRESHOLD << shift).min(262_144)
            } else {
                114_688
            }
        } else {
            INITIAL_GC_THRESHOLD
        };

        // Zero-copy swap of live bitsets into `old_marked_*` for next Minor GC & O(N/64) monotonic sweep.
        ms.promote_marks_to_old();
        ms.prev_obj_len = obj_n;
        ms.prev_live_objects = live_objects;
        ms.prev_str_len = str_n;
        ms.prev_free_strings_len = self.heap.free_strings.len();

        // --- 4. Post-sweep bookkeeping & adaptive threshold ---
        self.heap.total_gc_runs += 1;
        ms.sticky_active = true;
        ms.sticky_expected_gc_runs = self.heap.total_gc_runs;
        ms.recent_accessors.clear();
        ms.recent_accessors_overflow = false;
        self.recent_atom_str_slots.clear();
        self.recent_const_cache_chunks.clear();

        // Return reusable scratch buffers to Heap for zero-alloc subsequent GC cycles.
        self.heap.gc_scratch = ms;

        let pause_us = gc_started.elapsed().as_micros() as u64;
        self.gc_total_pause_us = self.gc_total_pause_us.saturating_add(pause_us);
        if pause_us > self.gc_max_pause_us {
            self.gc_max_pause_us = pause_us;
        }
        // Only bump `ic_valid_epoch` on Major GC or when a prototype/callable was actually freed
        // (plus `freed_strings > 0` for legacy Cranelift's `JitStrConstCell`), eliminating global
        // Tier-1/Tier-2/Apex IC amnesia on pure object/string-churn Minor GCs!
        if is_major
            || freed_proto
            || freed_callable
            || (freed_strings > 0 && !self.heap.jit_write_barriers_active())
        {
            self.ic_valid_epoch = self.ic_valid_epoch.wrapping_add(1);
        }
        self.sync_jit_ptrs();
        self.heap.alloc_since_gc = 0;
        self.heap.total_freed_objects += freed_objects;
        self.heap.total_freed_strings += freed_strings;
        let growth_mult = if total_freed * 4 < total_live { 4 } else { 3 };
        let free_reuse_cap = if unconstrained_high_churn {
            l3_high_churn_cap
        } else if sustained_mixed_churn {
            327_680
        } else {
            262_144
        };
        let free_reuse_budget = (self.heap.total_free_objects() * 7 / 8).min(free_reuse_cap);
        let next_expected_minor = self.heap.max_heap_bytes == 0
            && self.heap.gc_scratch.minor_gc_streak < effective_major_interval
            && self.heap.str_intern.len()
                <= self.heap.gc_scratch.last_major_intern_len.saturating_add(8_192);
        let live_growth_budget = if next_expected_minor
            && flat_live
            && total_freed >= total_live
            && live_objects >= 32_768
        {
            // Sticky-mark Minor GC scans O(young) rather than O(total_live): cap the steady-state
            // Minor nursery so large live sets (e.g. AST/DOM pools) stay L3-resident instead of
            // multiplying `3 * total_live` into a 64-128 MiB DRAM working set.
            (total_live * growth_mult).min(l3_high_churn_cap)
        } else {
            total_live * growth_mult
        };
        self.gc_threshold = live_growth_budget
            .max(churn_nursery)
            .max(free_reuse_budget)
            .max(INITIAL_GC_THRESHOLD);
        if self.heap.max_heap_bytes != 0 {
            let remaining = self
                .heap
                .max_heap_bytes
                .saturating_sub(self.heap.allocated_bytes);
            let max_sandbox_threshold = (remaining / 128).clamp(512, 524_288);
            self.gc_threshold = self.gc_threshold.min(max_sandbox_threshold);
        }

        GcStats {
            live_objects,
            freed_objects,
            live_strings,
            freed_strings,
            freed_arrays,
            freed_overflow,
            total_runs: self.heap.total_gc_runs,
        }
    }
}

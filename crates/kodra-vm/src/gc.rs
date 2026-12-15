use crate::heap::{
    ArrayBufferData, ArrayHeader, BoundFnData, ClosureData, ClosureHeader, DataViewData, ErrorData,
    GeneratorData, GeneratorState, Heap, IterData, IterKind, MapData, ModuleNamespaceData,
    ObjKind, PromiseData, PromiseState, ProxyData, RegExpData, SetData, TypedArrayData,
    TypedArrayKind, UpvalueState, WeakMapData, WeakRefData, WeakSetData, FLAG_GC_FREE, NO_EXTRA,
    NO_OVERFLOW,
};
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
}

/// Reusable mark-sweep scratch state owned by `Heap` (default-empty on `Heap::new()`, zero cold startup cost).
#[derive(Default)]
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
}

impl GcScratch {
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
            for &v in &heap.arrays[idx] {
                self.mark_value(v);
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
                IterKind::Array(aid) => self.mark_array(heap, aid),
                IterKind::String(sid) => self.marked_strings.set(sid as usize),
                IterKind::Map(mid) => self.mark_map(heap, mid),
                IterKind::Set(sid) => self.mark_set(heap, sid),
                IterKind::Empty => {}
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
            if let Some(v) = g.pending_finally_err {
                self.mark_value(v);
            }
            if let Some(v) = g.pending_finally_ret {
                self.mark_value(v);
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
        }
    }

    fn trace_object(&mut self, heap: &Heap, oid: u32) {
        // SAFETY: `mark_obj` only pushes `oid < heap.objects.len()`.
        let obj = unsafe { *heap.objects.get_unchecked(oid as usize) };
        if (obj.flags & FLAG_GC_FREE) != 0 {
            return;
        }

        // Trace ONLY populated inline property slots `0..slot_len.min(INLINE_SLOTS)`:
        // dense Arrays/Dates/RegExps/Closures/Promises/Generators have `slot_len == 0` (skip all 6!),
        // and 2-field objects (`{ kind, value }`, `{ value, done }`) trace 2 instead of 6!
        let inline_n = (obj.slot_len as usize).min(crate::heap::INLINE_SLOTS);
        for i in 0..inline_n {
            self.mark_value(unsafe { *obj.inline_slots.get_unchecked(i) });
        }

        // Trace overflow property slots if allocated
        if obj.overflow != NO_OVERFLOW {
            let ov_idx = obj.overflow as usize;
            if self.marked_overflow.test_and_set(ov_idx) {
                for &v in &heap.overflow_slots[ov_idx] {
                    self.mark_value(v);
                }
            }
        }

        // Note: every `Shape.proto` in `heap.shapes` is already rooted via `root_protos()` in step 1,
        // so we skip per-object `heap.shapes.get(obj.shape).proto` lookups in the hot trace loop!

        // Trace kind-specific side table entry
        if obj.extra != NO_EXTRA {
            let extra = obj.extra;
            match obj.kind {
                ObjKind::Plain => {}
                ObjKind::Array => self.mark_array(heap, extra),
                ObjKind::Closure => self.mark_closure(heap, extra),
                ObjKind::NativeFn => self.marked_native_fns.set(extra as usize),
                ObjKind::BoundFn => self.mark_bound_fn(heap, extra),
                ObjKind::Map => self.mark_map(heap, extra),
                ObjKind::Set => self.mark_set(heap, extra),
                ObjKind::Date => self.marked_dates.set(extra as usize),
                ObjKind::RegExp => self.marked_regexps.set(extra as usize),
                ObjKind::Error => self.marked_errors.set(extra as usize),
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
            let _ = self.collect_garbage();
        }
    }

    /// Execute an exact iterative worklist mark-sweep collection over the arena heap.
    ///
    /// Safety: Refuses to collect while `self.jit_depth > 0 || self.native_depth > 0` because
    /// Cranelift JIT code and active native Rust frames may hold unrooted NaN-boxed `Value`s.
    pub fn collect_garbage(&mut self) -> GcStats {
        if !self.can_collect_garbage() {
            return GcStats::default();
        }
        // Return any unused pre-allocated JIT slab IDs back to `heap.free_objects` before marking/sweeping.
        if self.jit_free_buf_len > 0 {
            let n = self.jit_free_buf_len as usize;
            self.heap.free_objects.extend_from_slice(&self.jit_free_buf[..n]);
            self.jit_free_buf_len = 0;
        }
        let gc_started = std::time::Instant::now();

        let mut ms = std::mem::take(&mut self.heap.gc_scratch);
        ms.prepare(&self.heap);

        // --- 1. Root marking ---

        // String 0 is always the pinned empty string `""` (referenced directly as str_id 0).
        ms.marked_strings.set(0);
        // Pinned `0n` and `1n` BigInt singletons are always live.
        ms.marked_bigints.set(self.heap.bigint_zero_id as usize);
        ms.marked_bigints.set(self.heap.bigint_one_id as usize);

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

        // Global variable slots
        for &v in &self.global_slots {
            ms.mark_value(v);
        }

        // Live interpreter register stack
        let top = self.reg_top.min(self.regs.len());
        for &v in &self.regs[..top] {
            ms.mark_value(v);
        }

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

        // Open upvalues on the active register stack
        for &(stack_idx, uv_id) in &self.open_upvalues {
            ms.mark_upvalue(&self.heap, uv_id);
            if stack_idx < self.regs.len() {
                ms.mark_value(self.regs[stack_idx]);
            }
        }

        // Pending exception / finally error / finally return
        if let Some(v) = self.pending_finally_err {
            ms.mark_value(v);
        }
        if let Some(v) = self.pending_finally_ret {
            ms.mark_value(v);
        }
        if self.pending_exception_bits != 0 {
            ms.mark_value(Value::from_bits(self.pending_exception_bits));
        }

        // Initial built-in `[Symbol.iterator]` & generator `.next` snapshots used for fast-path override checks
        for v in [
            self.orig_array_iter,
            self.orig_string_iter,
            self.orig_map_iter,
            self.orig_set_iter,
            self.orig_iter_proto_iter,
            self.orig_gen_next,
        ]
        .into_iter()
        .flatten()
        {
            ms.mark_value(v);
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

        // Unique prototype objects pinned by ShapeTable entries (~35 unique protos vs 1,200+ shapes!)
        for proto in self.heap.shapes.root_protos() {
            if proto != INVALID_OBJ {
                ms.mark_obj(proto);
            }
        }

        // Prototype objects pinned by monomorphic & polymorphic PropIcs (also baked into JIT code)
        for ch in &self.program.chunks {
            for ic in &ch.prop_ics {
                if ic.proto_obj != INVALID_OBJ {
                    ms.mark_obj(ic.proto_obj);
                }
                for entry in &ic.entries {
                    if entry.proto_obj != INVALID_OBJ {
                        ms.mark_obj(entry.proto_obj);
                    }
                }
            }
        }

        // Accessor table entries (owner objects + getter/setter functions)
        if !self.heap.accessors.is_empty() {
            for (&(oid, _), acc) in &self.heap.accessors {
                ms.mark_obj(oid);
                if let Some(g) = acc.getter {
                    ms.mark_value(g);
                }
                if let Some(s) = acc.setter {
                    ms.mark_value(s);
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

        // --- 2. Iterative worklist mark phase + WeakMap ephemeron fixpoint ---
        ms.drain_worklists(&self.heap);
        if !ms.live_weak_maps.is_empty() {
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
                if !progressed {
                    break;
                }
                ms.drain_worklists(&self.heap);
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

        // --- 3. Sweep phase ---

        // Helper macro: word-at-a-time reverse sweep (64 slots/word, pushing highest indices first so
        // `free_list.pop()` hands out lowest arena IDs in STRICTLY ASCENDING sequential cache-hot order!).
        macro_rules! for_each_dead_slot {
            ($len:expr, $marked:expr, $free_list:expr, |$idx:ident| $body:block) => {{
                let n: usize = $len;
                if n > 0 {
                    let has_free = ms.was_free_tmp.populate_from_free_list($free_list, n);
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
            }};
        }

        // 3a. Objects arena: 64-object reverse word-at-a-time sweep with pre-reserved raw-pointer push
        // and sequential `dead_w == u64::MAX` fast path. Pushing high->low ensures `free_objects.pop()`
        // allocates in strictly ASCENDING sequential addresses (hardware stream prefetcher friendly +
        // compacts live working set into lowest cache-hot arena addresses!). ZERO bytes touched when freed == 0!
        let mut live_objects = 0usize;
        let mut freed_objects = 0usize;
        {
            let obj_n = self.heap.objects.len();
            if obj_n > 0 {
                let has_free = ms
                    .was_free_tmp
                    .populate_from_free_list(&self.heap.free_objects, obj_n);
                let words = obj_n.div_ceil(64);
                let m_ptr = ms.marked_objects.words.as_ptr();
                let f_ptr = ms.was_free_tmp.words.as_ptr();
                // Pass 1 (~0.5us in L1): count exact live & dead objects so we reserve `free_objects` ONCE
                // and skip touching `heap.objects` entirely when `freed_objects == 0`!
                for w in 0..words {
                    let marked_w = unsafe { *m_ptr.add(w) };
                    let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                    let valid_mask = if (w + 1) * 64 > obj_n {
                        (1u64 << (obj_n - w * 64)) - 1
                    } else {
                        u64::MAX
                    };
                    live_objects += (marked_w & !free_w & valid_mask).count_ones() as usize;
                    freed_objects += (!(marked_w | free_w) & valid_mask).count_ones() as usize;
                }
                if freed_objects > 0 {
                    let objects = self.heap.objects.as_mut_ptr();
                    let free_objects = &mut self.heap.free_objects;
                    free_objects.reserve(freed_objects);
                    let old_free_len = free_objects.len();
                    let mut dst = unsafe { free_objects.as_mut_ptr().add(old_free_len) };
                    for w in (0..words).rev() {
                        let marked_w = unsafe { *m_ptr.add(w) };
                        let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                        let valid_mask = if (w + 1) * 64 > obj_n {
                            (1u64 << (obj_n - w * 64)) - 1
                        } else {
                            u64::MAX
                        };
                        let mut dead_w = !(marked_w | free_w) & valid_mask;
                        if dead_w == u64::MAX {
                            let base = w << 6;
                            for k in (0..64usize).rev() {
                                unsafe {
                                    (*objects.add(base + k)).flags = FLAG_GC_FREE;
                                    *dst = (base + k) as u32;
                                    dst = dst.add(1);
                                }
                            }
                        } else {
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                let idx = (w << 6) | bit;
                                unsafe {
                                    (*objects.add(idx)).flags = FLAG_GC_FREE;
                                    *dst = idx as u32;
                                    dst = dst.add(1);
                                }
                                dead_w ^= 1u64 << bit;
                            }
                        }
                    }
                    unsafe {
                        free_objects.set_len(old_free_len + freed_objects);
                    }
                }
            }
        }
        debug_assert_eq!(live_objects + self.heap.free_objects.len(), self.heap.objects.len());

        // 3b. Strings & intern table: pre-reserve `free_strings`, reverse-push for ascending pop locality,
        // direct-remove `str_intern` when <= 32 internable strings died, and recycle demanded heap buffers.
        let mut live_strings = 0usize;
        let mut freed_strings = 0usize;
        let mut freed_internable_strings = 0usize;
        {
            let str_n = self.heap.strings.len();
            if str_n > 0 {
                let has_free = ms
                    .was_free_tmp
                    .populate_from_free_list(&self.heap.free_strings, str_n);
                let words = str_n.div_ceil(64);
                let m_ptr = ms.marked_strings.words.as_ptr();
                let f_ptr = ms.was_free_tmp.words.as_ptr();
                for w in 0..words {
                    let marked_w = unsafe { *m_ptr.add(w) };
                    let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                    let valid_mask = if (w + 1) * 64 > str_n {
                        (1u64 << (str_n - w * 64)) - 1
                    } else {
                        u64::MAX
                    };
                    live_strings += (marked_w & !free_w & valid_mask).count_ones() as usize;
                    freed_strings += (!(marked_w | free_w) & valid_mask).count_ones() as usize;
                }
                if freed_strings > 0 {
                    let str_atom_len = self.str_atom_cache.len();
                    let strings = &mut self.heap.strings;
                    let free_strings = &mut self.heap.free_strings;
                    let str_buf_pool = &mut self.heap.str_buf_pool;
                    let demand_mask = self.heap.str_pool_demand_mask;
                    let str_intern = &mut self.heap.str_intern;
                    // When only a handful of strings died (e.g. `12_map`: 2 dead out of 11,003),
                    // remove directly from `str_intern` BEFORE clearing the string -> 0 table scan!
                    let direct_prune = freed_strings <= 32;
                    free_strings.reserve(freed_strings);
                    let old_free_len = free_strings.len();
                    let mut dst = unsafe { free_strings.as_mut_ptr().add(old_free_len) };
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
                                let s = slot.as_str();
                                if s.len() <= crate::heap::STR_INTERN_MAX_LEN
                                    && str_intern.get(s) == Some(&(idx as u32))
                                {
                                    str_intern.remove(s);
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
                        free_strings.set_len(old_free_len + freed_strings);
                    }
                }
            }
        }
        if freed_internable_strings > 0 {
            self.heap
                .str_intern
                .retain(|_, &mut id| ms.marked_strings.get(id as usize));
        }
        if freed_strings > 0 {
            for bucket in &mut self.heap.str_l1 {
                let e0 = bucket[0];
                if e0 != 0 && !ms.marked_strings.get((e0 as u32) as usize) {
                    bucket[0] = 0;
                }
                let e1 = bucket[1];
                if e1 != 0 && !ms.marked_strings.get((e1 as u32) as usize) {
                    bucket[1] = 0;
                }
            }
            if !self.atom_str_cache.is_empty() {
                for slot in &mut self.atom_str_cache {
                    let sid = *slot;
                    if sid != u32::MAX && !ms.marked_strings.get(sid as usize) {
                        *slot = u32::MAX;
                    }
                }
            }
            if !self.const_cache.is_empty() {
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

        // 3c. Dense arrays & ArrayHeaders (pool small Vec<Value> buffers <= 64 cap -> ZERO malloc/free!)
        let mut freed_arrays = 0usize;
        let has_sparse = !self.heap.array_sparse_lengths.is_empty();
        for_each_dead_slot!(self.heap.arrays.len(), ms.marked_arrays, &self.heap.free_arrays, |i| {
            let arr = &mut self.heap.arrays[i];
            if arr.capacity() <= MAX_POOLED_VEC_CAP {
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
            &self.heap.free_overflow,
            |i| {
                let ov = &mut self.heap.overflow_slots[i];
                if ov.capacity() <= MAX_POOLED_VEC_CAP {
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

        // 3e. Closures
        for_each_dead_slot!(self.heap.closures.len(), ms.marked_closures, &self.heap.free_closures, |i| {
            self.heap.closures[i] = ClosureData {
                chunk_idx: 0,
                upvalues: Vec::new(),
                home_proto: INVALID_OBJ,
            };
            self.heap.closure_headers[i] = ClosureHeader {
                chunk_idx: 0,
                uv_len: 0,
                uv_ptr: std::ptr::null(),
            };
            self.heap.free_closures.push(i as u32);
        });

        // 3f. Upvalues
        for_each_dead_slot!(self.heap.upvalues.len(), ms.marked_upvalues, &self.heap.free_upvalues, |i| {
            self.heap.upvalues[i] = UpvalueState::Closed(Value::UNDEFINED);
            self.heap.free_upvalues.push(i as u32);
        });

        // 3g. Native functions
        for_each_dead_slot!(self.heap.native_fns.len(), ms.marked_native_fns, &self.heap.free_native_fns, |i| {
            self.heap.free_native_fns.push(i as u32);
        });

        // 3h. Bound functions
        for_each_dead_slot!(self.heap.bound_fns.len(), ms.marked_bound_fns, &self.heap.free_bound_fns, |i| {
            self.heap.bound_fns[i] = BoundFnData {
                target: INVALID_OBJ,
                bound_this: Value::UNDEFINED,
                bound_args: Vec::new(),
            };
            self.heap.free_bound_fns.push(i as u32);
        });

        // 3i. Maps
        for_each_dead_slot!(self.heap.maps.len(), ms.marked_maps, &self.heap.free_maps, |i| {
            self.heap.maps[i] = MapData::default();
            self.heap.free_maps.push(i as u32);
        });

        // 3j. Sets
        for_each_dead_slot!(self.heap.sets.len(), ms.marked_sets, &self.heap.free_sets, |i| {
            self.heap.sets[i] = SetData::default();
            self.heap.free_sets.push(i as u32);
        });

        // 3k. Dates
        for_each_dead_slot!(self.heap.dates.len(), ms.marked_dates, &self.heap.free_dates, |i| {
            self.heap.dates[i] = 0.0;
            self.heap.free_dates.push(i as u32);
        });

        // 3l. RegExps
        for_each_dead_slot!(self.heap.regexps.len(), ms.marked_regexps, &self.heap.free_regexps, |i| {
            self.heap.regexps[i] = RegExpData {
                pattern: Box::from(""),
                flags: Box::from(""),
                last_index: 0,
            };
            self.heap.free_regexps.push(i as u32);
        });

        // 3m. Errors
        for_each_dead_slot!(self.heap.errors.len(), ms.marked_errors, &self.heap.free_errors, |i| {
            self.heap.errors[i] = ErrorData::default();
            self.heap.free_errors.push(i as u32);
        });

        // 3n. Promises
        for_each_dead_slot!(self.heap.promises.len(), ms.marked_promises, &self.heap.free_promises, |i| {
            self.heap.promises[i] = PromiseData {
                state: PromiseState::Pending,
                result: Value::UNDEFINED,
                reactions: Vec::new(),
            };
            self.heap.free_promises.push(i as u32);
        });

        // 3o. Iterators
        for_each_dead_slot!(self.heap.iters.len(), ms.marked_iters, &self.heap.free_iters, |i| {
            self.heap.iters[i] = IterData {
                kind: IterKind::Empty,
                index: 0,
            };
            self.heap.free_iters.push(i as u32);
        });

        // 3p. Generators
        for_each_dead_slot!(self.heap.generators.len(), ms.marked_generators, &self.heap.free_generators, |i| {
            self.heap.generators[i] = GeneratorData::empty_completed();
            self.heap.free_generators.push(i as u32);
        });

        // 3q. BigInts
        let mut freed_bigints = 0usize;
        let bi_n = self.heap.bigints.len();
        if bi_n > 0 {
            if !self.heap.has_heap_bigints {
                // Fast POD sweep: every BigInt is inline (no Vec to drop), so scan ONLY the compact
                // mark BitSet with pre-reserved raw-pointer push & `u64::MAX` sequential fill!
                let has_free = ms
                    .was_free_tmp
                    .populate_from_free_list(&self.heap.free_bigints, bi_n);
                let words = bi_n.div_ceil(64);
                let m_ptr = ms.marked_bigints.words.as_ptr();
                let f_ptr = ms.was_free_tmp.words.as_ptr();
                for w in 0..words {
                    let marked_w = unsafe { *m_ptr.add(w) };
                    let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                    let valid_mask = if (w + 1) * 64 > bi_n {
                        (1u64 << (bi_n - w * 64)) - 1
                    } else {
                        u64::MAX
                    };
                    freed_bigints += (!(marked_w | free_w) & valid_mask).count_ones() as usize;
                }
                if freed_bigints > 0 {
                    let free_bigints = &mut self.heap.free_bigints;
                    free_bigints.reserve(freed_bigints);
                    let old_len = free_bigints.len();
                    let mut dst = unsafe { free_bigints.as_mut_ptr().add(old_len) };
                    for w in (0..words).rev() {
                        let marked_w = unsafe { *m_ptr.add(w) };
                        let free_w = if has_free { unsafe { *f_ptr.add(w) } } else { 0 };
                        let valid_mask = if (w + 1) * 64 > bi_n {
                            (1u64 << (bi_n - w * 64)) - 1
                        } else {
                            u64::MAX
                        };
                        let mut dead_w = !(marked_w | free_w) & valid_mask;
                        if dead_w == u64::MAX {
                            let base = w << 6;
                            for k in (0..64usize).rev() {
                                unsafe {
                                    *dst = (base + k) as u32;
                                    dst = dst.add(1);
                                }
                            }
                        } else {
                            while dead_w != 0 {
                                let bit = 63 - (dead_w.leading_zeros() as usize);
                                unsafe {
                                    *dst = ((w << 6) | bit) as u32;
                                    dst = dst.add(1);
                                }
                                dead_w ^= 1u64 << bit;
                            }
                        }
                    }
                    unsafe {
                        free_bigints.set_len(old_len + freed_bigints);
                    }
                }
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
        if freed_bigints > 0 {
            self.bigint_div_cache.bid = u32::MAX;
            if !self.const_cache.is_empty() {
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
            &self.heap.free_array_buffers,
            |i| {
                self.heap.array_buffers[i] = ArrayBufferData::default();
                self.heap.free_array_buffers.push(i as u32);
            }
        );

        // 3s. TypedArrays
        for_each_dead_slot!(
            self.heap.typed_arrays.len(),
            ms.marked_typed_arrays,
            &self.heap.free_typed_arrays,
            |i| {
                self.heap.typed_arrays[i] = TypedArrayData {
                    kind: TypedArrayKind::Uint8,
                    buffer_oid: INVALID_OBJ,
                    byte_offset: 0,
                    byte_length: Some(0),
                };
                self.heap.free_typed_arrays.push(i as u32);
            }
        );

        // 3t. DataViews
        for_each_dead_slot!(
            self.heap.data_views.len(),
            ms.marked_data_views,
            &self.heap.free_data_views,
            |i| {
                self.heap.data_views[i] = DataViewData {
                    buffer_oid: INVALID_OBJ,
                    byte_offset: 0,
                    byte_length: Some(0),
                };
                self.heap.free_data_views.push(i as u32);
            }
        );

        // 3u. Proxies
        for_each_dead_slot!(self.heap.proxies.len(), ms.marked_proxies, &self.heap.free_proxies, |i| {
            self.heap.proxies[i] = ProxyData {
                target: INVALID_OBJ,
                handler: INVALID_OBJ,
                revoked: true,
            };
            self.heap.free_proxies.push(i as u32);
        });

        // 3v. WeakMaps / WeakSets / WeakRefs / ModuleNamespaces
        for_each_dead_slot!(self.heap.weak_maps.len(), ms.marked_weak_maps, &self.heap.free_weak_maps, |i| {
            self.heap.weak_maps[i] = WeakMapData::default();
            self.heap.free_weak_maps.push(i as u32);
        });
        for_each_dead_slot!(self.heap.weak_sets.len(), ms.marked_weak_sets, &self.heap.free_weak_sets, |i| {
            self.heap.weak_sets[i] = WeakSetData::default();
            self.heap.free_weak_sets.push(i as u32);
        });
        for_each_dead_slot!(self.heap.weak_refs.len(), ms.marked_weak_refs, &self.heap.free_weak_refs, |i| {
            self.heap.weak_refs[i] = WeakRefData::default();
            self.heap.free_weak_refs.push(i as u32);
        });
        for_each_dead_slot!(
            self.heap.module_namespaces.len(),
            ms.marked_module_namespaces,
            &self.heap.free_module_namespaces,
            |i| {
                self.heap.module_namespaces[i] = ModuleNamespaceData::default();
                self.heap.free_module_namespaces.push(i as u32);
            }
        );

        // Return reusable scratch buffers to Heap for zero-alloc subsequent GC cycles.
        self.heap.gc_scratch = ms;

        // --- 4. Post-sweep bookkeeping & adaptive threshold ---
        let pause_us = gc_started.elapsed().as_micros() as u64;
        self.gc_total_pause_us = self.gc_total_pause_us.saturating_add(pause_us);
        if pause_us > self.gc_max_pause_us {
            self.gc_max_pause_us = pause_us;
        }
        self.sync_jit_ptrs();
        self.heap.alloc_since_gc = 0;
        self.heap.total_gc_runs += 1;
        self.heap.total_freed_objects += freed_objects;
        self.heap.total_freed_strings += freed_strings;
        let total_live = live_objects + live_strings;
        let total_freed = freed_objects + freed_strings;
        // High survival rate (> 80% live -> building a long-lived dataset): grow threshold 3x to avoid thrashing;
        // normal generational churn: 2x live set bounded by INITIAL_GC_THRESHOLD (~65k slots).
        let growth_mult = if total_freed * 4 < total_live { 3 } else { 2 };
        self.gc_threshold = (total_live * growth_mult).max(INITIAL_GC_THRESHOLD);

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

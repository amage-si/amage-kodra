use crate::heap::{
    ArrayBufferData, ArrayHeader, BoundFnData, ClosureData, ClosureHeader, DataViewData, ErrorData,
    GeneratorData, GeneratorState, Heap, IterData, IterKind, JsObject, MapData,
    ModuleNamespaceData, ObjKind, PromiseData, PromiseState, ProxyData, RegExpData, SetData,
    TypedArrayData, TypedArrayKind, UpvalueState, WeakMapData, WeakRefData, WeakSetData,
    FLAG_GC_FREE, FLAG_GC_MARK, NO_EXTRA, NO_OVERFLOW,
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
        for &id in free_list {
            self.set(id as usize);
        }
        true
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline(always)]
    fn set(&mut self, idx: usize) {
        if idx < self.len {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Marks `idx` and returns `true` iff it was in bounds and not previously marked.
    #[inline(always)]
    fn test_and_set(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        let word = &mut self.words[idx >> 6];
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
    acc_roots_tmp: Vec<(u32, Option<Value>, Option<Value>)>,
    wm_entries_tmp: Vec<(u64, Value)>,
}

impl GcScratch {
    fn prepare(&mut self, heap: &Heap) {
        self.obj_worklist.clear();
        if self.obj_worklist.capacity() < 256 {
            self.obj_worklist.reserve(256);
        }
        self.promise_worklist.clear();
        self.live_weak_maps.clear();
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
    fn mark_obj_in(objects: &mut [JsObject], obj_worklist: &mut Vec<u32>, oid: u32) {
        let idx = oid as usize;
        if idx >= objects.len() {
            return;
        }
        // SAFETY: checked `idx < objects.len()` above.
        let obj = unsafe { objects.get_unchecked_mut(idx) };
        let flags = obj.flags;
        if (flags & (FLAG_GC_FREE | FLAG_GC_MARK)) != 0 {
            return;
        }
        obj.flags = flags | FLAG_GC_MARK;
        obj_worklist.push(oid);
    }

    #[inline(always)]
    fn mark_obj(&mut self, heap: &mut Heap, oid: u32) {
        Self::mark_obj_in(&mut heap.objects, &mut self.obj_worklist, oid);
    }

    #[inline(always)]
    fn mark_value_in(&mut self, objects: &mut [JsObject], val: Value) {
        let bits = val.bits();
        // Single-compare fast reject for f64, i32, undefined, null, bool, and EMPTY!
        if bits < crate::value::TAG_STR {
            return;
        }
        let tag = bits & crate::value::TAG_MASK;
        let id = bits as u32;
        if tag == crate::value::TAG_OBJ {
            Self::mark_obj_in(objects, &mut self.obj_worklist, id);
        } else if tag == crate::value::TAG_STR {
            self.marked_strings.set(id as usize);
        } else if tag == crate::value::TAG_BIGINT {
            self.marked_bigints.set(id as usize);
        }
    }

    #[inline(always)]
    fn mark_value(&mut self, heap: &mut Heap, val: Value) {
        self.mark_value_in(&mut heap.objects, val);
    }

    #[inline(always)]
    fn mark_promise(&mut self, pid: u32) {
        if self.marked_promises.test_and_set(pid as usize) {
            self.promise_worklist.push(pid);
        }
    }

    #[inline]
    fn mark_upvalue(&mut self, heap: &mut Heap, uv_id: u32) {
        let idx = uv_id as usize;
        if self.marked_upvalues.test_and_set(idx) {
            if let UpvalueState::Closed(v) = heap.upvalues[idx] {
                self.mark_value(heap, v);
            }
        }
    }

    #[inline]
    fn mark_array(&mut self, heap: &mut Heap, aid: u32) {
        let idx = aid as usize;
        if self.marked_arrays.test_and_set(idx) {
            let objects = &mut heap.objects;
            for &v in &heap.arrays[idx] {
                self.mark_value_in(objects, v);
            }
        }
    }

    #[inline]
    fn mark_closure(&mut self, heap: &mut Heap, cid: u32) {
        let idx = cid as usize;
        if self.marked_closures.test_and_set(idx) {
            let home_proto = heap.closures[idx].home_proto;
            if home_proto != INVALID_OBJ {
                self.mark_obj(heap, home_proto);
            }
            let uv_len = heap.closures[idx].upvalues.len();
            for i in 0..uv_len {
                let uv_id = heap.closures[idx].upvalues[i];
                self.mark_upvalue(heap, uv_id);
            }
        }
    }

    #[inline]
    fn mark_bound_fn(&mut self, heap: &mut Heap, bid: u32) {
        let idx = bid as usize;
        if self.marked_bound_fns.test_and_set(idx) {
            let target = heap.bound_fns[idx].target;
            let bound_this = heap.bound_fns[idx].bound_this;
            if target != INVALID_OBJ {
                self.mark_obj(heap, target);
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
            self.mark_value(heap, bound_this);
            let arg_len = heap.bound_fns[idx].bound_args.len();
            for i in 0..arg_len {
                let v = heap.bound_fns[idx].bound_args[i];
                self.mark_value(heap, v);
            }
        }
    }

    #[inline]
    fn mark_map(&mut self, heap: &mut Heap, mid: u32) {
        let idx = mid as usize;
        if self.marked_maps.test_and_set(idx) {
            let objects = &mut heap.objects;
            for &(k, v) in &heap.maps[idx].entries {
                if k != Value::EMPTY {
                    self.mark_value_in(objects, k);
                    self.mark_value_in(objects, v);
                }
            }
        }
    }

    #[inline]
    fn mark_set(&mut self, heap: &mut Heap, sid: u32) {
        let idx = sid as usize;
        if self.marked_sets.test_and_set(idx) {
            let objects = &mut heap.objects;
            for &v in &heap.sets[idx].items {
                if v != Value::EMPTY {
                    self.mark_value_in(objects, v);
                }
            }
        }
    }

    #[inline]
    fn mark_iter(&mut self, heap: &mut Heap, iid: u32) {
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
    fn mark_generator(&mut self, heap: &mut Heap, gid: u32) {
        let idx = gid as usize;
        if self.marked_generators.test_and_set(idx) {
            let closure_obj = heap.generators[idx].closure_obj;
            let this_val = heap.generators[idx].this_val;
            let args_obj = heap.generators[idx].args_obj;
            let yield_star_iter = heap.generators[idx].yield_star_iter;
            let yield_star_next = heap.generators[idx].yield_star_next;
            let pending_finally_err = heap.generators[idx].pending_finally_err;
            let pending_finally_ret = heap.generators[idx].pending_finally_ret;
            if closure_obj != INVALID_OBJ {
                self.mark_obj(heap, closure_obj);
            }
            self.mark_value(heap, this_val);
            if let Some(aoid) = args_obj {
                self.mark_obj(heap, aoid);
            }
            if let Some(v) = yield_star_iter {
                self.mark_value(heap, v);
            }
            if let Some(v) = yield_star_next {
                self.mark_value(heap, v);
            }
            if let Some(v) = pending_finally_err {
                self.mark_value(heap, v);
            }
            if let Some(v) = pending_finally_ret {
                self.mark_value(heap, v);
            }
            if heap.generators[idx].state != GeneratorState::Executing {
                let reg_len = heap.generators[idx].saved_regs.len();
                for i in 0..reg_len {
                    let v = heap.generators[idx].saved_regs[i];
                    self.mark_value(heap, v);
                }
            }
            let arg_len = heap.generators[idx].saved_args.len();
            for i in 0..arg_len {
                let v = heap.generators[idx].saved_args[i];
                self.mark_value(heap, v);
            }
            let uv_len = heap.generators[idx].saved_upvalues.len();
            for i in 0..uv_len {
                let uv_id = heap.generators[idx].saved_upvalues[i].1;
                self.mark_upvalue(heap, uv_id);
            }
        }
    }

    fn trace_object(&mut self, heap: &mut Heap, oid: u32) {
        let obj = heap.objects[oid as usize];

        // Trace all 6 inline property slots
        for &v in &obj.inline_slots {
            self.mark_value(heap, v);
        }

        // Trace overflow property slots if allocated
        if obj.overflow != NO_OVERFLOW {
            let ov_idx = obj.overflow as usize;
            if self.marked_overflow.test_and_set(ov_idx) {
                let objects = &mut heap.objects;
                for &v in &heap.overflow_slots[ov_idx] {
                    self.mark_value_in(objects, v);
                }
            }
        }

        // Note: every `Shape.proto` in `heap.shapes.shapes` is already rooted in step 1,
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
                            self.mark_obj(heap, buf_oid);
                        }
                    }
                }
                ObjKind::DataView => {
                    if self.marked_data_views.test_and_set(extra as usize) {
                        let buf_oid = heap.data_views[extra as usize].buffer_oid;
                        if buf_oid != INVALID_OBJ {
                            self.mark_obj(heap, buf_oid);
                        }
                    }
                }
                ObjKind::Proxy => {
                    if self.marked_proxies.test_and_set(extra as usize) {
                        let p = heap.proxies[extra as usize];
                        if !p.revoked {
                            if p.target != INVALID_OBJ {
                                self.mark_obj(heap, p.target);
                            }
                            if p.handler != INVALID_OBJ {
                                self.mark_obj(heap, p.handler);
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
                        let len = heap.module_namespaces[extra as usize].live_bindings.len();
                        for i in 0..len {
                            let env_oid = heap.module_namespaces[extra as usize].live_bindings[i].1;
                            if env_oid != INVALID_OBJ {
                                self.mark_obj(heap, env_oid);
                            }
                        }
                    }
                }
            }
        }
    }

    fn trace_promise(&mut self, heap: &mut Heap, pid: u32) {
        let idx = pid as usize;
        let result = heap.promises[idx].result;
        self.mark_value(heap, result);
        let r_len = heap.promises[idx].reactions.len();
        for i in 0..r_len {
            let on_f = heap.promises[idx].reactions[i].on_fulfilled;
            let on_r = heap.promises[idx].reactions[i].on_rejected;
            let target_p = heap.promises[idx].reactions[i].target_promise;
            if let Some(v) = on_f {
                self.mark_value(heap, v);
            }
            if let Some(v) = on_r {
                self.mark_value(heap, v);
            }
            self.mark_promise(target_p);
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
                ms.mark_obj(&mut self.heap, proto);
            }
        }
        for proto in self.heap.typed_array_protos {
            if proto != INVALID_OBJ {
                ms.mark_obj(&mut self.heap, proto);
            }
        }
        // Module graph roots (cached namespaces, import.meta objects, module envs)
        ms.mod_roots_tmp.clear();
        ms.mod_roots_tmp.extend(self.module_state.gc_root_objects());
        for i in 0..ms.mod_roots_tmp.len() {
            let oid = ms.mod_roots_tmp[i];
            if oid != INVALID_OBJ {
                ms.mark_obj(&mut self.heap, oid);
            }
        }

        // Global variable slots
        for &v in &self.global_slots {
            ms.mark_value(&mut self.heap, v);
        }

        // Live interpreter register stack
        let top = self.reg_top.min(self.regs.len());
        for i in 0..top {
            let v = self.regs[i];
            ms.mark_value(&mut self.heap, v);
        }

        // Active call frames (`closure_obj`, `this_val`)
        for i in 0..self.active_frames.len() {
            let frame = self.active_frames[i];
            if frame.closure_obj != INVALID_OBJ {
                ms.mark_obj(&mut self.heap, frame.closure_obj);
            }
            ms.mark_value(&mut self.heap, frame.this_val);
        }

        // Temporary VM-owned roots (e.g. script return value across microtask drain, spread args)
        for i in 0..self.temp_roots.len() {
            let v = self.temp_roots[i];
            ms.mark_value(&mut self.heap, v);
        }

        // Open upvalues on the active register stack
        for i in 0..self.open_upvalues.len() {
            let (stack_idx, uv_id) = self.open_upvalues[i];
            ms.mark_upvalue(&mut self.heap, uv_id);
            if stack_idx < self.regs.len() {
                let v = self.regs[stack_idx];
                ms.mark_value(&mut self.heap, v);
            }
        }

        // Pending exception / finally error / finally return
        if let Some(v) = self.pending_finally_err {
            ms.mark_value(&mut self.heap, v);
        }
        if let Some(v) = self.pending_finally_ret {
            ms.mark_value(&mut self.heap, v);
        }
        if self.pending_exception_bits != 0 {
            ms.mark_value(&mut self.heap, Value::from_bits(self.pending_exception_bits));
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
            ms.mark_value(&mut self.heap, v);
        }

        // Queued microtasks and currently executing microtask target promises
        for task in &self.microtasks {
            ms.mark_value(&mut self.heap, task.callback);
            ms.mark_value(&mut self.heap, task.arg);
            ms.mark_promise(task.target_promise);
        }
        for i in 0..self.active_microtask_promises.len() {
            ms.mark_promise(self.active_microtask_promises[i]);
        }

        // Prototype objects pinned by ShapeTable entries
        let shapes_len = self.heap.shapes.shapes.len();
        for i in 0..shapes_len {
            let proto = self.heap.shapes.shapes[i].proto;
            if proto != INVALID_OBJ {
                ms.mark_obj(&mut self.heap, proto);
            }
        }

        // Prototype objects pinned by monomorphic & polymorphic PropIcs (also baked into JIT code)
        for ch in &self.program.chunks {
            for ic in &ch.prop_ics {
                if ic.proto_obj != INVALID_OBJ {
                    ms.mark_obj(&mut self.heap, ic.proto_obj);
                }
                for entry in &ic.entries {
                    if entry.proto_obj != INVALID_OBJ {
                        ms.mark_obj(&mut self.heap, entry.proto_obj);
                    }
                }
            }
        }

        // Accessor table entries (owner objects + getter/setter functions)
        if !self.heap.accessors.is_empty() {
            ms.acc_roots_tmp.clear();
            ms.acc_roots_tmp.extend(
                self.heap
                    .accessors
                    .iter()
                    .map(|(&(oid, _), acc)| (oid, acc.getter, acc.setter)),
            );
            for i in 0..ms.acc_roots_tmp.len() {
                let (oid, getter, setter) = ms.acc_roots_tmp[i];
                ms.mark_obj(&mut self.heap, oid);
                if let Some(g) = getter {
                    ms.mark_value(&mut self.heap, g);
                }
                if let Some(s) = setter {
                    ms.mark_value(&mut self.heap, s);
                }
            }
        }

        // --- 2. Iterative worklist mark phase + WeakMap ephemeron fixpoint ---
        while !ms.obj_worklist.is_empty() || !ms.promise_worklist.is_empty() {
            while let Some(oid) = ms.obj_worklist.pop() {
                ms.trace_object(&mut self.heap, oid);
            }
            while let Some(pid) = ms.promise_worklist.pop() {
                ms.trace_promise(&mut self.heap, pid);
            }
        }
        if !ms.live_weak_maps.is_empty() {
            loop {
                let mut progressed = false;
                let mut idx = 0usize;
                while idx < ms.live_weak_maps.len() {
                    let wmid = ms.live_weak_maps[idx] as usize;
                    idx += 1;
                    if self.heap.weak_maps[wmid].entries.is_empty() {
                        let kbits = self.heap.weak_maps[wmid].inline_key;
                        if kbits != 0 {
                            let val = self.heap.weak_maps[wmid].inline_val;
                            let k = Value::from_bits(kbits);
                            let key_live = if let Some(koid) = k.as_obj_id() {
                                (koid as usize) < self.heap.objects.len()
                                    && (self.heap.objects[koid as usize].flags & FLAG_GC_MARK) != 0
                            } else {
                                k.is_sym()
                            };
                            if key_live {
                                let before_o = ms.obj_worklist.len();
                                let before_p = ms.promise_worklist.len();
                                ms.mark_value(&mut self.heap, val);
                                if ms.obj_worklist.len() > before_o
                                    || ms.promise_worklist.len() > before_p
                                {
                                    progressed = true;
                                }
                            }
                        }
                        continue;
                    }
                    ms.wm_entries_tmp.clear();
                    ms.wm_entries_tmp.extend(
                        self.heap.weak_maps[wmid]
                            .entries
                            .iter()
                            .map(|(&k, &v)| (k, v)),
                    );
                    for j in 0..ms.wm_entries_tmp.len() {
                        let (kbits, val) = ms.wm_entries_tmp[j];
                        let k = Value::from_bits(kbits);
                        let key_live = if let Some(koid) = k.as_obj_id() {
                            (koid as usize) < self.heap.objects.len()
                                && (self.heap.objects[koid as usize].flags & FLAG_GC_MARK) != 0
                        } else {
                            k.is_sym()
                        };
                        if key_live {
                            let before_o = ms.obj_worklist.len();
                            let before_p = ms.promise_worklist.len();
                            ms.mark_value(&mut self.heap, val);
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
                while !ms.obj_worklist.is_empty() || !ms.promise_worklist.is_empty() {
                    while let Some(oid) = ms.obj_worklist.pop() {
                        ms.trace_object(&mut self.heap, oid);
                    }
                    while let Some(pid) = ms.promise_worklist.pop() {
                        ms.trace_promise(&mut self.heap, pid);
                    }
                }
            }
        }

        // Prune dead keys from live WeakMap/WeakSet and clear dead WeakRef targets BEFORE clearing mark bits!
        for &wmid in &ms.live_weak_maps {
            let objects = &self.heap.objects;
            let wm = &mut self.heap.weak_maps[wmid as usize];
            if wm.inline_key != 0 {
                let k = Value::from_bits(wm.inline_key);
                let live = if let Some(koid) = k.as_obj_id() {
                    (koid as usize) < objects.len()
                        && (objects[koid as usize].flags & FLAG_GC_MARK) != 0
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
                        (koid as usize) < objects.len()
                            && (objects[koid as usize].flags & FLAG_GC_MARK) != 0
                    } else {
                        k.is_sym()
                    }
                });
            }
        }
        for i in 0..self.heap.weak_sets.len() {
            if ms.marked_weak_sets.get(i) {
                let objects = &self.heap.objects;
                self.heap.weak_sets[i].items.retain(|&kbits| {
                    let k = Value::from_bits(kbits);
                    if let Some(koid) = k.as_obj_id() {
                        (koid as usize) < objects.len()
                            && (objects[koid as usize].flags & FLAG_GC_MARK) != 0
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
                        let live = (toid as usize) < self.heap.objects.len()
                            && (self.heap.objects[toid as usize].flags & FLAG_GC_MARK) != 0;
                        if !live {
                            self.heap.weak_refs[i].target = None;
                        }
                    }
                }
            }
        }

        // --- 3. Sweep phase ---

        // Helper macro: word-at-a-time (64 slots per cycle via TZCNT) sweep over any arena table!
        macro_rules! for_each_dead_slot {
            ($len:expr, $marked:expr, $free_list:expr, |$idx:ident| $body:block) => {{
                let n: usize = $len;
                if n > 0 {
                    let has_free = ms.was_free_tmp.populate_from_free_list($free_list, n);
                    let words = n.div_ceil(64);
                    for w in 0..words {
                        let marked_w = $marked.words.get(w).copied().unwrap_or(0);
                        let free_w = if has_free {
                            ms.was_free_tmp.words.get(w).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        let mut dead_w = !(marked_w | free_w);
                        if (w + 1) * 64 > n {
                            let rem = n - w * 64;
                            dead_w &= (1u64 << rem) - 1;
                        }
                        while dead_w != 0 {
                            let bit = dead_w.trailing_zeros() as usize;
                            let $idx = (w << 6) | bit;
                            $body
                            dead_w &= dead_w - 1;
                        }
                    }
                }
            }};
        }

        // 3a. Objects arena (64-byte JsObject slots, bounds-check-free split borrow)
        let mut live_objects = 0usize;
        let mut freed_objects = 0usize;
        {
            let objects = &mut self.heap.objects;
            let free_objects = &mut self.heap.free_objects;
            for (i, obj) in objects.iter_mut().enumerate() {
                let f = obj.flags;
                if (f & FLAG_GC_FREE) != 0 {
                    continue;
                }
                if (f & FLAG_GC_MARK) != 0 {
                    obj.flags = f & !FLAG_GC_MARK;
                    live_objects += 1;
                } else {
                    // Only set FLAG_GC_FREE (1 byte instead of 64 bytes!): `mark_obj` & sweep check
                    // `FLAG_GC_FREE` first, and `alloc_obj`/`alloc_literal_obj` overwrite all fields on reuse.
                    obj.flags = FLAG_GC_FREE;
                    free_objects.push(i as u32);
                    freed_objects += 1;
                }
            }
        }

        // 3b. Strings & intern table (prune dead entries from str_intern so it never dangles!)
        // Inline `JsStr` keys in `str_intern` incur ZERO `free()` during `retain`!
        self.heap
            .str_intern
            .retain(|_, &mut id| ms.marked_strings.get(id as usize));
        let mut live_strings = 0usize;
        let mut freed_strings = 0usize;
        {
            let str_n = self.heap.strings.len();
            if str_n > 0 {
                let has_free = ms
                    .was_free_tmp
                    .populate_from_free_list(&self.heap.free_strings, str_n);
                let words = str_n.div_ceil(64);
                let str_atom_len = self.str_atom_cache.len();
                for w in 0..words {
                    let marked_w = ms.marked_strings.words.get(w).copied().unwrap_or(0);
                    let free_w = if has_free {
                        ms.was_free_tmp.words.get(w).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    let valid_mask = if (w + 1) * 64 > str_n {
                        (1u64 << (str_n - w * 64)) - 1
                    } else {
                        u64::MAX
                    };
                    live_strings += (marked_w & valid_mask).count_ones() as usize;
                    let mut dead_w = !(marked_w | free_w) & valid_mask;
                    while dead_w != 0 {
                        let bit = dead_w.trailing_zeros() as usize;
                        let idx = (w << 6) | bit;
                        // Inline JsStr: resets 24B to EMPTY with ZERO `free()`; Heap JsStr: drops buffer cleanly.
                        self.heap.strings[idx].clear_for_gc();
                        self.heap.free_strings.push(idx as u32);
                        if idx < str_atom_len {
                            self.str_atom_cache[idx] = kodra_ast::Atom(u32::MAX);
                        }
                        freed_strings += 1;
                        dead_w &= dead_w - 1;
                    }
                }
            }
        }
        if freed_strings > 0 {
            for slot in &mut self.heap.str_l1 {
                let sid = *slot;
                if sid != u32::MAX && !ms.marked_strings.get(sid as usize) {
                    *slot = u32::MAX;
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
                // mark BitSet without touching a single cache line of `bigints`!
                for_each_dead_slot!(bi_n, ms.marked_bigints, &self.heap.free_bigints, |idx| {
                    self.heap.free_bigints.push(idx as u32);
                    freed_bigints += 1;
                });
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
        self.gc_threshold = ((live_objects + live_strings) * 2).max(INITIAL_GC_THRESHOLD);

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

use crate::heap::{
    ArrayBufferData, ArrayHeader, BoundFnData, ClosureData, ClosureHeader, DataViewData, ErrorData,
    GeneratorData, GeneratorState, Heap, IterData, IterKind, MapData, ModuleNamespaceData, ObjKind,
    PromiseData, PromiseState, ProxyData, RegExpData, SetData, TypedArrayData, TypedArrayKind,
    UpvalueState, WeakMapData, WeakRefData, WeakSetData, FLAG_GC_FREE, FLAG_GC_MARK, NO_EXTRA,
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

struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    #[inline]
    fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
        }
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

#[inline]
fn build_was_free(free_list: &[u32], len: usize) -> BitSet {
    if free_list.is_empty() {
        return BitSet::new(0);
    }
    let mut bs = BitSet::new(len);
    for &id in free_list {
        bs.set(id as usize);
    }
    bs
}

struct MarkState {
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
}

impl MarkState {
    fn new(heap: &Heap) -> Self {
        Self {
            obj_worklist: Vec::with_capacity(256),
            promise_worklist: Vec::new(),
            marked_strings: BitSet::new(heap.strings.len()),
            marked_arrays: BitSet::new(heap.arrays.len()),
            marked_overflow: BitSet::new(heap.overflow_slots.len()),
            marked_closures: BitSet::new(heap.closures.len()),
            marked_upvalues: BitSet::new(heap.upvalues.len()),
            marked_native_fns: BitSet::new(heap.native_fns.len()),
            marked_bound_fns: BitSet::new(heap.bound_fns.len()),
            marked_maps: BitSet::new(heap.maps.len()),
            marked_sets: BitSet::new(heap.sets.len()),
            marked_dates: BitSet::new(heap.dates.len()),
            marked_regexps: BitSet::new(heap.regexps.len()),
            marked_errors: BitSet::new(heap.errors.len()),
            marked_promises: BitSet::new(heap.promises.len()),
            marked_iters: BitSet::new(heap.iters.len()),
            marked_generators: BitSet::new(heap.generators.len()),
            marked_bigints: BitSet::new(heap.bigints.len()),
            marked_array_buffers: BitSet::new(heap.array_buffers.len()),
            marked_typed_arrays: BitSet::new(heap.typed_arrays.len()),
            marked_data_views: BitSet::new(heap.data_views.len()),
            marked_proxies: BitSet::new(heap.proxies.len()),
            marked_weak_maps: BitSet::new(heap.weak_maps.len()),
            marked_weak_sets: BitSet::new(heap.weak_sets.len()),
            marked_weak_refs: BitSet::new(heap.weak_refs.len()),
            marked_module_namespaces: BitSet::new(heap.module_namespaces.len()),
            live_weak_maps: Vec::new(),
        }
    }

    #[inline(always)]
    fn mark_obj(&mut self, heap: &mut Heap, oid: u32) {
        let idx = oid as usize;
        if idx >= heap.objects.len() {
            return;
        }
        let flags = heap.objects[idx].flags;
        if (flags & (FLAG_GC_FREE | FLAG_GC_MARK)) != 0 {
            return;
        }
        heap.objects[idx].flags = flags | FLAG_GC_MARK;
        self.obj_worklist.push(oid);
    }

    #[inline(always)]
    fn mark_value(&mut self, heap: &mut Heap, val: Value) {
        if let Some(oid) = val.as_obj_id() {
            self.mark_obj(heap, oid);
        } else if let Some(sid) = val.as_str_id() {
            self.marked_strings.set(sid as usize);
        } else if let Some(bid) = val.as_bigint_id() {
            self.marked_bigints.set(bid as usize);
        }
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
            let len = heap.arrays[idx].len();
            for i in 0..len {
                let v = heap.arrays[idx][i];
                self.mark_value(heap, v);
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
            let len = heap.maps[idx].entries.len();
            for i in 0..len {
                let (k, v) = heap.maps[idx].entries[i];
                if k != Value::EMPTY {
                    self.mark_value(heap, k);
                    self.mark_value(heap, v);
                }
            }
        }
    }

    #[inline]
    fn mark_set(&mut self, heap: &mut Heap, sid: u32) {
        let idx = sid as usize;
        if self.marked_sets.test_and_set(idx) {
            let len = heap.sets[idx].items.len();
            for i in 0..len {
                let v = heap.sets[idx].items[i];
                if v != Value::EMPTY {
                    self.mark_value(heap, v);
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
                let len = heap.overflow_slots[ov_idx].len();
                for i in 0..len {
                    let v = heap.overflow_slots[ov_idx][i];
                    self.mark_value(heap, v);
                }
            }
        }

        // Trace prototype referenced by object's Shape
        let proto = heap.shapes.get(obj.shape).proto;
        if proto != INVALID_OBJ {
            self.mark_obj(heap, proto);
        }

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
        let gc_started = std::time::Instant::now();

        let mut ms = MarkState::new(&self.heap);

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
        let mod_roots: Vec<u32> = self.module_state.gc_root_objects().collect();
        for oid in mod_roots {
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
            let acc_roots: Vec<(u32, Option<Value>, Option<Value>)> = self
                .heap
                .accessors
                .iter()
                .map(|(&(oid, _), acc)| (oid, acc.getter, acc.setter))
                .collect();
            for (oid, getter, setter) in acc_roots {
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
                    let entries: Vec<(u64, Value)> = self.heap.weak_maps[wmid]
                        .entries
                        .iter()
                        .map(|(&k, &v)| (k, v))
                        .collect();
                    for (kbits, val) in entries {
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

        // 3a. Objects arena (64-byte JsObject slots)
        let mut live_objects = 0usize;
        let mut freed_objects = 0usize;
        for i in 0..self.heap.objects.len() {
            let obj = &mut self.heap.objects[i];
            if (obj.flags & FLAG_GC_FREE) != 0 {
                continue;
            }
            if (obj.flags & FLAG_GC_MARK) != 0 {
                obj.flags &= !FLAG_GC_MARK;
                live_objects += 1;
            } else {
                // Only set FLAG_GC_FREE (1 byte instead of 64 bytes!): `mark_obj` & sweep check
                // `FLAG_GC_FREE` first, and `alloc_obj`/`alloc_literal_obj` overwrite all fields on reuse.
                obj.flags = FLAG_GC_FREE;
                self.heap.free_objects.push(i as u32);
                freed_objects += 1;
            }
        }

        // 3b. Strings & intern table (prune dead entries from str_intern so it never dangles!)
        self.heap
            .str_intern
            .retain(|_, &mut id| ms.marked_strings.get(id as usize));
        let mut live_strings = 0usize;
        let mut freed_strings = 0usize;
        let str_n = self.heap.strings.len();
        let was_free_str = build_was_free(&self.heap.free_strings, str_n);
        for i in 0..str_n {
            if ms.marked_strings.get(i) {
                live_strings += 1;
            } else if !was_free_str.get(i) {
                self.heap.strings[i] = Box::from("");
                self.heap.free_strings.push(i as u32);
                if i < self.str_atom_cache.len() {
                    self.str_atom_cache[i] = kodra_ast::Atom(u32::MAX);
                }
                freed_strings += 1;
            }
        }
        if freed_strings > 0 && !self.atom_str_cache.is_empty() {
            for slot in &mut self.atom_str_cache {
                let sid = *slot;
                if sid != u32::MAX && !ms.marked_strings.get(sid as usize) {
                    *slot = u32::MAX;
                }
            }
        }
        if freed_strings > 0 && !self.const_cache.is_empty() {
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

        // 3c. Dense arrays & ArrayHeaders
        let mut freed_arrays = 0usize;
        let arr_n = self.heap.arrays.len();
        let was_free_arr = build_was_free(&self.heap.free_arrays, arr_n);
        for i in 0..arr_n {
            if !ms.marked_arrays.get(i) && !was_free_arr.get(i) {
                self.heap.arrays[i] = Vec::new();
                self.heap.array_headers[i] = ArrayHeader {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                };
                if !self.heap.array_sparse_lengths.is_empty() {
                    self.heap.array_sparse_lengths.remove(&(i as u32));
                }
                self.heap.free_arrays.push(i as u32);
                freed_arrays += 1;
            }
        }

        // 3d. Overflow property slot vectors & headers
        let mut freed_overflow = 0usize;
        let ov_n = self.heap.overflow_slots.len();
        let was_free_ov = build_was_free(&self.heap.free_overflow, ov_n);
        for i in 0..ov_n {
            if !ms.marked_overflow.get(i) && !was_free_ov.get(i) {
                self.heap.overflow_slots[i] = Vec::new();
                self.heap.overflow_headers[i] = ArrayHeader {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                };
                self.heap.free_overflow.push(i as u32);
                freed_overflow += 1;
            }
        }

        // 3e. Closures
        let n = self.heap.closures.len();
        let was_free = build_was_free(&self.heap.free_closures, n);
        for i in 0..n {
            if !ms.marked_closures.get(i) && !was_free.get(i) {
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
            }
        }

        // 3f. Upvalues
        let n = self.heap.upvalues.len();
        let was_free = build_was_free(&self.heap.free_upvalues, n);
        for i in 0..n {
            if !ms.marked_upvalues.get(i) && !was_free.get(i) {
                self.heap.upvalues[i] = UpvalueState::Closed(Value::UNDEFINED);
                self.heap.free_upvalues.push(i as u32);
            }
        }

        // 3g. Native functions
        let n = self.heap.native_fns.len();
        let was_free = build_was_free(&self.heap.free_native_fns, n);
        for i in 0..n {
            if !ms.marked_native_fns.get(i) && !was_free.get(i) {
                self.heap.free_native_fns.push(i as u32);
            }
        }

        // 3h. Bound functions
        let n = self.heap.bound_fns.len();
        let was_free = build_was_free(&self.heap.free_bound_fns, n);
        for i in 0..n {
            if !ms.marked_bound_fns.get(i) && !was_free.get(i) {
                self.heap.bound_fns[i] = BoundFnData {
                    target: INVALID_OBJ,
                    bound_this: Value::UNDEFINED,
                    bound_args: Vec::new(),
                };
                self.heap.free_bound_fns.push(i as u32);
            }
        }

        // 3i. Maps
        let n = self.heap.maps.len();
        let was_free = build_was_free(&self.heap.free_maps, n);
        for i in 0..n {
            if !ms.marked_maps.get(i) && !was_free.get(i) {
                self.heap.maps[i] = MapData::default();
                self.heap.free_maps.push(i as u32);
            }
        }

        // 3j. Sets
        let n = self.heap.sets.len();
        let was_free = build_was_free(&self.heap.free_sets, n);
        for i in 0..n {
            if !ms.marked_sets.get(i) && !was_free.get(i) {
                self.heap.sets[i] = SetData::default();
                self.heap.free_sets.push(i as u32);
            }
        }

        // 3k. Dates
        let n = self.heap.dates.len();
        let was_free = build_was_free(&self.heap.free_dates, n);
        for i in 0..n {
            if !ms.marked_dates.get(i) && !was_free.get(i) {
                self.heap.dates[i] = 0.0;
                self.heap.free_dates.push(i as u32);
            }
        }

        // 3l. RegExps
        let n = self.heap.regexps.len();
        let was_free = build_was_free(&self.heap.free_regexps, n);
        for i in 0..n {
            if !ms.marked_regexps.get(i) && !was_free.get(i) {
                self.heap.regexps[i] = RegExpData {
                    pattern: Box::from(""),
                    flags: Box::from(""),
                    last_index: 0,
                };
                self.heap.free_regexps.push(i as u32);
            }
        }

        // 3m. Errors
        let n = self.heap.errors.len();
        let was_free = build_was_free(&self.heap.free_errors, n);
        for i in 0..n {
            if !ms.marked_errors.get(i) && !was_free.get(i) {
                self.heap.errors[i] = ErrorData::default();
                self.heap.free_errors.push(i as u32);
            }
        }

        // 3n. Promises
        let n = self.heap.promises.len();
        let was_free = build_was_free(&self.heap.free_promises, n);
        for i in 0..n {
            if !ms.marked_promises.get(i) && !was_free.get(i) {
                self.heap.promises[i] = PromiseData {
                    state: PromiseState::Pending,
                    result: Value::UNDEFINED,
                    reactions: Vec::new(),
                };
                self.heap.free_promises.push(i as u32);
            }
        }

        // 3o. Iterators
        let n = self.heap.iters.len();
        let was_free = build_was_free(&self.heap.free_iters, n);
        for i in 0..n {
            if !ms.marked_iters.get(i) && !was_free.get(i) {
                self.heap.iters[i] = IterData {
                    kind: IterKind::Empty,
                    index: 0,
                };
                self.heap.free_iters.push(i as u32);
            }
        }

        // 3p. Generators
        let n = self.heap.generators.len();
        let was_free = build_was_free(&self.heap.free_generators, n);
        for i in 0..n {
            if !ms.marked_generators.get(i) && !was_free.get(i) {
                self.heap.generators[i] = GeneratorData::empty_completed();
                self.heap.free_generators.push(i as u32);
            }
        }

        // 3q. BigInts
        let mut freed_bigints = 0usize;
        let n = self.heap.bigints.len();
        let was_free = build_was_free(&self.heap.free_bigints, n);
        if !self.heap.has_heap_bigints {
            // Fast POD sweep: every BigInt is inline (no Vec to drop), so scan ONLY the compact
            // 8 KiB mark BitSet without touching a single cache line of the multi-MB `bigints` array!
            let words = n.div_ceil(64);
            for w in 0..words {
                let marked_w = ms.marked_bigints.words.get(w).copied().unwrap_or(0);
                let free_w = was_free.words.get(w).copied().unwrap_or(0);
                let mut dead_w = !(marked_w | free_w);
                if (w + 1) * 64 > n {
                    let rem = n - w * 64;
                    dead_w &= (1u64 << rem) - 1;
                }
                while dead_w != 0 {
                    let bit = dead_w.trailing_zeros() as usize;
                    let idx = (w << 6) | bit;
                    self.heap.free_bigints.push(idx as u32);
                    freed_bigints += 1;
                    dead_w &= dead_w - 1;
                }
            }
        } else {
            let mut any_live_heap = false;
            for i in 0..n {
                if !ms.marked_bigints.get(i) && !was_free.get(i) {
                    self.heap.bigints[i].clear_for_gc();
                    self.heap.free_bigints.push(i as u32);
                    freed_bigints += 1;
                } else if ms.marked_bigints.get(i) && self.heap.bigints[i].is_heap_allocated() {
                    any_live_heap = true;
                }
            }
            self.heap.has_heap_bigints = any_live_heap;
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
        let n = self.heap.array_buffers.len();
        let was_free = build_was_free(&self.heap.free_array_buffers, n);
        for i in 0..n {
            if !ms.marked_array_buffers.get(i) && !was_free.get(i) {
                self.heap.array_buffers[i] = ArrayBufferData::default();
                self.heap.free_array_buffers.push(i as u32);
            }
        }

        // 3s. TypedArrays
        let n = self.heap.typed_arrays.len();
        let was_free = build_was_free(&self.heap.free_typed_arrays, n);
        for i in 0..n {
            if !ms.marked_typed_arrays.get(i) && !was_free.get(i) {
                self.heap.typed_arrays[i] = TypedArrayData {
                    kind: TypedArrayKind::Uint8,
                    buffer_oid: INVALID_OBJ,
                    byte_offset: 0,
                    byte_length: Some(0),
                };
                self.heap.free_typed_arrays.push(i as u32);
            }
        }

        // 3t. DataViews
        let n = self.heap.data_views.len();
        let was_free = build_was_free(&self.heap.free_data_views, n);
        for i in 0..n {
            if !ms.marked_data_views.get(i) && !was_free.get(i) {
                self.heap.data_views[i] = DataViewData {
                    buffer_oid: INVALID_OBJ,
                    byte_offset: 0,
                    byte_length: Some(0),
                };
                self.heap.free_data_views.push(i as u32);
            }
        }

        // 3u. Proxies
        let n = self.heap.proxies.len();
        let was_free = build_was_free(&self.heap.free_proxies, n);
        for i in 0..n {
            if !ms.marked_proxies.get(i) && !was_free.get(i) {
                self.heap.proxies[i] = ProxyData {
                    target: INVALID_OBJ,
                    handler: INVALID_OBJ,
                    revoked: true,
                };
                self.heap.free_proxies.push(i as u32);
            }
        }

        // 3v. WeakMaps / WeakSets / WeakRefs / ModuleNamespaces
        let n = self.heap.weak_maps.len();
        let was_free = build_was_free(&self.heap.free_weak_maps, n);
        for i in 0..n {
            if !ms.marked_weak_maps.get(i) && !was_free.get(i) {
                self.heap.weak_maps[i] = WeakMapData::default();
                self.heap.free_weak_maps.push(i as u32);
            }
        }
        let n = self.heap.weak_sets.len();
        let was_free = build_was_free(&self.heap.free_weak_sets, n);
        for i in 0..n {
            if !ms.marked_weak_sets.get(i) && !was_free.get(i) {
                self.heap.weak_sets[i] = WeakSetData::default();
                self.heap.free_weak_sets.push(i as u32);
            }
        }
        let n = self.heap.weak_refs.len();
        let was_free = build_was_free(&self.heap.free_weak_refs, n);
        for i in 0..n {
            if !ms.marked_weak_refs.get(i) && !was_free.get(i) {
                self.heap.weak_refs[i] = WeakRefData::default();
                self.heap.free_weak_refs.push(i as u32);
            }
        }
        let n = self.heap.module_namespaces.len();
        let was_free = build_was_free(&self.heap.free_module_namespaces, n);
        for i in 0..n {
            if !ms.marked_module_namespaces.get(i) && !was_free.get(i) {
                self.heap.module_namespaces[i] = ModuleNamespaceData::default();
                self.heap.free_module_namespaces.push(i as u32);
            }
        }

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

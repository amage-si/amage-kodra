use kodra_ast::atoms;
use kodra_diag::JitTier;
use kodra_vm::heap::{JsObject, ObjectsArena, OBJECTS_ARENA_FIXED_CAP};
use kodra_vm::{
    prop_stub_index, GenJitFn, JitBackend, JitCompileOutcome, JitFn, ObjKind, SandboxConfig,
    TerminationReason, Value, Vm, PROP_STUB_CACHE_LEN, PROP_STUB_CACHE_MASK, PROP_STUB_MISSING,
};

// ============================================================================
// 1. Fixed Mmap ObjectsArena: Pointer Stability Across 100k+ Allocations
// ============================================================================

#[test]
fn objects_arena_fixed_mmap_ptr_stability_100k() {
    let mut vm = Vm::new();

    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        assert!(
            vm.heap.objects.is_fixed_mmap(),
            "64-bit Unix VM must start in fixed mmap ObjectsArena mode"
        );
        assert!(vm.objects_ptr_fixed);
        assert_eq!(vm.heap.objects.capacity(), OBJECTS_ARENA_FIXED_CAP);
    }

    let initial_ptr = vm.heap.objects.as_ptr();
    assert_eq!(vm.objects_ptr, initial_ptr);

    // Direct arena allocation of 60,000 objects must never relocate `objects_ptr`.
    let mut ids = Vec::with_capacity(60_000);
    for _ in 0..60_000 {
        ids.push(vm.heap.alloc_plain_obj());
    }
    assert_eq!(vm.heap.objects.as_ptr(), initial_ptr);

    // Refill JIT object slab and sync pointers — base pointer stays identical.
    let slab_len = vm.refill_jit_obj_slab();
    assert_eq!(slab_len, 256);
    assert_eq!(vm.heap.objects.as_ptr(), initial_ptr);
    assert_eq!(vm.objects_ptr, initial_ptr);
    assert_eq!(vm.objects_ptr_fixed, vm.heap.objects.is_fixed_mmap());

    // Allocate 110,000 live rooted objects from JS so arena grows well past 100,000 slots.
    let res = vm
        .eval(
            r#"
            const keep = [];
            for (let i = 0; i < 110000; i++) {
                keep.push({ a: i, b: i + 1 });
            }
            globalThis.__keep100k = keep;
            keep[0].a + keep[109999].b
            "#,
        )
        .expect("110k object allocation eval must succeed");
    assert_eq!(res.as_int(), Some(110_000));
    assert!(
        vm.heap.objects.len() >= 110_000,
        "expected >= 110k object slots, got {}",
        vm.heap.objects.len()
    );
    assert_eq!(
        vm.heap.objects.as_ptr(),
        initial_ptr,
        "fixed mmap ObjectsArena pointer MUST NOT move across 120k+ allocations"
    );
    vm.sync_jit_ptrs();
    assert_eq!(vm.objects_ptr, initial_ptr);
    #[cfg(all(unix, target_pointer_width = "64"))]
    assert!(vm.objects_ptr_fixed);
}

// ============================================================================
// 2. ObjectsArena Clone, Methods & Small-Cap Fallback Migration to Vec
// ============================================================================

#[test]
fn objects_arena_clone_and_small_cap_fallback_migration() {
    let mut arena = ObjectsArena::with_fixed_cap(64);
    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        assert!(arena.is_fixed_mmap());
        assert_eq!(arena.capacity(), 64);
    }

    let initial_ptr = arena.as_ptr();
    for i in 0..64u32 {
        arena.push(JsObject::new(i, ObjKind::Plain, i * 10));
    }
    assert_eq!(arena.len(), 64);
    assert_eq!(arena.as_ptr(), initial_ptr);

    // Clone while backed by mmap produces an independent mapping with identical contents.
    let cloned = arena.clone();
    assert_eq!(cloned.len(), 64);
    assert_ne!(cloned.as_ptr(), arena.as_ptr());
    assert_eq!(cloned.is_fixed_mmap(), arena.is_fixed_mmap());
    for i in 0..64 {
        assert_eq!(cloned[i].shape, i as u32);
        assert_eq!(cloned[i].extra, (i as u32) * 10);
    }

    // Exceeding the 64-slot fixed reservation seamlessly migrates to Vec fallback!
    for i in 64..200u32 {
        arena.push(JsObject::new(i, ObjKind::Array, i * 10));
    }
    assert!(!arena.is_fixed_mmap(), "exceeding fixed cap must flip to Vec fallback");
    assert_eq!(arena.len(), 200);
    assert!(arena.capacity() >= 200);
    for i in 0..200 {
        assert_eq!(arena[i].shape, i as u32);
        assert_eq!(arena[i].extra, (i as u32) * 10);
        assert_eq!(
            arena[i].kind,
            if i < 64 { ObjKind::Plain } else { ObjKind::Array }
        );
    }

    // Pop, truncate, to_vec, extend_from_slice, reset_from_slice, clear, Clone in Vec mode.
    let popped = arena.pop().unwrap();
    assert_eq!(popped.shape, 199);
    arena.truncate(100);
    assert_eq!(arena.len(), 100);
    let snap = arena.to_vec();
    assert_eq!(snap.len(), 100);
    let cloned_vec = arena.clone();
    assert!(!cloned_vec.is_fixed_mmap());
    assert_eq!(cloned_vec.len(), 100);
    arena.clear();
    assert!(arena.is_empty());
    arena.reset_from_slice(&snap);
    assert_eq!(arena.len(), 100);
    assert_eq!(arena[99].shape, 99);

    // Live VM migration from small-cap fixed mmap flips `vm.objects_ptr_fixed` to `false`.
    let mut vm = Vm::new();
    let existing = vm.heap.objects.to_vec();
    let small_cap = existing.len() + 16;
    let mut small_arena = ObjectsArena::with_fixed_cap(small_cap);
    small_arena.extend_from_slice(&existing);
    vm.heap.objects = small_arena;
    vm.sync_jit_ptrs();
    #[cfg(all(unix, target_pointer_width = "64"))]
    assert!(vm.objects_ptr_fixed);

    let sum = vm
        .eval(
            r#"
            const arr = [];
            for (let i = 0; i < 128; i++) arr.push({ v: i });
            arr.reduce((a, b) => a + b.v, 0)
            "#,
        )
        .expect("VM must survive fixed-cap migration seamlessly");
    assert_eq!(sum.as_int(), Some(128 * 127 / 2));
    vm.sync_jit_ptrs();
    assert!(
        !vm.objects_ptr_fixed,
        "VM must flip objects_ptr_fixed=false after migrating past fixed cap"
    );
    assert_eq!(vm.objects_ptr, vm.heap.objects.as_ptr());
}

// ============================================================================
// 3. BaseRuntimeImage & RequestCheckpoint Preserve Fixed Mmap Pointer
// ============================================================================

#[test]
fn objects_arena_base_image_and_request_checkpoint_preserve_fixed_ptr() {
    let mut base_vm = Vm::new();
    base_vm
        .eval(
            r#"
            globalThis.reqCount = 0;
            globalThis.symKey = Symbol.for("v082.base.key");
            globalThis.baseObj = {};
            Object.defineProperty(globalThis.baseObj, "fixed", {
                value: 42,
                writable: false,
                enumerable: false,
                configurable: false,
            });
            "#,
        )
        .expect("bootstrap eval");

    let img = base_vm.capture_base_image();
    let mut vm = Vm::from_base_image(&img);

    #[cfg(all(unix, target_pointer_width = "64"))]
    {
        assert!(vm.heap.objects.is_fixed_mmap());
        assert!(vm.objects_ptr_fixed);
        assert_ne!(
            vm.heap.objects.as_ptr(),
            base_vm.heap.objects.as_ptr(),
            "hydrated VM must own its own independent fixed mmap arena"
        );
    }

    let ckpt = vm.capture_request_checkpoint();
    let fixed_ptr = vm.heap.objects.as_ptr();

    for round in 0..3 {
        let out = vm
            .eval(
                r#"
                globalThis.reqCount += 1;
                const trash = [];
                for (let i = 0; i < 3000; i++) {
                    const o = { k: i };
                    Object.defineProperty(o, "ro", { value: i * 2, writable: false });
                    trash.push(o);
                }
                const rj = JSON.rawJSON("12345");
                const p = Promise.resolve(7).then(x => x + 1);
                const symOk = Symbol.keyFor(globalThis.symKey) === "v082.base.key";
                const desc = Object.getOwnPropertyDescriptor(globalThis.baseObj, "fixed");
                [
                    globalThis.reqCount,
                    desc.value,
                    desc.writable,
                    JSON.isRawJSON(rj),
                    symOk,
                    trash[2999].ro,
                    typeof p.then,
                ].join(",")
                "#,
            )
            .expect("request eval");
        assert_eq!(
            vm.val_to_rust_string(out),
            "1,42,false,true,true,5998,function",
            "round {round} must see clean checkpoint state"
        );
        if round == 1 {
            // Exercise checkpoint restore after GC ran inside a request.
            vm.collect_garbage();
        }
        vm.restore_request_checkpoint(&ckpt);
        assert_eq!(
            vm.heap.objects.as_ptr(),
            fixed_ptr,
            "restore_request_checkpoint must preserve the live VM's fixed mmap pointer"
        );
        assert_eq!(vm.objects_ptr, fixed_ptr);
        #[cfg(all(unix, target_pointer_width = "64"))]
        assert!(vm.objects_ptr_fixed);
    }
}

// ============================================================================
// 4. Sandbox `max_heap_bytes` Enforcement Under 256 MiB Fixed Virtual Arena
// ============================================================================

#[test]
fn objects_arena_max_heap_bytes_2mib_enforced_despite_256mib_va() {
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_heap_bytes: Some(2 * 1024 * 1024), // 2 MiB
        ..SandboxConfig::default()
    });

    #[cfg(all(unix, target_pointer_width = "64"))]
    assert_eq!(vm.heap.objects.capacity(), OBJECTS_ARENA_FIXED_CAP);

    // Small allocation must succeed (256 MiB VA reservation must NOT count as physical memory!).
    let ok = vm
        .eval(
            r#"
            let s = 0;
            for (let i = 0; i < 200; i++) s += ({ a: i }).a;
            s
            "#,
        )
        .expect("small script must succeed within 2 MiB max_heap_bytes");
    assert_eq!(ok.as_int(), Some(19_900));

    // Retaining 100,000 objects (> 6.4 MiB live JsObjects) MUST trigger OutOfMemory!
    let err = vm
        .eval(
            r#"
            const hold = [];
            for (let i = 0; i < 100000; i++) {
                hold.push({ a: i, b: i + 1, c: i + 2 });
            }
            hold.length
            "#,
        )
        .expect_err("retaining >2 MiB of live objects must trigger OutOfMemory");
    assert!(
        matches!(err.termination, Some(TerminationReason::OutOfMemory { .. })),
        "expected TerminationReason::OutOfMemory, got: {:?}",
        err.termination
    );
}

// ============================================================================
// 5. Pre-Cached Internal Stores & `str_atom_cache` Under GC Stress
// ============================================================================

#[test]
fn precached_internal_stores_and_str_atom_cache_under_gc_stress() {
    let mut vm = Vm::new();

    // First phase: populate dynamic string keys in `str_atom_cache`, property descriptors,
    // boxed primitives, iterators, JSON.rawJSON, Symbol.for, and Promises.
    let r1 = vm
        .eval(
            r#"
            const obj = {};
            for (let i = 0; i < 500; i++) {
                const k = "ephemeral_key_" + i + "_suffix_longer_than_24_bytes";
                obj[k] = i;
            }
            let hits = 0;
            for (let i = 0; i < 500; i++) {
                const k = "ephemeral_key_" + i + "_suffix_longer_than_24_bytes";
                if (Object.prototype.hasOwnProperty.call(obj, k) && (k in obj) && obj[k] === i) {
                    hits++;
                }
            }
            // Define non-default property metadata + key order conversion (data -> accessor -> data)
            const meta = { a: 1, b: 2, c: 3 };
            Object.defineProperty(meta, "b", {
                get() { return 20; },
                enumerable: true,
                configurable: true,
            });
            Object.defineProperty(meta, "hidden", {
                value: 99,
                writable: false,
                enumerable: false,
                configurable: true,
            });
            const keysOrder = Object.keys(meta).join(":");
            const descHidden = Object.getOwnPropertyDescriptor(meta, "hidden");
            const boxed = new Number(123);
            const raw = JSON.rawJSON("987654321");
            const sym = Symbol.for("v082.gc.sym");
            const tag = Object.prototype.toString.call(new Map());
            const iterVals = [...[10, 20, 30].values()].join("+");
            [
                hits,
                keysOrder,
                meta.b,
                descHidden.value,
                descHidden.enumerable,
                JSON.stringify({ n: boxed, r: raw }),
                Symbol.keyFor(sym),
                tag,
                iterVals,
            ].join("|")
            "#,
        )
        .expect("phase 1 eval");

    assert_eq!(
        vm.val_to_rust_string(r1),
        "500|a:b:c|20|99|false|{\"n\":123,\"r\":987654321}|v082.gc.sym|[object Map]|10+20+30"
    );

    // Force GC so ephemeral long string slots are swept and their `str_atom_cache` entries invalidated!
    vm.collect_garbage();

    // Phase 2: allocate BRAND NEW dynamic strings that reuse swept string IDs and verify
    // `str_atom_cache` NEVER returns a stale atom from phase 1!
    let r2 = vm
        .eval(
            r#"
            const obj2 = {};
            for (let i = 0; i < 500; i++) {
                const k = "reused_slot_key_" + i + "_different_content_over_24b";
                obj2[k] = i * 3;
            }
            let ok = 0;
            for (let i = 0; i < 500; i++) {
                const k = "reused_slot_key_" + i + "_different_content_over_24b";
                const old = "ephemeral_key_" + i + "_suffix_longer_than_24_bytes";
                if (
                    Object.hasOwn(obj2, k)
                    && !Object.hasOwn(obj2, old)
                    && Reflect.get(obj2, k) === i * 3
                    && (k in obj2)
                    && !(old in obj2)
                ) {
                    ok++;
                }
            }
            // Delete half via dynamic string keys and re-check
            for (let i = 0; i < 250; i++) {
                const k = "reused_slot_key_" + i + "_different_content_over_24b";
                delete obj2[k];
            }
            let remain = 0;
            for (let i = 0; i < 500; i++) {
                const k = "reused_slot_key_" + i + "_different_content_over_24b";
                if (Object.hasOwn(obj2, k)) remain++;
            }
            ok + ":" + remain + ":" + (Symbol.keyFor(Symbol.for("v082.gc.sym")) === "v082.gc.sym")
            "#,
        )
        .expect("phase 2 eval");
    assert_eq!(vm.val_to_rust_string(r2), "500:250:true");

    // Repeated GC + dynamic property stress loop
    for iter in 0..4 {
        let v = vm
            .eval(
                r#"
                const m = new Map();
                const s = new Set();
                const o = {};
                for (let i = 0; i < 300; i++) {
                    const k = "dyn_" + i + "_long_string_payload_for_gc_churn";
                    o[k] = i;
                    m.set(k, i);
                    s.add(k);
                }
                let total = 0;
                for (let i = 0; i < 300; i++) {
                    const k = "dyn_" + i + "_long_string_payload_for_gc_churn";
                    if (s.has(k) && m.get(k) === o[k]) total += o[k];
                }
                total
                "#,
            )
            .expect("gc stress iteration");
        assert_eq!(v.as_int(), Some(300 * 299 / 2), "iteration {iter}");
        vm.collect_garbage();
    }
}

// ============================================================================
// 6. PropStubCache 4096+ Entries With >3,000 Distinct Shapes
// ============================================================================

#[test]
fn prop_stub_cache_4096_with_3500_distinct_shapes() {
    assert!(
        PROP_STUB_CACHE_LEN >= 4096,
        "PROP_STUB_CACHE_LEN must be >= 4096, got {PROP_STUB_CACHE_LEN}"
    );
    assert_eq!(PROP_STUB_CACHE_MASK, PROP_STUB_CACHE_LEN - 1);
    assert!(PROP_STUB_CACHE_LEN.is_power_of_two());

    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const objs = [];
            // Build 3,500 distinct shapes (each has unique property `u{i}` plus shared `target`).
            for (let i = 0; i < 3500; i++) {
                const o = {};
                o["u" + i] = i;
                o.target = i * 2 + 1;
                objs.push(o);
            }
            function readTarget(o) {
                return o.target;
            }
            function readMissing(o) {
                return o.definitelyAbsentProp;
            }
            let sum = 0;
            let undefCount = 0;
            // Two passes: pass 1 populates PropStubCache, pass 2 hits megamorphic PropStubCache!
            for (let pass = 0; pass < 2; pass++) {
                for (let i = 0; i < objs.length; i++) {
                    sum += readTarget(objs[i]);
                    if (readMissing(objs[i]) === undefined) undefCount++;
                }
            }
            globalThis.__megaObjs = objs;
            sum + ":" + undefCount
            "#,
        )
        .expect("3500-shape megamorphic eval");

    let expected_sum: i64 = 2 * (0..3500i64).map(|i| i * 2 + 1).sum::<i64>();
    assert_eq!(vm.val_to_rust_string(res), format!("{expected_sum}:7000"));

    // Verify entries span the 4096-entry cache (both low half <2048 and high half >=2048!).
    let slice = unsafe {
        std::slice::from_raw_parts(vm.prop_stub_cache_ptr, PROP_STUB_CACHE_LEN)
    };
    let populated = slice.iter().filter(|e| e.shape_id != u32::MAX).count();
    let high_half = slice[2048..].iter().filter(|e| e.shape_id != u32::MAX).count();
    let missing_entries = slice
        .iter()
        .filter(|e| e.shape_id != u32::MAX && e.proto_oid == PROP_STUB_MISSING)
        .count();
    assert!(
        populated > 2500,
        "expected >2500 populated entries in {PROP_STUB_CACHE_LEN}-entry PropStubCache, got {populated}"
    );
    assert!(
        high_half > 1000,
        "expected >1000 entries in upper half [2048..{PROP_STUB_CACHE_LEN}], got {high_half}"
    );
    assert!(
        missing_entries > 500,
        "expected negative PROP_STUB_MISSING entries cached, got {missing_entries}"
    );

    // Sanity check `prop_stub_index` stays in bounds for every shape/atom.
    let target_atom = vm.interner.intern("target");
    for s in 0..4096u32 {
        assert!(prop_stub_index(s, target_atom.0) < PROP_STUB_CACHE_LEN);
    }
}

// ============================================================================
// 7. Sync Generators Do Not Inflate `jit_stats.rejected_chunks`
// ============================================================================

extern "C" fn mock_normal_jit(_vm: *mut Vm, _this: u64, _args: *const u64, _argc: u32) -> u64 {
    Value::from_int(7).bits()
}

unsafe extern "C" fn mock_gen_jit(
    _vm: *mut Vm,
    _regs: *mut u64,
    _this_bits: u64,
    resume_pc: u32,
    out_pc: *mut u32,
    out_dst_reg: *mut u16,
    out_status: *mut u32,
) -> u64 {
    // Immediately bail out cleanly (GEN_STATUS_BAILOUT = 2) so interpreter executes the generator body.
    unsafe {
        *out_pc = resume_pc;
        *out_dst_reg = u16::MAX;
        *out_status = 2;
    }
    Value::UNDEFINED.bits()
}

struct SyncGenMockBackend {
    gen_compiles: usize,
    std_compiles_on_gen: usize,
}

impl JitBackend for SyncGenMockBackend {
    fn supports_baseline(&self) -> bool {
        true
    }

    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        let ch = &vm.program.chunks[chunk_idx];
        if ch.is_generator {
            self.std_compiles_on_gen += 1;
            return None;
        }
        Some(mock_normal_jit)
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let ch = &vm.program.chunks[chunk_idx];
        if ch.is_generator {
            self.std_compiles_on_gen += 1;
            return JitCompileOutcome::Ineligible("generator");
        }
        if ch.name.is_some_and(|a| vm.interner.resolve(a) == "forceReject") {
            return JitCompileOutcome::Ineligible("forced_reject");
        }
        JitCompileOutcome::Compiled {
            func: mock_normal_jit,
            tier: JitTier::Baseline,
        }
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        self.compile_chunk_baseline(vm, chunk_idx)
    }

    fn compile_chunk_generator(&mut self, vm: &Vm, chunk_idx: usize) -> Option<(GenJitFn, u16)> {
        let ch = &vm.program.chunks[chunk_idx];
        if ch.is_generator && !ch.is_async {
            self.gen_compiles += 1;
            return Some((mock_gen_jit, ch.max_regs));
        }
        None
    }
}

#[test]
fn sync_generator_does_not_inflate_rejected_chunks() {
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.set_jit_backend(Box::new(SyncGenMockBackend {
        gen_compiles: 0,
        std_compiles_on_gen: 0,
    }));

    let res = vm
        .eval(
            r#"
            function* genA(n) {
                for (let i = 0; i < n; i++) yield i;
            }
            function* genB(n) {
                yield n * 2;
                yield n * 3;
            }
            function normalFn() {
                return 7;
            }
            let total = 0;
            for (let k = 0; k < 20; k++) {
                for (const x of genA(4)) total += x;
                for (const y of genB(2)) total += y;
                total += normalFn();
            }
            total
            "#,
        )
        .expect("sync generator eval");

    // Per iteration: (0+1+2+3) + (4+6) + 7 = 6 + 10 + 7 = 23; 20 * 23 = 460
    assert_eq!(res.as_int(), Some(460));
    assert_eq!(
        vm.jit_stats.rejected_chunks, 0,
        "sync generators handled by try_step_gen_jit MUST NOT increment rejected_chunks: {:?}",
        vm.jit_stats
    );
    assert!(
        vm.jit_stats.compiled_chunks >= 3,
        "expected normalFn + genA + genB compiled, got {:?}",
        vm.jit_stats
    );

    // Real non-generator rejections must still be recorded accurately.
    let rej_res = vm
        .eval(
            r#"
            function forceReject(x) { return x + 1; }
            let s = 0;
            for (let i = 0; i < 10; i++) s += forceReject(i);
            s
            "#,
        )
        .expect("forceReject eval");
    assert_eq!(rej_res.as_int(), Some(55));
    assert_eq!(
        vm.jit_stats.rejected_chunks, 1,
        "non-generator ineligible chunk must still increment rejected_chunks"
    );

    // Ensure `atoms::LENGTH` etc. remain untouched.
    assert_eq!(vm.interner.resolve(atoms::LENGTH), "length");
}

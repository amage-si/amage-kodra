use kodra_vm::{GcStats, JitBackend, JitFn, Value, Vm, FLAG_GC_FREE, JIT_EXCEPTION_BITS};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

/// Helper native function `__gc()` callable directly from JS to force a mid-execution GC cycle.
fn native_force_gc(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let stats: GcStats = vm.collect_garbage();
    Ok(Value::from_int(stats.freed_objects as i32))
}

fn install_gc_builtin(vm: &mut Vm) {
    let atom = vm.interner.intern("__gc");
    let fn_oid = vm.heap.alloc_native_fn(atom, native_force_gc);
    vm.set_global(atom, Value::from_obj_id(fn_oid));
}

#[test]
fn stress_one_million_objects_bounded_arena_and_intact_window() {
    let mut vm = Vm::new();
    let started = Instant::now();

    // Allocate 1,000,000 outer overflow objects (9 properties each -> inline + overflow)
    // plus 1,000,000 nested 3-element arrays (= 2,000,000 total JsObject allocations!),
    // retaining only a sliding window of 100 live objects.
    let res = vm
        .eval(
            r#"
            const WINDOW = 100;
            const N = 1000000;
            const ring = new Array(WINDOW);
            for (let i = 0; i < N; i++) {
                ring[i % WINDOW] = {
                    p0: i,
                    p1: i + 1,
                    p2: i + 2,
                    p3: i + 3,
                    p4: i + 4,
                    p5: i + 5,
                    p6: i + 6,
                    p7: i + 7,
                    arr: [i, i * 2, i * 3],
                };
            }

            let checksum = 0;
            let intact = true;
            for (let k = 0; k < WINDOW; k++) {
                const expected_i = N - WINDOW + k;
                const obj = ring[expected_i % WINDOW];
                if (
                    obj.p0 !== expected_i ||
                    obj.p1 !== expected_i + 1 ||
                    obj.p2 !== expected_i + 2 ||
                    obj.p3 !== expected_i + 3 ||
                    obj.p4 !== expected_i + 4 ||
                    obj.p5 !== expected_i + 5 ||
                    obj.p6 !== expected_i + 6 ||
                    obj.p7 !== expected_i + 7 ||
                    obj.arr.length !== 3 ||
                    obj.arr[0] !== expected_i ||
                    obj.arr[1] !== expected_i * 2 ||
                    obj.arr[2] !== expected_i * 3
                ) {
                    intact = false;
                    break;
                }
                checksum += obj.p0 + obj.p7 + obj.arr[2];
            }
            intact ? checksum : -1
            "#,
        )
        .expect("1M object stress eval should succeed");

    let elapsed = started.elapsed();

    // Expected checksum for i in 999900..1000000:
    // sum(i + (i + 7) + 3*i) = sum(5*i + 7)
    let expected_checksum: i64 = (999_900i64..1_000_000i64).map(|i| 5 * i + 7).sum();
    assert_eq!(res.as_number().unwrap() as i64, expected_checksum);

    let peak_objects = vm.heap.objects.len();
    let peak_arrays = vm.heap.arrays.len();
    let peak_overflow = vm.heap.overflow_slots.len();
    let total_runs = vm.heap.total_gc_runs;
    let total_freed = vm.heap.total_freed_objects;

    eprintln!(
        "[gc_stress 1M objects] elapsed={:.2}ms peak_objects={} peak_arrays={} peak_overflow={} gc_runs={} total_freed_objects={}",
        elapsed.as_secs_f64() * 1000.0,
        peak_objects,
        peak_arrays,
        peak_overflow,
        total_runs,
        total_freed,
    );

    assert!(total_runs > 0, "automatic GC must trigger during 1M-object loop");
    assert!(
        peak_objects < 200_000,
        "peak objects arena must stay bounded (< 200k), got {peak_objects}"
    );
    assert!(
        peak_arrays < 200_000,
        "peak arrays arena must stay bounded (< 200k), got {peak_arrays}"
    );
    assert!(
        peak_overflow < 200_000,
        "peak overflow arena must stay bounded (< 200k), got {peak_overflow}"
    );
    assert!(
        total_freed > 1_500_000,
        "expected > 1.5M objects freed across 2M allocations, got {total_freed}"
    );

    // Array headers & overflow headers must stay 1:1 synced with backing tables
    assert_eq!(vm.heap.arrays.len(), vm.heap.array_headers.len());
    assert_eq!(vm.heap.overflow_slots.len(), vm.heap.overflow_headers.len());
}

#[test]
fn stress_200k_long_strings_and_intern_pruning() {
    let mut vm = Vm::new();
    let started = Instant::now();

    let res = vm
        .eval(
            r#"
            const KEEP = 50;
            const N = 200000;
            const kept = new Array(KEEP);
            const pad = "abcdefghij".repeat(26); // 260 bytes (> 32 byte intern cutoff)

            for (let i = 0; i < N; i++) {
                const s = "row-" + i + "-" + pad + "-end-" + (i % 97);
                if (i >= N - KEEP) {
                    kept[i - (N - KEEP)] = s;
                }
            }

            // Verify all 50 retained long strings are bit-exact
            let ok = true;
            for (let k = 0; k < KEEP; k++) {
                const i = N - KEEP + k;
                const expected = "row-" + i + "-" + pad + "-end-" + (i % 97);
                if (kept[k] !== expected || kept[k].length < 270) {
                    ok = false;
                    break;
                }
            }

            // Also allocate 80,000 unique short (<= 32 byte) interned strings and keep only 10
            const keptShort = new Array(10);
            for (let j = 0; j < 80000; j++) {
                const sh = "k_" + j + "_z";
                if (j >= 79990) {
                    keptShort[j - 79990] = sh;
                }
            }
            for (let k = 0; k < 10; k++) {
                const j = 79990 + k;
                if (keptShort[k] !== ("k_" + j + "_z")) {
                    ok = false;
                }
            }

            ok ? kept[0].length + ":" + kept[49].slice(0, 12) + ":" + keptShort[9] : "CORRUPT"
            "#,
        )
        .expect("200k strings stress eval should succeed");

    let elapsed = started.elapsed();
    let out = vm.val_to_rust_string(res);
    assert_eq!(out, "278:row-199999-a:k_79999_z");

    let peak_strings = vm.heap.strings.len();
    let intern_len = vm.heap.str_intern.len();
    let gc_runs = vm.heap.total_gc_runs;
    let freed_strings = vm.heap.total_freed_strings;

    eprintln!(
        "[gc_stress 200k strings] elapsed={:.2}ms peak_strings={} str_intern_len={} gc_runs={} total_freed_strings={}",
        elapsed.as_secs_f64() * 1000.0,
        peak_strings,
        intern_len,
        gc_runs,
        freed_strings,
    );

    assert!(gc_runs > 0, "automatic GC must run during 200k string loop");
    assert!(
        peak_strings < 150_000,
        "peak strings arena must stay bounded (< 150k), got {peak_strings}"
    );
    assert!(
        freed_strings > 150_000,
        "expected > 150k freed strings, got {freed_strings}"
    );

    // Explicit final GC must prune dead interned short strings and keep str_intern small!
    let stats = vm.collect_garbage();
    assert!(
        vm.heap.str_intern.len() < 1_000,
        "str_intern must prune dead short strings, got {}",
        vm.heap.str_intern.len()
    );
    assert!(stats.live_strings >= 1);
    assert_eq!(vm.heap.str_ref(0), "");
}

#[test]
fn mid_execution_and_cross_eval_gc_preserves_all_js_constructs() {
    let mut vm = Vm::new();
    install_gc_builtin(&mut vm);

    // Phase 1: set up global closures, open/closed upvalues, Maps, Sets, classes,
    // getters/setters, bound functions, PropIc caches, Promises, iterators, exceptions.
    let v1 = vm
        .eval(
            r#"
            function churn(n) {
                for (let i = 0; i < n; i++) {
                    const tmp = { x: i, y: i + 1, z: i + 2, w: [i], s: "garbage-payload-" + i + "-" + "x".repeat(40) };
                }
            }

            // 1. Open upvalue surviving mid-frame __gc() + heavy slot reuse
            function testOpenUpvalue() {
                let obj = { tag: "open-uv", count: 10 };
                let longStr = "open-upvalue-long-string-" + "A".repeat(60);
                function inc(d) {
                    obj.count += d;
                    return obj.tag + ":" + obj.count + ":" + longStr.length;
                }
                churn(400);
                __gc();
                churn(400); // overwrites freed slots!
                const r1 = inc(5);
                __gc();
                churn(400);
                const r2 = inc(7);
                return r1 + "|" + r2;
            }
            const openRes = testOpenUpvalue();

            // 2. Closed upvalue kept in global
            function makeCounter(label) {
                let state = { label, n: 0, extra: [1, 2, 3], p3: 3, p4: 4, p5: 5, p6: 6, p7: 7 };
                return (step) => {
                    state.n += step;
                    state.extra.push(state.n);
                    return state.label + "=" + state.n + "/" + state.extra.length + "/" + state.p7;
                };
            }
            globalThis.savedCounter = makeCounter("closed-counter-" + "B".repeat(40));

            // 3. Map & Set with object keys, long string keys, tombstones, and mid-iteration __gc()
            globalThis.savedMap = new Map();
            const keyObj = { id: 99, label: "map-key" };
            const longKey = "map-long-key-" + "K".repeat(64);
            savedMap.set(keyObj, { val: 123, arr: [7, 8, 9] });
            savedMap.set(longKey, "long-val-" + "V".repeat(64));
            savedMap.set("drop-me", { dead: true });
            savedMap.delete("drop-me");

            globalThis.savedSet = new Set();
            savedSet.add(keyObj);
            savedSet.add(longKey);
            savedSet.add("ephemeral");
            savedSet.delete("ephemeral");

            // 4. Class hierarchy, prototype methods, accessors, and warmed PropIcs
            class Base {
                constructor(v) {
                    this.v = v;
                    this.tag = "base-" + "T".repeat(40);
                }
                compute(x) {
                    return this.v * 10 + x;
                }
                get doubled() {
                    return this.v * 2;
                }
            }
            class Child extends Base {
                constructor(v, bonus) {
                    super(v);
                    this.bonus = bonus;
                }
                compute(x) {
                    return super.compute(x) + this.bonus;
                }
            }
            globalThis.childInst = new Child(4, 3);
            globalThis.readPropHot = function(o) {
                return o.compute(5) + o.doubled + o.tag.length;
            };
            // Warm monomorphic & polymorphic PropIcs
            const warm1 = readPropHot(childInst);
            const warm2 = readPropHot(new Base(2));

            // 5. Bound function (including nested bind)
            function combine(a, b, c) {
                return this.prefix + ":" + a.k + ":" + b + ":" + c;
            }
            const b1 = combine.bind({ prefix: "BND-" + "P".repeat(40) }, { k: 77 });
            globalThis.boundFn = b1.bind(null, "mid-" + "M".repeat(40));

            // 6. Mid-iteration __gc() over fresh unreferenced Array, Map, Set, and long String literals!
            let iterSum = 0;
            for (const x of [{ n: 10 }, { n: 20 }, { n: 30 }]) {
                __gc();
                churn(100);
                iterSum += x.n;
            }
            let strChars = 0;
            for (const ch of ("iter-" + "Z".repeat(50))) {
                if (strChars === 10) {
                    __gc();
                    churn(100);
                }
                strChars++;
            }
            let mapIterSum = 0;
            for (const [mk, mv] of savedMap) {
                __gc();
                churn(50);
                if (typeof mv === "string") mapIterSum += mv.length;
                else mapIterSum += mv.val;
            }
            let setIterCount = 0;
            for (const sv of savedSet) {
                __gc();
                setIterCount++;
            }

            // 7. Try / catch / finally with pending_finally_err surviving __gc()
            let excRes = "";
            try {
                try {
                    throw new Error("boom-" + "E".repeat(50));
                } finally {
                    churn(200);
                    __gc();
                    churn(200);
                    excRes += "fin:";
                }
            } catch (e) {
                __gc();
                churn(200);
                excRes += e.name + ":" + e.message.length;
            }

            // 8. Promises, detached resolve handle, and microtask GC
            globalThis.promiseLog = [];
            let savedResolve;
            const p = new Promise((resolve) => {
                savedResolve = resolve;
            });
            p.then((val) => {
                churn(200);
                __gc();
                churn(200);
                promiseLog.push("t1:" + val.msg);
                return { next: val.n + 1 };
            }).then((val2) => {
                __gc();
                promiseLog.push("t2:" + val2.next);
            });
            churn(200);
            __gc();
            churn(200);
            savedResolve({ msg: "ok-" + "R".repeat(40), n: 41 });

            // 9. Object delete shrinking overflow -> inline + GC
            const shrink = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8 };
            delete shrink.g;
            delete shrink.h;
            __gc();
            const shrinkOk = shrink.a === 1 && shrink.f === 6 && shrink.g === undefined;

            [openRes, warm1, warm2, iterSum, strChars, mapIterSum, setIterCount, excRes, shrinkOk].join(";")
            "#,
        )
        .expect("phase 1 eval failed");

    assert_eq!(
        vm.val_to_rust_string(v1),
        "open-uv:15:85|open-uv:22:85;101;74;60;55;196;2;fin:Error:55;true"
    );

    // Force multiple explicit GC cycles BETWEEN eval calls + verify no corruption
    let s1 = vm.collect_garbage();
    let s2 = vm.collect_garbage();
    assert!(s1.live_objects > 0);
    assert_eq!(s2.freed_objects, 0, "second consecutive GC with no allocs should free 0 objects");

    // Phase 2: verify every surviving global root & microtask result after cross-eval GC!
    let v2 = vm
        .eval(
            r#"
            const c1 = savedCounter(3);
            const c2 = savedCounter(4);
            const hotAfterGc = readPropHot(childInst);
            const bndAfterGc = boundFn("tail");
            const pLog = promiseLog.join(",");
            const mSize = savedMap.size;
            const mLong = savedMap.get("map-long-key-" + "K".repeat(64)).length;
            const sSize = savedSet.size;
            [c1, c2, hotAfterGc, bndAfterGc, pLog, mSize, mLong, sSize].join("|")
            "#,
        )
        .expect("phase 2 eval failed");

    assert_eq!(
        vm.val_to_rust_string(v2),
        "closed-counter-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB=3/4/7|\
closed-counter-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB=7/5/7|\
101|\
BND-PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP:77:mid-MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM:tail|\
t1:ok-RRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR,t2:42|\
2|73|2"
    );

    // Phase 3: verify script return value survives GC triggered inside drain_microtasks()!
    let v3 = vm
        .eval(
            r#"
            Promise.resolve().then(() => {
                for (let i = 0; i < 500; i++) {
                    const g = { a: i, b: [i, i + 1] };
                }
                __gc();
                for (let i = 0; i < 500; i++) {
                    const g = { a: i + 9999, b: [i + 9999] };
                }
            });
            ({ answer: 777, label: "returned-across-microtask-gc-" + "W".repeat(40) })
            "#,
        )
        .expect("phase 3 eval failed");

    let oid = v3.as_obj_id().expect("returned value must be an object");
    assert_eq!(
        vm.heap.objects[oid as usize].flags & FLAG_GC_FREE,
        0,
        "returned script object must NOT be freed by microtask GC"
    );
    let answer_atom = vm.interner.intern("answer");
    let label_atom = vm.interner.intern("label");
    assert_eq!(
        vm.heap.get_own_prop(oid, answer_atom).and_then(Value::as_int),
        Some(777)
    );
    let label_id = vm
        .heap
        .get_own_prop(oid, label_atom)
        .and_then(Value::as_str_id)
        .expect("label must be a live string");
    assert_eq!(
        vm.heap.str_ref(label_id),
        format!("returned-across-microtask-gc-{}", "W".repeat(40))
    );
}

// ---------- Test 4: JIT safety (jit_depth guard on normal & exception paths) ----------

static JIT_RAN: AtomicUsize = AtomicUsize::new(0);
static JIT_SAW_DEPTH_GT_ZERO: AtomicBool = AtomicBool::new(false);
static JIT_GC_STAYED_ZERO: AtomicBool = AtomicBool::new(false);
static JIT_UNROOTED_INTACT: AtomicBool = AtomicBool::new(false);

extern "C" fn mock_jit_alloc_and_check_gc(
    vm_ptr: *mut Vm,
    _this: u64,
    _args: *const u64,
    _argc: u32,
) -> u64 {
    let vm = unsafe { &mut *vm_ptr };
    JIT_RAN.fetch_add(1, Ordering::Relaxed);
    if vm.jit_depth > 0 {
        JIT_SAW_DEPTH_GT_ZERO.store(true, Ordering::Relaxed);
    }

    let gc_runs_before = vm.heap.total_gc_runs;

    // Simulate a live object held ONLY in a Cranelift CPU register (not on vm.regs or globals!)
    let unrooted_oid = vm.heap.alloc_plain_obj();
    let tag_atom = vm.interner.intern("secret");
    vm.heap
        .set_own_prop(unrooted_oid, tag_atom, Value::from_int(424242));

    // Allocate 70,000 dead objects (> INITIAL_GC_THRESHOLD) inside JIT
    for i in 0..70_000i32 {
        let dead = vm.heap.alloc_plain_obj();
        vm.heap.set_own_prop(dead, tag_atom, Value::from_int(i));
    }

    // Attempt BOTH automatic & manual GC while jit_depth > 0: MUST NOT collect!
    vm.maybe_collect_garbage();
    let blocked = vm.collect_garbage();
    assert_eq!(blocked.freed_objects, 0);

    // Also invoke an interpreted JS helper loop while jit_depth > 0:
    // its backward-jump safepoint MUST ALSO respect jit_depth > 0!
    let helper_atom = vm.interner.intern("interpHelper");
    if let Some(helper_val) = vm.get_global(helper_atom) {
        let _ = vm.call_value(helper_val, Value::UNDEFINED, &[]);
    }

    if vm.heap.total_gc_runs == gc_runs_before {
        JIT_GC_STAYED_ZERO.store(true, Ordering::Relaxed);
    }

    // Verify our unrooted "CPU-register" object is still 100% live and uncorrupted!
    let intact = (vm.heap.objects[unrooted_oid as usize].flags & FLAG_GC_FREE) == 0
        && vm
            .heap
            .get_own_prop(unrooted_oid, tag_atom)
            .and_then(Value::as_int)
            == Some(424242);
    if intact {
        JIT_UNROOTED_INTACT.store(true, Ordering::Relaxed);
    }

    vm.sync_jit_ptrs();
    Value::from_obj_id(unrooted_oid).bits()
}

extern "C" fn mock_jit_throw(
    vm_ptr: *mut Vm,
    _this: u64,
    _args: *const u64,
    _argc: u32,
) -> u64 {
    let vm = unsafe { &mut *vm_ptr };
    assert!(vm.jit_depth > 0);
    let err = vm.throw_range_error("jit-boom");
    vm.pending_exception_bits = err.bits();
    vm.sync_jit_ptrs();
    JIT_EXCEPTION_BITS
}

struct GcSafetyMockJit {
    target_chunk: Option<usize>,
    throw_chunk: Option<usize>,
}

impl JitBackend for GcSafetyMockJit {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        let name = vm.program.chunks[chunk_idx].name?;
        let name_str = vm.interner.resolve(name);
        if name_str == "jitWork" {
            self.target_chunk = Some(chunk_idx);
            Some(mock_jit_alloc_and_check_gc)
        } else if name_str == "jitThrow" {
            self.throw_chunk = Some(chunk_idx);
            Some(mock_jit_throw)
        } else {
            None
        }
    }
}

#[test]
fn jit_depth_prevents_gc_during_jit_and_reclaims_after_return() {
    JIT_RAN.store(0, Ordering::Relaxed);
    JIT_SAW_DEPTH_GT_ZERO.store(false, Ordering::Relaxed);
    JIT_GC_STAYED_ZERO.store(false, Ordering::Relaxed);
    JIT_UNROOTED_INTACT.store(false, Ordering::Relaxed);

    let mut vm = Vm::new();
    vm.jit_threshold = 2;
    vm.set_jit_backend(Box::new(GcSafetyMockJit {
        target_chunk: None,
        throw_chunk: None,
    }));

    let res = vm
        .eval(
            r#"
            function interpHelper() {
                let s = 0;
                for (let i = 0; i < 50; i++) {
                    const t = { a: i };
                    s += t.a;
                }
                return s;
            }
            function jitWork() {
                return { secret: 1 };
            }
            function jitThrow() {
                return 0;
            }

            // Call 1 warms interpreter; call 2 compiles & enters mock_jit_alloc_and_check_gc!
            jitWork();
            globalThis.keptFromJit = jitWork();
            keptFromJit.secret
            "#,
        )
        .expect("JIT safety eval should succeed");

    assert_eq!(res.as_int(), Some(424242));
    assert_eq!(JIT_RAN.load(Ordering::Relaxed), 1, "mock JIT must have executed");
    assert!(JIT_SAW_DEPTH_GT_ZERO.load(Ordering::Relaxed));
    assert!(
        JIT_GC_STAYED_ZERO.load(Ordering::Relaxed),
        "GC MUST NEVER run while jit_depth > 0"
    );
    assert!(
        JIT_UNROOTED_INTACT.load(Ordering::Relaxed),
        "unrooted object in JIT frame must survive untouched"
    );
    assert_eq!(vm.jit_depth, 0, "jit_depth must return to 0 after JIT returns");
    assert_eq!(
        vm.heap.total_gc_runs, 0,
        "no GC should have run during JIT or before manual collect"
    );

    // Now that JIT has returned (jit_depth == 0), manual collect_garbage() must reclaim
    // all ~70,000 dead objects allocated during JIT while keeping `keptFromJit` intact!
    let stats = vm.collect_garbage();
    assert!(
        stats.freed_objects >= 70_000,
        "expected >= 70,000 dead JIT objects reclaimed after return, got {}",
        stats.freed_objects
    );

    // Also verify jit_depth is restored to 0 even when JIT throws an exception,
    // and that automatic GC resumes normally afterwards!
    let throw_res = vm
        .eval(
            r#"
            jitThrow();
            let caught = "";
            try {
                jitThrow();
            } catch (e) {
                caught = e.name + ":" + e.message;
            }
            keptFromJit.secret + "|" + caught
            "#,
        )
        .expect("JIT exception recovery eval should succeed");
    assert_eq!(vm.val_to_rust_string(throw_res), "424242|RangeError:jit-boom");
    assert_eq!(
        vm.jit_depth, 0,
        "jit_depth must return to 0 even after throwing JIT call"
    );
}

#[test]
fn cyclic_graphs_deep_chains_headers_sync_and_short_workload_zero_gc() {
    // 1. Short workload (~20,000 objects, like 04_resumo_cobranca) must trigger 0 GC pauses!
    let mut vm_short = Vm::new();
    let v_short = vm_short
        .eval(
            r#"
            const arr = [];
            for (let i = 0; i < 20000; i++) {
                arr.push({ id: i, v: i * 1.5, a: 1, b: 2, c: 3, d: 4 });
            }
            arr.length
            "#,
        )
        .expect("short workload failed");
    assert_eq!(v_short.as_int(), Some(20000));
    assert_eq!(
        vm_short.heap.total_gc_runs, 0,
        "short workload (<= 45k allocs) must trigger 0 GC pauses"
    );

    // 2. Dead reference cycles are collected, live reference cycles & deep 50k chains survive
    //    without stack overflow, and ArrayHeader/overflow_headers stay 100% synced after reuse!
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // Create 40,000 dead 2-node reference cycles (80,000 objects -> triggers auto GC via do..while!)
            let k = 0;
            do {
                const a = { id: k, peer: null, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: k + 7 };
                const b = { id: k + 1, peer: a, list: [k, k + 1] };
                a.peer = b;
                k++;
            } while (k < 40000);

            // Build a live 20,000-node linked list + live cycle
            let head = { val: 0, next: null };
            let cur = head;
            for (let i = 1; i < 20000; i++) {
                const node = { val: i, next: null };
                cur.next = node;
                cur = node;
            }
            const cycA = { name: "A", other: null, arr: [10, 20, 30], x3: 3, x4: 4, x5: 5, x6: 6, x7: 77 };
            const cycB = { name: "B", other: cycA };
            cycA.other = cycB;

            globalThis.liveHead = head;
            globalThis.liveCyc = cycA;
            cycA.other.other.x7
            "#,
        )
        .expect("cycles and deep chain eval failed");

    assert_eq!(res.as_int(), Some(77));
    assert!(
        vm.heap.total_gc_runs > 0,
        "do..while loop allocating > 65k objects must trigger GC"
    );

    // Force an explicit GC on the 20,000-deep chain + live cycle
    let stats = vm.collect_garbage();
    assert!(stats.live_objects >= 20_002);

    // Verify EVERY live Array & overflow object has exact 1:1 header sync!
    assert_eq!(vm.heap.arrays.len(), vm.heap.array_headers.len());
    assert_eq!(vm.heap.overflow_slots.len(), vm.heap.overflow_headers.len());
    for obj in &vm.heap.objects {
        if (obj.flags & FLAG_GC_FREE) != 0 {
            continue;
        }
        if obj.kind == kodra_vm::ObjKind::Array {
            let aid = obj.extra as usize;
            let hdr = vm.heap.array_headers[aid];
            let arr = &vm.heap.arrays[aid];
            assert_eq!(hdr.len, arr.len(), "array_header len mismatch");
            assert_eq!(hdr.ptr as *const Value, arr.as_ptr(), "array_header ptr mismatch");
        }
        if obj.overflow != u32::MAX {
            let ov_id = obj.overflow as usize;
            let hdr = vm.heap.overflow_headers[ov_id];
            let ov = &vm.heap.overflow_slots[ov_id];
            assert_eq!(hdr.len, ov.len(), "overflow_header len mismatch");
            assert_eq!(hdr.ptr as *const Value, ov.as_ptr(), "overflow_header ptr mismatch");
        }
    }

    // Walk the 20,000-node live chain & live cycle after GC to prove 100% integrity!
    let verify = vm
        .eval(
            r#"
            let count = 0;
            let sum = 0;
            let p = liveHead;
            while (p !== null) {
                sum += p.val;
                count++;
                p = p.next;
            }
            count + ":" + sum + ":" + liveCyc.other.name + ":" + liveCyc.other.other.arr[2] + ":" + liveCyc.x7
            "#,
        )
        .expect("post-GC deep chain verify failed");

    let expected_sum: i64 = (0i64..20_000).sum();
    assert_eq!(
        vm.val_to_rust_string(verify),
        format!("20000:{expected_sum}:B:30:77")
    );
}


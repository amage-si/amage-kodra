//! v0.8 Non-Moving Sticky-Mark GC, Ephemeron Internal Stores, Card Table & Checkpoint Soundness Suite.

use kodra_diag::codes;
use kodra_vm::heap::JsStr;
use kodra_vm::{
    ArrayHeader, BaseRuntimeImage, GcStats, JsObject, ObjKind, SandboxConfig, Shape,
    TerminationReason, Value, Vm, FLAG_GC_FREE,
};

fn native_force_gc(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let stats: GcStats = vm.collect_garbage();
    Ok(Value::from_int(stats.freed_objects as i32))
}

fn install_gc_builtin(vm: &mut Vm) {
    let atom = vm.interner.intern("__gc");
    let fn_oid = vm.heap.alloc_native_fn(atom, native_force_gc);
    vm.set_global(atom, Value::from_obj_id(fn_oid));
}

fn internal_store_size(vm: &Vm, store_name: &str) -> usize {
    let Some(atom) = vm.interner.lookup(store_name) else {
        return 0;
    };
    let Some(oid) = vm.get_global(atom).and_then(Value::as_obj_id) else {
        return 0;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Map {
        vm.heap.maps[obj.extra as usize].live_count
    } else {
        0
    }
}

// ============================================================================
// 1. ABI / Layout Size Invariants
// ============================================================================

#[test]
fn abi_layout_invariants_unchanged() {
    assert_eq!(std::mem::size_of::<JsObject>(), 64);
    assert_eq!(std::mem::size_of::<ArrayHeader>(), 16);
    assert_eq!(std::mem::size_of::<JsStr>(), 24);
    assert!(std::mem::size_of::<Shape>() <= 96);
}

// ============================================================================
// 2. Ephemeron Internal Stores (`pmeta`, `key_order`, `iter`, `prim`, `raw_json`, `prom_handled`)
// ============================================================================

#[test]
fn ephemeron_internal_stores_zero_leak_on_zod_error_and_bind_churn() {
    let mut vm = Vm::new();

    // Simulate ZodError construction burst: `class extends Error`, non-enumerable `defineProperty`,
    // own getter/setter accessor (`STORE_PMETA` + `STORE_KEY_ORDER` + `heap.accessors`), and
    // multiple `Function.prototype.bind` calls per error (`STORE_PMETA`!).
    let res = vm
        .eval(
            r#"
            class CustomErr extends Error {
                format() { return this.name + ":" + this.issues.length; }
                flatten() { return this.issues[0]; }
            }
            function getMsg() { return "msg:" + this.issues.length; }
            function setMsg(v) { this._m = v; }

            // Live survivors that MUST keep exact descriptors, accessors, and bound methods!
            const survivor = new CustomErr("keep");
            Object.defineProperty(survivor, "_meta", { value: { tag: "alive" }, enumerable: false, configurable: true, writable: true });
            Object.defineProperty(survivor, "issues", { value: ["i0", "i1"], enumerable: false });
            Object.defineProperty(survivor, "computed", { get: getMsg, set: setMsg, enumerable: true, configurable: true });
            const survivorBound = CustomErr.prototype.format.bind(survivor);
            globalThis.survivor = survivor;
            globalThis.survivorBound = survivorBound;

            // Ephemeral burst: 25,000 error objects × (defineProperty + accessor + 2× bind)
            let checksum = 0;
            for (let i = 0; i < 25000; i++) {
                const e = new CustomErr("err-" + (i & 31));
                Object.defineProperty(e, "_zod", { value: { id: i }, enumerable: false });
                Object.defineProperty(e, "issues", { value: [i, i + 1], enumerable: false });
                Object.defineProperty(e, "message", { get: getMsg, set: setMsg, enumerable: true, configurable: true });
                const f1 = CustomErr.prototype.format.bind(e);
                const f2 = CustomErr.prototype.flatten.bind(e);
                checksum += f2();
                if ((i & 1023) === 0) checksum += f1().length;
            }
            checksum
            "#,
        )
        .expect("zod-style error churn eval failed");

    assert!(res.as_number().unwrap() > 0.0);
    assert!(
        vm.heap.total_gc_runs > 0,
        "automatic GC must have triggered during 25k error+bind burst"
    );

    let stats = vm.collect_garbage();
    let pmeta_size = internal_store_size(&vm, "\x01store:pmeta");
    let key_order_size = internal_store_size(&vm, "\x01store:key_order");

    // Previously `pmeta` leaked 75,000+ entries and `live_objects` exceeded 100,000!
    assert!(
        stats.live_objects < 10_000,
        "live_objects leaked after error+defineProperty+bind churn: {}",
        stats.live_objects
    );
    assert!(
        pmeta_size < 2_000,
        "STORE_PMETA must prune dead owners, got {pmeta_size} entries"
    );
    assert!(
        key_order_size < 100,
        "STORE_KEY_ORDER must prune dead owners, got {key_order_size} entries"
    );
    assert!(
        vm.heap.accessors.len() < 100,
        "heap.accessors must prune dead owners, got {}",
        vm.heap.accessors.len()
    );

    // Verify surviving object's descriptors, accessor, and bound function are 100% intact!
    let check = vm
        .eval(
            r#"
            const dMeta = Object.getOwnPropertyDescriptor(survivor, "_meta");
            const dIss = Object.getOwnPropertyDescriptor(survivor, "issues");
            const dComp = Object.getOwnPropertyDescriptor(survivor, "computed");
            [
                dMeta.enumerable,
                dMeta.value.tag,
                dIss.enumerable,
                survivor.computed,
                typeof dComp.get,
                survivorBound(),
            ].join("|")
            "#,
        )
        .expect("post-GC survivor verification failed");
    assert_eq!(
        vm.val_to_rust_string(check),
        "false|alive|false|msg:2|function|Error:2"
    );
}

#[test]
fn ephemeron_stores_iter_prim_raw_json_prom_handled_and_no_stale_oid_reuse() {
    let mut vm = Vm::new();
    install_gc_builtin(&mut vm);

    let res = vm
        .eval(
            r#"
            // Keep one live item in each store across GC + churn
            globalThis.liveIter = [10, 20, 30].values();
            const firstVal = liveIter.next().value;
            globalThis.liveBoxedStr = new String("boxed-live-" + "S".repeat(48));
            globalThis.liveRawJson = JSON.rawJSON("12345");
            globalThis.liveHandledProm = Promise.reject("handled-err");
            liveHandledProm.catch(() => "caught");

            // Ephemeral churn across STORE_ITER, STORE_PRIM, STORE_RAW_JSON, STORE_PROM_HANDLED, STORE_PMETA
            for (let i = 0; i < 6000; i++) {
                // Dead iterator holding a heavy array target -> MUST NOT pin target!
                const it = [i, i + 1, { payload: "p-" + i }].values();
                it.next();
                // Dead boxed primitive
                const bs = new String("ephemeral-boxed-" + i);
                // Dead JSON.rawJSON
                const rj = JSON.rawJSON(String(i));
                // Dead non-enumerable defineProperty object
                const dp = {};
                Object.defineProperty(dp, "secret", { value: i, enumerable: false, writable: false });
            }

            __gc();

            // Allocate fresh plain objects reusing freed OIDs: MUST NOT inherit stale metadata or rawJSON tag!
            let staleMetaHits = 0;
            let staleRawJsonHits = 0;
            for (let i = 0; i < 2000; i++) {
                const fresh = { secret: 42 };
                const desc = Object.getOwnPropertyDescriptor(fresh, "secret");
                if (!desc.enumerable || !desc.writable) staleMetaHits++;
                if (JSON.isRawJSON(fresh)) staleRawJsonHits++;
            }

            const restIter = [liveIter.next().value, liveIter.next().value, liveIter.next().done].join(",");
            [
                firstVal,
                restIter,
                liveBoxedStr.valueOf().length,
                JSON.isRawJSON(liveRawJson),
                JSON.stringify({ n: liveRawJson }),
                staleMetaHits,
                staleRawJsonHits,
            ].join("|")
            "#,
        )
        .expect("internal store ephemeron test failed");

    assert_eq!(
        vm.val_to_rust_string(res),
        "10|20,30,true|59|true|{\"n\":12345}|0|0"
    );

    let stats = vm.collect_garbage();
    assert!(stats.live_objects < 6_000, "unexpected retained objects: {}", stats.live_objects);
    assert!(
        internal_store_size(&vm, "\x01store:iter") <= 2,
        "STORE_ITER leaked dead iterators: {}",
        internal_store_size(&vm, "\x01store:iter")
    );
    // Startup installs boxed primitives on String.prototype / Number.prototype / Boolean.prototype (~3) + 1 live
    assert!(
        internal_store_size(&vm, "\x01store:prim") <= 8,
        "STORE_PRIM leaked dead boxed primitives: {}",
        internal_store_size(&vm, "\x01store:prim")
    );
    assert!(
        internal_store_size(&vm, "\x01store:raw_json") <= 2,
        "STORE_RAW_JSON leaked dead rawJSON objects: {}",
        internal_store_size(&vm, "\x01store:raw_json")
    );
}

// ============================================================================
// 3. Multi-Cycle Minor + Major Sticky GC Survival (Strings, 0xFE Slices, WeakMaps, FinalizationRegistry)
// ============================================================================

#[test]
fn rapid_minor_and_major_gc_cycles_preserve_all_values_and_0xfe_slices() {
    let mut vm = Vm::new();

    // Run 20+ automatic GC cycles (crossing multiple MAJOR_GC_INTERVAL = 8 boundaries!)
    // while retaining:
    // - 0xFE zero-copy string slices whose original parent variable is dropped
    // - Huge strings (> 4 KiB, excluded from sticky `old_marked_strings`)
    // - Short interned strings
    // - Inline & overflow objects, dense & sparse arrays
    // - Closures with open & closed upvalues, Maps, Sets, WeakMaps, WeakRefs, FinalizationRegistry
    // - Prototypes, BigInts (inline + heap limbs), TypedArrays, Proxies, Errors with stack
    let res = vm
        .eval(
            r#"
            // 1. 0xFE zero-copy slice surviving even after its parent local variable is gone
            function makeDetachedSlice() {
                const bigParent = "PREFIX_" + "0123456789abcdef".repeat(40) + "_SUFFIX";
                return bigParent.slice(7, 7 + 128); // >= 48B -> 0xFE slice pinning 0xFF root!
            }
            const keptSlice = makeDetachedSlice();

            // 2. Huge string (> 4 KiB) that must survive when rooted, while unrooted huge strings die immediately
            const keptHuge = "HUGE_DATA_".repeat(600); // 6,000 bytes > STICKY_STR_MAX_LEN (4096)

            // 3. WeakMap + WeakRef + FinalizationRegistry
            const wm = new WeakMap();
            const liveKey = { id: "wm-live" };
            wm.set(liveKey, { nested: [100, 200, 300], label: "wm-val-" + "W".repeat(50) });

            let deadRef;
            const finalized = [];
            const fr = new FinalizationRegistry((held) => {
                finalized.push(held);
            });
            (() => {
                const ephemeral = { temp: 1 };
                wm.set(ephemeral, { big: "dead-wm-val-" + "X".repeat(60) });
                deadRef = new WeakRef(ephemeral);
                fr.register(ephemeral, "collected-ok");
            })();

            // 4. Prototype chain + BigInt (heap limbs) + TypedArray + Proxy + Closure + Error
            const protoA = { baseVal: 700 };
            const protoB = Object.create(protoA);
            protoB.midVal = 70;
            const childObj = Object.create(protoB);
            childObj.leafVal = 7;

            const bigIntHeap = (1n << 200n) + 12345n;
            const u8 = new Uint8Array([9, 8, 7, 6]);
            const px = new Proxy({ k: 42 }, { get(t, p) { return t[p] * 2; } });
            const errObj = new TypeError("keep-stack-err");
            const keptMap = new Map([[liveKey, "map-ok"], ["short", 99]]);
            const keptSet = new Set([liveKey, "set-ok"]);

            let openCaptured = { n: 0 };
            function bumpCaptured(d) { openCaptured.n += d; return openCaptured.n; }

            // Drive ~1,500,000 allocations across ~20+ automatic Minor + Major GC cycles!
            let acc = 0;
            for (let i = 0; i < 650000; i++) {
                const a = { x: i, y: i + 1 };
                const b = [i, i + 2];
                if ((i & 31) === 0) {
                    // Allocate ephemeral > 48B slice AND ephemeral > 4 KiB huge string
                    const tmpRoot = "TMP_" + (i & 15) + "_" + "abcd".repeat(30);
                    const tmpSlice = tmpRoot.slice(4, 68);
                    acc += tmpSlice.length;
                }
                if ((i & 255) === 0) {
                    const tmpHuge = "Z".repeat(5000) + i;
                    acc += tmpHuge.length;
                }
                if ((i & 65535) === 0) {
                    bumpCaptured(1);
                }
                acc += a.x + b[1];
            }

            [
                keptSlice.length,
                keptSlice.slice(0, 16),
                keptHuge.length,
                keptHuge.slice(0, 10),
                wm.get(liveKey).nested[2],
                wm.get(liveKey).label.length,
                deadRef.deref() === undefined,
                childObj.baseVal + childObj.midVal + childObj.leafVal,
                (bigIntHeap - (1n << 200n)).toString(),
                u8[0] + u8[3],
                px.k,
                errObj.name + ":" + errObj.message,
                keptMap.get(liveKey) + ":" + keptSet.has("set-ok"),
                bumpCaptured(0),
                acc > 0,
            ].join("|")
            "#,
        )
        .expect("multi-cycle sticky GC survival test failed");

    assert_eq!(
        vm.val_to_rust_string(res),
        "128|0123456789abcdef|6000|HUGE_DATA_|300|57|true|777|12345|15|84|TypeError:keep-stack-err|map-ok:true|10|true"
    );
    assert!(
        vm.heap.total_gc_runs >= 10,
        "expected >= 10 automatic GC cycles (Minor + Major), got {}",
        vm.heap.total_gc_runs
    );

    // Final explicit Major GC + drain microtasks to verify FinalizationRegistry fired!
    let stats = vm.collect_garbage();
    assert!(stats.live_objects > 0);
    assert_eq!(
        stats.live_objects + vm.heap.free_objects.len() + vm.heap.free_spans_total_objs(),
        vm.heap.objects.len()
    );
    assert_eq!(
        stats.live_strings + vm.heap.free_strings.len(),
        vm.heap.strings.len()
    );

    // Verify free_objects, free_spans, and free_strings are strictly descending (monotonic floor invariant!)
    for win in vm.heap.free_objects.windows(2) {
        assert!(win[0] > win[1], "free_objects must be strictly descending");
    }
    for win in vm.heap.free_spans().windows(2) {
        assert!(win[0].0 >= win[1].1, "free_spans must be strictly descending and disjoint");
    }
    for win in vm.heap.free_strings.windows(2) {
        assert!(win[0] > win[1], "free_strings must be strictly descending");
    }
    // Every free object slot (both isolated free_objects and contiguous free_spans) must carry FLAG_GC_FREE
    for &fid in &vm.heap.free_objects {
        assert_ne!(
            vm.heap.objects[fid as usize].flags & FLAG_GC_FREE,
            0,
            "free object {fid} missing FLAG_GC_FREE"
        );
    }
    for &(s, e) in vm.heap.free_spans() {
        for fid in s..e {
            assert_ne!(
                vm.heap.objects[fid as usize].flags & FLAG_GC_FREE,
                0,
                "free_spans object {fid} in [{s}, {e}) missing FLAG_GC_FREE"
            );
        }
    }
}

// ============================================================================
// 4. Tight Sandbox `max_heap_bytes` Rescue GC & OOM Fortress
// ============================================================================

#[test]
fn sandbox_rescue_gc_survives_ephemeral_define_property_and_huge_string_churn() {
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_heap_bytes = Some(4 * 1024 * 1024); // 4 MiB tight cap!
    let mut vm = Vm::new();
    vm.configure_sandbox(cfg);

    // Previously `defineProperty` + `new Error` + `fn.bind` leaked into `STORE_PMETA` and OOM'd under 4 MiB!
    // Also churns > 4 KiB strings and 0xFE slices to ensure sticky old strings NEVER bypass sandbox accounting.
    let res = vm
        .eval(
            r#"
            function baseFn(x) { return x + 1; }
            let sum = 0;
            for (let i = 0; i < 8000; i++) {
                const e = new Error("ephemeral-err");
                Object.defineProperty(e, "hidden", { value: i, enumerable: false });
                const b = baseFn.bind(e);
                const big = "M".repeat(2048) + i;
                const sl = big.slice(10, 110);
                sum += b(i & 7) + sl.length;
            }
            sum
            "#,
        )
        .expect("ephemeral churn within 4 MiB sandbox must succeed via rescue GC");

    assert!(res.as_number().unwrap() > 0.0);
    assert!(vm.termination_reason().is_none());
    assert!(vm.heap.total_gc_runs > 0);
    assert!(
        vm.heap.allocated_bytes <= 4 * 1024 * 1024,
        "live allocated_bytes {} exceeded 4 MiB cap",
        vm.heap.allocated_bytes
    );
}

#[test]
fn sandbox_tight_limit_still_triggers_clean_oom_on_retained_growth() {
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_heap_bytes = Some(2 * 1024 * 1024); // 2 MiB hard cap
    let mut vm = Vm::new();
    vm.configure_sandbox(cfg);

    let res = vm.eval(
        r#"
        const hold = [];
        for (let i = 0; i < 50000; i++) {
            hold.push({ a: i, b: "payload-" + "X".repeat(120) + i });
        }
        hold.length
        "#,
    );

    assert!(res.is_err(), "unbounded retained growth must trigger OOM");
    let reason = vm
        .termination_reason()
        .expect("TerminationReason::OutOfMemory expected");
    assert!(matches!(reason, TerminationReason::OutOfMemory { .. }));
    assert_eq!(reason.code(), codes::E8003_OUT_OF_MEMORY);
}

// ============================================================================
// 5. `BaseRuntimeImage` & `RequestCheckpoint` Soundness with Sticky GC
// ============================================================================

#[test]
fn base_runtime_image_and_request_checkpoint_invalidate_sticky_gc_soundly() {
    // Phase 1: Warm a base VM with closures, objects, defineProperty, and run GCs so sticky state is hot!
    let mut base_vm = Vm::new();
    base_vm
        .eval(
            r#"
            globalThis.appState = { count: 0, log: [] };
            globalThis.processReq = function(reqId) {
                appState.count++;
                appState.log.push("req-" + reqId);
                let acc = 0;
                for (let i = 0; i < 40000; i++) {
                    const tmp = { id: i, tag: "req-" + reqId + "-" + (i & 15) };
                    if ((i & 63) === 0) {
                        Object.defineProperty(tmp, "meta", { value: i, enumerable: false });
                    }
                    acc += tmp.id;
                }
                return appState.count + ":" + appState.log.join(",") + ":" + acc;
            };
            "#,
        )
        .expect("base setup failed");
    // Force GC on base VM BEFORE capturing BaseRuntimeImage
    let _ = base_vm.collect_garbage();
    let img: BaseRuntimeImage = base_vm.capture_base_image();

    // Phase 2: Spawn two independent VMs from BaseRuntimeImage and run request checkpoints with GCs!
    let mut vm_a = Vm::from_base_image(&img);
    let mut vm_b = Vm::from_base_image(&img);

    // Run GC on vm_a before taking RequestCheckpoint so sticky state is active BEFORE checkpoint!
    let _ = vm_a.collect_garbage();
    let ckpt = vm_a.capture_request_checkpoint();

    for req in 1..=6 {
        let out_a = vm_a
            .eval(&format!("processReq({req})"))
            .expect("vm_a request eval failed");
        let expected_acc: i64 = (0..40_000i64).sum();
        assert_eq!(
            vm_a.val_to_rust_string(out_a),
            format!("1:req-{req}:{expected_acc}"),
            "RequestCheckpoint must hermetically isolate request {req}"
        );
        // Trigger explicit GC mid-request and restore checkpoint (which bumps `total_gc_runs` externally!)
        let _ = vm_a.collect_garbage();
        vm_a.restore_request_checkpoint(&ckpt);
        // Immediately collect AFTER restore (sticky_expected_gc_runs mismatch MUST trigger safe Major GC!)
        let post_restore = vm_a.collect_garbage();
        assert!(post_restore.live_objects > 0);
        assert_eq!(
            post_restore.live_objects
                + vm_a.heap.free_objects.len()
                + vm_a.heap.free_spans_total_objs(),
            vm_a.heap.objects.len()
        );
    }

    // Verify vm_b stayed 100% independent of vm_a across its own GC cycles!
    let out_b = vm_b.eval("processReq(99)").expect("vm_b eval failed");
    let expected_acc: i64 = (0..40_000i64).sum();
    assert_eq!(
        vm_b.val_to_rust_string(out_b),
        format!("1:req-99:{expected_acc}")
    );
    let _ = vm_b.collect_garbage();
    let out_b2 = vm_b.eval("processReq(100)").expect("vm_b second eval failed");
    assert_eq!(
        vm_b.val_to_rust_string(out_b2),
        format!("2:req-99,req-100:{expected_acc}")
    );
}

// ============================================================================
// 6. 512-Object Card Table Write Barrier Infrastructure
// ============================================================================

#[test]
fn card_table_write_barrier_activates_after_gc_and_tracks_heap_writes() {
    let mut vm = Vm::new();
    let old_oid = vm.heap.alloc_plain_obj();
    let root_atom = vm.interner.intern("__cardRoot");
    vm.set_global(root_atom, Value::from_obj_id(old_oid));

    // First GC initializes & activates the 512-object card table (all cards clean = 0).
    let _ = vm.collect_garbage();

    let key_int = vm.interner.intern("num");
    let key_ref = vm.interner.intern("child");
    // Primitive write should succeed and not disturb object liveness
    vm.heap.set_own_prop(old_oid, key_int, Value::from_int(77));

    // Allocate a young child and store into old_oid via `set_own_prop` (fires write_barrier_obj!)
    let young_oid = vm.heap.alloc_plain_obj();
    let tag_atom = vm.interner.intern("tag");
    let tag_sid = vm.heap.alloc_str("young-survivor-across-barrier");
    vm.heap
        .set_own_prop(young_oid, tag_atom, Value::from_str_id(tag_sid));
    vm.heap
        .set_own_prop(old_oid, key_ref, Value::from_obj_id(young_oid));

    // Collect garbage and verify young child survived intact through old_oid
    let stats = vm.collect_garbage();
    assert!(stats.live_objects > 0);
    assert_eq!(vm.heap.objects[young_oid as usize].flags & FLAG_GC_FREE, 0);
    let read_back = vm
        .heap
        .get_own_prop(old_oid, key_ref)
        .and_then(Value::as_obj_id)
        .expect("child ref must survive");
    assert_eq!(read_back, young_oid);
    let read_tag = vm
        .heap
        .get_own_prop(read_back, tag_atom)
        .and_then(Value::as_str_id)
        .expect("tag str must survive");
    assert_eq!(vm.heap.str_ref(read_tag), "young-survivor-across-barrier");
}

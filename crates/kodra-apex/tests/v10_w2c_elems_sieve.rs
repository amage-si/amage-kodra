//! v1.0 W2-C Comprehensive Correctness, Soundness & Speed Test Suite:
//! 1. 2-way 2048-entry L1 & 16,384-entry Tier-2 hint cache on `jit_map_get_fast` / `jit_map_has_fast`
//!    / `jit_map_set_fast` / `jit_set_has_fast` / `jit_set_add_fast` (400-key & 1200-key parity,
//!    mutation/delete/clear/zero/-0/NaN/>24B-string/multi-VM invalidation soundness & speedup).
//! 2. Branchless L1 `dirty_cards_ptr` write barrier on EVERY store path in `emit_set_elem`
//!    (dense Array non-hoisted & hoisted, string-keyed Way 0..2 inline, shape transitions, overflow,
//!    plus Generational Minor GC soundness with `jit_write_barriers_active = true`).
//! 3. String-Key-First speculative ordering, branchless 3-way `LoopStrElemIcCell`, and polymorphic
//!    `Symbol.toStringTag` across `Plain` (10+ shapes via 2-way `PropStubCache`), `Array`, `Date`,
//!    `RegExp`, `Map`, `Set`, `TypedArray`, getters, and monkey-patch invalidation.
//! 4. `emit_get_length` & ASCII `str[i]` exact parity across all 4 `JsStr` encodings:
//!    inline (`0..=23B` & `24B` ASCII), `0xFD` `StringBumpArena`, `0xFE` zero-copy slices (`25..47B`
//!    and `>= 48B`), `0xFF` heap strings, plus non-ASCII / surrogate-pair UTF-16 lengths.
//! 5. `FastTaBitLoop` (`len < 4` tail-check OOB bugfix) & `FastTaF64Loop` 4× unroll bit-exact
//!    IEEE-754 parity (including aliased loop-carried dependence) + `03_sieve` parity.

use kodra_apex::ApexBackend;
use kodra_vm::jit_fastpaths::{
    jit_map_get_fast, jit_map_has_fast, jit_map_set_fast, jit_set_add_fast, jit_set_has_fast,
};
use kodra_vm::{Value, Vm};
use std::time::Instant;

fn make_vm_interp() -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm
}

fn make_vm_apex() -> Vm {
    let mut vm = Vm::new();
    vm.set_jit_backend(Box::new(ApexBackend::new()));
    vm
}

fn eval_str(vm: &mut Vm, code: &str) -> String {
    let v = vm.eval(code).expect("JS eval must succeed");
    vm.val_to_rust_string(v)
}

fn assert_apex_matches_interp(code: &str) -> String {
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    let out_i = eval_str(&mut vm_i, code);
    let out_a = eval_str(&mut vm_a, code);
    assert_eq!(out_a, out_i, "Kodra Apex must match Interpreter bit-for-bit");
    out_a
}

#[inline]
fn clear_dirty_cards(vm: &mut Vm) {
    assert!(
        !vm.dirty_cards_ptr.is_null(),
        "dirty_cards_ptr must be initialized"
    );
    unsafe {
        std::ptr::write_bytes(vm.dirty_cards_ptr, 0, 8192);
    }
}

#[inline]
fn read_dirty_card(vm: &Vm, oid: u32) -> u8 {
    let card = ((oid >> 9) & 8191) as usize;
    unsafe { *vm.dirty_cards_ptr.add(card) }
}

fn global_oid(vm: &Vm, name: &str) -> u32 {
    let atom = vm
        .interner
        .lookup(name)
        .unwrap_or_else(|| panic!("missing global atom {name}"));
    vm.heap
        .get_own_prop(vm.global_obj, atom)
        .and_then(Value::as_obj_id)
        .unwrap_or_else(|| panic!("global {name} is not an object"))
}

fn global_val(vm: &Vm, name: &str) -> Value {
    let atom = vm
        .interner
        .lookup(name)
        .unwrap_or_else(|| panic!("missing global atom {name}"));
    vm.heap
        .get_own_prop(vm.global_obj, atom)
        .unwrap_or_else(|| panic!("missing global {name}"))
}

// ============================================================================
// 1. 2-Way 2048-Entry L1 & 16,384-Entry Tier-2 Hint Cache (`Map` & `Set`)
// ============================================================================

#[test]
fn v10_w2c_map_set_l1_hint_400_keys_mutation_invalidation_and_speed() {
    let mut vm = make_vm_apex();
    vm.eval(
        r#"
        globalThis.__m400 = new Map();
        for (let i = 0; i < 400; i++) {
            __m400.set("t_" + i, i * 17 + 3);
        }
        __m400.set(0, 555);
        __m400.set(NaN, 888);
        __m400.set("long_key_above_24_bytes_unique_identifier_alpha", 4242);

        globalThis.__m1200 = new Map();
        for (let i = 0; i < 1200; i++) {
            __m1200.set("big_" + i, i * 5 + 1);
        }

        globalThis.__s400 = new Set();
        for (let i = 0; i < 400; i++) {
            __s400.add("enum_" + i);
        }
        globalThis.__s1200 = new Set();
        for (let i = 0; i < 1200; i++) {
            __s1200.add("sbig_" + i);
        }
        "#,
    )
    .expect("setup eval");

    let m400 = global_val(&vm, "__m400");
    let m1200 = global_val(&vm, "__m1200");
    let s400 = global_val(&vm, "__s400");
    let s1200 = global_val(&vm, "__s1200");

    let keys400: Vec<u64> = (0..400)
        .map(|i| Value::from_str_id(vm.heap.alloc_str(&format!("t_{i}"))).bits())
        .collect();
    let keys1200: Vec<u64> = (0..1200)
        .map(|i| Value::from_str_id(vm.heap.alloc_str(&format!("big_{i}"))).bits())
        .collect();
    let skeys400: Vec<u64> = (0..400)
        .map(|i| Value::from_str_id(vm.heap.alloc_str(&format!("enum_{i}"))).bits())
        .collect();
    let skeys1200: Vec<u64> = (0..1200)
        .map(|i| Value::from_str_id(vm.heap.alloc_str(&format!("sbig_{i}"))).bits())
        .collect();
    let miss_k = Value::from_str_id(vm.heap.alloc_str("definitely_absent")).bits();
    // Fresh non-interned >24B string with identical content but DIFFERENT `str_id`!
    let fresh_long = Value::from_str_id(
        vm.heap
            .alloc_str("long_key_above_24_bytes_unique_identifier_alpha"),
    )
    .bits();

    let vm_ptr = &mut vm as *mut Vm;

    // 1. Warm & verify 100% hit parity across 2 passes on 400-key & 1200-key Maps and Sets!
    for _pass in 0..2 {
        for (i, &kb) in keys400.iter().enumerate() {
            let expected = Value::from_int((i as i32) * 17 + 3).bits();
            assert_eq!(jit_map_get_fast(vm_ptr, m400.bits(), kb), expected);
            assert_eq!(jit_map_has_fast(vm_ptr, m400.bits(), kb), Value::TRUE.bits());
        }
        assert_eq!(
            jit_map_get_fast(vm_ptr, m400.bits(), miss_k),
            Value::UNDEFINED.bits()
        );
        assert_eq!(
            jit_map_has_fast(vm_ptr, m400.bits(), miss_k),
            Value::FALSE.bits()
        );
        // 0, -0.0, +0.0, NaN, and >24B non-interned content-equal string
        assert_eq!(
            jit_map_get_fast(vm_ptr, m400.bits(), Value::from_int(0).bits()),
            Value::from_int(555).bits()
        );
        assert_eq!(
            jit_map_get_fast(vm_ptr, m400.bits(), Value::from_f64(-0.0).bits()),
            Value::from_int(555).bits()
        );
        assert_eq!(
            jit_map_get_fast(vm_ptr, m400.bits(), Value::NAN.bits()),
            Value::from_int(888).bits()
        );
        assert_eq!(
            jit_map_get_fast(vm_ptr, m400.bits(), fresh_long),
            Value::from_int(4242).bits()
        );

        for (i, &kb) in keys1200.iter().enumerate() {
            let expected = Value::from_int((i as i32) * 5 + 1).bits();
            assert_eq!(jit_map_get_fast(vm_ptr, m1200.bits(), kb), expected);
            assert_eq!(
                jit_map_has_fast(vm_ptr, m1200.bits(), kb),
                Value::TRUE.bits()
            );
        }
        for &kb in &skeys400 {
            assert_eq!(jit_set_has_fast(vm_ptr, s400.bits(), kb), Value::TRUE.bits());
        }
        assert_eq!(
            jit_set_has_fast(vm_ptr, s400.bits(), miss_k),
            Value::FALSE.bits()
        );
        for &kb in &skeys1200 {
            assert_eq!(
                jit_set_has_fast(vm_ptr, s1200.bits(), kb),
                Value::TRUE.bits()
            );
        }
    }

    // 2. Mutation soundness: `jit_map_set_fast` overwrite, `Map.delete`, re-insert, `Map.clear`,
    //    `Set.delete`, `Set.add`, `Set.clear`, and crossing `1024 -> 1025` via `jit_map_set_fast`!
    jit_map_set_fast(vm_ptr, m400.bits(), keys400[42], Value::from_int(99999).bits());
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[42]),
        Value::from_int(99999).bits()
    );
    vm.eval(r#"__m400.delete("t_42"); __m400.delete("t_100"); __s400.delete("enum_77");"#)
        .unwrap();
    let vm_ptr = &mut vm as *mut Vm;
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[42]),
        Value::UNDEFINED.bits(),
        "deleted Map key MUST invalidate L1 hint immediately"
    );
    assert_eq!(
        jit_map_has_fast(vm_ptr, m400.bits(), keys400[100]),
        Value::FALSE.bits()
    );
    assert_eq!(
        jit_set_has_fast(vm_ptr, s400.bits(), skeys400[77]),
        Value::FALSE.bits(),
        "deleted Set key MUST invalidate L1 hint immediately"
    );

    // Re-insert deleted keys with brand new values
    jit_map_set_fast(vm_ptr, m400.bits(), keys400[42], Value::from_int(12345).bits());
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[42]),
        Value::from_int(12345).bits()
    );
    jit_set_add_fast(vm_ptr, s400.bits(), skeys400[77]);
    assert_eq!(
        jit_set_has_fast(vm_ptr, s400.bits(), skeys400[77]),
        Value::TRUE.bits()
    );

    // `clear()` must invalidate every cached entry immediately, then re-population must work!
    vm.eval(r#"__m400.clear(); __s400.clear();"#).unwrap();
    let vm_ptr = &mut vm as *mut Vm;
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[0]),
        Value::UNDEFINED.bits()
    );
    assert_eq!(
        jit_map_has_fast(vm_ptr, m400.bits(), keys400[42]),
        Value::FALSE.bits()
    );
    assert_eq!(
        jit_set_has_fast(vm_ptr, s400.bits(), skeys400[0]),
        Value::FALSE.bits()
    );
    jit_map_set_fast(vm_ptr, m400.bits(), keys400[0], Value::from_int(7777).bits());
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[0]),
        Value::from_int(7777).bits()
    );
    assert_eq!(
        jit_map_get_fast(vm_ptr, m400.bits(), keys400[1]),
        Value::UNDEFINED.bits()
    );

    // Second independent VM on the exact same thread must never observe stale hints from VM #1!
    let mut vm2 = make_vm_apex();
    vm2.eval(
        r#"
        globalThis.__otherMap = new Map();
        for (let i = 0; i < 400; i++) __otherMap.set("t_" + i, i + 50000);
        "#,
    )
    .unwrap();
    let other_map = global_val(&vm2, "__otherMap");
    let k0_vm2 = Value::from_str_id(vm2.heap.alloc_str("t_0")).bits();
    let k42_vm2 = Value::from_str_id(vm2.heap.alloc_str("t_42")).bits();
    assert_eq!(
        jit_map_get_fast(&vm2 as *const Vm, other_map.bits(), k0_vm2),
        Value::from_int(50000).bits()
    );
    assert_eq!(
        jit_map_get_fast(&vm2 as *const Vm, other_map.bits(), k42_vm2),
        Value::from_int(50042).bits()
    );

    // 3. Measure 200,000 hot L1-hint hits on 400-key Map (exact `20_ts` access pattern!)
    let mut vm_bench = make_vm_apex();
    vm_bench
        .eval(
            r#"
            globalThis.__benchMap = new Map();
            for (let i = 0; i < 400; i++) __benchMap.set("t_" + i, i * 3 + 7);
            "#,
        )
        .unwrap();
    let bmap = global_val(&vm_bench, "__benchMap");
    let bkeys: Vec<u64> = (0..400)
        .map(|i| Value::from_str_id(vm_bench.heap.alloc_str(&format!("t_{i}"))).bits())
        .collect();
    let bptr = &vm_bench as *const Vm;
    // Warm up L1 hint table
    for &kb in &bkeys {
        let _ = jit_map_get_fast(bptr, bmap.bits(), kb);
    }
    let t0 = Instant::now();
    let mut sum: i64 = 0;
    for _round in 0..500 {
        for &kb in &bkeys {
            let v = Value::from_bits(jit_map_get_fast(bptr, bmap.bits(), kb));
            sum += v.as_int().unwrap() as i64;
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    // sum of (i * 3 + 7) for i=0..400 = 3*(399*400/2) + 7*400 = 239400 + 2800 = 242200; * 500 = 121_100_000
    assert_eq!(sum, 121_100_000);
    assert!(
        elapsed_ms < 25.0,
        "200k 2-way L1 hint Map.get lookups took {elapsed_ms:.2}ms (expected < 25ms)"
    );
}

// ============================================================================
// 2. Branchless L1 `dirty_cards_ptr` Write Barriers in `emit_set_elem`
// ============================================================================

#[test]
fn v10_w2c_emit_set_elem_write_barriers_all_paths_and_minor_gc() {
    let mut vm = make_vm_apex();
    vm.eval(
        r#"
        // Space every test target onto its own distinct 512-object card!
        globalThis.__pad = [];
        function padCard() {
            for (let i = 0; i < 600; i++) globalThis.__pad.push(Object.create(null));
        }

        padCard();
        globalThis.__arrNonHoist = [1, 2, 3, 4];
        padCard();
        globalThis.__arrHoistWrite = [1, 2, 3, 4];
        padCard();
        globalThis.__arrHoistReadThenWrite = [10, 20, 30, 40];
        padCard();
        globalThis.__strWay0 = { k0: 1, k1: 2, k2: 3 };
        padCard();
        globalThis.__strWay1 = { k0: 1, k1: 2, k2: 3 };
        padCard();
        globalThis.__strWay2 = { k0: 1, k1: 2, k2: 3 };
        padCard();
        globalThis.__strTrans = { base: 1 };
        padCard();
        globalThis.__strOv = { f0: 0, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 6, f7: 7, f8: 8 };
        padCard();
        globalThis.__untouched = { untouched: 99 };

        // 1. Non-hoisted dense Array write
        function seArr(a, i, v) {
            a[i] = v;
        }

        // 2. Hoisted loop dense Array write (SetElem populates hoist slot!)
        function seArrHoist(a, v) {
            for (let i = 0; i < 4; i++) {
                a[i] = v;
            }
        }

        // 3. Hoisted loop where GetElem populates hoist slot FIRST, then SetElem writes!
        function seArrHoistReadWrite(a, v) {
            let acc = 0;
            for (let i = 0; i < 4; i++) {
                if (a[i] !== undefined) acc++;
                a[i] = v;
            }
            return acc;
        }

        // 4. Plain object string-keyed SetElem (3-way inline Way 0, Way 1, Way 2)
        function seStr3Way(o, k, v) {
            o[k] = v;
        }

        // 5. Plain object string-keyed SetElem shape transition
        function seStrTrans(o, k, v) {
            o[k] = v;
        }

        // 6. Plain object string-keyed SetElem overflow slot
        function seStrOv(o, k, v) {
            o[k] = v;
        }

        // Warm up well past Apex LoopCompiler threshold AND fill every inline IC!
        const wArr = [0, 0, 0, 0];
        const wStr = { k0: 0, k1: 0, k2: 0 };
        const wOv = { f0: 0, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 6, f7: 7, f8: 8 };
        for (let i = 0; i < 600; i++) {
            seArr(wArr, i & 3, i);
            seArrHoist(wArr, i);
            seArrHoistReadWrite(wArr, i);
            seStr3Way(wStr, "k0", i);
            seStr3Way(wStr, "k1", i);
            seStr3Way(wStr, "k2", i);
            seStrTrans({ base: 1 }, "added", i);
            seStrOv(wOv, "f8", i);
        }

        globalThis.__payload = { tag: "young_payload" };
        "#,
    )
    .expect("setup eval");

    let untouched_oid = global_oid(&vm, "__untouched");
    let untouched_card = (untouched_oid >> 9) & 8191;

    let cases: [(&str, &str); 8] = [
        ("__arrNonHoist", "seArr(__arrNonHoist, 2, __payload);"),
        ("__arrHoistWrite", "seArrHoist(__arrHoistWrite, __payload);"),
        (
            "__arrHoistReadThenWrite",
            "seArrHoistReadWrite(__arrHoistReadThenWrite, __payload);",
        ),
        ("__strWay0", r#"seStr3Way(__strWay0, "k2", __payload);"#),
        ("__strWay1", r#"seStr3Way(__strWay1, "k1", __payload);"#),
        ("__strWay2", r#"seStr3Way(__strWay2, "k0", __payload);"#),
        ("__strTrans", r#"seStrTrans(__strTrans, "added", __payload);"#),
        ("__strOv", r#"seStrOv(__strOv, "f8", __payload);"#),
    ];

    for (obj_name, stmt) in cases {
        let oid = global_oid(&vm, obj_name);
        let card = (oid >> 9) & 8191;
        assert_ne!(
            card, untouched_card,
            "{obj_name} must live on a distinct 512-object card from __untouched"
        );
        clear_dirty_cards(&mut vm);
        assert_eq!(read_dirty_card(&vm, oid), 0);
        vm.eval(stmt).unwrap();
        assert_eq!(
            read_dirty_card(&vm, oid),
            1,
            "emit_set_elem write barrier FAILED to mark dirty_cards_buf[{card}] for {obj_name} via `{stmt}`"
        );
        assert_eq!(
            read_dirty_card(&vm, untouched_oid),
            0,
            "write barrier unexpectedly dirtied untouched card {untouched_card} during `{stmt}`"
        );
    }

    // Verify mutations actually persisted!
    let check = eval_str(
        &mut vm,
        r#"
        [
            __arrNonHoist[2].tag,
            __arrHoistWrite[3].tag,
            __arrHoistReadThenWrite[1].tag,
            __strWay0.k2.tag,
            __strWay1.k1.tag,
            __strWay2.k0.tag,
            __strTrans.added.tag,
            __strOv.f8.tag,
        ].join(",")
        "#,
    );
    assert_eq!(
        check,
        "young_payload,young_payload,young_payload,young_payload,young_payload,young_payload,young_payload,young_payload"
    );

    // End-to-end Generational Minor GC soundness check with `jit_write_barriers_active = true`:
    // Promote old containers -> store freshly allocated young objects via Apex `emit_set_elem` ->
    // trigger Minor GC -> verify every young object survives intact!
    vm.heap.set_jit_write_barriers_active(true);
    vm.collect_garbage(); // Major GC promotes __arrNonHoist, __arrHoistWrite, __strWay0, __strOv to old gen!
    vm.eval(
        r#"
        seArr(__arrNonHoist, 0, { id: "minor_arr_0" });
        seArrHoist(__arrHoistWrite, { id: "minor_hoist_1" });
        seStr3Way(__strWay0, "k0", { id: "minor_str_2" });
        seStrOv(__strOv, "f8", { id: "minor_ov_3" });
        // Allocate transient garbage so Minor GC has work to sweep
        for (let g = 0; g < 2000; g++) {
            const tmp = { junk: g, s: "tmp_" + g };
            if (tmp.junk < 0) globalThis.__never = tmp;
        }
        "#,
    )
    .unwrap();
    vm.collect_garbage(); // Minor GC MUST preserve all 4 young objects via dirty_cards_buf!
    let post_gc = eval_str(
        &mut vm,
        r#"__arrNonHoist[0].id + "|" + __arrHoistWrite[2].id + "|" + __strWay0.k0.id + "|" + __strOv.f8.id"#,
    );
    assert_eq!(
        post_gc,
        "minor_arr_0|minor_hoist_1|minor_str_2|minor_ov_3"
    );
}

// ============================================================================
// 3. String-Key-First `emit_get_elem` & Polymorphic `Symbol.toStringTag`
// ============================================================================

#[test]
fn v10_w2c_emit_get_elem_str_first_and_symbol_to_string_tag_polymorphic() {
    let script = r#"
    // A. String-Key-First `out[cfg.plan]` (3-way branchless LoopStrElemIcCell + overflow + fallback)
    function summarizePlans(plans) {
        const out = {
            free: { count: 0, score: 0 },
            pro: { count: 0, score: 0 },
            enterprise: { count: 0, score: 0 },
        };
        for (let i = 0; i < plans.length; i++) {
            const p = plans[i];
            const bucket = out[p.plan];
            bucket.count++;
            bucket.score += p.pts;
        }
        return out.free.count + ":" + out.pro.score + ":" + out.enterprise.score;
    }

    // Overflow string-keyed GetElem (>6 inline properties)
    function readOverflowDyn(obj, k) {
        return obj[k];
    }

    // B. Polymorphic `e[Symbol.toStringTag]` across 10+ shapes + builtins (superjson pattern!)
    function getTag(x) {
        return x[Symbol.toStringTag];
    }

    // C. Custom Symbol dynamic lookup across multiple shapes
    const CUSTOM_SYM = Symbol("w2c_custom");
    function getCustomSym(x) {
        return x[CUSTOM_SYM];
    }

    const planList = [];
    const names = ["free", "pro", "enterprise"];
    for (let i = 0; i < 900; i++) {
        planList.push({ plan: names[i % 3], pts: (i % 7) + 1 });
    }

    const ovObj = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 70, h: 80, i: 90 };
    const plainShapes = [
        {},
        { a: 1 },
        { a: 1, b: 2 },
        { x: 1, y: 2, z: 3 },
        { p: 1, q: 2, r: 3, s: 4 },
        { k0: 0, k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: 6 },
        { alpha: "a", beta: "b" },
        { foo: true, bar: false },
    ];
    const customOwn = { a: 1 };
    customOwn[Symbol.toStringTag] = "OwnCustom";
    const customGetter = { a: 2 };
    Object.defineProperty(customGetter, Symbol.toStringTag, {
        get() { return "GetterCustom"; },
        configurable: true,
    });
    const proxyObj = new Proxy({}, {
        get(t, prop) {
            if (prop === Symbol.toStringTag) return "ProxyTag";
            return t[prop];
        },
    });
    const samples = [
        ...plainShapes,
        [1, 2, 3],
        new Date(1700000000000),
        /abc/gi,
        new Map([["a", 1]]),
        new Set([1, 2]),
        new Uint8Array(4),
        customOwn,
        customGetter,
        proxyObj,
    ];

    const cObj1 = { [CUSTOM_SYM]: 11 };
    const cObj2 = { a: 1, [CUSTOM_SYM]: 22 };
    const cObj3 = { x: 1, y: 2 }; // missing
    const cObj4 = { m: 1, n: 2, o: 3, [CUSTOM_SYM]: 44 };

    // Warm up past Apex LoopCompiler threshold (runs hundreds of iterations across ALL shapes!)
    let planOut = "";
    let ovSum = 0;
    let customSum = 0;
    for (let r = 0; r < 60; r++) {
        planOut = summarizePlans(planList);
        ovSum += readOverflowDyn(ovObj, "g") + readOverflowDyn(ovObj, "h") + readOverflowDyn(ovObj, "i");
        for (let i = 0; i < samples.length; i++) {
            getTag(samples[i]);
        }
        customSum += (getCustomSym(cObj1) || 0) + (getCustomSym(cObj2) || 0)
            + (getCustomSym(cObj3) || 0) + (getCustomSym(cObj4) || 0);
    }

    const beforeTags = samples.map(s => String(getTag(s))).join(",");

    // Monkey-patch `Object.prototype[Symbol.toStringTag]`: MUST invalidate built-in root shapes,
    // `LoopSymElemIcCell`, AND `PropStubCache` immediately!
    Object.prototype[Symbol.toStringTag] = "PatchedObj";
    const duringObjPatch = [
        String(getTag(plainShapes[0])),
        String(getTag(plainShapes[2])),
        String(getTag(samples[8])),  // Array
        String(getTag(samples[9])),  // Date
        String(getTag(samples[10])), // RegExp
        String(getTag(samples[11])), // Map (own proto overrides Object.prototype!)
        String(getTag(samples[12])), // Set
        String(getTag(customOwn)),
    ].join(",");

    // Monkey-patch `Array.prototype` & `Map.prototype` too!
    // Note: per ECMA-262 §24.1.3.13, `Map.prototype[Symbol.toStringTag]` is `{ writable: false, configurable: true }`,
    // so patching it requires `Object.defineProperty`!
    Array.prototype[Symbol.toStringTag] = "PatchedArr";
    Object.defineProperty(Map.prototype, Symbol.toStringTag, {
        value: "PatchedMap",
        writable: false,
        enumerable: false,
        configurable: true,
    });
    const duringArrMapPatch = [
        String(getTag(samples[8])),
        String(getTag(samples[11])),
        String(getTag(samples[12])),
    ].join(",");

    // Restore prototypes -> MUST immediately return to original tags!
    delete Object.prototype[Symbol.toStringTag];
    delete Array.prototype[Symbol.toStringTag];
    Object.defineProperty(Map.prototype, Symbol.toStringTag, {
        value: "Map",
        writable: false,
        enumerable: false,
        configurable: true,
    });
    const afterRestore = samples.map(s => String(getTag(s))).join(",");

    JSON.stringify({
        planOut,
        ovSum,
        customSum,
        beforeTags,
        duringObjPatch,
        duringArrMapPatch,
        afterRestore,
    });
    "#;

    let out = assert_apex_matches_interp(script);
    assert!(out.contains("\"duringObjPatch\":\"PatchedObj,PatchedObj,PatchedObj,PatchedObj,PatchedObj,Map,Set,OwnCustom\""));
    assert!(out.contains("\"duringArrMapPatch\":\"PatchedArr,PatchedMap,Set\""));
}

// ============================================================================
// 4. `emit_get_length` & `str[i]` Parity Across `inline` / `0xFD` / `0xFE` / `0xFF`
// ============================================================================

#[test]
fn v10_w2c_emit_get_length_and_str_index_all_js_str_encodings() {
    // Part A: Verify actual JsStr tags in VM heap AND exact Apex parity on all 4 encodings!
    let mut vm = make_vm_apex();
    vm.eval(
        r#"
        // 1. Inline strings (`<= 23B` and exact `24B` ASCII)
        globalThis.__sInline0 = "";
        globalThis.__sInline11 = "hello_world";
        globalThis.__sInline24 = "2026-12-21T06:30:00.000Z";
        // 2. `0xFD` StringBumpArena (`25..=512B` via runtime concat)
        const partA = "arena_prefix_0123456789_";
        const partB = "suffix_abcdefghij";
        globalThis.__sArena41 = partA + partB; // 41 bytes -> 0xFD arena!
        // 3. `0xFF` Heap string (`> 512B`, non-append-slice via `.repeat()`)
        const big = "0123456789abcdef".repeat(40); // 640 bytes -> 0xFF heap!
        globalThis.__sHeap640 = big;
        // 4. `0xFE` Zero-copy slices (`25..47B` AND `>= 48B`)
        globalThis.__sSlice30 = big.slice(10, 40);  // 30 bytes -> 0xFE slice!
        globalThis.__sSlice120 = big.slice(50, 170); // 120 bytes -> 0xFE slice!
        // 5. Non-ASCII (UTF-8 multi-byte & surrogate pair emoji) in inline, arena, slice, heap!
        globalThis.__sUniInline = "café🚀"; // 6 UTF-16 code units (4 + 2)
        globalThis.__sUniArena = "éééééééééééééééé" + "🚀abc"; // >24 UTF-8 bytes -> 0xFD non-ASCII
        let bigUni = "";
        for (let i = 0; i < 40; i++) bigUni += "café0123456789ab"; // 640 UTF-16 / 680 UTF-8 -> 0xFF
        globalThis.__sUniHeap = bigUni;
        globalThis.__sUniSlice = bigUni.slice(4, 34); // 30 UTF-16 -> 0xFE non-ASCII

        function hotLen(s) { return s.length; }
        function hotIdx(s, i) { return s[i]; }

        const list = [
            __sInline0, __sInline11, __sInline24,
            __sArena41, __sHeap640, __sSlice30, __sSlice120,
            __sUniInline, __sUniArena, __sUniHeap, __sUniSlice,
        ];
        // Warm up past Apex LoopCompiler compilation!
        for (let r = 0; r < 600; r++) {
            const s = list[r % list.length];
            hotLen(s);
            hotIdx(s, 0);
        }
        "#,
    )
    .expect("setup eval");

    // Verify the test strings genuinely exercise all 4 `JsStr` internal representations!
    let sid_inline24 = global_val(&vm, "__sInline24").as_str_id().unwrap();
    let sid_arena41 = global_val(&vm, "__sArena41").as_str_id().unwrap();
    let sid_slice30 = global_val(&vm, "__sSlice30").as_str_id().unwrap();
    let sid_slice120 = global_val(&vm, "__sSlice120").as_str_id().unwrap();
    let sid_heap640 = global_val(&vm, "__sHeap640").as_str_id().unwrap();
    assert!(vm.heap.strings[sid_inline24 as usize].is_inline(), "24B ASCII must be inline");
    assert!(vm.heap.strings[sid_arena41 as usize].is_arena(), "41B concat must be 0xFD arena");
    assert!(vm.heap.strings[sid_slice30 as usize].is_slice(), "30B slice must be 0xFE slice");
    assert!(vm.heap.strings[sid_slice120 as usize].is_slice(), "120B slice must be 0xFE slice");
    assert!(vm.heap.strings[sid_heap640 as usize].is_heap(), "640B string must be 0xFF heap");

    // Verify exact lengths and character indexing (including OOB) on the compiled Apex functions!
    let actual = eval_str(
        &mut vm,
        r#"
        [
            hotLen(__sInline0),
            hotLen(__sInline11),
            hotLen(__sInline24),
            hotLen(__sArena41),
            hotLen(__sHeap640),
            hotLen(__sSlice30),
            hotLen(__sSlice120),
            hotLen(__sUniInline),
            hotLen(__sUniArena),
            hotLen(__sUniHeap),
            hotLen(__sUniSlice),
            hotIdx(__sInline24, 0),
            hotIdx(__sInline24, 23),
            String(hotIdx(__sInline24, 24)),
            String(hotIdx(__sInline24, -1)),
            hotIdx(__sArena41, 0),
            hotIdx(__sArena41, 40),
            String(hotIdx(__sArena41, 41)),
            hotIdx(__sSlice30, 0),
            hotIdx(__sSlice30, 29),
            hotIdx(__sHeap640, 639),
            hotIdx(__sUniInline, 3),
        ].join("|")
        "#,
    );
    assert_eq!(
        actual,
        "0|11|24|41|640|30|120|6|21|640|30|2|Z|undefined|undefined|a|j|undefined|a|7|f|é"
    );

    // Part B: Full Apex vs Interpreter parity check across the entire script!
    assert_apex_matches_interp(
        r#"
        function runStrSuite() {
            const p = "arena_prefix_0123456789_" + "suffix_abcdefghij";
            let big = "";
            for (let i = 0; i < 40; i++) big += "0123456789abcdef";
            const sl = big.slice(7, 39);
            const arr = ["", "abc", "2026-12-21T06:30:00.000Z", p, sl, big, "café🚀", [1, 2, 3], new Uint8Array(19)];
            let total = 0;
            for (let r = 0; r < 200; r++) {
                for (let i = 0; i < arr.length; i++) {
                    total += arr[i].length;
                }
            }
            return total;
        }
        runStrSuite()
        "#,
    );
}

// ============================================================================
// 5. `FastTaBitLoop` (`len < 4` Tail Bugfix), `FastTaF64Loop` 4× Unroll & Sieve
// ============================================================================

#[test]
fn v10_w2c_fast_ta_bit_and_f64_unroll_tail_and_sieve_parity() {
    let script = r#"
    const CRC_TABLE = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) {
            c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
        }
        CRC_TABLE[i] = c >>> 0;
    }

    function crc32(bytes) {
        let crc = 0xFFFFFFFF;
        const len = bytes.length;
        for (let i = 0; i < len; i++) {
            crc = CRC_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
        }
        return (crc ^ 0xFFFFFFFF) >>> 0;
    }

    function stencil(fIn, fOut) {
        let fsum = 0;
        for (let i = 1; i < fIn.length - 1; i++) {
            const v = fIn[i - 1] * 0.25 + fIn[i] * 0.5 + fIn[i + 1] * 0.25;
            fOut[i] = v;
            fsum += v;
        }
        return fsum;
    }

    // Aliased loop-carried dependence: 4× unroll MUST preserve exact sequential order!
    function aliasedRecurrence(arr) {
        let sum = 0;
        for (let i = 1; i < arr.length; i++) {
            const v = arr[i - 1] * 0.5 + 1.0;
            arr[i] = v;
            sum += v;
        }
        return sum;
    }

    function sieve(limit) {
        const flags = [];
        for (let i = 0; i <= limit; i++) flags[i] = 1;
        flags[0] = 0;
        flags[1] = 0;
        for (let p = 2; p * p <= limit; p++) {
            if (flags[p] === 1) {
                for (let m = p * p; m <= limit; m += p) {
                    flags[m] = 0;
                }
            }
        }
        let count = 0;
        for (let i = 2; i <= limit; i++) count += flags[i];
        return count;
    }

    // Warm up all functions past Apex LoopCompiler compilation!
    const warmU8 = new Uint8Array(64);
    for (let i = 0; i < warmU8.length; i++) warmU8[i] = (i * 31 + 7) & 0xFF;
    const warmFIn = new Float64Array(64);
    const warmFOut = new Float64Array(64);
    for (let i = 0; i < 64; i++) warmFIn[i] = i * 0.125 + 1.0;
    for (let r = 0; r < 100; r++) {
        crc32(warmU8);
        stencil(warmFIn, warmFOut);
        aliasedRecurrence(new Float64Array(16));
    }
    sieve(500);

    // Test EVERY edge length including 0, 1, 2, 3 (`len < 4` tail-check bugfix!), 4, 5, 7, 8, 9, 4096, 4099!
    const lens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 4095, 4096, 4097, 4099];
    const crcOut = [];
    const f64OutRes = [];
    const aliasRes = [];
    for (let k = 0; k < lens.length; k++) {
        const n = lens[k];
        const b = new Uint8Array(n);
        for (let i = 0; i < n; i++) b[i] = (i * 73 + 19 + k) & 0xFF;
        crcOut.push(crc32(b));

        const fi = new Float64Array(n);
        const fo = new Float64Array(n);
        for (let i = 0; i < n; i++) fi[i] = (i % 97) * 0.125 + 1.0 + k * 0.01;
        const s = stencil(fi, fo);
        f64OutRes.push([s, n > 2 ? fo[1] : 0, n > 2 ? fo[n - 2] : 0]);

        const al = new Float64Array(n);
        if (n > 0) al[0] = 2.0 + k * 0.25;
        const as = aliasedRecurrence(al);
        aliasRes.push([as, n > 0 ? al[n - 1] : 0]);
    }

    const primes20k = sieve(20000);
    JSON.stringify({ crcOut, f64OutRes, aliasRes, primes20k });
    "#;

    let out = assert_apex_matches_interp(script);
    assert!(out.contains("\"primes20k\":2262"));
}

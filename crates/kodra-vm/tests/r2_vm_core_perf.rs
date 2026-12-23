use kodra_bytecode::Op;
use kodra_vm::heap::{
    MapData, SetData, FLAG_HAS_OWN_META, SMALL_COLLECTION_LINEAR_LIMIT,
};
use kodra_vm::{Value, Vm};

#[test]
fn r2_dead_tail_truncation_and_forward_free_span_sweep() {
    let mut vm = Vm::new();
    // 1. Burst-allocate > 20,000 ephemeral objects and drop them -> GC should truncate dead tail!
    let res = vm
        .eval(
            r#"
            function burst() {
                let acc = 0;
                for (let i = 0; i < 25000; i++) {
                    const o = { a: i, b: i + 1 };
                    acc += o.b - o.a;
                }
                return acc;
            }
            burst()
            "#,
        )
        .expect("burst eval");
    assert_eq!(vm.val_to_rust_string(res), "25000");

    let stats_after = vm.collect_garbage();
    let len_after_trunc = vm.heap.objects.len();
    assert!(
        len_after_trunc < 16_000,
        "dead tail should truncate heap.objects.len() near live_tail ({} live), got {}",
        stats_after.live_objects,
        len_after_trunc
    );

    // 2. Mixed live + dead interleaved objects exercising forward rebuild_free_list_with_spans
    // (both >= 16 free spans and < 16 isolated free slots) across repeated GC & reuse cycles.
    let mixed = vm
        .eval(
            r#"
            const keep = [];
            for (let round = 0; round < 6; round++) {
                const batch = [];
                for (let i = 0; i < 1200; i++) {
                    const o = { r: round, i };
                    // Create runs of 1..5 dead and runs of 32 dead separated by live anchors
                    if (i % 40 === 0 || (i % 7 === 0 && i % 40 > 33)) {
                        batch.push(o);
                    }
                }
                if (round % 2 === 0) keep.push(batch);
            }
            let sum = 0;
            for (const b of keep) {
                for (const o of b) sum += o.r + o.i;
            }
            sum
            "#,
        )
        .expect("mixed live/dead");
    let stats_mixed = vm.collect_garbage();
    assert!(stats_mixed.live_objects > 0);
    // Re-read kept objects after GC to verify zero slot corruption
    let check_sum = vm
        .eval(
            r#"
            let s = 0;
            // Verify allocations after GC work seamlessly
            for (let i = 0; i < 5000; i++) {
                const t = { x: i, y: i * 2 };
                s += t.y - t.x;
            }
            s
            "#,
        )
        .expect("post-gc alloc");
    assert_eq!(vm.val_to_rust_string(check_sum), "12497500");
    assert!(!vm.val_to_rust_string(mixed).is_empty());

    // 3. RequestCheckpoint watermark MUST NOT be truncated below by dead-tail truncation.
    let mut vm_ckpt = Vm::new();
    vm_ckpt
        .eval("globalThis.__seed = []; for (let i = 0; i < 200; i++) globalThis.__seed.push({ i });")
        .expect("seed");
    let ckpt = vm_ckpt.capture_request_checkpoint();
    let wm_len = vm_ckpt.heap.objects.len();
    vm_ckpt
        .eval(
            r#"
            globalThis.__seed = null;
            for (let i = 0; i < 12000; i++) { const tmp = { v: i }; }
            "#,
        )
        .expect("post-ckpt burst");
    let _ = vm_ckpt.collect_garbage();
    assert!(
        vm_ckpt.heap.objects.len() >= wm_len,
        "dead-tail truncation must respect active RequestCheckpoint watermark ({wm_len}), got {}",
        vm_ckpt.heap.objects.len()
    );
    vm_ckpt.restore_request_checkpoint(&ckpt);
    let restored_len = vm_ckpt.eval("globalThis.__seed.length").expect("restored seed");
    assert_eq!(vm_ckpt.val_to_rust_string(restored_len), "200");
}

#[test]
fn r2_lazy_small_map_and_set_linear_to_hash_parity_and_gc_weak_compaction() {
    let mut vm = Vm::new();

    // 1. Unit test MapData lazy-linear (<= 16 entries, index.is_empty()) -> promotion (> 16)
    let mut map = MapData::default();
    let s_short_1 = Value::from_str_id(vm.heap.alloc_str("alpha"));
    let s_short_2 = Value::from_str_id(vm.heap.alloc_str("alpha")); // distinct/same string value
    let s_long_1 = Value::from_str_id(vm.heap.alloc_str("a-very-long-heap-allocated-string-key-0123456789"));
    let s_long_2 = Value::from_str_id(vm.heap.alloc_str("a-very-long-heap-allocated-string-key-0123456789"));
    let bi_1 = vm.eval("123456789012345678901234567890n").expect("bi1");
    let bi_2 = vm.eval("123456789012345678901234567890n").expect("bi2");

    // -0.0 and +0.0 collapse via SameValueZero
    assert!(map.set_val(&vm.heap, Value::from_f64(-0.0), Value::from_int(10), true));
    assert!(!map.set_val(&vm.heap, Value::from_int(0), Value::from_int(20), true));
    assert_eq!(map.get_val(&vm.heap, Value::from_f64(-0.0)), Some(Value::from_int(20)));
    assert_eq!(map.get_val(&vm.heap, Value::from_int(0)), Some(Value::from_int(20)));

    // NaN equals NaN via SameValueZero
    assert!(map.set_val(&vm.heap, Value::from_f64(f64::NAN), Value::from_int(99), true));
    assert!(!map.set_val(&vm.heap, Value::from_f64(f64::NAN), Value::from_int(100), true));
    assert_eq!(map.get_val(&vm.heap, Value::from_f64(f64::NAN)), Some(Value::from_int(100)));

    // Inline + heap string equality and BigInt value equality
    assert!(map.set_val(&vm.heap, s_short_1, Value::from_int(1), true));
    assert_eq!(map.get_val(&vm.heap, s_short_2), Some(Value::from_int(1)));
    assert!(map.set_val(&vm.heap, s_long_1, Value::from_int(2), true));
    assert_eq!(map.get_val(&vm.heap, s_long_2), Some(Value::from_int(2)));
    assert!(map.set_val(&vm.heap, bi_1, Value::from_int(3), true));
    assert_eq!(map.get_val(&vm.heap, bi_2), Some(Value::from_int(3)));

    assert!(map.index.is_empty(), "small Map <= 16 must keep index empty");
    assert_eq!(map.live_count, 5);
    assert!(map.delete_val(&vm.heap, s_short_2));
    assert!(!map.has_val(&vm.heap, s_short_1));
    assert_eq!(map.live_count, 4);
    assert!(map.index.is_empty());

    // Fill up to SMALL_COLLECTION_LINEAR_LIMIT + 5 to trigger promotion
    for i in 10..(10 + SMALL_COLLECTION_LINEAR_LIMIT as i32 + 5) {
        assert!(map.set_val(&vm.heap, Value::from_int(i), Value::from_int(i * 7), true));
    }
    assert!(!map.index.is_empty(), "Map > 16 must promote index");
    assert_eq!(map.get_val(&vm.heap, Value::from_f64(f64::NAN)), Some(Value::from_int(100)));
    assert_eq!(map.get_val(&vm.heap, s_long_2), Some(Value::from_int(2)));
    assert_eq!(map.get_val(&vm.heap, bi_2), Some(Value::from_int(3)));
    for i in 10..(10 + SMALL_COLLECTION_LINEAR_LIMIT as i32 + 5) {
        assert_eq!(map.get_val(&vm.heap, Value::from_int(i)), Some(Value::from_int(i * 7)));
    }
    assert!(map.delete_val(&vm.heap, Value::from_int(12)));
    assert!(!map.has_val(&vm.heap, Value::from_int(12)));

    // 2. Unit test SetData lazy-linear (<= 16 entries) -> promotion (> 16)
    let mut set = SetData::default();
    assert!(set.add_val(&vm.heap, Value::from_f64(-0.0), true));
    assert!(!set.add_val(&vm.heap, Value::from_int(0), true));
    assert!(set.add_val(&vm.heap, Value::from_f64(f64::NAN), true));
    assert!(!set.add_val(&vm.heap, Value::from_f64(f64::NAN), true));
    assert!(set.add_val(&vm.heap, s_long_1, true));
    assert!(set.has_val(&vm.heap, s_long_2));
    assert!(set.index.is_empty());
    assert!(set.delete_val(&vm.heap, Value::from_int(0)));
    assert!(!set.has_val(&vm.heap, Value::from_f64(-0.0)));
    for i in 1..=(SMALL_COLLECTION_LINEAR_LIMIT as i32 + 4) {
        assert!(set.add_val(&vm.heap, Value::from_int(i), true));
    }
    assert!(!set.index.is_empty(), "Set > 16 must promote index");
    assert!(set.has_val(&vm.heap, Value::from_f64(f64::NAN)));
    assert!(set.has_val(&vm.heap, s_long_2));
    assert!(set.has_val(&vm.heap, Value::from_int(SMALL_COLLECTION_LINEAR_LIMIT as i32 + 4)));

    // 3. GC weak-store compaction stays sound for WeakMap/WeakSet AND for lazy-linear
    // internal weak store maps (`index.is_empty()`, e.g., boxed Number primitives).
    let wm_res = vm
        .eval(
            r#"
            const wm = new WeakMap();
            const kept = [];
            const keptNums = [];
            for (let i = 0; i < 10; i++) {
                const k = { id: i };
                wm.set(k, i * 10);
                const bn = new Number(100 + i);
                if (i % 2 === 0) {
                    kept.push(k);
                    keptNums.push(bn);
                }
            }
            globalThis.__wm = wm;
            globalThis.__kept = kept;
            globalThis.__keptNums = keptNums;
            kept.length
            "#,
        )
        .expect("weakmap + boxed number setup");
    assert_eq!(vm.val_to_rust_string(wm_res), "5");
    // Simulate a lazy-linear internal primitive store map (`index.is_empty()` on maps with <= 16 entries)
    // and verify GC compaction preserves exact live entries without touching `index`!
    let mut cleared_store_mids = Vec::new();
    for (mid, m) in vm.heap.maps.iter_mut().enumerate() {
        if m.live_count >= 6 && m.entries.len() <= SMALL_COLLECTION_LINEAR_LIMIT {
            m.index.clear();
            cleared_store_mids.push(mid);
        }
    }
    let _ = vm.collect_garbage();
    for mid in &cleared_store_mids {
        assert!(
            vm.heap.maps[*mid].index.is_empty(),
            "lazy-linear weak store compaction must keep index empty"
        );
        // Re-materialize index before JS builtins read it (until builtins flips USE_LAZY_SMALL_MAP_INDEX)
        let mut entries_copy = Vec::new();
        for (idx, &(k, _)) in vm.heap.maps[*mid].entries.iter().enumerate() {
            if k != Value::EMPTY {
                entries_copy.push((k, idx));
            }
        }
        for (k, idx) in entries_copy {
            let oid_i = k.as_int_unchecked();
            let kh = if oid_i == 0 { 0u64 } else { k.bits() };
            vm.heap.maps[*mid].index.insert(kh, idx);
        }
    }
    let after_gc = vm
        .eval(
            r#"
            [
                globalThis.__kept.map(k => globalThis.__wm.get(k)).join(","),
                globalThis.__keptNums.map(n => n.valueOf()).join(","),
            ].join("|")
            "#,
        )
        .expect("weakmap + boxed num read after gc");
    assert_eq!(vm.val_to_rust_string(after_gc), "0,20,40,60,80|100,102,104,106,108");
}

#[test]
fn r2_object_to_string_fast_path_invalidation_and_base_image_roundtrip() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            const toS = Object.prototype.toString;
            function checkAll() {
                const args = (function() { return arguments; })(1, 2);
                const vals = [
                    undefined,
                    null,
                    true,
                    42,
                    "hi",
                    Symbol("s"),
                    123n,
                    {},
                    [1, 2],
                    function f() {},
                    new Date(0),
                    /abc/g,
                    new Error("e"),
                    new Map(),
                    new Set(),
                    args,
                    Object.create(null),
                    new Proxy({}, {}),
                    new Promise(() => {}),
                    new Uint8Array(2),
                    new WeakMap(),
                    new WeakSet(),
                    new ArrayBuffer(4),
                ];
                return vals.map(v => toS.call(v));
            }
            // Warm up to JIT tier (both `toS.call(v)` and direct `({}).toString()`!)
            let out;
            for (let i = 0; i < 600; i++) {
                out = checkAll();
            }
            const direct = ({ a: 1 }).toString();
            out.push(direct);
            out.join("|")
            "#,
        )
        .expect("object toString fast path");
    assert_eq!(
        vm.val_to_rust_string(res),
        "[object Undefined]|[object Null]|[object Boolean]|[object Number]|[object String]|[object Symbol]|[object BigInt]|[object Object]|[object Array]|[object Function]|[object Date]|[object RegExp]|[object Error]|[object Map]|[object Set]|[object Arguments]|[object Object]|[object Object]|[object Promise]|[object Uint8Array]|[object WeakMap]|[object WeakSet]|[object ArrayBuffer]|[object Object]"
    );

    // Custom [Symbol.toStringTag] own data, prototype data, and getter side effect!
    let custom = vm
        .eval(
            r#"
            const toS = Object.prototype.toString;
            let getterHits = 0;
            const ownTagged = { [Symbol.toStringTag]: "CustomOwn" };
            class ProtoTagged { get [Symbol.toStringTag]() { getterHits++; return "CustomGetter"; } }
            const pt = new ProtoTagged();
            const plain = { a: 1 };
            let r1 = "", r2 = "", r3 = "";
            for (let i = 0; i < 400; i++) {
                r1 = toS.call(ownTagged);
                r2 = toS.call(pt);
                r3 = toS.call(plain);
            }
            // Now mutate Object.prototype[Symbol.toStringTag] -> MUST invalidate fast path!
            Object.prototype[Symbol.toStringTag] = "PatchedRoot";
            const r4 = toS.call(plain);
            const r5 = toS.call([]);
            delete Object.prototype[Symbol.toStringTag];
            const r6 = toS.call(plain);
            [r1, r2, r3, getterHits, r4, r5, r6].join("|")
            "#,
        )
        .expect("custom toStringTag");
    assert_eq!(
        vm.val_to_rust_string(custom),
        "[object CustomOwn]|[object CustomGetter]|[object Object]|400|[object PatchedRoot]|[object PatchedRoot]|[object Object]"
    );

    // BaseRuntimeImage + RequestCheckpoint roundtrip preserves to_string_tag_bits & clears shape cache
    let vm_src = Vm::new();
    let img = vm_src.capture_base_image();
    let mut vm2 = Vm::from_base_image(&img);
    let ckpt = vm2.capture_request_checkpoint();
    let before_ckpt = vm2
        .eval("Object.prototype.toString.call(new Date(0)) + '|' + Object.prototype.toString.call(new Map())")
        .expect("base image toString");
    assert_eq!(vm2.val_to_rust_string(before_ckpt), "[object Date]|[object Map]");
    vm2.restore_request_checkpoint(&ckpt);
    let after_ckpt = vm2
        .eval("Object.prototype.toString.call(/x/) + '|' + Object.prototype.toString.call(new Set())")
        .expect("restored ckpt toString");
    assert_eq!(vm2.val_to_rust_string(after_ckpt), "[object RegExp]|[object Set]");
}

#[test]
fn r2_jit_call_at_fast_native_tags_object_is_date_math_min_max() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function runBatch(d, badDate) {
                let ok = true;
                // Object.is
                if (Object.is(0, -0) !== false) ok = false;
                if (Object.is(-0, -0) !== true) ok = false;
                if (Object.is(NaN, NaN) !== true) ok = false;
                if (Object.is(42, 42.0) !== true) ok = false;
                if (Object.is("hello", "hel" + "lo") !== true) ok = false;
                if (Object.is(99n, 99n) !== true) ok = false;
                if (Object.is({}, {}) !== false) ok = false;
                // Date.prototype.getTime & toISOString
                if (d.getTime() !== 1767225600123) ok = false;
                if (d.toISOString() !== "2026-01-01T00:00:00.123Z") ok = false;
                if (!Number.isNaN(badDate.getTime())) ok = false;
                // 2-arg Math.min & Math.max including -0/+0 and NaN
                if (Math.min(7, 3) !== 3) ok = false;
                if (Math.max(7, 3) !== 7) ok = false;
                if (Math.min(1.5, -2.5) !== -2.5) ok = false;
                if (Math.max(1.5, -2.5) !== 1.5) ok = false;
                if (1 / Math.min(-0, 0) !== -Infinity) ok = false;
                if (1 / Math.min(0, -0) !== -Infinity) ok = false;
                if (1 / Math.max(-0, 0) !== Infinity) ok = false;
                if (1 / Math.max(0, -0) !== Infinity) ok = false;
                if (!Number.isNaN(Math.min(NaN, 5))) ok = false;
                if (!Number.isNaN(Math.max(5, NaN))) ok = false;
                // Fallback non-numeric / variadic cases
                if (Math.min("4", 9) !== 4) ok = false;
                if (Math.max(1, 9, 3) !== 9) ok = false;
                return ok;
            }
            const d = new Date(1767225600123);
            const bad = new Date(NaN);
            let allOk = true;
            for (let i = 0; i < 800; i++) {
                if (!runBatch(d, bad)) allOk = false;
            }
            let isoErr = "", badReceiverErr = "";
            try { bad.toISOString(); } catch (e) { isoErr = e.name; }
            try { Date.prototype.toISOString.call({}); } catch (e) { badReceiverErr = e.name; }
            // Reassigning Math.min must bypass tag cleanly
            const savedMin = Math.min;
            Math.min = (a, b) => a + b;
            const patched = Math.min(3, 4);
            Math.min = savedMin;
            [allOk, isoErr, badReceiverErr, patched].join("|")
            "#,
        )
        .expect("fast native tags");
    assert_eq!(vm.val_to_rust_string(res), "true|RangeError|TypeError|7");
}

#[test]
fn r2_builtin_iters_clean_epoch_and_invalidation() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function sumAll(arr, map, set, str) {
                let s = 0;
                for (const x of arr) s += x;
                for (const pair of map) s += pair[0] + pair[1];
                for (const v of set) s += v;
                for (const ch of str) s += ch.charCodeAt(0);
                return s;
            }
            const arr = [1, 2, 3];
            const map = new Map([[10, 20], [30, 40]]);
            const set = new Set([5, 6]);
            const str = "AB";
            let total = 0;
            for (let i = 0; i < 400; i++) {
                total = sumAll(arr, map, set, str);
            }
            // Override Array.prototype[Symbol.iterator] -> MUST invalidate O(1) fast path
            // (for both `for..of arr` AND array destructuring `[dk, dv] = [10, 20]`)!
            const origArrIter = Array.prototype[Symbol.iterator];
            Array.prototype[Symbol.iterator] = function* () { yield 1000; };
            const overridden = sumAll(arr, map, set, str);
            const [dk, dv] = [10, 20];
            Array.prototype[Symbol.iterator] = origArrIter;
            // Override Map.prototype[Symbol.iterator] -> MUST invalidate too!
            const origMapIter = Map.prototype[Symbol.iterator];
            Map.prototype[Symbol.iterator] = function* () { yield [500, 500]; };
            const overriddenMap = sumAll(arr, map, set, str);
            Map.prototype[Symbol.iterator] = origMapIter;
            [total, overridden, overriddenMap, dk, dv === undefined].join(",")
            "#,
        )
        .expect("builtin iters epoch");
    // arr(6) + map(100) + set(11) + "AB"(65+66=131) = 248
    // overridden arr: 1000 + 100 + 11 + 131 = 1242
    // overridden map: 6 + 1000 + 11 + 131 = 1148
    assert_eq!(vm.val_to_rust_string(res), "248,1242,1148,1000,true");
}

#[test]
fn r2_set_prop_ic_writable_own_slot_on_has_own_meta_plain_object() {
    let mut vm = Vm::new();
    let oid = vm
        .eval(
            r#"
            const o = { a: 0, b: 0, _acc: 0 };
            Object.defineProperty(o, "ro", { value: 7, writable: false, enumerable: true, configurable: false });
            Object.defineProperty(o, "acc", {
                get() { return this._acc; },
                set(v) { this._acc = v * 2; },
                enumerable: true,
                configurable: true,
            });
            globalThis.__metaObj = o;
            o
            "#,
        )
        .expect("setup metaObj")
        .as_obj_id()
        .expect("obj id");
    assert_ne!(
        vm.heap.objects[oid as usize].flags & FLAG_HAS_OWN_META,
        0,
        "object with getter/non-writable prop should carry FLAG_HAS_OWN_META"
    );

    let res = vm
        .eval(
            r#"
            "use strict";
            const o = globalThis.__metaObj;
            function hotWrite(obj) {
                let sum = 0;
                for (let i = 0; i < 600; i++) {
                    obj.a = i;
                    obj.b = i + 1;
                    obj.acc = i;
                    sum += obj.a + obj.b + obj.acc;
                }
                return sum;
            }
            const sum = hotWrite(o);
            let roErr = "";
            try { o.ro = 999; } catch (e) { roErr = e.name; }
            [sum, o.a, o.b, o.acc, o.ro, roErr].join(",")
            "#,
        )
        .expect("hotWrite metaObj");
    // sum of i + (i+1) + 2i = 4i + 1 for i=0..599 = 4 * (599*600/2) + 600 = 718800 + 600 = 719400
    assert_eq!(vm.val_to_rust_string(res), "719400,599,600,1198,7,TypeError");
}

#[test]
fn r2_watched_proto_bits_high_atom_and_bytecode_constant_folding() {
    let mut vm = Vm::new();

    // 1. Flat watched_proto_bits bitset with high atom IDs (> 256)
    vm.eval(
        r#"
        const proto = {};
        for (let i = 0; i < 300; i++) {
            proto["__r2_unique_prop_" + i] = i;
        }
        const child = Object.create(proto);
        globalThis.__r2p = proto;
        globalThis.__r2c = child;
        "#,
    )
    .expect("setup high atom proto");
    let ep0 = vm.proto_epoch;
    vm.eval("globalThis.__r2p.__r2_unique_prop_295 = 999;")
        .expect("unwatched high atom overwrite");
    assert_eq!(
        vm.proto_epoch, ep0,
        "unwatched high-index own primitive overwrite must NOT bump proto_epoch"
    );
    let read_inherited = vm
        .eval("globalThis.__r2c.__r2_unique_prop_295")
        .expect("watch high atom via inherited read");
    assert_eq!(vm.val_to_rust_string(read_inherited), "999");
    let ep1 = vm.proto_epoch;
    vm.eval("globalThis.__r2p.__r2_unique_prop_295 = 1001;")
        .expect("watched high atom overwrite");
    assert!(
        vm.proto_epoch > ep1,
        "watched high-index atom overwrite MUST bump proto_epoch"
    );
    let after = vm
        .eval("globalThis.__r2c.__r2_unique_prop_295")
        .expect("read updated high atom");
    assert_eq!(vm.val_to_rust_string(after), "1001");

    // 2. Bytecode constant folding (`void 0`, `!0`, `!1`, `~0`, int binary ops, string concat)
    let fold_out = vm
        .eval(
            r#"
            let sideEffects = 0;
            function bump() { sideEffects++; return 42; }
            function folded() {
                const a = void 0;
                const b = !0;
                const c = !1;
                const d = ~0;
                const e = (1 << 4) | 3;
                const f = 10 + 20 - 5;
                const g = 6 * 7;
                const h = "hello" + "-" + "world";
                return [a === undefined, b, c, d, e, f, g, h].join("|");
            }
            const r1 = folded();
            const r2 = void bump();
            const negZero = Object.is(0 * -1, -0);
            const overflow = 2147483647 + 1;
            [r1, r2 === undefined, sideEffects, negZero, overflow].join(";")
            "#,
        )
        .expect("constant folding");
    assert_eq!(
        vm.val_to_rust_string(fold_out),
        "true|true|false|-1|19|25|42|hello-world;true;1;true;2147483648"
    );

    let folded_chunk = vm
        .program
        .chunks
        .iter()
        .find(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "folded"))
        .expect("folded chunk");
    let has_unfolded_ops = folded_chunk.code.iter().any(|ins| {
        matches!(
            ins.op,
            Op::Not | Op::BitNot | Op::Shl | Op::BitOr | Op::Add | Op::Sub | Op::Mul
        )
    });
    assert!(
        !has_unfolded_ops,
        "pure literal expressions in `folded()` should fold at compile time without runtime ops: {:?}",
        folded_chunk.code.iter().map(|i| i.op).collect::<Vec<_>>()
    );
}

#[test]
fn r2_prop_stub_proto_mask_invalidation_and_for_in_non_enum_cache() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Prototype stub invalidation across repeated proto_epoch mutations (bitmask sweep)
            class Base {
                greet() { return 1; }
            }
            class Child extends Base {}
            const c = new Child();
            function readMissingAndProto(o) {
                return (o.missingProp ?? 0) + o.greet();
            }
            let r1 = 0;
            for (let i = 0; i < 400; i++) r1 = readMissingAndProto(c);
            Base.prototype.missingProp = 10;
            Base.prototype.greet = function() { return 2; };
            let r2 = 0;
            for (let i = 0; i < 400; i++) r2 = readMissingAndProto(c);
            delete Base.prototype.missingProp;
            const r3 = readMissingAndProto(c);

            // 2. for..in on FLAG_HAS_OWN_META plain object with non-enumerable prop (shape_enum_keys_cache)
            const obj = { a: 1, b: 2 };
            Object.defineProperty(obj, "hidden", { value: 99, enumerable: false });
            function collectForIn(o) {
                const ks = [];
                for (const k in o) ks.push(k);
                return ks.join(",");
            }
            let fk = "";
            for (let i = 0; i < 300; i++) fk = collectForIn(obj);
            [r1, r2, r3, fk].join("|")
            "#,
        )
        .expect("prop stub mask + for..in");
    assert_eq!(vm.val_to_rust_string(res), "1|12|2|a,b");
}

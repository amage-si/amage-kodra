//! Permanent regression tests for v0.13.1 VM semantic parity fixes:
//! 1. `JSON.stringify` ECMA-262 `[[OwnPropertyKeys]]` integer-index ordering (`0..=4294967294`),
//!    non-index numeric strings (`4294967295`, `-0`, `01`, `000`, `010`, `00001`), deleted &
//!    reinserted keys, nested objects, and preservation of `\x01`-prefixed user keys in
//!    `json::json_stringify`.
//! 2. `JSON.stringify` array hole (`Value::EMPTY`) fallback consulting `Array.prototype[i]`
//!    (data value and getter) vs own `undefined` (`Value::UNDEFINED`) serializing as `null`
//!    without invoking prototype getters.
//! 3. `Map` and `Set` live iterators (`keys`/`values`/`entries`/`for..of`/`[...iter]`),
//!    `forEach`, and ES2025 Set operations after `clear()` and delete-to-empty, including:
//!    - multiple simultaneous cursors at different positions (including after last element
//!      before `done: true`),
//!    - permanently exhausted iterators never reviving after `clear() + set()/add()`,
//!    - repeated `clear()` cycles retaining zero tombstones (bounded `entries`/`items` memory),
//!    - `RequestCheckpoint` capture/restore preserving `entries_base`/`items_base`.

use kodra_vm::json::json_stringify;
use kodra_vm::{Value, Vm};

fn eval_str(src: &str) -> String {
    let mut vm = Vm::new();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(val)
}

#[test]
fn json_stringify_own_property_key_order_and_boundaries() {
    let out = eval_str(
        r#"
        const assert = (cond, msg) => { if (!cond) throw new Error("FAIL: " + msg); };

        // Minimal edge case: non-index before index.
        assert(JSON.stringify({ z: 1, 0: 2 }) === '{"0":2,"z":1}', "basic z then 0");

        // Boundary keys: canonical array indices 0..=4294967294 sorted numerically first;
        // non-index strings remain in chronological insertion order after indices.
        const doc = {};
        doc["z"] = 1;
        doc["4294967295"] = 2;
        doc["-0"] = 3;
        doc["01"] = 4;
        doc["000"] = 5;
        doc["010"] = 6;
        doc["00001"] = 7;
        doc["4294967294"] = 8;
        doc["10"] = 9;
        doc["2"] = 10;
        doc["0"] = 11;
        doc["extra"] = 12;
        delete doc["extra"];
        doc["extra"] = 13;

        const expected =
            '{"0":11,"2":10,"10":9,"4294967294":8,"z":1,"4294967295":2,"-0":3,"01":4,"000":5,"010":6,"00001":7,"extra":13}';
        assert(JSON.stringify(doc) === expected, "boundary keys got: " + JSON.stringify(doc));

        // Nested objects & arrays preserve exact key order inside fast-path roots too.
        const nested = { alpha: 1, inner: { b: 1, 20: 2, 3: 3, a: 4 }, list: [{ y: 1, 1: 2 }] };
        assert(
            JSON.stringify(nested) === '{"alpha":1,"inner":{"3":3,"20":2,"b":1,"a":4},"list":[{"1":2,"y":1}]}',
            "nested got: " + JSON.stringify(nested),
        );

        // Already-ordered objects keep fast-path parity across warm repeated calls.
        const ordered = { 0: "a", 2: "b", 10: "c", x: "d", y: "e" };
        for (let i = 0; i < 16; i++) {
            assert(
                JSON.stringify(ordered) === '{"0":"a","2":"b","10":"c","x":"d","y":"e"}',
                "ordered warm #" + i,
            );
        }

        // Delete non-index and reinsert moves it to the end of string keys, still after indices.
        const reinserted = { first: 1, second: 2, 5: 3 };
        delete reinserted.first;
        reinserted.first = 4;
        assert(
            JSON.stringify(reinserted) === '{"5":3,"second":2,"first":4}',
            "reinserted got: " + JSON.stringify(reinserted),
        );

        "ok"
        "#,
    );
    assert_eq!(out, "ok");
}

#[test]
fn json_stringify_internal_helper_reorders_indices_and_preserves_ctrl_keys() {
    let mut vm = Vm::new();
    let oid = vm.heap.alloc_plain_obj();
    let k_z = vm.interner.intern("z");
    let k_ctrl = vm.interner.intern("\x01user_key");
    let k_max_plus_1 = vm.interner.intern("4294967295");
    let k_max = vm.interner.intern("4294967294");
    let k_2 = vm.interner.intern("2");
    let k_0 = vm.interner.intern("0");
    vm.heap.set_own_prop(oid, k_z, Value::from_int(1));
    vm.heap.set_own_prop(oid, k_ctrl, Value::from_int(2));
    vm.heap.set_own_prop(oid, k_max_plus_1, Value::from_int(3));
    vm.heap.set_own_prop(oid, k_max, Value::from_int(4));
    vm.heap.set_own_prop(oid, k_2, Value::from_int(5));
    vm.heap.set_own_prop(oid, k_0, Value::from_int(6));

    let out = json_stringify(Value::from_obj_id(oid), &vm.heap, &vm.interner)
        .expect("json_stringify ok")
        .expect("Some string");
    assert_eq!(
        out,
        r#"{"0":6,"2":5,"4294967294":4,"z":1,"\u0001user_key":2,"4294967295":3}"#
    );

    // Also test non-reordered path preserves `\x01` user string keys.
    let oid2 = vm.heap.alloc_plain_obj();
    vm.heap.set_own_prop(oid2, k_0, Value::from_int(1));
    vm.heap.set_own_prop(oid2, k_ctrl, Value::from_int(2));
    let out2 = json_stringify(Value::from_obj_id(oid2), &vm.heap, &vm.interner)
        .expect("json_stringify ok")
        .expect("Some string");
    assert_eq!(out2, r#"{"0":1,"\u0001user_key":2}"#);
}

#[test]
fn json_stringify_array_holes_consult_prototype_while_own_undefined_does_not() {
    let out = eval_str(
        r#"
        const assert = (cond, msg) => { if (!cond) throw new Error("FAIL: " + msg); };

        // 1. Direct Array.prototype data property at index 0 and 2.
        let getterCalls = 0;
        Array.prototype[0] = "proto0";
        Object.defineProperty(Array.prototype, "2", {
            configurable: true,
            enumerable: true,
            get() {
                getterCalls++;
                return "getter2";
            },
        });
        try {
            // Hole via Array(n), array elision, and `delete` MUST consult Array.prototype.
            assert(JSON.stringify(Array(1)) === '["proto0"]', "Array(1)");
            assert(JSON.stringify([, 1, ,]) === '["proto0",1,"getter2"]', "elisions");
            assert(getterCalls === 1, "getter called once for elision");

            const deleted = ["a", "b", "c"];
            delete deleted[0];
            delete deleted[2];
            assert(JSON.stringify(deleted) === '["proto0","b","getter2"]', "delete holes");
            assert(getterCalls === 2, "getter called twice");

            // Nested hole inside a plain object MUST also fall back and consult Array.prototype.
            assert(
                JSON.stringify({ wrap: [1, , ,] }) === '{"wrap":[1,null,"getter2"]}',
                "nested hole",
            );
            assert(getterCalls === 3, "getter called thrice for nested");

            // Own `undefined` MUST serialize as `null` and NEVER consult Array.prototype or getter!
            const ownUndef = [undefined, "x", undefined];
            assert(JSON.stringify(ownUndef) === '[null,"x",null]', "own undefined literal");

            // Assigning to index 0 (data prop on Array.prototype) creates own `undefined`,
            // while assigning to index 2 (getter-only accessor on Array.prototype) cannot create
            // an own property in ECMA-262 [[Set]], leaving a hole that invokes the getter.
            const assignedSloppy = Array(3);
            assignedSloppy[0] = undefined;
            assignedSloppy[1] = 7;
            assignedSloppy[2] = undefined;
            assert(
                Object.hasOwn(assignedSloppy, 0) && !Object.hasOwn(assignedSloppy, 2),
                "sloppy [[Set]] own vs getter-only proto",
            );
            assert(
                JSON.stringify(assignedSloppy) === '[null,7,"getter2"]',
                "sloppy assigned undef + getter-only hole",
            );
            assert(getterCalls === 4, "getter called once for getter-only slot, got " + getterCalls);

            // Creating own `undefined` via defineProperty shadows even a getter-only prototype slot.
            const definedUndef = Array(3);
            definedUndef[0] = undefined;
            definedUndef[1] = 7;
            Object.defineProperty(definedUndef, "2", {
                value: undefined,
                writable: true,
                enumerable: true,
                configurable: true,
            });
            assert(JSON.stringify(definedUndef) === '[null,7,null]', "defined own undefined");
            assert(getterCalls === 4, "getter MUST NOT run for own undefined, got " + getterCalls);

            // Mix of hole + own undefined + normal value in the same array.
            const mixed = Array(3);
            mixed[0] = undefined; // own undefined -> null (no proto0)
            mixed[1] = 42;
            // mixed[2] stays hole -> getter2
            assert(JSON.stringify(mixed) === '[null,42,"getter2"]', "mixed");
            assert(getterCalls === 5, "getter called once for mixed[2]");
        } finally {
            delete Array.prototype[0];
            delete Array.prototype[2];
        }

        // 2. Object.prototype fallback on hole when Array.prototype has no property.
        Object.prototype[1] = "objProto1";
        try {
            assert(JSON.stringify([0, , 2]) === '[0,"objProto1",2]', "Object.prototype hole");
            assert(JSON.stringify([0, undefined, 2]) === '[0,null,2]', "Object.prototype own undef");
        } finally {
            delete Object.prototype[1];
        }

        "ok"
        "#,
    );
    assert_eq!(out, "ok");
}

#[test]
fn map_and_set_live_iterators_and_foreach_after_clear() {
    let out = eval_str(
        r#"
        const assert = (cond, msg) => { if (!cond) throw new Error("FAIL: " + msg); };

        // --- Map: multiple live cursors + cursor at end (not yet done) + exhausted never revives ---
        {
            const m = new Map([["a", 1], ["b", 2]]);
            const itMid = m.entries();      // reads "a" only
            const itLast = m.keys();        // reads "a", "b" (NOT yet done:true)
            const itDone = m.values();      // reads "a", "b", then done:true
            const itFresh = m.entries();    // untouched before clear

            assert(itMid.next().value[0] === "a", "itMid 1");
            assert(itLast.next().value === "a" && itLast.next().value === "b", "itLast 1..2");
            assert(itDone.next().value === 1 && itDone.next().value === 2, "itDone 1..2");
            assert(itDone.next().done === true, "itDone exhausted");

            m.clear();
            m.set("c", 3);

            // Exhausted iterator stays permanently done:true.
            assert(itDone.next().done === true, "itDone must stay done after clear+set");
            // Live cursors (fresh, mid, and last-element-not-yet-done) ALL see "c"!
            assert(JSON.stringify(itMid.next()) === '{"value":["c",3],"done":false}', "itMid sees c");
            assert(JSON.stringify(itLast.next()) === '{"value":"c","done":false}', "itLast sees c");
            assert(JSON.stringify(itFresh.next()) === '{"value":["c",3],"done":false}', "itFresh sees c");

            // Repeated clear() with inserts in between.
            m.clear();
            m.set("d", 4);
            m.clear();
            m.set("e", 5);
            m.set("f", 6);

            assert(itDone.next().done === true, "itDone still done after repeated clears");
            assert(JSON.stringify([...itMid]) === '[["e",5],["f",6]]', "itMid drain after repeated clears");
            assert(JSON.stringify([...itLast]) === '["e","f"]', "itLast drain after repeated clears");
            assert(JSON.stringify([...itFresh]) === '[["e",5],["f",6]]', "itFresh drain after repeated clears");

            // After drain, all iterators stay exhausted even after another clear+set.
            m.clear();
            m.set("g", 7);
            assert(itMid.next().done && itLast.next().done && itFresh.next().done, "drained stay done");
        }

        // --- Set: same matrix including delete-to-empty compaction & for..of ---
        {
            const s = new Set([10, 20]);
            const itMid = s.values();
            const itLast = s.entries();
            const itDone = s.keys();
            const itFresh = s.values();

            assert(itMid.next().value === 10, "s itMid 1");
            assert(itLast.next().value[0] === 10 && itLast.next().value[0] === 20, "s itLast 1..2");
            assert(itDone.next().value === 10 && itDone.next().value === 20 && itDone.next().done, "s itDone");

            // Delete-to-empty compacts backing storage, must preserve live iterators just like clear().
            s.delete(10);
            s.delete(20);
            s.add(30);

            assert(itDone.next().done === true, "s itDone stays done after delete-to-empty");
            assert(itMid.next().value === 30, "s itMid sees 30");
            assert(itLast.next().value[0] === 30, "s itLast sees 30");
            assert(itFresh.next().value === 30, "s itFresh sees 30");

            s.clear();
            s.add(40);
            s.clear();
            s.add(50);
            s.add(51);

            assert(JSON.stringify([...itMid]) === '[50,51]', "s itMid drain");
            assert(JSON.stringify([...itLast]) === '[[50,50],[51,51]]', "s itLast drain");
            assert(JSON.stringify([...itFresh]) === '[50,51]', "s itFresh drain");
        }

        // --- Map.prototype.forEach and Set.prototype.forEach mutating with clear/delete/set/add ---
        {
            const m = new Map([["k1", 1], ["k2", 2]]);
            const seen = [];
            let stage = 0;
            m.forEach((v, k) => {
                seen.push(k + ":" + v);
                if (stage === 0) {
                    stage = 1;
                    m.clear();
                    m.set("k3", 3);
                    m.set("k4", 4);
                } else if (stage === 1) {
                    stage = 2;
                    m.delete("k4");
                    m.set("k5", 5);
                } else if (stage === 2) {
                    stage = 3;
                    m.clear();
                    m.set("k6", 6);
                }
            });
            assert(JSON.stringify(seen) === '["k1:1","k3:3","k5:5","k6:6"]', "Map forEach: " + JSON.stringify(seen));
        }
        {
            const s = new Set([1, 2]);
            const seen = [];
            let stage = 0;
            s.forEach((v) => {
                seen.push(v);
                if (stage === 0) {
                    stage = 1;
                    s.clear();
                    s.add(3);
                    s.add(4);
                } else if (stage === 1) {
                    stage = 2;
                    s.delete(4);
                    s.add(5);
                } else if (stage === 2) {
                    stage = 3;
                    s.clear();
                    s.add(6);
                }
            });
            assert(JSON.stringify(seen) === '[1,3,5,6]', "Set forEach: " + JSON.stringify(seen));
        }

        // --- for..of mutating Map & Set with clear() ---
        {
            const s = new Set([1, 2]);
            const out = [];
            for (const v of s) {
                out.push(v);
                if (v === 1) { s.clear(); s.add(3); s.add(4); }
                if (v === 3) { s.clear(); s.add(5); }
            }
            assert(JSON.stringify(out) === '[1,3,5]', "Set for..of: " + JSON.stringify(out));
        }
        {
            const m = new Map([["a", 1], ["b", 2]]);
            const out = [];
            for (const [k, v] of m) {
                out.push(k + v);
                if (k === "a") { m.clear(); m.set("c", 3); }
            }
            assert(JSON.stringify(out) === '["a1","c3"]', "Map for..of: " + JSON.stringify(out));
        }

        // --- ES2025 Set methods when `other.has()` calls `this.clear(); this.add(...)` ---
        {
            const s = new Set([1, 2]);
            let flipped = false;
            const other = {
                size: 10,
                has(v) {
                    if (!flipped && v === 1) {
                        flipped = true;
                        s.clear();
                        s.add(3);
                    }
                    return v === 3;
                },
                keys() { return [][Symbol.iterator](); },
            };
            const inter = s.intersection(other);
            assert(JSON.stringify([...inter]) === '[3]', "Set.intersection clear in has(): " + JSON.stringify([...inter]));
        }

        "ok"
        "#,
    );
    assert_eq!(out, "ok");
}

#[test]
fn map_and_set_repeated_clear_retains_zero_tombstones() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            globalThis.__m = new Map();
            globalThis.__s = new Set();
            const mIt = __m.entries();
            const sIt = __s.values();
            for (let i = 0; i < 5000; i++) {
                __m.set(i, i);
                __m.set(i + 10000, i);
                __m.clear();
                __s.add(i);
                __s.add(i + 10000);
                __s.clear();
            }
            __m.set("final_k", 42);
            __s.add("final_v");
            const mv = mIt.next();
            const sv = sIt.next();
            JSON.stringify([mv, sv, mIt.next().done, sIt.next().done])
            "#,
        )
        .expect("eval repeated clear");
    assert_eq!(
        vm.val_to_rust_string(res),
        r#"[{"value":["final_k",42],"done":false},{"value":"final_v","done":false},true,true]"#
    );

    let a_m = vm.interner.intern("__m");
    let a_s = vm.interner.intern("__s");
    let m_oid = vm.get_global(a_m).unwrap().as_obj_id().unwrap();
    let s_oid = vm.get_global(a_s).unwrap().as_obj_id().unwrap();
    let mid = vm.heap.objects[m_oid as usize].extra as usize;
    let sid = vm.heap.objects[s_oid as usize].extra as usize;

    // Backing vectors must contain ONLY the 1 live element (0 retained tombstones!)
    // while `entries_base`/`items_base` recorded all 10,000 cleared logical slots.
    assert_eq!(vm.heap.maps[mid].entries.len(), 1);
    assert_eq!(vm.heap.maps[mid].entries_base, 10_000);
    assert!(
        vm.heap.maps[mid].entries.capacity() <= 32,
        "Map entries capacity leaked tombstones: {}",
        vm.heap.maps[mid].entries.capacity()
    );
    assert_eq!(vm.heap.sets[sid].items.len(), 1);
    assert_eq!(vm.heap.sets[sid].items_base, 10_000);
    assert!(
        vm.heap.sets[sid].items.capacity() <= 32,
        "Set items capacity leaked tombstones: {}",
        vm.heap.sets[sid].items.capacity()
    );
}

#[test]
fn request_checkpoint_restores_map_and_set_bases() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.m = new Map([["a", 1], ["b", 2]]);
        globalThis.s = new Set([10, 20]);
        globalThis.itM = m.keys();
        globalThis.itS = s.values();
        itM.next(); // consumes "a"
        itS.next(); // consumes 10
        "#,
    )
    .expect("setup");

    let ckpt = vm.capture_request_checkpoint();

    // Request 1: clear and re-populate with identical keys/values (same live_count & entries,
    // different entries_base/items_base!).
    let r1 = vm
        .eval(
            r#"
            m.clear(); m.set("a", 1); m.set("b", 2);
            s.clear(); s.add(10); s.add(20);
            JSON.stringify([[...itM], [...itS]])
            "#,
        )
        .expect("req 1");
    assert_eq!(vm.val_to_rust_string(r1), r#"[["a","b"],[10,20]]"#);

    // Restore checkpoint: bases and iterators must roll back cleanly so Request 2 sees only "b" and 20!
    vm.restore_request_checkpoint(&ckpt);

    let a_m = vm.interner.intern("m");
    let a_s = vm.interner.intern("s");
    let mid = vm.heap.objects[vm.get_global(a_m).unwrap().as_obj_id().unwrap() as usize].extra
        as usize;
    let sid = vm.heap.objects[vm.get_global(a_s).unwrap().as_obj_id().unwrap() as usize].extra
        as usize;
    assert_eq!(vm.heap.maps[mid].entries_base, 0);
    assert_eq!(vm.heap.sets[sid].items_base, 0);

    let r2 = vm
        .eval(r#"JSON.stringify([[...itM], [...itS]])"#)
        .expect("req 2");
    assert_eq!(vm.val_to_rust_string(r2), r#"[["b"],[20]]"#);
}

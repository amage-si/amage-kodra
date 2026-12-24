//! Regression and performance-invariant tests for the `r4-vm-core` stream:
//! - EPYC L3-resident Minor GC nursery cap + strict `max_heap_bytes` OOM enforcement
//! - Overflow slot & small-array Vec pooling across GC cycles and `RequestCheckpoint` restores
//! - Single-pass `get_prop_or_accessor_chain`, clean OOB array fast path, clean Iterator `"return"` fast path,
//!   and `jit_set_elem` dense sequential append / string-index fast path (including invalidation on proto mutation)
//! - 8-wide SSE2 `Shape::lookup_linear` across small/large shape boundaries
//! - Nested JIT `sync_jit_ptrs()` soundness across `overflow_headers` reallocation (`semver` P0 regression)
//! - Single-pass `scan_fn_non_arrow_meta` (`arguments` + arrow `this`/`new.target`/`super` captures)

use kodra_vm::vm::Vm;

#[test]
fn r4_vm_core_get_elem_oob_array_and_iterator_return_invalidation() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            let out = [];
            // 1. Clean OOB array reads & holes (int + canonical string index)
            let a = [10];
            out.push(a[0], a[1], a["1"], a[99]);
            let holey = [1, , 3];
            out.push(holey[0], holey[1], holey[2]);

            // 2. Clean dense sequential append via int & string index (CoW empty array -> owned)
            let b = [];
            b[0] = 42;
            b["1"] = 43;
            b[2] = 44;
            out.push(b.length, b[0], b[1], b[2]);

            // 3. Symbol.toStringTag single-pass lookup on Plain, Map, Set, Date, Uint8Array
            let plain = { x: 1, y: 2 };
            let tagged = { [Symbol.toStringTag]: "CustomTag" };
            let getterObj = {};
            Object.defineProperty(getterObj, Symbol.toStringTag, { get() { return "DynTag"; } });
            let ta = new Uint8Array(2);
            out.push(
                plain[Symbol.toStringTag],
                tagged[Symbol.toStringTag],
                getterObj[Symbol.toStringTag],
                (new Map())[Symbol.toStringTag],
                (new Set())[Symbol.toStringTag],
                ta[Symbol.toStringTag]
            );

            // 4. Clean array destructuring (Iterator "return" fast miss)
            let sum = 0;
            for (let i = 0; i < 64; i++) {
                const [p, q] = [i, i + 1, i + 2];
                sum += p + q;
            }
            out.push(sum);

            // 5. Mutating ArrayIterator.prototype.return MUST invalidate the fast path!
            let closeCalls = 0;
            const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
            arrIterProto.return = function() {
                closeCalls++;
                return { done: true, value: undefined };
            };
            try {
                const [x] = [10, 20, 30];
                out.push(x, closeCalls);
            } finally {
                delete arrIterProto.return;
            }

            // 6. Mutating Array.prototype[1] (dense!) and Object.prototype[3] MUST invalidate OOB fast path!
            Array.prototype[1] = 777;
            Object.defineProperty(Array.prototype, "2", {
                get() { return 888; },
                configurable: true,
            });
            Object.prototype[3] = 999;
            try {
                let c = [5];
                out.push(c[0], c[1], c["1"], c[2], c[3]);
                let h2 = [1, , 3];
                out.push(h2[1]);
            } finally {
                delete Array.prototype[1];
                delete Array.prototype[2];
                delete Object.prototype[3];
            }

            // 7. Strict-mode frozen / non-extensible array append still throws TypeError
            let threw = 0;
            try {
                (function () {
                    "use strict";
                    let f = Object.freeze([1]);
                    f[1] = 2;
                })();
            } catch (e) {
                if (e instanceof TypeError) threw++;
            }
            try {
                (function () {
                    "use strict";
                    let ne = Object.preventExtensions([1]);
                    ne[1] = 2;
                })();
            } catch (e) {
                if (e instanceof TypeError) threw++;
            }
            out.push(threw);

            out.map((v) => String(v)).join("|");
            "#,
        )
        .unwrap();
    let s = vm.heap.str_ref(res.as_str_id().unwrap());
    assert_eq!(
        s,
        "10|undefined|undefined|undefined|1|undefined|3|3|42|43|44|undefined|CustomTag|DynTag|Map|Set|Uint8Array|4096|10|1|5|777|777|888|999|777|2"
    );
}

#[test]
fn r4_vm_core_shape_sse2_boundaries_and_large_transitions() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            function checkSize(n) {
                const obj = {};
                for (let i = 0; i < n; i++) {
                    obj["k" + i] = i * 3 + 1;
                }
                // Overwrite existing keys across SSE2 4/8-wide and >16 boundaries
                for (let i = 0; i < n; i += 5) {
                    obj["k" + i] += 100;
                }
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    const expected = i * 3 + 1 + (i % 5 === 0 ? 100 : 0);
                    if (obj["k" + i] !== expected) return -1000 - i;
                    acc += obj["k" + i];
                }
                if (obj["missing_key"] !== undefined) return -9999;
                return acc;
            }
            let total = 0;
            for (const sz of [1, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 64, 96]) {
                const r = checkSize(sz);
                if (r < 0) throw new Error("mismatch at size " + sz + ": " + r);
                total += r;
            }
            total;
            "#,
        )
        .unwrap();
    assert!(res.as_int().unwrap() > 0);
}

#[test]
fn r4_vm_core_overflow_and_array_pooling_checkpoint_isolation() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        function runRequest(seed) {
            let sum = 0;
            for (let i = 0; i < 400; i++) {
                // 10 properties -> allocates overflow slot
                const o = {
                    a: seed + i, b: i + 1, c: i + 2, d: i + 3,
                    e: i + 4, f: i + 5, g: i + 6, h: i + 7,
                    j: i + 8, k: i + 9,
                };
                // small dynamic array -> pools array Vec
                const arr = [];
                arr[0] = o.g;
                arr[1] = o.h;
                arr[2] = o.j;
                arr[3] = o.k;
                sum += arr[0] + arr[1] + arr[2] + arr[3] + o.a;
            }
            return sum;
        }
        "#,
    )
    .unwrap();

    let ckpt = vm.capture_request_checkpoint();
    let mut results = Vec::new();
    for round in 1..=5 {
        let v = vm.eval(&format!("runRequest({round})")).unwrap();
        results.push(v.as_int().unwrap());
        vm.restore_request_checkpoint(&ckpt);
        // Header tables must match backing vectors after checkpoint drain/truncate.
        assert_eq!(vm.heap.arrays.len(), vm.heap.array_headers.len());
        assert_eq!(vm.heap.overflow_slots.len(), vm.heap.overflow_headers.len());
        assert_eq!(vm.array_headers_ptr, vm.heap.array_headers.as_ptr());
        assert_eq!(vm.overflow_headers_ptr, vm.heap.overflow_headers.as_ptr());
    }
    // Check deterministic distinct per-seed results (no stale data across restores!)
    for (idx, &r) in results.iter().enumerate() {
        let seed = (idx as i32) + 1;
        let expected: i32 = (0..400)
            .map(|i| (i + 6) + (i + 7) + (i + 8) + (i + 9) + (seed + i))
            .sum();
        assert_eq!(r, expected, "seed {seed} mismatch");
    }
    assert!(vm.ckpt_delta_restores > 0);
}

#[test]
fn r4_vm_core_sandbox_oom_still_enforced_with_l3_nursery() {
    let mut vm = Vm::new();
    vm.configure_sandbox(kodra_vm::sandbox::SandboxConfig {
        max_heap_bytes: Some(2 * 1024 * 1024),
        ..Default::default()
    });
    let err = vm.eval(
        r#"
        const hold = [];
        for (let i = 0; i < 200000; i++) {
            hold.push({ a: i, b: i + 1, c: i + 2, d: i + 3, e: i + 4, f: i + 5, g: i + 6, h: i + 7 });
        }
        hold.length;
        "#,
    );
    assert!(err.is_err(), "sandboxed VM must still enforce max_heap_bytes OOM");
}

#[test]
fn r4_vm_core_nested_jit_overflow_headers_realloc_regression() {
    // Regression test for P0 semver SIGSEGV: growing `overflow_headers` past 8192 inside
    // nested callbacks while reusing free-list OIDs must keep `vm.overflow_headers_ptr` synced.
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            class Box10 {
                constructor(i) {
                    this.a = i;
                    this.b = i + 1;
                    this.c = i + 2;
                    this.d = i + 3;
                    this.e = i + 4;
                    this.f = i + 5;
                    this.g = i + 6;
                    this.h = i + 7;
                    this.j = i + 8;
                    this.k = i + 9;
                }
                score() {
                    return this.g + this.h + this.j + this.k;
                }
            }
            // Churn first to populate free list, then cross 8192 -> 16384 overflow_headers realloc
            let acc = 0;
            for (let wave = 0; wave < 4; wave++) {
                const items = [];
                for (let i = 0; i < 3500; i++) {
                    items.push(new Box10(wave * 10000 + i));
                }
                const kept = items.filter((x) => (x.score() & 1) === 0);
                kept.sort((x, y) => x.score() - y.score());
                acc += kept[0].score() + kept[kept.length - 1].score();
            }
            acc;
            "#,
        )
        .unwrap();
    assert!(res.as_int().unwrap() > 0);
}

#[test]
fn r4_vm_core_bytecode_single_pass_fn_meta_edge_cases() {
    let mut vm = Vm::new();
    let res = vm
        .eval(
            r#"
            // 1. Non-arrow function using `arguments` only inside a nested arrow
            function outerArgs() {
                const f = () => arguments[0] + arguments[1];
                return f();
            }
            // 2. Nested arrow shadowing `arguments` as a parameter MUST NOT bind outer arguments
            function shadowedArgs() {
                const f = (arguments) => arguments * 2;
                return f(21);
            }
            // 3. Nested arrow capturing `this`, `new.target`, `super.prop`, and `super()`
            class Base {
                constructor(v) { this.v = v; }
                tag() { return "base:" + this.v; }
            }
            class Derived extends Base {
                constructor(v) {
                    const init = () => {
                        super(v + 1);
                        return [this.v, new.target === Derived, super.tag()];
                    };
                    const r = init();
                    this.meta = r.join(",");
                }
            }
            const d = new Derived(9);
            [outerArgs(10, 5), shadowedArgs(1, 2), d.meta].join("|");
            "#,
        )
        .unwrap();
    let s = vm.heap.str_ref(res.as_str_id().unwrap());
    assert_eq!(s, "15|42|10,true,base:10");
}

//! Comprehensive v0.7 Wave-2A test suite for `kodra-baseline` turbo optimizations:
//! 1. Negative-lookup ("absent -> undefined") in `PropIcCell` + `PropStubCache`
//! 2. Zero-alloc stack array `for (let x of arr)` + materialization on deopt / GC safepoint
//! 3. Inline `StrictEq` (different tags + short inline `JsStr` 3-word equality)
//! 4. Inline O(1) ASCII `str[i]` in `GetElem` + 3-way `SetElem` IC (`Plain[str] = val`)
//! 5. Expanded direct native dispatch (`argc = 0, 1, 2`) for 12 hot built-ins
//! 6. Inline `NewObject` & `NewObjectLiteral` (`<= INLINE_SLOTS`) slab allocation + GC rooting
//! 7. Full `try / catch / finally` (`Op::EndFinally` + 24-byte handler stack + sandbox safety)

use kodra_baseline::BaselineJit;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, SandboxConfig, TerminationReason, Vm};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct V07BaselineBackend {
    baseline: BaselineJit,
    compiled: Arc<AtomicUsize>,
}

impl V07BaselineBackend {
    fn new(compiled: Arc<AtomicUsize>) -> Self {
        Self {
            baseline: BaselineJit::new(),
            compiled,
        }
    }
}

impl JitBackend for V07BaselineBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        match self.compile_chunk_baseline(vm, chunk_idx) {
            JitCompileOutcome::Compiled { func, .. } => Some(func),
            _ => None,
        }
    }

    fn supports_baseline(&self) -> bool {
        self.baseline.is_supported()
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            baseline_ic_bases_ptr: self.baseline.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_baseline(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        let out = self.baseline.compile_chunk(vm, chunk_idx);
        if matches!(out, JitCompileOutcome::Compiled { .. }) {
            self.compiled.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    fn compile_chunk_opt(&mut self, _vm: &Vm, _chunk_idx: usize) -> JitCompileOutcome {
        JitCompileOutcome::Ineligible("baseline_only_test")
    }
}

fn make_vm(enable_missing_stub: bool) -> (Vm, Arc<AtomicUsize>) {
    let compiled = Arc::new(AtomicUsize::new(0));
    let mut vm = Vm::new();
    vm.jit_threshold = 0;
    vm.missing_stub_enabled = enable_missing_stub;
    vm.set_jit_backend(Box::new(V07BaselineBackend::new(compiled.clone())));
    (vm, compiled)
}

fn eval_v07(src: &str, enable_missing_stub: bool) -> (String, usize, Vm) {
    let (mut vm, compiled) = make_vm(enable_missing_stub);
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    assert_eq!(vm.jit_depth, 0, "jit_depth leaked");
    let out = vm.val_to_rust_string(val);
    (out, compiled.load(Ordering::Relaxed), vm)
}

#[test]
fn negative_lookup_prop_ic_and_stub_cache_invalidation() {
    let (out, compiled, _vm) = eval_v07(
        r#"
        function readMissing(o) {
            return o.notHere;
        }
        function readSpecial(o) {
            return [o.length, o.lastIndex, o.name].join(",");
        }
        function testNeg() {
            // 1. Monomorphic & 4-way polymorphic negative lookup in PropIcCell
            const s1 = { a: 1 };
            const s2 = { b: 1 };
            const s3 = { c: 1 };
            const s4 = { d: 1 };
            // 2. Megamorphic shapes (5..8) spill to PropStubCache (`PROP_STUB_MISSING`)
            const s5 = { e: 1 };
            const s6 = { f: 1 };
            const s7 = { g: 1 };
            const s8 = { h: 1 };
            const all = [s1, s2, s3, s4, s5, s6, s7, s8];
            let undefCount = 0;
            for (let round = 0; round < 6; round++) {
                for (let i = 0; i < all.length; i++) {
                    if (readMissing(all[i]) === undefined) undefCount++;
                }
            }

            // 3. Adding own property transitions shape -> must see new value!
            s1.notHere = 111;
            s6.notHere = 666;
            const afterOwn = readMissing(s1) + "|" + readMissing(s6) + "|" + String(readMissing(s2));

            // 4. Adding own getter via defineProperty -> must call getter!
            Object.defineProperty(s2, "notHere", { get() { return 222; } });
            const afterGetter = readMissing(s2);

            // 5. Prototype mutation invalidates BOTH PropIcCell AND PropStubCache!
            class Base {}
            const inst = new Base();
            const beforeProto = String(readMissing(inst));
            Base.prototype.notHere = 777;
            const afterProto = readMissing(inst);

            // 6. Object.prototype mutation invalidates megamorphic missing entries too!
            const beforeObjProto = String(readMissing(s7));
            Object.prototype.notHere = 888;
            const afterObjProto = readMissing(s7) + "|" + readMissing(s3);
            delete Object.prototype.notHere;
            const afterDeleteProto = String(readMissing(s7));

            // 7. Proxy trap must never be bypassed
            const px = new Proxy({}, { get(_, k) { return k === "notHere" ? "proxied" : undefined; } });
            const pxRes = readMissing(px);

            // 8. Private field missing must still throw TypeError (never return undefined!)
            class Priv { #secret = 1; static read(o) { return o.#secret; } }
            let privThrew = false;
            try { Priv.read({}); } catch (e) { privThrew = e instanceof TypeError; }

            // 9. Special properties (length, lastIndex, name) stay accurate
            const re = /abc/g;
            re.lastIndex = 3;
            const spec = readSpecial(re);

            return [
                undefCount, afterOwn, afterGetter, beforeProto, afterProto,
                beforeObjProto, afterObjProto, afterDeleteProto, pxRes, privThrew, spec
            ].join("::");
        }
        testNeg();
    "#,
        true,
    );
    assert!(compiled >= 2);
    assert_eq!(
        out,
        "48::111|666|undefined::222::undefined::777::undefined::888|888::undefined::proxied::true::,3,"
    );
}

#[test]
fn zero_alloc_for_of_arrays_mutations_deopt_and_gc_safepoint() {
    // Part A: Verify ZERO heap iterator allocations in steady-state `for (const x of arr)`!
    let (mut vm, compiled) = make_vm(true);
    let setup = vm
        .eval(
            r#"
            function sumForOf(arr) {
                let s = 0;
                for (const x of arr) s += x;
                return s;
            }
            const data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            sumForOf(data); // compile & warm up
            sumForOf;
        "#,
        )
        .unwrap();
    let _ = setup;
    let iters_before = vm.heap.iters.len();
    let res = vm
        .eval(
            r#"
            let total = 0;
            for (let k = 0; k < 200; k++) {
                total += sumForOf(data);
            }
            total;
        "#,
        )
        .unwrap();
    let iters_after = vm.heap.iters.len();
    assert_eq!(vm.val_to_rust_string(res), "11000");
    assert_eq!(
        iters_after, iters_before,
        "hot `for (const x of arr)` must allocate ZERO heap IterData objects!"
    );
    assert!(compiled.load(Ordering::Relaxed) >= 1);

    // Part B: Edge cases — nested, break/return, destructuring, mid-loop push/pop/delete/sparse,
    // custom [Symbol.iterator], %ArrayIteratorPrototype%.next override, custom .return(), & GC!
    let (out, compiled2, _vm2) = eval_v07(
        r#"
        function nestedAndEarlyExit(a, b) {
            let sum = 0;
            for (const x of a) {
                for (const y of b) {
                    if (y === 3) break;
                    sum += x * y;
                }
            }
            const [first, second] = a;
            let retVal = 0;
            for (const x of a) {
                if (x === 2) { retVal = x * 10; break; }
            }
            return sum + first + second + retVal;
        }
        function mutateMidLoop() {
            const arr = [1, 2, 3];
            const seen = [];
            for (const x of arr) {
                seen.push(x);
                if (x === 2) arr.push(4);
            }
            const shrink = [10, 20, 30, 40];
            const seen2 = [];
            for (const x of shrink) {
                seen2.push(x);
                if (x === 20) shrink.length = 2;
            }
            // Hole created mid-loop must materialize & observe Array.prototype[2]!
            const holeArr = [5, 6, 7, 8];
            Array.prototype[2] = 999;
            const seen3 = [];
            for (const x of holeArr) {
                seen3.push(x);
                if (x === 6) delete holeArr[2];
            }
            delete Array.prototype[2];
            return seen.join(",") + "|" + seen2.join(",") + "|" + seen3.join(",");
        }
        function customAndProtoMutation() {
            // Own [Symbol.iterator] override on an Array must bypass fast path!
            const ownArr = [1, 2, 3];
            ownArr[Symbol.iterator] = function() {
                let i = 0;
                return { next() { return i < 2 ? { value: (i++) + 100, done: false } : { value: undefined, done: true }; } };
            };
            let ownSum = 0;
            for (const x of ownArr) ownSum += x;

            // Custom iterable with .return() called on break
            let closed = 0;
            const custom = {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() { return { value: ++i, done: false }; },
                        return() { closed++; return { done: true }; }
                    };
                }
            };
            let cSum = 0;
            for (const x of custom) {
                cSum += x;
                if (x === 3) break;
            }

            // Override `Array.prototype[Symbol.iterator]` -> must invalidate `array_iter_clean_epoch`
            // so `Op::IterInit` bails to slow path and runs the custom iterator!
            const origArrSymIter = Array.prototype[Symbol.iterator];
            Array.prototype[Symbol.iterator] = function() {
                let i = 0;
                return {
                    next() {
                        return i < 2 ? { value: 300 + (i++), done: false } : { value: undefined, done: true };
                    }
                };
            };
            const patchedInitSeen = [];
            for (const x of [1, 2, 3, 4]) patchedInitSeen.push(x);
            Array.prototype[Symbol.iterator] = origArrSymIter;

            // Override `%ArrayIteratorPrototype%.next` MID-LOOP -> invalidates `array_iter_clean_epoch`
            // so `Op::IterNext` materializes the real `IterData` and hands off to `baseline_iter_next`!
            const proto = Object.getPrototypeOf([][Symbol.iterator]());
            const origNext = proto.next;
            const midArr = [10, 20, 30, 40];
            const midSeen = [];
            for (const x of midArr) {
                midSeen.push(x);
                if (x === 20) {
                    proto.next = function() {
                        return origNext.call(this);
                    };
                }
            }
            proto.next = origNext;
            return [ownSum, cSum, closed, patchedInitSeen.join(","), midSeen.join(",")].join("|");
        }
        function emptyArrCheck() {
            let hits = 0;
            for (const x of []) hits += x;
            return hits;
        }
        [
            nestedAndEarlyExit([1, 2, 3], [1, 2, 3, 4]),
            mutateMidLoop(),
            customAndProtoMutation(),
            emptyArrCheck()
        ].join("::");
    "#,
        true,
    );
    assert!(compiled2 >= 4);
    assert_eq!(
        out,
        "41::1,2,3,4|10,20|5,6,999,8::201|6|1|300,301|10,20,30,40::0"
    );

    // Verify mid-loop `%ArrayIteratorPrototype%.next` mutation genuinely materializes an `IterData`!
    let (mut vm_mat, _) = make_vm(true);
    vm_mat.eval(
        r#"
        const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
        const savedNext = arrIterProto.next;
        function mutateHalfway(a) {
            let s = 0;
            for (const x of a) {
                s += x;
                if (x === 2) arrIterProto.next = function() { return savedNext.call(this); };
            }
            arrIterProto.next = savedNext;
            return s;
        }
        mutateHalfway([1, 2, 3, 4]);
    "#,
    ).unwrap();
    let iters_before_mat = vm_mat.heap.iters.len();
    let mat_res = vm_mat.eval("mutateHalfway([1, 2, 3, 4]);").unwrap();
    assert_eq!(vm_mat.val_to_rust_string(mat_res), "10");
    assert!(
        vm_mat.heap.iters.len() > iters_before_mat,
        "mid-loop %ArrayIteratorPrototype%.next mutation must materialize IterData on deopt"
    );

    // Part C: Aggressive GC threshold during nested `for..of` loops at `jit_depth == 1`!
    let (mut vm_gc, compiled_gc) = make_vm(true);
    vm_gc.jit_threshold = 2; // chunk 0 stays interpreted; gcForOf compiles & runs at jit_depth == 1
    vm_gc.eval(
        r#"
        function gcForOf(rounds) {
            let acc = 0;
            const items = [];
            for (let i = 0; i < 40; i++) items.push({ v: i });
            for (let round = 0; round < rounds; round++) {
                for (const item of items) {
                    const tmp = { a: item.v, b: round };
                    acc += tmp.a;
                }
            }
            return acc;
        }
        for (let w = 0; w < 10; w++) gcForOf(1);
    "#,
    ).unwrap();
    assert!(compiled_gc.load(Ordering::Relaxed) >= 1, "expected gcForOf to compile in Baseline");
    vm_gc.gc_threshold = 64;
    let gc_before = vm_gc.heap.total_gc_runs;
    let gc_val = vm_gc.eval("gcForOf(40)").unwrap();
    assert_eq!(vm_gc.val_to_rust_string(gc_val), "31200");
    assert!(
        vm_gc.heap.total_gc_runs > gc_before,
        "expected GC run(s) during baseline `for..of` loop (before={}, after={})",
        gc_before,
        vm_gc.heap.total_gc_runs
    );
}

#[test]
fn inline_strict_eq_diff_tags_and_short_long_strings() {
    let (out, compiled, _vm) = eval_v07(
        r#"
        function eqTests(a, b) {
            return (a === b) && !(a !== b);
        }
        function branchEq(a, b) {
            if (a === b) return 1;
            return 0;
        }
        function branchNeq(a, b) {
            if (a !== b) return 1;
            return 0;
        }
        function runAll() {
            const obj = {};
            const sym = Symbol("x");
            // Different-tag strict inequality (zero C call!)
            const diffTags = [
                obj === null,
                obj === undefined,
                "abc" === null,
                "abc" === undefined,
                1 === undefined,
                1 === null,
                1 === "1",
                1.5 === "1.5",
                true === 1,
                false === 0,
                1n === 1,
                sym === "x",
                obj === "a",
            ].every(v => v === false);

            // Numeric edge cases (Int vs f64, -0 vs +0, NaN)
            const numEdge =
                eqTests(1, 1.0) &&
                eqTests(-0, 0) &&
                eqTests(+0, -0) &&
                !eqTests(NaN, NaN) &&
                eqTests(1.5, 1.5) &&
                !eqTests(1.5, 2.5);

            // Inline short strings (0B, 1..23B, exact 24B ASCII, UTF-8 inline) with distinct sids!
            const s0a = "".slice(0);
            const s0b = "abc".slice(3);
            const sShortA = "hello_" + "world";
            const sShortB = "hel" + "lo_world";
            const sShortDiff = "hello_worlD";
            const s24a = "2026-01-15T1" + "0:30:00.000Z"; // exact 24B ASCII
            const s24b = "2026-01-15T10:30:00." + "000Z";
            const s24c = "2026-01-15T10:30:00.000X";
            const sUtfA = "caf" + "é!";
            const sUtfB = "ca" + "fé!";
            // 24B ending in multi-byte UTF-8 (stored on heap 0xFF, NOT inline!)
            const s24UtfTailA = "a".repeat(22) + "é";
            const s24UtfTailB = "a".repeat(20) + "aaé";
            // Heap (>24B) & Slice (>=48B, 0xFE) strings
            const sLongA = "x".repeat(60) + "y";
            const sLongB = "x".repeat(30) + "x".repeat(30) + "y";
            const sSliceA = ("ZZ" + "x".repeat(60) + "yWW").slice(2, 63);

            const strOk =
                eqTests(s0a, s0b) &&
                eqTests(sShortA, sShortB) &&
                !eqTests(sShortA, sShortDiff) &&
                eqTests(s24a, s24b) &&
                !eqTests(s24a, s24c) &&
                eqTests(sUtfA, sUtfB) &&
                eqTests(s24UtfTailA, s24UtfTailB) &&
                eqTests(sLongA, sLongB) &&
                eqTests(sLongA, sSliceA) &&
                !eqTests(sShortA, sLongA) &&
                !eqTests(sLongA, sShortA) &&
                branchEq(sShortA, sShortB) === 1 &&
                branchEq(sShortA, sShortDiff) === 0 &&
                branchNeq(s24a, s24b) === 0 &&
                branchNeq(s24a, s24c) === 1 &&
                branchNeq(obj, null) === 1;

            // BigInt equality
            const biOk = eqTests(10n, 5n + 5n) && !eqTests(10n, 11n);
            return [diffTags, numEdge, strOk, biOk].join("|");
        }
        runAll();
    "#,
        true,
    );
    assert!(compiled >= 4);
    assert_eq!(out, "true|true|true|true");
}

#[test]
fn inline_ascii_str_indexing_and_set_elem_str_ic() {
    let (mut vm, compiled) = make_vm(true);
    vm.gc_threshold = 96; // force GC cycles during SetElem IC tests!
    let val = vm
        .eval(
            r#"
            function getIdx(s, i) { return s[i]; }
            function setKey(o, k, v) { o[k] = v; }
            function testAll() {
                // 1. Inline ASCII str[i] (0B, short, exact 24B, heap >24B, 0xFE slice >=48B, OOB, negative)
                const sEmpty = "";
                const sShort = "Hello!";
                const s24 = "012345678901234567890123";
                const sHeap = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
                const sSlice = ("____" + sHeap + "____").slice(4, 4 + sHeap.length);
                // UTF-8 inline, 24B UTF-8-prefix + ASCII-tail, UTF-8 heap
                const sUtfShort = "café";
                const sUtf24TailAscii = "é" + "a".repeat(22); // 2 + 22 = 24 bytes, byte[23] == 'a'
                const sUtfHeap = "😀".repeat(15) + "Z";

                const strRes = [
                    String(getIdx(sEmpty, 0)),
                    getIdx(sShort, 0) + getIdx(sShort, 5) + String(getIdx(sShort, 6)) + String(getIdx(sShort, -1)),
                    getIdx(s24, 0) + getIdx(s24, 23) + String(getIdx(s24, 24)),
                    getIdx(sHeap, 0) + getIdx(sHeap, 61) + String(getIdx(sHeap, 62)),
                    getIdx(sSlice, 0) + getIdx(sSlice, 61),
                    getIdx(sUtfShort, 3),
                    getIdx(sUtf24TailAscii, 0) + getIdx(sUtf24TailAscii, 1),
                    getIdx(sUtfHeap, 30)
                ].join("|");

                // 2. 3-way SetElem IC for Plain[str] = val (transitions + overwrites + GC rooting!)
                const keys = ["alpha", "beta", "gamma"];
                const built = [];
                for (let n = 0; n < 80; n++) {
                    const out = {};
                    setKey(out, keys[0], { id: n });
                    setKey(out, keys[1], n * 2);
                    setKey(out, keys[2], "v" + n);
                    // Overwrite existing inline slots via IC hit
                    setKey(out, keys[1], n * 3);
                    built.push(out);
                }
                let checkSum = 0;
                for (const b of built) checkSum += b.alpha.id + b.beta;

                // 3. Frozen / sealed / read-only / proto setter / __proto__ safety!
                const frozen = Object.freeze({ alpha: 10 });
                setKey(frozen, "alpha", 999);
                const frozenOk = frozen.alpha === 10;

                const ro = {};
                Object.defineProperty(ro, "alpha", { value: 7, writable: false });
                setKey(ro, "alpha", 88);
                const roOk = ro.alpha === 7;

                // Proto setter added AFTER IC warmed up must invalidate ic_valid_epoch!
                let setterSeen = 0;
                const protoHost = {};
                const child1 = Object.create(protoHost);
                setKey(child1, "dyn", 1);
                Object.defineProperty(protoHost, "dyn", { set(v) { setterSeen += v; } });
                const child2 = Object.create(protoHost);
                setKey(child2, "dyn", 42);

                // "__proto__" assignment must change prototype, never become normal own slot!
                const pTarget = { magic: 1234 };
                const pObj = {};
                setKey(pObj, "__proto__", pTarget);
                const protoAssignOk = pObj.magic === 1234;

                // Overflow (>6 inline slots)
                const big = {};
                for (let i = 0; i < 10; i++) setKey(big, "k" + i, i * 10);
                const bigSum = big.k0 + big.k6 + big.k9;

                return [strRes, checkSum, frozenOk, roOk, setterSeen, protoAssignOk, bigSum].join("::");
            }
            testAll();
        "#,
        )
        .unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 3);
    // checkSum = sum_{n=0..79} (n + 3n) = 4 * (79*80/2) = 12640
    assert_eq!(
        vm.val_to_rust_string(val),
        "undefined|H!undefinedundefined|03undefined|aZundefined|aZ|é|éa|Z::12640::true::true::42::true::150"
    );
}

#[test]
fn expanded_direct_native_dispatch_0_1_2_args_and_monkey_patch() {
    let (out, compiled, _vm) = eval_v07(
        r#"
        function exerciseBuiltins() {
            // argc == 0: Array.prototype.pop
            const stack = [10, 20, 30];
            const p1 = stack.pop();
            const p2 = stack.pop();
            const p3 = stack.pop();
            const pEmpty = stack.pop();
            const holePop = [1, , ].pop(); // trailing hole bailout!

            // argc == 1: push, RegExp.test, RegExp.exec, charCodeAt, slice(1), indexOf(1),
            // startsWith(1), Map.get, Set.has, Array.isArray, Object.keys, Reflect.ownKeys
            const arr = [];
            arr.push(5);
            arr.push(6);
            const re = /(\w+)=(\d+)/g;
            const testHit = /foo\d+/.test("barfoo42baz");
            const m1 = re.exec("a=1 b=22");
            const m2 = re.exec("a=1 b=22");
            const m3 = re.exec("a=1 b=22");
            const execStr = m1[1] + ":" + m1[2] + "," + m2[1] + ":" + m2[2] + "," + String(m3);

            const s = "hello world";
            const cc = s.charCodeAt(1) + "," + String(s.charCodeAt(99));
            const sl1 = s.slice(6);
            const sl2 = s.slice(0, 5);
            const slNeg = s.slice(-5, -1);
            const io1 = s.indexOf("world");
            const io2 = s.indexOf("o", 5);
            const ioMiss = s.indexOf("xyz", 0);
            const sw1 = s.startsWith("hello");
            const sw2 = s.startsWith("world", 6);
            const sw3 = s.startsWith("hello", 1);

            const mp = new Map([["a", 100], ["b", 200]]);
            const st = new Set(["x", "y"]);
            const coll = mp.get("a") + "|" + String(mp.get("z")) + "|" + st.has("x") + "|" + st.has("z");

            const rec = { p: 1, q: 2 };
            const keysMethod = Object.keys(rec).join(",");
            const ownMethod = Reflect.ownKeys(rec).join(",");
            const isArrMethod = Array.isArray(arr) && !Array.isArray(rec);

            // Unbound calls (!is_method && argc == 1)
            const fnKeys = Object.keys;
            const fnOwn = Reflect.ownKeys;
            const fnIsArr = Array.isArray;
            const unbound = fnKeys(rec).join(",") + "|" + fnOwn(rec).join(",") + "|" + fnIsArr(arr);

            // Non-ASCII / bailout paths must fall back to slow path cleanly!
            const utf = "café!";
            const utfRes = utf.charCodeAt(3) + "|" + utf.slice(0, 4) + "|" + utf.indexOf("é", 1) + "|" + utf.startsWith("é", 3);

            // Monkey-patched built-in method must bypass direct native OID dispatch!
            const origPop = Array.prototype.pop;
            Array.prototype.pop = function() { return 777; };
            const patchedPop = [1, 2].pop();
            Array.prototype.pop = origPop;

            return [
                p1 + p2 + p3, String(pEmpty), String(holePop), arr.length, testHit, execStr,
                cc, sl1, sl2, slNeg, io1, io2, ioMiss, sw1, sw2, sw3,
                coll, keysMethod, ownMethod, isArrMethod, unbound, utfRes, patchedPop
            ].join("::");
        }
        exerciseBuiltins();
        exerciseBuiltins();
    "#,
        true,
    );
    assert!(compiled >= 1);
    assert_eq!(
        out,
        "60::undefined::undefined::2::true::a:1,b:22,null::101,NaN::world::hello::worl::6::7::-1::true::true::false::100|undefined|true|false::p,q::p,q::true::p,q|p,q|true::233|café|3|true::777"
    );
}

#[test]
fn inline_new_object_and_literal_slab_alloc_and_gc_rooting() {
    let (mut vm, compiled) = make_vm(true);
    vm.jit_threshold = 2; // chunk 0 stays interpreted so `makeAll` runs in Baseline at `jit_depth == 1`!
    vm.eval(
        r#"
        function makeAll(n) {
            let sum = 0;
            const keep = [];
            for (let i = 0; i < n; i++) {
                const empty = {};
                empty.x = i;
                const o1 = { a: i };
                const o2 = { a: o1, b: { v: i + 1 } };
                const o6 = { k0: i, k1: i + 1, k2: i + 2, k3: i + 3, k4: i + 4, k5: { deep: i + 5 } };
                // Overflow literal (>6 inline slots)
                const o8 = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: i };
                // Duplicate-key literal
                const dup = { x: 1, x: i };
                if ((i & 31) === 0) keep.push({ empty, o2, o6, o8, dup });
                sum += empty.x + o2.a.a + o2.b.v + o6.k5.deep + o8.h + dup.x;
            }
            let keepSum = 0;
            for (const item of keep) {
                keepSum += item.empty.x + item.o2.a.a + item.o2.b.v + item.o6.k5.deep + item.o8.h + item.dup.x;
            }
            return sum + "|" + keepSum + "|" + keep.length;
        }
        for (let w = 0; w < 10; w++) makeAll(4);
    "#,
    ).unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 1, "expected makeAll to compile in Baseline");
    vm.gc_threshold = 128; // trigger GC safepoints + multiple 256-slot slab refills!
    let gc_before = vm.heap.total_gc_runs;
    let val = vm.eval("makeAll(600)").unwrap();
    assert!(
        vm.heap.total_gc_runs > gc_before,
        "expected GC cycles during slab alloc stress (before={}, after={})",
        gc_before,
        vm.heap.total_gc_runs
    );
    // Per i: 6*i + 6. For i = 0..599: sum = 6*(599*600/2) + 6*600 = 1078200 + 3600 = 1081800
    // keep indices: 0, 32, 64, ..., 576 (19 items, sum_i = 19 * 288 = 5472) -> 6*5472 + 6*19 = 32946
    assert_eq!(vm.val_to_rust_string(val), "1081800|32946|19");
}

#[test]
fn try_catch_finally_all_corner_cases_and_sandbox_safety() {
    let (out, compiled, _vm) = eval_v07(
        r#"
        function normalTryFinally(log) {
            try { log.push("t"); } finally { log.push("f"); }
            return "ok";
        }
        function throwTryFinally(log) {
            try {
                log.push("t");
                throw "boom";
            } finally {
                log.push("f");
            }
        }
        function tryCatchFinallyCatchOk(log) {
            try {
                log.push("t");
                throw "e1";
            } catch (e) {
                log.push("c:" + e);
            } finally {
                log.push("f");
            }
            log.push("after");
        }
        function tryCatchFinallyCatchThrows(log) {
            try {
                log.push("t");
                throw "e1";
            } catch (e) {
                log.push("c:" + e);
                throw "e2";
            } finally {
                log.push("f");
            }
        }
        function returnInTry(log) {
            try {
                log.push("t");
                return 42;
            } finally {
                log.push("f");
            }
        }
        function returnInFinallyOverridesReturn(log) {
            try {
                log.push("t");
                return 42;
            } finally {
                log.push("f");
                return 99;
            }
        }
        function returnInFinallyOverridesThrow(log) {
            try {
                log.push("t");
                throw "swallowed";
            } finally {
                log.push("f");
                return 77;
            }
        }
        function throwInFinallyOverridesReturn(log) {
            try {
                log.push("t");
                return 42;
            } finally {
                log.push("f");
                throw "finBoom";
            }
        }
        function nestedReturns(log) {
            try {
                try {
                    try {
                        log.push("inner");
                        return 123;
                    } finally {
                        log.push("f1");
                    }
                } finally {
                    log.push("f2");
                }
            } finally {
                log.push("f3");
            }
        }
        function innerCatchInsideOuterFinallyPreservesPendingErr(log) {
            try {
                throw "outerErr";
            } finally {
                try {
                    throw "innerErr";
                } catch (e) {
                    log.push("caught:" + e);
                }
                log.push("outerFinDone");
            }
        }
        function innerCallWithFinallyPreservesCallerPendingErr(log) {
            function helper() {
                try { return 1; } finally { log.push("helperFin"); }
            }
            try {
                throw "callerErr";
            } finally {
                helper();
                log.push("callerFin");
            }
        }
        function breakContinueInFinally(log) {
            for (let i = 0; i < 4; i++) {
                try {
                    if (i === 1) continue;
                    if (i === 3) break;
                    log.push("b" + i);
                } finally {
                    log.push("f" + i);
                }
            }
        }
        function runAll() {
            const r = [];
            const l1 = [];
            r.push(normalTryFinally(l1) + ":" + l1.join(","));

            const l2 = [];
            try { throwTryFinally(l2); } catch (e) { l2.push("out:" + e); }
            r.push(l2.join(","));

            const l3 = [];
            tryCatchFinallyCatchOk(l3);
            r.push(l3.join(","));

            const l4 = [];
            try { tryCatchFinallyCatchThrows(l4); } catch (e) { l4.push("out:" + e); }
            r.push(l4.join(","));

            const l5 = [];
            r.push(returnInTry(l5) + ":" + l5.join(","));

            const l6 = [];
            r.push(returnInFinallyOverridesReturn(l6) + ":" + l6.join(","));

            const l7 = [];
            r.push(returnInFinallyOverridesThrow(l7) + ":" + l7.join(","));

            const l8 = [];
            try { throwInFinallyOverridesReturn(l8); } catch (e) { l8.push("out:" + e); }
            r.push(l8.join(","));

            const l9 = [];
            r.push(nestedReturns(l9) + ":" + l9.join(","));

            const l10 = [];
            try { innerCatchInsideOuterFinallyPreservesPendingErr(l10); } catch (e) { l10.push("out:" + e); }
            r.push(l10.join(","));

            const l11 = [];
            try { innerCallWithFinallyPreservesCallerPendingErr(l11); } catch (e) { l11.push("out:" + e); }
            r.push(l11.join(","));

            const l12 = [];
            breakContinueInFinally(l12);
            r.push(l12.join(","));

            return r.join("|");
        }
        runAll();
    "#,
        true,
    );
    // Every single try/finally function above MUST compile in Baseline (not rejected!)
    assert!(compiled >= 12, "expected all try/finally functions to compile in Baseline, got {compiled}");
    assert_eq!(
        out,
        [
            "ok:t,f",
            "t,f,out:boom",
            "t,c:e1,f,after",
            "t,c:e1,f,out:e2",
            "42:t,f",
            "99:t,f",
            "77:t,f",
            "t,f,out:finBoom",
            "123:inner,f1,f2,f3",
            "caught:innerErr,outerFinDone,out:outerErr",
            "helperFin,callerFin,out:callerErr",
            "b0,f0,f1,b2,f2,f3"
        ]
        .join("|")
    );

    // Verify uncatchable sandbox fuel termination BYPASSES `finally`!
    let (mut vm_sb, _) = make_vm(true);
    vm_sb.configure_sandbox(SandboxConfig {
        max_fuel: Some(5_000),
        ..Default::default()
    });
    let err = vm_sb
        .eval(
            r#"
            globalThis.finRan = 0;
            function spinInFinally() {
                try {
                    let i = 0;
                    while (true) { i++; }
                } finally {
                    globalThis.finRan = 1;
                }
            }
            spinInFinally();
        "#,
        )
        .expect_err("sandbox fuel exhaustion must terminate uncatchably");
    assert_eq!(vm_sb.jit_depth, 0);
    assert!(
        matches!(
            err.termination,
            Some(TerminationReason::FuelExhausted { .. })
        ),
        "expected FuelExhausted, got {:?}",
        err.termination
    );
    // Confirm `finally` was NEVER executed on uncatchable sandbox termination!
    vm_sb.configure_sandbox(SandboxConfig::default());
    let fin_ran = vm_sb.eval("globalThis.finRan").unwrap();
    assert_eq!(vm_sb.val_to_rust_string(fin_ran), "0");
}

#[test]
fn try_finally_loop_with_gc_safepoint_preserves_pending_err() {
    let (mut vm, compiled) = make_vm(true);
    vm.gc_threshold = 32; // fire gc_requested inside the finally loop!
    let val = vm
        .eval(
            r#"
            function finWithLoop() {
                try {
                    throw { msg: "must-survive" };
                } finally {
                    let s = 0;
                    for (let i = 0; i < 100; i++) {
                        const t = { i };
                        s += t.i;
                    }
                    globalThis.finLoopSum = s;
                }
            }
            let caught = "none";
            try { finWithLoop(); } catch (e) { caught = e.msg; }
            caught + "|" + globalThis.finLoopSum;
        "#,
        )
        .unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 1);
    assert_eq!(vm.val_to_rust_string(val), "must-survive|4950");
}

#[test]
fn hardening_c1_try_finally_nested_break_and_exception_preservation() {
    // Part A: Bytecode + Baseline parity cases (must match 100% between interpreter and Baseline!)
    let parity_src = r#"
        // 1. Inner `for..break` / `for..continue` inside `finally` must NOT wipe outer throw/return
        function innerBreakPreservesThrow(log) {
            try {
                throw "boom";
            } finally {
                for (let i = 0; i < 4; i++) {
                    if (i === 1) continue;
                    if (i === 2) break;
                    log.push("i" + i);
                }
            }
        }
        function innerBreakPreservesReturn(log) {
            try {
                return 42;
            } finally {
                for (let i = 0; i < 3; i++) {
                    if (i === 1) break;
                    log.push("r" + i);
                }
            }
        }
        // 2. Inner `try { throw 1; } catch {}` inside `finally` must preserve outer `return 42`
        function innerThrowCatchPreservesReturn() {
            try {
                return 42;
            } finally {
                try {
                    throw 1;
                } catch (e) {}
            }
        }
        // 3. Normal-entry inner `finally` inside throwing outer `finally` preserves outer throw
        function normalInnerFinallyPreservesThrow(log) {
            try {
                throw "OUTER";
            } finally {
                try {
                    log.push("inTry");
                } finally {
                    log.push("inFin");
                }
            }
        }
        // 4. Labeled `break outer` exiting `finally` cleanly discards outer throw
        function labeledBreakOutOfFinally(log) {
            outer: for (let i = 0; i < 3; i++) {
                try {
                    throw "discarded";
                } finally {
                    log.push("fin" + i);
                    break outer;
                }
            }
            return "escaped";
        }
        function runParity() {
            const out = [];

            const l1 = [];
            try { innerBreakPreservesThrow(l1); } catch (e) { l1.push("e:" + e); }
            out.push(l1.join(","));

            const l2 = [];
            const r2 = innerBreakPreservesReturn(l2);
            out.push(r2 + ":" + l2.join(","));

            out.push(String(innerThrowCatchPreservesReturn()));

            const l4 = [];
            try { normalInnerFinallyPreservesThrow(l4); } catch (e) { l4.push("e:" + e); }
            out.push(l4.join(","));

            const l5 = [];
            const r5 = labeledBreakOutOfFinally(l5);
            out.push(r5 + ":" + l5.join(","));

            return out.join("|");
        }
        runParity();
    "#;

    let mut interp_vm = Vm::new();
    let interp_val = interp_vm.eval(parity_src).unwrap();
    let interp_out = interp_vm.val_to_rust_string(interp_val);

    let (base_out, compiled, _vm) = eval_v07(parity_src, true);
    assert!(compiled >= 5, "all parity try/finally helpers should compile in Baseline, got {compiled}");
    let expected_parity = [
        "i0,e:boom",
        "42:r0",
        "42",
        "inTry,inFin,e:OUTER",
        "escaped:fin0",
    ]
    .join("|");
    assert_eq!(interp_out, expected_parity, "interpreter failed C1 parity cases");
    assert_eq!(base_out, expected_parity, "Baseline JIT failed C1 parity cases");

    // Part B: Baseline per-frame pending-finally stack cases (nested finally inside throwing finally)
    let (stack_out, compiled_stack, _vm2) = eval_v07(
        r#"
        // Inner `try { break; } finally {}` inside `for` inside outer `finally` preserves outer throw
        function innerTryBreakInLoopInsideFinally(log) {
            try {
                throw "OUTER_LOOP";
            } finally {
                for (let i = 0; i < 3; i++) {
                    try {
                        if (i === 1) break;
                    } finally {
                        log.push("lf" + i);
                    }
                }
            }
        }
        // Nested `try { throw "INNER"; } finally {}` inside `catch` inside outer `finally`
        function nestedFinallyPreservesOuterThrow(log) {
            try {
                throw "OUTER";
            } finally {
                try {
                    try {
                        throw "INNER";
                    } finally {
                        log.push("innerFin");
                    }
                } catch (e) {
                    log.push("caught:" + e);
                }
                log.push("outerFin");
            }
        }
        // `throw "FIN_BOOM"` INSIDE inner `finally` caught by inner `catch` must NOT leak
        // `finally_sp` or overwrite outer `"OUTER"`!
        function throwInInnerFinallyPreservesOuterThrow(log) {
            try {
                throw "OUTER2";
            } finally {
                try {
                    try {
                        throw "INNER2";
                    } finally {
                        log.push("innerFin2");
                        throw "FIN_BOOM";
                    }
                } catch (e) {
                    log.push("caught:" + e);
                }
                log.push("outerFin2");
            }
        }
        // Throw inside inner `finally` inside `try/catch/finally` must discard `"INNER"` on `catch`!
        function throwInInnerFinallyCaughtByTryCatchFinally(log) {
            try {
                try {
                    throw "INNER";
                } finally {
                    throw "FIN_BOOM";
                }
            } catch (e) {
                log.push("c:" + e);
            } finally {
                log.push("outerFin");
            }
        }
        // 3-level nested finally with `return` inside inner `try` inside mid `finally`
        function threeLevelReturnFromMidFinally(log) {
            try {
                try {
                    throw "MID";
                } finally {
                    try {
                        return 77;
                    } finally {
                        log.push("inner");
                    }
                }
            } finally {
                log.push("outer");
            }
        }
        // Normal-entry inner `finally` followed by trailing code in throwing outer `finally`!
        function normalInnerFinallyWithTrailingCodePreservesOuterThrow(log) {
            try {
                throw "OUTER_TRAIL";
            } finally {
                try {
                    log.push("t1");
                } finally {
                    log.push("f1");
                }
                log.push("afterInner");
            }
        }
        // Labeled `break mid` exiting ONLY inner `finally` preserves outer `finally` throw!
        function breakInnerFinallyPreservesOuterThrow(log) {
            try {
                throw "OUTER3";
            } finally {
                mid: for (let i = 0; i < 2; i++) {
                    try {
                        throw "INNER3";
                    } finally {
                        log.push("breakMid");
                        break mid;
                    }
                }
                log.push("afterMid");
            }
        }
        // Repeat in a loop to verify `finally_sp` returns to 0 and never leaks across iterations!
        function loopNoFinallySpLeak() {
            let count = 0;
            for (let i = 0; i < 40; i++) {
                try {
                    try {
                        throw i;
                    } finally {
                        if (i % 2 === 0) throw "even";
                    }
                } catch (e) {
                    count++;
                }
            }
            return count;
        }
        function runStack() {
            const r = [];

            const l0 = [];
            try { innerTryBreakInLoopInsideFinally(l0); } catch (e) { l0.push("e:" + e); }
            r.push(l0.join(","));

            const l1 = [];
            try { nestedFinallyPreservesOuterThrow(l1); } catch (e) { l1.push("e:" + e); }
            r.push(l1.join(","));

            const l2 = [];
            try { throwInInnerFinallyPreservesOuterThrow(l2); } catch (e) { l2.push("e:" + e); }
            r.push(l2.join(","));

            const l3 = [];
            throwInInnerFinallyCaughtByTryCatchFinally(l3);
            r.push(l3.join(","));

            const l3b = [];
            const r3b = threeLevelReturnFromMidFinally(l3b);
            r.push(r3b + ":" + l3b.join(","));

            const l3c = [];
            try { normalInnerFinallyWithTrailingCodePreservesOuterThrow(l3c); } catch (e) { l3c.push("e:" + e); }
            r.push(l3c.join(","));

            const l4 = [];
            try { breakInnerFinallyPreservesOuterThrow(l4); } catch (e) { l4.push("e:" + e); }
            r.push(l4.join(","));

            r.push(String(loopNoFinallySpLeak()));
            return r.join("|");
        }
        runStack();
    "#,
        true,
    );
    assert!(compiled_stack >= 8, "expected all nested finally helpers to compile, got {compiled_stack}");
    assert_eq!(
        stack_out,
        [
            "lf0,lf1,e:OUTER_LOOP",
            "innerFin,caught:INNER,outerFin,e:OUTER",
            "innerFin2,caught:FIN_BOOM,outerFin2,e:OUTER2",
            "c:FIN_BOOM,outerFin",
            "77:inner,outer",
            "t1,f1,afterInner,e:OUTER_TRAIL",
            "breakMid,afterMid,e:OUTER3",
            "40",
        ]
        .join("|")
    );
}

#[test]
fn hardening_c2_proxy_and_typedarray_in_proto_chain_set_prop_and_set_elem() {
    // End-to-end TypedArray & Proxy prototype chain `SetProp` / `SetElem` parity:
    // `proto_chain_clean_for_transition` must never cache inline transitions past exotic protos!
    let src = r#"
        function setDotNaN(o, v) { o.NaN = v; }
        function setDotInf(o, v) { o.Infinity = v; }
        function setDotX(o, v) { o.x = v; }
        function setKey(o, k, v) { o[k] = v; }
        function runExoticProto() {
            const ta = new Uint8Array(4);
            ta[0] = 7;
            let ownCreated = 0;
            for (let i = 0; i < 6; i++) {
                const c = Object.setPrototypeOf({}, ta);
                setDotX(c, i);
                setDotNaN(c, i);
                setDotInf(c, i);
                setKey(c, "nonNum", i);
                if (Object.prototype.hasOwnProperty.call(c, "NaN")
                    || Object.prototype.hasOwnProperty.call(c, "Infinity")) {
                    ownCreated++;
                }
            }
            const log = [];
            const px = new Proxy({}, {
                set(t, k, v) { log.push(String(k) + "=" + v); t[k] = v; return true; }
            });
            for (let i = 0; i < 6; i++) {
                const c = Object.setPrototypeOf({}, px);
                setDotX(c, i);
                setKey(c, "y", i);
            }
            return ownCreated + "|" + ta[0] + "|" + log.length;
        }
        runExoticProto();
    "#;

    let mut interp_vm = Vm::new();
    let iv = interp_vm.eval(src).unwrap();
    let interp_out = interp_vm.val_to_rust_string(iv);
    let (base_out, compiled, _vm) = eval_v07(src, true);
    assert!(compiled >= 4);
    assert_eq!(base_out, interp_out, "Baseline must match interpreter on exotic proto SetProp/SetElem");
    assert!(base_out.starts_with("0|7|"), "TypedArray proto must block canonical numeric own creation: {base_out}");
}

#[test]
fn hardening_c4_define_prop_clears_accessor_tracking() {
    let (out, compiled, vm) = eval_v07(
        r#"
        function readVal(o) {
            return o.v;
        }
        // Object literal with getter followed by data property of same name executes
        // `Op::DefineProp` -> `baseline_define_prop` directly inside a Baseline-compiled function!
        function makeOverwritten() {
            return {
                get v() { return "getter"; },
                v: 123,
            };
        }
        function run() {
            const items = [];
            for (let i = 0; i < 6; i++) {
                items.push(makeOverwritten());
            }
            globalThis.__c4_sample = items[0];
            let sum = 0;
            for (let i = 0; i < items.length; i++) {
                sum += readVal(items[i]);
            }
            return sum;
        }
        run();
    "#,
        true,
    );
    assert!(compiled >= 3, "makeOverwritten, readVal, and run must all compile in Baseline");
    assert_eq!(out, "738");
    // Verify `baseline_define_prop` cleared `has_own_accessor` on the object's shape
    // AND removed `(oid, v)` from `vm.heap.accessors`!
    let sample_atom = vm.interner.lookup("__c4_sample").expect("__c4_sample");
    let sample_val = vm
        .heap
        .get_own_prop(vm.global_obj, sample_atom)
        .expect("sample obj");
    let oid = sample_val.as_obj_id().expect("obj id");
    let shape_id = vm.heap.objects[oid as usize].shape;
    assert!(
        !vm.heap.shapes.get(shape_id).has_own_accessor,
        "baseline_define_prop overwriting the sole own accessor must clear Shape::has_own_accessor"
    );
    assert!(
        !vm.heap.accessors.keys().any(|&(o, _)| o == oid),
        "baseline_define_prop must remove the overwritten accessor from heap.accessors"
    );
}

#[test]
fn hardening_m1_deep_try_with_early_returns_rejected_safely() {
    // 28 nested try/catch blocks, each with an early `if (stopAt === k) return k;` that emits
    // a `PopHandler` BEFORE the next nested `try` — previously fooled linear `depth.saturating_sub(1)`
    // into reporting `max_depth == 1 <= 24`, silently dropping handlers 25..28 at runtime!
    let mut js = String::from("function deepTry(stopAt) {\n");
    for k in 0..28 {
        js.push_str(&format!("  try {{\n    if (stopAt === {k}) return {k};\n"));
    }
    js.push_str("    throw \"INNERMOST\";\n");
    for k in (0..28).rev() {
        js.push_str(&format!("  }} catch (e{k}) {{\n    if (stopAt === -1 && {k} === 27) return \"caught27:\" + e{k};\n    throw e{k};\n  }}\n"));
    }
    js.push_str("}\n[deepTry(0), deepTry(15), deepTry(27), deepTry(-1)].join(\"|\");\n");

    let (mut vm, compiled) = make_vm(true);
    let val = vm.eval(&js).expect("deepTry must succeed via interpreter fallback");
    assert_eq!(vm.val_to_rust_string(val), "0|15|27|caught27:INNERMOST");
    // Script chunk has 0 handlers (may compile), `deepTry` has 28 `PushHandler` ops -> MUST be rejected!
    // Verify specifically by compiling `deepTry`'s chunk directly with `BaselineJit`:
    let mut bj = BaselineJit::new();
    let deep_idx = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "deepTry"))
        .expect("deepTry chunk not found");
    assert!(
        matches!(
            bj.compile_chunk(&vm, deep_idx),
            JitCompileOutcome::Ineligible("deep_try_catch")
        ),
        "deepTry with 28 PushHandler ops must be rejected with deep_try_catch"
    );
    let _ = compiled;
}

#[test]
fn bonus_str_elem_ic_overflow_slots_and_gc_soundness() {
    let (mut vm, compiled) = make_vm(true);
    vm.gc_threshold = 64; // force GC sweeps mid-loop to verify GC-gen invalidation on overflow IC!
    let val = vm
        .eval(
            r#"
            function getDyn(o, k) {
                return o[k];
            }
            function makeAst1(i) {
                return {
                    type: "Identifier",
                    start: i,
                    end: i + 1,
                    loc: null,
                    range: null,
                    raw: "x",
                    // Overflow slots (>= 6):
                    name: "id_" + i,
                    computed: i % 2 === 0,
                    optional: false,
                    extraA: i * 10,
                    extraB: i * 100,
                    extraC: i + 7,
                };
            }
            function makeAst2(i) {
                return {
                    kind: "Literal",
                    p1: 1, p2: 2, p3: 3, p4: 4, p5: 5,
                    // Overflow slots (>= 6) on a 2nd shape:
                    extraA: i * 20,
                    extraB: i * 200,
                    extraC: i + 11,
                };
            }
            function runWalk() {
                const kA = "extraA";
                const kB = "extraB";
                const kC = "extraC";
                const kStart = "start";
                let sum = 0;
                for (let i = 0; i < 60; i++) {
                    const n1 = makeAst1(i);
                    const n2 = makeAst2(i);
                    // Read inline & overflow slots via dynamic string keys (hits 3-way StrElemIcCell!)
                    sum += getDyn(n1, kStart) + getDyn(n1, kA) + getDyn(n1, kB) + getDyn(n1, kC);
                    sum += getDyn(n2, kA) + getDyn(n2, kB) + getDyn(n2, kC);
                    // Mutate overflow slot and re-read to verify live read (not stale value!)
                    n1.extraC = i + 1000;
                    sum += getDyn(n1, kC);
                }
                // Missing & getter keys must still bail to slow path accurately
                const n = makeAst1(1);
                Object.defineProperty(n, "extraA", { get() { return 9999; } });
                const g = getDyn(n, kA);
                const m = String(getDyn(n, "doesNotExist"));
                return sum + "|" + g + "|" + m;
            }
            runWalk();
        "#,
        )
        .unwrap();
    assert!(compiled.load(Ordering::Relaxed) >= 3);
    // Expected sum:
    // For i in 0..60 (sum i = 1770):
    // n1: i + 10i + 100i + (i+7) = 112i + 7
    // n2: 20i + 200i + (i+11) = 221i + 11
    // mutated n1.extraC: i + 1000
    // total per i = 334i + 1018 -> 334*1770 + 60*1018 = 591180 + 61080 = 652260
    assert_eq!(vm.val_to_rust_string(val), "652260|9999|undefined");
}

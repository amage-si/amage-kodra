//! Round-2 Generic Tier-2 (`kodra-apex`) Optimization Verification Suite.
//! Covers:
//! - P1: `bb_cse` `Op::LoadThis` / `Op::GetUpvalue` / `Op::SetUpvalue` origin tracking +
//!   `SetPropFastPreserve` for both `OwnInline` and `OwnOverflow` slots.
//! - P2: Fused `str.charCodeAt(i)`, general `TAG_STR` `String.prototype` method fast path,
//!   `Ushr(x, 0)` `TAG_U48` representation (`fnv1a`), and inline SSE2 `Math.min`/`Math.max`.
//! - P3: Hottest-first / in-loop / smallest-first `micro_inline` budget allocation + `MAX_CALLER_OPS_V10 = 1300`.
//! - P4: Zero-alloc dense-array destructuring (`const [a, b, ...] = arr`) with hole/sparse/iterator/alias guards.
//! - P5: Shared 1024-entry megamorphic `get_str_elem_thunk` / `set_str_elem_thunk` stub caches +
//!   `Array.prototype.push` `argc == 2, 3` fast paths + `RequestCheckpoint` isolation soundness.

#![cfg(all(target_arch = "x86_64", unix))]

use kodra_apex::ApexBackend;
use kodra_vm::Vm;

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

fn assert_parity(code: &str, label: &str) -> String {
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    let r_i = eval_str(&mut vm_i, code);
    let r_a = eval_str(&mut vm_a, code);
    assert_eq!(
        r_a, r_i,
        "[{label}] Apex output mismatch vs interpreter!\nApex:   {r_a}\nInterp: {r_i}"
    );
    r_a
}

#[test]
fn r2_load_this_and_upvalue_cse_soundness() {
    let code = r#"
        class BigParser {
            constructor() {
                this.p0 = 1; this.p1 = 2; this.p2 = 3; this.p3 = 4;
                this.p4 = 5; this.p5 = 6; this.p6 = 7; this.p7 = 8;
                this.pos = 0; this.start = 0; this.end = 0; this.type = 1;
                this.value = 10; this.flags = 0;
            }
            step(n) {
                // Consecutive `LoadThis` + overflow reads + inline/overflow writes
                let acc = this.p0 + this.p1 + this.pos + this.start + this.end + this.value;
                this.p0 = (this.p0 + n) | 0;
                this.pos = (this.pos + 3) | 0;
                this.start = this.pos;
                this.end = (this.pos + 2) | 0;
                this.type = (this.type ^ n) & 7;
                this.value = (this.value + this.type) | 0;
                return (acc + this.p0 + this.pos + this.start + this.end + this.value) | 0;
            }
            stepWithFreezeCheck(n) {
                let s = this.p0 + this.pos;
                this.p0 = n;
                this.pos = n + 1;
                return s + this.p0 + this.pos;
            }
        }

        // Upvalue CSE + mutation (`SetUpvalue`) soundness
        function makeUpvalueRunner() {
            let env = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, k: 9 };
            let alt = { a: 10, b: 20, c: 30, d: 40, e: 50, f: 60, g: 70, h: 80, k: 90 };
            function run(swap) {
                let s = env.a + env.g + env.h + env.k;
                if (swap) {
                    const tmp = env;
                    env = alt;
                    alt = tmp;
                }
                // After SetUpvalue(env), MUST read from the swapped object, NEVER stale CSE slot!
                s += env.a + env.g + env.h + env.k;
                return s;
            }
            let total = 0;
            for (let i = 0; i < 400; i++) {
                total += run((i & 1) === 1);
            }
            return total;
        }

        // Derived constructor `super()` + `LoadThis`
        class Base { constructor(x) { this.x = x; this.y = x + 1; } }
        class Derived extends Base {
            constructor(x) {
                super(x);
                this.z = this.x + this.y;
            }
        }

        const p = new BigParser();
        let sum = 0;
        for (let i = 0; i < 500; i++) {
            sum = (sum + p.step(i & 15)) | 0;
        }
        const p2 = new BigParser();
        let fsum = 0;
        let fthrows = 0;
        for (let i = 0; i < 200; i++) {
            if (i === 150) Object.freeze(p2);
            try {
                fsum += p2.stepWithFreezeCheck(i);
            } catch (e) {
                if (e instanceof TypeError) fthrows++;
            }
        }
        let dsum = 0;
        for (let i = 0; i < 200; i++) {
            const d = new Derived(i);
            dsum += d.z;
        }
        [sum, fsum, fthrows, makeUpvalueRunner(), dsum].join(",");
    "#;
    assert_parity(code, "r2_load_this_and_upvalue_cse_soundness");
}

#[test]
fn r2_str_proto_fused_char_code_at_and_fnv1a_soundness() {
    let code = r#"
        function fnv1a(str, seed = 2166136261) {
            let h = seed >>> 0;
            for (let i = 0; i < str.length; i++) {
                h ^= str.charCodeAt(i);
                h = Math.imul(h, 16777619) >>> 0;
            }
            return h >>> 0;
        }

        function probeStrings(s, idx) {
            const c = s.charCodeAt(idx);
            const sl = s.slice(0, 3);
            const sub = s.substring(1, 4);
            const ok = s.startsWith("ab") && s.includes("cd");
            return `${Number.isNaN(c) ? "NaN" : c}|${sl}|${sub}|${ok}`;
        }

        // Warm both inline (<= 24B) and heap (> 24B) ASCII strings, plus non-ASCII & edge indices
        const shortStr = "abcdef1234";
        const longStr = "abcdefghijklmnopqrstuvwxyz0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_payload";
        const utfStr = "ab😀cdéfg";
        let h = 2166136261;
        for (let i = 0; i < 150; i++) {
            h = fnv1a(shortStr, h);
            h = fnv1a(longStr, h);
            h = fnv1a(utfStr, h);
        }

        const out = [];
        for (let i = 0; i < 120; i++) {
            if (i === 115) out.push(probeStrings(shortStr, -1));
            if (i === 116) out.push(probeStrings(shortStr, 999));
            if (i === 117) out.push(probeStrings(utfStr, 2));
            if (i === 118) out.push(probeStrings(longStr, 10));
            probeStrings(shortStr, 2);
        }

        // Strict ES2023 eval order: `null.charCodeAt(sideEffect())` MUST throw before calling sideEffect!
        let sideEffects = 0;
        function evalOrder(x) {
            return x.charCodeAt((sideEffects++, 0));
        }
        for (let i = 0; i < 100; i++) evalOrder("hello");
        let threw = 0;
        try {
            evalOrder(null);
        } catch (e) {
            if (e instanceof TypeError) threw = 1;
        }

        // Monkey-patching `String.prototype.charCodeAt` & `slice` MUST immediately take effect!
        const origCca = String.prototype.charCodeAt;
        const origSlice = String.prototype.slice;
        function readChar(s, i) { return s.charCodeAt(i); }
        function readSlice(s) { return s.slice(1, 3); }
        for (let i = 0; i < 150; i++) {
            readChar("hello", 1);
            readSlice("hello");
        }
        const beforeCca = readChar("hello", 1);
        const beforeSlice = readSlice("hello");
        String.prototype.charCodeAt = function(i) { return 777 + i; };
        String.prototype.slice = function() { return "PATCHED"; };
        const afterCca = readChar("hello", 1);
        const afterSlice = readSlice("hello");
        String.prototype.charCodeAt = origCca;
        String.prototype.slice = origSlice;
        const restoredCca = readChar("hello", 1);

        [h, out.join(";"), sideEffects, threw, beforeCca, beforeSlice, afterCca, afterSlice, restoredCca].join("|");
    "#;
    assert_parity(code, "r2_str_proto_fused_char_code_at_and_fnv1a_soundness");
}

#[test]
fn r2_math_min_max_exact_semantics() {
    let code = r#"
        function runMin(a, b) { return Math.min(a, b); }
        function runMax(a, b) { return Math.max(a, b); }
        const detachedMin = Math.min;
        const detachedMax = Math.max;
        function runDetached(a, b) { return detachedMin(a, b) + detachedMax(a, b); }

        // Warm with i32
        let acc = 0;
        for (let i = 0; i < 300; i++) {
            acc += runMin(i, 150) + runMax(i, 150) + runDetached(i, 100);
        }

        const fmt = (v) => Object.is(v, -0) ? "-0" : String(v);
        const pairs = [
            [0, -0],
            [-0, 0],
            [-0, -0],
            [0, 0],
            [NaN, 5],
            [5, NaN],
            [NaN, NaN],
            [Infinity, -Infinity],
            [-Infinity, 0],
            [1.5, 2],
            [2, 1.5],
            [2.5, 2.5],
            [-2147483648, 2147483647],
            ["3", 2],
            [{ valueOf() { return 4; } }, 7],
        ];
        const results = [];
        for (const [a, b] of pairs) {
            results.push(fmt(runMin(a, b)) + ":" + fmt(runMax(a, b)));
        }

        // Monkey-patch Math.min mid-execution
        const origMin = Math.min;
        Math.min = (a, b) => a + b + 1000;
        const patched = runMin(2, 3);
        Math.min = origMin;
        const restored = runMin(2, 3);

        [acc, results.join(","), patched, restored].join("|");
    "#;
    assert_parity(code, "r2_math_min_max_exact_semantics");
}

#[test]
fn r2_fast_array_destruct_soundness() {
    let code = r#"
        function take1(src) {
            const [a] = src;
            return a === undefined ? -1 : a;
        }
        function take2(src) {
            const [a, b] = src;
            return `${a}:${b}`;
        }
        function take4(src) {
            const [a, b, c, d] = src;
            return `${a},${b},${c},${d}`;
        }
        function takeAlias(x) {
            [x] = x;
            return x;
        }

        const out = [];
        // Warm dense fast paths
        for (let i = 0; i < 200; i++) {
            take1([i]);
            take2([i, i + 1]);
            take4([i, i + 1, i + 2, i + 3]);
            takeAlias([i]);
        }
        out.push(take1([]));
        out.push(take1([42]));
        out.push(take2([]));
        out.push(take2([10]));
        out.push(take2([10, 20, 30]));
        out.push(take4([1, 2]));
        out.push(take4([1, 2, 3, 4, 5]));
        out.push(takeAlias([99, 100]));

        // Hole + inherited prototype element
        const holed = [1, , 3];
        Array.prototype[1] = 77;
        out.push(take4(holed));
        delete Array.prototype[1];

        // Custom Symbol.iterator with return() tracking
        let retCalls = 0;
        const customIter = {
            [Symbol.iterator]() {
                let n = 0;
                return {
                    next() {
                        n++;
                        return n <= 5 ? { value: n * 10, done: false } : { value: undefined, done: true };
                    },
                    return() {
                        retCalls++;
                        return { value: undefined, done: true };
                    }
                };
            }
        };
        out.push(take2(customIter));
        out.push("ret=" + retCalls);

        // Throwing custom iterator
        const throwingIter = {
            [Symbol.iterator]() {
                return {
                    next() { throw new RangeError("boom"); }
                };
            }
        };
        let errName = "none";
        try {
            take2(throwingIter);
        } catch (e) {
            errName = e.name + ":" + e.message;
        }
        out.push(errName);

        // Generator & Set iterables
        function* gen() { yield "g1"; yield "g2"; yield "g3"; }
        out.push(take2(gen()));
        out.push(take2(new Set(["s1", "s2", "s3"])));

        // Patching Array.prototype[Symbol.iterator] MUST immediately bypass dense fast path!
        const origArrIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function*() { yield 888; yield 999; };
        out.push(take2([1, 2]));
        Array.prototype[Symbol.iterator] = origArrIter;
        out.push(take2([1, 2]));

        out.join("|");
    "#;
    assert_parity(code, "r2_fast_array_destruct_soundness");
}

#[test]
fn r2_megamorphic_str_elem_stub_cache_and_array_push23() {
    let code = r#"
        const keys = [];
        for (let k = 0; k < 16; k++) keys.push("k" + k);

        // Build 8 distinct shapes (inline + overflow) to force 4-way StrElem IC overflow into
        // shared 1024-entry `get_str_elem_thunk` & `set_str_elem_thunk` stub caches!
        const objs = [];
        for (let s = 0; s < 8; s++) {
            const o = {};
            for (let k = 0; k < 10; k++) {
                o[keys[(s + k) % 16]] = s * 100 + k;
            }
            Object.defineProperty(o, "ro", { value: 500 + s, writable: false, configurable: true, enumerable: true });
            objs.push(o);
        }

        function readMega(arr, ks) {
            let sum = 0;
            for (let i = 0; i < 400; i++) {
                const o = arr[i & 7];
                const k = ks[i & 15];
                const v = o[k];
                if (v !== undefined) sum += v;
                sum += o["ro"];
            }
            return sum;
        }

        function writeMega(arr, ks) {
            let sum = 0;
            for (let i = 0; i < 400; i++) {
                const o = arr[i & 7];
                const k = ks[i & 15];
                if (o[k] !== undefined) o[k] = o[k] + 1;
                o["ro"] = 9999; // MUST NOT overwrite non-writable!
                sum += o["ro"];
            }
            return sum;
        }

        // Dynamic object builder exercising megamorphic inline transitions via `set_str_elem_thunk`
        function buildObjects(ks) {
            let total = 0;
            for (let i = 0; i < 250; i++) {
                const out = {};
                const base = i & 7;
                for (let j = 0; j < 5; j++) {
                    out[ks[(base + j) & 15]] = i + j;
                }
                total += out[ks[base]];
            }
            return total;
        }

        // `Array.prototype.push` with argc == 2 and argc == 3 (including empty CoW & frozen arrays!)
        function pushTest() {
            let acc = 0;
            for (let i = 0; i < 300; i++) {
                const a = [];
                const l1 = a.push(i, i + 1);
                const l2 = a.push(i + 2, i + 3, i + 4);
                acc += l1 + l2 + a[0] + a[4];
            }
            let frozenErr = 0;
            const fr = Object.freeze([1]);
            try {
                fr.push(2, 3);
            } catch (e) {
                if (e instanceof TypeError) frozenErr = 1;
            }
            return acc + ":" + frozenErr;
        }

        const r1 = readMega(objs, keys);
        const w1 = writeMega(objs, keys);
        const r2 = readMega(objs, keys);
        const b1 = buildObjects(keys);
        const p1 = pushTest();
        [r1, w1, r2, b1, p1].join("|");
    "#;
    assert_parity(code, "r2_megamorphic_str_elem_stub_cache_and_array_push23");
}

#[test]
fn r2_request_checkpoint_isolation_soundness() {
    let mut vm = make_vm_apex();
    eval_str(
        &mut vm,
        r#"
        function sharedWorker(obj, keys, str, pair) {
            let h = 2166136261;
            for (let i = 0; i < str.length; i++) {
                h ^= str.charCodeAt(i);
                h = Math.imul(h, 16777619) >>> 0;
            }
            const [p0, p1] = pair;
            let sum = Math.min(p0, p1) + Math.max(p0, p1);
            for (let i = 0; i < keys.length; i++) {
                const k = keys[i];
                sum += obj[k];
                obj[k] = obj[k] + 1;
            }
            const out = [];
            out.push(h, sum);
            return out.join(":") + "|" + str.slice(0, 4);
        }
        const bootKeys = ["k0","k1","k2","k3","k4","k5","k6","k7"];
        const bootObj = { k0:1,k1:2,k2:3,k3:4,k4:5,k5:6,k6:7,k7:8 };
        for (let i = 0; i < 150; i++) {
            sharedWorker(bootObj, bootKeys, "boot_warmup_string", [i, 50]);
        }
        "#,
    );

    let ckpt = vm.capture_request_checkpoint();

    // Request 1: allocates request-local objects/strings AND monkey-patches String.prototype.slice
    let req1 = eval_str(
        &mut vm,
        r#"
        const o1 = { a0:10,a1:20,a2:30,a3:40,a4:50,a5:60,a6:70,a7:80 };
        const k1 = ["a0","a1","a2","a3","a4","a5","a6","a7"];
        String.prototype.slice = () => "REQ1_PATCH";
        sharedWorker(o1, k1, "request_one_payload", [7, 19]);
        "#,
    );
    assert!(req1.ends_with("|REQ1_PATCH"), "req1={req1}");

    vm.restore_request_checkpoint(&ckpt);

    // Request 2: MUST see clean String.prototype.slice & uncorrupted megamorphic caches!
    let req2 = eval_str(
        &mut vm,
        r#"
        const o2 = { b0:1,b1:2,b2:3,b3:4,b4:5,b5:6,b6:7,b7:8 };
        const k2 = ["b0","b1","b2","b3","b4","b5","b6","b7"];
        sharedWorker(o2, k2, "request_two_payload", [3, 11]);
        "#,
    );
    assert!(req2.ends_with("|requ"), "req2={req2}");

    // Request 3: identical to Request 2 after restore -> must produce exact same result!
    vm.restore_request_checkpoint(&ckpt);
    let req3 = eval_str(
        &mut vm,
        r#"
        const o2 = { b0:1,b1:2,b2:3,b3:4,b4:5,b5:6,b6:7,b7:8 };
        const k2 = ["b0","b1","b2","b3","b4","b5","b6","b7"];
        sharedWorker(o2, k2, "request_two_payload", [3, 11]);
        "#,
    );
    assert_eq!(req2, req3);
}

#[test]
fn r2_self_healing_shape_compatibility_and_gc_soundness() {
    let code = r#"
        class Scanner {
            constructor(src) {
                this.f0 = 1;
                this.f1 = 2;
                this.f2 = 3;
                this.f3 = 4;
                this.f4 = 5;
                this.f5 = 6;
                // Overflow properties (>= 6)
                this.input = src;
                this.pos = 0;
                this.acc = 0;
                this.mode = 1;
            }
            charAtPos(idx) {
                return this.input.charCodeAt(idx);
            }
            peek() {
                return this.charAtPos(this.pos);
            }
            step() {
                const c = this.peek();
                this.acc = (this.acc + c + this.f0 + this.mode) | 0;
                this.pos = this.pos + 1;
                return this.pos < this.input.length;
            }
        }

        const src = "abcdefghijklmnopqrstuvwxyz0123456789".repeat(12);
        const s1 = new Scanner(src);
        // Warm Tier-2 while `Scanner` has its initial 10-property shape `S_10`!
        let n1 = 0;
        while (s1.step() && n1 < 220) n1++;

        // Lazily add a new property mid-run (`S_10 -> S_11`), just like real parsers/tokenizers!
        s1.inTemplate = true;
        let n2 = 0;
        while (s1.step()) n2++;

        // Subclass adding an extra field (`S_12`) AND another instance shadowing `peek` with own prop!
        const s2 = new Scanner(src);
        s2.inTemplate = false;
        s2.extraField = 99;
        while (s2.step()) {}

        // Adversarial 1: shadow prototype method `peek` with an own property on a new shape!
        const s3 = new Scanner("ABCD");
        s3.peek = function() { return 1000; };
        while (s3.step()) {}

        // Adversarial 2: replace `pos` with a non-writable property on a descendant shape!
        const s4 = new Scanner("XY");
        Object.defineProperty(s4, "pos", { value: 0, writable: false, configurable: true });
        let roThrows = 0;
        try { s4.step(); } catch (e) { if (e instanceof TypeError) roThrows++; }

        // Adversarial 3: add an own getter for `input` on a new object!
        const s5 = new Scanner("ZZ");
        let getterHits = 0;
        Object.defineProperty(s5, "input", {
            get() { getterHits++; return "PQ"; },
            configurable: true
        });
        while (s5.step()) {}

        // Adversarial 4: patch `Scanner.prototype.charAtPos` AFTER self-healing!
        const origCharAtPos = Scanner.prototype.charAtPos;
        Scanner.prototype.charAtPos = function(idx) { return 77; };
        const s6 = new Scanner("AB");
        s6.inTemplate = true;
        while (s6.step()) {}
        Scanner.prototype.charAtPos = origCharAtPos;

        [n1, n2, s1.acc, s2.acc, s3.acc, roThrows, s4.pos, s5.acc, getterHits, s6.acc].join("|");
    "#;
    assert_parity(code, "r2_self_healing_shape_compatibility_and_gc_soundness");
}

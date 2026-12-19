//! Wave 8.2D Tier-2 Cranelift JIT tests:
//!
//! 1. Inline GC-safe `JitStrConstCell` (`Op::LoadConst Str` + prologue preloading in loops +
//!    inlined methods) across forced Minor & Major GC cycles.
//! 2. `MidNoneIon` (`opt_level = "none"` + Ion regalloc) compilation of large call-heavy looping
//!    functions (`> 120` ops, `>= 3` calls) verifying exact parity with interpreter & `OptIon`.
//! 3. Widened zero-alloc stack Array `for..of` (exact forward CFG reaching-defs allowing register
//!    reuse before/after `for..of`, `try/catch` mid-loop throws, `break`/`continue`/`return`,
//!    array destructuring, mid-loop mutation, sparse arrays, and `[Symbol.iterator]` overrides).
//! 4. 4-way inline `JitInIcCell` (`Op::In`) across own inline/overflow slots, polymorphic shapes,
//!    `delete`, prototype chains & prototype mutation invalidation, `Object.setPrototypeOf`,
//!    accessors, `Proxy` `has` traps (direct & prototype), `Array`/`TypedArray`/`Function`,
//!    non-object `TypeError`, and GC epoch invalidation.
//! 5. Inline `Number.{isNaN,isFinite,isInteger,isSafeInteger}` builtins + monkey-patching & getter
//!    invalidation.
//! 6. `JitCallIcCell` multi-instance upvalue closures (>4 distinct `fn_oid` sharing 1 `chunk_idx`),
//!    mixed builtins/bound functions/exceptions, and GC invalidation.
//! 7. Specialized `const_str_other` `StrictEq` / `StrictNeq` on interned, dynamic, and non-string
//!    values across GC cycles.

use kodra_jit::{CraneliftJit, LazyCraneliftJit};
use kodra_vm::{EvalSource, Value, Vm, JIT_TIER_OPT};

fn format_val(vm: &Vm, v: Value) -> String {
    if let Some(i) = v.as_int() {
        i.to_string()
    } else if let Some(f) = v.as_number() {
        if f == 0.0 && f.is_sign_negative() {
            "-0".to_owned()
        } else {
            f.to_string()
        }
    } else if let Some(b) = v.as_bool() {
        b.to_string()
    } else if v.is_undefined() {
        "undefined".to_owned()
    } else if v.is_null() {
        "null".to_owned()
    } else if let Some(sid) = v.as_str_id() {
        vm.heap.str_ref(sid).to_owned()
    } else {
        format!("{v:?}")
    }
}

fn eval_interp(name: &str, src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let res = vm
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("interpreter failed on {name}: {}", e.message));
    format_val(&vm, res)
}

fn run_parity_both_backends(name: &str, src: &str, gc_threshold: Option<usize>) -> (Vm, Vm) {
    let expected = eval_interp(name, src);

    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.missing_stub_enabled = true;
    if let Some(th) = gc_threshold {
        vm_c.gc_threshold = th;
    }
    vm_c.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res_c = vm_c
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("CraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_c.jit_depth, 0);
    assert_eq!(
        expected,
        format_val(&vm_c, res_c),
        "CraneliftJit parity mismatch on {name}"
    );

    let mut vm_l = Vm::new();
    vm_l.jit_enabled = true;
    vm_l.jit_threshold = 2;
    vm_l.missing_stub_enabled = true;
    if let Some(th) = gc_threshold {
        vm_l.gc_threshold = th;
    }
    vm_l.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let res_l = vm_l
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("LazyCraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_l.jit_depth, 0);
    assert_eq!(
        expected,
        format_val(&vm_l, res_l),
        "LazyCraneliftJit parity mismatch on {name}"
    );

    (vm_c, vm_l)
}

#[test]
fn jit_str_const_cell_gc_safety_minor_and_major() {
    let src = r#"
        const helper = {
            tag(i) {
                return (i & 1) === 0 ? "inline_even_tag" : "inline_odd_tag";
            }
        };

        // Loop-free function with >20 distinct string constants + inlined method string constants.
        function pickLoopless(k) {
            let s = "";
            if (k === 0) s = "str_const_00";
            else if (k === 1) s = "str_const_01";
            else if (k === 2) s = "str_const_02";
            else if (k === 3) s = "str_const_03";
            else if (k === 4) s = "str_const_04";
            else if (k === 5) s = "str_const_05";
            else if (k === 6) s = "str_const_06";
            else if (k === 7) s = "str_const_07";
            else if (k === 8) s = "str_const_08";
            else if (k === 9) s = "str_const_09";
            else if (k === 10) s = "str_const_10";
            else if (k === 11) s = "str_const_11";
            else if (k === 12) s = "str_const_12";
            else if (k === 13) s = "str_const_13";
            else if (k === 14) s = "str_const_14";
            else if (k === 15) s = "str_const_15";
            else if (k === 16) s = "str_const_16";
            else if (k === 17) s = "str_const_17";
            else if (k === 18) s = "str_const_18";
            else if (k === 19) s = "str_const_19";
            else s = "str_const_overflow";
            if (k === 999) throw new Error("boom_str");
            return s + ":" + helper.tag(k);
        }

        // Looping function with 22 distinct string constants (first 16 prologue-cached via
        // JitStrConstCell + remaining 6 loaded inline at Op::LoadConst).
        function scanLooping(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const m = i % 22;
                let s;
                if (m === 0) s = "lp_00";
                else if (m === 1) s = "lp_01";
                else if (m === 2) s = "lp_02";
                else if (m === 3) s = "lp_03";
                else if (m === 4) s = "lp_04";
                else if (m === 5) s = "lp_05";
                else if (m === 6) s = "lp_06";
                else if (m === 7) s = "lp_07";
                else if (m === 8) s = "lp_08";
                else if (m === 9) s = "lp_09";
                else if (m === 10) s = "lp_10";
                else if (m === 11) s = "lp_11";
                else if (m === 12) s = "lp_12";
                else if (m === 13) s = "lp_13";
                else if (m === 14) s = "lp_14";
                else if (m === 15) s = "lp_15";
                else if (m === 16) s = "lp_16";
                else if (m === 17) s = "lp_17";
                else if (m === 18) s = "lp_18";
                else if (m === 19) s = "lp_19";
                else if (m === 20) s = "lp_20";
                else s = "lp_21";
                if (s === "lp_18") acc += 7;
                else if (s === "lp_03") acc += 3;
                else acc += s.length;
            }
            return acc;
        }

        let hash = 0;
        let caught = 0;
        let churn = [];
        for (let round = 0; round < 60; round++) {
            // Allocate enough temporary strings/objects to force repeated Minor AND Major GCs.
            churn = [];
            for (let g = 0; g < 120; g++) {
                churn.push({ a: "tmp_" + round + "_" + g, b: g });
            }
            for (let k = 0; k < 21; k++) {
                const v = pickLoopless(k);
                hash = (hash * 31 + v.length + v.charCodeAt(10)) | 0;
            }
            try {
                pickLoopless(999);
            } catch (e) {
                if (e.message === "boom_str") caught++;
            }
            hash = (hash + scanLooping(44)) | 0;
        }
        hash + ":" + caught + ":" + pickLoopless(19) + ":" + pickLoopless(20);
    "#;

    let (mut vm_c, mut vm_l) = run_parity_both_backends("str_const_gc", src, Some(1500));
    let pre_gc_c = vm_c.heap.total_gc_runs;
    let pre_ep_c = vm_c.ic_valid_epoch;
    assert!(
        pre_gc_c >= 1,
        "expected >= 1 automatic Minor GC during allocation churn, got {pre_gc_c}"
    );
    // Force explicit Major GC cycles while Tier-2 compiled functions with populated
    // `JitStrConstCell`s are already live, then re-invoke them and assert exact parity!
    let followup = r#"
        let h2 = 0;
        for (let k = 0; k < 21; k++) {
            const v = pickLoopless(k);
            h2 = (h2 * 31 + v.length + v.charCodeAt(10)) | 0;
        }
        h2 = (h2 + scanLooping(44)) | 0;
        h2 + ":" + pickLoopless(18) + ":" + pickLoopless(20);
    "#;
    let expected_followup = {
        let mut vm_i = Vm::new();
        vm_i.jit_enabled = false;
        vm_i.eval_with_source(EvalSource::js("str_const_gc_i1", src)).unwrap();
        let r = vm_i.eval_with_source(EvalSource::js("str_const_gc_i2", followup)).unwrap();
        format_val(&vm_i, r)
    };
    for _ in 0..5 {
        vm_c.collect_garbage();
        vm_l.collect_garbage();
    }
    assert!(
        vm_c.heap.total_gc_runs >= pre_gc_c + 5 && vm_c.ic_valid_epoch >= pre_ep_c + 5,
        "expected >= 5 Major GCs + ic_valid_epoch bumps: runs={} ep={}",
        vm_c.heap.total_gc_runs,
        vm_c.ic_valid_epoch
    );
    let r_c2 = vm_c
        .eval_with_source(EvalSource::js("str_const_gc_post_major_c", followup))
        .expect("CraneliftJit post-Major-GC");
    let r_l2 = vm_l
        .eval_with_source(EvalSource::js("str_const_gc_post_major_l", followup))
        .expect("LazyCraneliftJit post-Major-GC");
    assert_eq!(format_val(&vm_c, r_c2), expected_followup);
    assert_eq!(format_val(&vm_l, r_l2), expected_followup);
}

#[test]
fn mid_none_ion_large_looping_function_parity() {
    // Build a >240-op, call-heavy looping function so LazyCraneliftJit promotes it to `MidNoneIon`
    // (`opt_level = "none"` + Ion regalloc) and verify exact parity with interpreter & OptIon.
    let mut body = String::new();
    body.push_str(
        r#"
        function auxAdd(x, y) { return (x + y) | 0; }
        function auxTag(s) { return s.startsWith("k_") ? s.length : 1; }
        function auxCheck(o, k) { return (k in o) ? 2 : 0; }
        function bigLoopDriver(items, extra) {
            let acc = 0;
            for (const it of items) {
                if (Number.isInteger(it.v) && Number.isSafeInteger(it.v)) {
                    acc = auxAdd(acc, it.v);
                }
                if ("tag" in it) {
                    acc = auxAdd(acc, auxTag(it.tag));
                }
                acc = auxAdd(acc, auxCheck(it, "missing"));
                try {
                    if (it.v < 0) throw new Error("neg");
                } catch (e) {
                    if (e.message === "neg") acc += 5;
                }
        "#,
    );
    // Add 35 distinct guarded branches/property ops so bytecode length > 260 ops.
    for i in 0..35 {
        body.push_str(&format!(
            "        if (it.v === {i}) {{ acc = auxAdd(acc, extra.f{m} + (\"f{m}\" in extra ? 1 : 0)); }}\n",
            i = i,
            m = i % 7
        ));
    }
    body.push_str(
        r#"
            }
            return acc;
        }
        const extra = { f0: 3, f1: 5, f2: 7, f3: 11, f4: 13, f5: 17, f6: 19 };
        const items = [];
        for (let i = -2; i < 6; i++) {
            items.push(i % 2 === 0 ? { v: i, tag: "k_" + i } : { v: i + 0.5, tag: "x_" + i });
        }
        let total = 0;
        // Run 40,000 calls (crosses 2 Baseline deferral stages -> promotes `bigLoopDriver` to
        // `MidNoneIon` `JIT_TIER_OPT`!).
        for (let r = 0; r < 40000; r++) {
            total = (total + bigLoopDriver(items, extra)) | 0;
        }
        total;
        "#,
    );

    let (_vm_c, vm_l) = run_parity_both_backends("mid_none_ion_large_loop", &body, None);
    let promoted_big = vm_l
        .program
        .chunks
        .iter()
        .enumerate()
        .any(|(ci, ch)| {
            ch.name
                .is_some_and(|a| vm_l.interner.resolve(a) == "bigLoopDriver")
                && ch.code.len() > 200
                && vm_l.jit_tiers.get(ci).copied().unwrap_or(0) == JIT_TIER_OPT
        });
    assert!(
        promoted_big,
        "expected large call-heavy looping `bigLoopDriver` (>200 ops) to promote to JIT_TIER_OPT"
    );
}

#[test]
fn widened_stack_array_for_of_register_reuse_and_edge_cases() {
    let src = r#"
        // Sequential for..of loops reusing the same block-scoped register before/after + try/catch.
        function seqReuse(a, b, doThrow) {
            let pre = 10;
            let sum = pre;
            {
                for (const x of a) {
                    if (x === 99) continue;
                    if (x === -1) break;
                    sum += x;
                }
            }
            let mid = sum + 1;
            {
                for (const y of b) {
                    sum += y * 2;
                }
            }
            try {
                for (const z of a) {
                    if (doThrow && z === 3) throw new Error("mid_iter");
                    sum += z;
                }
            } catch (err) {
                sum += err.message.length;
            }
            // Early return inside for..of
            for (const w of b) {
                if (w === 77) return sum + 1000;
            }
            return sum + mid;
        }

        // Array destructuring + nested for..of + mutation mid-loop + sparse array.
        function edgeIter(arr, sparse) {
            const [first, second] = arr;
            let acc = (first || 0) + (second || 0);
            for (const x of sparse) {
                acc += x === undefined ? 100 : x;
            }
            const copy = [1, 2, 3];
            let mutSum = 0;
            for (const v of copy) {
                mutSum += v;
                if (v === 2) copy.push(4);
            }
            return acc + mutSum;
        }

        // Custom per-instance [Symbol.iterator] on an Array.
        function runCustom(arr) {
            let s = 0;
            for (const x of arr) s += x;
            return s;
        }

        const a1 = [1, 2, 3, 99, 4, -1, 50];
        const b1 = [5, 6];
        const b2 = [5, 77, 6];
        const sp = [10, , 30];

        let out = 0;
        for (let i = 0; i < 400; i++) {
            out = (out + seqReuse(a1, (i & 1) ? b2 : b1, (i % 5) === 0)) | 0;
            out = (out + edgeIter([7, 8, 9], sp)) | 0;
            out = (out + runCustom([1, 2, 3])) | 0;
        }

        // Now pass an Array with overridden per-instance [Symbol.iterator] to the hot Tier-2 fn!
        const customArr = [1, 2, 3];
        customArr[Symbol.iterator] = function() {
            let i = 0;
            const vals = [100, 200];
            return {
                next() {
                    if (i < vals.length) return { value: vals[i++], done: false };
                    return { value: undefined, done: true };
                }
            };
        };
        const customRes = runCustom(customArr);

        // Also test empty array & prototype [Symbol.iterator] mutation mid-run!
        const emptyRes = seqReuse([], [], false);
        const origIter = Array.prototype[Symbol.iterator];
        Array.prototype[Symbol.iterator] = function() {
            let done = false;
            return {
                next() {
                    if (!done) { done = true; return { value: 42, done: false }; }
                    return { value: undefined, done: true };
                }
            };
        };
        const protoMutRes = runCustom([1, 2, 3]);
        Array.prototype[Symbol.iterator] = origIter;
        const restoredRes = runCustom([1, 2, 3]);

        out + ":" + customRes + ":" + emptyRes + ":" + protoMutRes + ":" + restoredRes;
    "#;

    run_parity_both_backends("widened_for_of", src, None);
}

#[test]
fn widened_stack_array_for_of_zero_alloc_on_register_reuse() {
    // Prove that a Tier-2 function with two sequential `for..of` loops sharing `iter_reg`
    // triggers ZERO GC cycles / near-zero allocations over 20,000 iterations!
    let src = r#"
        function sumTwo(a, b) {
            let s = 0;
            {
                for (const x of a) s += x;
            }
            {
                for (const y of b) s += y;
            }
            return s;
        }
        const a = [1, 2, 3, 4, 5];
        const b = [6, 7, 8, 9, 10];
        // Warmup & compile to Tier-2
        for (let i = 0; i < 20; i++) sumTwo(a, b);
        let acc = 0;
        for (let i = 0; i < 20000; i++) {
            acc += sumTwo(a, b);
        }
        acc;
    "#;

    let (vm_c, _vm_l) = run_parity_both_backends("for_of_zero_alloc", src, None);
    assert_eq!(
        vm_c.heap.total_gc_runs, 0,
        "expected 0 GC runs on zero-alloc reused-register stack for..of (40,000 loops), got {}",
        vm_c.heap.total_gc_runs
    );
}

#[test]
fn jit_in_ic_cell_parity_and_invalidation() {
    let src = r#"
        function checkIn(obj, k) {
            return (k in obj) ? 1 : 0;
        }
        function checkFixedIn(obj) {
            let r = 0;
            if ("a" in obj) r += 1;
            if ("b" in obj) r += 2;
            if ("ov7" in obj) r += 4;
            if ("inherited" in obj) r += 8;
            if ("missing" in obj) r += 16;
            if ("undefVal" in obj) r += 32;
            return r;
        }

        const baseProto = { inherited: 123 };
        const altProto = { missing: 999 };
        const s1 = Object.create(baseProto); s1.a = 1; s1.undefVal = undefined;
        const s2 = { a: 1, b: 2 };
        const s3 = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, ov7: 8 }; // overflow slots (>6)
        const s4 = { x: 1 };
        const s5 = { y: 2, b: 9 };
        const s6 = { z: 3, a: 4, ov7: 5 };
        const shapes = [s1, s2, s3, s4, s5, s6];

        let acc = 0;
        for (let i = 0; i < 300; i++) {
            const o = shapes[i % shapes.length];
            acc += checkFixedIn(o);
            acc += checkIn(o, "a");
            acc += checkIn(o, "ov7");
            acc += checkIn(o, "inherited");
        }

        // 1. Delete own property -> transitions shape -> must immediately flip true -> false!
        const delObj = { a: 1, b: 2 };
        const beforeDel = checkFixedIn(delObj);
        delete delObj.a;
        const afterDel = checkFixedIn(delObj);

        // 2. Prototype mutation -> bumps ic_valid_epoch -> must invalidate cached true/false!
        const protoChild = Object.create(baseProto);
        protoChild.a = 1;
        const beforeProtoMut = checkFixedIn(protoChild);
        delete baseProto.inherited;
        baseProto.missing = 42;
        const afterProtoMut = checkFixedIn(protoChild);
        baseProto.inherited = 123;
        delete baseProto.missing;

        // 3. Object.setPrototypeOf -> transitions shape!
        const setp = Object.create(baseProto);
        const beforeSetP = checkFixedIn(setp);
        Object.setPrototypeOf(setp, altProto);
        const afterSetP = checkFixedIn(setp);

        // 4. Own accessor via Object.defineProperty: `in` must return true WITHOUT invoking getter!
        let getterCalled = 0;
        const accObj = { a: 1 };
        checkFixedIn(accObj);
        Object.defineProperty(accObj, "missing", {
            get() { getterCalled++; return 1; },
            configurable: true,
        });
        const withAcc = checkFixedIn(accObj);

        // 5. Proxy `has` trap (direct AND on prototype chain)!
        let proxyTraps = 0;
        const pDirect = new Proxy({ a: 1 }, {
            has(t, k) { proxyTraps++; return k === "missing"; }
        });
        const pDirectRes = checkFixedIn(pDirect);
        const pProto = new Proxy({}, {
            has(t, k) { proxyTraps++; return k === "inherited"; }
        });
        const pChild = Object.create(pProto);
        const pProtoRes = checkFixedIn(pChild);

        // 6. Array (length, dense index, hole), TypedArray, Function, Symbol, int key, non-object TypeError!
        const arr = [10, , 30];
        const ta = new Int32Array(4);
        function sampleFn(x, y) { return x + y; }
        const sym = Symbol("k");
        const symObj = { [sym]: 1 };
        const specials = [
            checkIn(arr, "length"),
            checkIn(arr, 0),
            checkIn(arr, 1),
            checkIn(arr, 2),
            checkIn(ta, 3),
            checkIn(ta, 4),
            checkIn(sampleFn, "length"),
            checkIn(sampleFn, "name"),
            checkIn(symObj, sym),
            checkIn({}, sym),
        ].join(",");

        let typeErrCaught = 0;
        try { checkIn(null, "a"); } catch (e) { if (e instanceof TypeError) typeErrCaught++; }
        try { checkIn(42, "a"); } catch (e) { if (e instanceof TypeError) typeErrCaught++; }

        // 7. Forced GC churn invalidates cached string IDs in JitInIcCell!
        for (let r = 0; r < 40; r++) {
            let tmp = [];
            for (let g = 0; g < 80; g++) tmp.push({ k: "gc_" + r + "_" + g });
            acc += checkFixedIn(s3);
            acc += checkIn(s2, "a" + "");
        }

        [
            acc, beforeDel, afterDel, beforeProtoMut, afterProtoMut,
            beforeSetP, afterSetP, withAcc, getterCalled,
            pDirectRes, pProtoRes, proxyTraps, specials, typeErrCaught
        ].join("|");
    "#;

    let (mut vm_c, mut vm_l) = run_parity_both_backends("jit_in_ic_cell", src, Some(1500));
    let pre_ep = vm_c.ic_valid_epoch;
    for _ in 0..3 {
        vm_c.collect_garbage();
        vm_l.collect_garbage();
    }
    assert!(
        vm_c.heap.total_gc_runs >= 3 && vm_c.ic_valid_epoch >= pre_ep + 3,
        "expected >= 3 GC runs + epoch bumps in jit_in_ic_cell test"
    );
    let post = r#"checkFixedIn(s1) + ":" + checkFixedIn(s3) + ":" + checkIn(s2, "a") + ":" + checkIn(s4, "a")"#;
    let r_c = vm_c.eval_with_source(EvalSource::js("in_post_gc_c", post)).unwrap();
    let r_l = vm_l.eval_with_source(EvalSource::js("in_post_gc_l", post)).unwrap();
    assert_eq!(format_val(&vm_c, r_c), "41:7:1:0");
    assert_eq!(format_val(&vm_l, r_l), "41:7:1:0");
}

#[test]
fn inline_number_static_builtins_and_monkey_patch() {
    let src = r#"
        function testAll(v) {
            return (Number.isNaN(v) ? 1 : 0)
                 + (Number.isFinite(v) ? 2 : 0)
                 + (Number.isInteger(v) ? 4 : 0)
                 + (Number.isSafeInteger(v) ? 8 : 0);
        }

        const vals = [
            0, -0, 1, -1, 42, -2147483648, 2147483647,
            1.5, -1.5, 3.0, 1e20, -1e20,
            Number.MAX_SAFE_INTEGER, Number.MIN_SAFE_INTEGER,
            Number.MAX_SAFE_INTEGER + 1, Number.MIN_SAFE_INTEGER - 1,
            Infinity, -Infinity, NaN,
            "1", "NaN", "0", "", true, false, null, undefined, {}, [], 1n
        ];

        let sig = [];
        for (let r = 0; r < 60; r++) {
            let row = 0;
            for (let i = 0; i < vals.length; i++) {
                row = (row * 17 + testAll(vals[i])) | 0;
            }
            if (r === 0 || r === 59) sig.push(row);
        }

        // Monkey-patch Number.isInteger mid-run -> must deopt immediately!
        const origInt = Number.isInteger;
        Number.isInteger = (x) => x === 999;
        const patched1 = testAll(999) + ":" + testAll(42);
        Number.isInteger = origInt;
        const restored1 = testAll(42);

        // Replace Number.isFinite with a getter -> must deopt immediately!
        const origDesc = Object.getOwnPropertyDescriptor(Number, "isFinite");
        let getterHits = 0;
        Object.defineProperty(Number, "isFinite", {
            get() { getterHits++; return () => false; },
            configurable: true,
        });
        const patched2 = testAll(42);
        Object.defineProperty(Number, "isFinite", origDesc);
        const restored2 = testAll(42);

        sig.join(",") + "|" + patched1 + "|" + restored1 + "|" + patched2 + "|" + getterHits + "|" + restored2;
    "#;

    run_parity_both_backends("inline_number_static", src, None);
}

#[test]
fn jit_call_ic_cell_multi_instance_closures_and_gc() {
    let src = r#"
        // Factory allocating 6 distinct closure objects sharing 1 `chunk_idx` with distinct upvalues!
        function makeCheck(minVal, mulVal, tag) {
            return function(x) {
                if (x < minVal) throw new Error(tag);
                return (x * mulVal + minVal) | 0;
            };
        }

        const checks = [
            makeCheck(1, 2, "c0"),
            makeCheck(2, 3, "c1"),
            makeCheck(3, 5, "c2"),
            makeCheck(4, 7, "c3"),
            makeCheck(5, 11, "c4"),
            makeCheck(6, 13, "c5"),
        ];

        function runChecks(fns, x) {
            let acc = 0;
            for (let i = 0; i < fns.length; i++) {
                const fn = fns[i];
                acc = (acc + fn(x)) | 0;
            }
            return acc;
        }

        let total = 0;
        let errs = 0;
        for (let r = 0; r < 1200; r++) {
            if ((r % 150) === 0) {
                let trash = [];
                for (let g = 0; g < 100; g++) trash.push({ g, s: "t" + g });
            }
            total = (total + runChecks(checks, 10 + (r % 5))) | 0;
        }

        // Mix native builtin, bound function, and throwing closure at the SAME call site!
        const boundFn = (function(a, b) { return this.base + a + b; }).bind({ base: 100 }, 20);
        const mixed = [checks[0], Math.abs, boundFn, checks[5]];
        const mixRes = runChecks(mixed, 10);
        try {
            runChecks(checks, 2);
        } catch (e) {
            if (e.message === "c2") errs++;
        }

        total + ":" + mixRes + ":" + errs;
    "#;

    let (mut vm_c, mut vm_l) = run_parity_both_backends("call_ic_multi_instance", src, Some(1500));
    let pre_ep = vm_c.ic_valid_epoch;
    for _ in 0..3 {
        vm_c.collect_garbage();
        vm_l.collect_garbage();
    }
    assert!(
        vm_c.heap.total_gc_runs >= 3 && vm_c.ic_valid_epoch >= pre_ep + 3,
        "expected >= 3 GC runs + epoch bumps in call_ic_multi_instance test"
    );
    let post = "runChecks(checks, 10) + ':' + runChecks(mixed, 10)";
    let r_c = vm_c.eval_with_source(EvalSource::js("call_post_gc_c", post)).unwrap();
    let r_l = vm_l.eval_with_source(EvalSource::js("call_post_gc_l", post)).unwrap();
    assert_eq!(format_val(&vm_c, r_c), format_val(&vm_l, r_l));
}

#[test]
fn const_str_strict_eq_and_neq_edge_cases() {
    let src = r#"
        function eqLoopless(v) {
            let r = 0;
            if (v === "object") r += 1;
            if (v !== "string") r += 2;
            if ("number" === v) r += 4;
            if ("boolean" !== v) r += 8;
            return r;
        }

        function eqLooping(arr) {
            let r = 0;
            for (let i = 0; i < arr.length; i++) {
                const v = arr[i];
                if (v === "object") r += 1;
                if (v !== "string") r += 2;
                if ("number" === v) r += 4;
                if ("boolean" !== v) r += 8;
            }
            return r;
        }

        const sneaky = { toString() { return "object"; }, valueOf() { return "object"; } };
        const dynObj = "obj" + "ect";
        const dynStr = "str" + "ing";
        const dynNum = "num" + "ber";
        const dynBool = "bool" + "ean";
        const inputs = [
            "object", "string", "number", "boolean", "other",
            dynObj, dynStr, dynNum, dynBool,
            null, undefined, 0, 1, false, true, {}, sneaky, []
        ];

        let acc = 0;
        for (let r = 0; r < 120; r++) {
            if ((r % 20) === 0) {
                let trash = [];
                for (let g = 0; g < 80; g++) trash.push("s_" + r + "_" + g);
            }
            for (let i = 0; i < inputs.length; i++) {
                acc = (acc + eqLoopless(inputs[i])) | 0;
            }
            acc = (acc + eqLooping(inputs)) | 0;
        }
        acc;
    "#;

    run_parity_both_backends("const_str_strict_eq", src, Some(1500));
}

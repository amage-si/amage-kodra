//! v1.0 W2-B Comprehensive Verification Suite:
//! 1. Inline x86-64 `DataView.{get,set}{Uint16,Uint32,Int32,Float64}` (LE/BE/default/OOB/detached/immutable/NaN/u32-hi)
//! 2. `CALL_IC_FLAG_GENERIC_NATIVE` negative caching + ALL 33+ O(1) native OIDs + inline `Number.is*`
//! 3. `CALL_IC_FLAG_BOUND_FN` IC (`fn.bind(thisObj)` + negative-cached bound_args)
//! 4. Direct fast self-recursion (`evalAst`/`buildAst`/`cloneInvert` + upvalues + methods + monkey-patch + stack overflow + interrupt)
//! 5. HOT inline upvalue dispatch + closed-upvalue `MicroInline` planning
//! 6. `miss_lbl` 2-way `PropStubCache` IC on 6-way polymorphic method dispatch
//! 7. Native generator `loop_iter_next` (single + `yield*` chain + throw + monkey-patched `.next`)
//!    + `loop_get_prop_fill_ic` with `has_own_accessor == true`
//! 8. `emit_construct` nursery bump-pointer allocation + zero-alloc `re.exec` truthy/null spans

#![cfg(all(target_arch = "x86_64", unix))]

use kodra_apex::micro_inline::plan_caller_inlines_v10;
use kodra_apex::ApexBackend;
use kodra_vm::heap::ObjKind;
use kodra_vm::{SandboxConfig, TerminationReason, Vm};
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

// ============================================================================
// 1. Inline x86-64 `DataView.{get,set}{Uint16,Uint32,Int32,Float64}`
// ============================================================================

#[test]
fn v10_w2b_dataview_inline_parity_and_edge_cases() {
    let code = r#"
        function exerciseDataView() {
            const buf = new ArrayBuffer(128);
            const dv = new DataView(buf);
            const u8 = new Uint8Array(buf);
            const out = [];

            // Warm loop exercising all 8 inline x86-64 DataView methods (LE, BE, omitted BE, undefined BE)
            let acc = 0;
            for (let i = 0; i < 400; i++) {
                // LE (explicit true)
                dv.setUint16(0, 0xABCD, true);
                dv.setUint32(4, 0xDEADBEEF, true); // > i32::MAX -> f64 boxing on getUint32!
                dv.setInt32(8, -123456789, true);
                dv.setFloat64(16, -3.141592653589793, true);
                // BE (explicit false)
                dv.setUint16(24, 0x1234, false);
                dv.setUint32(28, 0x7FFFFFFF, false);
                dv.setInt32(32, -2147483648, false);
                dv.setFloat64(40, 42.0, false); // exact integer float64
                // BE (omitted endian arg -> argc=1/2)
                dv.setUint16(48, 0xBEEF);
                dv.setUint32(52, 0x80000000);
                dv.setInt32(56, 2147483647);
                dv.setFloat64(64, -0.0);
                // BE (undefined endian arg)
                dv.setUint32(72, 0x01020304, undefined);
                // Float-valued integer sets + non-boolean truthy/falsy endian fallback
                dv.setUint16(76, 65539.7, 1); // wraps to 3, LE
                dv.setUint32(80, 4294967298.9, 0); // wraps to 2, BE
                dv.setInt32(84, -7.8, "yes"); // trunc to -7, LE
                dv.setFloat64(88, 12345, true); // TAG_INT -> f64

                const a1 = dv.getUint16(0, true);
                const a2 = dv.getUint32(4, true);
                const a3 = dv.getInt32(8, true);
                const a4 = dv.getFloat64(16, true);
                const b1 = dv.getUint16(24, false);
                const b2 = dv.getUint32(28, false);
                const b3 = dv.getInt32(32, false);
                const b4 = dv.getFloat64(40, false);
                const c1 = dv.getUint16(48);
                const c2 = dv.getUint32(52);
                const c3 = dv.getInt32(56);
                const c4 = dv.getFloat64(64);
                const d1 = dv.getUint32(72, undefined);
                const e1 = dv.getUint16(76, 1);
                const e2 = dv.getUint32(80, 0);
                const e3 = dv.getInt32(84, "yes");
                const e4 = dv.getFloat64(88, true);

                if (i === 399) {
                    out.push(
                        a1, a2, a3, a4.toFixed(6),
                        b1, b2, b3, b4,
                        c1, c2, c3, Object.is(c4, -0),
                        d1, e1, e2, e3, e4,
                        u8[0], u8[1], u8[24], u8[25], u8[48], u8[49]
                    );
                }
                acc = (acc + a1 + b1 + c1 + (a3 & 0xFF)) | 0;
            }
            out.push(acc);

            // Non-canonical negative signaling NaN bytes (0xFFFFFFFF_FFFFFFFF) MUST canonicalize safely!
            dv.setUint32(96, 0xFFFFFFFF, true);
            dv.setUint32(100, 0xFFFFFFFF, true);
            const rawNan = dv.getFloat64(96, true);
            out.push(Number.isNaN(rawNan), typeof rawNan);

            // Write NaN via setFloat64 and read back
            dv.setFloat64(104, NaN, false);
            out.push(Number.isNaN(dv.getFloat64(104, false)));

            // Sub-slice DataView with non-zero byteOffset + byteLength
            const sub = new DataView(buf, 16, 12);
            sub.setUint32(0, 0x11223344, true);
            sub.setFloat64(4, 9.5, false);
            out.push(sub.getUint32(0, true), sub.getFloat64(4, false));

            // OOB RangeErrors (negative, exact boundary overflow, past end)
            for (const fn of [
                () => sub.getUint16(-1, true),
                () => sub.getUint16(11, true),
                () => sub.getUint32(9, true),
                () => sub.getInt32(9, false),
                () => sub.getFloat64(5, true),
                () => sub.setUint16(11, 1, true),
                () => sub.setUint32(9, 1, true),
                () => sub.setInt32(-1, 1, true),
                () => sub.setFloat64(5, 1.0, false),
            ]) {
                try {
                    fn();
                    out.push("NO_ERR");
                } catch (e) {
                    out.push(e.name);
                }
            }

            // Detached ArrayBuffer TypeError
            const detBuf = new ArrayBuffer(16);
            const detDv = new DataView(detBuf);
            detDv.setUint32(0, 99, true);
            out.push(detDv.getUint32(0, true));
            detBuf.transfer();
            for (const fn of [
                () => detDv.getUint16(0, true),
                () => detDv.getUint32(0, true),
                () => detDv.getInt32(0, true),
                () => detDv.getFloat64(0, true),
                () => detDv.setUint16(0, 1, true),
                () => detDv.setUint32(0, 1, true),
                () => detDv.setInt32(0, 1, true),
                () => detDv.setFloat64(0, 1.0, true),
            ]) {
                try {
                    fn();
                    out.push("NO_ERR");
                } catch (e) {
                    out.push(e.name);
                }
            }

            // ES2026 Immutable ArrayBuffer: reads MUST succeed, writes MUST throw TypeError!
            const mutBuf = new ArrayBuffer(16);
            const mutDv = new DataView(mutBuf);
            mutDv.setUint32(0, 0xCAFEBABE, true);
            mutDv.setFloat64(8, 2.5, true);
            const immBuf = mutBuf.transferToImmutable();
            const immDv = new DataView(immBuf);
            for (let k = 0; k < 100; k++) {
                if (immDv.getUint32(0, true) !== 0xCAFEBABE) throw new Error("bad imm read");
            }
            out.push(immDv.getUint32(0, true), immDv.getFloat64(8, true));
            for (const fn of [
                () => immDv.setUint16(0, 1, true),
                () => immDv.setUint32(0, 1, true),
                () => immDv.setInt32(0, 1, true),
                () => immDv.setFloat64(8, 1.0, true),
            ]) {
                try {
                    fn();
                    out.push("NO_ERR");
                } catch (e) {
                    out.push(e.name);
                }
            }

            // Value coercion fallback ({ valueOf })
            dv.setUint32(0, { valueOf() { return 0x55667788; } }, true);
            out.push(dv.getUint32(0, true));

            return out.join("|");
        }
        exerciseDataView();
    "#;
    assert_parity(code, "dataview_inline_parity");
}

#[test]
fn v10_w2b_dataview_inline_microbench() {
    let code = r#"
        function runDvHot(rounds) {
            const buf = new ArrayBuffer(8192);
            const dv = new DataView(buf);
            let acc = 0;
            for (let r = 0; r < rounds; r++) {
                for (let p = 0; p < 512; p++) {
                    const off = p * 16;
                    dv.setUint32(off, (r * 1000 + p) >>> 0, true);
                    dv.setUint16(off + 4, (p * 3) & 0xFFFF, true);
                    dv.setFloat64(off + 8, p * 0.25 + 1.0, true);
                    acc = (acc + dv.getUint32(off, true) + dv.getUint16(off + 4, true)) | 0;
                }
            }
            return acc;
        }
        runDvHot(2);
    "#;
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    let expected = eval_str(&mut vm_i, code);
    let got_warm = eval_str(&mut vm_a, code);
    assert_eq!(got_warm, expected);

    let t0 = Instant::now();
    let got_bench = eval_str(&mut vm_a, "runDvHot(40)");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let expected_bench = eval_str(&mut vm_i, "runDvHot(40)");
    assert_eq!(got_bench, expected_bench);
    assert!(
        elapsed_ms < 500.0,
        "Inline x86-64 DataView 40 rounds should be fast, took {elapsed_ms:.2} ms"
    );
}

// ============================================================================
// 2. `CALL_IC_FLAG_GENERIC_NATIVE` Negative Caching + ALL 33+ Native OIDs + Inline `Number.is*`
// ============================================================================

#[test]
fn v10_w2b_generic_native_negative_cache_parity_and_speed() {
    let code = r#"
        function hotGenericNatives(obj, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                if (Object.isFrozen(obj)) acc++;
                acc += Math.sin(0);
            }
            return acc;
        }
        const frozen = Object.freeze({ x: 1 });
        hotGenericNatives(frozen, 50);
        hotGenericNatives(frozen, 30000);
    "#;
    let out = assert_parity(code, "generic_native_negative_cache");
    assert_eq!(out, "30000");
}

#[test]
fn v10_w2b_all_33_native_oids_and_inline_number_preds_parity() {
    let code = r#"
        function testAllNatives() {
            const out = [];

            // 1. Inline x86-64 Number.{isInteger,isSafeInteger,isNaN,isFinite} + detached fn calls
            const samples = [
                0, -0, 42, -42, 2147483647, -2147483648,
                2147483648, -2147483649, 9007199254740991, -9007199254740991,
                9007199254740992, -9007199254740992, 1.5, -0.25,
                NaN, Infinity, -Infinity, "42", null, undefined, true, {}
            ];
            const isIntFn = Number.isInteger;
            const isSafeFn = Number.isSafeInteger;
            const isNaNFn = Number.isNaN;
            const isFinFn = Number.isFinite;
            let numBits = 0;
            for (let pass = 0; pass < 30; pass++) {
                let b = 0;
                for (let i = 0; i < samples.length; i++) {
                    const v = samples[i];
                    const m1 = Number.isInteger(v);
                    const m2 = Number.isSafeInteger(v);
                    const m3 = Number.isNaN(v);
                    const m4 = Number.isFinite(v);
                    if (m1 !== isIntFn(v) || m2 !== isSafeFn(v) || m3 !== isNaNFn(v) || m4 !== isFinFn(v)) {
                        throw new Error("Number pred method vs fn mismatch at " + i);
                    }
                    b = ((b * 31) + (m1 ? 1 : 0) + (m2 ? 2 : 0) + (m3 ? 4 : 0) + (m4 ? 8 : 0)) | 0;
                }
                numBits = b;
            }
            out.push(numBits);

            // 2. Function.prototype.call (0..4 args + Object.prototype.hasOwnProperty.call)
            function add3(a, b, c) { return this.base + a + b + c; }
            const ctx = { base: 100 };
            const hop = Object.prototype.hasOwnProperty;
            let fnCallSum = 0;
            for (let i = 0; i < 200; i++) {
                fnCallSum += add3.call(ctx, 1, 2, i & 7);
                if (hop.call(ctx, "base") && !hop.call(ctx, "missing")) fnCallSum++;
            }
            out.push(fnCallSum);

            // 3. Array.prototype.{at,some,join,slice,includes,indexOf}
            const arr = [10, 20, 30, 40, 50];
            const gt35 = (x) => x > 35;
            const gt99 = (x) => x > 99;
            let arrAcc = 0;
            for (let i = 0; i < 200; i++) {
                arrAcc += arr.at(-1) + arr.at(1);
                arrAcc += arr.some(gt35) ? 1 : 0;
                arrAcc += arr.some(gt99) ? 10 : 0;
                arrAcc += arr.includes(30) ? 1 : 0;
                arrAcc += arr.indexOf(40);
                arrAcc += arr.slice(1, 3).length;
                if (i === 199) out.push(arr.join("-"), arr.slice(2).join(","));
            }
            out.push(arrAcc);

            // 4. String.prototype.{includes,replace,replaceAll,match,split,search,repeat,substring,substr,trim,toLowerCase,endsWith}
            let strAcc = 0;
            const rxDigits = /\d+/;
            for (let i = 0; i < 150; i++) {
                const s = "  Hello-World-123-World  ";
                const t = s.trim();
                const l = t.toLowerCase();
                if (l.includes("world") && l.endsWith("world")) strAcc++;
                strAcc += l.search(rxDigits);
                strAcc += l.match(rxDigits)[0].length;
                strAcc += l.split("-").length;
                strAcc += "ab".repeat(3).length;
                strAcc += l.substring(0, 5).length;
                strAcc += l.substr(6, 5).length;
                if (i === 149) {
                    out.push(
                        l.replace("world", "kodra"),
                        l.replaceAll("world", "kodra"),
                        "x".repeat(4)
                    );
                }
            }
            out.push(strAcc);

            // 5. Object.{values,assign,create,hasOwn,getPrototypeOf} + hasOwnProperty
            let objAcc = 0;
            const proto = { p: 7 };
            for (let i = 0; i < 150; i++) {
                const o = Object.create(proto);
                Object.assign(o, { a: 1, b: 2 });
                const vals = Object.values(o);
                objAcc += vals[0] + vals[1];
                if (Object.hasOwn(o, "a") && !Object.hasOwn(o, "p")) objAcc++;
                if (o.hasOwnProperty("b") && !o.hasOwnProperty("p")) objAcc++;
                if (Object.getPrototypeOf(o) === proto) objAcc++;
            }
            out.push(objAcc);

            // 6. Date.UTC + Date.prototype.getUTC*
            let dateAcc = 0;
            for (let i = 0; i < 150; i++) {
                const ts = Date.UTC(2026, 11, 21, 6, 30, 45, 123);
                const d = new Date(ts);
                dateAcc += d.getUTCFullYear() + d.getUTCMonth() + d.getUTCDate()
                    + d.getUTCHours() + d.getUTCMinutes() + d.getUTCSeconds() + d.getUTCMilliseconds();
            }
            out.push(dateAcc);

            // 7. Math.{floor,ceil,trunc,round,abs,sqrt,imul} (method & detached)
            const mf = Math.floor, mc = Math.ceil, mt = Math.trunc, mr = Math.round, ma = Math.abs, ms = Math.sqrt, mi = Math.imul;
            let mathAcc = 0;
            for (let i = 0; i < 150; i++) {
                const x = (i & 1) ? -3.7 : 3.7;
                mathAcc += Math.floor(x) + mf(x) + Math.ceil(x) + mc(x)
                    + Math.trunc(x) + mt(x) + Math.round(x) + mr(x)
                    + Math.abs(x) + ma(x) + Math.sqrt(16) + ms(9)
                    + Math.imul(i + 1, 7) + mi(i + 1, 3);
            }
            out.push(mathAcc.toFixed(2));

            return out.join("|");
        }
        testAllNatives();
    "#;
    assert_parity(code, "all_33_native_oids_and_number_preds");
}

// ============================================================================
// 3. `CALL_IC_FLAG_BOUND_FN` IC (`fn.bind(thisObj)` + negative-cached `bound_args`)
// ============================================================================

#[test]
fn v10_w2b_bound_fn_ic_parity_and_no_thrash() {
    let code = r#"
        function testBoundFns() {
            const obj = { factor: 3, offset: 5 };
            let captured = 10;
            function compute(x, y) {
                return this.factor * x + y + this.offset;
            }
            function computeWithUv(x) {
                return this.factor * x + captured;
            }
            const boundNoArgs = compute.bind(obj);
            const boundUv = computeWithUv.bind(obj);
            const boundWithPreArg = compute.bind(obj, 7);
            const boundStrictNull = (function(x) { "use strict"; return this === null ? x + 1 : -1; }).bind(null);

            let total = 0;
            for (let i = 0; i < 2000; i++) {
                total += boundNoArgs(i & 15, i & 7);
                total += boundUv(i & 7);
                total += boundWithPreArg(i & 3);
                total += boundStrictNull(i & 3);
            }
            captured = 25;
            total += boundUv(4);
            return total;
        }
        testBoundFns();
    "#;
    assert_parity(code, "bound_fn_ic_parity");
}

// ============================================================================
// 4. Direct Fast Self-Recursion (`evalAst`/`buildAst`/`cloneInvert` + Overflow + Interrupt)
// ============================================================================

#[test]
fn v10_w2b_direct_self_recursion_parity_monkeypatch_overflow_and_interrupt() {
    // 1. Exact `14_tree_ast_eval` pattern + recursive closure with upvalue + recursive class method + monkey-patch
    let code = r#"
        function buildAst(depth, seed) {
            if (depth === 0) {
                return { kind: 0, value: ((seed * 31 + 7) % 97) - 48 };
            }
            const op = (depth + seed) % 3;
            return {
                kind: 1,
                op,
                left: buildAst(depth - 1, seed * 2 + 1),
                right: buildAst(depth - 1, seed * 2 + 2),
            };
        }
        function evalAst(node) {
            if (node.kind === 0) return node.value;
            const l = evalAst(node.left);
            const r = evalAst(node.right);
            if (node.op === 0) return (l + r) | 0;
            if (node.op === 1) return (l - r) | 0;
            return Math.imul(l, r);
        }
        function cloneInvert(node) {
            if (node.kind === 0) return { kind: 0, value: -node.value };
            return {
                kind: 1,
                op: node.op === 0 ? 1 : (node.op === 1 ? 0 : 2),
                left: cloneInvert(node.right),
                right: cloneInvert(node.left),
            };
        }
        function makeUpvalueRec(mult) {
            function rec(n) {
                if (n <= 0) return 1;
                return (rec(n - 1) + mult) | 0;
            }
            return rec;
        }
        class Walker {
            constructor(scale) { this.scale = scale; }
            sumDown(n) {
                if (n <= 0) return 0;
                return n * this.scale + this.sumDown(n - 1);
            }
        }

        let acc = 0;
        for (let r = 0; r < 6; r++) {
            const t = buildAst(9, r + 3);
            const inv = cloneInvert(t);
            acc = (acc + evalAst(t) + evalAst(inv)) | 0;
        }
        const uvRec = makeUpvalueRec(7);
        const w = new Walker(3);
        const uvRes = uvRec(20);
        const clsRes = w.sumDown(20);

        // Monkey-patch soundness: rebinding `evalAst` MUST stop self-recursion and call the new function!
        const origEval = evalAst;
        const smallTree = buildAst(3, 1);
        const beforePatch = origEval(smallTree);
        evalAst = (n) => 1000;
        const afterPatch = origEval(smallTree); // root is kind 1, calls new `evalAst` for children!

        [acc, uvRes, clsRes, beforePatch, afterPatch].join("|");
    "#;
    assert_parity(code, "direct_self_recursion_parity");

    // 1b. Stack overflow RangeError inside direct self-recursion MUST be catchable!
    // (Use `effective_max_call_depth = 200` for interp parity on 2 MiB test threads, matching `apex_proof1`,
    // AND ALSO run Apex at default depth 4096 after warmup so JIT `max_direct_depth` guard is exercised!)
    let ovf_code = r#"
        function infiniteRec(n, lim) {
            if (n >= lim) return n;
            return infiniteRec(n + 1, lim) + 1;
        }
        // Warm up so `infiniteRec` compiles with fast direct self-recursion!
        let warm = 0;
        for (let i = 0; i < 40; i++) warm += infiniteRec(0, 5);
        let ovfName = "NONE";
        try {
            infiniteRec(0, 100000);
        } catch (e) {
            ovfName = e.name;
        }
        warm + "|" + ovfName;
    "#;
    {
        let mut vm_i = make_vm_interp();
        let mut vm_a = make_vm_apex();
        vm_i.effective_max_call_depth = 200;
        vm_a.effective_max_call_depth = 200;
        let r_i = eval_str(&mut vm_i, ovf_code);
        let r_a = eval_str(&mut vm_a, ovf_code);
        assert_eq!(r_a, r_i);
        assert!(r_a.ends_with("|RangeError"), "expected RangeError, got {r_a}");

        // Also prove Apex's `max_direct_depth` stack budget prevents OS stack overflow at default depth 4096!
        let mut vm_a_default = make_vm_apex();
        let r_def = eval_str(&mut vm_a_default, ovf_code);
        assert!(
            r_def.ends_with("|RangeError"),
            "Apex default depth must catch RangeError without OS stack overflow, got {r_def}"
        );
    }

    // 2. Sandbox interrupt / fuel safety inside deep general self-recursion!
    let mut vm_sb = Vm::new();
    vm_sb.set_jit_backend(Box::new(ApexBackend::new()));
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_fuel = Some(50_000);
    vm_sb.configure_sandbox(cfg);
    let err = vm_sb
        .eval(
            r#"
            function spinTree(n, box) {
                if (n <= 0) return box.v;
                return spinTree(n - 1, box) + spinTree(n - 1, box);
            }
            spinTree(30, { v: 1 });
        "#,
        )
        .expect_err("sandbox fuel limit MUST terminate deep self-recursion");
    assert!(
        matches!(err.termination, Some(TerminationReason::FuelExhausted { .. })),
        "expected FuelExhausted, got: {:?}",
        err.termination
    );
}

// ============================================================================
// 5. HOT Upvalue Dispatch + Closed-Upvalue ESM `MicroInline`
// ============================================================================

#[test]
fn v10_w2b_hot_upvalue_dispatch_and_closed_uv_plan() {
    let code = r#"
        function makeTaxPipeline(rate, discountThreshold, discountRate, fee) {
            const applyDiscount = (amt) => (amt >= discountThreshold ? amt * (1 - discountRate) : amt);
            const applyTax = (amt) => amt * (1 + rate);
            const addFee = (amt) => amt + fee;
            return function calcPipeline(item) {
                const base = item.qty * item.unit;
                return addFee(applyTax(applyDiscount(base)));
            };
        }
        function makeCounterAdder(seed) {
            let running = seed;
            let calls = 0;
            return (delta) => {
                calls++;
                running = (running + delta + (calls & 7)) | 0;
                return running;
            };
        }
        function runClosures() {
            const calc = makeTaxPipeline(0.08, 150, 0.1, 2.5);
            const step = makeCounterAdder(42);
            let total = 0;
            for (let i = 0; i < 600; i++) {
                total += calc({ qty: (i % 7) + 1, unit: 12.5 + (i % 80) });
            }
            let c = 0;
            for (let i = 0; i < 600; i++) {
                c = step(i & 15);
            }
            return Math.round(total) + "|" + c;
        }
        runClosures();
    "#;
    assert_parity(code, "hot_upvalue_dispatch");

    // Also verify `plan_caller_inlines_v10` discovers `closed_uv_ids` on `calcPipeline`!
    let mut vm = make_vm_interp();
    vm.eval(
        r#"
        function makeTaxPipeline(rate, discountThreshold, discountRate, fee) {
            const applyDiscount = (amt) => (amt >= discountThreshold ? amt * (1 - discountRate) : amt);
            const applyTax = (amt) => amt * (1 + rate);
            const addFee = (amt) => amt + fee;
            return function calcPipeline(item) {
                const base = item.qty * item.unit;
                return addFee(applyTax(applyDiscount(base)));
            };
        }
        var calc = makeTaxPipeline(0.08, 150, 0.1, 2.5);
        calc({ qty: 3, unit: 60 });
    "#,
    )
    .unwrap();
    let atom = vm.interner.intern("calc");
    let oid = vm.get_global(atom).unwrap().as_obj_id().unwrap();
    let obj = vm.heap.objects[oid as usize];
    assert_eq!(obj.kind, ObjKind::Closure);
    let cidx = vm.heap.closures[obj.extra as usize].chunk_idx as usize;
    let plan = plan_caller_inlines_v10(&vm, cidx, vm.program.chunks[cidx].max_regs as usize);
    let n_closed: usize = plan
        .sites
        .iter()
        .flat_map(|s| s.branches.iter())
        .filter(|b| !b.closed_uv_ids.is_empty())
        .count();
    assert!(
        n_closed >= 3,
        "expected >= 3 closed-upvalue inlined branches in calcPipeline, got {n_closed}"
    );
}

// ============================================================================
// 6. `miss_lbl` 2-Way `PropStubCache` IC on 6-Way Polymorphic Dispatch
// ============================================================================

#[test]
fn v10_w2b_miss_lbl_prop_stub_ic_six_way_polymorphic() {
    let code = r#"
        class A { constructor(v) { this.v = v; } tag() { return this.v + 1; } }
        class B { constructor(v) { this.a = 1; this.v = v; } tag() { return this.v + 2; } }
        class C { constructor(v) { this.a = 1; this.b = 2; this.v = v; } tag() { return this.v + 3; } }
        class D { constructor(v) { this.a = 1; this.b = 2; this.c = 3; this.v = v; } tag() { return this.v + 4; } }
        class E { constructor(v) { this.a = 1; this.b = 2; this.c = 3; this.d = 4; this.v = v; } tag() { return this.v + 5; } }
        class F {
            constructor(v) {
                this.p0 = 0; this.p1 = 1; this.p2 = 2; this.p3 = 3;
                this.p4 = 4; this.p5 = 5; this.p6 = 6; this.v = v;
            }
            tag() { return this.v + 6; }
        }
        function evalPoly(list) {
            let sum = 0;
            for (let r = 0; r < 60; r++) {
                for (let i = 0; i < list.length; i++) {
                    sum += list[i].tag();
                }
            }
            return sum;
        }
        // Warm first 3 shapes so micro_inline specializes ways 0..2, then pass all 6 shapes
        // so shapes D/E/F exercise `miss_lbl`'s 2-way `PropStubCache` IC probe!
        const warm = [new A(1), new B(2), new C(3)];
        const full = [new A(1), new B(2), new C(3), new D(4), new E(5), new F(6)];
        evalPoly(warm) + "|" + evalPoly(full);
    "#;
    assert_parity(code, "miss_lbl_prop_stub_ic_6way");
}

// ============================================================================
// 7. Native Generator `loop_iter_next` + `loop_get_prop_fill_ic` with `has_own_accessor`
// ============================================================================

#[test]
fn v10_w2b_native_gen_iter_next_and_own_accessor_prop_ic() {
    let code = r#"
        function* rangeGen(start, end) {
            for (let i = start; i < end; i++) {
                yield i * 2 + 1;
            }
        }
        function* nestedGen(n) {
            yield* rangeGen(0, n);
            yield* rangeGen(100, 100 + n);
        }
        function* throwingGen() {
            yield 10;
            yield 20;
            throw new RangeError("gen_boom");
        }
        function consumeGen(g) {
            let s = 0;
            for (const x of g) {
                s += x;
            }
            return s;
        }

        // Warm & exercise native generator stepping (single + yield* chain)
        let genAcc = 0;
        for (let r = 0; r < 25; r++) {
            genAcc += consumeGen(rangeGen(0, 40));
            genAcc += consumeGen(nestedGen(20));
        }

        // Exception mid-iteration in native generator
        let caught = "NONE";
        try {
            consumeGen(throwingGen());
        } catch (e) {
            caught = e.name + ":" + e.message;
        }

        // Monkey-patched `.next` MUST bail out of native generator fast path and honor custom `.next`!
        const patched = rangeGen(0, 5);
        let customCalls = 0;
        patched.next = function() {
            customCalls++;
            return customCalls <= 3 ? { value: customCalls * 100, done: false } : { value: undefined, done: true };
        };
        const patchedSum = consumeGen(patched);

        // `loop_get_prop_fill_ic` with `has_own_accessor == true`:
        // own data slot, prototype slot, missing property, AND the own accessor itself!
        const protoObj = { inherited: 77 };
        function makeAccObj(x, y) {
            const o = Object.create(protoObj);
            o.x = x;
            o.y = y;
            Object.defineProperty(o, "sum", {
                get() { return this.x + this.y; },
                configurable: true,
                enumerable: true,
            });
            return o;
        }
        function readMixed(arr) {
            let total = 0;
            for (let i = 0; i < arr.length; i++) {
                const o = arr[i];
                total += o.x + o.y + o.sum + o.inherited + (o.absent === undefined ? 1 : 0);
            }
            return total;
        }
        const accObjs = [];
        for (let i = 0; i < 300; i++) {
            accObjs.push(makeAccObj(i, i + 1));
        }
        const accRes = readMixed(accObjs);

        // Adding an own accessor on `absent` for ONE object transitions its shape (bloom update) -> must observe getter!
        Object.defineProperty(accObjs[0], "absent", { get() { return 999; } });
        const afterDefine = accObjs[0].absent + "|" + readMixed([accObjs[0], accObjs[1]]);

        [genAcc, caught, patchedSum, accRes, afterDefine].join("|");
    "#;
    assert_parity(code, "native_gen_iter_next_and_own_accessor_prop_ic");
}

// ============================================================================
// 8. `emit_construct` Nursery Allocation + Zero-Alloc `re.exec` Truthy/Null Spans
// ============================================================================

#[test]
fn v10_w2b_construct_nursery_and_regexp_exec_spans_bool() {
    let code = r#"
        class Point {
            constructor(x, y) {
                this.x = x;
                this.y = y;
            }
        }
        function allocPoints(n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const p = new Point(i & 255, (i * 3) & 255);
                acc = (acc + p.x + p.y) | 0;
            }
            return acc;
        }

        const RE_LINE = /^(\d{4})-(\d{2})-(\d{2}) (GET|POST) \/api\/(\w+)$/;
        const RE_GLOBAL = /foo(\d+)/g;
        function countExecMatches(lines) {
            let c1 = 0;
            let c2 = 0;
            for (let r = 0; r < 20; r++) {
                for (let i = 0; i < lines.length; i++) {
                    if (RE_LINE.exec(lines[i])) c1++;
                    if (RE_LINE.exec(lines[i]) !== null) c2++;
                }
            }
            // Global sticky lastIndex tracking MUST remain 100% exact on zero-alloc spans!
            RE_GLOBAL.lastIndex = 0;
            let gCount = 0;
            const hay = "foo1 bar foo22 baz foo333";
            while (RE_GLOBAL.exec(hay) !== null) {
                gCount++;
            }
            return c1 + "|" + c2 + "|" + gCount + "|" + RE_GLOBAL.lastIndex;
        }

        const lines = [
            "2026-12-21 GET /api/users",
            "not a valid line",
            "2026-12-21 POST /api/orders",
            "2026-12-21 PUT /api/ignored",
            "2026-12-21 GET /api/items",
        ];
        allocPoints(20000) + "|" + countExecMatches(lines);
    "#;
    assert_parity(code, "construct_nursery_and_regexp_exec_spans_bool");
}

/// Natives are recognized by object ID, so a native that a script removed has to keep its ID:
/// whoever inherited the one of `Math.floor` would run as `Math.floor`.
#[test]
fn a_user_function_never_runs_as_a_removed_native() {
    let mut vm = make_vm_apex();
    eval_str(
        &mut vm,
        r#"
        function call(f, x) { return f(x); }
        for (let i = 0; i < 20000; i++) call(function (x) { return x }, i);
        const names = Object.getOwnPropertyNames;
        for (const holder of [Math, Number, Object, Reflect, Date, Array.prototype, String.prototype,
                              Date.prototype, Function.prototype]) {
            for (const name of names(holder)) if (name !== "constructor") delete holder[name];
        }
        globalThis.fns = [];
        typeof Math.floor
        "#,
    );
    for _ in 0..3 {
        vm.collect_garbage();
    }
    for i in 0..4000 {
        let got = eval_str(&mut vm, &format!("call(fns[{i}] = function (x) {{ return 'mine' + x }}, 2.5)"));
        assert_eq!(got, "mine2.5", "function {i}");
    }
}

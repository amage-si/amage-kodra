//! Phase-2 Generic Tier-2 (`kodra-apex`) Optimization Verification Suite.
//! Covers Wave 1 (TC39 writable/accessor soundness, Map/Set.size, RegExp.lastIndex,
//! overflow shape transitions, StrElem array-index routing, 4-way SymElem),
//! Wave 2 (per-reg captured_locals, Early-Exit partial inlining, ESM & own-prop inlining,
//! SROA across inlined calls + sync-back, multi-site VirtualMatch + named/>16 captures,
//! derived class constructors, WeakMap.delete, ArrayBuffer.isView), and
//! Wave 3 (inline charCodeAt/isArray/at/empty-HOFs/fn.call, 1-insn interned string ===,
//! dense int switch, interned string hash switch, fused /re/.test, fused [...str].length).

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
fn p2_w1_non_writable_and_accessors_soundness() {
    let code = r#"
        function runSloppyAndStrict() {
            const out = [];
            // Build 6 distinct shapes (forces 4-way IC overflow -> set_stub_cache probe!)
            const shapes = [];
            for (let s = 0; s < 6; s++) {
                const o = {};
                for (let k = 0; k < s; k++) o["p" + k] = k;
                Object.defineProperty(o, "ro", { value: 10 + s, writable: false, configurable: true, enumerable: true });
                o.rw = 100 + s;
                shapes.push(o);
            }

            function writeSloppy(arr) {
                let sum = 0;
                for (let i = 0; i < 600; i++) {
                    const o = arr[i % arr.length];
                    o.ro = 999; // MUST NOT overwrite non-writable!
                    o.rw = o.rw + 1;
                    sum += o.ro + o.rw;
                }
                return sum;
            }

            function writeStrict(arr) {
                "use strict";
                let throws = 0;
                for (let i = 0; i < 300; i++) {
                    const o = arr[i % arr.length];
                    try {
                        o.ro = 777;
                    } catch (e) {
                        if (e instanceof TypeError) throws++;
                    }
                }
                return throws;
            }

            function writeElemSloppy(arr, key) {
                let sum = 0;
                for (let i = 0; i < 400; i++) {
                    const o = arr[i % arr.length];
                    o[key] = 555;
                    sum += o[key];
                }
                return sum;
            }

            out.push(writeSloppy(shapes));
            out.push(shapes.map(o => o.ro).join(","));
            out.push(writeStrict(shapes));
            out.push(writeElemSloppy(shapes, "ro"));

            // Per-atom accessor alongside sibling data slot (tests BB-CSE + GetProp/SetProp)
            let getHits = 0, setHits = 0;
            const accObj = { fast: 7, _v: 1 };
            Object.defineProperty(accObj, "hook", {
                get() { getHits++; return this._v + this.fast; },
                set(v) { setHits++; this._v = v; },
                enumerable: true,
                configurable: true,
            });
            function hotAccessor(o) {
                let total = 0;
                for (let i = 0; i < 400; i++) {
                    o.hook = i;
                    total += o.fast + o.hook + o.fast;
                }
                return total;
            }
            out.push(hotAccessor(accObj));
            out.push(getHits + ":" + setHits);
            return out.join("|");
        }
        runSloppyAndStrict();
    "#;
    assert_parity(code, "w1_non_writable_and_accessors");
}

#[test]
fn p2_w1_map_set_size_regexp_lastindex_overflow_and_sym_elem() {
    let code = r#"
        function runAll() {
            const out = [];

            // 1. Map.size & Set.size fast paths + mid-run getter monkey-patch
            const m = new Map([["a", 1], ["b", 2], ["c", 3]]);
            const st = new Set([10, 20, 30, 40]);
            function sumSizes(m, s, n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc += m.size + s.size;
                }
                return acc;
            }
            out.push(sumSizes(m, st, 500));
            const origMapSize = Object.getOwnPropertyDescriptor(Map.prototype, "size");
            Object.defineProperty(Map.prototype, "size", {
                get() { return 99; },
                configurable: true,
            });
            out.push(sumSizes(m, st, 20));
            Object.defineProperty(Map.prototype, "size", origMapSize);

            // 2. RegExp.lastIndex int32 fast writes + negative/float/string fallback
            const re = /[a-z]+/g;
            function churnLastIndex(r) {
                let acc = 0;
                for (let i = 0; i < 500; i++) {
                    r.lastIndex = i & 31;
                    acc += r.lastIndex;
                }
                r.lastIndex = -5;
                acc += r.lastIndex;
                r.lastIndex = 12.5;
                acc += r.lastIndex;
                r.lastIndex = "7";
                return acc + ":" + typeof r.lastIndex + ":" + r.lastIndex;
            }
            out.push(churnLastIndex(re));

            // 3. Overflow shape transitions (> 6 properties, like Acorn Parser)
            function buildBigObjects() {
                let sum = 0;
                for (let i = 0; i < 400; i++) {
                    const o = { a: 1, b: 2, c: 3, d: 4, e: 5, f: 6 };
                    o.g = i;
                    o.h = i + 1;
                    o.k = i + 2;
                    o.m = i + 3;
                    o["dyn"] = i + 4;
                    o.g = o.g + 10;
                    sum += o.a + o.f + o.g + o.h + o.k + o.m + o.dyn;
                }
                return sum;
            }
            out.push(buildBigObjects());

            // 4. StrElem / SetStrElem with numeric string keys on Array + 4-way SymElem
            const s1 = Symbol.for("p2.k1");
            const s2 = Symbol.for("p2.k2");
            const s3 = Symbol("p2.k3");
            const s4 = Symbol.toStringTag;
            const proto = {};
            proto[s2] = 200;
            const objs = [
                Object.assign(Object.create(proto), { [s1]: 1, [s3]: 3, [s4]: "A" }),
                Object.assign(Object.create(proto), { x: 0, [s1]: 11, [s3]: 13, [s4]: "B" }),
                Object.assign(Object.create(proto), { x: 0, y: 0, [s1]: 21, [s3]: 23, [s4]: "C" }),
                Object.assign(Object.create(proto), { x: 0, y: 0, z: 0, [s1]: 31, [s3]: 33, [s4]: "D" }),
                Object.assign(Object.create(proto), { x: 0, y: 0, z: 0, w: 0, [s1]: 41, [s3]: 43, [s4]: "E" }),
            ];
            function elemAndSym(arr, objs) {
                let acc = 0;
                const keys = ["0", "1", "2", "15", "99"];
                for (let i = 0; i < 400; i++) {
                    const k = keys[i % keys.length];
                    arr[k] = (arr[k] | 0) + 1;
                    acc += arr[k];
                    const o = objs[i % objs.length];
                    acc += o[s1] + o[s2] + o[s3] + (o[s4].charCodeAt(0) | 0);
                }
                return acc + ":" + arr.length;
            }
            out.push(elemAndSym([1, 2, 3], objs));
            return out.join("|");
        }
        runAll();
    "#;
    assert_parity(code, "w1_map_set_size_regexp_lastindex_overflow_sym");
}

#[test]
fn p2_w2_captured_locals_inlining_early_exit_and_sroa_sync_back() {
    let code = r#"
        // 1. Function with a cold captured local + hot uncaptured loop/CSE/inlining
        function withCapturedAndHotLoop(n) {
            let captured = 10;
            const bump = () => { captured += 3; return captured; };
            const helper = (x) => (x * 3 + 1) | 0;
            let acc = 0;
            for (let i = 0; i < n; i++) {
                acc = (acc + helper(i & 31)) | 0;
            }
            const c1 = bump();
            const c2 = bump();
            return acc + ":" + c1 + ":" + c2 + ":" + captured;
        }

        // 2. Early-exit guard partial inlining (> 96-op callee with tiny fast-return prefix)
        function bigCalleeWithEarlyExit(x) {
            if (x >= 0) return x + 7;
            // Pad > 100 bytecode ops on cold path so whole function exceeds micro-inline cap
            let a = x, b = 1, c = 2, d = 3, e = 4;
            a = a + b; b = b + c; c = c + d; d = d + e; e = e + a;
            a = a * 2 - 1; b = b * 2 - 1; c = c * 2 - 1; d = d * 2 - 1; e = e * 2 - 1;
            a = a + b; b = b + c; c = c + d; d = d + e; e = e + a;
            a = a ^ 3; b = b ^ 5; c = c ^ 7; d = d ^ 11; e = e ^ 13;
            a = a + b; b = b + c; c = c + d; d = d + e; e = e + a;
            a = a - 1; b = b - 2; c = c - 3; d = d - 4; e = e - 5;
            a = a + b; b = b + c; c = c + d; d = d + e; e = e + a;
            a = a + 10; b = b + 20; c = c + 30; d = d + 40; e = e + 50;
            return (a + b + c + d + e) | 0;
        }
        function callEarlyExit() {
            let s = 0;
            for (let i = 0; i < 600; i++) {
                const v = (i % 50 === 0) ? -i : i;
                s = (s + bigCalleeWithEarlyExit(v)) | 0;
            }
            return s;
        }

        // 3. Own-property closure method + SROA passed to single-branch inlined callee
        //    including cold monkey-patch guard miss & sync-back!
        const validator = {
            check(res) {
                if (res.value < 0) {
                    res.ok = false;
                }
                return res.value + (res.ok ? 10 : 0);
            }
        };
        function runSroaCall(n, flipAt) {
            let sum = 0;
            for (let i = 0; i < n; i++) {
                if (i === flipAt) {
                    // Cold guard miss: mutates `res.value` and `res.ok` through materialized object!
                    validator.check = function(res) {
                        res.value = res.value + 100;
                        res.ok = !res.ok;
                        return res.value;
                    };
                }
                const box = { value: (i % 10) - 2, ok: true };
                const r = validator.check(box);
                sum += r + box.value + (box.ok ? 1 : 0);
            }
            return sum;
        }

        // 4. ESM-style GetUpvalue -> GetProp -> Call
        const modNs = { inc(v) { return (v + 5) | 0; } };
        function callModNs() {
            let s = 0;
            for (let i = 0; i < 500; i++) {
                s = (s + modNs.inc(i & 15)) | 0;
            }
            return s;
        }

        [
            withCapturedAndHotLoop(600),
            callEarlyExit(),
            runSroaCall(500, 450),
            callModNs(),
        ].join("|");
    "#;
    assert_parity(code, "w2_captured_early_exit_sroa_esm");
}

#[test]
fn p2_w2_virtual_match_multisite_derived_ctors_and_builtins() {
    let code = r#"
        // 1. Multi-site VirtualMatch in a loop + m.index + named groups + 20 captures
        const reNamed = /(?<word>[a-z]+)-(?<num>\d+)/;
        const reMany = /(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)(m)(n)(o)(p)(q)(r)(s)(t)/;
        function testVirtualMatches() {
            let acc = 0;
            const inputs = ["xx foo-42 yy", "bar-100", "no_match", "zz baz-7"];
            for (let i = 0; i < 500; i++) {
                const s = inputs[i & 3];
                const m1 = reNamed.exec(s);
                if (m1) {
                    acc += m1.index + m1[1].length + Number(m1[2]);
                }
                const m2 = reMany.exec("01abcdefghijklmnopqrst99");
                if (m2) {
                    acc += m2.index + m2[1].length + m2[18].length + m2[20].length;
                }
            }
            return acc;
        }

        // 2. Derived class constructors (single, multi-level, spread, new.target, edge cases)
        class Base {
            constructor(a, b) {
                this.a = a;
                this.b = b;
            }
        }
        class Mid extends Base {
            constructor(a, b, c) {
                super(a, b);
                this.c = c;
            }
        }
        class Leaf extends Mid {
            constructor(...args) {
                super(...args);
                this.nt = new.target.name;
            }
        }
        class RetObj extends Base {
            constructor(x) {
                super(x, x + 1);
                return { custom: x * 2 };
            }
        }
        class RetUndef extends Base {
            constructor(x) {
                super(x, 0);
                return undefined; // valid -> returns `this`!
            }
        }
        class BadRetPrimAfterSuper extends Base {
            constructor(x) {
                super(x, 0);
                return 42; // ES2023 derived ctor returning non-undefined primitive -> TypeError!
            }
        }
        class BadBeforeSuper extends Base {
            constructor() {
                const _ = this.a; // ReferenceError!
                super(1, 2);
            }
        }
        class BadDoubleSuper extends Base {
            constructor() {
                super(1, 2);
                super(3, 4); // ReferenceError!
            }
        }
        class BadNoSuperRetPrim extends Base {
            constructor() {
                return 123; // TypeError!
            }
        }

        function testDerivedCtors() {
            let sum = 0;
            for (let i = 0; i < 500; i++) {
                const x = new Leaf(i, i + 1, i + 2);
                sum += x.a + x.b + x.c + x.nt.length;
                const ro = new RetObj(i);
                sum += ro.custom;
                const ru = new RetUndef(i);
                sum += ru.a;
            }
            let errs = [];
            try { new BadBeforeSuper(); } catch (e) { errs.push(e.name); }
            try { new BadDoubleSuper(); } catch (e) { errs.push(e.name); }
            try { new BadNoSuperRetPrim(); } catch (e) { errs.push(e.name); }
            try { new BadRetPrimAfterSuper(7); } catch (e) { errs.push(e.name); }
            return sum + ":" + errs.join(",");
        }

        // 3. WeakMap.delete & ArrayBuffer.isView
        function testWeakMapAndIsView() {
            const wm = new WeakMap();
            const keys = [];
            for (let i = 0; i < 16; i++) keys.push({ id: i });
            const u8 = new Uint8Array(8);
            const dv = new DataView(u8.buffer);
            const ab = new ArrayBuffer(8);
            let acc = 0;
            for (let i = 0; i < 400; i++) {
                const k = keys[i & 15];
                wm.set(k, i);
                if (wm.delete(k)) acc++;
                if (wm.delete(k)) acc += 100;
                if (ArrayBuffer.isView(u8)) acc++;
                if (ArrayBuffer.isView(dv)) acc++;
                if (ArrayBuffer.isView(ab)) acc += 1000;
                if (ArrayBuffer.isView({})) acc += 1000;
                if (ArrayBuffer.isView(null)) acc += 1000;
            }
            return acc;
        }

        [testVirtualMatches(), testDerivedCtors(), testWeakMapAndIsView()].join("|");
    "#;
    assert_parity(code, "w2_vmatch_derived_ctors_weakmap_isview");
}

#[test]
fn p2_w3_inline_fast_prims_and_species_soundness() {
    let code = r#"
        // 1. charCodeAt (ASCII, surrogate pairs, OOB -> NaN, negative, float)
        function testCharCodeAt() {
            const ascii = "function parseExpr(a, b) { return a + b; }";
            const uni = "a\uD83D\uDE00b"; // "a😀b" (UTF-16 len 4)
            let acc = 0;
            let nans = 0;
            for (let i = 0; i < 500; i++) {
                acc += ascii.charCodeAt(i % ascii.length);
                const c = uni.charCodeAt(i % 6 - 1);
                if (Number.isNaN(c)) nans++;
                else acc += c;
            }
            acc += ascii.charCodeAt(1.9) + (Number.isNaN(ascii.charCodeAt(-1)) ? 1 : 0);
            return acc + ":" + nans;
        }

        // 2. Array.isArray (array, plain, prim, Proxy)
        function testIsArray() {
            const vals = [[], [1, 2], {}, "hi", 42, null, undefined, new Proxy([], {}), new Proxy({}, {})];
            let acc = 0;
            for (let i = 0; i < 500; i++) {
                const v = vals[i % vals.length];
                if (Array.isArray(v)) acc += (i % vals.length) + 1;
            }
            return acc;
        }

        // 3. Array.prototype.at (pos, neg, OOB, holes, i32::MIN)
        function testArrAt() {
            const dense = [10, 20, 30, 40, 50];
            const sparse = [1, , 3];
            let acc = 0;
            const idxs = [0, 2, -1, -5, 5, -6, -2147483648];
            for (let i = 0; i < 500; i++) {
                const v = dense.at(idxs[i % idxs.length]);
                acc += v === undefined ? 1 : v;
                const sv = sparse.at(i % 3);
                acc += sv === undefined ? 2 : sv;
            }
            return acc;
        }

        // 4. Empty-array some/every/forEach/map + non-callable TypeError + Symbol.species!
        function testEmptyHofs() {
            const empty = [];
            const nonEmpty = [1, 2, 3];
            let acc = 0;
            const cb = (x) => x > 2;
            const inc = (x) => x + 1;
            for (let i = 0; i < 500; i++) {
                const a = (i & 7) === 0 ? nonEmpty : empty;
                if (a.some(cb)) acc += 1;
                if (a.every(cb)) acc += 2;
                a.forEach((x) => { acc += x; });
                const m = a.map(inc);
                acc += m.length + (Array.isArray(m) ? 1 : 0);
            }
            // Non-callable MUST throw TypeError even on empty array!
            let tc = 0;
            for (const fnName of ["some", "every", "forEach", "map"]) {
                try { empty[fnName](123); } catch (e) { if (e instanceof TypeError) tc++; }
            }
            // Custom Symbol.species override AFTER warmup MUST be respected by `empty.map`!
            class SubArr extends Array {}
            const origDesc = Object.getOwnPropertyDescriptor(Array, Symbol.species);
            Object.defineProperty(Array, Symbol.species, {
                get() { return SubArr; },
                configurable: true,
            });
            const mappedAfterSpecies = (function hotMap(a) {
                let last;
                for (let i = 0; i < 20; i++) last = a.map(inc);
                return last;
            })(empty);
            const isSub = mappedAfterSpecies instanceof SubArr;
            Object.defineProperty(Array, Symbol.species, origDesc);
            return acc + ":" + tc + ":" + isSub;
        }

        // 5. fn.call(thisArg, ...args) — strict, sloppy, native, upvalue
        function testFnCall() {
            "use strict";
            let bonus = 5;
            const strictFn = (a, b) => a + b + bonus;
            function strictMethod(a, b) { return (this ? this.base : 0) + a * b; }
            const ctx = { base: 100 };
            let acc = 0;
            for (let i = 0; i < 500; i++) {
                acc += strictFn.call(null, i & 7, 3);
                acc += strictMethod.call(ctx, i & 3, 4);
                acc += Math.max.call(null, i & 15, 7);
            }
            return acc;
        }

        [testCharCodeAt(), testIsArray(), testArrAt(), testEmptyHofs(), testFnCall()].join("|");
    "#;
    assert_parity(code, "w3_inline_fast_prims_and_species");
}

#[test]
fn p2_w3_switches_interned_eq_fused_regexp_and_spread_len() {
    let code = r#"
        // 1. Dense integer switch (neg + pos, -0.0, 10.0, NaN, 10.5, "10", OOR, dup case)
        function intSwitch(x) {
            switch (x) {
                case -2: return 101;
                case -1: return 102;
                case 0: return 103;
                case 1: return 104;
                case 2: return 105;
                case 5: return 106;
                case 10: return 107;
                case 10: return 999; // duplicate case — MUST NEVER win!
                case 20: return 108;
                default: return -1;
            }
        }
        function runIntSwitch() {
            const vals = [-3, -2, -1, -0.0, 0, 1, 2, 3, 5, 10.0, 10.5, "10", NaN, 20, 21, null];
            let acc = 0;
            for (let i = 0; i < 600; i++) {
                acc += intSwitch(vals[i % vals.length]);
            }
            return acc;
        }

        // 2. Interned-string switch + 1-insn <=24B string === & >24B long strings
        function strSwitch(k) {
            switch (k) {
                case "function": return 1;
                case "return": return 2;
                case "const": return 3;
                case "let": return 4;
                case "class": return 5;
                case "switch": return 6;
                case "const": return 999; // duplicate case — first MUST win!
                default: return 0;
            }
        }
        function runStrSwitchAndEq() {
            const longA = "abcdefghijklmnopqrstuvwxyz012345"; // 32B (> 24B intern cap)
            const longB = "abcdefghijklmnopqrstuvwxyz" + "012345";
            const longC = "abcdefghijklmnopqrstuvwxyz012346";
            const src = "xx_return_yy";
            const sliced = src.slice(3, 9); // "return" sliced <= 24B -> interned!
            const keys = ["function", sliced, "const", "let", "class", "switch", "other", longA, 42, null];
            let acc = 0;
            for (let i = 0; i < 600; i++) {
                const k = keys[i % keys.length];
                acc += strSwitch(k);
                if (k === "const") acc += 10;
                if (k !== "let") acc += 1;
                if (longA === longB) acc += 2;
                if (longA === longC) acc += 1000;
            }
            return acc;
        }

        // 3. Fused /pattern/.test(str) + non-string ToString + monkey-patch RegExp.prototype.test
        function runFusedRegExp(inputs, n) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const v = inputs[i % inputs.length];
                if (/^[a-z_][a-z0-9_]*$/i.test(v)) acc += 1;
                if (/\d+/.test(v)) acc += 2;
            }
            return acc;
        }

        // 4. Fused [...str].length (ASCII, UTF-8 surrogate pairs/emojis, non-string, monkey-patch,
        //    plus reg reusing a prior `.length` int so `may_be_u48(src_reg) == true`!)
        function runFusedSpreadLen(inputs, n) {
            let acc = 0;
            let v = inputs.length + 1; // forces `may_be_u48` on `v` before string reuse!
            acc += v;
            for (let i = 0; i < n; i++) {
                v = inputs[i % inputs.length];
                acc += [...v].length;
            }
            return acc;
        }

        const out = [];
        out.push(runIntSwitch());
        out.push(runStrSwitchAndEq());

        const reInputs = ["hello_1", "123", "bad-key", 456, "foo"];
        out.push(runFusedRegExp(reInputs, 500));
        const origTest = RegExp.prototype.test;
        RegExp.prototype.test = function() { return true; };
        out.push(runFusedRegExp(reInputs, 20));
        RegExp.prototype.test = origTest;

        const spInputs = ["", "abcdef", "a\uD83D\uDE00b\uD83D\uDE80", [1, 2, 3, 4, 5]];
        out.push(runFusedSpreadLen(spInputs, 500));
        const origStrIter = String.prototype[Symbol.iterator];
        String.prototype[Symbol.iterator] = function* () { yield "x"; yield "y"; };
        out.push(runFusedSpreadLen(["abcdef", "z"], 20));
        String.prototype[Symbol.iterator] = origStrIter;

        out.join("|");
    "#;
    assert_parity(code, "w3_switches_interned_eq_fused_re_spread");
}

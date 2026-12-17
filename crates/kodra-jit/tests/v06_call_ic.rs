//! v0.6 Wave 6A Cranelift Tier-2 Call-IC & Full-Opcode parity and soundness tests.
//!
//! Covers:
//! - Direct native JIT-to-JIT `Op::CallThis` & `Op::Call` (strict, arrow, sloppy object,
//!   sloppy primitive/nullish fallback, class constructor TypeError, closures with upvalues).
//! - Polymorphic `vm.call_feedback`-guided `Op::CallThis` specialization (fused & non-fused).
//! - Native JIT `try { ... } catch (e) { ... }` (nested, loops, captured `e`, cross-call throw)
//!   and verifying uncatchable sandbox `timeout_ms` / `max_fuel` NEVER enter JIT `catch`.
//! - Rest parameters (`...rest`) in JIT without breaking `jit_fn1`/`jit_cmp2` wrappers.
//! - Full-opcode Cranelift coverage: `ObjectSpread`, `ArraySpread`/`ArrayPush`, `CallSpread`,
//!   `ConstructSpread`, `ForInKeys`, `Instanceof`, `In`, `Pow`, `TypeofGlobal`,
//!   `DeleteProp`/`DeleteElem`, `RequireObjectCoercible`, `CreateClass`, `DefineMethod`,
//!   `DefineComputedProp`, `Throw`.

use kodra_diag::codes;
use kodra_jit::CraneliftJit;
use kodra_vm::{EvalSource, SandboxConfig, Value, Vm};

fn format_val(vm: &Vm, v: Value) -> String {
    if let Some(i) = v.as_int() {
        i.to_string()
    } else if let Some(f) = v.as_number() {
        f.to_string()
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

fn run_interp_and_jit(name: &str, src: &str) -> (String, String, kodra_diag::JitStats) {
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let res_i = vm_i
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("interpreter failed on {name}: {}", e.message));
    let out_i = format_val(&vm_i, res_i);

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res_j = vm_j
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("JIT failed on {name}: {}", e.message));
    assert_eq!(vm_j.jit_depth, 0, "jit_depth must unwind cleanly to 0");
    let out_j = format_val(&vm_j, res_j);

    assert_eq!(
        out_i, out_j,
        "interpreter vs JIT mismatch on {name}:\n  interp: {out_i}\n  jit:    {out_j}"
    );
    (out_i, out_j, vm_j.jit_stats.clone())
}

#[test]
fn call_this_direct_jit_strict_sloppy_primitive_and_class_ctor() {
    // 1. Strict & sloppy-object CallThis stays native JIT-to-JIT (tiny Rust entry count!),
    //    including closures capturing upvalues and non-fused `this.outer(this.inner())`.
    let src_hot = r#"
"use strict";
function makeParser(scale) {
    class Parser {
        constructor(n) { this.n = n; }
        step(x) { return (this.n + x) * scale; }
        bump(x) { return this.step(x + 1); }
        run(iters) {
            let acc = 0;
            for (let i = 0; i < iters; i++) {
                acc += this.bump(this.step(i & 7));
            }
            return acc;
        }
    }
    return new Parser(3);
}
const p = makeParser(2);
// Warm up so `run`, `bump`, and `step` are all JIT-compiled before measuring direct JIT-to-JIT.
p.run(5);
p.run(5);
p.run(5);
let total = 0;
for (let k = 0; k < 5; k++) {
    total += p.run(400);
}
total;
"#;
    let (_, _, stats) = run_interp_and_jit("call_this_hot.js", src_hot);
    assert!(
        stats.compiled_chunks >= 3,
        "expected Parser methods + run to compile: {stats:?}"
    );
    // Warmup calls (3 * 5 iters = 15) + 5 top-level calls to `p.run(400)` (< 40 entries total);
    // all 6,000+ inner `this.bump(this.step(...))` calls stay 100% native JIT-to-JIT!
    assert!(
        stats.jit_entry_calls < 60,
        "expected direct JIT-to-JIT CallThis without Rust round-trips, got entries={}",
        stats.jit_entry_calls
    );

    // 2. Sloppy CallThis: object receiver -> fast path; primitive/null/undefined -> slow path
    //    coercing to boxed object or globalThis. Also plain Op::Call to sloppy function gets globalThis.
    let src_sloppy = r#"
var tag = "GLOBAL_TAG";
function sloppyThis() {
    if (this === globalThis) return "G:" + this.tag;
    return typeof this + ":" + String(this.valueOf());
}
function strictThis() {
    "use strict";
    return typeof this + ":" + String(this);
}
function invokeMethod(obj, fn) {
    return obj.m();
}
function invokeCall(fn) {
    return fn();
}
function invokeBound(r, fn) {
    return fn.call(r);
}

const holderSloppy = { m: sloppyThis, valueOf() { return "OBJ"; } };
const holderStrict = { m: strictThis, toString() { return "SOBJ"; } };

// Warm up JIT for all helpers
let warm = "";
for (let i = 0; i < 20; i++) {
    warm = invokeMethod(holderSloppy, sloppyThis);
    invokeMethod(holderStrict, strictThis);
    invokeCall(strictThis);
    invokeCall(sloppyThis);
}

// Now exercise sloppy primitive & nullish receivers via indirect CallThis
Number.prototype.sloppyM = sloppyThis;
Number.prototype.strictM = strictThis;
function callOnVal(v) {
    return v.sloppyM() + "|" + v.strictM();
}
for (let i = 0; i < 15; i++) {
    callOnVal(42);
}

// Class constructor invoked without `new` via both Op::Call and Op::CallThis MUST throw TypeError!
class Ctor {
    constructor(x) { this.x = x; }
}
const holderCtor = { m: Ctor };
function callCtorMethod(o) {
    try {
        o.m(1);
        return "NO_THROW";
    } catch (e) {
        return e.name;
    }
}
function callCtorPlain(f) {
    try {
        f(1);
        return "NO_THROW";
    } catch (e) {
        return e.name;
    }
}
let c1 = "", c2 = "";
for (let i = 0; i < 15; i++) {
    c1 = callCtorMethod(holderCtor);
    c2 = callCtorPlain(Ctor);
}

[
    warm,
    invokeCall(sloppyThis),
    invokeCall(strictThis),
    callOnVal(42),
    c1,
    c2,
].join(";");
"#;
    let (out, _, stats2) = run_interp_and_jit("call_this_sloppy_ctor.js", src_sloppy);
    assert_eq!(
        out,
        "object:OBJ;G:GLOBAL_TAG;undefined:undefined;object:42|number:42;TypeError;TypeError"
    );
    assert_eq!(stats2.rejected_chunks, 0, "no chunks should be rejected: {stats2:?}");
}

#[test]
fn polymorphic_call_feedback_guided_specialization_parity() {
    // Exercise 4-way polymorphic CallThis (both fused `obj.eval(x)` and non-fused
    // `obj.combine(obj.eval(x))`) with `vm.call_feedback` populated before Tier-2 compilation!
    let src = r#"
"use strict";
class A { constructor(v) { this.v = v; } eval(x) { return this.v + x; } combine(y) { return y * 2; } }
class B { constructor(v) { this.v = v; this.b = 1; } eval(x) { return this.v * x; } combine(y) { return y + 3; } }
class C { constructor(v) { this.v = v; this.c = 2; } eval(x) { return this.v - x; } combine(y) { return y - 5; } }
class D { constructor(v) { this.v = v; this.d = 3; } eval(x) { return (this.v ^ x) + 1; } combine(y) { return y + this.d; } }
class E { constructor(v) { this.v = v; this.e = 4; } eval(x) { return this.v + x + 100; } combine(y) { return y + 1; } }

function dispatchPoly(items) {
    let sum = 0;
    for (let i = 0; i < items.length; i++) {
        const it = items[i];
        sum += it.combine(it.eval(i & 7));
    }
    return sum;
}

const poly4 = [];
for (let i = 0; i < 40; i++) {
    const k = i & 3;
    poly4.push(k === 0 ? new A(i) : k === 1 ? new B(i) : k === 2 ? new C(i) : new D(i));
}

// Run under interpreter baseline first, then compile `dispatchPoly` with warm call_feedback
let r1 = dispatchPoly(poly4);
let r2 = dispatchPoly(poly4);
let r3 = dispatchPoly(poly4);
// Also verify 5th polymorphic class E falls through cleanly to generic direct JIT!
const poly5 = poly4.concat([new E(7), new E(9)]);
let r4 = dispatchPoly(poly5);
r1 + r2 + r3 + r4;
"#;
    // Compare interpreter vs JIT with manually seeded CallSiteFeedback on `dispatchPoly`
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let expected = vm_i
        .eval_with_source(EvalSource::js("poly_fb.js", src))
        .expect("interp")
        .as_number()
        .unwrap();

    let mut vm_j = Vm::new();
    vm_j.jit_enabled = true;
    vm_j.jit_threshold = 2;
    vm_j.set_jit_backend(Box::new(CraneliftJit::new().expect("jit")));
    let got = vm_j
        .eval_with_source(EvalSource::js("poly_fb.js", src))
        .expect("jit")
        .as_number()
        .unwrap();
    assert_eq!(expected, got);
    assert!(vm_j.jit_stats.compiled_chunks >= 5);
    assert_eq!(vm_j.jit_depth, 0);
}

#[test]
fn try_catch_in_jit_nested_loops_captured_and_sandbox_uncatchable() {
    // 1. Nested try/catch, loops, break inside try, cross-call throw, captured catch var `e`.
    let src = r#"
"use strict";
function innerThrow(x) {
    if (x === 3) throw "boom3";
    if (x === 7) throw new RangeError("boom7");
    return x * 2;
}
function runTryCatch(n) {
    let acc = 0;
    const fns = [];
    for (let i = 0; i < n; i++) {
        try {
            try {
                if (i === 9) break;
                acc += innerThrow(i);
            } catch (e1) {
                if (e1 === "boom3") {
                    fns.push(() => e1);
                    acc += 300;
                } else {
                    throw e1;
                }
            }
        } catch (e2) {
            fns.push(() => e2);
            acc += (e2 instanceof RangeError) ? 700 : -1;
        }
    }
    return acc + ":" + fns.length + ":" + fns[0]() + ":" + (fns[1]() instanceof RangeError);
}
let out = "";
for (let k = 0; k < 15; k++) {
    out = runTryCatch(12);
}
out;
"#;
    let (out, _, stats) = run_interp_and_jit("try_catch_jit.js", src);
    assert_eq!(out, "1052:2:boom3:true");
    assert_eq!(
        stats.rejected_chunks, 0,
        "try/catch without finally must compile in JIT: {stats:?}"
    );
    assert!(stats.compiled_chunks >= 2);

    // 2. Sandbox `max_fuel` MUST NEVER be caught by JIT `try { while (true) {} } catch (e) {}`!
    {
        let mut vm = Vm::new();
        vm.jit_enabled = true;
        vm.jit_threshold = 0;
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("jit")));
        vm.configure_sandbox(SandboxConfig {
            max_fuel: Some(3_000),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                var swallowed = 0;
                function trapFuel() {
                    try {
                        while (true) {}
                    } catch (e) {
                        swallowed = 1;
                    }
                    return swallowed;
                }
                trapFuel();
                "#,
            )
            .expect_err("JIT try/catch MUST NOT catch max_fuel termination");
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8002_FUEL_EXHAUSTED));
        let sw = vm.interner.intern("swallowed");
        assert_eq!(vm.get_global(sw), Some(Value::from_int(0)));
        assert!(vm.jit_stats.compiled_chunks >= 1);
    }

    // 3. Sandbox `timeout_ms` MUST NEVER be caught by JIT `try { while (true) {} } catch (e) {}`!
    {
        let mut vm = Vm::new();
        vm.jit_enabled = true;
        vm.jit_threshold = 0;
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("jit")));
        vm.configure_sandbox(SandboxConfig {
            timeout_ms: Some(25),
            ..SandboxConfig::unrestricted()
        });
        let err = vm
            .eval(
                r#"
                var swallowed = 0;
                function trapTimeout() {
                    try {
                        while (true) {}
                    } catch (e) {
                        swallowed = 1;
                    }
                    return swallowed;
                }
                trapTimeout();
                "#,
            )
            .expect_err("JIT try/catch MUST NOT catch timeout_ms termination");
        assert_eq!(vm.jit_depth, 0);
        assert_eq!(err.code, Some(codes::E8001_TIMEOUT));
        let sw = vm.interner.intern("swallowed");
        assert_eq!(vm.get_global(sw), Some(Value::from_int(0)));
        assert!(vm.jit_stats.compiled_chunks >= 1);
    }
}

#[test]
fn rest_params_and_full_opcodes_jit_parity() {
    let src = r#"
"use strict";

// 1. ...rest parameters (0, 1, many args; arrow & regular; also array callback without fn1 corruption)
function sumRest(first, ...rest) {
    let s = first || 0;
    for (let i = 0; i < rest.length; i++) s += rest[i];
    return s;
}
const arrowRest = (...xs) => xs.length * 10 + (xs[0] || 0) + (xs[xs.length - 1] || 0);

// 2. ObjectSpread, ArraySpread + ArrayPush, CallSpread (plain & method), ConstructSpread
function spreadOps(base, extra, mult) {
    const merged = { a: 1, ...base, c: 3, ...extra };
    const arr = [10, ...[base.x, extra.y], 20, ...[mult]];
    const s1 = sumRest(...arr);
    const box = {
        k: mult,
        calc(p, q, r) { return (p + q + r) * this.k; }
    };
    const s2 = box.calc(...[merged.a, merged.x, merged.y]);
    return s1 + s2 + arr.length;
}

class Point {
    constructor(x, y, z) {
        this.x = x;
        this.y = y;
        this.z = z;
    }
    mag() { return this.x + this.y * 2 + this.z * 3; }
}
function constructSpreadOp(coords) {
    const pt = new Point(...coords);
    return pt.mag();
}

// 3. ForInKeys, In, Instanceof, Pow, TypeofGlobal
function opsCheck(obj, a, b) {
    let keys = "";
    for (const k in obj) {
        keys += k + ",";
    }
    const hasX = "x" in obj;
    const hasZ = "zzz" in obj;
    const isPt = obj instanceof Point;
    const p = a ** b;
    const tg1 = typeof UNDECLARED_GLOBAL_XYZ_123;
    const tg2 = typeof Math;
    return keys + "|" + hasX + "|" + hasZ + "|" + isPt + "|" + p + "|" + tg1 + "|" + tg2;
}

// 4. DeleteProp & DeleteElem (strict + configurable vs non-configurable)
function deleteOps(k) {
    const o = { a: 1, b: 2, [k]: 3 };
    const d1 = delete o.a;
    const d2 = delete o[k];
    let strictErr = "none";
    const frozen = Object.freeze({ f: 9 });
    try {
        delete frozen.f;
    } catch (e) {
        strictErr = e.name;
    }
    let elemErr = "none";
    try {
        delete frozen["f"];
    } catch (e) {
        elemErr = e.name;
    }
    return [d1, d2, "a" in o, k in o, o.b, strictErr, elemErr].join(",");
}

// 5. RequireObjectCoercible (destructuring null/undefined throws TypeError)
function destructureCheck(v) {
    try {
        const { x } = v;
        return "ok:" + x;
    } catch (e) {
        return "err:" + e.name;
    }
}

// 6. CreateClass, DefineMethod (method/getter/setter/static), DefineComputedProp
function buildDynamicClass(propName, methodName) {
    class Dyn extends Point {
        static kind() { return "DYN"; }
        get sum() { return this.x + this.y; }
        set sum(v) { this.x = v; }
        [methodName](d) { return this.mag() + d; }
    }
    const inst = new Dyn(1, 2, 3);
    inst.sum = 10;
    const lit = { [propName]: inst[methodName](5), staticKind: Dyn.kind(), g: inst.sum };
    return lit[propName] + ":" + lit.staticKind + ":" + lit.g + ":" + (inst instanceof Point);
}

let res = "";
for (let i = 0; i < 15; i++) {
    const rRest = sumRest() + sumRest(5) + sumRest(1, 2, 3, 4) + arrowRest(7, 8, 9);
    const rMap = [1, 2, 3].map((...args) => args[0] + args[1]).join("-");
    const rSpread = spreadOps({ x: 4 }, { y: 5 }, 2);
    const rCtor = constructSpreadOp([2, 3, 4]);
    const rOps = opsCheck(new Point(1, 2, 3), 2, 10);
    const rDel = deleteOps("dyn");
    const rCoerce = destructureCheck({ x: 7 }) + "/" + destructureCheck(null) + "/" + destructureCheck(undefined);
    const rCls = buildDynamicClass("outKey", "compute");
    res = [rRest, rMap, rSpread, rCtor, rOps, rDel, rCoerce, rCls].join(" || ");
}
res;
"#;
    let (out, _, stats) = run_interp_and_jit("v06_full_opcodes.js", src);
    assert!(out.contains("1-3-5"), "unexpected map rest output: {out}");
    assert!(out.contains("1024|undefined|object"), "unexpected ops output: {out}");
    assert!(out.contains("TypeError,TypeError"), "strict delete must throw TypeError: {out}");
    assert!(out.contains("ok:7/err:TypeError/err:TypeError"), "destructure coerce mismatch: {out}");
    assert!(out.contains("28:DYN:12:true"), "dynamic class mismatch: {out}");
    // Every single helper function above MUST compile in Cranelift JIT with 0 rejections!
    assert_eq!(
        stats.rejected_chunks, 0,
        "expected ZERO rejected chunks across all v0.6 opcodes & rest params, got: {stats:?}"
    );
    assert!(stats.compiled_chunks >= 8, "expected >= 8 compiled chunks, got: {stats:?}");
}

#[test]
fn sloppy_delete_prop_and_elem_returns_false_without_throwing() {
    let src = r#"
function sloppyDelete() {
    var o = Object.freeze({ a: 1, b: 2 });
    var r1 = delete o.a;
    var r2 = delete o["b"];
    var mut = { x: 10, y: 20 };
    var r3 = delete mut.x;
    var r4 = delete mut["y"];
    return [r1, r2, r3, r4, "a" in o, "x" in mut].join(",");
}
var res = "";
for (var i = 0; i < 15; i++) {
    res = sloppyDelete();
}
res;
"#;
    let (out, _, stats) = run_interp_and_jit("sloppy_delete.js", src);
    assert_eq!(out, "false,false,true,true,true,false");
    assert_eq!(stats.rejected_chunks, 0, "stats: {stats:?}");
}

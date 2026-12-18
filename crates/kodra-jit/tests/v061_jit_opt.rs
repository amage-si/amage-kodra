//! v0.6.1 Cranelift Tier-2 JIT Optimization & Parity Test Suite:
//!
//! 1. `FLAG_HAS_OWN_META` unblocking on `GetProp` / `StrElemIcCell` (`_zod` non-enumerable data props),
//!    non-writable `SetProp` still strictly guarded, own getter, and lazy getter converted to data prop.
//! 2. Megamorphic `GetProp` (`ic.state == 255`, > 8 shapes) via inline `PropStubCache` probe
//!    (own inline, own overflow, prototype, `LENGTH|NAME|SIZE` guard, `Proxy` guard, proto mutation, GC).
//! 3. Pure inline `Op::Typeof` across ALL JS types (including callable/non-callable/revoked `Proxy`)
//!    with ZERO `on_vm_mutating_call()` overhead.
//! 4. Sloppy `new Function(...)` direct native JIT->JIT `Op::Call` via `JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL`
//!    (contrasted with `this`-observing sloppy functions & class constructor `TypeError`).
//! 5. `KnownBuiltin::{RegExpTest, ArrPush, ArrIsArray}` (fused, callee-guarded `CallThis` & `Call`,
//!    `arr_cache` invalidation on push growth, monkey-patch deopt, getter override, revoked Proxy).
//! 6. `Op::GetLength` (`[]`, dense, iterator, sparse transition `has_sparse_arrays: 0 -> 1`),
//!    fast `Op::NewArray`, `Op::ObjectSpread`, and inline `InstanceofIcCell` (primitives, mono/poly,
//!    Proxy `getPrototypeOf`, custom `[Symbol.hasInstance]`, mutated `.prototype`, forced GC).
//! 7. Inline `ConstructIcCell` (`new Node(a, b)` across multiple 256-slot slab refills, ctor returning
//!    object vs primitive, `Date()` without `new` inside ctor validating cleared `current_new_target`,
//!    derived class, `new.target`, mutated `.prototype`, exception unwinding, forced GC).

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
    let mut vm_i = Vm::new();
    vm_i.jit_enabled = false;
    let res = vm_i
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("interpreter failed on {name}: {}", e.message));
    format_val(&vm_i, res)
}

fn find_chunk_tier(vm: &Vm, fn_name: &str) -> Option<u8> {
    let atom = vm.interner.lookup(fn_name)?;
    for (idx, ch) in vm.program.chunks.iter().enumerate() {
        if ch.name == Some(atom) {
            return vm.jit_tiers.get(idx).copied();
        }
    }
    None
}

fn run_parity_tier2(name: &str, src: &str, must_be_opt: &[&str]) -> (String, Vm, Vm) {
    let expected = eval_interp(name, src);

    // 1. Direct CraneliftJit (Tier-2)
    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res_c = vm_c
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("CraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_c.jit_depth, 0, "CraneliftJit jit_depth leaked on {name}");
    assert_eq!(
        vm_c.jit_stats.rejected_chunks, 0,
        "unexpected rejected chunk on CraneliftJit in {name}: {:?}",
        vm_c.jit_stats
    );
    let out_c = format_val(&vm_c, res_c);
    assert_eq!(
        expected, out_c,
        "interpreter vs CraneliftJit mismatch on {name}:\n  interp: {expected}\n  jit:    {out_c}"
    );
    for &fname in must_be_opt {
        let tier = find_chunk_tier(&vm_c, fname);
        assert_eq!(
            tier,
            Some(JIT_TIER_OPT),
            "expected `{fname}` to reach JIT_TIER_OPT on CraneliftJit in {name}, got {tier:?}"
        );
    }

    // 2. Tiered LazyCraneliftJit (Baseline Tier-1 -> Cranelift Tier-2)
    let mut vm_l = Vm::new();
    vm_l.jit_enabled = true;
    vm_l.jit_threshold = 2;
    vm_l.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let res_l = vm_l
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("LazyCraneliftJit failed on {name}: {}", e.message));
    assert_eq!(vm_l.jit_depth, 0, "LazyCraneliftJit jit_depth leaked on {name}");
    let out_l = format_val(&vm_l, res_l);
    assert_eq!(
        expected, out_l,
        "interpreter vs LazyCraneliftJit mismatch on {name}:\n  interp: {expected}\n  tiered: {out_l}"
    );

    (expected, vm_c, vm_l)
}

// ============================================================================
// 1. FLAG_HAS_OWN_META unblocked on GetProp / StrElemIcCell, SetProp guarded
// ============================================================================

#[test]
fn v061_flag_has_own_meta_getprop_unblocked_and_setprop_guarded() {
    let src = r#"
function makeZodLike(v) {
    const o = { a: v, b: v + 1 };
    Object.defineProperty(o, "_zod", {
        value: v * 10,
        enumerable: false,
        writable: false,
        configurable: true,
    });
    return o;
}

function readZodDot(o) {
    return o._zod + o.a + o.b;
}

function readZodDyn(o, k) {
    return o[k] + o["a"];
}

function writeSloppy(o, x) {
    o._zod = x;
    return o._zod;
}

function writeStrict(o, x) {
    "use strict";
    try {
        o._zod = x;
        return "MUTATED";
    } catch (e) {
        return e.name + ":" + o._zod;
    }
}

// Own getter (must NEVER be bypassed by GetProp or StrElemIcCell!)
let getterHits = 0;
const withGetter = { a: 5 };
Object.defineProperty(withGetter, "g", {
    get() {
        getterHits++;
        return 100 + getterHits;
    },
    enumerable: true,
    configurable: true,
});

function readGetter(o, k) {
    return o.g + o[k] + o.a;
}

// Lazy getter that converts itself into a non-enumerable, non-writable data property!
let lazyInits = 0;
function makeLazy(seed) {
    const obj = { tag: seed };
    Object.defineProperty(obj, "lazy", {
        get() {
            lazyInits++;
            const val = seed * 100 + lazyInits;
            Object.defineProperty(this, "lazy", {
                value: val,
                enumerable: false,
                writable: false,
                configurable: false,
            });
            return val;
        },
        enumerable: false,
        configurable: true,
    });
    return obj;
}

function readLazy(o) {
    return o.lazy + o.tag;
}

function writeLazyStrict(o) {
    "use strict";
    try {
        o.lazy = -1;
        return "BAD";
    } catch (e) {
        return e.name + ":" + o.lazy;
    }
}

const z1 = makeZodLike(4);
const z2 = makeZodLike(7);
const lazyObj = makeLazy(3);

let dotSum = 0;
let dynSum = 0;
let sloppyOut = 0;
let strictOut = "";
let getterSum = 0;
let lazySum = 0;
let lazyWrite = "";

for (let i = 0; i < 60; i++) {
    dotSum += readZodDot(i & 1 ? z1 : z2);
    dynSum += readZodDyn(i & 1 ? z1 : z2, "_zod");
    sloppyOut = writeSloppy(z1, 999);
    strictOut = writeStrict(z1, 999);
    getterSum += readGetter(withGetter, "g");
    lazySum += readLazy(lazyObj);
    lazyWrite = writeLazyStrict(lazyObj);
}

[
    dotSum,
    dynSum,
    sloppyOut,
    strictOut,
    getterHits,
    getterSum,
    lazyInits,
    lazySum,
    lazyWrite,
].join("|");
"#;

    let (out, _, _) = run_parity_tier2(
        "v061_meta_getprop.js",
        src,
        &["readZodDot", "readZodDyn", "writeSloppy", "writeStrict", "readGetter", "readLazy"],
    );
    assert!(out.contains("TypeError:40"), "strict non-writable SetProp must throw: {out}");
    assert!(out.contains("TypeError:301"), "lazy data prop must remain non-writable: {out}");
}

// ============================================================================
// 2. Megamorphic GetProp (ic.state == 255) + PropStubCache + Proto Mutation + GC
// ============================================================================

#[test]
fn v061_megamorphic_getprop_prop_stub_cache_inline_overflow_proto_gc() {
    let src = r#"
function ProtoA() {}
ProtoA.prototype.val = 1000;

function ProtoB() {}
ProtoB.prototype.p0 = 1;
ProtoB.prototype.p1 = 2;
ProtoB.prototype.p2 = 3;
ProtoB.prototype.p3 = 4;
ProtoB.prototype.p4 = 5;
ProtoB.prototype.p5 = 6;
ProtoB.prototype.p6 = 7;
ProtoB.prototype.val = 2000; // overflow slot on prototype!

// 12 distinct shapes (> 8 so GetProp IC transitions to state == 255 megamorphic!)
const shapes = [
    { val: 1 },
    { a: 0, val: 2 },
    { b: 0, val: 3 },
    { c: 0, d: 0, val: 4 },
    { e: 0, f: 0, g: 0, val: 5 },
    { h: 0, i: 0, j: 0, k: 0, val: 6 },
    // Overflow own slot (slot >= 6)
    { p0: 0, p1: 0, p2: 0, p3: 0, p4: 0, p5: 0, p6: 0, val: 7 },
    { q0: 0, q1: 0, q2: 0, q3: 0, q4: 0, q5: 0, q6: 0, q7: 0, val: 8 },
    // Prototype inline & overflow
    new ProtoA(),
    new ProtoB(),
    // Non-enumerable own meta property
    (() => {
        const o = { m: 1 };
        Object.defineProperty(o, "val", { value: 9, enumerable: false, writable: false });
        return o;
    })(),
    // Proxy (must bypass PropStubCache via `kind < 16` guard!)
    new Proxy({ val: 10 }, {
        get(t, k) {
            return k === "val" ? 500 : t[k];
        }
    }),
];

function readMega(list) {
    let s = 0;
    for (let i = 0; i < list.length; i++) {
        const o = list[i];
        s += o.val;
    }
    return s;
}

// Verify `LENGTH | NAME | SIZE` requires `kind == Plain` on megamorphic reads!
const lenTargets = [
    { length: 11 },
    { a: 1, length: 12 },
    { b: 1, length: 13 },
    { c: 1, length: 14 },
    { d: 1, length: 15 },
    { e: 1, length: 16 },
    [1, 2, 3, 4],
    function fnThree(a, b, c) { return a + b + c; },
];

function readMegaLength(list) {
    let s = 0;
    for (let i = 0; i < list.length; i++) {
        const o = list[i];
        s += o.length;
    }
    return s;
}

// Warm up so ICs are megamorphic (255) and both functions compile to Tier-2!
let r1 = 0;
let l1 = 0;
for (let k = 0; k < 25; k++) {
    r1 = readMega(shapes);
    l1 = readMegaLength(lenTargets);
}
// Mutate prototype AFTER PropStubCache is hot -> must invalidate via prop_stub_epoch != proto_epoch!
ProtoA.prototype.val = 4000;
ProtoB.prototype.val = 5000;
let r2 = 0;
for (let k = 0; k < 10; k++) {
    r2 = readMega(shapes);
}
r1 + "|" + r2 + "|" + l1;
"#;

    let (expected, mut vm_c, _) = run_parity_tier2(
        "v061_mega_getprop.js",
        src,
        &["readMega", "readMegaLength"],
    );
    // Verify `readMega`'s `.val` IC actually hit state == 255 (megamorphic)!
    let read_mega_atom = vm_c.interner.lookup("readMega").unwrap();
    let val_atom = vm_c.interner.lookup("val").unwrap();
    let has_mega = vm_c.program.chunks.iter().any(|ch| {
        ch.name == Some(read_mega_atom)
            && ch
                .prop_ics
                .iter()
                .any(|ic| ic.atom == val_atom && ic.state == 255)
    });
    assert!(has_mega, "expected readMega `.val` IC to be megamorphic (state == 255)");

    // Now force GC on the live Tier-2 VM (which wipes `prop_stub_cache` and bumps `ic_valid_epoch`)
    // and call `readMega(shapes)` AGAIN to verify post-GC soundness & refill!
    vm_c.collect_garbage();
    let post_gc_c = vm_c
        .eval("readMega(shapes) + '|' + readMegaLength(lenTargets)")
        .expect("post-GC readMega failed");
    let expected_parts: Vec<&str> = expected.split('|').collect();
    assert_eq!(
        format_val(&vm_c, post_gc_c),
        format!("{}|{}", expected_parts[1], expected_parts[2])
    );
    assert_eq!(vm_c.jit_depth, 0);
}

// ============================================================================
// 3. Pure Inline Op::Typeof Across ALL Types (Including Callable/Revoked Proxy)
// ============================================================================

#[test]
fn v061_pure_inline_typeof_all_types_and_proxies() {
    let src = r#"
function classifyAll(arr) {
    let out = "";
    for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        out += typeof v + ",";
    }
    return out;
}

// Also verify `typeof` preserves cached object/property state inside a hot loop!
function sumTypedFields(items) {
    let total = 0;
    for (let i = 0; i < items.length; i++) {
        const it = items[i];
        if (typeof it === "object" && it !== null) {
            if (typeof it.n === "number" && typeof it.s === "string") {
                total += it.n + it.s.length;
            }
        }
    }
    return total;
}

function regularFn() {}
const arrowFn = () => 1;
const boundFn = regularFn.bind(null);
const objProxy = new Proxy({}, {});
const fnProxy = new Proxy(regularFn, {});
const nestedFnProxy = new Proxy(fnProxy, {});
const revObj = Proxy.revocable({}, {});
revObj.revoke();
const revFn = Proxy.revocable(() => {}, {});
revFn.revoke();

const vals = [
    undefined,
    null,
    true,
    false,
    0,
    -42,
    3.5,
    -0.0,
    NaN,
    Infinity,
    1e20,
    "",
    "hello",
    Symbol("k"),
    0n,
    999999999999999999999n,
    {},
    [],
    new Map(),
    new Set(),
    /abc/,
    new Date(),
    new Uint8Array(2),
    new WeakMap(),
    new WeakSet(),
    regularFn,
    arrowFn,
    Math.floor,
    boundFn,
    objProxy,
    fnProxy,
    nestedFnProxy,
    revObj.proxy,
    revFn.proxy,
];

const items = [];
for (let i = 0; i < 32; i++) {
    items.push({ n: i + 1, s: i & 1 ? "abc" : "xy" });
}
items.push(null, { n: "notnum", s: "ok" }, { n: 5, s: 10 });

let c = "";
let s = 0;
for (let k = 0; k < 25; k++) {
    c = classifyAll(vals);
    s = sumTypedFields(items);
}
c + "|" + s;
"#;

    let (out, _, _) = run_parity_tier2(
        "v061_inline_typeof.js",
        src,
        &["classifyAll", "sumTypedFields"],
    );
    assert!(out.starts_with("undefined,object,boolean,boolean,number,number,number,number,number,number,number,string,string,symbol,bigint,bigint,object,object,object,object,object,object,object,object,object,function,function,function,function,object,function,function,"));
}

// ============================================================================
// 4. Safe Sloppy Call (`new Function(...)`) via JIT_ENTRY_FLAG_SAFE_SLOPPY_CALL
// ============================================================================

#[test]
fn v061_safe_sloppy_call_new_function_direct_native_dispatch() {
    let src = r#"
var gMarker = 777;
const dynCalc = new Function("x", "return x.a * 3 + x.b;");
const dynUsesThis = new Function("return this === globalThis ? this.gMarker : -1;");

class StrictCtor {
    constructor(v) { this.v = v; }
}

function runHotDyn(fn, obj, n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        acc += fn(obj);
    }
    return acc;
}

function callSloppyThis(fn) {
    return fn();
}

function callClassWithoutNew(fn) {
    try {
        fn(1);
        return "NO_THROW";
    } catch (e) {
        return e.name;
    }
}

const sample = { a: 4, b: 5 };
// Warm up dynCalc and runHotDyn so both compile to Tier-2!
runHotDyn(dynCalc, sample, 5);
runHotDyn(dynCalc, sample, 5);
runHotDyn(dynCalc, sample, 5);

let bigSum = 0;
for (let k = 0; k < 4; k++) {
    bigSum += runHotDyn(dynCalc, sample, 500);
}

let tRes = 0;
let ctorErr = "";
for (let k = 0; k < 15; k++) {
    tRes = callSloppyThis(dynUsesThis);
    ctorErr = callClassWithoutNew(StrictCtor);
}

bigSum + "|" + tRes + "|" + ctorErr;
"#;

    let (out, vm_c, _) = run_parity_tier2(
        "v061_safe_sloppy_call.js",
        src,
        &["runHotDyn", "callSloppyThis", "callClassWithoutNew"],
    );
    assert_eq!(out, "34000|777|TypeError");
    // 2,000 inner calls to `dynCalc(sample)` MUST run directly JIT->JIT (NOT via Rust `jit_call_at`!).
    assert!(
        vm_c.jit_stats.jit_entry_calls < 120,
        "expected direct native JIT->JIT dispatch for safe sloppy `new Function`, got jit_entry_calls={}",
        vm_c.jit_stats.jit_entry_calls
    );
}

// ============================================================================
// 5. KnownBuiltin::{RegExpTest, ArrPush, ArrIsArray} + Deopt & Revoked Proxy
// ============================================================================

#[test]
fn v061_known_builtins_regexp_test_array_push_and_is_array() {
    let src = r#"
function testRegexes(rePlain, reGlobal, reSticky, reUtf8, s1, s2, s3) {
    let score = 0;
    if (rePlain.test(s1)) score += 1;
    if (rePlain.test(s2)) score += 2;
    if (rePlain.test(12345)) score += 4;
    // Global lastIndex progression & reset
    reGlobal.lastIndex = 0;
    if (reGlobal.test("ababa")) score += 8;
    const li1 = reGlobal.lastIndex;
    if (reGlobal.test("ababa")) score += 16;
    const li2 = reGlobal.lastIndex;
    if (reGlobal.test("ababa")) score += 32;
    if (reGlobal.test("ababa")) score += 64; // fails & resets lastIndex to 0
    const li3 = reGlobal.lastIndex;
    // Sticky
    reSticky.lastIndex = 0;
    if (reSticky.test("123x456")) score += 128;
    const sli1 = reSticky.lastIndex;
    if (reSticky.test("123x456")) score += 256; // fails at 'x'
    // UTF-8
    if (reUtf8.test(s3)) score += 512;
    return score + ":" + li1 + ":" + li2 + ":" + li3 + ":" + sli1;
}

function testArrPush(n) {
    // Also exercises `arr_cache` invalidation across Vec growth reallocations!
    const a = [];
    let checkSum = 0;
    for (let i = 0; i < n; i++) {
        const prevLen = a.length;
        const newLen = a.push(i * 2 + 1);
        checkSum += newLen - prevLen + a[i];
    }
    return a.length + ":" + checkSum + ":" + a[n - 1];
}

function testArrPushStrictFrozen(arr) {
    "use strict";
    try {
        return arr.push(99);
    } catch (e) {
        return e.name;
    }
}

function testIsArrayAll(vals, box, isAFn) {
    let bits = 0;
    for (let i = 0; i < vals.length; i++) {
        const v = vals[i];
        // Fused Array.isArray(v)
        if (Array.isArray(v)) bits += (1 << i);
    }
    // Non-fused Array.isArray(box.x) & plain Op::Call isAFn(box.x)
    const b1 = Array.isArray(box.x) ? 1 : 0;
    const b2 = isAFn(box.x) ? 2 : 0;
    const b3 = isAFn(box.y) ? 4 : 0;
    return bits + ":" + (b1 + b2 + b3);
}

function testRevokedProxyIsArray(p, isAFn) {
    let r1 = "OK", r2 = "OK";
    try {
        Array.isArray(p);
    } catch (e) {
        r1 = e.name;
    }
    try {
        isAFn(p);
    } catch (e) {
        r2 = e.name;
    }
    return r1 + ":" + r2;
}

const reP = /^[a-z]+\d+$/;
const reG = /a/g;
const reY = /\d+/y;
const reU = /café/;

const arrProxy = new Proxy([], {});
const objProxy = new Proxy({}, {});
const revArr = Proxy.revocable([], {});
revArr.revoke();

const isAOrig = Array.isArray;
const isAVals = [[], [1, 2], {}, null, undefined, 42, "str", new Uint8Array(2), arrProxy, objProxy];
const isABox = { x: [10], y: { a: 1 } };
const frozenArr = Object.freeze([1, 2]);
const customPusher = { items: [], push(x) { this.items.push(x + 100); return this.items.length; } };

let reOut = "";
let pushOut = "";
let frozenOut = "";
let customPushOut = 0;
let isAOut = "";
let revOut = "";

for (let k = 0; k < 60; k++) {
    reOut = testRegexes(reP, reG, reY, reU, "abc42", "NOPE", "un café chaud");
    pushOut = testArrPush(40);
    frozenOut = testArrPushStrictFrozen(frozenArr);
    customPushOut = testArrPushStrictFrozen(customPusher);
    isAOut = testIsArrayAll(isAVals, isABox, isAOrig);
    revOut = testRevokedProxyIsArray(revArr.proxy, isAOrig);
}

// Monkey-patch deopt checks!
const origTest = RegExp.prototype.test;
RegExp.prototype.test = function() { return false; };
const rePatched = testRegexes(reP, reG, reY, reU, "abc42", "NOPE", "un café chaud");
RegExp.prototype.test = origTest;

const origPush = Array.prototype.push;
Array.prototype.push = function() { return 777; };
const pushPatched = testArrPushStrictFrozen([]);
Array.prototype.push = origPush;

Array.isArray = function() { return true; };
const isAPatched = testIsArrayAll([1, 2, 3], { x: 1, y: 2 }, Array.isArray);
Object.defineProperty(Array, "isArray", {
    get() { return () => false; },
    configurable: true,
});
const isAGetter = testIsArrayAll([[1], [2]], { x: [1], y: [2] }, isAOrig);
Object.defineProperty(Array, "isArray", {
    value: isAOrig,
    writable: true,
    enumerable: false,
    configurable: true,
});

[
    reOut,
    pushOut,
    frozenOut,
    customPushOut,
    isAOut,
    revOut,
    rePatched,
    pushPatched,
    isAPatched,
    isAGetter,
].join("|");
"#;

    let (out, _, _) = run_parity_tier2(
        "v061_known_builtins.js",
        src,
        &[
            "testRegexes",
            "testArrPush",
            "testArrPushStrictFrozen",
            "testIsArrayAll",
            "testRevokedProxyIsArray",
        ],
    );
    assert!(out.contains("TypeError:TypeError"), "revoked Proxy Array.isArray must throw: {out}");
    assert!(out.contains("|777|"), "monkey-patched Array.prototype.push must deopt: {out}");
}

// ============================================================================
// 6. Op::GetLength (Empty/Dense/Sparse), NewArray, ObjectSpread, InstanceofIcCell
// ============================================================================

#[test]
fn v061_get_length_new_array_object_spread_and_instanceof_ic() {
    let src = r#"
function checkLengths(a, b, c, d, e) {
    return a.length + ":" + b.length + ":" + c.length + ":" + d.length + ":" + e.length;
}

function buildArraysAndSpreads(x, y, base) {
    const empty = [];
    const dense = [x, y, x + y];
    const obj = { k: 1, ...base, extra: dense.length + empty.length, ...null, ...undefined };
    return obj.k + obj.a + obj.b + obj.extra + dense[2];
}

class Base {}
class Child extends Base {}
class GrandChild extends Child {}
class Unrelated {}

function checkInst(val, ctor) {
    return val instanceof ctor;
}

function batchInst(vals, ctor) {
    let mask = 0;
    for (let i = 0; i < vals.length; i++) {
        if (vals[i] instanceof ctor) mask += (1 << i);
    }
    return mask;
}

const emptyArr = [];
const denseArr = [10, 20, 30];
const ta = new Uint8Array(7);
const str = "hello";
const arrIter = [][Symbol.iterator]();

// Phase 1: `vm.has_sparse_arrays == 0` (inline dense fast path including `[]`!)
let lenBefore = "";
let spreadSum = 0;
const spreadBase = { a: 10, b: 20 };
for (let k = 0; k < 25; k++) {
    lenBefore = checkLengths(emptyArr, denseArr, ta, str, arrIter);
    spreadSum += buildArraysAndSpreads(k, k + 1, spreadBase);
}

// Phase 2: create a sparse array so `vm.has_sparse_arrays` flips `0 -> 1`!
const sparseArr = [];
sparseArr[5000000] = 42;
let lenAfter = "";
for (let k = 0; k < 10; k++) {
    lenAfter = checkLengths(emptyArr, sparseArr, denseArr, ta, str);
}

// InstanceofIcCell: primitives, mono/poly shapes, Proxy getPrototypeOf, custom hasInstance,
// mutated `.prototype`!
const instVals = [
    new Base(),
    new Child(),
    new GrandChild(),
    new Unrelated(),
    Object.create(null),
    42,
    "str",
    null,
    undefined,
    true,
    new Proxy({}, { getPrototypeOf() { return Base.prototype; } }),
];

const customCtor = {
    [Symbol.hasInstance](lhs) {
        return typeof lhs === "number" && lhs > 10;
    },
};

let m1 = 0;
let p1 = false;
let c1 = false;
let c2 = false;
for (let k = 0; k < 25; k++) {
    m1 = batchInst(instVals, Base);
    p1 = checkInst(new Child(), Base);
    c1 = checkInst(25, customCtor);
    c2 = checkInst(5, customCtor);
}

// Mutate `Base.prototype` AFTER InstanceofIcCell is populated -> must invalidate via ic_valid_epoch!
const savedProto = Base.prototype;
Base.prototype = {};
const m2 = batchInst(instVals, Base);
Base.prototype = savedProto;
const m3 = batchInst(instVals, Base);

[lenBefore, lenAfter, spreadSum, m1, m2, m3, p1, c1, c2].join("|");
"#;

    let (expected, mut vm_c, _) = run_parity_tier2(
        "v061_len_spread_inst.js",
        src,
        &["checkLengths", "buildArraysAndSpreads", "checkInst", "batchInst"],
    );
    assert!(
        expected.contains("0:5000001:3:7:5"),
        "sparse array length must be exact after has_sparse_arrays 0->1: {expected}"
    );

    // Trigger forced GC on the live Tier-2 VM (bumps `ic_valid_epoch`) and re-run `batchInst`!
    vm_c.collect_garbage();
    let post_gc = vm_c
        .eval("batchInst(instVals, Base) + ':' + checkInst(25, customCtor)")
        .expect("post-GC instanceof failed");
    let parts: Vec<&str> = expected.split('|').collect();
    assert_eq!(format_val(&vm_c, post_gc), format!("{}:true", parts[3]));
    assert_eq!(vm_c.jit_depth, 0);
}

// ============================================================================
// 7. Inline ConstructIcCell (Slab Refill, Return Override, Derived, new.target, GC)
// ============================================================================

#[test]
fn v061_construct_ic_cell_direct_alloc_return_derived_new_target_and_gc() {
    let src = r#"
function Node(a, b) {
    this.a = a;
    this.b = b;
}
Node.prototype.sum = function() {
    return this.a + this.b + (this.bias || 0);
};

function ReturnObj(x) {
    this.ignored = x;
    return { custom: x * 10 };
}

function ReturnPrim(x) {
    this.kept = x;
    return 42;
}

function makeNodeHelper(x) {
    return new Node(x, x + 1);
}

function makeThrowHelper(x) {
    return new ThrowingCtor(x);
}

function ReadsNewTarget(x) {
    // Call Tier-2 `ConstructIcCell` helpers inside a constructor that observes `new.target`
    // (both normal return and caught throw) -> proves save/clear/restore of `current_new_target`!
    const n = makeNodeHelper(x);
    let caught = false;
    try {
        makeThrowHelper(-1);
    } catch (e) {
        caught = e instanceof RangeError;
    }
    this.x = n.a;
    this.ok = new.target === ReadsNewTarget && caught;
}

function ThrowingCtor(x) {
    if (x < 0) throw new RangeError("neg");
    this.x = x;
}

class Animal {
    constructor(legs) {
        this.legs = legs;
    }
}
class Dog extends Animal {
    constructor(legs, bark) {
        super(legs);
        this.bark = bark;
    }
}

// Hot constructor allocation loop (> 600 iterations crosses multiple 256-slot jit_free_buf refills!)
function buildNodes(n) {
    let acc = 0;
    for (let i = 0; i < n; i++) {
        const node = new Node(i, i + 1);
        acc += node.a + node.b + (node.bias || 0);
    }
    return acc;
}

function testConstructVariants(n) {
    let sObj = 0;
    let sPrim = 0;
    let ntOk = 0;
    let dogSum = 0;
    let errCount = 0;
    for (let i = 0; i < n; i++) {
        const ro = new ReturnObj(i);
        sObj += ro.custom;
        const rp = new ReturnPrim(i);
        sPrim += rp.kept;
        const rn = new ReadsNewTarget(i);
        if (rn.ok) ntOk++;
        const d = new Dog(4, i);
        dogSum += d.legs + d.bark;
        try {
            new ThrowingCtor(i === 3 ? -1 : i);
        } catch (e) {
            if (e instanceof RangeError) errCount++;
        }
    }
    return [sObj, sPrim, ntOk, dogSum, errCount].join(":");
}

// Warm up Node and buildNodes so both reach Tier-2
buildNodes(5);
buildNodes(5);
buildNodes(5);

const sum1 = buildNodes(600);
let varOut = "";
for (let k = 0; k < 10; k++) {
    varOut = testConstructVariants(10);
}

// Mutate `Node.prototype` AFTER ConstructIcCell is populated -> must invalidate via ic_valid_epoch!
Node.prototype = { bias: 100 };
const sum2 = buildNodes(20);
// Verify instance gets new prototype!
const sampleNode = new Node(1, 2);

[sum1, sum2, sampleNode.bias, varOut].join("|");
"#;

    let (expected, mut vm_c, _) = run_parity_tier2(
        "v061_construct_ic.js",
        src,
        &["Node", "buildNodes", "makeNodeHelper", "testConstructVariants"],
    );
    assert!(
        expected.contains("|100|"),
        "mutated Node.prototype must take effect via ic_valid_epoch: {expected}"
    );
    assert!(
        expected.ends_with("450:45:10:85:1"),
        "constructor variants (return obj/prim, new.target save/restore across normal & throw, derived, throw) mismatch: {expected}"
    );

    // Also prove Tier-2 `ConstructIcCell` clears `current_new_target` before calling the ctor
    // (so `Date()` called WITHOUT `new` inside a Tier-2 JITted ctor returns a `"string"`, not an object).
    let cleared_nt_res = vm_c
        .eval(
            r#"
            function DateNoNewCtor() { this.t = typeof Date(); }
            function runDateCtor(n) {
                let ok = 0;
                for (let i = 0; i < n; i++) {
                    if (new DateNoNewCtor().t === "string") ok++;
                }
                return ok;
            }
            runDateCtor(20);
            runDateCtor(20);
            runDateCtor(20);
            "#,
        )
        .expect("DateNoNewCtor failed");
    assert_eq!(format_val(&vm_c, cleared_nt_res), "20");

    // Trigger forced GC on the live Tier-2 VM (resets `jit_free_buf_len = 0` & bumps `ic_valid_epoch`)
    // and run `buildNodes(600)` again: proves post-GC slab refill & IC refill AND proves all 600
    // `new Node(i, i + 1)` calls stay direct native via `ConstructIcCell` (<= 5 Rust JIT entries!).
    vm_c.collect_garbage();
    let entries_before = vm_c.jit_stats.jit_entry_calls;
    let post_gc = vm_c.eval("buildNodes(600)").expect("post-GC buildNodes failed");
    let entries_delta = vm_c.jit_stats.jit_entry_calls - entries_before;
    let expected_post_gc: i64 = (0..600i64).map(|i| i + (i + 1) + 100).sum();
    assert_eq!(format_val(&vm_c, post_gc), expected_post_gc.to_string());
    assert!(
        entries_delta <= 5,
        "expected ConstructIcCell direct native alloc+call for 600 `new Node` calls, got jit_entry_calls delta={entries_delta}"
    );
    assert_eq!(vm_c.jit_depth, 0);
}

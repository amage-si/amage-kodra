//! v0.8 Tier-2 Cranelift JIT Turbo Tests:
//!
//! 1. Self-healing `Op::GetProp` across ALL IC states (`state == 3` proto, `state == 4` 2-way ->
//!    4-way -> megamorphic, `state == 5` missing -> present -> missing, `shape_cache` verified
//!    miss, AND post-compile `vm.proto_epoch` bumps + getter/prototype mutation invalidation).
//! 2. Hybrid 2-way inline `JitCallIcCell` + zero-thrash megamorphic direct native `Op::Call` /
//!    `Op::CallThis` dispatch: upvalues, sloppy/strict/arrow `this`, `0()` sentinel safety,
//!    builtins/bound/class/async/generator mixing, live callee tier-up (`Baseline -> Tier-2 Opt`),
//!    GC OID/upvalue invalidation, and recursion depth limit (`RangeError` + `SandboxConfig`).
//! 3. Smart Tier-2 compile budget & hot small leaf function promotion (fixing `tablecell`-style
//!    `~33`-op `ConcatStr` leaf functions trapped in Baseline -> deferred on short bursts,
//!    promoted cleanly to `JIT_TIER_OPT` at steady state!).

use kodra_diag::JitTier;
use kodra_jit::{CraneliftJit, LazyCraneliftJit};
use kodra_vm::{
    EvalSource, JitBackend, JitCompileOutcome, SandboxConfig, Value, Vm, JIT_TIER_BASELINE,
    JIT_TIER_OPT,
};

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

fn run_parity_both_backends(name: &str, src: &str) -> (Vm, Vm) {
    let expected = eval_interp(name, src);

    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.missing_stub_enabled = true;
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

// ============================================================================
// 1. Self-Healing `Op::GetProp` for `ic.state == 3` (Proto) + `proto_epoch` Bump
// ============================================================================

#[test]
fn getprop_state3_proto_self_healing_new_shapes_shadowing_and_proto_epoch_bump() {
    let src = r#"
const Proto = {
    factor: 10,
    compute(x) { return x + this.base + this.factor; }
};

function readProtoDataAndMethod(o, x) {
    // Non-fused GetProp (stored in local then read) guarantees `Op::GetProp` IC (`state == 3`)
    const f = o.factor;
    const fnRef = o.compute;
    return f + fnRef.call(o, x);
}

// Warm strictly on Shape A so both `GetProp` sites compile with `ic.state == 3`!
const sA = Object.create(Proto);
sA.base = 3;
let acc = 0;
for (let i = 0; i < 80; i++) {
    acc = (acc + readProtoDataAndMethod(sA, i & 7)) | 0;
}

// 1. Feed 6 brand-new unseen shapes (inline, overflow, shadowed) into compiled `state == 3` site
const sB = Object.create(Proto); sB.a = 1; sB.base = 4;
const sC = Object.create(Proto); sC.a = 1; sC.b = 2; sC.base = 5;
const sD = Object.create(Proto); sD.a = 1; sD.b = 2; sD.c = 3; sD.base = 6;
const sE = Object.create(Proto);
sE.p0 = 0; sE.p1 = 1; sE.p2 = 2; sE.p3 = 3; sE.p4 = 4; sE.p5 = 5; sE.p6 = 6; sE.base = 7;
const sShadow = Object.create(Proto);
sShadow.base = 8;
sShadow.factor = 50; // own property shadows prototype!

const all = [sA, sB, sC, sD, sE, sShadow];
for (let i = 0; i < 60; i++) {
    acc = (acc + readProtoDataAndMethod(all[i % all.length], i & 7)) | 0;
}

// 2. Bump `vm.proto_epoch` via an UNRELATED prototype mutation -> site MUST self-heal cleanly!
Object.prototype.__v08_unrelated__ = 1;
for (let i = 0; i < 60; i++) {
    acc = (acc + readProtoDataAndMethod(all[i % all.length], i & 7)) | 0;
}
delete Object.prototype.__v08_unrelated__;

// 3. Mutate the actual prototype property (`Proto.factor`) -> MUST observe new value!
Proto.factor = 25;
for (let i = 0; i < 40; i++) {
    acc = (acc + readProtoDataAndMethod(all[i % all.length], i & 7)) | 0;
}

// 4. Replace `Proto.factor` with a getter -> MUST invoke getter on every non-shadowed read!
let getterCalls = 0;
Object.defineProperty(Proto, "factor", {
    get() { getterCalls++; return 77 + (getterCalls & 3); },
    configurable: true,
});
for (let i = 0; i < 24; i++) {
    acc = (acc + readProtoDataAndMethod(all[i % all.length], i & 7)) | 0;
}

// 5. Restore data property + trigger GC -> MUST self-heal cleanly again!
Object.defineProperty(Proto, "factor", {
    value: 11,
    writable: true,
    enumerable: true,
    configurable: true,
});
for (let i = 0; i < 20; i++) {
    acc = (acc + readProtoDataAndMethod(all[i % all.length], i & 7)) | 0;
}

acc + "|" + getterCalls;
"#;

    let (vm_c, _vm_l) = run_parity_both_backends("v08_getprop_state3_self_heal", src);
    // Confirm the `readProtoDataAndMethod` chunk actually compiled to Tier-2!
    let idx = vm_c
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm_c.interner.resolve(a) == "readProtoDataAndMethod"))
        .expect("readProtoDataAndMethod chunk");
    assert!(vm_c.jit_entries[idx].is_some());
}

// ============================================================================
// 2. Self-Healing `Op::GetProp` for `ic.state == 4` (2-Way -> 4-Way -> Mega + Epoch Bump)
// ============================================================================

#[test]
fn getprop_state4_poly_2way_to_megamorphic_and_proto_epoch_self_healing() {
    let src = r#"
const BaseP = { v: 100 };

// Site A: warmed with exactly 2 shapes (`ic.state == 4`, `pic_len == 2`: 1 own + 1 proto)
function read2Way(o) {
    const x = o.v;
    return x === undefined ? -1 : x;
}

// Site B: warmed with 4 distinct shapes (`ic.state == 4`, `pic_len == 4`: own + proto + missing + own)
function read4Way(o) {
    const x = o.v;
    return x === undefined ? -2 : x;
}

const own1 = { v: 11 };
const proto1 = Object.create(BaseP); proto1.k0 = 1;
const miss1 = { m0: 1, m1: 2 };
const own2 = { a: 1, v: 22 };

let sum = 0;
// Warm `read2Way` on 2 shapes, `read4Way` on 4 shapes
for (let i = 0; i < 80; i++) {
    sum = (sum + read2Way(i & 1 ? own1 : proto1)) | 0;
    const target4 = i % 4 === 0 ? own1 : i % 4 === 1 ? proto1 : i % 4 === 2 ? miss1 : own2;
    sum = (sum + read4Way(target4)) | 0;
}

// Expand BOTH sites to 10 distinct shapes (own inline, own overflow, proto, missing)
const extraShapes = [
    own1,
    proto1,
    miss1,
    own2,
    { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, v: 33 }, // own overflow!
    { q0: 1, q1: 2, q2: 3 },                                    // unseen missing!
    Object.assign(Object.create(BaseP), { r0: 1, r1: 2 }),      // unseen proto!
    { s0: 1, s1: 2, s2: 3, s3: 4, v: 44 },                      // unseen own inline!
    { t0: 1, t1: 2, t2: 3, t3: 4, t4: 5, t5: 6, t6: 7, t7: 8 }, // unseen missing overflow!
    Object.assign(Object.create(BaseP), { u0: 1, u1: 2, u2: 3 }),
];

for (let i = 0; i < 120; i++) {
    const o = extraShapes[i % extraShapes.length];
    sum = (sum + read2Way(o) + read4Way(o)) | 0;
}

// Bump `proto_epoch` and mutate `BaseP.v` -> BOTH 2-way and 4-way sites MUST self-heal!
BaseP.v = 250;
for (let i = 0; i < 120; i++) {
    const o = extraShapes[i % extraShapes.length];
    sum = (sum + read2Way(o) + read4Way(o)) | 0;
}

// Add `Object.prototype.v = 7` so previously-missing shapes now inherit `v = 7`!
Object.prototype.v = 7;
for (let i = 0; i < 60; i++) {
    const o = extraShapes[i % extraShapes.length];
    sum = (sum + read2Way(o) + read4Way(o)) | 0;
}
delete Object.prototype.v;

// Install getter on `BaseP.v`
let gHits = 0;
Object.defineProperty(BaseP, "v", {
    get() { gHits++; return 300; },
    configurable: true,
});
for (let i = 0; i < 40; i++) {
    const o = extraShapes[i % extraShapes.length];
    sum = (sum + read2Way(o) + read4Way(o)) | 0;
}

sum + "|" + gHits;
"#;

    run_parity_both_backends("v08_getprop_state4_self_heal", src);
}

// ============================================================================
// 3. Self-Healing `Op::GetProp` for `ic.state == 5` (Missing) & `shape_cache` Verified Miss
// ============================================================================

#[test]
fn getprop_state5_missing_to_present_proto_epoch_bump_and_shape_cache_miss() {
    let src = r#"
// Site 1: Monomorphic missing (`ic.state == 5`)
function readMissing(o) {
    const v = o.ghostV08;
    return v === undefined ? 1 : v;
}

// Site 2: Repeated monomorphic own loads (`shape_cache` verified-shapes path on `ic.state == 1`)
function readShapeCached(o) {
    return o.x + o.y + o.x + o.z;
}

const mA = { a: 1, b: 2 };
const scA = { x: 2, y: 3, z: 5 };

let acc = 0;
for (let i = 0; i < 80; i++) {
    acc = (acc + readMissing(mA) + readShapeCached(scA)) | 0;
}

// 1. Feed unseen shapes into `readMissing`: another missing, own inline, own overflow, proto!
const GP = { ghostV08: 88 };
const mB = { c: 1, d: 2, e: 3 };
const mOwn = { a: 1, ghostV08: 19 };
const mOv = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, ghostV08: 29 };
const mProto = Object.create(GP); mProto.k = 1;
for (let i = 0; i < 60; i++) {
    const o = i % 5 === 0 ? mA : i % 5 === 1 ? mB : i % 5 === 2 ? mOwn : i % 5 === 3 ? mOv : mProto;
    acc = (acc + readMissing(o)) | 0;
}

// 2. Make `ghostV08` PRESENT on `Object.prototype` (bumps `proto_epoch`!) -> mA & mB return 42!
Object.prototype.ghostV08 = 42;
for (let i = 0; i < 30; i++) {
    acc = (acc + readMissing(mA) + readMissing(mB) + readMissing(mOwn)) | 0;
}
// Delete -> back to missing!
delete Object.prototype.ghostV08;
for (let i = 0; i < 30; i++) {
    acc = (acc + readMissing(mA) + readMissing(mB) + readMissing(mProto)) | 0;
}
// Install getter on `Object.prototype.ghostV08`!
let ghostGets = 0;
Object.defineProperty(Object.prototype, "ghostV08", {
    get() { ghostGets++; return 123; },
    configurable: true,
});
for (let i = 0; i < 12; i++) {
    acc = (acc + readMissing(mA) + readMissing(mOwn)) | 0;
}
delete Object.prototype.ghostV08;

// 3. Feed unseen shapes into `shape_cache`-optimized `readShapeCached` (different slot order,
//    overflow slots, prototype properties)!
const scB = { z: 9, y: 4, x: 1 };
const scOv = { a0: 0, a1: 1, a2: 2, a3: 3, a4: 4, a5: 5, x: 7, y: 8, z: 9 };
const scProtoBase = { y: 20, z: 30 };
const scProto = Object.create(scProtoBase); scProto.x = 10;
for (let i = 0; i < 60; i++) {
    const o = i % 4 === 0 ? scA : i % 4 === 1 ? scB : i % 4 === 2 ? scOv : scProto;
    acc = (acc + readShapeCached(o)) | 0;
}

acc + "|" + ghostGets;
"#;

    run_parity_both_backends("v08_getprop_state5_and_shape_cache", src);
}

// ============================================================================
// 4. Direct Native `Call` / `CallThis` (`JitCallIcCell`): Tier-Up, GC Invalidation,
//    Polymorphic/Megamorphic, Sloppy `this`, Sentinel Safety (`0()`), Mixed Callables
// ============================================================================

#[test]
fn call_ic_direct_native_dispatch_tier_up_gc_invalidation_and_poly_megamorphic() {
    let src = r#"
function makeAdder(k) {
    return function addK(x) { return x + k; };
}

// Generic non-inlined Call site exercising mono -> 2-way -> 6-way megamorphic -> GC recycling!
function invoke1(fn, x) {
    return fn(x);
}

// Generic non-inlined CallThis site exercising strict, arrow, sloppy (obj & primitive `this`)!
function invokeMethod(obj, fn, x) {
    return obj.m(x) + fn.call(obj, x);
}

const f1 = makeAdder(1);
const f2 = makeAdder(2);
const f3 = makeAdder(3);
const f4 = makeAdder(4);
const f5 = makeAdder(5);
const f6 = makeAdder(6);
const polyFns = [f1, f2, f3, f4, f5, f6];

let acc = 0;
// 1. Warm `invoke1` with 1 closure (mono `JitCallIcCell`), then 2, then 6 (megamorphic fallback!)
for (let i = 0; i < 60; i++) {
    acc = (acc + invoke1(f1, i & 15)) | 0;
}
for (let i = 0; i < 60; i++) {
    acc = (acc + invoke1(i & 1 ? f1 : f2, i & 15)) | 0;
}
for (let i = 0; i < 120; i++) {
    acc = (acc + invoke1(polyFns[i % polyFns.length], i & 15)) | 0;
}

// 2. Verify empty sentinel safety: calling `0` or `null` MUST throw TypeError (never hit empty slot!)
let badCalls = 0;
for (const bad of [0, -0, null, undefined, "nope", {}]) {
    try { invoke1(bad, 1); } catch (e) { if (e instanceof TypeError) badCalls++; }
}

// 3. Mix JS closures with NativeFn, BoundFn, class constructor, and generator at the SAME call site!
const boundAdd = f3.bind(null, 100);
class OnlyNew { constructor(x) { this.x = x; } }
function* genFn(x) { yield x + 1; }
acc = (acc + invoke1(Math.abs, -42) + invoke1(boundAdd, 999)) | 0;
let ctorErr = 0;
try { invoke1(OnlyNew, 5); } catch (e) { if (e instanceof TypeError) ctorErr++; }
acc = (acc + invoke1(genFn, 10).next().value) | 0;

// 4. `CallThis`: strict vs sloppy primitive `this` vs object `this`
function strictThis(x) { "use strict"; return (typeof this === "number" ? this : this.v) + x; }
function sloppyThis(x) { return (this === globalThis ? 1000 : typeof this === "object" ? (this.v || Number(this)) : -99) + x; }
const objA = { v: 10, m: strictThis };
const objB = { v: 20, m: sloppyThis };
for (let i = 0; i < 60; i++) {
    const o = i & 1 ? objA : objB;
    acc = (acc + invokeMethod(o, o.m, i & 7)) | 0;
}
// Call sloppy function via `Call` (`this = undefined` -> globalThis!) and `CallThis` with primitive `this`!
acc = (acc + invoke1(sloppyThis, 5)) | 0;
function callDirectThis(recv, fn, x) {
    // Keep `CallThis` generic by assigning onto receiver or calling via helper
    return fn.call(recv, x);
}
for (let i = 0; i < 40; i++) {
    acc = (acc + callDirectThis(7, strictThis, i & 3) + callDirectThis(7, sloppyThis, i & 3)) | 0;
}

// 5. Heavy GC churn recycling closure OIDs & upvalue buffers -> `JitCallIcCell` MUST invalidate via `ic_valid_epoch`!
let gcAcc = 0;
for (let i = 0; i < 45000; i++) {
    const fresh = makeAdder((i & 31) + 1);
    gcAcc = (gcAcc + invoke1(fresh, 10)) | 0;
}

// 6. Callee tier-up while caller is already in Tier-2 (`live jit_entries_ptr[cidx]` dispatch!)
function tierUpCallee(x) {
    let s = x;
    const tag = `${x}_k`;
    return s + tag.length;
}
function tierUpCaller(fn, n) {
    let s = 0;
    for (let i = 0; i < n; i++) {
        s = (s + fn(i & 63)) | 0;
    }
    return s;
}
// Warm caller FIRST with a dummy function so caller compiles to Tier-2 while `tierUpCallee` is cold!
const dummy = (x) => x + 1;
for (let i = 0; i < 40; i++) tierUpCaller(dummy, 40);
// Now call `tierUpCallee` 25,000 times through the already-compiled Tier-2 `tierUpCaller`!
const tierUpRes = tierUpCaller(tierUpCallee, 25000);

[acc, badCalls, ctorErr, gcAcc, tierUpRes].join("|");
"#;

    let (vm_c, vm_l) = run_parity_both_backends("v08_call_ic_dispatch_gc_and_tierup", src);
    assert!(
        vm_c.heap.total_gc_runs >= 1,
        "expected >= 1 GC cycle during 45k closure churn (got {})",
        vm_c.heap.total_gc_runs
    );
    let callee_idx = vm_l
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm_l.interner.resolve(a) == "tierUpCallee"))
        .expect("tierUpCallee chunk");
    assert_eq!(
        vm_l.jit_tiers.get(callee_idx).copied(),
        Some(JIT_TIER_OPT),
        "tierUpCallee called 25,000 times through Tier-2 JitCallIcCell must promote to Tier-2 Opt! stats={:?}",
        vm_l.jit_stats
    );
}

// ============================================================================
// 5. `JitCallIcCell` Recursion Depth Limit & Sandbox `max_call_depth` Soundness
// ============================================================================

#[test]
fn call_ic_recursion_depth_limit_and_sandbox_max_call_depth() {
    let src = r#"
function ping(n, cb) {
    if (n <= 0) return 0;
    return 1 + cb(n - 1, ping);
}
function pong(n, cb) {
    if (n <= 0) return 0;
    return 1 + cb(n - 1, pong);
}

// Warm both into Tier-2 with safe depth
let ok = 0;
for (let i = 0; i < 40; i++) {
    ok += ping(8, pong);
}

// Now trigger genuine infinite mutual recursion through `JitCallIcCell`!
let caught = 0;
try {
    ping(20000, pong);
} catch (e) {
    if (e instanceof RangeError) caught++;
}

// Verify VM recovers cleanly after RangeError
const after = ping(10, pong);
ok + "|" + caught + "|" + after;
"#;

    // Interpreter runs on an 8 MiB stack (matching Linux main-thread stack where MAX_CALL_DEPTH=4096
    // interpreter frames fit), while both JIT backends run directly on the default 2 MiB test thread!
    let expected = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || eval_interp("v08_call_ic_recursion_overflow", src))
        .expect("spawn 8MiB interp thread")
        .join()
        .expect("join 8MiB interp thread");
    assert_eq!(expected, "320|1|10");

    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res_c = vm_c
        .eval_with_source(EvalSource::js("v08_call_ic_recursion_overflow", src))
        .expect("CraneliftJit mutual recursion overflow");
    assert_eq!(vm_c.jit_depth, 0);
    assert_eq!(
        format_val(&vm_c, res_c),
        expected,
        "CraneliftJit diverged on mutual recursion overflow"
    );

    let mut vm_l = Vm::new();
    vm_l.jit_enabled = true;
    vm_l.jit_threshold = 2;
    vm_l.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    let res_l = vm_l
        .eval_with_source(EvalSource::js("v08_call_ic_recursion_overflow", src))
        .expect("LazyCraneliftJit mutual recursion overflow");
    assert_eq!(vm_l.jit_depth, 0);
    assert_eq!(
        format_val(&vm_l, res_l),
        expected,
        "LazyCraneliftJit diverged on mutual recursion overflow"
    );

    // Also verify tight `SandboxConfig::max_call_depth` enforcement in Tier-2 `JitCallIcCell`!
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.configure_sandbox(SandboxConfig {
        max_call_depth: Some(48),
        ..SandboxConfig::unrestricted()
    });
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let sandbox_src = r#"
function a(n, bfn) { return n <= 0 ? 1 : 1 + bfn(n - 1, a); }
function b(n, afn) { return n <= 0 ? 1 : 1 + afn(n - 1, b); }
let w = 0;
for (let i = 0; i < 30; i++) w += a(10, b);
let threw = false;
try { a(80, b); } catch (e) { threw = e instanceof RangeError; }
w + ":" + threw + ":" + a(12, b);
"#;
    let res = vm
        .eval_with_source(EvalSource::js("v08_call_ic_sandbox_depth.js", sandbox_src))
        .expect("sandbox depth test");
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(format_val(&vm, res), "330:true:13");
}

// ============================================================================
// 6. Hot Small Leaf Function Promotion (`tablecell`-style ~33 ops) & Smart Deferral
// ============================================================================

#[test]
fn hot_small_leaf_function_promotes_to_tier2_opt_after_deferral() {
    let src_setup = r#"
const renderer = {
    parser: {
        parseInline(tok) {
            return tok.raw;
        }
    },
    tablecell(r) {
        const e = this.parser.parseInline(r.tokens);
        const t = r.header ? "th" : "td";
        return (r.align ? `<${t} align="${r.align}">` : `<${t}>`) + e + `</${t}>\n`;
    }
};

function runCells(n) {
    const c1 = { tokens: { raw: "hello" }, header: true, align: "left" };
    const c2 = { tokens: { raw: "world" }, header: false, align: "" };
    let total = 0;
    for (let i = 0; i < n; i++) {
        total += renderer.tablecell(i & 1 ? c1 : c2).length;
    }
    return total;
}
"#;

    let expected_burst = eval_interp("leaf_burst", &format!("{src_setup}\nrunCells(2500);"));
    let expected_steady = eval_interp("leaf_steady", &format!("{src_setup}\nrunCells(25000);"));

    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.set_jit_backend(Box::new(LazyCraneliftJit::new()));
    vm.eval_with_source(EvalSource::js("leaf_setup.js", src_setup))
        .expect("setup");

    // 1. Short burst (2,500 calls): `tablecell` (~33 ops with `ConcatStr`) defers via `defer_tier2`
    //    and stays in Tier-1 Baseline (zero premature Cranelift compile tax on short runs!).
    let r_burst = vm
        .eval_with_source(EvalSource::js("leaf_burst.js", "runCells(2500);"))
        .expect("burst");
    assert_eq!(format_val(&vm, r_burst), expected_burst);

    let tc_idx = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "tablecell"))
        .expect("tablecell chunk");
    assert_eq!(
        vm.jit_tiers.get(tc_idx).copied(),
        Some(JIT_TIER_BASELINE),
        "tablecell should defer on short 2.5k burst and stay in Tier-1 Baseline; stats={:?}",
        vm.jit_stats
    );

    // 2. Steady-state (25,000 more calls): `tablecell` MUST promote cleanly to Tier-2 Opt!
    let r_steady = vm
        .eval_with_source(EvalSource::js("leaf_steady.js", "runCells(25000);"))
        .expect("steady");
    assert_eq!(format_val(&vm, r_steady), expected_steady);
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(
        vm.jit_tiers.get(tc_idx).copied(),
        Some(JIT_TIER_OPT),
        "hot small leaf function `tablecell` (>25k calls) MUST promote to JIT_TIER_OPT instead of staying trapped in Baseline! stats={:?}",
        vm.jit_stats
    );

    // 3. Direct unit check of multi-stage deferral for large looping functions (> 180 ops):
    let mut big_loop = String::from("function bigParserLoop(arr) {\n  let s = 0;\n  for (let i = 0; i < arr.length; i++) {\n    const o = arr[i];\n");
    for k in 0..48 {
        big_loop.push_str(&format!("    s = (s + (o.k{k} || 0)) | 0;\n"));
    }
    big_loop.push_str("  }\n  return s;\n}\nbigParserLoop([{k0: 1}]);\n");

    let mut vm_d = Vm::new();
    vm_d.jit_enabled = false;
    vm_d.eval_with_source(EvalSource::js("big_loop_defer.js", &big_loop))
        .expect("eval bigParserLoop");
    let big_idx = vm_d
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm_d.interner.resolve(a) == "bigParserLoop"))
        .expect("bigParserLoop chunk");
    assert!(
        vm_d.program.chunks[big_idx].code.len() > 180,
        "bigParserLoop must exceed 180 ops (got {})",
        vm_d.program.chunks[big_idx].code.len()
    );
    if vm_d.jit_tiers.len() <= big_idx {
        vm_d.jit_tiers.resize(big_idx + 1, 0);
    }
    vm_d.jit_tiers[big_idx] = JIT_TIER_BASELINE;

    let mut lazy = LazyCraneliftJit::new();
    for stage in 1..=2 {
        let out = lazy.compile_chunk_opt(&vm_d, big_idx);
        assert!(
            matches!(out, JitCompileOutcome::Ineligible("defer_tier2")),
            "stage {stage} on >180-op looping function must defer via defer_tier2, got {out:?}"
        );
    }
    let out_final = lazy.compile_chunk_opt(&vm_d, big_idx);
    assert!(
        matches!(
            out_final,
            JitCompileOutcome::Compiled {
                tier: JitTier::BoxedOpt,
                ..
            }
        ),
        "after 2 deferral stages, steady-state >180-op looping function must promote to BoxedOpt, got {out_final:?}"
    );
}

// ============================================================================
// 7. Dynamic `FastSelf` for Upvalue / ES-Module Self-Recursive Closures
// ============================================================================

#[test]
fn fast_self_upvalue_closure_recursion_multi_instance_rebind_gc_and_sandbox() {
    let src = r#"
(() => {
    // 1. ES-module / closure-scoped self-recursive binary tree (`evalTree` pattern)
    function buildTree(d, s) {
        if (d <= 0) return { tag: 0, val: ((s * 17 + 3) % 41) - 20 };
        return {
            tag: 1,
            op: (d + s) & 3,
            left: buildTree(d - 1, s * 2 + 1),
            right: buildTree(d - 1, s * 2 + 2),
        };
    }
    function evalTree(n) {
        if (n.tag === 0) return n.val;
        const l = evalTree(n.left);
        const r = evalTree(n.right);
        if (n.op === 0) return (l + r) | 0;
        if (n.op === 1) return (l - r) | 0;
        if (n.op === 2) return Math.imul(l, r);
        return (l ^ r) | 0;
    }

    let acc = 0;
    for (let i = 0; i < 40; i++) {
        const t = buildTree(7, i + 1);
        acc = (acc + evalTree(t)) | 0;
    }

    // 2. Two distinct closure instances of the SAME `chunk_idx` with DIFFERENT upvalues
    //    calling each other: `callee === (TAG_OBJ | vm.jit_closure_obj)` MUST NOT alias them!
    function makeStepper(bias) {
        let count = 0;
        function step(n, other) {
            count++;
            if (n <= 0) return bias + count;
            if ((n & 1) === 0 && other) return bias + other(n - 1, step);
            return bias + step(n - 1, other);
        }
        return { step, getCount: () => count };
    }
    const sA = makeStepper(10);
    const sB = makeStepper(1000);
    let cross = 0;
    for (let i = 0; i < 30; i++) {
        cross += sA.step(6, sB.step);
    }

    // 3. Rebinding captured `let rec` mid-run must exit `FastSelf` into `indirect_blk` cleanly!
    let rec = function(n) {
        if (n <= 0) return 1;
        return 2 + rec(n - 1);
    };
    let before = 0;
    for (let i = 0; i < 20; i++) before += rec(8);
    const origRec = rec;
    rec = function(n) { return n * 100; };
    const afterRebind = origRec(5); // origRec(5) -> 2 + rec(4) = 2 + 400 = 402

    // 4. GC churn while `evalTree` is NOT active, then reuse compiled `FastSelf` cleanly
    const junk = [];
    for (let i = 0; i < 12000; i++) junk.push({ a: i, b: i + 1 });
    const postGc = evalTree(buildTree(7, 9));

    return [acc, cross, sA.getCount(), sB.getCount(), before, afterRebind, postGc, junk.length].join("|");
})();
"#;
    run_parity_both_backends("v08_fast_self_upval", src);

    // 5. Verify tight `SandboxConfig::max_call_depth` enforcement in upvalue `FastSelf`!
    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.configure_sandbox(SandboxConfig {
        max_call_depth: Some(48),
        ..SandboxConfig::unrestricted()
    });
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let sb_src = r#"
(() => {
    function rec(n) { return n <= 0 ? 1 : 1 + rec(n - 1); }
    let w = 0;
    for (let i = 0; i < 30; i++) w += rec(10);
    let caught = false;
    try { rec(80); } catch (e) { caught = e instanceof RangeError; }
    return w + ":" + caught + ":" + rec(12);
})();
"#;
    let res = vm
        .eval_with_source(EvalSource::js("v08_fast_self_upval_sandbox.js", sb_src))
        .expect("upval fast_self sandbox depth");
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(format_val(&vm, res), "330:true:13");
}

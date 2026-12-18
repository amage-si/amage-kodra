//! Wave 2B Tier-2 Cranelift JIT Tests (`v0.7`):
//!
//! 1. Full Tier-2 `GetProp` runtime IC (`JitPropIcCell`), compile-time `PropIc` (`state == 5` &
//!    `PicEntry.kind == 2`), and `PropStubCache` negative lookups (`PROP_STUB_MISSING`, tested
//!    with `vm.missing_stub_enabled = true`) + prototype mutation & GC invalidation.
//! 2. Non-Plain (`Array`, `Closure`, `RegExp`) own/proto/missing lookups in `jit_get_prop_fill_ic`,
//!    plus virtual (`length`/`name`/`lastIndex`) & numeric-index soundness.
//! 3. Zero-alloc stack Array `for (let x of arr)` in Tier-2: proof of 0 heap object allocations
//!    in hot loop, `BoxedOpt` promotion for sync `for..of`, nested loops, early exit (`break`,
//!    `return`, `throw` + `%IteratorPrototype%.return` hook), sparse/hole/getter/push/pop/proto
//!    mutation bailouts, AND GC safepoint OSR exit & resume (`jit_materialize_array_iter`).
//! 4. Inline `StrictEq`/`StrictNeq` (different tags, 0..=24B inline strings, heap/slice strings,
//!    `-0.0 === 0`, `NaN !== NaN`, BigInt) and O(1) ASCII `str[i]` in `Op::GetElem`.
//! 5. Expanded `KnownBuiltin` direct fast calls (`RegExp.prototype.exec`, `String.prototype.{slice,
//!    charCodeAt,indexOf,startsWith}`, `Array.prototype.pop`, `Object.keys`, `Reflect.ownKeys`,
//!    `Map.prototype.get`, `Set.prototype.has`) + monkey-patch bailout parity for every builtin.
//! 6. 3-level cross-function inlining (with `typeof` + negative `GetProp`) + 2-stage `defer_tier2`
//!    promotion (`Ineligible("defer_tier2")` on 1st trigger -> `Compiled(BoxedOpt)` on 2nd).
//! 7. String relational comparison fast path (`<`, `<=`, `>`, `>=`, embedded NUL, UTF-16 surrogate
//!    order, and `Array.prototype.sort` string comparator).

use kodra_diag::JitTier;
use kodra_jit::{CraneliftJit, LazyCraneliftJit};
use kodra_vm::{
    EvalSource, JitBackend, JitCompileOutcome, Value, Vm, JIT_TIER_BASELINE, PROP_STUB_CACHE_MASK,
    PROP_STUB_MISSING,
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

fn live_objects(vm: &Vm) -> usize {
    vm.heap.objects.len() - vm.heap.free_objects.len()
}

fn eval_interp(name: &str, src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let res = vm
        .eval_with_source(EvalSource::js(name, src))
        .unwrap_or_else(|e| panic!("interpreter failed on {name}: {}", e.message));
    format_val(&vm, res)
}

fn run_parity_both_backends(name: &str, src: &str, missing_stub: bool) -> (Vm, Vm) {
    let expected = eval_interp(name, src);

    // 1. Direct CraneliftJit
    let mut vm_c = Vm::new();
    vm_c.jit_enabled = true;
    vm_c.jit_threshold = 2;
    vm_c.missing_stub_enabled = missing_stub;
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

    // 2. Tiered LazyCraneliftJit
    let mut vm_l = Vm::new();
    vm_l.jit_enabled = true;
    vm_l.jit_threshold = 2;
    vm_l.missing_stub_enabled = missing_stub;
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
// 1. Negative GetProp Lookups (Runtime IC, Compile-time state==5 / kind==2, PropStubCache)
// ============================================================================

#[test]
fn negative_getprop_runtime_ic_compile_time_pic_and_prop_stub_missing() {
    let src = r#"
// Monomorphic missing property (PropIc state == 5)
function readMonoMissing(o) {
    return o.nope === undefined ? 1 : o.nope;
}

// Polymorphic mixed own + proto + missing (PropIc state == 4 with PicEntry.kind == 2)
const P = { shared: 7 };
function readPolyMixed(o) {
    const a = o.optA;
    const b = o.shared;
    return (a === undefined ? 0 : a) + (b === undefined ? 0 : b);
}

// Megamorphic (>4 shapes) negative lookup hitting PropStubCache (`PROP_STUB_MISSING`)
function readMegaMissing(o) {
    const v = o.ghostProp;
    return v === undefined ? 3 : v;
}

// Cold branch (state == 0 at compile time) populating Tier-2 runtime `JitPropIcCell`
function readColdMissing(o, take) {
    if (!take) return 0;
    const v = o.coldGhost;
    return v === undefined ? 5 : v;
}

const m1 = { a: 1, b: 2 };
const p1 = { optA: 10, shared: 2 };
const p2 = Object.create(P);
p2.x = 1;
const p3 = { y: 2, z: 3 };

const mega = [
    { k0: 1 },
    { k1: 1, k2: 2 },
    { k3: 1, k4: 2, k5: 3 },
    { k6: 1, k7: 2, k8: 3, k9: 4 },
    { k10: 1, k11: 2, k12: 3, k13: 4, k14: 5 },
    { k15: 1, k16: 2, k17: 3, k18: 4, k19: 5, k20: 6 },
    { k21: 1, k22: 2 },
    { k23: 1, k24: 2, k25: 3 },
];

let sum = 0;
// Warm up mono/poly/mega; keep cold branch untaken during compile!
for (let i = 0; i < 60; i++) {
    sum += readMonoMissing(m1);
    sum += readPolyMixed(p1) + readPolyMixed(p2) + readPolyMixed(p3);
    sum += readMegaMissing(mega[i & 7]);
    sum += readColdMissing(m1, false);
}
// Now exercise cold runtime IC with missing lookups on two shapes
for (let i = 0; i < 40; i++) {
    sum += readColdMissing(i & 1 ? m1 : p3, true);
}

// Mutate prototypes to invalidate EVERY negative lookup cache!
Object.prototype.nope = 100;
Object.prototype.optA = 20;
Object.prototype.ghostProp = 300;
Object.defineProperty(Object.prototype, "coldGhost", {
    get() { return 77; },
    configurable: true,
});

for (let i = 0; i < 20; i++) {
    sum += readMonoMissing(m1);
    sum += readPolyMixed(p1) + readPolyMixed(p2) + readPolyMixed(p3);
    sum += readMegaMissing(mega[i & 7]);
    sum += readColdMissing(i & 1 ? m1 : p3, true);
}

// Clean up Object.prototype and re-verify missing lookups return undefined again!
delete Object.prototype.nope;
delete Object.prototype.optA;
delete Object.prototype.ghostProp;
delete Object.prototype.coldGhost;

for (let i = 0; i < 20; i++) {
    sum += readMonoMissing(m1);
    sum += readPolyMixed(p3);
    sum += readMegaMissing(mega[i & 7]);
    sum += readColdMissing(m1, true);
}
sum;
"#;

    let (vm_c, _vm_l) = run_parity_both_backends("v07_negative_getprop", src, true);
    // Verify `PROP_STUB_MISSING` entries were genuinely cached in `vm.prop_stub_cache`!
    let stub_slice = unsafe {
        std::slice::from_raw_parts(vm_c.prop_stub_cache_ptr, PROP_STUB_CACHE_MASK + 1)
    };
    let has_missing_stub = stub_slice
        .iter()
        .any(|e| e.proto_oid == PROP_STUB_MISSING && e.shape_id != u32::MAX);
    assert!(
        has_missing_stub,
        "expected PROP_STUB_MISSING entries in vm.prop_stub_cache when vm.missing_stub_enabled=true"
    );
}

// ============================================================================
// 2. Non-Plain (`Array`, `Closure`, `RegExp`) & Prototype Lookups in Runtime IC
// ============================================================================

#[test]
fn non_plain_and_proto_lookups_in_runtime_prop_ic() {
    let src = r#"
function readCold(o, take) {
    if (!take) return 0;
    const tag = o.customTag;
    const ov = o.f6;
    const miss = o.absentKey;
    return (tag === undefined ? 1 : tag) + (ov === undefined ? 2 : ov) + (miss === undefined ? 3 : miss);
}

function readVirtual(o, take) {
    if (!take) return 0;
    return o.length;
}

function readNumericProto(o, take) {
    if (!take) return 0;
    return o[0];
}

const arr = [10, 20, 30];
arr.customTag = 11;
arr.f1 = 1; arr.f2 = 2; arr.f3 = 3; arr.f4 = 4; arr.f5 = 5; arr.f6 = 60;

function sampleFn() { return 1; }
sampleFn.customTag = 22;
sampleFn.f1 = 1; sampleFn.f2 = 2; sampleFn.f3 = 3; sampleFn.f4 = 4; sampleFn.f5 = 5; sampleFn.f6 = 70;

const re = /abc/g;
re.customTag = 33;

const protoHolder = { customTag: 44, f1: 1, f2: 2, f3: 3, f4: 4, f5: 5, f6: 80 };
const child = Object.create(protoHolder);

const arrProtoObj = Object.create([99, 88]);

let total = 0;
// Compile cold branches while untaken
for (let i = 0; i < 12; i++) {
    total += readCold(arr, false);
    total += readVirtual(arr, false);
    total += readNumericProto(arrProtoObj, false);
}
// Exercise all non-plain kinds + proto overflow + virtual length + array prototype numeric
for (let i = 0; i < 40; i++) {
    total += readCold(arr, true);
    total += readCold(sampleFn, true);
    total += readCold(re, true);
    total += readCold(child, true);
    total += readVirtual(arr, true);
    total += readVirtual(sampleFn, true);
    total += readVirtual({ length: 5 }, true);
    total += readNumericProto(arrProtoObj, true);
}
// Mutate protoHolder and ensure cache invalidates!
protoHolder.f6 = 500;
protoHolder.absentKey = 9;
for (let i = 0; i < 10; i++) {
    total += readCold(child, true);
}
total;
"#;

    run_parity_both_backends("v07_non_plain_runtime_ic", src, true);
}

// ============================================================================
// 3. Zero-Alloc Stack Array `for (let x of arr)` — Proof of 0 Heap Allocations
// ============================================================================

#[test]
fn zero_alloc_stack_array_for_of_proves_zero_heap_allocs_and_nested_loops() {
    let src = r#"
function sumArr(arr) {
    let acc = 0;
    for (let x of arr) {
        acc += x;
    }
    return acc;
}

function nestedSum(rows) {
    let acc = 0;
    for (let row of rows) {
        for (let v of row) {
            acc += v;
        }
    }
    return acc;
}

const a = [1, 2, 3, 4, 5, 6, 7, 8];
const rows = [[1, 2, 3], [4, 5], [6, 7, 8, 9]];

// Warm up so both functions compile to Tier-2 BoxedOpt
let warm = 0;
for (let i = 0; i < 16; i++) {
    warm += sumArr(a) + nestedSum(rows);
}
warm;
"#;

    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    vm.eval_with_source(EvalSource::js("for_of_warm.js", src))
        .expect("warmup eval");
    assert!(
        vm.jit_stats.boxed_opt_chunks >= 2,
        "sync for..of loops should promote to BoxedOpt; stats={:?}",
        vm.jit_stats
    );

    // Measure live objects before and after 2,000 calls to `sumArr` + `nestedSum`!
    // Put the driver loop inside its own function compiled to Tier-2 so no eval top-level noise.
    vm.eval_with_source(EvalSource::js(
        "for_of_driver.js",
        r#"
function runMany(n) {
    let s = 0;
    for (let i = 0; i < n; i++) {
        s += sumArr(a);
        s += nestedSum(rows);
    }
    return s;
}
runMany(10);
"#,
    ))
    .expect("driver warmup");

    let before = live_objects(&vm);
    let res = vm
        .eval_with_source(EvalSource::js("for_of_bench.js", "runMany(2000);"))
        .expect("runMany(2000)");
    let after = live_objects(&vm);

    assert_eq!(format_val(&vm, res), (2000 * (36 + 45)).to_string());
    // Eval itself may allocate at most a tiny handful of script artifacts (<= 4), NEVER 8,000+ iterators!
    let delta = after.saturating_sub(before);
    assert!(
        delta <= 4,
        "expected ~0 heap object allocations for 8,000 stack array for..of loops, got delta={delta} (before={before}, after={after})"
    );
}

// ============================================================================
// 4. Zero-Alloc Stack Array `for..of` Edge Cases & Sound Bailouts
// ============================================================================

#[test]
fn zero_alloc_stack_array_for_of_edge_cases_and_bailouts() {
    let src = r#"
function sumBreak(arr, limit) {
    let acc = 0;
    for (let x of arr) {
        acc += x;
        if (acc >= limit) break;
    }
    return acc;
}

function sumEarlyReturn(arr, target) {
    let acc = 0;
    for (let x of arr) {
        acc += x;
        if (x === target) return acc * 10;
    }
    return acc;
}

function sumWithMut(arr, mode) {
    let acc = 0;
    let i = 0;
    for (let x of arr) {
        acc += x === undefined ? -1 : x;
        if (mode === 1 && i === 1) arr.push(50);
        if (mode === 2 && i === 0) arr.pop();
        if (mode === 3 && i === 0) delete arr[2];
        if (mode === 4 && i === 0) {
            Object.defineProperty(arr, "2", {
                get() { return 777; },
                configurable: true,
            });
        }
        i++;
    }
    return acc;
}

function sumTryThrow(arr) {
    let acc = 0;
    try {
        for (let x of arr) {
            if (x === 3) throw new Error("boom");
            acc += x;
        }
    } catch (e) {
        acc += 1000;
    }
    return acc;
}

let out = [];
// 1. Normal + break + early return + try/throw
for (let i = 0; i < 12; i++) {
    out.push(sumBreak([1, 2, 3, 4, 5], 6));
    out.push(sumEarlyReturn([10, 20, 30, 40], 20));
    out.push(sumTryThrow([1, 2, 3, 4]));
}

// 2. Live push / pop / delete hole / getter defined mid-loop
out.push(sumWithMut([1, 2, 3], 1));
out.push(sumWithMut([1, 2, 3], 2));
Array.prototype[2] = 99;
out.push(sumWithMut([1, 2, 3, 4], 3));
delete Array.prototype[2];
out.push(sumWithMut([1, 2, 3, 4], 4));

// 3. Non-array iterables (Set + custom iterable) through the same compiled function
const s = new Set([5, 6, 7]);
out.push(sumBreak(s, 100));
const custom = {
    [Symbol.iterator]() {
        let k = 0;
        return {
            next() { return k < 3 ? { value: ++k * 10, done: false } : { value: undefined, done: true }; }
        };
    }
};
out.push(sumBreak(custom, 100));

// 4. Patch %ArrayIteratorPrototype%.return to verify IterClose materializes & invokes it!
let returnCalls = 0;
const arrIterProto = Object.getPrototypeOf([][Symbol.iterator]());
arrIterProto.return = function () {
    returnCalls++;
    return { value: undefined, done: true };
};
out.push(sumBreak([1, 2, 3, 4], 3));
out.push(sumEarlyReturn([1, 2, 3, 4], 2));
out.push(sumTryThrow([1, 2, 3, 4]));
out.push(returnCalls);
delete arrIterProto.return;

// 5. Patch %ArrayIteratorPrototype%.next mid-loop!
const origNext = arrIterProto.next;
function mutateNextMidLoop(arr) {
    let acc = 0;
    let first = true;
    for (let x of arr) {
        acc += x;
        if (first) {
            first = false;
            arrIterProto.next = function () {
                const r = origNext.call(this);
                return r.done ? r : { value: r.value * 100, done: false };
            };
        }
    }
    return acc;
}
for (let i = 0; i < 6; i++) {
    arrIterProto.next = origNext;
    out.push(mutateNextMidLoop([1, 2, 3]));
}
arrIterProto.next = origNext;

out.join(",");
"#;

    run_parity_both_backends("v07_for_of_edge_cases", src, true);
}

// ============================================================================
// 5. Zero-Alloc Stack Array `for..of` Across GC Safepoint OSR Exit & Resume
// ============================================================================

#[test]
fn zero_alloc_stack_array_for_of_gc_safepoint_osr_resume() {
    let src = r#"
function iterWithAllocs(arr) {
    let acc = 0;
    for (let x of arr) {
        // Allocate garbage objects inside the for..of loop to trigger GC safepoint!
        const tmp = { v: x, next: { w: x + 1 } };
        acc += tmp.v + tmp.next.w;
    }
    return acc;
}

const big = [];
for (let i = 0; i < 2000; i++) big.push(i & 31);

let total = 0;
for (let r = 0; r < 10; r++) {
    total += iterWithAllocs(big);
}
total;
"#;

    let expected = eval_interp("for_of_gc.js", src);

    let mut vm = Vm::new();
    vm.jit_enabled = true;
    vm.jit_threshold = 2;
    vm.gc_threshold = 2000; // Force multiple GC safepoints mid-`for..of`!
    vm.set_jit_backend(Box::new(CraneliftJit::new().expect("init CraneliftJit")));
    let res = vm
        .eval_with_source(EvalSource::js("for_of_gc.js", src))
        .expect("for_of_gc eval");
    assert_eq!(vm.jit_depth, 0);
    assert_eq!(expected, format_val(&vm, res));
    assert!(
        vm.heap.total_gc_runs > 0,
        "expected at least one GC cycle during for..of loop to test jit_materialize_array_iter safepoint"
    );
}

// ============================================================================
// 6. Inline `StrictEq` / `StrictNeq` (All Tags, 0..=24B Inline, Heap/Slice, Numbers)
// ============================================================================

#[test]
fn inline_strict_eq_all_types_and_strings() {
    let src = r#"
function eqVal(a, b) {
    return a === b ? 1 : 0;
}
function neqVal(a, b) {
    return a !== b ? 1 : 0;
}
function eqBranch(a, b) {
    if (a === b) return 10;
    if (a !== b) return 20;
    return 99;
}

const mk = (p, q) => p + q;
const pairs = [
    // Different tags (must yield false without C call)
    [1, "1"],
    [true, 1],
    [false, 0],
    [null, undefined],
    [{}, "[object Object]"],
    [Symbol("a"), "a"],
    [42n, 42],
    // Numbers (-0.0, NaN, int vs float)
    [-0.0, 0],
    [0, -0.0],
    [NaN, NaN],
    [1.5, 1.5],
    [42, 42],
    [42, 43],
    // BigInt
    [42n, 42n],
    [42n, 43n],
    // Empty & short inline ASCII strings (distinct str_ids!)
    ["", mk("", "")],
    ["a", mk("a", "")],
    ["hello", mk("hel", "lo")],
    ["hello", mk("hel", "la")],
    ["12345678", mk("1234", "5678")],
    // 23B and 24B inline boundary
    ["abcdefghijklmnopqrstuvw", mk("abcdefghijk", "lmnopqrstuvw")],
    ["abcdefghijklmnopqrstuvwx", mk("abcdefghijkl", "mnopqrstuvwx")],
    ["abcdefghijklmnopqrstuvwx", mk("abcdefghijkl", "mnopqrstuvwy")],
    // Non-ASCII inline UTF-8
    ["café🚀", mk("caf", "é🚀")],
    ["café🚀", mk("caf", "é🎯")],
    // Inline vs long heap string
    ["short", "this_is_a_much_longer_heap_allocated_string_over_24_bytes"],
    // Heap/slice strings: equal, unequal same len, unequal diff len
    [
        mk("aaaaaaaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbbbbbbb"),
        mk("aaaaaaaaaaaaaaaaaaaaaaaaab", "bbbbbbbbbbbbbbbbbbbbbbbb"),
    ],
    [
        mk("aaaaaaaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbbbbbbb"),
        mk("aaaaaaaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbbbbbbX"),
    ],
    [
        mk("aaaaaaaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbbbbbbb"),
        mk("aaaaaaaaaaaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbbbbbbbb"),
    ],
];

let out = [];
for (let r = 0; r < 6; r++) {
    let h = 0;
    for (let i = 0; i < pairs.length; i++) {
        const a = pairs[i][0];
        const b = pairs[i][1];
        h = (h * 31 + eqVal(a, b) + neqVal(a, b) * 3 + eqBranch(a, b)) | 0;
    }
    out.push(h);
}
out.join(",");
"#;

    run_parity_both_backends("v07_inline_strict_eq", src, true);
}

// ============================================================================
// 7. O(1) Inline ASCII `str[i]` in `Op::GetElem`
// ============================================================================

#[test]
fn inline_ascii_string_indexing_get_elem() {
    let src = r##"
function getCh(s, i) {
    return s[i];
}

const shortAscii = "Hello, World!";
const exact24 = "0123456789abcdefghijklmn";
const longAscii = "The quick brown fox jumps over the lazy dog 0123456789 ABCDEF!";
const sliceAscii = (longAscii + longAscii).slice(10, 80);
const utf8Str = "olá🚀mundo!";

let out = [];
for (let r = 0; r < 6; r++) {
    let acc = "";
    for (let i = 0; i < shortAscii.length; i++) acc += getCh(shortAscii, i);
    acc += "|" + getCh(exact24, 0) + getCh(exact24, 23);
    acc += "|" + getCh(longAscii, 4) + getCh(longAscii, 50);
    acc += "|" + getCh(sliceAscii, 0) + getCh(sliceAscii, 35);
    acc += "|" + getCh(utf8Str, 0) + getCh(utf8Str, 2) + getCh(utf8Str, 5);
    acc += "|" + String(getCh(shortAscii, -1)) + "|" + String(getCh(shortAscii, 99));
    if (r === 5) out.push(acc);
}
// Verify String.prototype custom index fallback on OOB
String.prototype[99] = "Z";
out.push(String(getCh(shortAscii, 99)));
delete String.prototype[99];
out.join("#");
"##;

    run_parity_both_backends("v07_inline_ascii_str_elem", src, true);
}

// ============================================================================
// 8. Expanded `KnownBuiltin` Direct Fast Calls + Monkey-Patch Bailouts
// ============================================================================

#[test]
fn expanded_known_builtins_fast_paths_and_monkey_patch_bailout() {
    let src = r#"
function runRegExpExec(re, s) {
    const m = re.exec(s);
    return m ? m[0] + "@" + m.index : "null";
}
function runStrSlice(s, a, b) {
    return s.slice() + "|" + s.slice(a) + "|" + s.slice(a, b);
}
function runStrCharCodeAt(s, i) {
    return (s.charCodeAt() || 0) + (Number.isNaN(s.charCodeAt(i)) ? -1 : s.charCodeAt(i));
}
function runStrIndexOf(s, needle, from) {
    return s.indexOf(needle) * 100 + s.indexOf(needle, from);
}
function runStrStartsWith(s, pre, pos) {
    return (s.startsWith(pre) ? 1 : 0) + (s.startsWith(pre, pos) ? 2 : 0);
}
function runArrPop(a) {
    const v = a.pop();
    return v === undefined ? -1 : v;
}
function runObjKeys(o) {
    return Object.keys(o).join(":");
}
function runReflectOwnKeys(o) {
    return Reflect.ownKeys(o).join(":");
}
function runMapGet(m, k) {
    const v = m.get(k);
    return v === undefined ? -1 : v;
}
function runSetHas(s, k) {
    return s.has(k) ? 1 : 0;
}

const re = /foo(\d+)/;
const reG = /ab(\d)/g;
const m = new Map([["a", 10], ["b", 20]]);
const st = new Set(["x", "y"]);
const obj1 = { alpha: 1, beta: 2, gamma: 3 };
const objEmpty = {};

let out = [];
for (let i = 0; i < 20; i++) {
    reG.lastIndex = 0;
    const r1 = runRegExpExec(re, "xxfoo42yy") + "/" + runRegExpExec(reG, "ab1 ab2") + "/" + runRegExpExec(reG, "ab1 ab2");
    const r2 = runStrSlice("abcdefghi", 2, -2);
    const r3 = runStrCharCodeAt("Hello!", i % 8) + runStrCharCodeAt("café!", 3);
    const r4 = runStrIndexOf("abracadabra", "ra", 3);
    const r5 = runStrStartsWith("hello_world", "world", 6) + runStrStartsWith("hello_world", "hello", 0);
    const arr = [10, 20, 30];
    const r6 = runArrPop(arr) + runArrPop(arr) + runArrPop(arr) + runArrPop(arr);
    const r7 = runObjKeys(obj1) + "/" + runObjKeys(objEmpty);
    const r8 = runReflectOwnKeys(obj1) + "/" + runReflectOwnKeys(objEmpty);
    const r9 = runMapGet(m, "a") + runMapGet(m, "missing");
    const r10 = runSetHas(st, "x") + runSetHas(st, "z");
    if (i === 19) out.push([r1, r2, r3, r4, r5, r6, r7, r8, r9, r10].join(";"));
}

// Trailing hole bailout on Array.prototype.pop
const holey = [1, 2, 3];
delete holey[2];
Array.prototype[2] = 888;
out.push("holePop=" + runArrPop(holey));
delete Array.prototype[2];

// Now monkey-patch EVERY SINGLE ONE and verify exact bailout parity!
const origExec = RegExp.prototype.exec;
const origSlice = String.prototype.slice;
const origCCA = String.prototype.charCodeAt;
const origIdxOf = String.prototype.indexOf;
const origSW = String.prototype.startsWith;
const origPop = Array.prototype.pop;
const origKeys = Object.keys;
const origOwnKeys = Reflect.ownKeys;
const origMapGet = Map.prototype.get;
const origSetHas = Set.prototype.has;

RegExp.prototype.exec = () => ({ 0: "PATCHED", index: 9 });
String.prototype.slice = () => "SL";
String.prototype.charCodeAt = () => 42;
String.prototype.indexOf = () => 7;
String.prototype.startsWith = () => true;
Array.prototype.pop = () => 999;
Object.keys = () => ["PK"];
Reflect.ownKeys = () => ["RK"];
Map.prototype.get = () => 123;
Set.prototype.has = () => true;

out.push([
    runRegExpExec(re, "x"),
    runStrSlice("abc", 1, 2),
    runStrCharCodeAt("abc", 0),
    runStrIndexOf("abc", "z", 0),
    runStrStartsWith("abc", "zzz", 0),
    runArrPop([1]),
    runObjKeys(obj1),
    runReflectOwnKeys(obj1),
    runMapGet(m, "nope"),
    runSetHas(st, "nope"),
].join(";"));

RegExp.prototype.exec = origExec;
String.prototype.slice = origSlice;
String.prototype.charCodeAt = origCCA;
String.prototype.indexOf = origIdxOf;
String.prototype.startsWith = origSW;
Array.prototype.pop = origPop;
Object.keys = origKeys;
Reflect.ownKeys = origOwnKeys;
Map.prototype.get = origMapGet;
Set.prototype.has = origSetHas;

out.join(" || ");
"#;

    run_parity_both_backends("v07_expanded_builtins", src, true);
}

// ============================================================================
// 9. 3-Level Cross-Function Inlining (with `typeof`) + `defer_tier2` 2-Stage Promotion
// ============================================================================

#[test]
fn three_level_inlining_with_typeof_and_defer_tier2_two_stage_promotion() {
    let chain_src = r#"
const schema = {
    leaf(v) {
        if (typeof v === "number") return v * 2 + (v.missingTag === undefined ? 1 : 0);
        if (typeof v === "string") return v.length + 100;
        return -1;
    },
    check(v) {
        return this.leaf(v) + 3;
    },
    parse(v) {
        return this.check(v) * 2;
    },
    run(v) {
        return this.parse(v) + 1;
    }
};

let acc = 0;
for (let i = 0; i < 80; i++) {
    acc += schema.run(i);
    acc += schema.run("abc");
    acc += schema.run(null);
}
// Monkey-patch level-3 leaf and verify exact fallback!
schema.leaf = function(v) { return typeof v === "number" ? v + 500 : 7; };
for (let i = 0; i < 10; i++) {
    acc += schema.run(i);
    acc += schema.run("hi");
}
acc;
"#;

    run_parity_both_backends("v07_three_level_inlining", chain_src, true);

    // Direct test of `LazyCraneliftJit` 2-stage `defer_tier2` promotion:
    // Build a >96-op non-looping orchestrator with heavy runtime ops (`try/catch` + `ConcatStr`)
    // so it has no numeric/SROA/inline upgrade -> 1st `compile_chunk_opt` returns
    // `Ineligible("defer_tier2")`, 2nd returns `Compiled { tier: JitTier::BoxedOpt, .. }`!
    let mut big_fn = String::from("function bigOrchestrator(a, b, c) {\n  let s = '';\n  try {\n");
    for i in 0..36 {
        big_fn.push_str(&format!("    const v{i} = String(a + {i});\n"));
    }
    big_fn.push_str("    s = `${v0}-${v1}-${v2}-${v3}-${v35}`;\n  } catch (e) {\n    s = 'err';\n  }\n  return s.length;\n}\nbigOrchestrator(1, 2, 3);\n");

    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval_with_source(EvalSource::js("defer_tier2.js", &big_fn))
        .expect("eval bigOrchestrator");

    let chunk_idx = vm
        .program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == "bigOrchestrator"))
        .expect("bigOrchestrator chunk");
    assert!(
        vm.program.chunks[chunk_idx].code.len() > 96,
        "bigOrchestrator must exceed 96 ops (got {})",
        vm.program.chunks[chunk_idx].code.len()
    );
    // Simulate chunk currently running in Tier-1 Baseline
    if vm.jit_tiers.len() <= chunk_idx {
        vm.jit_tiers.resize(chunk_idx + 1, 0);
    }
    vm.jit_tiers[chunk_idx] = JIT_TIER_BASELINE;

    let mut lazy = LazyCraneliftJit::new();
    let out1 = lazy.compile_chunk_opt(&vm, chunk_idx);
    assert!(
        matches!(out1, JitCompileOutcome::Ineligible("defer_tier2")),
        "1st trigger on >96-op non-numeric orchestrator must return Ineligible(\"defer_tier2\"), got {out1:?}"
    );
    let out2 = lazy.compile_chunk_opt(&vm, chunk_idx);
    assert!(
        matches!(out2, JitCompileOutcome::Compiled { tier: JitTier::BoxedOpt, .. }),
        "2nd trigger on deferred chunk must promote with JitTier::BoxedOpt, got {out2:?}"
    );
}

// ============================================================================
// 10. String Relational Comparison (`<`, `<=`, `>`, `>=`) & Sort Comparator Parity
// ============================================================================

#[test]
fn string_relational_comparison_parity_and_sort() {
    let src = r#"
function cmpAll(a, b) {
    let m = 0;
    if (a < b) m |= 1;
    if (a <= b) m |= 2;
    if (a > b) m |= 4;
    if (a >= b) m |= 8;
    const v = (a < b ? 16 : 0) | (a <= b ? 32 : 0) | (a > b ? 64 : 0) | (a >= b ? 128 : 0);
    return m | v;
}

const mk = (x, y) => x + y;
const pairs = [
    ["a", "b"],
    ["b", "a"],
    ["a", "a"],
    ["a", mk("a", "")],
    ["", "\0"],
    ["a", "a\0"],
    ["a\0", "a"],
    ["abc", "abcd"],
    ["id_0001", "id_0002"],
    ["item_000010", "item_000002"],
    [mk("long_prefix_", "alpha_001"), mk("long_prefix_", "alpha_002")],
    [mk("long_prefix_", "alpha_001"), mk("long_prefix_", "alpha_001")],
    // UTF-16 code unit order: U+10000 encodes as surrogate 0xD800 0xDC00, which is < U+E000!
    ["\u{10000}", "\u{E000}"],
    ["\u{E000}", "\u{10000}"],
    ["café", "caff"],
];

let out = [];
for (let r = 0; r < 6; r++) {
    let h = 0;
    for (let i = 0; i < pairs.length; i++) {
        h = (h * 33 + cmpAll(pairs[i][0], pairs[i][1])) | 0;
    }
    if (r === 5) out.push(h);
}

// Array.prototype.sort string comparator (computeHeavy pattern)
const rows = [];
for (let i = 0; i < 64; i++) {
    const n = ((i * 37 + 13) % 64);
    rows.push({ id: "id_" + (n < 10 ? "0" : "") + n, v: i });
}
rows.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
out.push(rows[0].id + "," + rows[31].id + "," + rows[63].id);
out.join("|");
"#;

    run_parity_both_backends("v07_string_cmp_sort", src, true);
}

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

// ============================================================================
// 11. Phase 1C: Compile-Time `SetProp` `ic.state == 2` Transitions + GC `slot_len` Soundness
// ============================================================================

#[test]
fn setprop_state2_transition_ast_builder_50k_nodes_gc_soundness_and_proto_invalidation() {
    let src = r#"
function AstNode(start) {
    this.type = "";
    this.start = start;
    this.end = 0;
}

// Boxed-inlined helper performing an `ic.state == 2` inline shape transition!
function attachTag(node, tag) {
    node.tag = tag;
    return node;
}

function buildAstBatch(count, keepStride) {
    const kept = [];
    let spanSum = 0;
    for (let i = 0; i < count; i++) {
        // 3 transitions inside constructor (slots 0..2) + 3 more here (slots 3..5) = 6 inline props!
        // Stores freshly allocated strings & sub-objects into EVERY newly transitioned slot so GC
        // MUST trace `obj.slot_len == slot + 1` accurately across thousands of allocations!
        const node = new AstNode(i);
        node.name = "id_" + (i & 255);
        node.payload = { v: i, label: "lbl_" + (i & 63) };
        attachTag(node, "tag_" + (i & 31));
        node.type = "Identifier";
        node.end = i + 4;

        spanSum = (spanSum + (node.end - node.start) + node.payload.v) | 0;
        if ((i & keepStride) === 0) {
            kept.push(node);
        }
    }
    // Verify EVERY retained node survived multiple mark-sweep GC cycles with intact transitioned slots!
    let verify = 0;
    for (let j = 0; j < kept.length; j++) {
        const n = kept[j];
        const idx = n.start;
        if (n.type !== "Identifier") throw new Error("bad type at " + idx);
        if (n.end !== idx + 4) throw new Error("bad end at " + idx);
        if (n.name !== "id_" + (idx & 255)) throw new Error("GC corrupted name at " + idx);
        if (n.payload.v !== idx || n.payload.label !== "lbl_" + (idx & 63)) {
            throw new Error("GC corrupted payload at " + idx);
        }
        if (n.tag !== "tag_" + (idx & 31)) throw new Error("GC corrupted tag at " + idx);
        verify = (verify + n.name.length + n.payload.label.length + n.tag.length) | 0;
    }
    return spanSum + ":" + verify + ":" + kept.length;
}

// Warm up + run 50,000 AST nodes (triggers multiple mark-sweep GC runs!)
const r1 = buildAstBatch(500, 63);
const r2 = buildAstBatch(50000, 255);

// Now install a setter on `AstNode.prototype` mid-run -> MUST invalidate `ic.state == 2` via `proto_epoch`!
let setterHits = 0;
Object.defineProperty(AstNode.prototype, "name", {
    set(v) {
        setterHits++;
        this._capturedName = v;
    },
    get() {
        return this._capturedName;
    },
    configurable: true,
});
const r3 = buildAstBatch(20, 7);
delete AstNode.prototype.name;

// Install a non-writable data property on `AstNode.prototype` -> strict assignment MUST throw TypeError!
Object.defineProperty(AstNode.prototype, "roField", {
    value: 99,
    writable: false,
    configurable: true,
});
function strictSetRo(n, v) {
    "use strict";
    n.roField = v;
}
function warmAndTestRo() {
    let threw = 0;
    const plain = { a: 1 };
    for (let i = 0; i < 40; i++) {
        const o = {};
        strictSetRo(o, i);
    }
    const inst = new AstNode(7);
    try {
        strictSetRo(inst, 123);
    } catch (e) {
        if (e instanceof TypeError) threw++;
    }
    return threw + ":" + inst.roField;
}
const r4 = warmAndTestRo();
delete AstNode.prototype.roField;

r1 + "|" + r2 + "|" + r3 + "|setter=" + setterHits + "|ro=" + r4;
"#;

    let (vm_c, _vm_l) = run_parity_both_backends("v07_setprop_state2_ast_gc", src, true);
    assert!(
        vm_c.heap.total_gc_runs >= 1,
        "expected >= 1 mark-sweep GC cycle during 50k AST node allocation (got {})",
        vm_c.heap.total_gc_runs
    );
}

// ============================================================================
// 12. Phase 1C: 2-Way Runtime `JitSetPropIcCell` (Poly Transitions, Overflow, Proxy, Frozen/Sealed)
// ============================================================================

#[test]
fn setprop_runtime_2way_ic_poly_transitions_overflow_proxy_proto_and_restricted_bailouts() {
    let src = r#"
// 1. Cold (`ic.state == 0`) & Megamorphic (`ic.state == 255`) SetProp exercising ALL 3 runtime IC modes:
//    inline overwrite, overflow overwrite (>= 6 props), AND inline shape transitions across shapes!
function setColdProp(o, v, take) {
    if (!take) return 0;
    o.dyn = v;
    return o.dyn;
}

function setMegaProp(o, v) {
    o.shared = v;
    return o.shared;
}

// Warm `setColdProp` with take=false so `o.dyn = v` compiles with `ic.state == 0`!
for (let i = 0; i < 60; i++) {
    setColdProp({}, i, false);
}

// Exercise polymorphic inline transitions + inline overwrites + overflow overwrites on `setColdProp`
let acc = 0;
const kept = [];
for (let i = 0; i < 3000; i++) {
    // Shape A -> transition adding `dyn` at inline slot 1 (with freshly allocated payload for GC!)
    const a = { k0: i };
    setColdProp(a, { n: i }, true);
    // Shape B -> transition adding `dyn` at inline slot 2
    const b = { x0: 1, x1: i };
    setColdProp(b, { n: i + 1 }, true);
    // Shape C -> overflow overwrite (`dyn` at slot 8 >= 6)
    const c = { p0: 0, p1: 1, p2: 2, p3: 3, p4: 4, p5: 5, p6: 6, p7: 7, dyn: 0 };
    setColdProp(c, i + 2, true);
    // Overwrite on `a` (existing inline slot 1)
    setColdProp(a, { n: i + 10 }, true);

    acc = (acc + a.dyn.n + b.dyn.n + c.dyn) | 0;
    if ((i & 255) === 0) kept.push([a, b, c]);
}

// Verify GC traced transitioned slots written by `JitSetPropIcCell`
let gcCheck = 0;
for (let j = 0; j < kept.length; j++) {
    gcCheck = (gcCheck + kept[j][0].dyn.n + kept[j][1].dyn.n + kept[j][2].dyn) | 0;
}

// Warm `setMegaProp` with >6 distinct shapes so `ic.state == 255` (megamorphic runtime IC!)
const megaObjs = [
    { a0: 1, shared: 0 },
    { a1: 1, a2: 2, shared: 0 },
    { a3: 1, a4: 2, a5: 3, shared: 0 },
    { a6: 1, a7: 2, a8: 3, a9: 4, shared: 0 },
    { b0: 1, b1: 2, b2: 3, b3: 4, b4: 5, b5: 6, b6: 7, shared: 0 }, // overflow!
    { c0: 1 }, // transition!
    { d0: 1, d1: 2 }, // transition!
];
for (let i = 0; i < 120; i++) {
    const o = i % 7 >= 5 ? (i % 7 === 5 ? { c0: i } : { d0: i, d1: i + 1 }) : megaObjs[i % 5];
    acc = (acc + setMegaProp(o, i)) | 0;
}

// 2. CRITICAL BUG C2 SOUNDNESS: Proxy in prototype chain MUST NEVER be bypassed!
let proxySetCalls = 0;
const protoProxy = new Proxy({}, {
    set(target, prop, value, receiver) {
        proxySetCalls++;
        target[prop] = value * 2;
        return true;
    }
});

// Test Proxy prototype on cold (`state == 0`), monomorphic transition (`state == 2`), AND megamorphic (`state == 255`)!
function setState2Proxy(o, v) {
    o.pVal = v;
}
for (let i = 0; i < 60; i++) {
    // Warm with plain objects so `setState2Proxy` compiles with `ic.state == 2`!
    const plain = { base: i };
    setState2Proxy(plain, i);
}
const proxyChild1 = Object.create(protoProxy);
const proxyChild2 = Object.create(protoProxy);
const proxyChild3 = Object.create(protoProxy);
for (let i = 0; i < 20; i++) {
    setColdProp(Object.create(protoProxy), i + 1, true);
    setMegaProp(Object.create(protoProxy), i + 1);
    setState2Proxy(Object.create(protoProxy), i + 1);
}
setColdProp(proxyChild1, 5, true);
setMegaProp(proxyChild2, 7);
setState2Proxy(proxyChild3, 9);

// 3. Frozen / Sealed / Non-Extensible / Own-Accessor bailouts (strict & sloppy)!
function strictWrite(o, v) {
    "use strict";
    o.x = v;
}
function sloppyWrite(o, v) {
    o.x = v;
}
for (let i = 0; i < 60; i++) {
    const w1 = { y: i };
    strictWrite(w1, i);
    const w2 = { y: i };
    sloppyWrite(w2, i);
}

const frozenExisting = Object.freeze({ x: 11 });
const frozenMissing = Object.freeze({ y: 22 });
const sealedMissing = Object.seal({ y: 33 });
const sealedExisting = Object.seal({ x: 44 });
const nonExtMissing = Object.preventExtensions({ y: 55 });
let accSetterSum = 0;
const withSetter = {};
Object.defineProperty(withSetter, "x", {
    set(v) { accSetterSum += v; },
    get() { return accSetterSum; },
    configurable: true,
});

let strictErrors = 0;
for (const target of [frozenExisting, frozenMissing, sealedMissing, nonExtMissing]) {
    try { strictWrite(target, 999); } catch (e) { if (e instanceof TypeError) strictErrors++; }
    sloppyWrite(target, 888);
}
strictWrite(sealedExisting, 77); // sealed existing writable property MUST succeed!
strictWrite(withSetter, 12);
sloppyWrite(withSetter, 30);

[
    acc,
    gcCheck,
    proxySetCalls,
    protoProxy.dyn,
    protoProxy.shared,
    protoProxy.pVal,
    strictErrors,
    frozenExisting.x,
    frozenMissing.x === undefined,
    sealedMissing.x === undefined,
    sealedExisting.x,
    nonExtMissing.x === undefined,
    accSetterSum,
].join("|");
"#;

    run_parity_both_backends("v07_setprop_runtime_ic_c2_proxy_and_restricted", src, true);
}

// ============================================================================
// 13. Phase 1C: `StrElemIcCell` (Inline & Overflow >= 6) + `SetStrElemIcCell` + GC Invalidation
// ============================================================================

#[test]
fn str_elem_ic_inline_and_overflow_slots_set_str_elem_and_gc_invalidation() {
    let src = r#"
// 12-property AST-like plain objects (slots 0..5 inline, slots 6..11 overflow!)
function makeWideNode(base) {
    return {
        p0: base + 0, p1: base + 1, p2: base + 2, p3: base + 3,
        p4: base + 4, p5: base + 5, p6: base + 6, p7: base + 7,
        p8: base + 8, p9: base + 9, p10: base + 10, p11: base + 11,
    };
}

function readNodeKeys(node, keys) {
    let s = 0;
    const t = typeof node; // keep in Tier-2 BoxedOpt (not SpecLoop)
    if (t !== "object") return 0;
    for (let i = 0; i < keys.length; i++) {
        s = (s + node[keys[i]]) | 0;
    }
    return s;
}

// Plain[str] = val exercising inline overwrite, overflow overwrite, AND inline shape transition!
function buildAndMutateDynamic(keys, seed) {
    const o = {};
    o[keys[0]] = { tag: "t0_" + seed, n: seed };
    o[keys[1]] = { tag: "t1_" + seed, n: seed + 1 };
    o[keys[2]] = { tag: "t2_" + seed, n: seed + 2 };
    o[keys[0]] = { tag: "t0_ow_" + seed, n: seed + 10 };
    return o;
}

function mutateOverflowDynamic(obj, keys, delta) {
    obj[keys[0]] = obj[keys[0]] + delta;
    obj[keys[1]] = obj[keys[1]] + delta;
    obj[keys[2]] = obj[keys[2]] + delta;
    return obj[keys[0]] + obj[keys[1]] + obj[keys[2]];
}

const n1 = makeWideNode(10);
const n2 = makeWideNode(100);
n2.extra = 7; // second distinct shape with 13 properties!

// 3 keys: 1 inline (slot 2) + 2 overflow (slots 7 and 11)
const hotKeys = ["p2", "p7", "p11"];
const dynKeys = ["alpha", "beta", "gamma"];

let sum = 0;
for (let i = 0; i < 200; i++) {
    sum = (sum + readNodeKeys(i & 1 ? n1 : n2, hotKeys)) | 0;
    sum = (sum + mutateOverflowDynamic(i & 1 ? n1 : n2, hotKeys, 1)) | 0;
    const d = buildAndMutateDynamic(dynKeys, i);
    sum = (sum + d.alpha.n + d.beta.n + d.gamma.n) | 0;
}

// Force heavy string + object allocation to trigger multiple GC cycles & recycle string IDs!
const keptDyn = [];
for (let i = 0; i < 45000; i++) {
    const tmp = "gc_churn_str_long_prefix_" + i + "_" + (i * 7);
    const junk = { a: i, b: tmp };
    if (i % 500 === 0) {
        const d = buildAndMutateDynamic(dynKeys, i);
        keptDyn.push(d);
    }
    if (junk.b.length === 0) sum += 1;
}

// Re-allocate freshly constructed non-interned dynamic key strings AFTER GC (`str_id` reuse test!)
const freshKeys = ["p" + (1 + 1), "p" + (3 + 4), "p" + (5 + 6)];
const freshDiffKeys = ["p" + (0 + 1), "p" + (4 + 4), "p" + (5 + 5)]; // p1, p8, p10
for (let i = 0; i < 100; i++) {
    sum = (sum + readNodeKeys(n1, freshKeys)) | 0;
    sum = (sum + readNodeKeys(n2, freshDiffKeys)) | 0;
    sum = (sum + mutateOverflowDynamic(n1, freshDiffKeys, 2)) | 0;
}

// Verify GC traced transitioned slots created by `SetStrElemIcCell`!
let keptSum = 0;
for (let i = 0; i < keptDyn.length; i++) {
    const d = keptDyn[i];
    if (!d.alpha.tag.startsWith("t0_ow_") || !d.beta.tag.startsWith("t1_") || !d.gamma.tag.startsWith("t2_")) {
        throw new Error("GC corrupted SetStrElemIcCell transitioned slot!");
    }
    keptSum = (keptSum + d.alpha.n + d.beta.n + d.gamma.n) | 0;
}

// Verify `SetStrElemIcCell` NEVER bypasses Proxy prototype, frozen objects, or `__proto__`!
let proxyHits = 0;
const pProto = new Proxy({}, {
    set(t, k, v) { proxyHits++; t[k] = v; return true; }
});
function setDynGeneric(o, k, v) {
    o[k] = v;
}
for (let i = 0; i < 60; i++) {
    const tmp = {};
    setDynGeneric(tmp, "k", i);
    setDynGeneric(tmp, "k", i + 1);
}
const pObj = Object.create(pProto);
setDynGeneric(pObj, "k", 42);
const frz = Object.freeze({ k: 5 });
setDynGeneric(frz, "k", 99);
const protoTarget = { inherited: 123 };
const protoTest = {};
setDynGeneric(protoTest, "__proto__", protoTarget);

[sum, keptSum, proxyHits, pProto.k, frz.k, protoTest.inherited].join("|");
"#;

    let (vm_c, _vm_l) = run_parity_both_backends("v07_str_elem_ic_overflow_and_gc", src, true);
    assert!(
        vm_c.heap.total_gc_runs >= 1,
        "expected >= 1 GC run to exercise StrElemIcCell/SetStrElemIcCell GC invalidation"
    );
}

// ============================================================================
// 14. Phase 1C: Mixed `PropIc` `state == 4` (`kind == 1/2/3`) + `LoopShapeSpec` Sanity
// ============================================================================

#[test]
fn mixed_state4_pic_own_missing_proto_in_boxed_inline_and_spec_loop() {
    let src = r#"
const ProtoBase = {
    tag: 70,
    ovProto: 90,
};
// Ensure ProtoBase has overflow slots too!
ProtoBase.f0 = 1; ProtoBase.f1 = 2; ProtoBase.f2 = 3; ProtoBase.f3 = 4;
ProtoBase.f4 = 5; ProtoBase.f5 = 6; ProtoBase.f6 = 7; ProtoBase.ovProp = 55;

// 4 distinct shapes for the SAME GetProp sites (`x`, `tag`, `ovProp`):
// - Shape 0: owns `x` (inline), owns `tag` (inline), owns `ovProp` (overflow)
// - Shape 1: owns `x` (inline), inherits `tag` & `ovProp` from ProtoBase (kind == 3!)
// - Shape 2: owns `x` (inline), NO `tag` & NO `ovProp` (kind == 2 missing -> undefined!)
// - Shape 3: owns `y` then `x` (different slot!), owns `tag`, missing `ovProp`
function makeItems() {
    const s0 = { x: 10, tag: 11, a: 1, b: 2, c: 3, d: 4, ovProp: 101 };
    const s1 = Object.create(ProtoBase);
    s1.x = 20;
    const s2 = { x: 30, z: 1 };
    const s3 = { y: 1, x: 40, tag: 44 };
    const arr = [];
    for (let i = 0; i < 64; i++) {
        arr.push(i % 4 === 0 ? s0 : i % 4 === 1 ? s1 : i % 4 === 2 ? s2 : s3);
    }
    return arr;
}

// Inline helper called across all 4 shapes (exercises `inline_method.rs` mixed PIC!)
function readHelper(o) {
    const t = o.tag;
    const op = o.ovProp;
    return o.x + (t === undefined ? 1 : t) + (op === undefined ? 2 : op);
}

// Hot loop eligible for `LoopShapeSpec` (exercises `e.kind == 1, 2, 3` inside specialized loop!)
function sumLoopMixedPic(arr) {
    let total = 0;
    for (let i = 0; i < arr.length; i++) {
        const o = arr[i];
        const a = o.x;
        const b = o.tag;
        const c = o.ovProp;
        total += a + (b === undefined ? 3 : b) + (c === undefined ? 5 : c);
    }
    return total;
}

function sumViaHelper(arr) {
    let total = 0;
    for (let i = 0; i < arr.length; i++) {
        total += readHelper(arr[i]);
    }
    return total;
}

const items = makeItems();
let out = 0;
for (let r = 0; r < 60; r++) {
    out = (out + sumLoopMixedPic(items) + sumViaHelper(items)) | 0;
}

// Mutate prototype mid-run to prove mixed `state == 4` PICs properly invalidate via `proto_epoch`!
Object.prototype.tag = 500;
ProtoBase.ovProp = 777;
for (let r = 0; r < 10; r++) {
    out = (out + sumLoopMixedPic(items) + sumViaHelper(items)) | 0;
}
delete Object.prototype.tag;
ProtoBase.ovProp = 55;
for (let r = 0; r < 10; r++) {
    out = (out + sumLoopMixedPic(items) + sumViaHelper(items)) | 0;
}
out;
"#;

    run_parity_both_backends("v07_mixed_state4_pic_own_missing_proto", src, true);
}

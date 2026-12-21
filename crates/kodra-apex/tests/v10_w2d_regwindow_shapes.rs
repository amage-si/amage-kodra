//! Wave-2D Verification Suite (`kodra-apex::loop_compiler`):
//! 1. CFG reaching-definitions `for..of` (`Array` + `Set` + 1-deep `Generator`) with 0 `alloc_iter`
//!    allocations, tombstones, `break`/`finally` `.return()`, and prototype monkey-patching.
//! 2. 6-instruction strip-mined `FastIntArrayLoop` (`03_sieve_primes`: fill, mark, sum) +
//!    adversarial bailouts (non-array, OOB, frozen/sealed, sparse, float, i32 overflow, neg/zero step).
//! 3. 2..3-way Receiver Shape-Splitting Monomorphic Diamond (`06_shapes_polymorphic`) +
//!    4th shape fallback, own accessor (`FLAG_HAS_OWN_META`), prototype mutation, and `Proxy`.
//! 4. Local SROA (`{ value, issues }` in `L5_zod`) with 0 heap allocs on valid path + lazy
//!    materialization on cold error escape (including `SetProp` mutations).
//! 5. Non-escaping `VirtualMatch` (`re.exec(line)` spans fusion for `08_regexp_log_parser`) +
//!    0 match-array allocs, `Number(m[k])`, `m[k].length`, optional/OOB caps, non-ASCII & monkey-patch.
//! 6. `LastDef` register forwarding + generalized `UnboxedI32` (`<=`, `i--`, `i += 2`) +
//!    unboxed `Math.floor(x / C)` / `Math.floor(x * C)` fusion + word-2-first short-string `!==` +
//!    `PureNative` CSE preservation monkey-patch soundness + 800-op caller inlining (`$ZodObjectJIT`).

use kodra_apex::ApexBackend;
use kodra_vm::Vm;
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

fn assert_apex_matches_interp(code: &str) -> String {
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    let out_i = eval_str(&mut vm_i, code);
    let out_a = eval_str(&mut vm_a, code);
    assert_eq!(out_a, out_i, "Kodra Apex must match Interpreter bit-for-bit");
    out_a
}

// ============================================================================
// 1. CFG Reaching-Definitions `for..of` (`Array` + `Set` + 1-Deep `Generator`)
// ============================================================================

#[test]
fn w2d_cfg_for_of_array_set_generator_zero_alloc_and_parity() {
    let setup = r#"
function* rangeGen(n) {
  for (let i = 1; i <= n; i++) {
    yield i * 3;
  }
}

// Zod-style function with temporaries before, between, and after multiple `for..of` loops
// so bytecode register reuse occurs across loops (unlocked by CFG reaching-definitions!).
function sumAll(arr, setObj, genN) {
  let pre = arr.length + 1;
  let total = pre;
  for (let x of arr) {
    total += x;
  }
  let mid = (total & 255) + 7;
  total += mid;
  for (let y of setObj) {
    total += y;
  }
  let post = (total & 63) + 1;
  for (let z of rangeGen(genN)) {
    total += z;
  }
  return total + post;
}

const arr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const s = new Set([10, 20, 30, 40, 50, 60]);
s.delete(20);
s.delete(50);
s.add(70);

// Warm up into Apex JIT
for (let k = 0; k < 20; k++) {
  sumAll(arr, s, 12);
}
"#;

    let hot = r#"
let acc = 0;
for (let k = 0; k < 200; k++) {
  acc += sumAll(arr, s, 12);
}
acc
"#;

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, setup);
    let out_i = eval_str(&mut vm_i, hot);

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, setup);
    let iters_before = vm_a.heap.iters.len();
    let out_a = eval_str(&mut vm_a, hot);
    let iters_after = vm_a.heap.iters.len();

    assert_eq!(out_a, out_i);
    assert_eq!(
        iters_after, iters_before,
        "Array + Set + Generator `for..of` hot loop must allocate 0 `Heap::iters` entries (before={iters_before}, after={iters_after})"
    );
}

#[test]
fn w2d_cfg_for_of_adversarial_monkeypatch_and_break_finally() {
    let code = r#"
let closedCount = 0;
function* guardedGen() {
  try {
    yield 10;
    yield 20;
    yield 30;
  } finally {
    closedCount++;
  }
}

function takeTwo(genFactory) {
  let s = 0;
  for (let v of genFactory()) {
    s += v;
    if (v === 20) break;
  }
  return s;
}

let genAcc = 0;
for (let i = 0; i < 30; i++) {
  genAcc += takeTwo(guardedGen);
}

// Set iteration + live mutation + prototype monkey-patch mid-execution
function sumSet(st) {
  let acc = 0;
  for (let v of st) acc += v;
  return acc;
}
const st = new Set([1, 2, 3, 4]);
let setAcc = 0;
for (let i = 0; i < 30; i++) setAcc += sumSet(st);

const origSetIter = Set.prototype[Symbol.iterator];
Set.prototype[Symbol.iterator] = function() {
  let i = 0;
  const vals = [100, 200];
  return {
    next() {
      return i < vals.length ? { value: vals[i++], done: false } : { value: undefined, done: true };
    }
  };
};
let patchedSet = sumSet(st);
Set.prototype[Symbol.iterator] = origSetIter;
let restoredSet = sumSet(st);

// Array prototype monkey-patch mid-execution
function sumArr(a) {
  let acc = 0;
  for (let v of a) acc += v;
  return acc;
}
const arr = [5, 6, 7];
let arrAcc = 0;
for (let i = 0; i < 30; i++) arrAcc += sumArr(arr);
const origArrIter = Array.prototype[Symbol.iterator];
Array.prototype[Symbol.iterator] = function() {
  let done = false;
  return { next() { if (!done) { done = true; return { value: 999, done: false }; } return { value: undefined, done: true }; } };
};
let patchedArr = sumArr(arr);
Array.prototype[Symbol.iterator] = origArrIter;
let restoredArr = sumArr(arr);

[genAcc, closedCount, setAcc, patchedSet, restoredSet, arrAcc, patchedArr, restoredArr].join(",")
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "900,30,300,300,10,540,999,18");
}

// ============================================================================
// 2. 6-Instruction Strip-Mined `FastIntArrayLoop` (`03_sieve_primes`)
// ============================================================================

#[test]
fn w2d_fast_int_array_loop_sieve_parity_and_speedup() {
    let core = r#"
function sieve(limit) {
  const flags = [];
  for (let i = 0; i <= limit; i++) {
    flags[i] = 1;
  }
  flags[0] = 0;
  flags[1] = 0;
  for (let p = 2; p * p <= limit; p++) {
    if (flags[p] === 1) {
      for (let m = p * p; m <= limit; m += p) {
        flags[m] = 0;
      }
    }
  }
  let count = 0;
  for (let i = 2; i <= limit; i++) {
    count += flags[i];
  }
  return count;
}
"#;
    let setup = format!("{core}\nsieve(2000);\nsieve(2000);\n");
    let hot = "sieve(80000) + '|' + sieve(50000)";

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, &setup);
    let t_i = Instant::now();
    let out_i = eval_str(&mut vm_i, hot);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, &setup);
    let t_a = Instant::now();
    let out_a = eval_str(&mut vm_a, hot);
    let dt_a = t_a.elapsed();

    assert_eq!(out_a, out_i);
    assert_eq!(out_a, "7837|5133");
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[W2D 03_sieve] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 5.0,
        "expected >= 5x steady-state speedup over interpreter on 03_sieve, got {speedup:.2}x"
    );
}

#[test]
fn w2d_fast_int_array_loop_adversarial_bailouts() {
    let code = r#"
function fillMark(arr, start, limit, step) {
  for (let m = start; m <= limit; m += step) {
    arr[m] = 0;
  }
  return arr[limit];
}

function sumRange(arr, start, limit) {
  let acc = 0;
  for (let i = start; i <= limit; i++) {
    acc += arr[i];
  }
  return acc;
}

// Warm both into Apex JIT on clean dense arrays
const warm = [];
for (let i = 0; i < 64; i++) warm.push(1);
for (let k = 0; k < 25; k++) {
  fillMark(warm, 2, 60, 2);
  sumRange(warm, 0, 60);
}

// 1. Non-array plain object
const obj = { 0: 10, 1: 20, 2: 30 };
const rObjSum = sumRange(obj, 0, 2);
fillMark(obj, 0, 2, 1);
const rObjAfter = obj[0] + obj[1] + obj[2];

// 2. Frozen array (sloppy mode ignores writes without mutating; strict mode throws TypeError!)
const frozen = Object.freeze([7, 8, 9, 10]);
fillMark(frozen, 0, 3, 1);
const rFrozen = frozen[0] + "," + frozen[3];

function strictFill(arr, limit) {
  "use strict";
  for (let i = 0; i <= limit; i++) arr[i] = 1;
}
for (let k = 0; k < 25; k++) strictFill([0, 0, 0], 2);
let strictThrew = false;
try {
  strictFill(frozen, 2);
} catch (e) {
  strictThrew = e instanceof TypeError;
}

// 3. Out-of-bounds grow starting at non-zero index (`m = 2`)
const shortArr = [9, 9];
fillMark(shortArr, 2, 5, 1);
const rGrow = shortArr.length + ":" + shortArr[0] + ":" + shortArr[5];

// 4. Out-of-bounds sum (`undefined` -> `NaN`)
const rOobSum = String(sumRange([1, 2], 0, 3));

// 5. Sparse array hole (`1 + undefined` -> `NaN`)
const sparse = [1, 2, 3, 4];
delete sparse[2];
const rSparse = String(sumRange(sparse, 0, 3));

// 6. Float element + i32 overflow in `SumInt`
const fltArr = [1, 2.5, 3, 4.25];
const rFlt = sumRange(fltArr, 0, 3);
const bigArr = [2000000000, 2000000000, 500000000];
const rBig = sumRange(bigArr, 0, 2);

// 7. Empty range (`start > limit`) and negative start
const negTest = [5, 6, 7];
const rEmpty = sumRange(negTest, 5, 2);

[rObjSum, rObjAfter, rFrozen, strictThrew, rGrow, rOobSum, rSparse, rFlt, rBig, rEmpty].join("|")
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "60|0|7,10|true|6:9:0|NaN|NaN|10.75|4500000000|0");
}

// ============================================================================
// 3. Receiver Shape-Splitting 2..3-Way Monomorphic Diamond (`06_shapes`)
// ============================================================================

#[test]
fn w2d_shape_split_3way_diamond_parity_and_speedup() {
    let full_src = include_str!("../../../benchmarks/06_shapes_polymorphic.js");
    let cutoff = full_src
        .find("const events = makeEvents(")
        .expect("benchmark 06 harness marker");
    let core = &full_src[..cutoff];

    let setup = format!(
        r#"{core}
const events = makeEvents(6000);
aggregatePolymorphic(events);
aggregatePolymorphic(events);
"#
    );
    let hot = r#"
let acc = 0;
for (let p = 0; p < 6; p++) {
  const r = aggregatePolymorphic(events);
  acc += r.gross + r.weighted + r.prioritySum + r.tenantFold + r.payments - r.refunds + r.usages;
}
Math.round(acc)
"#;

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, &setup);
    let t_i = Instant::now();
    let out_i = eval_str(&mut vm_i, hot);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, &setup);
    let t_a = Instant::now();
    let out_a = eval_str(&mut vm_a, hot);
    let dt_a = t_a.elapsed();

    assert_eq!(out_a, out_i);
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[W2D 06_shapes_split] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 4.0,
        "expected >= 4x steady-state speedup on 06_shapes_polymorphic, got {speedup:.2}x"
    );
}

#[test]
fn w2d_shape_split_adversarial_4th_shape_prototype_and_accessor() {
    let code = r#"
class A { constructor(x, y, z) { this.x = x; this.y = y; this.z = z; } }
class B { constructor(x, y, z) { this.y = y; this.x = x; this.z = z; } }
class C { constructor(x, y, z) { this.z = z; this.y = y; this.x = x; } }
A.prototype.bonus = 1;
B.prototype.bonus = 2;
C.prototype.bonus = 3;

function scan(items) {
  let sum = 0;
  for (let i = 0; i < items.length; i++) {
    const o = items[i];
    sum += o.x + o.y * 2 + o.z * 3 + o.bonus;
  }
  return sum;
}

const base = [];
for (let i = 0; i < 60; i++) {
  if (i % 3 === 0) base.push(new A(i, i + 1, i + 2));
  else if (i % 3 === 1) base.push(new B(i, i + 1, i + 2));
  else base.push(new C(i, i + 1, i + 2));
}
// Warm shape-split diamond with 3 dominant shapes
for (let k = 0; k < 25; k++) scan(base);
const rBase = scan(base);

// 4th unseen shape + own getter (`FLAG_HAS_OWN_META`) + Proxy
const fourth = { extra: 99, x: 10, y: 20, z: 30, bonus: 4 };
let getterCalls = 0;
const withGetter = new A(1, 2, 3);
Object.defineProperty(withGetter, "y", {
  get() { getterCalls++; return 50; }
});
const proxied = new Proxy(new B(4, 5, 6), {
  get(t, p) { return p === "z" ? 100 : t[p]; }
});

const rMixed = scan([base[0], fourth, withGetter, proxied]);

// Mutate prototype property mid-run (`ic_valid_epoch` invalidation!)
B.prototype.bonus = 1000;
const rAfterProto = scan(base);

[rBase, rMixed, getterCalls, rAfterProto].join("|")
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "11220|580|1|31180");
}

// ============================================================================
// 4. Local SROA (`{ value, issues }` in `L5_zod`)
// ============================================================================

#[test]
fn w2d_local_sroa_zero_alloc_hot_and_cold_escape_parity() {
    let setup = r#"
function validateItem(n, tag) {
  const payload = { value: n * 2, err: 0, tag: tag };
  if (n < 0) {
    payload.err = 1;
    return payload;
  }
  payload.value = payload.value + 3;
  return payload.value + payload.err;
}

function validateBatch(arr) {
  let acc = 0;
  for (let i = 0; i < arr.length; i++) {
    const r = validateItem(arr[i], "ok");
    acc += typeof r === "number" ? r : r.value - r.err * 100;
  }
  return acc;
}

const validData = [];
for (let i = 0; i < 200; i++) validData.push(i);
const mixedData = [1, 2, -5, 4, -1, 6];

// Warm up into Apex JIT
for (let k = 0; k < 25; k++) {
  validateItem(k, "ok");
  validateBatch(validData);
}
"#;

    let hot_valid = r#"
let s = 0;
for (let i = 0; i < 500; i++) {
  s += validateItem(i, "ok");
}
s
"#;

    let hot_escape = r#"
const bad = validateItem(-7, "bad_tag");
[bad.value, bad.err, bad.tag, validateBatch(mixedData)].join("|")
"#;

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, setup);
    let vi = eval_str(&mut vm_i, hot_valid);
    let ei = eval_str(&mut vm_i, hot_escape);

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, setup);
    let objs_0 = vm_a.heap.objects.len();
    let va = eval_str(&mut vm_a, hot_valid);
    let objs_1 = vm_a.heap.objects.len();
    let va2 = eval_str(&mut vm_a, hot_valid);
    let objs_2 = vm_a.heap.objects.len();
    let ea = eval_str(&mut vm_a, hot_escape);

    assert_eq!(va, vi);
    assert_eq!(va2, vi);
    assert_eq!(ea, ei);
    assert_eq!(ea, "-14|1|bad_tag|-174");
    // Each `eval(hot_valid)` allocates at most 1 script-wrapper closure, ZERO objects across 500 calls!
    assert!(
        objs_1 - objs_0 <= 1 && objs_2 - objs_1 <= 1,
        "Local SROA valid hot path must allocate 0 JsObjects per call (delta1={}, delta2={})",
        objs_1 - objs_0,
        objs_2 - objs_1
    );
}

// ============================================================================
// 5. Non-Escaping `VirtualMatch` (`08_regexp_log_parser` Spans Fusion)
// ============================================================================

#[test]
fn w2d_virtual_match_log_parser_parity_zero_alloc_and_speedup() {
    let core = r#"
const LINE_RE = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(\d+\.\d+\.\d+\.\d+)\s+"(GET|POST|PUT|DELETE)\s+(\/[^\s?]+)(\?[^\s"]+)?\s+HTTP\/2"\s+(\d{3})\s+(\d+)ms\s+uid=(u_\d+)$/;

function parseLogsFast(lines, passes) {
  let matched = 0;
  let errCount = 0;
  let totalLatency = 0;
  let lenSum = 0;
  for (let p = 0; p < passes; p++) {
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const m = LINE_RE.exec(line);
      if (m !== null) {
        matched++;
        const status = Number(m[6]);
        const latency = Number(m[7]);
        lenSum += m[0].length;
        totalLatency += latency;
        if (status >= 400) errCount++;
      }
    }
  }
  return matched + errCount * 17 + totalLatency + lenSum;
}

const LOGS = [];
const METHODS = ["GET", "POST", "PUT", "DELETE"];
const STATUSES = [200, 200, 201, 400, 404, 500];
for (let i = 0; i < 1500; i++) {
  if (i % 25 === 0) {
    LOGS.push("MALFORMED LINE " + i);
  } else {
    LOGS.push(
      "2026-12-14T12:00:01Z 10.0.1." + (i % 250) +
      ' "' + METHODS[i % 4] + ' /api/v1/orders?t=' + (i % 10) + ' HTTP/2" ' +
      STATUSES[i % 6] + " " + ((i * 13) % 500 + 1) + "ms uid=u_" + i
    );
  }
}
parseLogsFast(LOGS.slice(0, 60), 1);
parseLogsFast(LOGS.slice(0, 60), 1);
"#;

    let hot = "parseLogsFast(LOGS, 3)";

    let mut vm_i = make_vm_interp();
    eval_str(&mut vm_i, core);
    let t_i = Instant::now();
    let out_i = eval_str(&mut vm_i, hot);
    let dt_i = t_i.elapsed();

    let mut vm_a = make_vm_apex();
    eval_str(&mut vm_a, core);
    let objs_before = vm_a.heap.objects.len();
    let t_a = Instant::now();
    let out_a = eval_str(&mut vm_a, hot);
    let dt_a = t_a.elapsed();
    let objs_after = vm_a.heap.objects.len();

    assert_eq!(out_a, out_i);
    // At most 1 script-wrapper closure for `eval(hot)` — ZERO match arrays across 4,320 matches!
    assert!(
        objs_after - objs_before <= 1,
        "VirtualMatch steady-state loop must allocate 0 match JsObjects (before={objs_before}, after={objs_after})"
    );
    let speedup = dt_i.as_secs_f64() / dt_a.as_secs_f64().max(1e-9);
    eprintln!(
        "[W2D 08_regexp_vmatch] interp={:.2}ms apex={:.2}ms speedup={:.2}x",
        dt_i.as_secs_f64() * 1e3,
        dt_a.as_secs_f64() * 1e3,
        speedup
    );
    assert!(
        speedup > 2.0,
        "expected >= 2x steady-state speedup on VirtualMatch log parser, got {speedup:.2}x"
    );
}

#[test]
fn w2d_virtual_match_adversarial_null_optional_monkeypatch() {
    let code = r#"
const RE = /^([a-z]+)(?::(\d+))?\s+(\d+)$/;

function scanLines(lines) {
  let sum = 0;
  let nanCount = 0;
  let tagSum = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = RE.exec(lines[i]);
    if (!m) continue;
    const optNum = Number(m[2]);
    if (optNum !== optNum) nanCount++;
    else sum += optNum;
    sum += Number(m[3]);
    tagSum += m[1].length;
    const tagStr = m[1];
    if (tagStr === "alpha") tagSum += 100;
  }
  return sum + "|" + nanCount + "|" + tagSum;
}

const sample = ["alpha:10 20", "beta 30", "NOPE", "gamma:5 15"];
for (let k = 0; k < 20; k++) scanLines(sample);
const rNormal = scanLines(sample);

// Non-ASCII line hits `jit_regexp_exec_spans_fast == -2` fallback cleanly
const rUnicode = scanLines(["café 42", "alpha:2 3"]);

// Monkey-patched `Number`
const origNumber = globalThis.Number;
globalThis.Number = function(x) { return x === undefined ? 777 : origNumber(x) * 2; };
const rPatchedNum = scanLines(["alpha:10 20", "beta 30"]);
globalThis.Number = origNumber;

// Monkey-patched `RegExp.prototype.exec`
const origExec = RegExp.prototype.exec;
RegExp.prototype.exec = function() { return ["fake", "alpha", "1", "2"]; };
const rPatchedExec = scanLines(["anything"]);
RegExp.prototype.exec = origExec;

[rNormal, rUnicode, rPatchedNum, rPatchedExec].join(";")
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "80|1|114;5|0|105;897|0|109;3|0|105");
}

// ============================================================================
// 6. `Math.floor(x/C)` Fusion + Short-String `!==` + `UnboxedI32` + `PureNative` CSE + 800-Op Inline
// ============================================================================

#[test]
fn w2d_math_floor_div_mul_fusion_and_edge_cases() {
    let code = r#"
function calcDiv(a, b) {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    s = Math.floor((a + i) / b);
  }
  return s;
}
function calcMul(a, b) {
  return Math.floor(a * b);
}

for (let k = 0; k < 30; k++) {
  calcDiv(k * 1000, 10000);
  calcMul(k * 17, 0.5);
}

const r1 = calcDiv(12345, 100);
const rNeg = calcDiv(-7, 2);
const rMul = calcMul(19, 0.5);
const rNegZero = Object.is(calcMul(-0, 1), -0);
const rNan = String(calcMul(NaN, 0.5));
const rInf = String(calcDiv(10, 0));

let voCalls = 0;
const customObj = { valueOf() { voCalls++; return 25; } };
const rVo = calcMul(customObj, 0.5);

// Monkey-patch `Math.floor`
const origFloor = Math.floor;
Math.floor = function(x) { return x + 1000; };
const rPatched = calcMul(10, 0.5);
Math.floor = origFloor;
const rRestored = calcMul(19, 0.5);

[r1, rNeg, rMul, rNegZero, rNan, rInf, rVo, voCalls, rPatched, rRestored].join("|")
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "123|-2|9|true|NaN|Infinity|12|1|1005|9");
}

#[test]
fn w2d_fast_short_string_neq_and_unboxed_i32_dec_stride() {
    let code = r#"
function classify(tokens) {
  let score = 0;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === "heading") score += 1;
    else if (t === "paragraph") score += 2;
    else if (t === "blockquote") score += 3;
    else if (t === "code") score += 4;
    else if (t === "list_item") score += 5;
    else if (t === "123456789012345678901234") score += 6; // exact 24B inline ASCII
    else if (t === "123456789012345678901235") score += 7; // 24B inline differs in word 2
    else if (t === "123456789012345678901234567890") score += 8; // 30B heap string
    else if (t === "123456789012345678901234567891") score += 9; // 30B heap differs at end
    else score += 100;
  }
  return score;
}

// Build non-interned dynamic strings so `sid1 !== sid2` hits the inline/heap compare path!
const mk = (a, b) => a + b;
const toks = [
  mk("head", "ing"),
  mk("para", "graph"),
  mk("block", "quote"),
  mk("co", "de"),
  mk("list_", "item"),
  mk("123456789012", "345678901234"),
  mk("123456789012", "345678901235"),
  mk("123456789012345", "678901234567890"),
  mk("123456789012345", "678901234567891"),
  mk("un", "known"),
  mk("café_1234567890123", "4567890"),
];
let strRes = 0;
for (let k = 0; k < 30; k++) strRes = classify(toks);

// Generalized UnboxedI32: `<=` bound, countdown `i--`, and strided `i += 2`!
function unboxedLoops() {
  let a = 0;
  for (let i = 0; i <= 200; i++) a = (a + i) | 0;
  let b = 0;
  for (let j = 200; j >= 0; j--) b = (b + j) | 0;
  let c = 0;
  for (let k = 0; k < 200; k += 2) c = (c + k) | 0;
  return a + "|" + b + "|" + c;
}
let loopRes = "";
for (let r = 0; r < 25; r++) loopRes = unboxedLoops();

strRes + ";" + loopRes
"#;

    let out = assert_apex_matches_interp(code);
    assert_eq!(out, "245;20100|20100|9900");
}

#[test]
fn w2d_pure_native_cse_monkeypatch_soundness() {
    let code = r#"
class Ledger {
  constructor() {
    this.tenants = new Map([["t1", { feeBps: 200 }], ["t2", { feeBps: 100 }]]);
    this.base = 10;
  }
  run(entries) {
    let sum = 0;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      const pre = e.a + e.b;
      const cfg = this.tenants.get(e.t);
      const post = e.a + e.b + (cfg ? cfg.feeBps : 0) + this.base;
      sum += pre + post;
    }
    return sum;
  }
}

const l = new Ledger();
const entries = [];
for (let i = 0; i < 40; i++) entries.push({ t: i % 2 === 0 ? "t1" : "t2", a: i, b: i + 1 });
for (let k = 0; k < 25; k++) l.run(entries);
const rNormal = l.run(entries);

// Monkey-patch `Map.prototype.get` to a JS closure that mutates the entry's property & shape!
const origGet = Map.prototype.get;
Map.prototype.get = function(k) {
  entries[0].a = 9999;
  entries[0].extra = 1;
  return origGet.call(this, k);
};
const rPatched = l.run(entries);
Map.prototype.get = origGet;

rNormal + "|" + rPatched
"#;

    let _ = assert_apex_matches_interp(code);
}

#[test]
fn w2d_large_caller_800_ops_inline_parity() {
    // Generate a ~300+ op caller (`> 220` legacy cap, `<= 800` `MAX_CALLER_OPS_V10`) calling hot leaf helpers!
    let mut fields = String::new();
    for i in 0..32 {
        fields.push_str(&format!(
            "acc += leaf(obj.f{i}, {i});\n"
        ));
    }
    let code = format!(
        r#"
function leaf(v, k) {{
  return (v * 3 + k) | 0;
}}
function bigValidator(obj) {{
  let acc = 0;
  for (let pass = 0; pass < 4; pass++) {{
    {fields}
  }}
  return acc;
}}
const sample = {{}};
for (let i = 0; i < 32; i++) sample["f" + i] = i + 1;
let out = 0;
for (let r = 0; r < 25; r++) out = bigValidator(sample);
out
"#
    );

    let out = assert_apex_matches_interp(&code);
    // sum_{i=0..31} (3*(i+1) + i) = sum (4i + 3) = 4*496 + 96 = 2080; * 4 passes = 8320
    assert_eq!(out, "8320");
}

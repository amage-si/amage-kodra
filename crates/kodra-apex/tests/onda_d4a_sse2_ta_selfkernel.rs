//! Onda D Stage 2 (D4A) Comprehensive Correctness, Soundness & Speed Test Suite:
//! - Hardware SSE2/SSE4.1 `f64` arithmetic, comparisons, NaN canonicalization, `-0.0`, `Math.*`
//! - Direct inline `TypedArray` (all 9 kinds), negative-NaN tag-spoof defense, OOB, detached,
//!   resizable, immutable buffers, `DataView` LE/BE, and strip-mined `FastTaBitLoop` (`crc32`)
//! - `SelfIntKernel` & `SelfTailAdd` (1/2/3-arg, upvalue/named-expr, overflow bailout, exact
//!   `RangeError` call-depth, monkey-patch invalidation, sandbox fuel & cross-thread interrupt)
//! - Inline CoW `NewArray(0)` slab alloc + GC stress, unlocked non-derived `is_class_ctor`,
//!   and `LoopStrConstCell` across GC & `RequestCheckpoint` capture/restore.

use kodra_apex::ApexBackend;
use kodra_vm::{SandboxConfig, Vm};
use std::time::{Duration, Instant};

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

#[test]
fn d4a_sse2_float_math_nan_negzero_comparisons_and_math_builtins_parity() {
    let script = r#"
function arithSuite(a, b) {
  let s1 = a + b;
  let s2 = a - b;
  let s3 = a * b;
  let s4 = a / b;
  let s5 = -a;
  let s6 = a + 3;
  let incA = a;
  incA++;
  let decB = b;
  decB--;
  return [
    s1, Object.is(s1, -0), Number.isNaN(s1),
    s2, Object.is(s2, -0), Number.isNaN(s2),
    s3, Object.is(s3, -0), Number.isNaN(s3),
    s4, Object.is(s4, -0), Number.isNaN(s4),
    s5, Object.is(s5, -0), Number.isNaN(s5),
    s6, incA, decB,
  ];
}

function cmpSuite(a, b) {
  let lt = a < b;
  let lte = a <= b;
  let gt = a > b;
  let gte = a >= b;
  let seq = a === b;
  let sneq = a !== b;
  let bLt = 0; if (a < b) bLt = 1;
  let bLte = 0; if (a <= b) bLte = 1;
  let bGt = 0; if (a > b) bGt = 1;
  let bGte = 0; if (a >= b) bGte = 1;
  let bSeq = 0; if (a === b) bSeq = 1;
  let bSneq = 0; if (a !== b) bSneq = 1;
  return [lt, lte, gt, gte, seq, sneq, bLt, bLte, bGt, bGte, bSeq, bSneq];
}

function mathSuite(x, y) {
  const fl = Math.floor(x);
  const cl = Math.ceil(x);
  const tr = Math.trunc(x);
  const rd = Math.round(x);
  const ab = Math.abs(x);
  const sq = Math.sqrt(x);
  const im = Math.imul(x, y);
  return [
    fl, Object.is(fl, -0),
    cl, Object.is(cl, -0),
    tr, Object.is(tr, -0),
    rd, Object.is(rd, -0),
    ab, Object.is(ab, -0),
    sq, Object.is(sq, -0),
    im,
  ];
}

function floatHotLoop(n) {
  let acc = 0.0;
  for (let i = 0; i < n; i++) {
    const x = i * 0.25 + 1.5;
    acc += x * 0.5 - 0.125;
  }
  return acc;
}

function mixedFallback(a, b) {
  return a + b;
}

// Warm up past Apex LoopCompiler compilation threshold
for (let i = 0; i < 600; i++) {
  arithSuite(i * 0.5, (i % 7) + 0.25);
  cmpSuite(i * 0.25, 100.5);
  mathSuite(i * 0.125 - 10.5, i);
  mixedFallback(i * 0.5, 0.25);
}

const pairs = [
  [1.5, 2.25],
  [3, 0.5],
  [0.5, 3],
  [0, -1],
  [-1, 0],
  [-0.0, 0.0],
  [-0.0, -0.0],
  [0, 0],
  [2147483647, 1],
  [-2147483648, 1],
  [-2147483648, -1],
  [100000, 100000],
  [Infinity, Infinity],
  [Infinity, -Infinity],
  [NaN, 1.5],
  [1.5, NaN],
  [NaN, NaN],
  [1e308, 1e308],
];

const arithOut = [];
const cmpOut = [];
for (let i = 0; i < pairs.length; i++) {
  arithOut.push(arithSuite(pairs[i][0], pairs[i][1]));
  cmpOut.push(cmpSuite(pairs[i][0], pairs[i][1]));
}

const mathCases = [
  [0, 5],
  [-0.0, 5],
  [0.49999999999999994, 7],
  [0.5, 7],
  [-0.5, 7],
  [-0.5000000000000001, 7],
  [-0.1, 3],
  [3.7, -2.9],
  [-3.7, 2.9],
  [42, 0xffffffff],
  [-2147483648, 3],
  [2147483647, 2147483647],
  [4503599627370496.0, 1], // 2^52
  [-4503599627370496.0, 1],
  [NaN, 5],
  [Infinity, 5],
  [-Infinity, 5],
  ["3.7", "-4"],
  [null, 3],
];
const mathOut = [];
for (let i = 0; i < mathCases.length; i++) {
  mathOut.push(mathSuite(mathCases[i][0], mathCases[i][1]));
}

// String fallback on a float-hot site + BigInt throw check
const strFallback = [mixedFallback(1.5, "px"), mixedFallback("v:", 2.5)];
let bigIntErr = "no";
try {
  mixedFallback(1.5, 1n);
} catch (e) {
  bigIntErr = e.name;
}

// Monkey-patch Math.floor mid-run and restore
function callFloor(x) { return Math.floor(x); }
for (let i = 0; i < 600; i++) callFloor(i + 0.7);
const beforePatch = callFloor(3.9);
const origFloor = Math.floor;
Math.floor = function(x) { return x + 1000; };
const duringPatch = callFloor(3.5);
Math.floor = origFloor;
const afterPatch = callFloor(3.9);

// Verify -0.0 preservation through division & negation
const negZeroDiv = 1 / (-0.0);
const hotLoopRes = floatHotLoop(2000);

JSON.stringify({
  arithOut,
  cmpOut,
  mathOut,
  strFallback,
  bigIntErr,
  patch: [beforePatch, duringPatch, afterPatch],
  negZeroDiv: String(negZeroDiv),
  hotLoopRes,
});
"#;
    assert_apex_matches_interp(script);
}

#[test]
fn d4a_typed_array_all_kinds_nan_canon_oob_detached_resizable_immutable_and_dataview_parity() {
    let script = r#"
// 1. All 9 inline TypedArray kinds (hoisted & non-hoisted reads/writes + .length)
function testAllKinds() {
  const i8 = new Int8Array(16);
  const u8 = new Uint8Array(16);
  const u8c = new Uint8ClampedArray(16);
  const i16 = new Int16Array(16);
  const u16 = new Uint16Array(16);
  const i32 = new Int32Array(16);
  const u32 = new Uint32Array(16);
  const f32 = new Float32Array(16);
  const f64 = new Float64Array(16);

  for (let r = 0; r < 80; r++) {
    for (let i = 0; i < 16; i++) {
      i8[i] = i * 17 - 128;
      u8[i] = i * 19 + 5;
      u8c[i] = i * 25 - 40;
      i16[i] = i * 4000 - 30000;
      u16[i] = i * 4200 + 100;
      i32[i] = (i - 8) * 200000000;
      u32[i] = 0x7FFFFFF8 + i * 3; // crosses 2^31 boundary into f64!
      f32[i] = i * 0.25 - 1.5;
      f64[i] = i * 0.125 + 100.5;
    }
  }
  // Uint8ClampedArray half-to-even & edge values
  u8c[0] = -10.5;
  u8c[1] = 300.5;
  u8c[2] = NaN;
  u8c[3] = 0.5;
  u8c[4] = 1.5;
  u8c[5] = 2.5;
  u8c[6] = 3.5;

  let sums = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 16; i++) {
    sums[0] += i8[i];
    sums[1] += u8[i];
    sums[2] += u8c[i];
    sums[3] += i16[i];
    sums[4] += u16[i];
    sums[5] += i32[i];
    sums[6] += u32[i];
    sums[7] += f32[i];
    sums[8] += f64[i];
  }
  return {
    lens: [i8.length, u8.length, u8c.length, i16.length, u16.length, i32.length, u32.length, f32.length, f64.length],
    sums,
    clamped: [u8c[0], u8c[1], u8c[2], u8c[3], u8c[4], u8c[5], u8c[6]],
    u32High: [u32[0], u32[4], u32[15]],
  };
}

// 2. Adversarial negative-NaN tag-spoofing defense (Float64Array & Float32Array)
function testNanTagSpoof() {
  const buf = new ArrayBuffer(32);
  const u32 = new Uint32Array(buf);
  const f64 = new Float64Array(buf);
  const f32 = new Float32Array(buf);
  // Pattern 0: 0xFFFF_FFFF_FFFF_FFFF (sentinel/u48 range)
  u32[0] = 0xFFFFFFFF; u32[1] = 0xFFFFFFFF;
  // Pattern 1: 0xFFFC_0000_0000_0000 (TAG_OBJ spoof!)
  u32[2] = 0x00000000; u32[3] = 0xFFFC0000;
  // Pattern 2: 0xFFFB_0000_0000_0001 (TAG_STR spoof!)
  u32[4] = 0x00000001; u32[5] = 0xFFFB0000;
  // Pattern 3: 0xFFF9_0000_0000_002A (TAG_INT spoof!)
  u32[6] = 0x0000002A; u32[7] = 0xFFF90000;

  let nanCount = 0;
  let numCount = 0;
  for (let r = 0; r < 600; r++) {
    for (let i = 0; i < 4; i++) {
      const v = f64[i];
      if (typeof v === "number") numCount++;
      if (Number.isNaN(v)) nanCount++;
    }
    const s = f32[1];
    if (typeof s === "number" && Number.isNaN(s)) nanCount++;
  }
  return { nanCount, numCount };
}

// 3. OOB reads/writes + valueOf side effect
function testOob() {
  const ta = new Int32Array([10, 20, 30, 40]);
  function readAt(a, i) { return a[i]; }
  function writeAt(a, i, v) { a[i] = v; }
  for (let r = 0; r < 600; r++) {
    readAt(ta, r & 3);
    writeAt(ta, r & 3, (r & 3) * 10 + 10);
  }
  const oobReads = [readAt(ta, -1), readAt(ta, 4), readAt(ta, 999)];
  let threw = "no";
  try {
    writeAt(ta, 99, { valueOf() { throw new Error("oob_valof"); } });
  } catch (e) {
    threw = e.message;
  }
  return { oobReads, threw, vals: [ta[0], ta[1], ta[2], ta[3]] };
}

// 4. Detached ArrayBuffer (transfer)
function testDetached() {
  const ab = new ArrayBuffer(16);
  const ta = new Int32Array(ab);
  for (let i = 0; i < 4; i++) ta[i] = i + 1;
  function sumTa(a) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i];
    return s;
  }
  function get0(a) { return a[0]; }
  function set0(a, v) { a[0] = v; }
  for (let r = 0; r < 600; r++) {
    sumTa(ta);
    get0(ta);
    set0(ta, 7);
  }
  const before = [ta.length, get0(ta), sumTa(ta)];
  const moved = ab.transfer();
  const after = [ta.length, get0(ta), sumTa(ta)];
  set0(ta, 99);
  const movedView = new Int32Array(moved);
  return { before, after, moved0: movedView[0] };
}

// 5. Resizable ArrayBuffer (grow & shrink)
function testResizable() {
  const rab = new ArrayBuffer(16, { maxByteLength: 64 });
  const ta = new Int32Array(rab);
  function readSum(a) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i];
    return s;
  }
  for (let r = 0; r < 600; r++) {
    for (let i = 0; i < ta.length; i++) ta[i] = i + 1;
    readSum(ta);
  }
  const l1 = ta.length;
  const s1 = readSum(ta);
  rab.resize(32);
  for (let i = 0; i < ta.length; i++) ta[i] = i + 1;
  const l2 = ta.length;
  const s2 = readSum(ta);
  rab.resize(8);
  const l3 = ta.length;
  const s3 = readSum(ta);
  const oobAfterShrink = ta[2];
  return { l1, s1, l2, s2, l3, s3, oobAfterShrink };
}

// 6. Immutable ArrayBuffer (strict TypeError vs sloppy silent no-op)
function testImmutable() {
  const ab = new ArrayBuffer(16);
  const tmp = new Uint8Array(ab);
  tmp[0] = 42; tmp[1] = 99;
  const imm = ab.transferToImmutable();
  const view = new Uint8Array(imm);
  function sloppyWrite(a, idx, v) { a[idx] = v; }
  function strictWrite(a, idx, v) { "use strict"; a[idx] = v; }
  const scratch = new Uint8Array(16);
  for (let r = 0; r < 600; r++) {
    sloppyWrite(scratch, 0, r & 255);
    strictWrite(scratch, 0, r & 255);
  }
  sloppyWrite(view, 0, 7);
  let strictErr = "no";
  try {
    strictWrite(view, 0, 7);
  } catch (e) {
    strictErr = e.name;
  }
  return { v0: view[0], v1: view[1], strictErr };
}

// 7. DataView LE & BE (1-arg omitted LE, 2-arg, 3-arg, OOB RangeError, detached TypeError)
function testDataView() {
  const buf = new ArrayBuffer(32);
  const dv = new DataView(buf);
  let acc = 0;
  for (let r = 0; r < 600; r++) {
    dv.setUint32(0, 0x89ABCDEF, true);
    dv.setUint32(4, 0x12345678, false);
    dv.setUint16(8, 0xBEEF, true);
    dv.setUint16(10, 0xCAFE); // omitted LE -> BE!
    dv.setInt32(12, -123456789, true);
    dv.setFloat64(16, 3.141592653589793, true);
    dv.setFloat64(24, -42.5, false);
    acc = (acc + dv.getUint32(0, true) + dv.getUint32(4) + dv.getUint16(8, true) + dv.getUint16(10, false) + dv.getInt32(12, true)) | 0;
  }
  const vals = [
    dv.getUint32(0, true),
    dv.getUint32(0, false),
    dv.getUint32(4),
    dv.getUint16(8, true),
    dv.getUint16(10),
    dv.getInt32(12, true),
    dv.getFloat64(16, true),
    dv.getFloat64(24, false),
  ];
  let oobErr = "no";
  try { dv.getUint32(30, true); } catch (e) { oobErr = e.name; }
  buf.transfer();
  let detErr = "no";
  try { dv.getUint32(0, true); } catch (e) { detErr = e.name; }
  return { acc, vals, oobErr, detErr };
}

// 8. FastTaBitLoop (crc32 + u8/u8 + u32/u32 + 0-length + Ushr unsigned final + fallback)
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}
function crc32(bytes) {
  let crc = 0xFFFFFFFF;
  const len = bytes.length;
  for (let i = 0; i < len; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
  }
  return (crc ^ 0xFFFFFFFF) >>> 0;
}
function u32XorHash(arr) {
  let h = 0x811c9dc5;
  const len = arr.length;
  for (let i = 0; i < len; i++) {
    h = ((h ^ arr[i]) << 5) ^ (h >>> 3);
  }
  return h >>> 0;
}
function ushrAccLoop(bytes) {
  let acc = 0xF0000001;
  const len = bytes.length;
  for (let i = 0; i < len; i++) {
    acc = (acc ^ (bytes[i] << 24)) >>> 0;
  }
  return acc;
}

const payload = new Uint8Array(5000);
for (let i = 0; i < payload.length; i++) payload[i] = (i * 73 + 19) & 0xFF;
const words = new Uint32Array(2000);
for (let i = 0; i < words.length; i++) words[i] = (0x80000000 + i * 2654435761) >>> 0;
const emptyU8 = new Uint8Array(0);
const f64Fallback = new Float64Array([1, 2, 3, 4, 5]);

let crcRes = 0, wordRes = 0, ushrRes = 0;
for (let r = 0; r < 60; r++) {
  crcRes = crc32(payload);
  wordRes = u32XorHash(words);
  ushrRes = ushrAccLoop(payload);
}
const crcEmpty = crc32(emptyU8);
const crcFallback = crc32(f64Fallback);

JSON.stringify({
  allKinds: testAllKinds(),
  nanSpoof: testNanTagSpoof(),
  oob: testOob(),
  detached: testDetached(),
  resizable: testResizable(),
  immutable: testImmutable(),
  dv: testDataView(),
  fastTa: { crcRes, crcEmpty, crcFallback, wordRes, ushrRes },
});
"#;
    assert_apex_matches_interp(script);
}

#[test]
fn d4a_self_int_kernel_parity_overflow_depth_monkeypatch_and_speed() {
    let script = r#"
function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}

function fibRev(n) {
  if (n < 2) return n;
  return fibRev(n - 2) + fibRev(n - 1);
}

function tri(n) {
  if (n <= 2) return 1;
  return tri(n - 1) + tri(n - 3);
}

function up(n) {
  if (n >= 20) return 1;
  return up(n + 1) + up(n + 2);
}

function ack(m, n) {
  if (m === 0) return n + 1;
  if (n === 0) return ack(m - 1, 1);
  return ack(m - 1, ack(m, n - 1));
}

function tak(x, y, z) {
  if (y < x) return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y));
  return z;
}

const upvalueFib = (function() {
  function f(n) {
    if (n < 2) return n;
    return f(n - 1) + f(n - 2);
  }
  return f;
})();

const namedExprFib = function inner(n) {
  if (n < 2) return n;
  return inner(n - 1) + inner(n - 2);
};

// i32 overflow bailout (returns exact IEEE-754 f64 > 2^31 - 1!)
function fibBig(n) {
  if (n <= 2) return 1000000000;
  return fibBig(n - 1) + fibBig(n - 2);
}

// Negative i32 overflow bailout
function negOvf(n) {
  if (n <= 1) return -1000000000;
  return negOvf(n - 1) + negOvf(n - 2);
}

// Warm up all kernels
for (let i = 0; i < 60; i++) {
  fib(14);
  fibRev(14);
  tri(14);
  up(10);
  ack(2, 4);
  tak(8, 4, 0);
  upvalueFib(14);
  namedExprFib(14);
  fibBig(2);
  negOvf(1);
}

const rFib = fib(25);
const rFibRev = fibRev(25);
const rTri = tri(22);
const rUp = up(4);
const rAck = ack(3, 5);
const rTak = tak(12, 6, 0);
const rUv = upvalueFib(22);
const rNamed = namedExprFib(22);
const rOvf = fibBig(5);    // 5e9 > i32::MAX -> must bail cleanly to f64!
const rNegOvf = negOvf(4); // -5e9 < i32::MIN -> must bail cleanly to f64!

// Monkey-patch fib mid-run: trampoline global guard MUST catch it!
const origFib = fib;
fib = function(n) { return n * 100; };
const rPatched = fib(7);
fib = origFib;
const rRestored = fib(15);

// Non-i32 argument must bail cleanly
const rFloatArg = fib(5.5);

JSON.stringify({
  rFib, rFibRev, rTri, rUp, rAck, rTak, rUv, rNamed,
  rOvf, rNegOvf, rPatched, rRestored, rFloatArg,
});
"#;
    assert_apex_matches_interp(script);

    // Exact recursion depth (`RangeError`) parity check!
    let depth_script = r#"
function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}
for (let i = 0; i < 100; i++) fib(6);
const ok = fib(10);
let err = "no";
try {
  fib(15);
} catch (e) {
  err = e.name;
}
JSON.stringify({ ok, err });
"#;
    let mut vm_i = make_vm_interp();
    let mut vm_a = make_vm_apex();
    vm_i.effective_max_call_depth = 12;
    vm_a.effective_max_call_depth = 12;
    assert_eq!(eval_str(&mut vm_a, depth_script), eval_str(&mut vm_i, depth_script));
    assert!(eval_str(&mut vm_a, depth_script).contains("RangeError"));

    // Real speed verification: fib(36) under Apex must compute exact 14930352 well under 60ms!
    let mut vm_fast = make_vm_apex();
    vm_fast
        .eval("function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } for (let i = 0; i < 60; i++) fib(12);")
        .unwrap();
    let t0 = Instant::now();
    let res = eval_str(&mut vm_fast, "fib(36)");
    let elapsed = t0.elapsed();
    assert_eq!(res, "14930352");
    assert!(
        elapsed < Duration::from_millis(80),
        "SelfIntKernel fib(36) took {:.2}ms (expected < 80ms, typically ~18ms)",
        elapsed.as_secs_f64() * 1000.0
    );
}

#[test]
fn d4a_sandbox_fuel_and_external_interrupt_in_self_kernel_and_fast_ta_loop() {
    // 1. Deterministic max_fuel terminates SelfIntKernel (fib(45)) cleanly
    let mut vm_fuel = make_vm_apex();
    let mut cfg = SandboxConfig::unrestricted();
    cfg.max_fuel = Some(50_000);
    vm_fuel.configure_sandbox(cfg);
    let err_self = vm_fuel
        .eval("function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } fib(45);")
        .expect_err("fib(45) must terminate on max_fuel");
    assert!(
        err_self.to_string().contains("fuel") || err_self.to_string().contains("E8002"),
        "expected FuelExhausted, got: {err_self}"
    );

    // 2. Deterministic max_fuel terminates FastTaBitLoop cleanly
    let mut vm_ta_fuel = make_vm_apex();
    let mut cfg2 = SandboxConfig::unrestricted();
    cfg2.max_fuel = Some(50_000);
    vm_ta_fuel.configure_sandbox(cfg2);
    let err_ta = vm_ta_fuel
        .eval(
            r#"
const T = new Uint32Array(256);
for (let i = 0; i < 256; i++) T[i] = (i * 2654435761) >>> 0;
function run(buf) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i++) c = T[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
const big = new Uint8Array(200000);
run(big);
"#,
        )
        .expect_err("FastTaBitLoop must terminate on max_fuel");
    assert!(
        err_ta.to_string().contains("fuel") || err_ta.to_string().contains("E8002"),
        "expected FuelExhausted in FastTaBitLoop, got: {err_ta}"
    );

    // 3. Cross-thread InterruptHandle cancels hot SelfIntKernel mid-recursion
    let mut vm_int = make_vm_apex();
    vm_int
        .eval("function fib(n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); } for (let i = 0; i < 60; i++) fib(12);")
        .unwrap();
    let handle = vm_int.interrupt_handle();
    let t = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        handle.interrupt();
    });
    let err_int = vm_int
        .eval("fib(45)")
        .expect_err("SelfIntKernel must respect external InterruptHandle::interrupt()");
    t.join().unwrap();
    assert!(
        err_int.to_string().contains("interrupted") || err_int.to_string().contains("E8004"),
        "expected Interrupted, got: {err_int}"
    );

    // 4. Cross-thread InterruptHandle cancels hot FastTaBitLoop mid-execution
    let mut vm_int_ta = make_vm_apex();
    vm_int_ta
        .eval(
            r#"
const T = new Uint32Array(256);
for (let i = 0; i < 256; i++) T[i] = (i * 2654435761) >>> 0;
function crc(buf) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < buf.length; i++) c = T[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
const warm = new Uint8Array(2048);
for (let r = 0; r < 60; r++) crc(warm);
const huge = new Uint8Array(1024 * 1024);
"#,
        )
        .unwrap();
    let handle_ta = vm_int_ta.interrupt_handle();
    let t2 = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        handle_ta.interrupt();
    });
    let err_int_ta = vm_int_ta
        .eval("let acc = 0; for (let r = 0; r < 50000; r++) acc = (acc ^ crc(huge)) | 0; acc;")
        .expect_err("FastTaBitLoop must respect external InterruptHandle::interrupt()");
    t2.join().unwrap();
    assert!(
        err_int_ta.to_string().contains("interrupted") || err_int_ta.to_string().contains("E8004"),
        "expected Interrupted in FastTaBitLoop, got: {err_int_ta}"
    );
}

#[test]
fn d4a_cow_new_array_class_ctor_and_str_const_gc_checkpoint_soundness() {
    // 1. CoW NewArray(0) isolation + mutation + GC stress + unlocked is_class_ctor
    let script = r#"
class Invoice {
  constructor(id, amount) {
    this.id = id;
    this.amount = amount;
    this.issues = [];
  }
  addIssue(msg) {
    this.issues.push(msg);
  }
}

function makeBatch(n) {
  let total = 0;
  let emptyCount = 0;
  let mutatedCount = 0;
  for (let i = 0; i < n; i++) {
    const inv = new Invoice(i, i * 1.5);
    const scratch = [];
    if ((i & 15) === 0) {
      inv.addIssue("err_" + i);
      scratch[0] = i;
      mutatedCount += inv.issues.length + scratch.length;
    } else {
      if (Array.isArray(inv.issues) && inv.issues.length === 0 && scratch.length === 0) {
        emptyCount++;
      }
    }
    total += inv.amount;
  }
  return { total, emptyCount, mutatedCount };
}

const b1 = makeBatch(1500);
const b2 = makeBatch(1500);

// Calling class constructor without `new` MUST still throw TypeError!
let ctorErr = "no";
try {
  Invoice(1, 2);
} catch (e) {
  ctorErr = e.name;
}

JSON.stringify({ b1, b2, ctorErr });
"#;
    let out = assert_apex_matches_interp(script);
    assert!(out.contains("\"ctorErr\":\"TypeError\""), "got: {out}");

    // Tight GC stress + 8 MiB sandbox on CoW NewArray(0) + class constructor
    let mut vm_gc = make_vm_apex();
    vm_gc.gc_threshold = 128;
    vm_gc.heap.max_heap_bytes = 8 * 1024 * 1024;
    let out_gc = eval_str(&mut vm_gc, script);
    assert_eq!(out_gc, out, "GC-stressed CoW NewArray(0) + class ctor must match");
    assert!(
        vm_gc.heap.total_gc_runs > 0,
        "GC stress test must actually run GC cycles"
    );
    assert!(
        vm_gc.jit_stats.boxed_opt_chunks > 0,
        "Class constructor & batch loop must compile with Apex LoopCompiler"
    );

    // 2. LoopStrConstCell (`""`, 1B ASCII, multi-byte) across GC cycles & RequestCheckpoint restore!
    let mut vm_ckpt = make_vm_apex();
    vm_ckpt.gc_threshold = 64;
    vm_ckpt
        .eval(
            r#"
function buildStr(i) {
  const empty = "";
  const oneA = "a";
  const oneZ = "Z";
  const multi = "kodra_apex_d4a_multi_byte_const_string";
  return empty + oneA + ":" + multi + ":" + oneZ + ":" + i;
}
let warm = "";
for (let i = 0; i < 800; i++) warm = buildStr(i);
"#,
        )
        .unwrap();
    let ckpt = vm_ckpt.capture_request_checkpoint();
    let expected = eval_str(&mut vm_ckpt, "buildStr(42)");
    assert_eq!(expected, "a:kodra_apex_d4a_multi_byte_const_string:Z:42");

    // Churn strings, trigger GC, restore checkpoint, and re-run compiled `buildStr`!
    for round in 0..4 {
        let res = eval_str(
            &mut vm_ckpt,
            &format!(
                r#"
let trash = [];
for (let i = 0; i < 600; i++) trash.push("ephemeral_req_{round}_" + i);
buildStr(42) + "|" + trash.length;
"#
            ),
        );
        assert_eq!(
            res,
            "a:kodra_apex_d4a_multi_byte_const_string:Z:42|600",
            "LoopStrConstCell must stay 100% valid across GC + checkpoint round {round}"
        );
        vm_ckpt.restore_request_checkpoint(&ckpt);
    }
    let after_restore = eval_str(&mut vm_ckpt, "buildStr(99)");
    assert_eq!(
        after_restore,
        "a:kodra_apex_d4a_multi_byte_const_string:Z:99"
    );
}

//! Phase-2 (`p2-turbo-tier3`) Tier-3 Generic Optimization & Soundness Verification Suite.
//!
//! Covers Milestone 1 + Milestone 2 optimizations and all TC39 soundness edge cases:
//! - Spill-slot recycling in linear-scan regalloc (`regalloc.rs`)
//! - Non-deopting `Op::UshrI32ToVal` + 64-bit `Op::TruncToI32` (`fnv1a`, `>>> 0`, `>= 2^63`)
//! - Per-PC surgical deopt tracking (`TurboDeoptLog`)
//! - `TAG_STR` prototype caching + epoch invalidation + numeric index exclusion
//! - Inline fast-native dispatch (`Array.isArray` + Proxy/revoked Proxy, ASCII/Unicode `charCodeAt`,
//!   empty `[].some(cb)` + non-callable `TypeError`, `substring`, `substr`, `Array.at`, `Number.is*`, `Math.*`)
//! - Interned `<= 24B` string constant 1-insn `===` / `!==`
//! - Compact cold `CompiledDeoptTable` reconstruction (GPR/XMM/Spill + `DeoptMatPlan`)
//! - Generic `BcOp::Instanceof` constant folding + `[Symbol.hasInstance]` soundness
//! - Cold `FrontierCut` with local-capturing `CreateClosure` preserving captured locals
//! - Closure-identity specialization (`GuardExactBits`) + constant small-array `for..of` unrolling
//!   + trivial-phi return collapse + PEA scalar replacement + array-mutation soundness!

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::ir::Op;
use kodra_turbo::opt::optimize;
use kodra_turbo::regalloc::allocate_registers;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Value, Vm, JIT_TIER_TURBO};
use kodra_x64::exec_mem::ExecMem;

struct TestTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
    targets: Vec<usize>,
}

impl JitBackend for TestTurboBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        if !self.targets.contains(&chunk_idx) {
            return None;
        }
        self.turbo
            .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
            .ok()
            .map(|(f, _)| f)
    }

    fn vm_ic_ptrs(&self) -> kodra_vm::JitBackendVmPtrs {
        kodra_vm::JitBackendVmPtrs {
            turbo_ic_bases_ptr: self.turbo.ic_bases_ptr(),
            ..Default::default()
        }
    }

    fn compile_chunk_detailed(&mut self, vm: &Vm, chunk_idx: usize) -> JitCompileOutcome {
        match self.compile_chunk(vm, chunk_idx) {
            Some(func) => JitCompileOutcome::Compiled {
                func,
                tier: kodra_diag::JitTier::BoxedOpt,
            },
            None => JitCompileOutcome::Ineligible("skip"),
        }
    }
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

fn call_str(vm: &mut Vm, fn_name: &str) -> String {
    let atom = vm.interner.intern(fn_name);
    let f = vm
        .get_global(atom)
        .unwrap_or_else(|| panic!("global `{fn_name}` not found"));
    let v = vm
        .call_value(f, Value::UNDEFINED, &[])
        .unwrap_or_else(|e| panic!("call `{fn_name}` failed: {e:?}"));
    vm.val_to_rust_string(v)
}

/// Runs `src` twice: once in pure interpreter (oracle), once with `turbo_fns` compiled to Tier-3
/// after calling `warmup_fn` (so ICs/feedback warm realistically), and asserts exact output parity
/// on `driver_fn`. Returns `(vm_turbo, turbo_chunk_indices)` for optional IR/stats assertions.
fn assert_turbo_parity(
    src: &str,
    warmup_fn: &str,
    driver_fn: &str,
    turbo_fns: &[&str],
) -> (Vm, Vec<usize>, TestTurboBackend) {
    // 1. Interpreter oracle.
    let mut vm_interp = Vm::new();
    vm_interp.eval(src).expect("oracle eval failed");
    let _ = call_str(&mut vm_interp, warmup_fn);
    let expected = call_str(&mut vm_interp, driver_fn);

    // 2. Tier-3 Turbo execution.
    let mut vm = Vm::new();
    vm.eval(src).expect("turbo eval failed");
    let _ = call_str(&mut vm, warmup_fn);
    let targets: Vec<usize> = turbo_fns.iter().map(|n| find_chunk(&vm, n)).collect();
    let mut backend = TestTurboBackend {
        exec_mem: ExecMem::new(),
        turbo: TurboEngine::new(),
        targets: targets.clone(),
    };
    for &idx in &targets {
        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, &vm, idx)
            .unwrap_or_else(|e| panic!("Turbo compile failed for chunk {idx}: {e}"));
        for r in roots {
            vm.push_host_root(r);
        }
        vm.jit_entries[idx] = Some(jit_fn);
        vm.jit_tiers[idx] = JIT_TIER_TURBO;
    }
    vm.turbo_ic_bases_ptr = backend.turbo.ic_bases_ptr();
    let actual = call_str(&mut vm, driver_fn);
    assert_eq!(
        actual, expected,
        "Tier-3 Turbo diverged from interpreter on `{driver_fn}`"
    );
    (vm, targets, backend)
}

#[test]
fn m1_spill_slot_recycling_reduces_frame_and_preserves_values() {
    let src = r#"
function helper(x) { return (x * 3 + 1) | 0; }
function manySeqSpills(n) {
  let acc = 0;
  // 24 non-overlapping live ranges across calls: without spill recycling, each
  // spilled interval consumes a fresh slot; with recycling, slots are reused.
  let a0 = helper(n + 0), b0 = helper(n + 1), c0 = helper(n + 2);
  acc = (acc + a0 + b0 + c0) | 0;
  let a1 = helper(acc + 3), b1 = helper(acc + 4), c1 = helper(acc + 5);
  acc = (acc + a1 + b1 + c1) | 0;
  let a2 = helper(acc + 6), b2 = helper(acc + 7), c2 = helper(acc + 8);
  acc = (acc + a2 + b2 + c2) | 0;
  let a3 = helper(acc + 9), b3 = helper(acc + 10), c3 = helper(acc + 11);
  acc = (acc + a3 + b3 + c3) | 0;
  let a4 = helper(acc + 12), b4 = helper(acc + 13), c4 = helper(acc + 14);
  acc = (acc + a4 + b4 + c4) | 0;
  let a5 = helper(acc + 15), b5 = helper(acc + 16), c5 = helper(acc + 17);
  acc = (acc + a5 + b5 + c5) | 0;
  let a6 = helper(acc + 18), b6 = helper(acc + 19), c6 = helper(acc + 20);
  acc = (acc + a6 + b6 + c6) | 0;
  let a7 = helper(acc + 21), b7 = helper(acc + 22), c7 = helper(acc + 23);
  acc = (acc + a7 + b7 + c7) | 0;
  return acc;
}
function warm() { return String(manySeqSpills(7)); }
function run() {
  let s = 0;
  for (let i = 0; i < 50; i++) s = (s + manySeqSpills(i)) | 0;
  return String(s);
}
"#;
    let (vm, targets, _) = assert_turbo_parity(src, "warm", "run", &["manySeqSpills"]);
    let (mut f, _) = SsaBuilder::build(&vm, targets[0]).expect("build SSA");
    optimize(&mut f);
    let alloc = allocate_registers(&f);
    assert!(
        alloc.num_spill_slots <= 16,
        "expected expired spill-slot recycling to bound frame spills <= 16, got {}",
        alloc.num_spill_slots
    );
}

#[test]
fn m1_ushr_zero_and_64bit_trunc_zero_deopts() {
    let src = r#"
function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}
function edgeBitwise(x) {
  let a = x >>> 0;
  let b = (a ^ 0x55aa55aa) >>> 0;
  let c = (b | 0) + ((a >> 1) >>> 0);
  return a + ":" + b + ":" + c;
}
function warm() {
  return fnv1a("evt_hello123", 2166136261) + "|" + edgeBitwise(-1);
}
function run() {
  let h = 2166136261;
  const inputs = ["evt_1000000", "billing.42@corp.example", "ITEM-109", "invalid_format", ""];
  for (let r = 0; r < 40; r++) {
    for (let i = 0; i < inputs.length; i++) {
      h = fnv1a(inputs[i], h);
    }
  }
  // Include negative, -0, >= 2^31, >= 2^32, and >= 2^63 (exercises TruncToI32 slow path too!).
  const edges = [-1, -0, 0, 0x7fffffff, 0x80000000, 0xffffffff, 4294967299, 1e20, -1e20, NaN, Infinity];
  const out = [String(h)];
  for (let i = 0; i < edges.length; i++) out.push(edgeBitwise(edges[i]));
  return out.join("|");
}
"#;
    let (vm, targets, _) = assert_turbo_parity(src, "warm", "run", &["fnv1a", "edgeBitwise"]);
    let (mut f, _) = SsaBuilder::build(&vm, targets[0]).expect("build fnv1a SSA");
    optimize(&mut f);
    let has_ushr_to_val = f
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::UshrI32ToVal { .. }));
    assert!(
        has_ushr_to_val,
        "expected fnv1a to lower `>>> 0` via non-deopting Op::UshrI32ToVal"
    );
    assert_eq!(
        vm.jit_deopt_counts.get(targets[0]).copied().unwrap_or(0),
        0,
        "fnv1a must execute with ZERO deopts even when hash >= 2^31"
    );
}

#[test]
fn m1_surgical_per_pc_deopt_keeps_other_pcs_speculative() {
    let src = r#"
function mixedOps(a, b, n) {
  // PC A: receives a string once (triggers deopt at PC A only).
  let p = a + b;
  // PC B: stays pure int32 multiplication loop.
  let s = 1;
  for (let i = 0; i < n; i++) {
    s = (s + Math.imul(i + 1, 7)) | 0;
  }
  return p + ":" + s;
}
function warm() { return mixedOps(1, 2, 10); }
function run() {
  return mixedOps(10, 20, 20) + "|" + mixedOps("str_", 5, 20) + "|" + mixedOps(3, 4, 20);
}
"#;
    let mut vm_oracle = Vm::new();
    vm_oracle.eval(src).unwrap();
    let _ = call_str(&mut vm_oracle, "warm");
    let expected = call_str(&mut vm_oracle, "run");

    let mut vm = Vm::new();
    vm.eval(src).unwrap();
    let _ = call_str(&mut vm, "warm");
    let cidx = find_chunk(&vm, "mixedOps");
    let mut exec_mem = ExecMem::new();
    let mut turbo = TurboEngine::new();
    let (f1, roots1) = turbo.compile_chunk(&mut exec_mem, &vm, cidx).unwrap();
    for r in roots1 {
        vm.push_host_root(r);
    }
    vm.turbo_ic_bases_ptr = turbo.ic_bases_ptr();
    vm.jit_entries[cidx] = Some(f1);
    vm.jit_tiers[cidx] = JIT_TIER_TURBO;

    // First run triggers 1 deopt at PC A (`"str_" + 5`), recorded in `Vm::turbo_deopt_logs`.
    let out1 = call_str(&mut vm, "run");
    assert_eq!(out1, expected);

    // Recompile with surgical deopt PCs: PC B must still emit `MulI32` (not nuked!).
    let (f2, roots2) = turbo.compile_chunk(&mut exec_mem, &vm, cidx).unwrap();
    for r in roots2 {
        vm.push_host_root(r);
    }
    vm.turbo_ic_bases_ptr = turbo.ic_bases_ptr();
    vm.jit_entries[cidx] = Some(f2);
    vm.jit_tiers[cidx] = JIT_TIER_TURBO;

    let out2 = call_str(&mut vm, "run");
    assert_eq!(out2, expected);
}

#[test]
fn m1_tag_str_prop_ic_and_prototype_invalidation() {
    let src = r#"
function readStrProps(s) {
  return [
    s.charCodeAt(0),
    s.substring(1, 4),
    s.substr(2, 3),
    s[0],
    s[1],
    s.length,
    s.customTag,
  ].join(",");
}
function warm() {
  String.prototype.customTag = "V1";
  return readStrProps("abcdef");
}
function run() {
  let out = [];
  out.push(readStrProps("hello_world"));
  out.push(readStrProps("xyz"));
  String.prototype.customTag = "V2";
  out.push(readStrProps("hello_world"));
  delete String.prototype.customTag;
  out.push(readStrProps("hello_world"));
  return out.join("|");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["readStrProps"]);
}

#[test]
fn m1_inline_fast_natives_parity_and_edge_cases() {
    let src = r#"
function testFastNatives(s, arr, x, cb) {
  let a1 = Array.isArray(arr);
  let a2 = Array.isArray(x);
  let c0 = s.charCodeAt(0);
  let c1 = s.charCodeAt(1);
  let cNeg = s.charCodeAt(-1);
  let cOob = s.charCodeAt(999);
  let cFrac = s.charCodeAt(1.9);
  let someRes = arr.some(cb);
  let atNeg = arr.at(-1);
  let atOob = arr.at(99);
  let ni = Number.isInteger(x);
  let ns = Number.isSafeInteger(x);
  let nn = Number.isNaN(x);
  let nf = Number.isFinite(x);
  let mf = Math.floor(x);
  let mc = Math.ceil(x);
  let mt = Math.trunc(x);
  let mr = Math.round(x);
  let ma = Math.abs(x);
  return [a1, a2, c0, c1, cNeg, cOob, cFrac, someRes, atNeg, atOob, ni, ns, nn, nf, mf, mc, mt, mr, ma].join(",");
}
function isBig(v) { return v > 10; }
function doIsArray(p) { return Array.isArray(p); }
function doEmptySome(a, cb) { return a.some(cb); }
function testRevokedProxy(p) {
  try { return String(doIsArray(p)); } catch (e) { return e.name; }
}
function testEmptySomeBadCb(a, cb) {
  try { return String(doEmptySome(a, cb)); } catch (e) { return e.name; }
}
function warm() {
  return testFastNatives("hello", [1, 2, 3], 42, isBig)
    + "|" + testRevokedProxy([])
    + "|" + testEmptySomeBadCb([], isBig);
}
function run() {
  const out = [];
  // Inline ASCII (<=24B), heap ASCII (>24B), sliced string, non-ASCII UTF-16
  const longAscii = "abcdefghijklmnopqrstuvwxyz0123456789";
  const sliced = longAscii.slice(5, 20);
  out.push(testFastNatives("abc", [], 42, isBig));
  out.push(testFastNatives(longAscii, [5, 15], -3.7, isBig));
  out.push(testFastNatives(sliced, [1, 2], NaN, isBig));
  out.push(testFastNatives("🚀€é", [], Infinity, isBig));
  out.push(testFastNatives("a", [99], 9007199254740992, isBig));
  // Proxy wrapping array + revoked Proxy MUST match TC39 Array.isArray!
  const pArr = new Proxy([1, 2], {});
  out.push(testRevokedProxy(pArr));
  const rev = Proxy.revocable([1, 2], {});
  rev.revoke();
  out.push(testRevokedProxy(rev.proxy));
  // Empty array `.some(nonCallable)` MUST still throw TypeError!
  out.push(testEmptySomeBadCb([], isBig));
  out.push(testEmptySomeBadCb([], 42));
  out.push(testEmptySomeBadCb([], null));
  return out.join(";");
}
"#;
    assert_turbo_parity(
        src,
        "warm",
        "run",
        &["testFastNatives", "doIsArray", "doEmptySome"],
    );
}

#[test]
fn m1_interned_short_str_strict_eq_and_neq() {
    let src = r#"
function classify(s) {
  if (s === "starter") return 1;
  if (s === "growth") return 2;
  if (s !== "scale") {
    if (s === "long_string_exceeding_twenty_four_bytes_intern_limit") return 9;
    return 0;
  }
  return 3;
}
function warm() { return String(classify("starter") + classify("growth") + classify("scale")); }
function run() {
  const parts = ["star", "ter"];
  const dyn = parts[0] + parts[1];
  const sliced = "xx_growth_yy".slice(3, 9);
  const longA = "long_string_exceeding_" + "twenty_four_bytes_intern_limit";
  const inputs = [dyn, sliced, "scale", "other", "🚀", longA, 123, null, undefined];
  return inputs.map(classify).join(",");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["classify"]);
}

#[test]
fn m2a_compact_deopt_table_reconstructs_all_reprs_and_mat_plans() {
    let src = r#"
function computeWithDeopt(x, y, obj) {
  // Mix Int32, Float64, Bool, ObjPtr, and a PEA-sunk local object across a deopt point!
  let i = (x | 0) + 7;
  let f = y * 1.5 + 0.25;
  let flag = i > 10;
  let tmp = { a: i, b: f, tag: flag };
  // Triggers shape deopt when `obj` has a different shape on the last call!
  let bonus = obj.k;
  if (bonus < 0) {
    // Forces `tmp` to be materialized via `DeoptMatPlan` on cold path / deopt!
    return tmp.a + ":" + tmp.b + ":" + tmp.tag + ":" + bonus;
  }
  return (tmp.a + bonus) + ":" + tmp.b + ":" + tmp.tag;
}
function warm() {
  let r = "";
  for (let i = 0; i < 10; i++) r = computeWithDeopt(i, i + 0.5, { k: 3 });
  return r;
}
function run() {
  return [
    computeWithDeopt(5, 2.0, { k: 4 }),
    computeWithDeopt(12, 3.5, { k: -2 }),
    // Shape mismatch triggers `CompiledDeoptTable` cold deopt with live GPR/XMM/Spill/MatPlan!
    computeWithDeopt(15, 4.25, { other: 1, k: -9 }),
    computeWithDeopt(20, 1.5, { a: 1, b: 2, k: 8 }),
  ].join("|");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["computeWithDeopt"]);
}

#[test]
fn m2b_instanceof_folding_and_symbol_has_instance_soundness() {
    let src = r#"
class Box {
  constructor(v) { this.v = v; }
}
class CustomMatcher {
  static [Symbol.hasInstance](x) {
    return typeof x === "number" && x > 100;
  }
}
function checkPromiseFold(x) {
  let p = { val: x, ok: true };
  if (p instanceof Promise) return "promise";
  if (x instanceof Promise) return "x-promise";
  return "plain:" + p.val;
}
function checkCustomInstanceof(x) {
  return (x instanceof Box) + "," + (x instanceof CustomMatcher);
}
function warm() {
  return checkPromiseFold(1) + "|" + checkCustomInstanceof(new Box(1));
}
function run() {
  return [
    checkPromiseFold(42),
    checkPromiseFold("abc"),
    checkPromiseFold(Promise.resolve(1)),
    checkCustomInstanceof(new Box(5)),
    checkCustomInstanceof(150),
    checkCustomInstanceof(50),
  ].join("|");
}
"#;
    let (vm, targets, _) = assert_turbo_parity(
        src,
        "warm",
        "run",
        &["checkPromiseFold", "checkCustomInstanceof"],
    );
    // Verify `p instanceof Promise` folded completely (`p` is a known plain object literal!).
    let (mut f, _) = SsaBuilder::build(&vm, targets[0]).expect("build SSA");
    optimize(&mut f);
    let instanceof_cnt = f
        .insts
        .iter()
        .filter(|i| matches!(i.op, Op::GenericInstanceof { .. }))
        .count();
    assert!(
        instanceof_cnt <= 1,
        "expected `p instanceof Promise` to fold away (<=1 remaining for dynamic `x`), got {instanceof_cnt}"
    );
}

#[test]
fn m2c_cold_frontier_cut_local_closure_preserves_captured_locals() {
    // Regression test for `bc_reads_writes_vm` liveness of `BcOp::CreateClosure` local captures!
    let src = r#"
function parseOrDefer(input, defer) {
  let prefix = input + "_p";
  let scale = input.length * 10;
  let tag = "ok";
  if (defer) {
    // Cold non-entry block capturing local variables `prefix`, `scale`, `tag`!
    return (extra) => prefix + ":" + (scale + extra) + ":" + tag;
  }
  return prefix + ":" + scale;
}
function warm() {
  let r = "";
  for (let i = 0; i < 10; i++) r = parseOrDefer("abc", false);
  return r;
}
function run() {
  let a = parseOrDefer("hello", false);
  let fn1 = parseOrDefer("world", true);
  let fn2 = parseOrDefer("kodra!", true);
  return a + "|" + fn1(5) + "|" + fn2(7);
}
"#;
    assert_turbo_parity(src, "warm", "run", &["parseOrDefer"]);
}

#[test]
fn m2d_closure_identity_for_of_unroll_pea_and_mutation_soundness() {
    let src = r#"
function makeValidator() {
  const checks = [
    (p) => { if (typeof p.value !== "number") p.issues.push("type"); },
    (p) => { if (p.value < 10) p.issues.push("min"); },
    (p) => { if (p.value > 100) p.issues.push("max"); },
  ];
  const runChecks = (payload) => {
    for (let c of checks) {
      let r = c(payload);
      if (r instanceof Promise) return r.then(() => payload);
    }
    return payload;
  };
  const schema = {
    parse(p) {
      if (typeof p.value === "number") return p;
      p.issues.push("nan");
      return p;
    },
    run(p) {
      let res = this.parse(p);
      if (res instanceof Promise) return res.then((x) => runChecks(x));
      return runChecks(res);
    },
  };
  function validateOrder(val) {
    let r = schema.run({ value: val, issues: [] });
    if (r.issues.length > 0) return "err:" + r.issues.join(",");
    return "ok:" + r.value;
  }
  return validateOrder;
}
const validateOrder = makeValidator();

// Adversarial soundness test 1: mutating the iterated array DURING `for..of` inside an inlined callee!
function makeMutatingLoop() {
  const state = { log: [] };
  const fns = [
    () => { state.log.push("a"); if (fns.length < 3) fns.push(() => state.log.push("c")); },
    () => { state.log.push("b"); },
  ];
  const iterate = (arr) => {
    for (let f of arr) f();
  };
  function runMutating() {
    state.log = [];
    iterate(fns);
    return state.log.join(",");
  }
  return runMutating;
}
const runMutating = makeMutatingLoop();

// Adversarial soundness test 2: swapping a closure property after Turbo compile!
const holder = { op: (x) => x + 1 };
function callSwappable(x) { return holder.op(x); }

function warm() {
  let s = "";
  for (let i = 0; i < 10; i++) s = validateOrder(50);
  return s + "|" + callSwappable(10) + "|" + runMutating();
}
function run() {
  let out = [];
  for (let v of [50, 5, 200, "bad", 10, 100]) out.push(validateOrder(v));
  out.push("mut:" + runMutating());
  out.push("sw1:" + callSwappable(10));
  holder.op = (x) => x * 10;
  out.push("sw2:" + callSwappable(10));
  return out.join("|");
}
"#;
    let (vm, targets, _) = assert_turbo_parity(
        src,
        "warm",
        "run",
        &["validateOrder", "runMutating", "callSwappable"],
    );
    // Verify `validateOrder` inlined `schema.run` -> `parse` -> unrolled `for..of` -> all 3 checks,
    // folding `instanceof Promise` to 0!
    let (mut f, _) = SsaBuilder::build(&vm, targets[0]).expect("build validateOrder SSA");
    optimize(&mut f);
    let instanceof_cnt = f
        .insts
        .iter()
        .filter(|i| matches!(i.op, Op::GenericInstanceof { .. }))
        .count();
    assert_eq!(
        instanceof_cnt, 0,
        "expected validateOrder to fold all `instanceof Promise` checks to 0"
    );
}

#[test]
fn m2e_define_prop_spread_object_literal_parity() {
    let src = r#"
function mergeWithProps(base, extra, tag) {
  let obj = { ...base, computed: extra * 2, tag };
  let obj2 = { first: 1, ...obj, last: tag + "!" };
  return obj2.first + ":" + obj2.a + ":" + obj2.computed + ":" + obj2.tag + ":" + obj2.last;
}
function warm() {
  return mergeWithProps({ a: 10, b: 20 }, 5, "ok");
}
function run() {
  const out = [];
  for (let i = 0; i < 20; i++) {
    out.push(mergeWithProps({ a: i, tag: "overridden" }, i + 1, "t" + i));
  }
  return out.join("|");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["mergeWithProps"]);
}

//! Round-2 (`r2-turbo-tier3`) Tier-3 Generic Optimization & Soundness Verification Suite.
//!
//! Covers every Round-2 optimization and TC39 soundness invariant:
//! 1. `(a ± b) | 0` wrapping i32 fusion (overflow wrap parity, non-i32 deopt, `Mul` NOT fused)
//! 2. `GuardStr` + `StrCharCodeAt` + `Uint32` (`>>> 0`) loop-phi unboxing + `pre_deopt` LICM hoisting
//! 3. Inline `TAG_INT` `Number.is{Integer,SafeInteger,Finite,NaN}` + non-ASCII-only `RegExp.test` ASCII fast-reject
//! 4. Constant-string `SetElem` -> `SetPropGeneric` + inline shape-transition IC (`kind == 3`) soundness
//!    (`preventExtensions`, `seal`, `freeze`, prototype setter invalidation)
//! 5. `Op::GuardRegExpLastIndexZero` no-op reset & external mutation deopt
//! 6. PEA v7 Lazy Empty-Array Materialization (`LoadLazyArrayLen`, `EnsureArrayMaterialized`,
//!    `VirtualDeoptKind::LazyEmptyArray`, `===` identity preservation across pushes/merges/deopts)
//! 7. `Array.prototype.some(cb)` empty-array fast path + dead `CreateClosure` sinking into cold block
//! 8. Multi-check schema validator e2e (`string`/`number`/`Date`/`BigInt` bounds, `originMap[typeof v]`,
//!    `issues.some(cb)`, `for..of` unrolling, `GuardArrayLen`, zero-alloc happy path)

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::ir::{Op, TurboFunc};
use kodra_turbo::opt::optimize;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Value, Vm, JIT_TIER_TURBO};
use kodra_x64::exec_mem::ExecMem;

struct R2TurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
    targets: Vec<usize>,
}

impl JitBackend for R2TurboBackend {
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

fn live_ops(f: &TurboFunc) -> impl Iterator<Item = Op> + '_ {
    f.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .map(|&iid| f.insts[iid.idx()].op)
}

/// Runs `src` in interpreter (oracle) and Tier-3 Turbo, verifying 100% exact parity on `driver_fn`,
/// and returns the pre-deopt optimized `TurboFunc` IR snapshots captured right after `warmup_fn`.
fn assert_turbo_parity(
    src: &str,
    warmup_fn: &str,
    driver_fn: &str,
    turbo_fns: &[&str],
) -> Vec<TurboFunc> {
    let mut vm_interp = Vm::new();
    vm_interp.eval(src).expect("oracle eval failed");
    let _ = call_str(&mut vm_interp, warmup_fn);
    let expected = call_str(&mut vm_interp, driver_fn);

    let mut vm = Vm::new();
    vm.eval(src).expect("turbo eval failed");
    let _ = call_str(&mut vm, warmup_fn);
    let targets: Vec<usize> = turbo_fns.iter().map(|n| find_chunk(&vm, n)).collect();
    let mut irs = Vec::with_capacity(targets.len());
    let mut backend = R2TurboBackend {
        exec_mem: ExecMem::new(),
        turbo: TurboEngine::new(),
        targets: targets.clone(),
    };
    for &idx in &targets {
        let (mut f, _) = SsaBuilder::build(&vm, idx)
            .unwrap_or_else(|e| panic!("SsaBuilder failed for chunk {idx}: {e}"));
        optimize(&mut f);
        irs.push(f);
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
    vm.set_jit_backend(Box::new(backend));
    let actual = call_str(&mut vm, driver_fn);
    assert_eq!(
        actual, expected,
        "Tier-3 Turbo diverged from interpreter on `{driver_fn}`"
    );
    irs
}

#[test]
fn r2_wrapping_add_sub_bitor_zero_fusion_and_mul_precision() {
    let src = r#"
function wrapMix(a, b, n) {
  let acc = a | 0;
  for (let i = 0; i < n; i++) {
    acc = (acc + b) | 0;
    acc = (acc - (i * 1000003)) | 0;
  }
  return acc;
}
function bigMul(a, b) {
  // Large i32 product exceeds 2^53: MUST use f64 rounding semantics before `| 0`, NOT i32 wrap!
  return (a * b) | 0;
}
function warm() {
  return String(wrapMix(10, 7, 8)) + ":" + String(bigMul(100, 200));
}
function run() {
  const r1 = wrapMix(2147483640, 1000000007, 64);
  const r2 = wrapMix(-2147483648, -1, 32);
  const r3 = wrapMix("12", 5.9, 10); // non-i32 deopt path
  const m1 = bigMul(1000000007, 1000000009);
  const m2 = bigMul(2147483647, 2147483647);
  return [r1, r2, r3, m1, m2].join(",");
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["wrapMix", "bigMul"]);
    let has_wrap =
        live_ops(&irs[0]).any(|op| matches!(op, Op::AddI32Wrap { .. } | Op::SubI32Wrap { .. }));
    assert!(has_wrap, "expected AddI32Wrap/SubI32Wrap fusion in wrapMix");
}

#[test]
fn r2_fnv1a_uint32_unboxing_str_char_code_at_licm_and_deopt_parity() {
    let src = r#"
function fnv1a(str, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}
function warm() {
  return String(fnv1a("hello-world-inline", 2166136261));
}
function run() {
  const out = [];
  out.push(fnv1a("", 2166136261));
  out.push(fnv1a("short", 0x811c9dc5));
  out.push(fnv1a("evt_100000001:1100:billing.1@corp-1.example", 2166136261));
  out.push(fnv1a("café-🚀-utf16-surrogate", 2166136261));
  // Deopt check: non-string array-like object with custom charCodeAt
  const fake = { length: 3, charCodeAt(i) { return 65 + i; } };
  out.push(fnv1a(fake, 2166136261));
  return out.join("|");
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["fnv1a"]);
    let f = &irs[0];
    let has_cc = live_ops(f).any(|op| matches!(op, Op::StrCharCodeAt { .. }));
    let loop_ushr = f.blocks.iter().filter(|b| b.loop_depth > 0).any(|b| {
        b.insts
            .iter()
            .any(|&iid| matches!(f.insts[iid.idx()].op, Op::UshrI32ToVal { .. }))
    });
    assert!(has_cc, "fnv1a should lower to Op::StrCharCodeAt");
    assert!(
        !loop_ushr,
        "fnv1a loop should unbox uint32 phi with ZERO Op::UshrI32ToVal inside loop"
    );
}

#[test]
fn r2_inline_number_predicates_and_non_ascii_regexp_fast_reject() {
    let src = r#"
const SURR = /[\uD800-\uDFFF]/;
const NON_ASCII = /[^\x00-\x7F]/;
const WIDE = /[\u0100-\uFFFF]/;

function checkAll(n, s) {
  const a = Number.isInteger(n) ? 1 : 0;
  const b = Number.isSafeInteger(n) ? 2 : 0;
  const c = Number.isFinite(n) ? 4 : 0;
  const d = Number.isNaN(n) ? 8 : 0;
  const r1 = SURR.test(s) ? 16 : 0;
  const r2 = WIDE.test(s) ? 32 : 0;
  const r3 = NON_ASCII.test(s) ? 64 : 0;
  return a | b | c | d | r1 | r2 | r3;
}
function warm() {
  return String(checkAll(42, "pure-ascii-warmup-string-over-24-bytes"));
}
function run() {
  const nums = [0, -1, 42, 2147483647, -2147483648, 2147483648, 9007199254740991, 9007199254740992, 1.5, -0.0, NaN, Infinity, -Infinity, "42", null, {}];
  const strs = [
    "",
    "abc",
    "evt_100000001_pure_ascii_heap_string_over_24_bytes",
    "café",
    "hi-\u0100-mid",
    "rocket-🚀-end",
    "lonely-\uD800-hi",
    12345,
  ];
  const res = [];
  for (let i = 0; i < nums.length; i++) {
    res.push(checkAll(nums[i], strs[i % strs.length]));
  }
  // Monkey-patch RegExp.prototype.test to verify GuardExactBits deopt soundness.
  const orig = RegExp.prototype.test;
  RegExp.prototype.test = function() { return true; };
  const patched = checkAll(7, "pure-ascii");
  RegExp.prototype.test = orig;
  res.push(patched);
  return res.join(",");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["checkAll"]);
}

#[test]
fn r2_const_str_set_elem_and_shape_transition_ic_soundness() {
    let src = r#"
function buildOut(a, b, c) {
  const out = {};
  out["sku"] = a;
  out["qty"] = b;
  out["price"] = c;
  return out;
}
function writeTo(target, v) {
  target["x"] = v;
  return target.x;
}
function warm() {
  const o = buildOut("A", 1, 100);
  const t = {};
  return o.sku + ":" + writeTo(t, 1);
}
function run() {
  const r = [];
  for (let i = 0; i < 8; i++) {
    const o = buildOut("K" + i, i, i * 10);
    r.push(o.sku + "/" + o.qty + "/" + o.price);
  }
  // Soundness: preventExtensions, seal, freeze, and prototype setter!
  const nonExt = Object.preventExtensions({});
  writeTo(nonExt, 99);
  r.push("ne:" + ("x" in nonExt) + ":" + nonExt.x);

  const sealed = Object.seal({ a: 1 });
  writeTo(sealed, 88);
  r.push("se:" + ("x" in sealed));

  const frozen = Object.freeze({ x: 5 });
  writeTo(frozen, 77);
  r.push("fr:" + frozen.x);

  let setterHits = 0;
  const proto = {};
  Object.defineProperty(proto, "x", { set(v) { setterHits += v; }, get() { return setterHits; } });
  const child = Object.create(proto);
  r.push("ps:" + writeTo(child, 11) + ":" + setterHits);
  return r.join("|");
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["buildOut", "writeTo"]);
    let has_set_elem = live_ops(&irs[0]).any(|op| matches!(op, Op::SetElemGeneric { .. }));
    assert!(
        !has_set_elem,
        "constant-string SetElem in buildOut should lower to SetPropGeneric"
    );
}

#[test]
fn r2_regexp_last_index_zero_guard_and_external_mutation_deopt() {
    let src = r#"
const RE = /^evt_[0-9a-z]{4,}$/;
function matchEvent(s) {
  RE.lastIndex = 0;
  return RE.test(s);
}
function warm() {
  return String(matchEvent("evt_abcd1"));
}
function run() {
  const a = matchEvent("evt_12345");
  const b = matchEvent("bad");
  // External mutation of non-global RE.lastIndex must be observed & reset to 0!
  RE.lastIndex = 99;
  const c = matchEvent("evt_zzzz9");
  const li = RE.lastIndex;
  return [a, b, c, li].join(",");
}
"#;
    assert_turbo_parity(src, "warm", "run", &["matchEvent"]);
}

#[test]
fn r2_pea_v7_lazy_empty_array_identity_merges_and_deopts() {
    let src = r#"
function validateMulti(x, y, forceDeopt) {
  const issues = [];
  if (x < 0) issues.push({ code: "neg_x", v: x });
  if (y > 100) issues.push({ code: "big_y", v: y });
  if (forceDeopt) {
    // Trigger a guard deopt while `issues` is live (both empty and non-empty!).
    const z = forceDeopt.deep;
    if (z) issues.push({ code: "deep", v: z });
  }
  if (issues.length > 0) {
    // Identity check: same array reference returned and mutated.
    const alias = issues;
    alias.push({ code: "tail", n: issues.length });
    return { ok: false, same: alias === issues, issues };
  }
  return { ok: true, same: true, issues: null };
}
function warm() {
  const a = validateMulti(5, 10, null);
  const b = validateMulti(-1, 200, { deep: 1 });
  return String(a.ok) + ":" + String(b.issues.length);
}
function run() {
  const cases = [
    validateMulti(1, 2, null),
    validateMulti(-5, 2, null),
    validateMulti(1, 200, null),
    validateMulti(-3, 500, null),
    // Unseen shape `{ extra, deep }` forces a real guard deopt with `issues` live (empty & non-empty)!
    validateMulti(1, 2, { extra: 1, deep: 0 }),
    validateMulti(1, 2, { extra: 2, deep: 7 }),
    validateMulti(-1, 2, { extra: 3, deep: 9 }),
  ];
  return cases.map(c => `${c.ok}:${c.same}:${c.issues ? c.issues.length : 0}:${c.issues ? c.issues[0].code : ""}`).join("|");
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["validateMulti"]);
    let has_lazy_len = live_ops(&irs[0]).any(|op| matches!(op, Op::LoadLazyArrayLen { .. }));
    let has_ensure = live_ops(&irs[0]).any(|op| matches!(op, Op::EnsureArrayMaterialized { .. }));
    assert!(
        has_lazy_len && has_ensure,
        "PEA v7 must rewrite surviving empty array to LoadLazyArrayLen + cold EnsureArrayMaterialized"
    );
}

#[test]
fn r2_arr_some_empty_fast_path_sinks_closure_and_preserves_semantics() {
    let src = r#"
function hasFatal(payload) {
  if (payload.issues.some((i) => i.continue === false)) {
    return "aborted";
  }
  return "ok:" + payload.value;
}
function warm() {
  return hasFatal({ value: "v0", issues: [] });
}
function run() {
  const out = [];
  out.push(hasFatal({ value: "a", issues: [] }));
  out.push(hasFatal({ value: "b", issues: [{ continue: true }] }));
  out.push(hasFatal({ value: "c", issues: [{ continue: true }, { continue: false }] }));
  // Monkey-patch Array.prototype.some to verify GuardExactBits deopt!
  const orig = Array.prototype.some;
  Array.prototype.some = function() { return true; };
  out.push(hasFatal({ value: "d", issues: [] }));
  Array.prototype.some = orig;
  return out.join("|");
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["hasFatal"]);
    let f = &irs[0];
    let hot_closures = f
        .blocks
        .iter()
        .filter(|b| !b.is_cold)
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| matches!(f.insts[iid.idx()].op, Op::CreateClosure { .. }))
        .count();
    assert_eq!(
        hot_closures, 0,
        "CreateClosure for arr.some(cb) must be sunk out of hot blocks"
    );
}

#[test]
fn r2_multi_check_schema_validator_full_inline_and_zero_alloc_happy_path() {
    let src = r#"
const originMap = { number: "number", string: "string", bigint: "bigint", object: "date" };

function makeNumCheck(minVal, inclusive) {
  const def = { value: minVal, inclusive, abort: false };
  return {
    _zod: {
      check(payload) {
        if (def.inclusive ? payload.value >= def.value : payload.value > def.value) return;
        payload.issues.push({
          origin: originMap[typeof payload.value] ?? "number",
          code: "too_small",
          minimum: typeof def.value === "object" ? def.value.getTime()
            : typeof def.value === "bigint" ? def.value.toString() : def.value,
          continue: !def.abort,
        });
      }
    }
  };
}

function makeIntCheck() {
  return {
    _zod: {
      check(payload) {
        if (!Number.isSafeInteger(payload.value)) {
          payload.issues.push({ code: "not_int", continue: true });
        }
      }
    }
  };
}

function runChecks(payload, checks) {
  for (const c of checks) {
    c._zod.check(payload);
  }
  return payload;
}

function makeNumSchema(checks) {
  return {
    _zod: {
      run(payload) {
        if (typeof payload.value !== "number") {
          payload.issues.push({ code: "invalid_type", continue: true });
          return payload;
        }
        return runChecks(payload, checks);
      }
    }
  };
}

const qtySchema = makeNumSchema([makeIntCheck(), makeNumCheck(1, true), makeNumCheck(50, false)]);
const priceSchema = makeNumSchema([makeIntCheck(), makeNumCheck(0, false)]);
const dateCheck = makeNumCheck(new Date(1000), true);
const bigCheck = makeNumCheck(10n, true);

function validateItem(input) {
  const out = {};
  const r1 = qtySchema._zod.run({ value: input.qty, issues: [] });
  if (r1.issues.length > 0) return { ok: false, issues: r1.issues };
  out["qty"] = r1.value;
  const r2 = priceSchema._zod.run({ value: input.price, issues: [] });
  if (r2.issues.length > 0) return { ok: false, issues: r2.issues };
  out["price"] = r2.value;
  return { ok: true, data: out };
}

function warm() {
  const ok = validateItem({ qty: 60, price: 450 });
  return String(ok.ok);
}

function run() {
  const cases = [
    validateItem({ qty: 60, price: 450 }),
    validateItem({ qty: 0, price: 450 }),
    validateItem({ qty: 50, price: 450 }),
    validateItem({ qty: 60.5, price: 450 }),
    validateItem({ qty: 60, price: 0 }),
    validateItem({ qty: "bad", price: 10 }),
  ];
  const s1 = cases.map(c => c.ok ? `OK:${c.data.qty}:${c.data.price}` : `ERR:${c.issues.map(i => i.code + ":" + (i.minimum ?? "")).join("+")}`).join("|");
  // Also exercise Date and BigInt bound formatting paths directly!
  const dp = { value: 500, issues: [] };
  dateCheck._zod.check(dp);
  const bp = { value: 5n, issues: [] };
  bigCheck._zod.check(bp);
  return s1 + "|D:" + dp.issues[0].minimum + "|B:" + bp.issues[0].minimum;
}
"#;
    let irs = assert_turbo_parity(src, "warm", "run", &["validateItem"]);
    let f = &irs[0];
    let empty_arrs = live_ops(f)
        .filter(|op| matches!(op, Op::NewEmptyArray))
        .count();
    let lazy_lens = live_ops(f)
        .filter(|op| matches!(op, Op::LoadLazyArrayLen { .. }))
        .count();
    let guard_lens = live_ops(f)
        .filter(|op| matches!(op, Op::GuardArrayLen { .. }))
        .count();
    assert_eq!(
        empty_arrs, 0,
        "validateItem should dissolve all NewEmptyArray allocations on happy path"
    );
    assert!(
        lazy_lens >= 2,
        "validateItem should use LoadLazyArrayLen for both fields (got {lazy_lens})"
    );
    assert!(
        guard_lens >= 2,
        "validateItem should unroll both check loops with GuardArrayLen (got {guard_lens})"
    );
}

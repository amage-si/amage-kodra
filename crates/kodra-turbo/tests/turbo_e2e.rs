//! End-to-end x86-64 machine-code parity & soundness tests for `kodra-turbo` (Tier-3).
//!
//! Every test warms up real JS in the interpreter, compiles the target chunk(s) directly to
//! x86-64 via [`TurboEngine`], executes the compiled machine code inside [`Vm`], and asserts
//! bit-exact parity (including `-0`, strings, exceptions, deopt/resume, and side-effect counts)
//! against a fresh pure-interpreter reference [`Vm`].

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::ir::Op;
use kodra_turbo::opt;
use kodra_turbo::verify::verify_func;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Value, Vm, JIT_TIER_TURBO};
use kodra_x64::exec_mem::ExecMem;

#[derive(Debug, PartialEq)]
enum OwnedVal {
    Undefined,
    Null,
    Bool(bool),
    /// Exact IEEE-754 bit pattern (distinguishes `-0.0` from `+0.0`!).
    NumBits(u64),
    Str(String),
    OtherBits(u64),
}

fn snapshot_val(vm: &Vm, v: Value) -> OwnedVal {
    if v.is_undefined() {
        OwnedVal::Undefined
    } else if v.is_null() {
        OwnedVal::Null
    } else if let Some(b) = v.as_bool() {
        OwnedVal::Bool(b)
    } else if let Some(n) = v.as_number() {
        OwnedVal::NumBits(if n.is_nan() { f64::NAN.to_bits() } else { n.to_bits() })
    } else if let Some(sid) = v.as_str_id() {
        OwnedVal::Str(vm.heap.strings[sid as usize].as_str().to_string())
    } else {
        OwnedVal::OtherBits(v.bits())
    }
}

struct E2eTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
}

impl JitBackend for E2eTurboBackend {
    fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
        self.turbo
            .compile_chunk(&mut self.exec_mem, vm, chunk_idx)
            .ok()
            .map(|(f, _)| f)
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

fn run_interp_vm(src: &str) -> Vm {
    let mut vm = Vm::new();
    let ast = kodra_parser::parse(src, &mut vm.interner).expect("parse failed");
    let prog = kodra_bytecode::compile(&ast, &mut vm.interner).expect("compile failed");
    vm.run_program(prog).expect("program execution failed");
    vm
}

fn find_chunk_by_name(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

/// Warm `src`, run an optional setup hook (e.g. seeding `vm.call_feedback` for own-property
/// method inlining), compile all named functions via `TurboEngine`, and install them into `vm`.
fn build_turbo_vm_with_setup(
    src: &str,
    target_fns: &[&str],
    setup: impl FnOnce(&mut Vm),
) -> Vm {
    let mut vm = run_interp_vm(src);
    setup(&mut vm);
    let mut backend = E2eTurboBackend {
        exec_mem: ExecMem::new(),
        turbo: TurboEngine::new(),
    };
    for &fname in target_fns {
        let idx = find_chunk_by_name(&vm, fname);
        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, &vm, idx)
            .unwrap_or_else(|why| panic!("TurboEngine failed to compile `{fname}`: {why}"));
        for r in roots {
            vm.push_host_root(r);
        }
        vm.jit_entries[idx] = Some(jit_fn);
        vm.jit_tiers[idx] = JIT_TIER_TURBO;
    }
    vm.set_jit_backend(Box::new(backend));
    vm
}

/// Warm `src`, compile all named functions via `TurboEngine`, install them into `vm`,
/// and return the VM ready for native x86-64 invocations.
fn build_turbo_vm(src: &str, target_fns: &[&str]) -> Vm {
    build_turbo_vm_with_setup(src, target_fns, |_| {})
}

fn call_global(vm: &mut Vm, fn_name: &str, args: &[Value]) -> Result<OwnedVal, String> {
    let atom = vm.interner.intern(fn_name);
    let fval = vm
        .get_global(atom)
        .unwrap_or_else(|| panic!("global `{fn_name}` not found"));
    vm.call_value(fval, Value::UNDEFINED, args)
        .map(|v| snapshot_val(vm, v))
        .map_err(|e| format!("{e:?}"))
}

fn global_val(vm: &mut Vm, name: &str) -> Value {
    let atom = vm.interner.intern(name);
    vm.get_global(atom)
        .unwrap_or_else(|| panic!("global `{name}` not found"))
}

fn eval_global_str(vm: &mut Vm, s: &str) -> Value {
    let sid = vm.heap.alloc_str(s);
    Value::from_str_id(sid)
}

#[test]
fn e2e_zod_payload_and_empty_issues_pea_zero_alloc_and_cold_error_sink() {
    // Part A: Verify PEA completely dissolves `{ value, issues: [] }` + dead error branch in IR!
    let pea_src = r#"
function fastPathOnly(x) {
  const box = { value: x, issues: [] };
  if (box.issues.length) {
    return -1;
  }
  return box.value * 2;
}
for (let i = 0; i < 20; i++) fastPathOnly(i);
"#;
    let vm_pea = run_interp_vm(pea_src);
    let idx = find_chunk_by_name(&vm_pea, "fastPathOnly");
    let (mut func, _) = SsaBuilder::build(&vm_pea, idx).expect("SsaBuilder must build fastPathOnly");
    opt::optimize(&mut func);
    verify_func(&func).expect("optimized fastPathOnly must verify");
    let live_allocs = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| {
            matches!(
                func.insts[iid.idx()].op,
                Op::NewObjectLiteral { .. } | Op::NewEmptyArray
            )
        })
        .count();
    assert_eq!(
        live_allocs, 0,
        "PEA must eliminate both payload object and empty issues array on dead-error path"
    );

    // Part B: Execute full Zod-style validator (both happy path AND cold error path) in native x64!
    let src = r#"
function checkStr(payload) {
  if (typeof payload.value !== "string") {
    payload.issues.push("not_string");
  }
  return payload;
}
function parseOrder(val) {
  const res = checkStr({ value: val, issues: [] });
  if (res.issues.length) {
    return "ERR:" + res.issues[0];
  }
  return res.value;
}
for (let i = 0; i < 30; i++) parseOrder("ord_" + i);
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["parseOrder"]);

    let ok_ref = eval_global_str(&mut vm_ref, "ORD-42");
    let ok_t3 = eval_global_str(&mut vm_t3, "ORD-42");
    assert_eq!(
        call_global(&mut vm_t3, "parseOrder", &[ok_t3]),
        call_global(&mut vm_ref, "parseOrder", &[ok_ref])
    );
    assert_eq!(
        call_global(&mut vm_t3, "parseOrder", &[Value::from_int(999)]),
        call_global(&mut vm_ref, "parseOrder", &[Value::from_int(999)])
    );
}

#[test]
fn e2e_switch_45_cases_char_dispatch_exact_parity() {
    // Direct regression for acorn `chunk=379` (`getTokenFromCode` 38+ case switch chain > 32 hops!).
    let src = r#"
function dispatch45(code) {
  let tag = 0;
  switch (code) {
    case 33: tag = 101; break;
    case 34: tag = 102; break;
    case 35: tag = 103; break;
    case 36: tag = 104; break;
    case 37: tag = 105; break;
    case 38: tag = 106; break;
    case 39: tag = 107; break;
    case 40: tag = 108; break;
    case 41: tag = 109; break;
    case 42: tag = 110; break;
    case 43: tag = 111; break;
    case 44: tag = 112; break;
    case 45: tag = 113; break;
    case 46: tag = 114; break;
    case 47: tag = 115; break;
    case 48: tag = 116; break;
    case 49: tag = 117; break;
    case 50: tag = 118; break;
    case 51: tag = 119; break;
    case 52: tag = 120; break;
    case 53: tag = 121; break;
    case 54: tag = 122; break;
    case 55: tag = 123; break;
    case 56: tag = 124; break;
    case 57: tag = 125; break;
    case 58: tag = 126; break;
    case 59: tag = 127; break;
    case 60: tag = 128; break;
    case 61: tag = 129; break;
    case 62: tag = 130; break;
    case 63: tag = 131; break;
    case 64: tag = 132; break;
    case 65: tag = 133; break;
    case 66: tag = 134; break;
    case 67: tag = 135; break;
    case 68: tag = 136; break;
    case 69: tag = 137; break;
    case 70: tag = 138; break;
    case 71: tag = 139; break;
    case 72: tag = 140; break;
    case 73: tag = 141; break;
    case 74: tag = 142; break;
    case 75: tag = 143; break;
    case 76: tag = 144; break;
    case 77: tag = 145; break;
    default: tag = -1; break;
  }
  return tag;
}
for (let c = 30; c <= 80; c++) dispatch45(c);
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["dispatch45"]);

    for code in 30..=80 {
        let got = call_global(&mut vm_t3, "dispatch45", &[Value::from_int(code)]);
        let exp = call_global(&mut vm_ref, "dispatch45", &[Value::from_int(code)]);
        assert_eq!(got, exp, "mismatch on switch case code={code}");
    }
    assert_eq!(vm_t3.jit_stats.jit_deopts, 0);
}

#[test]
fn e2e_neg_zero_mul_mod_and_neg_exact_parity() {
    // Regression for `-0` detection in `MulI32Checked`, `ModI32Checked`, and `NegI32Checked`!
    let src = r#"
function mulRes(a, b) {
  const x = (a | 0);
  const y = (b | 0);
  return x * y;
}
function modRes(a, b) {
  const x = (a | 0);
  const y = (b | 0);
  return x % y;
}
function negRes(a) {
  const x = (a | 0);
  return -x;
}
mulRes(3, 4);
modRes(7, 3);
negRes(5);
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["mulRes", "modRes", "negRes"]);

    for (a, b) in [(-5, 0), (0, -5), (5, 0), (-3, -4), (0, 0)] {
        assert_eq!(
            call_global(&mut vm_t3, "mulRes", &[Value::from_int(a), Value::from_int(b)]),
            call_global(&mut vm_ref, "mulRes", &[Value::from_int(a), Value::from_int(b)]),
            "mulRes({a}, {b}) -0/sign mismatch"
        );
    }
    for (a, b) in [(-4, 2), (4, 2), (-7, 3), (-6, -3)] {
        assert_eq!(
            call_global(&mut vm_t3, "modRes", &[Value::from_int(a), Value::from_int(b)]),
            call_global(&mut vm_ref, "modRes", &[Value::from_int(a), Value::from_int(b)]),
            "modRes({a}, {b}) -0/sign mismatch"
        );
    }
    for a in [0, 5, -5, i32::MIN] {
        assert_eq!(
            call_global(&mut vm_t3, "negRes", &[Value::from_int(a)]),
            call_global(&mut vm_ref, "negRes", &[Value::from_int(a)]),
            "negRes({a}) -0/overflow mismatch"
        );
    }
}

#[test]
fn e2e_polymorphic_4_shapes_switch_and_deopt_on_5th_shape() {
    let src = r#"
class S1 { constructor(v) { this.v = v; this.k = 1; } weight() { return this.v * 1.5; } }
class S2 { constructor(v) { this.pad = 0; this.v = v; this.k = 2; } weight() { return this.v * 2.0 + 1; } }
class S3 { constructor(v) { this.a = 1; this.b = 2; this.v = v; this.k = 3; } weight() { return this.v * 0.5; } }
class S4 { constructor(v) { this.k = 4; this.z = 9; this.v = v; } weight() { return this.v + 10; } }
class S5 { constructor(v) { this.q = 1; this.r = 2; this.s = 3; this.v = v; this.k = 5; } weight() { return this.v * 3; } }

function sumPoly(arr) {
  let acc = 0;
  for (let i = 0; i < arr.length; i++) {
    const it = arr[i];
    acc += it.weight() + it.k;
  }
  return acc;
}
const warmArr = [];
for (let i = 0; i < 40; i++) {
  const m = i & 3;
  warmArr.push(m === 0 ? new S1(i) : m === 1 ? new S2(i) : m === 2 ? new S3(i) : new S4(i));
}
sumPoly(warmArr);
const arrWith5th = warmArr.slice();
arrWith5th.push(new S5(11));
globalThis.__warmArr = warmArr;
globalThis.__arrWith5th = arrWith5th;
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["sumPoly"]);

    let w_ref = global_val(&mut vm_ref, "__warmArr");
    let w_t3 = global_val(&mut vm_t3, "__warmArr");
    assert_eq!(
        call_global(&mut vm_t3, "sumPoly", &[w_t3]),
        call_global(&mut vm_ref, "sumPoly", &[w_ref])
    );
    assert_eq!(vm_t3.jit_stats.jit_deopts, 0);

    let s5_ref = global_val(&mut vm_ref, "__arrWith5th");
    let s5_t3 = global_val(&mut vm_t3, "__arrWith5th");
    assert_eq!(
        call_global(&mut vm_t3, "sumPoly", &[s5_t3]),
        call_global(&mut vm_ref, "sumPoly", &[s5_ref])
    );
    assert!(vm_t3.jit_stats.jit_deopts >= 1);
}

#[test]
fn e2e_proxy_trap_and_prototype_mutation_invalidate_shape_guards() {
    let src = r#"
class Item {
  constructor(x) { this.x = x; }
}
Item.prototype.bonus = 5;

function readPlain(o) {
  return o.x + 1;
}
function readWithProto(it) {
  return it.x + it.bonus;
}

const plain = { x: 10 };
for (let i = 0; i < 20; i++) readPlain(plain);

const item = new Item(10);
for (let i = 0; i < 20; i++) readWithProto(item);

const proxied = new Proxy({ x: 10 }, {
  get(target, prop) { return target[prop] * 100; }
});
globalThis.__plain = plain;
globalThis.__proxied = proxied;
globalThis.__item = item;
globalThis.__mutateProto = function() { Item.prototype.bonus = 100; };
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["readPlain", "readWithProto"]);

    // 1. Plain object runs fast; Proxy MUST trigger trap (1001, not 11!).
    let p_ref = global_val(&mut vm_ref, "__plain");
    let p_t3 = global_val(&mut vm_t3, "__plain");
    assert_eq!(
        call_global(&mut vm_t3, "readPlain", &[p_t3]),
        call_global(&mut vm_ref, "readPlain", &[p_ref])
    );

    let px_ref = global_val(&mut vm_ref, "__proxied");
    let px_t3 = global_val(&mut vm_t3, "__proxied");
    assert_eq!(
        call_global(&mut vm_t3, "readPlain", &[px_t3]),
        Ok(OwnedVal::NumBits(1001.0f64.to_bits()))
    );
    assert_eq!(
        call_global(&mut vm_t3, "readPlain", &[px_t3]),
        call_global(&mut vm_ref, "readPlain", &[px_ref])
    );

    // 2. Prototype mutation MUST invalidate `GuardProtoEpoch`!
    let it_ref = global_val(&mut vm_ref, "__item");
    let it_t3 = global_val(&mut vm_t3, "__item");
    assert_eq!(
        call_global(&mut vm_t3, "readWithProto", &[it_t3]),
        Ok(OwnedVal::NumBits(15.0f64.to_bits()))
    );
    call_global(&mut vm_ref, "__mutateProto", &[]).unwrap();
    call_global(&mut vm_t3, "__mutateProto", &[]).unwrap();
    assert_eq!(
        call_global(&mut vm_t3, "readWithProto", &[it_t3]),
        Ok(OwnedVal::NumBits(110.0f64.to_bits()))
    );
    assert_eq!(
        call_global(&mut vm_t3, "readWithProto", &[it_t3]),
        call_global(&mut vm_ref, "readWithProto", &[it_ref])
    );
}

#[test]
fn e2e_upvalues_closed_and_open_mutable_reads_writes() {
    let src = r#"
function makeCounter(base) {
  const TOKENS = { a: 3, b: 7 };
  let total = base;
  function step(n) {
    for (let i = 0; i < n; i++) {
      total = total + ((i & 1) === 0 ? TOKENS.a : TOKENS.b);
    }
    return total;
  }
  function peek() {
    return total + TOKENS.a;
  }
  return { step, peek };
}
const c = makeCounter(10);
c.step(10);
globalThis.__step = c.step;
globalThis.__peek = c.peek;
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["step", "peek"]);

    assert_eq!(
        call_global(&mut vm_t3, "__step", &[Value::from_int(25)]),
        call_global(&mut vm_ref, "__step", &[Value::from_int(25)])
    );
    assert_eq!(
        call_global(&mut vm_t3, "__peek", &[]),
        call_global(&mut vm_ref, "__peek", &[])
    );
    assert_eq!(
        call_global(&mut vm_t3, "__step", &[Value::from_int(15)]),
        call_global(&mut vm_ref, "__step", &[Value::from_int(15)])
    );
}

#[test]
fn e2e_generic_strict_eq_mixed_types_zero_deopt_storm() {
    // Regression for `specialize_generic_ops` turning `x === 1` into `GuardI32(x)`!
    let src = r#"
function countMatches(arr) {
  let ones = 0;
  let nonZeros = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v === 1) ones++;
    if (v !== 0) nonZeros++;
  }
  return ones * 1000 + nonZeros;
}
const mixed = [0, 1, 2, undefined, null, "1", "0", 1.5, false, true, {}, 1, 0];
countMatches(mixed);
globalThis.__mixed = mixed;
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["countMatches"]);

    let m_ref = global_val(&mut vm_ref, "__mixed");
    let m_t3 = global_val(&mut vm_t3, "__mixed");
    assert_eq!(
        call_global(&mut vm_t3, "countMatches", &[m_t3]),
        call_global(&mut vm_ref, "countMatches", &[m_ref])
    );
    assert_eq!(
        vm_t3.jit_stats.jit_deopts, 0,
        "mixed-type === 1 / !== 0 must NOT cause a deopt storm"
    );
}

#[test]
fn e2e_deopt_mid_loop_i32_overflow_and_resume_exact() {
    let src = r#"
function addMany(start, n) {
  let s = start;
  for (let i = 0; i < n; i++) {
    s = s + 1;
  }
  return s;
}
addMany(0, 50);
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["addMany"]);

    // Overflow `i32::MAX` (`2_147_483_647`) mid-loop on iteration 8!
    let start = Value::from_int(2_147_483_640);
    let count = Value::from_int(20);
    assert_eq!(
        call_global(&mut vm_t3, "addMany", &[start, count]),
        call_global(&mut vm_ref, "addMany", &[start, count])
    );
    assert!(
        vm_t3.jit_stats.jit_deopts >= 1,
        "expected mid-loop overflow deopt"
    );
}

#[test]
fn e2e_inlined_throw_after_side_effect_does_not_duplicate_mutation() {
    // Regression: throwing inside an inlined callee after a heap write must NOT deopt to caller
    // and re-execute the heap write twice!
    let src = r#"
function bumpAndMaybeThrow(st, fail) {
  st.hits = st.hits + 1;
  if (fail) {
    throw new Error("boom");
  }
  return st.hits;
}
function runDriver(st, fail) {
  return bumpAndMaybeThrow(st, fail);
}
const warmSt = { hits: 0 };
for (let i = 0; i < 20; i++) runDriver(warmSt, false);
globalThis.__freshSt = { hits: 0 };
"#;
    let mut vm_t3 = build_turbo_vm(src, &["runDriver"]);
    let st_atom = vm_t3.interner.intern("__freshSt");
    let st_val = vm_t3.get_global(st_atom).unwrap();

    let res = call_global(&mut vm_t3, "runDriver", &[st_val, Value::TRUE]);
    assert!(res.is_err(), "expected runDriver(st, true) to throw");

    let hits_atom = vm_t3.interner.intern("hits");
    let st_oid = st_val.as_obj_id().unwrap();
    let hits = vm_t3
        .heap
        .get_own_prop(st_oid, hits_atom)
        .unwrap()
        .as_number()
        .unwrap();
    assert_eq!(
        hits, 1.0,
        "side effect before inlined throw must run EXACTLY once, got {hits}"
    );
}

#[test]
fn e2e_array_spread_cold_error_path_zod_style() {
    // Exact `ZOD_DYN` pattern: `["orderId", ...iss.path]` in the cold error path!
    let src = r#"
function validateOrderField(input, fail) {
  const key = { value: input.orderId, issues: [] };
  if (fail) {
    key.issues.push({ path: ["sub", "leaf"] });
  }
  if (key.issues.length) {
    const iss = key.issues[0];
    iss.path = iss.path ? ["orderId", ...iss.path] : ["orderId"];
    return iss.path[0] + "." + iss.path[1] + "." + iss.path[2];
  }
  return key.value;
}
const sample = { orderId: "ORD-77" };
for (let i = 0; i < 20; i++) validateOrderField(sample, false);
globalThis.__sample = sample;
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["validateOrderField"]);

    let s_ref = global_val(&mut vm_ref, "__sample");
    let s_t3 = global_val(&mut vm_t3, "__sample");
    assert_eq!(
        call_global(&mut vm_t3, "validateOrderField", &[s_t3, Value::FALSE]),
        call_global(&mut vm_ref, "validateOrderField", &[s_ref, Value::FALSE])
    );
    assert_eq!(
        call_global(&mut vm_t3, "validateOrderField", &[s_t3, Value::TRUE]),
        call_global(&mut vm_ref, "validateOrderField", &[s_ref, Value::TRUE])
    );
}

#[test]
fn e2e_require_object_coercible_destructuring_and_null_throw() {
    // Exact `yaml`/`acorn` destructuring pattern (`RequireObjectCoercible`)!
    let src = r#"
function unpackPair(obj) {
  const { a, b } = obj;
  return a * 10 + b;
}
for (let i = 0; i < 20; i++) unpackPair({ a: i, b: i + 1 });
globalThis.__pair = { a: 7, b: 3 };
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["unpackPair"]);

    let p_ref = global_val(&mut vm_ref, "__pair");
    let p_t3 = global_val(&mut vm_t3, "__pair");
    assert_eq!(
        call_global(&mut vm_t3, "unpackPair", &[p_t3]),
        call_global(&mut vm_ref, "unpackPair", &[p_ref])
    );
    assert!(
        call_global(&mut vm_t3, "unpackPair", &[Value::NULL]).is_err(),
        "destructuring null must throw TypeError"
    );
    assert!(
        call_global(&mut vm_t3, "unpackPair", &[Value::UNDEFINED]).is_err(),
        "destructuring undefined must throw TypeError"
    );
}

#[test]
fn e2e_concat_str_template_create_closure_and_regexp_const() {
    // Exercises `ConcatStr` (template literal), `Const::RegExp`, and non-capturing `CreateClosure`!
    let src = r#"
function formatAndCheck(prefix, id, text) {
  const label = `${prefix}:${id}`;
  const re = /^[a-z]+\d+$/;
  const tagger = (s) => s + "!";
  return tagger(label) + ":" + (re.test(text) ? "Y" : "N");
}
for (let i = 0; i < 20; i++) formatAndCheck("k", i, "abc123");
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["formatAndCheck"]);

    let p1_r = eval_global_str(&mut vm_ref, "item");
    let t1_r = eval_global_str(&mut vm_ref, "order42");
    let p1_t = eval_global_str(&mut vm_t3, "item");
    let t1_t = eval_global_str(&mut vm_t3, "order42");
    assert_eq!(
        call_global(&mut vm_t3, "formatAndCheck", &[p1_t, Value::from_int(42), t1_t]),
        call_global(&mut vm_ref, "formatAndCheck", &[p1_r, Value::from_int(42), t1_r])
    );

    let p2_r = eval_global_str(&mut vm_ref, "item");
    let t2_r = eval_global_str(&mut vm_ref, "BAD-99");
    let p2_t = eval_global_str(&mut vm_t3, "item");
    let t2_t = eval_global_str(&mut vm_t3, "BAD-99");
    assert_eq!(
        call_global(&mut vm_t3, "formatAndCheck", &[p2_t, Value::from_int(99), t2_t]),
        call_global(&mut vm_ref, "formatAndCheck", &[p2_r, Value::from_int(99), t2_r])
    );
}

#[test]
fn e2e_bigint_relational_comparisons_and_mixed_sort_callback() {
    // Direct regression for the 2 Test262 TypedArray BigInt pillar tests:
    //   - `built-ins/TypedArray/prototype/filter/BigInt/values-are-set.js` (`v > 40n`)
    //   - `built-ins/TypedArray/prototype/sort/comparefn-grow.js` (same cmp closure reused across Number & BigInt!)
    let src = r#"
function cmp(a, b) {
  if (a < b) return -1;
  if (a > b) return 1;
  return 0;
}
function gt40(v) {
  return v > 40n;
}
// Warm `cmp` with plain numbers first, then reuse with BigInts!
for (let i = 0; i < 10; i++) cmp(i, i + 1);
const ba = new BigInt64Array([41n, 1n, 42n, 7n]);
gt40(ba[0]);
globalThis.__runBigIntCheck = function() {
  const f = ba.filter(gt40);
  const s = new BigInt64Array([10n, 9n, 8n, 7n]);
  s.sort(cmp);
  return `${f[0]},${f[1]}|${s[0]},${s[1]},${s[2]},${s[3]}`;
};
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["cmp", "gt40"]);

    assert_eq!(
        call_global(&mut vm_t3, "__runBigIntCheck", &[]),
        call_global(&mut vm_ref, "__runBigIntCheck", &[])
    );
    assert_eq!(
        call_global(&mut vm_t3, "__runBigIntCheck", &[]),
        Ok(OwnedVal::Str("41,42|7,8,9,10".to_string()))
    );
}

#[test]
fn e2e_fast_natives_string_array_regexp_map_set_exact_parity() {
    // Exercises fast-native inline dispatch targets:
    // `charCodeAt`, `slice`, `indexOf`, `startsWith`, `toLowerCase`, `String.length`,
    // `Array.push`, `Array.pop`, `Array.isArray`, `RegExp.test`, `Map.get/has/set`,
    // `Set.has/add`, and `Object.keys`!
    let src = r#"
function runFastNatives(str, re, map, set, obj) {
  let acc = 0;
  const n = str.length;
  for (let i = 0; i < n; i++) {
    acc += str.charCodeAt(i);
  }
  const sub = str.slice(1, 5).toLowerCase();
  const idx = sub.indexOf("bc");
  const sw = sub.startsWith("ab") ? 10 : 0;

  const arr = [];
  arr.push(acc);
  arr.push(idx);
  const popped = arr.pop();
  const isArr = Array.isArray(arr) ? 1 : 0;
  const isNotArr = Array.isArray(obj) ? 100 : 0;

  const hit = re.test(str) ? 7 : 0;

  map.set("k", acc + popped);
  const hasK = map.has("k") ? 1 : 0;
  const gotK = map.get("k");

  set.add(42);
  const has42 = set.has(42) ? 1 : 0;
  const keysLen = Object.keys(obj).length;

  return acc + idx + sw + popped + isArr + isNotArr + hit + hasK + gotK + has42 + keysLen;
}
const re = /^[A-Za-z0-9_]+$/;
const map = new Map();
const set = new Set();
const obj = { a: 1, b: 2, c: 3 };
for (let i = 0; i < 20; i++) runFastNatives("xAbCd_99", re, map, set, obj);
globalThis.__re = re;
globalThis.__map = map;
globalThis.__set = set;
globalThis.__obj = obj;
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["runFastNatives"]);

    let s_r = eval_global_str(&mut vm_ref, "zAbCdEf_123");
    let re_r = global_val(&mut vm_ref, "__re");
    let map_r = global_val(&mut vm_ref, "__map");
    let set_r = global_val(&mut vm_ref, "__set");
    let obj_r = global_val(&mut vm_ref, "__obj");

    let s_t = eval_global_str(&mut vm_t3, "zAbCdEf_123");
    let re_t = global_val(&mut vm_t3, "__re");
    let map_t = global_val(&mut vm_t3, "__map");
    let set_t = global_val(&mut vm_t3, "__set");
    let obj_t = global_val(&mut vm_t3, "__obj");

    assert_eq!(
        call_global(&mut vm_t3, "runFastNatives", &[s_t, re_t, map_t, set_t, obj_t]),
        call_global(&mut vm_ref, "runFastNatives", &[s_r, re_r, map_r, set_r, obj_r])
    );
}

#[test]
fn e2e_gc_safepoint_large_alloc_loop_no_oom_exact_parity() {
    // Regression for `L5_zod` GC safepoint bug: allocating tens of thousands of temporary
    // escaping objects inside a single Turbo-compiled loop MUST trigger GC cleanly via
    // `GcSafepoint` without leaking or crashing!
    let src = r#"
function allocStorm(n) {
  let last = 0;
  let keep = null;
  for (let i = 0; i < n; i++) {
    const obj = { a: i, b: i + 1, c: [i, i + 2] };
    if ((i & 15) === 0) keep = obj;
    last = (last + obj.a + obj.c[1]) | 0;
  }
  return last + keep.b;
}
allocStorm(500);
"#;
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["allocStorm"]);

    // 40,000 iterations * 2 heap allocs = 80,000 objects -> guarantees multiple GC cycles!
    let n = Value::from_int(40_000);
    assert_eq!(
        call_global(&mut vm_t3, "allocStorm", &[n]),
        call_global(&mut vm_ref, "allocStorm", &[n])
    );
}

#[test]
fn e2e_zod_currency_set_has_diamond_zero_alloc_happy_path_and_cold_loop_sink() {
    // Locks in the historic `zod@4.6.7` `currency` zero-alloc milestone:
    //   - Inlined `enumSchema._zod.run({ value: input.currency, issues: [] })` with `Set.has`
    //   - `CallFastNative(Array.push)` inside the cold error arm
    //   - Cold error loop `for (let i = 0; i < key.issues.length; i++) errLog.push(key.issues[i])`
    //   - `"currency" in input` + `out.currency = key.value`
    //
    // Verifies:
    //   1. Optimized IR has ZERO `NewEmptyArray` / `NewObjectLiteral` in the entry/happy block!
    //   2. 1,000 live x86-64 happy-path calls allocate **0 heap objects** (`objects.len()` delta == 0)!
    //   3. Cold error path, missing-key path, AND monkey-patched `Array.prototype.push` all match
    //      the pure interpreter bit-for-bit!
    let src = r#"
const enumSchema = (() => {
  const allowed = new Set(["USD", "EUR", "BRL"]);
  return {
    _zod: {
      run(payload) {
        if (!allowed.has(payload.value)) {
          payload.issues.push({ code: "invalid_value", input: payload.value });
        }
        return payload;
      }
    }
  };
})();
function validateCurrency(input, out, errLog) {
  const key = enumSchema._zod.run({ value: input.currency, issues: [] });
  const present = "currency" in input;
  if (key.issues.length) {
    for (let i = 0; i < key.issues.length; i++) {
      errLog.push(key.issues[i]);
    }
  }
  if (present) {
    const v = key.value;
    out["currency"] = v;
  }
  return out.currency;
}
function snapshotOut(out, errLog) {
  const last = errLog.length ? errLog[errLog.length - 1] : null;
  const tail = last ? last.code + ":" + last.input : "ok";
  return out.currency + "|" + errLog.length + "|" + tail;
}
const warmOut = { currency: "" };
const warmErr = [];
const samples = [{ currency: "USD" }, { currency: "EUR" }, { currency: "BRL" }];
for (let i = 0; i < 30; i++) {
  validateCurrency(samples[i % 3], warmOut, warmErr);
}
// Warm the cold error arm once (just like real R1_zod / L5_zod with invalid records)
// so `Array.prototype.push` and the error object literal shape ICs are initialized!
validateCurrency({ currency: "XXX" }, { currency: "" }, []);
globalThis.__validIn = { currency: "BRL" };
globalThis.__badIn = { currency: "BTC" };
globalThis.__missingIn = { other: 1 };
globalThis.__out = { currency: "INIT" };
globalThis.__errLog = [];
globalThis.__runPatchedPushError = function() {
  const origPush = Array.prototype.push;
  let spyHits = 0;
  Array.prototype.push = function(x) {
    spyHits++;
    return origPush.call(this, x && typeof x === "object" ? { code: "PATCHED:" + x.code, input: x.input } : x);
  };
  const localOut = { currency: "" };
  const localErr = [];
  try {
    validateCurrency(globalThis.__badIn, localOut, localErr);
  } finally {
    Array.prototype.push = origPush;
  }
  return snapshotOut(localOut, localErr) + "|spy=" + spyHits;
};
"#;

    let seed_zod_call_feedback = |vm: &mut Vm| {
        let caller_idx = find_chunk_by_name(vm, "validateCurrency");
        let run_idx = find_chunk_by_name(vm, "run");
        let call_pc = vm.program.chunks[caller_idx]
            .code
            .iter()
            .position(|ins| ins.op == kodra_bytecode::Op::CallThis)
            .expect("validateCurrency must contain CallThis for enumSchema._zod.run") as u32;
        vm.record_call_feedback(caller_idx, call_pc, run_idx as u32, u32::MAX);
    };

    // 1. Structural IR proof: entry block allocates ZERO wrapper objects/arrays!
    let mut vm_ir = run_interp_vm(src);
    seed_zod_call_feedback(&mut vm_ir);
    let idx = find_chunk_by_name(&vm_ir, "validateCurrency");
    let (mut func, _) =
        SsaBuilder::build(&vm_ir, idx).expect("SsaBuilder must build validateCurrency");
    opt::optimize(&mut func);
    verify_func(&func).expect("optimized validateCurrency IR must verify");
    let entry_allocs = func.blocks[0]
        .insts
        .iter()
        .filter(|&&iid| {
            matches!(
                func.insts[iid.idx()].op,
                Op::NewObjectLiteral { .. } | Op::NewEmptyArray
            )
        })
        .count();
    if entry_allocs != 0 {
        let mut dump = String::new();
        for b in &func.blocks {
            if b.insts.is_empty() {
                continue;
            }
            dump.push_str(&format!("bb{} (preds={:?}):\n", b.id.0, b.preds));
            for &iid in &b.insts {
                let inst = func.insts[iid.idx()];
                dump.push_str(&format!("  v{:?} = {:?} (pc={})\n", inst.result.0, inst.op, inst.bytecode_pc));
            }
        }
        panic!("entry_allocs={entry_allocs} (expected 0):\n{dump}");
    }

    // 2. Live x86-64 zero-allocation proof on 1,000 happy-path calls!
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm_with_setup(src, &["validateCurrency"], seed_zod_call_feedback);

    let v_t3 = global_val(&mut vm_t3, "__validIn");
    let o_t3 = global_val(&mut vm_t3, "__out");
    let e_t3 = global_val(&mut vm_t3, "__errLog");
    // Prime once, then measure 1,000 consecutive happy-path calls -> 0 heap object & 0 string allocs!
    let _ = call_global(&mut vm_t3, "validateCurrency", &[v_t3, o_t3, e_t3]).unwrap();
    let objs_before = vm_t3.heap.objects.len();
    let allocs_before = vm_t3.heap.alloc_since_gc;
    for _ in 0..1000 {
        let r = call_global(&mut vm_t3, "validateCurrency", &[v_t3, o_t3, e_t3]).unwrap();
        assert_eq!(r, OwnedVal::Str("BRL".to_string()));
    }
    let objs_after = vm_t3.heap.objects.len();
    let allocs_after = vm_t3.heap.alloc_since_gc;
    assert_eq!(
        objs_after - objs_before,
        0,
        "1,000 happy-path validateCurrency calls allocated {} heap objects (expected 0!)",
        objs_after - objs_before
    );
    assert_eq!(
        allocs_after - allocs_before,
        0,
        "1,000 happy-path validateCurrency calls incremented alloc_since_gc by {} (expected 0!)",
        allocs_after - allocs_before
    );

    // 3. Bit-exact parity across happy path, cold error path (sunk allocs + loop), missing key,
    //    AND monkey-patched `Array.prototype.push`!
    let v_ref = global_val(&mut vm_ref, "__validIn");
    let o_ref = global_val(&mut vm_ref, "__out");
    let e_ref = global_val(&mut vm_ref, "__errLog");
    assert_eq!(
        call_global(&mut vm_t3, "validateCurrency", &[v_t3, o_t3, e_t3]),
        call_global(&mut vm_ref, "validateCurrency", &[v_ref, o_ref, e_ref])
    );
    assert_eq!(
        call_global(&mut vm_t3, "snapshotOut", &[o_t3, e_t3]),
        call_global(&mut vm_ref, "snapshotOut", &[o_ref, e_ref])
    );

    let b_t3 = global_val(&mut vm_t3, "__badIn");
    let b_ref = global_val(&mut vm_ref, "__badIn");
    assert_eq!(
        call_global(&mut vm_t3, "validateCurrency", &[b_t3, o_t3, e_t3]),
        call_global(&mut vm_ref, "validateCurrency", &[b_ref, o_ref, e_ref])
    );
    assert_eq!(
        call_global(&mut vm_t3, "snapshotOut", &[o_t3, e_t3]),
        call_global(&mut vm_ref, "snapshotOut", &[o_ref, e_ref])
    );

    let m_t3 = global_val(&mut vm_t3, "__missingIn");
    let m_ref = global_val(&mut vm_ref, "__missingIn");
    assert_eq!(
        call_global(&mut vm_t3, "validateCurrency", &[m_t3, o_t3, e_t3]),
        call_global(&mut vm_ref, "validateCurrency", &[m_ref, o_ref, e_ref])
    );
    assert_eq!(
        call_global(&mut vm_t3, "snapshotOut", &[o_t3, e_t3]),
        call_global(&mut vm_ref, "snapshotOut", &[o_ref, e_ref])
    );

    assert_eq!(
        call_global(&mut vm_t3, "__runPatchedPushError", &[]),
        call_global(&mut vm_ref, "__runPatchedPushError", &[])
    );
}

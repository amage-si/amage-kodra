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

#[test]
fn e2e_zod_multi_check_string_min_max_zero_alloc_happy_path_via_escape_min_cut() {
    // Locks in PEA v5 Multi-Sink Escape Min-Cut (`\partial E_esc`) end-to-end in real x86-64:
    //   `z.string().min(2).max(8)` has 3 disjoint cold error branches (`typeof`, `len < 2`,
    //   `len > 8`) converging at `join` -> cold error loop -> `happy`!
    //   Single-target sinking gave up (`LCD(err1, err2, err3) == entry`), whereas PEA v5
    //   multi-sinks `issues = []` ONLY onto `{err1, err2, err3}` with a `BlockParam` at `join`!
    //
    // Proves:
    //   1. `entry` allocates **0** `NewObjectLiteral` / `NewEmptyArray` in optimized SSA IR.
    //   2. 1,000 live x86-64 happy-path calls allocate **0 heap objects & 0 strings**!
    //   3. All 3 distinct error branches (`typeof`, `too_small`, `too_big`) + happy path match
    //      the pure interpreter bit-for-bit!
    let src = r#"
const strSchema = (() => {
  return {
    _zod: {
      run(payload) {
        const v = payload.value;
        if (typeof v !== "string") {
          payload.issues.push({ code: "invalid_type", got: v });
          return payload;
        }
        if (v.length < 2) {
          payload.issues.push({ code: "too_small", got: v });
          return payload;
        }
        if (v.length > 8) {
          payload.issues.push({ code: "too_big", got: v });
          return payload;
        }
        return payload;
      }
    }
  };
})();
function validateCode(input, out, errLog) {
  const key = strSchema._zod.run({ value: input.code, issues: [] });
  if (key.issues.length) {
    for (let i = 0; i < key.issues.length; i++) {
      errLog.push(key.issues[i]);
    }
  }
  const v = key.value;
  out["code"] = v;
  return out.code;
}
function snapCode(out, errLog) {
  const last = errLog.length ? errLog[errLog.length - 1] : null;
  const tail = last ? last.code + ":" + last.got : "ok";
  return out.code + "|" + errLog.length + "|" + tail;
}
const warmOut = { code: "" };
const warmErr = [];
const goodSamples = [{ code: "AB" }, { code: "ORD123" }, { code: "ZOD4" }];
for (let i = 0; i < 30; i++) {
  validateCode(goodSamples[i % 3], warmOut, warmErr);
}
// Warm all 3 cold error arms once so every IC / error literal shape is initialized.
validateCode({ code: 42 }, { code: "" }, []);
validateCode({ code: "A" }, { code: "" }, []);
validateCode({ code: "TOO_LONG_STRING" }, { code: "" }, []);
globalThis.__good = { code: "ORD123" };
globalThis.__errType = { code: 99 };
globalThis.__errSmall = { code: "X" };
globalThis.__errBig = { code: "ABCDEFGHIJ" };
globalThis.__out = { code: "INIT" };
globalThis.__errLog = [];
"#;

    let seed_call_feedback = |vm: &mut Vm| {
        let caller_idx = find_chunk_by_name(vm, "validateCode");
        let run_idx = find_chunk_by_name(vm, "run");
        let call_pc = vm.program.chunks[caller_idx]
            .code
            .iter()
            .position(|ins| ins.op == kodra_bytecode::Op::CallThis)
            .expect("validateCode must contain CallThis for strSchema._zod.run") as u32;
        vm.record_call_feedback(caller_idx, call_pc, run_idx as u32, u32::MAX);
    };

    // 1. Structural IR proof: entry allocates ZERO wrapper objects or arrays!
    let mut vm_ir = run_interp_vm(src);
    seed_call_feedback(&mut vm_ir);
    let idx = find_chunk_by_name(&vm_ir, "validateCode");
    let (mut func, _) = SsaBuilder::build(&vm_ir, idx).expect("SsaBuilder must build validateCode");
    opt::optimize(&mut func);
    verify_func(&func).expect("optimized validateCode IR must verify");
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
            dump.push_str(&format!("bb{} (preds={:?}, params={:?}):\n", b.id.0, b.preds, b.params));
            for &iid in &b.insts {
                let inst = func.insts[iid.idx()];
                dump.push_str(&format!("  v{:?} = {:?} (pc={})\n", inst.result.0, inst.op, inst.bytecode_pc));
            }
        }
        panic!("entry_allocs={entry_allocs} (expected 0):\n{dump}");
    }

    // 2. Live x86-64 zero-allocation proof on 1,000 happy-path calls!
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm_with_setup(src, &["validateCode"], seed_call_feedback);

    let g_t3 = global_val(&mut vm_t3, "__good");
    let o_t3 = global_val(&mut vm_t3, "__out");
    let e_t3 = global_val(&mut vm_t3, "__errLog");
    let _ = call_global(&mut vm_t3, "validateCode", &[g_t3, o_t3, e_t3]).unwrap();
    let objs_before = vm_t3.heap.objects.len();
    let allocs_before = vm_t3.heap.alloc_since_gc;
    for _ in 0..1000 {
        let r = call_global(&mut vm_t3, "validateCode", &[g_t3, o_t3, e_t3]).unwrap();
        assert_eq!(r, OwnedVal::Str("ORD123".to_string()));
    }
    assert_eq!(
        vm_t3.heap.objects.len() - objs_before,
        0,
        "1,000 happy-path 3-check validateCode calls must allocate 0 heap objects!"
    );
    assert_eq!(
        vm_t3.heap.alloc_since_gc - allocs_before,
        0,
        "1,000 happy-path 3-check validateCode calls must allocate 0 strings/objects!"
    );

    // 3. Bit-exact parity across happy path AND all 3 distinct error branches!
    let o_ref = global_val(&mut vm_ref, "__out");
    let e_ref = global_val(&mut vm_ref, "__errLog");
    for case in ["__good", "__errType", "__errSmall", "__errBig"] {
        let in_t3 = global_val(&mut vm_t3, case);
        let in_ref = global_val(&mut vm_ref, case);
        assert_eq!(
            call_global(&mut vm_t3, "validateCode", &[in_t3, o_t3, e_t3]),
            call_global(&mut vm_ref, "validateCode", &[in_ref, o_ref, e_ref]),
            "return mismatch on case {case}"
        );
        assert_eq!(
            call_global(&mut vm_t3, "snapCode", &[o_t3, e_t3]),
            call_global(&mut vm_ref, "snapCode", &[o_ref, e_ref]),
            "errLog/out mismatch on case {case}"
        );
    }
}

#[test]
fn e2e_deopt_mat_plan_nested_zod_object_and_array_zero_alloc_hot_and_exact_deopt_resume() {
    // Live x86-64 proof of PEA v6 (`DeoptMatPlan` 2-phase cold lazy materialization):
    //   1. `iss = [x]`, `box = { value: x, issues: iss }`, `alias = box` are ALL live across
    //      `const y = z + 1` (which warms as `GuardI32(z)` + `AddI32Checked(z, 1)`).
    //   2. Optimized IR allocates **0** `NewObjectLiteral` / `NewArray` in `entry` AND populates
    //      `func.deopt_mat_plans` with a nested 2-object plan (`box` -> `VirtualObj(iss)` with
    //      `target_vregs.len() >= 2` preserving `box === alias`!).
    //   3. 1,000 live x86-64 hot-path calls (`z = 10`) allocate **0 heap objects & 0 strings**!
    //   4. Live `GuardI32` deopt (`z = 1.5`) AND live `AddI32Checked` overflow deopt
    //      (`z = 2147483647`) both fire the real x86-64 cold stub (`jit_deopts >= 1`), lazily
    //      materialize ONE `box` and ONE `iss` with `box === alias === true` AND
    //      `box.issues === iss === true`, and match the pure interpreter bit-for-bit!
    let src = r#"
function checkDeoptMat(x, z) {
  const iss = [x];
  const box = { value: x, issues: iss };
  const alias = box;
  const y = z + 1;
  if (y > 1000 || y !== (y | 0)) {
    const idOk = (box === alias && box.issues === iss) ? 1000 : -9999;
    return idOk + box.value + box.issues[0] + box.issues.length + y;
  }
  return box.value + iss[0] + iss.length + y;
}
for (let i = 0; i < 30; i++) checkDeoptMat(i, 10);
"#;

    // 1. Structural IR proof: entry allocates 0 objects/arrays AND `deopt_mat_plans` is active!
    let vm_ir = run_interp_vm(src);
    let idx = find_chunk_by_name(&vm_ir, "checkDeoptMat");
    let (mut func, _) =
        SsaBuilder::build(&vm_ir, idx).expect("SsaBuilder must build checkDeoptMat");
    opt::optimize(&mut func);
    verify_func(&func).expect("optimized checkDeoptMat IR must verify");
    let entry_allocs = func.blocks[0]
        .insts
        .iter()
        .filter(|&&iid| {
            matches!(
                func.insts[iid.idx()].op,
                Op::NewObjectLiteral { .. } | Op::NewArray { .. } | Op::NewEmptyArray
            )
        })
        .count();
    assert_eq!(
        entry_allocs, 0,
        "entry block of checkDeoptMat must have 0 allocations after PEA v6!"
    );
    let has_nested_aliased_plan = func.deopt_mat_plans.iter().any(|plan| {
        plan.len() >= 2
            && plan.iter().any(|o| {
                o.target_vregs.len() >= 2
                    && matches!(
                        &o.kind,
                        kodra_turbo::ir::VirtualDeoptKind::ObjectLiteral { fields, .. }
                            if fields.iter().any(|fv| matches!(fv, kodra_turbo::ir::DeoptMatVal::VirtualObj(_)))
                    )
            })
            && plan
                .iter()
                .any(|o| matches!(o.kind, kodra_turbo::ir::VirtualDeoptKind::DenseArray { .. }))
    });
    assert!(
        has_nested_aliased_plan,
        "expected nested ObjectLiteral+DenseArray DeoptMatPlan with >=2 aliased target_vregs; got {:?}",
        func.deopt_mat_plans
    );

    // 2. Live x86-64 zero-allocation proof on 1,000 hot calls!
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["checkDeoptMat"]);

    let _ = call_global(
        &mut vm_t3,
        "checkDeoptMat",
        &[Value::from_int(7), Value::from_int(10)],
    )
    .unwrap();
    let objs_before = vm_t3.heap.objects.len();
    let allocs_before = vm_t3.heap.alloc_since_gc;
    for _ in 0..1000 {
        let r = call_global(
            &mut vm_t3,
            "checkDeoptMat",
            &[Value::from_int(7), Value::from_int(10)],
        )
        .unwrap();
        assert_eq!(r, OwnedVal::NumBits(26.0f64.to_bits()));
    }
    assert_eq!(
        vm_t3.heap.objects.len() - objs_before,
        0,
        "1,000 hot checkDeoptMat calls must allocate 0 heap objects!"
    );
    assert_eq!(
        vm_t3.heap.alloc_since_gc - allocs_before,
        0,
        "1,000 hot checkDeoptMat calls must allocate 0 strings/objects!"
    );
    assert_eq!(
        call_global(
            &mut vm_t3,
            "checkDeoptMat",
            &[Value::from_int(7), Value::from_int(10)]
        ),
        call_global(
            &mut vm_ref,
            "checkDeoptMat",
            &[Value::from_int(7), Value::from_int(10)]
        )
    );

    // 3. Live GuardI32 deopt (`z = 1.5`): fires cold stub -> `turbo_deopt_materialize` -> exact `===`!
    let deopts_before = vm_t3.jit_stats.jit_deopts;
    let res_float_t3 = call_global(
        &mut vm_t3,
        "checkDeoptMat",
        &[Value::from_int(7), Value::from_f64(1.5)],
    );
    let res_float_ref = call_global(
        &mut vm_ref,
        "checkDeoptMat",
        &[Value::from_int(7), Value::from_f64(1.5)],
    );
    assert!(
        vm_t3.jit_stats.jit_deopts > deopts_before,
        "z = 1.5 must trigger a live Tier-3 deopt into turbo_deopt_materialize!"
    );
    assert_eq!(res_float_t3, res_float_ref);
    assert_eq!(res_float_t3.unwrap(), OwnedVal::NumBits(1017.5f64.to_bits()));

    // 4. Live AddI32Checked overflow deopt (`z = i32::MAX`) on a fresh compiled VM!
    let mut vm_ovf = build_turbo_vm(src, &["checkDeoptMat"]);
    let deopts_ovf_before = vm_ovf.jit_stats.jit_deopts;
    let res_ovf_t3 = call_global(
        &mut vm_ovf,
        "checkDeoptMat",
        &[Value::from_int(7), Value::from_int(i32::MAX)],
    );
    let res_ovf_ref = call_global(
        &mut vm_ref,
        "checkDeoptMat",
        &[Value::from_int(7), Value::from_int(i32::MAX)],
    );
    assert!(
        vm_ovf.jit_stats.jit_deopts > deopts_ovf_before,
        "z = i32::MAX must trigger a live AddI32Checked overflow deopt!"
    );
    assert_eq!(res_ovf_t3, res_ovf_ref);
    assert_eq!(
        res_ovf_t3.unwrap(),
        OwnedVal::NumBits(2147484663.0f64.to_bits())
    );
}

#[test]
fn e2e_deopt_mat_plan_post_mutation_snapshot_before_deopt() {
    // Live x86-64 proof of exact pre-guard vs post-guard mutation snapshotting in `DeoptMatPlan`:
    //   - `o.a = x + 5` BEFORE `const y = z + 1` MUST be materialized as `x + 5` on deopt!
    //   - `o.b = y` AFTER `const y = z + 1` MUST NOT bleed into the pre-guard `DeoptMatPlan`,
    //     so `const prevB = o.b` reads `10` (not `y`!) when resuming in the interpreter!
    //   - Entire optimized function has **0** `NewObjectLiteral` instructions across ALL blocks!
    let src = r#"
function mutateAcrossDeopt(x, z) {
  const o = { a: 0, b: 10 };
  o.a = x + 5;
  const y = z + 1;
  const prevB = o.b;
  o.b = y;
  return o.a * 1000 + prevB * 10 + o.b;
}
for (let i = 0; i < 30; i++) mutateAcrossDeopt(i, 10);
"#;

    // 1. Structural IR proof: 0 NewObjectLiteral anywhere in the function + non-empty DeoptMatPlan!
    let vm_ir = run_interp_vm(src);
    let idx = find_chunk_by_name(&vm_ir, "mutateAcrossDeopt");
    let (mut func, _) =
        SsaBuilder::build(&vm_ir, idx).expect("SsaBuilder must build mutateAcrossDeopt");
    opt::optimize(&mut func);
    verify_func(&func).expect("optimized mutateAcrossDeopt IR must verify");
    let total_allocs: usize = func
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|&&iid| matches!(func.insts[iid.idx()].op, Op::NewObjectLiteral { .. }))
        .count();
    assert_eq!(
        total_allocs, 0,
        "mutateAcrossDeopt must eliminate NewObjectLiteral completely across all blocks!"
    );
    assert!(
        func.deopt_mat_plans.iter().any(|p| !p.is_empty()),
        "mutateAcrossDeopt must populate DeoptMatPlan for o across z + 1!"
    );

    // 2. Live x86-64 zero-allocation proof on 1,000 hot calls!
    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["mutateAcrossDeopt"]);
    let _ = call_global(
        &mut vm_t3,
        "mutateAcrossDeopt",
        &[Value::from_int(7), Value::from_int(10)],
    )
    .unwrap();
    let objs_before = vm_t3.heap.objects.len();
    let allocs_before = vm_t3.heap.alloc_since_gc;
    for _ in 0..1000 {
        let r = call_global(
            &mut vm_t3,
            "mutateAcrossDeopt",
            &[Value::from_int(7), Value::from_int(10)],
        )
        .unwrap();
        assert_eq!(r, OwnedVal::NumBits(12111.0f64.to_bits()));
    }
    assert_eq!(vm_t3.heap.objects.len() - objs_before, 0);
    assert_eq!(vm_t3.heap.alloc_since_gc - allocs_before, 0);

    // 3. Live GuardI32 deopt (`z = 1.5`) -> `prevB` MUST be 10, `o.a` MUST be 12, `o.b` MUST be 2.5!
    let deopts_before = vm_t3.jit_stats.jit_deopts;
    let r_f_t3 = call_global(
        &mut vm_t3,
        "mutateAcrossDeopt",
        &[Value::from_int(7), Value::from_f64(1.5)],
    );
    let r_f_ref = call_global(
        &mut vm_ref,
        "mutateAcrossDeopt",
        &[Value::from_int(7), Value::from_f64(1.5)],
    );
    assert!(vm_t3.jit_stats.jit_deopts > deopts_before);
    assert_eq!(r_f_t3, r_f_ref);
    assert_eq!(r_f_t3.unwrap(), OwnedVal::NumBits(12102.5f64.to_bits()));

    // 4. Live AddI32Checked overflow deopt (`z = i32::MAX`)!
    let mut vm_ovf = build_turbo_vm(src, &["mutateAcrossDeopt"]);
    let deopts_ovf_before = vm_ovf.jit_stats.jit_deopts;
    let r_ovf_t3 = call_global(
        &mut vm_ovf,
        "mutateAcrossDeopt",
        &[Value::from_int(7), Value::from_int(i32::MAX)],
    );
    let r_ovf_ref = call_global(
        &mut vm_ref,
        "mutateAcrossDeopt",
        &[Value::from_int(7), Value::from_int(i32::MAX)],
    );
    assert!(vm_ovf.jit_stats.jit_deopts > deopts_ovf_before);
    assert_eq!(r_ovf_t3, r_ovf_ref);
    assert_eq!(
        r_ovf_t3.unwrap(),
        OwnedVal::NumBits(2147495748.0f64.to_bits())
    );
}

#[test]
fn e2e_readonly_guard_shape_math_frozen_and_non_writable_strict_throw() {
    // Locks in `compute_written_obj_ptrs` in `codegen.rs`:
    //   1. Read-only `GuardShape` on `Math.floor`, `Object.freeze({ a, b })`, and a non-writable
    //      property defined via `Object.defineProperty(..., { writable: false })` MUST execute
    //      1,000 hot calls in Tier-3 x86-64 with **0 deopts** and bit-exact parity!
    //   2. Writing (`StoreOwnInline`) to a frozen or non-writable object MUST still deopt cleanly
    //      (`jit_deopts >= 1`): throwing `TypeError` in `"use strict"` mode and silently ignoring
    //      the write in sloppy mode (preserving original `.a` value)!
    let src = r#"
const FROZEN = Object.freeze({ a: 10, b: 25 });
const RO_OBJ = {};
Object.defineProperty(RO_OBJ, "k", { value: 7, writable: false, enumerable: true, configurable: false });

function readAll(x, frz, ro) {
  return Math.floor(x) + frz.a + frz.b + ro.k;
}
for (let i = 0; i < 30; i++) readAll(i + 0.75, FROZEN, RO_OBJ);

function writeStrict(o, v) {
  "use strict";
  o.a = v;
  return o.a;
}
function tryWriteStrict(o, v) {
  try {
    writeStrict(o, v);
    return "ok:" + o.a;
  } catch (e) {
    return e.name + ":" + o.a;
  }
}
function writeSloppy(o, v) {
  o.a = v;
  return o.a;
}
const mut1 = { a: 1, b: 2 };
const mut2 = { a: 1, b: 2 };
for (let i = 0; i < 30; i++) {
  writeStrict(mut1, i);
  writeSloppy(mut2, i);
}

const FROZEN_WRITE = Object.freeze({ a: 1, b: 2 });
const NON_WRITABLE = { a: 1, b: 2 };
Object.defineProperty(NON_WRITABLE, "a", { writable: false });

globalThis.__FROZEN = FROZEN;
globalThis.__RO_OBJ = RO_OBJ;
globalThis.__FROZEN_WRITE = FROZEN_WRITE;
globalThis.__NON_WRITABLE = NON_WRITABLE;
globalThis.__MUT_S = { a: 1, b: 2 };
"#;

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["readAll", "writeStrict", "writeSloppy"]);

    // 1. Read-only GuardShape on Math.floor + Object.freeze + defineProperty(writable:false): 0 deopts!
    let f_t3 = global_val(&mut vm_t3, "__FROZEN");
    let r_t3 = global_val(&mut vm_t3, "__RO_OBJ");
    let f_ref = global_val(&mut vm_ref, "__FROZEN");
    let r_ref = global_val(&mut vm_ref, "__RO_OBJ");
    let deopts_start = vm_t3.jit_stats.jit_deopts;
    for i in 0..1000 {
        let x = Value::from_f64((i as f64) + 0.9);
        let got = call_global(&mut vm_t3, "readAll", &[x, f_t3, r_t3]).unwrap();
        assert_eq!(got, OwnedVal::NumBits(((i + 42) as f64).to_bits()));
    }
    assert_eq!(
        vm_t3.jit_stats.jit_deopts - deopts_start,
        0,
        "read-only GuardShape on Math/frozen/non-writable must incur 0 deopts!"
    );
    assert_eq!(
        call_global(&mut vm_t3, "readAll", &[Value::from_f64(12.9), f_t3, r_t3]),
        call_global(&mut vm_ref, "readAll", &[Value::from_f64(12.9), f_ref, r_ref])
    );

    // 2. Mutable object write stays fast with 0 deopts!
    let mut_t3 = global_val(&mut vm_t3, "__MUT_S");
    let mut_ref = global_val(&mut vm_ref, "__MUT_S");
    assert_eq!(
        call_global(&mut vm_t3, "writeStrict", &[mut_t3, Value::from_int(99)]),
        call_global(&mut vm_ref, "writeStrict", &[mut_ref, Value::from_int(99)])
    );
    assert_eq!(vm_t3.jit_stats.jit_deopts - deopts_start, 0);

    // 3. Strict write to frozen object MUST deopt, throw TypeError, and leave `.a === 1`!
    let fw_t3 = global_val(&mut vm_t3, "__FROZEN_WRITE");
    let fw_ref = global_val(&mut vm_ref, "__FROZEN_WRITE");
    let deopts_before_fw = vm_t3.jit_stats.jit_deopts;
    let err_fw_t3 = call_global(&mut vm_t3, "tryWriteStrict", &[fw_t3, Value::from_int(777)]);
    let err_fw_ref = call_global(&mut vm_ref, "tryWriteStrict", &[fw_ref, Value::from_int(777)]);
    assert!(
        vm_t3.jit_stats.jit_deopts > deopts_before_fw,
        "strict write to Object.freeze must deopt!"
    );
    assert_eq!(err_fw_t3, err_fw_ref);
    assert_eq!(err_fw_t3.unwrap(), OwnedVal::Str("TypeError:1".to_string()));

    // 4. Strict write to defineProperty(writable:false) on a fresh Turbo VM MUST deopt & throw TypeError!
    let mut vm_nw = build_turbo_vm(src, &["writeStrict"]);
    let nw_t3 = global_val(&mut vm_nw, "__NON_WRITABLE");
    let nw_ref = global_val(&mut vm_ref, "__NON_WRITABLE");
    let deopts_before_nw = vm_nw.jit_stats.jit_deopts;
    let err_nw_t3 = call_global(&mut vm_nw, "tryWriteStrict", &[nw_t3, Value::from_int(888)]);
    let err_nw_ref = call_global(&mut vm_ref, "tryWriteStrict", &[nw_ref, Value::from_int(888)]);
    assert!(
        vm_nw.jit_stats.jit_deopts > deopts_before_nw,
        "strict write to writable:false property must deopt!"
    );
    assert_eq!(err_nw_t3, err_nw_ref);
    assert_eq!(err_nw_t3.unwrap(), OwnedVal::Str("TypeError:1".to_string()));

    // 5. Sloppy write to frozen object MUST deopt and silently keep `.a === 1`!
    let deopts_before_sloppy = vm_t3.jit_stats.jit_deopts;
    let res_sl_t3 = call_global(&mut vm_t3, "writeSloppy", &[fw_t3, Value::from_int(555)]);
    let res_sl_ref = call_global(&mut vm_ref, "writeSloppy", &[fw_ref, Value::from_int(555)]);
    assert!(vm_t3.jit_stats.jit_deopts > deopts_before_sloppy);
    assert_eq!(res_sl_t3, res_sl_ref);
    assert_eq!(res_sl_t3.unwrap(), OwnedVal::NumBits(1.0f64.to_bits()));
}

#[test]
fn e2e_strict_eq_and_abstract_eq_inline_strings_utf8_nullish_nan_neg_zero() {
    // Locks in `build_strict_eq_shared_stub` (inline <=24B JsStr qword compare via vm.strings_ptr),
    // `=== undefined/null/true/false` 4-insn fast paths, and `(x ^ TAG_PRIM) <= 1` (`== null/undefined`)!
    let src = r#"
function checkEqMatrix(a, b) {
  let mask = 0;
  if (a === b) mask |= 1;
  if (a !== b) mask |= 2;
  if (a === undefined) mask |= 4;
  if (a !== undefined) mask |= 8;
  if (a === null) mask |= 16;
  if (a !== null) mask |= 32;
  if (a === true) mask |= 64;
  if (a === false) mask |= 128;
  if (a == null) mask |= 256;
  if (a != null) mask |= 512;
  if (a == undefined) mask |= 1024;
  if (a != undefined) mask |= 2048;
  return mask;
}
function runAllChecks() {
  const s24 = "abcdefghijklmnopqrstuvwx";          // exact 24B ASCII boundary
  const s24_dyn = "abcdefghijkl" + "mnopqrstuvwx"; // distinct allocation, identical 24B
  const s24_diff0 = "Xbcdefghijklmnopqrstuvwx";    // mismatch at byte 0
  const s24_diff12 = "abcdefghijklXnopqrstuvwx";   // mismatch at byte 12 (qword 1)
  const s24_diff23 = "abcdefghijklmnopqrstuvwX";   // mismatch at byte 23 (last byte of qword 2!)
  const s25 = "abcdefghijklmnopqrstuvwxy";         // 25B (>24B heap string path)
  const s25_dyn = "abcdefghijklm" + "nopqrstuvwxy";
  const s25_diff24 = "abcdefghijklmnopqrstuvwxZ";  // mismatch at byte 24!
  const s40 = "0123456789012345678901234567890123456789";
  const s40_dyn = "01234567890123456789" + "01234567890123456789";
  const utf24 = "áéíóúâêîôûãõ";                   // 12 chars * 2 UTF-8 bytes = 24B!
  const utf24_dyn = "áéíóúâ" + "êîôûãõ";
  const utf24_diff = "áéíóúâ" + "êîôûãó";          // mismatch in final UTF-8 byte!
  const emo24 = "🚀🔥🏆🎉💎🌟";                      // 6 emoji * 4 UTF-8 bytes = 24B!
  const emo24_dyn = "🚀🔥🏆" + "🎉💎🌟";
  const emo24_diff = "🚀🔥🏆" + "🎉💎⭐";

  const pairs = [
    ["", "" + ""],
    ["a", "a"],
    ["USD", "U" + "SD"],
    ["USD", "EUR"],
    ["currency", "curr" + "ency"],
    ["0123456789abcdef", "01234567" + "89abcdef"],
    [s24, s24_dyn],
    [s24, s24_diff0],
    [s24, s24_diff12],
    [s24, s24_diff23],
    [s24, s25],
    [s25, s25_dyn],
    [s25, s25_diff24],
    [s40, s40_dyn],
    [utf24, utf24_dyn],
    [utf24, utf24_diff],
    [emo24, emo24_dyn],
    [emo24, emo24_diff],
    [undefined, undefined],
    [undefined, null],
    [null, null],
    [null, 0],
    [undefined, false],
    [true, true],
    [true, false],
    [true, 1],
    [false, 0],
    [0, -0],
    [-0, 0],
    [0, "0"],
    [NaN, NaN],
    [NaN, 0],
    [NaN, undefined],
    [{}, {}],
    ["", null],
    ["", false],
  ];
  let out = "";
  for (let i = 0; i < pairs.length; i++) {
    out += checkEqMatrix(pairs[i][0], pairs[i][1]) + ",";
  }
  return out;
}
// Warm up checkEqMatrix across diverse types so it compiles with full GenericStrictEq/GenericEq ops.
for (let i = 0; i < 20; i++) {
  checkEqMatrix("abc", "a" + "bc");
  checkEqMatrix(i, i);
  checkEqMatrix(null, undefined);
}
"#;

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["checkEqMatrix"]);

    let got_t3 = call_global(&mut vm_t3, "runAllChecks", &[]).unwrap();
    let got_ref = call_global(&mut vm_ref, "runAllChecks", &[]).unwrap();
    assert_eq!(got_t3, got_ref);
}

#[test]
fn e2e_guard_i32_from_f64_exact_int_zero_deopt_and_frac_neg_zero_overflow_deopt() {
    // Locks in Wave-3 `GuardI32(BoxF64)` fix (eliminating the 100% deopt in `14_tree_ast`
    // `buildAst` & `L3_acorn` `buildExprTree` while preserving exact JS semantics!):
    //   1. Exact integer `f64` results (`3.0`, `0.0`, `-42.0`, `i32::MAX`, `i32::MIN`) feeding into
    //      `% 3` / `% 97` MUST execute with exact parity (and 0 deopts on `f64` integers!).
    //   2. Non-i32 `f64` edge cases (`3.5`, `-0.0`, `1e12`, `-1e12`, `NaN`, `Infinity`) MUST
    //      deopt cleanly and match the pure interpreter bit-for-bit (including `-0.0` sign!).
    let src = r#"
function addMod(a, b) {
  const s = (a + 0.0) + b;
  const r = s % 3;
  return r === 0 && 1 / r === -Infinity ? -999 : r;
}
function buildMini(depth, seed) {
  if (depth === 0) {
    return { kind: 0, value: ((seed * 31 + 7) % 97) - 48 };
  }
  const op = (depth + seed) % 3;
  return {
    kind: 1,
    op,
    left: buildMini(depth - 1, seed * 2 + 1),
    right: buildMini(depth - 1, seed * 2 + 2),
  };
}
function sumMini(n) {
  if (n.kind === 0) return n.value;
  return (sumMini(n.left) + sumMini(n.right) + n.op) | 0;
}
function runMini(d, s) {
  return sumMini(buildMini(d, s));
}
for (let i = 0; i < 30; i++) addMod(i, 2);
runMini(6, 1);
runMini(6, 2);
"#;

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["addMod", "buildMini"]);

    // 1. Exact integer `f64` values (including i32::MAX/MIN boundary and `buildMini` recursion!):
    //    MUST execute with **0 deopts** (guards against `GuardI32(BoxF64)` deopt regression!).
    let deopts_exact_before = vm_t3.jit_stats.jit_deopts;
    let exact_int_cases: &[(Value, Value)] = &[
        (Value::from_f64(3.0), Value::from_f64(0.0)),
        (Value::from_f64(0.0), Value::from_f64(0.0)),
        (Value::from_f64(-42.0), Value::from_f64(1.0)),
        (Value::from_f64(1000.0), Value::from_f64(23.0)),
        (Value::from_f64(2147483640.0), Value::from_f64(7.0)),
        (Value::from_f64(-2147483640.0), Value::from_f64(-8.0)),
    ];
    for &(a, b) in exact_int_cases {
        assert_eq!(
            call_global(&mut vm_t3, "addMod", &[a, b]),
            call_global(&mut vm_ref, "addMod", &[a, b]),
            "exact int f64 parity failed on ({a:?}, {b:?})"
        );
    }
    assert_eq!(
        call_global(&mut vm_t3, "runMini", &[Value::from_int(8), Value::from_int(3)]),
        call_global(&mut vm_ref, "runMini", &[Value::from_int(8), Value::from_int(3)])
    );
    assert_eq!(
        vm_t3.jit_stats.jit_deopts - deopts_exact_before,
        0,
        "exact integer f64 values feeding GuardI32/% must incur 0 deopts!"
    );

    // 2. Non-i32 `f64` edge cases (fractional, `-0.0`, `> i32::MAX`, `< i32::MIN`, `NaN`, `Inf`):
    //    each tested on a fresh Turbo VM so every single edge case exercises the real x86-64 guard!
    let edge_cases: &[(f64, f64)] = &[
        (3.5, 0.0),
        (-3.5, 0.0),
        (-0.0, -0.0),
        (-6.0, 0.0), // `-6 % 3` is `-0.0`!
        (1e12, 0.0),
        (-1e12, 0.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
    ];
    for &(af, bf) in edge_cases {
        let mut vm_edge = build_turbo_vm(src, &["addMod"]);
        let got_t3 = call_global(&mut vm_edge, "addMod", &[Value::from_f64(af), Value::from_f64(bf)]);
        let got_ref = call_global(&mut vm_ref, "addMod", &[Value::from_f64(af), Value::from_f64(bf)]);
        assert_eq!(
            got_t3, got_ref,
            "edge f64 parity failed on addMod({af}, {bf})"
        );
    }
}

#[test]
fn e2e_upvalue_closure_chain_inlining_and_mutation_parity() {
    // Locks in Wave-3 upvalue closure-chain inlining (`11_closures_higher_order` pattern):
    //   1. `calc = makeTaxPipeline(rate, threshold, disc, fee)` calls 3 nested closures held in
    //      closed upvalues (`applyDiscount`, `applyTax`, `addFee`), each reading its OWN upvalues!
    //   2. Verifies TWO distinct pipeline instances (`calcA` vs `calcB`) NEVER cross-contaminate
    //      their captured upvalues across both discount branches (`>= threshold` and `< threshold`).
    //   3. Verifies TWO independent mutable open-upvalue counters (`c1` vs `c2`) keep isolated state
    //      across 1,000 invocations with bit-exact parity!
    let src = r#"
function makeTaxPipeline(rate, discountThreshold, discountRate, fee) {
  const applyDiscount = (amt) => (amt >= discountThreshold ? amt * (1 - discountRate) : amt);
  const applyTax = (amt) => amt * (1 + rate);
  const addFee = (amt) => amt + fee;
  const calc = (item) => {
    const base = item.qty * item.unit;
    return addFee(applyTax(applyDiscount(base)));
  };
  return calc;
}
function makeCounterAdder(seed) {
  let running = seed;
  let calls = 0;
  const step = (delta) => {
    calls++;
    running = (running + delta + (calls & 7)) | 0;
    return running;
  };
  return step;
}
const calcA = makeTaxPipeline(0.08, 150, 0.1, 2.5);
const calcB = makeTaxPipeline(0.15, 80, 0.25, 9.0);
const step1 = makeCounterAdder(13);
const step2 = makeCounterAdder(97);

const ITEMS = [];
for (let i = 0; i < 40; i++) {
  ITEMS.push({ id: i, qty: (i % 7) + 1, unit: 12.5 + (i % 40) });
}
function runPipelines() {
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < ITEMS.length; i++) {
    sumA += calcA(ITEMS[i]);
    sumB += calcB(ITEMS[i]);
  }
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < 200; i++) {
    s1 = step1(i & 15);
    s2 = step2((i * 3) & 15);
  }
  return Math.round(sumA * 100) + "|" + Math.round(sumB * 100) + "|" + s1 + "|" + s2;
}
// Warm up both branches & call feedback before compiling.
for (let i = 0; i < 5; i++) runPipelines();
"#;

    let seed_closure_feedback = |vm: &mut Vm| {
        let calc_idx = find_chunk_by_name(vm, "calc");
        let disc_idx = find_chunk_by_name(vm, "applyDiscount");
        let tax_idx = find_chunk_by_name(vm, "applyTax");
        let fee_idx = find_chunk_by_name(vm, "addFee");
        let call_pcs: Vec<u32> = vm.program.chunks[calc_idx]
            .code
            .iter()
            .enumerate()
            .filter_map(|(pc, ins)| (ins.op == kodra_bytecode::Op::Call).then_some(pc as u32))
            .collect();
        assert_eq!(call_pcs.len(), 3, "calc must have 3 Call sites");
        vm.record_call_feedback(calc_idx, call_pcs[0], disc_idx as u32, u32::MAX);
        vm.record_call_feedback(calc_idx, call_pcs[1], tax_idx as u32, u32::MAX);
        vm.record_call_feedback(calc_idx, call_pcs[2], fee_idx as u32, u32::MAX);
    };

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm_with_setup(
        src,
        &["calc", "step", "runPipelines"],
        seed_closure_feedback,
    );

    for _ in 0..5 {
        assert_eq!(
            call_global(&mut vm_t3, "runPipelines", &[]),
            call_global(&mut vm_ref, "runPipelines", &[])
        );
    }
}

#[test]
fn e2e_monomorphic_billing_loop_resumo_cobranca_zero_deopt_exact_parity() {
    // Locks in Wave-3 `04_resumo_cobranca` monomorphic loop promotion + BCE/safepoint-stride:
    //   - 5 loop accumulators (3 Float64 + 2 Int32), 6 monomorphic own inline loads, 0 calls!
    //   - Proves 0 deopts on 2,000 monomorphic invoices + clean deopt & exact parity on
    //     polymorphic 2nd shape and fractional `pago = 1.5`!
    let src = r#"
function makeFaturas(n) {
  const out = [];
  for (let i = 0; i < n; i++) {
    out.push({
      id: i,
      clienteId: i % 500,
      valor: 100 + (i % 900) * 1.5,
      pago: i % 3 === 0 ? 1 : 0,
      vencido: i % 5 === 0 ? 1 : 0,
      multa: i % 5 === 0 ? 12.5 : 0,
    });
  }
  return out;
}
function resumoCobranca(faturas) {
  let totalPago = 0;
  let totalAberto = 0;
  let totalVencido = 0;
  let qtdPagas = 0;
  let qtdVencidas = 0;
  const len = faturas.length;
  for (let i = 0; i < len; i++) {
    const f = faturas[i];
    if (f.pago === 1) {
      totalPago += f.valor;
      qtdPagas++;
    } else {
      totalAberto += f.valor;
      if (f.vencido === 1) {
        totalVencido += f.valor + f.multa;
        qtdVencidas++;
      }
    }
  }
  return (
    Math.round(totalPago * 10) +
    "|" +
    Math.round(totalAberto * 10) +
    "|" +
    Math.round(totalVencido * 10) +
    "|" +
    qtdPagas +
    "|" +
    qtdVencidas
  );
}
const mono = makeFaturas(2000);
resumoCobranca(mono);
const poly = makeFaturas(50);
poly.push({ extra: true, id: 99, clienteId: 1, valor: 250.5, pago: 0, vencido: 1, multa: 33.25 });
poly.push({ id: 100, clienteId: 2, valor: 100, pago: 1.5, vencido: 1, multa: 5 });
globalThis.__mono = mono;
globalThis.__poly = poly;
"#;

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["resumoCobranca"]);

    let mono_t3 = global_val(&mut vm_t3, "__mono");
    let mono_ref = global_val(&mut vm_ref, "__mono");
    let deopts_before = vm_t3.jit_stats.jit_deopts;
    for _ in 0..5 {
        assert_eq!(
            call_global(&mut vm_t3, "resumoCobranca", &[mono_t3]),
            call_global(&mut vm_ref, "resumoCobranca", &[mono_ref])
        );
    }
    assert_eq!(
        vm_t3.jit_stats.jit_deopts - deopts_before,
        0,
        "monomorphic resumoCobranca loop must execute with 0 deopts!"
    );

    // Polymorphic 2nd shape + fractional `pago = 1.5` must deopt cleanly with exact parity!
    let poly_t3 = global_val(&mut vm_t3, "__poly");
    let poly_ref = global_val(&mut vm_ref, "__poly");
    assert_eq!(
        call_global(&mut vm_t3, "resumoCobranca", &[poly_t3]),
        call_global(&mut vm_ref, "resumoCobranca", &[poly_ref])
    );
}

#[test]
fn e2e_string_length_and_char_code_at_validate_field_zero_deopt() {
    // Regression test for Convex `validateObjectField(fieldName)`:
    // A string with `.length` + `.startsWith` + `.charCodeAt` + indexed `s[0]` MUST NOT speculate
    // `GuardObjPtr + GuardDenseArray` (which caused 100% deopt storms on every document field!).
    let src = r#"
function validateField(s) {
  if (s.length > 1024) return -1;
  if (s.startsWith("$")) return -2;
  let sum = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 32 || c >= 127) return -3;
    sum += c;
  }
  return s[0] === "_" ? sum + 1 : sum;
}
validateField("_id");
validateField("catalogSku");
validateField("priceCents");
"#;

    let mut vm_ref = run_interp_vm(src);
    let mut vm_t3 = build_turbo_vm(src, &["validateField"]);
    let deopts_before = vm_t3.jit_stats.jit_deopts;

    for sample in ["_id", "catalogSku", "priceCents", "$bad", "ok_123", "a\x01b"] {
        let s_t3 = vm_t3.heap.alloc_string(sample.to_owned());
        let s_ref = vm_ref.heap.alloc_string(sample.to_owned());
        assert_eq!(
            call_global(&mut vm_t3, "validateField", &[Value::from_str_id(s_t3)]),
            call_global(&mut vm_ref, "validateField", &[Value::from_str_id(s_ref)]),
            "mismatch on validateField({sample:?})"
        );
    }
    assert_eq!(
        vm_t3.jit_stats.jit_deopts - deopts_before,
        0,
        "validateField on strings must run with 0 deopts!"
    );
}

/// Run `probe()` with `fns` compiled in Tier-3 and in the pure interpreter: both must return
/// `expected`. `setup` runs between warm-up and compilation (e.g. to age an inline cache).
fn assert_probe_with_setup(
    src: &str,
    fns: &[&str],
    expected: &str,
    setup: impl FnOnce(&mut Vm),
) -> Vm {
    let want = Ok(OwnedVal::Str(expected.to_string()));
    let mut vm_ref = run_interp_vm(src);
    assert_eq!(call_global(&mut vm_ref, "probe", &[]), want, "interpreter");
    let mut vm_t3 = build_turbo_vm_with_setup(src, fns, setup);
    assert_eq!(call_global(&mut vm_t3, "probe", &[]), want, "tier-3");
    vm_t3
}

fn assert_probe(src: &str, fns: &[&str], expected: &str) -> Vm {
    assert_probe_with_setup(src, fns, expected, |_| {})
}

// ---- Shapes proven before a write that can change them ----

#[test]
fn e2e_element_store_by_name_forgets_the_shape_proven_before_it() {
    // `o[k] = 7` with `k === "extra"` adds an own property that shadows the prototype's.
    let src = r#"
class P { constructor() { this.tag = 1; } }
P.prototype.extra = 0;
function f(o, k) { const t = o.tag; o[k] = 7; return o.extra + t; }
for (let i = 0; i < 20; i++) f(new P(), "zzz");
function probe() { return f(new P(), "zzz") + "|" + f(new P(), "extra"); }
"#;
    assert_probe(src, &["f"], "1|8");
}

#[test]
fn e2e_property_store_forgets_the_shape_of_every_alias() {
    let src = r#"
class P { constructor() { this.tag = 1; } }
P.prototype.extra = 0;
function f(a, b) { const t = a.tag; b.extra = 1; return a.extra + t; }
for (let i = 0; i < 20; i++) f(new P(), new P());
function probe() { const o = new P(); return f(new P(), new P()) + "|" + f(o, o); }
"#;
    assert_probe(src, &["f"], "1|2");
}

#[test]
fn e2e_inlined_method_sees_the_property_it_just_added_to_this() {
    // The block after the `if` is reached both with and without the store.
    let src = r#"
class Lazy {
  get2() { if (!this.cached) this.cached = 42; return this.cached; }
}
Lazy.prototype.cached = null;
function run(o) { return o.get2(); }
for (let i = 0; i < 20; i++) run(new Lazy());
function probe() { const o = new Lazy(); return run(o) + "|" + run(o); }
"#;
    assert_probe(src, &["run"], "42|42");
}

#[test]
fn e2e_inlined_callee_forgets_a_parameter_that_escapes_through_a_copy() {
    // The register of `b` is never written nor passed on: only its copy `c` is.
    let src = r#"
class Box { constructor() { this.tag = 1; } }
Box.prototype.extra = 0;
function grow(b) { b.extra = 5; }
class Worker {
  use(b, g) { const t = b.tag; const c = b; g(c); return b.extra + t; }
}
function run(w, b, g) { return b.tag + w.use(b, g); }
const w = new Worker();
const nop = (x) => x;
for (let i = 0; i < 20; i++) run(w, new Box(), nop);
function probe() { return run(w, new Box(), nop) + "|" + run(w, new Box(), grow); }
"#;
    assert_probe(src, &["run"], "2|7");
}

#[test]
fn e2e_coercion_in_an_addition_can_change_a_proven_shape() {
    let src = r#"
class P { constructor() { this.tag = 1; } }
P.prototype.extra = 0;
function f(o, v) { const t = o.tag; const s = t + v; return o.extra + s; }
for (let i = 0; i < 20; i++) f(new P(), i);
function probe() {
  const o = new P();
  return f(new P(), 1) + "|" + f(o, { valueOf() { o.extra = 5; return 1; } });
}
"#;
    assert_probe(src, &["f"], "2|7");
}

#[test]
fn e2e_inlined_method_comes_from_a_load_that_checked_the_prototype() {
    // `o.m` is loaded through the generic cache (site aged to megamorphic), then `o.x` proves the
    // shape of `o`: that says nothing about which `m` was loaded.
    let src = r#"
class A { constructor() { this.x = 1; } m(v) { return "old" + v; } }
function run(o) { return o.m(o.x); }
for (let i = 0; i < 20; i++) run(new A());
function probe() {
  const before = run(new A());
  A.prototype.m = function (v) { return "new" + v; };
  return before + "|" + run(new A());
}
"#;
    assert_probe_with_setup(src, &["run"], "old1|new1", |vm| {
        let idx = find_chunk_by_name(vm, "run");
        let m = vm.interner.intern("m");
        for ic in &mut vm.program.chunks[idx].prop_ics {
            if ic.atom == m {
                ic.state = 255;
            }
        }
    });
}

// ---- User code inside an inlined callee runs exactly once ----

#[test]
fn e2e_getter_in_an_inlined_method_runs_once_when_a_later_guard_fails() {
    let src = r#"
class Counter { constructor() { this.n = 0; } get next() { return ++this.n; } }
class Reader { read(c, o) { const v = c.next; return v + o.x; } }
function run(r, c, o) { return r.read(c, o); }
const r = new Reader();
const warm = new Counter();
for (let i = 0; i < 20; i++) run(r, warm, { x: 1 });
function probe() {
  const c = new Counter();
  const got = run(r, c, { y: 0, x: 1 });
  return got + "|" + c.n;
}
"#;
    assert_probe(src, &["run"], "2|1");
}

#[test]
fn e2e_coercions_in_an_inlined_method_run_once_when_a_later_guard_fails() {
    let src = r#"
class Ops {
  add(a, b, o) { const v = a + b; return v + o.x; }
  less(a, b, o) { const r = a < b; return (r ? 10 : 0) + o.x; }
  loose(a, b, o) { const r = a == b; return (r ? 10 : 0) + o.x; }
  text(a, b, o) { const s = `<${a}${b}>`; return s + o.x; }
  mod(a, b, o) { const v = a % b; return v + o.x; }
  bits(a, b, o) { const v = a & b; return v + o.x; }
}
const ops = new Ops();
function add(a, b, o) { return ops.add(a, b, o); }
function less(a, b, o) { return ops.less(a, b, o); }
function loose(a, b, o) { return ops.loose(a, b, o); }
function text(a, b, o) { return ops.text(a, b, o); }
function mod(a, b, o) { return ops.mod(a, b, o); }
function bits(a, b, o) { return ops.bits(a, b, o); }
const all = [add, less, loose, text, mod, bits];
for (let i = 1; i < 20; i++) for (const f of all) f(i, 3, { x: 1 });
function probe() {
  let out = "";
  for (const f of all) {
    let runs = 0;
    const v = { valueOf() { runs++; return 5; }, toString() { runs++; return "T"; } };
    out += f(v, 3, { y: 0, x: 1 }) + "," + runs + "|";
  }
  return out;
}
"#;
    assert_probe(
        src,
        &["add", "less", "loose", "text", "mod", "bits"],
        "9,1|1,1|1,1|<T3>1,1|3,1|2,1|",
    );
}

#[test]
fn e2e_generic_reads_in_an_inlined_method_run_once_when_a_later_guard_fails() {
    let src = r#"
class Ops {
  elem(a, k, o) { const v = a[k]; return v + o.x; }
  len(a, k, o) { const v = a.length; return v + o.x; }
  has(a, k, o) { const v = k in a; return (v ? 10 : 0) + o.x; }
  inst(a, k, o) { const v = a instanceof k; return (v ? 10 : 0) + o.x; }
}
const ops = new Ops();
function elem(a, k, o) { return ops.elem(a, k, o); }
function len(a, k, o) { return ops.len(a, k, o); }
function has(a, k, o) { return ops.has(a, k, o); }
function inst(a, k, o) { return ops.inst(a, k, o); }
for (let i = 0; i < 20; i++) {
  elem({ a: 1 }, "a", { x: 1 });
  len("abc", 0, { x: 1 });
  has({ a: 1 }, "a", { x: 1 });
  inst({}, Object, { x: 1 });
}
function probe() {
  let runs = 0;
  const odd = { y: 0, x: 1 };
  const spy = { get a() { runs++; return 5; }, get length() { runs++; return 7; } };
  const trap = new Proxy({}, { has() { runs++; return true; } });
  const kind = { [Symbol.hasInstance]() { runs++; return true; } };
  let out = "";
  out += elem(spy, "a", odd) + "," + runs + "|"; runs = 0;
  out += len(spy, 0, odd) + "," + runs + "|"; runs = 0;
  out += has(trap, "a", odd) + "," + runs + "|"; runs = 0;
  out += inst({}, kind, odd) + "," + runs + "|";
  return out;
}
"#;
    assert_probe(
        src,
        &["elem", "len", "has", "inst"],
        "6,1|8,1|11,1|11,1|",
    );
}

#[test]
fn e2e_early_exit_with_a_side_effect_leaves_the_other_path_speculative() {
    // Only the path that logged may not deopt any more; the other one still can, and must.
    let src = r#"
class Checker {
  constructor() { this.log = []; }
  check(v, o) {
    if (v < 0) { this.log.push(v); return -1; }
    return v + o.x;
  }
}
function run(c, v, o) { return c.check(v, o); }
const warm = new Checker();
for (let i = 0; i < 20; i++) run(warm, i - 3, { x: 1 });
function probe() {
  const c = new Checker();
  return [run(c, -5, { x: 1 }), run(c, 5, { x: 1 }), run(c, 5, { y: 0, x: 2 }), run(c, -7, { y: 0, x: 2 })]
    .join() + "|" + c.log.join();
}
"#;
    assert_probe(src, &["run"], "-1,6,7,-1|-5,-7");
}

// ---- Element stores into arrays that refuse them ----

#[test]
fn e2e_element_store_respects_frozen_and_redefined_elements() {
    let src = r#"
"use strict";
function put(arr, v) { arr[0] = v; return arr[0]; }
function putTwice(arr, v, between) { arr[0] = v; between(arr); arr[0] = v + 1; return arr[0]; }
const nop = (x) => x;
for (let i = 0; i < 20; i++) { put([1, 2, 3], i); putTwice([1, 2, 3], i, nop); }
function attempt(f, arr) {
  let how = "ok";
  try { f(arr); } catch (e) { how = e.name; }
  return how + ":" + arr[0];
}
function probe() {
  let sets = 0;
  const readOnly = Object.defineProperty([1, 2, 3], 0, { value: 1, writable: false });
  const accessor = Object.defineProperty([1, 2, 3], 0, { get() { return 5; }, set(v) { sets += v; } });
  return [
    attempt((a) => put(a, 99), [1, 2, 3]),
    attempt((a) => put(a, 99), Object.freeze([1, 2, 3])),
    attempt((a) => put(a, 99), readOnly),
    attempt((a) => put(a, 99), accessor) + ":" + sets,
    attempt((a) => put(a, 99), Object.seal([1, 2, 3])),
    attempt((a) => put(a, 99), Object.preventExtensions([1, 2, 3])),
    attempt((a) => putTwice(a, 50, nop), [1, 2, 3]),
    attempt((a) => putTwice(a, 50, Object.freeze), [1, 2, 3]),
  ].join("|");
}
"#;
    assert_probe(
        src,
        &["put", "putTwice"],
        "ok:99|TypeError:1|TypeError:1|ok:5:99|ok:99|ok:99|ok:51|TypeError:50",
    );
}

#[test]
fn e2e_coercion_between_element_stores_can_freeze_the_array() {
    let src = r#"
"use strict";
function put(arr, v) { arr[0] = 1; const s = v + 1; arr[1] = s; return s; }
for (let i = 0; i < 20; i++) put([0, 0], i);
function probe() {
  const a = [0, 0];
  let how = "ok";
  try { put(a, { valueOf() { Object.freeze(a); return 1; } }); } catch (e) { how = e.name; }
  return how + ":" + a.join();
}
"#;
    assert_probe(src, &["put"], "TypeError:1,0");
}

// ---- Operators that Tier-3 used to run on numbers only ----

#[test]
fn e2e_bitwise_ops_on_bigints_and_objects_match_the_interpreter() {
    let src = r#"
function and(a, b) { return a & b; }
function or(a, b) { return a | b; }
function xor(a, b) { return a ^ b; }
function shl(a, b) { return a << b; }
function shr(a, b) { return a >> b; }
function ushr(a, b) { return a >>> b; }
function not(a, b) { return ~a; }
const all = [and, or, xor, shl, shr, ushr, not];
for (let i = 0; i < 20; i++) for (const f of all) f(i, 3);
function show(f, a, b) {
  try { const r = f(a, b); return typeof r + " " + r; } catch (e) { return e.name; }
}
function probe() {
  let runs = 0;
  const minusOne = { valueOf() { runs++; return -1; } };
  const big = all.map((f) => show(f, 6n, 1n)).join();
  const mixed = all.slice(0, 6).map((f) => show(f, 6n, 1)).join();
  const object = all.map((f) => show(f, minusOne, 0)).join();
  const text = all.map((f) => show(f, "6", undefined)).join();
  return [big, mixed, object, runs, text, show(and, Symbol(), 1)].join("|");
}
"#;
    assert_probe(
        src,
        &["and", "or", "xor", "shl", "shr", "ushr", "not"],
        "bigint 0,bigint 7,bigint 7,bigint 12,bigint 3,TypeError,bigint -7\
         |TypeError,TypeError,TypeError,TypeError,TypeError,TypeError\
         |number 0,number -1,number -1,number -1,number -1,number 4294967295,number 0|7\
         |number 0,number 6,number 6,number 6,number 6,number 6,number -7\
         |TypeError",
    );
}

#[test]
fn e2e_updates_after_a_side_effect_convert_text_and_keep_bigints() {
    // After `this.z = 1` the inlined code can no longer deopt and uses the generic helpers.
    let src = r#"
class Box {
  constructor(v) { this.v = v; this.z = 0; }
  inc() { this.z = 1; let t = this.v; t++; return t; }
  dec() { this.z = 1; let t = this.v; t--; return t; }
  post() { this.z = 1; let t = this.v; const old = t++; return old; }
  plus() { this.z = 1; return +this.v; }
}
function inc(o) { return o.inc(); }
function dec(o) { return o.dec(); }
function post(o) { return o.post(); }
function plus(o) { return o.plus(); }
const all = [inc, dec, post, plus];
for (let i = 0; i < 20; i++) for (const f of all) f(new Box(i));
function show(f, v) {
  try { const r = f(new Box(v)); return typeof r + " " + r; } catch (e) { return e.name; }
}
function probe() {
  return ["5", 5n, undefined, 1.5, 2147483647, { valueOf() { return "7"; } }]
    .map((v) => all.map((f) => show(f, v)).join()).join("|");
}
"#;
    assert_probe(
        src,
        &["inc", "dec", "post", "plus"],
        "number 6,number 4,number 5,number 5\
         |bigint 6,bigint 4,bigint 5,TypeError\
         |number NaN,number NaN,number NaN,number NaN\
         |number 2.5,number 0.5,number 1.5,number 1.5\
         |number 2147483648,number 2147483646,number 2147483647,number 2147483647\
         |number 8,number 6,number 7,number 7",
    );
}

#[test]
fn e2e_loose_equality_converts_objects_once_and_can_throw() {
    let src = r#"
function eq(a, b) { return a == b; }
function neq(a, b) { return a != b; }
for (let i = 0; i < 20; i++) { eq(i, 3); neq("a", "b"); }
function probe() {
  let runs = 0;
  const five = { valueOf() { runs++; return 5; } };
  let how = "ok";
  try { eq({ valueOf() { throw new RangeError("no"); } }, 1); } catch (e) { how = e.name; }
  return [eq(five, 5), eq("5", five), neq(five, 5), eq(five, five), eq(five, null), runs, how].join();
}
"#;
    assert_probe(src, &["eq", "neq"], "true,true,false,true,false,3,RangeError");
}

#[test]
fn e2e_regexp_literal_is_a_new_object_every_time_it_runs() {
    let src = r#"
class Rx { make() { return /a/g; } }
const rx = new Rx();
function two(r) { const a = r.make(); const b = r.make(); return a === b; }
function loop(n) { let c = 0; for (let i = 0; i < n; i++) { const r = /a/g; if (r.test("a")) c++; } return c; }
for (let i = 0; i < 20; i++) { two(rx); loop(4); }
function probe() { return two(rx) + "|" + loop(10); }
"#;
    assert_probe(src, &["two", "loop"], "false|10");
}

#[test]
fn e2e_site_that_deopted_stays_in_tier3_without_repeating_the_bet() {
    // The first BigInt deopts; the recompiled code takes the generic helper at that site.
    let src = r#"
function mask(a, b) { return a & b; }
for (let i = 0; i < 20; i++) mask(i, 3);
function probe() { return String(mask(6n, 3n)) + "|" + mask(6, 3); }
"#;
    let mut vm = assert_probe(src, &["mask"], "2|2");
    let deopts = vm.jit_stats.jit_deopts;
    assert_eq!(deopts, 1);
    let idx = find_chunk_by_name(&vm, "mask");
    let mut exec_mem = ExecMem::new();
    let mut turbo = TurboEngine::new();
    let (jit_fn, _roots) = turbo.compile_chunk(&mut exec_mem, &vm, idx).expect("recompile");
    vm.set_jit_backend(Box::new(E2eTurboBackend { exec_mem, turbo }));
    vm.jit_entries[idx] = Some(jit_fn);
    vm.jit_tiers[idx] = JIT_TIER_TURBO;
    let want = Ok(OwnedVal::Str("2|2".to_string()));
    for _ in 0..3 {
        assert_eq!(call_global(&mut vm, "probe", &[]), want);
    }
    assert_eq!(vm.jit_stats.jit_deopts, deopts);
    assert_eq!(vm.jit_tiers[idx], JIT_TIER_TURBO);
}

// ---- Facts that must survive, or the optimizations above them are lost ----

#[test]
fn e2e_missing_property_reads_as_undefined_until_someone_defines_it() {
    let src = r#"
class Def { constructor(id) { this.id = id; } }
function read(d) { const c = d.coerce; return (c === undefined ? "none" : c) + ":" + d.id; }
for (let i = 0; i < 20; i++) read(new Def(i));
function probe() {
  const plain = read(new Def(1));
  const own = new Def(2);
  own.coerce = "own";
  const withOwn = read(own);
  Def.prototype.coerce = "proto";
  const withProto = read(new Def(3));
  delete Def.prototype.coerce;
  return [plain, withOwn, withProto, read(new Def(4))].join("|");
}
"#;
    assert_probe(src, &["read"], "none:1|own:2|proto:3|none:4");
}

#[test]
fn e2e_private_literal_keeps_its_shape_across_calls_and_loses_it_when_published() {
    let src = r#"
class Step {
  run(p, log) { log("a"); p.n = p.n + 1; log("b"); return p; }
  leak(p, keep) { keep(p); p.n = p.n + 1; return p; }
}
const step = new Step();
function quiet(v, log) { const p = { n: v, tag: 1 }; const q = step.run(p, log); return q.n + q.tag; }
function loud(v, keep) { const p = { n: v, tag: 1 }; const q = step.leak(p, keep); return q.n + ":" + q.late; }
const nop = () => {};
for (let i = 0; i < 20; i++) { quiet(i, nop); loud(i, nop); }
function probe() {
  let seen = "";
  const a = quiet(1, (s) => { seen += s; });
  const b = loud(1, nop);
  const c = loud(1, (p) => { p.late = "L"; p.n = 10; });
  const d = loud(1, (p) => { Object.defineProperty(p, "late", { get() { return "G"; } }); });
  return [a, seen, b, c, d].join("|");
}
"#;
    assert_probe(src, &["quiet", "loud"], "3|ab|2:undefined|11:L|2:G");
}

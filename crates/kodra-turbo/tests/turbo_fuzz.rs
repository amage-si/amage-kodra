//! Deterministic parity fuzzer for `kodra-turbo` (Tier-3 x86-64 CFG-SSA compiler).
//!
//! Generates and executes **128+ deterministic JS stress programs** spanning 8 families:
//!   A. Mixed `i32`/`f64`/`-0`/overflow/bitwise arithmetic (24 programs)
//!   B. Nested loops, early returns, `break`/`continue`, multi-accumulator unbox (16 programs)
//!   C. High register pressure & multi-cycle parallel moves (12-18 live GPR+XMM vars) (16 programs)
//!   D. Polymorphic shapes (2-4 shapes) + mutations + 5th-shape deopt (16 programs)
//!   E. PEA stress: non-escaping & escaping objects/arrays, nested, sinking, merges, deopt-live (20 programs)
//!   F. Large switches (15-50 cases) + mixed-type strict/abstract comparisons (12 programs)
//!   G. Upvalues (closed immutable + open mutable), recursion & call chains (12 programs)
//!   H. Real-world library opcodes (`ArraySpread`, `RequireObjectCoercible`, `ConcatStr`,
//!      `CreateClosure`, `Const::RegExp`, `in`, `typeof`) (12 programs)
//!
//! Every program is warmed in the interpreter, verified through `SsaBuilder` + `opt::optimize`
//! + `verify::verify_func`, compiled to native x86-64 via `TurboEngine`, executed across
//! multiple edge-case inputs, and asserted bit-for-bit identical (including `-0.0` vs `+0.0`,
//! `NaN`, strings, and exceptions) to a pure-interpreter reference `Vm`.

use kodra_turbo::builder::SsaBuilder;
use kodra_turbo::opt;
use kodra_turbo::verify::verify_func;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, Value, Vm, JIT_TIER_TURBO};
use kodra_x64::exec_mem::ExecMem;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, max: usize) -> usize {
        (self.next_u64() as usize) % max
    }
}

#[derive(Debug, PartialEq)]
enum OwnedVal {
    Undefined,
    Null,
    Bool(bool),
    NumBits(u64),
    Str(String),
    ObjTag,
}

fn snapshot(vm: &Vm, v: Value) -> OwnedVal {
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
        OwnedVal::ObjTag
    }
}

struct FuzzTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
}

impl JitBackend for FuzzTurboBackend {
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

fn run_vm(src: &str) -> Vm {
    let mut vm = Vm::new();
    let ast = kodra_parser::parse(src, &mut vm.interner)
        .unwrap_or_else(|e| panic!("parse failed: {e:?}\nsrc:\n{src}"));
    let prog = kodra_bytecode::compile(&ast, &mut vm.interner)
        .unwrap_or_else(|e| panic!("compile failed: {e:?}\nsrc:\n{src}"));
    vm.run_program(prog)
        .unwrap_or_else(|e| panic!("warmup failed: {e:?}\nsrc:\n{src}"));
    vm
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

/// Core fuzzer oracle:
/// - Warms `src` on reference interpreter VM and Turbo VM.
/// - Runs `SsaBuilder` + `opt::optimize` + `verify_func` explicitly on every `target_fn`.
/// - Compiles every `target_fn` to x86-64 via `TurboEngine`.
/// - Invokes `entry_fn` on every argument vector in `cases`, asserting exact parity
///   (including `-0.0` bit sign, strings, and error/throw parity!).
fn assert_fuzz_parity(
    label: &str,
    src: &str,
    target_fns: &[&str],
    entry_fn: &str,
    cases: &[&[f64]],
) {
    let mut vm_ref = run_vm(src);
    let mut vm_t3 = run_vm(src);

    let mut backend = FuzzTurboBackend {
        exec_mem: ExecMem::new(),
        turbo: TurboEngine::new(),
    };
    for &fname in target_fns {
        let idx = find_chunk(&vm_t3, fname);
        let (mut func, _) = SsaBuilder::build(&vm_t3, idx)
            .unwrap_or_else(|why| panic!("[{label}] SsaBuilder failed on `{fname}`: {why}\nsrc:\n{src}"));
        verify_func(&func)
            .unwrap_or_else(|e| panic!("[{label}] pre-opt verify failed on `{fname}`: {e}\nsrc:\n{src}"));
        opt::optimize(&mut func);
        verify_func(&func)
            .unwrap_or_else(|e| panic!("[{label}] post-opt verify failed on `{fname}`: {e}\nsrc:\n{src}"));

        let (jit_fn, roots) = backend
            .turbo
            .compile_chunk(&mut backend.exec_mem, &vm_t3, idx)
            .unwrap_or_else(|why| panic!("[{label}] TurboEngine failed on `{fname}`: {why}\nsrc:\n{src}"));
        for r in roots {
            vm_t3.push_host_root(r);
        }
        vm_t3.jit_entries[idx] = Some(jit_fn);
        vm_t3.jit_tiers[idx] = JIT_TIER_TURBO;
    }
    vm_t3.set_jit_backend(Box::new(backend));

    let fn_atom_ref = vm_ref.interner.intern(entry_fn);
    let fn_val_ref = vm_ref.get_global(fn_atom_ref).unwrap();
    let fn_atom_t3 = vm_t3.interner.intern(entry_fn);
    let fn_val_t3 = vm_t3.get_global(fn_atom_t3).unwrap();

    for (ci, args_f64) in cases.iter().enumerate() {
        let vals: Vec<Value> = args_f64
            .iter()
            .map(|&x| {
                // Preserve exact `-0.0` as f64 while packing small non-negative-zero ints as TAG_INT.
                if x.to_bits() != (-0.0f64).to_bits()
                    && x.fract() == 0.0
                    && x >= (i32::MIN as f64)
                    && x <= (i32::MAX as f64)
                {
                    Value::from_int(x as i32)
                } else {
                    Value::from_f64(x)
                }
            })
            .collect();
        let r_ref = vm_ref
            .call_value(fn_val_ref, Value::UNDEFINED, &vals)
            .map(|v| snapshot(&vm_ref, v))
            .map_err(|_| "ERR");
        let r_t3 = vm_t3
            .call_value(fn_val_t3, Value::UNDEFINED, &vals)
            .map(|v| snapshot(&vm_t3, v))
            .map_err(|_| "ERR");
        assert_eq!(
            r_t3, r_ref,
            "[{label}] parity mismatch on case#{ci} args={args_f64:?}\nsrc:\n{src}"
        );
    }
}

#[test]
fn fuzz_family_a_mixed_arithmetic_neg_zero_overflow_and_bitwise_24() {
    let mut rng = Rng::new(0xA11CE_0001);
    let ops = ["+", "-", "*", "%", "&", "|", "^"];
    let shifts = ["<<", ">>", ">>>"];
    let cases: &[&[f64]] = &[
        &[0.0, 0.0, 1.0],
        &[-5.0, 0.0, 3.0],
        &[0.0, -5.0, -2.0],
        &[-4.0, 2.0, -1.0],
        &[7.0, 3.0, 5.0],
        &[2_147_483_640.0, 20.0, 3.0],
        &[-2_147_483_648.0, -1.0, 2.0],
        &[1.5, -2.25, 0.5],
        &[-0.0, 4.0, 1.0],
    ];

    for i in 0..24 {
        let op1 = ops[rng.range(ops.len())];
        let op2 = ops[rng.range(ops.len())];
        let op3 = ops[rng.range(ops.len())];
        let sh = shifts[rng.range(shifts.len())];
        let c1 = (rng.range(15) as i32) - 7;
        let c2 = (rng.range(7) as i32) + 1;
        let mask_tail = if i % 3 == 0 { "| 0" } else { "" };

        let src = format!(
            r#"
function f(a, b, c) {{
  let x = (a {op1} b);
  let y = (x {op2} ({c1})) {mask_tail};
  let z = ((y {op3} c) {sh} ({c2} & 3));
  let m = (a * b);
  if (m === 0 && (1 / m) === -Infinity) return -0;
  return z + (a / (c === 0 ? 1 : c)) - (-b);
}}
for (let k = 1; k <= 12; k++) f(k, k - 3, k + 1);
"#
        );
        assert_fuzz_parity(&format!("family_a#{i}"), &src, &["f"], "f", cases);
    }
}

#[test]
fn fuzz_family_b_nested_loops_breaks_continues_and_unboxing_16() {
    let mut rng = Rng::new(0xB00B_0002);
    let cases: &[&[f64]] = &[
        &[0.0, 5.0],
        &[1.0, 1.0],
        &[12.0, 7.0],
        &[25.0, 4.0],
        &[40.0, 11.0],
    ];

    for i in 0..16 {
        let mod_k = (rng.range(5) + 2) as i32;
        let brk_k = (rng.range(12) + 6) as i32;
        let scale = [0.25, 0.5, 1.5, 2.25][rng.range(4)];
        let early = (rng.range(200) + 50) as i32;

        let src = format!(
            r#"
function f(n, m) {{
  let isum = 0;
  let fsum = 0.0;
  let cnt = 0;
  for (let i = 0; i < n; i++) {{
    if ((i % {mod_k}) === 0) continue;
    for (let j = 0; j < m; j++) {{
      isum = (isum + i * 3 - j) | 0;
      fsum += (i + j) * {scale};
      cnt++;
      if (j === {brk_k}) break;
    }}
    if (cnt > {early}) return fsum + isum;
  }}
  return isum + fsum + cnt;
}}
f(10, 6);
f(8, 5);
"#
        );
        assert_fuzz_parity(&format!("family_b#{i}"), &src, &["f"], "f", cases);
    }
}

#[test]
fn fuzz_family_c_register_pressure_and_parallel_move_cycles_16() {
    let mut rng = Rng::new(0xC0DE_0003);
    let cases: &[&[f64]] = &[&[1.0, 10.0], &[3.0, 25.0], &[-2.0, 17.0]];

    for i in 0..16 {
        // Generate cyclic permutations of 8 GPR ints + 6 XMM floats simultaneously live across loop!
        let k = (rng.range(5) + 1) as i32;
        let mul = [0.5, 1.25, 0.75, 1.5][rng.range(4)];
        let do_swap_branch = i % 2 == 0;
        let branch_code = if do_swap_branch {
            "if ((t & 1) === 0) { const z = a; a = b; b = c; c = d; d = z; } else { const z = e; e = f; f = g; g = h; h = z; }"
        } else {
            "const z = a; a = b; b = c; c = d; d = e; e = f; f = g; g = h; h = (z + t) | 0;"
        };

        let src = format!(
            r#"
function f(seed, n) {{
  let a = seed | 0, b = (seed + 1) | 0, c = (seed + 2) | 0, d = (seed + 3) | 0;
  let e = (seed + 4) | 0, f = (seed + 5) | 0, g = (seed + 6) | 0, h = (seed + 7) | 0;
  let x0 = seed * 0.5, x1 = seed + 1.25, x2 = seed - 0.75;
  let x3 = 2.5, x4 = 3.25, x5 = 4.75;
  for (let t = 0; t < n; t++) {{
    {branch_code}
    const tx = x0;
    x0 = x1 + {mul};
    x1 = x2 - 0.25;
    x2 = x3 * 1.01;
    x3 = x4 + x5 * 0.1;
    x4 = x5;
    x5 = tx + (a & 7);
    a = (a + {k}) | 0;
  }}
  return (a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8) + (x0 + x1 + x2 + x3 + x4 + x5);
}}
f(2, 15);
"#
        );
        assert_fuzz_parity(&format!("family_c#{i}"), &src, &["f"], "f", cases);
    }
}

#[test]
fn fuzz_family_d_polymorphic_shapes_methods_and_5th_shape_deopt_16() {
    let mut rng = Rng::new(0xD15C_0004);
    let cases: &[&[f64]] = &[&[0.0], &[1.0], &[2.0]];

    for i in 0..16 {
        let w1 = [0.5, 1.5, 2.0, 3.0][rng.range(4)];
        let w2 = [1.0, 2.5, -0.5, 4.0][rng.range(4)];
        let mutate_slot = i % 3 == 0;
        let mut_stmt = if mutate_slot { "o.v = o.v + 1;" } else { "" };

        let src = format!(
            r#"
class C0 {{ constructor(v) {{ this.v = v; this.k = 1; }} score(m) {{ return this.v * m + {w1}; }} }}
class C1 {{ constructor(v) {{ this.p = 9; this.v = v; this.k = 2; }} score(m) {{ return this.v * {w2} - m; }} }}
class C2 {{ constructor(v) {{ this.k = 3; this.q = 1; this.v = v; }} score(m) {{ return this.v + m + this.k; }} }}
class C3 {{ constructor(v) {{ this.a = 0; this.b = 1; this.v = v; this.k = 4; }} score(m) {{ return this.v * 0.5 + this.k; }} }}
class C4 {{ constructor(v) {{ this.x = 1; this.y = 2; this.z = 3; this.v = v; this.k = 5; }} score(m) {{ return this.v * 3 + m; }} }}

const baseArr = [];
for (let t = 0; t < 24; t++) {{
  const r = t & 3;
  baseArr.push(r === 0 ? new C0(t) : r === 1 ? new C1(t) : r === 2 ? new C2(t) : new C3(t));
}}
const deoptArr = baseArr.slice();
deoptArr.push(new C4(13));
const missingArr = baseArr.slice();
missingArr.push({{ v: 7, k: 0, score(m) {{ return m * 2; }} }});

function f(mode) {{
  const arr = mode === 0 ? baseArr : (mode === 1 ? deoptArr : missingArr);
  let acc = 0;
  for (let idx = 0; idx < arr.length; idx++) {{
    const o = arr[idx];
    {mut_stmt}
    acc += o.v + o.k + o.score(1.5);
  }}
  return acc;
}}
f(0);
"#
        );
        assert_fuzz_parity(&format!("family_d#{i}"), &src, &["f"], "f", cases);
    }
}

#[test]
fn fuzz_family_e_pea_objects_arrays_nesting_sinking_merges_and_deopts_20() {
    let cases_3: &[&[f64]] = &[
        &[0.0, 5.0, 10.0],
        &[1.0, 5.0, 10.0],
        &[0.0, 2_147_483_645.0, 10.0],
        &[1.0, -3.0, 4.0],
    ];

    let programs: &[(&str, &str)] = &[
        // 0: Non-escaping literal + mutation + read
        ("pea_non_esc_obj", r#"
function f(flag, a, b) {
  const o = { x: a, y: b };
  o.x = o.x + 3;
  return o.x + o.y;
}
for (let i = 0; i < 10; i++) f(0, i, i + 1);
"#),
        // 1: Nested non-escaping objects
        ("pea_nested_obj", r#"
function f(flag, a, b) {
  const inner = { u: a, v: b };
  const outer = { ok: true, data: inner };
  return outer.data.u * 2 + outer.data.v;
}
for (let i = 0; i < 10; i++) f(0, i, i + 2);
"#),
        // 2: Returning nested object + array (parent escapes -> children MUST survive!)
        ("pea_esc_nested_parent", r#"
function make(a, b) {
  const inner = { x: a };
  const arr = [b, a + 1];
  return { inner: inner, arr: arr };
}
function f(flag, a, b) {
  const r = make(a, b);
  return r.inner.x + r.arr[0] + r.arr[1] + r.arr.length;
}
for (let i = 0; i < 10; i++) f(0, i, i + 3);
"#),
        // 3: Sinking object literal to cold branch
        ("pea_sink_obj_cold", r#"
function makeOrFast(flag, a, b) {
  const res = { ok: false, val: a };
  res.val = b + 1;
  if (flag === 0) return res.val;
  return res;
}
function f(flag, a, b) {
  const r = makeOrFast(flag, a, b);
  return typeof r === "number" ? r : r.val + 100;
}
for (let i = 0; i < 10; i++) f(0, i, i + 1);
"#),
        // 4: Conditional mutation across merge (MUST NOT forward stale value!)
        ("pea_cond_store_merge", r#"
function f(flag, a, b) {
  const o = { v: a };
  if (flag !== 0) o.v = b;
  return o.v;
}
for (let i = 0; i < 10; i++) f(i & 1, i, i + 50);
"#),
        // 5: Empty array + dead length check pruned
        ("pea_empty_arr_dead_err", r#"
function f(flag, a, b) {
  const box = { v: a + b, issues: [] };
  if (box.issues.length) return -999;
  return box.v * 3;
}
for (let i = 0; i < 10; i++) f(0, i, i + 1);
"#),
        // 6: Array literal with store + push + element loads
        ("pea_arr_lit_push_read", r#"
function f(flag, a, b) {
  const arr = [a, b];
  arr[0] = b + 2;
  arr.push(a + b);
  return arr[0] + arr[1] + arr[2] + arr.length;
}
for (let i = 0; i < 10; i++) f(0, i, i + 1);
"#),
        // 7: Empty array sunk to cold push branch
        ("pea_sink_empty_arr_push", r#"
function build(flag, a, b) {
  const iss = [];
  if (flag !== 0) {
    iss.push(a);
    iss.push(b);
    return iss;
  }
  return iss.length;
}
function f(flag, a, b) {
  const r = build(flag, a, b);
  return typeof r === "number" ? r : r[0] + r[1] + r.length;
}
for (let i = 0; i < 10; i++) f(0, i, i + 2);
"#),
        // 8: Conditional push merge (MUST NOT fold arr.length to 0!)
        ("pea_cond_push_merge", r#"
function f(flag, a, b) {
  const arr = [];
  if (flag !== 0) arr.push(a);
  return arr.length + b;
}
for (let i = 0; i < 10; i++) f(i & 1, i, 10);
"#),
        // 9: Loop pushing into array allocated outside loop
        ("pea_loop_push_outer_arr", r#"
function f(flag, a, b) {
  const arr = [];
  const n = (b & 7) + 1;
  for (let i = 0; i < n; i++) arr.push(a + i);
  return arr.length + arr[0] + arr[arr.length - 1];
}
for (let i = 0; i < 10; i++) f(0, i, 5);
"#),
        // 10: Object live across mid-function overflow deopt!
        ("pea_live_across_deopt", r#"
function f(flag, a, b) {
  const o = { tag: 7, v: b };
  const s = a + b;
  if (flag !== 0) return o.tag + s;
  return o.v + s;
}
for (let i = 0; i < 10; i++) f(0, i, 3);
"#),
        // 11: Init-field folding on escaping object literal (`acorn` startNode pattern!)
        ("pea_init_field_fold_obj", r#"
function makeNode(a, b) {
  const n = { kind: 0, start: 0, end: 0 };
  n.kind = 1;
  n.start = a;
  n.end = a + b;
  return n;
}
function f(flag, a, b) {
  const n = makeNode(a, b);
  return n.kind * 1000 + n.start + n.end;
}
for (let i = 0; i < 10; i++) f(0, i, 4);
"#),
        // 12: Push-to-literal folding on escaping array (`const a = []; a.push(x); a.push(y); return a;`)
        ("pea_push_to_literal_arr", r#"
function makePair(a, b) {
  const out = [];
  out.push(a);
  out.push(b);
  out.push(a + b);
  return out;
}
function f(flag, a, b) {
  const p = makePair(a, b);
  return p[0] + p[1] * 2 + p[2] * 3 + p.length;
}
for (let i = 0; i < 10; i++) f(0, i, 5);
"#),
        // 13: Dead overwrite of same inline slot before return
        ("pea_dead_store_overwrite", r#"
function makeOver(a, b) {
  const o = { x: 1, y: 2 };
  o.x = a;
  o.x = b;
  o.y = a + b;
  return o;
}
function f(flag, a, b) {
  const o = makeOver(a, b);
  return o.x * 10 + o.y;
}
for (let i = 0; i < 10; i++) f(0, i, i + 2);
"#),
        // 14: Self-referential object (`o.self = o`) MUST stay materialized safely!
        ("pea_self_ref_obj", r#"
function f(flag, a, b) {
  const o = { val: a, self: null };
  o.self = o;
  return o.self.val + b;
}
for (let i = 0; i < 10; i++) f(0, i, 2);
"#),
        // 15: Self-referential array (`a.push(a)`) MUST stay materialized safely!
        ("pea_self_ref_arr", r#"
function f(flag, a, b) {
  const arr = [];
  arr.push(arr);
  return arr[0].length + a + b;
}
for (let i = 0; i < 10; i++) f(0, i, 2);
"#),
        // 16: Object mutated inside external call after escaping through wrapper
        ("pea_escape_via_outer_mutated", r#"
function mut(w) { w.child.x = w.child.x + 77; }
function f(flag, a, b) {
  const inner = { x: a };
  const outer = { child: inner };
  mut(outer);
  return inner.x + b;
}
for (let i = 0; i < 10; i++) f(0, i, 3);
"#),
        // 17: Sinking nested parent + child together into cold branch
        ("pea_sink_parent_and_child", r#"
function build(flag, a, b) {
  const inner = { code: a };
  const outer = { err: inner, extra: b };
  if (flag === 0) return a + b;
  return outer;
}
function f(flag, a, b) {
  const r = build(flag, a, b);
  return typeof r === "number" ? r : r.err.code + r.extra + 500;
}
for (let i = 0; i < 10; i++) f(0, i, 2);
"#),
        // 18: Object allocated inside a loop (fresh per iteration, non-escaping)
        ("pea_alloc_inside_loop", r#"
function f(flag, a, b) {
  let sum = 0;
  const n = (b & 7) + 2;
  for (let i = 0; i < n; i++) {
    const pair = { l: i + a, r: i * 2 };
    sum += pair.l + pair.r;
  }
  return sum;
}
for (let i = 0; i < 10; i++) f(0, i, 5);
"#),
        // 19: Empty array with 10 pushes (> MAX_VIRTUAL_ARRAY_ELEMS = 8!)
        ("pea_arr_push_over_limit_10", r#"
function f(flag, a, b) {
  const arr = [];
  arr.push(1); arr.push(2); arr.push(3); arr.push(4); arr.push(5);
  arr.push(6); arr.push(7); arr.push(8); arr.push(a); arr.push(b);
  return arr.length + arr[0] + arr[8] + arr[9];
}
for (let i = 0; i < 10; i++) f(0, i, i + 1);
"#),
    ];

    for (name, src) in programs {
        assert_fuzz_parity(name, src, &["f"], "f", cases_3);
    }
}

#[test]
fn fuzz_family_f_large_switches_and_mixed_comparisons_12() {
    let mut rng = Rng::new(0xF00D_0006);

    for i in 0..12 {
        let n_cases = 16 + i * 3; // 16..49 cases!
        let mut switch_arms = String::new();
        for c in 0..n_cases {
            let val = (rng.range(97) as i32) - 20;
            switch_arms.push_str(&format!("    case {c}: res = {val}; break;\n"));
        }
        let src = format!(
            r#"
const mix = [0, 1, 2, -1, 0.5, undefined, null, false, true, "0", "1", {{}}];
function f(k) {{
  let res = -999;
  switch (k) {{
{switch_arms}
    default: res = k + 7; break;
  }}
  let m = 0;
  for (let j = 0; j < mix.length; j++) {{
    const v = mix[j];
    if (v === k) m += 1;
    if (v !== 1) m += 2;
    if (v == null) m += 4;
  }}
  return res * 10 + m;
}}
for (let c = 0; c < {n_cases}; c++) f(c);
"#
        );
        let cases: &[&[f64]] = &[&[0.0], &[1.0], &[(n_cases / 2) as f64], &[(n_cases - 1) as f64], &[999.0]];
        assert_fuzz_parity(&format!("family_f#{i}(cases={n_cases})"), &src, &["f"], "f", cases);
    }
}

#[test]
fn fuzz_family_g_upvalues_recursion_and_call_chains_12() {
    let cases: &[&[f64]] = &[&[0.0], &[1.0], &[5.0], &[10.0]];

    for i in 0..12 {
        let bias = (i as i32) * 3 - 5;
        let src = format!(
            r#"
const MOD_CONST = {{ a: {bias} + 7, b: 3, c: 11 }};
let modAcc = 0;

function leaf(x) {{
  return (x * MOD_CONST.b + MOD_CONST.a) | 0;
}}
function mid(x) {{
  modAcc = (modAcc + leaf(x)) | 0;
  return leaf(x + 1) + MOD_CONST.c;
}}
function rec(n) {{
  if (n <= 1) return 1;
  return (rec(n - 1) + rec(n - 2) + (n & 1)) | 0;
}}
function f(n) {{
  let s = 0;
  for (let k = 0; k < n; k++) {{
    s = (s + mid(k)) | 0;
  }}
  return s + rec(n & 7) + modAcc;
}}
f(4);
"#
        );
        assert_fuzz_parity(
            &format!("family_g#{i}"),
            &src,
            &["leaf", "mid", "rec", "f"],
            "f",
            cases,
        );
    }
}

#[test]
fn fuzz_family_h_realworld_opcodes_spread_destructure_template_regexp_12() {
    let cases: &[&[f64]] = &[&[0.0], &[1.0], &[5.0], &[12.0]];

    for i in 0..12 {
        let mode = i % 4;
        let src = match mode {
            0 => format!(
                r#"
function f(n) {{
  const base = [1, 2, {i}];
  const arr = [0, ...base, n];
  let s = 0;
  for (let k = 0; k < arr.length; k++) s += arr[k];
  return s;
}}
for (let k = 0; k < 10; k++) f(k);
"#
            ),
            1 => format!(
                r#"
function f(n) {{
  const obj = {{ a: n + 1, b: n * 2 + {i}, c: 7 }};
  const {{ a, b, c }} = obj;
  return a + b + c;
}}
for (let k = 0; k < 10; k++) f(k);
"#
            ),
            2 => format!(
                r#"
function f(n) {{
  const tag = `k${{n}}_${{{i}}}`;
  const re = /^k\d+_\d+$/;
  const fn1 = (x) => x + 1;
  return tag.length * 10 + (re.test(tag) ? 1 : 0) + fn1(n);
}}
for (let k = 0; k < 10; k++) f(k);
"#
            ),
            _ => format!(
                r#"
function f(n) {{
  const o = {{ k0: n, k1: n + {i} }};
  const has0 = "k0" in o;
  const has2 = "k2" in o;
  const t = typeof o.k0;
  return (has0 ? 10 : 0) + (has2 ? 100 : 0) + (t === "number" ? o.k1 : -1);
}}
for (let k = 0; k < 10; k++) f(k);
"#
            ),
        };
        assert_fuzz_parity(&format!("family_h#{i}(mode={mode})"), &src, &["f"], "f", cases);
    }
}

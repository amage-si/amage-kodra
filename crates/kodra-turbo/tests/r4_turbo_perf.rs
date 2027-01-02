//! Round-4 Tier-3 Turbo soundness, regression & compute-multiplier verification suite:
//! 1. `thread_const_branch_headers` diamond dominance (`R6_yaml` `gs` pattern) & short-circuit `BoxBool` chains
//! 2. Post-dominating `FrontierCut` rejection (`is_chunk_eligible` rejects 100%-deopt try/catch-only chunks)
//! 3. `ModI32Checked` constant-divisor bitmask / exact `+2 ULP` reciprocal multiply (incl. `-0` & `i32::MIN`)
//! 4. Pure zero-clobber `Op::IsNumberPred` (`Number.isInteger`/`isSafeInteger`/`isNaN`/`isFinite`) + rebind deopt
//! 5. `turbo_define_prop` fast path with unrelated live getters + own-accessor safety
//! 6. `TurboStrElemIc`: `Absent` + proto invalidation, `Symbol` keys, `Array["0"]` & `Object.create(Array.prototype)["0"]`
//! 7. `TurboPropIc kind == 6` (`ProtoGetter`): direct JIT->JIT dispatch, proto replacement, throw & `RequestCheckpoint` scrub
//! 8. `SetPropGeneric` inline `kind == 3` (`InlineTransition`), bloom-collision immunity (`atom % 64 == __proto__ % 64`),
//!    proto-setter invalidation & frozen/sealed/non-extensible fallback
//! 9. `turbo_array_ctor1_fast` (`Array(n)`, `Array("x")`, `RangeError` on `-1`/`1.5`/`NaN`)
//! 10. `Op::CallSelf` direct self-recursion, global reassignment fallback & exact `max_call_depth` enforcement

use kodra_turbo::builder::{is_chunk_eligible, SsaBuilder};
use kodra_turbo::ir::Op;
use kodra_turbo::opt::optimize;
use kodra_turbo::verify::verify_func;
use kodra_turbo::TurboEngine;
use kodra_vm::{JitBackend, JitCompileOutcome, JitFn, SandboxConfig, Vm};
use kodra_x64::exec_mem::ExecMem;

struct TargetedTurboBackend {
    exec_mem: ExecMem,
    turbo: TurboEngine,
    targets: Vec<usize>,
}

impl TargetedTurboBackend {
    fn new(targets: Vec<usize>) -> Self {
        Self {
            exec_mem: ExecMem::new(),
            turbo: TurboEngine::new(),
            targets,
        }
    }
}

impl JitBackend for TargetedTurboBackend {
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
            None => JitCompileOutcome::Ineligible("not targeted"),
        }
    }

    fn on_request_checkpoint_restore(&mut self, obj_wm: usize, str_wm: usize) {
        let _ = self.turbo.evict_above_watermarks(obj_wm, str_wm);
    }
}

fn find_chunk(vm: &Vm, name: &str) -> usize {
    vm.program
        .chunks
        .iter()
        .position(|c| c.name.is_some_and(|a| vm.interner.resolve(a) == name))
        .unwrap_or_else(|| panic!("chunk `{name}` not found"))
}

fn run_interp(src: &str) -> String {
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    let v = vm.eval(src).expect("interpreter eval must succeed");
    vm.val_to_rust_string(v)
}

fn run_turbo_parity(setup: &str, target_fns: &[&str], invoke: &str) -> (String, Vm) {
    let full = format!("{setup}\n{invoke}");
    let want = run_interp(&full);

    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval(setup).expect("warmup eval must succeed");
    let targets: Vec<usize> = target_fns.iter().map(|&n| find_chunk(&vm, n)).collect();
    let mut backend = TargetedTurboBackend::new(targets.clone());
    for &cidx in &targets {
        let f = backend
            .compile_chunk(&vm, cidx)
            .unwrap_or_else(|| panic!("Turbo failed to compile chunk {cidx}"));
        vm.jit_entries[cidx] = Some(f);
    }
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(backend));

    let got_v = vm.eval(invoke).expect("Turbo eval must succeed");
    let got = vm.val_to_rust_string(got_v);
    assert_eq!(got, want, "Turbo vs Interpreter mismatch");
    (got, vm)
}

#[test]
fn r4_thread_const_branch_dominance_and_short_circuit_soundness() {
    // Exact diamond-dominance pattern that triggered the `R6_yaml` `gs` SSA dominance bug:
    // a value defined inside a join header `j_bb` (or its BlockParam) used downstream after
    // merging with another branch must NEVER be bypassed around `j_bb` without preserving SSA dominance!
    let setup = r#"
function diamondIndent(flag, opt, arr) {
    let indentStep = 2;
    let base = 0;
    if (flag) {
        indentStep = opt ? opt.step : 4;
        base = 10;
    } else {
        base = 20;
    }
    let acc = base;
    for (let i = 0; i < arr.length; i++) {
        acc += arr[i] * indentStep;
    }
    const check = (opt && opt.a) || (opt && opt.b) || (flag && arr.length > 0);
    return acc + (check ? 1 : 0);
}
for (let i = 0; i < 20; i++) {
    diamondIndent((i & 1) === 0, (i & 2) === 0 ? { step: 3, a: false, b: (i & 4) === 0 } : null, i % 3 === 0 ? [] : [1, 2, 3]);
}
"#;
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval(setup).unwrap();
    let cidx = find_chunk(&vm, "diamondIndent");
    let (mut func, _) = SsaBuilder::build(&vm, cidx).expect("build must succeed");
    optimize(&mut func);
    verify_func(&func).expect("optimized diamond CFG-SSA must verify cleanly");

    let invoke = r#"
let out = [];
for (let i = 0; i < 32; i++) {
    const f = (i & 1) === 0;
    const opt = (i & 2) === 0 ? { step: (i % 5) + 1, a: (i & 4) !== 0, b: (i & 8) !== 0 } : null;
    const arr = (i & 16) === 0 ? [] : [i, i + 1, i + 2];
    out.push(diamondIndent(f, opt, arr));
}
out.join(",");
"#;
    run_turbo_parity(setup, &["diamondIndent"], invoke);
}

#[test]
fn r4_post_dominating_frontier_cut_rejected() {
    // A function whose ONLY returns lie inside a `try/catch` block has zero reachable non-cut
    // normal returns -> `is_chunk_eligible` MUST reject it cleanly instead of compiling a 100%-deopt chunk!
    let src = r#"
function onlyTryReturn(x) {
    try {
        return x + 1;
    } catch (e) {
        return -1;
    }
}
function normalAndTry(x) {
    if (x >= 0) return x * 2;
    try {
        return -x;
    } catch (e) {
        return 0;
    }
}
for (let i = 0; i < 10; i++) {
    onlyTryReturn(i);
    normalAndTry(i);
}
"#;
    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval(src).unwrap();
    let c_only = find_chunk(&vm, "onlyTryReturn");
    let c_normal = find_chunk(&vm, "normalAndTry");
    assert!(
        is_chunk_eligible(&vm, c_only).is_err(),
        "100%-try/catch function must be rejected by is_chunk_eligible"
    );
    assert!(
        is_chunk_eligible(&vm, c_normal).is_ok(),
        "function with reachable normal return outside try/catch remains eligible"
    );
}

#[test]
fn r4_mod_i32_checked_const_divisor_exact_parity_and_neg_zero() {
    let setup = r#"
function modAll(a) {
    const r2 = a % 2;
    const r3 = a % 3;
    const r4 = a % 4;
    const r5 = a % 5;
    const r7 = a % 7;
    const r10 = a % 10;
    const r16 = a % 16;
    const r100 = a % 100;
    const r65537 = a % 65537;
    const rMax1 = a % 2147483646;
    const rMax = a % 2147483647;
    return [
        Object.is(r2, -0) ? "-0" : String(r2),
        Object.is(r3, -0) ? "-0" : String(r3),
        Object.is(r4, -0) ? "-0" : String(r4),
        Object.is(r5, -0) ? "-0" : String(r5),
        Object.is(r7, -0) ? "-0" : String(r7),
        Object.is(r10, -0) ? "-0" : String(r10),
        Object.is(r16, -0) ? "-0" : String(r16),
        Object.is(r100, -0) ? "-0" : String(r100),
        Object.is(r65537, -0) ? "-0" : String(r65537),
        Object.is(rMax1, -0) ? "-0" : String(rMax1),
        Object.is(rMax, -0) ? "-0" : String(rMax),
    ].join("|");
}
for (let i = 1; i <= 25; i++) modAll(i);
"#;
    let invoke = r#"
const inputs = [
    -2147483648, -2147483647, -2147483646, -131074, -65537, -100, -16, -10, -7, -6, -5, -4, -3, -2, -1,
    0, 1, 2, 3, 4, 5, 6, 7, 10, 16, 100, 65537, 131074, 2147483645, 2147483646, 2147483647
];
inputs.map(modAll).join("\n");
"#;
    run_turbo_parity(setup, &["modAll"], invoke);
}

#[test]
fn r4_pure_is_number_pred_ir_and_deopt_soundness() {
    let setup = r#"
function checkNum(x) {
    let m = 0;
    if (Number.isInteger(x)) m |= 1;
    if (Number.isSafeInteger(x)) m |= 2;
    if (Number.isNaN(x)) m |= 4;
    if (Number.isFinite(x)) m |= 8;
    return m;
}
for (let i = 0; i < 20; i++) checkNum(i);
"#;
    // Verify `Op::IsNumberPred` is actually emitted in IR!
    let mut vm_ir = Vm::new();
    vm_ir.jit_enabled = false;
    vm_ir.eval(setup).unwrap();
    let cidx = find_chunk(&vm_ir, "checkNum");
    let (mut func, _) = SsaBuilder::build(&vm_ir, cidx).unwrap();
    optimize(&mut func);
    verify_func(&func).unwrap();
    let n_pred = func
        .insts
        .iter()
        .filter(|i| matches!(i.op, Op::IsNumberPred { .. }))
        .count();
    assert!(
        n_pred >= 4,
        "expected >= 4 Op::IsNumberPred in IR, got {n_pred}"
    );

    let invoke = r#"
const vals = [
    0, -0, 1, -1, 42, -2147483648, 2147483647, 2147483648, -2147483649,
    9007199254740991, -9007199254740991, 9007199254740992, -9007199254740992,
    0.5, -0.5, 3.14159, 1e20, Infinity, -Infinity, NaN,
    "0", "42", "", true, false, null, undefined, {}, []
];
const before = vals.map(checkNum).join(",");
const origIsInt = Number.isInteger;
Number.isInteger = () => false;
const after = [checkNum(42), checkNum(0)].join(",");
Number.isInteger = origIsInt;
before + "||" + after;
"#;
    let (_, vm) = run_turbo_parity(setup, &["checkNum"], invoke);
    assert!(
        vm.jit_stats.jit_deopts >= 1,
        "monkey-patching Number.isInteger must trigger clean deopt"
    );
}

#[test]
fn r4_define_prop_fast_with_unrelated_vm_getters_and_own_accessor() {
    let setup = r#"
const unrelatedProto = {};
Object.defineProperty(unrelatedProto, "computed", { get() { return 777; }, enumerable: true });

function spreadAndDefine(src, x, y) {
    return { ...src, x, y, extra: x + y };
}
for (let i = 0; i < 20; i++) {
    spreadAndDefine({ a: i, b: i + 1 }, i * 2, i * 3);
}
"#;
    let invoke = r#"
const r1 = spreadAndDefine({ a: 10, b: 20, c: 30, d: 40, e: 50, f: 60, g: 70 }, 5, 7);
const accSrc = { a: 1 };
Object.defineProperty(accSrc, "dyn", { get() { return 99; }, enumerable: true });
const r2 = spreadAndDefine(accSrc, 3, 4);
JSON.stringify([r1, r2, Object.create(unrelatedProto).computed]);
"#;
    run_turbo_parity(setup, &["spreadAndDefine"], invoke);
}

#[test]
fn r4_str_elem_ic_absent_symbol_array_index_and_proto_invalidation() {
    let setup = r#"
const SYM_A = Symbol("a");
const SYM_B = Symbol("b");
function readDyn(obj, key) {
    return obj[key];
}
for (let i = 0; i < 20; i++) {
    readDyn({ a: 1, b: 2 }, "a");
    readDyn({ a: 1, b: 2 }, "missing");
}
"#;
    let invoke = r#"
const out = [];
const plain = { a: 10, b: 20 };
const withSym = { [SYM_A]: 111, [SYM_B]: 222 };
// 1. Cached Absent -> undefined, then Object.prototype mutation invalidates it!
out.push(String(readDyn(plain, "laterProto")));
out.push(String(readDyn(plain, "laterProto")));
Object.prototype.laterProto = 42;
out.push(String(readDyn(plain, "laterProto")));
delete Object.prototype.laterProto;
out.push(String(readDyn(plain, "laterProto")));

// 2. Symbol key IC hits!
out.push(String(readDyn(withSym, SYM_A)));
out.push(String(readDyn(withSym, SYM_B)));
out.push(String(readDyn(plain, SYM_A)));

// 3. B3_immer regression: Array["0"] and Object.create(Array.prototype)["0"] sharing array_root_shape!
const fakeArrProto = Object.create(Array.prototype);
const realArr = [100, 200, 300];
out.push(String(readDyn(fakeArrProto, "0")));
out.push(String(readDyn(fakeArrProto, "0")));
out.push(String(readDyn(realArr, "0")));
out.push(String(readDyn(realArr, "1")));
out.push(String(readDyn(realArr, "length")));
out.join("|");
"#;
    run_turbo_parity(setup, &["readDyn"], invoke);
}

#[test]
fn r4_proto_getter_ic_kind6_invalidation_throw_and_checkpoint_scrub() {
    let setup = r#"
class Box {
    constructor(v) { this._v = v; }
    get value() {
        if (this._v < 0) throw new Error("neg:" + this._v);
        return this._v * 3 + 1;
    }
}
function readBox(b) {
    return b.value;
}
const b1 = new Box(5);
for (let i = 0; i < 30; i++) readBox(b1);
"#;
    // Compile BOTH `readBox` AND `Box.prototype.value` getter so `kind == 6` direct JIT->JIT fires!
    let full = format!(
        "{setup}\n{}",
        r#"
let sum = 0;
for (let i = 1; i <= 50; i++) sum += readBox(new Box(i));
let caught = "";
try { readBox(new Box(-7)); } catch (e) { caught = e.message; }
Object.defineProperty(Box.prototype, "value", { get() { return this._v + 1000; }, configurable: true });
const afterReplace = readBox(new Box(9));
sum + "|" + caught + "|" + afterReplace;
"#
    );
    let want = run_interp(&full);

    let mut vm = Vm::new();
    vm.jit_enabled = false;
    vm.eval(setup).unwrap();
    let read_cidx = find_chunk(&vm, "readBox");
    let getter_val = vm
        .eval("Object.getOwnPropertyDescriptor(Box.prototype, 'value').get")
        .expect("getter descriptor must exist");
    let getter_oid = getter_val.as_obj_id().expect("getter must be object");
    let getter_cid = vm.heap.objects[getter_oid as usize].extra as usize;
    let getter_cidx = vm.heap.closures[getter_cid].chunk_idx as usize;

    let mut backend = TargetedTurboBackend::new(vec![read_cidx, getter_cidx]);
    for cidx in [read_cidx, getter_cidx] {
        let f = backend.compile_chunk(&vm, cidx).unwrap();
        vm.jit_entries[cidx] = Some(f);
    }
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(backend));

    // Also test RequestCheckpoint::restore scrubbing of `kind == 6` getter IC!
    let ckpt = vm.capture_request_checkpoint();
    let warm_v = vm.eval("readBox(new Box(10))").unwrap();
    assert_eq!(vm.val_to_rust_string(warm_v), "31");
    vm.restore_request_checkpoint(&ckpt);

    let invoke = r#"
let sum = 0;
for (let i = 1; i <= 50; i++) sum += readBox(new Box(i));
let caught = "";
try { readBox(new Box(-7)); } catch (e) { caught = e.message; }
Object.defineProperty(Box.prototype, "value", { get() { return this._v + 1000; }, configurable: true });
const afterReplace = readBox(new Box(9));
sum + "|" + caught + "|" + afterReplace;
"#;
    let got_v = vm.eval(invoke).unwrap();
    assert_eq!(vm.val_to_rust_string(got_v), want);
}

#[test]
fn r4_set_prop_inline_transition_kind3_bloom_collision_and_invalidation() {
    // Define 70 distinct property names so at least one is guaranteed to collide with
    // `Object.prototype.__proto__`'s 64-bit bloom filter bit (`atom.0 % 64 == PROTO % 64`)!
    let mut keys_setup = String::from("const __seed = {");
    for i in 0..70 {
        keys_setup.push_str(&format!("k{i}:{i},"));
    }
    keys_setup.push_str("};\n");

    let setup = format!(
        r#"{keys_setup}
function buildObj(x) {{
    const o = {{}};
    o.k0 = x; o.k1 = x + 1; o.k2 = x + 2; o.k3 = x + 3;
    o.k4 = x + 4; o.k5 = x + 5; o.k6 = x + 6; o.k7 = x + 7;
    return o;
}}
function setTarget(o, v) {{
    o.p0 = v;
    return o.p0;
}}
for (let i = 0; i < 20; i++) {{
    buildObj(i);
    setTarget({{}}, i);
}}
"#
    );
    let invoke = r#"
const out = [];
const o1 = buildObj(10);
out.push([o1.k0, o1.k1, o1.k2, o1.k3, o1.k4, o1.k5, o1.k6, o1.k7].join(","));

// Prototype setter invalidation on inline transition `kind == 3`!
let setterHit = 0;
Object.defineProperty(Object.prototype, "p0", {
    set(v) { setterHit += v; },
    get() { return -setterHit; },
    configurable: true,
});
out.push(String(setTarget({}, 7)));
out.push(String(setterHit));
delete Object.prototype.p0;
out.push(String(setTarget({}, 9)));

// Frozen / sealed / non-extensible fallback!
const frz = Object.freeze({});
const sld = Object.seal({});
const nonExt = Object.preventExtensions({});
out.push(String(setTarget(frz, 1)));
out.push(String(setTarget(sld, 2)));
out.push(String(setTarget(nonExt, 3)));
out.join("|");
"#;
    run_turbo_parity(&setup, &["buildObj", "setTarget"], invoke);
}

#[test]
fn r4_array_ctor1_fast_parity_and_range_errors() {
    let setup = r#"
function mkArr(x) {
    return Array(x);
}
for (let i = 0; i < 20; i++) mkArr(i & 7);
"#;
    let invoke = r#"
const out = [];
for (const arg of [0, 1, 5, 16, "hello", true, null]) {
    const a = mkArr(arg);
    out.push(a.length + ":" + (0 in a) + ":" + String(a[0]));
}
for (const bad of [-1, 1.5, NaN, Infinity]) {
    try {
        mkArr(bad);
        out.push("NO_ERR");
    } catch (e) {
        out.push(e.name);
    }
}
out.join("|");
"#;
    run_turbo_parity(setup, &["mkArr"], invoke);
}

#[test]
fn r4_call_self_recursion_reassignment_and_exact_max_call_depth() {
    let setup = r#"
function evalTree(node) {
    if (node.leaf) return node.v;
    return evalTree(node.l) + evalTree(node.r);
}
function mkTree(d, seed) {
    if (d === 0) return { leaf: true, v: seed };
    return { leaf: false, l: mkTree(d - 1, seed + 1), r: mkTree(d - 1, seed + 2) };
}
const tree = mkTree(6, 1);
for (let i = 0; i < 20; i++) evalTree(tree);
"#;
    // Verify `Op::CallSelf` is emitted in IR!
    let mut vm_ir = Vm::new();
    vm_ir.jit_enabled = false;
    vm_ir.eval(setup).unwrap();
    let cidx = find_chunk(&vm_ir, "evalTree");
    let (mut func, _) = SsaBuilder::build(&vm_ir, cidx).unwrap();
    optimize(&mut func);
    verify_func(&func).unwrap();
    assert!(
        func.insts.iter().any(|i| matches!(i.op, Op::CallSelf { .. })),
        "expected Op::CallSelf in self-recursive evalTree IR"
    );

    let invoke = r#"
const before = evalTree(tree);
const orig = evalTree;
evalTree = function(n) { return n.leaf ? n.v : 999; };
const after = orig({ leaf: false, l: { leaf: true, v: 1 }, r: { leaf: true, v: 2 } });
evalTree = orig;
before + "|" + after;
"#;
    run_turbo_parity(setup, &["evalTree"], invoke);

    // Exact `max_call_depth` enforcement under `Op::CallSelf`!
    let depth_src = r#"
function dive(n) {
    if (n <= 0) return 0;
    return 1 + dive(n - 1);
}
for (let i = 0; i < 10; i++) dive(5);
"#;
    let mut vm = Vm::new();
    vm.configure_sandbox(SandboxConfig {
        max_call_depth: Some(24),
        ..SandboxConfig::unrestricted()
    });
    vm.jit_enabled = false;
    vm.eval(depth_src).unwrap();
    let d_cidx = find_chunk(&vm, "dive");
    let mut backend = TargetedTurboBackend::new(vec![d_cidx]);
    let f = backend.compile_chunk(&vm, d_cidx).unwrap();
    vm.jit_entries[d_cidx] = Some(f);
    vm.jit_enabled = true;
    vm.set_jit_backend(Box::new(backend));

    let ok_v = vm.eval("dive(10)").unwrap();
    assert_eq!(vm.val_to_rust_string(ok_v), "10");
    let err_v = vm
        .eval("let r = 'ok'; try { dive(40); } catch (e) { r = e.name; } r;")
        .unwrap();
    assert_eq!(vm.val_to_rust_string(err_v), "RangeError");
}
